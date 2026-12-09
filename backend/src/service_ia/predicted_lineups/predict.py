"""Previsione iniziale da una formazione prevista gia' validata.

Usa il modello in production, senza nuovi pesi. Non scrive `player_lineup`:
lo storico ufficiale resta quello di API-Sports. Se esiste gia' una revisione
`official`, non se ne aggiunge una prevista dopo.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.data.player.card_prediction_models import PlayerCardPrediction
from src.data.player.cards_dataset import build_dataset as build_cards
from src.data.player.cards_dataset import load_referees
from src.data.player.scoring_dataset import build_dataset as build_scorers
from src.data.player.extra_features import load_team_stats
from src.data.player.scoring_dataset import load_raw, load_stats
from src.data.player.scorer_prediction_models import PlayerScorerPrediction
from src.service_ia.scorer.prediction_service import HISTORY_SEASONS_BACK, SCORER_HISTORY_LEAGUES

logger = logging.getLogger(__name__)

_FINISHED = ("FT", "AET", "PEN", "ABD")


def _latest(session: Session, model, fixture_id: int):
    revision = session.execute(
        select(func.max(model.revision)).where(model.fixture_id == fixture_id)
    ).scalar()
    if not revision:
        return None
    rows = session.execute(
        select(model).where(model.fixture_id == fixture_id, model.revision == revision)
    ).scalars().all()
    if not rows:
        return None
    return int(revision), {int(row.player_id) for row in rows}, (rows[0].lineup_type or "official")


OUTFIELD_ROLES = {"F", "M", "D"}


def _same_saved_lineup(previous, starters: list[dict]) -> bool:
    """La revisione salvata contiene solo i giocatori di movimento (il dataset esclude i portieri), quindi va
    confrontata con i titolari F/M/D e non con tutti e 22. Se i ruoli mancano il confronto esatto avviene dopo
    il calcolo delle feature."""
    if not previous or previous[2] != "predicted":
        return False
    outfield = {int(item["player_id"]) for item in starters if item.get("position") in OUTFIELD_ROLES}
    return bool(outfield) and previous[1] == outfield


def _save(session: Session, model, frame: pd.DataFrame, names: pd.DataFrame, *, fixture_id: int,
          kickoff: str, revision: int, model_version: str) -> None:
    indexed = names.set_index("player_id")
    for row in frame.itertuples(index=False):
        info = indexed.loc[int(row.player_id)]
        session.add(model(
            fixture_id=fixture_id,
            player_id=int(row.player_id),
            revision=revision,
            player_name=info["player_name"],
            team_id=int(row.team_id),
            team_name=info["team_name"],
            position=("F" if row.pos_F else "M" if row.pos_M else "D"),
            league=int(row.league),
            kickoff=kickoff,
            probability=float(row.probability),
            lineup_type="predicted",
            model_version=model_version,
        ))


class HistoryCache:
    """Storico caricato UNA volta per giro (partite, formazioni, eventi, statistiche, arbitri) invece che per
    ogni partita: il caricamento e la ricostruzione dello storico erano il costo dominante (1,5-3 minuti a
    partita) e sono identici per tutte le partite del giro. Pigro: le tabelle di statistiche si caricano solo se
    un bundle le usa."""

    def __init__(self, session: Session, leagues: list[int], seasons: list[int]):
        self.session, self.leagues, self.seasons = session, leagues, seasons
        self._raw = None
        self._stats = None
        self._team_stats = None
        self._referees = None

    def raw(self):
        if self._raw is None:
            self._raw = load_raw(self.session, self.leagues, self.seasons, _FINISHED)
        return self._raw

    def stats(self) -> pd.DataFrame:
        if self._stats is None:
            self._stats = load_stats(self.session, self.raw()[0]["fixture_id"].tolist())
        return self._stats

    def team_stats(self) -> pd.DataFrame:
        if self._team_stats is None:
            self._team_stats = load_team_stats(self.session, self.raw()[0]["fixture_id"].tolist())
        return self._team_stats

    def referees(self, upcoming_ids: list[int]) -> pd.DataFrame:
        if self._referees is None:
            self._referees = load_referees(self.session, self.raw()[0]["fixture_id"].tolist())
        return pd.concat([self._referees, load_referees(self.session, upcoming_ids)], ignore_index=True)


def _waves(items: list[dict]) -> list[list[dict]]:
    """Gruppi di partite SENZA squadre in comune: una partita da giocare conta come "giocata a 0 gol" nella
    forma della squadra e come presenza nello storico dei giocatori, quindi due partite della stessa squadra
    nello stesso calcolo si contaminerebbero. Di solito basta un gruppo."""
    waves: list[tuple[set[int], list[dict]]] = []
    for item in items:
        teams = {int(item["home_id"]), int(item["away_id"])}
        for used, members in waves:
            if not used & teams:
                used |= teams
                members.append(item)
                break
        else:
            waves.append((set(teams), [item]))
    return [members for _used, members in waves]


def _market_batch(session: Session, model, bundle: dict, build, items: list[dict], cache: HistoryCache,
                  build_kwargs, extra_frame) -> dict[int, str]:
    """Una previsione per ogni partita di `items`, con storico e calcolo delle feature condivisi."""
    from src.service_ia.player_cards import model_store as cards_store
    from src.service_ia.scorer import model_store as scorer_store

    out: dict[int, str] = {}
    pending: list[tuple[dict, Any]] = []
    for item in items:
        previous = _latest(session, model, item["fixture_id"])
        if previous and previous[2] == "official":
            out[item["fixture_id"]] = "gia_ufficiale"
        elif _same_saved_lineup(previous, item["starters"]):
            out[item["fixture_id"]] = "stessa_formazione"
        else:
            pending.append((item, previous))
    previous_of = {item["fixture_id"]: previous for item, previous in pending}
    predict = scorer_store.predict_proba if model is PlayerScorerPrediction else cards_store.predict_proba

    def run_wave(wave: list[dict]) -> None:
        matches, lineups, events = cache.raw()
        ids = [int(item["fixture_id"]) for item in wave]
        upcoming_match = pd.DataFrame(
            [(i["fixture_id"], i["kickoff"], i["league"], i["season"], i["home_id"], i["away_id"]) for i in wave],
            columns=["fixture_id", "date_match", "league", "season", "home_id", "away_id"],
        )
        upcoming_lineup = pd.DataFrame(
            [(i["fixture_id"], int(s["player_id"]), int(s["team_id"]), s.get("position"), True)
             for i in wave for s in i["starters"]],
            columns=["fixture_id", "player_id", "team_id", "position", "is_starter"],
        )
        all_matches = pd.concat([matches, upcoming_match], ignore_index=True)
        all_lineups = pd.concat([lineups, upcoming_lineup], ignore_index=True)
        frame_all = build(all_matches, all_lineups, events, *extra_frame(ids), upcoming_fixture_ids=ids,
                          **build_kwargs())
        if model is PlayerScorerPrediction and scorer_store.bundle_uses_market(bundle):
            from src.data.player.market_features import add_market_features, fixture_market_lambdas

            frame_all = add_market_features(frame_all, fixture_market_lambdas(session, ids))
        for item in wave:
            fixture_id = item["fixture_id"]
            frame = frame_all[frame_all["fixture_id"] == fixture_id].copy()
            if frame.empty:
                out[fixture_id] = "senza_feature"
                continue
            previous = previous_of[fixture_id]
            if previous and previous[2] == "predicted" and previous[1] == {int(p) for p in frame["player_id"]}:
                out[fixture_id] = "stessa_formazione"
                continue
            frame["probability"] = predict(bundle, frame)
            revision = (previous[0] + 1) if previous else 1
            names = pd.DataFrame(item["starters"])[["player_id", "player_name", "team_name"]]
            _save(session, model, frame, names, fixture_id=fixture_id, kickoff=item["kickoff"], revision=revision,
                  model_version=bundle.get("run_id") or bundle.get("version") or "production")
            out[fixture_id] = "predicted"

    def run_safely(wave: list[dict]) -> None:
        try:
            run_wave(wave)
        except Exception:  # noqa: BLE001 - una partita non blocca le altre
            if len(wave) > 1:  # il difetto e' di una partita sola: le altre si salvano lo stesso
                logger.exception("Formazioni previste: gruppo di %s partite non calcolato, riprovo una a una", len(wave))
                for single in wave:
                    run_safely([single])
                return
            logger.exception("Formazione prevista: previsione non calcolata per %s", wave[0]["fixture_id"])
            out[wave[0]["fixture_id"]] = "errore"

    for wave in _waves([item for item, _previous in pending]):
        run_safely(wave)
    return out


def _scorer_build_kwargs(bundle: dict, cache: HistoryCache):
    from src.service_ia.scorer import model_store

    def kwargs() -> dict[str, Any]:
        out: dict[str, Any] = {}
        if model_store.bundle_uses_stats(bundle):
            out["stats"] = cache.stats()
        if model_store.bundle_uses_extra(bundle):
            out["team_stats"] = cache.team_stats()
        return out

    return kwargs


def _cards_build_kwargs(bundle: dict, cache: HistoryCache):
    from src.service_ia.player_cards import model_store

    def kwargs() -> dict[str, Any]:
        out: dict[str, Any] = {"with_extra": model_store.bundle_uses_extra(bundle)}
        if model_store.bundle_uses_stats(bundle):
            out["stats"] = cache.stats()
        return out

    return kwargs


def apply_predictions_batch(session: Session, items: list[dict], *, scorer_bundle: Optional[dict],
                            cards_bundle: Optional[dict], now: Optional[datetime] = None,
                            cache: Optional[HistoryCache] = None) -> dict[int, dict[str, Any]]:
    """Come `apply_initial_predictions` per molte partite insieme: lo storico si carica e le feature si
    costruiscono una volta per gruppo di partite invece che una volta per partita. `items`: dict con
    fixture_id, kickoff, league, season, home_id, away_id, starters (ID API-Sports). Ritorna fixture_id ->
    {"scorers": esito, "cards": esito}."""
    now = now or datetime.now(timezone.utc)
    seasons = list(range(now.year - HISTORY_SEASONS_BACK, now.year + 1))
    reports: dict[int, dict[str, Any]] = {}
    valid: list[dict] = []
    for item in items:
        starters = item["starters"]
        if len(starters) != 22 or len({int(s["player_id"]) for s in starters}) != 22:
            reports[item["fixture_id"]] = {"scorers": "formazione_incompleta", "cards": "formazione_incompleta"}
        else:
            valid.append(item)
            reports[item["fixture_id"]] = {}
    if not valid:
        return reports
    cache = cache or HistoryCache(session, list(SCORER_HISTORY_LEAGUES), seasons)
    jobs = (
        ("scorers", scorer_bundle, PlayerScorerPrediction, build_scorers,
         lambda: _scorer_build_kwargs(scorer_bundle, cache), lambda ids: ()),
        ("cards", cards_bundle, PlayerCardPrediction, build_cards,
         lambda: _cards_build_kwargs(cards_bundle, cache), lambda ids: (cache.referees(ids),)),
    )
    committed = False
    for key, bundle, model, build, kwargs_factory, extra_frame in jobs:
        if bundle is None:
            for item in valid:
                reports[item["fixture_id"]][key] = "nessun_modello"
            continue
        try:
            result = _market_batch(session, model, bundle, build, valid, cache, kwargs_factory(), extra_frame)
        except Exception:  # noqa: BLE001
            logger.exception("Formazioni previste: mercato %s non calcolato", key)
            result = {item["fixture_id"]: "errore" for item in valid}
        for fixture_id, outcome in result.items():
            reports[fixture_id][key] = outcome
        committed = committed or "predicted" in result.values()
    if committed:
        session.commit()
    return reports


def apply_initial_predictions(session: Session, *, fixture_id: int, kickoff: str, league: int, season: int,
                              home_id: int, away_id: int, starters: list[dict],
                              scorer_bundle: Optional[dict], cards_bundle: Optional[dict],
                              now: Optional[datetime] = None) -> dict[str, Any]:
    """Una partita sola (`apply_predictions_batch` con un elemento). `starters` usa gli ID API-Sports. Il valore
    di mercato non entra nel calcolo."""
    item = {"fixture_id": fixture_id, "kickoff": kickoff, "league": league, "season": season,
            "home_id": home_id, "away_id": away_id, "starters": starters}
    return apply_predictions_batch(session, [item], scorer_bundle=scorer_bundle, cards_bundle=cards_bundle,
                                   now=now)[fixture_id]
