from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
import os
import re
import threading
import time as _time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dateutil.parser import isoparse
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import load_only, noload, selectinload

from src.ml.baselines.bookmaker_baseline import (
    build_fixture_baseline,
    compute_market_baseline,
    get_market_outcome_baseline,
)
from src.ml.markets.corner_model.dataset import corner_dist_prediction_row
from src.ml.markets.corner_model.distribution import corner_matrix_markets
from src.ml.markets.esiti_derivations import derived_markets_from_probabilities
from src.ml.markets.goal_model.dataset import goal_dist_prediction_row
from src.ml.markets.goal_model.derived_markets import GoalMatrixMarketModel, goal_matrix_markets
from src.ml.markets.market_1x2 import Market1x2Expert, build_1x2_prediction_frame
from src.ml.markets.totals.totals_market import enforce_monotonic_over_probabilities
from src.ml.serving.feature_profiles import FEATURE_SET_CORNERS_DIST, feature_set_of_run
from src.ml.serving.prediction_snapshot_service import PredictionSnapshotService
from src.jobs.api_quota_state import is_quota_exhausted_today
from src.oracle.backtest.market_backtest import _canonical_outcome_for_prediction
from src.oracle.decision_engine.decision_policy import (
    compute_model_void_odd,
    evaluate_decision,
    evaluate_decision_from_fair_odds_outcome,
)
from src.oracle.decision_engine.line_market_signal_policy import evaluate_line_market_signal
from src.oracle.decision_engine.over_signal_policy import evaluate_over_signal
from src.oracle.fair_odds.fair_odds_engine import build_fair_odds_outcome
from src.oracle.ledger.prediction_ledger import resolve_actual_outcome
from src.oracle.ledger.settlement_rules import outcome_wins
from src.repository.base.repository_db import SessionLocal
from src.repository.prediction_ledger_repository import PredictionLedgerRepository
from src.service_ia.config.app_config import load_app_config
from src.service_ia.model.match import Match, MatchPredictionSnapshot, Statistics
from src.service_ia.training.market_service.filter_market_service import FilterMarketService
from src.service_ia.training.model_paths import resolve_model_key
from src.service_ia.training.model_registry import ModelRegistry
from src.service_ia.utility.request_api import base_api_statistics
from src.service_ia.utility.utils import convert_orm_match_to_dict
from src.storage import bucket_store

FINAL_STATUSES = {"FT", "AET", "PEN", "ABD", "CANC", "PST", "WO"}
LIVE_STATUSES = {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT"}

# Quanto a lungo, dopo il calcio d'inizio, una partita con stato ancora non
# finale puo' ancora essere considerata "in corso" per DEDUZIONE dall'orario
# (vedi `_classify_phase`). 90' + intervallo + recuperi + eventuali
# supplementari e rigori stanno dentro ~3h; 4h lasciano margine per un
# ritardo del fischio d'inizio o una lunga interruzione. Oltre, una riga non
# aggiornata e' un dato vecchio, non una partita che sta giocando.
_MAX_LIVE_WINDOW = timedelta(hours=4)

# MATCH-01: priorita' per scegliere la decision card "migliore" da mostrare
# come badge sintetico in tabella (Match Center) tra quelle gia' calcolate
# da `_build_decision_cards` — nessuna nuova logica di decisione, solo una
# selezione tra righe gia' pronte.
_DECISION_LABEL_PRIORITY = {"PLAY": 0, "BORDERLINE": 1, "NO BET": 2}

# Coerenza monotona tra le 4 soglie Under/Over (2026-09-09, collegata al
# serving su richiesta esplicita dell'operatore dopo la verifica offline di
# questa sessione: violazioni pre-proiezione solo 0.3% sui champion reali,
# effetto sul selection_score sempre leggermente positivo o nullo, mai
# negativo - vedi `apply_monotonic_to_champions.py`). Vedi `_apply_monotonic_projection`.
UNDER_OVER_MARKETS = ["under_over_1_5", "under_over_2_5", "under_over_3_5", "under_over_4_5"]

# Stesso principio di coerenza monotona per Corners/Cards a linea
# configurabile (MARKET-05/06, 2026-09-13): Over 10.5 corner implica Over
# 9.5, che implica Over 8.5 (eventi annidati sullo stesso conteggio totale)
# - verificato offline (33.1%/22.7% di violazioni pairwise pre-proiezione
# sui champion reali, vedi IMPLEMENTATION_LOG.md). Vedi
# `_apply_line_markets_monotonic_projection`.
CORNERS_LINE_MARKETS = ["corners_line_8_5", "corners_line_9_5", "corners_line_10_5", "corners_line_11_5"]
CORNERS_LINES = (8.5, 9.5, 10.5, 11.5)
CARDS_LINE_MARKETS = ["cards_line_3_5", "cards_line_4_5", "cards_line_5_5", "cards_line_6_5"]
CARDS_LINES = (3.5, 4.5, 5.5, 6.5)

# Finestra oraria per interrogare l'API-Sports da Dashboard per le partite
# ODIERNE (risparmio quota, 2026-09-09, richiesto esplicitamente
# dall'operatore): fuori da questa finestra (00:30-12:30, quando
# tipicamente non ci sono partite in corso ne' imminenti) le fetch passive
# per "oggi" (incluso l'auto-poll ogni 60s del frontend) restano bloccate,
# si mostra solo cio' che e' gia' a DB - stesso principio del guard
# `is_quota_exhausted_today`, gia' esistente. Orario LOCALE Europe/Rome
# (stesso fuso gia' usato da `src/jobs/scheduler.py` per i cron): la
# logica interna del progetto resta in UTC (confronti storico/oggi,
# timestamp DB) per non introdurre ambiguita' sul cambio ora legale -
# SOLO questa decisione "a che ora del giorno siamo" usa l'orario locale,
# perche' e' l'unico punto in cui conta davvero (partite di calcio si
# giocano in orario locale italiano, non UTC).
_DASHBOARD_TIMEZONE = ZoneInfo("Europe/Rome")
_DASHBOARD_API_WINDOW_START = time(12, 30)
_DASHBOARD_API_WINDOW_END = time(0, 30)


@dataclass
class DashboardDayData:
    date: str
    total: int
    returned: int
    model_markets: list[str]
    rows: list[dict[str, Any]]


class DashboardService:
    _api_cache: dict[str, tuple[datetime, Any]] = {}
    _api_cache_ttl_seconds = 60
    # TTL usato SOLO per dati di una partita GIA' CONCLUSA (oggi: gli eventi,
    # unico pezzo di `get_match_detail` senza fallback DB - vedi
    # `_fetch_api_events`): una partita finita non produce piu' nuovi eventi,
    # quindi non ha senso ricontattare l'API ogni 60s per lo stesso identico
    # risultato - 24h e' comunque finito (mai una cache "per sempre" che
    # richiederebbe un restart per essere invalidata).
    _FINISHED_MATCH_CACHE_TTL_SECONDS = 24 * 3600
    _api_cache_locks: dict[str, threading.Lock] = {}
    _api_cache_locks_guard = threading.Lock()
    # Fix performance (2026-09-09): _fetch_api_day_fixtures interrogava i
    # campionati configurati (18 di default, APP_LEAGUES) UNO ALLA VOLTA -
    # con quote/timeout/retry di rete per ciascuno, il tempo totale scalava
    # linearmente col numero di campionati (osservato: risposta molto lenta
    # ogni volta che la cache 60s scade, tipicamente sulla data odierna).
    # Un pool limitato (non illimitato, per non bombardare l'API-Sports e
    # restare dentro ai rate limit del provider) taglia il tempo totale a
    # circa quello della chiamata piu' lenta invece che alla somma di tutte.
    _LEAGUE_FETCH_MAX_WORKERS = 6

    def __init__(self):
        self.registry = ModelRegistry()
        self.cfg = load_app_config()
        self.ledger_repo = PredictionLedgerRepository()
        self._snapshot_service = PredictionSnapshotService()
        self._prediction_cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
        if not value:
            return None
        try:
            return isoparse(value)
        except Exception:
            return None

    @staticmethod
    def _format_time(dt_value: Optional[datetime]) -> str:
        if not dt_value:
            return "--:--"
        return dt_value.astimezone(timezone.utc).strftime("%H:%M UTC") if dt_value.tzinfo else dt_value.strftime("%H:%M")

    @staticmethod
    def _format_date(dt_value: Optional[datetime]) -> str:
        if not dt_value:
            return ""
        return dt_value.date().isoformat()

    @staticmethod
    def _classify_phase(status: Optional[str], dt_value: Optional[datetime]) -> str:
        """Fase mostrata in Dashboard: `finished` / `live` / `to_play` /
        `unknown`.

        Bug fix 2026-09-15: prima, uno stato NON finale e NON live con calcio
        d'inizio nel passato ricadeva su `return "live"` a qualunque distanza
        di tempo - una riga rimasta a `NS` risultava quindi "In diretta" per
        sempre. E' esattamente quello che si vedeva sulle righe duplicate
        lasciate indietro da `download_import_matches` (fixture 1550118
        Como-Parma del 2026-09-14, mostrata "In diretta" il giorno dopo):
        la fase veniva DEDOTTA dall'orario invece di ammettere che il dato
        non era aggiornato.

        Ora "live" per deduzione vale solo entro `_MAX_LIVE_WINDOW` dal
        calcio d'inizio, perche' quel caso e' reale e frequente: il job di
        sync gira ogni 30 minuti, quindi una partita appena iniziata puo'
        legittimamente essere ancora `NS` a DB. Oltre quella finestra la
        partita non puo' essere in corso: la riga e' semplicemente vecchia,
        e la fase diventa `unknown` (etichetta "Da aggiornare" lato
        frontend) invece di mentire in un senso o nell'altro - non e' "in
        diretta", ma non e' nemmeno "finita" perche' il risultato non ce
        l'abbiamo.
        """
        status = (status or "").upper()
        if status in FINAL_STATUSES:
            return "finished"
        if status in LIVE_STATUSES:
            return "live"

        if not dt_value or not dt_value.tzinfo:
            # Senza un orario confrontabile non c'e' nulla da dedurre.
            # `date_match` e' sempre una ISO con offset "+00:00", quindi qui
            # si arriva solo con dati anomali.
            return "to_play" if status == "NS" else "unknown"

        now_utc = datetime.now(timezone.utc)
        if dt_value > now_utc:
            return "to_play"
        if dt_value > now_utc - _MAX_LIVE_WINDOW:
            return "live"
        return "unknown"

    @staticmethod
    def _normalize_market_request(markets: Optional[list[str]]) -> Optional[list[str]]:
        if not markets:
            return None
        normalized = [m.strip() for m in markets if m and m.strip()]
        if not normalized:
            return None
        allowed = FilterMarketService.SUPPORTED_MARKETS | FilterMarketService.LINE_MARKETS
        return [m for m in normalized if m in allowed]

    # Colonna Odds richiesta per calcolare ciascun mercato a linea
    # configurabile: e' quella del mercato "genitore" (stessa convenzione
    # di `ODDS_MARKET` in cards_market.py/corners_market.py, ridichiarata
    # qui per evitare l'import circolare gia' documentato li'). Per i
    # mercati "base" (SUPPORTED_MARKETS) la colonna Odds coincide col nome
    # del mercato stesso (vedi gia' `_aggregate_odds_from_db`).
    _LINE_MARKET_ODDS_COLUMN = {
        "corners_line_8_5": "corners",
        "corners_line_9_5": "corners",
        "corners_line_10_5": "corners",
        "corners_line_11_5": "corners",
        "cards_line_3_5": "cards",
        "cards_line_4_5": "cards",
        "cards_line_5_5": "cards",
        "cards_line_6_5": "cards",
    }

    def _markets_without_odds(
        self, db_match: Optional[Match], markets: list[str], predictions: dict[str, Any]
    ) -> list[str]:
        """Mercati SENZA quote disponibili per questa fixture (2026-09-28,
        segnalato dall'operatore: badge "In coda" per Cards su campionati
        minori che il provider quote non copre affatto per quel mercato -
        MAI diventera' calcolabile, non e' un "non ancora" ma un "mai").
        Copre solo l'assenza di ODDS (la causa confermata): un mercato
        senza previsione per altri motivi (es. statistiche mancanti)
        resta "in coda" come prima - nessuna generalizzazione oltre il
        caso verificato."""
        if not db_match or not db_match.odds:
            return []
        missing = [m for m in markets if m not in predictions]
        if not missing:
            return []
        odds_obj = db_match.odds[0].to_dict()
        return [m for m in missing if not odds_obj.get(self._LINE_MARKET_ODDS_COLUMN.get(m, m))]

    # Motivi per cui un mercato registrato non ha una previsione. Campo
    # aggiuntivo (`markets_missing_reasons`): `markets_unavailable` resta
    # com'era, perche' il frontend lo usa per il badge "In coda".
    REASON_MATCH_NOT_IN_DB = "match_not_in_db"
    REASON_NO_ODDS_ROW = "no_odds_row"
    REASON_NO_ODDS_FOR_MARKET = "no_odds_for_market"
    REASON_NOT_COMPUTED = "not_computed"

    def _markets_missing_reasons(
        self, db_match: Optional[Match], markets: list[str], predictions: dict[str, Any]
    ) -> dict[str, str]:
        """Per ogni mercato richiesto e SENZA previsione dice il motivo che
        si puo' verificare dai dati gia' in memoria (nessuna query, nessuna
        chiamata esterna). Un solo motivo per mercato, nell'ordine:

        - `no_model_registered` / `model_retired` / `model_file_missing`: il
          registry non offre un modello utilizzabile. Viene PRIMA di tutto il
          resto perche' non dipende dalla partita: finche' non cambia, nessuna
          quota e nessun dato faranno comparire la previsione;
        - `match_not_in_db`: la partita non e' ancora nel DB locale;
        - `no_odds_row`: la partita non ha alcuna riga quote;
        - `no_odds_for_market`: le quote ci sono ma non per questo mercato
          (stesso criterio di `_markets_without_odds`);
        - `not_computed`: modello e quote presenti, previsione no - feature
          insufficienti, inferenza fallita o calcolo non ancora eseguito."""
        missing = [m for m in markets if m not in predictions]
        if not missing:
            return {}
        odds_obj: Optional[dict[str, Any]] = None
        reasons: dict[str, str] = {}
        for market in missing:
            model_reason = self._model_reason(market)
            if model_reason:
                reasons[market] = model_reason
            elif db_match is None:
                reasons[market] = self.REASON_MATCH_NOT_IN_DB
            elif not db_match.odds:
                reasons[market] = self.REASON_NO_ODDS_ROW
            else:
                if odds_obj is None:
                    odds_obj = db_match.odds[0].to_dict()
                has_odds = odds_obj.get(self._LINE_MARKET_ODDS_COLUMN.get(market, market))
                reasons[market] = self.REASON_NOT_COMPUTED if has_odds else self.REASON_NO_ODDS_FOR_MARKET
        return reasons

    _MODEL_REASON_TTL_SECONDS = 60.0
    _model_reason_cache: dict[str, tuple[float, Optional[str]]] = {}

    def _model_reason(self, market: str) -> Optional[str]:
        """`no_model_registered` / `model_retired` / `model_file_missing` se il
        registry non offre un modello utilizzabile per `market`, altrimenti
        `None`. Cache breve di classe: la lista giornata chiede lo stesso
        mercato per decine di righe."""
        explain = getattr(getattr(self, "_snapshot_service", None), "explain_missing_market", None)
        if explain is None:
            return None
        now = _time.monotonic()
        hit = DashboardService._model_reason_cache.get(market)
        if hit is not None and now - hit[0] < self._MODEL_REASON_TTL_SECONDS:
            return hit[1]
        reason = explain(market)
        # Solo una stringa non vuota e' un motivo: qualunque altro valore
        # (registry illeggibile, servizio sostituito nei test) vale "nessun
        # motivo dal lato modello".
        reason = reason if isinstance(reason, str) and reason else None
        DashboardService._model_reason_cache[market] = (now, reason)
        return reason

    @staticmethod
    def _row_data_quality(db_match: Optional[Match]) -> Optional[dict[str, Any]]:
        """Disponibilita' REALE degli input pre-partita, letta dalla riga del
        match gia' caricata. `None` se la partita non e' nel DB: non si
        dichiara nulla che non si possa verificare.

        `team_statistics_available` usa la STESSA risoluzione del serving
        (`FilterMarketService._resolve_mean_stats`: medie di entrambe le
        squadre, trovate per `id_team`): quando e' falso il modello non riceve
        alcuna feature `mean_*` e quelle attese valgono 0.0.

        `xg_available` e' vero solo se la media xG pre-partita e' un numero
        MAGGIORE DI ZERO per entrambe le squadre. Lo zero conta come dato
        mancante: `calculate_mean` azzera l'xG assente PRIMA di fare la media
        (`download_match_service.py`, `get_value`), quindi "xG mai rilevato"
        arriva qui come `mean_expected_goals = 0.0`, non come `None` (export
        `h2h_raw.csv`: zero per almeno una squadra in 7.163 righe su 15.749,
        `None` in 200). Limite dichiarato: se l'xG manca solo in ALCUNE delle
        partite precedenti la media e' positiva ma sottostimata, e da qui non
        si puo' riconoscere. Il campo descrive i dati, non cambia la
        previsione."""
        if db_match is None:
            return None
        try:
            mean_home, mean_away = FilterMarketService._resolve_mean_stats(
                {
                    "mean_statistics": getattr(db_match, "mean_statistics", None),
                    "id_team_home": getattr(db_match, "id_team_home", None),
                    "id_team_away": getattr(db_match, "id_team_away", None),
                }
            )
        except Exception:  # noqa: BLE001 - JSON malformato: nessuna media utilizzabile
            mean_home, mean_away = None, None
        stats_available = isinstance(mean_home, dict) and isinstance(mean_away, dict) and bool(mean_home) and bool(mean_away)

        def _positive_number(value: Any) -> bool:
            try:
                return value is not None and float(value) > 0.0
            except (TypeError, ValueError):
                return False

        xg_available = stats_available and all(
            _positive_number(team.get("mean_expected_goals")) for team in (mean_home, mean_away)
        )
        return {
            "odds_available": bool(db_match.odds),
            "team_statistics_available": bool(stats_available),
            "xg_available": bool(xg_available),
        }

    @classmethod
    def _cache_get(cls, key: str, ttl_seconds: Optional[int] = None) -> Optional[Any]:
        item = cls._api_cache.get(key)
        if not item:
            return None

        ts, payload = item
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        if age > (ttl_seconds if ttl_seconds is not None else cls._api_cache_ttl_seconds):
            return None
        return payload

    @classmethod
    def _cache_set(cls, key: str, payload: Any) -> None:
        cls._api_cache[key] = (datetime.now(timezone.utc), payload)

    @classmethod
    def _cache_lock_for(cls, key: str) -> threading.Lock:
        with cls._api_cache_locks_guard:
            return cls._api_cache_locks.setdefault(key, threading.Lock())

    @staticmethod
    def _today_in_dashboard_timezone() -> date:
        return datetime.now(_DASHBOARD_TIMEZONE).date()

    @staticmethod
    def _is_within_dashboard_api_window(now_local: Optional[time] = None) -> bool:
        """Finestra 12:30->00:30 (Europe/Rome, attraversa la mezzanotte):
        dentro se l'ora locale e' >= 12:30 OPPURE < 00:30 - un range che
        attraversa la mezzanotte non e' confrontabile con un semplice
        start<=now<=end. `now_local` esplicito solo per i test - a runtime
        e' sempre l'ora corrente."""
        if now_local is None:
            now_local = datetime.now(_DASHBOARD_TIMEZONE).time()
        return now_local >= _DASHBOARD_API_WINDOW_START or now_local < _DASHBOARD_API_WINDOW_END

    @staticmethod
    def _fixture_id_from_api(fixture: dict[str, Any]) -> Optional[int]:
        fix = fixture.get("fixture") or {}
        fixture_id = fix.get("id")
        if fixture_id is None:
            return None
        try:
            return int(fixture_id)
        except Exception:
            return None

    @staticmethod
    def _dedupe_api_fixtures(fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
        container: dict[int, dict[str, Any]] = {}
        for fixture in fixtures:
            fixture_id = DashboardService._fixture_id_from_api(fixture)
            if fixture_id is None:
                continue
            container[fixture_id] = fixture
        return list(container.values())

    def _season_for_date(self, target_date: date) -> int:
        seasons = list(self.cfg.seasons or [])
        if not seasons:
            return target_date.year
        if target_date.year in seasons:
            return target_date.year
        lower_or_equal = [s for s in seasons if s <= target_date.year]
        return max(lower_or_equal) if lower_or_equal else max(seasons)

    def _fetch_api_day_fixtures(self, target_date: date, force_refresh: bool = False) -> list[dict[str, Any]]:
        cache_key = f"day:{target_date.isoformat()}"
        if not force_refresh:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
        with self._cache_lock_for(cache_key):
            if not force_refresh:
                cached = self._cache_get(cache_key)
                if cached is not None:
                    return cached
            return self._fetch_api_day_fixtures_uncached(target_date, force_refresh=force_refresh)

    def _fetch_api_day_fixtures_uncached(
        self, target_date: date, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        cache_key = f"day:{target_date.isoformat()}"
        if not force_refresh:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
        # Fix (2026-09-07): con la quota GIA' segnalata esaurita OGGI (check
        # autoritativo, mai la sola stima passiva - vedi
        # `is_quota_exhausted_today`), non ha senso tentare comunque la
        # chiamata: fallirebbe e basta, sprecando tempo/rete e rischiando
        # ulteriori penalita' dal provider. Protegge OGNI punto di ingresso
        # (polling frontend ogni 60s, job schedulati, richieste manuali,
        # incluso il bottone "Forza aggiornamento" - `force_refresh` bypassa
        # SOLO la cache/lo skip DB-first, MAI questo guard) in un colpo
        # solo, indipendentemente da chi chiama questo metodo.
        if is_quota_exhausted_today():
            return []

        # Risparmio quota (2026-09-09): per la data ODIERNA (orario locale
        # Europe/Rome, non UTC - le partite si giocano in orario locale),
        # fuori dalla finestra 12:30-00:30 non c'e' motivo di interrogare
        # l'API esterna (nessuna partita in corso/imminente) - si mostra
        # solo cio' che e' gia' a DB. Bypassabile con `force_refresh`
        # (azione esplicita dell'operatore, non l'auto-poll passivo del
        # frontend), stesso principio dello skip DB-first per le date
        # storiche. Le altre date (storiche/future) non sono toccate da
        # questo guard: restano governate solo da `skip_api` in
        # `get_day_matches`.
        if not force_refresh and target_date == self._today_in_dashboard_timezone() and not self._is_within_dashboard_api_window():
            return []

        season = self._season_for_date(target_date)
        leagues = self.cfg.leagues or []

        def _fetch_one_league(league: int) -> list[dict[str, Any]]:
            try:
                return base_api_statistics(
                    path="fixtures",
                    params={"date": target_date.isoformat(), "league": league, "season": season},
                ) or []
            except Exception:
                return []

        fixtures: list[dict[str, Any]] = []
        if leagues:
            with ThreadPoolExecutor(max_workers=min(self._LEAGUE_FETCH_MAX_WORKERS, len(leagues))) as executor:
                for payload in executor.map(_fetch_one_league, leagues):
                    if payload:
                        fixtures.extend(payload)

        deduped = self._dedupe_api_fixtures(fixtures)
        self._cache_set(cache_key, deduped)
        return deduped

    def _fetch_api_live_fixtures(self) -> list[dict[str, Any]]:
        cache_key = "live"
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        with self._cache_lock_for(cache_key):
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
            return self._fetch_api_live_fixtures_uncached()

    def _fetch_api_live_fixtures_uncached(self) -> list[dict[str, Any]]:
        cache_key = "live"
        if is_quota_exhausted_today():
            return []
        # Risparmio quota (2026-09-09): le partite live sono per definizione
        # "adesso" (nessun target_date da confrontare) - fuori dalla
        # finestra 12:30-00:30 (Europe/Rome) non ha senso interrogare
        # l'API esterna, nessun bottone la bypassa qui (nessun
        # force_refresh dedicato per il live).
        if not self._is_within_dashboard_api_window():
            return []

        # Fix consumo quota 2026-09-15 (stesso difetto corretto in
        # `LiveDataService.fetch_live_fixtures`): qui si facevano
        # `len(cfg.leagues)` chiamate - 18 - a OGNI refresh della preview
        # live, per ottenere esattamente lo stesso risultato di UNA chiamata
        # `fixtures?live=all`, che ritorna tutte le partite in corso e si
        # filtra per lega in memoria. Il parallelismo con ThreadPoolExecutor
        # rendeva il giro veloce, ma la quota consumata e' per CHIAMATA, non
        # per secondo: con il polling del frontend erano centinaia di
        # chiamate/ora buttate, e a quota esaurita tutti gli altri import
        # tornano vuoti in silenzio.
        leagues = {int(item) for item in (self.cfg.leagues or [])}

        try:
            payload = base_api_statistics(path="fixtures", params={"live": "all"}) or []
        except Exception:
            payload = []

        fixtures: list[dict[str, Any]] = []
        for fixture in payload:
            league_id = (fixture.get("league") or {}).get("id")
            try:
                league_id = int(league_id)
            except (TypeError, ValueError):
                continue
            if leagues and league_id not in leagues:
                continue
            fixtures.append(fixture)

        deduped = self._dedupe_api_fixtures(fixtures)
        self._cache_set(cache_key, deduped)
        return deduped

    def _fetch_api_fixture_detail(self, fixture_id: int) -> Optional[dict[str, Any]]:
        cache_key = f"fixture:{fixture_id}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        if is_quota_exhausted_today():
            return None

        try:
            payload = base_api_statistics(path="fixtures", params={"id": fixture_id})
        except Exception:
            payload = []

        item = payload[0] if payload else None
        self._cache_set(cache_key, item)
        return item

    def _fetch_api_events(self, fixture_id: int, long_ttl: bool = False) -> list[dict[str, Any]]:
        cache_key = f"events:{fixture_id}"
        ttl_seconds = self._FINISHED_MATCH_CACHE_TTL_SECONDS if long_ttl else None
        cached = self._cache_get(cache_key, ttl_seconds=ttl_seconds)
        if cached is not None:
            return cached
        if is_quota_exhausted_today():
            return []

        try:
            payload = base_api_statistics(path="fixtures/events", params={"fixture": fixture_id})
        except Exception:
            payload = []

        events = payload if isinstance(payload, list) else []
        self._cache_set(cache_key, events)
        return events

    def _fetch_api_odds(self, fixture_id: int) -> Optional[dict[str, Any]]:
        cache_key = f"odds:{fixture_id}"
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        if is_quota_exhausted_today():
            return None

        try:
            payload = base_api_statistics(path="odds", params={"fixture": fixture_id})
        except Exception:
            payload = []

        item = payload[0] if payload else None
        self._cache_set(cache_key, item)
        return item

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            raw = value.strip().replace(",", ".")
            try:
                return float(raw)
            except Exception:
                return None
        return None

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (value or "").lower())

    def _match_market_from_bet_value(self, bet_name: str, value: str) -> Optional[str]:
        bet_norm = self._normalize_text(bet_name)

        if bet_norm == "matchwinner":
            return "h2h"
        if bet_norm == "bothteamsscore":
            return "goal_no_goal"
        if bet_norm == "doublechance":
            return "dc"
        if bet_norm == "cornersoverunder":
            return "corners"
        if bet_norm == "cardsoverunder":
            return "cards"
        if bet_norm == "goalsoverunder":
            point = self._extract_line_point(value)
            if point is None:
                return None
            if abs(point - 1.5) < 0.0001:
                return "under_over_1_5"
            if abs(point - 2.5) < 0.0001:
                return "under_over_2_5"
            if abs(point - 3.5) < 0.0001:
                return "under_over_3_5"
            if abs(point - 4.5) < 0.0001:
                return "under_over_4_5"
        return None

    @staticmethod
    def _normalize_outcome_value(value: str) -> str:
        val = (value or "").strip()
        mapping = {
            "home/draw": "Home/Draw",
            "draw/away": "Draw/Away",
            "home/away": "Home/Away",
            "1x": "Home/Draw",
            "x2": "Draw/Away",
            "12": "Home/Away",
            "yes": "Yes",
            "no": "No",
            "goal": "Yes",
            "no_goal": "No",
        }
        key = val.lower()
        if key in mapping:
            return mapping[key]
        if val.lower() == "home":
            return "Home"
        if val.lower() == "away":
            return "Away"
        if val.lower() == "draw":
            return "Draw"
        return val

    @staticmethod
    def _extract_line_point(value: str) -> Optional[float]:
        matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)", value or "")
        if not matches:
            return None
        try:
            return float(matches[-1])
        except Exception:
            return None

    def _aggregate_odds_from_api(self, odds_payload: Optional[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        if not odds_payload:
            return {}

        aggregates: dict[str, dict[str, list[float]]] = {}
        bookmakers = odds_payload.get("bookmakers") or []
        for bookmaker in bookmakers:
            bets = bookmaker.get("bets") or []
            for bet in bets:
                bet_name = bet.get("name") or ""
                values = bet.get("values") or []
                for item in values:
                    raw_outcome = str(item.get("value") or "")
                    market = self._match_market_from_bet_value(bet_name, raw_outcome)
                    if not market:
                        continue

                    odd = self._to_float(item.get("odd"))
                    if odd is None or odd <= 0:
                        continue

                    outcome = self._normalize_outcome_value(raw_outcome)
                    market_dict = aggregates.setdefault(market, {})
                    market_dict.setdefault(outcome, []).append(odd)

        summary: dict[str, list[dict[str, Any]]] = {}
        for market, outcomes in aggregates.items():
            rows: list[dict[str, Any]] = []
            for outcome, odds in outcomes.items():
                if not odds:
                    continue
                rows.append(
                    {
                        "outcome": outcome,
                        "avg_odd": float(np.mean(odds)),
                        "min_odd": float(np.min(odds)),
                        "max_odd": float(np.max(odds)),
                        "bookmakers": len(odds),
                    }
                )
            rows.sort(key=lambda x: x["outcome"])
            summary[market] = rows

        return summary

    def _aggregate_odds_from_db(self, match: Optional[Match]) -> dict[str, list[dict[str, Any]]]:
        if not match or not match.odds:
            return {}

        odds_obj = match.odds[0].to_dict()
        summary: dict[str, list[dict[str, Any]]] = {}
        for market in FilterMarketService.SUPPORTED_MARKETS:
            market_values = odds_obj.get(market)
            if not isinstance(market_values, dict):
                continue

            outcome_buckets: dict[str, list[float]] = {}
            for key, raw_odd in market_values.items():
                odd = self._to_float(raw_odd)
                if odd is None or odd <= 0:
                    continue
                outcome, _, _book = key.rpartition("_")
                outcome = outcome or key
                outcome = self._normalize_outcome_value(outcome)
                outcome_buckets.setdefault(outcome, []).append(odd)

            rows: list[dict[str, Any]] = []
            for outcome, odds in outcome_buckets.items():
                rows.append(
                    {
                        "outcome": outcome,
                        "avg_odd": float(np.mean(odds)),
                        "min_odd": float(np.min(odds)),
                        "max_odd": float(np.max(odds)),
                        "bookmakers": len(odds),
                    }
                )

            rows.sort(key=lambda x: x["outcome"])
            if rows:
                summary[market] = rows

        return summary

    @staticmethod
    def _row_to_outcome_maps(rows: list[dict[str, Any]]) -> dict[str, float]:
        return {
            DashboardService._normalize_text(str(row.get("outcome") or "")): float(row.get("avg_odd") or 0)
            for row in rows
            if row.get("outcome") is not None
        }

    def _line_market_baseline(self, market: str, odds_summary: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        """Baseline della sola linea esatta (Over/Under X) dal mercato base `cards`/`corners`.

        Con entrambi i lati quotati toglie il margine come per gli U/O gol; con un lato solo resta la probabilita'
        grezza del bookmaker, che sovrastima il lato quotato e quindi rende l'edge del modello piu' prudente.
        """
        threshold = market.rsplit("_line_", 1)[1].replace("_", ".")
        wanted = {self._normalize_text(f"Over {threshold}"), self._normalize_text(f"Under {threshold}")}
        rows = [
            row
            for row in odds_summary.get(self._LINE_MARKET_ODDS_COLUMN[market]) or []
            if self._normalize_text(str(row.get("outcome") or "")) in wanted
        ]
        baseline = compute_market_baseline(market=market, odds_rows=rows)
        outcomes = baseline["outcomes"]
        total = baseline["sum_implied_raw"]
        if len(outcomes) == 2 and total > 0:
            for item in outcomes:
                item["fair_probability"] = item["implied_raw"] / total
            baseline.update(is_exclusive=True, overround=total - 1.0, sum_fair_probability=1.0)
        return baseline

    def _pick_and_odd_for_prediction(
        self,
        market: str,
        prediction: int,
        row_context: dict[str, Any],
        odds_summary: dict[str, list[dict[str, Any]]],
    ) -> tuple[str, Optional[float]]:
        # Le linee Cards/Corners (`cards_line_6_5`, ...) non hanno una riga quote propria: le quote stanno sotto
        # il mercato base (`cards`/`corners`), con esiti "Over 6.5" / "Under 6.5".
        rows = odds_summary.get(market) or odds_summary.get(self._LINE_MARKET_ODDS_COLUMN.get(market, market)) or []
        normalized = self._row_to_outcome_maps(rows)

        if market in self._LINE_MARKET_ODDS_COLUMN:
            threshold = market.rsplit("_line_", 1)[1].replace("_", ".")
            pick = f"{'Over' if prediction == 1 else 'Under'} {threshold}"
            # Solo la linea ESATTA: una quota di un'altra linea non e' la quota di questa previsione.
            return pick, normalized.get(self._normalize_text(pick))

        if market.startswith("under_over_"):
            threshold = market.replace("under_over_", "").replace("_", ".")
            pick = f"Over {threshold}" if prediction == 1 else f"Under {threshold}"
            odd = normalized.get(self._normalize_text(pick))
            return pick, odd

        if market == "goal_no_goal":
            pick = "Yes" if prediction == 1 else "No"
            odd = normalized.get(self._normalize_text(pick))
            return ("Goal" if pick == "Yes" else "No Goal"), odd

        if market == "dc":
            # Il modello legacy è P(1X) vs P(2), non 1X vs X2.
            pick = "Home/Draw" if prediction == 1 else "Away"
            odd = normalized.get(self._normalize_text(pick))
            return pick, odd

        if market == "h2h":
            if prediction == 1:
                pick = row_context.get("home") or "Home"
                odd = normalized.get(self._normalize_text("Home"))
            else:
                # Il binario legacy stima Not Home (Draw + Away): non può
                # essere prezzato con la sola quota Away.
                # "Non casa" = pareggio o trasferta: stessa scommessa della doppia chance X2.
                pick = "Non casa"
                dc_rows = odds_summary.get("dc") or []
                odd = self._row_to_outcome_maps(dc_rows).get(self._normalize_text("Draw/Away"))
            return pick, odd

        if market in {"corners", "cards"}:
            target = 9.5 if market == "corners" else 4.5
            wanted_prefix = "over" if prediction == 1 else "under"
            candidates = []
            for r in rows:
                outcome = str(r.get("outcome") or "")
                norm = self._normalize_text(outcome)
                if not norm.startswith(wanted_prefix):
                    continue
                point = self._extract_line_point(outcome)
                if point is None:
                    continue
                candidates.append((abs(point - target), outcome, float(r.get("avg_odd") or 0)))

            if candidates:
                candidates.sort(key=lambda x: x[0])
                _, outcome, odd = candidates[0]
                return outcome, odd

            fallback = "Over" if prediction == 1 else "Under"
            return fallback, None

        return str(prediction), None

    @staticmethod
    def _not_home_baseline_row(fixture_baseline: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Riga baseline per "Non casa" (h2h binario legacy): quota = X2 della doppia chance,
        probabilita' equa = 1 - equa di "Home". None se manca una delle due."""
        markets = fixture_baseline.get("markets") or {}
        home = get_market_outcome_baseline(fixture_baseline, "h2h", "Home")
        x2 = next(
            (
                item
                for item in (markets.get("dc") or {}).get("outcomes") or []
                if DashboardService._normalize_text(str(item.get("outcome") or "")) == "drawaway"
            ),
            None,
        )
        if not home or not x2 or home.get("fair_probability") is None or not x2.get("avg_odd"):
            return None
        return {
            "outcome": "Not Home",
            "avg_odd": x2["avg_odd"],
            "implied_raw": x2.get("implied_raw"),
            "fair_probability": 1.0 - float(home["fair_probability"]),
            "bookmakers": x2.get("bookmakers", 0),
        }

    @staticmethod
    def _baseline_outcome_for_prediction(market: str, prediction: int, pick_label: str) -> str:
        if market == "h2h":
            return "Home" if prediction == 1 else "Not Home"
        if market == "goal_no_goal":
            return "Yes" if prediction == 1 else "No"
        if market == "dc":
            return "Home/Draw" if prediction == 1 else "Away"
        if market.startswith("under_over_"):
            threshold = market.replace("under_over_", "").replace("_", ".")
            return f"Over {threshold}" if prediction == 1 else f"Under {threshold}"
        return pick_label

    def _build_decision_cards(
        self,
        row_context: dict[str, Any],
        predictions: dict[str, Any],
        odds_summary: dict[str, list[dict[str, Any]]],
        bookmaker_baseline: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for market, payload in predictions.items():
            multiclass_probabilities = payload.get("probabilities") if isinstance(payload, dict) else None
            if market == "1x2" and isinstance(multiclass_probabilities, dict):
                normalized_probabilities = {
                    str(key).upper(): self._to_float(value)
                    for key, value in multiclass_probabilities.items()
                }
                if all(normalized_probabilities.get(key) is not None for key in ("HOME", "DRAW", "AWAY")):
                    outcome_probabilities = {
                        "Home": normalized_probabilities["HOME"],
                        "Draw": normalized_probabilities["DRAW"],
                        "Away": normalized_probabilities["AWAY"],
                    }
                    cards.extend(
                        self._build_multiclass_outcome_cards(
                            decision_market="1x2",
                            pricing_market="h2h",
                            outcome_probabilities=outcome_probabilities,
                            payload=payload,
                            odds_summary=odds_summary,
                            bookmaker_baseline=bookmaker_baseline or {},
                        )
                    )
                    dc_probabilities = {
                        "Home/Draw": outcome_probabilities["Home"] + outcome_probabilities["Draw"],
                        "Draw/Away": outcome_probabilities["Draw"] + outcome_probabilities["Away"],
                        "Home/Away": outcome_probabilities["Home"] + outcome_probabilities["Away"],
                    }
                    cards.extend(
                        self._build_multiclass_outcome_cards(
                            decision_market="dc",
                            pricing_market="dc",
                            outcome_probabilities=dc_probabilities,
                            payload=payload,
                            odds_summary=odds_summary,
                            bookmaker_baseline=bookmaker_baseline or {},
                        )
                    )
                continue
            prediction = int(payload.get("prediction", 0))
            class1_probability = float(payload.get("probability", 0.5))
            predicted_probability = class1_probability if prediction == 1 else (1.0 - class1_probability)

            pick, odd = self._pick_and_odd_for_prediction(
                market=market,
                prediction=prediction,
                row_context=row_context,
                odds_summary=odds_summary,
            )

            baseline_outcome = self._baseline_outcome_for_prediction(
                market=market,
                prediction=prediction,
                pick_label=pick,
            )
            baseline_row = get_market_outcome_baseline(
                fixture_baseline=bookmaker_baseline or {},
                market=market,
                outcome=baseline_outcome,
            )
            if baseline_row is None and market == "h2h" and baseline_outcome == "Not Home":
                baseline_row = self._not_home_baseline_row(bookmaker_baseline or {})
            market_baseline = ((bookmaker_baseline or {}).get("markets") or {}).get(market) or {}
            if baseline_row is None and market in self._LINE_MARKET_ODDS_COLUMN:
                # Linee Cards/Corners: il confronto col bookmaker si fa sulla linea esatta del mercato base
                # (prima cercava `cards_line_X` nella baseline, che non esiste: sempre "SENZA QUOTA").
                market_baseline = self._line_market_baseline(market, odds_summary)
                baseline_row = get_market_outcome_baseline({"markets": {market: market_baseline}}, market, baseline_outcome)

            # BET-01 (Fair Odds Engine): p_market_raw/p_market_fair/fair_odd
            # standard per questo outcome, poi BET-04 (Decision Policy
            # versionata, che riusa compute_prob_edge/EV di BET-02) valuta
            # prob_edge/EV/decisione sullo STESSO outcome (mai un mix quota
            # di un outcome diverso, vedi fix in _pick_and_odd_for_prediction)
            # con soglie che possono variare per mercato/outcome, MAI
            # hardcoded qui (acceptance criteria BET-04).
            fair_odds_outcome = build_fair_odds_outcome(
                market=market,
                outcome=baseline_outcome,
                market_baseline_row=baseline_row,
                p_model=predicted_probability,
            )
            decision = evaluate_decision_from_fair_odds_outcome(fair_odds_outcome)
            value_reason = decision.reason
            low_reliability = False
            if market in self._LINE_MARKET_ODDS_COLUMN and decision.decision == "SENZA QUOTA":
                value_reason = "Linea non quotata dai bookmaker: manca il confronto, la probabilita' resta valida"
                if market == "cards_line_6_5":
                    low_reliability = True
                    value_reason = (
                        "Linea 6.5 non quotata: sullo storico il modello e' meno affidabile "
                        "senza quote, previsione da usare con cautela"
                    )

            # Segnale "Bet Over" (richiesto esplicitamente dall'operatore,
            # 2026-09-08): INDIPENDENTE dal pick sopra e da `decision` - non
            # ne altera il valore, aggiunge solo un campo. Vedi
            # `over_signal_policy.py` per il perche' non e' semplicemente
            # `prediction == 1`. `class1_probability` e' gia' P(Over) per
            # costruzione sui mercati under_over_* (classe 1 = over_X_5,
            # vedi `DIRECT_MARKET_SPECS`), quindi nessuna trasformazione
            # aggiuntiva necessaria qui.
            bet_over_signal = (
                evaluate_over_signal(market=market, p_over=class1_probability)
                if market.startswith("under_over_")
                else None
            )

            cards.append(
                {
                    "market": market,
                    "pick": pick,
                    "outcome": baseline_outcome,
                    "prediction": prediction,
                    "model_name": payload.get("model_name"),
                    "run_id": payload.get("run_id"),
                    "class_1_probability": class1_probability,
                    "predicted_probability": predicted_probability,
                    "bet_over_signal": bet_over_signal,
                    "odd": odd,
                    "market_odd": odd,
                    "bookmaker_implied_raw": fair_odds_outcome.p_market_raw,
                    "bookmaker_fair_probability": fair_odds_outcome.p_market_fair,
                    # MATCH-01 ("fair market"): quota equivalente alla fair
                    # probability del bookmaker, gia' calcolata da BET-01
                    # (`fair_odd = 1/p_market_fair`) e finora NON esposta qui.
                    "fair_odd": fair_odds_outcome.fair_odd,
                    "market_fair_odd": decision.market_fair_odd,
                    "model_void_odd": decision.model_void_odd,
                    "odds_edge_absolute": decision.odds_edge_absolute,
                    "odds_edge_percent": decision.odds_edge_percent,
                    "bookmaker_overround": market_baseline.get("overround"),
                    "bookmakers_count": fair_odds_outcome.bookmakers,
                    "model_minus_fair": decision.prob_edge,
                    "prob_edge": decision.prob_edge,
                    "edge": decision.prob_edge,
                    "ev": decision.ev,
                    "expected_roi_percent": decision.expected_roi_percent,
                    "play_threshold_odd": decision.play_threshold_odd,
                    "min_edge_percent": decision.min_edge_percent,
                    "line": (
                        str(self._extract_line_point(pick))
                        if self._extract_line_point(pick) is not None
                        else None
                    ),
                    "value_label": decision.decision,
                    "value_reason": value_reason,
                    "low_reliability": low_reliability,
                    "policy_version": decision.policy_version,
                    "is_official": False,
                    "settlement_status": None,
                    "pnl": None,
                }
            )

        self._mark_best_cards_by_market(cards)
        cards.sort(key=self._decision_card_sort_key)
        return cards

    def _build_multiclass_outcome_cards(
        self,
        *,
        decision_market: str,
        pricing_market: str,
        outcome_probabilities: dict[str, float],
        payload: dict[str, Any],
        odds_summary: dict[str, list[dict[str, Any]]],
        bookmaker_baseline: dict[str, Any],
    ) -> list[dict[str, Any]]:
        rows = odds_summary.get(pricing_market) or []
        market_baseline = (bookmaker_baseline.get("markets") or {}).get(pricing_market) or {}
        result: list[dict[str, Any]] = []
        for outcome, probability in outcome_probabilities.items():
            odds_row = next(
                (
                    row
                    for row in rows
                    if self._normalize_text(str(row.get("outcome") or "")) == self._normalize_text(outcome)
                ),
                None,
            )
            baseline_row = get_market_outcome_baseline(bookmaker_baseline, pricing_market, outcome)
            odd = self._to_float((odds_row or {}).get("avg_odd"))
            decision = evaluate_decision(
                market=decision_market,
                outcome=outcome,
                p_model=probability,
                p_market_fair=(baseline_row or {}).get("fair_probability"),
                odd=odd,
                samples=int((odds_row or {}).get("bookmakers") or 0),
            )
            result.append(
                {
                    "market": decision_market,
                    "pick": outcome,
                    "outcome": outcome,
                    "line": (odds_row or {}).get("line"),
                    "model_name": payload.get("model_name"),
                    "run_id": payload.get("run_id"),
                    "predicted_probability": probability,
                    "market_odd": odd,
                    "odd": odd,
                    "bookmaker_implied_raw": (baseline_row or {}).get("raw_probability"),
                    "bookmaker_fair_probability": (baseline_row or {}).get("fair_probability"),
                    "market_fair_odd": decision.market_fair_odd,
                    "fair_odd": decision.market_fair_odd,
                    "model_void_odd": decision.model_void_odd,
                    "odds_edge_absolute": decision.odds_edge_absolute,
                    "odds_edge_percent": decision.odds_edge_percent,
                    "prob_edge": decision.prob_edge,
                    "edge": decision.prob_edge,
                    "ev": decision.ev,
                    "expected_roi_percent": decision.expected_roi_percent,
                    "play_threshold_odd": decision.play_threshold_odd,
                    "min_edge_percent": decision.min_edge_percent,
                    "bookmaker_overround": market_baseline.get("overround"),
                    "bookmakers_count": decision.samples,
                    "value_label": decision.decision,
                    "value_reason": decision.reason,
                    "policy_version": decision.policy_version,
                    "is_official": False,
                    "settlement_status": None,
                    "pnl": None,
                }
            )
        return result

    @staticmethod
    def _decision_card_sort_key(card: dict[str, Any]) -> tuple[int, float]:
        label = card.get("value_label")
        metric = (
            card.get("predicted_probability")
            if label == "NO BET"
            else card.get("expected_roi_percent")
        )
        return (
            _DECISION_LABEL_PRIORITY.get(label, 99),
            -(float(metric) if metric is not None else float("-inf")),
        )

    @classmethod
    def _mark_best_cards_by_market(cls, cards: list[dict[str, Any]]) -> None:
        for card in cards:
            card["is_market_best"] = False
        grouped: dict[str, list[dict[str, Any]]] = {}
        for card in cards:
            grouped.setdefault(str(card.get("market") or ""), []).append(card)
        for market_cards in grouped.values():
            if market_cards:
                min(market_cards, key=cls._decision_card_sort_key)["is_market_best"] = True

    @staticmethod
    def _select_best_decision_card(cards: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """MATCH-01: sintesi per la vista lista (Match Center) tra le
        decision_cards gia' calcolate da `_build_decision_cards` (mai un
        nuovo calcolo di edge/EV/decisione): sceglie quella con priorita'
        PLAY > BORDERLINE > NO BET e, a parita', la probabilita' predetta
        piu' alta. `None` se non ci sono card (nessun modello/quota)."""
        if not cards:
            return None
        return min(cards, key=DashboardService._decision_card_sort_key)

    @staticmethod
    def _official_card(row: Any) -> dict[str, Any]:
        settlement = row.settlement_status
        if not row.is_settled:
            official_outcome = "PENDING"
        elif settlement == "settled_win":
            official_outcome = "WON"
        elif settlement == "settled_loss":
            official_outcome = "LOST"
        elif str(settlement or "").startswith("void_"):
            official_outcome = "VOID"
        else:
            official_outcome = str(settlement or "N/D").upper()
        model_void_odd = row.model_void_odd or compute_model_void_odd(row.p_model)
        market_fair_odd = row.market_fair_odd or row.fair_odd
        odds_edge_absolute = row.odds_edge_absolute
        if odds_edge_absolute is None and row.odd is not None and model_void_odd is not None:
            odds_edge_absolute = float(row.odd) - model_void_odd
        odds_edge_percent = row.odds_edge_percent
        if odds_edge_percent is None and row.ev is not None:
            odds_edge_percent = float(row.ev) * 100.0
        expected_roi_percent = row.expected_roi_percent
        if expected_roi_percent is None and row.ev is not None:
            expected_roi_percent = float(row.ev) * 100.0
        return {
            "market": row.market,
            "outcome": row.outcome,
            "line": row.line,
            "pick": row.outcome,
            "predicted_probability": row.p_model,
            "market_odd": row.odd,
            "odd": row.odd,
            "model_void_odd": model_void_odd,
            "market_fair_odd": market_fair_odd,
            "fair_odd": market_fair_odd,
            "odds_edge_absolute": odds_edge_absolute,
            "odds_edge_percent": odds_edge_percent,
            "prob_edge": row.prob_edge,
            "edge": row.prob_edge,
            "ev": row.ev,
            "expected_roi_percent": expected_roi_percent,
            "play_threshold_odd": row.play_threshold_odd,
            "min_edge_percent": row.min_edge_percent,
            "value_label": row.value_label or row.decision,
            "value_reason": row.value_reason or "PLAY ufficiale congelata al momento della cattura",
            "policy_version": row.policy_version,
            "bookmakers_count": row.bookmaker_count,
            "model_name": row.model_name,
            "run_id": row.model_run_id,
            "is_official": True,
            "settlement_status": settlement,
            "official_outcome": official_outcome,
            "pnl": row.pnl,
            "captured_at": row.captured_at.isoformat() if row.captured_at else None,
        }

    def _merge_official_cards(self, cards: list[dict[str, Any]], ledger_rows: list[Any]) -> list[dict[str, Any]]:
        merged = list(cards)
        for ledger_row in ledger_rows:
            official = self._official_card(ledger_row)
            market_key = self._normalize_text(official["market"])
            outcome_key = self._normalize_text(official["outcome"])
            replaced = False
            for index, card in enumerate(merged):
                if (
                    self._normalize_text(str(card.get("market") or "")) == market_key
                    and self._normalize_text(str(card.get("outcome") or card.get("pick") or "")) == outcome_key
                ):
                    merged[index] = official
                    replaced = True
                    break
            if not replaced:
                merged.append(official)
        self._mark_best_cards_by_market(merged)
        merged.sort(key=self._decision_card_sort_key)
        return merged

    def _attach_official_cards(self, rows: list[dict[str, Any]]) -> None:
        fixture_ids = [int(row["fixture_id"]) for row in rows if row.get("fixture_id") is not None]
        try:
            ledger_rows = self.ledger_repo.list_for_fixtures(fixture_ids, cohort="official_paper")
        except (OperationalError, ProgrammingError):
            return
        by_fixture: dict[int, list[Any]] = {}
        for ledger_row in ledger_rows:
            by_fixture.setdefault(int(ledger_row.fixture_id), []).append(ledger_row)
        for row in rows:
            official_rows = by_fixture.get(int(row["fixture_id"])) if row.get("fixture_id") is not None else None
            if not official_rows:
                continue
            row["decision_cards"] = self._merge_official_cards(row.get("decision_cards") or [], official_rows)
            row["best_decision"] = self._select_best_decision_card(row["decision_cards"])

    def _decisions_for_row(
        self,
        row: dict[str, Any],
        predictions: dict[str, Any],
        db_match: Optional[Match],
    ) -> tuple[list[dict[str, Any]], Optional[dict[str, Any]]]:
        """MATCH-01: badge decision/quote/edge/EV anche per le righe di
        LISTA (Match Center), non solo nel dettaglio match. Riusa
        ESATTAMENTE `_build_decision_cards` (mai una logica duplicata),
        calcolato SOLO quando le quote sono gia' disponibili SENZA fetch
        aggiuntive: da `db_match.odds` (relazione ORM gia' caricata da
        `_fetch_matches` con `selectinload`, la stessa query unica gia'
        eseguita per popolare la lista - fix performance esistente). MAI
        una chiamata odds API-Sports per riga: la quota giornaliera e'
        limitata (vedi job history) e centinaia di righe la esaurirebbero
        subito. Se la fixture non e' ancora nel DB locale, resta
        `SENZA QUOTA`: la quota void IA resta calcolabile dalla probabilita'
        e nessuna giocata viene registrata."""
        if not predictions or db_match is None:
            return [], None

        odds_summary = self._aggregate_odds_from_db(db_match)

        bookmaker_baseline = build_fixture_baseline(odds_summary)
        cards = self._build_decision_cards(
            row_context=row,
            predictions=predictions,
            odds_summary=odds_summary,
            bookmaker_baseline=bookmaker_baseline,
        )
        return cards, self._select_best_decision_card(cards)

    @staticmethod
    def _serialize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for event in events:
            time_data = event.get("time") or {}
            elapsed = time_data.get("elapsed")
            extra = time_data.get("extra")

            minute = "-"
            if elapsed is not None:
                minute = f"{elapsed}'"
                if extra is not None:
                    minute = f"{elapsed}+{extra}'"

            rows.append(
                {
                    "minute": minute,
                    "elapsed": elapsed,
                    "team": (event.get("team") or {}).get("name"),
                    "type": event.get("type"),
                    "detail": event.get("detail"),
                    "player": (event.get("player") or {}).get("name"),
                    "assist": (event.get("assist") or {}).get("name"),
                    "comments": event.get("comments"),
                }
            )

        rows.sort(key=lambda x: (x.get("elapsed") is None, x.get("elapsed") or 0))
        return rows

    @staticmethod
    def _extract_scores(match: Match) -> dict[str, Optional[int]]:
        # Punteggio finale (2026-09-10): preferisce SEMPRE `Match.score_home`/
        # `score_away` (popolati dalla risposta 'fixtures', sempre
        # disponibile indipendentemente dalle statistiche dettagliate - vedi
        # `download_match_service.map_base_match`). Fallback su
        # `Statistics.score_ft`/`score_ht` SOLO per righe importate PRIMA di
        # questo fix (gia' a DB con Statistics ma senza i due nuovi campi).
        scores = {"home": match.score_home, "away": match.score_away}
        if scores["home"] is not None and scores["away"] is not None:
            return scores

        stats = match.statistics or []
        if not stats:
            return scores

        by_team = {s.statistics_team_id: s for s in stats}
        home_stat = by_team.get(match.id_team_home)
        away_stat = by_team.get(match.id_team_away)

        if scores["home"] is None and home_stat:
            scores["home"] = home_stat.score_ft if home_stat.score_ft is not None else home_stat.score_ht
        if scores["away"] is None and away_stat:
            scores["away"] = away_stat.score_ft if away_stat.score_ft is not None else away_stat.score_ht

        return scores

    @staticmethod
    def _extract_actual_totals(match: Optional[Match]) -> dict[str, Optional[int]]:
        """Totali finali delle statistiche mostrabili nel Match Center."""
        totals = {
            "yellow_cards": None,
            "red_cards": None,
            "cards": None,
            "corners": None,
            # Per squadra: servono a chiudere corner squadra e handicap corner (dettaglio partita).
            "corners_home": None,
            "corners_away": None,
        }
        if match is None:
            return totals

        stats = match.statistics or []
        by_team = {s.statistics_team_id: s for s in stats}
        home_stat = by_team.get(match.id_team_home)
        away_stat = by_team.get(match.id_team_away)
        if home_stat is None or away_stat is None:
            return totals

        yellow = (home_stat.yellow_cards, away_stat.yellow_cards)
        red = (home_stat.red_cards, away_stat.red_cards)
        corners = (home_stat.corners, away_stat.corners)
        if all(value is not None for value in yellow):
            totals["yellow_cards"] = int(yellow[0]) + int(yellow[1])
        if all(value is not None for value in red):
            totals["red_cards"] = int(red[0]) + int(red[1])
        if totals["yellow_cards"] is not None and totals["red_cards"] is not None:
            totals["cards"] = totals["yellow_cards"] + totals["red_cards"]
        if all(value is not None for value in corners):
            totals["corners"] = int(corners[0]) + int(corners[1])
            totals["corners_home"], totals["corners_away"] = int(corners[0]), int(corners[1])
        return totals

    @staticmethod
    def _score_from_api(fixture: dict[str, Any]) -> dict[str, Optional[int]]:
        goals = fixture.get("goals") or {}
        home = goals.get("home")
        away = goals.get("away")

        def _to_int(value):
            if value is None:
                return None
            try:
                return int(value)
            except Exception:
                return None

        return {"home": _to_int(home), "away": _to_int(away)}

    # Mercati che richiedono le statistiche COMPLETE (corners/yellow_cards/
    # red_cards), mai risolvibili dal solo punteggio finale - vedi
    # `_resolve_final_stat_dicts`/`_annotate_prediction_correctness`.
    _CORRECTNESS_REQUIRES_FULL_STATS = {"corners", "cards"}

    @staticmethod
    def _resolve_final_stat_dicts(match: Optional[Match]) -> tuple[Optional[dict], Optional[dict], bool]:
        """Box-score FINALE per squadra (dict con le stesse chiavi usate da
        `FilterMarketService._label_by_market`: `score_ft`/`corners`/
        `yellow_cards`/`red_cards`/...) da un `Match` ORM gia' caricato, piu'
        un flag `has_full_stats` che dice se il dict e' COMPLETO (da
        `match.statistics`) o "solo punteggio" (da `Match.score_home`/
        `score_away`, 2026-09-10 - sempre disponibili indipendentemente
        dalle statistiche dettagliate, vedi `map_base_match`).

        MAI un dict parziale spacciato per completo: `_label_by_market`
        tratta una chiave ASSENTE come `0`, quindi un dict "solo punteggio"
        letto per corners/cards produrrebbe un esito "0 corner"/"0
        cartellini" FALSO invece di "sconosciuto" - per questo il flag
        esiste, e `_annotate_prediction_correctness` lo usa per escludere
        esplicitamente corners/cards quando `has_full_stats=False`."""
        if match is None:
            return None, None, False

        stats = match.statistics or []
        if stats:
            by_team = {s.statistics_team_id: s for s in stats}
            home_stat = by_team.get(match.id_team_home)
            away_stat = by_team.get(match.id_team_away)

            def required_values(stat: Optional[Statistics]) -> Optional[dict[str, Any]]:
                if stat is None:
                    return None
                # `to_dict()` toccherebbe tutte le colonne deferite da
                # `load_only`, generando una query lazy per riga.
                return {
                    "score_ft": stat.score_ft,
                    "score_ht": stat.score_ht,
                    "corners": stat.corners,
                    "yellow_cards": stat.yellow_cards,
                    "red_cards": stat.red_cards,
                }

            return (
                required_values(home_stat),
                required_values(away_stat),
                True,
            )

        if match.score_home is not None and match.score_away is not None:
            return {"score_ft": match.score_home}, {"score_ft": match.score_away}, False

        return None, None, False

    @classmethod
    def _annotate_prediction_correctness(
        cls,
        predictions: dict[str, dict[str, Any]],
        stat_home: Optional[dict],
        stat_away: Optional[dict],
        has_full_stats: bool = True,
    ) -> None:
        """Aggiunge `"correct": True/False/None` ad ogni entry gia' risolta
        di `predictions`, confrontando la previsione MOSTRATA (post
        proiezione monotona, la stessa che l'utente vede in badge) con
        l'ESITO REALE della partita conclusa (2026-09-10, richiesto
        esplicitamente dall'operatore: "quando una partita e' finita,
        colorami di verde le odds prese e in rosso quelle non prese").

        Riusa SENZA duplicare `resolve_actual_outcome`/
        `_canonical_outcome_for_prediction` (BET-06/backtest, gia'
        validati per il settlement del Prediction Ledger - stessa identica
        logica di confronto, cosi' un "corretto/sbagliato" mostrato in
        Dashboard e un settlement del ledger non possono mai divergere).
        `None` (mai un esito inventato) quando il risultato reale non e'
        determinabile per quel mercato specifico (punteggio/statistiche
        mancanti, mercato non supportato dal confronto, o - quando
        `has_full_stats=False`, dict "solo punteggio" - un mercato come
        corners/cards che richiederebbe le statistiche complete)."""
        for market, entry in predictions.items():
            if not has_full_stats and market in cls._CORRECTNESS_REQUIRES_FULL_STATS:
                entry["correct"] = None
                continue
            actual = resolve_actual_outcome(market=market, stat_home=stat_home, stat_away=stat_away)
            if actual is None:
                entry["correct"] = None
                continue
            try:
                predicted = _canonical_outcome_for_prediction(market=market, prediction=int(entry["prediction"]))
            except (ValueError, KeyError, TypeError):
                entry["correct"] = None
                continue
            # Per la doppia chance l'esito reale e' atomico (Home/Draw/Away),
            # mentre la selezione e' composta (1X/12/X2): il confronto
            # letterale farebbe risultare perso un 1X su un pareggio.
            entry["correct"] = outcome_wins(
                market=market,
                selected_outcome=predicted,
                actual_outcome=actual,
            )

    @staticmethod
    def _passes_search(row: dict[str, Any], search_text: Optional[str]) -> bool:
        if not search_text:
            return True
        search_l = search_text.lower()
        haystack = f"{row.get('home', '')} {row.get('away', '')} {row.get('league', '')}".lower()
        return search_l in haystack

    def _serialize_api_fixture(
        self,
        fixture: dict[str, Any],
        with_predictions: bool,
        markets: list[str],
        db_match: Optional[Match] = None,
        allow_compute: bool = True,
    ) -> Optional[dict[str, Any]]:
        fixture_meta = fixture.get("fixture") or {}
        teams = fixture.get("teams") or {}
        league = fixture.get("league") or {}

        fixture_id = self._fixture_id_from_api(fixture)
        if fixture_id is None:
            return None

        dt_value = self._parse_datetime(fixture_meta.get("date"))
        status = ((fixture_meta.get("status") or {}).get("short") or "NS").upper()
        phase = self._classify_phase(status, dt_value)

        row = {
            "fixture_id": fixture_id,
            "date": self._format_date(dt_value),
            "time": self._format_time(dt_value),
            "datetime": dt_value.isoformat() if dt_value else None,
            "league": league.get("name") or str(league.get("id") or ""),
            "round": league.get("round"),
            "home": ((teams.get("home") or {}).get("name") or "-").strip(),
            "away": ((teams.get("away") or {}).get("name") or "-").strip(),
            "status": status,
            "phase": phase,
            "score": self._score_from_api(fixture),
            "actual_totals": self._extract_actual_totals(db_match),
            "predictions": {},
            # Mercati registrati ma SENZA quote per questa fixture (2026-09-28):
            # mai calcolabili, il frontend li esclude dal badge "In coda"
            # (vedi `_markets_without_odds`) - default vuoto finche' non
            # calcolato, stesso pattern di `predictions`.
            "markets_unavailable": [],
            "markets_missing_reasons": {},
            "data_quality": self._row_data_quality(db_match),
            # MATCH-01: badge decision/edge/EV per la vista lista, vedi
            # `_decisions_for_row` - default vuoto finche' non calcolato.
            "decision_cards": [],
            "best_decision": None,
            "source": "api_sports",
        }

        if with_predictions and markets:
            predictions = self._predict_fixture(
                fixture_id=fixture_id,
                markets=markets,
                db_match=db_match,
                status=status,
                allow_compute=allow_compute,
            )
            if phase == "finished":
                stat_home, stat_away, has_full_stats = self._resolve_final_stat_dicts(db_match)
                self._annotate_prediction_correctness(predictions, stat_home, stat_away, has_full_stats)
            row["predictions"] = predictions
            row["markets_unavailable"] = self._markets_without_odds(db_match, markets, predictions)
            row["markets_missing_reasons"] = self._markets_missing_reasons(db_match, markets, predictions)
            row["decision_cards"], row["best_decision"] = self._decisions_for_row(
                row=row, predictions=predictions, db_match=db_match
            )

        return row

    def _predict_fixture(
        self,
        fixture_id: int,
        markets: list[str],
        db_match: Optional[Match] = None,
        status: Optional[str] = None,
        allow_compute: bool = True,
        force: bool = False,
        preloaded_snapshots: Optional[dict[tuple[int, str], MatchPredictionSnapshot]] = None,
    ) -> dict[str, Any]:
        """Delega la risoluzione della predizione grezza per mercato a
        `PredictionSnapshotService` (2026-09-09: cache persistita su DB,
        `match_prediction_snapshot` - riusa una riga gia' calcolata quando
        possibile invece di ricaricare il modello e rifare l'inferenza ad
        ogni richiesta), poi applica la proiezione di coerenza monotona
        (sempre, sul payload GREZZO risolto - MAI persistita: e' una
        combinazione tra mercati diversi, non una proprieta' del singolo
        modello, va ricalcolata ad ogni lettura mantenendo la cache
        semplice "un mercato alla volta").

        `allow_compute=False` (2026-09-10): vietato qualunque calcolo
        nuovo, serve SOLO cio' che e' gia' salvato - usato dalla vista
        lista per le date storiche (`get_day_matches`), cosi' che scorrere
        lo storico resti SEMPRE veloce, mai "quasi sempre" (vedi
        `PredictionSnapshotService.resolve_predictions`).

        `force=True` (2026-09-10, punto 4/4 di
        `PROMPT_fast_historical_predictions.md`): ricalcolo ESPLICITO e
        manuale, usato SOLO da `recompute_predictions` (bottone "Ricalcola
        previsione" nel dettaglio partita) - MAI dalla vista lista."""
        if not markets:
            return {}

        cache_key = f"{fixture_id}:{','.join(sorted(markets))}:{allow_compute}:{force}"
        cached = self._prediction_cache.get(cache_key)
        if cached is not None:
            return cached

        resolve_kwargs = dict(
            fixture_id=fixture_id,
            markets=markets,
            db_match=db_match,
            status=status,
            allow_compute=allow_compute,
            force=force,
        )
        snapshot_map = preloaded_snapshots
        if snapshot_map is None:
            snapshot_map = getattr(self, "_preloaded_snapshots", None)
        if snapshot_map is not None:
            resolve_kwargs["preloaded_snapshots"] = snapshot_map
        payload = self._snapshot_service.resolve_predictions(**resolve_kwargs)

        self._apply_monotonic_projection(payload)
        self._apply_line_markets_monotonic_projection(payload, CORNERS_LINE_MARKETS, CORNERS_LINES)
        self._apply_line_markets_monotonic_projection(payload, CARDS_LINE_MARKETS, CARDS_LINES)
        self._apply_line_market_signals(payload)
        self._prediction_cache[cache_key] = payload
        return payload

    def _load_1x2_expert(self) -> Optional[Market1x2Expert]:
        """Carica il vero motore multiclasse Home/Draw/Away (`market_1x2.py`,
        gia' usato in produzione da `OfficialPredictionCaptureService` per le
        Catture ufficiali) riusando la cache di `PredictionSnapshotService`
        (`_load_model`, class-level, keyed by model_key) invece di
        `Market1x2Expert.load_production`/`load_expert_estimator`, che fa una
        `bucket_store.get_joblib` di rete ad OGNI chiamata senza cache -
        inaccettabile se richiamato per fixture nel dettaglio match. La sola
        lettura metadati (`registry.get_production`) resta sempre fresca
        (costo trascurabile, stesso principio di `_latest_model_for_market`),
        solo il binario del modello e' cached."""
        try:
            run = self.registry.get_production(market="1x2")
        except Exception:
            return None
        if run is None:
            return None
        model_key = resolve_model_key(run.get("model_path"))
        if not model_key:
            return None
        try:
            estimator = self._snapshot_service._load_model(model_key)
            return Market1x2Expert(
                estimator=estimator,
                feature_names=list(run.get("feature_names") or []),
                run_id=run.get("run_id"),
                stage=run.get("current_stage") or run.get("stage"),
            )
        except Exception:
            return None

    def _apply_true_1x2(self, payload: dict[str, Any], db_match: Optional[Match]) -> None:
        """Aggiunge `predictions["1x2"] = {"probabilities": {HOME/DRAW/AWAY}}`
        con le probabilita' REALI a 3 esiti, accanto (mai in sostituzione,
        vedi `predictions["h2h"]`/`predictions["dc"]`) ai mercati binari
        legacy - il BFF che consuma gia' h2h/dc binari non si rompe.

        SOLO nel dettaglio match (`get_match_detail`, `allow_compute=True`
        per costruzione): mai chiamato dalla lista `/dashboard/day`
        (`allow_compute=False`), che legge SOLO snapshot gia' cache su
        `match_prediction_snapshot` - quella tabella ha solo colonne
        scalari (`prediction`/`probability`), non c'e' posto per 3
        probabilita', quindi qui il risultato non viene MAI persistito e va
        ricalcolato ad ogni lettura (stesso principio di
        `_apply_monotonic_projection`) - costo accettabile per una singola
        fixture, non per centinaia di righe di lista."""
        if db_match is None or "1x2" in payload:
            return
        expert = self._load_1x2_expert()
        if expert is None:
            return
        match_dict = convert_orm_match_to_dict([db_match])[0]
        frame = build_1x2_prediction_frame(match_dict)
        if frame is None or frame.empty:
            return
        X = frame.drop(columns=["market", "id_fixture", "season", "league", "prediction_at"], errors="ignore")
        try:
            probabilities = expert.predict_proba_dict(X)[0]
        except Exception:
            return
        if abs(sum(probabilities.values()) - 1.0) > 1e-6:
            return
        payload["1x2"] = {
            "probabilities": {str(key).upper(): float(value) for key, value in probabilities.items()},
            "model_name": "market_1x2",
            "run_id": expert.run_id,
            # Doppia chance 1X/X2/12 e Draw No Bet dalle STESSE tre probabilita' (coerenti per costruzione).
            "derived": derived_markets_from_probabilities(
                probabilities.get("HOME"), probabilities.get("DRAW"), probabilities.get("AWAY")
            ),
        }

    # Multigol esposti: solo gli intervalli che battono la frequenza storica (2-3 e 2-4 no, `ha_senso=false`).
    GOAL_MARKETS_MULTIGOL_RANGES = ("1-2", "1-3", "3-5")
    GOAL_MARKETS_EXACT_SCORE_TOP = 10

    def _load_goal_market_model(self, market: str) -> Optional[tuple[Any, Optional[str]]]:
        """(estimatore, run_id) della production di `risultato_esatto` / `multigol`
        (profilo `goal_dist_v1`), con la stessa cache del binario di
        `_load_1x2_expert`; None se manca il run o il modello."""
        try:
            run = self.registry.get_production(market=market)
        except Exception:
            return None
        if run is None:
            return None
        model_key = resolve_model_key(run.get("model_path"))
        if not model_key:
            return None
        try:
            return self._snapshot_service._load_model(model_key), run.get("run_id")
        except Exception:
            return None

    def _apply_goal_markets(self, payload: dict[str, Any], db_match: Optional[Match]) -> None:
        """Aggiunge `predictions["risultato_esatto"]` e `predictions["multigol"]`
        (modelli `goal_dist_v1`: due Poisson con Dixon-Coles dalle quote).

        Come `_apply_true_1x2`: SOLO nel dettaglio match, mai nella lista, mai
        persistito. Se manca il modello o la riga di quote (U/O 2,5) la chiave
        non c'e' e nessuna eccezione arriva al client.
        - risultato_esatto: i 10 punteggi piu' probabili ("casa-trasferta") + "ALTRO"
          con il resto (somma 1) e `most_likely`;
        - multigol: P(totale gol nell'intervallo, estremi inclusi) per 1-2, 1-3, 3-5
          (eventi sovrapposti, NON sommano a 1)."""
        if db_match is None or ("risultato_esatto" in payload and "multigol" in payload):
            return
        X = self._goal_market_features(db_match)
        if X is None:
            return
        matrix_source: Optional[tuple[GoalMatrixMarketModel, Optional[str]]] = None
        for market, builder in (
            ("risultato_esatto", self._exact_score_entry),
            ("multigol", self._multigol_entry),
        ):
            if market in payload:
                continue
            try:
                loaded = self._load_goal_market_model(market)
                if loaded is None:
                    continue
                estimator, run_id = loaded
                if matrix_source is None and isinstance(estimator, GoalMatrixMarketModel):
                    matrix_source = (estimator, run_id)
                probs = np.asarray(estimator.predict_proba(X), dtype=float)[0]
                by_class = {str(c): float(p) for c, p in zip(estimator.classes_, probs)}
                entry = builder(by_class, run_id)
            except Exception:
                continue
            if entry is not None:
                payload[market] = entry
        if matrix_source is not None:
            self._apply_goal_matrix_markets(payload, X, *matrix_source)

    @staticmethod
    def _goal_market_features(
        db_match: Match, service: Optional[FilterMarketService] = None
    ) -> Optional[pd.DataFrame]:
        """Riga di feature dei modelli `goal_dist_v1` (quote della partita); None se mancano le quote U/O 2,5.

        Servono solo le quote: le statistiche restano fuori apposta. L'elenco del giorno le carica con
        `load_only` su oggetti gia' staccati dalla sessione, e `convert_orm_match_to_dict` (che le legge tutte)
        fallirebbe in silenzio sulle partite finite."""
        try:
            match_dict = {**db_match.to_dict(), "statistics": [], "odds": [o.to_dict() for o in db_match.odds or []]}
            match_dict["mean_statistics"] = match_dict.get("mean_statistics") or {}
            row = goal_dist_prediction_row(match_dict, service=service)
        except Exception:
            return None
        if not row:
            return None
        X = pd.DataFrame([row]).replace([np.inf, -np.inf], np.nan).fillna(0)
        return X.drop(columns=["market", "id_fixture", "season", "league", "prediction_at"], errors="ignore")

    # Mercati della matrice dei gol che la card dell'elenco mostra (riga in fondo alla card dell'app).
    DAY_LIST_GOAL_MARKETS = ("risultato_esatto", "multigol")

    def _apply_goal_markets_to_rows(self, rows: list[dict[str, Any]], db_by_fixture: dict[int, Match]) -> None:
        """Risultato esatto e multigol anche nell'elenco del giorno, con le stesse voci del dettaglio
        (`_exact_score_entry` / `_multigol_entry`). I due modelli si caricano UNA volta per richiesta e le quote
        sono gia' in memoria (`selectinload` di `_fetch_matches`): nessuna query per riga. Mai persistiti; una
        riga senza quote U/O 2,5 o un modello che fallisce lasciano la chiave fuori, senza errori."""
        builders = {"risultato_esatto": self._exact_score_entry, "multigol": self._multigol_entry}
        models = {m: loaded for m in self.DAY_LIST_GOAL_MARKETS if (loaded := self._load_goal_market_model(m))}
        if not models:
            return
        service = FilterMarketService()
        for row in rows:
            predictions = row.get("predictions")
            db_match = db_by_fixture.get(row.get("fixture_id"))
            if not isinstance(predictions, dict) or db_match is None or all(m in predictions for m in models):
                continue
            X = self._goal_market_features(db_match, service=service)
            if X is None:
                continue
            for market, (estimator, run_id) in models.items():
                if market in predictions:
                    continue
                try:
                    probs = np.asarray(estimator.predict_proba(X), dtype=float)[0]
                    entry = builders[market]({str(c): float(p) for c, p in zip(estimator.classes_, probs)}, run_id)
                except Exception:
                    continue
                if entry is not None:
                    predictions[market] = entry

    @staticmethod
    def _apply_goal_matrix_markets(
        payload: dict[str, Any], X: pd.DataFrame, estimator: GoalMatrixMarketModel, run_id: Optional[str]
    ) -> None:
        """Gol per squadra, handicap -1 e combo dalla STESSA matrice di risultato esatto/multigol
        (`goal_matrix_markets`): coerenti per costruzione, mai persistiti, mai sovrascritti."""
        try:
            mat = np.asarray(estimator.goal_model_.predict_matrix(X), dtype=float)[0]
        except Exception:
            return
        if mat.ndim != 2 or not np.isfinite(mat).all() or abs(float(mat.sum()) - 1.0) > 1e-6:
            return
        for market, probabilities in goal_matrix_markets(mat).items():
            if market not in payload:
                payload[market] = {"probabilities": probabilities, "model_name": "goal_matrix", "run_id": run_id}

    # Modello da cui si legge la matrice dei corner: la production `corners_dist_v1` della prima linea
    # disponibile (le quattro linee hanno la stessa matrice, cambia solo la somma di celle).
    CORNER_MATRIX_SOURCE_MARKETS = ("corners_line_9_5", "corners_line_10_5", "corners_line_8_5", "corners_line_11_5")

    def _load_corner_matrix_model(self) -> Optional[tuple[Any, Optional[str]]]:
        """(estimatore, run_id) della production `corners_dist_v1` di una linea corner; None se nessuna
        linea ha in production un modello a distribuzione (es. un modello corner legacy)."""
        for market in self.CORNER_MATRIX_SOURCE_MARKETS:
            try:
                run = self.registry.get_production(market=market)
                if run is None or feature_set_of_run(run) != FEATURE_SET_CORNERS_DIST:
                    continue
                model_key = resolve_model_key(run.get("model_path"))
                if not model_key:
                    continue
                estimator = self._snapshot_service._load_model(model_key)
            except Exception:
                continue
            if hasattr(estimator, "predict_matrix"):
                return estimator, run.get("run_id")
        return None

    def _apply_corner_markets(self, payload: dict[str, Any], db_match: Optional[Match]) -> None:
        """Corner per squadra e handicap corner (`corner_matrix_markets`) dalla matrice congiunta del
        modello `corners_dist_v1` in production: stessa matrice delle linee `corners_line_*`, quindi
        coerenti per costruzione. Come `_apply_goal_markets`: SOLO nel dettaglio match, mai persistiti,
        mai sovrascritti; se manca il modello o la riga la chiave non c'e' e nessuna eccezione arriva
        al client."""
        if db_match is None:
            return
        loaded = self._load_corner_matrix_model()
        if loaded is None:
            return
        try:
            match_dict = convert_orm_match_to_dict([db_match])[0]
            row = corner_dist_prediction_row(match_dict)
        except Exception:
            return
        if not row:
            return
        X = pd.DataFrame([row]).replace([np.inf, -np.inf], np.nan).fillna(0)
        X = X.drop(columns=["market", "id_fixture", "season", "league", "prediction_at"], errors="ignore")
        self._apply_corner_matrix_markets(payload, X, *loaded)

    @staticmethod
    def _apply_corner_matrix_markets(payload: dict[str, Any], X: pd.DataFrame, estimator: Any, run_id: Optional[str]) -> None:
        try:
            mat = np.asarray(estimator.predict_matrix(X), dtype=float)[0]
        except Exception:
            return
        if mat.ndim != 2 or not np.isfinite(mat).all() or abs(float(mat.sum()) - 1.0) > 1e-6:
            return
        for market, probabilities in corner_matrix_markets(mat).items():
            if market not in payload:
                payload[market] = {"probabilities": probabilities, "model_name": "corner_matrix", "run_id": run_id}

    @classmethod
    def _exact_score_entry(cls, by_class: dict[str, float], run_id: Optional[str]) -> Optional[dict[str, Any]]:
        scores = {k: v for k, v in by_class.items() if k.lower() != "altro"}
        if not scores or abs(sum(by_class.values()) - 1.0) > 1e-6:
            return None
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: cls.GOAL_MARKETS_EXACT_SCORE_TOP]
        probabilities = {k: v for k, v in top}
        probabilities["ALTRO"] = max(0.0, 1.0 - sum(probabilities.values()))
        return {
            "probabilities": probabilities,
            "model_name": "risultato_esatto",
            "run_id": run_id,
            "most_likely": top[0][0],
        }

    @classmethod
    def _multigol_entry(cls, by_class: dict[str, float], run_id: Optional[str]) -> Optional[dict[str, Any]]:
        if any(label not in by_class for label in cls.GOAL_MARKETS_MULTIGOL_RANGES):
            return None
        probabilities = {label: by_class[label] for label in cls.GOAL_MARKETS_MULTIGOL_RANGES}
        if any(not (0.0 <= p <= 1.0) for p in probabilities.values()):
            return None
        return {"probabilities": probabilities, "model_name": "multigol", "run_id": run_id}

    @staticmethod
    def _apply_line_markets_monotonic_projection(payload: dict[str, Any], markets: list[str], lines: tuple[float, ...]) -> None:
        """Come `_apply_monotonic_projection`, generalizzata a Corners/Cards
        a linea configurabile (MARKET-05/06): Over linea_alta implica Over
        linea_bassa (eventi annidati sullo stesso conteggio totale) - stessa
        funzione pura `enforce_monotonic_over_probabilities`, riusata con
        `label_fn` per la convenzione di chiave di questo modulo (il nome
        mercato stesso, es. 'corners_line_8_5', invece di 'over_1_5').
        Applicata SOLO se tutte le linee hanno gia' una predizione in
        `payload` (mai una proiezione parziale)."""
        if not all(market in payload for market in markets):
            return

        def label_fn(line: float) -> str:
            return markets[lines.index(line)]

        probabilities_by_threshold = {market: np.array([payload[market]["probability"]]) for market in markets}
        projected = enforce_monotonic_over_probabilities(probabilities_by_threshold, thresholds=lines, label_fn=label_fn)

        for market in markets:
            p = float(projected[market][0])
            payload[market]["probability"] = p
            payload[market]["prediction"] = int(p >= 0.5)

    @staticmethod
    def _apply_line_market_signals(payload: dict[str, Any]) -> None:
        """Segnale a soglia OTTIMALE per Corners/Cards (vedi
        `line_market_signal_policy.py`, stesso principio di
        `bet_over_signal` per i gol - qui pero' iniettato direttamente nel
        payload GREZZO invece che nella decision card, perche' questi
        mercati non passano ancora per `_build_decision_cards`/il motore
        fair-odds/EV, MAI esteso a quello in questa fase): calcolato SEMPRE
        sulla probabilita' gia' proiettata (coerente tra le linee), non
        quella grezza pre-proiezione."""
        for market in CORNERS_LINE_MARKETS + CARDS_LINE_MARKETS:
            entry = payload.get(market)
            if entry is None:
                continue
            entry["line_market_signal"] = evaluate_line_market_signal(market=market, p_over=entry.get("probability"))

    @staticmethod
    def _apply_monotonic_projection(payload: dict[str, Any]) -> None:
        """Impone P(Over1.5)>=P(Over2.5)>=P(Over3.5)>=P(Over4.5) sulle
        predizioni delle 4 soglie Under/Over per la STESSA fixture
        (`enforce_monotonic_over_probabilities`, gia' validata offline in
        questa sessione: nessun costo, piccolo beneficio). Applicata SOLO
        se tutte e 4 le soglie hanno gia' una predizione in `payload` (mai
        una proiezione parziale) - modifica `payload` in place, sia
        `probability` sia `prediction` (ricalcolato sulla probabilita'
        proiettata, non piu' quella grezza)."""
        if not all(market in payload for market in UNDER_OVER_MARKETS):
            return

        probabilities_by_threshold = {
            market.replace("under_over_", "over_"): np.array([payload[market]["probability"]])
            for market in UNDER_OVER_MARKETS
        }
        projected = enforce_monotonic_over_probabilities(probabilities_by_threshold)

        for market in UNDER_OVER_MARKETS:
            label = market.replace("under_over_", "over_")
            p = float(projected[label][0])
            payload[market]["probability"] = p
            payload[market]["prediction"] = int(p >= 0.5)

    def _serialize_match(
        self,
        match: Match,
        with_predictions: bool,
        markets: list[str],
        allow_compute: bool = True,
    ) -> dict[str, Any]:
        dt_value = self._parse_datetime(match.date_match)
        phase = self._classify_phase(match.status, dt_value)

        row = {
            "fixture_id": match.id_fixture,
            "date": self._format_date(dt_value),
            "time": self._format_time(dt_value),
            "datetime": dt_value.isoformat() if dt_value else None,
            "league": match.title_league or str(match.current_league or ""),
            "round": match.round,
            "home": match.name_home,
            "away": match.name_away,
            "status": match.status,
            "phase": phase,
            "score": self._extract_scores(match),
            "actual_totals": self._extract_actual_totals(match),
            "predictions": {},
            # Mercati registrati ma SENZA quote per questa fixture (2026-09-28):
            # mai calcolabili, il frontend li esclude dal badge "In coda"
            # (vedi `_markets_without_odds`) - default vuoto finche' non
            # calcolato, stesso pattern di `predictions`.
            "markets_unavailable": [],
            "markets_missing_reasons": {},
            "data_quality": self._row_data_quality(match),
            # MATCH-01: badge decision/edge/EV per la vista lista, vedi
            # `_decisions_for_row` - default vuoto finche' non calcolato.
            "decision_cards": [],
            "best_decision": None,
            "source": "db",
        }

        if with_predictions and match.id_fixture:
            predictions = self._predict_fixture(
                fixture_id=match.id_fixture,
                markets=markets,
                db_match=match,
                status=match.status,
                allow_compute=allow_compute,
            )
            if phase == "finished":
                stat_home, stat_away, has_full_stats = self._resolve_final_stat_dicts(match)
                self._annotate_prediction_correctness(predictions, stat_home, stat_away, has_full_stats)
            row["predictions"] = predictions
            row["markets_unavailable"] = self._markets_without_odds(match, markets, predictions)
            row["markets_missing_reasons"] = self._markets_missing_reasons(match, markets, predictions)
            # Riga gia' dal DB locale: `match.odds` e' gia' caricato via
            # `selectinload` dalla query unica di `_fetch_matches` (nessuna
            # nuova query/fetch per calcolare il badge decision).
            row["decision_cards"], row["best_decision"] = self._decisions_for_row(
                row=row, predictions=predictions, db_match=match
            )

        return row

    def _fetch_matches(self, target_date: date, day_margin: int = 0) -> list[Match]:
        """Match del DB rilevanti per `target_date` (giorno esatto di default).

        Fix performance critico: la query precedente NON aveva alcun filtro
        SQL sulla data, quindi caricava l'INTERO storico (47k+ match, con
        selectin di statistics/odds -> centinaia di migliaia di righe) ad
        OGNI richiesta dashboard, impiegando 20-40+ secondi (misurato:
        22.6s in locale, timeout oltre 40s dal container via
        host.docker.internal). `date_match` e' una stringa ISO 8601 con
        offset fisso "+00:00" (es. "2026-09-03T18:00:00+00:00"): un
        confronto lessicografico su range di date (prefisso "YYYY-MM-DD")
        e' equivalente a un confronto temporale e riduce drasticamente le
        righe caricate (da tutto il DB a poche centinaia al massimo). Il
        `day_margin` resta disponibile soltanto per chiamanti diagnostici;
        la Dashboard usa il giorno esatto e non idrata `odds_snapshots`.
        """
        start = (target_date - timedelta(days=day_margin)).isoformat()
        end = (target_date + timedelta(days=day_margin + 1)).isoformat()
        try:
            with SessionLocal() as session:
                rows = (
                    session.query(Match)
                    .options(
                        selectinload(Match.statistics).load_only(
                            Statistics.statistics_team_id,
                            Statistics.score_ft,
                            Statistics.score_ht,
                            Statistics.corners,
                            Statistics.yellow_cards,
                            Statistics.red_cards,
                        ),
                        selectinload(Match.odds),
                        noload(Match.odds_snapshots),
                    )
                    .filter(Match.id_fixture.is_not(None))
                    .filter(Match.date_match >= start)
                    .filter(Match.date_match < end)
                    .all()
                )
            return rows
        except (ProgrammingError, OperationalError):
            # Container avviato senza migrazioni: la dashboard resta disponibile mostrando stato vuoto.
            return []

    def _fetch_db_match_by_fixture(self, fixture_id: int) -> Optional[Match]:
        try:
            with SessionLocal() as session:
                row = (
                    session.query(Match)
                    .options(selectinload(Match.statistics), selectinload(Match.odds))
                    .filter(Match.id_fixture == fixture_id)
                    .first()
                )
            return row
        except (ProgrammingError, OperationalError):
            return None

    def _db_matches_lookup(self, target_date: date) -> dict[int, Match]:
        """MATCH-01: mappa fixture_id -> Match dal DB locale per la finestra
        di `target_date` (`_fetch_matches`, gia' ottimizzata con filtro SQL
        sulla data - fix performance esistente, query UNICA). Riusata per
        arricchire le righe del Match Center (lista giorno/live) con badge
        decision/edge/EV SENZA alcuna nuova fetch odds verso l'API esterna."""
        return {m.id_fixture: m for m in self._fetch_matches(target_date=target_date) if m.id_fixture is not None}

    def _load_snapshot_map(
        self,
        fixture_ids: list[int],
        markets: list[str],
    ) -> dict[tuple[int, str], MatchPredictionSnapshot]:
        """Carica in blocco gli snapshot richiesti dalla vista lista.

        Il wrapper mantiene la Dashboard disponibile anche durante un
        avvio senza migrazioni complete, coerentemente con le altre query
        read-only del servizio.
        """
        if not fixture_ids:
            return {}
        try:
            return self._snapshot_service.repo.get_latest_bulk(fixture_ids, markets=markets)
        except (ProgrammingError, OperationalError):
            return {}

    def get_day_matches(
        self,
        target_date: date,
        limit: int = 300,
        with_predictions: bool = True,
        markets: Optional[list[str]] = None,
        phase: Optional[str] = None,
        search_text: Optional[str] = None,
        force_refresh: bool = False,
    ) -> DashboardDayData:
        model_markets = self._normalize_market_request(markets) or self.registry.list_active_markets()
        rows: list[dict[str, Any]] = []
        seen_fixtures: set[int] = set()

        # Query unica sul DB locale per la finestra di `target_date`,
        # riusata sia per arricchire le righe API (badge decision, MATCH-01)
        # sia per le righe DB-only piu' sotto (nessuna query duplicata).
        db_by_fixture = self._db_matches_lookup(target_date)
        preloaded_snapshots = (
            self._load_snapshot_map(list(db_by_fixture), markets=model_markets)
            if with_predictions and db_by_fixture
            else {}
        )
        self._preloaded_snapshots = preloaded_snapshots

        # `force_refresh` (bottone "Forza aggiornamento" in Dashboard, per i
        # rari casi in cui serve ri-sincronizzare a mano anche una data
        # storica gia' a DB - es. dato importato errato, correzione tardiva
        # del provider) bypassa lo skip DB-first e la cache TTL, MA MAI il
        # guard "quota esaurita" in `_fetch_api_day_fixtures` (nessun
        # bottone puo' forzare una chiamata quando la quota e' al 100%,
        # stessa policy di tutti gli altri bottoni che chiamano API-Sports).
        # La Dashboard e' una vista DB-first: sincronizzazione quote/fixture
        # e ricalcolo fingerprint appartengono ai job. Il provider viene
        # interrogato soltanto dall'azione esplicita "Forza aggiornamento".
        skip_api = not force_refresh

        # La lista non calcola mai modelli o fingerprint: legge lo snapshot
        # bulk preparato dal job. Il dettaglio mantiene il ricalcolo
        # esplicito per la singola fixture.
        allow_compute = False

        if not skip_api:
            for fixture in self._fetch_api_day_fixtures(target_date, force_refresh=force_refresh):
                fixture_id = self._fixture_id_from_api(fixture)
                row = self._serialize_api_fixture(
                    fixture,
                    with_predictions=with_predictions,
                    markets=model_markets,
                    db_match=db_by_fixture.get(fixture_id) if fixture_id is not None else None,
                    allow_compute=allow_compute,
                )
                if not row:
                    continue
                if row.get("date") and row.get("date") != target_date.isoformat():
                    continue
                if phase and row["phase"] != phase:
                    continue
                if not self._passes_search(row, search_text):
                    continue

                rows.append(row)
                seen_fixtures.add(row["fixture_id"])

        for match in db_by_fixture.values():
            dt_value = self._parse_datetime(match.date_match)
            if not dt_value or dt_value.date() != target_date:
                continue
            if match.id_fixture in seen_fixtures:
                continue

            row = self._serialize_match(
                match,
                with_predictions=with_predictions,
                markets=model_markets,
                allow_compute=allow_compute,
            )
            if phase and row["phase"] != phase:
                continue
            if not self._passes_search(row, search_text):
                continue

            rows.append(row)
            if row.get("fixture_id") is not None:
                seen_fixtures.add(row["fixture_id"])

        if with_predictions:
            self._apply_goal_markets_to_rows(rows, db_by_fixture)
        self._attach_official_cards(rows)
        rows.sort(key=lambda x: (x.get("datetime") or "", x.get("league") or "", x.get("home") or ""))
        total_rows = len(rows)
        if limit > 0:
            rows = rows[:limit]

        # La mappa è valida soltanto per questa richiesta/giorno. Evita che
        # un riuso esplicito dell'istanza possa leggere snapshot di un'altra
        # data; gli endpoint FastAPI creano comunque un servizio per request.
        self._preloaded_snapshots = None
        return DashboardDayData(
            date=target_date.isoformat(),
            total=total_rows,
            returned=len(rows),
            model_markets=model_markets,
            rows=rows,
        )

    def get_live_matches(
        self,
        target_date: date,
        limit: int = 40,
        with_predictions: bool = True,
        markets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        model_markets = self._normalize_market_request(markets) or self.registry.list_active_markets()
        day = self.get_day_matches(
            target_date=target_date,
            limit=0,
            with_predictions=with_predictions,
            markets=model_markets,
            phase="live",
        )
        rows = list(day.rows)
        rows.sort(key=lambda x: (x.get("datetime") or "", x.get("league") or "", x.get("home") or ""))
        total_live = len(rows)
        rows = rows[:limit] if limit > 0 else rows

        return {
            "date": target_date.isoformat(),
            "total": total_live,
            "returned": len(rows),
            "model_markets": model_markets,
            "rows": rows,
        }

    def get_overview(self, target_date: date) -> dict[str, Any]:
        # Fix performance (cambio giorno lento): il frontend (DashboardPage)
        # usa SOLO `counts.total/live/to_play` e `model_markets.length` da
        # questa risposta - MAI i valori delle predizioni dentro
        # `day_highlights`/`live_preview`/`counts.with_prediction` (verificato
        # su tutto il frontend). Prima con `with_predictions=True` questo
        # endpoint ricalcolava le predizioni ML per OGNI fixture del giorno
        # (limit=0, nessun limite) in aggiunta a `/dashboard/day`, chiamato in
        # parallelo dallo stesso `loadDashboardData` - un secondo giro
        # IDENTICO e completamente inutilizzato di query DB + inferenza
        # modello per ogni cambio data/ricerca.
        day = self.get_day_matches(target_date=target_date, limit=0, with_predictions=False)
        return self._overview_from_day(day)

    def _overview_from_day(self, day: DashboardDayData) -> dict[str, Any]:
        live_count = 0
        to_play_count = 0
        finished_count = 0
        unknown_count = 0
        with_prediction_count = 0

        model_markets = day.model_markets
        for row in day.rows:
            # `unknown` ha un ramo esplicito (2026-09-15, vedi
            # `_classify_phase`): con il vecchio `else` catch-all una riga
            # non aggiornata veniva conteggiata tra le "finite", cioe' il
            # contatore affermava che avevamo un risultato che non abbiamo.
            if row["phase"] == "live":
                live_count += 1
            elif row["phase"] == "to_play":
                to_play_count += 1
            elif row["phase"] == "finished":
                finished_count += 1
            else:
                unknown_count += 1

            if row.get("predictions"):
                with_prediction_count += 1

        highlights = day.rows[:8]
        live_preview = [row for row in day.rows if row["phase"] == "live"][:8]

        return {
            "date": day.date,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "total": len(day.rows),
                "live": live_count,
                "to_play": to_play_count,
                "finished": finished_count,
                "unknown": unknown_count,
                "with_prediction": with_prediction_count,
            },
            "model_markets": model_markets,
            "live_preview": live_preview,
            "day_highlights": highlights,
        }

    def get_dashboard_bundle(
        self,
        target_date: date,
        limit: int = 400,
        search_text: Optional[str] = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Un solo caricamento DB produce tabella, contatori e preview live."""
        complete_day = self.get_day_matches(
            target_date=target_date,
            limit=0,
            with_predictions=True,
            search_text=search_text,
            force_refresh=force_refresh,
        )
        overview = self._overview_from_day(complete_day)
        live_rows = [row for row in complete_day.rows if row.get("phase") == "live"][:30]
        visible_rows = complete_day.rows[:limit] if limit > 0 else complete_day.rows
        day = DashboardDayData(
            date=complete_day.date,
            total=complete_day.total,
            returned=len(visible_rows),
            model_markets=complete_day.model_markets,
            rows=visible_rows,
        )
        return {
            "overview": overview,
            "live": {
                "date": complete_day.date,
                "total": sum(row.get("phase") == "live" for row in complete_day.rows),
                "returned": len(live_rows),
                "model_markets": complete_day.model_markets,
                "rows": live_rows,
            },
            "day": day.__dict__,
        }

    _DATES_STATE_KEY = "best_models/dashboard_dates_state.json"

    def _first_seen_date(self, today: date) -> date:
        """Data di "nascita" della select date accumulata (TopFilters):
        persistita sul bucket (condiviso tra `api`/`scheduler`, sopravvive
        ai redeploy) la PRIMA volta che questo endpoint viene chiamato, cosi'
        la lista cresce di un giorno alla volta da quel momento in poi
        (richiesta utente: "elenco di date dal giorno 1 ... che man mano
        viene accumulato"), SENZA dipendere da un trigger esterno che popoli
        il Prediction Ledger (usato comunque come fonte aggiuntiva in
        `get_available_dates`: se contiene una data ancora piu' vecchia,
        vince quella)."""
        stored: Optional[date] = None
        try:
            payload = bucket_store.get_json(self._DATES_STATE_KEY, default=None)
            raw = payload.get("first_seen_date") if payload else None
            if raw:
                stored = date.fromisoformat(raw)
        except Exception:
            stored = None

        if stored is None:
            stored = today
            try:
                bucket_store.put_json(self._DATES_STATE_KEY, {"first_seen_date": stored.isoformat()})
            except Exception:
                pass

        return stored

    def get_available_dates(self, today: Optional[date] = None) -> dict[str, Any]:
        """Elenco date selezionabili in UI (TopFilters): dal primo giorno in
        cui questa funzionalita' e' stata usata fino alla finestra futura
        gestita dal Daily Refresh/Prediction Snapshot job. In questo modo la
        select espone anche le date per cui il job salva le predizioni prima
        che l'utente apra la Dashboard. Se il Prediction Ledger contiene una
        prediction precedente, quella data estende il limite storico."""
        today = today or datetime.now(timezone.utc).date()
        start = self._first_seen_date(today)
        future_days = max(0, int(self.cfg.daily_refresh_days_ahead))
        end = today + timedelta(days=future_days)

        earliest_dt = self.ledger_repo.get_earliest_created_date()
        if earliest_dt and earliest_dt.date() < start:
            start = earliest_dt.date()
        if start > today:
            start = today

        span_days = (end - start).days
        dates = [(start + timedelta(days=offset)).isoformat() for offset in range(span_days + 1)]
        dates.reverse()

        return {
            "dates": dates,
            "first_date": dates[-1] if dates else today.isoformat(),
            "last_date": dates[0] if dates else end.isoformat(),
        }

    def get_match_detail(
        self,
        fixture_id: int,
        with_predictions: bool = True,
        markets: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        model_markets = self._normalize_market_request(markets) or self.registry.list_active_markets()

        db_match = self._fetch_db_match_by_fixture(fixture_id)
        phase_hint = (
            self._classify_phase(db_match.status, self._parse_datetime(db_match.date_match))
            if db_match is not None
            else None
        )
        # Il DB locale e' gia' alimentato dai job schedulati (scheduler.py) e
        # per una partita finita o non ancora iniziata i dati non possono
        # essere cambiati dall'ultimo refresh - chiamare comunque l'API
        # esterna ad ogni apertura del dettaglio sprecava latenza di rete e
        # quota per nulla. La API resta l'unica fonte per fixture mai viste
        # dal DB o per partite LIVE (punteggio/minuto cambiano in tempo reale).
        needs_live_fixture = db_match is None or phase_hint == "live"
        api_fixture = self._fetch_api_fixture_detail(fixture_id) if needs_live_fixture else None

        if api_fixture:
            fixture_row = self._serialize_api_fixture(api_fixture, with_predictions=False, markets=[])
        elif db_match:
            fixture_row = self._serialize_match(db_match, with_predictions=False, markets=[])
        else:
            return {
                "fixture": None,
                "timeline": [],
                "odds_summary": {},
                "bookmaker_baseline": {"markets": {}, "generated": False},
                "decision_cards": [],
                "predictions": {},
                "markets_unavailable": [],
                "model_markets": model_markets,
            }

        # Carica in blocco (UNA query) gli snapshot gia' salvati per tutti i
        # mercati di questa fixture, invece di lasciare che `_predict_fixture`
        # -> `resolve_predictions` interroghi il DB mercato per mercato (12
        # query sequenziali per il dettaglio, misurato ~14s sul DB remoto -
        # stessa ottimizzazione gia' in uso da `get_day_matches`).
        preloaded_snapshots = self._load_snapshot_map([fixture_id], markets=model_markets) if with_predictions else {}
        predictions = (
            self._predict_fixture(
                fixture_id=fixture_id,
                markets=model_markets,
                db_match=db_match,
                status=fixture_row.get("status"),
                preloaded_snapshots=preloaded_snapshots,
            )
            if with_predictions
            else {}
        )
        if with_predictions:
            self._apply_true_1x2(predictions, db_match)
            self._apply_goal_markets(predictions, db_match)
            self._apply_corner_markets(predictions, db_match)
        if with_predictions and fixture_row.get("phase") == "finished":
            stat_home, stat_away, has_full_stats = self._resolve_final_stat_dicts(db_match)
            self._annotate_prediction_correctness(predictions, stat_home, stat_away, has_full_stats)
        fixture_row["predictions"] = predictions
        fixture_row["markets_unavailable"] = self._markets_without_odds(db_match, model_markets, predictions)
        fixture_row["markets_missing_reasons"] = self._markets_missing_reasons(db_match, model_markets, predictions)
        fixture_row["data_quality"] = self._row_data_quality(db_match)

        events = self._fetch_api_events(fixture_id, long_ttl=fixture_row.get("phase") == "finished")
        timeline = self._serialize_events(events)

        # Stesso principio "DB-first" delle righe sopra: per una partita non
        # live le quote gia' salvate dai job schedulati sono sufficienti,
        # l'API viene interpellata solo se serve un dato live o se il DB non
        # ne ha ancora salvate.
        odds_summary = {} if needs_live_fixture else self._aggregate_odds_from_db(db_match)
        odds_payload = None
        if needs_live_fixture or not odds_summary:
            odds_payload = self._fetch_api_odds(fixture_id)
            api_odds_summary = self._aggregate_odds_from_api(odds_payload)
            if api_odds_summary:
                odds_summary = api_odds_summary

        bookmaker_baseline = build_fixture_baseline(odds_summary)

        decision_cards = self._build_decision_cards(
            row_context=fixture_row,
            predictions=predictions,
            odds_summary=odds_summary,
            bookmaker_baseline=bookmaker_baseline,
        )
        try:
            official_rows = [
                row
                for row in self.ledger_repo.list_for_fixture(fixture_id)
                if row.cohort == "official_paper"
            ]
        except (OperationalError, ProgrammingError):
            official_rows = []
        decision_cards = self._merge_official_cards(decision_cards, official_rows)

        return {
            "fixture": fixture_row,
            "timeline": timeline,
            "odds_summary": odds_summary,
            "bookmaker_baseline": bookmaker_baseline,
            "decision_cards": decision_cards,
            "predictions": predictions,
            "model_markets": model_markets,
            "odds_updated_at": (odds_payload or {}).get("update") if odds_payload else None,
        }

    def recompute_predictions(self, fixture_id: int, markets: Optional[list[str]] = None) -> dict[str, Any]:
        """Ricalcolo ESPLICITO e manuale di UNA fixture (2026-09-10, punto
        4/4 di `PROMPT_fast_historical_predictions.md` - bottone "Ricalcola
        previsione" nel dettaglio partita): forza
        `PredictionSnapshotService.resolve_predictions` (via `_predict_fixture`,
        `force=True`) a ignorare qualunque riga esistente - anche una
        partita conclusa "congelata" - e a salvare sempre una riga nuova
        per ogni mercato richiesto (o tutti i mercati registrati se
        `markets` non specificato). MAI chiamato in automatico da nessun
        job/vista lista - solo da questa azione utente deliberata."""
        model_markets = self._normalize_market_request(markets) or self.registry.list_active_markets()

        api_fixture = self._fetch_api_fixture_detail(fixture_id)
        db_match = self._fetch_db_match_by_fixture(fixture_id)

        if api_fixture:
            fixture_row = self._serialize_api_fixture(api_fixture, with_predictions=False, markets=[])
        elif db_match:
            fixture_row = self._serialize_match(db_match, with_predictions=False, markets=[])
        else:
            return {"fixture_id": fixture_id, "found": False, "predictions": {}, "model_markets": model_markets}

        predictions = self._predict_fixture(
            fixture_id=fixture_id,
            markets=model_markets,
            db_match=db_match,
            status=fixture_row.get("status"),
            force=True,
        )

        return {
            "fixture_id": fixture_id,
            "found": True,
            "predictions": predictions,
            "model_markets": model_markets,
        }




























