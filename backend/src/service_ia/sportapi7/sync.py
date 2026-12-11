"""Job delle formazioni probabili SportAPI7 (ha sostituito FotMob).

Per ogni partita NS delle prossime `horizon_hours` nelle leghe delle predizioni giocatori:
1. abbina la partita SportAPI7 (squadre imparate, nomi, eliminazione: vedi `mapping`), un elenco eventi
   per torneo e solo se serve;
2. scarica la formazione (`event/{id}/lineups`), probabile o ufficiale secondo `confirmed`;
3. abbina i giocatori: collegamento salvato, poi `shortName`, poi nome completo (predicted_lineups.roster);
   un abbinamento nuovo e univoco viene salvato in `player_provider_link` (provider `sportapi7`);
4. valida e salva lo snapshot (`provider = "sportapi7"`); se la probabile e' validata calcola le predizioni
   iniziali di marcatori e ammoniti con i modelli in production.

Ogni risposta, 404 compreso, consuma quota: tetto `max_requests` per giro. Una partita con formazione
ufficiale non si richiede piu'; una probabile si aggiorna dopo `refresh_hours`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.service_ia.predicted_lineups.roster import PlayerMap, TeamRoster, map_player, position_for
from src.service_ia.predicted_lineups.models import LineupPlayer, LineupSnapshot
from src.service_ia.predicted_lineups.parsed import ParsedLineup, ParsedPlayer
from src.service_ia.predicted_lineups.predict import apply_predictions_batch
from src.service_ia.predicted_lineups.store import load_bundles, lineup_hash, player_row, refresh_identities, team_roster, starter_rows, utc
from src.service_ia.predicted_lineups.validate import assess
from src.service_ia.model.match import Match
from src.service_ia.scorer.prediction_service import SCORER_LEAGUES
from src.service_ia.sportapi7.client import (
    SportApi7AuthError,
    SportApi7Client,
    SportApi7Error,
    SportApi7QuotaError,
    SportApi7ReserveError,
)
from src.service_ia.sportapi7.competitions import BY_LEAGUE, Competition
from src.service_ia.sportapi7.mapping import match_events
from src.service_ia.sportapi7.models import SportApi7MatchMap, SportApi7Season, SportApi7TeamMap
from src.service_ia.sportapi7.parse import compact_payload, parse_events, parse_lineup

logger = logging.getLogger(__name__)

PROVIDER = "sportapi7"
SEASON_TTL = timedelta(days=7)


class _Budget(Exception):
    pass


def _season_id(session: Session, client: SportApi7Client, comp: Competition, now: datetime) -> Optional[int]:
    row = session.get(SportApi7Season, comp.unique_tournament_id)
    checked = utc(row.checked_at) if row is not None else None
    if row is not None and checked is not None and checked >= now - SEASON_TTL:
        return int(row.season_id)
    payload = client.seasons(comp.unique_tournament_id)
    seasons = payload.get("seasons") if isinstance(payload, dict) else None
    first = seasons[0] if isinstance(seasons, list) and seasons and isinstance(seasons[0], dict) else {}
    if not isinstance(first.get("id"), int):
        return int(row.season_id) if row is not None else None
    session.merge(SportApi7Season(unique_tournament_id=comp.unique_tournament_id, season_id=first["id"],
                                  season_name=first.get("name"), checked_at=now))
    session.commit()
    return int(first["id"])


def _fresh(session: Session, fixture_id: int, now: datetime, refresh_hours: int) -> bool:
    latest = session.execute(
        select(LineupSnapshot)
        .where(LineupSnapshot.fixture_id == fixture_id, LineupSnapshot.provider == PROVIDER)
        .order_by(LineupSnapshot.fetched_at.desc())
    ).scalars().first()
    if latest is None:
        return False
    if latest.lineup_type == "confirmed":
        return True
    fetched = utc(latest.fetched_at)
    return fetched is not None and fetched >= now - timedelta(hours=refresh_hours)


def map_lineup_player(session: Session, player: ParsedPlayer, team_id: int, roster: TeamRoster) -> PlayerMap:
    """Collegamento salvato, poi `shortName` ("L. Martinez", come API-Sports), poi nome completo."""
    from src.service_ia.players import identity

    try:
        saved = identity.api_id_for(session, PROVIDER, player.provider_id)
    except Exception:  # noqa: BLE001 - l'anagrafica non deve mai bloccare il job
        logger.exception("SportAPI7: lettura anagrafica fallita per %s", player.provider_id)
        saved = None
    if saved is not None:
        return PlayerMap(saved, "saved_link", position_for(roster, saved), None)
    mapped: Optional[PlayerMap] = None
    for name in dict.fromkeys(item for item in (player.short_name, player.name) if item):
        attempt = map_player(name, team_id, roster)
        if attempt.api_player_id is not None:
            mapped = attempt
            break
        mapped = mapped or attempt
    mapped = mapped or map_player(None, team_id, roster)
    if mapped.api_player_id is not None and player.provider_id is not None and mapped.warning != "roster_conflict":
        try:
            identity.link_to_api(session, provider=PROVIDER, provider_id=player.provider_id, name=player.name,
                                 api_player_id=int(mapped.api_player_id), method=mapped.method or "exact_name",
                                 source="sportapi7_sync")
        except Exception:  # noqa: BLE001
            logger.exception("SportAPI7: collegamento non salvato per %s", player.provider_id)
    return mapped


def _store_players(session: Session, snapshot_id: int, lineup: ParsedLineup, home_maps, away_maps,
                   home_team_id: int, away_team_id: int, roster: TeamRoster) -> None:
    for side, team, maps, team_id in (
        ("home", lineup.home, home_maps, home_team_id),
        ("away", lineup.away, away_maps, away_team_id),
    ):
        for player, mapped in zip(team.starters, maps):
            session.add(player_row(snapshot_id, side, "starter", player, team_id, mapped))
        for player in team.unavailable:
            mapped = map_lineup_player(session, player, team_id, roster)
            session.add(player_row(snapshot_id, side, "unavailable", player, team_id, mapped))
        for player in team.bench:
            session.add(player_row(snapshot_id, side, "bench", player, team_id, None))


def _map_matches(session: Session, client: SportApi7Client, upcoming: list[tuple[Any, datetime]], now: datetime,
                 max_requests: int, report: dict[str, Any]) -> dict[int, SportApi7MatchMap]:
    """Partite abbinate (salvate o nuove). Un elenco eventi per torneo, solo se c'e' qualcosa da abbinare."""
    ids = [int(row.id_fixture) for row, _ in upcoming]
    maps = {int(item.fixture_id): item for item in session.execute(
        select(SportApi7MatchMap).where(SportApi7MatchMap.fixture_id.in_(ids or [0]))).scalars()}
    team_map = {int(item.sportapi7_team_id): int(item.team_id)
                for item in session.execute(select(SportApi7TeamMap)).scalars()}
    by_league: dict[int, list[tuple[Any, datetime]]] = {}
    for row, kickoff in upcoming:
        saved = maps.get(int(row.id_fixture))
        if saved is None or saved.method != "teams_and_kickoff":
            by_league.setdefault(int(row.league_match), []).append((row, kickoff))
    for league, items in by_league.items():
        comp = BY_LEAGUE.get(league)
        if comp is None:
            continue
        try:
            if client.requests_made >= max_requests:
                raise _Budget()
            season = _season_id(session, client, comp, now)
            if season is None:
                report["errors"].append({"league_id": league, "message": "stagione_non_trovata"})
                continue
            if client.requests_made >= max_requests:
                raise _Budget()
            events = parse_events(client.events(comp.unique_tournament_id, season))
        except (SportApi7AuthError, SportApi7QuotaError, _Budget):
            raise
        except SportApi7Error as exc:
            logger.warning("SportAPI7 lega=%s errore=%s", league, exc)
            report["errors"].append({"league_id": league, "message": str(exc)})
            continue
        found, learned = match_events(items, events, team_map)
        for link in learned:
            session.merge(SportApi7TeamMap(sportapi7_team_id=link.sportapi7_team_id, team_id=link.team_id,
                                           sportapi7_name=link.name, method=link.method, mapped_at=now))
        for fixture_id, (event, method) in found.items():
            maps[fixture_id] = session.merge(SportApi7MatchMap(fixture_id=fixture_id, event_id=event.event_id,
                                                               method=method, mapped_at=now))
        session.commit()
        report["team_links_learned"] += len(learned)
    return maps


def sync_predicted_lineups(
    session: Session,
    client: Optional[SportApi7Client] = None,
    *,
    now: Optional[datetime] = None,
    horizon_hours: int = 36,
    max_requests: int = 80,
    refresh_hours: int = 6,
    leagues: Optional[list[int]] = None,
    scorer_bundle: Optional[dict] = None,
    cards_bundle: Optional[dict] = None,
    load_models: bool = True,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    client = client or SportApi7Client()
    leagues = list(leagues or SCORER_LEAGUES)
    if load_models and scorer_bundle is None and cards_bundle is None:
        scorer_bundle, cards_bundle = load_bundles()

    rows = session.execute(
        select(Match.id_fixture, Match.date_match, Match.league_match, Match.season,
               Match.id_team_home, Match.id_team_away, Match.name_home, Match.name_away)
        .where(Match.status == "NS", Match.league_match.in_(leagues), Match.id_fixture.isnot(None))
    ).all()
    window_end = now + timedelta(hours=horizon_hours)
    upcoming = sorted(
        ((row, kickoff) for row in rows if (kickoff := utc(row.date_match)) is not None and now <= kickoff <= window_end),
        key=lambda pair: pair[1],
    )
    report: dict[str, Any] = {
        "identity": refresh_identities(session, now),
        "fixtures": len(upcoming), "mapped": 0, "unmatched": 0, "team_links_learned": 0, "snapshots": 0,
        "skipped_fresh": 0, "predicted_scorers": 0, "predicted_cards": 0,
        "validated": 0, "partially_validated": 0, "unverified": 0, "rejected": 0,
        "no_lineup": 0, "truncated": False, "errors": [],
    }
    team_of: dict[int, int] = {}
    pending: list[dict[str, Any]] = []  # partite da prevedere: storico e feature si calcolano una volta a fine giro
    try:
        maps = _map_matches(session, client, upcoming, now, max_requests, report)
        team_of = {int(item.team_id): int(item.sportapi7_team_id)
                   for item in session.execute(select(SportApi7TeamMap)).scalars()}
        for row, kickoff in upcoming:
            fixture_id = int(row.id_fixture)
            mapped = maps.get(fixture_id)
            if mapped is None:
                report["unmatched"] += 1
                continue
            report["mapped"] += 1
            if _fresh(session, fixture_id, now, refresh_hours):
                report["skipped_fresh"] += 1
                continue
            if client.requests_made >= max_requests:
                raise _Budget()
            try:
                _one_fixture(session, client, row, mapped, team_of, now, report, pending)
            except (SportApi7AuthError, SportApi7QuotaError):
                raise
            except SportApi7Error as exc:
                logger.warning("SportAPI7 fixture=%s errore=%s", fixture_id, exc)
                report["errors"].append({"fixture_id": fixture_id, "message": str(exc)})
            except Exception as exc:  # noqa: BLE001 - una partita non blocca il giro
                logger.exception("SportAPI7 fixture=%s", fixture_id)
                session.rollback()
                report["errors"].append({"fixture_id": fixture_id, "message": type(exc).__name__})
    except _Budget:
        report["truncated"] = True
    except SportApi7ReserveError:  # quota scesa alla riserva dell'altro progetto: stop, previsioni comunque
        report["truncated"] = True
        report["stopped_for_reserve"] = True
    _predict_pending(session, pending, now, report, scorer_bundle, cards_bundle)
    report["requests"] = client.requests_made
    report["quota_remaining"] = client.quota_remaining
    return report


def _one_fixture(session: Session, client: SportApi7Client, row: Any, mapped: SportApi7MatchMap,
                 team_of: dict[int, int], now: datetime, report: dict[str, Any],
                 pending: list[dict[str, Any]]) -> None:
    fixture_id, home_id, away_id = int(row.id_fixture), int(row.id_team_home), int(row.id_team_away)
    expected_home, expected_away = team_of.get(home_id), team_of.get(away_id)
    raw = client.lineups(int(mapped.event_id))
    parsed = parse_lineup(raw, home_team_id=expected_home, away_team_id=expected_away,
                          home_name=row.name_home, away_name=row.name_away)
    if parsed is None:
        report["no_lineup"] += 1
        session.add(LineupSnapshot(
            fixture_id=fixture_id, provider_match_id=int(mapped.event_id), provider=PROVIDER, lineup_type="unknown",
            fetched_at=now, reliability="rejected", warnings=["formazione_assente"], content_hash="missing",
            starter_count=0, mapped_starters=0, payload={}, home_team_id=home_id, away_team_id=away_id,
        ))
        session.commit()
        report["snapshots"] += 1
        report["rejected"] += 1
        return

    roster = team_roster(session, [home_id, away_id])
    home_maps = [map_lineup_player(session, player, home_id, roster) for player in parsed.home.starters]
    away_maps = [map_lineup_player(session, player, away_id, roster) for player in parsed.away.starters]
    assessment = assess(parsed, home_maps, away_maps, match_method=mapped.method, roster_checked=roster.has_rows)
    # La squadra scritta sui giocatori deve essere quella imparata per la nostra partita.
    if (expected_home is not None and parsed.home.provider_id != expected_home) or (
            expected_away is not None and parsed.away.provider_id != expected_away):
        assessment.reliability = "rejected"
        assessment.warnings = ["identita_partita", *assessment.warnings]
        session.query(SportApi7MatchMap).filter_by(fixture_id=fixture_id).delete()
    snapshot = LineupSnapshot(
        fixture_id=fixture_id, provider_match_id=int(mapped.event_id), provider=PROVIDER,
        lineup_type=parsed.lineup_type, source=parsed.source, fetched_at=now,
        home_formation=parsed.home.formation, away_formation=parsed.away.formation,
        home_team_provider_id=parsed.home.provider_id, away_team_provider_id=parsed.away.provider_id,
        home_team_id=home_id, away_team_id=away_id, reliability=assessment.reliability,
        warnings=assessment.warnings, content_hash=lineup_hash(parsed), starter_count=assessment.starter_count,
        mapped_starters=assessment.mapped_starters, payload=compact_payload(raw),
    )
    session.add(snapshot)
    session.flush()
    _store_players(session, int(snapshot.id), parsed, home_maps, away_maps, home_id, away_id, roster)
    session.commit()
    report["snapshots"] += 1
    report[assessment.reliability] = report.get(assessment.reliability, 0) + 1

    if assessment.reliability == "validated" and parsed.lineup_type == "predicted":
        starters = starter_rows(parsed.home, home_maps, home_id, row.name_home)
        starters += starter_rows(parsed.away, away_maps, away_id, row.name_away)
        pending.append({
            "fixture_id": fixture_id, "kickoff": row.date_match, "league": int(row.league_match),
            "season": int(row.season or now.year), "home_id": home_id, "away_id": away_id, "starters": starters,
        })


def _predict_pending(session: Session, pending: list[dict[str, Any]], now: datetime, report: dict[str, Any],
                     scorer_bundle: Optional[dict], cards_bundle: Optional[dict]) -> None:
    """Previsioni delle formazioni probabili validate del giro, in un solo calcolo (lo storico dei giocatori e
    le sue feature non dipendono dalla partita: prima si ricostruivano a ogni partita, 1,5-3 minuti l'una)."""
    if not pending:
        return
    try:
        results = apply_predictions_batch(session, pending, scorer_bundle=scorer_bundle, cards_bundle=cards_bundle,
                                          now=now)
    except Exception as exc:  # noqa: BLE001 - le formazioni sono gia' salvate: la previsione si ritenta al giro dopo
        logger.exception("SportAPI7: previsioni delle formazioni probabili non calcolate")
        session.rollback()
        report["errors"].append({"fixture_id": None, "message": type(exc).__name__})
        return
    for predicted in results.values():
        if predicted.get("scorers") == "predicted":
            report["predicted_scorers"] += 1
        if predicted.get("cards") == "predicted":
            report["predicted_cards"] += 1
