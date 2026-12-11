"""Statistiche di squadra SportAPI7 delle partite finite (feature dei modelli, es. corner).

Gira dentro il job delle formazioni (`run_sportapi7_predicted_lineups`), con un tetto suo di chiamate:
1. partite finite delle ultime `lookback_days` nelle `STATS_COMPETITIONS` senza statistiche salvate;
2. abbinamento a SportAPI7 come per le formazioni (`match_events`), con le pagine degli eventi passati
   del torneo, solo per le leghe che hanno partite da abbinare;
3. `event/{id}/statistics` per ogni partita abbinata: si salvano solo le chiavi di `STAT_KEYS`.

Una partita senza statistiche (404 o risposta vuota) si salva con `home`/`away` vuoti: non si richiede
piu'. Ogni risposta, 404 compreso, consuma quota.
"""

from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.service_ia.model.match import Match
from src.service_ia.sportapi7.client import (
    SportApi7AuthError,
    SportApi7Client,
    SportApi7Error,
    SportApi7QuotaError,
    SportApi7ReserveError,
)
from src.service_ia.sportapi7.competitions import STATS_COMPETITIONS
from src.service_ia.sportapi7.mapping import match_events
from src.service_ia.sportapi7.models import (
    SportApi7MatchMap,
    SportApi7MatchStats,
    SportApi7TeamMap,
)
from src.service_ia.sportapi7.parse import parse_events

logger = logging.getLogger(__name__)

FINISHED = ("FT", "AET", "PEN")
# Statistiche gia' scaricate (backfill del 2026-12-11, 14 competizioni, stagioni 2025/26 e 2026/27): caricate
# una volta da qui invece di richiederle di nuovo alla API (~5.500 chiamate risparmiate).
SEED_PATH = Path(__file__).with_name("data") / "match_stats_seed.jsonl.gz"
LOOKBACK_DAYS = 75
MAX_REQUESTS_PER_RUN = 120
MAX_EVENT_PAGES = 4
SETTLE_DELAY = timedelta(hours=3)  # statistiche complete qualche ora dopo il fischio finale

# Chiave SportAPI7 -> nome breve salvato. Periodo intero (`ALL`) salvo dove indicato.
STAT_KEYS = {
    "expectedGoals": "xg", "bigChanceCreated": "bigch", "totalShotsOnGoal": "shots", "shotsOnGoal": "sot",
    "totalShotsInsideBox": "shots_box", "touchesInOppBox": "box_touch", "finalThirdEntries": "final3",
    "cornerKicks": "corners", "fouls": "fouls", "yellowCards": "yellow", "ballPossession": "poss",
    "expectedGoalsOnTarget": "xgot", "freeKicks": "freekicks", "blockedScoringAttempt": "blocked",
    "goalkeeperSaves": "saves",
}
TOTAL_KEYS = {"accurateCross": "cross", "accurateLongBalls": "longball"}  # tentativi, non riusciti
FIRST_HALF_KEYS = {"expectedGoals": "xg_1h", "cornerKicks": "corners_1h", "totalShotsOnGoal": "shots_1h"}


class _Budget(Exception):
    pass


def parse_match_statistics(payload: Any) -> dict[str, dict[str, float]]:
    """{"home": {...}, "away": {...}} con i soli nomi brevi; vuoti se il payload non ha statistiche."""
    out: dict[str, dict[str, float]] = {"home": {}, "away": {}}
    periods = payload.get("statistics") if isinstance(payload, dict) else None
    for period in periods if isinstance(periods, list) else []:
        if not isinstance(period, dict):
            continue
        name = period.get("period")
        wanted = STAT_KEYS if name == "ALL" else FIRST_HALF_KEYS if name == "1ST" else {}
        for group in period.get("groups") or []:
            for item in (group or {}).get("statisticsItems") or []:
                key = (item or {}).get("key")
                for side in ("home", "away"):
                    if key in wanted:
                        _put(out[side], wanted[key], item.get(f"{side}Value"))
                    if name == "ALL" and key in TOTAL_KEYS:
                        _put(out[side], TOTAL_KEYS[key], item.get(f"{side}Total", item.get(f"{side}Value")))
    return out


def _put(target: dict[str, float], name: str, value: Any) -> None:
    if name not in target and isinstance(value, (int, float)) and not isinstance(value, bool):
        target[name] = float(value)


def _events_since(client: SportApi7Client, tournament: int, season: int, since: datetime, max_requests: int) -> list:
    events: list = []
    for page in range(MAX_EVENT_PAGES):
        if client.requests_made >= max_requests:
            raise _Budget()
        payload = client.events(tournament, season, direction="last", page=page)
        batch = parse_events(payload)
        events.extend(batch)
        if not batch or not (payload or {}).get("hasNextPage") or min(e.kickoff for e in batch) < since:
            break
    return events


def seed_match_stats(session: Session, *, now: datetime, path: Path = SEED_PATH) -> int:
    """Inserisce le statistiche del file che mancano a DB (per partita o per evento). Idempotente, 0 chiamate."""
    if not path.exists():
        return 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    have_fixtures = set(session.execute(select(SportApi7MatchStats.fixture_id)).scalars())
    have_events = set(session.execute(select(SportApi7MatchStats.event_id)).scalars())
    added = 0
    for row in rows:
        fixture_id, event_id = int(row["f"]), int(row["e"])
        if fixture_id in have_fixtures or event_id in have_events:
            continue
        session.add(SportApi7MatchStats(event_id=event_id, fixture_id=fixture_id, home=row["h"] or {},
                                        away=row["a"] or {}, fetched_at=now))
        have_fixtures.add(fixture_id)
        have_events.add(event_id)
        added += 1
    if added:
        session.commit()
    return added


def sync_match_stats(
    session: Session,
    client: Optional[SportApi7Client] = None,
    *,
    now: datetime,
    lookback_days: int = LOOKBACK_DAYS,
    max_requests: int = MAX_REQUESTS_PER_RUN,
    seed_path: Optional[Path] = SEED_PATH,
) -> dict[str, Any]:
    from src.service_ia.sportapi7.sync import _season_id

    client = client or SportApi7Client()
    report: dict[str, Any] = {"fixtures": 0, "mapped": 0, "team_links_learned": 0, "saved": 0, "empty": 0,
                              "truncated": False, "errors": [], "requests": 0, "quota_remaining": None, "seeded": 0}
    try:
        report["seeded"] = seed_match_stats(session, now=now, path=seed_path) if seed_path else 0
    except Exception as exc:  # il file e' un aiuto: senza, il job scarica come sempre
        session.rollback()
        report["errors"].append({"message": f"seed: {exc}"})
    since = now - timedelta(days=lookback_days)
    comps = {comp.league_id: comp for comp in STATS_COMPETITIONS}
    done = select(SportApi7MatchStats.fixture_id)
    rows = session.execute(
        select(Match.id_fixture, Match.league_match, Match.id_team_home, Match.id_team_away, Match.name_home,
               Match.name_away, Match.date_match)
        .where(Match.status.in_(FINISHED), Match.league_match.in_(list(comps)), Match.id_fixture.isnot(None),
               Match.date_match >= since.isoformat(), Match.date_match <= (now - SETTLE_DELAY).isoformat(),
               Match.id_fixture.not_in(done))
    ).all()
    report["fixtures"] = len(rows)
    if not rows:
        return report
    ids = [int(r.id_fixture) for r in rows]
    maps = {int(m.fixture_id): int(m.event_id) for m in session.execute(
        select(SportApi7MatchMap).where(SportApi7MatchMap.fixture_id.in_(ids))).scalars()}
    team_map = {int(t.sportapi7_team_id): int(t.team_id) for t in session.execute(select(SportApi7TeamMap)).scalars()}
    try:
        by_league: dict[int, list] = {}
        for r in rows:
            if int(r.id_fixture) not in maps:
                by_league.setdefault(int(r.league_match), []).append((r, datetime.fromisoformat(r.date_match)))
        for league, items in by_league.items():
            comp = comps[league]
            try:
                if client.requests_made >= max_requests:
                    raise _Budget()
                season = _season_id(session, client, comp, now)
                if season is None:
                    report["errors"].append({"league_id": league, "message": "stagione_non_trovata"})
                    continue
                events = _events_since(client, comp.unique_tournament_id, season, since, max_requests)
            except SportApi7Error as exc:
                if isinstance(exc, (SportApi7AuthError, SportApi7QuotaError)):
                    raise
                report["errors"].append({"league_id": league, "message": str(exc)})
                continue
            found, learned = match_events(items, [e for e in events if e.status == "finished"], team_map)
            for link in learned:
                session.merge(SportApi7TeamMap(sportapi7_team_id=link.sportapi7_team_id, team_id=link.team_id,
                                               sportapi7_name=link.name, method=link.method, mapped_at=now))
            for fixture_id, (event, method) in found.items():
                session.merge(SportApi7MatchMap(fixture_id=fixture_id, event_id=event.event_id, method=method,
                                                mapped_at=now))
                maps[fixture_id] = event.event_id
            session.commit()
            report["mapped"] += len(found)
            report["team_links_learned"] += len(learned)
        for fixture_id in ids:
            event_id = maps.get(fixture_id)
            if event_id is None:
                continue
            if client.requests_made >= max_requests:
                raise _Budget()
            try:
                parsed = parse_match_statistics(client.statistics(event_id))
            except SportApi7Error as exc:
                if isinstance(exc, (SportApi7AuthError, SportApi7QuotaError)):
                    raise
                report["errors"].append({"fixture_id": fixture_id, "message": str(exc)})
                continue
            session.merge(SportApi7MatchStats(event_id=event_id, fixture_id=fixture_id, home=parsed["home"],
                                              away=parsed["away"], fetched_at=now))
            session.commit()
            report["saved" if parsed["home"] else "empty"] += 1
    except _Budget:
        report["truncated"] = True
    except SportApi7ReserveError:  # quota scesa alla riserva dell'altro progetto
        report["truncated"] = True
        report["stopped_for_reserve"] = True
    except (SportApi7AuthError, SportApi7QuotaError) as exc:
        report["errors"].append({"message": str(exc)})
    report["requests"] = client.requests_made
    report["quota_remaining"] = client.quota_remaining
    return report
