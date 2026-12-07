"""Sonda SportAPI7: verifica i punti aperti della migrazione prima del job vero.

Usa la `RAPIDAPI_KEY` del servizio (su Railway), quindi risponde anche alla domanda
"la chiave e' quella con il piano Pro?". Poche chiamate (tetto `max_requests`),
nessuna scrittura a DB. Controlla:

1. ID dei tornei: la prima stagione di ogni uniqueTournament ha il nome atteso.
2. Partite: gli eventi `next/0` di ogni torneo si abbinano alle nostre partite NS
   per nome delle squadre e orario (unica corrispondenza entro 36 h).
3. Formazione ufficiale di una partita appena giocata di Serie A: campi presenti
   (`shortName`, maglia, data di nascita, ruolo, `missingPlayers`, `confirmed`) e
   quanti `shortName` coincidono con i nomi della formazione API-Sports.
4. Formazioni delle prime partite in arrivo: 404 o presenti, `confirmed`, ore al via.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.player.player_lineup_models import PlayerLineup
from src.service_ia.fotmob.names import names_match, normalize_name
from src.service_ia.model.match import Match
from src.service_ia.sportapi7.client import (
    SportApi7AuthError,
    SportApi7Client,
    SportApi7Error,
    SportApi7QuotaError,
)
from src.service_ia.sportapi7.competitions import BY_LEAGUE, COMPETITIONS, Competition

FINISHED = ("FT", "AET", "PEN")
_FAR = timedelta(hours=36)
_SLOT = timedelta(hours=3)
_RECENT = timedelta(days=14)
_SAMPLES = 5


@dataclass
class Event:
    event_id: int
    home: Optional[str]
    away: Optional[str]
    home_id: Optional[int]
    away_id: Optional[int]
    kickoff: datetime
    status: Optional[str]

    def label(self) -> str:
        return f"{self.home} - {self.away}"


class _Budget(Exception):
    pass


def _utc(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def parse_events(payload: Any) -> list[Event]:
    rows = payload.get("events") if isinstance(payload, dict) else None
    events = []
    for raw in rows if isinstance(rows, list) else []:
        if not isinstance(raw, dict):
            continue
        stamp, event_id = raw.get("startTimestamp"), raw.get("id")
        if not isinstance(stamp, (int, float)) or not isinstance(event_id, int):
            continue
        home, away = raw.get("homeTeam") or {}, raw.get("awayTeam") or {}
        events.append(Event(
            event_id=event_id, home=home.get("name"), away=away.get("name"),
            home_id=home.get("id"), away_id=away.get("id"),
            kickoff=datetime.fromtimestamp(stamp, timezone.utc),
            status=(raw.get("status") or {}).get("type"),
        ))
    return events


def describe_lineup(payload: Any) -> dict[str, Any]:
    """Quali campi ci sono davvero, senza salvare nulla."""
    payload = payload if isinstance(payload, dict) else {}
    return {
        "confirmed": payload.get("confirmed"),
        "home": _describe_side(payload.get("home")),
        "away": _describe_side(payload.get("away")),
    }


def _describe_side(side: Any) -> dict[str, Any]:
    side = side if isinstance(side, dict) else {}
    players = [item for item in side.get("players") or [] if isinstance(item, dict)]
    starters = [item for item in players if not item.get("substitute")]
    info = [item.get("player") or {} for item in players]
    missing = [item for item in side.get("missingPlayers") or [] if isinstance(item, dict)]
    return {
        "formation": side.get("formation"),
        "players": len(players),
        "starters": len(starters),
        "with_short_name": sum(1 for player in info if player.get("shortName")),
        "with_jersey": sum(
            1 for item, player in zip(players, info)
            if item.get("jerseyNumber") or item.get("shirtNumber") or player.get("jerseyNumber")
        ),
        "with_birth": sum(1 for player in info if player.get("dateOfBirthTimestamp")),
        "with_position": sum(1 for item, player in zip(players, info) if item.get("position") or player.get("position")),
        "missing": len(missing),
        "missing_kinds": sorted({f"{item.get('type')}:{item.get('reason')}" for item in missing}),
        "sample": [
            (item.get("player") or {}).get("shortName") or (item.get("player") or {}).get("name")
            for item in starters[:3]
        ],
    }


def _fixtures(session: Session, league_id: int, statuses: tuple[str, ...]) -> list[tuple[Any, datetime]]:
    rows = session.execute(
        select(Match.id_fixture, Match.date_match, Match.name_home, Match.name_away,
               Match.id_team_home, Match.id_team_away)
        .where(Match.league_match == league_id, Match.status.in_(statuses), Match.id_fixture.isnot(None))
    ).all()
    out = []
    for row in rows:
        kickoff = _utc(row.date_match)
        if kickoff is not None:
            out.append((row, kickoff))
    return out


def _hits(event: Event, fixtures: list[tuple[Any, datetime]]) -> list[tuple[Any, datetime]]:
    return [
        (row, kickoff) for row, kickoff in fixtures
        if names_match(event.home, row.name_home) and names_match(event.away, row.name_away)
        and abs(kickoff - event.kickoff) <= _FAR
    ]


def match_report(league_id: int, events: list[Event], fixtures: list[tuple[Any, datetime]]) -> dict[str, Any]:
    """Abbinamento partite come nel job vero: una sola corrispondenza, mai a caso."""
    horizon = max((kickoff for _, kickoff in fixtures), default=None)
    report: dict[str, Any] = {
        "league_id": league_id, "events": len(events), "our_fixtures": len(fixtures),
        "matched": 0, "ambiguous": 0, "unmatched": 0, "one_side": 0, "beyond_our_window": 0,
        "matched_samples": [], "unmatched_samples": [],
    }
    for event in events:
        if horizon is None or event.kickoff > horizon + _SLOT:
            report["beyond_our_window"] += 1
            continue
        hits = _hits(event, fixtures)
        if len(hits) == 1:
            report["matched"] += 1
            row, kickoff = hits[0]
            if len(report["matched_samples"]) < 3:
                report["matched_samples"].append({
                    "sportapi7": event.label(), "ours": f"{row.name_home} - {row.name_away}",
                    "delta_minutes": round((event.kickoff - kickoff).total_seconds() / 60),
                })
            continue
        if hits:
            report["ambiguous"] += 1
            continue
        report["unmatched"] += 1
        slot = [row for row, kickoff in fixtures if abs(kickoff - event.kickoff) <= _SLOT]
        if any(names_match(event.home, row.name_home) or names_match(event.away, row.name_away) for row in slot):
            report["one_side"] += 1
        if len(report["unmatched_samples"]) < _SAMPLES:
            report["unmatched_samples"].append({
                "sportapi7": event.label(), "kickoff": event.kickoff.isoformat(),
                "ours_same_slot": [f"{row.name_home} - {row.name_away}" for row in slot][:4],
            })
    return report


def compare_with_api_sports(session: Session, fixture: Any, payload: Any) -> dict[str, Any]:
    """Quanti giocatori SportAPI7 hanno lo stesso nome della formazione API-Sports della stessa partita."""
    payload = payload if isinstance(payload, dict) else {}
    out: dict[str, Any] = {
        "fixture_id": int(fixture.id_fixture), "players": 0, "api_sports_players": 0,
        "short_exact": 0, "short_normalized": 0, "name_normalized": 0, "none": 0, "none_samples": [],
    }
    for side, team_id in (("home", fixture.id_team_home), ("away", fixture.id_team_away)):
        ours = session.execute(
            select(PlayerLineup.player_name)
            .where(PlayerLineup.fixture_id == int(fixture.id_fixture), PlayerLineup.team_id == team_id)
        ).scalars().all()
        exact = {name for name in ours if name}
        normalized = {normalize_name(name) for name in exact}
        out["api_sports_players"] += len(exact)
        for item in (payload.get(side) or {}).get("players") or []:
            player = (item or {}).get("player") or {}
            short, name = player.get("shortName"), player.get("name")
            out["players"] += 1
            if short and short in exact:
                out["short_exact"] += 1
            elif short and normalize_name(short) in normalized:
                out["short_normalized"] += 1
            elif name and normalize_name(name) in normalized:
                out["name_normalized"] += 1
            else:
                out["none"] += 1
                if len(out["none_samples"]) < 8:
                    out["none_samples"].append(short or name)
    return out


def run_probe(
    session: Session,
    client: Optional[SportApi7Client] = None,
    *,
    now: Optional[datetime] = None,
    max_requests: int = 25,
    upcoming_lineups: int = 3,
    lineup_horizon_hours: int = 48,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    client = client or SportApi7Client()
    report: dict[str, Any] = {
        "requests": 0, "max_requests": max_requests, "fatal": None, "truncated": False, "errors": [],
        "tournaments": [], "matches": [], "official_lineup": None, "upcoming_lineups": [],
    }

    def call(fn, *args, **kwargs):
        if client.requests_made >= max_requests:
            raise _Budget()
        return fn(*args, **kwargs)

    seasons: dict[int, int] = {}
    upcoming: list[tuple[Event, Competition]] = []
    try:
        for comp in COMPETITIONS:
            row = _season_row(comp, _soft(report, call, client.seasons, comp.unique_tournament_id))
            report["tournaments"].append(row)
            if row["season_id"]:
                seasons[comp.league_id] = row["season_id"]

        for comp in COMPETITIONS:
            if comp.league_id not in seasons:
                continue
            payload = _soft(report, call, client.events, comp.unique_tournament_id, seasons[comp.league_id])
            events = [event for event in parse_events(payload) if event.kickoff >= now]
            report["matches"].append(match_report(comp.league_id, events, _fixtures(session, comp.league_id, ("NS",))))
            limit = now + timedelta(hours=lineup_horizon_hours)
            upcoming.extend((event, comp) for event in events if event.kickoff <= limit)

        serie_a = BY_LEAGUE[135]
        if serie_a.league_id in seasons:
            payload = _soft(report, call, client.events, serie_a.unique_tournament_id, seasons[serie_a.league_id],
                            direction="last")
            report["official_lineup"] = _official(session, report, call, client, serie_a, parse_events(payload), now)

        for event, comp in sorted(upcoming, key=lambda pair: pair[0].kickoff)[:upcoming_lineups]:
            payload = _soft(report, call, client.lineups, event.event_id)
            row: dict[str, Any] = {
                "league_id": comp.league_id, "event_id": event.event_id, "match": event.label(),
                "hours_to_kickoff": round((event.kickoff - now).total_seconds() / 3600, 1),
                "found": payload is not None,
            }
            if payload is not None:
                row.update(describe_lineup(payload))
            report["upcoming_lineups"].append(row)
    except _Budget:
        report["truncated"] = True
    except (SportApi7AuthError, SportApi7QuotaError) as exc:
        report["fatal"] = str(exc)
    report["requests"] = client.requests_made
    return report


def _soft(report: dict[str, Any], call, fn, *args, **kwargs) -> Any:
    """Un errore su una chiamata non ferma la sonda; chiave rifiutata e quota esaurita si'."""
    try:
        return call(fn, *args, **kwargs)
    except (SportApi7AuthError, SportApi7QuotaError, _Budget):
        raise
    except SportApi7Error as exc:
        report["errors"].append(str(exc))
        return None


def _season_row(comp: Competition, payload: Any) -> dict[str, Any]:
    seasons = payload.get("seasons") if isinstance(payload, dict) else None
    first = seasons[0] if isinstance(seasons, list) and seasons and isinstance(seasons[0], dict) else {}
    name = first.get("name")
    return {
        "league_id": comp.league_id, "unique_tournament_id": comp.unique_tournament_id,
        "season_id": first.get("id"), "season_name": name, "year": first.get("year"),
        "name_ok": bool(name) and normalize_name(comp.season_keyword) in normalize_name(name),
    }


def _official(session: Session, report: dict[str, Any], call, client: SportApi7Client, comp: Competition,
              events: list[Event], now: datetime) -> Optional[dict[str, Any]]:
    """L'ultima partita finita, preferendo una che abbiamo a DB con la formazione API-Sports."""
    finished = sorted(
        (event for event in events if event.status == "finished" and now - _RECENT <= event.kickoff <= now),
        key=lambda event: event.kickoff, reverse=True,
    )
    if not finished:
        return None
    ours = _fixtures(session, comp.league_id, FINISHED)
    with_lineup = set(session.execute(select(PlayerLineup.fixture_id).distinct()).scalars().all())
    chosen, fixture = finished[0], None
    for event in finished:
        hits = [row for row, _ in _hits(event, ours) if int(row.id_fixture) in with_lineup]
        if len(hits) == 1:
            chosen, fixture = event, hits[0]
            break
    payload = _soft(report, call, client.lineups, chosen.event_id)
    out: dict[str, Any] = {
        "event_id": chosen.event_id, "match": chosen.label(), "kickoff": chosen.kickoff.isoformat(),
        "found": payload is not None,
    }
    if payload is not None:
        out.update(describe_lineup(payload))
        out["vs_api_sports"] = compare_with_api_sports(session, fixture, payload) if fixture is not None else None
    return out
