"""Lettura delle risposte SportAPI7: eventi di un torneo e formazioni.

La formazione esce in un `ParsedLineup` (predicted_lineups.parsed): ID SportAPI7 in `provider_id`,
`lineup_type` "confirmed" o "predicted" dal campo `confirmed`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from src.service_ia.predicted_lineups.parsed import ParsedLineup, ParsedPlayer, ParsedTeam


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
            home_id=_int(home.get("id")), away_id=_int(away.get("id")),
            kickoff=datetime.fromtimestamp(stamp, timezone.utc),
            status=(raw.get("status") or {}).get("type"),
        ))
    return events


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _player(entry: Any, *, absence: bool = False) -> Optional[ParsedPlayer]:
    if not isinstance(entry, dict):
        return None
    info = entry.get("player") if isinstance(entry.get("player"), dict) else {}
    shirt = entry.get("jerseyNumber") or entry.get("shirtNumber") or info.get("jerseyNumber")
    kind = None
    if absence:
        kind = str(entry.get("type") or "missing")
        if entry.get("reason") is not None:
            kind = f"{kind}:{entry.get('reason')}"
    return ParsedPlayer(
        provider_id=_int(info.get("id")), name=info.get("name"), position_id=None,
        shirt=str(shirt) if shirt not in (None, "") else None, market_value=None,
        unavailability_type=kind, short_name=info.get("shortName"),
    )


def _team(raw: Any, *, team_id: Optional[int], name: Optional[str]) -> ParsedTeam:
    raw = raw if isinstance(raw, dict) else {}
    entries = [item for item in raw.get("players") or [] if isinstance(item, dict)]
    # L'ID squadra scritto sui giocatori conferma la squadra attesa; se manca vale quello dell'evento.
    seen = Counter(_int(item.get("teamId")) for item in entries if _int(item.get("teamId")) is not None)
    team = ParsedTeam(provider_id=seen.most_common(1)[0][0] if seen else team_id, name=name, formation=raw.get("formation"))
    for item in entries:
        player = _player(item)
        if player is not None:
            (team.bench if item.get("substitute") else team.starters).append(player)
    for item in raw.get("missingPlayers") or []:
        player = _player(item, absence=True)
        if player is not None:
            team.unavailable.append(player)
    return team


def parse_lineup(payload: Any, *, home_team_id: Optional[int] = None, away_team_id: Optional[int] = None,
                 home_name: Optional[str] = None, away_name: Optional[str] = None) -> Optional[ParsedLineup]:
    """None se la risposta non contiene giocatori (formazione non ancora pubblicata)."""
    if not isinstance(payload, dict):
        return None
    home = _team(payload.get("home"), team_id=home_team_id, name=home_name)
    away = _team(payload.get("away"), team_id=away_team_id, name=away_name)
    if not home.starters and not away.starters:
        return None
    confirmed = payload.get("confirmed")
    return ParsedLineup(
        lineup_type="confirmed" if confirmed is True else "predicted",
        raw_lineup_type=str(confirmed), source="sportapi7", home=home, away=away,
    )


def compact_payload(payload: Any) -> dict:
    """Risposta da salvare senza le statistiche per giocatore (pesanti dopo la partita)."""
    if not isinstance(payload, dict):
        return {}
    out = dict(payload)
    for side in ("home", "away"):
        team = out.get(side)
        if isinstance(team, dict) and isinstance(team.get("players"), list):
            team = dict(team)
            team["players"] = [
                {key: value for key, value in item.items() if key != "statistics"} if isinstance(item, dict) else item
                for item in team["players"]
            ]
            out[side] = team
    return out
