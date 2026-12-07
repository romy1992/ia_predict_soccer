"""Competizioni: ID lega API-Sports -> uniqueTournament SportAPI7 (Sofascore).

Mappa fissa. `season_keyword` deve comparire nel nome della stagione restituita
da `unique-tournament/{id}/seasons` (es. "Serie A 25/26"): serve a confermare l'ID.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Competition:
    league_id: int
    unique_tournament_id: int
    season_keyword: str


COMPETITIONS: tuple[Competition, ...] = (
    Competition(135, 23, "Serie A"),
    Competition(39, 17, "Premier League"),
    Competition(140, 8, "LaLiga"),
    Competition(78, 35, "Bundesliga"),
    Competition(61, 34, "Ligue 1"),
    Competition(2, 7, "Champions League"),
    Competition(3, 679, "Europa League"),
)

BY_LEAGUE = {item.league_id: item for item in COMPETITIONS}
