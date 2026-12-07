"""Abbinamento squadre e partite SportAPI7 -> API-Sports, sempre univoco: mai la prima a caso.

Una squadra si riconosce dal collegamento gia' imparato (`sportapi7_team_map`) oppure, se non ancora
collegata, per nome (`names_match`). Una partita e' abbinata quando entrambe le squadre combaciano entro
36 ore. Se nella stessa fascia di 3 ore combacia una sola squadra e l'altra non e' collegata a nessuno, la
partita e l'avversaria si deducono per eliminazione. Ogni squadra nuova viene imparata.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from src.service_ia.predicted_lineups.names import names_match
from src.service_ia.sportapi7.parse import Event

CLOSE = timedelta(hours=3)
FAR = timedelta(hours=36)


@dataclass
class TeamLink:
    sportapi7_team_id: int
    team_id: int
    name: Optional[str]
    method: str


def match_method(event: Event, kickoff: datetime) -> str:
    return "teams_and_kickoff" if abs(event.kickoff - kickoff) <= CLOSE else "teams_same_day"


def match_events(
    fixtures: list[tuple[Any, datetime]], events: list[Event], team_map: dict[int, int],
) -> tuple[dict[int, tuple[Event, str]], list[TeamLink]]:
    """`fixtures`: righe con id_fixture, nomi e ID squadre, gia' filtrate per lega. `team_map` si aggiorna."""
    linked_teams = {team: sportapi7 for sportapi7, team in team_map.items()}
    learned: list[TeamLink] = []
    found: dict[int, tuple[Event, str]] = {}
    taken: set[int] = set()

    def same(sportapi7_id: Optional[int], name: Optional[str], team_id: int, our_name: Optional[str]) -> bool:
        if sportapi7_id is not None and sportapi7_id in team_map:
            return team_map[sportapi7_id] == team_id
        return team_id not in linked_teams and names_match(name, our_name)

    def free(sportapi7_id: Optional[int], team_id: int) -> bool:
        return sportapi7_id is not None and sportapi7_id not in team_map and team_id not in linked_teams

    def learn(sportapi7_id: Optional[int], name: Optional[str], team_id: int, method: str) -> None:
        if sportapi7_id is None or sportapi7_id in team_map or team_id in linked_teams:
            return
        team_map[sportapi7_id], linked_teams[team_id] = team_id, sportapi7_id
        learned.append(TeamLink(sportapi7_id, team_id, name, method))

    def take(fixture: Any, kickoff: datetime, event: Event, home_method: str, away_method: str) -> None:
        learn(event.home_id, event.home, int(fixture.id_team_home), home_method)
        learn(event.away_id, event.away, int(fixture.id_team_away), away_method)
        found[int(fixture.id_fixture)] = (event, match_method(event, kickoff))
        taken.add(event.event_id)

    progress = True
    while progress:
        progress = False
        for elimination in (False, True):
            for fixture, kickoff in fixtures:
                if int(fixture.id_fixture) in found:
                    continue
                home_id, away_id = int(fixture.id_team_home), int(fixture.id_team_away)
                near = [event for event in events if event.event_id not in taken and abs(event.kickoff - kickoff) <= FAR]
                if not elimination:
                    both = [
                        event for event in near
                        if same(event.home_id, event.home, home_id, fixture.name_home)
                        and same(event.away_id, event.away, away_id, fixture.name_away)
                    ]
                    if len(both) == 1:
                        take(fixture, kickoff, both[0], "name", "name")
                        progress = True
                    continue
                slot = [event for event in near if abs(event.kickoff - kickoff) <= CLOSE]
                one = []
                for event in slot:
                    if same(event.home_id, event.home, home_id, fixture.name_home) and free(event.away_id, away_id):
                        one.append((event, "name", "elimination"))
                    elif same(event.away_id, event.away, away_id, fixture.name_away) and free(event.home_id, home_id):
                        one.append((event, "elimination", "name"))
                if len(one) == 1:
                    event, home_method, away_method = one[0]
                    take(fixture, kickoff, event, home_method, away_method)
                    progress = True
    return found, learned
