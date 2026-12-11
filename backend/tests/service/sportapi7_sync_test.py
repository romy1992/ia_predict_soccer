"""SportAPI7: job delle formazioni probabili. Nessuna chiamata di rete."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.data.player.player_lineup_models import PlayerLineup
from src.service_ia.predicted_lineups.models import LineupPlayer, LineupSnapshot
from src.service_ia.model.match import Base, Match
from src.service_ia.players import identity as ids
from src.service_ia.players import lineups
from src.service_ia.players.models import PlayerIdentity, PlayerProviderLink
from src.service_ia.sportapi7.client import SportApi7Client
from src.service_ia.sportapi7.models import SportApi7MatchMap, SportApi7Season, SportApi7TeamMap
from src.service_ia.sportapi7.sync import sync_predicted_lineups

NOW = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
KICK = NOW + timedelta(hours=8)
ROLES = ["G", "D", "D", "D", "D", "M", "M", "M", "F", "F", "F"]
# team_id API-Sports -> (prefisso nome, primo player_id, ID squadra SportAPI7, primo ID giocatore SportAPI7)
TEAMS = {1: ("J. Gamma", 101, 5001, 9101), 2: ("L. Delta", 201, 5002, 9201),
         3: ("I. Beta", 301, 5003, 9301), 4: ("T. Alfa", 401, 5004, 9401)}


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _side(team_id: int, *, unknown_last: bool = False, team_tag: int | None = None) -> dict:
    prefix, _, sportapi7_team, first = TEAMS[team_id]
    players = []
    for index, role in enumerate(ROLES):
        short = f"{prefix}{index}"
        if unknown_last and index == 10:
            short = "X. Nuovo"
        players.append({"player": {"id": first + index, "name": short.replace(". ", "aria "), "shortName": short,
                                   "position": role}, "teamId": team_tag or sportapi7_team, "position": role,
                        "jerseyNumber": str(index + 1), "substitute": False, "statistics": {"rating": 7.1}})
    players.append({"player": {"id": first + 40, "name": "Panchina", "shortName": "P. Anchina"},
                    "teamId": team_tag or sportapi7_team, "substitute": True})
    return {"formation": "4-3-3", "players": players,
            "missingPlayers": [{"player": {"id": first + 50, "name": "Fuori", "shortName": "F. Uori"},
                                "type": "missing", "reason": 1}]}


def _routes(**lineup_kw) -> dict:
    def event(event_id, home, home_id, away, away_id):
        return {"id": event_id, "startTimestamp": int(KICK.timestamp()), "status": {"type": "notstarted"},
                "homeTeam": {"id": home_id, "name": home}, "awayTeam": {"id": away_id, "name": away}}
    return {
        "/api/v1/unique-tournament/23/seasons": (200, {"seasons": [{"id": 95836, "name": "Serie A 26/27"}]}),
        "/api/v1/unique-tournament/23/season/95836/events/next/0": (200, {"events": [
            event(1001, "Juventus FC", 5001, "SS Lazio", 5002),
            event(1002, "FC Internazionale Milano", 5003, "Torino", 5004),
            event(1003, "Roma", 5005, "Napoli", 5006),
        ]}),
        "/api/v1/event/1001/lineups": (200, {"confirmed": False, "home": _side(1, **lineup_kw), "away": _side(2)}),
    }


class _Transport:
    def __init__(self, routes: dict):
        self.routes, self.calls = routes, []

    def __call__(self, path: str):
        self.calls.append(path)
        return self.routes.get(path, (404, {"message": "not found"}))


class SportApi7SyncTest(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine, tables=[
            Match.__table__, PlayerLineup.__table__, LineupSnapshot.__table__, LineupPlayer.__table__,
            SportApi7Season.__table__, SportApi7TeamMap.__table__, SportApi7MatchMap.__table__,
            PlayerIdentity.__table__, PlayerProviderLink.__table__,
        ])
        self.session = sessionmaker(bind=engine)()
        names = {1: "Juventus", 2: "Lazio", 3: "Inter", 4: "Torino"}
        for fixture_id, home, away in ((10, 1, 2), (11, 3, 4)):
            self.session.add(Match(id_fixture=fixture_id, date_match=_iso(NOW - timedelta(days=7)), league_match=135,
                                   season=2026, status="FT", id_team_home=home, id_team_away=away,
                                   name_home=names[home], name_away=names[away]))
            for team in (home, away):
                prefix, first, _, _ = TEAMS[team]
                for index, role in enumerate(ROLES):
                    self.session.add(PlayerLineup(fixture_id=fixture_id, player_id=first + index, team_id=team,
                                                  player_name=f"{prefix}{index}", position=role, is_starter=True,
                                                  source="api_sports"))
        for fixture_id, home, away in ((99, 1, 2), (98, 3, 4)):
            self.session.add(Match(id_fixture=fixture_id, date_match=_iso(KICK), league_match=135, season=2026,
                                   status="NS", id_team_home=home, id_team_away=away,
                                   name_home=names[home], name_away=names[away]))
        self.session.commit()

    def _run(self, routes: dict, now: datetime = NOW) -> tuple[dict, _Transport]:
        transport = _Transport(routes)
        client = SportApi7Client(api_key="k", transport=transport, sleep=lambda _s: None)
        report = sync_predicted_lineups(self.session, client, now=now, leagues=[135], load_models=False)
        return report, transport

    def _snapshot(self, fixture_id: int) -> LineupSnapshot:
        return self.session.execute(select(LineupSnapshot).where(LineupSnapshot.fixture_id == fixture_id)
                                    .order_by(LineupSnapshot.id.desc())).scalars().first()

    def test_maps_teams_matches_and_players_then_validates(self):
        report, transport = self._run(_routes())

        self.assertEqual((report["mapped"], report["unmatched"], report["team_links_learned"]), (2, 0, 4))
        self.assertEqual(report["requests"], 4)
        teams = {row.sportapi7_team_id: (row.team_id, row.method) for row in self.session.query(SportApi7TeamMap)}
        self.assertEqual(teams[5001], (1, "name"))
        self.assertEqual(teams[5003], (3, "elimination"))
        self.assertNotIn(5005, teams)
        self.assertEqual(self.session.get(SportApi7MatchMap, 99).method, "teams_and_kickoff")
        self.assertEqual(self.session.get(SportApi7MatchMap, 98).event_id, 1002)

        snap = self._snapshot(99)
        self.assertEqual((snap.provider, snap.lineup_type, snap.reliability), ("sportapi7", "predicted", "validated"))
        self.assertEqual(snap.mapped_starters, 22)
        self.assertNotIn("statistics", snap.payload["home"]["players"][0])
        self.assertEqual(report["validated"], 1)
        absent = self.session.execute(select(LineupPlayer).where(
            LineupPlayer.snapshot_id == snap.id, LineupPlayer.role == "unavailable")).scalars().all()
        self.assertEqual(sorted(p.unavailability_type for p in absent), ["missing:1", "missing:1"])
        self.assertEqual(self._snapshot(98).reliability, "rejected")
        self.assertEqual(report["no_lineup"], 1)

        links = self.session.query(PlayerProviderLink).filter_by(provider="sportapi7").count()
        self.assertEqual(links, 22)
        self.assertEqual(ids.api_id_for(self.session, "sportapi7", 9101), 101)
        payload = lineups.lineup_for_fixture(self.session, 99, prefer="predicted")
        self.assertEqual(payload["source"], "sportapi7")
        self.assertEqual(payload["teams"][0]["starters"][0]["provider_player_id"], 9101)

        again, transport = self._run(_routes(), now=NOW + timedelta(hours=1))
        self.assertEqual((again["requests"], again["skipped_fresh"]), (0, 2))

    def test_official_lineup_links_the_last_player_by_elimination(self):
        report, _ = self._run(_routes(unknown_last=True))
        self.assertEqual(report["partially_validated"], 1)
        self.assertIsNone(ids.api_id_for(self.session, "sportapi7", 9111))
        for team in (1, 2):
            prefix, first, _, _ = TEAMS[team]
            for index in range(11):
                player_id = 150 if (team == 1 and index == 10) else first + index
                self.session.add(PlayerLineup(fixture_id=99, player_id=player_id, team_id=team, is_starter=True,
                                              player_name="X. Nuovo" if player_id == 150 else f"{prefix}{index}",
                                              source="api_sports"))
        self.session.commit()
        learned = lineups.learn_from_official(self.session, 99)
        self.assertEqual(learned["eliminated"], 1)
        self.assertEqual(ids.api_id_for(self.session, "sportapi7", 9111), 150)

    def test_players_of_another_team_reject_the_snapshot(self):
        routes = _routes()
        routes["/api/v1/event/1001/lineups"] = (200, {"confirmed": False, "home": _side(1, team_tag=7777),
                                                      "away": _side(2)})
        self._run(routes)
        snap = self._snapshot(99)
        self.assertEqual(snap.reliability, "rejected")
        self.assertIn("identita_partita", snap.warnings)
        self.assertIsNone(self.session.get(SportApi7MatchMap, 99))


if __name__ == "__main__":
    unittest.main()


class SportApi7QuotaHeaderTest(unittest.TestCase):
    def _response(self, headers):
        class _Resp:
            status_code = 200

            def __init__(self, h):
                self.headers = h

            def json(self):
                return {"ok": True}

        return _Resp(headers)

    def test_quota_rimasta_letta_dall_header(self):
        from unittest import mock

        client = SportApi7Client(api_key="k", host="h")
        self.assertIsNone(client.quota_remaining)
        with mock.patch("src.service_ia.sportapi7.client.requests.get",
                        return_value=self._response({"X-Ratelimit-Requests-Remaining": "9123"})):
            client.get("/api/v1/x")
        self.assertEqual(client.quota_remaining, 9123)
        with mock.patch("src.service_ia.sportapi7.client.requests.get", return_value=self._response({})):
            client.get("/api/v1/y")
        self.assertEqual(client.quota_remaining, 9123)  # header assente: resta l'ultimo valore noto
