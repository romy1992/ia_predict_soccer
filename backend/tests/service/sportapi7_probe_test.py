"""SportAPI7: client e sonda per la migrazione delle formazioni. Nessuna chiamata di rete."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.data.player.player_lineup_models import PlayerLineup
from src.service_ia.model.match import Base, Match
from src.service_ia.sportapi7.client import SportApi7Client, SportApi7QuotaError
from src.service_ia.sportapi7.competitions import COMPETITIONS
from src.service_ia.sportapi7.probe import run_probe

NOW = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
SEASON_NAMES = {23: "Serie A 26/27", 17: "Premier League 26/27", 8: "LaLiga 26/27", 35: "Bundesliga 26/27",
                34: "Ligue 1 26/27", 7: "UEFA Champions League 26/27", 679: "UEFA Europa League 26/27"}


def _ts(dt: datetime) -> int:
    return int(dt.timestamp())


def _event(event_id: int, home: str, away: str, kickoff: datetime, status: str = "notstarted") -> dict:
    return {"id": event_id, "startTimestamp": _ts(kickoff), "status": {"type": status},
            "homeTeam": {"id": event_id * 10 + 1, "name": home}, "awayTeam": {"id": event_id * 10 + 2, "name": away}}


def _player(short: str, name: str, *, sub: bool = False) -> dict:
    return {"player": {"name": name, "shortName": short, "position": "M", "dateOfBirthTimestamp": 800000000},
            "jerseyNumber": "8", "position": "M", "substitute": sub}


def _lineup(confirmed: bool) -> dict:
    return {
        "confirmed": confirmed,
        "home": {"formation": "3-5-2", "players": [_player("L. Martínez", "Lautaro Martínez"),
                                                   _player("N. Barella", "Nicolò Barella"),
                                                   _player("Y. Bisseck", "Yann Aurel Bisseck", sub=True)],
                 "missingPlayers": [{"player": {"name": "X"}, "type": "missing", "reason": 1}]},
        "away": {"formation": "4-3-3", "players": [_player("C. Pulisic", "Christian Pulisic"),
                                                   _player("R. Leão", "Rafael Leão")]},
    }


def _routes() -> dict:
    routes = {}
    for comp in COMPETITIONS:
        uid = comp.unique_tournament_id
        routes[f"/api/v1/unique-tournament/{uid}/seasons"] = (
            200, {"seasons": [{"id": uid * 1000, "name": SEASON_NAMES[uid], "year": "26/27"}]})
        routes[f"/api/v1/unique-tournament/{uid}/season/{uid * 1000}/events/next/0"] = (200, {"events": []})
    routes["/api/v1/unique-tournament/23/season/23000/events/next/0"] = (200, {"events": [
        _event(11, "Inter", "Milan", NOW + timedelta(hours=5)),
        _event(12, "Hellas Verona", "Napoli", NOW + timedelta(hours=30)),
        _event(13, "Roma", "Lazio", NOW + timedelta(days=20)),
    ]})
    routes["/api/v1/unique-tournament/23/season/23000/events/last/0"] = (200, {"events": [
        _event(1, "Juventus", "Torino", NOW - timedelta(days=9), "finished"),
        _event(2, "Inter", "Milan", NOW - timedelta(days=2), "finished"),
    ]})
    routes["/api/v1/event/2/lineups"] = (200, _lineup(True))
    routes["/api/v1/event/11/lineups"] = (200, _lineup(False))
    return routes


class _Transport:
    def __init__(self, routes: dict):
        self.routes, self.calls = routes, []

    def __call__(self, path: str):
        self.calls.append(path)
        return self.routes.get(path, (404, {"message": "not found"}))


class SportApi7ProbeTest(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine, tables=[Match.__table__, PlayerLineup.__table__])
        self.session = sessionmaker(bind=engine)()
        iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")  # noqa: E731
        self.session.add_all([
            Match(id_fixture=101, date_match=iso(NOW + timedelta(hours=5, minutes=0)), league_match=135, status="NS",
                  season=2026, id_team_home=505, id_team_away=489, name_home="Inter", name_away="AC Milan"),
            Match(id_fixture=102, date_match=iso(NOW + timedelta(hours=30)), league_match=135, status="NS",
                  season=2026, id_team_home=504, id_team_away=492, name_home="Verona", name_away="Napoli"),
            Match(id_fixture=90, date_match=iso(NOW - timedelta(days=2)), league_match=135, status="FT",
                  season=2026, id_team_home=505, id_team_away=489, name_home="Inter", name_away="AC Milan"),
        ])
        for player_id, name, team in ((1, "L. Martínez", 505), (2, "N. Barella", 505), (3, "Y. Bisseck", 505),
                                      (4, "C. Pulisic", 489), (5, "Rafael Leao", 489)):
            self.session.add(PlayerLineup(fixture_id=90, player_id=player_id, player_name=name, team_id=team,
                                          is_starter=True, source="api_sports"))
        self.session.commit()

    def _client(self, routes: dict) -> tuple[SportApi7Client, _Transport]:
        transport = _Transport(routes)
        return SportApi7Client(api_key="k", transport=transport, sleep=lambda _s: None), transport

    def test_full_probe_report(self):
        client, transport = self._client(_routes())
        report = run_probe(self.session, client, now=NOW)

        self.assertIsNone(report["fatal"])
        self.assertFalse(report["truncated"])
        self.assertTrue(all(row["name_ok"] for row in report["tournaments"]))
        self.assertEqual(report["tournaments"][0]["season_id"], 23000)

        serie_a = report["matches"][0]
        self.assertEqual((serie_a["matched"], serie_a["unmatched"], serie_a["beyond_our_window"]), (1, 1, 1))
        self.assertEqual(serie_a["one_side"], 1)
        self.assertEqual(serie_a["unmatched_samples"][0]["ours_same_slot"], ["Verona - Napoli"])

        official = report["official_lineup"]
        self.assertEqual(official["event_id"], 2)
        self.assertTrue(official["confirmed"])
        self.assertEqual(official["home"]["with_short_name"], 3)
        self.assertEqual(official["home"]["missing_kinds"], ["missing:1"])
        vs = official["vs_api_sports"]
        self.assertEqual(vs["fixture_id"], 90)
        self.assertEqual((vs["players"], vs["short_exact"], vs["short_normalized"], vs["name_normalized"], vs["none"]),
                         (5, 4, 0, 1, 0))

        upcoming = report["upcoming_lineups"]
        self.assertEqual([row["event_id"] for row in upcoming], [11, 12])
        self.assertFalse(upcoming[0]["confirmed"])
        self.assertEqual(upcoming[0]["hours_to_kickoff"], 5.0)
        self.assertFalse(upcoming[1]["found"])
        self.assertEqual(report["requests"], len(transport.calls))
        self.assertEqual(report["requests"], 7 + 7 + 1 + 1 + 2)

    def test_not_subscribed_is_fatal_and_reported(self):
        client, transport = self._client({})
        client._transport = lambda _p: (403, {"message": "You are not subscribed to this API."})
        report = run_probe(self.session, client, now=NOW)
        self.assertIn("not subscribed", report["fatal"])
        self.assertEqual(report["requests"], 1)

    def test_monthly_quota_is_fatal_without_retries(self):
        client, _ = self._client({})
        client._transport = lambda _p: (429, {"message": "You have exceeded the MONTHLY quota for Requests"})
        report = run_probe(self.session, client, now=NOW)
        self.assertIn("quota", report["fatal"])
        self.assertEqual(report["requests"], 1)
        with self.assertRaises(SportApi7QuotaError):
            client.get("/api/v1/event/1/lineups")

    def test_budget_truncates(self):
        client, _ = self._client(_routes())
        report = run_probe(self.session, client, now=NOW, max_requests=3)
        self.assertTrue(report["truncated"])
        self.assertEqual(report["requests"], 3)

    def test_rate_limit_429_is_retried(self):
        answers = iter([(429, {"message": "Too many requests"}), (200, {"seasons": []})])
        client = SportApi7Client(api_key="k", transport=lambda _p: next(answers), sleep=lambda _s: None)
        self.assertEqual(client.seasons(23), {"seasons": []})
        self.assertEqual(client.requests_made, 2)


if __name__ == "__main__":
    unittest.main()
