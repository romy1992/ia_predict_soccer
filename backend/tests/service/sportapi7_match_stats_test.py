"""SportAPI7: statistiche delle partite finite e forma recente per i modelli. Nessuna chiamata di rete."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.ml.features.sportapi7_form import (
    CORNER_S7_FEATURES,
    SportApi7Form,
    team_match_frame,
)
from src.ml.markets.corner_model.dataset import (
    S7_STAGE1_FEATURES,
    STAGE1_FEATURES,
    corner_dist_rows,
)
from src.ml.markets.corner_model.training import default_estimator
from src.service_ia.model.match import Base, Match
from src.service_ia.sportapi7.client import SportApi7Client
from src.service_ia.sportapi7.match_stats import (
    SEED_PATH,
    parse_match_statistics,
    seed_match_stats,
    sync_match_stats,
)
from src.service_ia.sportapi7.models import (
    SportApi7MatchMap,
    SportApi7MatchStats,
    SportApi7Season,
    SportApi7TeamMap,
)

NOW = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _stats(home_corners: int, away_corners: int) -> dict:
    item = lambda key, h, a, **kw: {"key": key, "homeValue": h, "awayValue": a, **kw}
    return {"statistics": [
        {"period": "ALL", "groups": [
            {"statisticsItems": [item("cornerKicks", home_corners, away_corners), item("expectedGoals", 1.2, 0.4),
                                 item("touchesInOppBox", 30, 12)]},
            {"statisticsItems": [item("accurateCross", 6, 2, homeTotal=23, awayTotal=10),
                                 item("ballPossession", 56, 44)]},
        ]},
        {"period": "1ST", "groups": [{"statisticsItems": [item("cornerKicks", 3, 1), item("fouls", 5, 6)]}]},
    ]}


class ParseTest(unittest.TestCase):
    def test_parse_keeps_known_keys_with_totals_and_first_half(self):
        out = parse_match_statistics(_stats(8, 3))
        self.assertEqual(out["home"]["corners"], 8.0)
        self.assertEqual(out["away"]["xg"], 0.4)
        self.assertEqual(out["home"]["cross"], 23.0)  # tentativi, non riusciti
        self.assertEqual(out["home"]["corners_1h"], 3.0)
        self.assertNotIn("fouls", out["home"])  # nel 1° tempo i falli non si salvano
        self.assertEqual(parse_match_statistics(None), {"home": {}, "away": {}})


class _Transport:
    def __init__(self, routes: dict):
        self.routes, self.calls = routes, []

    def __call__(self, path: str):
        self.calls.append(path)
        return self.routes.get(path, (404, {"message": "not found"}))


class SyncTest(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine, tables=[Match.__table__, SportApi7Season.__table__, SportApi7TeamMap.__table__,
                                                 SportApi7MatchMap.__table__, SportApi7MatchStats.__table__])
        self.session = sessionmaker(bind=engine)()
        kick = NOW - timedelta(days=2)
        self.session.add(Match(id_fixture=10, date_match=_iso(kick), league_match=136, season=2026, status="FT",
                               id_team_home=1, id_team_away=2, name_home="Palermo", name_away="Bari"))
        self.session.add(Match(id_fixture=11, date_match=_iso(NOW - timedelta(days=200)), league_match=136,
                               season=2026, status="FT", id_team_home=1, id_team_away=2, name_home="Palermo",
                               name_away="Bari"))  # fuori dalla finestra
        self.session.commit()
        event = {"id": 7001, "startTimestamp": int(kick.timestamp()), "status": {"type": "finished"},
                 "homeTeam": {"id": 501, "name": "Palermo"}, "awayTeam": {"id": 502, "name": "Bari"}}
        self.transport = _Transport({
            "/api/v1/unique-tournament/53/seasons": (200, {"seasons": [{"id": 99067, "name": "Serie B 26/27"}]}),
            "/api/v1/unique-tournament/53/season/99067/events/last/0": (200, {"events": [event], "hasNextPage": False}),
            "/api/v1/event/7001/statistics": (200, _stats(8, 3)),
        })
        self.client = SportApi7Client(api_key="test", transport=self.transport, sleep=lambda _s: None)

    def test_maps_and_saves_stats_once(self):
        report = sync_match_stats(self.session, self.client, now=NOW, seed_path=None)
        self.assertEqual((report["fixtures"], report["mapped"], report["saved"]), (1, 1, 1))
        row = self.session.get(SportApi7MatchStats, 7001)
        self.assertEqual((row.fixture_id, row.home["corners"], row.away["corners"]), (10, 8.0, 3.0))
        self.assertEqual(self.session.get(SportApi7MatchMap, 10).event_id, 7001)
        calls = len(self.transport.calls)
        again = sync_match_stats(self.session, SportApi7Client(api_key="test", transport=self.transport), now=NOW, seed_path=None)
        self.assertEqual((again["fixtures"], len(self.transport.calls)), (0, calls))  # gia' salvata: nessuna chiamata

    def test_budget_stops_before_statistics(self):
        report = sync_match_stats(self.session, self.client, now=NOW, max_requests=2, seed_path=None)
        self.assertTrue(report["truncated"])
        self.assertIsNone(self.session.get(SportApi7MatchStats, 7001))

    def test_reserve_for_other_project_stops_without_calls(self):
        client = SportApi7Client(api_key="test", transport=self.transport, reserve=1000, known_remaining=1000)
        report = sync_match_stats(self.session, client, now=NOW, seed_path=None)
        self.assertTrue(report["truncated"] and report["stopped_for_reserve"])
        self.assertEqual((self.transport.calls, report["errors"]), ([], []))

    def _seed_file(self, rows):
        import gzip
        import json
        import tempfile
        from pathlib import Path

        path = Path(tempfile.mkdtemp()) / "seed.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        return path

    def test_seed_inserisce_solo_le_mancanti_e_evita_le_chiamate(self):
        path = self._seed_file([{"e": 7001, "f": 10, "h": {"corners": 5.0}, "a": {"corners": 2.0}},
                                {"e": 7002, "f": 12, "h": {}, "a": {}}])
        self.session.add(SportApi7MatchStats(event_id=7002, fixture_id=12, home={"x": 1}, away={}))
        self.session.commit()
        report = sync_match_stats(self.session, self.client, now=NOW, seed_path=path)
        self.assertEqual((report["seeded"], report["fixtures"], len(self.transport.calls)), (1, 0, 0))
        self.assertEqual(self.session.get(SportApi7MatchStats, 7001).home["corners"], 5.0)
        self.assertEqual(self.session.get(SportApi7MatchStats, 7002).home, {"x": 1})  # mai sovrascritta
        self.assertEqual(seed_match_stats(self.session, now=NOW, path=path), 0)

    def test_seed_file_del_repo_leggibile(self):
        self.assertTrue(SEED_PATH.exists())
        self.assertGreater(seed_match_stats(self.session, now=NOW), 5000)

    def test_missing_statistics_saved_empty_and_not_requested_again(self):
        del self.transport.routes["/api/v1/event/7001/statistics"]
        report = sync_match_stats(self.session, self.client, now=NOW, seed_path=None)
        self.assertEqual(report["empty"], 1)
        self.assertEqual(self.session.get(SportApi7MatchStats, 7001).home, {})


def _rows(n: int, start: datetime) -> pd.DataFrame:
    """Squadra 1 in casa contro 2, una partita ogni 7 giorni: corner casa = indice."""
    return pd.DataFrame({
        "home": [{"corners": float(i), "cross": 10.0, "box_touch": 20.0} for i in range(n)],
        "away": [{"corners": 2.0, "cross": 5.0, "box_touch": 10.0} for _ in range(n)],
        "id_team_home": [1] * n, "id_team_away": [2] * n,
        "date_match": [_iso(start + timedelta(days=7 * i)) for i in range(n)],
    })


class FormTest(unittest.TestCase):
    def setUp(self):
        self.start = NOW - timedelta(days=70)
        self.form = SportApi7Form(team_match_frame(_rows(5, self.start)))

    def _one(self, when: datetime, home: int = 1, away: int = 2) -> pd.Series:
        frame = pd.DataFrame({"date": [_iso(when)], "home": [home], "away": [away]})
        return self.form.features(frame).iloc[0]

    def test_uses_only_matches_before_kickoff(self):
        # al via della 4a partita (indice 3) contano le prime 3: corner casa 0, 1, 2 -> 1; subiti dalla 2 = stessi
        f = self._one(self.start + timedelta(days=21))
        self.assertAlmostEqual(f["s7_corners_h"], 1.0)  # (fatti casa 1 + subiti trasferta 1) / 2
        self.assertAlmostEqual(f["s7_corners_a"], 2.0)
        self.assertAlmostEqual(f["s7_cross_h"], 10.0)

    def test_needs_three_matches_and_recent_history(self):
        self.assertTrue(np.isnan(self._one(self.start + timedelta(days=14))["s7_corners_h"]))  # solo 2 prima
        self.assertTrue(np.isnan(self._one(self.start + timedelta(days=400))["s7_corners_h"]))  # storico vecchio
        self.assertTrue(np.isnan(self._one(self.start + timedelta(days=21), home=9)["s7_corners_h"]))  # squadra ignota

    def test_empty_history_gives_empty_columns(self):
        form = SportApi7Form(pd.DataFrame(columns=["team", "kickoff"]))
        out = form.features(pd.DataFrame({"date": [_iso(NOW)], "home": [1], "away": [2]}))
        self.assertEqual(list(out.columns), CORNER_S7_FEATURES)
        self.assertTrue(out.isna().all().all())


class CornerIntegrationTest(unittest.TestCase):
    def test_default_estimator_adds_sportapi7_to_stage1_only(self):
        est = default_estimator("corners_line_9_5")
        self.assertEqual(est.stage1_features, list(STAGE1_FEATURES) + list(S7_STAGE1_FEATURES))
        self.assertFalse(set(S7_STAGE1_FEATURES) & set(STAGE1_FEATURES))  # i modelli vecchi non cambiano

    def test_rows_carry_sportapi7_columns(self):
        start = NOW - timedelta(days=70)
        form = SportApi7Form(team_match_frame(_rows(5, start)))
        match = {"id_fixture": 1, "date_match": _iso(start + timedelta(days=35)), "id_team_home": 1,
                 "id_team_away": 2, "current_league": 136, "season": 2026, "odds": []}

        class _Svc:
            def _resolve_team_stats(self, **_kw):
                return None, None

        with patch("src.ml.markets.corner_model.dataset._usable", return_value=True):
            row = corner_dist_rows([match], service=_Svc(), history=None, s7_form=form)[0]
            empty = corner_dist_rows([match], service=_Svc(), history=None, s7_form=None)[0]
        self.assertAlmostEqual(row["s7_corners_h"], 2.0)  # 5 partite prima: corner casa 0..4
        self.assertTrue(all(np.isnan(empty[c]) for c in S7_STAGE1_FEATURES))

if __name__ == "__main__":
    unittest.main()
