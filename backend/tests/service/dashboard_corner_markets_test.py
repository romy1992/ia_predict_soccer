"""`DashboardService._apply_corner_markets`: corner per squadra e handicap corner nel dettaglio match
dalla matrice del modello `corners_dist_v1` (modello finto)."""
import unittest
import uuid
from unittest import mock

import numpy as np

import src.api.dashboard_service as dashboard_service_module
from src.api.dashboard_service import DashboardService
from src.ml.markets.corner_model import distribution as dist
from src.service_ia.model.match import Match

ROW = {"market": "corner_model", "id_fixture": 1, "cf10_h": 5.0, "mkt_c_lam": 9.8}
EXPECTED_KEYS = (
    {f"corners_team_home_{x}" for x in ("3_5", "4_5", "5_5", "6_5")}
    | {f"corners_team_away_{x}" for x in ("2_5", "3_5", "4_5", "5_5")}
    | {f"corners_handicap_home_{x}" for x in ("m2_5", "m0_5", "p0_5", "p2_5")}
)


class _FakeCornerModel:
    """Matrice fissa (NB 5,6 / 4,3, copula di Frank -1,3) senza addestramento."""

    def predict_matrix(self, X):
        return dist.joint_matrices([5.6], [4.3], 11.5, 9.8, -1.3)


def _run(payload, loaded=("default",), row=ROW, db_match="default"):
    if loaded == ("default",):
        loaded = (_FakeCornerModel(), "run-c95")
    if db_match == "default":
        db_match = Match(id_match_fk=str(uuid.uuid4()), id_fixture=1, id_team_home=10, id_team_away=20)
        db_match.statistics = []
        db_match.odds = []
    with mock.patch.object(DashboardService, "_load_corner_matrix_model", return_value=loaded), \
            mock.patch.object(dashboard_service_module, "corner_dist_prediction_row", return_value=row):
        DashboardService()._apply_corner_markets(payload, db_match)
    return payload


class TestApplyCornerMarkets(unittest.TestCase):
    def setUp(self):
        self.mat = _FakeCornerModel().predict_matrix(None)[0]

    def _cells(self, cond):
        i, j = np.indices(self.mat.shape)
        return float(self.mat[cond(i, j)].sum())

    def test_all_markets_with_model_and_run(self):
        payload = _run({})
        self.assertEqual(set(payload), EXPECTED_KEYS)
        entry = payload["corners_team_home_4_5"]
        self.assertEqual(set(entry), {"probabilities", "model_name", "run_id"})
        self.assertEqual((entry["model_name"], entry["run_id"]), ("corner_matrix", "run-c95"))
        self.assertEqual(set(entry["probabilities"]), {"OVER", "UNDER"})
        self.assertEqual(set(payload["corners_handicap_home_m0_5"]["probabilities"]), {"HOME", "AWAY"})

    def test_boards_sum_to_one_and_match_the_matrix(self):
        payload = _run({})
        for market in EXPECTED_KEYS:
            self.assertAlmostEqual(sum(payload[market]["probabilities"].values()), 1.0, places=9, msg=market)
        self.assertAlmostEqual(payload["corners_team_home_5_5"]["probabilities"]["OVER"], self._cells(lambda i, j: i >= 6), places=9)
        self.assertAlmostEqual(payload["corners_team_away_2_5"]["probabilities"]["UNDER"], self._cells(lambda i, j: j <= 2), places=9)
        self.assertAlmostEqual(payload["corners_handicap_home_m2_5"]["probabilities"]["HOME"], self._cells(lambda i, j: i - j >= 3), places=9)
        self.assertAlmostEqual(payload["corners_handicap_home_p0_5"]["probabilities"]["HOME"], self._cells(lambda i, j: i >= j), places=9)

    def test_existing_keys_not_overwritten(self):
        payload = _run({"corners_team_home_4_5": {"x": 1}, "corners_line_9_5": {"probability": 0.5}})
        self.assertEqual(payload["corners_team_home_4_5"], {"x": 1})
        self.assertEqual(payload["corners_line_9_5"], {"probability": 0.5})
        self.assertIn("corners_handicap_home_p2_5", payload)

    def test_no_model_no_row_no_match(self):
        self.assertEqual(_run({}, loaded=None), {})
        self.assertEqual(_run({}, row=None), {})
        self.assertEqual(_run({}, db_match=None), {})

    def test_broken_or_invalid_matrix_leaves_keys_out(self):
        broken = mock.Mock()
        broken.predict_matrix.side_effect = RuntimeError("boom")
        self.assertEqual(_run({}, loaded=(broken, "r")), {})
        bad = mock.Mock()
        bad.predict_matrix.return_value = np.full((1, 31, 31), 0.5)
        self.assertEqual(_run({}, loaded=(bad, "r")), {})


class TestLoadCornerMatrixModel(unittest.TestCase):
    def _service(self, runs, model=None):
        service = DashboardService()
        service.registry = mock.Mock(get_production=mock.Mock(side_effect=lambda market: runs.get(market)))
        service._snapshot_service = mock.Mock(_load_model=mock.Mock(return_value=model or _FakeCornerModel()))
        return service

    def test_prefers_line_9_5_with_distribution_profile(self):
        runs = {
            "corners_line_9_5": {"model_path": "k95", "run_id": "r95", "extra": {"feature_set": "corners_dist_v1"}},
            "corners_line_10_5": {"model_path": "k105", "run_id": "r105", "extra": {"feature_set": "corners_dist_v1"}},
        }
        with mock.patch.object(dashboard_service_module, "resolve_model_key", side_effect=lambda p: p):
            est, run_id = self._service(runs)._load_corner_matrix_model()
        self.assertEqual(run_id, "r95")
        self.assertTrue(hasattr(est, "predict_matrix"))

    def test_skips_legacy_corner_models(self):
        runs = {
            "corners_line_9_5": {"model_path": "k95", "run_id": "old", "extra": {"feature_set": "legacy"}},
            "corners_line_10_5": {"model_path": "k105", "run_id": "r105", "extra": {"feature_set": "corners_dist_v1"}},
        }
        with mock.patch.object(dashboard_service_module, "resolve_model_key", side_effect=lambda p: p):
            self.assertEqual(self._service(runs)._load_corner_matrix_model()[1], "r105")

    def test_no_production_or_registry_error(self):
        with mock.patch.object(dashboard_service_module, "resolve_model_key", side_effect=lambda p: p):
            self.assertIsNone(self._service({})._load_corner_matrix_model())
            service = DashboardService()
            service.registry = mock.Mock(get_production=mock.Mock(side_effect=RuntimeError("x")))
            self.assertIsNone(service._load_corner_matrix_model())

    def test_model_without_matrix_is_ignored(self):
        runs = {"corners_line_9_5": {"model_path": "k", "run_id": "r", "extra": {"feature_set": "corners_dist_v1"}}}
        with mock.patch.object(dashboard_service_module, "resolve_model_key", side_effect=lambda p: p):
            self.assertIsNone(self._service(runs, model=object())._load_corner_matrix_model())


class TestMatchDetailCallsCornerMarkets(unittest.TestCase):
    def test_detail_applies_corner_markets_after_goal_markets(self):
        import inspect

        source = inspect.getsource(DashboardService.get_match_detail)
        self.assertLess(source.index("_apply_goal_markets(predictions"), source.index("_apply_corner_markets(predictions"))


if __name__ == "__main__":
    unittest.main()
