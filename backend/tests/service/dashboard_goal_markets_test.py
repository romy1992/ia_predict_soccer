"""`DashboardService._apply_goal_markets`: Risultato esatto e Multigol nel dettaglio match (modello finto)."""
import unittest
import uuid
from unittest import mock

import numpy as np

import src.api.dashboard_service as dashboard_service_module
from src.api.dashboard_service import DashboardService
from src.ml.markets.goal_model import distribution as dist
from src.ml.markets.goal_model.derived_markets import GoalMatrixMarketModel
from src.service_ia.model.match import Match

ROW = {"market": "goal_model", "id_fixture": 1, "mkt_lam_total": 2.6, "mkt_share_home": 0.55}


class _FakeGoalModel:
    """Matrice fissa (Poisson 1,5 / 1,1) senza addestramento."""

    rho_ = 0.0
    lam3_ = 0.0

    def predict_matrix(self, X):
        return dist.score_matrices([1.5], [1.1], 0.0, 0.0)


def _fake_estimator(kind):
    model = GoalMatrixMarketModel(kind=kind)
    model.goal_model_ = _FakeGoalModel()
    return model


class TestApplyGoalMarkets(unittest.TestCase):
    def _match(self):
        match = Match(id_match_fk=str(uuid.uuid4()), id_fixture=1, id_team_home=10, id_team_away=20)
        match.statistics = []
        match.odds = []
        return match

    def _run(self, payload, models=None, row=ROW, db_match="default"):
        models = {"risultato_esatto": (_fake_estimator("exact_score"), "run-re"),
                  "multigol": (_fake_estimator("multigol"), "run-mg")} if models is None else models
        db_match = self._match() if db_match == "default" else db_match
        with mock.patch.object(DashboardService, "_load_goal_market_model", side_effect=lambda m: models.get(m)), \
                mock.patch.object(dashboard_service_module, "goal_dist_prediction_row", return_value=row):
            DashboardService()._apply_goal_markets(payload, db_match)
        return payload

    def test_exact_score_top10_plus_altro_sums_to_one(self):
        entry = self._run({})["risultato_esatto"]
        probs = entry["probabilities"]
        self.assertEqual(len(probs), 11)
        self.assertIn("ALTRO", probs)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=9)
        self.assertEqual(entry["most_likely"], "1-1")
        self.assertEqual((entry["model_name"], entry["run_id"]), ("risultato_esatto", "run-re"))
        scores = {k: v for k, v in probs.items() if k != "ALTRO"}
        self.assertEqual(max(scores, key=scores.get), entry["most_likely"])

    def test_multigol_only_exposed_ranges_and_matches_matrix(self):
        entry = self._run({})["multigol"]
        self.assertEqual(set(entry["probabilities"]), {"1-2", "1-3", "3-5"})
        self.assertEqual((entry["model_name"], entry["run_id"]), ("multigol", "run-mg"))
        mat = _FakeGoalModel().predict_matrix(None)
        grid = dist.total_goals_grid()
        for label, (lo, hi) in {"1-2": (1, 2), "1-3": (1, 3), "3-5": (3, 5)}.items():
            expected = float(mat[0][(grid >= lo) & (grid <= hi)].sum())
            self.assertAlmostEqual(entry["probabilities"][label], expected, places=9)

    def test_multigol_consistent_with_exact_score_matrix(self):
        payload = self._run({})
        mat = _FakeGoalModel().predict_matrix(None)[0]
        total_1_3 = sum(mat[i, j] for i in range(11) for j in range(11) if 1 <= i + j <= 3)
        self.assertAlmostEqual(payload["multigol"]["probabilities"]["1-3"], total_1_3, places=9)

    def test_missing_models_leave_keys_out(self):
        self.assertEqual(self._run({}, models={}), {})

    def test_missing_odds_row_leaves_keys_out(self):
        self.assertEqual(self._run({}, row=None), {})

    def test_no_db_match(self):
        self.assertEqual(self._run({}, db_match=None), {})

    def test_failing_model_does_not_raise_and_other_market_survives(self):
        broken = mock.Mock()
        broken.predict_proba.side_effect = RuntimeError("boom")
        payload = self._run({}, models={"risultato_esatto": (broken, "r"), "multigol": (_fake_estimator("multigol"), "run-mg")})
        self.assertNotIn("risultato_esatto", payload)
        self.assertIn("multigol", payload)

    def test_does_not_overwrite_existing_keys(self):
        payload = self._run({"multigol": {"x": 1}})
        self.assertEqual(payload["multigol"], {"x": 1})
        self.assertIn("risultato_esatto", payload)

    def test_model_without_required_range_is_skipped(self):
        entry = DashboardService._multigol_entry({"1-2": 0.4, "1-3": 0.6}, "r")
        self.assertIsNone(entry)

    def test_exact_score_not_normalised_is_skipped(self):
        self.assertIsNone(DashboardService._exact_score_entry({"1-0": 0.3, "altro": 0.3}, "r"))


class TestLoadGoalMarketModel(unittest.TestCase):
    def test_no_production_run_returns_none(self):
        service = DashboardService()
        service.registry = mock.Mock(get_production=mock.Mock(return_value=None))
        self.assertIsNone(service._load_goal_market_model("multigol"))

    def test_registry_error_returns_none(self):
        service = DashboardService()
        service.registry = mock.Mock(get_production=mock.Mock(side_effect=RuntimeError("x")))
        self.assertIsNone(service._load_goal_market_model("multigol"))

    def test_loads_through_snapshot_cache(self):
        service = DashboardService()
        service.registry = mock.Mock(get_production=mock.Mock(return_value={"model_path": "k", "run_id": "r1"}))
        service._snapshot_service = mock.Mock(_load_model=mock.Mock(return_value="est"))
        with mock.patch.object(dashboard_service_module, "resolve_model_key", return_value="k"):
            self.assertEqual(service._load_goal_market_model("multigol"), ("est", "r1"))


if __name__ == "__main__":
    unittest.main()
