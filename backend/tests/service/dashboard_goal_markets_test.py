"""`DashboardService._apply_goal_markets`: Risultato esatto e Multigol nel dettaglio match (modello finto)."""
import unittest
import uuid
from unittest import mock

import numpy as np

import src.api.dashboard_service as dashboard_service_module
from src.api.dashboard_service import DashboardService
from src.ml.markets.goal_model import distribution as dist
from src.ml.markets.goal_model.derived_markets import GoalMatrixMarketModel
from src.service_ia.model.match import Match, Statistics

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


class TestGoalMatrixMarkets(unittest.TestCase):
    """Gol per squadra, handicap -1 e combo dalla stessa matrice (modello finto 1,5 / 1,1)."""

    def setUp(self):
        self.payload = TestApplyGoalMarkets()._run({})
        self.mat = _FakeGoalModel().predict_matrix(None)[0]

    def _cells(self, cond):
        return sum(self.mat[i, j] for i in range(11) for j in range(11) if cond(i, j))

    def test_all_markets_present_with_model_and_run(self):
        expected = {f"team_goals_{s}_{line}" for s in ("home", "away") for line in ("0_5", "1_5", "2_5")}
        expected |= {"handicap_home_1", "handicap_away_1", "combo_1x2_ou_2_5", "combo_gg_ou_2_5"}
        self.assertTrue(expected <= set(self.payload))
        entry = self.payload["combo_1x2_ou_2_5"]
        self.assertEqual((entry["model_name"], entry["run_id"]), ("goal_matrix", "run-re"))

    def test_boards_sum_to_one(self):
        for market in ("handicap_home_1", "handicap_away_1", "combo_1x2_ou_2_5", "combo_gg_ou_2_5", "team_goals_home_1_5"):
            self.assertAlmostEqual(sum(self.payload[market]["probabilities"].values()), 1.0, places=9, msg=market)

    def test_values_match_the_matrix(self):
        probs = self.payload
        self.assertAlmostEqual(probs["team_goals_home_0_5"]["probabilities"]["OVER"], self._cells(lambda i, j: i >= 1), places=9)
        self.assertAlmostEqual(probs["team_goals_away_1_5"]["probabilities"]["OVER"], self._cells(lambda i, j: j >= 2), places=9)
        self.assertAlmostEqual(probs["handicap_home_1"]["probabilities"]["HOME_2PLUS"], self._cells(lambda i, j: i - j >= 2), places=9)
        self.assertAlmostEqual(probs["handicap_away_1"]["probabilities"]["AWAY_1"], self._cells(lambda i, j: j - i == 1), places=9)
        self.assertAlmostEqual(probs["combo_1x2_ou_2_5"]["probabilities"]["X_UNDER"], self._cells(lambda i, j: i == j and i + j <= 2), places=9)
        self.assertAlmostEqual(probs["combo_gg_ou_2_5"]["probabilities"]["GOAL_OVER"], self._cells(lambda i, j: i >= 1 and j >= 1 and i + j >= 3), places=9)

    def test_coherent_with_exact_score_and_multigol(self):
        # 1 + Under 2,5 = 1-0 e 2-0, X + Under 2,5 = 0-0 e 1-1: stesse celle del risultato esatto.
        combo = self.payload["combo_1x2_ou_2_5"]["probabilities"]
        self.assertAlmostEqual(combo["1_UNDER"], self.mat[1, 0] + self.mat[2, 0], places=9)
        self.assertAlmostEqual(combo["X_UNDER"], self.mat[0, 0] + self.mat[1, 1], places=9)

    def test_no_goal_model_no_extra_markets(self):
        broken = mock.Mock()
        broken.predict_proba.side_effect = RuntimeError("boom")
        payload = TestApplyGoalMarkets()._run({}, models={"risultato_esatto": (broken, "r")})
        self.assertEqual(payload, {})

    def test_existing_market_not_overwritten(self):
        payload = TestApplyGoalMarkets()._run({"handicap_home_1": {"x": 1}})
        self.assertEqual(payload["handicap_home_1"], {"x": 1})
        self.assertIn("combo_gg_ou_2_5", payload)


class TestGoalMarketsInDayList(unittest.TestCase):
    """`_apply_goal_markets_to_rows`: risultato esatto e multigol anche nell'elenco del giorno."""

    def _match(self, fixture_id):
        match = Match(id_match_fk=str(uuid.uuid4()), id_fixture=fixture_id, id_team_home=10, id_team_away=20)
        match.statistics = [Statistics(id_statistics_fk=str(uuid.uuid4()))]
        match.odds = []
        return match

    def _run(self, rows, db_by_fixture, row=ROW):
        models = {"risultato_esatto": (_fake_estimator("exact_score"), "run-re"),
                  "multigol": (_fake_estimator("multigol"), "run-mg")}
        loader = mock.Mock(side_effect=lambda m: models.get(m))
        feature = mock.Mock(return_value=row)
        # Statistica caricata con `load_only` e staccata dalla sessione: leggerla tutta fallisce.
        detached = mock.patch.object(Statistics, "to_dict", side_effect=RuntimeError("DetachedInstanceError"))
        with mock.patch.object(DashboardService, "_load_goal_market_model", loader), \
                mock.patch.object(dashboard_service_module, "goal_dist_prediction_row", feature), detached:
            DashboardService()._apply_goal_markets_to_rows(rows, db_by_fixture)
        return loader, feature

    def test_rows_get_both_markets_with_models_loaded_once(self):
        rows = [{"fixture_id": i, "predictions": {"under_over_2_5": {"prediction": 1}}} for i in (1, 2, 3)]
        loader, feature = self._run(rows, {i: self._match(i) for i in (1, 2, 3)})
        self.assertEqual(loader.call_count, 2)  # una volta per mercato, non per partita
        for row in rows:
            self.assertEqual(row["predictions"]["risultato_esatto"]["run_id"], "run-re")
            self.assertEqual(set(row["predictions"]["multigol"]["probabilities"]), {"1-2", "1-3", "3-5"})
            self.assertIn("under_over_2_5", row["predictions"])
        # Solo le quote: le statistiche (load_only, staccate) non vengono lette.
        self.assertEqual(feature.call_args.args[0]["statistics"], [])

    def test_rows_without_match_odds_or_predictions_are_left_alone(self):
        existing = {"probabilities": {"1-1": 1.0}, "model_name": "x", "run_id": "old"}
        rows = [
            {"fixture_id": 1, "predictions": {}},  # nessun match a DB
            {"fixture_id": 2},  # elenco senza predizioni
            {"fixture_id": 3, "predictions": {"risultato_esatto": existing}},
        ]
        self._run(rows, {2: self._match(2), 3: self._match(3)})
        self.assertEqual(rows[0]["predictions"], {})
        self.assertNotIn("predictions", rows[1])
        self.assertIs(rows[2]["predictions"]["risultato_esatto"], existing)
        self.assertIn("multigol", rows[2]["predictions"])

    def test_missing_odds_row_leaves_keys_out(self):
        rows = [{"fixture_id": 1, "predictions": {}}]
        self._run(rows, {1: self._match(1)}, row=None)
        self.assertEqual(rows[0]["predictions"], {})
