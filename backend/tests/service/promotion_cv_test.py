"""Validazione temporale del gate di promozione e della ricerca (promotion_cv)."""
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, compare_on_same_folds, market_fair_probability
from src.ml.registry.promotion_policy import (
    PromotionPolicy,
    compare_candidate_to_production,
    evaluate_promotion,
)
from src.ml.validation.promotion_cv import (
    TemporalExpandingCV,
    assert_no_lookahead,
    resolve_promotion_cv,
    stratified_shuffle_splits,
    temporal_expanding_splits,
)
from src.service_ia.config.app_config import load_app_config
from src.service_ia.training.train_multi_market import _build_temporal_cv
from src.service_ia.training.utility_training.fit_utility import FitUtility


def _shuffled_dates(n=300, seed=0):
    """Date giornaliere con DUE partite per giorno, in ordine MESCOLATO."""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n // 2, freq="D", tz="UTC").repeat(2)
    return pd.Series(dates).sample(frac=1.0, random_state=rng).reset_index(drop=True)


def _dataset(n=400, seed=1):
    rng = np.random.RandomState(seed)
    dates = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC"))
    f1, f2, noise = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    logit = 1.6 * f1 + 0.8 * f2
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int))
    X = pd.DataFrame({"f1": f1, "f2": f2, "noise": noise})
    return X, y, dates


class TestTemporalSplits(unittest.TestCase):
    def test_folds_are_ordered_and_have_no_future_training_rows(self):
        dates = _shuffled_dates()
        splits = temporal_expanding_splits(dates, n_splits=5)
        self.assertGreaterEqual(len(splits), 3)
        assert_no_lookahead(dates, splits)  # solleva se un training non precede il test

        arr = pd.to_datetime(dates, utc=True).to_numpy()
        prev_test_end = None
        prev_train_size = 0
        for train_idx, test_idx in splits:
            self.assertLess(arr[train_idx].max(), arr[test_idx].min())
            self.assertEqual(len(np.intersect1d(train_idx, test_idx)), 0)
            self.assertGreater(len(train_idx), prev_train_size)  # espansivo
            prev_train_size = len(train_idx)
            if prev_test_end is not None:
                self.assertGreaterEqual(arr[test_idx].min(), prev_test_end)  # finestre di test avanzano
            prev_test_end = arr[test_idx].max()

    def test_ties_on_same_date_are_never_split_across_train_and_test(self):
        dates = pd.Series(pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC").repeat(5))
        for train_idx, test_idx in temporal_expanding_splits(dates, n_splits=4, min_train_size=100, min_valid_size=40):
            self.assertEqual(
                set(pd.to_datetime(dates.iloc[train_idx]).tolist()) & set(pd.to_datetime(dates.iloc[test_idx]).tolist()),
                set(),
            )

    def test_stratified_shuffle_is_detected_as_leaking(self):
        dates = _shuffled_dates()
        y = np.tile([0, 1], len(dates) // 2)
        with self.assertRaises(ValueError):
            assert_no_lookahead(dates, stratified_shuffle_splits(y))

    def test_too_few_rows_give_no_splits(self):
        self.assertEqual(temporal_expanding_splits(pd.date_range("2024-01-01", periods=20, tz="UTC")), [])

    def test_missing_dates_fail_loudly(self):
        with self.assertRaises(ValueError):
            temporal_expanding_splits([pd.Timestamp("2024-01-01", tz="UTC")] * 50 + [None] * 50)

    def test_sklearn_splitter_works_in_grid_search(self):
        X, y, dates = _dataset()
        cv = TemporalExpandingCV(dates, n_splits=4)
        self.assertEqual(cv.get_n_splits(), len(list(cv.split(X, y))))
        search = GridSearchCV(LogisticRegression(max_iter=500), {"C": [0.1, 1.0]}, cv=cv, scoring="neg_log_loss")
        search.fit(X, y)
        self.assertIn(search.best_params_["C"], (0.1, 1.0))


class TestPromotionCvSetting(unittest.TestCase):
    def test_default_is_temporal_and_env_and_explicit_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PROMOTION_CV", None)
            self.assertEqual(resolve_promotion_cv(), "temporal")
            self.assertEqual(load_app_config().promotion_cv, "temporal")
            os.environ["PROMOTION_CV"] = "stratified_shuffle"
            self.assertEqual(resolve_promotion_cv(), "stratified_shuffle")
            self.assertEqual(load_app_config().promotion_cv, "stratified_shuffle")
            self.assertEqual(resolve_promotion_cv("temporal"), "temporal")

    def test_unknown_value_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_promotion_cv("kfold")

    def test_build_temporal_cv_follows_the_setting(self):
        X, y, dates = _dataset(n=300)
        df = pd.DataFrame({"prediction_at": dates, "y": y})
        temporal = _build_temporal_cv(df, promotion_cv="temporal")
        assert_no_lookahead(df["prediction_at"], temporal)
        legacy = _build_temporal_cv(df, promotion_cv="stratified_shuffle")
        with self.assertRaises(ValueError):
            assert_no_lookahead(df["prediction_at"], legacy)


class TestFitUtilityTemporal(unittest.TestCase):
    def test_default_cv_is_temporal_and_cross_2_evaluates_only_future_rows(self):
        X, y, dates = _dataset()
        X = X.assign(prediction_at=dates)
        util = FitUtility(X=X.drop(columns="prediction_at").assign(prediction_at=dates), y=y)
        cv = util.default_cv()
        self.assertTrue(getattr(cv, "is_temporal", False))
        assert_no_lookahead(dates, list(cv.split(X, y)))

        util = FitUtility(X=X[["f1", "f2", "noise"]], y=y, dates=dates)
        result = util.cross_2(LogisticRegression(max_iter=500), des="t")
        n_test = sum(len(te) for _, te in util.default_cv().split(X, y))
        self.assertEqual(len(result["cross_val_predict"]), n_test)
        self.assertLess(n_test, len(y))  # le prime righe non sono mai in test

    def test_legacy_option_keeps_stratified_shuffle(self):
        X, y, dates = _dataset()
        util = FitUtility(X=X, y=y, promotion_cv="stratified_shuffle")
        self.assertEqual(type(util.default_cv()).__name__, "StratifiedKFold")
        result = util.cross_2(LogisticRegression(max_iter=500), des="t")
        self.assertEqual(len(result["cross_val_predict"]), len(y))


class TestSameFoldGate(unittest.TestCase):
    def _run(self, **overrides):
        X, y, dates = _dataset()
        X = X.assign(prob_norm_over_2_5=np.clip(0.5 + 0.1 * X["f1"], 0.05, 0.95))
        splits = [(tr.tolist(), te.tolist()) for tr, te in temporal_expanding_splits(dates, n_splits=4)]
        kwargs = dict(
            market="under_over_2_5", X=X, y=y, splits=splits,
            candidate_estimator=LogisticRegression(max_iter=500),
            candidate_columns=["f1", "f2"],
            production_estimator=LogisticRegression(max_iter=500),
            production_columns=["f1", "f2"],
            production_run_id="prod_1",
        )
        kwargs.update(overrides)
        return compare_on_same_folds(**kwargs)

    def test_worse_candidate_is_rejected(self):
        out = self._run(candidate_columns=["noise"])  # produzione usa le feature informative
        self.assertIs(out["passed"], False)
        self.assertGreater(out["delta_vs_production"]["log_loss"], 0)
        self.assertTrue(any("log loss" in r for r in out["reasons"]))
        self.assertEqual(out["n_folds"], 4)

    def test_equal_candidate_passes_and_uses_same_rows(self):
        out = self._run()
        self.assertIs(out["passed"], True)
        self.assertAlmostEqual(out["delta_vs_production"]["log_loss"], 0.0, places=9)
        self.assertEqual(out["candidate"]["pooled"]["sample_size"], out["production"]["pooled"]["sample_size"])

    def test_equivalent_refresh_within_tolerance_passes_but_real_worsening_is_blocked(self):
        # stessa ricetta, regolarizzazione appena diversa: peggioramento di rumore (< 0,0005) -> passa
        out = self._run(candidate_estimator=LogisticRegression(C=0.95, max_iter=500))
        self.assertGreater(out["delta_vs_production"]["log_loss"], 0)
        self.assertLess(out["delta_vs_production"]["log_loss"], SameFoldGatePolicy().max_log_loss_worsening)
        self.assertIs(out["passed"], True)
        # peggioramento oltre la tolleranza -> resta bloccato
        out = self._run(candidate_estimator=LogisticRegression(C=0.8, max_iter=500))
        self.assertGreater(out["delta_vs_production"]["log_loss"], SameFoldGatePolicy().max_log_loss_worsening)
        self.assertIs(out["passed"], False)

    def test_better_candidate_than_noisy_production_passes(self):
        out = self._run(production_columns=["noise"])
        self.assertIs(out["passed"], True)
        self.assertLess(out["delta_vs_production"]["log_loss"], 0)

    def test_market_probability_is_compared_when_odds_exist(self):
        out = self._run()
        self.assertIsNotNone(out["market"])
        self.assertEqual(out["market"]["rows"], out["rows_evaluated"])
        self.assertIn("log_loss", out["market"]["market"])
        self.assertIsNone(out["market_comparison_reason"])

    def test_market_comparison_not_possible_is_stated_not_forced(self):
        X, _, _ = _dataset()
        p, why = market_fair_probability(X, "dc")
        self.assertIsNone(p)
        self.assertIn("1X", why)
        out = self._run(market="dc")
        self.assertIsNone(out["market"])
        self.assertTrue(out["market_comparison_reason"])
        out_no_cols = self._run(market="goal_no_goal")
        self.assertIsNone(out_no_cols["market"])
        self.assertIn("prob_norm_goal", out_no_cols["market_comparison_reason"])

    def test_without_production_there_is_no_verdict(self):
        out = self._run(production_estimator=None, production_columns=None,
                        production_unavailable_reason="nessun modello in produzione")
        self.assertIsNone(out["passed"])
        self.assertIn("nessun modello in produzione", out["reasons"])

    def test_require_beat_market_blocks_when_not_better(self):
        out = self._run(policy=SameFoldGatePolicy(require_beat_market=True),
                        candidate_columns=["noise"], production_columns=["noise"])
        self.assertIs(out["passed"], False)


class TestPromotionPolicyUsesSameFolds(unittest.TestCase):
    PROD = {"selection_score": 0.60, "log_loss": 0.60, "brier": 0.2, "ece": 0.02, "sample_size": 500}

    def _cand(self, passed, run_id="prod_1"):
        return {
            "selection_score": 0.99,  # il vecchio confronto direbbe "meglio": non deve contare
            "log_loss": 0.50, "brier": 0.15, "ece": 0.01, "sample_size": 500,
            "same_fold_gate": {
                "cv": "temporal", "passed": passed, "production_run_id": run_id,
                "delta_vs_production": {"log_loss": 0.03 if not passed else -0.01},
                "reasons": ["log loss peggiore del modello in uso (+0.0300)"] if not passed else [],
            },
        }

    def test_gate_rejects_candidate_worse_on_same_folds_despite_higher_stored_score(self):
        ev = evaluate_promotion(self._cand(False), self.PROD, "production", production_run_id="prod_1")
        self.assertFalse(ev.allowed)
        self.assertEqual(ev.comparison.method, "same_folds_temporal")
        self.assertTrue(any("comparison_failed" in r for r in ev.blocking_reasons))

    def test_gate_accepts_candidate_not_worse_on_same_folds(self):
        ev = evaluate_promotion(self._cand(True), self.PROD, "production", production_run_id="prod_1")
        self.assertTrue(ev.allowed)
        self.assertGreater(ev.comparison.delta, 0)

    def test_stale_comparison_falls_back_and_can_be_made_fatal(self):
        stale = self._cand(True, run_id="old_prod")
        legacy = compare_candidate_to_production(stale, self.PROD, production_run_id="prod_1")
        self.assertNotEqual(legacy.method, "same_folds_temporal")
        strict = compare_candidate_to_production(
            stale, self.PROD, PromotionPolicy(require_same_fold_comparison=True), production_run_id="prod_1")
        self.assertFalse(strict.passed)
        self.assertEqual(strict.method, "same_folds_required_missing")

    def test_missing_comparison_keeps_legacy_behaviour_by_default(self):
        cand = {k: v for k, v in self._cand(True).items() if k != "same_fold_gate"}
        res = compare_candidate_to_production(cand, self.PROD)
        self.assertEqual(res.method, "selection_score")
        self.assertTrue(res.passed)


class TestTrainMarketWritesSameFoldGate(unittest.TestCase):
    def test_train_market_compares_with_production_before_saving(self):
        from src.service_ia.training import train_multi_market as tmm

        rng = np.random.RandomState(0)
        n = 300
        df = pd.DataFrame({
            "id_fixture": range(n), "season": 2024, "league": 39, "market": "under_over_2_5",
            "prediction_at": pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"),
            "f1": rng.normal(size=n), "f2": rng.normal(size=n),
        })
        df["prob_norm_over_2_5"] = np.clip(0.5 + 0.1 * df.f1, 0.05, 0.95)
        df["y"] = (df.f1 + rng.normal(size=n) * 0.7 > 0).astype(int)
        production = LogisticRegression(max_iter=500).fit(df[["f1", "f2"]], df.y)
        saved = {}

        class FakeRegistry:
            def get_production(self, market=None):
                return {"run_id": "p1", "model_path": "best_models/x.pkl", "feature_names": ["f1", "f2"]}

        class FakeSaver:
            def __init__(self, **kwargs):
                saved.update(kwargs)

            def save_model(self, **kwargs):
                pass

        with mock.patch.object(tmm, "FilterMarketService") as fms, \
                mock.patch("src.service_ia.training.model_registry.ModelRegistry", return_value=FakeRegistry()), \
                mock.patch("src.service_ia.training.model_paths.load_expert_estimator", return_value=production), \
                mock.patch.object(tmm, "SaveLoad", FakeSaver), \
                mock.patch.object(tmm.bucket_store, "put_joblib"):
            fms.return_value.build_dataset.return_value = df
            result = tmm.train_market("under_over_2_5", search_strategy="random", random_search_iter=1, feature_set="legacy")

        gate = saved["metrics"]["same_fold_gate"]
        self.assertEqual(result.status, "trained")
        self.assertEqual(saved["metrics"]["promotion_cv"], "temporal")
        self.assertEqual(gate["production_run_id"], "p1")
        self.assertIsNotNone(gate["passed"])
        self.assertIsNotNone(gate["market"])  # quote presenti -> confronto col mercato
        cls = saved["metrics"]["classification"]
        self.assertEqual(cls["status"], "ok")
        standard = cls["thresholds"]["standard"]
        self.assertEqual(standard["threshold"], 0.5)
        self.assertEqual(sum(standard["confusion_matrix"].values()), gate["rows_evaluated"])
        self.assertIn("accuracy", standard)
        self.assertIn("f1", standard["class1"])


class TestSameFoldGateMetricsCard(unittest.TestCase):
    _run = TestSameFoldGate._run

    def test_card_for_candidate_and_production(self):
        out = self._run()
        card, prod = out["metrics_card"], out["production_metrics_card"]
        self.assertEqual(card["status"], "ok")
        self.assertEqual(card["sample_size"], out["rows_evaluated"])
        self.assertIn("confusion_matrix", card["classification"]["thresholds"]["standard"])
        self.assertEqual(card["base_rate"]["source"], "frequenza storica precedente")
        self.assertIn("market", card)  # prob_norm_over_2_5 nel dataset di prova
        self.assertEqual(prod["status"], "ok")

    def test_card_without_production(self):
        out = self._run(production_estimator=None, production_columns=None)
        self.assertEqual(out["metrics_card"]["status"], "ok")
        self.assertNotIn("production_metrics_card", out)


if __name__ == "__main__":
    unittest.main()
