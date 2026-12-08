"""Matrice di confusione, accuracy e classification report salvati nelle metriche di ogni addestramento
(1x2, 1x2 live, BTTS, totals, stacking, calibrazione oracle) + funzione multiclasse."""

from __future__ import annotations

import json
import unittest
from unittest import mock

import numpy as np

from src.ml.evaluation.classification_report import (
    compute_multiclass_classification_summary,
    safe_multiclass_classification,
)
from src.ml.ensemble.oracle_calibration import run_oracle_ensemble_calibration
from src.ml.ensemble.stacking import run_stacking_benchmark
from src.ml.live.live_match_outcome_model import OUTCOME_LABELS as LIVE_LABELS
from src.ml.live.live_match_outcome_model import train_live_match_outcome_model
from src.ml.markets.btts.btts_market import run_btts_benchmark
from src.ml.markets.market_1x2 import OUTCOME_LABELS, build_1x2_dataset_from_records, train_market_1x2
from src.ml.markets.totals.totals_market import THRESHOLD_LABELS, run_totals_benchmark
from tests.service.btts_market_test import _fitted_direct_expert
from tests.service.btts_market_test import _synthetic_matches as btts_matches
from tests.service.ensemble_stacking_test import _synthetic_meta_features
from tests.service.live_match_outcome_model_test import _synthetic_live_frame
from tests.service.market_1x2_test import _synthetic_matches as matches_1x2
from tests.service.totals_market_test import _synthetic_matches as totals_matches


def _assert_multiclass_consistent(test, summary, labels, n_rows=None):
    test.assertIsNotNone(summary)
    test.assertEqual(summary["status"], "ok")
    matrix = np.array(summary["confusion_matrix"]["matrix"])
    test.assertEqual(matrix.shape, (len(labels), len(labels)))
    test.assertEqual(int(matrix.sum()), summary["sample_size"])
    if n_rows is not None:
        test.assertEqual(summary["sample_size"], n_rows)
    test.assertAlmostEqual(summary["accuracy"], np.trace(matrix) / matrix.sum(), places=9)
    test.assertEqual(set(summary["per_class"]), set(labels))
    for key in ("macro", "weighted"):
        test.assertEqual(set(summary[key]), {"precision", "recall", "f1", "support"})
    json.dumps(summary)


def _assert_binary_consistent(test, summary):
    test.assertIsNotNone(summary)
    test.assertEqual(summary["status"], "ok")
    for block in summary["thresholds"].values():
        cm = block["confusion_matrix"]
        total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        test.assertEqual(total, summary["sample_size"])
        test.assertAlmostEqual(block["accuracy"], (cm["tn"] + cm["tp"]) / total, places=9)
    json.dumps(summary)


class MulticlassSummaryTest(unittest.TestCase):
    def test_known_values(self):
        labels = ["H", "D", "A"]
        y = ["H", "H", "D", "A", "A", "A"]
        proba = np.array(
            [
                [0.7, 0.2, 0.1],  # H -> H
                [0.2, 0.5, 0.3],  # H -> D
                [0.1, 0.8, 0.1],  # D -> D
                [0.1, 0.1, 0.8],  # A -> A
                [0.6, 0.2, 0.2],  # A -> H
                [0.1, 0.2, 0.7],  # A -> A
            ]
        )
        s = compute_multiclass_classification_summary(y, proba, labels)
        self.assertEqual(s["confusion_matrix"]["matrix"], [[1, 1, 0], [0, 1, 0], [1, 0, 2]])
        self.assertEqual(s["confusion_matrix"]["labels"], labels)
        self.assertAlmostEqual(s["accuracy"], 4 / 6)
        self.assertAlmostEqual(s["majority_accuracy"], 3 / 6)
        self.assertAlmostEqual(s["per_class"]["A"]["recall"], 2 / 3)
        self.assertAlmostEqual(s["per_class"]["D"]["precision"], 1 / 2)
        self.assertEqual(s["per_class"]["H"]["support"], 2)
        self.assertEqual(s["weighted"]["support"], 6)
        _assert_multiclass_consistent(self, s, labels, n_rows=6)

    def test_class_never_predicted_does_not_break(self):
        s = compute_multiclass_classification_summary(
            ["H", "D", "A"], np.array([[0.9, 0.05, 0.05]] * 3), ["H", "D", "A"]
        )
        self.assertEqual(s["per_class"]["D"]["f1"], 0.0)
        self.assertEqual(s["confusion_matrix"]["matrix"][0], [1, 0, 0])

    def test_single_class_and_bad_shape(self):
        s = compute_multiclass_classification_summary(["H", "H"], np.array([[1, 0, 0]] * 2), ["H", "D", "A"])
        self.assertEqual(s["status"], "single_class")
        self.assertIsNone(safe_multiclass_classification(["H", "D"], np.zeros((3, 3)), ["H", "D", "A"]))


class RunMetricsContainClassificationTest(unittest.TestCase):
    def test_market_1x2(self):
        df = build_1x2_dataset_from_records(matches_1x2(n=220))
        result = train_market_1x2(frame=df, save_model=False)
        champion_payload = result.details["models"][result.champion]
        self.assertIn("classification", champion_payload)
        _assert_multiclass_consistent(self, champion_payload["classification"], list(OUTCOME_LABELS))

    def test_market_1x2_registers_classification_in_metrics(self):
        df = build_1x2_dataset_from_records(matches_1x2(n=220))
        with mock.patch("src.ml.markets.market_1x2.ModelRegistry") as registry_cls, mock.patch(
            "src.ml.markets.market_1x2.joblib.dump"
        ), mock.patch("src.ml.markets.market_1x2.os.makedirs"):
            registry_cls.return_value.register.return_value = {"stage": "candidate"}
            train_market_1x2(frame=df, save_model=True)
        metrics = registry_cls.return_value.register.call_args.kwargs["metrics"]
        _assert_multiclass_consistent(self, metrics["classification"], list(OUTCOME_LABELS))

    def test_live_match_outcome(self):
        df = _synthetic_live_frame(n_matches=40)
        result = train_live_match_outcome_model(
            frame=df, save_model=False, n_splits=3, min_train_matches=15, min_valid_matches=5
        )
        champion_payload = result.details["models"][result.champion]
        _assert_multiclass_consistent(self, champion_payload["classification"], list(LIVE_LABELS))

    def test_btts_registers_classification(self):
        matches = btts_matches(n=220)
        with mock.patch("src.ml.markets.btts.btts_market.ModelRegistry") as registry_cls, mock.patch(
            "src.ml.markets.btts.btts_market.joblib.dump"
        ), mock.patch("src.ml.markets.btts.btts_market.os.makedirs"):
            registry_cls.return_value.register.return_value = {"stage": "candidate"}
            run_btts_benchmark(matches=matches, direct_expert=_fitted_direct_expert(matches), save_model=True)
        metrics = registry_cls.return_value.register.call_args.kwargs["metrics"]
        _assert_binary_consistent(self, metrics["classification"])

    def test_totals_has_one_section_per_line(self):
        result = run_totals_benchmark(matches=totals_matches(n=280), save_model=False)
        classification = result.details["classification"]
        self.assertEqual(set(classification), set(THRESHOLD_LABELS))
        for label in THRESHOLD_LABELS:
            _assert_binary_consistent(self, classification[label])

    def test_stacking_registers_classification(self):
        meta_features, y, prediction_at = _synthetic_meta_features()
        with mock.patch("src.ml.ensemble.stacking.ModelRegistry") as registry_cls, mock.patch(
            "src.ml.ensemble.stacking.joblib.dump"
        ), mock.patch("src.ml.ensemble.stacking.os.makedirs"):
            registry_cls.return_value.register.return_value = {"stage": "candidate"}
            run_stacking_benchmark(
                market="btts", meta_features=meta_features, y_true=y, prediction_at=prediction_at, save_model=True
            )
        metrics = registry_cls.return_value.register.call_args.kwargs["metrics"]
        _assert_binary_consistent(self, metrics["classification"])

    def test_oracle_registers_classification(self):
        meta_features, y, prediction_at = _synthetic_meta_features()
        with mock.patch("src.ml.ensemble.oracle_calibration.ModelRegistry") as registry_cls, mock.patch(
            "src.ml.ensemble.oracle_calibration.joblib.dump"
        ), mock.patch("src.ml.ensemble.oracle_calibration.os.makedirs"):
            registry_cls.return_value.register.return_value = {"stage": "candidate"}
            run_oracle_ensemble_calibration(
                market="btts", meta_features=meta_features, y_true=y, prediction_at=prediction_at, save_model=True
            )
        metrics = registry_cls.return_value.register.call_args.kwargs["metrics"]
        _assert_binary_consistent(self, metrics["classification"])


if __name__ == "__main__":
    unittest.main()
