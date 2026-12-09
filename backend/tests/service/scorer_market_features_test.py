import math
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.data.player.market_features import MARKET_FEATURES, add_market_features
from src.data.player.scoring_dataset import FEATURE_COLUMNS_V2, FEATURE_COLUMNS_V3, TARGET
from src.service_ia.scorer import model_store as ms


class _Const:
    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), 1 - self.value), np.full(len(x), self.value)])


def _bundle(columns, value, fallback=None):
    return {"model": _Const(value), "medians": pd.Series(0.0, index=columns), "feature_columns": list(columns),
            "fallback": fallback}


def _players(n=4):
    return pd.DataFrame({
        "fixture_id": [1, 1, 2, 3][:n], "is_home": [1, 0, 1, 0][:n],
        "avg_minutes_last5": [90.0, 45.0, 90.0, np.nan][:n], "team_gf10": [1.5, 1.0, 0.1, 1.2][:n],
        "rate_last10_shrunk": [0.4, 0.2, 0.3, 0.5][:n],
    })


class TestAddMarketFeatures(unittest.TestCase):
    def test_team_and_opponent_lambdas_follow_the_side(self):
        lam = pd.DataFrame({"fixture_id": [1, 2], "mkt_lam_home": [1.8, 1.2], "mkt_lam_away": [0.9, 1.1]})
        out = add_market_features(_players(), lam)

        self.assertEqual(list(out["team_lam_mkt"][:3]), [1.8, 0.9, 1.2])
        self.assertEqual(list(out["opp_lam_mkt"][:3]), [0.9, 1.8, 1.1])
        self.assertEqual(list(out["mkt_known"]), [1, 1, 1, 0])
        self.assertTrue(math.isnan(out["team_lam_mkt"].iloc[3]))

    def test_poisson_prior_and_ratio(self):
        lam = pd.DataFrame({"fixture_id": [1, 2], "mkt_lam_home": [1.8, 1.2], "mkt_lam_away": [0.9, 1.1]})
        out = add_market_features(_players(), lam)

        self.assertAlmostEqual(out["mkt_team_ratio"].iloc[0], 1.8 / 1.5)
        self.assertAlmostEqual(out["mkt_team_ratio"].iloc[2], 1.2 / 0.3)  # gol fatti ristretti a 0,3
        self.assertAlmostEqual(out["p_poisson_mkt"].iloc[1], 1 - math.exp(-0.2 * 0.5 * 0.9 / 1.0))
        self.assertEqual(len(out), 4)
        self.assertTrue(set(MARKET_FEATURES) <= set(out.columns))


class TestActiveColumns(unittest.TestCase):
    def test_market_columns_on_by_default_with_v3(self):
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3", "SCORER_MARKET_FEATURES": "1"}):
            self.assertEqual(ms.active_columns(), list(FEATURE_COLUMNS_V3) + MARKET_FEATURES)
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3"}):
            os.environ.pop("SCORER_MARKET_FEATURES", None)
            self.assertEqual(ms.active_columns(), list(FEATURE_COLUMNS_V3) + MARKET_FEATURES)  # acceso di default
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3", "SCORER_MARKET_FEATURES": "0"}):
            self.assertEqual(ms.active_columns(), list(FEATURE_COLUMNS_V3))
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v2", "SCORER_MARKET_FEATURES": "1"}):
            self.assertEqual(ms.active_columns(), list(FEATURE_COLUMNS_V2))


class TestPredictWithFallback(unittest.TestCase):
    def setUp(self):
        base = ["is_home"]
        self.bundle = _bundle(base + MARKET_FEATURES, 0.30, fallback=_bundle(base, 0.10))

    def test_rows_without_odds_use_the_fallback(self):
        lam = pd.DataFrame({"fixture_id": [1], "mkt_lam_home": [1.8], "mkt_lam_away": [0.9]})
        frame = add_market_features(_players(), lam)
        p = ms.predict_proba(self.bundle, frame)
        np.testing.assert_allclose(p, [0.30, 0.30, 0.10, 0.10])

    def test_frame_without_market_columns_uses_only_the_fallback(self):
        np.testing.assert_allclose(ms.predict_proba(self.bundle, _players()), [0.10] * 4)

    def test_bundle_without_fallback_is_unchanged(self):
        bundle = _bundle(["is_home"], 0.2)
        np.testing.assert_allclose(ms.predict_proba(bundle, _players()), [0.2] * 4)


class TestTrainBundleFallback(unittest.TestCase):
    def test_market_columns_train_a_fallback_without_them(self):
        rng = np.random.RandomState(0)
        n = 400
        frame = add_market_features(
            pd.DataFrame({
                "fixture_id": np.arange(n), "is_home": rng.randint(0, 2, n),
                "avg_minutes_last5": rng.uniform(0, 90, n), "team_gf10": rng.uniform(0.5, 2.5, n),
                "rate_last10_shrunk": rng.uniform(0, 0.6, n),
                "match_date": pd.date_range("2025-01-01", periods=n, freq="D"),
                TARGET: rng.randint(0, 2, n), "player_id": np.arange(n),
            }),
            pd.DataFrame({"fixture_id": np.arange(0, n, 2), "mkt_lam_home": 1.5, "mkt_lam_away": 1.1}),
        )
        columns = ["is_home", "rate_last10_shrunk"] + MARKET_FEATURES
        with mock.patch.object(ms, "MIN_TRAIN_ROWS", 10):
            bundle = ms.train_bundle(frame, "logreg", columns)

        self.assertEqual(bundle["fallback"]["feature_columns"], ["is_home", "rate_last10_shrunk"])
        self.assertIsNone(bundle["fallback"]["fallback"])
        self.assertTrue(ms.bundle_uses_market(bundle))
        p = ms.predict_proba(bundle, frame)
        no_odds = frame["mkt_known"].to_numpy() == 0
        np.testing.assert_allclose(p[no_odds], ms.predict_proba(bundle["fallback"], frame[no_odds]))


if __name__ == "__main__":
    unittest.main()
