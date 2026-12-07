"""Derivazioni 1X2 -> dc/DNB, calibrazione con coda temporale, Elo/Dixon-Coles
point-in-time e mercati derivati del gate (senza DB)."""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.ml.evaluation.same_fold_gate import market_fair_probability
from src.ml.experts.team_strength.pit_strength import (
    FEATURE_COLUMNS,
    compute_pit_strength_features,
    dixon_coles_1x2,
)
from src.ml.markets.esiti_derivations import (
    Derived1x2Binary,
    TemporalHoldoutCalibrated,
    dc_1x_from_1x2,
    dnb_home_from_1x2,
    label_1x2,
    market_fair_1x2,
)


class TestDerivations(unittest.TestCase):
    def test_label_1x2(self):
        self.assertEqual(label_1x2([2, 1, 0], [1, 1, 3]).tolist(), [0, 1, 2])

    def test_dc_is_sum_and_not_below_home(self):
        ph, pd_, pa = np.array([0.5, 0.2]), np.array([0.3, 0.3]), np.array([0.2, 0.5])
        dc = dc_1x_from_1x2(ph, pd_, pa)
        np.testing.assert_allclose(dc, [0.8, 0.5])
        self.assertTrue((dc >= ph).all())

    def test_dnb_removes_draw(self):
        dnb = dnb_home_from_1x2(np.array([0.5, 0.0]), np.array([0.3, 1.0]), np.array([0.2, 0.0]))
        np.testing.assert_allclose(dnb, [0.5 / 0.7, 0.5])  # P(1)+P(2)=0 -> 0.5

    def test_market_fair_1x2_renormalizes_and_flags_missing(self):
        f = pd.DataFrame({"prob_norm_home": [0.5, 0.0], "prob_norm_draw": [0.3, 0.3], "prob_norm_away": [0.3, 0.3]})
        out = market_fair_1x2(f)
        self.assertAlmostEqual(float(out.iloc[0].sum()), 1.0)
        self.assertTrue(out.iloc[1].isna().all())

    def test_gate_derived_markets(self):
        X = pd.DataFrame({"prob_norm_home": [0.5], "prob_norm_draw": [0.3], "prob_norm_away": [0.2]})
        p, why = market_fair_probability(X, "dc_from_1x2")
        self.assertIsNone(why)
        self.assertAlmostEqual(float(p.iloc[0]), 0.8)
        p, _ = market_fair_probability(X, "dnb")
        self.assertAlmostEqual(float(p.iloc[0]), 0.5 / 0.7)
        _, why = market_fair_probability(X.drop(columns=["prob_norm_draw"]), "dnb")
        self.assertIsNotNone(why)


class TestDerived1x2Binary(unittest.TestCase):
    def _data(self, n=300):
        rng = np.random.default_rng(0)
        x = rng.normal(size=n)
        y3 = np.where(x > 0.5, 0, np.where(x < -0.5, 2, 1))
        return pd.DataFrame({"x": x, "y_1x2": y3}), y3

    def test_1x_and_dnb_probabilities(self):
        X, y3 = self._data()
        for outcome in ("1x", "dnb"):
            m = Derived1x2Binary(LogisticRegression(max_iter=500), outcome=outcome).fit(X, (y3 <= 1).astype(int))
            p = m.predict_proba(X)
            self.assertEqual(p.shape, (len(X), 2))
            np.testing.assert_allclose(p.sum(axis=1), 1.0)
        full = LogisticRegression(max_iter=500).fit(X[["x"]], y3).predict_proba(X[["x"]])
        m1x = Derived1x2Binary(LogisticRegression(max_iter=500), outcome="1x").fit(X, None)
        np.testing.assert_allclose(m1x.predict_proba(X)[:, 1], full[:, 0] + full[:, 1])

    def test_missing_label_column_and_bad_outcome(self):
        X, _ = self._data()
        with self.assertRaises(ValueError):
            Derived1x2Binary(LogisticRegression(), label_column="zz").fit(X, None)
        with self.assertRaises(ValueError):
            Derived1x2Binary(LogisticRegression(), outcome="boh").fit(X, None)


class TestTemporalHoldoutCalibrated(unittest.TestCase):
    def test_calibrator_trained_only_on_tail(self):
        rng = np.random.default_rng(1)
        n = 400
        X = pd.DataFrame({"x": rng.normal(size=n)})
        y = (rng.random(n) < 1 / (1 + np.exp(-2 * X["x"]))).astype(int)
        m = TemporalHoldoutCalibrated(LogisticRegression(), holdout_frac=0.25).fit(X, y)
        self.assertEqual(len(m.model_.coef_[0]), 1)
        p = m.predict_proba(X)
        self.assertTrue(((p > 0) & (p < 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        # il modello base non ha visto la coda: i suoi coefficienti coincidono con un fit sulle prime 300 righe
        ref = LogisticRegression().fit(X.iloc[:300], y.iloc[:300])
        np.testing.assert_allclose(m.model_.coef_, ref.coef_)

    def test_single_class_tail_rejected(self):
        X = pd.DataFrame({"x": np.arange(100.0)})
        y = np.r_[np.tile([0, 1], 37), np.zeros(26, dtype=int)]
        with self.assertRaises(ValueError):
            TemporalHoldoutCalibrated(LogisticRegression(), holdout_frac=0.25).fit(X, y)


class TestPitStrength(unittest.TestCase):
    def _matches(self):
        return pd.DataFrame({
            "id_fixture": [1, 2, 3, 4],
            "date": ["2024-01-01T15:00:00+00:00", "2024-01-08T15:00:00+00:00",
                     "2024-01-08T15:00:00+00:00", "2024-01-15T15:00:00+00:00"],
            "home_id": [10, 10, 30, 10],
            "away_id": [20, 30, 20, 20],
            "goals_home": [3, 1, 0, 2],
            "goals_away": [0, 1, 0, 2],
        })

    def test_pre_match_state_has_no_future(self):
        f = compute_pit_strength_features(self._matches())
        self.assertEqual(list(f.columns), list(FEATURE_COLUMNS))
        self.assertEqual(f.loc[1, "elo_home"], 1500.0)  # primo incontro: stato iniziale
        self.assertEqual(f.loc[1, "elo_n_home"], 0)
        self.assertGreater(f.loc[2, "elo_home"], 1500.0)  # 10 ha vinto 3-0 prima
        self.assertEqual(f.loc[2, "elo_n_home"], 1)

    def test_same_timestamp_matches_do_not_see_each_other(self):
        f = compute_pit_strength_features(self._matches())
        # fixture 2 e 3 sono alla stessa ora: la 20 gioca in 3 ma la sua forza viene dalla sola partita 1
        self.assertEqual(f.loc[3, "elo_n_away"], 1)
        self.assertEqual(f.loc[3, "elo_n_home"], 0)

    def test_changing_a_future_result_does_not_change_past_features(self):
        a = self._matches()
        b = a.copy()
        b.loc[3, ["goals_home", "goals_away"]] = [9, 0]  # ultima partita
        fa, fb = compute_pit_strength_features(a), compute_pit_strength_features(b)
        pd.testing.assert_frame_equal(fa.loc[[1, 2, 3, 4]], fb.loc[[1, 2, 3, 4]])  # la 4 e' pre-partita

    def test_unplayed_match_does_not_update_state(self):
        m = self._matches()
        m.loc[0, ["goals_home", "goals_away"]] = [np.nan, np.nan]
        f = compute_pit_strength_features(m)
        self.assertEqual(f.loc[2, "elo_n_home"], 0)

    def test_dixon_coles_probabilities_sum_to_one(self):
        h, d, a = dixon_coles_1x2(1.8, 0.9)
        self.assertAlmostEqual(h + d + a, 1.0, places=9)
        self.assertGreater(h, a)

    def test_missing_columns_raises(self):
        with self.assertRaises(ValueError):
            compute_pit_strength_features(self._matches().drop(columns=["goals_home"]))


if __name__ == "__main__":
    unittest.main()
