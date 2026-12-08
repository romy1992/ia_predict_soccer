"""1X2 a tre esiti: derivazioni (X2, 12, DNB trasferta), stimatori sulle quote di mercato,
forma sui punti, RPS e mercati derivati del gate (senza DB)."""
import unittest

import numpy as np
import pandas as pd

from src.ml.evaluation.multiclass_probability_metrics import ranked_probability_score
from src.ml.evaluation.same_fold_gate import market_fair_probability
from src.ml.markets.esiti_derivations import (
    DERIVED_OUTCOMES,
    Derived1x2Binary,
    binary_target_from_1x2,
    dc_12_from_1x2,
    dc_x2_from_1x2,
    dnb_away_from_1x2,
    dnb_home_from_1x2,
)
from src.ml.markets.tre_esiti_features import PPG_COLUMNS, compute_ppg_form
from src.ml.markets.tre_esiti_models import MarketBlend3, MarketLogit3, MulticlassTemporalCalibrated, market_log_probs


def _market_frame(n=900, seed=0):
    """Quote sintetiche: le probabilita' vere dipendono dalla forza; il mercato le vede con rumore e margine."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    raw = np.column_stack([np.exp(0.9 * s), np.full(n, 0.9), np.exp(-0.9 * s)])
    true = raw / raw.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in true])
    noisy = true * np.exp(rng.normal(scale=0.1, size=true.shape))
    fair = noisy / noisy.sum(axis=1, keepdims=True)
    frame = pd.DataFrame(fair, columns=["prob_norm_home", "prob_norm_draw", "prob_norm_away"])
    frame["extra"] = rng.normal(size=n)
    return frame, y


class TestDerivazioniNuove(unittest.TestCase):
    def test_x2_12_dnb_away_coerenti(self):
        ph, pd_, pa = np.array([0.5, 0.2]), np.array([0.3, 0.3]), np.array([0.2, 0.5])
        np.testing.assert_allclose(dc_x2_from_1x2(ph, pd_, pa), [0.5, 0.8])
        np.testing.assert_allclose(dc_12_from_1x2(ph, pd_, pa), [0.7, 0.7])
        np.testing.assert_allclose(dnb_home_from_1x2(ph, pd_, pa) + dnb_away_from_1x2(ph, pd_, pa), [1.0, 1.0])
        # 1X + X2 - X = 1; 1X = 12 + X - P(2)... verifica la identita' delle doppie chance
        one_x = DERIVED_OUTCOMES["1x"](ph, pd_, pa)
        x_two = DERIVED_OUTCOMES["x2"](ph, pd_, pa)
        np.testing.assert_allclose(one_x + x_two - pd_, [1.0, 1.0])
        self.assertTrue((one_x >= ph).all() and (x_two >= pa).all())

    def test_target_binari(self):
        y3 = [0, 1, 2]
        self.assertEqual(binary_target_from_1x2(y3, "home").tolist(), [1, 0, 0])
        self.assertEqual(binary_target_from_1x2(y3, "1x").tolist(), [1, 1, 0])
        self.assertEqual(binary_target_from_1x2(y3, "x2").tolist(), [0, 1, 1])
        self.assertEqual(binary_target_from_1x2(y3, "12").tolist(), [1, 0, 1])
        self.assertEqual(binary_target_from_1x2(y3, "dnb").tolist(), [1, -1, 0])
        self.assertEqual(binary_target_from_1x2(y3, "dnb_away").tolist(), [0, -1, 1])
        with self.assertRaises(ValueError):
            binary_target_from_1x2(y3, "boh")

    def test_gate_mercato_senza_margine_nuovi_esiti(self):
        X = pd.DataFrame({"prob_norm_home": [0.5], "prob_norm_draw": [0.3], "prob_norm_away": [0.2]})
        for name, atteso in (("dc_x2", 0.5), ("dc_12", 0.7), ("dnb_away", 0.2 / 0.7)):
            p, why = market_fair_probability(X, name)
            self.assertIsNone(why)
            self.assertAlmostEqual(float(p.iloc[0]), atteso)

    def test_rps(self):
        p = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertAlmostEqual(ranked_probability_score(np.array([0, 2]), p), 0.0)
        # sbagliare di due posti costa piu' che di uno
        near = ranked_probability_score(np.array([1]), np.array([[1.0, 0.0, 0.0]]))
        far = ranked_probability_score(np.array([2]), np.array([[1.0, 0.0, 0.0]]))
        self.assertGreater(far, near)


class TestStimatoriMercato(unittest.TestCase):
    def test_market_log_probs_rinormalizza_e_segnala_assenti(self):
        f = pd.DataFrame({"prob_norm_home": [0.5, 0.0], "prob_norm_draw": [0.3, 0.3], "prob_norm_away": [0.3, 0.3]})
        z = market_log_probs(f)
        self.assertAlmostEqual(float(np.exp(z[0]).sum()), 1.0)
        self.assertTrue(np.isnan(z[1]).all())  # quota assente: tutta la riga NaN, imputata dallo stimatore
        with self.assertRaises(ValueError):
            market_log_probs(f.drop(columns=["prob_norm_draw"]))

    def test_market_logit3_somma_a_uno_e_classi(self):
        X, y = _market_frame()
        m = MarketLogit3().fit(X.iloc[:600], y[:600])
        p = m.predict_proba(X.iloc[600:])
        self.assertEqual(p.shape, (300, 3))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
        self.assertEqual(list(m.classes_), [0, 1, 2])
        # colonne non di mercato ignorate
        p2 = MarketLogit3().fit(X.iloc[:600].drop(columns=["extra"]), y[:600]).predict_proba(X.iloc[600:].drop(columns=["extra"]))
        np.testing.assert_allclose(p, p2)

    def test_market_logit3_etichette_stringa_e_riga_senza_quote(self):
        X, y = _market_frame()
        labels = np.array(["HOME", "DRAW", "AWAY"])[y]
        m = MarketLogit3().fit(X.iloc[:600], labels[:600])
        self.assertEqual(sorted(m.classes_), ["AWAY", "DRAW", "HOME"])
        Xo = X.iloc[600:603].copy()
        Xo.iloc[0, 0] = 0.0  # quota assente
        p = m.predict_proba(Xo)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)

    def test_market_logit3_ricalibra_il_mercato(self):
        """Con probabilita' di mercato gia' buone il log loss non peggiora di molto."""
        X, y = _market_frame(n=3000, seed=1)
        m = MarketLogit3().fit(X.iloc[:2000], y[:2000])
        p = m.predict_proba(X.iloc[2000:])
        fair = X.iloc[2000:][["prob_norm_home", "prob_norm_draw", "prob_norm_away"]].to_numpy()
        yy = y[2000:]
        ll = lambda q: -np.mean(np.log(np.clip(q[np.arange(len(yy)), yy], 1e-9, 1)))  # noqa: E731
        self.assertLess(ll(p), ll(fair) + 0.01)

    def test_derived_binary_con_market_logit(self):
        X, y = _market_frame()
        X = X.assign(y_1x2=y)
        for outcome in ("home", "1x", "x2", "12", "dnb", "dnb_away"):
            est = Derived1x2Binary(MarketLogit3(), label_column="y_1x2", outcome=outcome).fit(X.iloc[:600], None)
            p = est.predict_proba(X.iloc[600:])
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            full = est.predict_proba_1x2(X.iloc[600:])
            np.testing.assert_allclose(full.sum(axis=1), 1.0, atol=1e-9)
            np.testing.assert_allclose(p[:, 1], DERIVED_OUTCOMES[outcome](full[:, 0], full[:, 1], full[:, 2]), atol=1e-9)
        with self.assertRaises(ValueError):
            Derived1x2Binary(MarketLogit3(), outcome="boh").fit(X, None)

    def test_calibrazione_e_blend_temporali(self):
        X, y = _market_frame(n=1200, seed=2)
        for est in (MulticlassTemporalCalibrated(MarketLogit3()), MarketBlend3(MarketLogit3())):
            est.fit(X.iloc[:900], y[:900])
            p = est.predict_proba(X.iloc[900:])
            self.assertEqual(p.shape, (300, 3))
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
        with self.assertRaises(ValueError):
            MulticlassTemporalCalibrated(MarketLogit3(), holdout_frac=0.9).fit(X, y)
        with self.assertRaises(ValueError):  # una classe assente nella coda
            MulticlassTemporalCalibrated(MarketLogit3()).fit(X.iloc[:40], np.r_[np.zeros(30), np.ones(5), np.full(5, 2)].astype(int))


class TestFormaPunti(unittest.TestCase):
    def _matches(self):
        t = pd.date_range("2026-01-01", periods=8, freq="7D", tz="UTC")
        rows = []
        for i, d in enumerate(t):  # squadra 1 batte sempre la 2
            rows.append((i, d, 1, 2, 2, 0))
        rows.append((100, t[-1] + pd.Timedelta(days=7), 1, 2, np.nan, np.nan))  # da giocare
        return pd.DataFrame(rows, columns=["id_fixture", "date", "home_id", "away_id", "goals_home", "goals_away"])

    def test_nessun_lookahead_e_nan_senza_storico(self):
        f = compute_ppg_form(self._matches())
        self.assertEqual(list(f.columns), list(PPG_COLUMNS))
        self.assertTrue(np.isnan(f.loc[0, "ppg_10_home"]))  # nessuna partita prima
        self.assertTrue(np.isnan(f.loc[2, "ppg_10_home"]))  # solo 2 partite < MIN_HISTORY
        self.assertAlmostEqual(f.loc[3, "ppg_10_home"], 3.0)
        self.assertAlmostEqual(f.loc[3, "ppg_10_away"], 0.0)
        self.assertAlmostEqual(f.loc[3, "rest_days_home"], 7.0)

    def test_partita_da_giocare_ha_feature_e_non_aggiorna(self):
        f = compute_ppg_form(self._matches())
        self.assertAlmostEqual(f.loc[100, "ppg_5_home"], 3.0)
        self.assertAlmostEqual(f.loc[100, "gd_diff_10"], 4.0)

    def test_colonne_mancanti(self):
        with self.assertRaises(ValueError):
            compute_ppg_form(pd.DataFrame({"id_fixture": [1]}))


if __name__ == "__main__":
    unittest.main()
