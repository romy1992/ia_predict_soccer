"""Profilo `from_1x2_logit_v1` (h2h e dc derivati da MarketLogit3): risoluzione, dataset, addestramento,
serving e controllo sugli stessi fold con il modello in uso a tre classi (senza DB)."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.ml.markets.esiti_derivations import Derived1x2Binary
from src.ml.markets.profile_datasets import build_profile_dataset
from src.ml.markets.tre_esiti_models import MarketLogit3
from src.ml.serving.feature_profiles import (
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_LEGACY,
    LABEL_1X2_COLUMN,
    build_model_input_for_run,
    default_feature_set,
    derived_outcome,
    feature_set_extra,
    feature_set_of_run,
    resolve_feature_set,
    source_market,
)
from src.service_ia.training import train_multi_market as tm
from src.service_ia.training.market_service.filter_market_service import FilterMarketService
from tests.service.feature_profiles_test import _match


class TestRisoluzioneProfilo(unittest.TestCase):
    def test_default_h2h_dc_e_ritorno_alla_ricetta_precedente(self):
        # opt-in finche' l'utente non lo rende default
        self.assertEqual(default_feature_set("h2h"), FEATURE_SET_LEGACY)
        self.assertEqual(default_feature_set("dc"), FEATURE_SET_DC_FROM_1X2)
        self.assertEqual(resolve_feature_set("h2h", FEATURE_SET_FROM_1X2_LOGIT), FEATURE_SET_FROM_1X2_LOGIT)
        self.assertEqual(resolve_feature_set("dc", FEATURE_SET_FROM_1X2_LOGIT), FEATURE_SET_FROM_1X2_LOGIT)
        # le ricette precedenti restano richiedibili (confronto, rollback)
        self.assertEqual(resolve_feature_set("h2h", "legacy"), FEATURE_SET_LEGACY)
        self.assertEqual(resolve_feature_set("dc", FEATURE_SET_DC_FROM_1X2), FEATURE_SET_DC_FROM_1X2)
        with self.assertRaises(ValueError):
            resolve_feature_set("h2h", FEATURE_SET_DC_FROM_1X2)
        with self.assertRaises(ValueError):
            resolve_feature_set("goal_no_goal", FEATURE_SET_FROM_1X2_LOGIT)
        with self.assertRaises(ValueError):
            resolve_feature_set("under_over_2_5", FEATURE_SET_FROM_1X2_LOGIT)

    def test_serving_usa_le_quote_h2h_e_riconosce_il_marcatore(self):
        for market in ("h2h", "dc"):
            self.assertEqual(source_market(market, FEATURE_SET_FROM_1X2_LOGIT), "h2h")
        run = {"feature_names": ["prob_norm_home"], "extra": feature_set_extra(FEATURE_SET_FROM_1X2_LOGIT)}
        self.assertEqual(feature_set_of_run(run), FEATURE_SET_FROM_1X2_LOGIT)
        frame = pd.DataFrame({"prob_norm_home": [0.5], "id_fixture": [1], LABEL_1X2_COLUMN: [0]})
        X, absent = build_model_input_for_run(frame, run)
        self.assertEqual(list(X.columns), ["prob_norm_home"])
        self.assertEqual(absent, [])

    def test_esito_derivato(self):
        self.assertEqual(derived_outcome("h2h", FEATURE_SET_FROM_1X2_LOGIT), "home")
        self.assertEqual(derived_outcome("dc", FEATURE_SET_FROM_1X2_LOGIT), "1x")
        self.assertEqual(derived_outcome("dc", FEATURE_SET_DC_FROM_1X2), "1x")
        self.assertIsNone(derived_outcome("h2h", FEATURE_SET_LEGACY))


class TestDatasetProfilo(unittest.TestCase):
    def _service(self):
        service = FilterMarketService()
        service._search_matches = lambda seasons=None, status="FT": [_match(1, 2, 1), _match(2, 1, 1), _match(3, 0, 2)]
        return service

    def test_h2h_target_casa_vince_e_dc_target_1x(self):
        h2h = build_profile_dataset(self._service(), "h2h", None, FEATURE_SET_FROM_1X2_LOGIT)
        dc = build_profile_dataset(self._service(), "dc", None, FEATURE_SET_FROM_1X2_LOGIT)
        self.assertEqual(h2h["y"].tolist(), [1, 0, 0])
        self.assertEqual(dc["y"].tolist(), [1, 1, 0])
        self.assertEqual(h2h[LABEL_1X2_COLUMN].tolist(), dc[LABEL_1X2_COLUMN].tolist())
        self.assertTrue((h2h["market"] == "h2h").all() and (dc["market"] == "dc").all())
        self.assertIn("prob_norm_draw", h2h.columns)

    def test_mercato_non_applicabile(self):
        with self.assertRaises(ValueError):
            build_profile_dataset(self._service(), "goal_no_goal", None, FEATURE_SET_FROM_1X2_LOGIT)


class TestRicercaSoloLogitMercato(unittest.TestCase):
    def _data(self, n=500, seed=3):
        rng = np.random.RandomState(seed)
        s = rng.normal(size=n)
        raw = np.column_stack([np.exp(0.8 * s), np.full(n, 0.9), np.exp(-0.8 * s)])
        true = raw / raw.sum(axis=1, keepdims=True)
        y3 = np.array([rng.choice(3, p=p) for p in true])
        noisy = true * np.exp(rng.normal(scale=0.1, size=true.shape))
        fair = noisy / noisy.sum(axis=1, keepdims=True)
        X = pd.DataFrame(fair, columns=["prob_norm_home", "prob_norm_draw", "prob_norm_away"])
        X["rumore"] = rng.normal(size=n)
        X[LABEL_1X2_COLUMN] = y3
        return X, y3

    def test_champion_e_il_solo_market_logit_senza_ensemble(self):
        X, y3 = self._data()
        for outcome, y in (("home", (y3 == 0).astype(int)), ("1x", (y3 != 2).astype(int))):
            y = pd.Series(y)
            frame = pd.DataFrame({"prediction_at": pd.date_range("2025-01-01", periods=len(X), freq="D", tz="UTC")})
            splits = tm._build_temporal_cv(frame.assign(y=y))
            result = tm._select_champion_via_model_search(
                X=X, y=y, cv_splits=splits, market="h2h", season_series=pd.Series([None] * len(X)),
                league_series=pd.Series([None] * len(X)), derived_1x2_outcome=outcome, market_logit_only=True,
            )
            self.assertEqual(list(result.model_results), ["market_logit"])
            self.assertEqual(result.champion_name, "market_logit")
            self.assertIsInstance(result.champion_estimator.estimator, MarketLogit3)
            probs = result.champion_estimator.predict_proba(X.drop(columns=[LABEL_1X2_COLUMN]))[:, 1]
            self.assertTrue(((probs > 0) & (probs < 1)).all())

    def test_richiede_l_esito_derivato(self):
        X, y3 = self._data(100)
        with self.assertRaises(ValueError):
            tm._select_champion_via_model_search(
                X=X, y=pd.Series((y3 == 0).astype(int)), cv_splits=[], market="h2h",
                season_series=pd.Series([None] * len(X)), league_series=pd.Series([None] * len(X)),
                market_logit_only=True,
            )


class TestConfrontoConModelloInUsoATreClassi(unittest.TestCase):
    """La production `dc_from_1x2_v1` e' un `Derived1x2Binary`: legge `y_1x2` da X, che non e' tra le
    `feature_names` registrate. Il confronto sugli stessi fold deve comunque poterla riaddestrare."""

    def test_la_colonna_target_si_aggiunge_alle_colonne_della_production(self):
        rng = np.random.RandomState(0)
        n = 600
        s = rng.normal(size=n)
        y3 = np.where(s > 0.5, 0, np.where(s > -0.5, 1, 2))
        X = pd.DataFrame({"f1": s + rng.normal(scale=0.5, size=n), "f2": rng.normal(size=n)})
        X["prob_norm_home"], X["prob_norm_draw"], X["prob_norm_away"] = 0.45, 0.27, 0.28
        X[LABEL_1X2_COLUMN] = y3
        y = pd.Series((y3 != 2).astype(int))
        frame = pd.DataFrame({"prediction_at": pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")})
        splits = tm._build_temporal_cv(frame.assign(y=y))
        from sklearn.linear_model import LogisticRegression

        production = {
            "run_id": "r-prod", "estimator": Derived1x2Binary(LogisticRegression(), outcome="1x"),
            "columns": ["f1", "f2", "prob_norm_home", "prob_norm_draw", "prob_norm_away"],  # senza y_1x2, come nel registry
            "feature_set": FEATURE_SET_DC_FROM_1X2, "reason": None,
        }
        cand = Derived1x2Binary(MarketLogit3(), outcome="1x")
        with mock.patch.object(tm, "_production_for_comparison", return_value=production), mock.patch.object(
            tm, "build_profile_dataset", return_value=X.assign(id_fixture=np.arange(n))
        ):
            res = tm._same_fold_gate_for_market(
                market="dc", X=X, y=y, cv_splits=splits, candidate_estimator=cand, cv_mode="temporal",
                feature_set=FEATURE_SET_FROM_1X2_LOGIT, fixtures=np.arange(n), seasons=None, service=mock.Mock(),
            )
        self.assertIsNotNone(res["production"], res["reasons"])
        self.assertIn(res["passed"], (True, False))
        self.assertIsNotNone(res["market"])  # gate_market dc_from_1x2: probabilita' P(1)+P(X) senza margine
        self.assertIn("classification", res["candidate"])


if __name__ == "__main__":
    unittest.main()
