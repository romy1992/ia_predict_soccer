"""Test dell'integrazione calcio (2026-12-07): limite alle probabilita'
calibrate, gate con profili di feature diversi, ricerca del modello per la
doppia chance derivata dalla 1X2, protezione dei file di produzione e
serving dei modelli vecchi e nuovi."""
import pickle
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from src.ml.calibration.calibration_service import ClippedProbabilityCalibrator, CalibrationService
from src.ml.evaluation.same_fold_gate import compare_on_same_folds, fold_probabilities
from src.ml.markets.esiti_derivations import Derived1x2Binary
from src.ml.serving.feature_profiles import (
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_GG_WIDE,
    FEATURE_SET_LEGACY,
    FEATURE_SET_XG_NAN,
    LABEL_1X2_COLUMN,
)
from src.ml.serving.prediction_snapshot_service import PredictionSnapshotService
from src.ml.validation.temporal_split import expanding_window_splits
from src.service_ia.training import train_multi_market as tm
from src.service_ia.training.model_registry import ModelRegistry
from src.storage import bucket_store


def _toy(n=240, seed=3):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n), "f3": rng.normal(size=n)})
    y = pd.Series((X["f1"] + 0.5 * X["f2"] + rng.normal(scale=0.8, size=n) > 0).astype(int))
    return X, y


class _Step:
    """Calibratore finto che restituisce probabilita' estreme."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.array([0.0, 0.01, 0.5, 0.99, 1.0])[: len(X)]
        return np.column_stack([1 - p, p])


class TestClippedProbabilityCalibrator(unittest.TestCase):
    def test_limita_a_clip_e_resta_binario_somma_uno(self):
        cal = ClippedProbabilityCalibrator.from_fitted(_Step(), clip=0.02)
        proba = cal.predict_proba(pd.DataFrame({"a": range(5)}))
        np.testing.assert_allclose(proba[:, 1], [0.02, 0.02, 0.5, 0.98, 0.98])
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        self.assertEqual(cal.predict(pd.DataFrame({"a": range(5)})).tolist(), [0, 0, 1, 1, 1])

    def test_rifiuta_il_caso_non_binario(self):
        class Three:
            classes_ = np.array([0, 1, 2])

            def predict_proba(self, X):
                return np.full((len(X), 3), 1 / 3)

        with self.assertRaises(ValueError):
            ClippedProbabilityCalibrator.from_fitted(Three()).predict_proba(pd.DataFrame({"a": [1]}))

    def test_clonabile_riaddestrabile_e_picklabile(self):
        X, y = _toy()
        base = CalibratedClassifierCV(LogisticRegression(max_iter=500), method="sigmoid", cv=3)
        cal = ClippedProbabilityCalibrator(base, clip=0.05)
        fresh = clone(cal).fit(X, y)
        proba = fresh.predict_proba(X)
        self.assertTrue(((proba[:, 1] >= 0.05) & (proba[:, 1] <= 0.95)).all())
        again = pickle.loads(pickle.dumps(fresh))
        np.testing.assert_allclose(again.predict_proba(X), proba)


class TestCalibrationServiceProbClip(unittest.TestCase):
    def _run(self, **kw):
        X, y = _toy(180)
        frame = pd.DataFrame({"prediction_at": pd.date_range("2025-01-01", periods=len(X), freq="D", tz="UTC")})
        splits = expanding_window_splits(frame=frame, time_col="prediction_at", n_splits=5, min_train_size=90, min_valid_size=18)
        return X, CalibrationService.calibrate_estimator(
            estimator=LogisticRegression(max_iter=2000), X=X, y=y, cv_splits=splits, **kw
        )

    def test_default_invariato(self):
        _, result = self._run()
        self.assertIsInstance(result.calibrator, CalibratedClassifierCV)
        self.assertIsNone(result.post_metrics_clipped)
        self.assertEqual(result.prob_clip, 0.0)

    def test_con_clip_il_calibratore_limita_e_le_metriche_limitate_ci_sono(self):
        X, result = self._run(prob_clip=0.2)
        self.assertIsInstance(result.calibrator, ClippedProbabilityCalibrator)
        p = result.calibrator.predict_proba(X)[:, 1]
        self.assertTrue(((p >= 0.2) & (p <= 0.8)).all())
        self.assertIn("log_loss", result.post_metrics_clipped)
        self.assertEqual(result.prob_clip, 0.2)

    def test_clip_fuori_intervallo_rifiutato(self):
        with self.assertRaises(ValueError):
            self._run(prob_clip=0.6)


class TestGateConProfiliDiversi(unittest.TestCase):
    def _data(self):
        X, y = _toy(300)
        splits = [(list(range(0, 150)), list(range(150, 200))), (list(range(0, 200)), list(range(200, 250))),
                  (list(range(0, 250)), list(range(250, 300)))]
        return X, y, splits

    def test_require_complete_usa_solo_le_righe_senza_vuoti(self):
        X, y, splits = self._data()
        Xp = X.copy()
        Xp.iloc[:100, 0] = np.nan  # la produzione non ha il dato sulle prime 100 righe
        fp = fold_probabilities(LogisticRegression(max_iter=500), Xp, y, splits, require_complete=True,
                                min_train_rows=20, min_test_rows=10)
        self.assertEqual(sorted(fp["fold"].unique()), [0, 1, 2])
        self.assertTrue((fp["index"] >= 150).all())  # righe di test sempre tra quelle complete
        # fold con troppo poco training completo: saltato
        short = fold_probabilities(LogisticRegression(max_iter=500), Xp, y, splits, require_complete=True,
                                   min_train_rows=60, min_test_rows=10)
        self.assertEqual(sorted(short["fold"].unique()), [1, 2])

    def test_production_x_diverso_dal_candidato_confronto_su_righe_comuni(self):
        X, y, splits = self._data()
        prod_X = X[["f1"]].copy()
        prod_X.iloc[:120, 0] = np.nan
        result = compare_on_same_folds(
            market="under_over_3_5", X=X, y=y, splits=splits,
            candidate_estimator=LogisticRegression(max_iter=500),
            production_estimator=LogisticRegression(max_iter=500), production_columns=["f1"],
            production_X=prod_X, production_min_train_rows=20, production_min_test_rows=10,
        )
        self.assertEqual(result["rows_evaluated"], 150)
        self.assertIsNotNone(result["delta_vs_production"])
        self.assertEqual(result["candidate"]["pooled"]["sample_size"], result["production"]["pooled"]["sample_size"])

    def test_market_x_fornisce_le_quote_quando_x_non_le_ha(self):
        X, y, splits = self._data()
        quote = pd.DataFrame({"prob_norm_goal": np.clip(0.5 + 0.2 * X["f1"].to_numpy(), 0.05, 0.95)})
        senza = compare_on_same_folds(market="goal_no_goal", X=X, y=y, splits=splits,
                                      candidate_estimator=LogisticRegression(max_iter=500))
        con = compare_on_same_folds(market="goal_no_goal", X=X, y=y, splits=splits,
                                    candidate_estimator=LogisticRegression(max_iter=500), market_X=quote)
        self.assertIsNone(senza["market"])
        self.assertIsNotNone(con["market"])
        self.assertEqual(con["market"]["rows"], 150)

    def test_production_x_con_righe_diverse_rifiutato(self):
        X, y, splits = self._data()
        with self.assertRaises(ValueError):
            compare_on_same_folds(market="x", X=X, y=y, splits=splits, candidate_estimator=LogisticRegression(),
                                  production_estimator=LogisticRegression(), production_X=X.iloc[:10])


class TestRicercaDoppiaChanceDerivata(unittest.TestCase):
    def _frame(self, n=400, seed=5):
        rng = np.random.RandomState(seed)
        strength = rng.normal(size=n)
        X = pd.DataFrame({"f1": strength, "f2": rng.normal(size=n), "f3": rng.normal(size=n)})
        latent = strength + rng.normal(scale=1.0, size=n)
        y3 = np.where(latent > 0.5, 0, np.where(latent > -0.5, 1, 2))
        X[LABEL_1X2_COLUMN] = y3
        y = pd.Series((y3 <= 1).astype(int))
        return X, y

    def test_la_ricerca_non_passa_il_target_a_tre_classi_come_feature_e_non_usa_lo_stacking(self):
        X, y = self._frame()
        frame = pd.DataFrame({"prediction_at": pd.date_range("2025-01-01", periods=len(X), freq="D", tz="UTC")})
        splits = tm._build_temporal_cv(frame.assign(y=y))
        result = tm._select_champion_via_model_search(
            X=X, y=y, cv_splits=splits, market="dc", season_series=pd.Series([None] * len(X)),
            league_series=pd.Series([None] * len(X)), search_strategy="random", random_search_iter=2,
            derived_1x2_outcome="1x",
        )
        self.assertNotIn("stacking", result.model_results)
        self.assertIn("voting", result.model_results)
        probs = result.champion_estimator.predict_proba(X.drop(columns=[LABEL_1X2_COLUMN]))[:, 1]
        self.assertTrue(((probs >= 0) & (probs <= 1)).all())
        self.assertGreater(np.corrcoef(probs, X["f1"])[0, 1], 0.3)

    def test_senza_stacking_a_richiesta(self):
        X, y = _toy(200)
        frame = pd.DataFrame({"prediction_at": pd.date_range("2025-01-01", periods=len(X), freq="D", tz="UTC")})
        splits = tm._build_temporal_cv(frame.assign(y=y))
        result = tm._select_champion_via_model_search(
            X=X, y=y, cv_splits=splits, market="x", season_series=pd.Series([None] * len(X)),
            league_series=pd.Series([None] * len(X)), search_strategy="random", random_search_iter=1,
            include_stacking=False,
        )
        self.assertNotIn("stacking", result.model_results)


class TestChiaveModelloProtetta(unittest.TestCase):
    def _registry(self, rows):
        reg = mock.Mock()
        reg.tail.return_value = rows
        return mock.patch("src.service_ia.training.model_registry.ModelRegistry", return_value=reg)

    def _row(self, path, stage, extra=None):
        return {"model_path": path, "current_stage": stage, "stage": stage, "extra": extra or {}}

    def test_file_della_production_protetto(self):
        rows = [self._row("best_models/goal_no_goal/goal_no_goal_champion.pkl", "production")]
        with self._registry(rows):
            self.assertTrue(tm._model_key_protected("goal_no_goal", "goal_no_goal", "goal_no_goal_champion", FEATURE_SET_GG_WIDE))

    def test_file_di_un_champion_per_rollback_protetto(self):
        rows = [self._row("/app/best_models/h2h/h2h_champion.pkl", "champion")]
        with self._registry(rows):
            self.assertTrue(tm._model_key_protected("h2h", "h2h", "h2h_champion", FEATURE_SET_LEGACY))

    def test_candidate_con_stesso_profilo_resta_sovrascrivibile(self):
        rows = [self._row("best_models/h2h/h2h_champion.pkl", "candidate")]
        with self._registry(rows):
            self.assertFalse(tm._model_key_protected("h2h", "h2h", "h2h_champion", FEATURE_SET_LEGACY))

    def test_candidate_con_profilo_diverso_protetto(self):
        rows = [self._row("best_models/dc/dc_champion.pkl", "candidate")]
        with self._registry(rows):
            self.assertTrue(tm._model_key_protected("dc", "dc", "dc_champion", FEATURE_SET_DC_FROM_1X2))

    def test_nessun_run_con_quel_file_non_protetto_e_registry_illeggibile_si(self):
        with self._registry([self._row("best_models/dc/altro.pkl", "production")]):
            self.assertFalse(tm._model_key_protected("dc", "dc", "dc_champion", FEATURE_SET_LEGACY))
        with mock.patch("src.service_ia.training.model_registry.ModelRegistry", side_effect=RuntimeError("bucket")):
            self.assertTrue(tm._model_key_protected("dc", "dc", "dc_champion", FEATURE_SET_LEGACY))

    def test_mercato_alla_radice(self):
        rows = [self._row("best_models/corners_champion.pkl", "production")]
        with self._registry(rows):
            self.assertTrue(tm._model_key_protected("corners", "", "corners_champion", FEATURE_SET_LEGACY))


class _FakeFilterService:
    def __init__(self, frames):
        self.frames = frames
        self.requested = []

    def build_prediction_frames_from_match(self, match, markets):
        self.requested.append(list(markets))
        return {m: self.frames[m] for m in markets if m in self.frames}

    def build_prediction_frames(self, fixture_id, markets):
        return self.build_prediction_frames_from_match(None, markets)


class _Model:
    def __init__(self):
        self.seen = None

    def predict_proba(self, X):
        self.seen = X.copy()
        return [[0.4, 0.6]]


def _meta(path, names, feature_set=None, market="goal_no_goal"):
    run = {"run_id": f"{market}_{feature_set or 'old'}", "model_path": path, "feature_names": names,
           "model_name": "m", "current_stage": "production", "extra": {}}
    if feature_set:
        run["extra"] = {"feature_set": feature_set}
    return run


class TestServingModelliVecchiENuovi(unittest.TestCase):
    """Un modello vecchio (senza marcatore) e uno nuovo servono la stessa
    fixture con la trasformazione con cui sono stati addestrati."""

    def setUp(self):
        PredictionSnapshotService.clear_model_cache()
        self.addCleanup(PredictionSnapshotService.clear_model_cache)
        for key in ("best_models/goal_no_goal/old.pkl", "best_models/goal_no_goal/new.pkl", "best_models/under_over/3_5.pkl"):
            bucket_store.put_json(key, {"placeholder": True})

    def _service(self, frames, metas, models):
        service = PredictionSnapshotService()
        service.filter_service = _FakeFilterService(frames)
        service.registry = mock.Mock()
        service.registry.get_production = lambda market: metas.get(market)
        service.registry.get_latest = lambda market: None
        service.repo = mock.Mock()
        service.repo.get_latest.return_value = None
        load = mock.patch.object(PredictionSnapshotService, "_load_model", classmethod(lambda cls, key: models[key]))
        load.start()
        self.addCleanup(load.stop)
        return service

    @staticmethod
    def _frame(market, **cols):
        row = {"id_fixture": 7, "season": 2026, "league": 39, "market": market, "prediction_at": "2026-12-08"}
        row.update(cols)
        return pd.DataFrame([row])

    def test_goal_no_goal_vecchio_usa_le_sei_quote_e_nuovo_il_dataset_largo(self):
        old_model, new_model = _Model(), _Model()
        frames = {
            "goal_no_goal": self._frame("goal_no_goal", prob_norm_goal=0.55, odds_mean_goal=1.8),
            "under_over_2_5": self._frame("under_over_2_5", prob_norm_over_2_5=0.52, mean_shots_home_stat=12.0),
        }
        old = self._service(
            frames, {"goal_no_goal": _meta("best_models/goal_no_goal/old.pkl", ["prob_norm_goal", "odds_mean_goal"])},
            {"best_models/goal_no_goal/old.pkl": old_model})
        out_old = old.resolve_predictions(fixture_id=7, markets=["goal_no_goal"], status="NS")
        self.assertEqual(old.filter_service.requested, [["goal_no_goal"]])
        self.assertEqual(list(old_model.seen.columns), ["prob_norm_goal", "odds_mean_goal"])
        self.assertAlmostEqual(out_old["goal_no_goal"]["probability"], 0.6)

        new = self._service(
            frames,
            {"goal_no_goal": _meta("best_models/goal_no_goal/new.pkl", ["prob_norm_over_2_5", "mean_shots_home_stat"],
                                   FEATURE_SET_GG_WIDE)},
            {"best_models/goal_no_goal/new.pkl": new_model})
        out_new = new.resolve_predictions(fixture_id=7, markets=["goal_no_goal"], status="NS")
        self.assertEqual(new.filter_service.requested, [["under_over_2_5"]])
        self.assertEqual(new_model.seen.iloc[0].tolist(), [0.52, 12.0])
        self.assertAlmostEqual(out_new["goal_no_goal"]["probability"], 0.6)

    def test_xg_vecchio_a_zero_nuovo_vuoto_stessa_fixture(self):
        names = ["a", "mean_expected_goals_home_stat", "mean_expected_goals_away_stat"]
        frames = {"under_over_3_5": self._frame(
            "under_over_3_5", a=1.0, mean_expected_goals_home_stat=0.0, mean_expected_goals_away_stat=0.0)}
        old_model, new_model = _Model(), _Model()
        old = self._service(frames, {"under_over_3_5": _meta("best_models/under_over/3_5.pkl", names, market="under_over_3_5")},
                            {"best_models/under_over/3_5.pkl": old_model})
        old.resolve_predictions(fixture_id=7, markets=["under_over_3_5"], status="NS")
        self.assertEqual(old_model.seen.iloc[0].tolist(), [1.0, 0.0, 0.0])

        new = self._service(
            frames,
            {"under_over_3_5": _meta("best_models/under_over/3_5.pkl", names + ["xg_available"], FEATURE_SET_XG_NAN,
                                     market="under_over_3_5")},
            {"best_models/under_over/3_5.pkl": new_model})
        new.resolve_predictions(fixture_id=7, markets=["under_over_3_5"], status="NS")
        row = new_model.seen.iloc[0]
        self.assertEqual(row["a"], 1.0)
        self.assertTrue(np.isnan(row["mean_expected_goals_home_stat"]) and np.isnan(row["mean_expected_goals_away_stat"]))
        self.assertEqual(row["xg_available"], 0.0)

    def test_dc_nuovo_parte_dalle_quote_h2h_e_non_riceve_il_target(self):
        frames = {"h2h": self._frame("h2h", prob_norm_home=0.5, prob_norm_draw=0.27, **{LABEL_1X2_COLUMN: 0})}
        model = _Model()
        service = self._service(
            frames,
            {"dc": _meta("best_models/goal_no_goal/new.pkl", ["prob_norm_home", "prob_norm_draw"], FEATURE_SET_DC_FROM_1X2,
                         market="dc")},
            {"best_models/goal_no_goal/new.pkl": model})
        out = service.resolve_predictions(fixture_id=7, markets=["dc"], status="NS")
        self.assertEqual(service.filter_service.requested, [["h2h"]])
        self.assertEqual(list(model.seen.columns), ["prob_norm_home", "prob_norm_draw"])
        self.assertIn("dc", out)

    def test_piu_mercati_con_profili_diversi_in_una_sola_costruzione(self):
        frames = {"under_over_2_5": self._frame("under_over_2_5", a=1.0), "h2h": self._frame("h2h", a=2.0)}
        service = self._service(
            frames,
            {"goal_no_goal": _meta("best_models/goal_no_goal/new.pkl", ["a"], FEATURE_SET_GG_WIDE),
             "under_over_2_5": _meta("best_models/goal_no_goal/new.pkl", ["a"], market="under_over_2_5")},
            {"best_models/goal_no_goal/new.pkl": _Model()})
        service.resolve_predictions(fixture_id=7, markets=["goal_no_goal", "under_over_2_5"], status="NS")
        self.assertEqual(service.filter_service.requested, [["under_over_2_5"]])

    def test_feature_set_sconosciuto_salta_il_mercato_senza_rompere_gli_altri(self):
        frames = {"under_over_2_5": self._frame("under_over_2_5", a=1.0)}
        service = self._service(
            frames,
            {"goal_no_goal": _meta("best_models/goal_no_goal/new.pkl", ["a"], "futuro_v9"),
             "under_over_2_5": _meta("best_models/goal_no_goal/new.pkl", ["a"], market="under_over_2_5")},
            {"best_models/goal_no_goal/new.pkl": _Model()})
        out = service.resolve_predictions(fixture_id=7, markets=["goal_no_goal", "under_over_2_5"], status="NS")
        self.assertNotIn("goal_no_goal", out)
        self.assertIn("under_over_2_5", out)


class TestApiPredictEConsensus(unittest.TestCase):
    """`/predict/{market}` e il Model Consensus ricostruiscono le feature
    del modello con il suo profilo, come lo snapshot."""

    def _frames(self):
        return {
            "under_over_2_5": TestServingModelliVecchiENuovi._frame("under_over_2_5", prob_norm_over_2_5=0.52),
            "goal_no_goal": TestServingModelliVecchiENuovi._frame("goal_no_goal", prob_norm_goal=0.55),
        }

    def _predict(self, run):
        from src.api import main as api_main
        from src.api.schemas import PredictRequest

        model = _Model()
        frames = self._frames()
        requested = []

        def build(self_, market, fixture_id):
            requested.append(market)
            return frames[market]

        registry = mock.Mock()
        registry.get_production.return_value = run
        with mock.patch.object(api_main, "ModelRegistry", return_value=registry), \
                mock.patch.object(api_main, "resolve_model_key", return_value="k"), \
                mock.patch.object(api_main.bucket_store, "get_joblib", return_value=model), \
                mock.patch.object(api_main.FilterMarketService, "build_prediction_frame", build), \
                mock.patch.object(api_main, "PredictionLogger"):
            response = api_main.predict("goal_no_goal", PredictRequest(fixture_id=7))
        return response, model, requested

    def test_predict_modello_vecchio(self):
        response, model, requested = self._predict(
            {"run_id": "r1", "model_name": "m", "model_path": "p", "feature_names": ["prob_norm_goal"], "extra": {}})
        self.assertEqual(requested, ["goal_no_goal"])
        self.assertEqual(model.seen.iloc[0].tolist(), [0.55])
        self.assertAlmostEqual(response.probability, 0.6)

    def test_predict_modello_nuovo(self):
        response, model, requested = self._predict(
            {"run_id": "r2", "model_name": "m", "model_path": "p", "feature_names": ["prob_norm_over_2_5"],
             "extra": {"feature_set": FEATURE_SET_GG_WIDE}})
        self.assertEqual(requested, ["under_over_2_5"])
        self.assertEqual(model.seen.iloc[0].tolist(), [0.52])
        self.assertAlmostEqual(response.probability, 0.6)

    def test_consensus_direct_expert_nuovo_usa_il_mercato_sorgente(self):
        from src.ml.ensemble import model_consensus as mc

        run = {"run_id": "r2", "market": "goal_no_goal", "model_name": "m", "model_path": "p",
               "feature_names": ["prob_norm_over_2_5"], "extra": {"feature_set": FEATURE_SET_GG_WIDE}}
        registry = mock.Mock()
        registry.get_production.return_value = run
        registry.get_latest.return_value = run
        registry.tail.return_value = []
        registry.list_markets.return_value = []
        model = _Model()
        requested = []
        filter_service = mock.Mock()

        def build(market, fixture_id):
            requested.append(market)
            return self._frames()[market]

        filter_service.build_prediction_frame.side_effect = build
        odds = mock.Mock()
        odds.build_market_signal.side_effect = RuntimeError("nessuna quota")
        with mock.patch.object(mc, "load_expert_estimator", create=True), \
                mock.patch("src.ml.experts.direct.direct_market_expert.load_expert_estimator", return_value=model):
            report = mc.build_model_consensus_for_fixture(
                market="goal_no_goal", fixture_id=7, registry=registry, filter_service=filter_service,
                market_odds_expert=odds,
            )
        self.assertEqual(requested, ["under_over_2_5"])
        self.assertEqual(model.seen.iloc[0].tolist(), [0.52])
        self.assertEqual(len(report.experts), 1)


if __name__ == "__main__":
    unittest.main()
