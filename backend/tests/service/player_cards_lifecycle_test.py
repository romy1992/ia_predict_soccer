"""Ciclo di vita del modello gialli: holdout -> candidate -> promozione con policy -> caricamento.
Dataset sintetico e stimatore minuscolo: verificano il CODICE (registro separato, gate, no auto-promozione)."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.player.cards_dataset import FEATURE_COLUMNS, TARGET
from src.service_ia.player_cards import model_store
from src.service_ia.training.model_registry import ModelRegistry


def _synthetic(n: int = 40_000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    role = rng.integers(0, 3, size=n)
    for i, c in enumerate(("pos_F", "pos_M", "pos_D")):
        df[c] = (role == i).astype(int)
    logit = -2.0 + 0.5 * df["pos_D"] + 0.6 * df["rate_last20_shrunk"]
    df["is_starter"] = (rng.random(n) < 0.7).astype(int)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["fixture_id"] = np.arange(n) // 22
    df["league"] = np.where(np.arange(n) % 5 == 0, 2, 135)  # un quinto delle righe in Champions League
    df["match_date"] = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(df["fixture_id"] // 8, unit="D")
    return df


def _small():
    return mock.patch.object(model_store, "_estimator", lambda family="voting": make_pipeline(StandardScaler(), LogisticRegression()))


class PlayerCardsLifecycleTest(unittest.TestCase):
    def test_candidate_is_registered_in_separate_registry_and_never_auto_promoted(self):
        with _small():
            run = model_store.train_candidate(_synthetic())
        self.assertEqual(run["stage"], "candidate")
        self.assertEqual(run["market"], model_store.MARKET)
        for key in ("log_loss", "brier", "ece", "auc", "baseline_log_loss", "by_role"):
            self.assertIn(key, run["metrics"])
        self.assertLess(run["metrics"]["log_loss"], run["metrics"]["baseline_log_loss"])
        # registro principale dei mercati di partita: nessun effetto collaterale
        self.assertEqual(ModelRegistry().list_markets(), [])
        self.assertIsNone(model_store.load_production_bundle())

    def test_promotion_goes_through_policy_then_bundle_loads(self):
        with _small():
            run = model_store.train_candidate(_synthetic())
        reg = model_store.registry()
        verdict = reg.evaluate_promotion(run["run_id"], to_stage="production")
        self.assertTrue(verdict["allowed"])
        self.assertTrue(reg.promote_with_policy(run["run_id"], to_stage="production")["promoted"])
        bundle = model_store.load_production_bundle()
        self.assertEqual(bundle["run_id"], run["run_id"])
        frame = _synthetic(100)
        p = model_store.predict_proba(bundle, frame)
        self.assertTrue(((p > 0) & (p < 1)).all())

    def test_incompatible_sklearn_version_is_not_loaded(self):
        with _small():
            run = model_store.train_candidate(_synthetic())
        reg = model_store.registry()
        reg.promote_with_policy(run["run_id"], to_stage="production")
        with mock.patch.object(model_store.sklearn, "__version__", "0.0.0"):
            self.assertIsNone(model_store.load_production_bundle())

    def test_auto_promote_requires_checks_and_policy(self):
        with _small():
            run = model_store.train_candidate(_synthetic())
        out = model_store.auto_promote(run)
        self.assertTrue(out["promoted"], out)
        self.assertEqual(model_store.load_production_bundle()["run_id"], run["run_id"])
        # candidate con calibrazione pessima: non promosso, production invariata
        bad = dict(run, run_id="x", metrics=dict(run["metrics"], ece=0.2))
        self.assertFalse(model_store.auto_promote(bad)["promoted"])
        # nessun guadagno sulla baseline
        flat = dict(run, metrics=dict(run["metrics"], log_loss=run["metrics"]["baseline_log_loss"]))
        self.assertIn("baseline", " ".join(model_store.auto_promote(flat)["reasons"]))

    def test_refresh_with_equivalent_metrics_replaces_production_but_real_regression_does_not(self):
        with _small():
            first = model_store.train_candidate(_synthetic())
        self.assertTrue(model_store.auto_promote(first)["promoted"])
        reg = model_store.registry()
        # candidato appena piu' rumoroso (log loss +0,0003): dati freschi, nessun peggioramento reale
        m = dict(first["metrics"], log_loss=first["metrics"]["log_loss"] + 0.0003)
        same = dict(first, run_id="same", metrics=m)
        reg.register(model_path=first["model_path"], market=model_store.MARKET, model_name="voting", metrics=m)
        run2 = reg.get_latest(market=model_store.MARKET)
        self.assertTrue(model_store.auto_promote(run2)["promoted"], same)
        # peggioramento vero (+0,02): bloccato
        bad = dict(first["metrics"], log_loss=first["metrics"]["log_loss"] + 0.02)
        reg.register(model_path=first["model_path"], market=model_store.MARKET, model_name="voting", metrics=bad)
        run3 = reg.get_latest(market=model_store.MARKET)
        self.assertFalse(model_store.auto_promote(run3)["promoted"])

    def test_holdout_compares_all_families_and_keeps_the_best(self):
        with _small():
            m = model_store.holdout_metrics(_synthetic())
        self.assertEqual(set(m["families"]), set(model_store.FAMILIES))
        self.assertEqual(m["log_loss"], min(f["log_loss"] for f in m["families"].values()))

    def test_groups_are_evaluated_and_a_bad_cup_group_blocks_promotion(self):
        with _small():
            m = model_store.holdout_metrics(_synthetic())
        self.assertEqual(set(m["groups"]), {"top5", "cup"})
        with _small():
            run = model_store.train_candidate(_synthetic())
        bad = dict(run, metrics=dict(run["metrics"], groups=dict(
            run["metrics"]["groups"], cup=dict(run["metrics"]["groups"]["cup"], ece=0.2))))
        out = model_store.auto_promote(bad)
        self.assertFalse(out["promoted"])
        self.assertIn("gruppo cup: calibrazione (ECE) sopra soglia", out["reasons"])

    def test_groups_report_the_standard_error_of_the_gain(self):
        with _small():
            m = model_store.holdout_metrics(_synthetic())
        for group in m["groups"].values():
            self.assertGreater(group["gain_se"], 0.0)

    def test_group_gain_below_the_fixed_threshold_passes_only_if_positive_beyond_noise(self):
        ok = model_store._group_gain_ok
        # gain 0,0043, se 0,0010: sotto 0,005 ma sicuramente positivo (0,0043 - 1,645*0,0010 > 0)
        self.assertTrue(ok({"baseline_log_loss": 0.4311, "log_loss": 0.4268, "gain_se": 0.0010}))
        # gain 0,0043, se 0,0030: sotto soglia e dentro il rumore
        self.assertFalse(ok({"baseline_log_loss": 0.4311, "log_loss": 0.4268, "gain_se": 0.0030}))
        # gain negativo: mai
        self.assertFalse(ok({"baseline_log_loss": 0.4300, "log_loss": 0.4310, "gain_se": 0.0001}))
        # soglia fissa raggiunta: passa anche senza errore standard (run vecchi)
        self.assertTrue(ok({"baseline_log_loss": 0.4300, "log_loss": 0.4240}))
        # run vecchio sotto soglia e senza errore standard: resta bloccato come prima
        self.assertFalse(ok({"baseline_log_loss": 0.4311, "log_loss": 0.4268}))

    def test_a_cup_group_noisy_but_positive_does_not_block_promotion(self):
        with _small():
            run = model_store.train_candidate(_synthetic())
        cup = dict(run["metrics"]["groups"]["cup"], baseline_log_loss=0.4311, log_loss=0.4268, gain_se=0.0010)
        run = dict(run, metrics=dict(run["metrics"], groups=dict(run["metrics"]["groups"], cup=cup)))
        self.assertNotIn("gruppo cup: log_loss non abbastanza sotto la baseline",
                         model_store.auto_promote(run)["reasons"])
        cup_noisy = dict(cup, gain_se=0.0030)
        run_noisy = dict(run, metrics=dict(run["metrics"], groups=dict(run["metrics"]["groups"], cup=cup_noisy)))
        self.assertIn("gruppo cup: log_loss non abbastanza sotto la baseline",
                      model_store.auto_promote(run_noisy)["reasons"])

    def test_only_starters_are_used_for_training_and_evaluation(self):
        df = _synthetic()
        with _small():
            run = model_store.train_candidate(df)
        self.assertEqual(run["metrics"]["rows"], int((df["is_starter"] == 1).sum()))
        with _small():
            m = model_store.holdout_metrics(df)
        self.assertLess(m["sample_size"], int(len(df) * 0.2))  # solo i titolari dell'ultimo 20%

    def test_registry_and_market_are_separate_from_the_scorer(self):
        from src.service_ia.scorer import model_store as scorer_store

        self.assertNotEqual(model_store.MARKET, scorer_store.MARKET)
        self.assertNotEqual(model_store.REGISTRY_DIR, scorer_store.REGISTRY_DIR)

    def test_holdout_is_temporal(self):
        with _small():
            m = model_store.holdout_metrics(_synthetic())
        self.assertGreater(m["sample_size"], 1500)
        self.assertIn("holdout_from", m)


if __name__ == "__main__":
    unittest.main()
