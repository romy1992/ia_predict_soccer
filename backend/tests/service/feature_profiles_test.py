import unittest

import numpy as np
import pandas as pd

from src.ml.markets.profile_datasets import build_1x2_rows, build_profile_dataset
from src.ml.serving.feature_profiles import (
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_GG_WIDE,
    FEATURE_SET_GOAL_DIST,
    FEATURE_SET_LEGACY,
    FEATURE_SET_XG_NAN,
    LABEL_1X2_COLUMN,
    apply_feature_set,
    build_model_input,
    build_model_input_for_run,
    default_feature_set,
    feature_set_extra,
    feature_set_of_run,
    resolve_feature_set,
    source_market,
    source_market_for_run,
)
from src.service_ia.training.market_service.filter_market_service import FilterMarketService


class TestFeatureSetOfRun(unittest.TestCase):
    def test_run_senza_marcatore_e_legacy(self):
        self.assertEqual(feature_set_of_run(None), FEATURE_SET_LEGACY)
        self.assertEqual(feature_set_of_run({}), FEATURE_SET_LEGACY)
        self.assertEqual(feature_set_of_run({"extra": {"calibration": {}}, "metrics": {}}), FEATURE_SET_LEGACY)

    def test_marcatore_in_extra_o_metrics(self):
        self.assertEqual(feature_set_of_run({"extra": {"feature_set": FEATURE_SET_GG_WIDE}}), FEATURE_SET_GG_WIDE)
        self.assertEqual(feature_set_of_run({"metrics": {"feature_set": FEATURE_SET_XG_NAN}}), FEATURE_SET_XG_NAN)
        self.assertEqual(
            feature_set_of_run({"extra": feature_set_extra(FEATURE_SET_DC_FROM_1X2)}), FEATURE_SET_DC_FROM_1X2
        )

    def test_marcatore_sconosciuto_non_ripiega_su_legacy(self):
        with self.assertRaises(ValueError):
            feature_set_of_run({"extra": {"feature_set": "futuro_v9"}})

    def test_mercato_sorgente(self):
        self.assertEqual(source_market("goal_no_goal", FEATURE_SET_GG_WIDE), "under_over_2_5")
        self.assertEqual(source_market("dc", FEATURE_SET_DC_FROM_1X2), "h2h")
        self.assertEqual(source_market("goal_no_goal", FEATURE_SET_LEGACY), "goal_no_goal")
        self.assertEqual(source_market("dc", FEATURE_SET_LEGACY), "dc")
        self.assertEqual(source_market("under_over_3_5", FEATURE_SET_XG_NAN), "under_over_3_5")
        self.assertEqual(
            source_market_for_run("goal_no_goal", {"extra": {"feature_set": FEATURE_SET_GG_WIDE}}), "under_over_2_5"
        )
        self.assertEqual(source_market_for_run("goal_no_goal", {"feature_names": ["a"]}), "goal_no_goal")


class TestResolveFeatureSet(unittest.TestCase):
    def test_default_per_mercato(self):
        # dal 2026-12-09 (decisione dell'utente): gol attesi per Goal/No Goal e U/O, logistica 1X2 per h2h e dc
        for market in ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5"):
            self.assertEqual(default_feature_set(market), FEATURE_SET_GOAL_DIST)
        for market in ("h2h", "dc"):
            self.assertEqual(default_feature_set(market), "from_1x2_logit_v1")
        for market in ("corners", "cards"):
            self.assertEqual(default_feature_set(market), FEATURE_SET_LEGACY)
        # i profili precedenti restano richiedibili (confronto, rollback di un training)
        self.assertEqual(resolve_feature_set("goal_no_goal", FEATURE_SET_GG_WIDE), FEATURE_SET_GG_WIDE)
        self.assertEqual(resolve_feature_set("dc", FEATURE_SET_DC_FROM_1X2), FEATURE_SET_DC_FROM_1X2)
        self.assertEqual(resolve_feature_set("under_over_3_5", FEATURE_SET_XG_NAN), FEATURE_SET_XG_NAN)

    def test_legacy_sempre_richiedibile_e_profilo_sbagliato_rifiutato(self):
        self.assertEqual(resolve_feature_set("goal_no_goal", "legacy"), FEATURE_SET_LEGACY)
        self.assertEqual(resolve_feature_set("under_over_2_5"), FEATURE_SET_GOAL_DIST)
        self.assertEqual(resolve_feature_set("under_over_2_5", "legacy"), FEATURE_SET_LEGACY)
        self.assertEqual(resolve_feature_set("h2h", "legacy"), FEATURE_SET_LEGACY)
        with self.assertRaises(ValueError):
            resolve_feature_set("h2h", FEATURE_SET_XG_NAN)
        with self.assertRaises(ValueError):
            resolve_feature_set("dc", FEATURE_SET_GG_WIDE)
        with self.assertRaises(ValueError):
            resolve_feature_set("dc", "boh")


def _frame(**cols):
    row = {"id_fixture": 1, "season": 2026, "league": 39, "market": "m", "prediction_at": "2026-12-08"}
    row.update(cols)
    return pd.DataFrame([row])


class TestBuildModelInput(unittest.TestCase):
    def test_legacy_come_prima_assenti_a_zero_e_ordine_del_modello(self):
        frame = _frame(a=1.5, b=0.0, mean_expected_goals_home_stat=0.0, mean_expected_goals_away_stat=0.0)
        X, absent = build_model_input(frame, ["b", "z", "a"], FEATURE_SET_LEGACY)
        self.assertEqual(list(X.columns), ["b", "z", "a"])
        self.assertEqual(absent, ["z"])
        self.assertEqual(X.iloc[0].tolist(), [0.0, 0.0, 1.5])

    def test_legacy_senza_nomi_lascia_tutte_le_colonne_senza_meta(self):
        X, absent = build_model_input(_frame(a=1.0), [], FEATURE_SET_LEGACY)
        self.assertEqual(list(X.columns), ["a"])
        self.assertEqual(absent, [])

    def test_legacy_non_tocca_l_xg_a_zero(self):
        frame = _frame(
            mean_expected_goals_home_stat=0.0, mean_expected_goals_away_stat=0.0, mean_expected_goals_diff_stat=0.0
        )
        X, _ = build_model_input(frame, ["mean_expected_goals_home_stat"], FEATURE_SET_LEGACY)
        self.assertEqual(X["mean_expected_goals_home_stat"].iloc[0], 0.0)

    def test_xg_nan_zero_diventa_vuoto_e_xg_available(self):
        zero = _frame(
            mean_expected_goals_home_stat=0.0, mean_expected_goals_away_stat=0.0,
            mean_expected_goals_diff_stat=0.0, a=2.0,
        )
        reale = _frame(
            mean_expected_goals_home_stat=1.4, mean_expected_goals_away_stat=1.1,
            mean_expected_goals_diff_stat=0.3, a=2.0,
        )
        names = ["a", "mean_expected_goals_home_stat", "mean_expected_goals_diff_stat", "xg_available"]
        Xz, absent_z = build_model_input(zero, names, FEATURE_SET_XG_NAN)
        Xr, _ = build_model_input(reale, names, FEATURE_SET_XG_NAN)
        self.assertTrue(np.isnan(Xz["mean_expected_goals_home_stat"].iloc[0]))
        self.assertTrue(np.isnan(Xz["mean_expected_goals_diff_stat"].iloc[0]))
        self.assertEqual(Xz["xg_available"].iloc[0], 0.0)
        self.assertEqual(Xz["a"].iloc[0], 2.0)
        self.assertEqual(Xr["mean_expected_goals_home_stat"].iloc[0], 1.4)
        self.assertEqual(Xr["xg_available"].iloc[0], 1.0)
        self.assertEqual(absent_z, [])  # xg_available la produce il profilo, non e' "assente"

    def test_xg_nan_colonna_xg_assente_diventa_vuota(self):
        X, absent = build_model_input(_frame(a=1.0), ["a", "mean_expected_goals_home_stat"], FEATURE_SET_XG_NAN)
        self.assertTrue(np.isnan(X["mean_expected_goals_home_stat"].iloc[0]))
        self.assertEqual(absent, ["mean_expected_goals_home_stat"])

    def test_training_e_serving_applicano_la_stessa_trasformazione(self):
        dataset = pd.DataFrame({
            "y": [1, 0], "id_fixture": [1, 2],
            "mean_expected_goals_home_stat": [0.0, 1.2], "mean_expected_goals_away_stat": [0.0, 0.9],
            "mean_expected_goals_diff_stat": [0.0, 0.3], "a": [1.0, 2.0],
        })
        trained = apply_feature_set(dataset, FEATURE_SET_XG_NAN)
        feature_columns = list(trained.drop(columns=["y", "id_fixture"]).columns)
        served, _ = build_model_input(dataset.drop(columns=["y"]), feature_columns, FEATURE_SET_XG_NAN)
        pd.testing.assert_frame_equal(
            trained.drop(columns=["y", "id_fixture"]).reset_index(drop=True), served.reset_index(drop=True)
        )

    def test_gg_largo_e_dc_non_cambiano_i_valori(self):
        frame = _frame(a=1.0, mean_expected_goals_home_stat=0.0)
        for fs in (FEATURE_SET_GG_WIDE, FEATURE_SET_DC_FROM_1X2):
            X, _ = build_model_input(frame, ["a", "mean_expected_goals_home_stat"], fs)
            self.assertEqual(X.iloc[0].tolist(), [1.0, 0.0])

    def test_etichetta_1x2_mai_tra_le_feature(self):
        X, _ = build_model_input(_frame(a=1.0, **{LABEL_1X2_COLUMN: 1}), [], FEATURE_SET_DC_FROM_1X2)
        self.assertNotIn(LABEL_1X2_COLUMN, X.columns)

    def test_run_del_registry(self):
        run = {"feature_names": ["a", "xg_available"], "extra": {"feature_set": FEATURE_SET_XG_NAN}}
        X, absent = build_model_input_for_run(_frame(a=3.0), run)
        self.assertEqual(list(X.columns), ["a", "xg_available"])
        self.assertEqual(absent, [])


def _match(fixture_id, gol_casa, gol_trasf, h2h=True):
    odds = {"under_over_2_5": {"Over 2.5_bookA": "1.90", "Under 2.5_bookA": "1.90"}}
    if h2h:
        odds["h2h"] = {"Home_bookA": "2.0", "Draw_bookA": "3.4", "Away_bookA": "3.8"}
    return {
        "id_fixture": fixture_id, "season": 2026, "current_league": 135,
        "date_match": f"2026-10-{fixture_id:02d}T18:00:00+00:00",
        "id_team_home": 10, "id_team_away": 20, "odds": [odds],
        "mean_statistics": [
            {"id_team": 10, "mean_Total Shots": 13.0, "mean_expected_goals": 0.0},
            {"id_team": 20, "mean_Total Shots": 11.0, "mean_expected_goals": 0.0},
        ],
        "statistics": [
            {"statistics_team_id": 10, "score_ft": gol_casa},
            {"statistics_team_id": 20, "score_ft": gol_trasf},
        ],
    }


class TestProfileDatasets(unittest.TestCase):
    def test_righe_1x2_target_dc_e_tre_classi(self):
        df = build_1x2_rows([_match(1, 2, 1), _match(2, 1, 1), _match(3, 0, 2), _match(4, 1, 0, h2h=False)])
        self.assertEqual(df["id_fixture"].tolist(), [1, 2, 3])
        self.assertEqual(df[LABEL_1X2_COLUMN].tolist(), [0, 1, 2])
        self.assertEqual(df["y"].tolist(), [1, 1, 0])  # 1X = casa >= trasferta
        self.assertIn("prob_norm_home", df.columns)
        self.assertFalse(df.isna().any().any())

    def test_righe_1x2_vuote(self):
        self.assertTrue(build_1x2_rows([]).empty)

    def test_profilo_gg_largo_usa_le_feature_uo_e_il_target_dai_gol(self):
        service = FilterMarketService()
        service._search_matches = lambda seasons=None, status="FT": [_match(1, 2, 1), _match(2, 3, 0)]
        df = build_profile_dataset(service, "goal_no_goal", None, FEATURE_SET_GG_WIDE)
        self.assertEqual(df["y"].tolist(), [1, 0])
        self.assertIn("prob_norm_over_2_5", df.columns)
        self.assertNotIn("prob_norm_goal", df.columns)
        self.assertTrue((df["market"] == "goal_no_goal").all())

    def test_profilo_xg_nan_maschera_lo_zero(self):
        service = FilterMarketService()
        service.build_dataset = lambda market, seasons=None: pd.DataFrame({
            "id_fixture": [1], "y": [1], "mean_expected_goals_home_stat": [0.0],
            "mean_expected_goals_away_stat": [0.0], "mean_expected_goals_diff_stat": [0.0]})
        df = build_profile_dataset(service, "under_over_3_5", None, FEATURE_SET_XG_NAN)
        self.assertTrue(np.isnan(df["mean_expected_goals_home_stat"].iloc[0]))
        self.assertEqual(df["xg_available"].iloc[0], 0.0)

    def test_profilo_legacy_e_il_build_dataset_invariato(self):
        service = FilterMarketService()
        sentinel = pd.DataFrame({"y": [1]})
        service.build_dataset = lambda market, seasons=None: sentinel
        self.assertIs(build_profile_dataset(service, "goal_no_goal", None, FEATURE_SET_LEGACY), sentinel)


if __name__ == "__main__":
    unittest.main()
