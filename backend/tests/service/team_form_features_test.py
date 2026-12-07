import unittest

import numpy as np
import pandas as pd

from src.ml.features.team_form_features import (
    MIN_HISTORY,
    POISSON_COLUMNS,
    XG_AVAILABLE_COLUMN,
    attach_features,
    build_team_form_features,
    dixon_coles_score_matrix,
    form_columns,
    mask_missing_xg,
    poisson_goal_features,
)


def _matches(rows):
    """rows: (id_fixture, data, casa, trasferta, gol_casa, gol_trasferta[, xgh, xga])"""
    cols = ["id_fixture", "date_match", "id_team_home", "id_team_away", "gh", "ga", "xgh", "xga"]
    data = []
    for r in rows:
        r = list(r) + [np.nan, np.nan] * (8 - len(r) > 0)
        data.append(r[:8])
    df = pd.DataFrame(data, columns=cols)
    df["league"] = 1
    return df


def _season(n=30, seed=0):
    """Campionato sintetico: squadre 1..6, giornate a date crescenti."""
    rng = np.random.default_rng(seed)
    rows, fid = [], 1
    for day in range(n):
        teams = rng.permutation([1, 2, 3, 4, 5, 6])
        for k in range(0, 6, 2):
            rows.append((fid, f"2024-01-{day + 1:02d}T15:00:00+00:00", int(teams[k]), int(teams[k + 1]),
                         int(rng.poisson(1.5)), int(rng.poisson(1.1)), float(rng.uniform(0.3, 2.5)), float(rng.uniform(0.3, 2.0))))
            fid += 1
    return _matches(rows)


class TestMaskMissingXg(unittest.TestCase):
    def test_zero_diventa_nan_e_flag(self):
        df = pd.DataFrame({
            "mean_expected_goals_home_stat": [0.0, 1.4, 0.0, 1.2],
            "mean_expected_goals_away_stat": [0.0, 1.1, 0.9, 0.0],
            "mean_expected_goals_diff_stat": [0.0, 0.3, 0.9, 1.2],
        })
        out = mask_missing_xg(df)
        self.assertTrue(out["mean_expected_goals_home_stat"].isna().tolist() == [True, False, True, False])
        self.assertEqual(out[XG_AVAILABLE_COLUMN].tolist(), [0.0, 1.0, 0.0, 0.0])
        # differenza solo dove entrambi noti
        self.assertAlmostEqual(out["mean_expected_goals_diff_stat"].iloc[1], 0.3)
        self.assertTrue(out["mean_expected_goals_diff_stat"].iloc[[0, 2, 3]].isna().all())
        # l'originale non viene toccato
        self.assertEqual(df["mean_expected_goals_home_stat"].iloc[0], 0.0)

    def test_senza_colonne_xg_flag_zero(self):
        out = mask_missing_xg(pd.DataFrame({"a": [1, 2]}))
        self.assertEqual(out[XG_AVAILABLE_COLUMN].tolist(), [0.0, 0.0])


class TestBuildTeamForm(unittest.TestCase):
    def test_nessuna_storia_e_nan(self):
        form = build_team_form_features(_season(2))
        self.assertTrue(form["form_gf_10_home"].isna().all())
        self.assertTrue((form["form_n_home"] < MIN_HISTORY).all())

    def test_usa_solo_il_passato(self):
        # La squadra 1 gioca 4 volte in casa contro la 2 con 1,2,3,4 gol fatti, 0 subiti.
        rows = [(i + 1, f"2024-02-{i + 1:02d}T15:00:00+00:00", 1, 2, i + 1, 0) for i in range(4)]
        form = build_team_form_features(_matches(rows))
        # alla 4a partita la storia della squadra 1 sono le prime 3: media gol (1+2+3)/3 = 2
        self.assertAlmostEqual(form.loc[4, "form_gf_10_home"], 2.0)
        self.assertAlmostEqual(form.loc[4, "form_ga_10_home"], 0.0)
        # e non include la partita stessa (4 gol)
        self.assertNotAlmostEqual(form.loc[4, "form_gf_10_home"], 2.5)

    def test_cambiare_il_futuro_non_cambia_il_passato(self):
        base = _season(12, seed=3)
        a = build_team_form_features(base)
        mod = base.copy()
        ultimo = mod["id_fixture"].max()
        mod.loc[mod["id_fixture"] >= ultimo - 1, ["gh", "ga", "xgh", "xga"]] = [9, 9, 5.0, 5.0]
        b = build_team_form_features(mod)
        passato = a.index[a.index < ultimo - 1]
        pd.testing.assert_frame_equal(a.loc[passato], b.loc[passato])

    def test_stessa_data_non_si_vedono(self):
        rows = [(i + 1, f"2024-03-{i + 1:02d}T15:00:00+00:00", 1, 2, 2, 1) for i in range(3)]
        # due partite alla stessa ora della squadra 1 (caso anomalo): non devono vedersi
        rows += [(10, "2024-03-10T15:00:00+00:00", 1, 3, 5, 5), (11, "2024-03-10T15:00:00+00:00", 1, 4, 0, 0)]
        form = build_team_form_features(_matches(rows))
        self.assertAlmostEqual(form.loc[10, "form_gf_10_home"], form.loc[11, "form_gf_10_home"])

    def test_xg_zero_trattato_come_assente(self):
        rows = [(i + 1, f"2024-04-{i + 1:02d}T15:00:00+00:00", 1, 2, 1, 1, 0.0, 0.0) for i in range(5)]
        form = build_team_form_features(_matches(rows))
        self.assertTrue(form["form_xgf_home"].isna().all())

    def test_colonne_attese_presenti(self):
        form = build_team_form_features(_season(15))
        for col in form_columns(with_xg=True):
            self.assertIn(col, form.columns)

    def test_attach_features_mantiene_ordine_e_righe(self):
        form = build_team_form_features(_season(10))
        frame = pd.DataFrame({"id_fixture": [5, 1, 99], "y": [1, 0, 1]})
        out = attach_features(frame, form)
        self.assertEqual(out["id_fixture"].tolist(), [5, 1, 99])
        self.assertTrue(out.loc[2, "form_gf_10_home"] != out.loc[2, "form_gf_10_home"])  # NaN per fixture sconosciuta


class TestPoisson(unittest.TestCase):
    def test_matrice_somma_uno(self):
        m = dixon_coles_score_matrix([1.4, 0.8], [1.1, 2.0])
        np.testing.assert_allclose(m.sum(axis=(1, 2)), 1.0, atol=1e-12)

    def test_rho_zero_e_poisson_indipendente(self):
        m = dixon_coles_score_matrix([1.5], [1.0], rho=0.0, max_goals=15)
        from scipy.stats import poisson
        atteso = poisson.pmf(2, 1.5) * poisson.pmf(1, 1.0)
        self.assertAlmostEqual(m[0, 2, 1], atteso, places=6)

    def test_rho_negativo_aumenta_lo_zero_a_zero(self):
        indep = dixon_coles_score_matrix([1.4], [1.1], rho=0.0)[0, 0, 0]
        dc = dixon_coles_score_matrix([1.4], [1.1], rho=-0.1)[0, 0, 0]
        self.assertGreater(dc, indep)

    def test_probabilita_monotone_e_in_range(self):
        form = build_team_form_features(_season(40, seed=1))
        poi = poisson_goal_features(form).dropna()
        self.assertGreater(len(poi), 10)
        self.assertTrue((poi["poi_p_over_1_5"] >= poi["poi_p_over_2_5"] - 1e-12).all())
        self.assertTrue((poi["poi_p_over_2_5"] >= poi["poi_p_over_3_5"] - 1e-12).all())
        self.assertTrue(((poi[POISSON_COLUMNS[3:]] >= 0) & (poi[POISSON_COLUMNS[3:]] <= 1)).all().all())
        np.testing.assert_allclose(poi["poi_lambda_total"], poi["poi_lambda_home"] + poi["poi_lambda_away"])

    def test_nan_dove_forma_o_lega_ignote(self):
        form = build_team_form_features(_season(2))
        poi = poisson_goal_features(form)
        self.assertTrue(poi["poi_lambda_home"].isna().all())

    def test_attacco_forte_alza_lambda(self):
        form = build_team_form_features(_season(40, seed=2)).dropna().iloc[[-1]].copy()
        debole = poisson_goal_features(form)
        forte = form.copy()
        forte["form_gf_10_home"] = forte["form_gf_10_home"] + 1.5
        self.assertGreater(poisson_goal_features(forte)["poi_lambda_home"].iloc[0], debole["poi_lambda_home"].iloc[0])


if __name__ == "__main__":
    unittest.main()
