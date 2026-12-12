"""Test del modello sui gol attesi (Poisson/Dixon-Coles): distribuzione, stimatore, dataset, profilo."""
import pickle
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.ml.markets.goal_model import distribution as dist
from src.ml.markets.goal_model.dataset import (
    GOAL_DIST_FEATURES,
    build_goal_dist_dataset,
    goal_dist_prediction_row,
    market_implied_lambdas,
)
from src.ml.markets.goal_model.model import GOALS_AWAY_COL, GOALS_HOME_COL, GoalDistributionClassifier
from src.ml.markets.goal_model.training import default_estimator, market_splits
from src.ml.serving.feature_profiles import (
    FEATURE_SET_GOAL_DIST,
    GOAL_DIST_SOURCE_MARKET,
    feature_set_of_run,
    resolve_feature_set,
    source_market,
)
from src.service_ia.training.market_service.filter_market_service import FilterMarketService


class TestDistribuzione(unittest.TestCase):
    def test_matrici_somma_uno_e_poisson_indipendente(self):
        mat = dist.score_matrices([1.4, 0.8], [1.1, 0.6], rho=0.0, lam3=0.0)
        self.assertTrue(np.allclose(mat.sum(axis=(1, 2)), 1.0))
        # Poisson indipendente: P(Goal) = (1 - e^-lh)(1 - e^-la), a meno della coda oltre 10 gol
        esatto = (1 - np.exp(-1.4)) * (1 - np.exp(-1.1))
        self.assertAlmostEqual(dist.p_btts(mat)[0], esatto, places=4)

    def test_somma_goal_e_no_goal_uno_e_linee_monotone(self):
        rng = np.random.default_rng(0)
        lh, la = rng.uniform(0.3, 3.0, 50), rng.uniform(0.3, 2.5, 50)
        mat = dist.score_matrices(lh, la, rho=-0.1, lam3=0.08)
        over = dist.over_lines(mat)
        self.assertTrue(np.all(over[1.5] >= over[2.5] - 1e-12))
        self.assertTrue(np.all(over[2.5] >= over[3.5] - 1e-12))
        p = dist.p_btts(mat)
        self.assertTrue(np.all((p > 0) & (p < 1)))
        self.assertTrue(np.allclose(p + (1.0 - p), 1.0))

    def test_dixon_coles_negativo_alza_0_0_e_1_1_abbassa_1_0(self):
        a = dist.score_matrices([1.3], [1.1], rho=0.0)[0]
        b = dist.score_matrices([1.3], [1.1], rho=-0.12)[0]
        self.assertGreater(b[1, 1], a[1, 1])
        self.assertLess(b[1, 0], a[1, 0])

    def test_componente_comune_mantiene_le_medie_marginali_e_alza_la_correlazione(self):
        mat = dist.score_matrices([1.5], [1.2], rho=0.0, lam3=0.2)[0]
        g = np.arange(mat.shape[0])
        self.assertAlmostEqual(float((mat.sum(axis=1) * g).sum()), 1.5, places=2)
        self.assertAlmostEqual(float((mat.sum(axis=0) * g).sum()), 1.2, places=2)
        indep = dist.score_matrices([1.5], [1.2], rho=0.0, lam3=0.0)[0]
        cov = lambda m: float((m * np.outer(g, g)).sum() - (m.sum(axis=1) * g).sum() * (m.sum(axis=0) * g).sum())  # noqa: E731
        self.assertGreater(cov(mat), cov(indep) + 0.1)

    def test_multigol_e_risultato_esatto_somma_uno(self):
        mat = dist.score_matrices([1.6, 0.9], [1.0, 1.2], rho=-0.08)
        mg = dist.multigol_probabilities(mat)
        self.assertTrue(np.allclose(mg["1-3"], dist.p_total_between(mat, 1, 3)))
        self.assertTrue(np.all(mg["1-3"] >= mg["2-3"]))
        ex = dist.exact_score_probabilities(mat)
        self.assertTrue(np.allclose(sum(ex.values()), 1.0))
        self.assertIn(dist.OTHER_LABEL, ex)
        self.assertTrue(np.all(ex[dist.OTHER_LABEL] >= 0))

    def test_p_1x2_somma_uno_e_target_risultato_esatto(self):
        mat = dist.score_matrices([1.2], [1.2])
        self.assertAlmostEqual(float(dist.p_1x2(mat).sum()), 1.0)
        labels = dist.exact_score_target([1, 0, 5], [1, 0, 4])
        self.assertEqual(labels.tolist(), [dist.EXACT_SCORES.index((1, 1)), dist.EXACT_SCORES.index((0, 0)), len(dist.EXACT_SCORES)])

    def test_fit_rho_recupera_dipendenza_negativa(self):
        rng = np.random.default_rng(1)
        n = 6000
        lh, la = np.full(n, 1.3), np.full(n, 1.1)
        mat = dist.score_matrices(lh, la, rho=-0.15)
        flat = mat[0].ravel()
        idx = rng.choice(flat.size, size=n, p=flat / flat.sum())
        gh, ga = idx // mat.shape[1], idx % mat.shape[1]
        self.assertLess(dist.fit_rho(gh, ga, lh, la), -0.05)


def _dati(n=600, seed=3):
    rng = np.random.default_rng(seed)
    tot = rng.uniform(2.0, 3.6, n)
    share = rng.uniform(0.35, 0.7, n)
    lh, la = tot * share, tot * (1 - share)
    gh, ga = rng.poisson(lh), rng.poisson(la)
    X = pd.DataFrame({"mkt_lam_total": tot, "mkt_share_home": share, "otro": rng.normal(size=n)})
    X[GOALS_HOME_COL] = gh
    X[GOALS_AWAY_COL] = ga
    return X, ((gh > 0) & (ga > 0)).astype(int)


class TestStimatore(unittest.TestCase):
    def test_fit_predict_binario_somma_uno_e_ignora_y(self):
        X, y = _dati()
        est = GoalDistributionClassifier(target="btts", feature_columns=["mkt_lam_total", "mkt_share_home"], alpha=0.01)
        est.fit(X, np.zeros(len(X)))  # y ignorato: contano i gol nelle colonne nascoste
        p = est.predict_proba(X.drop(columns=[GOALS_HOME_COL, GOALS_AWAY_COL]))
        self.assertEqual(p.shape, (len(X), 2))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertGreater(np.corrcoef(p[:, 1], y)[0, 1], 0.1)

    def test_gol_attesi_crescono_col_totale_di_mercato(self):
        X, _ = _dati()
        est = GoalDistributionClassifier(target="over_2_5", feature_columns=["mkt_lam_total", "mkt_share_home"]).fit(X)
        lh, la = est.predict_lambdas(X)
        self.assertGreater(np.corrcoef(lh + la, X["mkt_lam_total"])[0, 1], 0.9)

    def test_linee_over_coerenti_perche_stessa_distribuzione(self):
        X, _ = _dati()
        cols = ["mkt_lam_total", "mkt_share_home"]
        p = {t: GoalDistributionClassifier(target=t, feature_columns=cols, lam3="fit").fit(X).predict_proba(X)[:, 1]
             for t in ("over_1_5", "over_2_5", "over_3_5")}
        self.assertTrue(np.all(p["over_1_5"] >= p["over_2_5"] - 1e-9))
        self.assertTrue(np.all(p["over_2_5"] >= p["over_3_5"] - 1e-9))

    def test_clonabile_picklabile_e_senza_gol_in_previsione(self):
        X, _ = _dati()
        est = clone(GoalDistributionClassifier(target="btts", feature_columns=["mkt_lam_total"])).fit(X)
        back = pickle.loads(pickle.dumps(est))
        Xp = X[["mkt_lam_total"]].head(5)
        self.assertTrue(np.allclose(est.predict_proba(Xp), back.predict_proba(Xp)))

    def test_senza_gol_nel_training_errore_chiaro(self):
        X, _ = _dati()
        with self.assertRaises(ValueError):
            GoalDistributionClassifier(feature_columns=["mkt_lam_total"]).fit(X.drop(columns=[GOALS_HOME_COL]))

    def test_target_e_post_sconosciuti_rifiutati(self):
        X, _ = _dati()
        with self.assertRaises(ValueError):
            GoalDistributionClassifier(target="over_9_5").fit(X)
        with self.assertRaises(ValueError):
            GoalDistributionClassifier(post="boh").fit(X)

    def test_platt_e_stack_market_restano_probabilita(self):
        X, _ = _dati()
        X["prob_norm_goal"] = 0.55
        for post in ("platt", "stack_market"):
            est = GoalDistributionClassifier(target="btts", feature_columns=["mkt_lam_total", "mkt_share_home"],
                                             post=post, market_column="prob_norm_goal").fit(X)
            p = est.predict_proba(X)[:, 1]
            self.assertTrue(np.all((p > 0) & (p < 1)))

    def test_default_estimator_per_mercato(self):
        self.assertEqual(default_estimator("goal_no_goal").target, "btts")
        self.assertEqual(default_estimator("goal_no_goal").post, "platt")
        self.assertEqual(default_estimator("under_over_2_5").post, "none")  # linee coerenti per costruzione
        self.assertEqual(default_estimator("under_over_3_5").target, "over_3_5")
        with self.assertRaises(ValueError):
            default_estimator("h2h")


class TestCorrezionePerClasse(unittest.TestCase):
    """Correzione per classe dei punteggi (12/12/2026: 0-0 sovrastimato, 2-2 sottostimato)."""

    COLS = ["mkt_lam_total", "mkt_share_home"]

    def test_bias_nullo_o_assente_lascia_la_matrice(self):
        mat = dist.score_matrices([1.4, 1.1], [1.0, 1.3], rho=-0.05)
        self.assertIs(dist.apply_score_bias(mat, None), mat)
        same = dist.apply_score_bias(mat, np.zeros(len(dist.EXACT_SCORES) + 1))
        self.assertTrue(np.allclose(same, mat))

    def test_equivale_al_softmax_sulle_classi_e_resta_una_distribuzione(self):
        mat = dist.score_matrices([1.4], [1.1])
        b = np.zeros(len(dist.EXACT_SCORES) + 1)
        b[0] = -0.3  # 0-0 giu'
        out = dist.apply_score_bias(mat, b)
        self.assertAlmostEqual(float(out.sum()), 1.0)
        p0 = dist.exact_score_probabilities(mat)["0-0"][0]
        expected = p0 * np.exp(-0.3) / (1 - p0 + p0 * np.exp(-0.3))
        self.assertAlmostEqual(float(dist.exact_score_probabilities(out)["0-0"][0]), float(expected))
        over = dist.over_lines(out)
        self.assertTrue(np.all(over[1.5] >= over[2.5]) and np.all(over[2.5] >= over[3.5]))

    def test_stima_ritrova_un_errore_sistematico(self):
        # gol veri con meno 0-0 del Poisson: la correzione stimata abbassa lo 0-0
        rng = np.random.default_rng(7)
        X, _ = _dati(n=4000, seed=7)
        gh, ga = X[GOALS_HOME_COL].to_numpy().copy(), X[GOALS_AWAY_COL].to_numpy().copy()
        zero = np.flatnonzero((gh == 0) & (ga == 0))
        flip = zero[rng.random(len(zero)) < 0.35]
        gh[flip] = 1
        X[GOALS_HOME_COL], X[GOALS_AWAY_COL] = gh, ga
        plain = GoalDistributionClassifier(target="over_2_5", feature_columns=self.COLS, lam3="fit").fit(X)
        fixed = GoalDistributionClassifier(target="over_2_5", feature_columns=self.COLS, lam3="fit", score_bias=True).fit(X)
        real = float(((gh == 0) & (ga == 0)).mean())
        p_plain = float(dist.exact_score_probabilities(plain.predict_matrix(X))["0-0"].mean())
        p_fixed = float(dist.exact_score_probabilities(fixed.predict_matrix(X))["0-0"].mean())
        self.assertLess(abs(p_fixed - real), abs(p_plain - real))
        self.assertLess(fixed.score_bias_[0], 0)
        self.assertTrue(np.allclose(fixed.predict_matrix(X).sum(axis=(1, 2)), 1.0))

    def test_modelli_salvati_prima_restano_identici_e_clonabili(self):
        X, _ = _dati()
        est = GoalDistributionClassifier(target="over_2_5", feature_columns=self.COLS).fit(X)
        expected = est.predict_matrix(X.head(5))
        del est.__dict__["score_bias"], est.__dict__["score_bias_"]  # come un pickle di prima
        old = pickle.loads(pickle.dumps(est))
        self.assertFalse(old.get_params()["score_bias"])
        self.assertTrue(np.allclose(old.predict_matrix(X.head(5)), expected))
        self.assertFalse(clone(old).score_bias)

    def test_profilo_usa_la_correzione(self):
        for market in ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5"):
            self.assertTrue(default_estimator(market).score_bias)


def _match(fid, gh, ga, day, over=("1.90", "1.90"), h2h=("2.10", "3.40", "3.50"), gg=None, l15=True):
    odds = {
        "under_over_2_5": {"Over 2.5_bookA": over[0], "Under 2.5_bookA": over[1]},
        "h2h": {"Home_bookA": h2h[0], "Draw_bookA": h2h[1], "Away_bookA": h2h[2]},
    }
    if l15:
        odds["under_over_1_5"] = {"Over 1.5_bookA": "1.30", "Under 1.5_bookA": "3.40"}
    odds["under_over_3_5"] = {"Over 3.5_bookA": "2.80", "Under 3.5_bookA": "1.42"}
    if gg:
        odds["goal_no_goal"] = {"Goal_bookA": gg[0], "No Goal_bookA": gg[1]}
    return {
        "id_fixture": fid, "season": 2026, "current_league": 135, "date_match": f"2026-10-{day:02d}T18:00:00+00:00",
        "id_team_home": 10, "id_team_away": 20, "odds": [odds],
        "mean_statistics": [{"id_team": 10, "mean_Total Shots": 13.0}, {"id_team": 20, "mean_Total Shots": 11.0}],
        "statistics": [{"statistics_team_id": 10, "score_ft": gh}, {"statistics_team_id": 20, "score_ft": ga}],
    }


def _service():
    return FilterMarketService.__new__(FilterMarketService)  # senza connessione al DB


class TestDataset(unittest.TestCase):
    def test_gol_attesi_impliciti_coerenti_con_le_quote(self):
        out = market_implied_lambdas(np.array([0.5, 0.65]), np.array([0.45, 0.45]), np.array([0.27, 0.27]), np.array([0.28, 0.28]))
        self.assertLess(out["mkt_lam_total"][0], out["mkt_lam_total"][1])  # piu' Over -> piu' gol attesi
        self.assertAlmostEqual(out["mkt_lam_total"][0], out["mkt_lam_home"][0] + out["mkt_lam_away"][0])
        self.assertGreater(out["mkt_share_home"][0], 0.5)  # la casa e' favorita

    def test_riga_di_previsione_ha_le_feature_e_nessun_gol(self):
        row = goal_dist_prediction_row(_match(1, 2, 1, 1, gg=("1.8", "1.95")), _service())
        for col in GOAL_DIST_FEATURES:
            self.assertIn(col, row)
            self.assertTrue(np.isfinite(row[col]))
        self.assertNotIn(GOALS_HOME_COL, row)
        self.assertAlmostEqual(row["prob_norm_home"] + row["prob_norm_draw"] + row["prob_norm_away"], 1.0)

    def test_senza_quote_ou25_nessuna_riga(self):
        m = _match(1, 1, 1, 1)
        m["odds"][0].pop("under_over_2_5")
        self.assertIsNone(goal_dist_prediction_row(m, _service()))

    def test_dataset_target_e_stessa_riga_del_serving(self):
        matches = [_match(1, 2, 1, 1), _match(2, 0, 0, 2), _match(3, 3, 0, 3, l15=False)]
        df = build_goal_dist_dataset(matches, service=_service())
        self.assertEqual(df["y_btts"].tolist(), [1, 0, 0])
        self.assertEqual(df["y_over_2_5"].tolist(), [1, 0, 1])
        self.assertEqual(df["y_over_1_5"].tolist(), [1, 0, 1])
        serving = goal_dist_prediction_row(matches[0], _service())
        for col in GOAL_DIST_FEATURES:
            self.assertAlmostEqual(float(df[col].iloc[0]), float(serving[col]))

    def test_scarta_partite_senza_gol_o_senza_quote(self):
        m_no_gol = _match(2, 1, 1, 2)
        m_no_gol["statistics"] = []
        m_no_quote = _match(3, 1, 1, 3)
        m_no_quote["odds"] = []
        df = build_goal_dist_dataset([_match(1, 1, 1, 1), m_no_gol, m_no_quote], service=_service())
        self.assertEqual(df["id_fixture"].tolist(), [1])
        self.assertTrue(build_goal_dist_dataset([], service=_service()).empty)

    def test_frame_di_previsione_dal_servizio(self):
        frames = _service().build_prediction_frames_from_match(_match(5, 1, 1, 5), [GOAL_DIST_SOURCE_MARKET])
        self.assertIn(GOAL_DIST_SOURCE_MARKET, frames)
        self.assertEqual(int(frames[GOAL_DIST_SOURCE_MARKET].iloc[0]["id_fixture"]), 5)
        self.assertTrue(set(GOAL_DIST_FEATURES) <= set(frames[GOAL_DIST_SOURCE_MARKET].columns))


class TestFold(unittest.TestCase):
    def test_finestre_di_test_dalle_righe_con_la_quota_della_linea(self):
        n = 400
        frame = pd.DataFrame({
            "prediction_at": pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC"),
            "prob_norm_over_1_5": np.where(np.arange(n) % 2 == 0, 0.75, np.nan),
            "prob_norm_over_2_5": 0.5, "prob_norm_goal": 0.5, "prob_norm_over_3_5": 0.3,
        })
        splits = market_splits(frame, "under_over_1_5")
        self.assertGreaterEqual(len(splits), 2)
        for train, test in splits:
            self.assertTrue(all(i % 2 == 0 for i in test))  # test solo dove c'e' la quota
            self.assertLess(max(train), min(test))  # nessun look-ahead
        full = market_splits(frame, "under_over_2_5")
        self.assertEqual(sum(len(t) for _, t in full), sum(len(t) for _, t in market_splits(frame, "goal_no_goal")))


class TestProfilo(unittest.TestCase):
    def test_profilo_valido_per_i_quattro_mercati_non_per_gli_altri(self):
        for m in ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5"):
            self.assertEqual(resolve_feature_set(m, FEATURE_SET_GOAL_DIST), FEATURE_SET_GOAL_DIST)
            self.assertEqual(source_market(m, FEATURE_SET_GOAL_DIST), GOAL_DIST_SOURCE_MARKET)
        with self.assertRaises(ValueError):
            resolve_feature_set("h2h", FEATURE_SET_GOAL_DIST)

    def test_marcatore_nel_registry_riconosciuto(self):
        self.assertEqual(feature_set_of_run({"extra": {"feature_set": FEATURE_SET_GOAL_DIST}}), FEATURE_SET_GOAL_DIST)


if __name__ == "__main__":
    unittest.main()


class TestMercatiDerivati(unittest.TestCase):
    def test_modello_incapsulato_multigol_e_risultato_esatto(self):
        from src.ml.markets.goal_model.derived_markets import GoalMatrixMarketModel, predict_goal_markets

        X, _ = _dati()
        gm = GoalDistributionClassifier(target="over_2_5", feature_columns=["mkt_lam_total", "mkt_share_home"], lam3="fit")
        mg = GoalMatrixMarketModel(goal_model=gm, kind="multigol").fit(X)
        ex = GoalMatrixMarketModel(goal_model=gm, kind="exact_score").fit(X)
        Xp = X.head(7)
        self.assertEqual(mg.predict_proba(Xp).shape, (7, len(dist.MULTIGOL_RANGES)))
        self.assertEqual(ex.predict_proba(Xp).shape, (7, len(dist.EXACT_SCORES) + 1))
        self.assertTrue(np.allclose(ex.predict_proba(Xp).sum(axis=1), 1.0))
        self.assertEqual(ex.classes_[-1], dist.OTHER_LABEL)
        out = predict_goal_markets(mg.goal_model_, Xp)
        self.assertTrue(np.allclose(out["over"]["1.5"] - out["over"]["2.5"] >= -1e-12, True))
        self.assertTrue(np.allclose(out["1x2"].sum(axis=1), 1.0))

    def test_valutazione_contro_la_frequenza_sugli_stessi_fold(self):
        from src.ml.markets.goal_model.derived_markets import evaluate_derived_markets

        X, _ = _dati(n=900)
        splits = [(list(range(0, 450)), list(range(450, 600))), (list(range(0, 600)), list(range(600, 750)))]
        gm = GoalDistributionClassifier(target="over_2_5", feature_columns=["mkt_lam_total", "mkt_share_home"], lam3="fit")
        res = evaluate_derived_markets(X, splits, gm)
        self.assertEqual(res["risultato_esatto"]["rows"], 300)
        self.assertEqual(set(res["multigol"]), {"1-2", "1-3", "2-3", "2-4", "3-5"})
        # i dati sono generati da quel modello: deve battere la frequenza storica
        self.assertLess(res["risultato_esatto"]["delta_log_loss"], 0.0)
        self.assertTrue(res["risultato_esatto"]["ha_senso"])
        self.assertTrue(all("ha_senso" in e for e in res["multigol"].values()))
        for entry in res["multigol"].values():
            self.assertTrue(np.isfinite(entry["delta_log_loss"]))
            self.assertEqual(entry["rows"], 300)


def _matches_sintetiche(n=420, seed=5):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        tot = rng.uniform(2.0, 3.4)
        share = rng.uniform(0.38, 0.66)
        gh, ga = int(rng.poisson(tot * share)), int(rng.poisson(tot * (1 - share)))
        p_over = float(np.clip(1 - np.exp(-tot) * (1 + tot + tot ** 2 / 2), 0.2, 0.85))
        ph = share * 0.75
        day = 1 + i // 14
        m = _match(1000 + i, gh, ga, 1, over=(f"{1 / p_over * 1.04:.2f}", f"{1 / (1 - p_over) * 1.04:.2f}"),
                   h2h=(f"{1 / ph:.2f}", "3.40", f"{1 / (0.74 - ph + 0.2):.2f}"), l15=bool(i % 2))
        m["date_match"] = f"{2026 + (day // 330):04d}-{1 + (day // 28) % 12:02d}-{1 + day % 28:02d}T{10 + i % 10:02d}:00:00+00:00"
        out.append(m)
    return out


class TestAddestramentoSenzaDb(unittest.TestCase):
    def test_train_goal_dist_market_su_frame_sintetico(self):
        from src.ml.markets.goal_model.training import train_goal_dist_market

        frame = build_goal_dist_dataset(_matches_sintetiche(), service=_service())
        self.assertGreater(len(frame), 300)
        for market in ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5"):
            res = train_goal_dist_market(market, save_model=False, frame=frame)
            self.assertEqual(res.status, "trained", market)
            self.assertEqual(res.selected_features, list(GOAL_DIST_FEATURES))
            p = res.estimator.predict_proba(frame[list(GOAL_DIST_FEATURES)].head(5))
            self.assertTrue(np.allclose(p.sum(axis=1), 1.0))

    def test_linee_dei_modelli_addestrati_separatamente_restano_monotone(self):
        from src.ml.markets.goal_model.training import train_goal_dist_market

        frame = build_goal_dist_dataset(_matches_sintetiche(), service=_service())
        X = frame[list(GOAL_DIST_FEATURES)]
        p = {m: train_goal_dist_market(m, save_model=False, frame=frame).estimator.predict_proba(X)[:, 1]
             for m in ("under_over_1_5", "under_over_2_5", "under_over_3_5")}
        self.assertTrue(np.all(p["under_over_1_5"] >= p["under_over_2_5"] - 1e-9))
        self.assertTrue(np.all(p["under_over_2_5"] >= p["under_over_3_5"] - 1e-9))

    def test_btts_market_costruisce_il_frame_del_profilo(self):
        from src.ml.markets.btts.btts_market import build_goal_no_goal_frame_from_records

        frame = build_goal_no_goal_frame_from_records(_matches_sintetiche(60), feature_set=FEATURE_SET_GOAL_DIST)
        self.assertIn("y", frame.columns)
        self.assertTrue(set(GOAL_DIST_FEATURES) <= set(frame.columns))
