"""Test del modello corner a distribuzione (profilo `corners_dist_v1`): distribuzione, quote corner,
storico point-in-time, stimatore, fold, profilo e riga di previsione."""
import pickle
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.ml.markets.corner_model import distribution as dist
from src.ml.markets.corner_model import history as history_module
from src.ml.markets.corner_model.dataset import (
    CORNERS_DIST_FEATURES,
    STAGE1_FEATURES,
    build_corner_dist_dataset,
    corner_book_lines,
    corner_dist_prediction_row,
    corner_odds_features,
)
from src.ml.markets.corner_model.history import CornerHistory, clean_history
from src.ml.markets.corner_model.model import CORNERS_AWAY_COL, CORNERS_HOME_COL, CornerDistributionClassifier
from src.ml.markets.corner_model.training import default_estimator, market_splits, split_frame
from src.ml.markets.profile_datasets import build_profile_dataset
from src.ml.serving.feature_profiles import (
    CORNERS_DIST_MARKETS,
    CORNERS_DIST_SOURCE_MARKET,
    FEATURE_SET_CORNERS_DIST,
    FEATURE_SET_LEGACY,
    build_model_input,
    default_feature_set,
    feature_set_of_run,
    resolve_feature_set,
    source_market,
)
from src.service_ia.training.market_service.filter_market_service import FilterMarketService


def _odds_match(corners, odds_from="sports-api", fixture=1, date="2026-01-10T15:00:00+00:00", home=10, away=20):
    return {
        "id_fixture": fixture, "season": 2025, "current_league": 135, "date_match": date,
        "id_team_home": home, "id_team_away": away, "statistics": [], "mean_statistics": None,
        "odds": [{"odds_from": odds_from, "corners": corners}],
    }


def _ladder(mu=9.8, books=("Bet365", "1xBet", "Unibet"), margin=0.06, lines=(7.5, 8.5, 9.5, 10.5, 11.5, 12.5)):
    """Quote sports-api coerenti con una NB di media `mu` (dispersione 40), con margine."""
    from scipy.stats import nbinom

    out = {}
    for b in books:
        for line in lines:
            p = float(nbinom.sf(np.floor(line), 40.0, 40.0 / (40.0 + mu)))
            out[f"over {line}_{b}"] = f"{1.0 / (p * (1 + margin)):.3f}"
            out[f"under {line}_{b}"] = f"{1.0 / ((1 - p) * (1 + margin)):.3f}"
    return out


def _synthetic_history(n_teams=12, rounds=40, seed=0):
    """Partite sintetiche con forza corner per squadra (attacco) e corner NB."""
    rng = np.random.default_rng(seed)
    att = rng.normal(0, 0.25, n_teams)
    rows, fx = [], 1000
    start = pd.Timestamp("2024-01-06T15:00:00Z")
    for r in range(rounds):
        perm = rng.permutation(n_teams)
        for k in range(0, n_teams, 2):
            h, a = int(perm[k]), int(perm[k + 1])
            mh, ma = 5.3 * np.exp(att[h] - 0.5 * att[a]), 4.4 * np.exp(att[a] - 0.5 * att[h])
            ch = rng.negative_binomial(12, 12 / (12 + mh))
            ca = rng.negative_binomial(10, 10 / (10 + ma))
            if ch == 0 and ca == 0:
                ch = 1
            rows.append({"id_fixture": fx, "date": start + pd.Timedelta(days=7 * r), "league": 135,
                         "home": h, "away": a, "ch": int(ch), "ca": int(ca)})
            fx += 1
    return pd.DataFrame(rows)


def _training_frame(n=1500, seed=3, odds_share=0.6):
    """X con corner nascosti: medie di forma informative, quote corner su una parte delle righe."""
    rng = np.random.default_rng(seed)
    strength_h, strength_a = rng.normal(0, 0.2, n), rng.normal(0, 0.2, n)
    mh, ma = 5.3 * np.exp(strength_h), 4.4 * np.exp(strength_a)
    ch = rng.negative_binomial(12, 12 / (12 + mh))
    ca = rng.negative_binomial(10, 10 / (10 + ma))
    X = pd.DataFrame({c: np.nan for c in CORNERS_DIST_FEATURES}, index=range(n))
    # forma rumorosa, quote corner precise: lo stadio 2 ha informazione in piu' sul totale
    X["cf10_h"], X["cf10_a"] = mh * rng.lognormal(0, 0.35, n), ma * rng.lognormal(0, 0.35, n)
    X["mkt_lam_home"] = 1.4 * np.exp(strength_h) * rng.lognormal(0, 0.35, n)
    X["mkt_lam_away"] = 1.1 * np.exp(strength_a) * rng.lognormal(0, 0.35, n)
    X["mkt_lam_total"] = X["mkt_lam_home"] + X["mkt_lam_away"]
    has_odds = rng.random(n) < odds_share
    X.loc[has_odds, "mkt_c_lam"] = (mh + ma)[has_odds] * rng.lognormal(0, 0.03, has_odds.sum())
    X.loc[has_odds, "mkt_c_mu_ladder"] = (mh + ma)[has_odds] * rng.lognormal(0, 0.05, has_odds.sum())
    X[CORNERS_HOME_COL], X[CORNERS_AWAY_COL] = ch, ca
    y = pd.Series(((ch + ca) > 9.5).astype(int))
    return X, y, has_odds


class TestDistribuzione(unittest.TestCase):
    def test_matrice_somma_uno_e_medie_marginali(self):
        mat = dist.joint_matrices([5.3, 7.0], [4.4, 3.1], 11.0, 9.5, -1.3)
        self.assertTrue(np.allclose(mat.sum(axis=(1, 2)), 1.0))
        g = np.arange(mat.shape[1])
        self.assertAlmostEqual(float((mat[0].sum(axis=1) * g).sum()), 5.3, places=2)
        self.assertAlmostEqual(float((mat[0].sum(axis=0) * g).sum()), 4.4, places=2)

    def test_theta_negativo_riduce_la_covarianza(self):
        g = np.arange(dist.MAX_CORNERS + 1)
        cov = lambda m: float((m * np.outer(g, g)).sum() - (m.sum(axis=1) * g).sum() * (m.sum(axis=0) * g).sum())  # noqa: E731
        indip = dist.joint_matrices([5.3], [4.4], 11.0, 9.5, 0.0)[0]
        neg = dist.joint_matrices([5.3], [4.4], 11.0, 9.5, -1.5)[0]
        self.assertAlmostEqual(cov(indip), 0.0, places=6)
        self.assertLess(cov(neg), -0.5)

    def test_linee_totali_monotone(self):
        rng = np.random.default_rng(0)
        mat = dist.joint_matrices(rng.uniform(3, 8, 30), rng.uniform(2, 7, 30), 11.0, 9.5, -1.3)
        p = np.stack([dist.p_total_over(mat, line) for line in dist.TOTAL_LINES])
        self.assertTrue(np.all(np.diff(p, axis=0) <= 1e-12))

    def test_fit_size_e_theta_recuperano_i_parametri(self):
        rng = np.random.default_rng(1)
        n = 6000
        mu_h, mu_a = np.full(n, 5.3), np.full(n, 4.4)
        ch = rng.negative_binomial(12, 12 / (12 + mu_h))
        self.assertAlmostEqual(dist.fit_nb_size(ch, mu_h), 12.0, delta=3.0)
        # corner indipendenti -> theta vicino a 0
        ca = rng.negative_binomial(10, 10 / (10 + mu_a))
        self.assertLess(abs(dist.fit_theta(ch, ca, mu_h, mu_a, 12.0, 10.0)), 0.4)

    def test_mercati_derivati_coerenti_con_la_matrice(self):
        mat = dist.joint_matrices([5.5], [4.2], 11.0, 9.5, -1.3)[0]
        out = dist.corner_matrix_markets(mat)
        expected = {f"corners_team_home_{x}" for x in ("3_5", "4_5", "5_5", "6_5")}
        expected |= {f"corners_team_away_{x}" for x in ("2_5", "3_5", "4_5", "5_5")}
        expected |= {f"corners_handicap_home_{x}" for x in ("m2_5", "m0_5", "p0_5", "p2_5")}
        self.assertEqual(set(out), expected)
        for entry in out.values():
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=9)
        i, j = np.indices(mat.shape)
        self.assertAlmostEqual(out["corners_team_home_4_5"]["OVER"], float(mat[i >= 5].sum()), places=9)
        self.assertAlmostEqual(out["corners_team_away_2_5"]["UNDER"], float(mat[j <= 2].sum()), places=9)
        # casa -0,5: almeno un corner in piu'; casa +2,5: al massimo due in meno
        self.assertAlmostEqual(out["corners_handicap_home_m0_5"]["HOME"], float(mat[i > j].sum()), places=9)
        self.assertAlmostEqual(out["corners_handicap_home_p2_5"]["HOME"], float(mat[i - j >= -2].sum()), places=9)
        self.assertGreater(out["corners_handicap_home_p0_5"]["HOME"], out["corners_handicap_home_m0_5"]["HOME"])
        self.assertGreater(out["corners_team_home_3_5"]["OVER"], out["corners_team_home_6_5"]["OVER"])


class TestQuoteCorner(unittest.TestCase):
    def test_solo_sports_api_senza_contaminati_e_senza_chiavi_odds_api(self):
        corners = _ladder(books=("Bet365",))
        corners.update({"over 9.5_BetMGM": "1.10", "under 9.5_BetMGM": "9.00",          # contaminato
                        "corner_Over_9.5_Pinnacle": "1.20", "corner_Under_9.5_Pinnacle": "5.0",  # odds-api
                        "over 9_Bet365": "1.70", "under 9_Bet365": "2.10"})             # linea intera
        book = corner_book_lines(_odds_match(corners))
        self.assertEqual(sorted(book["line"].tolist()), [7.5, 8.5, 9.5, 10.5, 11.5, 12.5])
        self.assertTrue((book["n_book"] == 1).all())

    def test_riga_odds_api_ignorata(self):
        self.assertTrue(corner_book_lines(_odds_match(_ladder(), odds_from="odds-api")).empty)
        feats = corner_odds_features(_odds_match(_ladder(), odds_from="odds-api"))
        self.assertTrue(np.isnan(feats["mkt_c_lam"]))

    def test_margine_tolto_e_corner_attesi_vicini_alla_media(self):
        feats = corner_odds_features(_odds_match(_ladder(mu=9.8)))
        self.assertAlmostEqual(feats["mkt_c_mu_ladder"], 9.8, delta=0.15)
        self.assertAlmostEqual(feats["mkt_c_lam"], 9.8, delta=0.8)
        self.assertEqual(feats["mkt_c_nbook"], 3.0)
        self.assertIn(feats["mkt_c_line"], (9.5, 10.5))
        p = feats["prob_norm_corners_over_9_5"]
        self.assertTrue(0.4 < p < 0.6)

    def test_json_stringa_accettato(self):
        import json

        feats = corner_odds_features(_odds_match(json.dumps(_ladder())))
        self.assertTrue(np.isfinite(feats["mkt_c_lam"]))


class TestStorico(unittest.TestCase):
    def setUp(self):
        self.raw = _synthetic_history()
        self.history = CornerHistory(self.raw)

    def test_pulizia_scarta_0_0_e_duplicati_in_disaccordo(self):
        raw = self.raw.rename(columns={"date": "date_match"}).head(5).copy()
        extra = raw.iloc[[0]].copy()
        extra["ch"] = extra["ch"] + 3
        zero = raw.iloc[[1]].copy()
        zero[["ch", "ca"]] = 0
        zero["id_fixture"] = 9999
        out = clean_history(pd.concat([raw, extra, zero]))
        self.assertNotIn(int(raw.iloc[0]["id_fixture"]), out["id_fixture"].tolist())
        self.assertNotIn(9999, out["id_fixture"].tolist())

    def test_nessuna_partita_dello_stesso_giorno_o_successiva(self):
        target = self.raw.iloc[[200]]
        f1 = self.history.features(target)
        # cambiare il risultato di quella partita e di tutte le successive non cambia le sue feature
        changed = self.raw.copy()
        later = changed["date"] >= target["date"].iloc[0]
        changed.loc[later, "ch"] = 25
        f2 = CornerHistory(changed).features(target)
        pd.testing.assert_frame_equal(f1, f2)

    def test_forma_uguale_al_calcolo_diretto(self):
        team, ts = 3, self.raw["date"].iloc[220]
        prev = pd.concat([
            self.raw[(self.raw.home == team) & (self.raw.date < ts)].assign(cf=lambda d: d.ch, ca_=lambda d: d.ca),
            self.raw[(self.raw.away == team) & (self.raw.date < ts)].assign(cf=lambda d: d.ca, ca_=lambda d: d.ch),
        ]).sort_values("date")
        target = pd.DataFrame({"id_fixture": [-1], "date": [ts], "home": [team], "away": [5], "league": [135]})
        f = self.history.features(target).iloc[0]
        self.assertAlmostEqual(f["cf10_h"], prev["cf"].tail(10).mean(), places=9)
        self.assertAlmostEqual(f["ca10_h"], prev["ca_"].tail(10).mean(), places=9)
        ewm = prev["cf"].ewm(halflife=8).mean().iloc[-1]
        self.assertAlmostEqual(f["cf_ewm_h"], ewm, places=9)
        home_only = prev[prev.home == team]
        self.assertAlmostEqual(f["cf_ven10_h"], home_only["cf"].tail(10).mean(), places=9)

    def test_partita_futura_usa_lo_stato_finale_dei_rating(self):
        future = pd.DataFrame({"id_fixture": [-5], "date": [pd.Timestamp("2030-01-01T15:00:00Z")],
                               "home": [1], "away": [2], "league": [135]})
        f = self.history.features(future).iloc[0]
        self.assertTrue(np.isfinite(f["rt_lam_h"]) and np.isfinite(f["rt_lam_a"]))
        self.assertTrue(np.isfinite(f["cf10_h"]) and np.isfinite(f["lg_ch"]))

    def test_rating_di_una_partita_passata_non_nello_storico_come_quello_pre_partita(self):
        row = self.raw.iloc[[230]]
        recorded = self.history.features(row)
        ghost = row.assign(id_fixture=-77)  # stessa data e squadre, ma non nello storico: replay fino alla data
        replayed = self.history.features(ghost)
        np.testing.assert_allclose(recorded[["rt_lam_h", "rt_lam_a"]].to_numpy(), replayed[["rt_lam_h", "rt_lam_a"]].to_numpy())

    def test_replay_memorizzato_per_data(self):
        history = CornerHistory(self.raw)
        ghost = self.raw.iloc[[225]].assign(id_fixture=-78)
        with mock.patch.object(CornerHistory, "_replay", wraps=CornerHistory._replay) as replay:
            first = history.features(ghost)
            second = history.features(ghost.assign(id_fixture=-79))
        self.assertEqual(replay.call_count, 1)
        pd.testing.assert_frame_equal(first.drop(columns="id_fixture", errors="ignore"),
                                      second.drop(columns="id_fixture", errors="ignore"))

    def test_squadra_senza_storico_e_data_mancante(self):
        target = pd.DataFrame({"id_fixture": [1, 2], "date": [pd.Timestamp("2030-01-01T15:00:00Z"), None],
                               "home": [999, 1], "away": [998, 2], "league": [777, 135]})
        f = self.history.features(target)
        self.assertTrue(np.isnan(f.loc[0, "cf10_h"]) and np.isnan(f.loc[0, "lg_ch"]))
        self.assertTrue(np.isfinite(f.loc[0, "rt_lam_h"]))  # rating = media globale
        self.assertTrue(f.loc[1].isna().all())


class TestStimatore(unittest.TestCase):
    def test_fit_ignora_y_e_produce_probabilita_valide(self):
        X, y, has_odds = _training_frame()
        est = CornerDistributionClassifier(target_line=9.5).fit(X, y)
        p = est.predict_proba(X.drop(columns=[CORNERS_HOME_COL, CORNERS_AWAY_COL]))
        self.assertEqual(p.shape, (len(X), 2))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertTrue(np.all((p > 0) & (p < 1)))
        self.assertLess(est.theta2_, 0.5)
        self.assertEqual(est.stage2_rows_, int(has_odds.sum()))
        same = CornerDistributionClassifier(target_line=9.5).fit(X, 1 - y).predict_proba(X)
        np.testing.assert_allclose(p, same)

    def test_quote_corner_mancanti_o_zero_usano_lo_stadio_1(self):
        X, y, _ = _training_frame()
        est = CornerDistributionClassifier(target_line=9.5).fit(X, y)
        row = X.iloc[[0]].copy()
        row["mkt_c_lam"], row["mkt_c_mu_ladder"] = 9.0, 9.0
        _, _, use2 = est.predict_means(row)
        self.assertTrue(use2[0])
        filled = row.copy()
        filled[["mkt_c_lam", "mkt_c_mu_ladder"]] = 0.0  # serving: fillna(0) = quota assente
        nan_row = row.copy()
        nan_row[["mkt_c_lam", "mkt_c_mu_ladder"]] = np.nan
        _, _, use2_zero = est.predict_means(filled)
        self.assertFalse(use2_zero[0])
        np.testing.assert_allclose(est.predict_proba(filled), est.predict_proba(nan_row))

    def test_quote_corner_spostano_la_previsione(self):
        X, y, _ = _training_frame()
        est = CornerDistributionClassifier(target_line=9.5).fit(X, y)
        low, high = X.iloc[[0]].copy(), X.iloc[[0]].copy()
        low[["mkt_c_lam", "mkt_c_mu_ladder"]] = 7.5
        high[["mkt_c_lam", "mkt_c_mu_ladder"]] = 12.5
        self.assertGreater(est.predict_proba(high)[0, 1], est.predict_proba(low)[0, 1] + 0.1)

    def test_linee_dallo_stesso_fit_monotone(self):
        X, y, _ = _training_frame()
        probs = [CornerDistributionClassifier(target_line=line).fit(X, y).predict_proba(X.head(50))[:, 1]
                 for line in (8.5, 9.5, 10.5, 11.5)]
        self.assertTrue(np.all(np.diff(np.stack(probs), axis=0) <= 1e-12))

    def test_clone_pickle_e_corner_mancanti(self):
        X, y, _ = _training_frame()
        est = default_estimator("corners_line_10_5")
        self.assertEqual(est.target_line, 10.5)
        fitted = clone(est).fit(X, y)
        again = pickle.loads(pickle.dumps(fitted))
        np.testing.assert_allclose(again.predict_proba(X.head(5)), fitted.predict_proba(X.head(5)))
        with self.assertRaises(ValueError):
            clone(est).fit(X.drop(columns=[CORNERS_HOME_COL]), y)
        with self.assertRaises(ValueError):
            default_estimator("corners")

    def test_stima_le_medie_meglio_della_costante(self):
        X, y, _ = _training_frame(n=3000)
        est = CornerDistributionClassifier().fit(X, y)
        mu_h, _, _ = est.predict_means(X)
        err_model = np.mean((X[CORNERS_HOME_COL] - mu_h) ** 2)
        err_const = np.mean((X[CORNERS_HOME_COL] - X[CORNERS_HOME_COL].mean()) ** 2)
        self.assertLess(err_model, err_const)


class TestFoldEProfilo(unittest.TestCase):
    def test_fold_test_solo_con_quote_corner_e_training_precedente(self):
        n = 400
        frame = pd.DataFrame({
            "prediction_at": pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"),
            "mkt_c_lam": np.where(np.arange(n) >= 150, 9.5, np.nan),
        })
        splits = market_splits(frame)
        self.assertGreaterEqual(len(splits), 2)
        for train, test in splits:
            self.assertTrue(frame["mkt_c_lam"].iloc[test].notna().all())
            self.assertLess(frame["prediction_at"].iloc[train].max(), frame["prediction_at"].iloc[test].min())
            self.assertTrue(any(i < 150 for i in train))  # lo stadio 1 vede anche le partite senza quote corner

    def test_split_frame_toglie_bersagli_e_meta(self):
        df = pd.DataFrame({"id_fixture": [1], "season": [2025], "league": [1], "market": ["corner_model"],
                           "prediction_at": [pd.Timestamp("2025-01-01", tz="UTC")], "mkt_c_lam": [9.0],
                           CORNERS_HOME_COL: [5], CORNERS_AWAY_COL: [4], "y_over_9_5": [0], "y_over_8_5": [1]})
        X, y = split_frame(df, "corners_line_8_5")
        self.assertEqual(y.tolist(), [1])
        self.assertEqual(sorted(X.columns), sorted(["mkt_c_lam", CORNERS_HOME_COL, CORNERS_AWAY_COL]))

    def test_profilo_registrato_e_richiedibile(self):
        for market in CORNERS_DIST_MARKETS:
            self.assertEqual(resolve_feature_set(market, FEATURE_SET_CORNERS_DIST), FEATURE_SET_CORNERS_DIST)
            self.assertEqual(source_market(market, FEATURE_SET_CORNERS_DIST), CORNERS_DIST_SOURCE_MARKET)
            self.assertEqual(source_market(market, FEATURE_SET_LEGACY), market)
        self.assertEqual(feature_set_of_run({"extra": {"feature_set": FEATURE_SET_CORNERS_DIST}}), FEATURE_SET_CORNERS_DIST)
        with self.assertRaises(ValueError):
            resolve_feature_set("under_over_2_5", FEATURE_SET_CORNERS_DIST)
        with self.assertRaises(ValueError):
            build_profile_dataset(FilterMarketService(), "cards_line_4_5", None, FEATURE_SET_CORNERS_DIST)

    def test_default_dei_mercati_corner(self):
        # Default dal 2026-12-09: batte la ricetta corner precedente sugli stessi fold (vedi feature_profiles).
        for market in CORNERS_DIST_MARKETS:
            self.assertEqual(default_feature_set(market), FEATURE_SET_CORNERS_DIST)
        # i cartellini restano legacy
        self.assertEqual(default_feature_set("cards_line_4_5"), FEATURE_SET_LEGACY)

    def test_build_model_input_mette_zero_alle_feature_assenti(self):
        frame = pd.DataFrame([{"market": CORNERS_DIST_SOURCE_MARKET, "id_fixture": 1, "cf10_h": 5.0}])
        X, absent = build_model_input(frame, list(CORNERS_DIST_FEATURES), FEATURE_SET_CORNERS_DIST)
        self.assertEqual(list(X.columns), list(CORNERS_DIST_FEATURES))
        self.assertIn("mkt_c_lam", absent)
        self.assertEqual(float(X["mkt_c_lam"].iloc[0]), 0.0)


class TestRighe(unittest.TestCase):
    def setUp(self):
        self.raw = _synthetic_history()
        self.history = CornerHistory(self.raw)

    def _future_match(self, corners=None, **kw):
        return _odds_match(_ladder() if corners is None else corners, date="2030-01-05T15:00:00+00:00", home=1, away=2, **kw)

    def test_riga_di_previsione_con_storico_quote_corner_e_meta(self):
        row = corner_dist_prediction_row(self._future_match(), history=self.history)
        self.assertEqual(row["market"], CORNERS_DIST_SOURCE_MARKET)
        self.assertEqual(row["id_fixture"], 1)
        for c in CORNERS_DIST_FEATURES:
            self.assertIn(c, row)
        self.assertTrue(np.isfinite(row["cf10_h"]) and np.isfinite(row["mkt_c_lam"]))
        self.assertTrue(np.isnan(row["mkt_lam_home"]))  # nessuna quota gol nella partita finta

    def test_senza_quote_corner_ne_forma_nessuna_riga(self):
        match = _odds_match({}, date="2030-01-05T15:00:00+00:00", home=555, away=556)
        self.assertIsNone(corner_dist_prediction_row(match, history=self.history))
        # con la forma di entrambe la riga c'e' anche senza quote corner (stadio 1)
        row = corner_dist_prediction_row(self._future_match(corners={}), history=self.history)
        self.assertIsNotNone(row)
        self.assertTrue(np.isnan(row["mkt_c_lam"]))

    def test_frame_di_previsione_dal_mercato_fittizio(self):
        svc = FilterMarketService()
        with mock.patch.object(history_module, "get_cached_corner_history", return_value=self.history), \
                mock.patch("src.ml.markets.corner_model.dataset.get_cached_corner_history", return_value=self.history):
            frames = svc.build_prediction_frames_from_match(self._future_match(), [CORNERS_DIST_SOURCE_MARKET])
        frame = frames[CORNERS_DIST_SOURCE_MARKET]
        self.assertEqual(len(frame), 1)
        self.assertFalse(frame.isna().any().any())  # fillna(0) del serving

    def test_dataset_di_training_con_bersagli_e_corner_nascosti(self):
        matches = []
        for k, r in enumerate(self.raw.tail(30).itertuples()):
            m = _odds_match(_ladder() if k % 2 else {}, fixture=int(r.id_fixture), date=r.date.isoformat(), home=r.home, away=r.away)
            m["statistics"] = [{"statistics_team_id": r.home, "corners": r.ch, "score_ft": 1},
                               {"statistics_team_id": r.away, "corners": r.ca, "score_ft": 0}]
            matches.append(m)
        matches[0]["statistics"][0]["corners"] = 0
        matches[0]["statistics"][1]["corners"] = 0  # 0-0 = dato mancante
        df = build_corner_dist_dataset(matches, history=self.history)
        self.assertEqual(len(df), 29)
        self.assertTrue({CORNERS_HOME_COL, CORNERS_AWAY_COL, "y_over_9_5", "y_over_11_5"} <= set(df.columns))
        tot = df[CORNERS_HOME_COL] + df[CORNERS_AWAY_COL]
        self.assertTrue(((tot > 9.5).astype(int) == df["y_over_9_5"]).all())
        self.assertTrue(df["prediction_at"].is_monotonic_increasing)
        self.assertEqual(int(df["mkt_c_lam"].notna().sum()), 15)
        self.assertTrue(set(STAGE1_FEATURES) <= set(df.columns))


if __name__ == "__main__":
    unittest.main()


class TestGateConProductionADistribuzione(unittest.TestCase):
    """Production gia' a distribuzione: il confronto sugli stessi fold deve passarle i corner reali nascosti
    (non sono feature registrate). Prima falliva e ogni candidato corner/gol attesi restava bloccato."""

    def test_confronto_eseguito(self):
        from src.ml.serving.feature_profiles import FEATURE_SET_CORNERS_DIST
        from src.service_ia.training import train_multi_market as tm

        X, y, _ = _training_frame(n=1200)
        X["prediction_at"] = pd.date_range("2025-01-01", periods=len(X), freq="6h", tz="UTC")
        splits = [(list(range(0, 600)), list(range(600, 900))), (list(range(0, 900)), list(range(900, 1200)))]
        prod = CornerDistributionClassifier(target_line=9.5)
        fake = {"run_id": "p", "estimator": prod, "columns": list(CORNERS_DIST_FEATURES),
                "feature_set": FEATURE_SET_CORNERS_DIST, "reason": None}
        with mock.patch.object(tm, "_production_for_comparison", return_value=fake):
            gate = tm._same_fold_gate_for_market(
                market="corners_line_9_5", X=X.drop(columns=["prediction_at"]), y=y, cv_splits=splits,
                candidate_estimator=CornerDistributionClassifier(target_line=9.5), cv_mode="temporal",
                feature_set=FEATURE_SET_CORNERS_DIST,
            )
        self.assertEqual(gate["n_folds"], 2)
        self.assertIn("production", gate)
        self.assertNotIn("nessun fold valido per il modello in uso", gate.get("reasons", []))

    def test_colonne_nascoste_solo_per_i_modelli_a_distribuzione(self):
        from sklearn.linear_model import LogisticRegression

        from src.ml.markets.goal_model.model import HIDDEN_COLUMNS as GOAL_HIDDEN, GoalDistributionClassifier
        from src.service_ia.training.train_multi_market import _hidden_target_columns

        self.assertEqual(_hidden_target_columns(CornerDistributionClassifier()), (CORNERS_HOME_COL, CORNERS_AWAY_COL))
        self.assertEqual(_hidden_target_columns(GoalDistributionClassifier()), tuple(GOAL_HIDDEN))
        self.assertEqual(_hidden_target_columns(LogisticRegression()), ())
