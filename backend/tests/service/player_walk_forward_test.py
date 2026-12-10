"""Test del banco di prova walk-forward dei giocatori e delle feature candidate (dati inventati e minuscoli)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.player import extra_features as ef
from src.ml.evaluation.player_walk_forward import (
    paired_bootstrap_logloss, passes_gate, precision_at_n, run_walk_forward, sort_dataset, walk_forward_folds,
)


def _dates(n_days: int, per_day: int = 5) -> pd.Series:
    base = pd.Timestamp("2025-01-01", tz="UTC")
    return pd.Series([base + pd.Timedelta(days=d) for d in range(n_days) for _ in range(per_day)])


class FoldsTest(unittest.TestCase):
    def test_nessun_training_successivo_al_test(self):
        dates = _dates(100)
        folds = walk_forward_folds(dates, n_folds=4, start_fraction=0.4)
        self.assertEqual(len(folds), 4)
        for train, test in folds:
            self.assertLess(dates.iloc[train].max(), dates.iloc[test].min())

    def test_fold_di_test_disgiunti_e_training_crescente(self):
        folds = walk_forward_folds(_dates(100))
        tests = [set(t) for _, t in folds]
        for i in range(len(tests)):
            for j in range(i + 1, len(tests)):
                self.assertFalse(tests[i] & tests[j])
        sizes = [len(tr) for tr, _ in folds]
        self.assertEqual(sizes, sorted(sizes))

    def test_partita_mai_spezzata(self):
        # righe con la stessa data/ora stanno tutte dallo stesso lato
        dates = _dates(60, per_day=22)
        for train, test in walk_forward_folds(dates):
            self.assertFalse(set(dates.iloc[train]) & set(dates.iloc[test]))


class RunTest(unittest.TestCase):
    def _df(self, n=4000, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(x * 1.5 - 1.5)))).astype(int)
        df = pd.DataFrame({
            "match_date": _dates(n // 5).iloc[:n].to_numpy(), "fixture_id": np.arange(n) // 11,
            "player_id": np.arange(n), "x": x, "noise": rng.normal(size=n), "y": y,
        })
        return sort_dataset(df)

    def test_il_segnale_batte_il_rumore_e_il_gate_lo_dice(self):
        df = self._df()
        base = run_walk_forward(df, ["noise"], "y", lambda: LogisticRegression())
        cand = run_walk_forward(df, ["noise", "x"], "y", lambda: LogisticRegression())
        gate = passes_gate(base["pooled"], cand["pooled"], ece_tolerance=0.05)
        self.assertTrue(gate["passed"], gate)
        self.assertEqual(base["pooled"]["n"], cand["pooled"]["n"])
        back = passes_gate(cand["pooled"], base["pooled"], ece_tolerance=0.05)
        self.assertFalse(back["passed"])

    def test_gate_rifiuta_se_ece_peggiora(self):
        base = {"log_loss": 0.30, "brier": 0.08, "ece": 0.004, "auc": 0.7}
        cand = {"log_loss": 0.29, "brier": 0.079, "ece": 0.006, "auc": 0.71}
        self.assertEqual(passes_gate(base, cand)["reasons"], ["ECE peggiora"])
        self.assertTrue(passes_gate(base, {**cand, "ece": 0.004})["passed"])

    def test_maschera_di_valutazione(self):
        df = self._df()
        mask = (df["player_id"] % 2 == 0).to_numpy()
        r = run_walk_forward(df, ["x"], "y", lambda: LogisticRegression(), eval_mask=mask)
        self.assertTrue(mask[r["index"]].all())

    def test_precision_at_n(self):
        fx = np.array([1, 1, 1, 2, 2, 2])
        y = np.array([1, 0, 0, 0, 1, 1])
        p = np.array([0.9, 0.5, 0.1, 0.2, 0.8, 0.7])
        self.assertAlmostEqual(precision_at_n(fx, y, p, n=1), 1.0)
        self.assertAlmostEqual(precision_at_n(fx, y, p, n=2), (1 + 0 + 1 + 1) / 4)

    def test_bootstrap_intervallo_attorno_alla_differenza(self):
        rng = np.random.default_rng(1)
        n = 3000
        fx = np.arange(n) // 10
        y = (rng.random(n) < 0.2).astype(int)
        good = np.where(y == 1, 0.5, 0.1)
        bad = np.full(n, 0.2)
        lo, hi = paired_bootstrap_logloss(fx, y, bad, good, n_boot=100)
        self.assertLess(hi, 0.0)  # il candidato migliore ha log loss piu' bassa in modo netto
        self.assertLess(lo, hi)


def _played():
    d = pd.Timestamp("2025-01-01", tz="UTC")
    rows = []
    for i in range(6):
        for pid, team, opp, start, minutes, goals, pos in (
            (1, 10, 20, True, 90, int(i == 2), "F"), (2, 10, 20, i % 2 == 0, 30 + 10 * i, 0, "M"),
            (3, 20, 10, True, 90, 0, "F"),
        ):
            rows.append({"fixture_id": 100 + i, "player_id": pid, "team_id": team, "opp_id": opp,
                         "is_starter": start, "minutes": minutes, "goals": goals, "yellows": int(pid == 3 and i == 4),
                         "position": pos, "match_date": d + pd.Timedelta(days=7 * i), "season": 2025,
                         "role_rate": 0.1, "shots_total": np.nan, "shots_on": np.nan, "fouls_committed": np.nan})
    return pd.DataFrame(rows)


class ExtraFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.played = _played()

    def get(self, df, fixture, player):
        return df[(df.fixture_id == fixture) & (df.player_id == player)].iloc[0]

    def test_minuti_solo_dal_passato(self):
        f = ef.minutes_features(self.played)
        first = self.get(f, 100, 2)
        self.assertTrue(np.isnan(first.starts_last10))  # prima partita: nessuna storia
        self.assertTrue(np.isnan(first.minutes_prev))
        third = self.get(f, 102, 2)
        self.assertEqual(third.minutes_prev, 40.0)       # i minuti della partita 101, non della 102
        self.assertAlmostEqual(third.starts_last10, 0.5)  # 100 titolare, 101 no

    def test_composizione_formazione_nota_prima_della_partita(self):
        f = ef.minutes_features(self.played)
        r = self.get(f, 101, 1)  # in 101 il giocatore 2 e' in panchina: titolari squadra 10 = 1 F, 0 M
        self.assertEqual(r.lineup_n_f, 1)
        self.assertEqual(r.lineup_n_m, 0)
        self.assertEqual(r.opp_lineup_n_f, 1)

    def test_forma_gol_non_vede_il_futuro(self):
        f = ef.form_features(self.played, "goals", "scorer")
        at_goal = self.get(f, 102, 1)    # la partita del gol: nessun effetto sulla propria riga
        self.assertEqual(at_goal.goals_last3, 0)
        self.assertEqual(at_goal.games_since_goal, 20)
        after = self.get(f, 103, 1)
        self.assertEqual(after.goals_last3, 1)
        self.assertEqual(after.games_since_goal, 1)
        self.assertGreater(after.goal_rate_ewm, self.get(f, 102, 1).goal_rate_ewm)
        later = self.get(f, 105, 1)
        self.assertEqual(later.games_since_goal, 3)

    def test_forma_cartellini(self):
        f = ef.form_features(self.played, "yellows", "cards")
        self.assertEqual(self.get(f, 104, 3).yellows_last3, 0)
        self.assertEqual(self.get(f, 105, 3).games_since_yellow, 1)

    def test_avversario_solo_partite_precedenti(self):
        matches = pd.DataFrame({
            "fixture_id": [100 + i for i in range(6)],
            "date_match": [(pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=7 * i)).isoformat() for i in range(6)],
            "home_id": [10] * 6, "away_id": [20] * 6,
        })
        gf = pd.concat([pd.DataFrame({"fixture_id": matches.fixture_id, "team_id": 10, "gf": [1, 0, 2, 0, 1, 1]}),
                        pd.DataFrame({"fixture_id": matches.fixture_id, "team_id": 20, "gf": [0, 0, 0, 3, 0, 0]})])
        ts = pd.DataFrame({
            "fixture_id": list(matches.fixture_id) * 2, "team_id": [10] * 6 + [20] * 6,
            "shots": [10, 12, 8, 20, 9, 11] + [5] * 6, "shots_on": [4] * 12, "fouls": [12] * 12, "yellows": [2] * 6 + [3] * 6,
        })
        o = ef.opponent_features(self.played, matches, ts, gf, "scorer")
        # giocatore 1 (squadra 10): avversario 20 -> tiri concessi da 20 = tiri di 10 nelle partite precedenti
        r = o[(o.fixture_id == 103) & (o.player_id == 1)].iloc[0]
        self.assertAlmostEqual(r.opp_shots_conc10, np.mean([10, 12, 8]))
        self.assertTrue(np.isnan(o[(o.fixture_id == 101) & (o.player_id == 1)].iloc[0].opp_shots_conc10))  # <3 partite
        c = ef.opponent_features(self.played, matches, ts, gf, "cards")
        r = c[(c.fixture_id == 104) & (c.player_id == 1)].iloc[0]
        self.assertAlmostEqual(r.opp_yc_against10, 2.0)  # gialli presi da chi incontra 20 = gialli di 10

    def test_arbitro_conta_solo_partite_precedenti(self):
        matches = pd.DataFrame({"fixture_id": [1, 2, 3], "date_match": ["2025-01-01T12:00:00+00:00", "2025-01-08T12:00:00+00:00", "2025-01-15T12:00:00+00:00"]})
        ts = pd.DataFrame({"fixture_id": [1, 1, 2, 2, 3, 3], "team_id": [1, 2] * 3, "fouls": [10, 10, 15, 15, 40, 40]})
        refs = pd.DataFrame({"fixture_id": [1, 2, 3], "referee": ["A", "A", "A"]})
        r = ef.referee_fouls_form(matches, ts, refs).set_index("fixture_id")
        self.assertEqual(r.loc[1, "ref_n_matches"], 0)
        self.assertEqual(r.loc[3, "ref_n_matches"], 2)
        self.assertLess(r.loc[3, "ref_fouls_per_match"], 40)  # la partita 3 non entra nella propria media


class DatasetV3Test(unittest.TestCase):
    """build_dataset con `team_stats`: colonne v3 presenti solo se richieste e senza leakage dal futuro."""

    def setUp(self):
        from tests.service.player_scoring_dataset_test import _events, _lineups, _matches
        self.matches, self.lineups, self.events = _matches(), _lineups(), _events()
        rows = [(f, t, 10.0 + f, 4.0, 12.0, 2.0) for f in range(1, 6) for t in (1, 2)]
        self.ts = pd.DataFrame(rows, columns=["fixture_id", "team_id", "shots", "shots_on", "fouls", "yellows"])

    def test_colonne_v3_solo_se_richieste(self):
        from src.data.player.scoring_dataset import FEATURE_COLUMNS_V2, FEATURE_COLUMNS_V3, TARGET, build_dataset
        base = build_dataset(self.matches, self.lineups, self.events)
        v3 = build_dataset(self.matches, self.lineups, self.events, team_stats=self.ts)
        self.assertEqual(list(base.columns[-len(FEATURE_COLUMNS_V2) - 1:]), FEATURE_COLUMNS_V2 + [TARGET])
        self.assertTrue(set(FEATURE_COLUMNS_V3) <= set(v3.columns))
        self.assertEqual(len(base), len(v3))

    def test_il_futuro_non_cambia_le_feature_passate(self):
        from src.data.player.scoring_dataset import build_dataset
        from tests.service.player_scoring_dataset_test import _ev, _events
        a = build_dataset(self.matches, self.lineups, self.events, team_stats=self.ts)
        future_ts = self.ts.copy()
        future_ts.loc[future_ts.fixture_id == 4, "shots"] = 99.0
        future_ev = _events(extra_f4=[_ev(4, "Goal", "Normal Goal", 5, 1, 110), _ev(4, "Goal", "Normal Goal", 50, 2, 210)])
        b = build_dataset(self.matches, self.lineups, future_ev, team_stats=future_ts)
        cols = ["fixture_id", "player_id"] + ef.SCORER_EXTRA_FEATURES
        # le righe della partita 4 stessa (le cui statistiche e i cui gol sono cambiati) vedono solo le partite 1-3
        left = a[a.fixture_id <= 4][cols].reset_index(drop=True)
        right = b[b.fixture_id <= 4][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_model_store_v3(self):
        import os
        from unittest import mock

        from src.data.player.market_features import MARKET_FEATURES
        from src.data.player.scoring_dataset import FEATURE_COLUMNS_V3
        from src.service_ia.scorer import model_store
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3", "SCORER_MARKET_FEATURES": "0"}):
            self.assertEqual(model_store.active_columns(), list(FEATURE_COLUMNS_V3))
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3"}):
            os.environ.pop("SCORER_MARKET_FEATURES", None)
            self.assertEqual(model_store.active_columns(), list(FEATURE_COLUMNS_V3) + MARKET_FEATURES)
            self.assertEqual(model_store.feature_set_name(), "v3")
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v1"}):
            self.assertEqual(model_store.feature_set_name(), "v1")
        self.assertTrue(model_store.bundle_uses_extra({"feature_columns": ["starts_last10"]}))
        self.assertFalse(model_store.bundle_uses_extra({"feature_columns": ["pos_F"]}))


class CardsV3Test(unittest.TestCase):
    def setUp(self):
        from tests.service.player_cards_dataset_test import REFS, _events
        from tests.service.player_scoring_dataset_test import _lineups, _matches
        self.args = (_matches(), _lineups(), _events(), REFS)
        rows = [(f, t, 10.0, 4.0, 10.0 + f, 2.0) for f in range(1, 6) for t in (1, 2)]
        self.ts = pd.DataFrame(rows, columns=["fixture_id", "team_id", "shots", "shots_on", "fouls", "yellows"])

    def test_colonne_v3_solo_se_richieste_e_senza_futuro(self):
        from src.data.player.cards_dataset import FEATURE_COLUMNS_V2, FEATURE_COLUMNS_V3, TARGET, build_dataset
        base = build_dataset(*self.args)
        v3 = build_dataset(*self.args, with_extra=True)
        self.assertEqual(list(base.columns[-len(FEATURE_COLUMNS_V2) - 1:]), FEATURE_COLUMNS_V2 + [TARGET])
        self.assertTrue(set(FEATURE_COLUMNS_V3) <= set(v3.columns))
        self.assertEqual(len(base), len(v3))
        from tests.service.player_cards_dataset_test import REFS, _events
        from tests.service.player_scoring_dataset_test import _ev
        matches, lineups, events, _ = self.args
        extra = pd.concat([events, pd.DataFrame([_ev(5, "Card", "Yellow Card", 10, 1, 110)], columns=events.columns)])
        again = build_dataset(matches, lineups, extra, REFS, with_extra=True)
        cols = ["fixture_id", "player_id"] + ef.CARDS_EXTRA_FEATURES
        # un giallo nuovo nella partita 5 non cambia le feature delle partite fino alla 5 (solo la 5 stessa e' la sua)
        pd.testing.assert_frame_equal(v3[v3.fixture_id <= 5][cols].reset_index(drop=True),
                                      again[again.fixture_id <= 5][cols].reset_index(drop=True))

    def test_model_store_v3(self):
        import os
        from unittest import mock

        from src.data.player.cards_dataset import FEATURE_COLUMNS_V3
        from src.service_ia.player_cards import model_store
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3"}):
            self.assertEqual(model_store.active_columns(), list(FEATURE_COLUMNS_V3))
            self.assertEqual(model_store.feature_set_name(), "v3")
        self.assertTrue(model_store.bundle_uses_extra({"feature_columns": ["yellow_rate_ewm"]}))
        self.assertFalse(model_store.bundle_uses_extra({"feature_columns": ["pos_F"]}))


if __name__ == "__main__":
    unittest.main()
