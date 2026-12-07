import unittest
from unittest import mock

import pandas as pd

from src.ml.markets.goal_no_goal_wide import WIDE_MARKET_NAME, build_wide_dataset, build_wide_rows


def _match(fixture_id, gol_casa, gol_trasf, con_quote=True, con_stat=True):
    m = {
        "id_fixture": fixture_id,
        "season": 2026,
        "current_league": 135,
        "date_match": f"2026-10-{fixture_id:02d}T18:00:00+00:00",
        "id_team_home": 10,
        "id_team_away": 20,
        "odds": [{"under_over_2_5": {"Over 2.5_bookA": "1.90", "Under 2.5_bookA": "1.90",
                                     "Over 2.5_bookB": "1.95", "Under 2.5_bookB": "1.85"}}] if con_quote else [],
        "mean_statistics": [
            {"id_team": 10, "mean_Total Shots": 13.0, "mean_expected_goals": 1.4},
            {"id_team": 20, "mean_Total Shots": 11.0, "mean_expected_goals": 1.1},
        ],
        "statistics": [
            {"statistics_team_id": 10, "score_ft": gol_casa},
            {"statistics_team_id": 20, "score_ft": gol_trasf},
        ] if con_stat else [],
    }
    return m


class TestGoalNoGoalWide(unittest.TestCase):
    def test_target_goal_dai_gol_veri(self):
        df = build_wide_rows([_match(1, 2, 1), _match(2, 3, 0), _match(3, 0, 0), _match(4, 0, 2)])
        self.assertEqual(df["y"].tolist(), [1, 0, 0, 0])
        self.assertTrue((df["market"] == WIDE_MARKET_NAME).all())

    def test_feature_quote_ou_25_e_statistiche(self):
        df = build_wide_rows([_match(1, 1, 1)])
        for col in ("prob_norm_over_2_5", "odds_mean_over_2_5", "overround", "mean_total_shots_home_stat"):
            self.assertIn(col, df.columns)
        self.assertAlmostEqual(df["prob_norm_over_2_5"].iloc[0] + df["prob_norm_under_2_5"].iloc[0], 1.0)

    def test_scarta_senza_quote_o_senza_gol(self):
        df = build_wide_rows([_match(1, 1, 1), _match(2, 1, 1, con_quote=False), _match(3, 1, 1, con_stat=False)])
        self.assertEqual(df["id_fixture"].tolist(), [1])

    def test_il_target_non_entra_tra_le_feature(self):
        df = build_wide_rows([_match(1, 4, 0), _match(2, 0, 0)])
        # nessuna colonna di feature codifica i gol della partita stessa
        self.assertFalse([c for c in df.columns if "score" in c or c.startswith("goals")])

    def test_nessuna_partita_frame_vuoto(self):
        self.assertTrue(build_wide_rows([]).empty)

    def test_build_wide_dataset_usa_le_partite_finite_del_servizio(self):
        service = mock.Mock()
        real = __import__(
            "src.service_ia.training.market_service.filter_market_service", fromlist=["FilterMarketService"]
        ).FilterMarketService
        service._search_matches.return_value = [_match(1, 1, 2)]
        service._build_row.side_effect = lambda **kw: real._build_row(real.__new__(real), **kw)
        service._resolve_team_stats.side_effect = lambda **kw: real._resolve_team_stats(**kw)
        service._label_by_market.side_effect = lambda *a, **kw: real._label_by_market(*a, **kw)
        df = build_wide_dataset(seasons=[2026], service=service)
        service._search_matches.assert_called_once_with(seasons=[2026], status="FT")
        self.assertEqual(df["y"].tolist(), [1])
        self.assertIsInstance(df, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()
