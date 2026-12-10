import unittest
from unittest import mock

from src.oracle.decision_engine.line_market_signal_policy import (
    LINE_MARKET_SIGNAL_POLICY_VERSION,
    LINE_MARKET_SIGNAL_THRESHOLDS,
    SIGNAL_DISABLED_MARKETS,
    LineMarketSignalThreshold,
    evaluate_line_market_signal,
)


class TestLineMarketSignalThresholds(unittest.TestCase):
    def test_covers_all_eight_lines(self):
        self.assertEqual(
            set(LINE_MARKET_SIGNAL_THRESHOLDS.keys()),
            {
                "corners_line_8_5",
                "corners_line_9_5",
                "corners_line_10_5",
                "corners_line_11_5",
                "cards_line_3_5",
                "cards_line_4_5",
                "cards_line_5_5",
                "cards_line_6_5",
            },
        )

    def test_corners_thresholds_decrease_as_line_rises(self):
        # Linee piu' alte -> "Over" sempre piu' raro -> soglia ottimale di
        # Youden sempre piu' bassa (verificato sul training reale, non un
        # valore arbitrario). Vale SOLO per corners: quelle soglie sono
        # ancora quelle Youden/direzione "over" del 2026-09-12 (mai un
        # modello corners promosso, restano di riferimento).
        corners_thresholds = [
            LINE_MARKET_SIGNAL_THRESHOLDS[f"corners_line_{label}"].probability_threshold
            for label in ["8_5", "9_5", "10_5", "11_5"]
        ]
        self.assertEqual(corners_thresholds, sorted(corners_thresholds, reverse=True))

    def test_cards_thresholds_are_under_direction_with_positive_bootstrap_roi(self):
        # Cards (riscritte 2026-09-19, vedi report_cards_champion_verifica.md):
        # niente invariante di monotonia per linea - la soglia scelta e' quella
        # col volume maggiore tra le soglie robuste (IC95% ROI bootstrap che
        # non include zero), non una funzione regolare della linea.
        for label in ["3_5", "4_5", "5_5", "6_5"]:
            spec = LINE_MARKET_SIGNAL_THRESHOLDS[f"cards_line_{label}"]
            self.assertEqual(spec.direction, "under")


class TestEvaluateLineMarketSignal(unittest.TestCase):
    def test_none_for_unsupported_market(self):
        self.assertIsNone(evaluate_line_market_signal(market="under_over_2_5", p_over=0.9))
        self.assertIsNone(evaluate_line_market_signal(market="corners", p_over=0.9))

    def test_none_when_probability_missing(self):
        self.assertIsNone(evaluate_line_market_signal(market="corners_line_8_5", p_over=None))

    def test_corners_signal_is_off(self):
        # 2026-12-10: corner senza segnale di scommessa (solo il lato piu' probabile nell'app).
        for label in ["8_5", "9_5", "10_5", "11_5"]:
            self.assertIn(f"corners_line_{label}", SIGNAL_DISABLED_MARKETS)
            self.assertIsNone(evaluate_line_market_signal(market=f"corners_line_{label}", p_over=0.70))

    def test_over_direction_still_works_for_an_enabled_market(self):
        spec = LineMarketSignalThreshold("x_line_1_5", 0.30, "over", 0.5, 0.5, 0.5, n_oof=10)
        with mock.patch.dict(LINE_MARKET_SIGNAL_THRESHOLDS, {"x_line_1_5": spec}):
            above = evaluate_line_market_signal(market="x_line_1_5", p_over=0.35)
            below = evaluate_line_market_signal(market="x_line_1_5", p_over=0.25)
        self.assertTrue(above["signal"])
        self.assertFalse(below["signal"])
        self.assertEqual(above["policy_version"], LINE_MARKET_SIGNAL_POLICY_VERSION)

    def test_cards_signal_fires_on_under_direction_not_over(self):
        # cards_line_6_5: soglia 0.25, direzione "under" - il segnale si
        # attiva quando il modello e' CONFIDENTE (p_over basso), non quando
        # prevede Over (l'edge verificato e' solo lato Under, vedi
        # report_cards_champion_verifica.md).
        fires = evaluate_line_market_signal(market="cards_line_6_5", p_over=0.20)
        self.assertIsNotNone(fires)
        self.assertTrue(fires["signal"])
        self.assertEqual(fires["direction"], "under")

        no_fire = evaluate_line_market_signal(market="cards_line_6_5", p_over=0.90)
        self.assertFalse(no_fire["signal"])


if __name__ == "__main__":
    unittest.main()
