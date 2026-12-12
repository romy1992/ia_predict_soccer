import numpy as np

from src.ml.evaluation.metrics_card import card_line, market_odds_columns, metrics_card


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, n)
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p


def test_card_has_every_section_and_flat_line():
    y, p = _data()
    market = np.clip(p + 0.02, 0.01, 0.99)
    card = metrics_card(y, p, p_market=market, odds_yes=1 / market * 0.95, odds_no=1 / (1 - market) * 0.95)
    assert card["status"] == "ok" and card["version"] == "metrics_card_v1"
    assert {"log_loss", "brier", "ece", "auc"} <= set(card["probability"])
    std = card["classification"]["thresholds"]["standard"]
    assert {"accuracy", "confusion_matrix", "class0", "class1"} <= set(std)
    assert card["vs_base_rate"]["log_loss"] < 0  # il modello vero batte la frequenza
    assert card["market"]["rows"] == len(y)
    assert card["bets"]["value_edge_0pct"]["bets"] > 0
    line = card_line(card)
    assert line["acc_maggioranza"] >= 0.5 and line["LL_book"] is not None


def test_signal_bets_and_threshold_row():
    y, p = _data()
    odds_no = np.full(len(y), 2.0)
    signal = p <= 0.3
    card = metrics_card(y, p, odds_no=odds_no, signal=signal, signal_side="no", signal_threshold=0.3)
    bets = card["bets"]["app_signal"]
    assert bets["bets"] == int(signal.sum()) and bets["side"] == "no"
    assert abs(bets["hit_rate"] - float((y[signal] == 0).mean())) < 1e-12
    assert card["classification"]["thresholds"]["signal"]["threshold"] == 0.3


def test_single_class_is_reported_not_invented():
    assert metrics_card([1, 1, 1], [0.5, 0.6, 0.7])["status"] == "single_class_or_empty"


def test_market_columns():
    assert market_odds_columns("cards_line_4_5") == ("odds_mean_over_4_5_line_4_5", "odds_mean_under_4_5_line_4_5",
                                                    "prob_norm_over_4_5_line_4_5")
    assert market_odds_columns("under_over_2_5")[0] == "odds_mean_over_2_5"
    assert market_odds_columns("multigol") == (None, None, None)
