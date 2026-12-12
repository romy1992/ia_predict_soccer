"""Scheda metriche completa di un modello binario, uguale per ogni mercato: si salva accanto al run e si usa
per giudicarlo. Ogni metrica e' affiancata al suo riferimento, perche' da sola inganna (es. accuracy 87% su
Over 6,5 cartellini = dire sempre "Under").

- probabilita': log loss, Brier, ECE, AUC, tabella di affidabilita';
- classificazione: accuracy, matrice di confusione, precision/recall/F1 per classe a piu' soglie, lift;
- riferimenti: frequenza storica e bookmaker senza margine (stesse righe);
- giocate: value bet (probabilita' x quota > 1 + margine) e segnale dell'app, con ROI e intervallo bootstrap."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.ml.evaluation.classification_report import (
    _threshold_metrics,
    compute_compact_classification_summary,
)
from src.ml.evaluation.probability_metrics import compute_probability_metrics

VALUE_EDGES = (0.0, 0.05)
BOOTSTRAP = 2000


def market_odds_columns(market: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """(quota media "si'", quota media "no", probabilita' senza margine) del dataset per il mercato, se esistono."""
    for prefix in ("cards_line_", "corners_line_"):
        if market.startswith(prefix):
            k = market.removeprefix(prefix)
            return f"odds_mean_over_{k}_line_{k}", f"odds_mean_under_{k}_line_{k}", f"prob_norm_over_{k}_line_{k}"
    if market.startswith("under_over_"):
        k = market.removeprefix("under_over_")
        return f"odds_mean_over_{k}", f"odds_mean_under_{k}", f"prob_norm_over_{k}"
    return {
        "goal_no_goal": ("odds_mean_goal", "odds_mean_no_goal", "prob_norm_goal"),
        "h2h": ("odds_mean_home", None, "prob_norm_home"),
    }.get(market, (None, None, None))


def _clip(p: Any) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float).reshape(-1), 1e-6, 1 - 1e-6)


def _short(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m.get(k) for k in ("log_loss", "brier", "ece", "auc", "sample_size")}


def bet_summary(won: np.ndarray, odds: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Giocate da 1: profitto quota-1 se vinta, -1 se persa. ROI medio con intervallo bootstrap al 95%."""
    n = len(won)
    if n == 0:
        return {"bets": 0}
    profit = np.where(won, odds - 1.0, -1.0)
    rng = np.random.default_rng(seed)
    boots = profit[rng.integers(0, n, size=(BOOTSTRAP, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "bets": n,
        "hit_rate": float(won.mean()),
        "avg_odds": float(odds.mean()),
        "roi": float(profit.mean()),
        "roi_ci95": [float(lo), float(hi)],
        "positive_for_sure": bool(lo > 0),
    }


def metrics_card(
    y_true: Any,
    p: Any,
    *,
    p_base: Any = None,
    p_market: Any = None,
    odds_yes: Any = None,
    odds_no: Any = None,
    signal: Any = None,
    signal_side: Optional[str] = None,
    signal_threshold: Optional[float] = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """`p`: probabilita' dell'esito "si'" (classe 1). Facoltativi, stesse righe: `p_base` frequenza storica
    (default: frequenza delle righe stesse), `p_market` bookmaker senza margine, `odds_yes/odds_no` quote
    (<=1 o NaN = assente), `signal` maschera del segnale mostrato nell'app sul lato `signal_side` ("yes"/"no")."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    pp = _clip(p)
    card: dict[str, Any] = {"version": "metrics_card_v1", "sample_size": len(y)}
    if len(y) == 0 or np.unique(y).size < 2:
        card["status"] = "single_class_or_empty"
        return card
    card["status"] = "ok"
    card["probability"] = compute_probability_metrics(y, pp, n_bins=n_bins)
    card["classification"] = compute_compact_classification_summary(y, pp)
    if signal_threshold is not None and card["classification"].get("status") == "ok":
        card["classification"]["thresholds"]["signal"] = {
            "threshold": float(signal_threshold), **_threshold_metrics(y, (pp > signal_threshold).astype(int))}

    base = _clip(np.full(len(y), y.mean()) if p_base is None else p_base)
    card["base_rate"] = _short(compute_probability_metrics(y, base, n_bins=n_bins))
    card["base_rate"]["source"] = "frequenza delle stesse righe" if p_base is None else "frequenza storica precedente"
    card["vs_base_rate"] = {
        k: card["probability"][k] - card["base_rate"][k] for k in ("log_loss", "brier")
    }

    if p_market is not None:
        pm = np.asarray(p_market, dtype=float).reshape(-1)
        ok = np.isfinite(pm) & (pm > 0) & (pm < 1)
        if ok.sum() >= 30 and np.unique(y[ok]).size == 2:
            model_rows = _short(compute_probability_metrics(y[ok], pp[ok], n_bins=n_bins))
            market_rows = _short(compute_probability_metrics(y[ok], _clip(pm[ok]), n_bins=n_bins))
            card["market"] = {
                "rows": int(ok.sum()),
                "coverage": float(ok.mean()),
                "model": model_rows,
                "bookmaker_no_vig": market_rows,
                "model_minus_market": {k: model_rows[k] - market_rows[k] for k in ("log_loss", "brier")},
                "model_beats_market_log_loss": bool(model_rows["log_loss"] < market_rows["log_loss"]),
            }

    if odds_yes is not None or odds_no is not None:
        oy = np.asarray(odds_yes if odds_yes is not None else np.full(len(y), np.nan), dtype=float).reshape(-1)
        on = np.asarray(odds_no if odds_no is not None else np.full(len(y), np.nan), dtype=float).reshape(-1)
        oy = np.where(np.isfinite(oy) & (oy > 1), oy, np.nan)
        on = np.where(np.isfinite(on) & (on > 1), on, np.nan)
        bets: dict[str, Any] = {"odds_rows": int((np.isfinite(oy) | np.isfinite(on)).sum())}
        for edge in VALUE_EDGES:
            ev_yes = pp * oy - 1.0
            ev_no = (1.0 - pp) * on - 1.0
            take_yes = np.nan_to_num(ev_yes, nan=-1) > edge
            take_no = (np.nan_to_num(ev_no, nan=-1) > edge) & ~(take_yes & (np.nan_to_num(ev_yes, nan=-1) >= np.nan_to_num(ev_no, nan=-1)))
            take_yes &= ~take_no
            won = np.concatenate([y[take_yes] == 1, y[take_no] == 0])
            odds = np.concatenate([oy[take_yes], on[take_no]])
            bets[f"value_edge_{int(edge * 100)}pct"] = {
                **bet_summary(won, odds),
                "yes_bets": int(take_yes.sum()),
                "no_bets": int(take_no.sum()),
            }
        if signal is not None and signal_side in {"yes", "no"}:
            mask = np.asarray(signal, dtype=bool).reshape(-1)
            odds = oy if signal_side == "yes" else on
            mask &= np.isfinite(odds)
            won = (y[mask] == 1) if signal_side == "yes" else (y[mask] == 0)
            bets["app_signal"] = {**bet_summary(won, odds[mask]), "side": signal_side,
                                  "threshold": signal_threshold}
        card["bets"] = bets
    return card


def card_line(card: dict[str, Any]) -> dict[str, Any]:
    """Riga piatta per tabelle e log: le metriche principali di ogni sezione."""
    if card.get("status") != "ok":
        return {"status": card.get("status"), "n": card.get("sample_size")}
    pr, cl = card["probability"], card["classification"]
    std = (cl.get("thresholds") or {}).get("standard") or {}
    row = {
        "n": card["sample_size"], "LL": pr["log_loss"], "Brier": pr["brier"], "ECE": pr["ece"], "AUC": pr["auc"],
        "LL_freq": card["base_rate"]["log_loss"], "acc": std.get("accuracy"),
        # riferimento: dire sempre la classe piu' frequente
        "acc_maggioranza": max(cl.get("positive_rate") or 0.0, 1.0 - (cl.get("positive_rate") or 0.0)),
        "prec_si": (std.get("class1") or {}).get("precision"), "rec_si": (std.get("class1") or {}).get("recall"),
        "prec_no": (std.get("class0") or {}).get("precision"), "rec_no": (std.get("class0") or {}).get("recall"),
    }
    mk = card.get("market")
    if mk:
        row["LL_book"] = mk["bookmaker_no_vig"]["log_loss"]
        row["LL_model_su_righe_book"] = mk["model"]["log_loss"]
    for key in ("value_edge_0pct", "value_edge_5pct", "app_signal"):
        b = (card.get("bets") or {}).get(key)
        if b and b.get("bets"):
            row[f"{key}_n"], row[f"{key}_roi"], row[f"{key}_ci"] = b["bets"], b["roi"], b["roi_ci95"]
    return row
