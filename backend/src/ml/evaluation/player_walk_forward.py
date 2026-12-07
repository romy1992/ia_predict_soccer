"""Banco di prova walk-forward per i modelli sui giocatori (marcatori, cartellini).

Fold espansivi ordinati per DATA della partita: ogni fold addestra su tutte le righe con data strettamente
precedente all'inizio del blocco di test (una partita non finisce mai a cavallo tra train e test, e nessuna
riga di training e' successiva al test). Impostazione attuale e candidata vengono riaddestrate sugli STESSI
fold e confrontate sulle STESSE righe; un candidato passa solo se log loss e Brier migliorano e l'ECE non
peggiora (vedi `passes_gate`).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.ml.evaluation.probability_metrics import compute_probability_metrics

DATE_COL = "match_date"
GROUP_COL = "fixture_id"
SORT_COLS = [DATE_COL, GROUP_COL, "player_id"]


def walk_forward_folds(dates: pd.Series, n_folds: int = 4, start_fraction: float = 0.4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold espansivi per data. Il primo `start_fraction` delle righe e' solo training; il resto e' diviso in
    `n_folds` blocchi di test consecutivi. Ritorna coppie di posizioni (train, test)."""
    d = pd.Series(dates).reset_index(drop=True)
    edges = d.quantile(np.linspace(start_fraction, 1.0, n_folds + 1)).tolist()
    folds = []
    for k in range(n_folds):
        lo, hi = edges[k], edges[k + 1]
        last = k == n_folds - 1
        test = np.flatnonzero((d >= lo) & ((d <= hi) if last else (d < hi)))
        train = np.flatnonzero(d < lo)
        if len(train) and len(test):
            folds.append((train, test))
    return folds


def _matrix(df: pd.DataFrame, columns: Sequence[str], medians: pd.Series) -> np.ndarray:
    cols = list(columns)
    return df[cols].replace([np.inf, -np.inf], np.nan).fillna(medians[cols]).to_numpy(dtype=float)


def precision_at_n(fixture_ids: np.ndarray, y: np.ndarray, p: np.ndarray, n: int = 3) -> float:
    """Tra i primi `n` giocatori per probabilita' di ogni partita, quota di quelli che hanno davvero l'evento."""
    t = pd.DataFrame({"f": fixture_ids, "p": p, "y": y})
    top = t.sort_values(["f", "p"], ascending=[True, False]).groupby("f").head(n)
    return float(top["y"].mean())


def run_walk_forward(
    df: pd.DataFrame,
    columns: Sequence[str],
    target: str,
    estimator_factory: Callable[[], Any],
    *,
    n_folds: int = 4,
    start_fraction: float = 0.4,
    eval_mask: Optional[np.ndarray] = None,
    top_n: int = 3,
) -> dict[str, Any]:
    """Addestra e valuta sui fold temporali. `df` deve essere GIA' ordinato per data e con indice 0..n-1
    (`sort_dataset`). `eval_mask`: booleani per riga (es. solo titolari) su cui misurare; il training usa
    sempre tutte le righe. Ritorna le predizioni fuori-campione (`oof`) e le metriche aggregate e per fold."""
    mask = np.ones(len(df), bool) if eval_mask is None else np.asarray(eval_mask, bool)
    y_all = df[target].to_numpy()
    fx = df[GROUP_COL].to_numpy()
    oof = np.full(len(df), np.nan)
    per_fold = []
    for k, (tr, te) in enumerate(walk_forward_folds(df[DATE_COL], n_folds, start_fraction)):
        if df[DATE_COL].iloc[tr].max() >= df[DATE_COL].iloc[te].min():
            raise ValueError("fold non temporale: training successivo al test")
        medians = df.iloc[tr][list(columns)].replace([np.inf, -np.inf], np.nan).median()
        model = estimator_factory().fit(_matrix(df.iloc[tr], columns, medians), y_all[tr])
        oof[te] = model.predict_proba(_matrix(df.iloc[te], columns, medians))[:, 1]
        sel = te[mask[te]]
        m = compute_probability_metrics(y_all[sel], oof[sel])
        per_fold.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(sel)),
                         **{key: float(m[key]) for key in ("log_loss", "brier", "ece", "auc")}})
    sel = np.flatnonzero(~np.isnan(oof) & mask)
    m = compute_probability_metrics(y_all[sel], oof[sel])
    pooled = {key: float(m[key]) for key in ("log_loss", "brier", "ece", "auc")}
    pooled["n"] = int(len(sel))
    pooled[f"precision_at_{top_n}"] = precision_at_n(fx[sel], y_all[sel], oof[sel], top_n)
    return {"oof": oof, "index": sel, "pooled": pooled, "per_fold": per_fold}


def sort_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(SORT_COLS).reset_index(drop=True)


def paired_bootstrap_logloss(fixture_ids: np.ndarray, y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray,
                             n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    """Intervallo al 95% della differenza di log loss (candidato - base) con ricampionamento per PARTITA."""
    eps = 1e-12

    def ll(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    g = pd.Series(ll(p_cand) - ll(p_base)).groupby(fixture_ids).agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(s)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        out.append(s[idx].sum() / c[idx].sum())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def passes_gate(base: dict[str, float], cand: dict[str, float], ece_tolerance: float = 0.0) -> dict[str, Any]:
    """Regola di accettazione: log loss e Brier devono scendere, l'ECE non deve salire (oltre `ece_tolerance`)."""
    d = {k: cand[k] - base[k] for k in ("log_loss", "brier", "ece", "auc")}
    reasons = []
    if d["log_loss"] >= 0:
        reasons.append("log loss non migliora")
    if d["brier"] >= 0:
        reasons.append("Brier non migliora")
    if d["ece"] > ece_tolerance:
        reasons.append("ECE peggiora")
    return {"passed": not reasons, "delta": d, "reasons": reasons}
