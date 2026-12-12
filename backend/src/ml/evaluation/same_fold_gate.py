"""Gate di promozione sugli STESSI fold temporali.

Il confronto storico candidato/produzione leggeva due `selection_score`
salvati da run diversi (dati, finestre e fold diversi): non e' un confronto.
Qui candidato e modello in uso vengono RIADDESTRATI (ricetta clonata, non
l'artefatto gia' addestrato su tutta la storia, che sarebbe in vantaggio
sui fold passati) sullo stesso training di ogni fold e valutati sullo stesso
test: log loss, Brier, ECE. Dove le quote ci sono si aggiunge la
probabilita' del mercato senza margine (`prob_norm_*` di FilterMarketService).

Modulo senza accesso a DB/bucket: riceve gli stimatori e i dati.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import clone

from src.ml.evaluation.classification_report import (
    compute_compact_classification_summary,
)
from src.ml.evaluation.metrics_card import market_odds_columns, metrics_card
from src.ml.evaluation.probability_metrics import compute_probability_metrics

# Colonna (di X, prodotta da FilterMarketService._extract_per_outcome_odds_features)
# con la probabilita' del mercato senza margine dell'esito POSITIVO del target.
MARKET_FAIR_PROB_COLUMN: dict[str, str] = {
    "h2h": "prob_norm_home",
    "goal_no_goal": "prob_norm_goal",
    "under_over_1_5": "prob_norm_over_1_5",
    "under_over_2_5": "prob_norm_over_2_5",
    "under_over_3_5": "prob_norm_over_3_5",
    "under_over_4_5": "prob_norm_over_4_5",
    # profilo corners_dist_v1: media fra bookmaker sports-api puliti, margine proporzionale tolto
    "corners_line_8_5": "prob_norm_corners_over_8_5",
    "corners_line_9_5": "prob_norm_corners_over_9_5",
    "corners_line_10_5": "prob_norm_corners_over_10_5",
    "corners_line_11_5": "prob_norm_corners_over_11_5",
}

# Mercati derivati dalla 1X2 del mercato (stesse colonne `prob_norm_*` della h2h):
# (prob_norm_home, prob_norm_draw, prob_norm_away) -> probabilita' dell'esito positivo.
MARKET_FAIR_PROB_DERIVED: dict[str, Any] = {
    "dc_from_1x2": lambda ph, pd_, pa: ph + pd_,  # 1X
    "dnb": lambda ph, pd_, pa: ph / (ph + pa),    # casa, pareggio rimborsato
}
# Esiti derivati dalla 1X2 aggiunti il 2026-12-08 (doppia chance X2 e 12, DNB trasferta).
MARKET_FAIR_PROB_DERIVED.update(
    {
        "dc_x2": lambda ph, pd_, pa: pd_ + pa,
        "dc_12": lambda ph, pd_, pa: ph + pa,
        "dnb_away": lambda ph, pd_, pa: pa / (ph + pa),
    }
)

# Mercati dove il confronto NON e' possibile, col motivo (scritto nel rapporto).
MARKET_NOT_COMPARABLE_REASON: dict[str, str] = {
    "dc": "1X e' uno dei tre esiti sovrapposti (1X/12/X2): dalle sole quote DC non si ricava una probabilita' senza margine dell'evento",
    "corners": "il target e' una soglia fissa (>=10 corner) che non coincide con una linea quotata garantita",
    "cards": "il target e' una soglia fissa (>=5 cartellini) che non coincide con una linea quotata garantita",
}

MIN_MARKET_COVERAGE = 0.5  # quota minima di righe di test con probabilita' di mercato valida

# Rinnovo con dati piu' freschi: un candidato con la stessa ricetta del modello in uso differisce di pochi
# decimillesimi per puro rumore (h2h: log loss +0,000013, Brier +0,0000003). Con tolleranza 0 un modello
# equivalente non sostituirebbe mai quello in uso, che invecchierebbe. Si tollera un peggioramento trascurabile
# (come REFRESH_TOLERANCE di marcatori e gialli); un peggioramento vero resta bloccato.
REFRESH_LOG_LOSS_TOLERANCE = 0.0005
REFRESH_BRIER_TOLERANCE = 0.0002


@dataclass(frozen=True)
class SameFoldGatePolicy:
    """Il candidato passa contro il modello in uso se, sulle stesse righe di
    test: log loss non peggiore (di piu' di `max_log_loss_worsening`), Brier
    non peggiore (di piu' di `max_brier_worsening`), ECE non peggiore di piu'
    di `max_ece_worsening` (l'ECE e' rumoroso: tolleranza assoluta; non blocca
    se il log loss migliora di almeno `ece_waived_if_log_loss_gain`).
    `require_beat_market=True` aggiunge: log loss migliore del mercato senza
    margine, quando il mercato e' confrontabile (default False: oggi nessun
    modello batte il mercato su 1X2, il blocco fermerebbe ogni promozione)."""

    max_log_loss_worsening: float = REFRESH_LOG_LOSS_TOLERANCE
    max_brier_worsening: float = REFRESH_BRIER_TOLERANCE
    max_ece_worsening: float = 0.01
    # L'ECE di un predittore quasi costante e' bassa per costruzione e rumorosa
    # su fold piccoli: un peggioramento di ECE non blocca se il log loss
    # migliora almeno di tanto.
    ece_waived_if_log_loss_gain: float = 0.01
    require_beat_market: bool = False
    n_bins: int = 10


def _class1(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr[:, 0]
    return arr[:, -1]


def fold_probabilities(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    columns: Optional[Sequence[str]] = None,
    require_complete: bool = False,
    min_train_rows: int = 0,
    min_test_rows: int = 0,
) -> pd.DataFrame:
    """Riaddestra un clone su ogni training e predice il test: colonne
    fold, index (posizione in X), probability, y_true.

    `require_complete=True` (profili di feature diversi, es. Goal/No Goal
    sul dataset largo contro il modello a sole quote Goal/No Goal): il
    modello e' addestrato e valutato SOLO sulle righe di X senza vuoti, cioe'
    sulle partite per cui il suo dataset esiste; i fold con meno di
    `min_train_rows` righe di training o `min_test_rows` di test saltano."""
    Xc = X[list(columns)] if columns else X
    complete = Xc.notna().all(axis=1).to_numpy() if require_complete else None
    frames = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_idx = list(train_idx)
        test_idx = list(test_idx)
        if complete is not None:
            train_idx = [i for i in train_idx if complete[i]]
            test_idx = [i for i in test_idx if complete[i]]
            if len(train_idx) < min_train_rows or len(test_idx) < min_test_rows:
                continue
        if not train_idx or not test_idx or y.iloc[train_idx].nunique() < 2:
            continue
        model = clone(estimator)
        with parallel_backend("threading", n_jobs=-1):
            model.fit(Xc.iloc[train_idx], y.iloc[train_idx])
        p1 = _class1(model.predict_proba(Xc.iloc[test_idx]))
        frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "index": test_idx,
                    "probability": p1,
                    "y_true": y.iloc[test_idx].astype(int).to_numpy(),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["fold", "index", "probability", "y_true"])
    return pd.concat(frames, ignore_index=True)


def market_fair_probability(X: pd.DataFrame, market: str) -> tuple[Optional[pd.Series], Optional[str]]:
    """(serie di probabilita' senza margine per riga di X, None) oppure
    (None, motivo per cui il confronto non e' possibile)."""
    if market in MARKET_NOT_COMPARABLE_REASON:
        return None, MARKET_NOT_COMPARABLE_REASON[market]
    if market in MARKET_FAIR_PROB_DERIVED:
        needed = ["prob_norm_home", "prob_norm_draw", "prob_norm_away"]
        if any(c not in X.columns for c in needed):
            return None, "colonne prob_norm_home/draw/away assenti dal dataset"
        parts = [pd.to_numeric(X[c], errors="coerce").where(lambda s: s > 0.0) for c in needed]
        total = parts[0] + parts[1] + parts[2]
        p = MARKET_FAIR_PROB_DERIVED[market](parts[0] / total, parts[1] / total, parts[2] / total)
        p = p.where((p > 0.0) & (p < 1.0))
        if p.notna().sum() == 0:
            return None, "nessuna riga con quote 1X2 valide"
        return p, None
    column = MARKET_FAIR_PROB_COLUMN.get(market)
    if column is None:
        return None, f"nessuna mappatura quote->probabilita' per il mercato {market}"
    if column not in X.columns:
        return None, f"colonna {column} assente dal dataset (quote per esito non disponibili)"
    p = pd.to_numeric(X[column], errors="coerce")
    p = p.where((p > 0.0) & (p < 1.0))  # 0 = quota assente (fillna(0) del training)
    if p.notna().sum() == 0:
        return None, f"nessuna riga con {column} valida"
    return p, None


def _pooled(frame: pd.DataFrame, prob_col: str, n_bins: int) -> dict[str, Any]:
    m = compute_probability_metrics(frame["y_true"].to_numpy(), frame[prob_col].to_numpy(), n_bins=n_bins)
    return {k: m[k] for k in ("log_loss", "brier", "ece", "auc", "sample_size")}


def _classification(frame: pd.DataFrame, prob_col: str = "p_candidate") -> dict[str, Any]:
    try:
        return compute_compact_classification_summary(frame["y_true"], frame[prob_col])
    except Exception as exc:  # noqa: BLE001 - un report mancante non deve fermare il confronto
        return {"status": "error", "message": type(exc).__name__}


def _per_fold(frame: pd.DataFrame, prob_col: str, n_bins: int) -> list[dict[str, Any]]:
    rows = []
    for fold, chunk in frame.groupby("fold"):
        m = _pooled(chunk, prob_col, n_bins)
        m["fold"] = int(fold)
        rows.append(m)
    return rows


def compare_on_same_folds(
    *,
    market: str,
    X: pd.DataFrame,
    y: pd.Series,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    candidate_estimator: Any,
    candidate_columns: Optional[Sequence[str]] = None,
    production_estimator: Any = None,
    production_columns: Optional[Sequence[str]] = None,
    production_run_id: Optional[str] = None,
    production_unavailable_reason: Optional[str] = None,
    cv_mode: str = "temporal",
    policy: SameFoldGatePolicy = SameFoldGatePolicy(),
    production_X: Optional[pd.DataFrame] = None,
    production_min_train_rows: int = 200,
    production_min_test_rows: int = 30,
    market_X: Optional[pd.DataFrame] = None,
    min_market_coverage: float = MIN_MARKET_COVERAGE,
) -> dict[str, Any]:
    """`production_X` (stesse righe e stesso ordine di X, vuoti dove la
    produzione non ha il dato): il modello in uso ha un profilo di feature
    diverso dal candidato (es. 6 quote Goal/No Goal contro dataset largo,
    xG a 0 contro xG vuoto) e viene riaddestrato/valutato sulle SUE colonne
    e sulle sole righe per cui esistono; il confronto resta sulle righe
    comuni ai due. Senza `production_X` entrambi usano X, come prima.
    `market_X` (stesse righe di X): dove leggere le quote per la probabilita'
    del mercato senza margine, se X non le contiene (Goal/No Goal largo).

    Esito serializzabile. `passed`: True/False; None = confronto non
    eseguibile (nessuna produzione, o produzione non valutabile) e in quel
    caso `reasons` dice perche': il chiamante non deve inventare un verdetto."""
    result: dict[str, Any] = {
        "cv": cv_mode,
        "n_folds": 0,
        "rows_evaluated": 0,
        "production_run_id": production_run_id,
        "candidate": None,
        "production": None,
        "market": None,
        "market_comparison_reason": None,
        "delta_vs_production": None,
        "folds_candidate_better_log_loss": None,
        "passed": None,
        "reasons": [],
    }

    cand = fold_probabilities(candidate_estimator, X, y, splits, candidate_columns)
    if cand.empty:
        result["reasons"].append("nessun fold valido per il candidato")
        return result
    cand = cand.rename(columns={"probability": "p_candidate"})
    result["n_folds"] = int(cand["fold"].nunique())
    result["rows_evaluated"] = int(len(cand))
    result["candidate"] = {
        "pooled": _pooled(cand, "p_candidate", policy.n_bins),
        "per_fold": _per_fold(cand, "p_candidate", policy.n_bins),
        # Matrice di confusione, accuracy e report per classe sulle stesse previsioni fuori campione (nessun
        # addestramento in piu'): soglia 0,5 e soglie alternative, come marcatori e gialli.
        "classification": _classification(cand),
    }

    frame = cand
    if production_estimator is None:
        result["reasons"].append(production_unavailable_reason or "nessun modello in uso con cui confrontare")
    else:
        if production_X is not None:
            if len(production_X) != len(X):
                raise ValueError("production_X deve avere le stesse righe di X")
            prod = fold_probabilities(
                production_estimator, production_X, y, splits, production_columns,
                require_complete=True,
                min_train_rows=production_min_train_rows,
                min_test_rows=production_min_test_rows,
            )
        else:
            prod = fold_probabilities(production_estimator, X, y, splits, production_columns)
        if prod.empty:
            result["reasons"].append("nessun fold valido per il modello in uso")
        else:
            prod = prod.rename(columns={"probability": "p_production"})[["fold", "index", "p_production"]]
            frame = cand.merge(prod, on=["fold", "index"], how="inner")
            result["rows_evaluated"] = int(len(frame))
            # Candidato e produzione rivalutati sulle SOLE righe comuni.
            result["candidate"] = {
                "pooled": _pooled(frame, "p_candidate", policy.n_bins),
                "per_fold": _per_fold(frame, "p_candidate", policy.n_bins),
                "classification": _classification(frame, "p_candidate"),
            }
            result["production"] = {
                "pooled": _pooled(frame, "p_production", policy.n_bins),
                "classification": _classification(frame, "p_production"),
                "per_fold": _per_fold(frame, "p_production", policy.n_bins),
            }
            c, p = result["candidate"]["pooled"], result["production"]["pooled"]
            delta = {k: float(c[k] - p[k]) for k in ("log_loss", "brier", "ece")}
            result["delta_vs_production"] = delta  # negativo = candidato migliore
            better = sum(
                1 for cf, pf in zip(result["candidate"]["per_fold"], result["production"]["per_fold"])
                if cf["log_loss"] < pf["log_loss"]
            )
            result["folds_candidate_better_log_loss"] = f"{better}/{len(result['candidate']['per_fold'])}"
            reasons = []
            if delta["log_loss"] > policy.max_log_loss_worsening:
                reasons.append(f"log loss peggiore del modello in uso ({delta['log_loss']:+.4f})")
            if delta["brier"] > policy.max_brier_worsening:
                reasons.append(f"Brier peggiore del modello in uso ({delta['brier']:+.4f})")
            if delta["ece"] > policy.max_ece_worsening and -delta["log_loss"] < policy.ece_waived_if_log_loss_gain:
                reasons.append(f"ECE peggiore del modello in uso ({delta['ece']:+.4f})")
            result["passed"] = not reasons
            result["reasons"].extend(reasons)

    # --- mercato senza margine (stesse righe di test) ---
    fair, why_not = market_fair_probability(X if market_X is None else market_X, market)
    if fair is not None:
        frame = frame.assign(p_market=fair.iloc[frame["index"].to_numpy()].to_numpy())
        valid = frame.dropna(subset=["p_market"])
        coverage = len(valid) / max(1, len(frame))
        if coverage < min_market_coverage:
            why_not = f"quote valide solo sul {coverage:.0%} delle righe di test (minimo {min_market_coverage:.0%})"
        else:
            mk = {
                "rows": int(len(valid)),
                "coverage": float(coverage),
                "market": _pooled(valid, "p_market", policy.n_bins),
                "candidate": _pooled(valid, "p_candidate", policy.n_bins),
            }
            if "p_production" in valid.columns:
                mk["production"] = _pooled(valid, "p_production", policy.n_bins)
            mk["candidate_beats_market_log_loss"] = bool(mk["candidate"]["log_loss"] < mk["market"]["log_loss"])
            result["market"] = mk
            if policy.require_beat_market and not mk["candidate_beats_market_log_loss"]:
                result["reasons"].append("log loss non migliore del mercato senza margine")
                result["passed"] = False if result["passed"] is not None else False
    result["market_comparison_reason"] = why_not
    _attach_metrics_cards(result, frame, y, splits, X if market_X is None else market_X, market, fair)
    return result


def _attach_metrics_cards(
    result: dict[str, Any],
    frame: pd.DataFrame,
    y: pd.Series,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    source: pd.DataFrame,
    market: str,
    fair: Optional[pd.Series],
) -> None:
    """Scheda metriche completa (`metrics_card`) del candidato e, se c'e', del modello in uso, sulle stesse righe
    di test: finisce nel registro e nello storico addestramenti. Un errore qui non ferma mai il controllo."""
    try:
        rates = {fold: float(y.iloc[list(train)].mean()) for fold, (train, _test) in enumerate(splits)}
        idx = frame["index"].to_numpy()
        base = frame["fold"].map(rates).to_numpy(dtype=float)
        if fair is None:
            fair_col = market_odds_columns(market)[2]
            fair = pd.to_numeric(source[fair_col], errors="coerce") if fair_col in source.columns else None
        p_market = None if fair is None else fair.iloc[idx].to_numpy(dtype=float)
        odds = {}
        for side, col in zip(("odds_yes", "odds_no"), market_odds_columns(market)[:2]):
            if col and col in source.columns:
                odds[side] = pd.to_numeric(source[col], errors="coerce").iloc[idx].to_numpy(dtype=float)
        result["metrics_card"] = metrics_card(frame["y_true"], frame["p_candidate"], p_base=base,
                                              p_market=p_market, **odds)
        if "p_production" in frame.columns:
            result["production_metrics_card"] = metrics_card(frame["y_true"], frame["p_production"], p_base=base,
                                                             p_market=p_market, **odds)
    except Exception as exc:  # noqa: BLE001 - la scheda e' informativa
        result["metrics_card"] = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
