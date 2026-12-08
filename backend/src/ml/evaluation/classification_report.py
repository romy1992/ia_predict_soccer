"""Report di classificazione COMPLETO (2026-09-12) per un array di
probabilita' OOF - richiesto esplicitamente dall'operatore ("vorrei avere
tutte le metriche possibili") per il benchmark multi-linea di Corners/Cards
(MARKET-05/06): confusion matrix, precision/recall/F1 per classe e pesati,
curva ROC (+ AUC), curva Precision-Recall (+ average precision) e metriche
alla soglia OTTIMALE (statistica J di Youden, stesso criterio gia' usato per
gli Under/Over in `scripts/analysis/find_optimal_thresholds.py`), tutte
insieme in una singola chiamata.

Complementare, MAI un sostituto, di `compute_probability_metrics` (che copre
SOLO le metriche di qualita' della probabilita' - log loss/Brier/ECE/AUC,
indipendenti da qualunque soglia di decisione, ed e' usato ovunque nel
progetto per la calibrazione/il gate di promozione): quella funzione NON e'
stata toccata qui per non allargare il perimetro a tutti gli altri mercati
che la usano (h2h, goal_no_goal, under_over_*, ...) - questo modulo e' nuovo
e additivo, per ora usato solo da corners_market.py/cards_market.py."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def _threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Accuracy/confusion matrix/precision/recall/F1 per classe + pesati,
    per un vettore di predizioni GIA' binarizzate a una soglia qualunque."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    return {
        "accuracy": float((y_true == y_pred).mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "class0": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "class1": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
        "weighted": {"precision": float(precision_w), "recall": float(recall_w), "f1": float(f1_w)},
    }


def compute_full_classification_report(y_true, probabilities, threshold: float = 0.5) -> dict[str, Any]:
    """Report completo per un array di probabilita' OOF binarie.

    Restituisce SEMPRE un dict con `status`: "ok" quando entrambe le classi
    sono osservate nell'OOF (confusion matrix/ROC/PR calcolabili), oppure
    "single_class" quando non lo sono (stesso principio "mai un valore
    inventato" gia' seguito da `model_diagnostics_service.py`: il chiamante
    decide come comunicare l'assenza di dato)."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)

    if np.unique(y).size < 2:
        return {"status": "single_class", "threshold": float(threshold), "sample_size": int(len(y))}

    y_pred = (p >= threshold).astype(int)
    report: dict[str, Any] = {
        "status": "ok",
        "sample_size": int(len(y)),
        "threshold": float(threshold),
        **_threshold_metrics(y, y_pred),
    }

    fpr, tpr, roc_thresholds = roc_curve(y, p)
    report["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc_score(y, p))}

    pr_precision, pr_recall, _ = precision_recall_curve(y, p)
    report["pr_curve"] = {
        "precision": pr_precision.tolist(),
        "recall": pr_recall.tolist(),
        "average_precision": float(average_precision_score(y, p)),
    }

    # Soglia ottimale (J di Youden = argmax(tpr - fpr)) calcolata sulla STESSA
    # curva ROC gia' ottenuta sopra, cosi' il report e' autosufficiente senza
    # dover lanciare uno script di analisi separato per ogni linea/mercato.
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    # roc_curve antepone sempre una soglia sentinella (thresholds[0] = inf o
    # max(p)+1): clip a [0, 1] per restituire una soglia di decisione valida.
    optimal_threshold = float(np.clip(roc_thresholds[best_idx], 0.0, 1.0))
    y_pred_opt = (p >= optimal_threshold).astype(int)
    report["optimal_threshold"] = {"threshold": optimal_threshold, **_threshold_metrics(y, y_pred_opt)}

    return report


def compute_compact_classification_summary(y_true, probabilities) -> dict[str, Any]:
    """Versione COMPATTA per eventi rari (mercati giocatore: marcatori, gialli), pensata per stare nel
    registro dei modelli accanto alle metriche di probabilita': niente curve, solo confusion matrix, accuracy
    e report per classe a QUATTRO soglie di decisione, piu' il "lift" dei primi percentili.

    Con una frequenza dell'evento molto sotto il 50% la soglia standard 0,5 non scatta mai (nessun positivo
    previsto, accuracy = quella di "dire sempre no"): per questo si aggiungono la soglia che prevede tanti
    positivi quanti ne esistono davvero (`base_rate`), quella che massimizza l'F1 della classe positiva
    (`best_f1`) e quella di Youden (`youden`). `majority_accuracy` e' il riferimento da battere."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if np.unique(y).size < 2:
        return {"status": "single_class", "sample_size": int(len(y))}

    rate = float(y.mean())
    grid = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    f1s = [precision_recall_fscore_support(y, (p >= t).astype(int), labels=[0, 1], zero_division=0)[2][1] for t in grid]
    fpr, tpr, roc_thresholds = roc_curve(y, p)
    youden = float(np.clip(roc_thresholds[int(np.argmax(tpr - fpr))], 0.0, 1.0))
    thresholds = {
        "standard": 0.5,
        "base_rate": float(np.quantile(p, 1.0 - rate)),
        "best_f1": float(grid[int(np.argmax(f1s))]),
        "youden": youden,
    }
    out: dict[str, Any] = {
        "status": "ok",
        "sample_size": int(len(y)),
        "positive_rate": rate,
        "majority_accuracy": float(1.0 - rate),
        "thresholds": {},
        "lift": {},
    }
    for name, t in thresholds.items():
        out["thresholds"][name] = {"threshold": float(t), **_threshold_metrics(y, (p >= t).astype(int))}
    order = np.argsort(-p)
    for pct in (1, 5, 10, 20):
        top = order[: max(1, int(len(p) * pct / 100))]
        hit = float(y[top].mean())
        out["lift"][f"top_{pct}pct"] = {"n": int(len(top)), "event_rate": hit, "lift": hit / rate if rate else None}
    return out


def compute_multiclass_classification_summary(y_true, proba_matrix, labels) -> dict[str, Any]:
    """Riepilogo di classificazione MULTICLASSE (es. casa/pareggio/trasferta) sulle probabilita' fuori campione
    gia' prodotte dal walk-forward: previsione = argmax delle colonne di `proba_matrix` (stesso ordine di `labels`).

    Restituisce (tutto serializzabile JSON): `status`, `sample_size`, `accuracy`, `majority_accuracy` (riferimento
    da battere: sempre la classe piu' frequente), `confusion_matrix` (righe = reale, colonne = previsto, con le
    etichette), `per_class` (precision/recall/f1/support per classe), `macro` e `weighted`. Con meno di due classi
    osservate nel reale restituisce `status="single_class"` invece di un valore inventato."""
    labels = [str(label) for label in labels]
    y = np.asarray([str(v) for v in np.asarray(y_true).reshape(-1)])
    proba = np.asarray(proba_matrix, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != len(labels) or proba.shape[0] != len(y):
        raise ValueError("proba_matrix deve avere forma (n_righe, n_etichette) coerente con y_true e labels")
    if len(y) == 0 or np.unique(y).size < 2:
        return {"status": "single_class", "sample_size": int(len(y))}

    y_pred = np.asarray(labels)[proba.argmax(axis=1)]
    cm = confusion_matrix(y, y_pred, labels=labels)
    rep = classification_report(y, y_pred, labels=labels, output_dict=True, zero_division=0)

    def _block(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "precision": float(d["precision"]),
            "recall": float(d["recall"]),
            "f1": float(d["f1-score"]),
            "support": int(d["support"]),
        }

    counts = np.array([(y == label).sum() for label in labels])
    return {
        "status": "ok",
        "sample_size": int(len(y)),
        "labels": labels,
        "accuracy": float((y == y_pred).mean()),
        "majority_accuracy": float(counts.max() / len(y)),
        "confusion_matrix": {"labels": labels, "matrix": cm.astype(int).tolist()},
        "per_class": {label: _block(rep[label]) for label in labels},
        "macro": _block(rep["macro avg"]),
        "weighted": _block(rep["weighted avg"]),
    }


def safe_binary_classification(y_true, probabilities) -> dict[str, Any] | None:
    """Come `compute_compact_classification_summary` ma senza mai sollevare: un report mancante non deve far
    fallire l'addestramento (in caso di errore restituisce None)."""
    try:
        return compute_compact_classification_summary(y_true, probabilities)
    except Exception:
        return None


def safe_multiclass_classification(y_true, proba_matrix, labels) -> dict[str, Any] | None:
    """Come `compute_multiclass_classification_summary` ma senza mai sollevare (in caso di errore None)."""
    try:
        return compute_multiclass_classification_summary(y_true, proba_matrix, labels)
    except Exception:
        return None
