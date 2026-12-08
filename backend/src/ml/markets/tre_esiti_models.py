"""Stimatori a tre esiti (0 casa, 1 pareggio, 2 trasferta) per il 1X2.

Misura del 2026-12-08 (stessi fold temporali di `compare_on_same_folds`,
16.759 partite con quote 1X2): TUTTO il segnale utile e' nelle probabilita'
del bookmaker senza margine. Una regressione logistica multinomiale sui
soli logaritmi di `prob_norm_*` (`MarketLogit3`) batte sia il bookmaker
grezzo sia l'ensemble addestrato su ~95 colonne; Elo, Dixon-Coles e forma sui
punti non aggiungono nulla (vedi `scripts/analysis/esiti_tre_esiti_benchmark.py`).

- `MarketLogit3`: logistica multinomiale sui logit delle probabilita' di
  mercato (ricalibra il margine e il bias favorita/sfavorita, il pareggio).
- `MulticlassTemporalCalibrated`: calibrazione multiclasse con coda
  temporale (regressione logistica multinomiale sui log delle probabilita'
  del modello di base, addestrata sulle ultime righe mai viste dal modello).
- `MarketBlend3`: modello di base + probabilita' di mercato fuse da una
  logistica multinomiale addestrata sulla coda temporale (blend appreso).

Tutti accettano `y` intero 0/1/2 oppure le etichette HOME/DRAW/AWAY e
espongono `classes_` e `predict_proba` con colonne in ordine di `classes_`.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression

PROB_COLUMNS = ("prob_norm_home", "prob_norm_draw", "prob_norm_away")
_MIN_PROB = 1e-3


def market_log_probs(frame: pd.DataFrame, columns: Sequence[str] = PROB_COLUMNS) -> np.ndarray:
    """Log delle tre probabilita' di mercato rinormalizzate a somma 1.
    Valori non positivi o assenti (quota mancante, 0 del fillna) -> NaN su
    tutta la riga: sara' il chiamante a imputare."""
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonne di mercato mancanti: {missing}")
    p = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(p).all(axis=1) | (p <= 0).any(axis=1)
    p = np.where(bad[:, None], np.nan, p)
    total = p.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = p / total
    return np.log(np.clip(p, _MIN_PROB, 1.0))


class MarketLogit3(ClassifierMixin, BaseEstimator):
    """Logistica multinomiale sui soli log delle probabilita' di mercato.
    Le righe senza quote usano come feature i log medi del training (cioe'
    prevedono circa le frequenze di base)."""

    def __init__(self, C: float = 1.0, columns: Sequence[str] = PROB_COLUMNS):
        self.C = C
        self.columns = columns

    def _features(self, X: pd.DataFrame) -> np.ndarray:
        z = market_log_probs(X, self.columns)
        return np.where(np.isnan(z), self.fill_[None, :], z)

    def fit(self, X: pd.DataFrame, y: Any):
        z = market_log_probs(X, self.columns)
        self.fill_ = np.nanmean(z, axis=0) if np.isfinite(z).any() else np.log(np.full(3, 1 / 3))
        z = np.where(np.isnan(z), self.fill_[None, :], z)
        self.mean_ = z.mean(axis=0)
        self.scale_ = np.where(z.std(axis=0) > 1e-9, z.std(axis=0), 1.0)
        self.model_ = LogisticRegression(C=self.C, max_iter=3000, random_state=42)
        self.model_.fit((z - self.mean_) / self.scale_, np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba((self._features(X) - self.mean_) / self.scale_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _log_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0)
    return np.log(p / p.sum(axis=1, keepdims=True))


def _tail_split(n: int, holdout_frac: float, y: np.ndarray) -> int:
    if not 0.05 <= holdout_frac <= 0.5:
        raise ValueError("holdout_frac deve essere tra 0.05 e 0.5")
    cut = int(round(n * (1.0 - holdout_frac)))
    if cut < 10 or n - cut < 10 or len(set(y[:cut])) < 3 or len(set(y[cut:])) < 3:
        raise ValueError("Righe insufficienti o classi mancanti per la calibrazione temporale a tre classi")
    return cut


class MulticlassTemporalCalibrated(ClassifierMixin, BaseEstimator):
    """Modello di base sulle prime `1 - holdout_frac` righe (ordine
    cronologico) + logistica multinomiale sui log delle sue probabilita',
    addestrata sulle ultime `holdout_frac` righe."""

    def __init__(self, estimator: Any, holdout_frac: float = 0.25, C: float = 1.0):
        self.estimator = estimator
        self.holdout_frac = holdout_frac
        self.C = C

    def fit(self, X: pd.DataFrame, y: Any):
        y_arr = np.asarray(y)
        cut = _tail_split(len(y_arr), self.holdout_frac, y_arr)
        self.model_ = clone(self.estimator)
        self.model_.fit(X.iloc[:cut], y_arr[:cut])
        z = _log_probs(self.model_.predict_proba(X.iloc[cut:]))
        self.calibrator_ = LogisticRegression(C=self.C, max_iter=3000, random_state=42)
        self.calibrator_.fit(z, y_arr[cut:])
        self.classes_ = self.calibrator_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator_.predict_proba(_log_probs(self.model_.predict_proba(X)))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MarketBlend3(ClassifierMixin, BaseEstimator):
    """Blend appreso: logistica multinomiale su [log P(base), log P(mercato)]
    addestrata sulla coda temporale; il modello di base vede solo la parte
    iniziale. Se il modello di base non aggiunge nulla il peso va al mercato."""

    def __init__(self, estimator: Any, holdout_frac: float = 0.25, C: float = 1.0,
                 columns: Sequence[str] = PROB_COLUMNS):
        self.estimator = estimator
        self.holdout_frac = holdout_frac
        self.C = C
        self.columns = columns

    def _stack(self, X: pd.DataFrame, base_proba: np.ndarray) -> np.ndarray:
        m = market_log_probs(X, self.columns)
        m = np.where(np.isnan(m), self.fill_[None, :], m)
        return np.hstack([_log_probs(base_proba), m])

    def fit(self, X: pd.DataFrame, y: Any):
        y_arr = np.asarray(y)
        cut = _tail_split(len(y_arr), self.holdout_frac, y_arr)
        m = market_log_probs(X.iloc[cut:], self.columns)
        self.fill_ = np.nanmean(m, axis=0) if np.isfinite(m).any() else np.log(np.full(3, 1 / 3))
        self.model_ = clone(self.estimator)
        self.model_.fit(X.iloc[:cut], y_arr[:cut])
        z = self._stack(X.iloc[cut:], self.model_.predict_proba(X.iloc[cut:]))
        self.stacker_ = LogisticRegression(C=self.C, max_iter=3000, random_state=42)
        self.stacker_.fit(z, y_arr[cut:])
        self.classes_ = self.stacker_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.stacker_.predict_proba(self._stack(X, self.model_.predict_proba(X)))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
