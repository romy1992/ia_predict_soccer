"""Doppia chance e Draw No Bet derivati dalla 1X2, e stimatori per il banco di prova.

Nessun modello nuovo per dc e DNB: si addestra UN modello 1X2 a tre classi
(0=casa, 1=pareggio, 2=trasferta) e si derivano

- dc `1X` (target binario del mercato `dc`: casa >= trasferta) = P(1) + P(X);
- DNB (rimborso sul pareggio) = P(1) / (P(1) + P(2)), definito sulle sole
  partite senza pareggio;
- doppia chance `X2` = P(X) + P(2) e `12` = P(1) + P(2) = 1 - P(X);
- DNB trasferta = P(2) / (P(1) + P(2)).

Per costruzione 1X >= P(1) (coerenza con h2h) e le tre probabilita' sommano a 1.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CLASS_HOME, CLASS_DRAW, CLASS_AWAY = 0, 1, 2
_EPS = 1e-9


def label_1x2(goals_home: Any, goals_away: Any) -> np.ndarray:
    """0 casa, 1 pareggio, 2 trasferta."""
    gh = np.asarray(goals_home, dtype=float)
    ga = np.asarray(goals_away, dtype=float)
    return np.where(gh > ga, CLASS_HOME, np.where(gh == ga, CLASS_DRAW, CLASS_AWAY)).astype(int)


def _as_probs(p_home: Any, p_draw: Any, p_away: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.asarray(p_home, dtype=float), np.asarray(p_draw, dtype=float), np.asarray(p_away, dtype=float))


def dc_1x_from_1x2(p_home: Any, p_draw: Any, p_away: Any = None) -> np.ndarray:
    """P(1X) = P(casa) + P(pareggio), limitata a [0, 1]."""
    ph = np.asarray(p_home, dtype=float)
    pd_ = np.asarray(p_draw, dtype=float)
    return np.clip(ph + pd_, 0.0, 1.0)


def dnb_home_from_1x2(p_home: Any, p_draw: Any, p_away: Any) -> np.ndarray:
    """P(casa | nessun pareggio). Dove P(1)+P(2) = 0 restituisce 0.5."""
    ph, _, pa = _as_probs(p_home, p_draw, p_away)
    denom = ph + pa
    safe = np.where(denom > _EPS, denom, 1.0)
    return np.where(denom > _EPS, ph / safe, 0.5)


def dc_x2_from_1x2(p_home: Any, p_draw: Any, p_away: Any) -> np.ndarray:
    """P(X2) = P(pareggio) + P(trasferta), limitata a [0, 1]."""
    _, pd_, pa = _as_probs(p_home, p_draw, p_away)
    return np.clip(pd_ + pa, 0.0, 1.0)


def dc_12_from_1x2(p_home: Any, p_draw: Any, p_away: Any) -> np.ndarray:
    """P(12) = P(casa) + P(trasferta) (nessun pareggio), limitata a [0, 1]."""
    ph, _, pa = _as_probs(p_home, p_draw, p_away)
    return np.clip(ph + pa, 0.0, 1.0)


def dnb_away_from_1x2(p_home: Any, p_draw: Any, p_away: Any) -> np.ndarray:
    """P(trasferta | nessun pareggio) = 1 - DNB casa. Dove P(1)+P(2) = 0 restituisce 0.5."""
    return 1.0 - dnb_home_from_1x2(p_home, p_draw, p_away)


def home_from_1x2(p_home: Any, p_draw: Any = None, p_away: Any = None) -> np.ndarray:
    """P(1): e' il target binario del mercato `h2h` (casa vince)."""
    return np.clip(np.asarray(p_home, dtype=float), 0.0, 1.0)


# Esito derivato -> (funzione, target binario dalla etichetta a tre classi).
# Il target di DNB e' definito solo sulle partite senza pareggio.
DERIVED_OUTCOMES: dict[str, Any] = {
    "home": home_from_1x2,
    "1x": dc_1x_from_1x2,
    "x2": dc_x2_from_1x2,
    "12": dc_12_from_1x2,
    "dnb": dnb_home_from_1x2,
    "dnb_away": dnb_away_from_1x2,
}


def derived_markets_from_probabilities(p_home: float, p_draw: float, p_away: float) -> dict[str, float]:
    """Mercati derivati di UNA partita dalle tre probabilita' del 1X2 (serving / dashboard):
    `dc_1x`, `dc_x2`, `dc_12`, `dnb_home`, `dnb_away`. DNB = P(esito) / (P(1) + P(2))."""
    ph, pd_, pa = float(p_home), float(p_draw), float(p_away)
    return {
        "dc_1x": float(dc_1x_from_1x2(ph, pd_, pa)),
        "dc_x2": float(dc_x2_from_1x2(ph, pd_, pa)),
        "dc_12": float(dc_12_from_1x2(ph, pd_, pa)),
        "dnb_home": float(dnb_home_from_1x2(ph, pd_, pa)),
        "dnb_away": float(dnb_away_from_1x2(ph, pd_, pa)),
    }


def binary_target_from_1x2(label: Any, outcome: str) -> np.ndarray:
    """Target binario (0/1) dell'esito derivato dalla etichetta a tre classi
    (0 casa, 1 pareggio, 2 trasferta). Per DNB il valore sulle righe con
    pareggio (rimborso) non e' definito: restituisce -1, da escludere."""
    y3 = np.asarray(label).astype(int)
    if outcome == "home":
        return (y3 == CLASS_HOME).astype(int)
    if outcome == "1x":
        return (y3 != CLASS_AWAY).astype(int)
    if outcome == "x2":
        return (y3 != CLASS_HOME).astype(int)
    if outcome == "12":
        return (y3 != CLASS_DRAW).astype(int)
    if outcome == "dnb":
        return np.where(y3 == CLASS_DRAW, -1, (y3 == CLASS_HOME).astype(int))
    if outcome == "dnb_away":
        return np.where(y3 == CLASS_DRAW, -1, (y3 == CLASS_AWAY).astype(int))
    raise ValueError(f"outcome non valido: {outcome!r}")


def market_fair_1x2(frame: pd.DataFrame) -> pd.DataFrame:
    """Probabilita' del mercato senza margine (colonne `prob_norm_*` della
    1X2) rinormalizzate a somma 1. Righe con quote assenti -> NaN."""
    cols = ["prob_norm_home", "prob_norm_draw", "prob_norm_away"]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonne quote 1X2 mancanti: {missing}")
    p = frame[cols].apply(pd.to_numeric, errors="coerce")
    p = p.where(p > 0.0)
    total = p.sum(axis=1, min_count=3)
    out = p.div(total, axis=0)
    out.columns = ["p_home", "p_draw", "p_away"]
    return out


class Derived1x2Binary(ClassifierMixin, BaseEstimator):
    """Adatta un classificatore 1X2 a tre classi al contratto binario del gate
    (`fit(X, y)` / `predict_proba` -> [P(0), P(1)]).

    La colonna `label_column` di X contiene il target 1X2 (0/1/2) ed e' usata
    solo come target: viene tolta dalle feature in fit e in predict. L'`y`
    passato dal chiamante (binario) e' ignorato in fit.
    `outcome`: uno di `DERIVED_OUTCOMES` ("home" = h2h, "1x", "x2", "12",
    "dnb" = P(1)/(P(1)+P(2)), "dnb_away").
    """

    def __init__(self, estimator: Any, label_column: str = "y_1x2", outcome: str = "1x"):
        self.estimator = estimator
        self.label_column = label_column
        self.outcome = outcome

    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[self.label_column], errors="ignore")

    def fit(self, X: pd.DataFrame, y: Any = None):
        if self.outcome not in DERIVED_OUTCOMES:
            raise ValueError(f"outcome non valido: {self.outcome!r}")
        if self.label_column not in X.columns:
            raise ValueError(f"Colonna target {self.label_column!r} assente da X")
        y3 = X[self.label_column].astype(int)
        self.model_ = clone(self.estimator)
        self.model_.fit(self._features(X), y3)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.model_.predict_proba(self._features(X))
        classes = list(self.model_.classes_)
        full = np.zeros((len(probs), 3))
        for pos, cls in enumerate(classes):
            full[:, int(cls)] = probs[:, pos]
        p1 = DERIVED_OUTCOMES[self.outcome](full[:, 0], full[:, 1], full[:, 2])
        return np.column_stack([1.0 - p1, p1])

    def predict_proba_1x2(self, X: pd.DataFrame) -> np.ndarray:
        """Le tre probabilita' (casa, pareggio, trasferta) del modello a tre classi."""
        probs = self.model_.predict_proba(self._features(X))
        full = np.zeros((len(probs), 3))
        for pos, cls in enumerate(self.model_.classes_):
            full[:, int(cls)] = probs[:, pos]
        return full

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TemporalHoldoutCalibrated(ClassifierMixin, BaseEstimator):
    """Calibrazione binaria con coda temporale: il modello e' addestrato sulle
    prime `1 - holdout_frac` righe di training e il calibratore (sigmoide su
    logit oppure isotonica) sulle ultime `holdout_frac`, mai viste dal modello.

    Richiede che le righe di X siano gia' in ordine cronologico (lo sono nei
    dataset di training e nei fold del banco di prova). Alternativa a
    `CalibratedClassifierCV(cv=3)`, i cui fold di calibrazione non sono
    temporali.
    """

    def __init__(self, estimator: Any, holdout_frac: float = 0.25, method: str = "sigmoid"):
        self.estimator = estimator
        self.holdout_frac = holdout_frac
        self.method = method

    def fit(self, X: pd.DataFrame, y: Any):
        if not 0.05 <= self.holdout_frac <= 0.5:
            raise ValueError("holdout_frac deve essere tra 0.05 e 0.5")
        if self.method not in ("sigmoid", "isotonic"):
            raise ValueError(f"method non valido: {self.method!r}")
        y_arr = np.asarray(y).astype(int)
        n = len(y_arr)
        cut = int(round(n * (1.0 - self.holdout_frac)))
        if cut < 2 or n - cut < 2 or len(set(y_arr[:cut])) < 2 or len(set(y_arr[cut:])) < 2:
            raise ValueError("Righe insufficienti o classe unica per la calibrazione temporale")
        self.model_ = clone(self.estimator)
        self.model_.fit(X.iloc[:cut], y_arr[:cut])
        raw = self.model_.predict_proba(X.iloc[cut:])[:, -1]
        target = y_arr[cut:]
        if self.method == "isotonic":
            self.calibrator_ = IsotonicRegression(y_min=_EPS, y_max=1 - _EPS, out_of_bounds="clip")
            self.calibrator_.fit(raw, target)
        else:
            self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000)
            self.calibrator_.fit(self._logit(raw).reshape(-1, 1), target)
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict_proba(X)[:, -1]
        if self.method == "isotonic":
            p1 = self.calibrator_.predict(raw)
        else:
            p1 = self.calibrator_.predict_proba(self._logit(raw).reshape(-1, 1))[:, 1]
        p1 = np.clip(p1, _EPS, 1 - _EPS)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
