from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV

from src.ml.evaluation.probability_metrics import compute_probability_metrics, temporal_oof_probabilities


# Limite delle probabilita' calibrate dei mercati di `train_market`
# (2026-12-07, agente calcio-integrazione). La calibrazione isotonica produce
# gradini che toccano 0 e 1 esatti: su Under/Over 2,5 27 righe di test con
# p=1,0, log loss 0,6780 dopo la calibrazione contro 0,6719 prima e 0,6718
# limitando a [0,02, 0,98]. Una probabilita' calibrata di 0 o 1 non e' mai
# difendibile su una partita di calcio e un errore su di essa costa
# log(1e-15) nel log loss.
DEFAULT_PROBABILITY_CLIP = 0.02


class ClippedProbabilityCalibrator(ClassifierMixin, BaseEstimator):
    """Avvolge un calibratore binario e limita P(classe 1) a [clip, 1-clip].

    Fa parte del modello salvato: serving e training applicano lo stesso
    limite senza alcun marcatore a parte (i modelli vecchi, senza questo
    involucro, restano com'erano). `predict_proba` ritorna [1-p, p].
    """

    def __init__(self, estimator, clip: float = DEFAULT_PROBABILITY_CLIP):
        self.estimator = estimator
        self.clip = clip

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    @classmethod
    def from_fitted(cls, fitted_estimator, clip: float = DEFAULT_PROBABILITY_CLIP) -> "ClippedProbabilityCalibrator":
        wrapper = cls(estimator=fitted_estimator, clip=clip)
        wrapper.estimator_ = fitted_estimator
        wrapper.classes_ = np.asarray(fitted_estimator.classes_)
        return wrapper

    def predict_proba(self, X) -> np.ndarray:
        raw = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 2:
            raise ValueError("ClippedProbabilityCalibrator gestisce solo il caso binario")
        p1 = np.clip(raw[:, 1], self.clip, 1.0 - self.clip)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


@dataclass
class CalibrationResult:
    method: str
    sample_size: int
    positives: int
    negatives: int
    pre_metrics: dict[str, Any]
    post_metrics: dict[str, Any]
    calibrator: Any
    # Array OOF grezzi (y_true/probabilita', pre e post calibrazione) - NUOVI
    # (2026-09-12), additivi: espongono cio' che questo metodo gia' calcola
    # internamente, cosi' un chiamante (es. corners/cards_market.py) puo'
    # costruire un report di classificazione completo (confusion matrix,
    # ROC/PR, soglia ottimale - vedi `classification_report.py`) SENZA
    # rifare da capo l'intero walk-forward OOF, gia' costoso di suo.
    pre_probabilities: np.ndarray = field(default_factory=lambda: np.array([]))
    pre_y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    post_probabilities: np.ndarray = field(default_factory=lambda: np.array([]))
    post_y_true: np.ndarray = field(default_factory=lambda: np.array([]))
    # Metriche OOF dopo la calibrazione con le probabilita' limitate a
    # [clip, 1-clip] (None se `prob_clip` non e' stato richiesto): rende
    # misurabile, ad ogni training, cosa fa il limite su QUEL mercato.
    post_metrics_clipped: Optional[dict[str, Any]] = None
    prob_clip: float = 0.0


class CalibrationService:
    @staticmethod
    def select_method(y: pd.Series, min_isotonic_samples: int = 400, min_class_samples: int = 120) -> str:
        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())
        if len(y) >= min_isotonic_samples and positives >= min_class_samples and negatives >= min_class_samples:
            return "isotonic"
        return "sigmoid"

    @staticmethod
    def _class1_probability(values) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1:
            return arr
        if arr.shape[1] == 1:
            return arr[:, 0]
        return arr[:, -1]

    @classmethod
    def _temporal_oof_calibrated_probabilities(
        cls,
        estimator,
        X: pd.DataFrame,
        y: pd.Series,
        cv_splits: list[tuple[list[int], list[int]]],
        method: str,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for train_idx, valid_idx in cv_splits:
            if not train_idx or not valid_idx:
                continue

            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_valid = y.iloc[valid_idx]

            if y_train.nunique() < 2:
                continue

            current_method = method
            try:
                calibrator = CalibratedClassifierCV(estimator=clone(estimator), method=current_method, cv=3)
                calibrator.fit(X_train, y_train)
            except Exception:
                current_method = "sigmoid"
                calibrator = CalibratedClassifierCV(estimator=clone(estimator), method=current_method, cv=3)
                calibrator.fit(X_train, y_train)

            prob = calibrator.predict_proba(X_valid)
            p1 = cls._class1_probability(prob)
            for idx, p, target in zip(valid_idx, p1, y_valid):
                rows.append({"index": int(idx), "probability": float(p), "y_true": int(target)})

        if not rows:
            return pd.DataFrame(columns=["index", "probability", "y_true"])

        frame = pd.DataFrame(rows)
        return (
            frame.groupby("index", as_index=False)
            .agg({"probability": "mean", "y_true": "first"})
            .sort_values(by=["index"])
            .reset_index(drop=True)
        )

    @classmethod
    def calibrate_estimator(
        cls,
        estimator,
        X: pd.DataFrame,
        y: pd.Series,
        cv_splits: list[tuple[list[int], list[int]]],
        prob_clip: float = 0.0,
    ) -> CalibrationResult:
        """`prob_clip` > 0: il calibratore restituito limita P(classe 1) a
        [prob_clip, 1 - prob_clip] (`ClippedProbabilityCalibrator`) e le
        metriche `post_metrics_clipped` sono calcolate sulle stesse
        probabilita' OOF limitate. Default 0.0: comportamento invariato."""
        if not 0.0 <= prob_clip < 0.5:
            raise ValueError("prob_clip deve stare in [0, 0.5)")
        if X.empty or y.empty:
            raise ValueError("Dataset vuoto: impossibile calibrare")

        pre_frame = temporal_oof_probabilities(
            estimator=estimator,
            X=X,
            y=y,
            cv_splits=cv_splits,
        )
        if pre_frame.empty:
            raise ValueError("Nessun fold valido per calibration pre-metrics")
        pre_p1 = pre_frame["probability"].astype(float).to_numpy()
        pre_y = pre_frame["y_true"].astype(int).to_numpy()
        pre_metrics = compute_probability_metrics(y_true=pre_y, probabilities=pre_p1, n_bins=10)

        method = cls.select_method(y=y)

        post_frame = cls._temporal_oof_calibrated_probabilities(
            estimator=estimator,
            X=X,
            y=y,
            cv_splits=cv_splits,
            method=method,
        )
        if post_frame.empty:
            method = "sigmoid"
            post_frame = cls._temporal_oof_calibrated_probabilities(
                estimator=estimator,
                X=X,
                y=y,
                cv_splits=cv_splits,
                method=method,
            )
        if post_frame.empty:
            raise ValueError("Nessun fold valido per calibration post-metrics")

        post_p1 = post_frame["probability"].astype(float).to_numpy()
        post_y = post_frame["y_true"].astype(int).to_numpy()
        post_metrics = compute_probability_metrics(y_true=post_y, probabilities=post_p1, n_bins=10)

        post_metrics_clipped = None
        if prob_clip > 0.0:
            post_metrics_clipped = compute_probability_metrics(
                y_true=post_y, probabilities=np.clip(post_p1, prob_clip, 1.0 - prob_clip), n_bins=10
            )

        calibrator = CalibratedClassifierCV(estimator=clone(estimator), method=method, cv=3)
        calibrator.fit(X, y)
        if prob_clip > 0.0:
            calibrator = ClippedProbabilityCalibrator.from_fitted(calibrator, clip=prob_clip)

        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())
        return CalibrationResult(
            method=method,
            sample_size=int(len(y)),
            positives=positives,
            negatives=negatives,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            calibrator=calibrator,
            pre_probabilities=pre_p1,
            pre_y_true=pre_y,
            post_probabilities=post_p1,
            post_y_true=post_y,
            post_metrics_clipped=post_metrics_clipped,
            prob_clip=float(prob_clip),
        )

