"""Stimatore sklearn del profilo `corners_dist_v1`: corner attesi -> matrice congiunta -> P(mercato).

Classificatore binario SOLO per l'interfaccia (`fit`/`predict_proba`, clonabile), come
`GoalDistributionClassifier`, cosi' passa nello stesso `compare_on_same_folds` del modello in uso.
`fit(X, y)` legge i corner reali dalle colonne nascoste `CORNERS_HOME_COL`/`CORNERS_AWAY_COL`
(presenti solo nel training) e IGNORA `y`: il bersaglio e' la coppia di conteggi.

Due stadi:
1. GLM di Poisson (casa, trasferta) su forma corner, medie di lega, rating online e gol attesi delle
   quote gol, addestrata su TUTTE le partite del training con quote gol (anche senza quote corner);
2. GLM di Poisson sulle sole partite con quote corner: log delle medie dello stadio 1 + log dei
   corner attesi impliciti nelle quote corner (linea principale e scala di linee).
Margini Binomiale Negativa e copula di Frank stimati per massima verosimiglianza sulle righe di
ciascuno stadio. In previsione una partita senza quote corner usa lo stadio 1.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.markets.corner_model import distribution as dist

CORNERS_HOME_COL = "_corners_home"
CORNERS_AWAY_COL = "_corners_away"
HIDDEN_COLUMNS = (CORNERS_HOME_COL, CORNERS_AWAY_COL)

# Feature grezze -> trasformazione: log per le medie (positive), probabilita' 1X2 cosi' come sono.
PROBABILITY_FEATURES = ("prob_norm_home", "prob_norm_away")
GOAL_ODDS_REQUIRED = "mkt_lam_home"  # lo stadio 1 si addestra sulle partite con quote gol
CORNER_ODDS_REQUIRED = "mkt_c_lam"   # lo stadio 2 sulle partite con quote corner
MIN_STAGE1_ROWS = 200
MIN_STAGE2_ROWS = 100
_EPS = 1e-6


def _positive(values: pd.Series) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return v.where(v > 0)  # 0 = mancante (fillna(0) del serving)


class CornerDistributionClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        target_line: float = 9.5,
        stage1_features: Optional[Sequence[str]] = None,
        market_features: Optional[Sequence[str]] = None,
        alpha: float = 0.01,
        max_corners: int = dist.MAX_CORNERS,
    ):
        self.target_line = target_line
        self.stage1_features = stage1_features
        self.market_features = market_features
        self.alpha = alpha
        self.max_corners = max_corners

    # ---------------------------------------------------------------- feature
    def _stage1_columns(self) -> list[str]:
        if self.stage1_features is not None:
            return list(self.stage1_features)
        from src.ml.markets.corner_model.dataset import STAGE1_FEATURES

        return list(STAGE1_FEATURES)

    def _market_columns(self) -> list[str]:
        if self.market_features is not None:
            return list(self.market_features)
        from src.ml.markets.corner_model.dataset import CORNER_ODDS_FEATURES

        return list(CORNER_ODDS_FEATURES)

    def _stage1_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = self._stage1_columns()
        out = {}
        for c in cols:
            v = _positive(X[c]) if c in X.columns else pd.Series(np.nan, index=X.index)
            out[c] = v.where(v < 1) if c in PROBABILITY_FEATURES else np.log(v)
        Z = pd.DataFrame(out, index=X.index)
        if "mkt_lam_home" in Z.columns and "mkt_lam_away" in Z.columns:
            Z["sup_abs"] = (Z["mkt_lam_home"] - Z["mkt_lam_away"]).abs()
        return Z

    def _market_matrix(self, X: pd.DataFrame, mu_h: np.ndarray, mu_a: np.ndarray) -> pd.DataFrame:
        Z = pd.DataFrame({"s1_log_mu_h": np.log(mu_h), "s1_log_mu_a": np.log(mu_a)}, index=X.index)
        for c in self._market_columns():
            Z[c] = np.log(_positive(X[c])) if c in X.columns else np.nan
        return Z

    def _has_corner_odds(self, X: pd.DataFrame) -> np.ndarray:
        if CORNER_ODDS_REQUIRED not in X.columns:
            return np.zeros(len(X), dtype=bool)
        return _positive(X[CORNER_ODDS_REQUIRED]).notna().to_numpy()

    def _regressor(self):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             PoissonRegressor(alpha=self.alpha, max_iter=1000))

    @staticmethod
    def _means(reg_h, reg_a, Z: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return np.clip(reg_h.predict(Z), 0.3, 25.0), np.clip(reg_a.predict(Z), 0.3, 25.0)

    # -------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y=None):
        missing = [c for c in HIDDEN_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"fit richiede i corner reali nelle colonne {missing}")
        ch = pd.to_numeric(X[CORNERS_HOME_COL], errors="coerce")
        ca = pd.to_numeric(X[CORNERS_AWAY_COL], errors="coerce")
        known = (ch.notna() & ca.notna()).to_numpy()
        if known.sum() < 30:
            raise ValueError("troppe poche partite con corner noti per addestrare")
        rows1 = known & (_positive(X[GOAL_ODDS_REQUIRED]).notna().to_numpy() if GOAL_ODDS_REQUIRED in X.columns
                         else np.zeros(len(X), dtype=bool))
        if rows1.sum() < MIN_STAGE1_ROWS:
            rows1 = known
        Z1 = self._stage1_matrix(X)
        self.stage1_columns_ = list(Z1.columns)
        ch1, ca1 = ch[rows1].to_numpy(dtype=float), ca[rows1].to_numpy(dtype=float)
        self.reg1_h_ = self._regressor().fit(Z1[rows1], ch1)
        self.reg1_a_ = self._regressor().fit(Z1[rows1], ca1)
        mu_h, mu_a = self._means(self.reg1_h_, self.reg1_a_, Z1[rows1])
        self.size1_h_ = dist.fit_nb_size(ch1, mu_h)
        self.size1_a_ = dist.fit_nb_size(ca1, mu_a)
        self.theta1_ = dist.fit_theta(ch1, ca1, mu_h, mu_a, self.size1_h_, self.size1_a_)
        self.stage1_rows_ = int(rows1.sum())

        rows2 = known & self._has_corner_odds(X)
        self.stage2_rows_ = int(rows2.sum())
        self.reg2_h_ = self.reg2_a_ = None
        self.size2_h_ = self.size2_a_ = self.theta2_ = None
        if rows2.sum() >= MIN_STAGE2_ROWS:
            X2 = X[rows2]
            m1h, m1a = self._means(self.reg1_h_, self.reg1_a_, Z1[rows2])
            Z2 = self._market_matrix(X2, m1h, m1a)
            ch2, ca2 = ch[rows2].to_numpy(dtype=float), ca[rows2].to_numpy(dtype=float)
            self.reg2_h_ = self._regressor().fit(Z2, ch2)
            self.reg2_a_ = self._regressor().fit(Z2, ca2)
            mu_h, mu_a = self._means(self.reg2_h_, self.reg2_a_, Z2)
            self.size2_h_ = dist.fit_nb_size(ch2, mu_h)
            self.size2_a_ = dist.fit_nb_size(ca2, mu_a)
            self.theta2_ = dist.fit_theta(ch2, ca2, mu_h, mu_a, self.size2_h_, self.size2_a_)
        self.classes_ = np.array([0, 1])
        return self

    # ---------------------------------------------------------------- predict
    def predict_means(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(corner attesi casa, trasferta, maschera "stadio 2 usato")."""
        Z1 = self._stage1_matrix(X).reindex(columns=self.stage1_columns_)
        mu_h, mu_a = self._means(self.reg1_h_, self.reg1_a_, Z1)
        use2 = self._has_corner_odds(X) & (self.reg2_h_ is not None)
        if use2.any():
            Z2 = self._market_matrix(X[use2], mu_h[use2], mu_a[use2])
            mu_h, mu_a = mu_h.copy(), mu_a.copy()
            mu_h[use2], mu_a[use2] = self._means(self.reg2_h_, self.reg2_a_, Z2)
        return mu_h, mu_a, use2

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        mu_h, mu_a, use2 = self.predict_means(X)
        g = self.max_corners + 1
        out = np.empty((len(X), g, g))
        if (~use2).any():
            out[~use2] = dist.joint_matrices(mu_h[~use2], mu_a[~use2], self.size1_h_, self.size1_a_, self.theta1_, self.max_corners)
        if use2.any():
            out[use2] = dist.joint_matrices(mu_h[use2], mu_a[use2], self.size2_h_, self.size2_a_, self.theta2_, self.max_corners)
        return out

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(dist.p_total_over(self.predict_matrix(X), float(self.target_line)), _EPS, 1.0 - _EPS)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
