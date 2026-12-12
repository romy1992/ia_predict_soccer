"""Stimatore sklearn: gol attesi (Poisson) -> distribuzione dei punteggi -> P(mercato).

E' un classificatore binario SOLO per l'interfaccia (`fit`/`predict_proba`, clonabile),
cosi' passa nello stesso `compare_on_same_folds` dei modelli di produzione. Il
vero bersaglio sono i gol: `fit(X, y)` legge i gol reali delle due squadre dalle
colonne nascoste `GOALS_HOME_COL`/`GOALS_AWAY_COL` di X (presenti SOLO nel
training; in previsione sono ignorate se ci sono e non servono) e IGNORA `y`.
Le colonne nascoste non sono mai feature.

Pipeline:
1. due regressioni di Poisson (casa, trasferta) sulle feature -> lam_home, lam_away;
2. `rho` Dixon-Coles per massima verosimiglianza sul training (`use_rho`);
3. matrice dei punteggi -> P(mercato) (`target`: btts, over_1_5, over_2_5, over_3_5);
4. post-elaborazione opzionale: `platt` (logistica su logit(p)) o `stack_market`
   (logistica su logit(p) e logit della probabilita' di mercato senza margine).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.ml.markets.goal_model import distribution as dist

GOALS_HOME_COL = "_goals_home"
GOALS_AWAY_COL = "_goals_away"
HIDDEN_COLUMNS = (GOALS_HOME_COL, GOALS_AWAY_COL)

TARGETS = ("btts", "over_1_5", "over_2_5", "over_3_5")
REGRESSORS = ("poisson", "hgb")
POST_PROCESSING = ("none", "platt", "stack_market")
_EPS = 1e-6
LAM3_GRID = (0.0, 0.03, 0.06, 0.1, 0.15)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _clip_standardized(values, limit: float = 4.0):
    return np.clip(values, -limit, limit)


def target_probability(mat: np.ndarray, target: str) -> np.ndarray:
    if target == "btts":
        return dist.p_btts(mat)
    if target.startswith("over_"):
        return dist.p_over(mat, float(target[5:].replace("_", ".")))
    raise ValueError(f"target sconosciuto: {target!r}. Ammessi: {TARGETS}")


class GoalDistributionClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        target: str = "btts",
        feature_columns: Optional[Sequence[str]] = None,
        regressor: str = "poisson",
        alpha: float = 1.0,
        use_rho: bool = True,
        lam3: float | str = 0.0,
        post: str = "none",
        market_column: Optional[str] = None,
        max_goals: int = dist.MAX_GOALS,
        random_state: int = 42,
        clip_z: Optional[float] = None,
        score_bias: bool = False,
    ):
        self.target = target
        self.feature_columns = feature_columns
        self.regressor = regressor
        self.alpha = alpha
        self.use_rho = use_rho
        self.lam3 = lam3
        self.post = post
        self.market_column = market_column
        self.max_goals = max_goals
        self.random_state = random_state
        self.clip_z = clip_z
        self.score_bias = score_bias

    def __setstate__(self, state):
        # Modelli salvati prima della correzione per classe: stesso comportamento di prima.
        state.setdefault("score_bias", False)
        state.setdefault("score_bias_", None)
        super().__setstate__(state)

    # ------------------------------------------------------------------ fit
    def _features(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.feature_columns) if self.feature_columns is not None else [
            c for c in X.columns if c not in HIDDEN_COLUMNS
        ]
        return X.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    def _new_regressor(self):
        if self.regressor == "poisson":
            steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
            if self.clip_z:  # feature con code lunghe (statistiche): limita gli z-score per non far esplodere exp()
                steps.append(FunctionTransformer(_clip_standardized, kw_args={"limit": float(self.clip_z)}))
            return make_pipeline(*steps, PoissonRegressor(alpha=self.alpha, max_iter=1000))
        if self.regressor == "hgb":
            return HistGradientBoostingRegressor(
                loss="poisson", max_depth=3, learning_rate=0.04, max_iter=150,
                l2_regularization=float(self.alpha), min_samples_leaf=60, random_state=self.random_state,
            )
        raise ValueError(f"regressor sconosciuto: {self.regressor!r}. Ammessi: {REGRESSORS}")

    def fit(self, X: pd.DataFrame, y=None):
        if self.target not in TARGETS:
            raise ValueError(f"target sconosciuto: {self.target!r}. Ammessi: {TARGETS}")
        if self.post not in POST_PROCESSING:
            raise ValueError(f"post sconosciuto: {self.post!r}. Ammessi: {POST_PROCESSING}")
        missing = [c for c in HIDDEN_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"fit richiede i gol reali nelle colonne {missing}")
        gh = pd.to_numeric(X[GOALS_HOME_COL], errors="coerce")
        ga = pd.to_numeric(X[GOALS_AWAY_COL], errors="coerce")
        ok = (gh.notna() & ga.notna()).to_numpy()
        if ok.sum() < 30:
            raise ValueError("troppe poche partite con gol noti per addestrare")
        feats = self._features(X)
        self.feature_names_in_ = list(feats.columns)
        self.reg_home_ = self._new_regressor().fit(feats[ok], gh[ok])
        self.reg_away_ = self._new_regressor().fit(feats[ok], ga[ok])
        lam_h = np.clip(self.reg_home_.predict(feats[ok]), 0.05, 8.0)
        lam_a = np.clip(self.reg_away_.predict(feats[ok]), 0.05, 8.0)
        self.lam3_, self.rho_ = self._fit_dependence(gh[ok].to_numpy(), ga[ok].to_numpy(), lam_h, lam_a)
        self.classes_ = np.array([0, 1])
        self.post_model_ = None
        self.score_bias_ = None
        if self.score_bias:
            mat = dist.score_matrices(lam_h, lam_a, self.rho_, self.lam3_, self.max_goals)
            self.score_bias_ = dist.fit_score_bias(mat, gh[ok].to_numpy(), ga[ok].to_numpy())
        if self.post != "none":
            mat = dist.apply_score_bias(
                dist.score_matrices(lam_h, lam_a, self.rho_, self.lam3_, self.max_goals), self.score_bias_
            )
            p = target_probability(mat, self.target)
            yy = self._binary_target(gh[ok].to_numpy(), ga[ok].to_numpy())
            Z = self._post_features(p, X[ok])
            self.post_model_ = LogisticRegression(C=10.0, max_iter=1000).fit(Z, yy)
        return self

    def _fit_dependence(self, gh: np.ndarray, ga: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray) -> tuple[float, float]:
        """(lam3, rho). `lam3="fit"`: massima verosimiglianza dei punteggi su una griglia
        (rho di Dixon-Coles ricalcolato per ciascun lam3); numero = fisso."""
        candidates = LAM3_GRID if self.lam3 == "fit" else (float(self.lam3),)
        gh_i, ga_i = gh.astype(int), ga.astype(int)
        best = (0.0, 0.0, -np.inf)
        for l3 in candidates:
            rho = dist.fit_rho(gh_i, ga_i, lam_h, lam_a) if self.use_rho else 0.0
            if len(candidates) == 1:
                return float(l3), float(rho)
            mat = dist.score_matrices(lam_h, lam_a, rho, l3, self.max_goals)
            idx = np.arange(len(gh_i))
            cell = mat[idx, np.minimum(gh_i, self.max_goals), np.minimum(ga_i, self.max_goals)]
            ll = float(np.log(np.clip(cell, 1e-12, None)).sum())
            if ll > best[2]:
                best = (float(l3), float(rho), ll)
        return best[0], best[1]

    def _binary_target(self, gh: np.ndarray, ga: np.ndarray) -> np.ndarray:
        if self.target == "btts":
            return ((gh > 0) & (ga > 0)).astype(int)
        return ((gh + ga) > float(self.target[5:].replace("_", "."))).astype(int)

    def _post_features(self, p: np.ndarray, X: pd.DataFrame) -> np.ndarray:
        lp = _logit(p)
        if self.post == "platt":
            return lp[:, None]
        mk = (
            pd.to_numeric(X[self.market_column], errors="coerce").to_numpy(dtype=float)
            if self.market_column and self.market_column in X.columns
            else np.full(len(lp), np.nan)
        )
        mk = np.where((mk > 0) & (mk < 1), mk, np.nan)
        known = ~np.isnan(mk)
        lm = np.where(known, _logit(np.where(known, mk, 0.5)), lp)  # mercato assente: usa il modello
        return np.column_stack([lp, lm])

    # -------------------------------------------------------------- predict
    def predict_lambdas(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        feats = self._features(X).reindex(columns=self.feature_names_in_)
        return (
            np.clip(self.reg_home_.predict(feats), 0.05, 8.0),
            np.clip(self.reg_away_.predict(feats), 0.05, 8.0),
        )

    def predict_matrix(self, X: pd.DataFrame) -> np.ndarray:
        lam_h, lam_a = self.predict_lambdas(X)
        mat = dist.score_matrices(lam_h, lam_a, self.rho_, self.lam3_, self.max_goals)
        return dist.apply_score_bias(mat, getattr(self, "score_bias_", None))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        mat = self.predict_matrix(X)
        p = target_probability(mat, self.target)
        if self.post_model_ is not None:
            p = self.post_model_.predict_proba(self._post_features(p, X))[:, 1]
        p = np.clip(p, _EPS, 1.0 - _EPS)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
