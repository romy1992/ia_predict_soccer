"""Addestramento del profilo `goal_dist_v1` (Goal/No Goal e Under/Over 1,5/2,5/3,5).

Non c'e' ricerca di iperparametri ne' calibrazione: il modello e' una GLM di
Poisson con pochi parametri, la probabilita' e' una somma di celle della matrice
dei punteggi. Quello che si valuta e' lo stesso di `train_market`: candidato e
modello in uso riaddestrati sugli STESSI fold temporali (`compare_on_same_folds`),
con le finestre di test del dataset di produzione del mercato.

Salvataggio come `train_market`: stesso registry, stessa chiave dei file,
marcatore `extra["feature_set"]`; il run resta `candidate` (la promozione e' un
passo separato).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.ml.markets.goal_model.dataset import (
    GOAL_DIST_FEATURES,
    GOAL_DIST_LINE_ODDS,
    GOAL_DIST_TARGET_BY_MARKET,
    META_COLUMNS,
)
from src.ml.markets.goal_model.model import HIDDEN_COLUMNS, GoalDistributionClassifier
from src.ml.serving.feature_profiles import FEATURE_SET_GOAL_DIST, GOAL_DIST_MARKETS, feature_set_extra
from src.ml.validation.promotion_cv import temporal_expanding_splits
from src.service_ia.training.training_context import record_frame

MODEL_NAME = "goal_distribution_poisson"
DEFAULT_ALPHA = 0.01  # regolarizzazione L2 della GLM (feature standardizzate, deviance media)


def default_estimator(market: str, post: Optional[str] = None) -> GoalDistributionClassifier:
    """Il modello del profilo: GLM di Poisson sulle quote, Dixon-Coles + componente comune
    per massima verosimiglianza. Goal/No Goal ha in piu' una logistica su logit(p) (`platt`: ECE
    0,015 -> 0,007, log loss invariata); le linee Over restano senza post-elaborazione, cosi'
    P(>1,5) >= P(>2,5) >= P(>3,5) vale per costruzione. La matrice ha la correzione per classe dei
    punteggi (`score_bias`, vedi `distribution.fit_score_bias`): 0-0 e 2-2 non piu' sovra/sottostimati."""
    if market not in GOAL_DIST_MARKETS:
        raise ValueError(f"mercato non gestito dal profilo goal_dist_v1: {market!r}")
    return GoalDistributionClassifier(
        target=GOAL_DIST_TARGET_BY_MARKET[market],
        feature_columns=list(GOAL_DIST_FEATURES),
        regressor="poisson",
        alpha=DEFAULT_ALPHA,
        lam3="fit",
        post=post or ("platt" if market == "goal_no_goal" else "none"),
        score_bias=True,
    )


def market_splits(frame: pd.DataFrame, market: str, n_splits: int = 5) -> list[tuple[list[int], list[int]]]:
    """Fold espansivi con le finestre di test del dataset di produzione del mercato.

    Il dataset di produzione di U/O 1,5 e 3,5 ha solo le partite con quelle quote
    (~9.500 su 16.000): le finestre di test si prendono da quelle righe (stesse
    partite del controllo di promozione) e il training e' ogni riga larga precedente
    alla finestra. Per U/O 2,5 e Goal/No Goal largo il dataset e' lo stesso."""
    column = GOAL_DIST_LINE_ODDS[market]
    if market in ("under_over_1_5", "under_over_3_5"):
        positions = np.flatnonzero(pd.to_numeric(frame[column], errors="coerce").between(0.0, 1.0, inclusive="neither").to_numpy())
    else:
        positions = np.arange(len(frame))
    if len(positions) == 0:
        return []
    raw = temporal_expanding_splits(frame["prediction_at"].iloc[positions], n_splits=n_splits)
    stamps = pd.to_datetime(frame["prediction_at"], utc=True).to_numpy()
    out: list[tuple[list[int], list[int]]] = []
    for _train, test in raw:
        test_pos = positions[np.asarray(test)]
        start = stamps[test_pos].min()
        out.append((np.flatnonzero(stamps < start).tolist(), test_pos.tolist()))
    return out


def train_goal_dist_market(
    market: str,
    seasons: Optional[list[int]] = None,
    save_model: bool = True,
    estimator: Optional[GoalDistributionClassifier] = None,
    frame: Optional[pd.DataFrame] = None,
):
    """Addestra il profilo `goal_dist_v1` per `market`. Ritorna `MarketTrainResult`."""
    from src.ml.markets.profile_datasets import build_profile_dataset
    from src.service_ia.training import train_multi_market as tm
    from src.service_ia.training.market_service.filter_market_service import FilterMarketService
    from src.service_ia.training.model_paths import destination_subdir
    from src.service_ia.training.utility_training.save_load import SaveLoad
    from src.storage import bucket_store

    service = FilterMarketService()
    df = frame if frame is not None else build_profile_dataset(service, market, seasons, FEATURE_SET_GOAL_DIST)
    if df.empty:
        return tm.MarketTrainResult(market=market, rows=0, status="skipped_no_data", champion=None, best_cv_f1=None,
                                    selected_features=[], details={})
    df = df.sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    record_frame(df)
    target = GOAL_DIST_TARGET_BY_MARKET[market]
    y = df[f"y_{target}"].astype(int)
    fixtures = df["id_fixture"].to_numpy()
    X = df.drop(columns=[c for c in df.columns if c.startswith("y_")], errors="ignore")
    X = X.drop(columns=[c for c in META_COLUMNS if c in X.columns], errors="ignore")
    est = estimator or default_estimator(market)

    splits = tm._filter_valid_splits(y, market_splits(df, market))
    if len(splits) < 2:
        return tm.MarketTrainResult(market=market, rows=len(df), status="skipped_invalid_temporal_folds", champion=None,
                                    best_cv_f1=None, selected_features=[], details={"reason": "fold temporali non validi"})

    gate: Optional[dict[str, Any]] = None
    if save_model:
        try:
            gate = tm._same_fold_gate_for_market(
                market=market, X=X, y=y, cv_splits=splits, candidate_estimator=est,
                cv_mode="temporal", feature_set=FEATURE_SET_GOAL_DIST, fixtures=fixtures, seasons=seasons, service=service,
            )
        except Exception as exc:  # il gate non deve fermare il training
            logging.exception("Confronto sugli stessi fold non eseguito per %s", market)
            gate = {"cv": "temporal", "passed": None, "reasons": [f"errore: {exc}"]}

    from sklearn.base import clone

    final = clone(est).fit(X, y)
    pooled = ((gate or {}).get("candidate") or {}).get("pooled") or {}
    details: dict[str, Any] = {
        "cv_strategy": "expanding_window", "same_fold_gate": gate, "cv_folds": len(splits),
        "feature_set": FEATURE_SET_GOAL_DIST, "input_features": len(GOAL_DIST_FEATURES),
        "rho": float(final.rho_), "lam3": float(final.lam3_),
    }
    if save_model:
        sotto = destination_subdir(market)
        nome = f"{market}_champion"
        if tm._model_key_protected(market, sotto, nome, FEATURE_SET_GOAL_DIST):
            nome = f"{nome}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        relativo = os.path.join(sotto, nome) if sotto else nome
        saver = SaveLoad(
            save_pkl=True, filename=relativo, market_name=market, feature_names=list(GOAL_DIST_FEATURES),
            metrics={
                "log_loss": pooled.get("log_loss"), "brier": pooled.get("brier"), "ece": pooled.get("ece"),
                "auc": pooled.get("auc"), "selection_metric": "same_fold_log_loss",
                "selection_score": None, "calibration_enabled": False, "feature_set": FEATURE_SET_GOAL_DIST,
                "model_family": MODEL_NAME, "promotion_cv": "temporal", "same_fold_gate": gate,
                "classification": ((gate or {}).get("candidate") or {}).get("classification"),
                "rows": len(df), "selected_features_count": len(GOAL_DIST_FEATURES),
            },
            registry_enabled=True,
        )
        saver.save_model(
            estimator=final, model_name=MODEL_NAME, params={"regressor": final.regressor, "alpha": final.alpha, "lam3": final.lam3, "use_rho": final.use_rho,
                    "post": final.post},
            extra={"selected_features": list(GOAL_DIST_FEATURES), "selection_method": "none",
                   "target": target, "rho": float(final.rho_), "lam3": float(final.lam3_),
                   **feature_set_extra(FEATURE_SET_GOAL_DIST)},
        )
    return tm.MarketTrainResult(
        market=market, rows=len(df), status="trained", champion=MODEL_NAME, best_cv_f1=None,
        selected_features=list(GOAL_DIST_FEATURES), details=details, estimator=final,
    )
