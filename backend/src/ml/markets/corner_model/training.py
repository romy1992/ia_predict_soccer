"""Addestramento del profilo `corners_dist_v1` (corners_line_8_5/9_5/10_5/11_5).

Come `goal_model/training.py`: nessuna ricerca di iperparametri ne' calibrazione (GLM con pochi
parametri, la probabilita' e' una somma di celle della matrice congiunta). Candidato e modello in
uso riaddestrati sugli STESSI fold temporali (`compare_on_same_folds`): le finestre di test sono
prese fra le partite con quote corner pulite (le sole dove esiste il riferimento del bookmaker), il
training e' ogni partita precedente alla finestra (anche senza quote corner: serve allo stadio 1).
Salvataggio nello stesso registry col marcatore `extra["feature_set"]`; il run resta `candidate`.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.ml.markets.corner_model.dataset import (
    CORNER_ODDS_FEATURES,
    CORNERS_DIST_FEATURES,
    S7_STAGE1_FEATURES,
    STAGE1_FEATURES,
    CORNERS_DIST_LINE_BY_MARKET,
    META_COLUMNS,
)
from src.ml.markets.corner_model.distribution import line_label
from src.ml.markets.corner_model.model import CornerDistributionClassifier
from src.ml.serving.feature_profiles import CORNERS_DIST_MARKETS, FEATURE_SET_CORNERS_DIST, feature_set_extra
from src.ml.validation.promotion_cv import temporal_expanding_splits
from src.service_ia.training.training_context import record_frame

MODEL_NAME = "corner_distribution_nb_frank"
DEFAULT_ALPHA = 0.01


def default_estimator(market: str) -> CornerDistributionClassifier:
    if market not in CORNERS_DIST_MARKETS:
        raise ValueError(f"mercato non gestito dal profilo corners_dist_v1: {market!r}")
    # Stadio 1 con la forma SportAPI7 (2026-12-11): sugli stessi fold log loss da -0,0004 a -0,0011 sulle 4 linee
    # (4 fold su 5 su 9,5 / 10,5 / 11,5). Dove lo storico SportAPI7 manca le colonne sono vuote e si imputano.
    return CornerDistributionClassifier(target_line=CORNERS_DIST_LINE_BY_MARKET[market], alpha=DEFAULT_ALPHA,
                                        stage1_features=list(STAGE1_FEATURES) + list(S7_STAGE1_FEATURES))


def market_splits(frame: pd.DataFrame, n_splits: int = 5) -> list[tuple[list[int], list[int]]]:
    """Fold espansivi: finestre di test fra le righe con quote corner, training = ogni riga con data
    precedente all'inizio della finestra."""
    positions = np.flatnonzero(pd.to_numeric(frame["mkt_c_lam"], errors="coerce").gt(0).to_numpy())
    if len(positions) == 0:
        return []
    raw = temporal_expanding_splits(frame["prediction_at"].iloc[positions], n_splits=n_splits)
    stamps = pd.to_datetime(frame["prediction_at"], utc=True).to_numpy()
    out: list[tuple[list[int], list[int]]] = []
    for _train, test in raw:
        test_pos = np.sort(positions[np.asarray(test)])
        start = stamps[test_pos].min()
        out.append((np.flatnonzero(stamps < start).tolist(), test_pos.tolist()))
    return out


def split_frame(df: pd.DataFrame, market: str) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) del mercato: X senza bersagli ne' metadati (corner reali nascosti compresi)."""
    y = df[f"y_over_{line_label(CORNERS_DIST_LINE_BY_MARKET[market])}"].astype(int)
    X = df.drop(columns=[c for c in df.columns if c.startswith("y_")], errors="ignore")
    X = X.drop(columns=[c for c in META_COLUMNS if c in X.columns], errors="ignore")
    return X, y


def train_corners_dist_market(
    market: str,
    seasons: Optional[list[int]] = None,
    save_model: bool = True,
    estimator: Optional[CornerDistributionClassifier] = None,
    frame: Optional[pd.DataFrame] = None,
):
    """Addestra il profilo `corners_dist_v1` per `market`. Ritorna `MarketTrainResult`."""
    from src.ml.markets.profile_datasets import build_profile_dataset
    from src.service_ia.training import train_multi_market as tm
    from src.service_ia.training.market_service.filter_market_service import FilterMarketService
    from src.service_ia.training.model_paths import destination_subdir
    from src.service_ia.training.utility_training.save_load import SaveLoad

    service = FilterMarketService()
    df = frame if frame is not None else build_profile_dataset(service, market, seasons, FEATURE_SET_CORNERS_DIST)
    if df.empty:
        return tm.MarketTrainResult(market=market, rows=0, status="skipped_no_data", champion=None, best_cv_f1=None,
                                    selected_features=[], details={})
    df = df.sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    record_frame(df)
    X, y = split_frame(df, market)
    fixtures = df["id_fixture"].to_numpy()
    est = estimator or default_estimator(market)

    splits = tm._filter_valid_splits(y, market_splits(df))
    if len(splits) < 2:
        return tm.MarketTrainResult(market=market, rows=len(df), status="skipped_invalid_temporal_folds", champion=None,
                                    best_cv_f1=None, selected_features=[], details={"reason": "fold temporali non validi"})

    gate: Optional[dict[str, Any]] = None
    if save_model:
        try:
            gate = tm._same_fold_gate_for_market(
                market=market, X=X, y=y, cv_splits=splits, candidate_estimator=est,
                cv_mode="temporal", feature_set=FEATURE_SET_CORNERS_DIST, fixtures=fixtures, seasons=seasons, service=service,
            )
        except Exception as exc:  # il gate non deve fermare il training
            logging.exception("Confronto sugli stessi fold non eseguito per %s", market)
            gate = {"cv": "temporal", "passed": None, "reasons": [f"errore: {exc}"]}

    from sklearn.base import clone

    final = clone(est).fit(X, y)
    pooled = ((gate or {}).get("candidate") or {}).get("pooled") or {}
    corner_rows = int(pd.to_numeric(df["mkt_c_lam"], errors="coerce").gt(0).sum())
    params = {
        "size_h": final.size2_h_, "size_a": final.size2_a_, "theta": final.theta2_,
        "size_h_stage1": final.size1_h_, "size_a_stage1": final.size1_a_, "theta_stage1": final.theta1_,
        "stage1_rows": final.stage1_rows_, "stage2_rows": final.stage2_rows_,
    }
    details: dict[str, Any] = {
        "cv_strategy": "expanding_window", "same_fold_gate": gate, "cv_folds": len(splits),
        "feature_set": FEATURE_SET_CORNERS_DIST, "input_features": len(CORNERS_DIST_FEATURES),
        "rows_with_corner_odds": corner_rows, **params,
    }
    if save_model:
        sotto = destination_subdir(market)
        nome = f"{market}_champion"
        if tm._model_key_protected(market, sotto, nome, FEATURE_SET_CORNERS_DIST):
            nome = f"{nome}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        relativo = os.path.join(sotto, nome) if sotto else nome
        saver = SaveLoad(
            save_pkl=True, filename=relativo, market_name=market, feature_names=list(CORNERS_DIST_FEATURES),
            metrics={
                "log_loss": pooled.get("log_loss"), "brier": pooled.get("brier"), "ece": pooled.get("ece"),
                "auc": pooled.get("auc"), "selection_metric": "same_fold_log_loss",
                "selection_score": None, "calibration_enabled": False, "feature_set": FEATURE_SET_CORNERS_DIST,
                "model_family": MODEL_NAME, "promotion_cv": "temporal", "same_fold_gate": gate,
                "classification": ((gate or {}).get("candidate") or {}).get("classification"),
                "rows": len(df), "rows_with_corner_odds": corner_rows,
                "selected_features_count": len(CORNERS_DIST_FEATURES),
            },
            registry_enabled=True,
        )
        saver.save_model(
            estimator=final, model_name=MODEL_NAME,
            params={"target_line": final.target_line, "alpha": final.alpha, "max_corners": final.max_corners},
            extra={"selected_features": list(CORNERS_DIST_FEATURES), "selection_method": "none",
                   "target_line": final.target_line, "market_features": list(CORNER_ODDS_FEATURES), **params,
                   **feature_set_extra(FEATURE_SET_CORNERS_DIST)},
        )
    return tm.MarketTrainResult(
        market=market, rows=len(df), status="trained", champion=MODEL_NAME, best_cv_f1=None,
        selected_features=list(CORNERS_DIST_FEATURES), details=details, estimator=final,
    )
