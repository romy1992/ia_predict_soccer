"""Modello "il giocatore segna?": addestramento con iperparametri fissi (scelti dalla ricerca fatta in
cloud, vedi `scripts/analysis/train_scorer_from_export.py`), valutazione su holdout temporale e
registrazione come CANDIDATE nel registro modelli (stesso `ModelRegistry`, stessa policy di promozione
degli altri mercati: nessun training diventa production da solo).

Il registro e' SEPARATO (`best_models/registry_scorer`) da quello dei mercati di partita: il mercato dei
marcatori ha un'unita' diversa (giocatore, non partita) e nel registro principale finirebbe nei giri di
Dashboard/snapshot/betslip che predicono per partita.

Il bundle contiene anche le mediane del train (per i valori mancanti), le colonne usate e la versione
di scikit-learn: se la versione cambia il bundle non viene caricato alla cieca."""

from __future__ import annotations

import dataclasses
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.player.scoring_dataset import (
    FEATURE_COLUMNS, FEATURE_COLUMNS_V2, FEATURE_COLUMNS_V3, STATS_FEATURES, TARGET,
)
from src.data.player.extra_features import SCORER_EXTRA_FEATURES
from src.data.player.market_features import MARKET_FEATURES
from src.ml.evaluation.classification_report import compute_compact_classification_summary
from src.ml.evaluation.metrics_card import metrics_card
from src.ml.evaluation.probability_metrics import compute_probability_metrics
from src.ml.registry.promotion_policy import DEFAULT_PROMOTION_POLICY
from src.service_ia.training.model_registry import ModelRegistry
from src.storage import bucket_store

logger = logging.getLogger(__name__)

MARKET = "player_anytime_goalscorer"
MODEL_NAME = "voting_logreg_hgb_rf"
REGISTRY_DIR = "best_models/registry_scorer"
BUNDLE_PREFIX = "best_models/player_anytime_scorer"
HOLDOUT_FRACTION = 0.2
EURO_CUPS = [2, 3, 848]
MIN_GROUP_ROWS = 1000  # sotto questa soglia il controllo per gruppo e' troppo rumoroso per decidere


def league_group(league: Any) -> str:
    from src.data.player.coverage_report import TOP5_LEAGUES

    return "cup" if league in EURO_CUPS else "top5" if league in TOP5_LEAGUES else "other"
SEED = 42
MIN_TRAIN_ROWS = 20_000


def _logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.0113, max_iter=3000))


def _hgb():
    return HistGradientBoostingClassifier(
        learning_rate=0.08, max_depth=2, max_iter=100, min_samples_leaf=50, l2_regularization=1,
        early_stopping=False, random_state=SEED,
    )


def _rf():
    return RandomForestClassifier(
        n_estimators=400, max_depth=8, min_samples_leaf=50, max_features=0.5, random_state=SEED, n_jobs=2,
    )


# Famiglie in gara a ogni training (iperparametri fissi scelti dalla ricerca in cloud). Vince la log loss
# piu' bassa sull'holdout temporale; il voting soft combina le tre.
FAMILIES = ("logreg", "hgb", "rf", "voting")


def _estimator(family: str = "voting"):
    if family == "logreg":
        return _logreg()
    if family == "hgb":
        return _hgb()
    if family == "rf":
        return _rf()
    return VotingClassifier([("logreg", _logreg()), ("hgb", _hgb()), ("rf", _rf())], voting="soft")


def market_features_enabled() -> bool:
    """Con v3 i marcatori usano anche i gol attesi dalle quote (`market_features.py`), sempre: il controllo
    di promozione notturno decide se il modello nuovo entra in uso. `SCORER_MARKET_FEATURES=0` li spegne
    solo per emergenza (variabile separata da `PLAYER_FEATURE_SET`, letta anche dai cartellini giocatori)."""
    return feature_set_name() == "v3" and os.getenv("SCORER_MARKET_FEATURES", "1").strip().lower() not in ("0", "false", "no")


def active_columns() -> list[str]:
    """Colonne usate per ADDESTRARE. Default v1; `PLAYER_FEATURE_SET=v2` aggiunge le statistiche per giocatore,
    `v3` anche minuti/forma/avversario (serve il dataset costruito con `with_extra=True`), piu' i gol attesi
    dalle quote (vedi `market_features_enabled`)."""
    columns = list({"v2": FEATURE_COLUMNS_V2, "v3": FEATURE_COLUMNS_V3}.get(
        os.getenv("PLAYER_FEATURE_SET", "v1").lower(), FEATURE_COLUMNS))
    return columns + MARKET_FEATURES if market_features_enabled() else columns


def feature_set_name() -> str:
    return os.getenv("PLAYER_FEATURE_SET", "v1").lower() if os.getenv("PLAYER_FEATURE_SET", "v1").lower() in ("v2", "v3") else "v1"


def bundle_uses_extra(bundle: dict[str, Any]) -> bool:
    return any(c in SCORER_EXTRA_FEATURES for c in bundle.get("feature_columns", []))


def bundle_uses_stats(bundle: dict[str, Any]) -> bool:
    return any(c in STATS_FEATURES for c in bundle.get("feature_columns", []))


def bundle_uses_market(bundle: dict[str, Any]) -> bool:
    return any(c in MARKET_FEATURES for c in bundle.get("feature_columns", []))


def _without_market(columns: list[str]) -> list[str]:
    return [c for c in columns if c not in MARKET_FEATURES]


def _no_market_rows(frame: pd.DataFrame) -> np.ndarray:
    """Righe senza quote: lì si usa il modello di riserva (senza le colonne delle quote)."""
    if "mkt_known" not in frame.columns:
        return np.ones(len(frame), dtype=bool)
    return frame["mkt_known"].fillna(0).to_numpy() != 1


def _matrix(df: pd.DataFrame, medians: pd.Series, columns: Optional[list[str]] = None) -> np.ndarray:
    columns = columns or list(medians.index)
    return df[columns].replace([np.inf, -np.inf], np.nan).fillna(medians[columns]).to_numpy(dtype=float)


def train_bundle(dataset: pd.DataFrame, family: str = "voting", columns: Optional[list[str]] = None) -> dict[str, Any]:
    """Addestra su TUTTO il dataset passato (partite concluse, una riga per giocatore-partita)."""
    if len(dataset) < MIN_TRAIN_ROWS:
        raise ValueError(f"Dataset troppo piccolo per addestrare: {len(dataset)} righe (< {MIN_TRAIN_ROWS})")
    dataset = dataset.sort_values("match_date")
    columns = columns or active_columns()
    medians = dataset[columns].replace([np.inf, -np.inf], np.nan).median()
    model = _estimator(family).fit(_matrix(dataset, medians, columns), dataset[TARGET].to_numpy())
    # Con le quote: modello di riserva senza quelle colonne, usato dove le quote mancano.
    fallback = train_bundle(dataset, family, _without_market(columns)) if any(c in MARKET_FEATURES for c in columns) else None
    return {
        "model": model,
        "fallback": fallback,
        "medians": medians,
        "feature_columns": list(columns),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(dataset)),
        "n_fixtures": int(dataset["fixture_id"].nunique()),
        "train_until": str(dataset["match_date"].max()),
        "positive_rate": float(dataset[TARGET].mean()),
        "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M"),
        "family": family,
    }


KNOWN_COLUMNS = frozenset(FEATURE_COLUMNS_V3) | frozenset(MARKET_FEATURES)


def predict_proba(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    missing = [c for c in bundle["feature_columns"] if c not in KNOWN_COLUMNS]
    if missing:
        raise ValueError(f"Il bundle usa feature sconosciute al codice ({missing[:3]}): riaddestrare.")
    fallback = bundle.get("fallback")
    if fallback is not None and not set(MARKET_FEATURES) <= set(frame.columns):
        return predict_proba(fallback, frame)  # chiamante che non calcola le quote: tutto sulla riserva
    p = bundle["model"].predict_proba(_matrix(frame, bundle["medians"], list(bundle["feature_columns"])))[:, 1]
    fallback = bundle.get("fallback")
    if fallback is not None:
        rows = _no_market_rows(frame)
        if rows.any():
            p[rows] = predict_proba(fallback, frame[rows])
    return p


def registry() -> ModelRegistry:
    return ModelRegistry(registry_dir=REGISTRY_DIR)


def _group_metrics(test: pd.DataFrame, p: np.ndarray, base: float) -> dict[str, Any]:
    """Metriche separate per gruppo di competizioni (cinque campionati / coppe europee / altri)."""
    groups = test["league"].map(league_group).to_numpy()
    out: dict[str, Any] = {}
    for name in ("top5", "cup", "other"):
        mask = groups == name
        if mask.sum() < MIN_GROUP_ROWS or test[TARGET].to_numpy()[mask].min() == test[TARGET].to_numpy()[mask].max():
            continue
        y = test[TARGET].to_numpy()[mask]
        m = compute_probability_metrics(y, p[mask])
        out[name] = {
            "n": int(mask.sum()), "log_loss": m["log_loss"], "ece": m["ece"], "auc": m["auc"],
            "baseline_log_loss": float(-np.mean(y * np.log(base) + (1 - y) * np.log(1 - base))),
        }
    return out


def holdout_metrics(dataset: pd.DataFrame, families: tuple[str, ...] = FAMILIES,
                    columns: Optional[list[str]] = None) -> dict[str, Any]:
    """Addestra ogni famiglia sul passato e la misura sulle partite piu' recenti (ultimo 20% delle DATE,
    mai una partita spezzata tra train e test). Ritorna le metriche della famiglia VINCENTE (log loss piu'
    bassa) piu' il confronto tra tutte in `families`."""
    dataset = dataset.sort_values("match_date").reset_index(drop=True)
    cut = dataset["match_date"].quantile(1.0 - HOLDOUT_FRACTION)
    train, test = dataset[dataset["match_date"] < cut], dataset[dataset["match_date"] >= cut]
    if len(train) < MIN_TRAIN_ROWS or test.empty or test[TARGET].nunique() < 2:
        raise ValueError("Dati insufficienti per la valutazione su holdout temporale")
    columns = columns or active_columns()
    medians = train[columns].replace([np.inf, -np.inf], np.nan).median()
    x_train, y_train, x_test = _matrix(train, medians, columns), train[TARGET].to_numpy(), _matrix(test, medians, columns)
    base = float(train[TARGET].mean())
    baseline = float(-np.mean(test[TARGET] * np.log(base) + (1 - test[TARGET]) * np.log(1 - base)))

    results: dict[str, dict[str, Any]] = {}
    probs: dict[str, np.ndarray] = {}
    for family in families:
        p = _estimator(family).fit(x_train, y_train).predict_proba(x_test)[:, 1]
        probs[family] = p
        results[family] = compute_probability_metrics(test[TARGET].to_numpy(), p)
    best = min(results, key=lambda f: results[f]["log_loss"])
    if any(c in MARKET_FEATURES for c in columns):
        # Si misura quello che verra' servito: dove mancano le quote, il modello di riserva.
        base_cols = _without_market(columns)
        rows = _no_market_rows(test)
        if rows.any():
            fb_medians = train[base_cols].replace([np.inf, -np.inf], np.nan).median()
            fb = _estimator(best).fit(_matrix(train, fb_medians, base_cols), y_train)
            probs[best] = probs[best].copy()
            probs[best][rows] = fb.predict_proba(_matrix(test[rows], fb_medians, base_cols))[:, 1]
            results[best] = compute_probability_metrics(test[TARGET].to_numpy(), probs[best])
    metrics = dict(results[best])
    metrics.pop("reliability", None)
    metrics["reliability"] = results[best].get("reliability")
    metrics["best_family"] = best
    metrics["baseline_log_loss"] = baseline
    metrics["holdout_from"] = str(cut)
    metrics["families"] = {f: {k: results[f][k] for k in ("log_loss", "brier", "ece", "auc")} for f in results}
    p = probs[best]
    metrics["classification"] = compute_compact_classification_summary(test[TARGET].to_numpy(), p)
    # Scheda completa (probabilita', classificazione, frequenza storica del training) salvata con il run.
    metrics["metrics_card"] = metrics_card(test[TARGET].to_numpy(), p, p_base=np.full(len(test), float(train[TARGET].mean())))
    metrics["groups"] = _group_metrics(test, p, float(train[TARGET].mean()))
    metrics["by_role"] = {
        role: {"n": int(m.sum()), "observed": float(test[TARGET][m].mean()), "predicted": float(p[m.to_numpy()].mean())}
        for role in ("F", "M", "D") if (m := test[f"pos_{role}"] == 1).any()
    }
    return metrics


def train_candidate(dataset: pd.DataFrame, *, reg: Optional[ModelRegistry] = None) -> dict[str, Any]:
    """Sceglie la famiglia migliore sull'holdout, riaddestra quella su tutto, salva il bundle e registra un
    run `candidate`. La promozione e' un passo separato (`auto_promote` o `promote_with_policy`)."""
    columns = active_columns()
    metrics = holdout_metrics(dataset, columns=columns)
    family = metrics["best_family"]
    bundle = train_bundle(dataset, family, columns)
    key = f"{BUNDLE_PREFIX}/v{bundle['version']}.joblib"
    bucket_store.put_joblib(key, bundle)
    metrics["rows"] = bundle["n_rows"]
    return (reg or registry()).register(
        model_path=key, market=MARKET, model_name=family, metrics=metrics,
        feature_names=list(bundle["feature_columns"]),
        params={"family": family, "target": "anytime_goal_regulation"},
        extra={"sklearn_version": bundle["sklearn_version"], "feature_set": "v3+quote" if bundle_uses_market(bundle) else "v3" if bundle_uses_extra(bundle) else "v2" if bundle_uses_stats(bundle) else "v1", "n_fixtures": bundle["n_fixtures"],
               "train_until": bundle["train_until"], "dataset_version": f"player_scoring:{bundle['train_until']}"},
        stage="candidate",
    )


# Controlli AGGIUNTIVI a quelli della policy di promozione (soglie troppo larghe per un evento raro).
MIN_GAIN_OVER_BASELINE = 0.005   # log loss almeno 0,005 sotto la media storica
MAX_ECE = 0.03
MAX_ROLE_GAP = 0.03              # |previsto - osservato| medio per ruolo
# Rinnovo con dati piu' freschi: a ogni retrain l'holdout si sposta e le metriche cambiano di pochi
# decimillesimi per puro rumore. Con la policy standard (margine >= 0) un candidato "equivalente" non
# sostituirebbe mai la production e il modello invecchierebbe. Si tollera quindi un peggioramento
# trascurabile (punteggio composito) in cambio di piu' dati; un peggioramento vero resta bloccato.
REFRESH_TOLERANCE = 0.0005


def auto_promote(run: dict[str, Any], *, reg: Optional[ModelRegistry] = None) -> dict[str, Any]:
    """Promuove il candidate a production SOLO se supera i controlli qui sotto E la policy standard
    (gate metriche + confronto con l'attuale production). Mai `force`; ogni tentativo e' nell'audit con
    actor 'auto:scorer_training'. Ritorna {promoted, reasons}."""
    reg = reg or registry()
    m = run.get("metrics") or {}
    reasons = []
    if (m.get("baseline_log_loss") or 0) - (m.get("log_loss") or 99) < MIN_GAIN_OVER_BASELINE:
        reasons.append("log_loss non abbastanza sotto la baseline")
    if (m.get("ece") if m.get("ece") is not None else 99) > MAX_ECE:
        reasons.append("calibrazione (ECE) sopra soglia")
    for role, r in (m.get("by_role") or {}).items():
        if abs(r["predicted"] - r["observed"]) > MAX_ROLE_GAP:
            reasons.append(f"ruolo {role}: probabilita' media lontana dalla realta'")
    # Ogni gruppo con abbastanza partite nell'holdout deve reggere da solo (le coppe non devono essere
    # coperte dal risultato dei campionati).
    for name, g in (m.get("groups") or {}).items():
        if g["baseline_log_loss"] - g["log_loss"] < MIN_GAIN_OVER_BASELINE:
            reasons.append(f"gruppo {name}: log_loss non abbastanza sotto la baseline")
        if g["ece"] > MAX_ECE:
            reasons.append(f"gruppo {name}: calibrazione (ECE) sopra soglia")
    if reasons:
        return {"promoted": False, "reasons": reasons}
    policy = dataclasses.replace(DEFAULT_PROMOTION_POLICY, min_improvement_over_production=-REFRESH_TOLERANCE)
    result = reg.promote_with_policy(run["run_id"], to_stage="production", policy=policy,
                                     actor="auto:scorer_training",
                                     reason="auto-promozione: controlli marcatori + policy superati")
    out = {"promoted": bool(result["promoted"]), "reasons": []}
    if not result["promoted"]:
        out["reasons"] = ["policy di promozione: non supera il confronto con production o il gate metriche"]
    return out


def load_production_bundle(*, reg: Optional[ModelRegistry] = None) -> Optional[dict[str, Any]]:
    """Bundle del run in stage `production`, oppure None (nessuna promozione fatta / versione incompatibile)."""
    try:
        run = (reg or registry()).get_production(market=MARKET)
        if run is None:
            return None
        bundle = bucket_store.get_joblib(run["model_path"])
    except Exception:  # noqa: BLE001 - bucket non raggiungibile = nessun modello, non un crash del job
        logger.exception("Scorer: impossibile leggere il modello production")
        return None
    if bundle.get("sklearn_version") != sklearn.__version__ or not set(bundle.get("feature_columns", [])) <= KNOWN_COLUMNS:
        logger.warning("Scorer: modello production non compatibile (sklearn o feature cambiate): riaddestrare e ripromuovere")
        return None
    bundle["run_id"] = run["run_id"]
    return bundle
