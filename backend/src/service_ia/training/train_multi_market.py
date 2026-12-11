from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import parallel_backend
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_selection import RFE, SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.evaluation.probability_metrics import (
    champion_probability_score,
    compute_probability_metrics,
    grouped_probability_report,
    temporal_oof_probabilities,
)
from src.ml.calibration.calibration_service import (
    DEFAULT_PROBABILITY_CLIP,
    CalibrationService,
    ClippedProbabilityCalibrator,
)
from src.ml.markets.esiti_derivations import Derived1x2Binary
from src.ml.markets.profile_datasets import build_profile_dataset
from src.ml.markets.tre_esiti_models import MarketLogit3
from src.ml.serving.feature_profiles import (
    CORNERS_DIST_MARKETS,
    FEATURE_SET_CORNERS_DIST,
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_GG_WIDE,
    FEATURE_SET_GOAL_DIST,
    FEATURE_SET_LEGACY,
    LABEL_1X2_COLUMN,
    derived_outcome as derived_outcome_for,
    feature_set_extra,
    feature_set_of_run,
    resolve_feature_set,
)
from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, compare_on_same_folds
from src.ml.validation.promotion_cv import (
    PROMOTION_CV_STRATIFIED_SHUFFLE,
    resolve_promotion_cv,
    stratified_shuffle_splits,
    temporal_expanding_splits,
)
from src.service_ia.pre_processing.feature_selection import FeatureSelectionService
from src.service_ia.training.market_service.filter_market_service import FilterMarketService
from src.service_ia.training.model_paths import destination_subdir, relative_to_best_models
from src.storage import bucket_store
from src.service_ia.training.training_context import record_frame
from src.service_ia.training.utility_training.save_load import SaveLoad

logging.basicConfig(level=logging.INFO)


@dataclass
class MarketTrainResult:
    market: str
    rows: int
    status: str
    champion: Optional[str]
    best_cv_f1: Optional[float]
    selected_features: list[str]
    details: dict[str, Any]
    estimator: Optional[Any] = None


def _build_temporal_cv(
    df: pd.DataFrame, promotion_cv: Optional[str] = None
) -> Optional[list[tuple[list[int], list[int]]]]:
    """Fold di validazione per ricerca iperparametri, selezione del champion e
    gate. `promotion_cv` (default dall'impostazione/env `PROMOTION_CV`, cioe'
    "temporal"): fold espansivi per `prediction_at` (data della partita), gli
    indici sono posizioni di riga di `df` (che il chiamante ha gia' ordinato
    per data) e nessun training contiene righe non precedenti al test. Con
    "stratified_shuffle" il vecchio schema mescolato, solo per confronto."""
    if df.empty:
        return None

    if resolve_promotion_cv(promotion_cv) == PROMOTION_CV_STRATIFIED_SHUFFLE:
        if "y" not in df.columns:
            return None
        raw = stratified_shuffle_splits(df["y"].to_numpy(), n_splits=5)
        return [(tr.tolist(), te.tolist()) for tr, te in raw] or None

    if "prediction_at" not in df.columns:
        return None

    raw = temporal_expanding_splits(df["prediction_at"], n_splits=5)
    if not raw:
        return None
    return [(tr.tolist(), te.tolist()) for tr, te in raw]


def _filter_valid_splits(y: pd.Series, splits: list[tuple[list[int], list[int]]]) -> list[tuple[list[int], list[int]]]:
    valid_splits: list[tuple[list[int], list[int]]] = []
    for train_idx, valid_idx in splits:
        if len(train_idx) == 0 or len(valid_idx) == 0:
            continue
        if y.iloc[train_idx].nunique() < 2:
            continue
        if y.iloc[valid_idx].nunique() < 2:
            continue
        valid_splits.append((train_idx, valid_idx))
    return valid_splits


def _production_for_comparison(market: str) -> dict[str, Any]:
    """Modello in uso (stage production) per il confronto sugli stessi fold.
    Mai solleva: se non e' disponibile dice perche' (`reason`)."""
    try:
        from src.service_ia.training.model_paths import load_expert_estimator
        from src.service_ia.training.model_registry import ModelRegistry

        run = ModelRegistry().get_production(market=market)
        if run is None:
            return {"reason": "nessun modello in produzione per il mercato"}
        columns = list(run.get("feature_names") or [])
        if not columns:
            return {"run_id": run.get("run_id"), "reason": "la production non ha feature_names registrate"}
        return {
            "run_id": run.get("run_id"),
            "estimator": load_expert_estimator(run.get("model_path")),
            "columns": columns,
            "feature_set": feature_set_of_run(run),
            "reason": None,
        }
    except Exception as exc:  # il gate degrada a "non eseguibile", mai blocca il training
        return {"reason": f"production non caricabile: {exc}"}


def _frame_by_fixture(frame: pd.DataFrame, fixtures: Any) -> pd.DataFrame:
    """`frame` (con `id_fixture`) riallineato alle righe del candidato: vuoto
    dove quella partita non esiste nel dataset di `frame`."""
    unique = frame.drop_duplicates(subset=["id_fixture"]).set_index("id_fixture")
    return unique.reindex(pd.Index(fixtures)).reset_index(drop=True)


def _hidden_target_columns(estimator: Any) -> tuple[str, ...]:
    from src.ml.markets.corner_model.model import HIDDEN_COLUMNS as CORNER_HIDDEN, CornerDistributionClassifier
    from src.ml.markets.goal_model.model import HIDDEN_COLUMNS as GOAL_HIDDEN, GoalDistributionClassifier

    if isinstance(estimator, CornerDistributionClassifier):
        return tuple(CORNER_HIDDEN)
    if isinstance(estimator, GoalDistributionClassifier):
        return tuple(GOAL_HIDDEN)
    return ()


def _same_fold_gate_for_market(
    market: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[list[int], list[int]]],
    candidate_estimator: Any,
    cv_mode: str,
    feature_set: str = FEATURE_SET_LEGACY,
    fixtures: Optional[Any] = None,
    seasons: Optional[list[int]] = None,
    service: Optional[FilterMarketService] = None,
) -> dict[str, Any]:
    """Candidato e production riaddestrati sugli STESSI fold, confrontati
    (log loss, Brier, ECE) e col mercato senza margine dove le quote ci sono.
    Va chiamata PRIMA di salvare: il file della production potrebbe avere la
    stessa chiave del candidato e verrebbe sovrascritto.

    Se la production e' stata addestrata con un profilo di feature diverso
    da quello del candidato (`feature_set`), per lei si ricostruisce il SUO
    dataset (stessa trasformazione con cui e' stata addestrata) e si
    riallinea per partita: riaddestrata e valutata solo sulle partite per
    cui il suo dataset esiste, confronto sulle righe comuni."""
    prod = _production_for_comparison(market)
    columns = prod.get("columns")
    reason = prod.get("reason")
    estimator = prod.get("estimator")
    prod_feature_set = prod.get("feature_set", FEATURE_SET_LEGACY)
    production_X = None
    market_X = None
    need_reference = estimator is not None and prod_feature_set != feature_set
    need_market = feature_set == FEATURE_SET_GG_WIDE
    try:
        if (need_reference or need_market) and fixtures is not None:
            svc = service or FilterMarketService()
            legacy_frame = None
            if need_reference:
                reference = build_profile_dataset(svc, market, seasons, prod_feature_set)
                if reference.empty:
                    raise ValueError("dataset di riferimento della production vuoto")
                production_X = _frame_by_fixture(reference, fixtures)
                if prod_feature_set == FEATURE_SET_LEGACY:
                    legacy_frame = production_X
            if need_market:
                market_X = legacy_frame if legacy_frame is not None else _frame_by_fixture(
                    build_profile_dataset(svc, market, seasons, FEATURE_SET_LEGACY), fixtures
                )
    except Exception as exc:
        estimator, production_X, market_X, reason = None, None, None, f"dataset della production non ricostruibile: {exc}"
    frame_for_columns = production_X if production_X is not None else X
    if estimator is not None and derived_outcome_for(market, prod_feature_set):
        # Il modello in uso e' un `Derived1x2Binary`: legge il target a tre classi dalla colonna `y_1x2` di X,
        # che non e' tra le feature registrate (non e' una feature) ma serve in fit.
        columns = [c for c in columns if c != LABEL_1X2_COLUMN] + [LABEL_1X2_COLUMN]
    if estimator is not None:
        # I modelli a distribuzione (gol attesi, corner) leggono in fit i risultati veri da colonne nascoste,
        # che non sono feature registrate: senza, il confronto con una production dello stesso tipo falliva.
        columns = list(columns) + [c for c in _hidden_target_columns(estimator) if c not in columns]
        missing = [c for c in columns if c not in frame_for_columns.columns]
        if missing:
            estimator, reason = None, f"la production usa feature assenti dal dataset attuale: {missing[:5]}"
    gate_market = (
        "dc_from_1x2"
        if feature_set == FEATURE_SET_DC_FROM_1X2 or (market == "dc" and feature_set == FEATURE_SET_FROM_1X2_LOGIT)
        else market
    )
    return compare_on_same_folds(
        market=gate_market,
        X=X,
        y=y,
        splits=cv_splits,
        candidate_estimator=candidate_estimator,
        production_estimator=estimator,
        production_columns=columns if estimator is not None else None,
        production_run_id=prod.get("run_id"),
        production_unavailable_reason=reason,
        cv_mode=cv_mode,
        policy=SameFoldGatePolicy(),
        production_X=production_X,
        market_X=market_X,
    )


def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _to_serializable_dict(values: dict[str, Any]) -> dict[str, Any]:
    serializable = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            serializable[key] = value
        else:
            serializable[key] = str(value)
    return serializable


def _extract_selected_features(estimator: Any, feature_names: list[str]) -> list[str]:
    if not feature_names:
        return []

    selector = None
    if hasattr(estimator, "named_steps"):
        selector = estimator.named_steps.get("selector")

    if selector is None or not hasattr(selector, "get_support"):
        return feature_names

    try:
        support = selector.get_support()
    except Exception:
        return feature_names

    if len(support) != len(feature_names):
        return feature_names
    return [name for name, keep in zip(feature_names, support) if bool(keep)]


def _evaluate_estimator(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[list[int], list[int]]],
    market: str,
    season_series: pd.Series,
    league_series: pd.Series,
) -> tuple[dict[str, Any], float]:
    oof_frame = temporal_oof_probabilities(
        estimator=estimator,
        X=X,
        y=y,
        cv_splits=cv_splits,
    )
    if oof_frame.empty:
        raise ValueError("Nessun fold valido per calcolo metriche probabilistiche")

    p1 = oof_frame["probability"].astype(float).to_numpy()
    y_eval = oof_frame["y_true"].astype(int).to_numpy()
    probability_metrics = compute_probability_metrics(y_true=y_eval, probabilities=p1, n_bins=10)

    report_frame = pd.DataFrame(
        {
            "market": [market] * len(oof_frame),
            "season": season_series.iloc[oof_frame["index"].to_numpy()].to_numpy(),
            "league": league_series.iloc[oof_frame["index"].to_numpy()].to_numpy(),
            "y": y_eval,
            "probability": p1,
        }
    )
    grouped_report = grouped_probability_report(
        frame=report_frame,
        probability_col="probability",
        target_col="y",
        group_cols=["market", "season", "league"],
        n_bins=10,
    )

    score = champion_probability_score(
        metrics=probability_metrics,
        f1_weighted=float(f1_score(y_eval, (p1 >= 0.5).astype(int), average="weighted", zero_division=0)),
    )
    return {"probability_metrics": probability_metrics, "grouped_metrics": grouped_report}, float(score)


def _model_space(selection_method: str, feature_count: int) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    selector_logistic = FeatureSelectionService.build_selector(selection_method, feature_count)
    selector_rf = FeatureSelectionService.build_selector(selection_method, feature_count)
    selector_rf_smote = FeatureSelectionService.build_selector(selection_method, feature_count)

    selector_grid_logistic: dict[str, list[Any]] = {}
    selector_grid_rf: dict[str, list[Any]] = {}
    selector_grid_rf_smote: dict[str, list[Any]] = {}

    if isinstance(selector_logistic, SelectKBest):
        selector_grid_logistic = {
            "selector__k": sorted(set([max(1, min(feature_count, value)) for value in [10, 20, 30]]))
        }
        selector_grid_rf = {
            "selector__k": sorted(set([max(1, min(feature_count, value)) for value in [10, 20, 30]]))
        }
        selector_grid_rf_smote = {
            "selector__k": sorted(set([max(1, min(feature_count, value)) for value in [10, 20, 30]]))
        }
    elif isinstance(selector_logistic, RFE):
        selector_grid_logistic = {
            "selector__n_features_to_select": sorted(set([max(1, min(feature_count, value)) for value in [8, 12, 20]]))
        }
        selector_grid_rf = {
            "selector__n_features_to_select": sorted(set([max(1, min(feature_count, value)) for value in [8, 12, 20]]))
        }
        selector_grid_rf_smote = {
            "selector__n_features_to_select": sorted(set([max(1, min(feature_count, value)) for value in [8, 12, 20]]))
        }

    return {
        "logistic": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", selector_logistic),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=3000,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            {
                **selector_grid_logistic,
                "model__C": [0.05, 0.1, 0.5, 1.0, 2.0],
                "model__solver": ["lbfgs", "liblinear"],
            },
        ),
        "random_forest": (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", selector_rf),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            random_state=42,
                            n_jobs=-1,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            {
                **selector_grid_rf,
                # Griglia alleggerita (era n_estimators=500 fisso x max_depth
                # 4 valori x min_samples_split 3 x min_samples_leaf 3 = 36
                # combinazioni x selector_k x 5 fold): su dataset con 13+
                # stagioni storiche mandava il processo in MemoryError prima
                # di completare (nessun modello mai salvato). Ora
                # n_estimators=200 (fisso, sopra) x 2x2x2=8 combinazioni,
                # ~11x meno lavoro totale, stessa logica di selezione.
                "model__max_depth": [8, 16],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 4],
            },
        ),
        # Candidato aggiuntivo (richiesto esplicitamente dall'operatore,
        # 2026-09-08): SMOTE al posto di class_weight="balanced" per lo
        # sbilanciamento di classe. SMOTE esisteva gia' come dipendenza
        # (imbalanced-learn) ma solo nel codice legacy pre-v2
        # (src/service_ia/training/under_over/{inconsistent,consistent}/,
        # non piu' importato da nulla), mai confrontato in QUESTA pipeline.
        # Confronto controllato (scripts/analysis/test_smote_vs_class_weight.py,
        # dati reali Under/Over): aiuta in proporzione a quanto il mercato e'
        # sbilanciato - miglioramento netto su classi minoritarie sotto il
        # 15-20% (selection_score +0.016, log_loss -5%, brier -6% su
        # under_over_4_5, minoranza 13.5%), marginale o nullo su mercati
        # gia' quasi bilanciati (under_over_2_5, ~47%/53%). Per questo NON
        # sostituisce "random_forest" (class_weight="balanced"): e' un
        # candidato IN PIU' che compete sullo stesso selection_score - vince
        # solo dove aiuta davvero, invece di essere imposto ovunque.
        # `imblearn.pipeline.Pipeline` (non quella sklearn usata sopra)
        # applica SMOTE SOLO durante il fit del training fold di ciascun
        # fold - MAI al validation fold - stessa garanzia anti-leakage gia'
        # rispettata altrove nel progetto.
        "random_forest_smote": (
            ImbPipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", selector_rf_smote),
                    ("smote", SMOTE(random_state=42)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            random_state=42,
                            n_jobs=-1,
                            class_weight=None,
                        ),
                    ),
                ]
            ),
            {
                **selector_grid_rf_smote,
                "model__max_depth": [8, 16],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 4],
            },
        ),
    }


@dataclass
class ModelSearchResult:
    """Esito della ricerca modello (grid search + ensemble + champion
    selection) su UN (X, y, cv_splits) - indipendente da come X/y sono stati
    costruiti, cosi' riusabile anche fuori da `train_market()` (es. per
    Corners/Cards a linea configurabile, MARKET-05/06, 2026-09-12: stessa
    identica ricerca, un'istanza per linea, sullo stesso frame condiviso)."""

    champion_name: str
    champion_estimator: Any
    model_results: dict[str, dict[str, Any]]
    fitted_estimators: dict[str, Any]


def _select_champion_via_model_search(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[list[int], list[int]]],
    market: str,
    season_series: pd.Series,
    league_series: pd.Series,
    selection_method: str = "kbest",
    search_strategy: str = "grid",
    random_search_iter: int = 10,
    derived_1x2_outcome: Optional[str] = None,
    include_stacking: bool = True,
    market_logit_only: bool = False,
) -> ModelSearchResult:
    """Grid (o randomized) search su `_model_space` (logistic/random_forest/
    random_forest_smote) + ensemble (voting/stacking) sui 2 migliori
    candidati + selezione del champion per `selection_score` - ESTRATTO
    (2026-09-12, comportamento INVARIATO col default `search_strategy="grid"`)
    da `train_market()`, che ora la richiama qui sotto. Nessuna logica
    cambiata per i mercati esistenti: stesso `_model_space`, stesso
    `GridSearchCV`, stesso criterio di ranking.

    `search_strategy="random"` (2026-09-12, "forse e' meglio usare una
    random search per il momento" - richiesto dall'operatore dopo aver
    scoperto il costo enorme della grid search completa su Corners/Cards,
    68 minuti solo per la suite di test su dati sintetici): campiona
    `random_search_iter` combinazioni invece di valutarle tutte
    esaustivamente - stessa `_model_space`/stesso `cv_splits`/stesso
    criterio di ranking, cambia SOLO quante combinazioni vengono provate.
    `random_state=42` per riproducibilita' (stesso principio gia' seguito
    ovunque nel progetto).

    `derived_1x2_outcome` (es. "1x", profilo `dc_from_1x2_v1`): ogni modello
    dello spazio e' avvolto in `Derived1x2Binary`, che si addestra sul target
    a tre classi contenuto nella colonna `y_1x2` di X (ignorando `y`) e
    restituisce la probabilita' binaria derivata (P(1)+P(X)). Lo stacking con
    `passthrough=True` riceverebbe `y_1x2` come feature (il target): con
    questo profilo e' escluso, e `include_stacking=False` lo esclude anche
    altrove (default True: comportamento storico).

    `market_logit_only` (profilo `from_1x2_logit_v1`, richiede `derived_1x2_outcome`): lo spazio dei
    modelli e' il solo `MarketLogit3` (logistica multinomiale sui logit delle probabilita' 1X2 di
    mercato), senza griglie ne' ensemble: nessun iperparametro da cercare, ricetta misurata nel
    banco di prova `esiti_tre_esiti_benchmark.py`."""
    scorer = make_scorer(f1_score, average="weighted", zero_division=0)
    model_results: dict[str, dict[str, Any]] = {}
    fitted_estimators: dict[str, Any] = {}
    if derived_1x2_outcome:
        include_stacking = False

    space = _model_space(selection_method=selection_method, feature_count=X.shape[1])
    if derived_1x2_outcome:
        space = {
            name: (
                Derived1x2Binary(pipe, label_column=LABEL_1X2_COLUMN, outcome=derived_1x2_outcome),
                # `liblinear` non supporta il multiclasse (qui il target e' a tre classi).
                {
                    f"estimator__{key}": [v for v in values if v != "liblinear"] if key == "model__solver" else values
                    for key, values in grid.items()
                },
            )
            for name, (pipe, grid) in space.items()
        }

    if market_logit_only:
        if not derived_1x2_outcome:
            raise ValueError("market_logit_only richiede derived_1x2_outcome")
        space = {
            "market_logit": (
                Derived1x2Binary(MarketLogit3(), label_column=LABEL_1X2_COLUMN, outcome=derived_1x2_outcome),
                {},
            )
        }

    for model_name, (pipeline, grid) in space.items():
        if search_strategy == "random":
            n_candidates = 1
            for values in grid.values():
                n_candidates *= len(values)
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=grid,
                n_iter=min(random_search_iter, n_candidates),
                random_state=42,
                scoring=scorer,
                cv=cv_splits,
                n_jobs=-1,
                verbose=0,
            )
        else:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring=scorer,
                cv=cv_splits,
                n_jobs=-1,
                verbose=0,
            )
        # backend "threading" (non il default "loky" a processi): evita di
        # nidificare due livelli di parallelismo a PROCESSI separati
        # (GridSearchCV + RandomForestClassifier, entrambi n_jobs=-1), che
        # su dataset ampi (13+ stagioni storiche) satura CPU/memoria della
        # macchina fino a far uccidere il processo (OOM/SIGKILL esterno).
        # Stesso fix gia' applicato in src/ml/markets/market_1x2.py.
        with parallel_backend("threading", n_jobs=-1):
            search.fit(X, y)
        best_estimator = search.best_estimator_
        fitted_estimators[model_name] = best_estimator

        prob_report, ranking_score = _evaluate_estimator(
            estimator=best_estimator,
            X=X,
            y=y,
            cv_splits=cv_splits,
            market=market,
            season_series=season_series,
            league_series=league_series,
        )
        model_results[model_name] = {
            "best_cv_f1": _safe_float(search.best_score_),
            "selection_score": ranking_score,
            "best_params": _to_serializable_dict(search.best_params_),
            **prob_report,
        }

    # 2) Ensemble (voting + stacking) costruiti sui 2 migliori modelli base
    ranked = sorted(model_results.items(), key=lambda kv: kv[1].get("selection_score", -1.0), reverse=True)
    top_names = [name for name, _ in ranked[:2]]

    if len(top_names) >= 2:
        est_a = fitted_estimators[top_names[0]]
        est_b = fitted_estimators[top_names[1]]

        voting = VotingClassifier(
            estimators=[(top_names[0], est_a), (top_names[1], est_b)],
            voting="soft",
            n_jobs=-1,
        )
        with parallel_backend("threading", n_jobs=-1):
            voting_score = cross_val_score(voting, X, y, scoring=scorer, cv=cv_splits, n_jobs=-1).mean()
            voting.fit(X, y)
        voting_prob_report, voting_ranking_score = _evaluate_estimator(
            estimator=voting,
            X=X,
            y=y,
            cv_splits=cv_splits,
            market=market,
            season_series=season_series,
            league_series=league_series,
        )

        model_results["voting"] = {
            "best_cv_f1": _safe_float(voting_score),
            "selection_score": voting_ranking_score,
            "best_params": {"base_models": top_names},
            **voting_prob_report,
        }
        fitted_estimators["voting"] = voting

        if not include_stacking:
            champion_name, champion_payload = max(model_results.items(), key=lambda kv: kv[1].get("selection_score", -1.0))
            return ModelSearchResult(
                champion_name=champion_name,
                champion_estimator=fitted_estimators[champion_name],
                model_results=model_results,
                fitted_estimators=fitted_estimators,
            )

        final_estimator = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        stacking = StackingClassifier(
            estimators=[(top_names[0], est_a), (top_names[1], est_b)],
            final_estimator=final_estimator,
            stack_method="predict_proba",
            passthrough=True,
            n_jobs=-1,
            # cv intero (non `cv_splits`, il walk-forward esterno): l'interno
            # di StackingClassifier rigenera le meta-feature OOF con questo cv
            # su QUALSIASI X gli venga passato in fit() - qui sotto sia
            # l'intero X, sia sottoinsiemi piu' piccoli (cross_val_score con
            # cv=cv_splits chiama stacking.fit() su ogni train_idx, e
            # temporal_oof_probabilities/CalibrationService fanno lo stesso
            # per ciascun fold). `cv_splits` referenzia posizioni del dataset
            # COMPLETO: riusato come cv interno su un sottoinsieme piu'
            # piccolo produce split che non partizionano piu' i dati passati
            # ("cross_val_predict only works for partitions", ValueError
            # sistematico - MAI stato eseguito con successo finora).
            cv=5,
        )
        with parallel_backend("threading", n_jobs=-1):
            stacking_score = cross_val_score(stacking, X, y, scoring=scorer, cv=cv_splits, n_jobs=-1).mean()
            stacking.fit(X, y)
        stacking_prob_report, stacking_ranking_score = _evaluate_estimator(
            estimator=stacking,
            X=X,
            y=y,
            cv_splits=cv_splits,
            market=market,
            season_series=season_series,
            league_series=league_series,
        )

        model_results["stacking"] = {
            "best_cv_f1": _safe_float(stacking_score),
            "selection_score": stacking_ranking_score,
            "best_params": {"base_models": top_names, "passthrough": True},
            **stacking_prob_report,
        }
        fitted_estimators["stacking"] = stacking

    # 3) Champion selection
    champion_name, champion_payload = max(model_results.items(), key=lambda kv: kv[1].get("selection_score", -1.0))
    return ModelSearchResult(
        champion_name=champion_name,
        champion_estimator=fitted_estimators[champion_name],
        model_results=model_results,
        fitted_estimators=fitted_estimators,
    )


def train_market(
    market: str,
    seasons: Optional[list[int]] = None,
    selection_method: str = "kbest",
    save_model: bool = True,
    feature_columns: Optional[list[str]] = None,
    search_strategy: str = "grid",
    random_search_iter: int = 10,
    feature_set: Optional[str] = None,
    prob_clip: Optional[float] = None,
    include_stacking: bool = True,
) -> MarketTrainResult:
    """`feature_set` (2026-12-07, agente calcio-integrazione): profilo di
    feature con cui il mercato e' addestrato, vedi
    `src/ml/serving/feature_profiles.py`. `None` = profilo di default del
    mercato (goal_no_goal: dataset largo; h2h e dc, dal 2026-12-08: derivati da una logistica multinomiale
    sui logit del 1X2 di mercato, `from_1x2_logit_v1`, `dc_from_1x2_v1` resta richiedibile; gli altri legacy, under_over_3_5 con xG vuoto solo su richiesta); `"legacy"` riesegue
    l'impostazione precedente (per confronto). Il profilo e' salvato nel
    registry (`extra["feature_set"]`) ed e' quello che il serving usa per
    ricostruire le feature del modello.

    `prob_clip`: limite [clip, 1-clip] delle probabilita' calibrate
    (default `DEFAULT_PROBABILITY_CLIP` = 0,02; 0 = nessun limite, come i
    modelli precedenti).

    `feature_columns` (2026-09-13) restringe il training a un sottoinsieme
    ESPLICITO di colonne, invece di partire da tutte quelle che il builder
    produce.

    Serve dopo la misura su Under/Over 1.5: un set ragionato di 33 colonne
    (quote non ridondanti + tiri + disciplina) batte le 60 complete su AUC,
    log-loss e Brier, perche' possesso/xG/corner aggiungevano rumore. Il
    selettore dentro la grid (`selector__k`) continua a lavorare, ma su un
    bacino gia' ripulito invece che su tutto.

    `search_strategy="random"` (stesso di `_select_champion_via_model_search`):
    RandomizedSearchCV su logistic / random_forest / random_forest_smote, poi
    voting e stacking sui 2 migliori. Il default resta `"grid"` cosi' il job
    notturno non cambia comportamento.

    `None` (default) lascia il comportamento storico: tutte le colonne non
    meta finiscono nel bacino di partenza.
    """
    service = FilterMarketService()
    # Un elenco esplicito di colonne (`feature_columns`, gli script di promozione
    # manuale) si riferisce al dataset di sempre: senza un profilo esplicito
    # resta `legacy`, cosi' quegli script continuano a funzionare.
    resolved_feature_set = resolve_feature_set(
        market, feature_set if feature_set is not None else (FEATURE_SET_LEGACY if feature_columns else None)
    )
    if resolved_feature_set == FEATURE_SET_GOAL_DIST:
        # Modello sui gol attesi (Poisson/Dixon-Coles): niente ricerca di iperparametri ne' calibrazione.
        from src.ml.markets.goal_model.training import train_goal_dist_market

        return train_goal_dist_market(market, seasons=seasons, save_model=save_model)
    if resolved_feature_set == FEATURE_SET_CORNERS_DIST:
        # Modello corner a distribuzione (NB + copula di Frank): come goal_dist, niente ricerca ne' calibrazione.
        from src.ml.markets.corner_model.training import train_corners_dist_market

        return train_corners_dist_market(market, seasons=seasons, save_model=save_model)
    derived_outcome = derived_outcome_for(market, resolved_feature_set)
    clip = DEFAULT_PROBABILITY_CLIP if prob_clip is None else float(prob_clip)
    df = build_profile_dataset(service, market, seasons, resolved_feature_set)

    if df.empty:
        return MarketTrainResult(
            market=market,
            rows=0,
            status="skipped_no_data",
            champion=None,
            best_cv_f1=None,
            selected_features=[],
            details={},
        )

    if "prediction_at" in df.columns:
        df["prediction_at"] = pd.to_datetime(df["prediction_at"], utc=True, errors="coerce")
        df = df.dropna(subset=["prediction_at"]).sort_values(by=["prediction_at", "id_fixture"]).reset_index(drop=True)
    else:
        df = df.sort_values(by=["season", "id_fixture"]).reset_index(drop=True)
    record_frame(df)

    y = df["y"].astype(int)
    season_series = df["season"] if "season" in df.columns else pd.Series([None] * len(df))
    league_series = df["league"] if "league" in df.columns else pd.Series([None] * len(df))
    fixtures = df["id_fixture"].to_numpy() if "id_fixture" in df.columns else None
    X = df.drop(columns=["y", "market"], errors="ignore")
    X = X.drop(columns=["id_fixture", "season", "league", "prediction_at"], errors="ignore")

    if feature_columns:
        mancanti = [colonna for colonna in feature_columns if colonna not in X.columns]
        if mancanti:
            # Meglio fallire subito che addestrare in silenzio su meno
            # colonne del previsto: un nome sbagliato qui produrrebbe un
            # modello diverso da quello misurato, senza alcun segnale.
            raise ValueError(f"Colonne richieste assenti dal dataset di {market}: {mancanti}")
        X = X[list(feature_columns) + ([LABEL_1X2_COLUMN] if derived_outcome else [])]

    # `y_1x2` e' il target a tre classi del profilo dc: sta in X solo perche'
    # `Derived1x2Binary` lo legge in fit; non e' una feature e non va ne'
    # registrata ne' attesa in previsione.
    feature_names = [c for c in X.columns if c != LABEL_1X2_COLUMN]

    if X.empty:
        return MarketTrainResult(
            market=market,
            rows=len(df),
            status="skipped_no_feature_columns",
            champion=None,
            best_cv_f1=None,
            selected_features=[],
            details={"reason": "all feature columns removed"},
        )

    raw_splits = _build_temporal_cv(df, promotion_cv=resolve_promotion_cv())
    if raw_splits is None:
        return MarketTrainResult(
            market=market,
            rows=len(df),
            status="skipped_insufficient_rows_for_temporal_cv",
            champion=None,
            best_cv_f1=None,
            selected_features=[],
            details={"classes": y.value_counts().to_dict(), "reason": "no temporal splits"},
        )

    cv_splits = _filter_valid_splits(y=y, splits=raw_splits)
    if len(cv_splits) < 2:
        return MarketTrainResult(
            market=market,
            rows=len(df),
            status="skipped_invalid_temporal_folds",
            champion=None,
            best_cv_f1=None,
            selected_features=[],
            details={"classes": y.value_counts().to_dict(), "reason": "temporal folds with single-class train/valid"},
        )

    search_result = _select_champion_via_model_search(
        X=X,
        y=y,
        cv_splits=cv_splits,
        market=market,
        season_series=season_series,
        league_series=league_series,
        selection_method=selection_method,
        search_strategy=search_strategy,
        random_search_iter=random_search_iter,
        derived_1x2_outcome=derived_outcome,
        include_stacking=include_stacking,
        market_logit_only=resolved_feature_set == FEATURE_SET_FROM_1X2_LOGIT,
    )
    model_results = search_result.model_results
    champion_name = search_result.champion_name
    champion_payload = model_results[champion_name]
    champion = search_result.champion_estimator
    champion_selected_features = _extract_selected_features(estimator=champion, feature_names=feature_names)
    champion_estimator = champion
    calibration_payload: dict[str, Any] = {
        "enabled": False,
        "method": None,
        "pre_metrics": None,
        "post_metrics": None,
        "sample_size": len(df),
        "calibrator_path": None,
        "prob_clip": clip,
    }

    if resolved_feature_set == FEATURE_SET_FROM_1X2_LOGIT:
        # `MarketLogit3` e' una logistica multinomiale: le sue probabilita' sono gia' calibrate per costruzione.
        # Rifittarle con isotonica a cv=3 (fold non temporali) le peggiora (h2h, stesso confronto del 2026-12-08: log
        # loss -0,0038 invece di -0,0049 ed ECE +0,007 invece di +0,002 contro il modello attuale): nessun calibratore,
        # solo il limite [clip, 1-clip] come per gli altri mercati.
        calibration_payload.update({"method": "nessuna", "reason": "logistica multinomiale gia' calibrata"})
        champion_estimator = ClippedProbabilityCalibrator.from_fitted(champion, clip=clip) if clip > 0.0 else champion
    else:
        try:
            calibration_result = CalibrationService.calibrate_estimator(
                estimator=champion,
                X=X,
                y=y,
                cv_splits=cv_splits,
                prob_clip=clip,
            )
            champion_estimator = calibration_result.calibrator
            calibration_payload.update(
                {
                    "enabled": True,
                    "method": calibration_result.method,
                    "sample_size": calibration_result.sample_size,
                    "positives": calibration_result.positives,
                    "negatives": calibration_result.negatives,
                    "pre_metrics": calibration_result.pre_metrics,
                    "post_metrics": calibration_result.post_metrics,
                    "post_metrics_clipped": calibration_result.post_metrics_clipped,
                }
            )
        except Exception as calibration_exc:
            calibration_payload.update({"error": str(calibration_exc)})

    promotion_cv_mode = resolve_promotion_cv()
    same_fold_gate: Optional[dict[str, Any]] = None
    if save_model:
        try:
            same_fold_gate = _same_fold_gate_for_market(
                market=market,
                X=X,
                y=y,
                cv_splits=cv_splits,
                candidate_estimator=champion_estimator,
                cv_mode=promotion_cv_mode,
                feature_set=resolved_feature_set,
                fixtures=fixtures,
                seasons=seasons,
                service=service,
            )
        except Exception as gate_exc:
            logging.exception("Confronto sugli stessi fold non eseguito per %s", market)
            same_fold_gate = {"cv": promotion_cv_mode, "passed": None, "reasons": [f"errore: {gate_exc}"]}

    if save_model:
        champion_prob_metrics = champion_payload.get("probability_metrics") or {}
        sotto = destination_subdir(market)
        nome_modello, nome_calibratore = f"{market}_champion", f"{market}_champion_calibrator"
        if _model_key_protected(market, sotto, nome_modello, resolved_feature_set):
            # Il file con la chiave fissa e' quello di un modello che il
            # serving o un rollback possono ancora usare (production/champion)
            # o e' stato addestrato con un altro profilo di feature: scriverci
            # sopra darebbe un modello nuovo servito con i metadati vecchi.
            suffisso = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            nome_modello, nome_calibratore = f"{nome_modello}_{suffisso}", f"{nome_calibratore}_{suffisso}"
            logging.info("Chiave modello protetta per %s: salvo come %s", market, nome_modello)
        relativo_modello = os.path.join(sotto, nome_modello) if sotto else nome_modello
        relativo_calibratore = os.path.join(sotto, nome_calibratore) if sotto else nome_calibratore
        if calibration_payload.get("enabled"):
            calibrator_key = f"best_models/{relativo_calibratore.replace(os.sep, '/')}.pkl"
            bucket_store.put_joblib(calibrator_key, champion_estimator)
            calibration_payload["calibrator_path"] = calibrator_key

        saver = SaveLoad(
            save_pkl=True,
            filename=relativo_modello,
            market_name=market,
            feature_names=feature_names,
            metrics={
                "selection_metric": "composite_probability_score",
                "selection_score": champion_payload.get("selection_score"),
                "best_cv_f1": champion_payload["best_cv_f1"],
                "log_loss": champion_prob_metrics.get("log_loss"),
                "brier": champion_prob_metrics.get("brier"),
                "ece": champion_prob_metrics.get("ece"),
                "auc": champion_prob_metrics.get("auc"),
                "calibration_enabled": calibration_payload.get("enabled"),
                "calibration_method": calibration_payload.get("method"),
                "pre_calibration_log_loss": ((calibration_payload.get("pre_metrics") or {}).get("log_loss") if calibration_payload.get("pre_metrics") else None),
                "post_calibration_log_loss": ((calibration_payload.get("post_metrics") or {}).get("log_loss") if calibration_payload.get("post_metrics") else None),
                "pre_calibration_brier": ((calibration_payload.get("pre_metrics") or {}).get("brier") if calibration_payload.get("pre_metrics") else None),
                "post_calibration_brier": ((calibration_payload.get("post_metrics") or {}).get("brier") if calibration_payload.get("post_metrics") else None),
                "post_calibration_log_loss_clipped": (calibration_payload.get("post_metrics_clipped") or {}).get("log_loss"),
                "post_calibration_brier_clipped": (calibration_payload.get("post_metrics_clipped") or {}).get("brier"),
                "prob_clip": clip,
                "feature_set": resolved_feature_set,
                "model_family": champion_name,
                "promotion_cv": promotion_cv_mode,
                "same_fold_gate": same_fold_gate,
                # stesso formato di marcatori e gialli: confusion matrix, accuracy e report per classe
                "classification": ((same_fold_gate or {}).get("candidate") or {}).get("classification"),
                "rows": len(df),
                "selected_features_count": len(champion_selected_features),
            },
            registry_enabled=True,
        )
        saver.save_model(
            estimator=champion_estimator,
            model_name=champion_name,
            params=champion_payload.get("best_params"),
            extra={
                "selected_features": champion_selected_features,
                "selection_method": selection_method,
                "selection_in_pipeline": True,
                "grouped_metrics": champion_payload.get("grouped_metrics", []),
                "calibration": calibration_payload,
                **feature_set_extra(resolved_feature_set),
            },
        )

    return MarketTrainResult(
        market=market,
        rows=len(df),
        status="trained",
        champion=champion_name,
        best_cv_f1=champion_payload["best_cv_f1"],
        selected_features=champion_selected_features,
        details={
            "cv_strategy": "expanding_window" if promotion_cv_mode == "temporal" else promotion_cv_mode,
            "promotion_cv": promotion_cv_mode,
            "same_fold_gate": same_fold_gate,
            "cv_folds": len(cv_splits),
            "selection_method": selection_method,
            "selection_in_pipeline": True,
            "selection_metric": "composite_probability_score",
            "champion_selection_score": champion_payload.get("selection_score"),
            "search_strategy": search_strategy,
            "random_search_iter": random_search_iter if search_strategy == "random" else None,
            "input_features": len(feature_names),
            "selected_features": len(champion_selected_features),
            "calibration": calibration_payload,
            "feature_set": resolved_feature_set,
            "models": model_results,
        },
        estimator=champion_estimator,
    )


DEFAULT_MARKETS = ["h2h", "under_over_2_5", "goal_no_goal", "corners", "cards", "dc"]


def _model_key_protected(market: str, subdir: str, model_name: str, feature_set: str) -> bool:
    """True se scrivere `<subdir>/<model_name>.pkl` sovrascriverebbe un file
    ancora in uso: referenziato da un run in stage production/champion
    (servito oggi o bersaglio di un rollback) oppure da un run addestrato con
    un profilo di feature diverso da `feature_set`. I run solo `candidate`
    con lo stesso profilo restano sovrascrivibili, come sempre (nessuna
    crescita del bucket quando non serve). Mai solleva: se il registry non e'
    leggibile restituisce True (meglio un file in piu' che uno distrutto)."""
    from src.service_ia.training.training_context import unique_model_keys

    if unique_model_keys():
        return True
    target = f"{subdir}/{model_name}.pkl" if subdir else f"{model_name}.pkl"
    target = target.replace("\\", "/")
    try:
        from src.service_ia.training.model_registry import ModelRegistry

        for run in ModelRegistry().tail(limit=1000, market=market):
            if relative_to_best_models(str(run.get("model_path") or "")) != target:
                continue
            stage = str(run.get("current_stage") or run.get("stage") or "candidate").lower()
            if stage in ("production", "champion"):
                return True
            try:
                if feature_set_of_run(run) != feature_set:
                    return True
            except ValueError:
                return True
        return False
    except Exception:
        logging.exception("Registry non leggibile: chiave modello trattata come protetta (%s)", market)
        return True


def markets_in_production(candidates: list[str]) -> list[str]:
    """Quelli tra `candidates` che hanno un modello in `production` nel registro."""
    from src.service_ia.training.model_registry import ModelRegistry

    registry = ModelRegistry()
    return [m for m in candidates if registry.get_production(market=m) is not None]


# Mercati nuovi approvati dall'operatore (2026-12-10: corner `corners_dist_v1`). Il retrain automatico e
# "Esegui ora" li addestrano finche' non hanno un modello in production: il primo training parte cosi' dal
# pannello, senza chiamate a mano. Una volta promossi escono da qui (come gli altri mercati a linea).
BOOTSTRAP_MARKETS = list(CORNERS_DIST_MARKETS)


def markets_to_bootstrap() -> list[str]:
    """Quelli di `BOOTSTRAP_MARKETS` ancora senza un modello in `production`."""
    from src.service_ia.training.model_registry import ModelRegistry

    registry = ModelRegistry()
    return [m for m in BOOTSTRAP_MARKETS if registry.get_production(market=m) is None]


def train_all_markets(
    markets: Optional[list[str]] = None,
    seasons: Optional[list[int]] = None,
    selection_method: str = "kbest",
    save_model: bool = True,
) -> list[MarketTrainResult]:
    """Senza `markets` (retrain schedulato / "Esegui ora") riaddestra SOLO i mercati che hanno gia' un
    modello in produzione: un retrain automatico non deve creare candidati per mercati ritirati o mai
    promossi (decisione del 2026-10-14), piu' i mercati nuovi approvati ancora da promuovere
    (`BOOTSTRAP_MARKETS`). Per addestrare un altro mercato si passa `markets` esplicito."""
    if not markets:
        markets = markets_in_production(DEFAULT_MARKETS) + markets_to_bootstrap()
        logging.info("Retrain dei mercati in produzione e da avviare: %s", markets)

    results = []
    for market in markets:
        try:
            result = train_market(
                market=market,
                seasons=seasons,
                selection_method=selection_method,
                save_model=save_model,
            )
            logging.info("Market %s -> %s", market, result.status)
            results.append(result)
        except Exception as exc:
            logging.exception("Errore training mercato %s", market)
            results.append(
                MarketTrainResult(
                    market=market,
                    rows=0,
                    status="failed",
                    champion=None,
                    best_cv_f1=None,
                    selected_features=[],
                    details={"error": str(exc)},
                )
            )

    serializable_results = [
        {
            "market": r.market,
            "rows": r.rows,
            "status": r.status,
            "champion": r.champion,
            "best_cv_f1": r.best_cv_f1,
            "selected_features": r.selected_features,
            "details": r.details,
        }
        for r in results
    ]
    bucket_store.put_json("best_models/training_summary.json", serializable_results)

    return results


if __name__ == "__main__":
    train_results = train_all_markets()
    for train_result in train_results:
        print(train_result)














