"""Multigol e Risultato esatto dalla stessa matrice dei punteggi (nessun modello in piu').

Non esistono quote a DB per questi mercati: il riferimento e' la frequenza storica
(sul training di ogni fold). Un mercato "ha senso" se batte quella frequenza sugli
stessi fold temporali: log loss (e Brier) migliori, ECE contenuta.

- Multigol: ogni intervallo (1-2, 1-3, 2-3, 2-4, 3-5 gol totali) e' un evento binario
  P(lo <= totale <= hi); le probabilita' NON sommano a 1 (intervalli sovrapposti).
- Risultato esatto: classi mutuamente esclusive = i punteggi piu' frequenti + "altro"
  (somma 1 per costruzione).
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from src.ml.evaluation.probability_metrics import compute_probability_metrics
from src.ml.markets.goal_model import distribution as dist
from src.ml.markets.goal_model.model import GOALS_AWAY_COL, GOALS_HOME_COL, GoalDistributionClassifier
from src.service_ia.training.training_context import record_frame

MULTIGOL_MARKET = "multigol"
EXACT_SCORE_MARKET = "risultato_esatto"
# Un mercato derivato "ha senso" se batte la frequenza storica di almeno questo log loss (stessi fold).
MIN_LOG_LOSS_GAIN = -0.003

# Altri mercati dalla stessa matrice, valutati il 2026-12-09 sugli stessi fold di U/O 2,5 (8.062 partite):
# tutti battono la frequenza storica (IC95 del delta log loss sotto zero, 5 fold su 5). Da solo X + Over 2,5
# non la batte, ma resta nella combo 1X2 + U/O perche' le sei uscite devono sommare a 1.
TEAM_GOAL_LINES = (0.5, 1.5, 2.5)


def goal_matrix_markets(mat: np.ndarray) -> dict[str, dict[str, float]]:
    """Probabilita' dei mercati ricavati da UNA matrice dei punteggi (righe = gol casa, colonne = gol trasferta).

    - `team_goals_{home,away}_{0_5,1_5,2_5}`: OVER/UNDER sui gol di una squadra;
    - `handicap_home_1` / `handicap_away_1`: handicap europeo -1 (vince con 2+, vince di 1, altrimenti);
    - `combo_1x2_ou_2_5`: esito finale + Under/Over 2,5 (sei uscite, somma 1);
    - `combo_gg_ou_2_5`: Goal/No Goal + Under/Over 2,5 (quattro uscite, somma 1)."""
    g = mat.shape[0]
    i, j = np.indices((g, g))
    diff, over = i - j, (i + j) >= 3
    both = (i >= 1) & (j >= 1)

    def p(mask: np.ndarray) -> float:
        return float(mat[mask].sum())

    out: dict[str, dict[str, float]] = {}
    for line in TEAM_GOAL_LINES:
        suffix = f"{line:.1f}".replace(".", "_")
        for side, goals in (("home", i), ("away", j)):
            p_over = p(goals > line)
            out[f"team_goals_{side}_{suffix}"] = {"OVER": p_over, "UNDER": 1.0 - p_over}
    out["handicap_home_1"] = {"HOME_2PLUS": p(diff >= 2), "HOME_1": p(diff == 1), "NOT_HOME": p(diff <= 0)}
    out["handicap_away_1"] = {"AWAY_2PLUS": p(diff <= -2), "AWAY_1": p(diff == -1), "NOT_AWAY": p(diff >= 0)}
    results = (("1", diff > 0), ("X", diff == 0), ("2", diff < 0))
    out["combo_1x2_ou_2_5"] = {
        f"{name}_{side}": p(res & (over if side == "OVER" else ~over)) for name, res in results for side in ("OVER", "UNDER")
    }
    out["combo_gg_ou_2_5"] = {
        f"{name}_{side}": p(gg & (over if side == "OVER" else ~over))
        for name, gg in (("GOAL", both), ("NOGOAL", ~both)) for side in ("OVER", "UNDER")
    }
    return out


class GoalMatrixMarketModel(BaseEstimator):
    """Modello servibile: incapsula il modello sui gol e restituisce le probabilita' del mercato.

    `kind="multigol"`: colonne = intervalli (`classes_`, eventi binari indipendenti tra loro);
    `kind="exact_score"`: colonne = punteggi + "altro" (somma 1)."""

    def __init__(self, goal_model: Optional[GoalDistributionClassifier] = None, kind: str = "exact_score"):
        self.goal_model = goal_model
        self.kind = kind

    @property
    def classes_(self) -> list[str]:
        if self.kind == "multigol":
            return [dist.multigol_label(lo, hi) for lo, hi in dist.MULTIGOL_RANGES]
        if self.kind == "exact_score":
            return [dist.exact_score_label(h, a) for h, a in dist.EXACT_SCORES] + [dist.OTHER_LABEL]
        raise ValueError(f"kind sconosciuto: {self.kind!r}")

    def fit(self, X: pd.DataFrame, y=None):
        self.goal_model_ = clone(self.goal_model).fit(X)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        mat = self.goal_model_.predict_matrix(X)
        probs = dist.multigol_probabilities(mat) if self.kind == "multigol" else dist.exact_score_probabilities(mat)
        return np.column_stack([probs[label] for label in self.classes_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.classes_)[np.argmax(self.predict_proba(X), axis=1)]


def predict_goal_markets(goal_model: GoalDistributionClassifier, X: pd.DataFrame) -> dict[str, Any]:
    """Tutti i mercati di una (o piu') partite dalla stessa matrice: pronto per dashboard/snapshot."""
    mat = goal_model.predict_matrix(X)
    lam_h, lam_a = goal_model.predict_lambdas(X)
    return {
        "expected_goals": {"home": lam_h, "away": lam_a},
        "goal_no_goal": dist.p_btts(mat),
        "over": {str(k): v for k, v in dist.over_lines(mat).items()},
        "multigol": dist.multigol_probabilities(mat),
        "risultato_esatto": dist.exact_score_probabilities(mat),
        "1x2": dist.p_1x2(mat),
    }


def multigol_targets(goals_home, goals_away, ranges: Sequence[tuple[int, int]] = dist.MULTIGOL_RANGES) -> pd.DataFrame:
    total = np.asarray(goals_home).astype(int) + np.asarray(goals_away).astype(int)
    return pd.DataFrame({dist.multigol_label(lo, hi): ((total >= lo) & (total <= hi)).astype(int) for lo, hi in ranges})


def multiclass_metrics(y_idx: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Log loss e Brier multiclasse (Brier = somma sulle classi dello scarto quadratico, media sulle righe)."""
    n, k = probs.shape
    p = np.clip(probs, 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), y_idx] = 1.0
    return {
        "log_loss": float(-np.log(p[np.arange(n), y_idx]).mean()),
        "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "accuracy": float((p.argmax(axis=1) == y_idx).mean()),
    }


def evaluate_derived_markets(
    frame: pd.DataFrame,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    goal_model: GoalDistributionClassifier,
) -> dict[str, Any]:
    """Sugli stessi fold: modello (stessa matrice) contro la frequenza storica del training."""
    gh, ga = frame[GOALS_HOME_COL].to_numpy(), frame[GOALS_AWAY_COL].to_numpy()
    mg_y = multigol_targets(gh, ga)
    ex_y = dist.exact_score_target(gh, ga)
    n_classes = len(dist.EXACT_SCORES) + 1
    mg_rows: dict[str, list[pd.DataFrame]] = {c: [] for c in mg_y.columns}
    ex_p, ex_b, ex_t = [], [], []
    for train, test in splits:
        tr, te = list(train), list(test)
        model = clone(goal_model).fit(frame.iloc[tr])
        mat = model.predict_matrix(frame.iloc[te])
        for lo, hi in dist.MULTIGOL_RANGES:
            label = dist.multigol_label(lo, hi)
            base = float(mg_y[label].iloc[tr].mean())
            mg_rows[label].append(pd.DataFrame({
                "p": dist.p_total_between(mat, lo, hi), "base": base, "y": mg_y[label].iloc[te].to_numpy()}))
        probs = dist.exact_score_probabilities(mat)
        ex_p.append(np.column_stack([probs[dist.exact_score_label(h, a)] for h, a in dist.EXACT_SCORES] + [probs[dist.OTHER_LABEL]]))
        freq = np.bincount(ex_y[tr], minlength=n_classes) / max(1, len(tr))
        ex_b.append(np.tile(freq, (len(te), 1)))
        ex_t.append(ex_y[te])
    out: dict[str, Any] = {"multigol": {}, "risultato_esatto": {}}
    for label, parts in mg_rows.items():
        d = pd.concat(parts)
        m = compute_probability_metrics(d["y"].to_numpy(), d["p"].to_numpy(), n_bins=10)
        b = compute_probability_metrics(d["y"].to_numpy(), d["base"].to_numpy(), n_bins=10)
        pick = lambda r: {k: float(r[k]) for k in ("log_loss", "brier", "ece", "auc")}  # noqa: E731
        out["multigol"][label] = {"rows": int(len(d)), "base_rate": float(d["y"].mean()), "modello": pick(m), "frequenza": pick(b),
                                  "delta_log_loss": float(m["log_loss"] - b["log_loss"])}
        out["multigol"][label]["ha_senso"] = bool(out["multigol"][label]["delta_log_loss"] <= MIN_LOG_LOSS_GAIN)
    y_all, p_all, b_all = np.concatenate(ex_t), np.vstack(ex_p), np.vstack(ex_b)
    out["risultato_esatto"] = {
        "rows": int(len(y_all)), "classi": n_classes,
        "modello": multiclass_metrics(y_all, p_all), "frequenza": multiclass_metrics(y_all, b_all),
        "altro_reale": float((y_all == n_classes - 1).mean()), "altro_previsto": float(p_all[:, -1].mean()),
    }
    out["risultato_esatto"]["delta_log_loss"] = out["risultato_esatto"]["modello"]["log_loss"] - out["risultato_esatto"]["frequenza"]["log_loss"]
    out["risultato_esatto"]["ha_senso"] = bool(out["risultato_esatto"]["delta_log_loss"] <= MIN_LOG_LOSS_GAIN)
    return out


def _summary_metrics(evaluation: dict[str, Any], kind: str) -> dict[str, float]:
    """Metriche del modello riassunte in un numero per mercato: media sulle fasce (multigol) o multiclasse."""
    if kind == "multigol":
        lines = [line["modello"] for line in evaluation["multigol"].values()]
        return {key: float(np.mean([line[key] for line in lines])) for key in ("log_loss", "brier", "ece")}
    model = evaluation["risultato_esatto"]["modello"]
    return {"log_loss": float(model["log_loss"]), "brier": float(model["brier"])}


def _derived_ha_senso(evaluation: dict[str, Any], kind: str) -> bool:
    if kind == "multigol":
        return all(line.get("ha_senso") for line in evaluation["multigol"].values())
    return bool(evaluation["risultato_esatto"].get("ha_senso"))


def _production_goal_model(market: str) -> tuple[Optional[str], Any, Optional[str]]:
    from src.service_ia.training.train_multi_market import _production_for_comparison

    prod = _production_for_comparison(market)
    estimator = prod.get("estimator")
    for candidate in (estimator, getattr(estimator, "estimator", None)):
        goal_model = getattr(candidate, "goal_model", None)
        if goal_model is not None:
            return prod.get("run_id"), goal_model, None
    return prod.get("run_id"), None, prod.get("reason") or "il modello in uso non e' un modello a matrice gol"


def derived_same_fold_gate(
    market: str,
    kind: str,
    frame: pd.DataFrame,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    candidate_evaluation: dict[str, Any],
    production_cache: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Candidato contro il modello in uso, riaddestrati sugli STESSI fold (stesso formato del gate dei
    mercati a una linea, letto dalla policy di promozione). Passa se log loss e Brier non peggiorano oltre
    le tolleranze e l'ECE non peggiora oltre 0,01 (salvo log loss nettamente migliore)."""
    from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy

    policy = SameFoldGatePolicy()
    gate: dict[str, Any] = {"cv": "temporal", "production_run_id": None, "passed": None, "reasons": [],
                            "delta_vs_production": None, "candidate": _summary_metrics(candidate_evaluation, kind)}
    run_id, goal_model, reason = _production_goal_model(market)
    gate["production_run_id"] = run_id
    if goal_model is None:
        gate["reasons"].append(reason or "nessun modello in uso con cui confrontare")
        return gate
    cache = production_cache if production_cache is not None else {}
    key = repr(sorted(goal_model.get_params().items()))
    if key not in cache:
        cache[key] = evaluate_derived_markets(frame, splits, clone(goal_model))
    production = _summary_metrics(cache[key], kind)
    delta = {name: gate["candidate"][name] - production[name] for name in production}
    gate["production"] = production
    gate["delta_vs_production"] = delta
    reasons: list[str] = []
    if delta["log_loss"] > policy.max_log_loss_worsening:
        reasons.append(f"log loss peggiore di {delta['log_loss']:.4f}")
    if delta["brier"] > policy.max_brier_worsening:
        reasons.append(f"Brier peggiore di {delta['brier']:.4f}")
    if "ece" in delta and delta["ece"] > policy.max_ece_worsening and -delta["log_loss"] < policy.ece_waived_if_log_loss_gain:
        reasons.append(f"ECE peggiore di {delta['ece']:.4f}")
    # Come per gli altri mercati il controllo e' contro il modello in uso; se qualche fascia non batte la
    # frequenza storica resta scritto (nota), ma non blocca: vale anche per il modello gia' servito.
    if not _derived_ha_senso(candidate_evaluation, kind):
        gate["note"] = "qualche fascia non batte la frequenza storica"
    gate["reasons"] = reasons
    gate["passed"] = not reasons
    return gate


def train_derived_markets(
    seasons: Optional[list[int]] = None,
    save_model: bool = True,
    frame: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Valuta (stessi fold di U/O 2,5) e, se richiesto, salva Multigol e Risultato esatto nel registry
    come run `candidate`, con il confronto sugli stessi fold col modello in uso (`same_fold_gate`): la
    promozione la decide la policy (retrain automatico) o una persona.

    Ritorna le metriche per mercato. Il modello salvato e' `GoalMatrixMarketModel` (stessa GLM sui gol del
    profilo `goal_dist_v1`, addestrata su tutte le righe)."""
    from src.ml.markets.goal_model.dataset import GOAL_DIST_FEATURES, build_goal_dist_dataset
    from src.ml.markets.goal_model.training import default_estimator, market_splits
    from src.ml.serving.feature_profiles import FEATURE_SET_GOAL_DIST, feature_set_extra
    from src.service_ia.training.market_service.filter_market_service import FilterMarketService
    from src.service_ia.training.utility_training.save_load import SaveLoad

    if frame is None:
        service = FilterMarketService()
        frame = build_goal_dist_dataset(service._search_matches(seasons=seasons, status="FT"), service=service)
    if frame.empty:
        return {"status": "skipped_no_data"}
    frame = frame.sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    record_frame(frame)
    splits = market_splits(frame, "under_over_2_5")
    goal_model = default_estimator("under_over_2_5")  # stessa matrice delle linee Over, senza post-elaborazione
    metrics = evaluate_derived_markets(frame, splits, goal_model)
    metrics["status"] = "evaluated"
    metrics["rows"] = int(len(frame))
    metrics["folds"] = len(splits)
    if save_model:
        from datetime import datetime, timezone

        from src.service_ia.training.train_multi_market import _model_key_protected

        # Confronto col modello in uso PRIMA di salvare: il file della production ha la stessa chiave.
        production_cache: dict[str, Any] = {}
        gates: dict[str, dict[str, Any]] = {}
        for market, kind in ((MULTIGOL_MARKET, "multigol"), (EXACT_SCORE_MARKET, "exact_score")):
            try:
                gates[market] = derived_same_fold_gate(market, kind, frame, splits, metrics, production_cache)
            except Exception as exc:  # il gate non deve fermare il training
                logging.exception("Confronto sugli stessi fold non eseguito per %s", market)
                gates[market] = {"cv": "temporal", "passed": None, "reasons": [f"errore: {exc}"]}
        metrics["same_fold_gate"] = gates
        for market, kind in ((MULTIGOL_MARKET, "multigol"), (EXACT_SCORE_MARKET, "exact_score")):
            model = GoalMatrixMarketModel(goal_model=goal_model, kind=kind).fit(frame)
            payload = metrics["multigol"] if kind == "multigol" else metrics["risultato_esatto"]
            # Mai sopra il file di un modello in uso (o di un retrain con contesto): suffisso con data e ora.
            nome = f"{market}_champion"
            if _model_key_protected(market, market, nome, FEATURE_SET_GOAL_DIST):
                nome = f"{nome}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
            SaveLoad(
                save_pkl=True, filename=f"{market}/{nome}", market_name=market,
                feature_names=list(GOAL_DIST_FEATURES),
                metrics={"rows": int(len(frame)), "same_fold_baseline": "frequenza storica del training", "evaluation": payload,
                         "promotion_cv": "temporal", "same_fold_gate": gates[market]},
                registry_enabled=True,
            ).save_model(
                estimator=model, model_name="goal_distribution_poisson",
                extra={"classification_type": "multilabel" if kind == "multigol" else "multiclass",
                       "classes": model.classes_, "rho": float(model.goal_model_.rho_), "lam3": float(model.goal_model_.lam3_),
                       **feature_set_extra(FEATURE_SET_GOAL_DIST)},
            )
        metrics["status"] = "trained"
    return metrics
