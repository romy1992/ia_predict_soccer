"""Banco di prova OFFLINE del 1X2 a tre esiti e dei mercati derivati (h2h, 1X, X2, 12, DNB).

Non e' codice di produzione: nessun salvataggio, nessuna promozione, nessuna
chiamata esterna; legge solo il DB locale (DATABASE_URL).

Stessa regola di valutazione del controllo di promozione:
- righe = partite con quote 1X2 e risultato (16.759 su stagioni 2019-2026);
- fold = `temporal_expanding_splits` (5 fold espansivi, nessun look-ahead);
- mercati binari = `compare_on_same_folds` (log loss, Brier, ECE, AUC, `classification`),
  col mercato senza margine di `MARKET_FAIR_PROB_DERIVED`;
- tre esiti = log loss multiclasse, RPS, Brier, ECE di confidenza, log loss/Brier/ECE/AUC di
  ciascun esito (uno contro gli altri) e matrice 3x3 (`compute_multiclass_classification_summary`).

"Attuale" = ricostruzione dell'impostazione in uso (i pkl non sono qui): voto soft
logistica + random forest, SelectKBest(20), CalibratedClassifierCV(isotonica, cv=3).

Uso (dalla cartella backend):
    DATABASE_URL=postgresql://... DATABASE_SCHEMA=public python scripts/analysis/esiti_tre_esiti_benchmark.py [cache.pkl]
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.evaluation.classification_report import compute_multiclass_classification_summary
from src.ml.evaluation.multiclass_probability_metrics import (
    confidence_expected_calibration_error,
    multiclass_brier_score,
    ranked_probability_score,
)
from src.ml.evaluation.probability_metrics import compute_probability_metrics
from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, compare_on_same_folds, fold_probabilities
from src.ml.markets.esiti_derivations import (
    DERIVED_OUTCOMES,
    Derived1x2Binary,
    binary_target_from_1x2,
    market_fair_1x2,
)
from src.ml.markets.tre_esiti_models import MarketBlend3, MarketLogit3, MulticlassTemporalCalibrated
from src.ml.validation.promotion_cv import assert_no_lookahead, temporal_expanding_splits
from src.service_ia.training.market_service.filter_market_service import FilterMarketService

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "esiti_tre_esiti_result.json")
SEED = 42
K_BEST = 20
LABEL = "y_1x2"
LABELS = ["HOME", "DRAW", "AWAY"]
META = {"y", "market", "id_fixture", "season", "league", "prediction_at", LABEL}
GATE_MARKET = {"home": "h2h", "1x": "dc_from_1x2", "x2": "dc_x2", "12": "dc_12"}


# ----------------------------------------------------------------- stimatori
def _pipe_lr() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(f_classif, k=K_BEST)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5, random_state=SEED)),
    ])


def _pipe_rf() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(f_classif, k=K_BEST)),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=4,
                                         class_weight="balanced", n_jobs=1, random_state=SEED)),
    ])


def raw_1x2():
    return VotingClassifier([("logistic", _pipe_lr()), ("random_forest", _pipe_rf())], voting="soft", n_jobs=1)


def attuale():
    return CalibratedClassifierCV(estimator=raw_1x2(), method="isotonic", cv=3)


def _logit_extra(frame: pd.DataFrame) -> pd.DataFrame:
    """Colonne log-mercato per la variante `logit + forza` (la usa una logistica generica)."""
    p = frame[["prob_norm_home", "prob_norm_draw", "prob_norm_away"]].to_numpy(dtype=float)
    p = np.clip(p / p.sum(axis=1, keepdims=True), 1e-3, 1.0)
    out = frame.copy()
    out["lm_h"], out["lm_d"], out["lm_a"] = np.log(p[:, 0]), np.log(p[:, 1]), np.log(p[:, 2])
    out["dc_lh"] = np.log(frame["dc_p_home"].clip(lower=1e-6))
    out["dc_ld"] = np.log(frame["dc_p_draw"].clip(lower=1e-6))
    out["dc_la"] = np.log(frame["dc_p_away"].clip(lower=1e-6))
    out["elo_d2"] = frame["elo_diff"] / 400.0
    return out


LOGIT_STRENGTH_COLS = ["lm_h", "lm_d", "lm_a", "elo_d2", "dc_lh", "dc_ld", "dc_la",
                       "ppg_diff_10", "gd_diff_10", "ppg_10_home", "ppg_10_away", "rest_days_home", "rest_days_away"]


def logit_forza():
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                     ("m", LogisticRegression(max_iter=3000, C=0.3, random_state=SEED))])


def hgb_compatto():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=250, l2_regularization=5.0,
                                          min_samples_leaf=60, random_state=SEED)


# ----------------------------------------------------------------- metriche
def _r(x: Any) -> Any:
    return round(float(x), 5) if isinstance(x, (float, np.floating)) else x


def oof_3class(est, X: pd.DataFrame, y3: np.ndarray, splits, cols) -> tuple[np.ndarray, np.ndarray]:
    """(probabilita' n x 3 con NaN fuori dai test, maschera righe di test)."""
    P = np.full((len(X), 3), np.nan)
    for tr, te in splits:
        m = clone(est)
        m.fit(X.iloc[tr][cols], y3[tr])
        full = np.zeros((len(te), 3))
        for pos, cls in enumerate(m.classes_):
            full[:, int(cls)] = m.predict_proba(X.iloc[te][cols])[:, pos]
        P[te] = full
    return P, ~np.isnan(P[:, 0])


def metrics_3class(P: np.ndarray, y3: np.ndarray) -> dict[str, Any]:
    p = np.clip(P, 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    ll = float(-np.mean(np.log(p[np.arange(len(y3)), y3])))
    out: dict[str, Any] = {
        "righe": int(len(y3)),
        "log_loss": _r(ll),
        "rps": _r(ranked_probability_score(y3, p)),
        "brier_multiclasse": _r(multiclass_brier_score(y3, p)),
        "ece_confidenza": _r(confidence_expected_calibration_error(y3, p, n_bins=10)),
        "per_esito": {},
    }
    for k, name in enumerate(LABELS):
        m = compute_probability_metrics((y3 == k).astype(int), p[:, k], n_bins=10)
        out["per_esito"][name] = {c: _r(m[c]) for c in ("log_loss", "brier", "ece", "auc")}
    out["classification"] = compute_multiclass_classification_summary([LABELS[i] for i in y3], p, LABELS)
    return out


def binary_from_3class(P: np.ndarray, y3: np.ndarray, outcome: str) -> dict[str, Any]:
    """Esito derivato valutato come binario (DNB: solo partite senza pareggio)."""
    target = binary_target_from_1x2(y3, outcome)
    keep = target >= 0
    prob = DERIVED_OUTCOMES[outcome](P[keep, 0], P[keep, 1], P[keep, 2])
    m = compute_probability_metrics(target[keep], np.clip(prob, 1e-9, 1 - 1e-9), n_bins=10)
    return {"righe": int(keep.sum()), **{c: _r(m[c]) for c in ("log_loss", "brier", "ece", "auc")}}


def _fmt(m: dict | None) -> dict | None:
    if not m:
        return None
    return {k: _r(m[k]) for k in ("log_loss", "brier", "ece", "auc", "sample_size") if k in m}


def verdict(res: dict) -> dict[str, Any]:
    d = res.get("delta_vs_production")
    out: dict[str, Any] = {
        "n_folds": res["n_folds"], "righe": res["rows_evaluated"],
        "candidato": _fmt((res.get("candidate") or {}).get("pooled")),
        "attuale": _fmt((res.get("production") or {}).get("pooled")),
        "delta": {k: round(v, 5) for k, v in d.items()} if d else None,
        "fold_migliori_log_loss": res.get("folds_candidate_better_log_loss"),
        "gate_passed": res.get("passed"),
        "gate_motivi": res.get("reasons"),
        "classification_candidato": (res.get("candidate") or {}).get("classification"),
        "classification_attuale": (res.get("production") or {}).get("classification"),
        "per_fold_candidato": [{k: _r(v) for k, v in f.items()} for f in (res.get("candidate") or {}).get("per_fold", [])],
        "per_fold_attuale": [{k: _r(v) for k, v in f.items()} for f in (res.get("production") or {}).get("per_fold", [])],
    }
    mk = res.get("market")
    if mk:
        out["bookmaker"] = _fmt(mk["market"])
        out["candidato_su_righe_quote"] = _fmt(mk["candidate"])
        out["attuale_su_righe_quote"] = _fmt(mk.get("production"))
        out["candidato_batte_bookmaker_log_loss"] = mk["candidate_beats_market_log_loss"]
    else:
        out["bookmaker_motivo"] = res.get("market_comparison_reason")
    return out


def gate(name, outcome, X, y_bin, splits, cand, base, cand_cols, base_cols) -> dict[str, Any]:
    t = time.time()
    res = compare_on_same_folds(
        market=GATE_MARKET[outcome], X=X, y=y_bin, splits=splits,
        candidate_estimator=cand, candidate_columns=cand_cols,
        production_estimator=base, production_columns=base_cols,
        policy=SameFoldGatePolicy(),
    )
    v = verdict(res)
    v["secondi"] = round(time.time() - t, 1)
    brief = {k: v.get(k) for k in ("candidato", "attuale", "delta", "bookmaker", "gate_passed", "fold_migliori_log_loss")}
    print(f"[{name}] {json.dumps(brief, ensure_ascii=False)}", flush=True)
    return v


def paired_bootstrap(X, y_bin, splits, cand, cand_cols, base, base_cols, n_boot: int = 300) -> dict[str, Any]:
    """IC 95% (bootstrap appaiato sulle righe di test) di candidato - attuale."""
    c = fold_probabilities(cand, X, y_bin, splits, cand_cols).rename(columns={"probability": "pc"})
    b = fold_probabilities(base, X, y_bin, splits, base_cols).rename(columns={"probability": "pb"})[["fold", "index", "pb"]]
    f = c.merge(b, on=["fold", "index"])
    yy, pc, pb = f["y_true"].to_numpy(), f["pc"].to_numpy(), f["pb"].to_numpy()
    rng = np.random.default_rng(SEED)
    d_ll, d_br, d_ece = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(yy), len(yy))
        mc = compute_probability_metrics(yy[i], pc[i], n_bins=10)
        mb = compute_probability_metrics(yy[i], pb[i], n_bins=10)
        d_ll.append(mc["log_loss"] - mb["log_loss"])
        d_br.append(mc["brier"] - mb["brier"])
        d_ece.append(mc["ece"] - mb["ece"])
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]  # noqa: E731
    return {"righe": int(len(yy)), "delta_log_loss_ic95": ci(d_ll), "delta_brier_ic95": ci(d_br),
            "delta_ece_ic95": ci(d_ece), "quota_resample_ece_peggiore": round(float(np.mean(np.array(d_ece) > 0)), 3)}


def load_frame(cache: str | None) -> pd.DataFrame:
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    from sqlalchemy import create_engine

    from src.ml.markets.profile_datasets import build_1x2_rows
    from src.ml.markets.tre_esiti_features import build_strength_frame

    svc = FilterMarketService()
    rows = build_1x2_rows(svc._search_matches(seasons=None, status="FT"), service=svc)
    q = """select m.id_fixture, m.date_match as date, m.id_team_home as home_id, m.id_team_away as away_id,
           m.current_league as league, sh.score_ft as goals_home, sa.score_ft as goals_away
           from match m
           left join statistics sh on sh.id_match=m.id_match_fk and sh.statistics_team_id=m.id_team_home
           left join statistics sa on sa.id_match=m.id_match_fk and sa.statistics_team_id=m.id_team_away
           where m.id_fixture is not null and m.id_team_home is not null and m.id_team_away is not null
             and m.date_match is not null"""
    scores = pd.read_sql(q, create_engine(os.environ["DATABASE_URL"])).drop_duplicates("id_fixture")
    strength = build_strength_frame(scores)
    rows["prediction_at"] = pd.to_datetime(rows["prediction_at"], utc=True, errors="coerce")
    rows = rows.dropna(subset=["prediction_at"]).sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    rows = rows.merge(strength, left_on="id_fixture", right_index=True, how="left")
    if cache:
        pickle.dump(rows, open(cache, "wb"))
    return rows


def main() -> None:
    t0 = time.time()
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    df = load_frame(cache)
    seasons = sorted(int(s) for s in df["season"].dropna().unique())
    forza = [c for c in df.columns if c.startswith(("elo_", "dc_", "ppg_", "gd_", "rest_", "form_", "league_"))
             and not c.startswith("form_xg")]
    # Come il training di produzione (`train_market`): TUTTE le colonne non meta, comprese le `odds_*` pooled
    # legacy; la sola differenza dell'insieme "forza" e' quella che si vuole misurare.
    base = sorted(c for c in df.columns if c not in META and c not in forza)
    df = _logit_extra(df)
    y3 = df[LABEL].astype(int).to_numpy()
    splits = temporal_expanding_splits(df["prediction_at"])
    assert_no_lookahead(df["prediction_at"], splits)
    X = df.drop(columns=["y", "prediction_at"])
    res: dict[str, Any] = {
        "seed": SEED, "righe": int(len(df)), "stagioni": [seasons[0], seasons[-1]], "n_fold": len(splits),
        "righe_test": int(sum(len(te) for _, te in splits)),
        "periodo_test": [str(df["prediction_at"].iloc[splits[0][1][0]]), str(df["prediction_at"].iloc[splits[-1][1][-1]])],
        "n_feature_base": len(base), "n_feature_forza": len(forza),
        "frequenze_esiti": {n: _r((y3 == k).mean()) for k, n in enumerate(LABELS)},
    }
    print(json.dumps({k: res[k] for k in ("righe", "stagioni", "n_fold", "righe_test", "n_feature_base")}), flush=True)

    # ------------------------------------------------ 1) tre esiti
    variants = {
        "attuale (voto+isotonica, base)": (attuale(), base),
        "attuale + forza squadre/forma": (attuale(), base + forza),
        "attuale + calibrazione multiclasse temporale": (MulticlassTemporalCalibrated(raw_1x2()), base),
        "blend appreso attuale+forza / mercato": (MarketBlend3(raw_1x2()), base + forza),
        "logit mercato + forza (logistica)": (logit_forza(), LOGIT_STRENGTH_COLS),
        "HGB compatto (logit + forza)": (hgb_compatto(), LOGIT_STRENGTH_COLS),
        "logit mercato (MarketLogit3)": (MarketLogit3(), base),
    }
    P_by: dict[str, np.ndarray] = {}
    res["tre_esiti"] = {}
    mask = None
    for name, (est, cols) in variants.items():
        t = time.time()
        P, mask = oof_3class(est, X, y3, splits, cols)
        P_by[name] = P
        m = metrics_3class(P[mask], y3[mask])
        m["secondi"] = round(time.time() - t, 1)
        res["tre_esiti"][name] = m
        print(f"[3 esiti] {name}: ll={m['log_loss']} rps={m['rps']} acc={m['classification'].get('accuracy')}", flush=True)
    fair = market_fair_1x2(X).to_numpy()
    ok = mask & ~np.isnan(fair).any(axis=1)
    res["tre_esiti"]["bookmaker senza margine"] = metrics_3class(fair[ok], y3[ok])
    res["tre_esiti"]["bookmaker senza margine"]["righe_con_quote"] = int(ok.sum())
    print("[3 esiti] bookmaker:", res["tre_esiti"]["bookmaker senza margine"]["log_loss"], flush=True)
    res["tre_esiti_per_fold"] = {}
    for name in ("attuale (voto+isotonica, base)", "logit mercato (MarketLogit3)"):
        rows = []
        for i, (_, te) in enumerate(splits):
            p = np.clip(P_by[name][te], 1e-9, 1)
            rows.append(_r(-np.mean(np.log(p[np.arange(len(te)), y3[te]]))))
        res["tre_esiti_per_fold"][name] = rows
    rows = []
    for _, te in splits:
        p = np.clip(fair[te], 1e-9, 1)
        rows.append(_r(-np.mean(np.log(p[np.arange(len(te)), y3[te]]))))
    res["tre_esiti_per_fold"]["bookmaker"] = rows

    # ------------------------------------------------ 2) mercati binari derivati (gate sugli stessi fold)
    cand_cols = base + [LABEL]
    res["mercati"] = {}
    for outcome in ("home", "1x", "x2", "12"):
        y_bin = pd.Series(binary_target_from_1x2(y3, outcome))
        cand = Derived1x2Binary(MarketLogit3(), label_column=LABEL, outcome=outcome)
        prod = Derived1x2Binary(attuale(), label_column=LABEL, outcome=outcome)
        res["mercati"][outcome] = gate(f"{outcome}: logit mercato vs attuale", outcome, X, y_bin, splits,
                                       cand, prod, cand_cols, cand_cols)
    # h2h in produzione e' un modello BINARIO (voto+isotonica sul target "casa vince"), non la derivata:
    y_h = pd.Series(binary_target_from_1x2(y3, "home"))
    res["mercati"]["home_vs_h2h_binario_attuale"] = gate(
        "h2h: derivata logit mercato vs h2h binario attuale", "home", X, y_h, splits,
        Derived1x2Binary(MarketLogit3(), label_column=LABEL, outcome="home"), attuale(), cand_cols, base)
    res["bootstrap"] = {
        "h2h": paired_bootstrap(X, y_h, splits, Derived1x2Binary(MarketLogit3(), label_column=LABEL, outcome="home"),
                                cand_cols, attuale(), base),
        "1x": paired_bootstrap(X, pd.Series(binary_target_from_1x2(y3, "1x")), splits,
                               Derived1x2Binary(MarketLogit3(), label_column=LABEL, outcome="1x"), cand_cols,
                               Derived1x2Binary(attuale(), label_column=LABEL, outcome="1x"), cand_cols),
    }
    print("[bootstrap]", json.dumps(res["bootstrap"]), flush=True)

    # ------------------------------------------------ 3) DNB (solo partite senza pareggio) dalle stesse probabilita'
    res["dnb"] = {}
    nd = mask & (y3 != 1) & ~np.isnan(fair).any(axis=1)
    for outcome in ("dnb", "dnb_away"):
        entry: dict[str, Any] = {"bookmaker": binary_from_3class(fair[nd], y3[nd], outcome)}
        for name in ("attuale (voto+isotonica, base)", "logit mercato (MarketLogit3)"):
            entry[name] = binary_from_3class(P_by[name][nd], y3[nd], outcome)
        res["dnb"][outcome] = entry
        print(f"[{outcome}] {json.dumps(entry)}", flush=True)

    res["secondi_totali"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
    print(f"Fatto in {res['secondi_totali']} s -> {OUT}")


if __name__ == "__main__":
    main()
