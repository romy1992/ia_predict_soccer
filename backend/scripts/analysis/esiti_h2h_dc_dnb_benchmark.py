"""Banco di prova OFFLINE per gli esiti: h2h (casa vince), dc (1X) e Draw No Bet.

Non e' codice di produzione: nessun salvataggio, nessuna promozione, nessuna
chiamata esterna. Legge solo il DB locale (DATABASE_URL).

Baseline = ricostruzione dell'impostazione attuale (non i pkl, assenti):
  h2h : voto soft logistica + random forest, class_weight balanced, SelectKBest(20),
        CalibratedClassifierCV(isotonica, cv=3), feature = quote per esito + mean_statistics
  dc  : random forest balanced, SelectKBest(20), CalibratedClassifierCV(isotonica, cv=3),
        feature = quote dc + mean_statistics
Iperparametri fissi (niente griglie): il confronto riguarda l'impostazione, non la ricerca.

Miglioramenti provati, sugli stessi fold temporali (`promotion_cv`) e con il gate
`same_fold_gate`:
  1. Elo + Dixon-Coles online come feature (pit_strength);
  2. dc derivata da un modello 1X2 a tre classi (P(1)+P(X)) invece del modello dc separato;
  3. calibrazione con coda temporale (TemporalHoldoutCalibrated) al posto di cv=3 non temporale.
Draw No Bet derivato dalla 1X2: P(1)/(P(1)+P(2)) sulle partite senza pareggio.

Regola di passaggio (richiesta del compito): log loss e Brier migliorano E l'ECE non peggiora.

Uso (dalla cartella backend):
    DATABASE_URL=postgresql://... DATABASE_SCHEMA=public python scripts/analysis/esiti_h2h_dc_dnb_benchmark.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

from src.ml.evaluation.probability_metrics import compute_probability_metrics
from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, compare_on_same_folds, fold_probabilities
from src.ml.experts.team_strength.pit_strength import FEATURE_COLUMNS, compute_pit_strength_features
from src.ml.markets.esiti_derivations import (
    Derived1x2Binary,
    TemporalHoldoutCalibrated,
    dnb_home_from_1x2,
    label_1x2,
    market_fair_1x2,
)
from src.ml.validation.promotion_cv import assert_no_lookahead, temporal_expanding_splits
from src.service_ia.training.market_service.filter_market_service import FilterMarketService

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "esiti_h2h_dc_dnb_result.json")
SEED = 42
K_BEST = 20
META = {"y", "market", "id_fixture", "season", "league", "prediction_at"}
LEGACY = FilterMarketService.LEGACY_ODDS_FEATURES
LABEL = "y_1x2"
USER_RULE = "log loss e Brier migliorano, ECE non peggiora"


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


def raw_h2h():
    return VotingClassifier([("logistic", _pipe_lr()), ("random_forest", _pipe_rf())], voting="soft", n_jobs=1)


def raw_dc():
    return _pipe_rf()


def raw_1x2():
    return VotingClassifier([("logistic", _pipe_lr()), ("random_forest", _pipe_rf())], voting="soft", n_jobs=1)


def cal_cv3(est):
    return CalibratedClassifierCV(estimator=est, method="isotonic", cv=3)


def cal_temporal(est):
    return TemporalHoldoutCalibrated(est, holdout_frac=0.25, method="sigmoid")


# ----------------------------------------------------------------- dati
def load_scores(engine) -> pd.DataFrame:
    q = """
    select m.id_fixture, m.date_match as date, m.id_team_home as home_id, m.id_team_away as away_id,
           sh.score_ft as goals_home, sa.score_ft as goals_away
    from match m
    left join statistics sh on sh.id_match=m.id_match_fk and sh.statistics_team_id=m.id_team_home
    left join statistics sa on sa.id_match=m.id_match_fk and sa.statistics_team_id=m.id_team_away
    where m.id_fixture is not null and m.id_team_home is not null and m.id_team_away is not null
      and m.date_match is not null
    """
    return pd.read_sql(q, engine).drop_duplicates("id_fixture")


def feature_columns(df: pd.DataFrame, extra: list[str] | None = None) -> list[str]:
    base = [c for c in df.columns if c not in META and c not in LEGACY and c != LABEL
            and c not in FEATURE_COLUMNS and not c.endswith("_h2h")]
    return sorted(base) + (extra or [])  # ordine fisso: l'ordine dei set cambia a ogni processo (hash casuale)


def prepare(service, market: str, scores: pd.DataFrame, pit: pd.DataFrame) -> pd.DataFrame:
    df = service.build_dataset(market=market, fill_missing=False)
    df["prediction_at"] = pd.to_datetime(df["prediction_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["prediction_at"]).sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    df = df.merge(pit, left_on="id_fixture", right_index=True, how="left")
    df = df.merge(scores[["id_fixture", "goals_home", "goals_away"]], on="id_fixture", how="left")
    df[LABEL] = label_1x2(df["goals_home"], df["goals_away"])
    df = df.drop(columns=["goals_home", "goals_away"])
    return df


# ----------------------------------------------------------------- confronto
def _fmt(m: dict | None) -> dict | None:
    if not m:
        return None
    return {k: (round(float(m[k]), 5) if isinstance(m[k], (float, np.floating)) else m[k])
            for k in ("log_loss", "brier", "ece", "auc", "sample_size") if k in m}


def verdict(res: dict) -> dict[str, Any]:
    d = res.get("delta_vs_production")
    out: dict[str, Any] = {
        "n_folds": res["n_folds"], "rows": res["rows_evaluated"],
        "candidato": _fmt((res.get("candidate") or {}).get("pooled")),
        "baseline": _fmt((res.get("production") or {}).get("pooled")),
        "delta": {k: round(v, 5) for k, v in d.items()} if d else None,
        "fold_migliori_log_loss": res.get("folds_candidate_better_log_loss"),
        "gate_policy_passed": res.get("passed"),
    }
    if d:
        out["passa_regola_utente"] = bool(d["log_loss"] < 0 and d["brier"] < 0 and d["ece"] <= 0)
    mk = res.get("market")
    if mk:
        out["mercato_senza_margine"] = _fmt(mk["market"])
        out["candidato_su_righe_mercato"] = _fmt(mk["candidate"])
        out["baseline_su_righe_mercato"] = _fmt(mk.get("production"))
        out["candidato_batte_mercato_log_loss"] = mk["candidate_beats_market_log_loss"]
        if mk.get("production"):
            out["baseline_batte_mercato_log_loss"] = bool(mk["production"]["log_loss"] < mk["market"]["log_loss"])
    else:
        out["mercato_motivo"] = res.get("market_comparison_reason")
    return out


def run_gate(name, market, X, y, splits, cand, base, cand_cols=None, base_cols=None, log=None):
    t = time.time()
    res = compare_on_same_folds(
        market=market, X=X, y=y, splits=splits,
        candidate_estimator=cand, candidate_columns=cand_cols,
        production_estimator=base, production_columns=base_cols,
        policy=SameFoldGatePolicy(),
    )
    v = verdict(res)
    v["secondi"] = round(time.time() - t, 1)
    print(f"[{name}] {json.dumps(v, ensure_ascii=False)}", flush=True)
    return v


def dnb_report(X: pd.DataFrame, y3: pd.Series, splits, cols: list[str], label: str) -> dict[str, Any]:
    """DNB derivato dalla 1X2 (stesso 1X2 usato per la dc derivata), solo righe senza pareggio."""
    est = Derived1x2Binary(cal_cv3(raw_1x2()), label_column=LABEL, outcome="dnb")
    y_bin = (y3 == 0).astype(int)
    t = time.time()
    fp = fold_probabilities(est, X, y_bin, splits, columns=cols + [LABEL])
    fp["y3"] = y3.iloc[fp["index"].to_numpy()].to_numpy()
    fp = fp[fp["y3"] != 1].copy()
    fp["y_true"] = (fp["y3"] == 0).astype(int)
    mk = market_fair_1x2(X.iloc[fp["index"].to_numpy()])
    fp["p_market"] = dnb_home_from_1x2(mk["p_home"], mk["p_draw"], mk["p_away"])
    valid = fp.dropna(subset=["p_market"])
    mod = compute_probability_metrics(valid["y_true"].to_numpy(), valid["probability"].to_numpy(), n_bins=10)
    mkt = compute_probability_metrics(valid["y_true"].to_numpy(), valid["p_market"].to_numpy(), n_bins=10)
    bins = pd.cut(valid["probability"], [0, .3, .4, .5, .6, .7, .8, 1.0])
    rel = valid.groupby(bins, observed=True).agg(n=("y_true", "size"), previsto=("probability", "mean"),
                                                 osservato=("y_true", "mean")).round(3)
    out = {
        "variante": label, "righe_senza_pareggio": int(len(valid)), "n_folds": int(valid["fold"].nunique()),
        "modello": _fmt(mod), "mercato_senza_margine": _fmt(mkt),
        "batte_mercato_log_loss": bool(mod["log_loss"] < mkt["log_loss"]),
        "affidabilita": rel.reset_index().astype({"probability": str}).rename(columns={"probability": "fascia"}).to_dict("records"),
        "secondi": round(time.time() - t, 1),
    }
    print(f"[DNB {label}] {json.dumps(out, ensure_ascii=False)}", flush=True)
    return out


def paired_bootstrap(X, y, splits, cand, cand_cols, base, base_cols, n_boot: int = 200) -> dict[str, Any]:
    """Intervallo 95% (bootstrap appaiato sulle righe di test) della differenza candidato - baseline.
    L'ECE e' rumoroso con ~5.000 righe: serve a dire se il suo peggioramento e' distinguibile dal caso."""
    c = fold_probabilities(cand, X, y, splits, cand_cols).rename(columns={"probability": "pc"})
    b = fold_probabilities(base, X, y, splits, base_cols).rename(columns={"probability": "pb"})[["fold", "index", "pb"]]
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
    out = {"righe": int(len(yy)), "delta_log_loss_ic95": ci(d_ll), "delta_brier_ic95": ci(d_br),
           "delta_ece_ic95": ci(d_ece), "quota_resample_ece_peggiore": round(float(np.mean(np.array(d_ece) > 0)), 3)}
    print(f"[bootstrap derivata-baseline] {json.dumps(out)}", flush=True)
    return out


def multiclass_context(X: pd.DataFrame, y3: pd.Series, splits, cols: list[str], label: str) -> dict[str, Any]:
    """Log loss a tre classi del modello 1X2 contro il mercato (contesto, stesse righe)."""
    from sklearn.base import clone
    rows = []
    for fold, (tr, te) in enumerate(splits):
        m = clone(cal_cv3(raw_1x2()))
        m.fit(X.iloc[tr][cols], y3.iloc[tr])
        p = m.predict_proba(X.iloc[te][cols])
        rows.append(pd.DataFrame(p, columns=["p0", "p1", "p2"]).assign(index=te, y=y3.iloc[te].to_numpy(), fold=fold))
    fp = pd.concat(rows, ignore_index=True)
    mk = market_fair_1x2(X.iloc[fp["index"].to_numpy()]).reset_index(drop=True)
    ok = mk.notna().all(axis=1)
    fp, mk = fp[ok].reset_index(drop=True), mk[ok].reset_index(drop=True)
    yy = fp["y"].to_numpy()
    onehot = np.eye(3)[yy]

    def _ll(p):
        p = np.clip(np.asarray(p), 1e-9, 1)
        p = p / p.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(p[np.arange(len(yy)), yy]))), float(np.mean(((p - onehot) ** 2).sum(axis=1)))

    ll_m, br_m = _ll(fp[["p0", "p1", "p2"]].to_numpy())
    ll_k, br_k = _ll(mk.to_numpy())
    out = {"variante": label, "righe": int(len(fp)), "modello": {"log_loss": round(ll_m, 5), "brier": round(br_m, 5)},
           "mercato": {"log_loss": round(ll_k, 5), "brier": round(br_k, 5)}}
    print(f"[1X2 3 classi {label}] {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    engine = create_engine(os.environ["DATABASE_URL"])
    scores = load_scores(engine)
    pit = compute_pit_strength_features(scores)
    service = FilterMarketService()
    results: dict[str, Any] = {"seed": SEED, "regola_utente": USER_RULE}
    elo = list(FEATURE_COLUMNS)

    # ------------------------------------------------------------ h2h
    h = prepare(service, "h2h", scores, pit)
    Xh = h.drop(columns=["y", "prediction_at"]).fillna(0)  # come il training di produzione (fillna(0))
    yh = h["y"].astype(int)
    splits_h = temporal_expanding_splits(h["prediction_at"])
    assert_no_lookahead(h["prediction_at"], splits_h)
    cols_h = feature_columns(Xh)
    results["h2h"] = {"righe": int(len(h)), "n_features_base": len(cols_h), "n_fold": len(splits_h),
                      "periodo_test": [str(h["prediction_at"].iloc[splits_h[0][1][0]]), str(h["prediction_at"].iloc[splits_h[-1][1][-1]])]}
    base_h = cal_cv3(raw_h2h())
    results["h2h"]["1_elo_dc_feature"] = run_gate("h2h +Elo/DC", "h2h", Xh, yh, splits_h,
                                                 cal_cv3(raw_h2h()), base_h, cols_h + elo, cols_h)
    results["h2h"]["3_calibrazione_temporale"] = run_gate("h2h calib.temporale", "h2h", Xh, yh, splits_h,
                                                          cal_temporal(raw_h2h()), base_h, cols_h, cols_h)
    results["h2h"]["1+3"] = run_gate("h2h +Elo/DC +calib.temporale", "h2h", Xh, yh, splits_h,
                                    cal_temporal(raw_h2h()), base_h, cols_h + elo, cols_h)

    # ------------------------------------------------------------ dc (e dc derivata, DNB)
    d = prepare(service, "dc", scores, pit)
    h_odds = ["id_fixture", *[c for c in h.columns if c.endswith(("_home", "_draw", "_away")) and c not in FEATURE_COLUMNS
                              and not c.endswith(("_home_stat", "_away_stat"))], "overround"]
    h_odds = list(dict.fromkeys(c for c in h_odds if c in h.columns))
    d = d.merge(h[h_odds], on="id_fixture", how="inner", suffixes=("", "_h2h"))
    d = d.sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    Xd = d.drop(columns=["y", "prediction_at"]).fillna(0)
    yd = d["y"].astype(int)
    assert (yd.to_numpy() == (Xd[LABEL] <= 1).astype(int).to_numpy()).all(), "target dc incoerente con 1X2"
    splits_d = temporal_expanding_splits(d["prediction_at"])
    assert_no_lookahead(d["prediction_at"], splits_d)
    cols_dc = feature_columns(Xd[[c for c in Xd.columns if not c.endswith("_h2h")]])
    cols_dc = [c for c in cols_dc if not c.endswith(("_home", "_draw", "_away")) or c.endswith(("_home_stat", "_away_stat"))]
    # 1X2: quote per esito della h2h (+ overround_h2h) + mean_statistics
    cols_1x2 = sorted(c for c in Xd.columns if c not in META and c not in LEGACY and c != LABEL and c not in FEATURE_COLUMNS
                and (c.endswith(("_home", "_draw", "_away")) or c.endswith("_stat") or c == "overround_h2h"))
    results["dc"] = {"righe": int(len(d)), "n_features_dc": len(cols_dc), "n_features_1x2": len(cols_1x2),
                     "n_fold": len(splits_d)}
    base_d = cal_cv3(raw_dc())
    results["dc"]["1_elo_dc_feature"] = run_gate("dc +Elo/DC", "dc_from_1x2", Xd, yd, splits_d,
                                                cal_cv3(raw_dc()), base_d, cols_dc + elo, cols_dc)
    results["dc"]["3_calibrazione_temporale"] = run_gate("dc calib.temporale", "dc_from_1x2", Xd, yd, splits_d,
                                                         cal_temporal(raw_dc()), base_d, cols_dc, cols_dc)
    der = lambda: Derived1x2Binary(cal_cv3(raw_1x2()), label_column=LABEL, outcome="1x")  # noqa: E731
    results["dc"]["2_derivata_da_1x2"] = run_gate("dc derivata 1X2", "dc_from_1x2", Xd, yd, splits_d,
                                                  der(), base_d, cols_1x2 + [LABEL], cols_dc)
    results["dc"]["2+1_derivata_con_Elo/DC"] = run_gate("dc derivata 1X2 +Elo/DC", "dc_from_1x2", Xd, yd, splits_d,
                                                       der(), base_d, cols_1x2 + elo + [LABEL], cols_dc)

    # 2+3: dc derivata con calibrazione temporale sopra la 1X (la sola ECE non passa nella 2 da sola)
    der_cal_raw = lambda: TemporalHoldoutCalibrated(  # noqa: E731
        Derived1x2Binary(raw_1x2(), label_column=LABEL, outcome="1x"), holdout_frac=0.25, method="sigmoid")
    der_cal_cv = lambda: TemporalHoldoutCalibrated(  # noqa: E731
        Derived1x2Binary(cal_cv3(raw_1x2()), label_column=LABEL, outcome="1x"), holdout_frac=0.25, method="sigmoid")
    results["dc"]["2+3_derivata_calib_temporale_su_1X2_grezza"] = run_gate(
        "dc derivata + calib.temporale (1X2 grezza)", "dc_from_1x2", Xd, yd, splits_d,
        der_cal_raw(), base_d, cols_1x2 + [LABEL], cols_dc)
    results["dc"]["2+3_derivata_calib_temporale_su_1X2_calibrata"] = run_gate(
        "dc derivata + calib.temporale (1X2 calibrata)", "dc_from_1x2", Xd, yd, splits_d,
        der_cal_cv(), base_d, cols_1x2 + [LABEL], cols_dc)
    results["dc"]["bootstrap_derivata_vs_baseline"] = paired_bootstrap(
        Xd, yd, splits_d, der(), cols_1x2 + [LABEL], base_d, cols_dc)

    # ------------------------------------------------------------ DNB e contesto 1X2
    results["dnb"] = {
        "base": dnb_report(Xd, Xd[LABEL], splits_d, cols_1x2, "1X2 base"),
        "con_Elo/DC": dnb_report(Xd, Xd[LABEL], splits_d, cols_1x2 + elo, "1X2 +Elo/DC"),
    }
    results["contesto_1x2_tre_classi"] = {
        "base": multiclass_context(Xd, Xd[LABEL], splits_d, cols_1x2, "base"),
        "con_Elo/DC": multiclass_context(Xd, Xd[LABEL], splits_d, cols_1x2 + elo, "+Elo/DC"),
    }
    results["secondi_totali"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"Fatto in {results['secondi_totali']} s -> {OUT}")


if __name__ == "__main__":
    main()
