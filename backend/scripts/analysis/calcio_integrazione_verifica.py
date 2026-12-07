"""Verifica nel percorso vero (`train_market`) dei tre cambiamenti calcio, versione attuale contro nuova.

Agente calcio-integrazione, 2026-12-07. Per ogni mercato riaddestra con
`train_market` (save_model=False) la versione ATTUALE (`feature_set="legacy"`,
nessun limite alle probabilita') e la NUOVA (profilo di default del mercato,
probabilita' calibrate in [0,02; 0,98]), poi le confronta con
`compare_on_same_folds` sulle STESSE righe di test (fold espansivi per data
di `promotion_cv`, finestre di test prese dal dataset della versione
attuale): log loss, Brier, ECE, mercato senza margine.

Ricetta ridotta per il tempo (CPU condivise, n_jobs=1): random search a
`N_ITER` combinazioni su logistica e foresta (niente SMOTE ne' stacking),
foresta da `N_TREES` alberi. E' lo spazio di `_model_space`, il criterio di
scelta (`selection_score`), la calibrazione isotonica/sigmoide e il limite
delle probabilita' di `train_market` veri; cambia solo l'ampiezza della
ricerca (identica per le due versioni).

Uso (da backend/, DATABASE_URL puntato alla copia locale):
    python scripts/analysis/calcio_integrazione_verifica.py under_over_3_5 goal_no_goal dc under_over_2_5
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")  # n_jobs=-1 dentro train_market vale 1
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from sklearn.base import clone  # noqa: E402

from src.ml.calibration.calibration_service import ClippedProbabilityCalibrator  # noqa: E402
from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, compare_on_same_folds  # noqa: E402
from src.ml.markets.profile_datasets import build_profile_dataset  # noqa: E402
from src.ml.serving.feature_profiles import FEATURE_SET_DC_FROM_1X2, FEATURE_SET_LEGACY, resolve_feature_set  # noqa: E402
from src.ml.validation.promotion_cv import temporal_expanding_splits  # noqa: E402
from src.service_ia.training import train_multi_market as tm  # noqa: E402
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = os.environ.get("INTEGRAZIONE_OUT", "/tmp/claude-0/s/667988851947/scratchpad/calcio_integrazione")
N_ITER = int(os.environ.get("INTEGRAZIONE_N_ITER", "4"))
N_TREES = int(os.environ.get("INTEGRAZIONE_N_TREES", "100"))
META = ["y", "market", "id_fixture", "season", "league", "prediction_at"]


# --------------------------------------------------------------------------
# Ricetta ridotta + cache delle partite
# --------------------------------------------------------------------------
_orig_space = tm._model_space
_orig_search = FilterMarketService._search_matches
_matches_cache: dict = {}


def _reduced_space(selection_method: str, feature_count: int):
    space = _orig_space(selection_method, feature_count)
    space.pop("random_forest_smote", None)
    for _name, (pipe, _grid) in space.items():
        params = pipe.get_params()
        if "model__n_estimators" in params:
            pipe.set_params(model__n_estimators=N_TREES, model__n_jobs=1)
    return space


def _cached_search(self, seasons=None, status="FT"):
    key = (tuple(seasons) if seasons else None, status)
    if key not in _matches_cache:
        _matches_cache[key] = _orig_search(self, seasons=seasons, status=status)
    return _matches_cache[key]


tm._model_space = _reduced_space
FilterMarketService._search_matches = _cached_search


# --------------------------------------------------------------------------
def prep(df: pd.DataFrame):
    df = df.copy()
    df["prediction_at"] = pd.to_datetime(df["prediction_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["prediction_at"]).sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    y = df["y"].astype(int)
    X = df.drop(columns=META, errors="ignore")
    return df, X, y


GG_6_QUOTE = ["prob_norm_goal", "odds_mean_goal", "odds_mean_no_goal", "odds_count", "odds_std_goal", "overround"]


def train(market: str, feature_set: str, clip: float, feature_columns=None):
    import joblib
    cache = os.path.join(OUT_DIR, f"cache_{market}_{feature_set}_{clip}_{'6q' if feature_columns else 'all'}.pkl")
    if os.path.exists(cache):
        print(f"  [{market} {feature_set} clip={clip}] dalla cache", flush=True)
        return joblib.load(cache)
    t = time.time()
    res = tm.train_market(
        market=market, save_model=False, search_strategy="random", random_search_iter=N_ITER,
        feature_set=feature_set, prob_clip=clip, include_stacking=False, feature_columns=feature_columns,
    )
    print(f"  [{market} {feature_set} clip={clip}] {res.status} righe={res.rows} campione={res.champion} "
          f"{round(time.time() - t)}s", flush=True)
    joblib.dump(res, cache)
    return res


def fmt(m):
    return None if not m else {k: round(float(m[k]), 5) for k in ("log_loss", "brier", "ece", "auc") if k in m} | {
        "n": int(m.get("sample_size", 0))}


def common_splits(df_old: pd.DataFrame, df_new: pd.DataFrame):
    """Finestre di test dal dataset della versione attuale; training della
    nuova = tutte le sue righe precedenti alla finestra."""
    raw = temporal_expanding_splits(df_old["prediction_at"], n_splits=5)
    ts = df_new["prediction_at"]
    fx_new = df_new["id_fixture"].to_numpy()
    splits = []
    for _tr, te in raw:
        test_fx = set(df_old["id_fixture"].iloc[te].tolist())
        t_start = df_old["prediction_at"].iloc[te].min()
        te_new = [i for i in range(len(df_new)) if fx_new[i] in test_fx]
        tr_new = np.flatnonzero((ts < t_start).to_numpy()).tolist()
        splits.append((tr_new, te_new))
    return splits


def gate_report(market, new_fs, new, old, df_old, X_old, df_new, X_new, y_new, splits, old_cols, candidate=None):
    aligned = tm._frame_by_fixture(df_old.assign(**{c: X_old[c] for c in X_old.columns}), df_new["id_fixture"].to_numpy())
    gate = compare_on_same_folds(
        market="dc_from_1x2" if new_fs == FEATURE_SET_DC_FROM_1X2 else market,
        X=X_new, y=y_new, splits=splits,
        candidate_estimator=candidate if candidate is not None else new.estimator,
        production_estimator=old.estimator, production_columns=old_cols, production_X=aligned,
        market_X=aligned if market == "goal_no_goal" else None,
        production_min_train_rows=200, production_min_test_rows=30, policy=SameFoldGatePolicy(),
    )
    return {
        "righe_comuni": gate["rows_evaluated"], "fold": gate["n_folds"],
        "nuova": fmt((gate["candidate"] or {}).get("pooled")),
        "attuale": fmt((gate["production"] or {}).get("pooled")),
        "delta": gate["delta_vs_production"],
        "fold_migliori_log_loss": gate["folds_candidate_better_log_loss"],
        "passa_gate": gate["passed"], "motivi": gate["reasons"],
        "mercato_senza_margine": fmt(((gate["market"] or {}).get("market"))),
        "righe_mercato": (gate["market"] or {}).get("rows"),
        "nuova_su_righe_mercato": fmt(((gate["market"] or {}).get("candidate"))),
        "attuale_su_righe_mercato": fmt(((gate["market"] or {}).get("production"))),
        "motivo_mercato_assente": gate["market_comparison_reason"],
    }


def compare_market(market: str) -> dict:
    new_fs = resolve_feature_set(market)
    out: dict = {"mercato": market, "feature_set_nuovo": new_fs}
    t0 = time.time()
    old = train(market, FEATURE_SET_LEGACY, 0.0)
    new = train(market, new_fs, tm.DEFAULT_PROBABILITY_CLIP)
    out["righe"] = {"attuale": old.rows, "nuova": new.rows}
    out["campione"] = {"attuale": old.champion, "nuova": new.champion}
    for tag, r in (("attuale", old), ("nuova", new)):
        cal = r.details["calibration"]
        out[f"calibrazione_{tag}"] = {"metodo": cal.get("method"), "post": fmt(cal.get("post_metrics")),
                                      "post_limitata": fmt(cal.get("post_metrics_clipped"))}

    svc = FilterMarketService()
    df_old, X_old, y_old = prep(build_profile_dataset(svc, market, None, FEATURE_SET_LEGACY))
    df_new, X_new, y_new = prep(build_profile_dataset(svc, market, None, new_fs))
    splits = common_splits(df_old, df_new)
    out["gate_nuova_contro_attuale"] = gate_report(
        market, new_fs, new, old, df_old, X_old, df_new, X_new, y_new, splits, list(X_old.columns))
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    if new_fs != FEATURE_SET_DC_FROM_1X2:
        # Controllo: STESSA ricetta (famiglia e iperparametri del campione attuale) sui dati nuovi. Isola
        # l'effetto dei dati dalla scelta del campione, che con ricerca ridotta cambia da una run all'altra.
        same = ClippedProbabilityCalibrator(estimator=clone(old.estimator), clip=tm.DEFAULT_PROBABILITY_CLIP)
        out["gate_nuova_stessa_ricetta_dell_attuale"] = gate_report(
            market, new_fs, new, old, df_old, X_old, df_new, X_new, y_new, splits, list(X_old.columns), candidate=same)
    if market == "goal_no_goal":  # la production in uso ha le sole 6 quote Goal/No Goal
        old6 = train(market, FEATURE_SET_LEGACY, 0.0, feature_columns=GG_6_QUOTE)
        out["gate_nuova_contro_attuale_6_quote"] = gate_report(
            market, new_fs, new, old6, df_old, X_old, df_new, X_new, y_new, splits, GG_6_QUOTE)
        out["campione"]["attuale_6_quote"] = old6.champion
    out["secondi"] = round(time.time() - t0)
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    return out


def clip_effect(market: str) -> dict:
    """Stessa ricetta, probabilita' calibrate senza e con limite, sugli stessi fold (legacy)."""
    res = train(market, FEATURE_SET_LEGACY, tm.DEFAULT_PROBABILITY_CLIP)
    svc = FilterMarketService()
    df, X, y = prep(build_profile_dataset(svc, market, None, FEATURE_SET_LEGACY))
    splits = [(a.tolist(), b.tolist()) for a, b in temporal_expanding_splits(df["prediction_at"], n_splits=5)]
    splits = tm._filter_valid_splits(y, splits)
    clipped = res.estimator
    assert isinstance(clipped, ClippedProbabilityCalibrator)
    gate = compare_on_same_folds(
        market=market, X=X, y=y, splits=splits, candidate_estimator=clipped,
        production_estimator=clipped.estimator, production_columns=list(X.columns),
    )
    cal = res.details["calibration"]
    out = {"mercato": market, "metodo": cal.get("method"),
           "limitata": fmt((gate["candidate"] or {}).get("pooled")),
           "non_limitata": fmt((gate["production"] or {}).get("pooled")),
           "delta": gate["delta_vs_production"], "oof_calibrazione": {"post": fmt(cal.get("post_metrics")),
                                                                      "post_limitata": fmt(cal.get("post_metrics_clipped"))}}
    print("CLIP", json.dumps(out, ensure_ascii=False, default=str), flush=True)
    return out


def main(argv: list[str]) -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    for arg in argv[1:]:
        if arg.startswith("clip:"):
            res = clip_effect(arg.split(":", 1)[1])
            name = f"clip_{arg.split(':', 1)[1]}"
        else:
            res = compare_market(arg)
            name = arg
        with open(os.path.join(OUT_DIR, f"verifica_{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
