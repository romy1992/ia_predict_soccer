"""Esperimenti sui mercati gol (Over/Under 1,5/2,5/3,5 e Goal/No Goal).

Agente calcio-gol, 2026-12-07. Confronta l'impostazione ATTUALE (quote +
statistiche stagionali, ricerca iperparametri di `train_multi_market`) con
varianti che aggiungono: xG mancante come vuoto, forma recente, Poisson /
Dixon-Coles. Tutto sugli STESSI fold temporali (espansivi, per data della
partita, `promotion_cv`), con candidato e riferimento riaddestrati su ogni
fold e valutati sulle stesse righe di test: log loss, Brier, ECE e, dove ci
sono le quote, confronto con la probabilita' del mercato senza margine.

Calcolo contenuto (CPU condivise): n_jobs=1 ovunque, random search con poche
combinazioni, foresta da 100 alberi, niente stacking ne' SMOTE sulle serie
grandi. Non e' una riesecuzione completa di `train_market` ma ne usa lo
spazio dei modelli (`_model_space`), il criterio di scelta
(`_evaluate_estimator` / selection_score) e la calibrazione.

Uso (dalla cartella backend/, DATABASE_URL puntato alla copia locale):
    python scripts/analysis/calcio_gol_esperimenti.py uo 2_5 base,xg_zero,xg_nan,form,poi,combo
    python scripts/analysis/calcio_gol_esperimenti.py gg base,wide_uo,wide_form_poi
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.ml.evaluation.probability_metrics import compute_probability_metrics  # noqa: E402
from src.ml.evaluation.same_fold_gate import SameFoldGatePolicy, market_fair_probability  # noqa: E402
from src.ml.features.team_form_features import (  # noqa: E402
    POISSON_COLUMNS,
    XG_AVAILABLE_COLUMN,
    XG_MEAN_COLUMNS,
    attach_features,
    build_team_form_features,
    form_columns,
    mask_missing_xg,
    poisson_goal_features,
)
from src.ml.validation.promotion_cv import assert_no_lookahead, temporal_expanding_splits  # noqa: E402
from src.service_ia.training import train_multi_market as tm  # noqa: E402
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402

CACHE = os.environ.get("GOL_CACHE", "/tmp/claude-0/s/667988851947/scratchpad")
N_ITER = int(os.environ.get("GOL_N_ITER", "4"))
N_TREES = int(os.environ.get("GOL_N_TREES", "100"))
SEED = 42
CLIP = 0.02

GRANDEZZE = [
    "shots_on_goal", "total_shots", "shots_insidebox", "shots_off_goal", "shots_outsidebox",
    "blocked_shots", "yellow_cards", "red_cards", "fouls",
]
STAT_COLS = [f"mean_{g}_{lato}_stat" for g in GRANDEZZE for lato in ("home", "away", "diff")]
GG_QUOTE = ["prob_norm_goal", "odds_mean_goal", "odds_mean_no_goal", "odds_count", "odds_std_goal", "overround"]


def uo_quote(line: str) -> list[str]:
    return [f"prob_norm_over_{line}", f"odds_mean_over_{line}", f"odds_mean_under_{line}",
            "odds_count", f"odds_std_over_{line}", "overround"]


# --------------------------------------------------------------------------
# Dati
# --------------------------------------------------------------------------
def _cached(name: str, builder):
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        return pd.read_pickle(path)
    obj = builder()
    pd.to_pickle(obj, path)
    return obj


def load_raw(market: str) -> pd.DataFrame:
    def build():
        svc = FilterMarketService()
        rows = []
        for match in svc._search_matches(status="FT"):
            row = svc._build_row(match=match, market=market, with_target=True, keep_missing=True)
            if row:
                rows.append(row)
        return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    return _cached(f"raw_{market}.pkl", build)


def load_history() -> pd.DataFrame:
    def build():
        import sqlalchemy as sa
        eng = sa.create_engine(os.environ["DATABASE_URL"])
        q = """
        select m.id_fixture, m.date_match, m.current_league as league, m.id_team_home, m.id_team_away,
               sh.score_ft as gh, sa.score_ft as ga,
               (sh.generic_statistics->>'expected_goals') as xgh, (sa.generic_statistics->>'expected_goals') as xga
        from match m
        join statistics sh on sh.id_match=m.id_match_fk and sh.statistics_team_id=m.id_team_home
        join statistics sa on sa.id_match=m.id_match_fk and sa.statistics_team_id=m.id_team_away
        where m.status='FT' and sh.score_ft is not null and sa.score_ft is not null
        """
        return pd.read_sql(q, eng)
    return _cached("hist.pkl", build)


def load_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forma, poisson) indicizzate per id_fixture, calcolate su TUTTE le
    partite finite a DB (anche quelle senza quote: piu' storico)."""
    hist = load_history()
    form = _cached("form.pkl", lambda: build_team_form_features(hist))
    poi = _cached("poi.pkl", lambda: poisson_goal_features(form))
    return form, poi


def suspicious(df: pd.DataFrame, market: str) -> pd.Series:
    s = df["overround"] < 1.0
    sides = [("goal", "goal"), ("no_goal", "no_goal")] if market == "goal_no_goal" else \
        [("over", f"over_{market[-3:]}"), ("under", f"under_{market[-3:]}")]
    for _, slug in sides:
        mx, mean = f"odds_max_{slug}", f"odds_mean_{slug}"
        if mx in df.columns and mean in df.columns:
            s = s | ((df[mx] / df[mean].replace(0, np.nan)) > 3.0)
    return s.fillna(False)


def prepare_uo(line: str) -> pd.DataFrame:
    market = f"under_over_{line}"
    df = load_raw(market)
    df = df[df[uo_quote(line) + STAT_COLS].notna().all(axis=1)].copy()
    df = df[~suspicious(df, market)].copy()
    df["prediction_at"] = pd.to_datetime(df["prediction_at"], utc=True)
    df = df.sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    form, poi = load_features()
    df = attach_features(df, form, poi)
    return df


# --------------------------------------------------------------------------
# Ricetta (impostazione attuale ridotta)
# --------------------------------------------------------------------------
def _tune(pipeline):
    pipeline.set_params(imputer__keep_empty_features=True)
    if "model__n_estimators" in pipeline.get_params():
        pipeline.set_params(model__n_jobs=1, model__n_estimators=N_TREES)
    return pipeline


def search_recipe(X: pd.DataFrame, y: pd.Series, splits, families: tuple[str, ...], market: str,
                  with_voting: bool = False) -> dict[str, Any]:
    """Ricerca come `_select_champion_via_model_search` (stesso spazio, stesso
    scorer di ricerca F1 pesato, stesso selection_score) ma random search a
    N_ITER combinazioni e n_jobs=1. Ritorna champion non calibrato."""
    from sklearn.ensemble import VotingClassifier
    scorer = make_scorer(f1_score, average="weighted", zero_division=0)
    space = tm._model_space("kbest", X.shape[1])
    season = pd.Series([None] * len(X))
    league = pd.Series([None] * len(X))
    fitted, results = {}, {}
    for name in families:
        pipe, grid = space[name]
        _tune(pipe)
        n_comb = int(np.prod([len(v) for v in grid.values()]))
        search = RandomizedSearchCV(pipe, grid, n_iter=min(N_ITER, n_comb), random_state=SEED,
                                    scoring=scorer, cv=splits, n_jobs=1)
        search.fit(X, y)
        _, score = tm._evaluate_estimator(search.best_estimator_, X, y, splits, market, season, league)
        fitted[name] = search.best_estimator_
        results[name] = {"selection_score": float(score), "params": {k: str(v) for k, v in search.best_params_.items()}}
    if with_voting and len(fitted) >= 2:
        top = sorted(results, key=lambda n: results[n]["selection_score"], reverse=True)[:2]
        voting = VotingClassifier([(n, fitted[n]) for n in top], voting="soft", n_jobs=1)
        _, score = tm._evaluate_estimator(voting, X, y, splits, market, season, league)
        fitted["voting"] = voting
        results["voting"] = {"selection_score": float(score), "params": {"base": top}}
    champ = max(results, key=lambda n: results[n]["selection_score"])
    return {"champion": champ, "estimator": fitted[champ], "results": results}


def calibrated(estimator, y: pd.Series):
    method = tm.CalibrationService.select_method(y=y)
    return CalibratedClassifierCV(estimator=clone(estimator), method=method, cv=3)


# --------------------------------------------------------------------------
# OOF e confronto
# --------------------------------------------------------------------------
def oof(estimator, X: pd.DataFrame, y: pd.Series, splits, columns: list[str]) -> pd.DataFrame:
    frames = []
    for fold, (tr, te) in enumerate(splits):
        tr, te = list(tr), list(te)
        if y.iloc[tr].nunique() < 2:
            continue
        m = clone(estimator)
        m.fit(X.iloc[tr][columns], y.iloc[tr])
        p = m.predict_proba(X.iloc[te][columns])[:, -1]
        frames.append(pd.DataFrame({"fold": fold, "index": te, "p": p, "y": y.iloc[te].astype(int).to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def _m(y, p) -> dict[str, float]:
    r = compute_probability_metrics(np.asarray(y), np.asarray(p), n_bins=10)
    return {k: float(r[k]) for k in ("log_loss", "brier", "ece", "auc")}


def _ll(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _bs(y, p):
    return (p - y) ** 2


def compare(base: pd.DataFrame, cand: pd.DataFrame, market_p: Optional[pd.Series], clip: float = 0.0) -> dict[str, Any]:
    """`base` e `cand`: OOF con colonne fold,index,p,y. Righe comuni.
    `clip`>0: probabilita' di entrambi (e del mercato) portate in [clip, 1-clip]
    prima delle metriche - vista di robustezza contro i valori estremi
    dell'isotonica (p=0/1 esatti), NON un cambio di modello."""
    f = base.merge(cand, on=["fold", "index"], suffixes=("_b", "_c"))
    y = f["y_b"].to_numpy()
    pb, pc = f["p_b"].to_numpy(), f["p_c"].to_numpy()
    if clip > 0:
        pb, pc = np.clip(pb, clip, 1 - clip), np.clip(pc, clip, 1 - clip)
    out: dict[str, Any] = {"rows": int(len(f)), "base": _m(y, pb), "cand": _m(y, pc)}
    d = {k: out["cand"][k] - out["base"][k] for k in ("log_loss", "brier", "ece")}
    out["delta"] = d
    dl = _ll(y, pc) - _ll(y, pb)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(f), size=(400, len(f)))
    boots = dl[idx].mean(axis=1)
    out["delta_ll_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    wins = 0
    folds = sorted(f["fold"].unique())
    for k in folds:
        s = f["fold"] == k
        wins += int(_ll(y[s], pc[s]).mean() < _ll(y[s], pb[s]).mean())
    out["folds_ll_better"] = f"{wins}/{len(folds)}"
    pol = SameFoldGatePolicy()
    out["pass_strict"] = bool(d["log_loss"] < 0 and d["brier"] < 0 and d["ece"] <= 0)
    out["pass_policy"] = bool(d["log_loss"] <= 0 and d["brier"] <= 0 and
                              (d["ece"] <= pol.max_ece_worsening or -d["log_loss"] >= pol.ece_waived_if_log_loss_gain))
    if market_p is not None:
        mp = market_p.iloc[f["index"].to_numpy()].to_numpy()
        if clip > 0:
            mp = np.clip(mp, clip, 1 - clip)
        ok = ~np.isnan(mp)
        if ok.mean() >= 0.5:
            mk = _m(y[ok], mp[ok])
            out["market"] = {"rows": int(ok.sum()), "metrics": mk,
                             "base_vs_market_ll": out["base"]["log_loss"] - mk["log_loss"],
                             "cand_vs_market_ll": out["cand"]["log_loss"] - mk["log_loss"]}
            dm = _ll(y[ok], pc[ok]) - _ll(y[ok], mp[ok])
            bm = dm[rng.integers(0, ok.sum(), size=(400, ok.sum()))].mean(axis=1)
            out["market"]["cand_vs_market_ci95"] = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
            out["market"]["cand_beats_market"] = bool(np.percentile(bm, 97.5) < 0)
    return out


# --------------------------------------------------------------------------
# Varianti di feature
# --------------------------------------------------------------------------
def variant_columns(name: str, base_cols: list[str], df: pd.DataFrame, line: Optional[str]) -> tuple[pd.DataFrame, list[str]]:
    """(df eventualmente modificato, colonne) per la variante `name`."""
    if name == "base":
        return df, base_cols
    if name == "xg_zero":  # controllo: xG con lo 0 come oggi
        d = df.copy()
        d[list(XG_MEAN_COLUMNS)] = d[list(XG_MEAN_COLUMNS)].fillna(0.0)
        return d, base_cols + list(XG_MEAN_COLUMNS)
    if name == "xg_nan":
        d = mask_missing_xg(df)
        return d, base_cols + list(XG_MEAN_COLUMNS) + [XG_AVAILABLE_COLUMN]
    if name == "form":
        return df, base_cols + form_columns(with_xg=False)
    if name == "form_xg":
        d = mask_missing_xg(df)
        return d, base_cols + form_columns(with_xg=True) + list(XG_MEAN_COLUMNS) + [XG_AVAILABLE_COLUMN]
    if name == "poi":
        return df, base_cols + POISSON_COLUMNS
    if name == "form_poi":
        return df, base_cols + form_columns(with_xg=False) + POISSON_COLUMNS
    if name == "combo":
        d = mask_missing_xg(df)
        return d, base_cols + list(XG_MEAN_COLUMNS) + [XG_AVAILABLE_COLUMN] + form_columns(with_xg=False) + POISSON_COLUMNS
    raise ValueError(name)


def run_uo(line: str, variants: list[str]) -> dict[str, Any]:
    market = f"under_over_{line}"
    df = prepare_uo(line)
    y = df["y"].astype(int)
    splits = [(tr.tolist(), te.tolist()) for tr, te in temporal_expanding_splits(df["prediction_at"], n_splits=5)]
    assert_no_lookahead(df["prediction_at"], [(np.array(a), np.array(b)) for a, b in splits])
    splits = tm._filter_valid_splits(y, splits)
    market_p, why = market_fair_probability(df, market)
    info = {"market": market, "rows": int(len(df)), "base_rate": float(y.mean()), "folds": len(splits),
            "from": str(df.prediction_at.min())[:10], "to": str(df.prediction_at.max())[:10],
            "xg_zero_share_all": float((df["mean_expected_goals_home_stat"] == 0).mean())}
    families = ("logistic", "random_forest")
    out: dict[str, Any] = {"info": info, "variants": {}}
    base_oof = None
    for name in variants:
        t0 = time.time()
        d, cols = variant_columns(name, uo_quote(line) + STAT_COLS, df, line)
        X = d[cols]
        rec = search_recipe(X, y, splits, families, market)
        est = calibrated(rec["estimator"], y)
        o = oof(est, d, y, splits, cols)
        entry = {"n_features": len(cols), "champion": rec["champion"], "search": rec["results"], "secs": round(time.time() - t0, 1),
                 "p_extreme": int(((o["p"] < 0.01) | (o["p"] > 0.99)).sum())}
        if name == "base":
            base_oof = o
            entry["metrics"] = _m(o["y"], o["p"])
            entry["metrics_clip"] = _m(o["y"], np.clip(o["p"], CLIP, 1 - CLIP))
            if market_p is not None:
                mp = market_p.iloc[o["index"].to_numpy()].to_numpy()
                entry["market"] = _m(o["y"], mp)
        else:
            entry["vs_base"] = compare(base_oof, o, market_p)
            entry["vs_base_clip"] = compare(base_oof, o, market_p, clip=CLIP)
        out["variants"][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items() if k != "search"}, default=str)[:900], flush=True)
    return out


# --------------------------------------------------------------------------
# Goal/No Goal
# --------------------------------------------------------------------------
def prepare_gg() -> tuple[pd.DataFrame, np.ndarray]:
    """Dataset largo: tutte le righe Under/Over 2,5 con statistiche (16k),
    target GG dai gol veri; colonne quote Goal/No Goal solo dove esistono."""
    uo = prepare_uo("2_5")
    hist = load_history().drop_duplicates("id_fixture").set_index("id_fixture")
    uo = uo[uo["id_fixture"].isin(hist.index)].copy()
    uo["y_over25"] = uo["y"]
    uo["y"] = ((hist.loc[uo["id_fixture"], "gh"].to_numpy() > 0) & (hist.loc[uo["id_fixture"], "ga"].to_numpy() > 0)).astype(int)
    gg = load_raw("goal_no_goal")
    gg = gg[gg[GG_QUOTE].notna().all(axis=1)].copy()
    gg = gg[~suspicious(gg, "goal_no_goal")]
    g = gg.set_index("id_fixture")[GG_QUOTE + ["y"]].add_prefix("gg_")
    uo = uo.join(g, on="id_fixture")
    in_s = uo["gg_prob_norm_goal"].notna().to_numpy()
    # controllo di coerenza: il target GG ricostruito dai gol coincide con quello delle quote
    chk = uo.loc[in_s]
    mism = int((chk["y"] != chk["gg_y"]).sum())
    print(f"righe larghe {len(uo)}, con quote GG {int(in_s.sum())}, target discordante {mism}", flush=True)
    uo = uo.drop(columns=["gg_y"])
    return uo.reset_index(drop=True), in_s


def run_gg(variants: list[str]) -> dict[str, Any]:
    W, in_s = prepare_gg()
    W = W.reset_index(drop=True)
    y = W["y"].astype(int)
    pos_s = np.flatnonzero(in_s)
    dates_s = W["prediction_at"].iloc[pos_s]
    raw_s = temporal_expanding_splits(dates_s, n_splits=5)  # posizioni dentro S
    first_test_start = None
    test_sets, base_splits, wide_splits = [], [], []
    ts = W["prediction_at"].to_numpy()
    for tr, te in raw_s:
        te_pos = pos_s[te]
        t_start = ts[te_pos].min()
        base_splits.append((pos_s[tr].tolist(), te_pos.tolist()))
        wide_splits.append((np.flatnonzero(ts < t_start).tolist(), te_pos.tolist()))
        if first_test_start is None:
            first_test_start = t_start
    for a, b in wide_splits:
        assert ts[np.array(a)].max() < ts[np.array(b)].min()
    s_rate = float(y.iloc[pos_s].mean())
    info = {"market": "goal_no_goal", "rows_S": int(len(pos_s)), "rows_wide": int(len(W)), "base_rate_S": s_rate,
            "folds": len(base_splits), "from_S": str(dates_s.min())[:10], "to_S": str(dates_s.max())[:10]}
    mkt = pd.Series(np.nan, index=W.index)
    mkt.iloc[pos_s] = W["gg_prob_norm_goal"].iloc[pos_s].to_numpy()
    # colonne baseline (nome reale) sulle sole righe S
    Wb = W.copy()
    for c in GG_QUOTE:
        Wb[c] = Wb[f"gg_{c}"]
    out: dict[str, Any] = {"info": info, "variants": {}}
    base_oof = None
    uo_q = uo_quote("2_5")
    for name in variants:
        t0 = time.time()
        if name == "base":
            cols = GG_QUOTE
            Xs = Wb.iloc[pos_s][cols].reset_index(drop=True)
            ys = y.iloc[pos_s].reset_index(drop=True)
            inner = [(tr.tolist(), te.tolist()) for tr, te in temporal_expanding_splits(dates_s, n_splits=5)]
            inner = tm._filter_valid_splits(ys, inner)
            rec = search_recipe(Xs, ys, inner, ("logistic", "random_forest", "random_forest_smote"), "goal_no_goal", with_voting=True)
            est = calibrated(rec["estimator"], ys)
            o = oof(est, Wb, y, base_splits, cols)
            base_oof = o
            entry = {"n_features": len(cols), "champion": rec["champion"], "search": rec["results"],
                     "metrics_clip": _m(o["y"], np.clip(o["p"], CLIP, 1 - CLIP)),
                     "metrics": _m(o["y"], o["p"]), "market": _m(o["y"], mkt.iloc[o["index"].to_numpy()].to_numpy()),
                     "p_extreme": int(((o["p"] < 0.01) | (o["p"] > 0.99)).sum())}
        else:
            if name == "wide_uo":      # quote U/O 2,5 + statistiche (come i mercati U/O)
                d, cols = Wb, uo_q + STAT_COLS
            elif name == "wide_uo_xg":
                d, cols = variant_columns("xg_nan", uo_q + STAT_COLS, Wb, None)
            elif name == "wide_form_poi":
                d, cols = variant_columns("form_poi", uo_q + STAT_COLS, Wb, None)
            elif name == "wide_nonquote":  # nessuna quota: statistiche + forma + Poisson
                d, cols = Wb, STAT_COLS + form_columns(with_xg=False) + POISSON_COLUMNS
            elif name == "wide_combo":
                d, cols = variant_columns("combo", uo_q + STAT_COLS, Wb, None)
            else:
                raise ValueError(name)
            # scelta del modello SOLO sul passato del primo fold di test
            pre = np.flatnonzero(ts < first_test_start)
            Xp = d.iloc[pre][cols].reset_index(drop=True)
            yp = y.iloc[pre].reset_index(drop=True)
            inner = [(tr.tolist(), te.tolist()) for tr, te in temporal_expanding_splits(W["prediction_at"].iloc[pre], n_splits=5)]
            inner = tm._filter_valid_splits(yp, inner)
            rec = search_recipe(Xp, yp, inner, ("logistic", "random_forest"), "goal_no_goal")
            est = calibrated(rec["estimator"], y.iloc[pre])
            o = oof(est, d, y, wide_splits, cols)
            entry = {"n_features": len(cols), "champion": rec["champion"], "search": rec["results"],
                     "metrics": _m(o["y"], o["p"]), "vs_base": compare(base_oof, o, mkt),
                     "vs_base_clip": compare(base_oof, o, mkt, clip=CLIP),
                     "p_extreme": int(((o["p"] < 0.01) | (o["p"] > 0.99)).sum())}
        entry["secs"] = round(time.time() - t0, 1)
        out["variants"][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items() if k != "search"}, default=str)[:900], flush=True)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 1
    if argv[1] == "uo":
        res = run_uo(argv[2], argv[3].split(","))
        tag = f"uo_{argv[2]}"
    else:
        res = run_gg(argv[2].split(","))
        tag = "gg"
    path = os.path.join(CACHE, f"risultati_{tag}_{'-'.join(res['variants'])}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=str)
    print("scritto", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
