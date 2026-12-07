"""Prova del percorso di serving con un modello vecchio e uno nuovo per mercato.

Agente calcio-integrazione, 2026-12-07. Legge i modelli addestrati da
`calcio_integrazione_verifica.py` (cache in INTEGRAZIONE_OUT), li presenta
al `PredictionSnapshotService` (lo stesso usato da Dashboard, snapshot
refresh e official capture) e all'endpoint `/predict/{market}` come se fossero
il modello in produzione nel registry (registry e bucket sostituiti da
oggetti in memoria: nessuna scrittura, nessun servizio esterno), su partite
recenti (FT) e future (NS) della copia locale del DB.

Per ogni mercato e partita stampa la probabilita' del modello vecchio, del
nuovo e, dove ci sono le quote, quella del mercato senza margine; controlla
che siano tutte in [0, 1] e che il nuovo rispetti i vincoli del suo profilo.

Uso (da backend/): python scripts/analysis/calcio_integrazione_serving.py [n_partite]
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from unittest import mock

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.ml.markets.profile_datasets import build_profile_dataset  # noqa: E402
from src.ml.serving.feature_profiles import (  # noqa: E402
    FEATURE_SET_LEGACY, LABEL_1X2_COLUMN, resolve_feature_set, feature_set_extra, source_market,
)
from src.ml.serving.prediction_snapshot_service import PredictionSnapshotService  # noqa: E402
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = os.environ.get("INTEGRAZIONE_OUT", "/tmp/claude-0/s/667988851947/scratchpad/calcio_integrazione")
GG_6 = ["prob_norm_goal", "odds_mean_goal", "odds_mean_no_goal", "odds_count", "odds_std_goal", "overround"]
META = ["y", "market", "id_fixture", "season", "league", "prediction_at"]


def feature_names(svc, market, feature_set, columns=None):
    if columns:
        return list(columns)
    df = build_profile_dataset(svc, market, None, feature_set)
    return [c for c in df.columns if c not in META and c != LABEL_1X2_COLUMN]


def load(market, fs, clip, six=False):
    path = os.path.join(OUT_DIR, f"cache_{market}_{fs}_{clip}_{'6q' if six else 'all'}.pkl")
    return joblib.load(path).estimator


def pick_fixtures(svc, n):
    """Ultime n partite FT con quote e n future (NS) con quote, dal DB locale."""
    from sqlalchemy import text
    from src.service_ia.model.match import Match  # noqa: F401
    repo = svc.match_repo
    out = {"FT": [], "NS": []}
    for status, order in (("FT", "desc"), ("NS", "asc")):
        rows = repo.search_filter(filters={"status": [status], "odds": "not None"})
        rows = [r for r in rows if r.date_match is not None]
        rows.sort(key=lambda r: r.date_match, reverse=(order == "desc"))
        out[status] = [int(r.id_fixture) for r in rows[:n * 6]]
    return out


def main(argv):
    n = int(argv[1]) if len(argv) > 1 else 4
    svc = FilterMarketService()
    # (mercato, riga registry vecchia, modello vecchio, riga nuova, modello nuovo)
    plan = []
    for market in ("goal_no_goal", "under_over_3_5", "dc"):
        # U/O 3.5 non e' piu' di default xg_nan: qui lo si chiede esplicitamente
        # per provare la convivenza di un modello xg_nan con uno legacy.
        new_fs = resolve_feature_set(market, "xg_nan_v1" if market == "under_over_3_5" else None)
        if market == "goal_no_goal":
            old_names, old_model = GG_6, load(market, FEATURE_SET_LEGACY, 0.0, six=True)
        else:
            old_names, old_model = feature_names(svc, market, FEATURE_SET_LEGACY), load(market, FEATURE_SET_LEGACY, 0.0)
        new_names, new_model = feature_names(svc, market, new_fs), load(market, new_fs, 0.02)
        plan.append((market, old_names, old_model, new_fs, new_names, new_model))
    uo25_model = load("under_over_2_5", FEATURE_SET_LEGACY, 0.02)
    uo25_names = feature_names(svc, "under_over_2_5", FEATURE_SET_LEGACY)

    fixtures = pick_fixtures(svc, n)
    report = {"controlli": [], "righe": []}
    models = {}
    for market, old_names, old_model, new_fs, new_names, new_model in plan:
        models[f"best_models/old_{market}.pkl"] = old_model
        models[f"best_models/new_{market}.pkl"] = new_model
    models["best_models/old_under_over_2_5.pkl"] = uo25_model

    def run_for(which, fixture_id, status):
        """which = 'old' | 'new': registry in memoria con il run di quel tipo."""
        metas = {}
        for market, old_names, _om, new_fs, new_names, _nm in plan:
            if which == "old":
                metas[market] = {"run_id": f"old_{market}", "model_path": f"best_models/old_{market}.pkl",
                                 "feature_names": old_names, "model_name": "old", "current_stage": "production", "extra": {}}
            else:
                metas[market] = {"run_id": f"new_{market}", "model_path": f"best_models/new_{market}.pkl",
                                 "feature_names": new_names, "model_name": "new", "current_stage": "production",
                                 "extra": feature_set_extra(new_fs)}
        metas["under_over_2_5"] = {"run_id": "uo25", "model_path": "best_models/old_under_over_2_5.pkl",
                                   "feature_names": uo25_names, "model_name": "uo25", "current_stage": "production",
                                   "extra": {}}
        service = PredictionSnapshotService()
        service.registry = mock.Mock()
        service.registry.get_production = lambda market: metas.get(market)
        service.registry.get_latest = lambda market: None
        service.repo = mock.Mock()
        service.repo.get_latest.return_value = None
        with mock.patch.object(PredictionSnapshotService, "_load_model", classmethod(lambda cls, key: models[key])), \
                mock.patch("src.ml.serving.prediction_snapshot_service.resolve_model_key", side_effect=lambda p: p):
            return service.resolve_predictions(
                fixture_id=fixture_id, markets=["goal_no_goal", "under_over_3_5", "dc", "under_over_2_5"],
                status=status, force=True)

    problems = 0
    for status in ("FT", "NS"):
        shown = 0
        for fixture_id in fixtures[status]:
            if shown >= n:
                break
            old = run_for("old", fixture_id, status)
            new = run_for("new", fixture_id, status)
            if not all(m in old and m in new for m in ("goal_no_goal", "under_over_3_5", "dc")):
                continue
            frame = svc.build_prediction_frames(fixture_id, ["h2h", "under_over_2_5"])
            mk_h2h = frame["h2h"].iloc[0] if "h2h" in frame else None
            row = {"fixture": fixture_id, "stato": status}
            for m in ("goal_no_goal", "under_over_3_5", "dc"):
                row[f"{m}_vecchio"] = round(old[m]["probability"], 4)
                row[f"{m}_nuovo"] = round(new[m]["probability"], 4)
                for tag, e in (("vecchio", old[m]), ("nuovo", new[m])):
                    if not (0.0 <= e["probability"] <= 1.0) or np.isnan(e["probability"]):
                        problems += 1
                if m == "under_over_3_5" and not (0.02 <= new[m]["probability"] <= 0.98):
                    problems += 1
            if mk_h2h is not None:
                ph, pdw, pa = (float(mk_h2h.get(c, 0)) for c in ("prob_norm_home", "prob_norm_draw", "prob_norm_away"))
                if ph > 0:
                    row["mercato_1X"] = round(ph + pdw, 4)
                    row["h2h_P1_mercato"] = round(ph, 4)
                    if new["dc"]["probability"] < ph - 1e-9:
                        problems += 1  # 1X deve valere almeno P(1) del mercato (coerenza)
            if "under_over_2_5" in frame:
                row["mercato_over25"] = round(float(frame["under_over_2_5"].iloc[0].get("prob_norm_over_2_5", np.nan)), 4)
            report["righe"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            shown += 1
    report["problemi"] = problems

    # Stessa cosa dall'endpoint /predict
    from src.api import main as api_main
    from src.api.schemas import PredictRequest
    fid = report["righe"][0]["fixture"] if report["righe"] else None
    api = {}
    if fid is not None:
        for which in ("old", "new"):
            for market, old_names, om, new_fs, new_names, nm in plan:
                run = {"run_id": f"{which}_{market}", "model_name": which, "model_path": "k",
                       "feature_names": old_names if which == "old" else new_names,
                       "extra": {} if which == "old" else feature_set_extra(new_fs)}
                reg = mock.Mock()
                reg.get_production.return_value = run
                model = om if which == "old" else nm
                with mock.patch.object(api_main, "ModelRegistry", return_value=reg), \
                        mock.patch.object(api_main, "resolve_model_key", return_value="k"), \
                        mock.patch.object(api_main.bucket_store, "get_joblib", return_value=model), \
                        mock.patch.object(api_main, "PredictionLogger"):
                    r = api_main.predict(market, PredictRequest(fixture_id=fid))
                api[f"{market}_{which}"] = round(r.probability, 4)
        print("API /predict fixture", fid, json.dumps(api), flush=True)
    report["api"] = api
    with open(os.path.join(OUT_DIR, "serving_risultati.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print("problemi:", problems)
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
