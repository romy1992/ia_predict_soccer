"""Prova del serving dei modelli a tre esiti addestrati da `esiti_tre_esiti_addestra.py`.

Legge i run dal bucket finto su disco e li serve come se fossero in `production`
(solo in memoria: nessuna scrittura, nessun servizio esterno):
- h2h e dc (`from_1x2_logit_v1`) dal `PredictionSnapshotService` (Dashboard, snapshot, official capture);
- 1X2 a tre esiti dalla dashboard (`_apply_true_1x2`, con X2/12/DNB derivati).
Controlla probabilita' in [0, 1], 1X >= P(1) e che le tre probabilita' sommino a 1.

Uso (da backend/): python scripts/analysis/esiti_tre_esiti_serving.py [n_partite] [cartella_bucket]
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from unittest import mock

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
warnings.filterwarnings("ignore")

from scripts.analysis.esiti_tre_esiti_addestra import DEFAULT_DIR, DiskFakeS3Client  # noqa: E402
from src.ml.serving.feature_profiles import FEATURE_SET_FROM_1X2_LOGIT, feature_set_of_run  # noqa: E402
from src.ml.serving.prediction_snapshot_service import PredictionSnapshotService  # noqa: E402
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402
from src.service_ia.training.model_registry import ModelRegistry  # noqa: E402
from src.storage import bucket_store  # noqa: E402


def newest_run(registry, market, predicate=lambda r: True):
    runs = [r for r in registry.tail(limit=1000, market=market) if predicate(r)]
    return runs[-1] if runs else None


def main(argv):
    n = int(argv[1]) if len(argv) > 1 else 4
    root = argv[2] if len(argv) > 2 else DEFAULT_DIR
    bucket_store.set_client_for_tests(DiskFakeS3Client(root), "bucket-esiti-locale")
    registry = ModelRegistry()
    metas = {m: newest_run(registry, m, lambda r: feature_set_of_run(r) == FEATURE_SET_FROM_1X2_LOGIT) for m in ("h2h", "dc")}
    run_1x2 = newest_run(registry, "1x2")
    assert all(metas.values()) and run_1x2, "run mancanti: eseguire prima esiti_tre_esiti_addestra.py"

    svc = FilterMarketService()
    repo = svc.match_repo
    problems, rows = 0, []
    for status, order in (("FT", True), ("NS", False)):
        found = [r for r in repo.search_filter(filters={"status": [status], "odds": "not None"}) if r.date_match is not None]
        found.sort(key=lambda r: r.date_match, reverse=order)
        shown = 0
        for match in found[: n * 6]:
            if shown >= n:
                break
            service = PredictionSnapshotService()
            service.registry = mock.Mock()
            service.registry.get_production = lambda market: metas.get(market)
            service.registry.get_latest = lambda market: None
            service.repo = mock.Mock()
            service.repo.get_latest.return_value = None
            out = service.resolve_predictions(fixture_id=int(match.id_fixture), markets=["h2h", "dc"], status=status, force=True)
            if not all(m in out for m in ("h2h", "dc")):
                continue
            h2h, dc = out["h2h"]["probability"], out["dc"]["probability"]
            frame = svc.build_prediction_frames(int(match.id_fixture), ["h2h"]).get("h2h")
            fair = [float(frame.iloc[0].get(c, 0)) for c in ("prob_norm_home", "prob_norm_draw", "prob_norm_away")]
            row = {"fixture": int(match.id_fixture), "stato": status, "h2h": round(h2h, 4), "dc_1X": round(dc, 4),
                   "mercato_P1": round(fair[0], 4), "mercato_1X": round(fair[0] + fair[1], 4)}
            if not (0.0 <= h2h <= 1.0 and 0.0 <= dc <= 1.0) or dc < h2h - 1e-9:
                problems += 1  # 1X deve valere almeno P(1): coerenza h2h/dc dallo stesso 1X2
            # 1X2 a tre esiti e derivati, dal percorso della dashboard
            from src.api import dashboard_service as ds

            dash = ds.DashboardService.__new__(ds.DashboardService)
            dash.registry = mock.Mock()
            dash.registry.get_production.return_value = run_1x2
            dash._snapshot_service = PredictionSnapshotService()
            payload: dict = {}
            dash._apply_true_1x2(payload, match)
            block = payload.get("1x2")
            if block is None:
                problems += 1
            else:
                p = block["probabilities"]
                d = block["derived"]
                row.update({"1": round(p["HOME"], 4), "X": round(p["DRAW"], 4), "2": round(p["AWAY"], 4),
                            "1X": round(d["dc_1x"], 4), "X2": round(d["dc_x2"], 4), "12": round(d["dc_12"], 4),
                            "DNB_casa": round(d["dnb_home"], 4), "DNB_trasf": round(d["dnb_away"], 4)})
                if abs(sum(p.values()) - 1.0) > 1e-6 or abs(d["dnb_home"] + d["dnb_away"] - 1.0) > 1e-9:
                    problems += 1
                if abs(d["dc_1x"] - (p["HOME"] + p["DRAW"])) > 1e-9:
                    problems += 1
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            shown += 1
    print("problemi:", problems, "righe:", len(rows))
    return 0 if problems == 0 and rows else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
