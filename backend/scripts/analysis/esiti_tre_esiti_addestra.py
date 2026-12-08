"""Addestra in locale i modelli del 1X2 a tre esiti su un BUCKET FINTO su disco.

Niente Railway e niente servizi esterni: DB locale (DATABASE_URL) e un `FakeS3Client`
persistente su cartella (default `/tmp/claude-0/s/667988851947/scratchpad/notte/bucket_esiti`).
Nulla e' promosso: tutti i run entrano come `candidate`.

1. "Modello in uso" ricostruito per h2h (binario, profilo legacy) e dc (`dc_from_1x2_v1`):
   i pkl di produzione non ci sono, quindi si registra in stage `production` la RICETTA attuale
   (voto logistica+random forest, SelectKBest(20), isotonica cv=3, non ancora addestrata: il
   controllo sugli stessi fold la riaddestra su ogni fold) con `extra.ricostruzione_attuale=True`.
2. `train_market("h2h"|"dc", feature_set="from_1x2_logit_v1")`: candidato con controllo di
   promozione sugli stessi fold contro la ricetta attuale e il bookmaker.
3. `train_market_1x2(only_models=("market_logit",))`: il 1X2 a tre esiti servito (HOME/DRAW/AWAY).

Uso (dalla cartella backend):
    DATABASE_URL=postgresql://... DATABASE_SCHEMA=public python scripts/analysis/esiti_tre_esiti_addestra.py [cartella_bucket]
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402

from scripts.analysis.esiti_tre_esiti_benchmark import attuale  # noqa: E402
from src.ml.markets.esiti_derivations import Derived1x2Binary  # noqa: E402
from src.ml.markets.market_1x2 import train_market_1x2  # noqa: E402
from src.ml.markets.profile_datasets import build_profile_dataset  # noqa: E402
from src.ml.serving.feature_profiles import (  # noqa: E402
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_LEGACY,
    LABEL_1X2_COLUMN,
    feature_set_extra,
)
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402
from src.service_ia.training.model_registry import ModelRegistry  # noqa: E402
from src.service_ia.training.train_multi_market import train_market  # noqa: E402
from src.storage import bucket_store  # noqa: E402
from tests.support.fake_bucket import FakeS3Client  # noqa: E402

DEFAULT_DIR = "/tmp/claude-0/s/667988851947/scratchpad/notte/bucket_esiti"


class DiskFakeS3Client(FakeS3Client):
    """`FakeS3Client` con persistenza su disco: ogni chiave e' un file sotto `root`."""

    def __init__(self, root: str):
        super().__init__()
        self.root = root
        os.makedirs(root, exist_ok=True)
        for base, _dirs, files in os.walk(root):
            for name in files:
                path = os.path.join(base, name)
                key = os.path.relpath(path, root).replace(os.sep, "/")
                with open(path, "rb") as fh:
                    self._objects[key] = fh.read()
                self._modified[key] = dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc)

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = None):
        super().put_object(Bucket=Bucket, Key=Key, Body=Body, ContentType=ContentType)
        path = os.path.join(self.root, *Key.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(bytes(Body))

    def delete_object(self, Bucket: str, Key: str):
        super().delete_object(Bucket=Bucket, Key=Key)
        path = os.path.join(self.root, *Key.split("/"))
        if os.path.exists(path):
            os.remove(path)


def register_current_recipe(market: str, feature_set: str) -> None:
    """Registra in stage `production` la ricetta attuale del mercato (non addestrata)."""
    svc = FilterMarketService()
    frame = build_profile_dataset(svc, market, None, feature_set)
    feature_names = [c for c in frame.columns if c not in ("y", "market", "id_fixture", "season", "league", "prediction_at", LABEL_1X2_COLUMN)]
    est = Derived1x2Binary(attuale(), label_column=LABEL_1X2_COLUMN, outcome="1x") if feature_set == FEATURE_SET_DC_FROM_1X2 else CalibratedClassifierCV(
        estimator=attuale().estimator, method="isotonic", cv=3
    )
    sub = "dc" if market == "dc" else "h2h"
    key = f"best_models/{sub}/{market}_attuale_ricostruito.pkl"
    bucket_store.put_joblib(key, est)
    registry = ModelRegistry()
    run = registry.register(
        model_path=key, market=market, model_name="attuale_ricostruito", feature_names=feature_names,
        metrics={}, extra={"ricostruzione_attuale": True, **feature_set_extra(feature_set)}, stage="candidate",
    )
    registry.promote(run["run_id"], "production", reason="ricostruzione della ricetta attuale per il confronto sugli stessi fold (locale)")
    print(f"[attuale] {market}: {key} run={run['run_id']} colonne={len(feature_names)}", flush=True)


def _brief(result) -> dict:
    d = result.details or {}
    gate = d.get("same_fold_gate") or {}
    return {
        "mercato": result.market, "righe": result.rows, "status": result.status, "champion": result.champion,
        "profilo": d.get("feature_set"), "gate_passed": gate.get("passed"), "gate_motivi": gate.get("reasons"),
        "delta_vs_attuale": gate.get("delta_vs_production"), "candidato": (gate.get("candidate") or {}).get("pooled"),
        "attuale": (gate.get("production") or {}).get("pooled"), "bookmaker": (gate.get("market") or {}).get("market"),
        "fold_migliori": gate.get("folds_candidate_better_log_loss"),
    }


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    bucket_store.set_client_for_tests(DiskFakeS3Client(root), "bucket-esiti-locale")
    out: dict = {"bucket": root}
    register_current_recipe("h2h", FEATURE_SET_LEGACY)
    register_current_recipe("dc", FEATURE_SET_DC_FROM_1X2)
    for market in ("h2h", "dc"):
        res = train_market(market=market, feature_set=FEATURE_SET_FROM_1X2_LOGIT, save_model=True)
        out[market] = _brief(res)
        print(f"[{market}] {json.dumps(out[market], ensure_ascii=False, default=str)}", flush=True)
    res = train_market_1x2(save_model=True, only_models=("market_logit",), calibrate=False)
    out["1x2"] = {
        "righe": res.rows, "status": res.status, "champion": res.champion,
        "metriche": res.details["models"].get("market_logit", {}).get("probability_metrics"),
        "classification": res.details["models"].get("market_logit", {}).get("classification"),
        "run": (res.details.get("run") or {}).get("run_id"),
    }
    print(f"[1x2] {json.dumps(out['1x2'], ensure_ascii=False, default=str)}", flush=True)
    out["chiavi_bucket"] = sorted(bucket_store._client._objects)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "esiti_tre_esiti_addestra_result.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)
    print("Fatto. Chiavi:", *out["chiavi_bucket"], sep="\n  ")


if __name__ == "__main__":
    main()
