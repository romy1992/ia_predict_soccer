"""Verifica che ogni modello in produzione sia davvero sul bucket e sia quello promosso (anche marcatori e
cartellini giocatori, che hanno un registro a parte).

Per ogni mercato con un run in stage `production`: il file indicato dal run esiste, la sua impronta
SHA-256 coincide con quella registrata quando e' stato addestrato (se il run la ha), si carica e sa dare
probabilita'. E' lo stesso percorso del serving (`registry.get_production` -> `load_expert_estimator`).
"""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Any

import joblib

from src.storage import bucket_store

logger = logging.getLogger(__name__)


def verify_run(run: dict[str, Any]) -> dict[str, Any]:
    from src.service_ia.training.model_paths import resolve_model_key

    item: dict[str, Any] = {"market": run.get("market"), "run_id": run.get("run_id"), "model_path": run.get("model_path")}
    expected = run.get("model_sha256")
    try:
        key = resolve_model_key(run.get("model_path"))
        if key is None:
            return {**item, "ok": False, "problem": "file del modello assente dal bucket"}
        raw = bucket_store.get_bytes(key)
        sha = hashlib.sha256(raw).hexdigest()
        item.update({"bucket_key": key, "sha256": sha, "bytes": len(raw), "expected_sha256": expected})
        if expected and sha != expected:
            return {**item, "ok": False, "problem": "il file sul bucket non e' quello addestrato (impronta diversa)"}
        loaded = joblib.load(io.BytesIO(raw))
        # I modelli giocatore (marcatori, cartellini) sono un bundle: il modello e' sotto "model".
        estimator = loaded.get("model") if isinstance(loaded, dict) else loaded
        if not hasattr(estimator, "predict_proba") and not hasattr(estimator, "predict"):
            return {**item, "ok": False, "problem": "il file non contiene un modello utilizzabile"}
    except Exception as exc:  # noqa: BLE001 - la verifica riporta il problema, non deve fermarsi
        return {**item, "ok": False, "problem": f"non caricabile: {exc}"}
    item["ok"] = True
    item["fingerprint"] = "verificata" if expected else "non registrata (run precedente)"
    return item


def verify_production_models(registry: Any | None = None, markets: list[str] | None = None) -> dict[str, Any]:
    """Senza `registry` ne' `markets`: tutti i registri (principale + marcatori + cartellini giocatori)."""
    if registry is not None:
        registries = [registry]
    else:
        from src.service_ia.training.model_registry import ModelRegistry, all_registries

        registries = [ModelRegistry()] if markets else all_registries()
    items = []
    for reg in registries:
        for market in markets or reg.list_markets():
            run = reg.get_production(market=market)
            if run is not None:
                items.append(verify_run(run))
    problems = [item for item in items if not item["ok"]]
    for item in problems:
        logger.error("Modello in produzione NON valido: %s %s", item["market"], item.get("problem"))
    return {"ok": not problems, "checked": len(items), "problems": len(problems), "items": items}
