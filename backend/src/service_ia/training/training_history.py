"""Storico addestramenti nel DB: un record per ogni modello addestrato, in locale o in produzione.

Ogni run del registry (bucket) diventa una riga di `model_training_run` con: mercato, versione (v1, v2... per
mercato in ordine di addestramento), se e' in produzione e da quando, metriche principali, modello, ricetta
(pipeline), stagioni e righe per stagione, intervallo di date, campionati, feature, parametri, metriche,
controllo di promozione, stato attuale (candidate/production/archived) e da dove e' partito.

`sync_training_history()` e' idempotente: copia TUTTI i run del registry, dal primo mai registrato (i piu'
vecchi senza stagioni/righe per stagione: non erano salvate), e aggiorna stato e promozioni di quelli gia'
presenti. La chiama il retrain a fine job; si puo' lanciare anche a mano (script o endpoint).
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable
from typing import Any

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, String, select

from src.service_ia.model.match import Base

logger = logging.getLogger(__name__)

TABLE_NAME = "model_training_run"

# Run caricati dal locale prima che il contesto venisse salvato nel run: l'attore della promozione
# dice da dove arrivano. Tutti addestrati sulle stagioni 2019-2026 (commit 98509dc).
_LEGACY_LOCAL_ACTORS = {
    "locale:notte-20261208": list(range(2019, 2027)),
    "locale:20261210": list(range(2019, 2027)),
}


class ModelTrainingRun(Base):
    __tablename__ = TABLE_NAME

    run_id = Column(String, primary_key=True)
    market = Column(String, nullable=False, index=True)
    version = Column(Integer, nullable=True)
    in_production = Column(Boolean, nullable=False, default=False)
    promoted_at = Column(DateTime(timezone=True), nullable=True)
    log_loss = Column(Float, nullable=True)
    brier = Column(Float, nullable=True)
    ece = Column(Float, nullable=True)
    auc = Column(Float, nullable=True)
    selection_score = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=True, index=True)
    source = Column(String, nullable=False)
    model_name = Column(String, nullable=True)
    feature_set = Column(String, nullable=True)
    recipe = Column(JSON, nullable=True)
    seasons = Column(JSON, nullable=True)
    rows = Column(Integer, nullable=True)
    rows_by_season = Column(JSON, nullable=True)
    leagues = Column(JSON, nullable=True)
    date_from = Column(DateTime(timezone=True), nullable=True)
    date_to = Column(DateTime(timezone=True), nullable=True)
    n_features = Column(Integer, nullable=True)
    feature_names = Column(JSON, nullable=True)
    params = Column(JSON, nullable=True)
    metrics = Column(JSON, nullable=True)
    gate = Column(JSON, nullable=True)
    stage = Column(String, nullable=True)
    promotions = Column(JSON, nullable=True)
    model_path = Column(String, nullable=True)
    model_sha256 = Column(String, nullable=True)
    git_sha = Column(String, nullable=True)
    job_id = Column(String, nullable=True)
    data_note = Column(String, nullable=True)
    synced_at = Column(DateTime(timezone=True), nullable=False)


def _parse_dt(value: Any) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _rows_from_run(run: dict[str, Any]) -> int | None:
    metrics = run.get("metrics") or {}
    extra = run.get("extra") or {}
    for value in (metrics.get("rows"), extra.get("rows"), extra.get("stage2_rows")):
        rows = _int_or_none(value)
        if rows is not None:
            return rows
    return None


_MAIN_METRICS = ("log_loss", "brier", "ece", "auc", "selection_score")


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def main_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    """Metriche principali in chiaro: quelle del run (calibrate se ci sono), altrimenti quelle del candidato
    sugli stessi fold del controllo di promozione (mercati a distribuzione, multigol, risultato esatto)."""
    gate = metrics.get("same_fold_gate") if isinstance(metrics.get("same_fold_gate"), dict) else {}
    candidate = gate.get("candidate") if isinstance(gate.get("candidate"), dict) else {}
    pooled = candidate.get("pooled") if isinstance(candidate.get("pooled"), dict) else candidate
    out: dict[str, float | None] = {}
    for name in _MAIN_METRICS:
        value = _float_or_none(metrics.get(f"post_{name}"))
        if value is None:
            value = _float_or_none(metrics.get(name))
        if value is None and name != "selection_score":
            value = _float_or_none(pooled.get(name))
        if value is None:
            value = _float_or_none(metrics.get(f"oof_{name}"))  # 1X2: fold temporali della selezione
        out[name] = value
    return out


def _promoted_at(run: dict[str, Any]) -> dt.datetime | None:
    events = [e for e in run.get("promotion_history") or [] if (e.get("to_stage") or "").lower() == "production"]
    return _parse_dt(events[-1].get("changed_at")) if events else None


def _legacy_actor(run: dict[str, Any]) -> str | None:
    for event in run.get("promotion_history") or []:
        actor = str(event.get("actor") or "")
        if actor.startswith("locale:"):
            return actor
    return None


def _baseline_gate(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """Modelli giocatore (marcatori, cartellini): il controllo e' contro la media storica, in totale e per
    gruppo di competizioni e ruolo."""
    if metrics.get("baseline_log_loss") is None:
        return None
    return {
        "tipo": "contro media storica",
        "log_loss": metrics.get("log_loss"),
        "baseline_log_loss": metrics.get("baseline_log_loss"),
        "groups": metrics.get("groups"),
        "by_role": metrics.get("by_role"),
    }


def build_record(run: dict[str, Any], version: int | None = None) -> dict[str, Any]:
    """Run del registry (decorato con stato e promozioni) -> colonne della tabella."""
    metrics = run.get("metrics") or {}
    extra = run.get("extra") or {}
    training = extra.get("training") or {}
    data = training.get("data") or {}
    feature_names = run.get("feature_names") or []

    seasons = data.get("seasons") or training.get("seasons_requested") or None
    source = training.get("source")
    data_note = None
    actor = _legacy_actor(run)
    if not training.get("data") and actor:
        source = source or "locale"
        seasons = seasons or _LEGACY_LOCAL_ACTORS.get(actor)
        data_note = f"ricostruito da promozione {actor}"
    elif not training.get("data"):
        data_note = "dati di addestramento non registrati (run precedente allo storico)"

    stage = run.get("current_stage") or run.get("stage")
    return {
        "run_id": run["run_id"],
        "market": run.get("market") or "",
        "version": version,
        "in_production": stage == "production",
        "promoted_at": _promoted_at(run),
        **main_metrics(metrics),
        "created_at": _parse_dt(run.get("created_at")),
        "source": source or "sconosciuta",
        "model_name": run.get("model_name"),
        "feature_set": extra.get("feature_set") or metrics.get("feature_set"),
        "recipe": training.get("recipe") or None,
        "seasons": seasons,
        "rows": _int_or_none(data.get("rows")) or _rows_from_run(run),
        "rows_by_season": data.get("rows_by_season"),
        "leagues": data.get("leagues"),
        "date_from": _parse_dt(data.get("date_from")),
        "date_to": _parse_dt(data.get("date_to")),
        "n_features": len(feature_names) or None,
        "feature_names": feature_names or None,
        "params": run.get("params") or None,
        "metrics": metrics or None,
        "gate": metrics.get("same_fold_gate") or metrics.get("promotion_cv") or _baseline_gate(metrics),
        "stage": stage,
        "promotions": [
            {
                key: event.get(key)
                for key in ("changed_at", "from_stage", "to_stage", "actor", "reason")
            }
            for event in run.get("promotion_history") or []
        ]
        or None,
        "model_path": run.get("model_path"),
        "model_sha256": run.get("model_sha256"),
        "git_sha": run.get("git_sha"),
        "job_id": training.get("job_id"),
        "data_note": data_note,
    }


def upsert_records(session, records: Iterable[dict[str, Any]]) -> dict[str, int]:
    records = [record for record in records if record.get("run_id")]
    now = dt.datetime.now(dt.timezone.utc)
    ids = [record["run_id"] for record in records]
    existing = {
        row.run_id: row
        for row in session.execute(select(ModelTrainingRun).where(ModelTrainingRun.run_id.in_(ids))).scalars()
    } if ids else {}
    inserted = updated = 0
    for record in records:
        row = existing.get(record["run_id"])
        if row is None:
            session.add(ModelTrainingRun(**record, synced_at=now))
            inserted += 1
            continue
        changed = False
        for key, value in record.items():
            if getattr(row, key) != value:
                setattr(row, key, value)
                changed = True
        if changed:
            row.synced_at = now
            updated += 1
    session.commit()
    return {"inserted": inserted, "updated": updated, "total": len(records)}


def sync_training_history(session=None, registry=None) -> dict[str, int]:
    """Copia nel DB tutti i run dei registri (nuovi + stato aggiornato di quelli gia' presenti): quello
    principale e quelli dei modelli giocatore (marcatori, cartellini), salvo un `registry` esplicito."""
    if registry is None:
        from src.service_ia.training.model_registry import all_registries

        registries = all_registries()
    else:
        registries = [registry]
    records = []
    for reg in registries:
        runs = sorted((run for run in reg.tail(limit=1_000_000) if run.get("run_id")),
                      key=lambda run: (str(run.get("created_at") or ""), run["run_id"]))
        versions: dict[str, int] = {}
        for run in runs:
            market = run.get("market") or ""
            versions[market] = versions.get(market, 0) + 1
            records.append(build_record(run, version=versions[market]))
    if session is not None:
        return upsert_records(session, records)

    from src.repository.base.repository_db import SessionLocal

    with SessionLocal() as own_session:
        result = upsert_records(own_session, records)
    logger.info("Storico addestramenti: %s", result)
    return result


def to_dict(row: ModelTrainingRun, *, with_features: bool = False) -> dict[str, Any]:
    payload = {
        column.name: getattr(row, column.name)
        for column in ModelTrainingRun.__table__.columns
        if with_features or column.name != "feature_names"
    }
    for key in ("created_at", "promoted_at", "date_from", "date_to", "synced_at"):
        if payload.get(key) is not None:
            payload[key] = payload[key].isoformat()
    return payload


def list_history(
    session,
    *,
    market: str | None = None,
    source: str | None = None,
    in_production: bool | None = None,
    limit: int = 50,
    offset: int = 0,
    with_features: bool = False,
) -> dict[str, Any]:
    query = select(ModelTrainingRun)
    if market:
        query = query.where(ModelTrainingRun.market == market)
    if source:
        query = query.where(ModelTrainingRun.source == source)
    if in_production is not None:
        query = query.where(ModelTrainingRun.in_production.is_(in_production))
    rows = session.execute(
        query.order_by(ModelTrainingRun.created_at.desc().nullslast()).offset(offset).limit(limit)
    ).scalars()
    return {"items": [to_dict(row, with_features=with_features) for row in rows], "limit": limit, "offset": offset}
