"""Contesto di un addestramento: da dove parte (locale o produzione), con quale ricetta e su quali dati.

Ogni addestratore chiama `record_frame(df)` sul dataset finale; `ModelRegistry.register` copia il contesto
nel run (`extra["training"]`), cosi' ogni modello salvato porta con se' stagioni, righe per stagione,
intervallo di date e ricetta usati, qualunque sia la macchina su cui e' stato addestrato.
"""

from __future__ import annotations

import contextvars
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pandas as pd

_CURRENT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("training_context", default=None)


def detect_source() -> str:
    """`produzione` dentro un container Railway, altrimenti `locale`."""
    return "produzione" if os.environ.get("RAILWAY_ENVIRONMENT_ID") or os.environ.get("RAILWAY_PROJECT_ID") else "locale"


@contextmanager
def training_run(
    *,
    recipe: dict[str, Any] | None = None,
    seasons: list[int] | None = None,
    job_id: str | None = None,
    source: str | None = None,
) -> Iterator[dict[str, Any]]:
    context = {
        "source": source or detect_source(),
        "recipe": recipe or {},
        "seasons_requested": sorted(int(s) for s in (seasons or [])),
        "job_id": job_id,
        "data": None,
    }
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)


def summarize_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Righe, righe per stagione, campionati e intervallo di date del dataset di addestramento."""
    summary: dict[str, Any] = {"rows": len(df)}
    if "season" in df.columns:
        counts = df["season"].dropna().astype(int).value_counts().sort_index()
        summary["rows_by_season"] = {str(season): int(n) for season, n in counts.items()}
        summary["seasons"] = [int(season) for season in counts.index]
    if "league" in df.columns:
        summary["leagues"] = sorted({int(v) for v in df["league"].dropna().tolist() if str(v).lstrip("-").isdigit()})
    date_column = next((c for c in ("prediction_at", "match_date") if c in df.columns), None)
    if date_column:
        dates = pd.to_datetime(df[date_column], utc=True, errors="coerce").dropna()
        if not dates.empty:
            summary["date_from"] = dates.min().isoformat()
            summary["date_to"] = dates.max().isoformat()
    return summary


def record_frame(df: pd.DataFrame) -> dict[str, Any] | None:
    """Registra i dati del dataset finale nel contesto corrente (se c'e'). Non fallisce mai il training."""
    context = _CURRENT.get()
    if context is None:
        return None
    try:
        context["data"] = summarize_frame(df)
    except Exception as exc:  # noqa: BLE001 # pragma: no cover - solo difesa
        context["data"] = {"error": str(exc)}
    return context["data"]


def unique_model_keys() -> bool:
    """Dentro un addestramento con contesto (retrain di produzione o script locale) ogni modello va salvato
    in un file suo, mai sopra uno esistente: il run in produzione punta sempre al file con cui e' stato
    valutato e promosso, e le cache del serving (per chiave) non possono servire un modello vecchio."""
    return _CURRENT.get() is not None


def current() -> dict[str, Any]:
    """Copia del contesto corrente; fuori da `training_run` solo la sorgente (addestramenti a mano)."""
    context = _CURRENT.get()
    if context is None:
        return {"source": detect_source()}
    return {key: value for key, value in context.items()}
