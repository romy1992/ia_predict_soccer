"""Quota mensile SportAPI7 (RapidAPI) vista dall'app: ultimo valore noto e riserva per l'altro progetto.

La chiave RapidAPI e' condivisa con un altro progetto che consuma poco: ogni mese gli restano sempre
`reserve_calls()` chiamate (default 1.000, `SPORTAPI7_QUOTA_RESERVE`). Il client smette di chiamare
quando le rimaste scendono alla riserva (vedi `SportApi7Client`).

Lo stato sta sul bucket come quello di API-Sports (`api_quota_state.py`): lo scrivono i job (container
`scheduler`) e il bottone "Aggiorna" di Impostazioni, lo legge `/settings/sportapi7-quota` (container `api`).
Viene scritto a fine giro dei job, non a ogni chiamata.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.storage import bucket_store

logger = logging.getLogger(__name__)

STATE_KEY = "best_models/sportapi7_quota_state.json"
DEFAULT_RESERVE = 1000
DEFAULT_MONTHLY_LIMIT = 15000


def reserve_calls() -> int:
    raw = os.environ.get("SPORTAPI7_QUOTA_RESERVE", "").strip()
    return int(raw) if raw.isdigit() else DEFAULT_RESERVE


def snapshot_from_client(client: Any, *, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
    """Snapshot dagli header dell'ultima risposta del client; None se il client non ha ancora chiamato."""
    remaining = getattr(client, "quota_remaining", None)
    if remaining is None:
        return None
    now = now or datetime.now(timezone.utc)
    snapshot: dict[str, Any] = {
        "remaining": int(remaining),
        "limit": getattr(client, "quota_limit", None),
        "updated_at": now.isoformat(),
    }
    reset_seconds = getattr(client, "quota_reset_seconds", None)
    if reset_seconds is not None:
        snapshot["reset_at"] = (now + timedelta(seconds=int(reset_seconds))).isoformat()
    return snapshot


def record_from_client(client: Any, *, now: Optional[datetime] = None) -> None:
    """Salva l'ultimo valore visto dal client. Un errore del bucket non ferma mai il job."""
    snapshot = snapshot_from_client(client, now=now)
    if snapshot is None:
        return
    try:
        state = bucket_store.get_json(STATE_KEY, default={})
        state = state if isinstance(state, dict) else {}
        state.update(snapshot)
        bucket_store.put_json(STATE_KEY, state)
    except Exception as exc:  # noqa: BLE001 - lo stato e' solo informativo
        logger.warning("Impossibile salvare la quota SportAPI7 sul bucket: %s", type(exc).__name__)


def read_snapshot() -> dict[str, Any]:
    try:
        state = bucket_store.get_json(STATE_KEY, default={})
    except Exception:  # noqa: BLE001
        return {}
    return state if isinstance(state, dict) else {}


def known_remaining(snapshot: dict[str, Any], *, now: Optional[datetime] = None) -> Optional[int]:
    """Rimaste dell'ultimo snapshot, solo se il mese non si e' ancora rinnovato (altrimenti None)."""
    remaining = snapshot.get("remaining")
    reset_at = _parse(snapshot.get("reset_at"))
    if not isinstance(remaining, int) or reset_at is None:
        return None
    return remaining if reset_at > (now or datetime.now(timezone.utc)) else None


def summary(snapshot: dict[str, Any], *, reserve: int, now: Optional[datetime] = None) -> dict[str, Any]:
    """Numeri per Impostazioni: usate, rimaste, riserva, disponibili per noi, rinnovo."""
    now = now or datetime.now(timezone.utc)
    remaining = snapshot.get("remaining")
    if not isinstance(remaining, int):
        return {"available": False, "reserve_calls": reserve}
    limit = snapshot.get("limit") if isinstance(snapshot.get("limit"), int) and snapshot["limit"] > 0 else DEFAULT_MONTHLY_LIMIT
    reset_at = _parse(snapshot.get("reset_at"))
    renewed = reset_at is not None and reset_at <= now
    used = max(limit - remaining, 0)
    return {
        "available": True,
        "monthly_limit": limit,
        "remaining": remaining,
        "used": used,
        "used_percentage": round(min(used / limit * 100, 100.0), 1),
        "reserve_calls": reserve,
        "usable_remaining": max(remaining - reserve, 0),
        "reserve_threshold_percentage": round(max(limit - reserve, 0) / limit * 100, 1),
        "reserve_reached": remaining <= reserve,
        "reset_at": snapshot.get("reset_at"),
        "renewed_since_snapshot": renewed,
        "updated_at": snapshot.get("updated_at"),
    }


def _parse(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
