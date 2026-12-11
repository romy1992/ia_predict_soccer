"""Client HTTP SportAPI7 via RapidAPI.

La chiave si legge solo da `RAPIDAPI_KEY`. Non viene scritta nei log, nei messaggi di errore o nel payload.
Ogni risposta, 404 compreso, consuma quota: `requests_made` le conta tutte.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_HOST = "sportapi7.p.rapidapi.com"
_RETRY_STATUS = {429, 500, 502, 503, 504}


class SportApi7Error(RuntimeError):
    pass


class SportApi7AuthError(SportApi7Error):
    """401 o 403: la chiave manca o il piano non autorizza l'endpoint. Nessun retry."""


class SportApi7QuotaError(SportApi7Error):
    """429 per quota mensile esaurita: riprovare non serve."""


class SportApi7ReserveError(SportApi7QuotaError):
    """Rimaste <= riserva per l'altro progetto che usa la stessa chiave: il client non chiama piu'."""


class SportApi7UnavailableError(SportApi7Error):
    """429 (limite al secondo) o 5xx ancora in corso dopo i retry."""


class SportApi7Client:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        host: Optional[str] = None,
        timeout_seconds: int = 20,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        transport: Optional[Callable[..., tuple[int, Any]]] = None,
        sleep: Callable[[float], None] = time.sleep,
        reserve: int = 0,
        known_remaining: Optional[int] = None,
    ):
        self.api_key = os.environ.get("RAPIDAPI_KEY", "") if api_key is None else api_key
        self.host = (host or os.environ.get("SPORTAPI7_RAPIDAPI_HOST") or DEFAULT_HOST).strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._transport = transport or self._http_transport
        self._sleep = sleep
        self.requests_made = 0
        # Chiamate rimaste nel mese (header RapidAPI dell'ultima risposta, o l'ultimo valore salvato
        # passato in `known_remaining`); None finche' non si sa.
        self.quota_remaining: Optional[int] = known_remaining
        self.quota_limit: Optional[int] = None
        self.quota_reset_seconds: Optional[int] = None
        # Chiamate da lasciare all'altro progetto che usa la stessa chiave (0 = nessun limite).
        self.reserve = max(int(reserve), 0)
        self._cache: dict[str, Any] = {}

    def seasons(self, unique_tournament_id: int) -> Any:
        return self.get(f"/api/v1/unique-tournament/{int(unique_tournament_id)}/seasons")

    def events(self, unique_tournament_id: int, season_id: int, *, direction: str = "next", page: int = 0) -> Any:
        if direction not in {"next", "last"}:
            raise ValueError("direction deve essere 'next' o 'last'")
        return self.get(
            f"/api/v1/unique-tournament/{int(unique_tournament_id)}/season/{int(season_id)}"
            f"/events/{direction}/{int(page)}"
        )

    def statistics(self, event_id: int) -> Any:
        return self.get(f"/api/v1/event/{int(event_id)}/statistics")

    def lineups(self, event_id: int) -> Any:
        return self.get(f"/api/v1/event/{int(event_id)}/lineups")

    def get(self, path: str) -> Any:
        if not self.api_key:
            raise SportApi7AuthError("RAPIDAPI_KEY non configurata")
        if path in self._cache:
            return self._cache[path]
        if self.reserve and self.quota_remaining is not None and self.quota_remaining <= self.reserve:
            raise SportApi7ReserveError(
                f"SportAPI7: restano {self.quota_remaining} chiamate, riserva per l'altro progetto {self.reserve}"
            )

        last_status = None
        for attempt in range(1, self.max_retries + 1):
            status, payload = self._transport(path)
            self.requests_made += 1
            last_status = status
            if status in {401, 403}:
                logger.warning("SportAPI7 auth rifiutata status=%s path=%s", status, path)
                raise SportApi7AuthError(f"SportAPI7 ha risposto {status} su {path}{_detail(payload)}")
            if status == 404:
                logger.info("SportAPI7 404 path=%s", path)
                self._cache[path] = None
                return None
            if status == 429 and _monthly_quota(payload):
                logger.warning("SportAPI7 quota mensile esaurita path=%s", path)
                raise SportApi7QuotaError(f"SportAPI7: quota mensile esaurita su {path}")
            if status in _RETRY_STATUS:
                logger.warning("SportAPI7 status=%s attempt=%s path=%s", status, attempt, path)
                if attempt >= self.max_retries:
                    raise SportApi7UnavailableError(
                        f"SportAPI7 ha risposto {status} su {path} dopo {attempt} tentativi"
                    )
                self._sleep(self.backoff_seconds * (2 ** (attempt - 1)))
                continue
            if status >= 400:
                logger.warning("SportAPI7 status=%s path=%s", status, path)
                raise SportApi7Error(f"SportAPI7 ha risposto {status} su {path}")
            if not isinstance(payload, dict):
                raise SportApi7Error(f"SportAPI7 ha risposto con un JSON non oggetto su {path}")
            self._cache[path] = payload
            return payload
        raise SportApi7UnavailableError(f"SportAPI7 nessuna risposta valida su {path} (ultimo status {last_status})")

    def _http_transport(self, path: str) -> tuple[int, Any]:
        try:
            response = requests.get(
                f"https://{self.host}{path}",
                headers={"x-rapidapi-host": self.host, "x-rapidapi-key": self.api_key},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            logger.warning("SportAPI7 rete path=%s err=%s", path, type(exc).__name__)
            return 503, None
        remaining = _header_int(response.headers, "X-Ratelimit-Requests-Remaining")
        if remaining is not None:
            self.quota_remaining = remaining
        self.quota_limit = _header_int(response.headers, "X-Ratelimit-Requests-Limit") or self.quota_limit
        reset = _header_int(response.headers, "X-Ratelimit-Requests-Reset")
        self.quota_reset_seconds = reset if reset is not None else self.quota_reset_seconds
        try:
            body = response.json()
        except ValueError:
            body = None
        return response.status_code, body


def _header_int(headers: Any, name: str) -> Optional[int]:
    value = headers.get(name)
    text = str(value).strip() if value is not None else ""
    return int(text) if text.lstrip("-").isdigit() else None


def _detail(payload: Any) -> str:
    """Messaggio di RapidAPI (es. "You are not subscribed to this API."), mai la chiave."""
    message = payload.get("message") if isinstance(payload, dict) else None
    return f": {message[:200]}" if isinstance(message, str) and message else ""


def _monthly_quota(payload: Any) -> bool:
    message = payload.get("message") if isinstance(payload, dict) else None
    return isinstance(message, str) and "quota" in message.lower()
