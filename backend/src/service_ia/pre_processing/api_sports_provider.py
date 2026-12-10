from __future__ import annotations

import itertools
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests

from src.jobs.api_quota_state import record_quota_snapshot, record_status_snapshot
from src.service_ia.config.app_config import load_app_config
from src.service_ia.utility.resilience import CircuitBreaker, backoff_delay

# Quota API-Sports nel log: la prima richiesta e poi una ogni QUOTA_LOG_EVERY.
QUOTA_LOG_EVERY = 50
_QUOTA_LOG_COUNTER = itertools.count()

_RETRY_AFTER_CAP_SECONDS = 120.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class ApiSportsProviderConfig:
    base_url: str
    api_key: str
    timeout_seconds: int = 20
    max_retries: int = 3
    # Base del backoff ESPONENZIALE con jitter (attesa prima del tentativo
    # n+1: fra meta' e l'intero di `base * 2^(n-1)`, con tetto a
    # `retry_backoff_max_seconds`). 0 = nessuna attesa (test).
    retry_backoff_seconds: float = 1.5
    retry_backoff_max_seconds: float = 30.0
    # Circuit breaker di processo: dopo N richieste consecutive fallite per
    # indisponibilita' (rete, 429/5xx, rate-limit al minuto mai rientrato) le
    # chiamate successive falliscono subito per `circuit_recovery_seconds`,
    # invece di consumare ogni volta `max_retries` timeout. 0 = disattivato.
    circuit_failure_threshold: int = 5
    circuit_recovery_seconds: float = 60.0


class ApiSportsQuotaExceededError(RuntimeError):
    """Sollevata quando API-Sports risponde HTTP 200 ma con un payload
    `errors` non vuoto (es. quota giornaliera/piano esaurito). API-Sports
    NON usa un vero status code 4xx per questo caso - senza un controllo
    esplicito del campo `errors`, il chiamante vede solo `response: []` e
    scambia "quota finita" per "nessuna partita trovata" (bug diagnosticato
    2026-09-05: ore di debug per capire perche' fixtures_seen restava 0 per
    QUALSIASI lega/stagione/data, quota daily gia' esaurita dai test)."""


class ApiSportsUnavailableError(RuntimeError):
    """Sollevata quando i retry si esauriscono senza una risposta valida
    (rate-limit al minuto persistente, 429/5xx ripetuti, errori di rete).

    Bug fix 2026-09-15: PRIMA, esaurito `max_retries`, `request()` faceva
    `return []` - cioe' restituiva ESATTAMENTE lo stesso valore che significa
    "nessuna partita per questa lega/data". E' lo stesso difetto di fondo che
    `ApiSportsQuotaExceededError` aveva risolto per la quota giornaliera, ma
    lasciato aperto su tutti gli altri modi di fallire. Le conseguenze sono
    peggiori di una semplice riga di log mancante:

      - `download_import_matches` incrementava `fixtures_seen += len([])`,
        chiudeva la lega senza errori e il job finiva `success` con
        `failed=0`, `errors=[]`: nessuna traccia che un intero campionato
        non fosse stato importato;
      - `SettlementService` non trovava le partite da riconciliare e le
        lasciava indietro;
      - le partite mai aggiornate restavano a `NS` con il calcio d'inizio
        nel passato, cioe' la riga che la Dashboard mostrava "In diretta".

    Chi preferisce il comportamento tollerante (una lega che fallisce non
    deve fermare il batch) la intercetta esplicitamente: e' quello che fa
    `download_import_matches`, che la registra in `report['errors']` e
    continua con le altre leghe - la differenza e' che ora il fallimento
    resta SCRITTO da qualche parte invece di sparire."""


class ApiSportsCircuitOpenError(ApiSportsUnavailableError):
    """Sollevata SENZA chiamare il provider quando il circuit breaker e'
    aperto. E' una `ApiSportsUnavailableError`: chi gia' gestisce
    l'indisponibilita' (es. `download_import_matches`, che registra la lega
    fallita e continua) non deve cambiare nulla, ma il fallimento arriva
    subito invece che dopo `max_retries` timeout per ogni richiesta."""


class ApiSportsProvider:
    """Provider API-Sports con retry (backoff esponenziale + jitter), circuit
    breaker e gestione centralizzata del rate limit."""

    def __init__(self, config: Optional[ApiSportsProviderConfig] = None):
        # Garantisce il caricamento di properties/config.env anche in esecuzione locale.
        load_app_config()

        if config is None:
            config = ApiSportsProviderConfig(
                base_url=(os.environ.get("API_SPORTS_BASE") or "").rstrip("/"),
                api_key="",  # vuota = si legge dal DB a ogni richiesta (secret_store)
                retry_backoff_max_seconds=_env_float("API_SPORTS_RETRY_BACKOFF_MAX_SECONDS", 30.0),
                circuit_failure_threshold=int(_env_float("API_SPORTS_CIRCUIT_FAILURE_THRESHOLD", 5)),
                circuit_recovery_seconds=_env_float("API_SPORTS_CIRCUIT_RECOVERY_SECONDS", 60.0),
            )
        self.config = config
        self._breaker = CircuitBreaker(
            failure_threshold=config.circuit_failure_threshold,
            recovery_seconds=config.circuit_recovery_seconds,
        )

    @property
    def circuit_state(self) -> str:
        return self._breaker.state

    def _retry_delay(self, attempt: int, response: Optional[requests.Response] = None) -> float:
        delay = backoff_delay(
            attempt,
            base_seconds=self.config.retry_backoff_seconds,
            max_seconds=self.config.retry_backoff_max_seconds,
        )
        if response is not None and self.config.retry_backoff_seconds > 0:
            # `Retry-After` (secondi) del provider vince sul backoff calcolato,
            # con un tetto: un valore anomalo non deve bloccare un job per ore.
            headers = getattr(response, "headers", None) or {}
            try:
                retry_after = float(headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                retry_after = 0.0
            if retry_after > 0:
                delay = max(delay, min(retry_after, _RETRY_AFTER_CAP_SECONDS))
        return delay

    def _sleep_before_retry(self, attempt: int, response: Optional[requests.Response] = None) -> None:
        delay = self._retry_delay(attempt, response)
        if delay > 0:
            time.sleep(delay)

    def _unavailable(self, message: str) -> ApiSportsUnavailableError:
        """Registra il fallimento sul circuit breaker e costruisce l'eccezione."""
        if self._breaker.record_failure():
            logging.error(
                "API-Sports circuit breaker APERTO dopo %s richieste fallite consecutive: "
                "chiamate sospese per %ss",
                self.config.circuit_failure_threshold,
                self.config.circuit_recovery_seconds,
            )
        return ApiSportsUnavailableError(message)

    def _api_key(self) -> str:
        if self.config.api_key:
            return self.config.api_key
        from src.service_ia.config.secret_store import get_secret

        return get_secret("api_sports_key")

    def request(self, path: str, params: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        api_key = self._api_key()
        if not self.config.base_url or not api_key:
            logging.warning("API-Sports config non completa: base_url o api_key mancante")
            return []

        if not self._breaker.allow_request():
            raise ApiSportsCircuitOpenError(
                f"API-Sports temporaneamente sospeso (circuit breaker aperto) su '{path}': "
                f"nuovo tentativo fra circa {self._breaker.seconds_until_retry():.0f}s"
            )

        url = f"{self.config.base_url}/{path.lstrip('/')}"
        request_params = dict(params or {})
        headers = {"x-apisports-key": api_key}

        try:
            rows = self._request_with_retries(path=path, url=url, headers=headers, request_params=request_params)
        except ApiSportsUnavailableError:
            raise
        except Exception:
            # Quota esaurita o errore inatteso: nessun verdetto sulla salute
            # del provider, si libera solo l'eventuale sonda half-open.
            self._breaker.release_probe()
            raise
        self._breaker.record_success()
        return rows

    def _request_with_retries(
        self,
        *,
        path: str,
        url: str,
        headers: dict[str, str],
        request_params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = requests.get(
                    url=url,
                    headers=headers,
                    params=request_params,
                    timeout=self.config.timeout_seconds,
                )
            except requests.RequestException as exc:
                logging.warning("API-Sports request error attempt=%s path=%s err=%s", attempt, path, exc)
                if attempt >= self.config.max_retries:
                    raise self._unavailable(
                        f"API-Sports irraggiungibile su '{path}' dopo {attempt} tentativi: {exc}"
                    ) from exc
                self._sleep_before_retry(attempt)
                continue

            # Legge il body SUBITO (anche su status_code non-200): serve per
            # distinguere, PRIMA di decidere se aspettare/andare in retry,
            # la quota GIORNALIERA esaurita (permanente, campo `errors` con
            # chiave "requests") dal rate-limit AL MINUTO (transitorio,
            # chiave "rateLimit" - vedi `_is_daily_quota_error`).
            payload = self._safe_json(response)
            errors = payload.get("errors") if isinstance(payload, dict) else None
            is_daily_quota_error = errors is not None and self._is_daily_quota_error(errors)

            # BUGFIX 2026-09-06: gli header x-ratelimit-* sono catturati per
            # OGNI risposta (anche errori), MA lo sleep(60) per rate-limit al
            # MINUTO viene saltato quando la quota GIORNALIERA e' comunque
            # esaurita - aspettare un minuto non serve a nulla se il giorno
            # non si e' ancora resettato, e prima questo blocco il thread
            # inutilmente PRIMA di fallire comunque con la stessa eccezione.
            self._handle_quota_headers(response, skip_minute_sleep=is_daily_quota_error)

            if is_daily_quota_error:
                logging.error("API-Sports quota GIORNALIERA esaurita path=%s errors=%s", path, errors)
                self._mark_quota_exhausted(response, errors)
                raise ApiSportsQuotaExceededError(str(errors))

            if errors and not self._is_rate_limit_error(errors):
                # Errore della singola richiesta (piano, parametri, token):
                # ritentare non serve e non e' un problema di quota.
                logging.warning("API-Sports errore non di quota path=%s errors=%s", path, errors)
                # Il provider ha risposto: e' un rifiuto di QUESTA richiesta,
                # non un segnale di indisponibilita' - non conta per il breaker.
                self._breaker.release_probe()
                raise ApiSportsUnavailableError(
                    f"API-Sports ha rifiutato '{path}': {self._format_errors(errors)}"
                )

            if errors:
                # BUGFIX 2026-09-06: rate-limit AL MINUTO (chiave
                # "rateLimit", NON "requests") e' TRANSITORIO - la finestra
                # si resetta da sola, non e' la stessa cosa della quota
                # giornaliera esaurita. Diagnosticato da jobs_history.jsonl:
                # l'header/daily_remaining osservato PRIMA di questo errore
                # era ancora alto (es. 5161/7500) eppure veniva loggato
                # "quota giornaliera esaurita" e la fixture abbandonata per
                # sempre - invece di essere ritentata dopo una breve pausa,
                # come qualunque altro errore transitorio (429/5xx sotto).
                # Con 18 campionati e centinaia di fixture per "Aggiorna
                # tutto", questo blip sporadico colpiva ripetutamente,
                # abbandonando fixture che sarebbero andate a buon segno al
                # tentativo successivo.
                logging.warning(
                    "API-Sports rate-limit transitorio (minuto) path=%s attempt=%s errors=%s",
                    path,
                    attempt,
                    errors,
                )
                if attempt >= self.config.max_retries:
                    raise self._unavailable(
                        f"API-Sports rate-limit al minuto non rientrato su '{path}' "
                        f"dopo {attempt} tentativi: {self._format_errors(errors)}"
                    )
                self._sleep_before_retry(attempt, response)
                continue

            if response.status_code in {429, 500, 502, 503, 504}:
                logging.warning(
                    "API-Sports status=%s attempt=%s path=%s",
                    response.status_code,
                    attempt,
                    path,
                )
                if attempt >= self.config.max_retries:
                    raise self._unavailable(
                        f"API-Sports ha risposto {response.status_code} su '{path}' "
                        f"per {attempt} tentativi consecutivi"
                    )
                self._sleep_before_retry(attempt, response)
                continue

            return self._parse_response(path=path, payload=payload, response=response)

        # Irraggiungibile con la logica sopra (ogni ramo o ritorna o solleva
        # all'ultimo tentativo), ma se un domani un `continue` sfuggisse non
        # deve tornare una lista vuota indistinguibile da "nessun dato".
        raise self._unavailable(
            f"API-Sports: nessuna risposta valida su '{path}' dopo {self.config.max_retries} tentativi"
        )

    @staticmethod
    def _safe_json(response: requests.Response) -> Optional[dict[str, Any]]:
        try:
            return response.json()
        except ValueError:
            return None

    @staticmethod
    def _is_daily_quota_error(errors: Any) -> bool:
        """Distingue la quota GIORNALIERA/di piano esaurita (permanente fino
        al reset del giorno successivo) dal rate-limit AL MINUTO (transitorio
        - vedi `request()`). API-Sports usa chiavi diverse nel campo
        `errors` del payload per i due casi: `"requests"` per la quota
        giornaliera, `"rateLimit"` per il limite al minuto. Se `errors` non
        e' un dict riconoscibile (formato inatteso), trattiamo in modo
        CONSERVATIVO come quota giornaliera - mai un retry infinito su un
        errore sconosciuto non ancora osservato/documentato. Un `errors`
        vuoto/falsy (nessun errore) non e' MAI quota esaurita."""
        if not errors:
            return False
        if isinstance(errors, dict):
            keys = {str(k).lower() for k in errors.keys()}
            if "requests" in keys:
                return True
            if keys.issubset({"ratelimit"}):
                return False
            # Altre chiavi (es. "plan", "token", "fixture", "date"): errore
            # di QUESTA richiesta, non quota esaurita - a meno che il testo
            # non parli di limite giornaliero. Segnarla come quota metteva
            # in pausa tutti i job per un parametro sbagliato.
            text = " ".join(str(v) for v in errors.values()).lower()
            return "request limit" in text or "limit for the day" in text
        return True

    @staticmethod
    def _is_rate_limit_error(errors: Any) -> bool:
        """Solo rate-limit al minuto (transitorio, vale il retry)."""
        if not isinstance(errors, dict):
            return bool(errors)
        return {str(k).lower() for k in errors.keys()}.issubset({"ratelimit"})

    def _parse_response(
        self,
        path: str,
        response: requests.Response,
        payload: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        # NOTA: gli header x-ratelimit-* e il controllo `errors` sono gia'
        # gestiti in `request()` per OGNI risposta (anche 429/5xx/quota) -
        # qui arriviamo SOLO con una risposta 200 "pulita" (nessun errors).
        if response.status_code != 200:
            logging.warning("API-Sports non-200 path=%s status=%s", path, response.status_code)
            return []

        if payload is None:
            payload = self._safe_json(response)
        if payload is None:
            logging.warning("API-Sports payload non JSON path=%s", path)
            return []

        rows = payload.get("response") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return []
        return rows

    @staticmethod
    def _handle_quota_headers(response: requests.Response, skip_minute_sleep: bool = False) -> None:
        remaining_daily = int(response.headers.get("x-ratelimit-requests-remaining", 0) or 0)
        daily_limit = int(response.headers.get("x-ratelimit-requests-limit", 0) or 0)
        minute_limit = int(response.headers.get("x-ratelimit-limit", 0) or 0)
        minute_remaining = int(response.headers.get("x-ratelimit-remaining", 0) or 0)

        # Una riga a richiesta erano centinaia per giro: la quota completa resta nel pannello (snapshot sotto).
        log = logging.info if next(_QUOTA_LOG_COUNTER) % QUOTA_LOG_EVERY == 0 else logging.debug
        log(
            "API-Sports quota daily_remaining=%s/%s minute_remaining=%s/%s",
            remaining_daily,
            daily_limit,
            minute_remaining,
            minute_limit,
        )
        record_quota_snapshot(
            daily_remaining=remaining_daily,
            daily_limit=daily_limit or None,
            minute_remaining=minute_remaining,
            minute_limit=minute_limit,
        )

        if skip_minute_sleep:
            return

        if minute_limit > 0 and minute_remaining <= 0:
            logging.info("API-Sports minute quota esaurita: sleep 60s")
            time.sleep(60)

    @staticmethod
    def _format_errors(errors: Any) -> str:
        """API-Sports restituisce `errors` come dict (es. `{"requests":
        "You have reached..."}`) o lista: qui estraiamo solo il testo
        leggibile, invece del repr Python grezzo (es. "{'requests': '...'}")
        che finirebbe altrimenti mostrato cosi' com'e' in UI."""
        if isinstance(errors, dict):
            return " | ".join(str(v) for v in errors.values())
        if isinstance(errors, list):
            return " | ".join(str(v) for v in errors)
        return str(errors)

    @staticmethod
    def _mark_quota_exhausted(response: requests.Response, errors: Any) -> None:
        """Marca lo stato condiviso come quota giornaliera esaurita AL 100%.

        Il campo `errors` nel body (qualsiasi endpoint, non solo dati) e'
        l'UNICA fonte davvero autoritativa: diagnosticato 2026-09-05 che
        l'header `x-ratelimit-requests-remaining` puo' riportare un valore
        "sano" (es. 7499 rimanenti su 7500) sulla STESSA risposta HTTP che
        nel body dice esplicitamente "You have reached the request limit
        for the day" - il provider evidentemente enforcea il blocco con un
        contatore diverso da quello esposto in quell'header, che quindi
        NON puo' essere usato da solo per decidere se la quota e' finita.
        Qui forziamo current=limit (100%) usando `x-ratelimit-requests-
        limit` se disponibile (il valore del PIANO, quello sì coerente
        con l'account reale)."""
        daily_limit = int(response.headers.get("x-ratelimit-requests-limit", 0) or 0) or None
        logging.error("API-Sports quota giornaliera esaurita (fonte: body errors): %s", errors)
        record_status_snapshot(
            requests_current=daily_limit,
            requests_limit_day=daily_limit,
            plan=None,
            active=None,
            error_message=ApiSportsProvider._format_errors(errors),
        )

    def get_status(self) -> Optional[dict[str, Any]]:
        """Interroga l'endpoint UFFICIALE `GET /status` di API-Sports:
        a differenza degli header `x-ratelimit-*` (osservati PASSIVAMENTE
        solo quando il codice fa una chiamata dati attraverso questo
        provider, quindi cieco a consumi avvenuti altrove, E dimostrato
        inaffidabile per il solo dato "remaining" - vedi
        `_mark_quota_exhausted`), questo endpoint restituisce
        `requests.current`/`requests.limit_day`: il consumo REALE e
        autoritativo della subscription, ESATTAMENTE lo stesso numero
        mostrato sulla dashboard account di api-sports.io.

        Usato SOLO su richiesta esplicita (bottone "Aggiorna" in
        Impostazioni -> `POST /settings/quota/refresh`), mai in polling
        automatico, per non consumare una chiamata reale ad ogni refresh
        periodico. Ritorna `None` solo per veri fallimenti (rete, config
        mancante, payload del tutto inatteso) - il chiamante ricade
        sull'ultimo snapshot noto."""
        api_key = self._api_key()
        if not self.config.base_url or not api_key:
            logging.warning("API-Sports config non completa: base_url o api_key mancante")
            return None

        url = f"{self.config.base_url}/status"
        headers = {"x-apisports-key": api_key}
        try:
            response = requests.get(url=url, headers=headers, timeout=self.config.timeout_seconds)
        except requests.RequestException as exc:
            logging.warning("API-Sports /status request error: %s", exc)
            return None

        if response.status_code != 200:
            logging.warning("API-Sports /status non-200 status=%s", response.status_code)
            return None
        try:
            payload = response.json()
        except ValueError:
            logging.warning("API-Sports /status payload non JSON")
            return None

        if isinstance(payload, dict) and payload.get("errors"):
            # `/status` risponde 200 anche a quota esaurita, con
            # `response: []` (lista vuota, non il dict con `requests.*`
            # atteso) e il messaggio reale dentro `errors` - vedi
            # `_mark_quota_exhausted`. Questo E' il segnale che l'utente
            # cerca quando la barra sembra "sana" ma non lo e' davvero.
            #
            # BUGFIX 2026-09-06: se `errors` e' SOLO un rate-limit al
            # MINUTO (transitorio, chiave "rateLimit" - vedi
            # `_is_daily_quota_error`), NON marchiamo la quota come esaurita
            # (sporcherebbe lo stato con un falso 100%/None) - ritorniamo
            # invece un errore esplicito ma SENZA toccare l'ultimo snapshot
            # quota noto, cosi' il chiamante (pagina Impostazioni) puo'
            # mostrare "riprova tra un minuto" invece di "quota esaurita".
            errors = payload.get("errors")
            if not self._is_daily_quota_error(errors):
                logging.warning("API-Sports /status errore non di quota: %s", errors)
                return {
                    "requests_current": None,
                    "requests_limit_day": None,
                    "plan": None,
                    "active": None,
                    "error_message": self._format_errors(errors) + " (temporaneo, riprova tra un minuto)",
                }
            logging.error("API-Sports /status errors=%s", errors)
            self._mark_quota_exhausted(response, errors)
            daily_limit = int(response.headers.get("x-ratelimit-requests-limit", 0) or 0) or None
            return {
                "requests_current": daily_limit,
                "requests_limit_day": daily_limit,
                "plan": None,
                "active": None,
                "error_message": self._format_errors(errors),
            }

        self._handle_quota_headers(response)

        data = payload.get("response") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None

        requests_info = data.get("requests") if isinstance(data.get("requests"), dict) else {}
        subscription = data.get("subscription") if isinstance(data.get("subscription"), dict) else {}
        current = requests_info.get("current")
        limit_day = requests_info.get("limit_day")
        result = {
            "requests_current": current if isinstance(current, int) else None,
            "requests_limit_day": limit_day if isinstance(limit_day, int) else None,
            "plan": subscription.get("plan"),
            "active": subscription.get("active"),
        }
        record_status_snapshot(**result)
        return result

    def get_fixtures(self, **params: Any) -> list[dict[str, Any]]:
        return self.request(path="fixtures", params=params)

    def get_fixture_statistics(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="fixtures/statistics", params={"fixture": int(fixture_id)})

    def get_fixture_odds(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="odds", params={"fixture": int(fixture_id)})

    def get_fixture_events(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="fixtures/events", params={"fixture": int(fixture_id)})

    def get_fixture_lineups(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="fixtures/lineups", params={"fixture": int(fixture_id)})

    def get_fixture_players(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="fixtures/players", params={"fixture": int(fixture_id)})

    def get_predictions(self, fixture_id: int) -> list[dict[str, Any]]:
        return self.request(path="predictions", params={"fixture": int(fixture_id)})
