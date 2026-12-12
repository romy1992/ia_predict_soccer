from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from src.api import auth
from src.api.dashboard_service import DashboardService
from src.api.model_diagnostics_service import ModelDiagnosticsService
from src.api.oracle_match_detail_service import OracleMatchDetailService
from src.api.schemas import (
    AuthMeResponse,
    DataQualityResponse,
    DatabaseHealthResponse,
    ApiQuotaResponse,
    SportApi7QuotaResponse,
    BettingStatisticsResponse,
    BetslipGenerateResponse,
    BetslipPoolResponse,
    BetslipProposalListResponse,
    DashboardAvailableDatesResponse,
    DashboardBundleResponse,
    DashboardDayResponse,
    DashboardLiveResponse,
    DashboardMatchDetailResponse,
    DashboardOverviewResponse,
    HealthResponse,
    IsolatedMarketsResponse,
    IsolatedMarketsUpdateRequest,
    JobDailyRefreshRequest,
    JobDataQualityReportRequest,
    JobFutureSyncRequest,
    JobImportRequest,
    JobLiveSyncRequest,
    JobModelConsensusRefreshRequest,
    JobOfficialCaptureRequest,
    JobScorerRequest,
    JobPredictionSnapshotRefreshRequest,
    JobResponse,
    JobRetrainRequest,
    JobScheduleResponse,
    JobScheduleUpdateRequest,
    JobSettingsResponse,
    JobSettingsUpdateRequest,
    JobSettlementRequest,
    JobStatusResponse,
    JobTeamRatingRefreshRequest,
    JobTodayUpdateRequest,
    JobsHistoryResponse,
    LiveFixtureEventsResponse,
    LiveFixtureStatisticsResponse,
    LiveFixturesResponse,
    ChangeCredentialsRequest,
    UpdateProviderKeyRequest,
    LoginRequest,
    LoginResponse,
    MetricsResponse,
    ModelConsensusResponse,
    ModelDiagnosticsResponse,
    ModelLegendEntry,
    ModelLegendResponse,
    ModelRegistryOverviewResponse,
    MonitoringAlertsResponse,
    MonitoringOverviewResponse,
    OracleMatchDetailResponse,
    OfficialClvResponse,
    OfficialBetslipListResponse,
    OfficialBetslipStatisticsResponse,
    OfficialPerformanceResponse,
    PaperPnlResponse,
    PredictRequest,
    PredictResponse,
    PredictionLedgerLogRequest,
    PredictionLedgerResponse,
    PredictionLogResponse,
    PredictionSettlementResponse,
    PromotionEvaluationResponse,
    PromotionHistoryResponse,
    PromotionRequest,
    PromotionResponse,
    RecomputePredictionsRequest,
    RecomputePredictionsResponse,
    RollbackRequest,
)
from src.data.quality_report_service import DataQualityService
from src.ml.ensemble.model_consensus import build_model_consensus_for_fixture
from src.ml.monitoring.monitoring_service import MonitoringService
from src.ml.registry.promotion_policy import DEFAULT_PROMOTION_POLICY
from src.ml.serving.feature_profiles import build_model_input, feature_set_of_run, source_market
from src.oracle.betslip.pick_pool import PickPoolPolicy
from src.oracle.betslip.pick_pool_service import PickPoolService
from src.oracle.betslip.betslip_service import BetslipService
from src.oracle.betslip.official_betslip_service import OfficialBetslipService
from src.oracle.betslip.proposal_snapshot_service import BetslipProposalSnapshotService
from src.oracle.betting_statistics_service import BettingStatisticsService
from src.oracle.decision_engine.decision_policy import DEFAULT_DECISION_POLICY, DEFAULT_THRESHOLDS, evaluate_decision
from src.oracle.decision_engine.line_market_signal_policy import (
    LINE_MARKET_SIGNAL_POLICY_VERSION,
    LINE_MARKET_SIGNAL_THRESHOLDS,
    SIGNAL_DISABLED_MARKETS,
)
from src.oracle.decision_engine.over_signal_policy import OVER_SIGNAL_POLICY_VERSION, OVER_SIGNAL_THRESHOLDS
from src.oracle.ledger.ledger_service import PredictionLedgerService
from src.oracle.ledger.official_clv_service import OfficialClvService
from src.oracle.ledger.official_performance_service import OFFICIAL_COHORT, OfficialPerformanceService
from src.repository.base.database_audit import get_database_audit
from src.repository.odds_snapshot_repository import OddsSnapshotRepository
from src.data.live.live_sync_job import run_manual_live_sync
from src.repository.live_data_repository import LiveDataRepository
from src.jobs.api_quota_state import get_quota_snapshot
from src.jobs.job_history import JobHistory
from src.jobs.job_settings import (
    JOB_DEFINITIONS,
    get_quota_pause_state,
    list_job_definitions,
    reset_job_schedule,
    resolve_job_schedule,
    remember_operator_toggles_during_pause,
    sync_job_settings_with_quota,
    update_job_schedule,
    update_job_settings,
)
from src.oracle.betslip.market_isolation_policy import get_isolated_markets, set_isolated_markets
from src.jobs.scheduler import (
    run_daily_refresh,
    run_data_quality_report,
    run_manual_future_sync,
    run_manual_import,
    run_manual_retrain,
    run_manual_settlement,
    run_manual_today_update,
    run_model_consensus_refresh,
    run_official_prediction_capture,
    run_closing_odds_capture,
    run_sportapi7_predicted_lineups,
    run_player_cards_predictions,
    run_player_cards_training,
    run_scorer_predictions,
    run_scorer_training,
    run_prediction_snapshot_refresh,
    run_team_rating_refresh,
)
from src.service_ia.config.app_config import load_app_config
from src.service_ia.pre_processing.api_sports_provider import ApiSportsProvider
from src.service_ia.pre_processing.settlement_service import SettlementService
from src.service_ia.training.market_service.filter_market_service import FilterMarketService
from src.service_ia.training.model_paths import resolve_model_key
from src.storage import bucket_store
from src.service_ia.training.model_registry import ModelRegistry
from src.service_ia.training.prediction_logger import PredictionLogger
from src.api import players_routes

from src.log_noise import quiet_noisy_logs  # noqa: E402

# Righe ripetitive (DEBUG di botocore, avvisi di scikit-learn) oltre il limite di Railway di 500 righe/s.
quiet_noisy_logs()

app = FastAPI(title="Soccer ML Platform API", version="0.1.0")
app.include_router(players_routes.router)


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS")
    if raw:
        values = [item.strip() for item in raw.split(",") if item.strip()]
        if values:
            return values
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

@app.middleware("http")
async def _require_auth_cookie(request: Request, call_next):
    """Allowlist esplicita (`auth.PUBLIC_PATHS`) + nega tutto il resto:
    cosi' ogni nuovo endpoint futuro resta protetto di default, senza
    bisogno di ricordarsi di aggiungere una dependency per route (nessun
    pattern Depends() esisteva nel progetto prima di questo)."""
    if request.url.path not in auth.PUBLIC_PATHS:
        if auth.agent_token_valid(request.headers.get(auth.AGENT_TOKEN_HEADER)):
            if request.url.path.startswith(auth.AGENT_BLOCKED_PREFIXES):
                return JSONResponse(status_code=403, content={"detail": "Non consentito all'agente"})
            return await call_next(request)
        # Accesso con `X-Service-Key` per altri progetti (FantAppero) dismesso: anche /players/* richiede il login.
        token = request.cookies.get(auth.AUTH_COOKIE_NAME)
        username = auth.decode_valid_token(token)
        if username is None:
            return JSONResponse(status_code=401, content={"detail": "Non autenticato"})
    return await call_next(request)


@app.middleware("http")
async def _unhandled_as_json(request: Request, call_next):
    """Un'eccezione non gestita esce da CORS e il browser la mostra come
    "Failed to fetch" (nessun header Access-Control-Allow-Origin sulla 500
    generata dal proxy). Qui la trasformiamo in JSON prima di CORS."""
    try:
        return await call_next(request)
    except Exception:
        logging.exception("Errore non gestito su %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Errore interno del server"})


# Ordine di registrazione (l'ultimo diventa il piu' esterno):
# auth -> errori JSON -> gzip -> CORS. CORS deve restare il piu' esterno
# cosi' anche 401 e 500 hanno gli header, altrimenti il browser legge un
# errore di rete generico ("Failed to fetch") invece del dettaglio.
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/auth/login", response_model=LoginResponse)
def login(payload: LoginRequest, response: Response) -> LoginResponse:
    creds = auth.current_credentials()
    if payload.username != creds.username or not auth.verify_password(
        payload.password, creds.password_hash
    ):
        raise HTTPException(status_code=401, detail="Credenziali non valide")
    token = auth.create_access_token(payload.username, creds.version)
    response.set_cookie(auth.AUTH_COOKIE_NAME, token, **auth.cookie_kwargs())
    return LoginResponse(username=payload.username)


@app.post("/auth/logout")
def logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(auth.AUTH_COOKIE_NAME)
    return {"ok": True}


@app.post("/auth/credentials", response_model=LoginResponse)
def update_credentials(payload: ChangeCredentialsRequest, response: Response) -> LoginResponse:
    """Cambia username e/o password del pannello. Richiede la password attuale
    (403, non 401: il frontend non deve leggerlo come sessione scaduta). I
    token precedenti smettono di valere; il cookie nuovo parte subito."""
    creds = auth.current_credentials()
    if not auth.verify_password(payload.current_password, creds.password_hash):
        raise HTTPException(status_code=403, detail="Password attuale errata")
    username = payload.new_username or creds.username
    password_hash = (
        auth.hash_password(payload.new_password) if payload.new_password else creds.password_hash
    )
    new = auth.save_override(username, password_hash, payload.new_password)
    token = auth.create_access_token(new.username, new.version)
    response.set_cookie(auth.AUTH_COOKIE_NAME, token, **auth.cookie_kwargs())
    return LoginResponse(username=new.username)


@app.get("/auth/credentials/reveal")
def reveal_credentials() -> dict:
    """Username e password in chiaro per l'"occhio" (protetto dal cookie di
    login). `password` e' null se non disponibile (l'ambiente ha solo l'hash:
    si popola al primo cambio password dal portale)."""
    creds = auth.current_credentials()
    return {"username": creds.username, "password": auth.reveal_password()}


@app.get("/settings/provider-keys")
def list_provider_keys() -> dict:
    from src.service_ia.config import secret_store

    items = []
    for name, (label, _env) in secret_store.PROVIDER_SECRETS.items():
        value = secret_store.get_secret(name)
        items.append({"name": name, "label": label, "configured": bool(value), "masked": secret_store.mask(value) if value else ""})
    return {"keys": items}


@app.get("/settings/provider-keys/{name}/reveal")
def reveal_provider_key(name: str) -> dict:
    from src.service_ia.config import secret_store

    if name not in secret_store.PROVIDER_SECRETS:
        raise HTTPException(status_code=404, detail="Chiave sconosciuta")
    return {"name": name, "value": secret_store.get_secret(name)}


@app.put("/settings/provider-keys/{name}")
def update_provider_key(name: str, payload: UpdateProviderKeyRequest) -> dict:
    from src.service_ia.config import secret_store

    if name not in secret_store.PROVIDER_SECRETS:
        raise HTTPException(status_code=404, detail="Chiave sconosciuta")
    creds = auth.current_credentials()
    if not auth.verify_password(payload.current_password, creds.password_hash):
        raise HTTPException(status_code=403, detail="Password attuale errata")
    secret_store.set_secret(name, payload.value.strip())
    return {"ok": True, "name": name}


@app.get("/auth/me", response_model=AuthMeResponse)
def auth_me(request: Request) -> AuthMeResponse:
    username = auth.decode_valid_token(request.cookies.get(auth.AUTH_COOKIE_NAME))
    return AuthMeResponse(username=username)


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


_TRAINING_SUMMARY_KEY = "best_models/training_summary.json"


def _run_prediction_snapshot_refresh_job(target_date: Optional[str], job_id: str) -> None:
    try:
        run_prediction_snapshot_refresh(target_date=target_date, job_id=job_id)
    except Exception:
        logging.exception("prediction_snapshot_refresh job %s failed", job_id)


def _run_team_rating_refresh_job(job_id: str) -> None:
    try:
        run_team_rating_refresh(job_id=job_id)
    except Exception:
        logging.exception("team_rating_refresh job %s failed", job_id)


def _run_model_consensus_refresh_job(
    days_ahead: Optional[int], recently_finished_days: Optional[int], job_id: str
) -> None:
    try:
        run_model_consensus_refresh(
            days_ahead=days_ahead, recently_finished_days=recently_finished_days, job_id=job_id
        )
    except Exception:
        logging.exception("model_consensus_refresh job %s failed", job_id)


async def _warm_serving_caches() -> None:
    """Pre-scalda le cache in-memory di processo (indice arbitro,
    registry modelli) ad ogni avvio del container, invece di lasciare che
    sia il primo click reale su Oracle Match Detail/Dashboard a pagarne il
    costo - misurato ~100s+ a freddo per il solo indice arbitro (query +
    replay sull'intero storico), osservato dall'operatore come "il primo
    click ci mette un casino, dal secondo in poi e' veloce". Import locale
    (lazy) per lo stesso motivo di `filter_market_service.py`: evitare un
    ciclo d'importazione a livello di modulo con `cards_market.py`.

    Eseguita come task asyncio schedulato DOPO il completamento dello
    startup event (vedi `_on_startup_schedule_warm_caches`), mai come
    thread daemon: un thread daemon puo' uccidere l'intero processo se il
    parent esce prima che finisca, e comunque non deve mai bloccare
    l'event loop che serve /health. Le chiamate bloccanti/sincrone sono
    delegate a un executor via `asyncio.to_thread` cosi' l'event loop
    resta libero di rispondere all'healthcheck e alle richieste reali per
    tutta la durata del prewarm (100s+)."""
    from src.ml.markets.cards.cards_market import get_cached_referee_index

    try:
        await asyncio.to_thread(get_cached_referee_index)
    except Exception:
        logging.exception("Prewarm indice arbitro fallito (non bloccante, si ricalcolera' al primo uso)")
    try:
        await asyncio.to_thread(lambda: ModelRegistry().list_active_markets())
    except Exception:
        logging.exception("Prewarm registry modelli fallito (non bloccante, si ricalcolera' al primo uso)")



# NOTE (rollback temporaneo): lo startup event che schedulava
# `_warm_serving_caches()` tramite `asyncio.create_task` e' stato rimosso
# perche' causava il crash del processo Uvicorn circa 1 minuto dopo il
# completamento dello startup (tutte le richieste HTTP tornavano
# "connection refused" nonostante i log mostrassero "Application startup
# complete"). La funzione `_warm_serving_caches` resta definita sopra ma
# non viene piu' invocata: la prima richiesta reale tornera' a pagare il
# costo del prewarm (100s+ a freddo), ma l'applicazione resta stabile e
# risponde alle richieste. Da investigare in futuro il motivo per cui il
# pattern asyncio.create_task rompeva l'event loop/processo.


def _load_summary() -> list[dict[str, Any]]:
    payload = bucket_store.get_json(_TRAINING_SUMMARY_KEY, default=[])
    return payload if isinstance(payload, list) else []


def _extract_probability(model: Any, X) -> tuple[int, float]:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        first = np.asarray(probs[0], dtype=float)
        if first.size >= 2:
            p1 = float(first[-1])
            pred = int(p1 >= 0.5)
            return pred, p1
        if first.size == 1:
            p = float(first[0])
            pred = int(p >= 0.5)
            return pred, p

    pred_raw = model.predict(X)
    pred = int(np.asarray(pred_raw).ravel()[0])
    return pred, float(pred)


@app.get("/")
def index() -> dict[str, str]:
    return {
        "service": app.title,
        "version": app.version,
        "docs": "/docs",
        "status": "ok",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/health/database", response_model=DatabaseHealthResponse)
def health_database() -> DatabaseHealthResponse:
    payload = get_database_audit()
    return DatabaseHealthResponse(**payload)


@app.get("/markets")
def markets() -> dict[str, list[str]]:
    # Alimenta SIA il filtro "Mercato" della Dashboard SIA il selettore
    # "Crea previsione manuale": esclude i mercati la cui produzione e'
    # finita in archivio/ (stessa distinzione di
    # ModelRegistry.list_active_markets(), gia' usata da Dashboard/
    # scheduler per non servire piu' un modello lasciato indietro dalla
    # riorganizzazione di best_models/ - es. under_over_4_5), cosi' non
    # restano selezionabili in nessuno dei due punti.
    active_markets = set(ModelRegistry().list_active_markets())
    # `LINE_MARKETS` (cards_line_X/corners_line_X, MARKET-05/06) e' un set
    # SEPARATO da `SUPPORTED_MARKETS` - senza includerlo qui questi mercati
    # non comparivano mai fra i filtri Dashboard ne' nel selettore "Crea
    # previsione manuale", nonostante siano gli unici Cards con un modello
    # davvero in production (bug segnalato 2026-09-28: badge "Cards
    # Over/Under X.5" visibili in tabella ma assenti dai filtri Mercato).
    all_markets = FilterMarketService.SUPPORTED_MARKETS | FilterMarketService.LINE_MARKETS
    values = sorted(m for m in all_markets if m in active_markets)
    return {"markets": values}


def _parse_iso_date(value: Optional[str]) -> date:
    if not value:
        return date.today()
    try:
        return datetime.fromisoformat(value).date()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Data non valida: {value}") from exc


def _parse_iso_datetime_optional(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Datetime non valido: {value}") from exc
    return parsed


def _parse_int_csv(value: Optional[str], field_name: str) -> Optional[list[int]]:
    if not value:
        return None

    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        return None

    parsed: list[int] = []
    for item in items:
        try:
            parsed.append(int(item))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Valore non valido per {field_name}: {item}") from exc
    return parsed


@app.get("/dashboard/overview", response_model=DashboardOverviewResponse)
def dashboard_overview(target_date: Optional[str] = None) -> DashboardOverviewResponse:
    service = DashboardService()
    payload = service.get_overview(target_date=_parse_iso_date(target_date))
    return DashboardOverviewResponse(**payload)


@app.get("/dashboard/bundle", response_model=DashboardBundleResponse)
def dashboard_bundle(
    target_date: Optional[str] = None,
    limit: int = 400,
    search: Optional[str] = None,
    force_refresh: bool = False,
) -> DashboardBundleResponse:
    payload = DashboardService().get_dashboard_bundle(
        target_date=_parse_iso_date(target_date),
        limit=limit,
        search_text=search,
        force_refresh=force_refresh,
    )
    return DashboardBundleResponse(**payload)


@app.get("/dashboard/available-dates", response_model=DashboardAvailableDatesResponse)
def dashboard_available_dates() -> DashboardAvailableDatesResponse:
    """Elenco date accumulato (dal giorno 1 di previsioni salvate ad oggi)
    usato da TopFilters al posto di un calendario libero."""
    service = DashboardService()
    payload = service.get_available_dates()
    return DashboardAvailableDatesResponse(**payload)


@app.get("/dashboard/live", response_model=DashboardLiveResponse)
def dashboard_live(
    target_date: Optional[str] = None,
    limit: int = 20,
    with_predictions: bool = True,
    markets: Optional[str] = None,
) -> DashboardLiveResponse:
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    service = DashboardService()
    payload = service.get_live_matches(
        target_date=_parse_iso_date(target_date),
        limit=limit,
        with_predictions=with_predictions,
        markets=selected_markets,
    )
    return DashboardLiveResponse(**payload)


@app.get("/dashboard/day", response_model=DashboardDayResponse)
def dashboard_day(
    target_date: Optional[str] = None,
    limit: int = 300,
    with_predictions: bool = True,
    markets: Optional[str] = None,
    phase: Optional[str] = None,
    search: Optional[str] = None,
    force_refresh: bool = False,
) -> DashboardDayResponse:
    """`force_refresh=true` (bottone "Forza aggiornamento" in Dashboard):
    bypassa lo skip DB-first per date storiche gia' sincronizzate (mai il
    guard quota-esaurita, vedi `DashboardService.get_day_matches`)."""
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    service = DashboardService()
    payload = service.get_day_matches(
        target_date=_parse_iso_date(target_date),
        limit=limit,
        with_predictions=with_predictions,
        markets=selected_markets,
        phase=phase,
        search_text=search,
        force_refresh=force_refresh,
    )
    return DashboardDayResponse(**payload.__dict__)


@app.get("/dashboard/match/{fixture_id}", response_model=DashboardMatchDetailResponse)
def dashboard_match_detail(
    fixture_id: int,
    with_predictions: bool = True,
    markets: Optional[str] = None,
) -> DashboardMatchDetailResponse:
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    service = DashboardService()
    payload = service.get_match_detail(
        fixture_id=fixture_id,
        with_predictions=with_predictions,
        markets=selected_markets,
    )
    return DashboardMatchDetailResponse(**payload)


@app.post("/dashboard/matches/{fixture_id}/recompute-predictions", response_model=RecomputePredictionsResponse)
def dashboard_match_recompute_predictions(
    fixture_id: int, payload: Optional[RecomputePredictionsRequest] = None
) -> RecomputePredictionsResponse:
    """Bottone "Ricalcola previsione" nel dettaglio partita (2026-09-10,
    punto 4/4 di `PROMPT_fast_historical_predictions.md`): forza il
    ricalcolo e il salvataggio di una riga NUOVA per questa fixture, anche
    se una gia' esiste (partita conclusa "congelata" inclusa) - uso
    ESPLICITO e manuale, mai chiamato da alcun job/vista lista."""
    markets = payload.markets if payload else None
    service = DashboardService()
    result = service.recompute_predictions(fixture_id=fixture_id, markets=markets)
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=f"Fixture non trovata: {fixture_id}")
    return RecomputePredictionsResponse(**result)


@app.post("/dashboard/matches/{fixture_id}/refresh")
def dashboard_match_refresh(fixture_id: int) -> dict:
    """Aggiornamento PUNTUALE di una partita (bottone sulla card, solo super admin lato BFF): riscarica
    risultato/statistiche/quote di QUESTA fixture, riconcilia ledger e schedine e ricalcola le predizioni di
    tutti i mercati. Sincrono (decine di secondi al massimo). Vedi `run_single_fixture_refresh`."""
    from src.jobs.scheduler import run_single_fixture_refresh

    result = run_single_fixture_refresh(fixture_id)
    if not result.get("found"):
        raise HTTPException(status_code=404, detail=f"Fixture non trovata: {fixture_id}")
    if result.get("skipped_busy"):
        raise HTTPException(status_code=409, detail="Un altro aggiornamento e' in corso: riprova tra poco")
    return result


@app.get("/dashboard/match/{fixture_id}/consensus", response_model=ModelConsensusResponse)
def dashboard_match_consensus(fixture_id: int, market: str) -> ModelConsensusResponse:
    """Model Consensus per spiegabilita' (ORACLE-04): output dei singoli
    Oracle Expert generici (Direct Expert EXP-05 + Market/Odds Expert EXP-04)
    per questa fixture/mercato, Oracle finale (meta-model ORACLE-02/03 se
    registrato, altrimenti media semplice) e dispersione del consensus.
    Nessuna logica scientifica nel frontend: tutto il calcolo avviene qui."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    report = build_model_consensus_for_fixture(market=market, fixture_id=fixture_id)
    return ModelConsensusResponse(
        fixture_id=report.fixture_id,
        market=report.market,
        experts=report.experts,
        oracle_final=report.oracle_final,
        consensus=report.consensus,
        warnings=report.warnings,
    )


@app.get("/dashboard/match/{fixture_id}/oracle-detail", response_model=OracleMatchDetailResponse)
def dashboard_match_oracle_detail(fixture_id: int, markets: Optional[str] = None) -> OracleMatchDetailResponse:
    """Oracle Match Detail (MATCH-02): overview, probabilities, value bets,
    team strength, expected goals, score matrix, odds movement e model
    consensus per QUESTA fixture, in un'unica risposta strutturata
    (acceptance criteria "Dettaglio navigabile per fixture"). Nessuna
    logica di betting/ML nel frontend: ogni sezione e' gia' calcolata qui
    da `OracleMatchDetailService` (riuso diretto di MATCH-01/EXP-01/EXP-02/
    ORACLE-04, nessuna duplicazione). Dati mancanti gestiti esplicitamente
    (`warnings`), mai un'eccezione che blocca l'intero dettaglio."""
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    service = OracleMatchDetailService()
    payload = service.build_oracle_match_detail(fixture_id=fixture_id, markets=selected_markets)
    return OracleMatchDetailResponse(**payload)


@app.post("/predict/{market}", response_model=PredictResponse)
def predict(market: str, payload: PredictRequest) -> PredictResponse:
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    active = registry.get_production(market=market) or registry.get_latest(market=market)
    if not active:
        raise HTTPException(status_code=404, detail=f"Nessun modello disponibile per mercato {market}")

    # La chiave registrata viene risolta (`resolve_model_key`) e non usata
    # alla cieca: dopo la riorganizzazione di `best_models/` un modello puo'
    # stare in `under_over/<mercato>/` o in `archivio/`. Il valore registrato
    # vince sempre quando esiste; il messaggio d'errore mostra comunque quello,
    # non la chiave cercata, perche' e' li' che va corretta la riga.
    model_key = resolve_model_key(active.get("model_path"))
    if not model_key:
        raise HTTPException(status_code=404, detail=f"File modello non trovato: {active.get('model_path')}")

    try:
        model = bucket_store.get_joblib(model_key)
    except Exception as exc:
        # Una GET di rete puo' fallire transitoriamente (timeout, bucket
        # momentaneamente irraggiungibile) dove un file locale non
        # avrebbe mai sollevato - 503 invece di un 500 generico, cosi' il
        # chiamante sa che vale la pena ritentare.
        raise HTTPException(status_code=503, detail=f"Impossibile caricare il modello dal bucket: {exc}") from exc

    # Ogni modello riceve la trasformazione con cui e' stato addestrato
    # (`extra["feature_set"]` del registry; assente = legacy, come prima): le
    # righe possono venire dalle quote di un altro mercato (Goal/No Goal largo
    # -> Under/Over 2,5, doppia chance da 1X2 -> h2h) e l'xG assente puo'
    # restare vuoto invece di 0.
    try:
        feature_set = feature_set_of_run(active)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    builder = FilterMarketService()
    frame = builder.build_prediction_frame(market=source_market(market, feature_set), fixture_id=payload.fixture_id)
    if frame is None or frame.empty:
        raise HTTPException(status_code=404, detail=f"Fixture non trovata o feature insufficienti: {payload.fixture_id}")

    X, _absent = build_model_input(frame, active.get("feature_names") or [], feature_set)

    pred, prob = _extract_probability(model=model, X=X)

    logger = PredictionLogger()
    logger.log(
        fixture_id=payload.fixture_id,
        market=market,
        prediction=pred,
        probability=prob,
        model_run_id=active.get("run_id"),
        extra={"model_name": active.get("model_name")},
    )

    return PredictResponse(
        market=market,
        fixture_id=payload.fixture_id,
        prediction=pred,
        probability=prob,
        model_run_id=active.get("run_id"),
        model_name=active.get("model_name"),
    )


@app.post("/jobs/import", response_model=JobResponse)
def trigger_import(payload: JobImportRequest, background_tasks: BackgroundTasks) -> JobResponse:
    params = {
        "seasons": payload.seasons,
        "leagues": payload.leagues,
        "from_date": payload.from_date,
        "to_date": payload.to_date,
        "fixture_date": payload.fixture_date,
        "statuses": payload.statuses,
        "days_ahead": payload.days_ahead,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="import", params=params)
        background_tasks.add_task(
            run_manual_import,
            seasons=payload.seasons,
            leagues=payload.leagues,
            from_date=payload.from_date,
            to_date=payload.to_date,
            fixture_date=payload.fixture_date,
            statuses=payload.statuses,
            days_ahead=payload.days_ahead,
            is_next=False,
            job_id=row["job_id"],
            job_type="import",
        )
        return JobResponse(queued=True, message="Import job queued", details={"job_id": row["job_id"]})

    report = run_manual_import(
        seasons=payload.seasons,
        leagues=payload.leagues,
        from_date=payload.from_date,
        to_date=payload.to_date,
        fixture_date=payload.fixture_date,
        statuses=payload.statuses,
        days_ahead=payload.days_ahead,
        is_next=False,
    )
    return JobResponse(queued=False, message="Import job completed", details=report)


@app.post("/jobs/today-update", response_model=JobResponse)
def trigger_today_update(payload: JobTodayUpdateRequest, background_tasks: BackgroundTasks) -> JobResponse:
    params = {
        "target_date": payload.target_date,
        "seasons": payload.seasons,
        "leagues": payload.leagues,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="today_update", params=params)
        background_tasks.add_task(
            run_manual_today_update,
            target_date=payload.target_date,
            seasons=payload.seasons,
            leagues=payload.leagues,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Today update job queued", details={"job_id": row["job_id"]})

    report = run_manual_today_update(
        target_date=payload.target_date,
        seasons=payload.seasons,
        leagues=payload.leagues,
    )
    return JobResponse(queued=False, message="Today update job completed", details=report)


@app.post("/jobs/live-sync", response_model=JobResponse)
def trigger_live_sync(payload: JobLiveSyncRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """LIVE-01: sincronizza il dataset LIVE distinto (mai il dataset
    pre-match) - stesso pattern queued/sync degli altri job manuali."""
    params = {
        "leagues": payload.leagues,
        "include_events": payload.include_events,
        "include_statistics": payload.include_statistics,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="live_sync", params=params)
        background_tasks.add_task(
            run_manual_live_sync,
            leagues=payload.leagues,
            include_events=payload.include_events,
            include_statistics=payload.include_statistics,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Live sync job queued", details={"job_id": row["job_id"]})

    report = run_manual_live_sync(
        leagues=payload.leagues,
        include_events=payload.include_events,
        include_statistics=payload.include_statistics,
    )
    return JobResponse(queued=False, message="Live sync job completed", details=report)


LIVE_FIXTURES_WINDOW = timedelta(hours=4)


@app.get("/live/fixtures", response_model=LiveFixturesResponse)
def live_fixtures() -> LiveFixturesResponse:
    """LIVE-01: fixture attualmente live nel dataset DISTINTO (ultimo
    snapshot per fixture non in stato finale) - dato grezzo della pipeline,
    NON il dettaglio arricchito con predizioni di `/dashboard/live`."""
    # Solo snapshot recenti (il poll live gira ogni ~90 s): una partita senza snapshot da ore non e'
    # "in corso", e cosi' non si rilegge l'intero storico. Una sola lettura, non una per fixture.
    since = datetime.now(timezone.utc) - LIVE_FIXTURES_WINDOW
    rows = [snapshot.to_dict() for snapshot in LiveDataRepository().list_live_fixture_snapshots(since=since)]
    rows.sort(key=lambda row: row.get("fixture_id") or 0)
    return LiveFixturesResponse(total=len(rows), rows=rows)


@app.get("/live/fixtures/{fixture_id}/events", response_model=LiveFixtureEventsResponse)
def live_fixture_events(fixture_id: int) -> LiveFixtureEventsResponse:
    """LIVE-01: eventi live (con timestamp) per una fixture, dal dataset
    distinto - ordinati per minuto di gioco."""
    repository = LiveDataRepository()
    rows = [event.to_dict() for event in repository.list_events_for_fixture(fixture_id)]
    return LiveFixtureEventsResponse(fixture_id=fixture_id, total=len(rows), rows=rows)


@app.get("/live/fixtures/{fixture_id}/statistics", response_model=LiveFixtureStatisticsResponse)
def live_fixture_statistics(fixture_id: int) -> LiveFixtureStatisticsResponse:
    """LIVE-01: ultimo snapshot statistiche PER SQUADRA per una fixture."""
    repository = LiveDataRepository()
    rows = [row.to_dict() for row in repository.latest_stat_snapshots_for_fixture(fixture_id)]
    return LiveFixtureStatisticsResponse(fixture_id=fixture_id, total=len(rows), rows=rows)


@app.post("/jobs/future-sync", response_model=JobResponse)
def trigger_future_sync(payload: JobFutureSyncRequest, background_tasks: BackgroundTasks) -> JobResponse:
    if payload.days_ahead < 1:
        raise HTTPException(status_code=400, detail="days_ahead deve essere >= 1")

    params = {
        "days_ahead": payload.days_ahead,
        "seasons": payload.seasons,
        "leagues": payload.leagues,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="future_sync", params=params)
        background_tasks.add_task(
            run_manual_future_sync,
            days_ahead=payload.days_ahead,
            seasons=payload.seasons,
            leagues=payload.leagues,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Future sync job queued", details={"job_id": row["job_id"]})

    report = run_manual_future_sync(
        days_ahead=payload.days_ahead,
        seasons=payload.seasons,
        leagues=payload.leagues,
    )
    return JobResponse(queued=False, message="Future sync job completed", details=report)


@app.post("/jobs/daily-refresh", response_model=JobResponse)
def trigger_daily_refresh(payload: JobDailyRefreshRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """Bottone "Aggiorna tutto" del Data Center: combina import partite
    disputate IERI (tutti i campionati censiti) + sync calendario prossimo
    (`days_ahead` giorni, con quote). Vedi `run_daily_refresh`."""
    if payload.days_ahead < 1:
        raise HTTPException(status_code=400, detail="days_ahead deve essere >= 1")

    params = {
        "seasons": payload.seasons,
        "leagues": payload.leagues,
        "days_ahead": payload.days_ahead,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="daily_refresh", params=params)
        background_tasks.add_task(
            run_daily_refresh,
            seasons=payload.seasons,
            leagues=payload.leagues,
            days_ahead=payload.days_ahead,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Daily refresh job queued", details={"job_id": row["job_id"]})

    report = run_daily_refresh(
        seasons=payload.seasons,
        leagues=payload.leagues,
        days_ahead=payload.days_ahead,
    )
    return JobResponse(queued=False, message="Daily refresh job completed", details=report)


@app.post("/jobs/prediction-snapshot-refresh", response_model=JobResponse)
def trigger_prediction_snapshot_refresh(payload: JobPredictionSnapshotRefreshRequest) -> JobResponse:
    """Bottone "Ricalcola previsioni del giorno" della Dashboard (2026-09-13):
    esegue ORA lo stesso giro del job schedulato `prediction_snapshot_refresh`
    ma scopato alla sola data richiesta. `async_run=true` (default del
    bottone) mette il lavoro in un thread e ritorna subito `job_id`: il
    frontend polla `GET /jobs/{job_id}` e mostra una barra, anche se la
    pagina viene ricaricata. `async_run=false` resta sincrono per i test.
    Lavora solo su dati gia' a DB: nessuna chiamata API-Sports."""
    if payload.target_date:
        try:
            date.fromisoformat(payload.target_date)
        except ValueError:
            raise HTTPException(
                status_code=400, detail=f"target_date non valida (atteso YYYY-MM-DD): {payload.target_date}"
            )

    params = {"target_date": payload.target_date}
    if payload.async_run:
        row = JobHistory().queue_job(job_type="prediction_snapshot_refresh", params=params)
        # Thread dedicato (non FastAPI BackgroundTasks): il ricalcolo e'
        # sincrono e lungo, e BackgroundTasks bloccherebbe lo stesso worker
        # che deve servire il polling di avanzamento. Senza questo il bottone
        # restava disabilitato fino al refresh della pagina.
        thread = threading.Thread(
            target=_run_prediction_snapshot_refresh_job,
            kwargs={"target_date": payload.target_date, "job_id": row["job_id"]},
            daemon=True,
            name=f"prediction-snapshot-refresh-{str(row['job_id'])[:8]}",
        )
        thread.start()
        return JobResponse(
            queued=True, message="Prediction snapshot refresh job queued", details={"job_id": row["job_id"]}
        )

    report = run_prediction_snapshot_refresh(target_date=payload.target_date)
    return JobResponse(queued=False, message="Prediction snapshot refresh job completed", details=report)


@app.post("/jobs/settlement", response_model=JobResponse)
def trigger_settlement(payload: JobSettlementRequest, background_tasks: BackgroundTasks) -> JobResponse:
    params = {
        "from_date": payload.from_date,
        "to_date": payload.to_date,
        "seasons": payload.seasons,
        "leagues": payload.leagues,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="settlement", params=params)
        background_tasks.add_task(
            run_manual_settlement,
            from_date=payload.from_date,
            to_date=payload.to_date,
            seasons=payload.seasons,
            leagues=payload.leagues,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Settlement job queued", details={"job_id": row["job_id"]})

    report = run_manual_settlement(
        from_date=payload.from_date,
        to_date=payload.to_date,
        seasons=payload.seasons,
        leagues=payload.leagues,
    )
    return JobResponse(queued=False, message="Settlement job completed", details=report)


@app.get("/settlement/overview")
def settlement_overview(limit: int = 200, settlement_status: Optional[str] = None) -> dict[str, Any]:
    service = SettlementService()
    return service.settlement_overview(limit=limit, settlement_status=settlement_status)


@app.post("/jobs/retrain", response_model=JobResponse)
def trigger_retrain(payload: JobRetrainRequest, background_tasks: BackgroundTasks) -> JobResponse:
    params = {
        "markets": payload.markets,
        "seasons": payload.seasons,
        "selection_method": payload.selection_method,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="retrain", params=params)
        background_tasks.add_task(
            run_manual_retrain,
            markets=payload.markets,
            seasons=payload.seasons,
            selection_method=payload.selection_method,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Retrain job queued", details={"job_id": row["job_id"]})

    report = run_manual_retrain(
        markets=payload.markets,
        seasons=payload.seasons,
        selection_method=payload.selection_method,
    )
    return JobResponse(queued=False, message="Retrain job completed", details=report)


@app.get("/metrics/{market}", response_model=MetricsResponse)
def metrics(market: str, limit: int = 30) -> MetricsResponse:
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    latest = registry.get_latest(market=market)
    production = registry.get_production(market=market)
    history = registry.tail(limit=limit, market=market)

    return MetricsResponse(market=market, latest=latest, production=production, history=history)


@app.get("/metrics/summary")
def metrics_summary() -> dict[str, Any]:
    return {"summary": _load_summary()}


_MODEL_LEGEND_MARKET_LABELS: dict[str, str] = {
    "h2h": "Vincitore partita",
    "goal_no_goal": "Goal / No Goal",
    "dc": "Doppia chance",
    "under_over_1_5": "Over/Under 1.5",
    "under_over_2_5": "Over/Under 2.5",
    "under_over_3_5": "Over/Under 3.5",
    "under_over_4_5": "Over/Under 4.5",
}


def _model_legend_market_label(market: str) -> str:
    """Stessa mappa di `frontend/src/features/shared/formatters.js::marketLabel`
    (duplicata per lingua, stesso principio gia' in uso nel progetto - le due
    mappe restano piccole e statiche, un disallineamento si nota subito a
    vista)."""
    if market in _MODEL_LEGEND_MARKET_LABELS:
        return _MODEL_LEGEND_MARKET_LABELS[market]
    if market.startswith("corners_line_"):
        return f"Corners Over/Under {market.replace('corners_line_', '').replace('_', '.')}"
    if market.startswith("cards_line_"):
        return f"Cards Over/Under {market.replace('cards_line_', '').replace('_', '.')}"
    return market


@app.get("/models/legend", response_model=ModelLegendResponse)
def model_legend() -> ModelLegendResponse:
    """Legenda "quale soglia, quale direzione conviene giocare" per ogni
    mercato/modello (2026-09-19, richiesta esplicita operatore per le
    pagine Partite e Schedine). Espone DIRETTAMENTE le tre policy di
    decisione gia' in uso nel progetto, mai un numero ricalcolato o
    duplicato qui:
    - `over_signal_policy.py` (Under/Over gol 1.5-4.5): soglia orientata
      alla precisione sulla classe "Over", specifica per mercato.
    - `line_market_signal_policy.py` (Corners/Cards a linea): soglia +
      direzione (Over per corners, storiche/di riferimento - nessun
      modello corners mai promosso; Under per cards, verificata con ROI +
      IC bootstrap il 2026-09-19).
    - Il resto dei mercati (h2h, dc, goal_no_goal) non ha una soglia
      dedicata: usa la `DecisionPolicy` generica (PLAY/BORDERLINE uguale
      per ogni mercato, nessun override configurato) - un'unica riga di
      riferimento invece di ripeterla per ciascuno.

    `active_in_production` verificato ORA sul registry (mai assunto): una
    soglia senza un modello promosso a `production` (es. corners) resta
    visibile ma segnalata come non operativa.
    """
    registry = ModelRegistry()

    def is_active(market: str) -> bool:
        try:
            return registry.get_production(market=market) is not None
        except Exception:
            return False

    entries: list[ModelLegendEntry] = []

    for market, spec in OVER_SIGNAL_THRESHOLDS.items():
        entries.append(
            ModelLegendEntry(
                market=market,
                market_label=_model_legend_market_label(market),
                policy_family="over_signal",
                direction="over",
                threshold=spec.probability_threshold,
                expected_precision=spec.expected_precision,
                expected_recall=spec.expected_recall,
                active_in_production=is_active(market),
                note=f"Soglia a precisione, recall floor {spec.source_recall_floor}",
            )
        )

    for market, line_spec in LINE_MARKET_SIGNAL_THRESHOLDS.items():
        is_corners = market.startswith("corners_line_")
        entries.append(
            ModelLegendEntry(
                market=market,
                market_label=_model_legend_market_label(market),
                policy_family="line_market_signal",
                direction=line_spec.direction,
                threshold=line_spec.probability_threshold,
                expected_precision=line_spec.expected_precision,
                expected_recall=line_spec.expected_recall,
                expected_accuracy=line_spec.expected_accuracy,
                active_in_production=is_active(market) and market not in SIGNAL_DISABLED_MARKETS,
                note=(
                    "Segnale spento (2026-12-10): per i corner si mostra solo il lato piu' probabile"
                    if is_corners
                    else "Soglia robusta (ROI + IC bootstrap sul champion reale, 2026-09-19)"
                ),
            )
        )

    entries.append(
        ModelLegendEntry(
            market="h2h,dc,goal_no_goal",
            market_label="Vincitore partita / Doppia chance / Goal-No Goal",
            policy_family="generic_decision_policy",
            direction=None,
            threshold=DEFAULT_THRESHOLDS.play_min_probability,
            expected_precision=None,
            expected_recall=None,
            active_in_production=any(is_active(m) for m in ("h2h", "dc", "goal_no_goal")),
            note=(
                f"Nessuna soglia dedicata: PLAY se probabilita' >= "
                f"{DEFAULT_THRESHOLDS.play_min_probability:.0%} ed edge/EV positivi, "
                f"BORDERLINE se >= {DEFAULT_THRESHOLDS.borderline_min_probability:.0%}"
            ),
        )
    )

    return ModelLegendResponse(
        generated_at=datetime.now(timezone.utc).isoformat(),
        policy_versions={
            "over_signal": OVER_SIGNAL_POLICY_VERSION,
            "line_market_signal": LINE_MARKET_SIGNAL_POLICY_VERSION,
            "generic_decision_policy": DEFAULT_DECISION_POLICY.version,
        },
        entries=entries,
    )


@app.get("/models/diagnostics", response_model=ModelDiagnosticsResponse)
def model_diagnostics(markets: Optional[str] = None, force_refresh: bool = False) -> ModelDiagnosticsResponse:
    """Model Diagnostics (2026-09-12): confusion matrix/precision/recall/F1
    per classe/ROC+AUC via walk-forward OOF (`clone()` del modello
    registrato, rifittato fold per fold - MAI valutato sui dati di
    training) per ogni mercato BINARIO con un modello registrato (esclude
    "1x2" e i mercati a linea configurabile, vedi
    `model_diagnostics_service.py`). `markets` non specificato -> tutti i
    mercati diagnosticabili. Risposta cache 15 min (`force_refresh=true`
    per bypassarla) - il ricalcolo rifitta il modello per ogni fold/
    mercato, potenzialmente lento."""
    selected_markets = [item.strip() for item in markets.split(",") if item.strip()] if markets else None
    payload = ModelDiagnosticsService().get_diagnostics(markets=selected_markets, force_refresh=force_refresh)
    return ModelDiagnosticsResponse(**payload)


@app.get("/models/training-history")
def get_training_history(
    market: Optional[str] = None,
    source: Optional[str] = None,
    in_production: Optional[bool] = None,
    limit: int = 50,
    offset: int = 0,
    with_features: bool = False,
) -> dict[str, Any]:
    """Storico addestramenti (tabella `model_training_run`): mercato, versione, in produzione si'/no e da
    quando, metriche principali, modello, ricetta, stagioni e righe per stagione, feature, controllo di
    promozione e fonte (locale/produzione). `in_production=true` -> solo i modelli in uso."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.training.training_history import list_history

    with SessionLocal() as session:
        return list_history(
            session,
            market=market,
            source=source,
            in_production=in_production,
            limit=max(1, min(int(limit), 500)),
            offset=max(0, int(offset)),
            with_features=with_features,
        )


@app.get("/models/production-check")
def get_models_production_check() -> dict[str, Any]:
    """Per ogni mercato: il modello in produzione e' sul bucket, e' identico a quello addestrato e promosso
    (impronta SHA-256 registrata all'addestramento) e si carica. Stesso percorso del serving."""
    from src.service_ia.training.model_integrity import verify_production_models

    return verify_production_models()


@app.post("/models/training-history/sync")
def post_training_history_sync() -> dict[str, Any]:
    """Copia nel DB i run del registry (nuovi + stato aggiornato). Idempotente; la fa anche il retrain."""
    from src.service_ia.training.training_history import sync_training_history

    return sync_training_history()


@app.get("/models/{market}/registry", response_model=ModelRegistryOverviewResponse)
def model_registry_overview(market: str, limit: int = 50) -> ModelRegistryOverviewResponse:
    """OPS-02: vista lifecycle completa per mercato (latest/production/
    history con `current_stage`/`promotion_history` gia' decorati da
    `ModelRegistry`, nessuna logica duplicata)."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    latest = registry.get_latest(market=market)
    production = registry.get_production(market=market)
    history = registry.tail(limit=limit, market=market)
    return ModelRegistryOverviewResponse(market=market, latest=latest, production=production, history=history)


@app.get("/models/{market}/promotion/evaluate", response_model=PromotionEvaluationResponse)
def evaluate_model_promotion(market: str, run_id: str, to_stage: str = "production") -> PromotionEvaluationResponse:
    """OPS-02 (dry-run, nessuna modifica): gate metriche + confronto con
    l'attuale production per lo stesso mercato — usato dall'operatore PER
    DECIDERE prima di chiamare `POST /models/{market}/promote`."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    run = registry.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run non trovato: {run_id}")
    if run.get("market") != market:
        raise HTTPException(status_code=400, detail=f"Il run {run_id} non appartiene al mercato '{market}'")

    result = registry.evaluate_promotion(run_id=run_id, to_stage=to_stage, policy=DEFAULT_PROMOTION_POLICY)
    return PromotionEvaluationResponse(**result)


@app.post("/models/{market}/promote", response_model=PromotionResponse)
def promote_model(market: str, payload: PromotionRequest) -> PromotionResponse:
    """OPS-02: Candidate -> Champion -> Production promotion CONTROLLATA
    (mai automatica — acceptance criteria "Ultimo training non diventa
    automaticamente production"). Applica gate metriche + confronto con
    l'attuale production; `force=True` permette un override manuale
    esplicito SEMPRE tracciato nell'audit (`promotion_history.jsonl`)."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    run = registry.get_run(payload.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run non trovato: {payload.run_id}")
    if run.get("market") != market:
        raise HTTPException(status_code=400, detail=f"Il run {payload.run_id} non appartiene al mercato '{market}'")

    try:
        result = registry.promote_with_policy(
            run_id=payload.run_id,
            to_stage=payload.to_stage,
            reason=payload.reason,
            actor=payload.actor or "manual",
            force=payload.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PromotionResponse(**result)


@app.post("/models/{market}/rollback", response_model=PromotionResponse)
def rollback_model(market: str, payload: RollbackRequest) -> PromotionResponse:
    """OPS-02 (Rollback): riporta lo stage 'production' del mercato a un
    run precedente (esplicito `to_run_id` oppure l'ultima production
    precedente dall'audit trail). Bypassa deliberatamente il gate
    metriche — azione di emergenza, sempre tracciata come
    `event_type='rollback'`."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    try:
        result = registry.rollback(
            market=market,
            to_run_id=payload.to_run_id,
            reason=payload.reason,
            actor=payload.actor or "manual",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PromotionResponse(
        promoted=True,
        run_id=result["rolled_back_to"],
        market=market,
        to_stage="production",
        evaluation=None,
        run=result.get("run"),
    )


@app.get("/models/{market}/promotion-history", response_model=PromotionHistoryResponse)
def model_promotion_history(market: str, limit: int = 100) -> PromotionHistoryResponse:
    """OPS-02 (acceptance criteria "Audit promotion"): storico completo
    degli eventi di lifecycle per il mercato, incluse promozioni bloccate
    dal gate e rollback."""
    if market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    registry = ModelRegistry()
    events = registry.list_promotion_events(market=market, limit=limit)
    return PromotionHistoryResponse(market=market, events=events)


@app.post("/jobs/data-quality-report", response_model=JobResponse)
def trigger_data_quality_report(payload: JobDataQualityReportRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """Bottone "Aggiorna report" della pagina Data Quality: ricalcola il
    report (stessa funzione del job schedulato omonimo, vedi
    `run_data_quality_report`) e lo logga in job history. Non chiama alcun
    provider esterno: mai coinvolto dall'auto-pausa per quota API-Sports."""
    params = {
        "top_n": payload.top_n,
        "seasons": payload.seasons,
        "leagues": payload.leagues,
    }
    if payload.async_run:
        row = JobHistory().queue_job(job_type="data_quality_report", params=params)
        background_tasks.add_task(
            run_data_quality_report,
            top_n=payload.top_n,
            seasons=payload.seasons,
            leagues=payload.leagues,
            job_id=row["job_id"],
        )
        return JobResponse(queued=True, message="Data quality report job queued", details={"job_id": row["job_id"]})

    report = run_data_quality_report(
        top_n=payload.top_n,
        seasons=payload.seasons,
        leagues=payload.leagues,
    )
    return JobResponse(queued=False, message="Data quality report job completed", details=report)


@app.post("/jobs/official-capture", response_model=JobResponse)
def trigger_official_capture(payload: JobOfficialCaptureRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """Bottone "Esegui ora" di Impostazioni per il job 'Cattura PLAY ufficiali':
    stessa funzione del job schedulato omonimo (vedi `run_official_prediction_capture`
    in `src/jobs/scheduler.py`). Non chiama alcun provider esterno."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="official_prediction_capture", params={})
        background_tasks.add_task(run_official_prediction_capture, job_id=row["job_id"])
        return JobResponse(queued=True, message="Official capture job queued", details={"job_id": row["job_id"]})

    report = run_official_prediction_capture()
    return JobResponse(queued=False, message="Official capture job completed", details=report)


@app.post("/jobs/closing-odds-capture", response_model=JobResponse)
def trigger_closing_odds_capture(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job 'Quote di chiusura (CLV)' (`run_closing_odds_capture`): chiama
    API-Sports solo per le partite con giocate ufficiali nelle finestre pre-kickoff non ancora
    catturate, quindi un secondo lancio nella stessa finestra non ripete le chiamate."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="closing_odds_capture", params={})
        background_tasks.add_task(run_closing_odds_capture, job_id=row["job_id"])
        return JobResponse(queued=True, message="Closing odds capture job queued", details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="Closing odds capture job completed", details=run_closing_odds_capture())


@app.post("/jobs/scorer-predictions", response_model=JobResponse)
def trigger_scorer_predictions(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job 'Predizioni marcatori' (formazioni ufficiali + probabilita' pre-partita)."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="scorer_predictions", params={})
        background_tasks.add_task(run_scorer_predictions, job_id=row["job_id"])
        return JobResponse(queued=True, message="Scorer predictions job queued", details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="Scorer predictions job completed", details=run_scorer_predictions())


@app.post("/jobs/scorer-training", response_model=JobResponse)
def trigger_scorer_training(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job 'Retrain modello marcatori': registra un CANDIDATE, non lo promuove."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="scorer_training", params={})
        background_tasks.add_task(run_scorer_training, job_id=row["job_id"])
        return JobResponse(queued=True, message="Scorer training job queued", details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="Scorer training job completed", details=run_scorer_training())


@app.post("/jobs/player-cards-predictions", response_model=JobResponse)
def trigger_player_cards_predictions(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job 'Predizioni cartellini giocatori'."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="player_cards_predictions", params={})
        background_tasks.add_task(run_player_cards_predictions, job_id=row["job_id"])
        return JobResponse(queued=True, message="Player cards predictions job queued", details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="Player cards predictions job completed",
                       details=run_player_cards_predictions())


@app.post("/jobs/sportapi7-predicted-lineups", response_model=JobResponse)
def trigger_sportapi7_predicted_lineups(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job delle formazioni probabili SportAPI7."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="sportapi7_predicted_lineups", params={})
        background_tasks.add_task(run_sportapi7_predicted_lineups, job_id=row["job_id"])
        return JobResponse(queued=True, message="SportAPI7 predicted lineups job queued",
                           details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="SportAPI7 predicted lineups job completed",
                       details=run_sportapi7_predicted_lineups())




@app.get("/predicted-lineups/{fixture_id}")
def predicted_lineup_snapshot(fixture_id: int) -> dict:
    """Ultimo snapshot di formazione prevista della partita (anche rifiutato, con avvisi). Non contiene la chiave RapidAPI."""
    from sqlalchemy import select

    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.predicted_lineups.models import LineupPlayer, LineupSnapshot

    with SessionLocal() as session:
        snapshot = session.execute(
            select(LineupSnapshot)
            .where(LineupSnapshot.fixture_id == fixture_id)
            .order_by(LineupSnapshot.fetched_at.desc())
        ).scalars().first()
        if snapshot is None:
            return {"fixture_id": fixture_id, "snapshot": None, "players": []}
        players = session.execute(
            select(LineupPlayer).where(LineupPlayer.snapshot_id == snapshot.id)
        ).scalars().all()
        body = snapshot.to_dict()
        body.pop("payload", None)
        fetched = body.get("fetched_at")
        body["fetched_at"] = fetched.isoformat() if fetched is not None else None
        return {
            "fixture_id": fixture_id,
            "snapshot": body,
            "players": [
                {column.name: getattr(player, column.name) for column in player.__table__.columns}
                for player in players
            ],
        }


@app.post("/jobs/player-cards-training", response_model=JobResponse)
def trigger_player_cards_training(payload: JobScorerRequest, background_tasks: BackgroundTasks) -> JobResponse:
    """"Esegui ora" del job 'Retrain modello cartellini giocatori': registra un CANDIDATE e lo promuove solo se supera i controlli."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="player_cards_training", params={})
        background_tasks.add_task(run_player_cards_training, job_id=row["job_id"])
        return JobResponse(queued=True, message="Player cards training job queued", details={"job_id": row["job_id"]})
    return JobResponse(queued=False, message="Player cards training job completed", details=run_player_cards_training())


def _player_cards_registry() -> ModelRegistry:
    from src.service_ia.player_cards import model_store

    return model_store.registry()


@app.get("/player-cards/model/registry", response_model=ModelRegistryOverviewResponse)
def player_cards_model_registry(limit: int = 50) -> ModelRegistryOverviewResponse:
    """Lifecycle del modello gialli (latest / production / storico), stesso formato dei mercati."""
    from src.service_ia.player_cards.model_store import MARKET

    reg = _player_cards_registry()
    return ModelRegistryOverviewResponse(
        market=MARKET, latest=reg.get_latest(market=MARKET), production=reg.get_production(market=MARKET),
        history=reg.tail(limit=limit, market=MARKET))


@app.get("/player-cards/model/promotion/evaluate", response_model=PromotionEvaluationResponse)
def player_cards_model_evaluate(run_id: str, to_stage: str = "production") -> PromotionEvaluationResponse:
    result = _player_cards_registry().evaluate_promotion(run_id=run_id, to_stage=to_stage, policy=DEFAULT_PROMOTION_POLICY)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Run non trovato: {run_id}")
    return PromotionEvaluationResponse(**result)


@app.post("/player-cards/model/promote", response_model=PromotionResponse)
def player_cards_model_promote(payload: PromotionRequest) -> PromotionResponse:
    """Promozione CONTROLLATA (gate metriche + confronto con production)."""
    try:
        result = _player_cards_registry().promote_with_policy(
            run_id=payload.run_id, to_stage=payload.to_stage, reason=payload.reason,
            actor=payload.actor or "manual", force=payload.force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PromotionResponse(**result)


def _scorer_registry() -> ModelRegistry:
    from src.service_ia.scorer import model_store

    return model_store.registry()


@app.get("/scorers/model/registry", response_model=ModelRegistryOverviewResponse)
def scorer_model_registry(limit: int = 50) -> ModelRegistryOverviewResponse:
    """Lifecycle del modello marcatori (latest / production / storico), stesso formato dei mercati."""
    from src.service_ia.scorer.model_store import MARKET

    reg = _scorer_registry()
    return ModelRegistryOverviewResponse(
        market=MARKET, latest=reg.get_latest(market=MARKET), production=reg.get_production(market=MARKET),
        history=reg.tail(limit=limit, market=MARKET))


@app.get("/scorers/model/promotion/evaluate", response_model=PromotionEvaluationResponse)
def scorer_model_evaluate(run_id: str, to_stage: str = "production") -> PromotionEvaluationResponse:
    result = _scorer_registry().evaluate_promotion(run_id=run_id, to_stage=to_stage, policy=DEFAULT_PROMOTION_POLICY)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Run non trovato: {run_id}")
    return PromotionEvaluationResponse(**result)


@app.post("/scorers/model/promote", response_model=PromotionResponse)
def scorer_model_promote(payload: PromotionRequest) -> PromotionResponse:
    """Promozione CONTROLLATA (gate metriche + confronto con production), come `POST /models/{market}/promote`."""
    try:
        result = _scorer_registry().promote_with_policy(
            run_id=payload.run_id, to_stage=payload.to_stage, reason=payload.reason,
            actor=payload.actor or "manual", force=payload.force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PromotionResponse(**result)


@app.post("/jobs/team-rating-refresh", response_model=JobResponse)
def trigger_team_rating_refresh(payload: JobTeamRatingRefreshRequest) -> JobResponse:
    """Bottone "Esegui ora" di Impostazioni per il job 'Aggiorna rating
    squadre': stessa funzione del job schedulato omonimo (vedi
    `run_team_rating_refresh` in `src/jobs/scheduler.py`). Thread dedicato
    (non `BackgroundTasks`): rilegge l'intero storico partite concluse, un
    lavoro lungo che bloccherebbe lo stesso worker che deve servire il
    polling di avanzamento - stesso principio gia' applicato a
    `/jobs/prediction-snapshot-refresh`. Non chiama alcun provider esterno."""
    if payload.async_run:
        row = JobHistory().queue_job(job_type="team_rating_refresh", params={})
        thread = threading.Thread(
            target=_run_team_rating_refresh_job,
            kwargs={"job_id": row["job_id"]},
            daemon=True,
            name=f"team-rating-refresh-{str(row['job_id'])[:8]}",
        )
        thread.start()
        return JobResponse(queued=True, message="Team rating refresh job queued", details={"job_id": row["job_id"]})

    report = run_team_rating_refresh()
    return JobResponse(queued=False, message="Team rating refresh job completed", details=report)


@app.post("/jobs/model-consensus-refresh", response_model=JobResponse)
def trigger_model_consensus_refresh(payload: JobModelConsensusRefreshRequest) -> JobResponse:
    """Bottone "Esegui ora" di Impostazioni per il job 'Aggiorna Model
    Consensus': stessa funzione del job schedulato omonimo (vedi
    `run_model_consensus_refresh` in `src/jobs/scheduler.py`). Thread
    dedicato (non `BackgroundTasks`), stesso principio di
    `/jobs/team-rating-refresh`/`/jobs/prediction-snapshot-refresh`: puo'
    coprire centinaia di coppie fixture/mercato, non deve bloccare il
    polling di avanzamento. Non chiama alcun provider esterno."""
    if payload.async_run:
        params = {"days_ahead": payload.days_ahead, "recently_finished_days": payload.recently_finished_days}
        row = JobHistory().queue_job(job_type="model_consensus_refresh", params=params)
        thread = threading.Thread(
            target=_run_model_consensus_refresh_job,
            kwargs={
                "days_ahead": payload.days_ahead,
                "recently_finished_days": payload.recently_finished_days,
                "job_id": row["job_id"],
            },
            daemon=True,
            name=f"model-consensus-refresh-{str(row['job_id'])[:8]}",
        )
        thread.start()
        return JobResponse(
            queued=True, message="Model consensus refresh job queued", details={"job_id": row["job_id"]}
        )

    report = run_model_consensus_refresh(
        days_ahead=payload.days_ahead, recently_finished_days=payload.recently_finished_days
    )
    return JobResponse(queued=False, message="Model consensus refresh job completed", details=report)


@app.get("/data/quality", response_model=DataQualityResponse)
def data_quality(top_n: int = 20, seasons: Optional[str] = None, leagues: Optional[str] = None) -> DataQualityResponse:
    service = DataQualityService()
    payload = service.build_report(
        top_n=top_n,
        seasons=_parse_int_csv(seasons, "seasons"),
        leagues=_parse_int_csv(leagues, "leagues"),
    )
    return DataQualityResponse(**payload)


@app.get("/odds/snapshots/{fixture_id}")
def odds_snapshots(fixture_id: int) -> dict[str, Any]:
    rows = OddsSnapshotRepository().opening_latest_closing(fixture_id=fixture_id)
    return {
        "fixture_id": fixture_id,
        "rows": rows,
        "total": len(rows),
    }


@app.get("/jobs/history", response_model=JobsHistoryResponse)
def jobs_history(limit: int = 100, job_type: Optional[str] = None, status: Optional[str] = None) -> JobsHistoryResponse:
    rows = JobHistory().tail(limit=limit, job_type=job_type, status=status)
    return JobsHistoryResponse(rows=rows)


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def job_status(job_id: str) -> JobStatusResponse:
    """Stato + summary di avanzamento di un job. Usato dal bottone
    "Ricalcola previsioni": il frontend persiste `job_id` e, anche dopo un
    refresh, riprende la barra finche' il processo non termina."""
    row = JobHistory().get(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job non trovato: {job_id}")
    return JobStatusResponse(
        job_id=str(row.get("job_id") or job_id),
        job_type=str(row.get("job_type") or ""),
        status=str(row.get("status") or ""),
        params=row.get("params") or {},
        summary=row.get("summary") or {},
        error=row.get("error"),
        queued_at=row.get("queued_at"),
        started_at=row.get("started_at"),
        finished_at=row.get("finished_at"),
        duration_seconds=row.get("duration_seconds"),
    )


@app.get("/predictions/log", response_model=PredictionLogResponse)
def predictions_log(limit: int = 100, market: Optional[str] = None) -> PredictionLogResponse:
    rows = PredictionLogger().tail(limit=limit, market=market)
    return PredictionLogResponse(rows=rows)


@app.post("/predictions/ledger", response_model=PredictionLedgerResponse)
def log_prediction_ledger(payload: PredictionLedgerLogRequest) -> PredictionLedgerResponse:
    """Prediction Ledger / Paper Betting (BET-06): salva UNA prediction
    PRIMA del kickoff. Calcola fair_odd/prob_edge/ev/decision qui (BET-01/
    BET-04, riusati — mai un client che duplica la policy di decisione),
    poi persiste (idempotente per fixture/market/outcome/model_run_id)."""
    if payload.market not in (FilterMarketService.SUPPORTED_MARKETS | {"1x2"}):
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {payload.market}")

    decision = evaluate_decision(
        market=payload.market,
        outcome=payload.outcome,
        p_model=payload.p_model,
        p_market_fair=payload.p_market_fair,
        odd=payload.odd,
        samples=payload.samples,
        policy=DEFAULT_DECISION_POLICY,
    )

    try:
        row = PredictionLedgerService().log_prediction(
            fixture_id=payload.fixture_id,
            decision=decision,
            model_run_id=payload.model_run_id,
            model_name=payload.model_name,
            kickoff_at=_parse_iso_datetime_optional(payload.kickoff_at),
            stake=payload.stake,
            dedupe=payload.dedupe,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PredictionLedgerResponse(rows=[row.to_dict()], total=1)


@app.get("/predictions/ledger", response_model=PredictionLedgerResponse)
def list_prediction_ledger(
    market: Optional[str] = None,
    is_settled: Optional[bool] = None,
    limit: int = 200,
) -> PredictionLedgerResponse:
    rows = PredictionLedgerService().list_ledger(market=market, is_settled=is_settled, limit=limit)
    return PredictionLedgerResponse(rows=rows, total=len(rows))


@app.get("/scorers/fixture/{fixture_id}")
def scorers_for_fixture(fixture_id: int) -> dict:
    """Probabilita' "il giocatore segna" (ultima revisione) per i titolari della partita."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.scorer.prediction_service import fixture_league, latest_predictions, SCORER_LEAGUES

    with SessionLocal() as session:
        rows = latest_predictions(session, fixture_id=fixture_id)
        league = fixture_league(session, fixture_id)
    # `supported=False`: la competizione non e' coperta dal mercato (mai predizioni), diverso da "formazione non ancora ufficiale".
    return {"fixture_id": fixture_id, "rows": rows, "total": len(rows), "league": league,
            "supported": bool(rows) or league in SCORER_LEAGUES}


@app.get("/player-cards/fixture/{fixture_id}")
def player_cards_for_fixture(fixture_id: int) -> dict:
    """Probabilita' "il giocatore prende un giallo" (ultima revisione) per i titolari della partita."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.player_cards.prediction_service import SCORER_LEAGUES, fixture_league, latest_predictions

    with SessionLocal() as session:
        rows = latest_predictions(session, fixture_id=fixture_id)
        league = fixture_league(session, fixture_id)
    return {"fixture_id": fixture_id, "rows": rows, "total": len(rows), "league": league,
            "supported": bool(rows) or league in SCORER_LEAGUES}


@app.get("/player-cards/day")
def player_cards_for_day(date: str, limit: int = 2000) -> dict:
    """Probabilita' gialli delle partite del giorno `date` (YYYY-MM-DD, ora del kickoff in UTC)."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.player_cards.prediction_service import latest_predictions

    with SessionLocal() as session:
        rows = latest_predictions(session, day=date, limit=limit)
    return {"date": date, "rows": rows, "total": len(rows)}


@app.get("/scorers/day")
def scorers_for_day(date: str, limit: int = 2000) -> dict:
    """Probabilita' marcatori delle partite del giorno `date` (YYYY-MM-DD, ora del kickoff in UTC)."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.scorer.prediction_service import latest_predictions

    with SessionLocal() as session:
        rows = latest_predictions(session, day=date, limit=limit)
    return {"date": date, "rows": rows, "total": len(rows)}


@app.get("/predictions/ledger/fixture/{fixture_id}", response_model=PredictionLedgerResponse)
def list_prediction_ledger_for_fixture(fixture_id: int, market: Optional[str] = None) -> PredictionLedgerResponse:
    rows = [row.to_dict() for row in PredictionLedgerService().repo.list_for_fixture(fixture_id=fixture_id, market=market)]
    return PredictionLedgerResponse(rows=rows, total=len(rows))


@app.post("/predictions/ledger/settle", response_model=PredictionSettlementResponse)
def settle_prediction_ledger() -> PredictionSettlementResponse:
    """Settlement batch (BET-06): settla SOLO le prediction il cui match e'
    effettivamente concluso (`FINAL_STATUSES`); le altre restano pending."""
    report = PredictionLedgerService().settle_pending()
    return PredictionSettlementResponse(**report)


@app.get("/predictions/ledger/pnl", response_model=PaperPnlResponse)
def prediction_ledger_pnl(market: Optional[str] = None, stake: float = 1.0) -> PaperPnlResponse:
    """PnL paper calcolabile (acceptance criteria BET-06): somma grezza dei
    pnl gia' salvati per riga (`raw_summary`, sempre affidabile) piu' il
    report ricco ROI/hit-rate/drawdown (`report`, riusa BET-03, assume
    stake flat uniforme)."""
    service = PredictionLedgerService()
    raw_summary = service.raw_pnl_summary(market=market)
    report = service.paper_pnl_report(market=market, stake=stake)
    return PaperPnlResponse(market=market, raw_summary=raw_summary, report=dataclasses.asdict(report))


@app.get("/predictions/official/performance", response_model=OfficialPerformanceResponse)
def official_prediction_performance(
    days: Optional[int] = None,
    from_at: Optional[str] = None,
    to_at: Optional[str] = None,
    market: Optional[str] = None,
    league: Optional[int] = None,
    model: Optional[str] = None,
    policy_version: Optional[str] = None,
) -> OfficialPerformanceResponse:
    now = datetime.now(timezone.utc)
    since = _parse_iso_datetime_optional(from_at)
    if days is not None:
        if days not in {7, 30, 90}:
            raise HTTPException(status_code=400, detail="days deve essere 7, 30 o 90")
        since = now - timedelta(days=days)
    payload = OfficialPerformanceService().report(
        since=since,
        until=_parse_iso_datetime_optional(to_at),
        market=market,
        league=league,
        model_name=model,
        policy_version=policy_version,
    )
    clv = OfficialClvService().report(
        since=since,
        until=_parse_iso_datetime_optional(to_at),
        market=market,
        league=league,
        model_name=model,
        policy_version=policy_version,
        # Qui serve solo l'overall PLAY: niente CLV delle altre decisioni.
        include_by_decision=False,
    )
    payload["overall"].update(
        {
            "avg_clv_odd_pct": clv["overall"].get("avg_clv_odd_pct"),
            "positive_clv_rate": clv["overall"].get("positive_clv_rate"),
            "clv_coverage": clv["overall"].get("coverage"),
        }
    )
    return OfficialPerformanceResponse(**payload)


@app.get("/predictions/official/plays", response_model=PredictionLedgerResponse)
def official_prediction_plays(
    market: Optional[str] = None,
    is_settled: Optional[bool] = None,
    limit: int = 200,
) -> PredictionLedgerResponse:
    rows = PredictionLedgerService().repo.list_all(
        market=market,
        is_settled=is_settled,
        cohort=OFFICIAL_COHORT,
        limit=min(max(limit, 0), 2_000),
    )
    return PredictionLedgerResponse(rows=[row.to_dict() for row in rows], total=len(rows))


@app.get("/predictions/official/clv", response_model=OfficialClvResponse)
def official_prediction_clv(
    days: Optional[int] = None,
    from_at: Optional[str] = None,
    to_at: Optional[str] = None,
    market: Optional[str] = None,
    league: Optional[int] = None,
    model: Optional[str] = None,
    policy_version: Optional[str] = None,
) -> OfficialClvResponse:
    """CLV (quota presa / quota di chiusura - 1) delle giocate ufficiali.
    `overall`/`breakdowns`/`rows`: sole PLAY. `by_decision` (additivo):
    PLAY/BORDERLINE/NO BET/ALL con `overall` e `breakdowns.market`
    (n disponibili, media, mediana, % CLV>0, copertura e motivi)."""
    now = datetime.now(timezone.utc)
    since = _parse_iso_datetime_optional(from_at)
    if days is not None:
        if days not in {7, 30, 90}:
            raise HTTPException(status_code=400, detail="days deve essere 7, 30 o 90")
        since = now - timedelta(days=days)
    payload = OfficialClvService().report(
        since=since,
        until=_parse_iso_datetime_optional(to_at),
        market=market,
        league=league,
        model_name=model,
        policy_version=policy_version,
    )
    return OfficialClvResponse(**payload)


@app.get("/predictions/official/clv/{id_prediction}")
def official_prediction_clv_detail(id_prediction: str) -> dict[str, Any]:
    payload = OfficialClvService().detail(id_prediction)
    if payload is None:
        raise HTTPException(status_code=404, detail="Prediction ufficiale non trovata")
    return payload


@app.get("/betslip/pool", response_model=BetslipPoolResponse)
def betslip_pool(
    target_date: Optional[str] = None,
    include_borderline: bool = False,
    min_odd: Optional[float] = None,
    max_odd: Optional[float] = None,
    min_ev: Optional[float] = None,
    markets: Optional[str] = None,
) -> BetslipPoolResponse:
    """Pick Pool per Schedina Oracle (SLIP-01): pool DETERMINISTICO e
    TRACCIABILE di pick candidati (solo PLAY di default, opzionalmente
    anche BORDERLINE) per la giornata richiesta, filtrato da vincoli
    quota/EV opzionali (soglie versionate, mai hardcoded). Nessuna nuova
    logica di betting: riusa le `decision_cards` gia' calcolate da
    `DashboardService` (MATCH-01/BET-01/02/04)."""
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    policy = PickPoolPolicy.with_overrides(
        include_borderline=include_borderline,
        min_odd=min_odd,
        max_odd=max_odd,
        min_ev=min_ev,
    )
    service = PickPoolService()
    result = service.build_pool_for_day(
        target_date=_parse_iso_date(target_date), policy=policy, markets=selected_markets
    )
    return BetslipPoolResponse(**dataclasses.asdict(result))


@app.get("/betslip/generate", response_model=BetslipGenerateResponse)
def betslip_generate(
    target_date: Optional[str] = None,
    include_borderline: bool = False,
    min_odd: Optional[float] = None,
    max_odd: Optional[float] = None,
    min_ev: Optional[float] = None,
    markets: Optional[str] = None,
) -> BetslipGenerateResponse:
    """Schedine 2/3/4 eventi con profili Safe/Balanced/Aggressive (SLIP-03):
    per ciascun profilo, combina le pick del Pick Pool (SLIP-01) validate
    dal Correlation Engine (SLIP-02, mai una coppia EXCLUDE nella stessa
    schedina), dichiarando quota combinata e probabilita' (naive vs
    corretta per la correlazione) con metodo esplicito. Nessuna nuova
    logica di betting: riusa il Pick Pool COSI' COM'E'."""
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    policy = PickPoolPolicy.with_overrides(
        include_borderline=include_borderline,
        min_odd=min_odd,
        max_odd=max_odd,
        min_ev=min_ev,
    )
    selected_date = _parse_iso_date(target_date)
    if selected_date < datetime.now(timezone.utc).date():
        raise HTTPException(
            status_code=409,
            detail="Le date passate sono disponibili tramite /betslip/proposals",
        )
    service = BetslipService()
    pool_result, generation = service.generate_exploration_for_day(
        target_date=selected_date,
        pool_policy=policy,
        markets=selected_markets,
    )
    payload = dataclasses.asdict(generation)
    payload["pool_id"] = pool_result.pool_id
    payload["pool_policy_version"] = pool_result.policy_version
    return BetslipGenerateResponse(**payload)


@app.post("/betslip/generate/snapshot", response_model=BetslipGenerateResponse)
def betslip_generate_snapshot(
    target_date: Optional[str] = None,
    include_borderline: bool = False,
    min_odd: Optional[float] = None,
    max_odd: Optional[float] = None,
    min_ev: Optional[float] = None,
    markets: Optional[str] = None,
) -> BetslipGenerateResponse:
    """Genera e salva una revisione solo se i dati della proposta cambiano."""
    selected_markets = [item.strip() for item in markets.split(",")] if markets else None
    policy = PickPoolPolicy.with_overrides(
        include_borderline=include_borderline,
        min_odd=min_odd,
        max_odd=max_odd,
        min_ev=min_ev,
    )
    parsed_date = _parse_iso_date(target_date)
    service = BetslipService()
    try:
        pool_result, generation, snapshot_report = service.generate_and_snapshot_for_day(
            target_date=parsed_date,
            pool_policy=policy,
            markets=selected_markets,
        )
        # Mix mono-mercato (2026-10-06): SOLO quando il chiamante non
        # restringe esplicitamente `markets` (stesso principio gia' in uso
        # per l'isolamento del mix multi-mercato, vedi
        # `_default_multi_market_markets`) - una richiesta mono-mercato
        # esplicita (es. un override puntuale su un solo mercato) resta un
        # caso a se', mai mescolata al refresh regolare di TUTTI i mercati.
        if selected_markets is None:
            snapshot_report["mono_market"] = service.generate_and_snapshot_mono_market_for_day(
                target_date=parsed_date,
            )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    payload = dataclasses.asdict(generation)
    payload["pool_id"] = pool_result.pool_id
    payload["pool_policy_version"] = pool_result.policy_version
    payload["snapshot_report"] = snapshot_report
    return BetslipGenerateResponse(**payload)


@app.get("/betslip/proposals", response_model=BetslipProposalListResponse)
def betslip_saved_proposals(
    reference_date: str,
    latest_only: bool = True,
    current_only: bool = True,
    limit: int = 200,
) -> BetslipProposalListResponse:
    """Consulta snapshot già salvati; non genera né modifica dati.

    `current_only=True` (default, 2026-10-06): solo le proposte confermate
    dall'ultimo giro di generazione per `reference_date` - non l'accumulo
    di ogni combinazione mai proposta nel corso della giornata (append-only
    per tracciabilità ROI, mai per la vista "schedine di oggi"). Passare
    `current_only=false` per lo storico completo (debug)."""
    _parse_iso_date(reference_date)
    rows = BetslipProposalSnapshotService().list_saved(
        reference_date=reference_date,
        latest_only=latest_only,
        current_only=current_only,
        limit=min(max(limit, 0), 2_000),
    )
    return BetslipProposalListResponse(total=len(rows), rows=rows)


@app.get("/betslip/official", response_model=OfficialBetslipListResponse)
def betslip_official(
    reference_date: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 200,
) -> OfficialBetslipListResponse:
    """Sole schedine congelate dal job server-side; endpoint strettamente read-only."""
    rows = OfficialBetslipService().list_official(
        reference_date=reference_date,
        status=status.upper() if status else None,
        limit=limit,
    )
    return OfficialBetslipListResponse(total=len(rows), rows=rows)


@app.get("/betslip/official/statistics", response_model=OfficialBetslipStatisticsResponse)
def betslip_official_statistics() -> OfficialBetslipStatisticsResponse:
    return OfficialBetslipStatisticsResponse(statistics=OfficialBetslipService().statistics())


@app.get("/betting/statistics", response_model=BettingStatisticsResponse)
def betting_statistics(days: int = 30) -> BettingStatisticsResponse:
    try:
        return BettingStatisticsResponse(**BettingStatisticsService().report(days=days))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/monitoring/overview", response_model=MonitoringOverviewResponse)
def monitoring_overview(market: Optional[str] = None) -> MonitoringOverviewResponse:
    """OPS-03: prediction volume, calibration drift, ROI rolling (SOLO
    diagnostico) e feature coverage in un'unica risposta. Senza `market`,
    calibration drift/feature coverage restano `None` (richiedono un
    modello specifico); prediction volume/ROI rolling sono invece
    calcolati su TUTTI i mercati insieme."""
    if market is not None and market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    service = MonitoringService()
    payload = service.full_report(market=market)
    return MonitoringOverviewResponse(**payload)


@app.get("/monitoring/alerts", response_model=MonitoringAlertsResponse)
def monitoring_alerts(market: Optional[str] = None) -> MonitoringAlertsResponse:
    """OPS-03 (acceptance criteria "Alert base"): SOLO l'elenco alert, per
    un polling leggero e frequente (es. badge nella sidebar) senza
    ricalcolare l'intero `/monitoring/overview`."""
    if market is not None and market not in FilterMarketService.SUPPORTED_MARKETS:
        raise HTTPException(status_code=400, detail=f"Mercato non supportato: {market}")

    service = MonitoringService()
    payload = service.alerts_report(market=market)
    return MonitoringAlertsResponse(**payload)


@app.get("/settings/jobs", response_model=JobSettingsResponse)
def get_settings_jobs() -> JobSettingsResponse:
    """Pagina Impostazioni: stato enabled/disabled corrente di ciascun job
    schedulato (`src/jobs/scheduler.py`), letto da `job_settings.json`
    (file condiviso tra i container `api` e `scheduler`).

    Prima della lettura sincronizza l'auto-pausa per quota esaurita
    (`sync_job_settings_with_quota`, idempotente): se la quota API-Sports
    e' al 100% oggi, tutti i job risultano qui gia' disabilitati e
    `quota_paused=True` - il container `scheduler` fa la STESSA verifica
    autonomamente ad ogni tick, quindi il risultato e' coerente anche se
    nessuno apre mai questa pagina."""
    sync_job_settings_with_quota()
    pause_state = get_quota_pause_state()
    return JobSettingsResponse(
        jobs=list_job_definitions(),
        quota_paused=bool(pause_state.get("paused_date")),
        quota_paused_since=pause_state.get("paused_date"),
    )


@app.post("/settings/jobs", response_model=JobSettingsResponse)
def post_settings_jobs(payload: JobSettingsUpdateRequest) -> JobSettingsResponse:
    """Aggiorna (merge parziale) i flag enabled/disabled dei job. Il
    container `scheduler` verifica questo stato PRIMA di ogni esecuzione
    (non solo all'avvio), quindi il toggle ha effetto immediato senza
    restart di nessun container.

    Se la quota e' esaurita oggi, l'auto-pausa (`sync_job_settings_with_quota`,
    chiamata anche qui SUBITO DOPO l'update) corregge di nuovo a
    disabilitato un eventuale toggle manuale sui SOLI job che chiamano
    API-Sports (`data_daily_refresh`/`data_sync_today`/`data_future_sync`/
    `data_sync_live`): la risposta di questa chiamata riflette gia' il
    valore corretto (mai "acceso" per un solo istante). `data_settlement`/
    `ml_training` non sono mai toccati dall'auto-pausa (non chiamano il
    provider esterno) e un loro toggle ha sempre effetto reale."""
    try:
        update_job_settings(payload.updates)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    remember_operator_toggles_during_pause(payload.updates)
    sync_job_settings_with_quota()
    pause_state = get_quota_pause_state()
    return JobSettingsResponse(
        jobs=list_job_definitions(),
        quota_paused=bool(pause_state.get("paused_date")),
        quota_paused_since=pause_state.get("paused_date"),
    )


@app.get("/settings/isolated-markets", response_model=IsolatedMarketsResponse)
def get_settings_isolated_markets() -> IsolatedMarketsResponse:
    """Mercati esclusi dal default del MIX multi-mercato delle schedine
    (`BetslipService.generate_exploration_for_day` quando il chiamante non
    passa `markets` esplicitamente - vedi `market_isolation_policy.py`).
    Un mercato isolato resta comunque generabile esplicitamente (es. una
    sezione mono-mercato che lo interroga da solo): questa lista non tocca
    ne' il ModelRegistry ne' il ledger, solo il default del mix."""
    return IsolatedMarketsResponse(
        isolated_markets=sorted(get_isolated_markets()),
        active_markets=ModelRegistry().list_active_markets(),
    )


@app.post("/settings/isolated-markets", response_model=IsolatedMarketsResponse)
def post_settings_isolated_markets(payload: IsolatedMarketsUpdateRequest) -> IsolatedMarketsResponse:
    """Sostituisce INTERAMENTE la lista dei mercati isolati (mai un merge
    parziale, vedi `market_isolation_policy.set_isolated_markets`). Il job
    schedulato `prediction_snapshot_refresh` e il bottone "Genera e salva"
    rileggono questa lista ad ogni generazione (nessuna cache in-process),
    quindi il toggle ha effetto immediato senza restart di nessun
    container - stesso principio gia' applicato a `/settings/jobs`."""
    updated = set_isolated_markets(payload.markets)
    return IsolatedMarketsResponse(
        isolated_markets=sorted(updated),
        active_markets=ModelRegistry().list_active_markets(),
    )


@app.put("/settings/jobs/{job_id}/schedule", response_model=JobScheduleResponse)
def put_settings_job_schedule(job_id: str, payload: JobScheduleUpdateRequest) -> JobScheduleResponse:
    """Salva un override di orario/intervallo per `job_id` (2026-09-09,
    "maggiore controllo" richiesto dall'operatore). Il container
    `scheduler` rilegge questo valore PRIMA di ogni esecuzione (heartbeat
    ogni 30s, vedi `src/jobs/scheduler.py::_is_job_due`), quindi ha effetto
    immediato senza restart di nessun container - stesso principio gia'
    applicato al toggle enabled/disabled.

    Le chiavi accettate dipendono dallo `schedule_kind` del job (vedi
    `GET /settings/jobs`): un `job_id` sconosciuto o un set di chiavi/
    valori non valido per quel job risulta in 400 (mai un override
    silenziosamente scartato o applicato a meta')."""
    if job_id not in JOB_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Job id non riconosciuto: {job_id}")

    schedule = {key: value for key, value in payload.model_dump().items() if value is not None}
    try:
        update_job_schedule(job_id, schedule)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cfg = load_app_config()
    return JobScheduleResponse(
        job_id=job_id,
        schedule_kind=JOB_DEFINITIONS[job_id]["schedule_kind"],
        schedule=resolve_job_schedule(job_id, cfg=cfg),
        schedule_is_default=False,
    )


@app.delete("/settings/jobs/{job_id}/schedule", response_model=JobScheduleResponse)
def delete_settings_job_schedule(job_id: str) -> JobScheduleResponse:
    """Rimuove l'override di orario/intervallo per `job_id`, tornando al
    default calcolato da `AppConfig` (variabili d'ambiente) - stesso
    effetto immediato (senza restart) del salvataggio."""
    if job_id not in JOB_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Job id non riconosciuto: {job_id}")

    reset_job_schedule(job_id)
    cfg = load_app_config()
    return JobScheduleResponse(
        job_id=job_id,
        schedule_kind=JOB_DEFINITIONS[job_id]["schedule_kind"],
        schedule=resolve_job_schedule(job_id, cfg=cfg),
        schedule_is_default=True,
    )


def _is_today_utc(iso_ts: Optional[str]) -> bool:
    """API-Sports resetta la quota giornaliera a mezzanotte UTC: uno
    snapshot `status_*` di un giorno UTC precedente NON e' piu' affidabile
    (es. "100% esaurita ieri" mostrato ancora oggi che la quota si e'
    resettata sarebbe un falso allarme, opposto ma speculare al bug
    originale) - va quindi trattato come scaduto e si ricade sulla stima
    passiva finche' l'utente non fa un nuovo controllo reale."""
    if not iso_ts:
        return False
    try:
        dt = datetime.fromisoformat(iso_ts)
    except ValueError:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).date() == datetime.now(timezone.utc).date()


def _build_quota_response(cfg, snapshot: Optional[dict[str, Any]]) -> ApiQuotaResponse:
    """Costruisce la risposta di `/settings/quota` preferendo SEMPRE, se
    disponibile e riferito ALLA GIORNATA UTC CORRENTE (vedi `_is_today_utc`),
    l'ultimo check live autoritativo (`status_*`, popolato da
    `ApiSportsProvider.get_status()` via `POST /settings/quota/refresh` o
    automaticamente non appena una chiamata dati incontra `errors` -
    vedi `_mark_quota_exhausted`) rispetto alla stima passiva dedotta dagli
    header `x-ratelimit-*` (`daily_remaining`, popolato da QUALSIASI
    chiamata dati - vedi `record_quota_snapshot`). La stima passiva puo'
    essere disallineata dalla realta' (bug diagnosticato 2026-09-05:
    mostrava 0% anche con quota reale al 100%, perche' l'header
    `x-ratelimit-requests-remaining` NON e' un segnale affidabile di
    esaurimento - solo il campo `errors` del body lo e')."""
    if not snapshot:
        return ApiQuotaResponse(
            available=False,
            daily_limit=cfg.api_sports_daily_limit,
            message="Nessuna chiamata API-Sports ancora registrata da questo deploy.",
        )

    status_current = snapshot.get("status_requests_current")
    status_limit = snapshot.get("status_requests_limit_day")
    status_updated_at = snapshot.get("status_updated_at")
    if (
        isinstance(status_current, int)
        and isinstance(status_limit, int)
        and status_limit > 0
        and _is_today_utc(status_updated_at)
    ):
        daily_used = status_current
        daily_limit = status_limit
        daily_remaining = max(daily_limit - daily_used, 0)
        daily_used_percentage = round(min(daily_used / daily_limit * 100, 100.0), 1)
        error_message = snapshot.get("status_error_message")
        return ApiQuotaResponse(
            available=True,
            source="live",
            plan=snapshot.get("status_plan"),
            daily_limit=daily_limit,
            daily_remaining=daily_remaining,
            daily_used=daily_used,
            daily_used_percentage=daily_used_percentage,
            minute_limit=snapshot.get("minute_limit"),
            minute_remaining=snapshot.get("minute_remaining"),
            updated_at=snapshot.get("status_updated_at") or snapshot.get("updated_at"),
            message=f"Provider API-Sports: {error_message}" if error_message else None,
        )

    daily_remaining = snapshot.get("daily_remaining")
    if daily_remaining is None:
        return ApiQuotaResponse(
            available=False,
            daily_limit=cfg.api_sports_daily_limit,
            message="Nessuna chiamata API-Sports ancora registrata da questo deploy.",
        )

    # Preferisce il limite REALE osservato nell'header `x-ratelimit-requests-
    # limit` (vedi `ApiSportsProvider._handle_quota_headers`) al fallback
    # hardcoded `API_SPORTS_DAILY_LIMIT`, che puo' disallinearsi dal piano
    # effettivo se questo non viene aggiornato manualmente.
    daily_limit = snapshot.get("daily_limit") or cfg.api_sports_daily_limit
    daily_used: Optional[int] = None
    daily_used_percentage: Optional[float] = None
    if isinstance(daily_remaining, int) and daily_limit > 0:
        daily_used = max(daily_limit - daily_remaining, 0)
        daily_used_percentage = round(min(daily_used / daily_limit * 100, 100.0), 1)

    return ApiQuotaResponse(
        available=True,
        source="estimated",
        daily_limit=daily_limit,
        daily_remaining=daily_remaining,
        daily_used=daily_used,
        daily_used_percentage=daily_used_percentage,
        minute_limit=snapshot.get("minute_limit"),
        minute_remaining=snapshot.get("minute_remaining"),
        updated_at=snapshot.get("updated_at"),
        message=(
            'Stima non verificata (l\'header di rate-limit NON e\' affidabile per capire se la quota giornaliera'
            ' e\' esaurita): clicca "Aggiorna" per un controllo reale su API-Sports.'
        ),
    )


@app.get("/settings/quota", response_model=ApiQuotaResponse)
def get_settings_quota() -> ApiQuotaResponse:
    """Pagina Impostazioni: stato quota giornaliera API-Sports. Lettura
    VELOCE e senza consumare chiamate reali - mostra l'ultimo valore noto
    (live se gia' stato eseguito un `POST /settings/quota/refresh`, stima
    altrimenti). Per un controllo certo vedi `post_settings_quota_refresh`."""
    cfg = load_app_config()
    snapshot = get_quota_snapshot()
    return _build_quota_response(cfg, snapshot)


@app.post("/settings/quota/refresh", response_model=ApiQuotaResponse)
def post_settings_quota_refresh() -> ApiQuotaResponse:
    """Bottone "Aggiorna" in Impostazioni: a differenza di `GET
    /settings/quota` (che rilegge solo la cache locale), questo endpoint
    interroga DAVVERO l'endpoint ufficiale `GET /status` di API-Sports
    (`ApiSportsProvider.get_status`, 1 chiamata reale consumata) e
    restituisce il consumo AUTORITATIVO - lo stesso numero della dashboard
    account api-sports.io. Non e' in polling automatico apposta (per non
    sprecare quota solo per controllarla): parte SOLO dal click esplicito
    dell'utente."""
    cfg = load_app_config()
    provider = ApiSportsProvider()
    status = provider.get_status()
    snapshot = get_quota_snapshot()
    response = _build_quota_response(cfg, snapshot)
    if status is None and response.source != "live":
        response.message = (
            "Controllo reale su API-Sports non riuscito (rete/config): mostrato l'ultimo valore stimato noto."
        )
    return response


def _sportapi7_quota_response(message: Optional[str] = None) -> SportApi7QuotaResponse:
    from src.service_ia.sportapi7 import quota_state

    data = quota_state.summary(quota_state.read_snapshot(), reserve=quota_state.reserve_calls())
    if not data.get("available"):
        message = message or 'Nessun valore registrato: clicca "Aggiorna" (1 chiamata) o attendi il prossimo giro dei job.'
    elif data.get("renewed_since_snapshot"):
        message = message or 'La quota si e\' rinnovata dopo l\'ultimo valore registrato: clicca "Aggiorna".'
    return SportApi7QuotaResponse(**data, message=message)


@app.get("/settings/sportapi7-quota", response_model=SportApi7QuotaResponse)
def get_settings_sportapi7_quota() -> SportApi7QuotaResponse:
    """Impostazioni: quota mensile SportAPI7 dall'ultimo valore salvato (job o "Aggiorna"). Nessuna chiamata."""
    return _sportapi7_quota_response()


@app.post("/settings/sportapi7-quota/refresh", response_model=SportApi7QuotaResponse)
def post_settings_sportapi7_quota_refresh() -> SportApi7QuotaResponse:
    """Bottone "Aggiorna": 1 chiamata reale a SportAPI7 (elenco stagioni Serie A) per leggere gli header
    della quota. Solo su click, mai in polling."""
    from src.service_ia.sportapi7 import quota_state
    from src.service_ia.sportapi7.client import SportApi7Client, SportApi7Error

    client = SportApi7Client(max_retries=1)
    try:
        client.seasons(23)
    except SportApi7Error as exc:
        if client.quota_remaining is None:
            return _sportapi7_quota_response(f"Controllo su SportAPI7 non riuscito: {exc}")
    quota_state.record_from_client(client)
    return _sportapi7_quota_response()





















