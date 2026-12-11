from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: str


class LoginRequest(BaseModel):
    username: str
    password: str


class ChangeCredentialsRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_username: Optional[str] = Field(default=None, min_length=1, max_length=150)
    new_password: Optional[str] = Field(default=None, min_length=8, max_length=200)

    @model_validator(mode="after")
    def _at_least_one_change(self):
        if self.new_username is not None:
            self.new_username = self.new_username.strip()
            if not self.new_username:
                raise ValueError("new_username non puo' essere vuoto")
        if self.new_username is None and self.new_password is None:
            raise ValueError("Indica new_username e/o new_password")
        return self


class UpdateProviderKeyRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    value: str = Field(min_length=8, max_length=500)


class LoginResponse(BaseModel):
    username: str


class AuthMeResponse(BaseModel):
    username: str


class DatabaseHealthResponse(BaseModel):
    status: str
    database_url: str
    schema: str
    driver: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    database: Optional[str] = None
    username: Optional[str] = None
    counts: dict[str, Optional[int]]
    error: Optional[str] = None


class PredictRequest(BaseModel):
    fixture_id: int = Field(..., description="Fixture id from match table")


class PredictResponse(BaseModel):
    market: str
    fixture_id: int
    prediction: int
    probability: float
    model_run_id: Optional[str] = None
    model_name: Optional[str] = None


class JobImportRequest(BaseModel):
    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    from_date: Optional[str] = None
    to_date: Optional[str] = None
    fixture_date: Optional[str] = None
    statuses: Optional[str] = None
    days_ahead: Optional[int] = None
    async_run: bool = True


class JobTodayUpdateRequest(BaseModel):
    target_date: Optional[str] = None
    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    async_run: bool = True


class JobLiveSyncRequest(BaseModel):
    """LIVE-01: sync manuale del dataset LIVE distinto (`live_fixture_snapshot`
    /`live_match_event`/`live_fixture_stat_snapshot`) - MAI le tabelle
    pre-match `match`/`statistics`/`odds`."""

    leagues: Optional[list[int]] = None
    include_events: bool = True
    include_statistics: bool = True
    async_run: bool = True


class JobFutureSyncRequest(BaseModel):
    days_ahead: int = 7
    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    async_run: bool = True


class JobDailyRefreshRequest(BaseModel):
    """Bottone "Aggiorna tutto" del Data Center: combina in un'unica azione
    l'import delle partite disputate IERI (tutti i campionati censiti se
    `leagues` non e' valorizzato) con la sync del calendario prossimo
    (`days_ahead` giorni, default 7)."""

    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    days_ahead: int = 7
    async_run: bool = True


class JobDataQualityReportRequest(BaseModel):
    """Bottone "Aggiorna report" della pagina Data Quality: ricalcola il
    report (coverage odds/anomalie/distribuzione) e lo registra come job -
    stessa funzione (`run_data_quality_report`) usata dal job schedulato
    omonimo (vedi `src/jobs/scheduler.py`). Non chiama alcun provider
    esterno (solo dati gia' a DB)."""

    top_n: int = 20
    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    async_run: bool = True


class JobPredictionSnapshotRefreshRequest(BaseModel):
    """Bottone "Ricalcola previsioni del giorno" della Dashboard: forza ORA
    il giro che normalmente gira a schedule ogni N minuti
    (`run_prediction_snapshot_refresh`), scopato al solo `target_date`
    (la data selezionata nel filtro) invece delle finestre "prossimi N
    giorni" + "ultimi N conclusi". Senza `target_date` esegue il giro
    completo di default. Non chiama alcun provider esterno."""

    target_date: Optional[str] = None
    async_run: bool = True


class JobSettlementRequest(BaseModel):
    from_date: Optional[str] = None
    to_date: Optional[str] = None
    seasons: Optional[list[int]] = None
    leagues: Optional[list[int]] = None
    async_run: bool = True


class JobRetrainRequest(BaseModel):
    markets: Optional[list[str]] = None
    seasons: Optional[list[int]] = None
    selection_method: str = "kbest"
    async_run: bool = True


class JobOfficialCaptureRequest(BaseModel):
    """Bottone "Esegui ora" di Impostazioni per il job 'Cattura PLAY
    ufficiali': stessa funzione del job schedulato omonimo
    (`run_official_prediction_capture`). Non chiama alcun provider esterno,
    nessun parametro di filtro (sempre l'intera finestra pre-kickoff
    configurata)."""

    async_run: bool = True


class JobScorerRequest(BaseModel):
    """"Esegui ora" dei job marcatori (`scorer_predictions` / `scorer_training`)."""

    async_run: bool = True


class JobTeamRatingRefreshRequest(BaseModel):
    """Bottone "Esegui ora" di Impostazioni per il job 'Aggiorna rating
    squadre': stessa funzione del job schedulato omonimo
    (`run_team_rating_refresh`). Non chiama alcun provider esterno, nessun
    parametro di filtro (rilegge sempre l'intero storico partite concluse)."""

    async_run: bool = True


class JobModelConsensusRefreshRequest(BaseModel):
    """Bottone "Esegui ora" di Impostazioni per il job 'Aggiorna Model
    Consensus': stessa funzione del job schedulato omonimo
    (`run_model_consensus_refresh`). Non chiama alcun provider esterno."""

    days_ahead: Optional[int] = None
    recently_finished_days: Optional[int] = None
    async_run: bool = True


class JobResponse(BaseModel):
    queued: bool
    message: str
    details: Optional[dict[str, Any]] = None


class JobStatusResponse(BaseModel):
    """Polling di un singolo job (barra di avanzamento "Ricalcola previsioni")."""

    job_id: str
    job_type: str
    status: str
    params: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    error: Optional[dict[str, Any]] = None
    queued_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_seconds: Optional[float] = None


class JobSettingRow(BaseModel):
    job_id: str
    label: str
    description: str
    enabled: bool
    # True per i job che chiamano DAVVERO il provider esterno API-Sports
    # (quindi coinvolti dall'auto-pausa per quota esaurita - vedi
    # `src/jobs/job_settings.py::QUOTA_SENSITIVE_JOB_IDS`): `ml_training` lavora
    # solo su dati gia' a DB e resta `False`; `data_settlement` resta `False`
    # (mai in pausa automatica) ma vedi `partially_calls_api_sports`.
    calls_api_sports: bool = False
    # Campo additivo: True se il job usa API-Sports solo in un passo iniziale
    # che viene saltato a quota esaurita (`data_settlement`), senza essere
    # messo in pausa. Il frontend puo' ignorarlo.
    partially_calls_api_sports: bool = False
    # Orario/intervallo editabile (2026-09-09): `schedule_kind` distingue la
    # FORMA dello `schedule` ("daily" -> {"hour","minute"}, "interval_minutes"
    # -> {"interval_minutes"}, "interval_seconds" -> {"interval_seconds"}) -
    # il frontend sceglie il controllo giusto (time picker vs number input)
    # in base a questo campo. `schedule` e' il valore EFFETTIVO corrente
    # (override salvato se presente, altrimenti il default da variabili
    # d'ambiente) - vedi `src/jobs/job_settings.py::resolve_job_schedule`.
    schedule_kind: str
    schedule: dict[str, int]
    schedule_is_default: bool = True
    # Ordine/inclusione per "Aggiorna tutto manualmente" (Impostazioni):
    # vedi `src/jobs/job_settings.py::JOB_DEFINITIONS` per il significato.
    run_all_priority: int = 999
    run_all_included: bool = True
    # Scheda delle Impostazioni: "retrain" o "quotidiani" (vedi `job_settings.list_job_definitions`).
    group: str = "quotidiani"
    # Job ombrello che lo esegue gia' al suo interno (es. "data_daily_refresh"), None se nessuno.
    part_of: Optional[str] = None
    # Esecuzione in corso adesso (qualunque ne sia l'origine): {job_id, status, summary, started_at}.
    active_run: Optional[dict[str, Any]] = None


class JobSettingsResponse(BaseModel):
    jobs: list[JobSettingRow]
    # Auto-pausa per quota API-Sports esaurita (vedi
    # `src/jobs/job_settings.py::sync_job_settings_with_quota`): quando
    # `quota_paused=True` tutti i job risultano forzatamente disabilitati
    # fino al reset della quota (`quota_paused_since`, data UTC ISO), poi
    # ripristinati automaticamente allo stato precedente.
    quota_paused: bool = False
    quota_paused_since: Optional[str] = None


class JobSettingsUpdateRequest(BaseModel):
    updates: dict[str, bool] = Field(..., description="Mappa job_id -> enabled (aggiornamento parziale).")


class IsolatedMarketsResponse(BaseModel):
    """Mercati esclusi dal default del MIX multi-mercato delle schedine
    (`market_isolation_policy.get_isolated_markets`) e mercati attivi
    disponibili (`ModelRegistry.list_active_markets`), cosi' il frontend
    puo' offrire un multi-select senza una seconda chiamata."""

    isolated_markets: list[str]
    active_markets: list[str]


class IsolatedMarketsUpdateRequest(BaseModel):
    markets: list[str] = Field(..., description="Sostituisce INTERAMENTE la lista dei mercati isolati (mai un merge parziale).")


class JobScheduleUpdateRequest(BaseModel):
    """Body di `PUT /settings/jobs/{job_id}/schedule`: le chiavi accettate
    dipendono dallo `schedule_kind` del job (vedi `JobSettingRow`) - un job
    "daily" richiede ESATTAMENTE `hour`+`minute`, "interval_minutes" solo
    `interval_minutes`, "interval_seconds" solo `interval_seconds`. Validato
    lato server (range sensati) da `job_settings.py::_validate_schedule` -
    un set di chiavi sbagliato o un valore fuori range risulta in 400."""

    hour: Optional[int] = None
    minute: Optional[int] = None
    interval_minutes: Optional[int] = None
    interval_seconds: Optional[int] = None


class JobScheduleResponse(BaseModel):
    job_id: str
    schedule_kind: str
    schedule: dict[str, int]
    schedule_is_default: bool


class ApiQuotaResponse(BaseModel):
    """Stato quota API-Sports (pagina Impostazioni).

    `source` distingue la fonte del dato:
    - `"live"`: risultato di una vera interrogazione dell'endpoint
      ufficiale `GET /status` di API-Sports (`POST /settings/quota/refresh`,
      bottone "Aggiorna") - stesso numero della dashboard account
      api-sports.io, autoritativo.
    - `"estimated"`: stima dedotta PASSIVAMENTE dagli ultimi header
      `x-ratelimit-*` osservati su una chiamata dati qualsiasi (api o
      scheduler, stato condiviso su disco) - puo' restare disallineata dal
      valore reale se la quota e' stata consumata da processi che non
      passano da questo provider (bug diagnosticato 2026-09-05: senza un
      controllo live, la barra poteva mostrare 0% con la quota reale gia'
      al 100%)."""

    available: bool
    source: Optional[str] = None
    plan: Optional[str] = None
    daily_limit: Optional[int] = None
    daily_remaining: Optional[int] = None
    daily_used: Optional[int] = None
    daily_used_percentage: Optional[float] = None
    minute_limit: Optional[int] = None
    minute_remaining: Optional[int] = None
    updated_at: Optional[str] = None
    message: Optional[str] = None



class SportApi7QuotaResponse(BaseModel):
    """Quota mensile SportAPI7 (RapidAPI) per Impostazioni.

    `reserve_calls` sono le chiamate lasciate ogni mese all'altro progetto che usa la stessa chiave:
    i job si fermano quando `remaining` scende a quel valore (`reserve_reached`). `usable_remaining`
    e' quello che resta davvero a questa app. `reserve_threshold_percentage` e' il punto della barra
    (consumo in %) in cui scatta la riserva."""

    available: bool
    monthly_limit: Optional[int] = None
    remaining: Optional[int] = None
    used: Optional[int] = None
    used_percentage: Optional[float] = None
    reserve_calls: int
    usable_remaining: Optional[int] = None
    reserve_threshold_percentage: Optional[float] = None
    reserve_reached: bool = False
    reset_at: Optional[str] = None
    renewed_since_snapshot: bool = False
    updated_at: Optional[str] = None
    message: Optional[str] = None

class MetricsResponse(BaseModel):
    market: str
    latest: Optional[dict[str, Any]] = None
    production: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = []


class JobsHistoryResponse(BaseModel):
    rows: list[dict[str, Any]]


class PredictionLogResponse(BaseModel):
    rows: list[dict[str, Any]]


class DashboardDayResponse(BaseModel):
    date: str
    total: int
    returned: int
    model_markets: list[str]
    rows: list[dict[str, Any]]


class DashboardLiveResponse(BaseModel):
    date: str
    total: int
    returned: int
    model_markets: list[str]
    rows: list[dict[str, Any]]


class LiveFixturesResponse(BaseModel):
    """LIVE-01: fixture attualmente "live" cosi' come risultano nel dataset
    distinto (ultimo `LiveFixtureSnapshot` per fixture non in stato finale) -
    NON il dettaglio arricchito con predizioni di `/dashboard/live` (quello
    resta invariato, questo endpoint espone il dato grezzo della pipeline)."""

    total: int
    rows: list[dict[str, Any]]


class LiveFixtureEventsResponse(BaseModel):
    fixture_id: int
    total: int
    rows: list[dict[str, Any]]


class LiveFixtureStatisticsResponse(BaseModel):
    fixture_id: int
    total: int
    rows: list[dict[str, Any]]


class DashboardOverviewResponse(BaseModel):
    date: str
    generated_at: str
    counts: dict[str, Any]
    model_markets: list[str]
    live_preview: list[dict[str, Any]]
    day_highlights: list[dict[str, Any]]


class DashboardBundleResponse(BaseModel):
    overview: dict[str, Any]
    live: dict[str, Any]
    day: dict[str, Any]


class DashboardAvailableDatesResponse(BaseModel):
    """Elenco date selezionabili nel filtro UI (TopFilters): dal giorno 1 di
    prediction salvata ad oggi, accumulato progressivamente (mai un
    calendario libero)."""

    dates: list[str]
    first_date: Optional[str] = None
    last_date: Optional[str] = None


class DashboardMatchDetailResponse(BaseModel):
    fixture: Optional[dict[str, Any]] = None
    timeline: list[dict[str, Any]]
    odds_summary: dict[str, list[dict[str, Any]]]
    bookmaker_baseline: dict[str, Any] = {}
    decision_cards: list[dict[str, Any]]
    predictions: dict[str, Any]
    model_markets: list[str]
    odds_updated_at: Optional[str] = None


class RecomputePredictionsRequest(BaseModel):
    markets: Optional[list[str]] = Field(
        default=None, description="Mercati da ricalcolare (default: tutti quelli registrati)."
    )


class RecomputePredictionsResponse(BaseModel):
    fixture_id: int
    found: bool
    predictions: dict[str, Any]
    model_markets: list[str]


class ModelConsensusResponse(BaseModel):
    fixture_id: int
    market: str
    experts: list[dict[str, Any]]
    oracle_final: Optional[dict[str, Any]] = None
    consensus: dict[str, Any]
    warnings: list[str] = []


class OracleMatchDetailResponse(BaseModel):
    """MATCH-02: dettaglio Oracle completo per una fixture. Ogni sezione e'
    opzionale/vuota quando non disponibile (acceptance criteria "Dati
    mancanti gestiti") - `warnings` elenca esplicitamente quali."""

    fixture_id: int
    overview: dict[str, Any]
    probabilities: list[dict[str, Any]] = []
    value_bets: list[dict[str, Any]] = []
    team_strength: Optional[dict[str, Any]] = None
    expected_goals: Optional[dict[str, Any]] = None
    score_matrix: Optional[dict[str, Any]] = None
    odds_movement: list[dict[str, Any]] = []
    model_consensus: dict[str, Any] = {}
    model_markets: list[str] = []
    warnings: list[str] = []


class DataQualityResponse(BaseModel):
    generated_at: str
    source: dict[str, Any]
    coverage: dict[str, Any]
    anomalies: dict[str, Any]
    distribution: dict[str, Any]
    temporal_checks: dict[str, Any]
    settlement: dict[str, Any]


class PredictionLedgerLogRequest(BaseModel):
    """Input per BET-06: il chiamante fornisce fixture/market/outcome +
    probabilita'/quota gia' note (tipicamente da model consensus/ORACLE-04 e
    dalle quote correnti); l'endpoint calcola fair_odd/prob_edge/ev/decision
    (BET-01/BET-04, riusati) prima di salvare — mai un client che calcola la
    decisione da solo."""

    fixture_id: int
    market: str
    outcome: str
    p_model: Optional[float] = None
    p_market_fair: Optional[float] = None
    odd: Optional[float] = None
    samples: int = 0
    model_run_id: Optional[str] = None
    model_name: Optional[str] = None
    kickoff_at: Optional[str] = None
    stake: float = 1.0
    dedupe: bool = True


class PredictionLedgerResponse(BaseModel):
    rows: list[dict[str, Any]]
    total: int


class PredictionSettlementResponse(BaseModel):
    ledger_candidates: int
    ledger_settled_win: int
    ledger_settled_loss: int
    ledger_void: int
    ledger_still_pending: int
    errors: list[dict[str, Any]] = []


class PaperPnlResponse(BaseModel):
    market: Optional[str] = None
    raw_summary: dict[str, Any]
    report: dict[str, Any]


class OfficialPerformanceResponse(BaseModel):
    source: str
    cohort: str
    generated_at: str
    filters: dict[str, Any]
    sample_size: int
    settled_count: int
    void_count: int
    pending_count: int
    overall: dict[str, Any]
    breakdowns: dict[str, Any]
    # Stessi "overall"/"breakdowns" sopra, ma ripetuti per ciascuna decisione
    # del motore (PLAY/BORDERLINE/"NO BET") + "ALL" (le tre insieme) - "overall"/
    # "breakdowns" restano SOLO-PLAY per compatibilita' con i chiamanti esistenti,
    # qui l'operatore vede anche cosa sarebbe successo su BORDERLINE/NO BET.
    by_decision: dict[str, Any] = {}


class OfficialClvResponse(BaseModel):
    source: str
    cohort: str
    generated_at: str
    filters: dict[str, Any]
    sample_size: int
    settled_count: int
    void_count: int
    pending_count: int
    overall: dict[str, Any]
    breakdowns: dict[str, Any]
    rows: list[dict[str, Any]]
    # Additivo: stesso riepilogo CLV per decisione del motore (PLAY/
    # BORDERLINE/"NO BET") + "ALL", ciascuno con `sample_size`, `overall` e
    # `breakdowns.market`. overall/breakdowns/rows sopra restano SOLO-PLAY.
    by_decision: dict[str, Any] = {}


class BetslipPoolResponse(BaseModel):
    """SLIP-01: pool di pick candidati per la Schedina Oracle. `picks`/
    `excluded` sono liste di dict gia' "appiattiti" da `PickPoolResult`
    (`dataclasses.asdict`) - vedi `src/oracle/betslip/pick_pool.py`."""

    pool_id: str
    generated_at: str
    policy_version: str
    picks: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []


class BetslipGenerateResponse(BaseModel):
    """SLIP-03: schedine 2/3/4 eventi generate per i tre profili di rischio
    (Safe/Balanced/Aggressive). `profiles` mappa il nome del profilo alla
    lista di schedine generate (gia' "appiattite" da `dataclasses.asdict`) -
    vedi `src/oracle/betslip/betslip_builder.py`, ciascuna con quota
    combinata e probabilita' (naive/corretta per la correlazione)
    dichiarate con metodo esplicito. `pool_id`/`pool_policy_version`
    tracciano il Pick Pool (SLIP-01) da cui le schedine sono state
    generate."""

    generated_at: str
    correlation_ruleset_version: str
    pool_id: Optional[str] = None
    pool_policy_version: Optional[str] = None
    pool_considered: int
    profiles: dict[str, list[dict[str, Any]]] = {}
    decision_groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    warnings: list[str] = []
    # dict[str, Any] (non piu' dict[str, int], 2026-10-06): include anche
    # "mono_market", un report ANNIDATO per mercato (vedi
    # BetslipService.generate_and_snapshot_mono_market_for_day) accanto ai
    # contatori semplici del mix multi-mercato.
    snapshot_report: Optional[dict[str, Any]] = None


class OfficialBetslipListResponse(BaseModel):
    total: int
    rows: list[dict[str, Any]] = []


class BetslipProposalListResponse(BaseModel):
    total: int
    rows: list[dict[str, Any]] = []


class OfficialBetslipStatisticsResponse(BaseModel):
    statistics: dict[str, Any]


class BettingStatisticsResponse(BaseModel):
    generated_at: str
    filters: dict[str, Any]
    overview: dict[str, Any]
    markets: dict[str, Any]
    slips: dict[str, Any]


class ModelRegistryOverviewResponse(BaseModel):
    """OPS-02: vista lifecycle per mercato — `latest` (ultimo run
    registrato, MAI implicitamente production) vs `production` (run
    attualmente in stage 'production', se presente) vs `history` (tutti i
    run registrati, decorati con `current_stage`/`promotion_history`)."""

    market: str
    latest: Optional[dict[str, Any]] = None
    production: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = []


class MarketDiagnosticsEntry(BaseModel):
    """Esito diagnostico per UN mercato (2026-09-12) - vedi
    `src/ml/evaluation/model_diagnostics_service.py::MarketDiagnostics`.
    `status != "ok"` -> i campi numerici restano `None`/liste vuote (mai un
    valore inventato): il frontend mostra quel mercato come "non ancora
    disponibile" invece di un grafico vuoto o un numero fittizio."""

    market: str
    status: str
    n_oof: Optional[int] = None
    champion: Optional[str] = None
    stage: Optional[str] = None
    accuracy: Optional[float] = None
    auc: Optional[float] = None
    cm: Optional[dict[str, int]] = None
    class0: Optional[dict[str, float]] = None
    class1: Optional[dict[str, float]] = None
    weighted: Optional[dict[str, float]] = None
    roc_fpr: list[float] = []
    roc_tpr: list[float] = []


class ModelDiagnosticsResponse(BaseModel):
    generated_at: str
    markets: list[MarketDiagnosticsEntry]


class ModelLegendEntry(BaseModel):
    """Una riga della legenda "quale soglia, quale direzione conviene
    giocare" per un mercato (2026-09-19, richiesta esplicita operatore) -
    espone direttamente `OVER_SIGNAL_THRESHOLDS`/`LINE_MARKET_SIGNAL_
    THRESHOLDS` (mai duplicati/ricopiati nel frontend, unica fonte di
    verita' i due moduli di policy) + `active_in_production` verificato al
    momento della richiesta (`ModelRegistry.get_production`), cosi' una
    soglia "di riferimento" su un mercato senza modello promosso (es.
    corners) si distingue subito da una davvero operativa."""

    market: str
    market_label: str
    policy_family: str  # "over_signal" | "line_market_signal" | "generic_decision_policy"
    direction: Optional[str] = None  # "over" | "under" | None (generic_decision_policy non ha una direzione fissa)
    threshold: Optional[float] = None
    expected_precision: Optional[float] = None
    expected_recall: Optional[float] = None
    expected_accuracy: Optional[float] = None
    active_in_production: bool
    note: Optional[str] = None


class ModelLegendResponse(BaseModel):
    generated_at: str
    policy_versions: dict[str, str]
    entries: list[ModelLegendEntry]


class PromotionEvaluationResponse(BaseModel):
    """OPS-02: verdetto del gate metriche + confronto candidate/production
    per un run, SENZA eseguire alcuna modifica (dry-run) — vedi
    `src/ml/registry/promotion_policy.py::evaluate_promotion`."""

    run_id: str
    market: str
    production_run_id: Optional[str] = None
    to_stage: str
    policy_version: str
    allowed: bool
    gate: dict[str, Any]
    comparison: Optional[dict[str, Any]] = None
    blocking_reasons: list[str] = []


class PromotionRequest(BaseModel):
    run_id: str
    to_stage: str = "production"
    reason: Optional[str] = None
    actor: str = "manual"
    force: bool = False


class RollbackRequest(BaseModel):
    to_run_id: Optional[str] = None
    reason: Optional[str] = None
    actor: str = "manual"


class PromotionResponse(BaseModel):
    """Esito di `POST /models/{market}/promote` o `/rollback`. Quando
    `promoted=False` (gate bloccante e `force=False`), `run` riflette lo
    stage INVARIATO del run — nessuna promozione e' avvenuta (acceptance
    criteria "Ultimo training non diventa automaticamente production")."""

    promoted: bool
    run_id: str
    market: str
    to_stage: str
    evaluation: Optional[dict[str, Any]] = None
    run: Optional[dict[str, Any]] = None


class PromotionHistoryResponse(BaseModel):
    """OPS-02 (acceptance criteria "Audit promotion"): tutti gli eventi di
    `promotion_history.jsonl` per il mercato, incluse le promozioni
    bloccate dal gate e i rollback - non solo le promozioni riuscite."""

    market: str
    events: list[dict[str, Any]] = []


class MonitoringOverviewResponse(BaseModel):
    """OPS-03: risposta aggregata per la dashboard di monitoring. Senza
    `market`, `calibration_drift`/`feature_coverage` restano `None`
    (richiedono un modello/mercato specifico)."""

    generated_at: str
    market: Optional[str] = None
    thresholds_version: str
    prediction_volume: dict[str, Any]
    calibration_drift: Optional[dict[str, Any]] = None
    roi_rolling: dict[str, Any]
    feature_coverage: Optional[dict[str, Any]] = None
    alerts: list[dict[str, Any]] = []


class MonitoringAlertsResponse(BaseModel):
    """OPS-03 (acceptance criteria "Alert base"): SOLO l'elenco alert,
    utile per un polling leggero e frequente senza ricalcolare l'intero
    `MonitoringOverviewResponse`."""

    generated_at: str
    market: Optional[str] = None
    thresholds_version: str
    alerts: list[dict[str, Any]] = []


# Con `from __future__ import annotations` attivo, Pydantic v2 puo' lasciare
# un modello in stato "deferred" (mock) finche' nessuno lo valida/serializza
# davvero - e se quel modello e' usato SOLO come body di un endpoint mai
# chiamato prima del primo `GET /openapi.json`, FastAPI incontra
# `PydanticUserError: ... is not fully defined` in fase di generazione dello
# schema OpenAPI (vedi https://errors.pydantic.dev/.../u/class-not-fully-defined).
# Forziamo qui il build EAGER di ogni modello del modulo, cosi' nessun nuovo
# schema aggiunto in futuro puo' ripresentare lo stesso problema.
for _name, _obj in list(globals().items()):
    if isinstance(_obj, type) and issubclass(_obj, BaseModel) and _obj is not BaseModel:
        _obj.model_rebuild(force=True)
del _name, _obj

