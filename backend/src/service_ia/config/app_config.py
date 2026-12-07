from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


# Default runtime DB: SOLO un Postgres locale, senza password. Le credenziali
# vere arrivano sempre dalla variabile d'ambiente DATABASE_URL (Railway o
# properties/config.env locale, che NON va committato). Usato solo se
# DATABASE_URL non e' valorizzata affatto.
DEFAULT_DATABASE_URL = "postgresql://postgres@localhost:5432/match_db"  # solo sviluppo locale: in produzione DATABASE_URL arriva dall'ambiente
DEFAULT_DATABASE_SCHEMA = "public"
_ENV_LOADED = False


def _load_project_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    env_path = os.path.join(project_root, "properties", "config.env")
    load_dotenv(dotenv_path=env_path)
    _ENV_LOADED = True


def _parse_int_list(raw: str | None, default: list[int]) -> list[int]:
    if not raw:
        return default

    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item))
        except ValueError:
            continue

    return values or default


def _int_env(*names: str, default: int) -> int:
    """Legge il primo env var valorizzato tra `names` (in ordine), utile
    per introdurre un nuovo nome di variabile PIU' esplicito (es.
    `TRAINING_HOUR`) mantenendo un fallback sul nome legacy (`SCHEDULER_HOUR`)
    gia' eventualmente configurato in ambienti esistenti (OPS-01: mai
    rompere una configurazione gia' in uso)."""
    for name in names:
        value = os.environ.get(name)
        if value not in (None, ""):
            try:
                return int(value)
            except ValueError:
                continue
    return default


@dataclass
class AppConfig:
    leagues: list[int]
    seasons: list[int]
    # OPS-01: orari/intervalli dei job SEPARATI (mai un unico "scheduler_hour"
    # condiviso da data job e training job - vedi `src/jobs/scheduler.py`).
    # Data jobs: frequenti, in minuti (IntervalTrigger).
    data_sync_interval_minutes: int
    settlement_interval_minutes: int
    # Future sync: giornaliero (le fixture future non richiedono la stessa
    # frequenza delle fixture odierne/in corso).
    future_sync_hour: int
    future_sync_minute: int
    # Daily refresh combinato: STESSO job invocato dal bottone "Aggiorna
    # tutto" (Sidebar, sempre visibile) - importa le partite di IERI (tutti
    # i campionati censiti) + sync del calendario prossimo in una finestra
    # di `daily_refresh_days_ahead` giorni (con upsert anche sulle partite
    # gia' presenti). Orario di default (05:00) volutamente DOPO mezzanotte
    # e PRIMA di `future_sync_hour`/`training_hour`, cosi' "ieri" e' un
    # giorno ormai completo (tutte le partite serali sono terminate).
    daily_refresh_hour: int
    daily_refresh_minute: int
    daily_refresh_days_ahead: int
    # Training job: giornaliero, orario INDIPENDENTE dai data job (mai un
    # retrain automatico legato al ciclo di import - acceptance criteria
    # "No retrain automatico ad ogni import"). Nome storico "scheduler_hour"/
    # "scheduler_minute" (env `SCHEDULER_HOUR`/`SCHEDULER_MINUTE`) mantenuto
    # come fallback per compatibilita' con ambienti gia' configurati.
    training_hour: int
    training_minute: int
    # LIVE-01: pipeline dati live SEPARATA dai data job pre-match sopra -
    # polling frequente (secondi, non minuti: i punteggi/eventi live cambiano
    # molto piu' spesso delle fixture odierne) e TTL di una cache dedicata
    # (mai la stessa `_api_cache` di `DashboardService`, che resta invariata)
    # per evitare chiamate HTTP ripetute entro la stessa finestra di poll.
    live_sync_interval_seconds: int
    live_cache_ttl_seconds: int
    # Limite giornaliero del piano API-Sports attivo, usato SOLO per
    # calcolare la percentuale di quota consumata mostrata in Impostazioni
    # (`GET /settings/quota`) - l'header `x-ratelimit-requests-remaining`
    # espone solo il RIMANENTE, mai il limite totale, quindi va configurato
    # esplicitamente (default 7500, osservato nei log del piano attuale).
    api_sports_daily_limit: int
    database_url: str
    database_schema: str
    # Job "Aggiorna report Data Quality" (pagina Data Quality): ricalcola
    # periodicamente il report (coverage/anomalie/distribuzione) e lo logga
    # come job - stessa funzione (`run_data_quality_report`) usata dal
    # bottone manuale "Aggiorna report". Con default fine di riga (invece
    # che posizionale come gli altri campi) nessun costrutto `AppConfig(...)`
    # gia' esistente (test compresi) si rompe se non lo valorizza esplicitamente.
    data_quality_interval_minutes: int = 60
    # Job "Aggiorna predizioni salvate" (2026-09-09, banca dati predizioni
    # richiesta dall'operatore): ricalcola in BACKGROUND le predizioni delle
    # fixture NS nella finestra oggi->oggi+N giorni la cui fingerprint di
    # feature e' cambiata da ultimo calcolo (`PredictionSnapshotService`),
    # cosi' che la Dashboard, quando aperta, legga quasi sempre una riga
    # gia' calcolata (zero inferenza ML nel percorso della richiesta
    # utente). Intervallo moderato di default: le quote non richiedono una
    # freschezza al minuto per questo scopo (la Dashboard resta comunque
    # protetta dalla cache/finestra oraria API gia' esistenti).
    prediction_snapshot_interval_minutes: int = 30
    # Cattura automatica delle PLAY ufficiali. Il job gira frequentemente,
    # ma registra una fixture una sola volta quando entra nella finestra
    # pre-kickoff configurata.
    official_capture_interval_minutes: int = 5
    official_capture_minutes_before_kickoff: int = 60
    # Job "Quote di chiusura (CLV)": scarica le quote vicino al kickoff per le
    # partite con giocate ufficiali (al massimo 2 chiamate API-Sports per
    # partita, vedi `closing_odds_capture_service`). Le finestre sono di 5
    # minuti: un intervallo piu' lungo le salterebbe.
    closing_odds_capture_interval_minutes: int = 5
    # Job "Aggiorna rating squadre" (2026-09-24, tabella `team_rating`):
    # ricalcola in BACKGROUND lo stato corrente (EXP-01) per OGNI squadra
    # rileggendo lo storico UNA volta sola, cosi' "Oracle Match Detail" legge
    # sempre una riga gia' calcolata invece di rifare query+ricalcolo
    # sull'intero storico ad ogni apertura. I rating cambiano solo quando
    # una squadra gioca una nuova partita finale: intervallo moderato, non
    # serve la freschezza al minuto dei job quote/punteggi.
    team_rating_refresh_interval_minutes: int = 60
    # Job "Predizioni marcatori": cerca le formazioni ufficiali in arrivo e calcola le probabilita'
    # "il giocatore segna" prima del kickoff.
    scorer_predictions_interval_minutes: int = 10
    # Training marcatori (candidate, mai promosso da solo): una volta al giorno, orario separato.
    scorer_training_hour: int = 4
    scorer_training_minute: int = 30
    player_cards_predictions_interval_minutes: int = 10
    player_cards_training_hour: int = 4
    player_cards_training_minute: int = 45
    # Job "Aggiorna Model Consensus" (2026-09-24, tabella
    # `model_consensus_snapshot`): stessa finestra di
    # `prediction_snapshot_interval_minutes` (NS oggi->oggi+N giorni +
    # piccola finestra di concluse recenti), ma per il consensus multi-
    # esperto invece della sola predizione diretta - popola la cache PRIMA
    # che qualcuno apra "Oracle Match Detail".
    model_consensus_refresh_interval_minutes: int = 60
    # Job giornaliero formazioni previste FotMob. Gira dopo il sync del calendario
    # (future_sync 04:30, daily refresh 05:00) cosi' le partite sono gia' a DB.
    fotmob_lineup_hour: int = 6
    fotmob_lineup_minute: int = 30
    fotmob_horizon_hours: int = 96
    fotmob_max_requests_per_run: int = 120
    fotmob_refresh_hours: int = 20
    sportapi7_probe_hour: int = 7
    sportapi7_probe_minute: int = 15
    sportapi7_probe_max_requests: int = 25
    sportapi7_lineup_interval_minutes: int = 240
    sportapi7_horizon_hours: int = 36
    sportapi7_max_requests_per_run: int = 80
    sportapi7_refresh_hours: int = 6


def load_app_config() -> AppConfig:
    _load_project_env()

    default_leagues = [135, 136, 137, 138, 942, 943, 140, 144, 78, 61, 39, 94, 203, 88, 492, 2, 3, 848]
    default_seasons = [2026]

    leagues = _parse_int_list(os.environ.get("APP_LEAGUES"), default_leagues)
    seasons = _parse_int_list(os.environ.get("APP_SEASONS"), default_seasons)

    training_hour = _int_env("TRAINING_HOUR", "SCHEDULER_HOUR", default=23)
    training_minute = _int_env("TRAINING_MINUTE", "SCHEDULER_MINUTE", default=0)
    data_sync_interval_minutes = _int_env("DATA_SYNC_INTERVAL_MINUTES", default=30)
    settlement_interval_minutes = _int_env("SETTLEMENT_INTERVAL_MINUTES", default=60)
    future_sync_hour = _int_env("FUTURE_SYNC_HOUR", default=4)
    future_sync_minute = _int_env("FUTURE_SYNC_MINUTE", default=30)
    daily_refresh_hour = _int_env("DAILY_REFRESH_HOUR", default=5)
    daily_refresh_minute = _int_env("DAILY_REFRESH_MINUTE", default=0)
    daily_refresh_days_ahead = _int_env("DAILY_REFRESH_DAYS_AHEAD", default=7)
    live_sync_interval_seconds = _int_env("LIVE_SYNC_INTERVAL_SECONDS", default=90)
    live_cache_ttl_seconds = _int_env("LIVE_CACHE_TTL_SECONDS", default=20)
    api_sports_daily_limit = _int_env("API_SPORTS_DAILY_LIMIT", default=7500)
    data_quality_interval_minutes = _int_env("DATA_QUALITY_INTERVAL_MINUTES", default=60)
    prediction_snapshot_interval_minutes = _int_env("PREDICTION_SNAPSHOT_INTERVAL_MINUTES", default=30)
    official_capture_interval_minutes = _int_env("OFFICIAL_CAPTURE_INTERVAL_MINUTES", default=5)
    official_capture_minutes_before_kickoff = _int_env(
        "OFFICIAL_CAPTURE_MINUTES_BEFORE_KICKOFF", default=60
    )
    closing_odds_capture_interval_minutes = _int_env("CLOSING_ODDS_CAPTURE_INTERVAL_MINUTES", default=5)
    scorer_predictions_interval_minutes = _int_env("SCORER_PREDICTIONS_INTERVAL_MINUTES", default=10)
    scorer_training_hour = _int_env("SCORER_TRAINING_HOUR", default=4)
    scorer_training_minute = _int_env("SCORER_TRAINING_MINUTE", default=30)
    player_cards_predictions_interval_minutes = _int_env("PLAYER_CARDS_PREDICTIONS_INTERVAL_MINUTES", default=10)
    player_cards_training_hour = _int_env("PLAYER_CARDS_TRAINING_HOUR", default=4)
    player_cards_training_minute = _int_env("PLAYER_CARDS_TRAINING_MINUTE", default=45)
    team_rating_refresh_interval_minutes = _int_env("TEAM_RATING_REFRESH_INTERVAL_MINUTES", default=60)
    model_consensus_refresh_interval_minutes = _int_env("MODEL_CONSENSUS_REFRESH_INTERVAL_MINUTES", default=60)
    fotmob_lineup_hour = _int_env("FOTMOB_LINEUP_HOUR", default=6)
    fotmob_lineup_minute = _int_env("FOTMOB_LINEUP_MINUTE", default=30)
    fotmob_horizon_hours = _int_env("FOTMOB_HORIZON_HOURS", default=96)
    fotmob_max_requests_per_run = _int_env("FOTMOB_MAX_REQUESTS_PER_RUN", default=120)
    fotmob_refresh_hours = _int_env("FOTMOB_REFRESH_HOURS", default=20)
    sportapi7_probe_hour = _int_env("SPORTAPI7_PROBE_HOUR", default=7)
    sportapi7_probe_minute = _int_env("SPORTAPI7_PROBE_MINUTE", default=15)
    sportapi7_probe_max_requests = _int_env("SPORTAPI7_PROBE_MAX_REQUESTS", default=25)
    sportapi7_lineup_interval_minutes = _int_env("SPORTAPI7_LINEUP_INTERVAL_MINUTES", default=240)
    sportapi7_horizon_hours = _int_env("SPORTAPI7_HORIZON_HOURS", default=36)
    sportapi7_max_requests_per_run = _int_env("SPORTAPI7_MAX_REQUESTS_PER_RUN", default=80)
    sportapi7_refresh_hours = _int_env("SPORTAPI7_REFRESH_HOURS", default=6)
    database_url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL).strip()
    database_schema = os.environ.get("DATABASE_SCHEMA", DEFAULT_DATABASE_SCHEMA).strip() or DEFAULT_DATABASE_SCHEMA

    return AppConfig(
        leagues=leagues,
        seasons=seasons,
        data_sync_interval_minutes=data_sync_interval_minutes,
        settlement_interval_minutes=settlement_interval_minutes,
        future_sync_hour=future_sync_hour,
        future_sync_minute=future_sync_minute,
        daily_refresh_hour=daily_refresh_hour,
        daily_refresh_minute=daily_refresh_minute,
        daily_refresh_days_ahead=daily_refresh_days_ahead,
        training_hour=training_hour,
        training_minute=training_minute,
        live_sync_interval_seconds=live_sync_interval_seconds,
        live_cache_ttl_seconds=live_cache_ttl_seconds,
        api_sports_daily_limit=api_sports_daily_limit,
        database_url=database_url,
        database_schema=database_schema,
        data_quality_interval_minutes=data_quality_interval_minutes,
        prediction_snapshot_interval_minutes=prediction_snapshot_interval_minutes,
        official_capture_interval_minutes=official_capture_interval_minutes,
        official_capture_minutes_before_kickoff=official_capture_minutes_before_kickoff,
        closing_odds_capture_interval_minutes=closing_odds_capture_interval_minutes,
        team_rating_refresh_interval_minutes=team_rating_refresh_interval_minutes,
        scorer_predictions_interval_minutes=scorer_predictions_interval_minutes,
        scorer_training_hour=scorer_training_hour,
        scorer_training_minute=scorer_training_minute,
        player_cards_predictions_interval_minutes=player_cards_predictions_interval_minutes,
        player_cards_training_hour=player_cards_training_hour,
        player_cards_training_minute=player_cards_training_minute,
        model_consensus_refresh_interval_minutes=model_consensus_refresh_interval_minutes,
        fotmob_lineup_hour=fotmob_lineup_hour,
        fotmob_lineup_minute=fotmob_lineup_minute,
        fotmob_horizon_hours=fotmob_horizon_hours,
        fotmob_max_requests_per_run=fotmob_max_requests_per_run,
        fotmob_refresh_hours=fotmob_refresh_hours,
        sportapi7_probe_hour=sportapi7_probe_hour,
        sportapi7_probe_minute=sportapi7_probe_minute,
        sportapi7_probe_max_requests=sportapi7_probe_max_requests,
        sportapi7_lineup_interval_minutes=sportapi7_lineup_interval_minutes,
        sportapi7_horizon_hours=sportapi7_horizon_hours,
        sportapi7_max_requests_per_run=sportapi7_max_requests_per_run,
        sportapi7_refresh_hours=sportapi7_refresh_hours,
    )

