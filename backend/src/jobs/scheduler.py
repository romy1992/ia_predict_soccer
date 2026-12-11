from __future__ import annotations

import functools
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import selectinload

from src.data.live.live_sync_job import run_manual_live_sync
from src.data.quality_report_service import DataQualityService
from src.jobs.job_history import JobHistory
from src.jobs.job_lock import LOCK_IMPORT_MATCH, job_lock
from src.jobs.job_settings import (
    JOB_DEFINITIONS,
    QUOTA_SENSITIVE_JOB_IDS,
    is_job_enabled,
    resolve_job_schedule,
    sync_job_settings_with_quota,
)
from src.ml.datasets.point_in_time_builder import FINAL_STATUSES
from src.ml.ensemble.model_consensus import build_model_consensus_for_fixture
from src.ml.experts.team_strength.team_strength_expert import TeamStrengthExpert
from src.ml.serving.prediction_snapshot_service import PredictionSnapshotService
from src.oracle.betslip.betslip_service import BetslipService
from src.oracle.betslip.official_betslip_service import OfficialBetslipService
from src.oracle.betslip.proposal_snapshot_service import BetslipProposalSnapshotService
from src.oracle.ledger.ledger_service import PredictionLedgerService
from src.oracle.ledger.official_capture_service import OfficialPredictionCaptureService
from src.repository.base.repository_db import SessionLocal
from src.repository.model_consensus_snapshot_repository import ModelConsensusSnapshotRepository
from src.repository.team_rating_repository import TeamRatingRepository
from src.service_ia.config.app_config import AppConfig, load_app_config
from src.service_ia.model.match import Match, Statistics
from src.service_ia.pre_processing.download_match_service import (
    calculate_mean,
    download_import_matches,
    provider_import_status,
)
from src.service_ia.pre_processing.settlement_service import SettlementService
from src.service_ia.training.model_registry import ModelRegistry

logging.basicConfig(level=logging.INFO)
from src.log_noise import quiet_noisy_logs  # noqa: E402

# Righe ripetitive (DEBUG di botocore, avvisi di scikit-learn) oltre il limite di Railway di 500 righe/s.
quiet_noisy_logs()


def _today_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _esito_job_saltato(history: JobHistory, job_id: str, start: float, nome_lock: str = LOCK_IMPORT_MATCH) -> dict:
    """Chiude nello storico un job che NON e' partito perche' un altro
    processo stava gia' facendo lo stesso lavoro (vedi `src/jobs/job_lock.py`).

    Viene registrato come `success` e non come `failed`: non e' andato storto
    niente, semplicemente non c'era nulla da fare. Marcarlo `failed`
    sporcherebbe lo storico di errori finti e - peggio - `_is_job_due` legge
    proprio da qui per decidere quando rieseguire, quindi un finto fallimento
    resterebbe indistinguibile da un problema vero. Il flag `skipped_locked`
    nel summary lascia comunque la traccia esplicita del motivo."""
    summary = {
        "skipped_locked": True,
        "motivo": (
            "Un altro processo (container api/scheduler) stava gia' eseguendo un import "
            "sulle stesse tabelle: esecuzione saltata per non duplicare chiamate API-Sports "
            "e scritture a DB."
        ),
        "duration_seconds": time.perf_counter() - start,
    }
    history.mark_success(job_id=job_id, summary=summary)
    logging.warning("Job %s saltato: lock '%s' già preso.", job_id, nome_lock)
    return {"job_id": job_id, **summary}


def run_manual_import(
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    fixture_date: Optional[str] = None,
    statuses: Optional[str] = None,
    days_ahead: Optional[int] = None,
    is_next: bool = False,
    job_id: Optional[str] = None,
    job_type: str = "import",
) -> dict:
    cfg = load_app_config()
    seasons = seasons or cfg.seasons
    leagues = leagues or cfg.leagues
    history = JobHistory()
    params = {
        "seasons": seasons,
        "leagues": leagues,
        "from_date": from_date,
        "to_date": to_date,
        "fixture_date": fixture_date,
        "statuses": statuses,
        "days_ahead": days_ahead,
        "is_next": is_next,
    }
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(job_type=job_type, status="running", params=params, started_at=JobHistory._now_iso())
        job_id = started["job_id"]

    start = time.perf_counter()
    with job_lock(LOCK_IMPORT_MATCH, obbligatorio=False) as lock_preso:
        if not lock_preso:
            return _esito_job_saltato(history=history, job_id=job_id, start=start)
        try:
            report = download_import_matches(
                seasons=seasons,
                leagues=leagues,
                is_next=is_next,
                from_date=from_date,
                to_date=to_date,
                fixture_date=fixture_date,
                statuses=statuses,
                days_ahead=days_ahead,
            )
            for season in seasons:
                calculate_mean(with_season=season)
            summary = {
                "report": report,
                "duration_seconds": time.perf_counter() - start,
            }
            history.mark_success(job_id=job_id, summary=summary)
            report["job_id"] = job_id
            return report
        except Exception as exc:
            history.mark_failed(
                job_id=job_id,
                error={
                    "message": str(exc),
                    "duration_seconds": time.perf_counter() - start,
                    "params": params,
                },
            )
            raise


def run_manual_retrain(
    markets: Optional[list[str]] = None,
    seasons: Optional[list[int]] = None,
    selection_method: str = "kbest",
    job_id: Optional[str] = None,
) -> dict:
    """«Retrain modelli ML»: stesse ricette, stagioni e controllo di promozione degli addestramenti in locale
    (`production_recipes.retrain_markets`). Le stagioni NON sono quelle della sincronizzazione (`APP_SEASONS`,
    di solito solo la stagione in corso): di default dal 2019 alla stagione in corso (`TRAINING_SEASONS`).
    Senza `markets` riaddestra tutti i mercati con un modello in produzione; ogni candidato va in produzione
    da solo SOLO se supera il controllo. `selection_method` resta per compatibilita' (le ricette sono fisse)."""
    from src.service_ia.training.production_recipes import (
        default_training_seasons,
        retrain_markets,
    )

    seasons = sorted(seasons or default_training_seasons())
    history = JobHistory()
    params = {
        "markets": markets,
        "seasons": seasons,
        "selection_method": selection_method,
        "promotion": "automatica con controllo",
    }
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(job_type="retrain", status="running", params=params, started_at=JobHistory._now_iso())
        job_id = started["job_id"]

    def _progress(pct: int, phase: str) -> None:
        try:
            history.set_progress(job_id, pct, phase)
        except Exception:
            pass

    start = time.perf_counter()
    try:
        outcome = retrain_markets(markets=markets, seasons=seasons, promote=True, job_id=job_id, progress=_progress)
        results = outcome["results"]
        summary = {
            "markets": markets,
            "seasons": seasons,
            "results": results,
            "skipped": outcome["skipped"],
            "promoted": [r["market"] for r in results if r.get("promoted")],
            "not_promoted": [r["market"] for r in results if not r.get("promoted")],
            "duration_seconds": time.perf_counter() - start,
        }
        try:
            from src.service_ia.training.model_integrity import verify_production_models

            # Prova che ogni modello in produzione e' sul bucket, identico a quello addestrato e caricabile.
            summary["bucket_check"] = verify_production_models(markets=[r["market"] for r in results])
        except Exception as exc:
            logging.exception("Verifica dei modelli sul bucket non eseguita")
            summary["bucket_check"] = {"ok": False, "error": str(exc)}
        try:
            from src.service_ia.training.training_history import sync_training_history

            summary["training_history"] = sync_training_history()
        except Exception as exc:
            logging.exception("Storico addestramenti non aggiornato")
            summary["training_history"] = {"error": str(exc)}
        history.mark_success(job_id=job_id, summary=summary)
        _log_production_report("fine retrain modelli ML")
        return {"job_id": job_id, **summary}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={
                "message": str(exc),
                "duration_seconds": time.perf_counter() - start,
                "params": params,
            },
        )
        raise


def run_daily_pipeline() -> None:
    """DEPRECATO (OPS-01): incatenava update+settlement+retrain in un unico
    job, causando un retrain automatico ad OGNI ciclo di import - esattamente
    l'anti-pattern che OPS-01 rimuove dallo scheduler (vedi `build_scheduler`).
    Non piu' registrata come job; lasciata SOLO per compatibilita' di eventuali
    chiamate manuali/script esterni gia' esistenti (mai una funzione rimossa
    silenziosamente se ancora invocabile)."""
    logging.warning(
        "run_daily_pipeline e' deprecata (OPS-01): usa i job separati "
        "(data_sync_today/data_settlement/data_future_sync/ml_training) "
        "registrati da build_scheduler()."
    )
    run_manual_today_update()
    run_manual_settlement()
    run_manual_retrain()


def run_manual_today_update(
    target_date: Optional[str] = None,
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    job_id: Optional[str] = None,
) -> dict:
    """Sincronizza fixture odierne (NS/live/final) con persistenza idempotente."""
    date_value = target_date or _today_iso()
    return run_manual_import(
        seasons=seasons,
        leagues=leagues,
        fixture_date=date_value,
        statuses="NS-1H-HT-2H-FT-AET-PEN-ABD",
        is_next=False,
        job_id=job_id,
        job_type="today_update",
    )


def run_manual_future_sync(
    days_ahead: int = 7,
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    job_id: Optional[str] = None,
) -> dict:
    """Importa fixture future in una finestra configurabile, mantenendo solo status NS."""
    if days_ahead < 1:
        raise ValueError("days_ahead deve essere >= 1")

    from_day = datetime.now(timezone.utc).date().isoformat()
    to_day = (datetime.now(timezone.utc).date() + timedelta(days=days_ahead)).isoformat()
    return run_manual_import(
        seasons=seasons,
        leagues=leagues,
        from_date=from_day,
        to_date=to_day,
        statuses="NS",
        days_ahead=days_ahead,
        is_next=True,
        job_id=job_id,
        job_type="future_sync",
    )


def _soft_phase(name: str, func, errors: dict) -> dict:
    """Fase "previsioni" di Aggiorna tutto: un errore qui NON annulla i dati gia' aggiornati, finisce
    in `errors` (e quindi nell'avviso finale) invece di far fallire l'intero lancio."""
    try:
        return func()
    except Exception as exc:  # noqa: BLE001 - isolato apposta, vedi docstring
        logging.exception("Aggiorna tutto: fase '%s' fallita", name)
        errors[name] = str(exc)
        return {"error": str(exc)}


def run_daily_refresh(
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    days_ahead: int = 7,
    job_id: Optional[str] = None,
) -> dict:
    """Azione combinata per il bottone "Aggiorna tutto" del Data Center:

    1) importa i risultati (con statistiche+quote) delle partite giocate
       IERI per TUTTI i campionati censiti (`cfg.leagues` se non filtrati
       esplicitamente da `leagues`);
    2) sincronizza il calendario delle partite PROSSIME in una finestra di
       `days_ahead` giorni (default 7), che si arricchira' via via di quote
       man mano che le partite si avvicinano (le quote dell'API sports
       durano solo una settimana - vedi `download_match_service.py`);
    3) riconcilia il settlement (ledger + schedine ufficiali + schedine
       simulate, `run_manual_settlement` - 2026-10-06, richiesto
       esplicitamente dall'operatore): PRIMA di questa fase il bottone
       importava i risultati ma non li riconciliava mai, lasciando le
       schedine simulate bloccate su "Sim. In corso" finche' qualcuno non
       lanciava il settlement a parte. Finestra di default (nessuna data
       esplicita, vedi `SettlementService.run_settlement`): oggi-3 giorni ->
       oggi - se questo bottone viene premuto con una cadenza regolare (anche
       non quotidiana ma entro 3 giorni), nessuna partita conclusa resta mai
       fuori dalla finestra.

    4) aggiorna rating squadre e Model Consensus (`run_team_rating_refresh`,
       `run_model_consensus_refresh`: scheda di analisi della partita);
    5) ricalcola le predizioni salvate di tutti i mercati
       (`run_prediction_snapshot_refresh`: riusa le righe gia' calcolate se
       quote/statistiche e modello non sono cambiati) e cattura le PLAY
       ufficiali (`run_official_prediction_capture`);
    6) formazioni probabili SportAPI7 (`run_sportapi7_predicted_lineups`),
       poi formazioni ufficiali e predizioni dei marcatori
       (`run_scorer_predictions`) e dei gialli (`run_player_cards_predictions`).
    Dal 2026-12-10 il tasto "Aggiorna tutto" dell'app (SportIAppero) aggiorna cosi' TUTTO quello che l'app
    mostra, anche con i job automatici spenti. Le fasi 4-6 sono "morbide": se falliscono i dati importati
    restano e l'errore finisce nell'avviso finale (`prediction_errors`). Ogni fase scrive anche la propria
    riga nello storico (stesso job_type del job singolo), quindi nelle Impostazioni si vede partire e
    avanzare anche il job annidato.

    Le tre sotto-fasi restano loggate anche singolarmente in
    `best_models/jobs_history.jsonl` (job_type `daily_refresh_played` /
    `future_sync` / `settlement`, chiamando le funzioni manuali gia'
    esistenti) cosi' da non perdere granularita' di debug in caso di
    fallimento parziale, oltre alla riga "ombrello" `daily_refresh` con il
    riepilogo di tutte e tre.
    """
    cfg = load_app_config()
    seasons = seasons or cfg.seasons
    leagues = leagues or cfg.leagues
    if days_ahead < 1:
        raise ValueError("days_ahead deve essere >= 1")

    history = JobHistory()
    yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    params = {
        "seasons": seasons,
        "leagues": leagues,
        "days_ahead": days_ahead,
        "played_date": yesterday,
    }
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(job_type="daily_refresh", status="running", params=params, started_at=JobHistory._now_iso())
        job_id = started["job_id"]

    start = time.perf_counter()
    # Il lock e' preso anche QUI, oltre che dentro le due sotto-fasi (che
    # passano entrambe da `run_manual_import`): `job_lock` e' rientrante
    # nello stesso thread, quindi le sotto-fasi lo ri-acquisiscono senza
    # bloccarsi, ma nessun altro processo puo' piu' infilarsi NEL MEZZO tra
    # la fase "ieri" e la fase "prossimi giorni" - che e' esattamente la
    # finestra in cui il 2026-09-15 due giri si sono sovrapposti.
    with job_lock(LOCK_IMPORT_MATCH, obbligatorio=False) as lock_preso:
        if not lock_preso:
            return _esito_job_saltato(history=history, job_id=job_id, start=start)
        try:
            history.set_progress(job_id, 5, "Importo i risultati di ieri")
            played_report = run_manual_import(
                seasons=seasons,
                leagues=leagues,
                fixture_date=yesterday,
                statuses="FT-AET-PEN-ABD",
                is_next=False,
                job_type="daily_refresh_played",
            )
            history.set_progress(job_id, 30, "Sincronizzo le prossime partite")
            upcoming_report = run_manual_future_sync(
                days_ahead=days_ahead,
                seasons=seasons,
                leagues=leagues,
            )
            history.set_progress(job_id, 50, "Riconcilio le schedine")
            settlement_report = run_manual_settlement(
                seasons=seasons,
                leagues=leagues,
            )
            prediction_errors: dict = {}
            history.set_progress(job_id, 58, "Aggiorno i rating delle squadre")
            ratings_report = _soft_phase("team_ratings", run_team_rating_refresh, prediction_errors)
            history.set_progress(job_id, 64, "Aggiorno il Model Consensus")
            consensus_report = _soft_phase("model_consensus", run_model_consensus_refresh, prediction_errors)
            history.set_progress(job_id, 70, "Aggiorno le predizioni salvate")
            predictions_report = _soft_phase("predictions", run_prediction_snapshot_refresh, prediction_errors)
            history.set_progress(job_id, 78, "Catturo le PLAY ufficiali")
            official_report = _soft_phase("official_plays", run_official_prediction_capture, prediction_errors)
            history.set_progress(job_id, 84, "Aggiorno le formazioni probabili (SportAPI7)")
            lineups_report = _soft_phase("predicted_lineups", run_sportapi7_predicted_lineups, prediction_errors)
            history.set_progress(job_id, 90, "Aggiorno formazioni e marcatori")
            scorers_report = _soft_phase("scorers", run_scorer_predictions, prediction_errors)
            history.set_progress(job_id, 95, "Aggiorno i cartellini dei giocatori")
            cards_report = _soft_phase("player_cards", run_player_cards_predictions, prediction_errors)
            summary = {
                "progress_pct": 100,
                "phase": "Completato"
                if not prediction_errors
                else "Completato con avvisi: " + ", ".join(sorted(prediction_errors)),
                "played_date": yesterday,
                "played_matches": played_report,
                "upcoming_matches": upcoming_report,
                "settlement": settlement_report,
                "team_ratings": ratings_report,
                "model_consensus": consensus_report,
                "predictions": predictions_report,
                "official_plays": official_report,
                "predicted_lineups": lineups_report,
                "scorers": scorers_report,
                "player_cards": cards_report,
                "prediction_errors": prediction_errors,
                "duration_seconds": time.perf_counter() - start,
            }
            history.mark_success(job_id=job_id, summary=summary)
            return {"job_id": job_id, **summary}
        except Exception as exc:
            history.mark_failed(
                job_id=job_id,
                error={
                    "message": str(exc),
                    "duration_seconds": time.perf_counter() - start,
                    "params": params,
                },
            )
            raise


def run_manual_settlement(
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    job_id: Optional[str] = None,
) -> dict:
    """Riconcilia partite finali e marca completezza dati per settlement prediction."""
    history = JobHistory()
    params = {
        "from_date": from_date,
        "to_date": to_date,
        "seasons": seasons,
        "leagues": leagues,
    }
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(job_type="settlement", status="running", params=params, started_at=JobHistory._now_iso())
        job_id = started["job_id"]

    start = time.perf_counter()
    service = SettlementService()

    # `run_settlement` inizia richiamando `download_import_matches` (vedi
    # `SettlementService.import_runner`), quindi scrive sulle stesse tabelle
    # degli altri import e va sotto lo stesso lock.
    with job_lock(LOCK_IMPORT_MATCH, obbligatorio=False) as lock_preso:
        if not lock_preso:
            return _esito_job_saltato(history=history, job_id=job_id, start=start)
        try:
            report = service.run_settlement(
                from_date=from_date,
                to_date=to_date,
                seasons=seasons,
                leagues=leagues,
            )
            data_phase_duration = time.perf_counter() - start
            ledger_start = time.perf_counter()
            ledger_report = PredictionLedgerService().settle_pending()
            ledger_duration = time.perf_counter() - ledger_start
            betslip_start = time.perf_counter()
            betslip_report = OfficialBetslipService().settle_pending()
            betslip_duration = time.perf_counter() - betslip_start
            shadow_start = time.perf_counter()
            shadow_report = BetslipProposalSnapshotService().settle_pending()
            shadow_duration = time.perf_counter() - shadow_start
            report["matches_updated"] = report.get("updated", 0)
            report["matches_complete"] = report.get("complete", 0)
            report["matches_incomplete"] = report.get("incomplete", 0)
            report.update(ledger_report)
            report.update(betslip_report)
            report["shadow_betslips"] = shadow_report
            report["phase_durations"] = {
                "match_settlement_seconds": data_phase_duration,
                "ledger_settlement_seconds": ledger_duration,
                "betslip_settlement_seconds": betslip_duration,
                "shadow_betslip_settlement_seconds": shadow_duration,
            }
            report["duration_seconds"] = time.perf_counter() - start
            history.mark_success(job_id=job_id, summary=report)
            report["job_id"] = job_id
            return report
        except Exception as exc:
            history.mark_failed(
                job_id=job_id,
                error={
                    "message": str(exc),
                    "duration_seconds": time.perf_counter() - start,
                    "params": params,
                },
            )
            raise


# Stati con cui si importa UNA partita: qualunque, anche non ancora iniziata o in corso.
_SINGLE_FIXTURE_STATUSES = "TBD-NS-1H-HT-2H-ET-BT-P-SUSP-INT-LIVE-FT-AET-PEN-PST-CANC-ABD-AWD-WO"

def run_single_fixture_refresh(fixture_id: int) -> dict:
    """Aggiornamento PUNTUALE di una partita (bottone sulla card, super admin):

    1) riscarica dal provider risultato, statistiche, quote ed eventi di QUESTA fixture
       (una sola chiamata di elenco per lega/data, poi solo le chiamate di questa partita);
    2) riconcilia il settlement di ledger e schedine (solo database locale, nessuna chiamata);
    3) ricalcola la predizione di TUTTI i mercati della partita (`recompute_predictions`, riga nuova);
    4) aggiorna formazioni, marcatori e cartellini giocatori: fasi "morbide" che lavorano sull'insieme delle
       partite imminenti (non solo questa), idempotenti.
    Le fasi 2-4 sono morbide: se falliscono, i dati importati restano e l'errore e' nel report.
    Ritorna `{"found": False}` se la partita non e' nel database locale.

    Non passa da `_run_if_due`: l'auto-pausa per quota non lo disattiva (e' un'azione esplicita). A quota
    esaurita o provider non raggiungibile l'import non solleva: il report lo dichiara con `provider_status`
    (`ok` / `quota_exhausted` / `unavailable`) e con `errors["import"]`, campi aggiuntivi; le fasi locali
    (settlement, predizioni) girano comunque sui dati gia' a DB."""
    from src.api.dashboard_service import DashboardService
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.model.match import Match

    with SessionLocal() as session:
        row = session.query(Match).filter(Match.id_fixture == int(fixture_id)).first()
        if row is None:
            return {"found": False, "fixture_id": int(fixture_id)}
        league, season, date_raw = row.current_league, row.season, row.date_match
    try:
        day = datetime.fromisoformat(str(date_raw).replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        day = str(date_raw)[:10]

    history = JobHistory()
    params = {"fixture_id": int(fixture_id), "league": league, "season": season, "date": day}
    started = history.create_job(
        job_type="single_fixture_refresh", status="running", params=params, started_at=JobHistory._now_iso()
    )
    job_id = started["job_id"]
    start = time.perf_counter()
    with job_lock(LOCK_IMPORT_MATCH, obbligatorio=False) as lock_preso:
        if not lock_preso:
            return {**_esito_job_saltato(history=history, job_id=job_id, start=start), "found": True,
                    "fixture_id": int(fixture_id), "skipped_busy": True}
        try:
            errors: dict = {}
            import_report = download_import_matches(
                seasons=[season],
                leagues=[league],
                fixture_date=day,
                statuses=_SINGLE_FIXTURE_STATUSES,
                only_fixture_ids=[int(fixture_id)],
            )
            provider_status, provider_message = provider_import_status(import_report)
            if provider_message:
                errors["import"] = provider_message
            settlement: dict = {}

            def _settle() -> dict:
                out: dict = {}
                out.update(PredictionLedgerService().settle_pending())
                out.update(OfficialBetslipService().settle_pending())
                out["shadow_betslips"] = BetslipProposalSnapshotService().settle_pending()
                return out

            settlement = _soft_phase("settlement", _settle, errors)
            predictions = _soft_phase(
                "predictions", lambda: DashboardService().recompute_predictions(fixture_id=int(fixture_id)), errors
            )
            scorers = _soft_phase("scorers", run_scorer_predictions, errors)
            cards = _soft_phase("player_cards", run_player_cards_predictions, errors)
            summary = {
                "fixture_id": int(fixture_id),
                "import": import_report,
                "provider_status": provider_status,
                "settlement": settlement,
                "predictions": predictions,
                "scorers": scorers,
                "player_cards": cards,
                "errors": errors,
                "duration_seconds": time.perf_counter() - start,
            }
            history.mark_success(job_id=job_id, summary=summary)
            return {"found": True, "job_id": job_id, **summary}
        except Exception as exc:
            history.mark_failed(
                job_id=job_id,
                error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
            )
            raise


def run_official_prediction_capture(job_id: Optional[str] = None) -> dict:
    """Cattura deterministica delle PLAY ufficiali, indipendente dal frontend."""
    cfg = load_app_config()
    history = JobHistory()
    params = {"cutoff_minutes": cfg.official_capture_minutes_before_kickoff}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="official_prediction_capture",
            status="running",
            params=params,
            started_at=JobHistory._now_iso(),
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        report = OfficialPredictionCaptureService().capture(
            cutoff_minutes=cfg.official_capture_minutes_before_kickoff
        )
        report.update(OfficialBetslipService().capture_from_official_ledger())
        report["duration_seconds"] = time.perf_counter() - start
        history.mark_success(job_id=job_id, summary=report)
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_closing_odds_capture(job_id: Optional[str] = None) -> dict:
    """Quote di chiusura per le partite con giocate ufficiali (vedi
    `ClosingOddsCaptureService`): al massimo 2 chiamate API-Sports per
    partita. NON prende il lock degli import (`LOCK_IMPORT_MATCH`): con
    `data_sync_today` ogni 30 minuti salterebbe proprio i giri vicini al
    kickoff; le scritture sono un upsert idempotente. Gli errori del
    provider sono contati nel report, non sollevati."""
    from src.oracle.ledger.closing_odds_capture_service import (
        HORIZON_MINUTES,
        WINDOWS_MINUTES_BEFORE_KICKOFF,
        ClosingOddsCaptureService,
    )

    history = JobHistory()
    params = {"horizon_minutes": HORIZON_MINUTES, "windows_minutes_before_kickoff": WINDOWS_MINUTES_BEFORE_KICKOFF}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="closing_odds_capture", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        report = ClosingOddsCaptureService().capture()
        report["duration_seconds"] = time.perf_counter() - start
        history.mark_success(job_id=job_id, summary=report)
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_scorer_predictions(job_id: Optional[str] = None) -> dict:
    """Formazioni ufficiali in arrivo + predizioni marcatori (vedi `service_ia/scorer/prediction_service`)."""
    from src.repository.base.repository_db import SessionLocal
    from src.repository.player_data_repository import PlayerDataRepository
    from src.service_ia.scorer import model_store, prediction_service
    from src.service_ia.utility.request_api import get_api_sports_provider

    history = JobHistory()
    params: dict = {}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="scorer_predictions", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        with SessionLocal() as session:
            now = datetime.now(timezone.utc)
            upcoming = prediction_service.upcoming_matches(
                session, prediction_service.SCORER_LEAGUES, now, prediction_service.PREDICT_HORIZON_HOURS
            )
            if not upcoming:
                report = {"fixtures": 0, "predicted": 0, "note": "nessuna partita in arrivo"}
            else:
                report = prediction_service.fetch_official_lineups(
                    session, get_api_sports_provider(), PlayerDataRepository(), now=now
                )
                bundle = model_store.load_production_bundle()
                if bundle is None:
                    report["note"] = "nessun modello production: addestra e promuovi 'player_anytime_goalscorer'"
                    report["predicted"] = 0
                else:
                    report.update(prediction_service.predict_upcoming(session, bundle, now=now))
            report.update(prediction_service.settle_predictions(session))
        report["duration_seconds"] = time.perf_counter() - start
        history.mark_success(job_id=job_id, summary=report)
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def _train_player_model(model_store, dataset, job_id: str | None) -> tuple[dict, dict, dict]:
    """Marcatori / cartellini giocatori: addestra registrando i dati usati (righe per stagione, date,
    campionati, ricetta), promuove solo coi controlli del modello, poi verifica il file in produzione sul
    bucket e aggiorna lo storico addestramenti. Le due verifiche non fanno mai fallire il job."""
    from src.service_ia.training import training_context

    recipe = {
        "addestratore": f"{model_store.__name__}.train_candidate",
        "famiglie": list(model_store.FAMILIES),
        "holdout": model_store.HOLDOUT_FRACTION,
        "promozione": "auto_promote: sotto la media storica (totale, gruppi, ruoli) + ECE + policy standard",
    }
    with training_context.training_run(recipe=recipe, job_id=job_id):
        training_context.record_frame(dataset)
        run = model_store.train_candidate(dataset)
    promotion = model_store.auto_promote(run)
    checks: dict = {}
    try:
        from src.service_ia.training.model_integrity import verify_production_models

        checks["bucket_check"] = verify_production_models(registry=model_store.registry(), markets=[model_store.MARKET])
    except Exception as exc:
        logging.exception("Verifica del modello sul bucket non eseguita")
        checks["bucket_check"] = {"ok": False, "error": str(exc)}
    try:
        from src.service_ia.training.training_history import sync_training_history

        checks["training_history"] = sync_training_history()
    except Exception as exc:
        logging.exception("Storico addestramenti non aggiornato")
        checks["training_history"] = {"error": str(exc)}
    return run, promotion, checks


def _log_production_report(where: str) -> None:
    """Rapporto dei modelli in produzione nei log (confronto con il modello sostituito). Mai solleva."""
    try:
        from src.service_ia.training.production_report import log_production_report

        log_production_report(where)
    except Exception:
        logging.exception("Rapporto modelli in produzione non scritto")


def run_scorer_training(job_id: Optional[str] = None) -> dict:
    """Addestra le famiglie di modelli marcatori, tiene la migliore sull'holdout temporale, la registra come
    CANDIDATE e la promuove a production solo se supera controlli propri + policy standard."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.scorer import model_store, prediction_service

    history = JobHistory()
    params: dict = {"market": model_store.MARKET}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="scorer_training", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        with SessionLocal() as session:
            dataset = prediction_service.dataset_for_training(session)
        run, promotion, checks = _train_player_model(model_store, dataset, job_id)
        metrics = run.get("metrics") or {}
        report = {
            "run_id": run["run_id"], "family": metrics.get("best_family"), "rows": len(dataset),
            "promoted": promotion["promoted"], "not_promoted_reasons": promotion["reasons"],
            "log_loss": metrics.get("log_loss"), "baseline_log_loss": metrics.get("baseline_log_loss"),
            "brier": metrics.get("brier"), "ece": metrics.get("ece"), "auc": metrics.get("auc"),
            **checks,
            "duration_seconds": time.perf_counter() - start,
        }
        history.mark_success(job_id=job_id, summary=report)
        _log_production_report(f"fine {params['market']}")
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_player_cards_predictions(job_id: Optional[str] = None) -> dict:
    """Formazioni ufficiali in arrivo + probabilita' di ammonizione dei titolari (vedi
    `service_ia/player_cards/prediction_service`). Le formazioni gia' scaricate dal job marcatori non si
    riscaricano (idempotente)."""
    from src.repository.base.repository_db import SessionLocal
    from src.repository.player_data_repository import PlayerDataRepository
    from src.service_ia.player_cards import model_store, prediction_service
    from src.service_ia.utility.request_api import get_api_sports_provider

    history = JobHistory()
    params: dict = {}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="player_cards_predictions", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        with SessionLocal() as session:
            now = datetime.now(timezone.utc)
            upcoming = prediction_service.upcoming_matches(
                session, prediction_service.SCORER_LEAGUES, now, prediction_service.PREDICT_HORIZON_HOURS
            )
            if not upcoming:
                report = {"fixtures": 0, "predicted": 0, "note": "nessuna partita in arrivo"}
            else:
                report = prediction_service.fetch_official_lineups(
                    session, get_api_sports_provider(), PlayerDataRepository(), now=now
                )
                bundle = model_store.load_production_bundle()
                if bundle is None:
                    report["note"] = "nessun modello production: addestra e promuovi 'player_yellow_card'"
                    report["predicted"] = 0
                else:
                    report.update(prediction_service.predict_upcoming(session, bundle, now=now))
            report.update(prediction_service.settle_predictions(session))
        report["duration_seconds"] = time.perf_counter() - start
        history.mark_success(job_id=job_id, summary=report)
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_player_cards_training(job_id: Optional[str] = None) -> dict:
    """Addestra le famiglie di modelli gialli, tiene la migliore sull'holdout temporale (solo titolari), la
    registra come CANDIDATE e la promuove a production solo se supera controlli propri + policy standard."""
    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.player_cards import model_store, prediction_service

    history = JobHistory()
    params: dict = {"market": model_store.MARKET}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="player_cards_training", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    try:
        with SessionLocal() as session:
            dataset = prediction_service.dataset_for_training(session)
        run, promotion, checks = _train_player_model(model_store, dataset, job_id)
        metrics = run.get("metrics") or {}
        report = {
            "run_id": run["run_id"], "family": metrics.get("best_family"), "rows": len(dataset),
            "promoted": promotion["promoted"], "not_promoted_reasons": promotion["reasons"],
            "log_loss": metrics.get("log_loss"), "baseline_log_loss": metrics.get("baseline_log_loss"),
            "brier": metrics.get("brier"), "ece": metrics.get("ece"), "auc": metrics.get("auc"),
            **checks,
            "duration_seconds": time.perf_counter() - start,
        }
        history.mark_success(job_id=job_id, summary=report)
        _log_production_report(f"fine {params['market']}")
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_sportapi7_predicted_lineups(job_id: Optional[str] = None) -> dict:
    """Formazioni probabili SportAPI7. Non tocca i pesi del modello. Rapporto anche nei log (Railway)."""
    import json

    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.sportapi7 import quota_state
    from src.service_ia.sportapi7.client import SportApi7Client
    from src.service_ia.sportapi7.match_stats import sync_match_stats
    from src.service_ia.sportapi7.sync import sync_predicted_lineups

    history = JobHistory()
    cfg = load_app_config()
    params = {
        "horizon_hours": cfg.sportapi7_horizon_hours,
        "max_requests": cfg.sportapi7_max_requests_per_run,
        "refresh_hours": cfg.sportapi7_refresh_hours,
    }
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="sportapi7_predicted_lineups", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]
    start = time.perf_counter()
    # La chiave e' condivisa con un altro progetto: i client si fermano alla sua riserva mensile.
    reserve = quota_state.reserve_calls()
    lineups_client = SportApi7Client(
        reserve=reserve, known_remaining=quota_state.known_remaining(quota_state.read_snapshot())
    )
    stats_client: Optional[SportApi7Client] = None
    try:
        with SessionLocal() as session:
            report = sync_predicted_lineups(
                session,
                lineups_client,
                now=datetime.now(timezone.utc),
                horizon_hours=cfg.sportapi7_horizon_hours,
                max_requests=cfg.sportapi7_max_requests_per_run,
                refresh_hours=cfg.sportapi7_refresh_hours,
            )
            # Statistiche delle partite finite (feature del modello corner): tetto di chiamate suo, mai bloccante.
            try:
                stats_client = SportApi7Client(reserve=reserve, known_remaining=lineups_client.quota_remaining)
                report["match_stats"] = sync_match_stats(session, stats_client, now=datetime.now(timezone.utc))
            except Exception as exc:  # le formazioni sono gia' salvate
                session.rollback()
                logging.exception("sportapi7 match_stats fallito")
                report["match_stats"] = {"errors": [{"message": str(exc)}]}
        last_client = stats_client if stats_client is not None and stats_client.requests_made else lineups_client
        if last_client.requests_made:
            quota_state.record_from_client(last_client)
        report["quota_reserve"] = reserve
        report["duration_seconds"] = time.perf_counter() - start
        logging.info("sportapi7_predicted_lineups report=%s", json.dumps(report, ensure_ascii=False, default=str))
        history.mark_success(job_id=job_id, summary=report)
        return {"job_id": job_id, **report}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


def run_manual_refresh_for_next_round() -> None:
    """Compatibilità legacy: alias del nuovo future sync."""
    cfg = load_app_config()
    run_manual_future_sync(days_ahead=7, seasons=cfg.seasons, leagues=cfg.leagues)


def run_data_quality_report(
    top_n: int = 20,
    seasons: Optional[list[int]] = None,
    leagues: Optional[list[int]] = None,
    job_id: Optional[str] = None,
) -> dict:
    """Ricalcola il report Data Quality (coverage odds/anomalie/distribuzione
    - vedi `DataQualityService.build_report`) e lo logga come job (job_type
    "data_quality_report"), sia per il bottone "Aggiorna report" della
    pagina Data Quality sia per il job schedulato omonimo (`IntervalTrigger`,
    vedi `build_scheduler`) - stesso principio "una sola funzione, riusata
    da manuale e schedulato" gia' applicato a import/settlement/retrain/
    future_sync. Non chiama alcun provider esterno (SOLO dati gia' a DB),
    quindi mai coinvolto dall'auto-pausa per quota API-Sports esaurita."""
    history = JobHistory()
    params = {"top_n": top_n, "seasons": seasons, "leagues": leagues}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="data_quality_report", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]

    start = time.perf_counter()
    try:
        report = DataQualityService().build_report(top_n=top_n, seasons=seasons, leagues=leagues)
        report["duration_seconds"] = time.perf_counter() - start
        history.mark_success(job_id=job_id, summary=report)
        report["job_id"] = job_id
        return report
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={
                "message": str(exc),
                "duration_seconds": time.perf_counter() - start,
                "params": params,
            },
        )
        raise


def _fetch_final_matches_for_ratings() -> list[dict]:
    """Storico partite concluse nella forma minima richiesta da
    `TeamStrengthExpert.current_ratings` (id_fixture/date_match/status/
    id_team_*/statistics[team_id,score_ft]).

    NON usa `MatchRepository.search_filter` + `convert_orm_match_to_dict`
    (il pattern usato altrove nel progetto): quella strada carica oggetti
    ORM `Match` completi, e `Match.statistics`/`Match.odds`/`Match.odds_snapshots`
    sono TUTTE `lazy="selectin"` di default (vedi `service_ia/model/match.py`)
    - su 47k+ partite concluse l'eager-load di odds/odds_snapshots (mai letti
    da questo job) ha mandato il processo in `MemoryError` (osservato
    2026-09-24). Query a colonne dirette (niente identity map/relazioni
    ORM): solo i 7 campi scalari che servono, un ordine di grandezza piu'
    leggera."""
    with SessionLocal() as session:
        rows = (
            session.query(
                Match.id_fixture,
                Match.date_match,
                Match.status,
                Match.id_team_home,
                Match.id_team_away,
                Statistics.statistics_team_id,
                Statistics.score_ft,
            )
            .join(Statistics, Statistics.id_match == Match.id_match_fk)
            .filter(Match.status.in_(list(FINAL_STATUSES)))
            .filter(Match.id_fixture.is_not(None))
            .all()
        )

    matches: dict[int, dict] = {}
    for id_fixture, date_match, status, id_team_home, id_team_away, stat_team_id, score_ft in rows:
        entry = matches.setdefault(
            id_fixture,
            {
                "id_fixture": id_fixture,
                "date_match": date_match,
                "status": status,
                "id_team_home": id_team_home,
                "id_team_away": id_team_away,
                "statistics": [],
            },
        )
        entry["statistics"].append({"statistics_team_id": stat_team_id, "score_ft": score_ft})

    return list(matches.values())


def run_team_rating_refresh(job_id: Optional[str] = None) -> dict:
    """Ricalcola in BACKGROUND i rating correnti per squadra (EXP-01,
    tabella `team_rating`) rileggendo l'INTERO storico partite concluse UNA
    SOLA VOLTA per tutte le squadre insieme (`TeamStrengthExpert.current_ratings`
    e' gia' un pass unico stateful, indipendente da quante squadre/partite
    contiene la lista in ingresso).

    Popola `team_rating` PRIMA che un utente apra l'"Oracle Match Detail",
    cosi' quel percorso di serving resta una pura lettura da DB (mai un
    ricalcolo dell'intero storico squadra nel path della richiesta - la
    causa principale, insieme al Model Consensus, della lentezza del
    bottone "Oracle", diagnosticata il 2026-09-24). Stesso principio gia'
    applicato a `run_prediction_snapshot_refresh` per le predizioni.

    Non chiama alcun provider esterno (solo dati gia' a DB): mai coinvolto
    dall'auto-pausa per quota API-Sports esaurita."""
    history = JobHistory()
    params: dict = {}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="team_rating_refresh", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]

    start = time.perf_counter()
    try:
        matches = _fetch_final_matches_for_ratings()
        ratings = TeamStrengthExpert().current_ratings(matches)
        updated = TeamRatingRepository().upsert_many(ratings, rating_version=TeamStrengthExpert.VERSION)

        summary = {
            "teams_updated": updated,
            "matches_considered": len(matches),
            "duration_seconds": time.perf_counter() - start,
        }
        history.mark_success(job_id=job_id, summary=summary)
        summary["job_id"] = job_id
        return summary
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={"message": str(exc), "duration_seconds": time.perf_counter() - start, "params": params},
        )
        raise


# Stesso insieme di `PredictionSnapshotService._FINAL_STATUSES` - duplicato
# qui per lo stesso motivo li' documentato (niente dipendenza a ritroso tra
# package, e scelta esplicita gia' presa in questa sessione di NON
# consolidare le copie sparse nel progetto).
_FINAL_STATUSES = {"FT", "AET", "PEN", "ABD", "CANC", "PST", "WO"}

# Finestra "recenti" per le partite appena concluse (2026-09-10, punto 2/4
# di `PROMPT_fast_historical_predictions.md`): piccola apposta - lo storico
# gia' passato oltre questa finestra e' compito dello script di backfill
# una tantum (punto 3 dello stesso piano), MAI di questo job ricorrente.
_RECENTLY_FINISHED_WINDOW_DAYS = 3


def run_prediction_snapshot_refresh(
    days_ahead: Optional[int] = None,
    recently_finished_days: Optional[int] = None,
    job_id: Optional[str] = None,
    target_date: Optional[str] = None,
) -> dict:
    """Ricalcola/popola in BACKGROUND la banca dati predizioni
    (`match_prediction_snapshot`) per due categorie di fixture, riusando
    `PredictionSnapshotService` (2026-09-09, richiesto esplicitamente
    dall'operatore: "salvare le predizioni... per le partite di oggi o
    future, solo se cambia una delle feature"):

    1. **NON ANCORA disputate** (status NS) nella finestra oggi ->
       oggi+`days_ahead` giorni (default `cfg.daily_refresh_days_ahead`,
       la STESSA finestra gia' tenuta sincronizzata da
       `data_daily_refresh`/`data_future_sync`) - una riga viene
       RICALCOLATA solo se la fingerprint delle feature o il modello in
       produzione sono cambiati dall'ultimo giro.
    2. **APPENA concluse** (status finale, `_FINAL_STATUSES`) negli ultimi
       `recently_finished_days` giorni (default `_RECENTLY_FINISHED_WINDOW_DAYS`,
       2026-09-10, punto 2/4 di `PROMPT_fast_historical_predictions.md`) -
       CHIUSURA del buco di copertura per le partite che finiscono senza
       mai essere state aperte in Dashboard ne' intercettate mentre erano
       ancora NS: una volta congelata (`PredictionSnapshotService`, regime
       partita conclusa) una riga per fixture+mercato non serve MAI piu'
       essere ricalcolata, quindi qui viene fatto un ANTI-JOIN preventivo
       (`MatchPredictionSnapshotRepository.get_latest_bulk`, una query sola
       per l'intero batch) per scartare le fixture GIA' completamente
       coperte - evita di richiamare `resolve_predictions` (che farebbe
       comunque una query di verifica per mercato) per fixture che non ne
       hanno bisogno. Lo storico OLTRE questa piccola finestra resta scoperto
       da questo job apposta - e' lo scope dello script di backfill una
       tantum (punto 3 dello stesso piano).

    Popola `match_prediction_snapshot` PRIMA che un utente apra la
    Dashboard, cosi' il percorso di serving resta una pura lettura da DB
    (mai un caricamento modello nel path della richiesta - la causa
    principale della lentezza percepita indipendentemente dalla data,
    diagnosticata il 2026-09-09).

    `target_date` (2026-09-13, bottone "Ricalcola previsioni del giorno")
    sostituisce ENTRAMBE le finestre sopra con un solo giorno: tutte le
    fixture di quella data, qualunque sia lo status, invece di "prossimi N
    giorni NS" + "ultimi N giorni conclusi". Nasce dal caso reale di un
    mercato appena promosso a production (Corners/Cards a linea
    configurabile): le fixture gia' a DB restano senza riga per quel
    mercato nuovo finche' il giro schedulato non le ripassa, e l'operatore
    vuole popolare SUBITO il giorno che sta guardando in Dashboard senza
    aspettare. Resta comunque il regime normale di `resolve_predictions`
    (nessun `force`): le partite concluse gia' congelate non vengono
    ricalcolate, i mercati senza riga si'.

    Un fallimento su una SINGOLA fixture non blocca le altre (stesso
    principio "provider errors isolati" gia' applicato in LIVE-01) - finisce
    in `errors`, mai un'eccezione che interrompe l'intero giro."""
    cfg = load_app_config()
    days_ahead = days_ahead if days_ahead is not None else cfg.daily_refresh_days_ahead
    recently_finished_days = (
        recently_finished_days if recently_finished_days is not None else _RECENTLY_FINISHED_WINDOW_DAYS
    )
    if target_date:
        try:
            datetime.fromisoformat(target_date).date()
        except ValueError as exc:
            raise ValueError(f"target_date non valida (atteso YYYY-MM-DD): {target_date}") from exc

    history = JobHistory()
    params = {"days_ahead": days_ahead, "recently_finished_days": recently_finished_days, "target_date": target_date}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="prediction_snapshot_refresh", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]

    start = time.perf_counter()
    try:
        today = datetime.now(timezone.utc).date()
        if target_date:
            # Un solo giorno esplicito: la distinzione NS/concluse non serve
            # (le si processano tutte, e' `resolve_predictions` a decidere
            # cosa e' gia' congelato), quindi tutta la giornata finisce nella
            # lista processata incondizionatamente e l'anti-join sulle
            # concluse resta vuoto.
            window_start_iso = target_date
            window_end_iso = (datetime.fromisoformat(target_date).date() + timedelta(days=1)).isoformat()
        else:
            window_start_iso = today.isoformat()
            window_end_iso = (today + timedelta(days=days_ahead + 1)).isoformat()
        finished_window_start_iso = (today - timedelta(days=recently_finished_days)).isoformat()
        finished_window_end_iso = (today + timedelta(days=1)).isoformat()

        try:
            with SessionLocal() as session:
                upcoming_query = (
                    session.query(Match)
                    .options(selectinload(Match.statistics), selectinload(Match.odds))
                    .filter(Match.id_fixture.is_not(None))
                    .filter(Match.date_match >= window_start_iso)
                    .filter(Match.date_match < window_end_iso)
                )
                if not target_date:
                    upcoming_query = upcoming_query.filter(Match.status == "NS")
                upcoming_matches = upcoming_query.all()
                finished_matches = (
                    []
                    if target_date
                    else (
                        session.query(Match)
                        .options(selectinload(Match.statistics), selectinload(Match.odds))
                        .filter(Match.id_fixture.is_not(None))
                        .filter(Match.status.in_(_FINAL_STATUSES))
                        .filter(Match.date_match >= finished_window_start_iso)
                        .filter(Match.date_match < finished_window_end_iso)
                        .all()
                    )
                )
        except (OperationalError, ProgrammingError):
            upcoming_matches = []
            finished_matches = []

        markets = ModelRegistry().list_active_markets()
        service = PredictionSnapshotService()

        existing_snapshots = service.repo.get_latest_bulk([m.id_fixture for m in finished_matches])
        finished_matches_needing_snapshot = [
            match
            for match in finished_matches
            if any((match.id_fixture, market) not in existing_snapshots for market in markets)
        ]

        work = [*upcoming_matches, *finished_matches_needing_snapshot]
        fixtures_total = len(work)
        fixtures_considered = 0
        predictions_resolved = 0
        errors: list[dict] = []

        def _publish_progress() -> None:
            percent = 100.0 if fixtures_total <= 0 else round(100.0 * fixtures_considered / fixtures_total, 1)
            history.update_job(
                job_id,
                summary={
                    "target_date": target_date,
                    "fixtures_total": fixtures_total,
                    "fixtures_done": fixtures_considered,
                    "percent": percent,
                    "predictions_resolved": predictions_resolved,
                    "errors_count": len(errors),
                },
            )

        _publish_progress()
        for match in work:
            fixtures_considered += 1
            try:
                payload = service.resolve_predictions(
                    fixture_id=match.id_fixture, markets=markets, db_match=match, status=match.status
                )
                predictions_resolved += len(payload)
            except Exception as exc:
                errors.append({"fixture_id": match.id_fixture, "message": str(exc)})
            _publish_progress()
            # Optional per-fixture pause so a long job stays visible across a
            # page refresh (UI demo / local testing). Default 0: no delay.
            step_sleep = float(os.environ.get("PREDICTION_REFRESH_STEP_SLEEP", "0") or 0)
            if step_sleep > 0:
                time.sleep(step_sleep)

        # Dopo l'aggiornamento delle predizioni salva automaticamente le
        # proposte per ogni giornata futura. Lo snapshot è idempotente:
        # nessuna nuova riga se quote/probabilità/combinazioni sono immutate.
        proposal_report = {
            "dates_considered": 0,
            "proposals_seen": 0,
            "proposals_created": 0,
            "proposals_unchanged": 0,
            "errors": [],
        }
        # Mix mono-mercato (2026-10-06): report separato dal mix
        # multi-mercato sopra - un fallimento su un singolo mercato
        # (`by_market` nel report) non deve mai mescolarsi con i contatori
        # del mix multi-mercato, ne' bloccare gli altri mercati.
        mono_market_report = {
            "dates_considered": 0,
            "proposals_seen": 0,
            "proposals_created": 0,
            "proposals_unchanged": 0,
            "by_market_errors": [],
        }
        for proposal_date in sorted(
            {
                datetime.fromisoformat(match.date_match).date()
                for match in upcoming_matches
                if match.date_match
            }
        ):
            # Le proposte esistono solo da oggi in avanti (il generatore
            # rifiuta per policy le giornate passate): con `target_date` su
            # una data storica la lista qui sopra ne conterrebbe una, e
            # tentarla produrrebbe solo un errore atteso nel report.
            if proposal_date < today:
                continue
            proposal_report["dates_considered"] += 1
            try:
                _, _, saved = BetslipService().generate_and_snapshot_for_day(proposal_date)
                for key in ("proposals_seen", "proposals_created", "proposals_unchanged"):
                    proposal_report[key] += saved[key]
            except Exception as exc:
                proposal_report["errors"].append(
                    {"reference_date": proposal_date.isoformat(), "message": str(exc)}
                )

            mono_market_report["dates_considered"] += 1
            try:
                by_market = BetslipService().generate_and_snapshot_mono_market_for_day(proposal_date)
                for market_report in by_market.values():
                    for key in ("proposals_seen", "proposals_created", "proposals_unchanged"):
                        mono_market_report[key] += market_report[key]
            except Exception as exc:
                mono_market_report["by_market_errors"].append(
                    {"reference_date": proposal_date.isoformat(), "message": str(exc)}
                )

        proposal_report["mono_market"] = mono_market_report

        summary = {
            "days_ahead": days_ahead,
            "recently_finished_days": recently_finished_days,
            "target_date": target_date,
            "fixtures_considered": fixtures_considered,
            "fixtures_total": fixtures_total,
            "fixtures_done": fixtures_considered,
            "percent": 100.0 if fixtures_total <= 0 else 100.0,
            "fixtures_upcoming": len(upcoming_matches),
            "fixtures_recently_finished": len(finished_matches_needing_snapshot),
            "predictions_resolved": predictions_resolved,
            "betslip_proposals": proposal_report,
            "errors": errors,
            "duration_seconds": time.perf_counter() - start,
        }
        history.mark_success(job_id=job_id, summary=summary)
        return {"job_id": job_id, **summary}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={
                "message": str(exc),
                "duration_seconds": time.perf_counter() - start,
                "params": params,
            },
        )
        raise


def run_model_consensus_refresh(
    days_ahead: Optional[int] = None,
    recently_finished_days: Optional[int] = None,
    job_id: Optional[str] = None,
) -> dict:
    """Ricalcola/popola in BACKGROUND la banca dati Model Consensus
    (`model_consensus_snapshot`, ORACLE-04) per due categorie di fixture,
    STESSA struttura di `run_prediction_snapshot_refresh` (qui senza lo
    step "proposte betslip", fuori scope per questo consensus):

    1. **NON ANCORA disputate** (status NS) nella finestra oggi ->
       oggi+`days_ahead` giorni - RICALCOLATA/sovrascritta ad ogni giro per
       OGNI mercato attivo: le quote/feature possono cambiare prima del
       calcio d'inizio.
    2. **APPENA concluse** (status finale) negli ultimi
       `recently_finished_days` giorni, SOLO per le coppie (fixture, market)
       che non hanno ancora nessuna riga - una volta scritta, la riga di
       una fixture conclusa resta congelata per sempre (stesso principio
       gia' applicato a `MatchPredictionSnapshot`): rappresenta "cosa
       diceva il consensus quando e' stato calcolato", mai ricalcolata
       nemmeno se in futuro viene promosso un modello nuovo.

    Popola `model_consensus_snapshot` PRIMA che un utente apra l'"Oracle
    Match Detail", cosi' quel percorso di serving resta una pura lettura da
    DB invece di ricaricare il Direct Expert da disco (joblib) + ricostruire
    prediction frame/segnale quote per OGNI mercato ad OGNI richiesta - il
    secondo collo di bottiglia di "Oracle" insieme al Team Strength
    (diagnosticato il 2026-09-24).

    Un fallimento su una SINGOLA coppia (fixture, market) non blocca le
    altre - finisce in `errors`, mai un'eccezione che interrompe l'intero
    giro (stesso principio "provider errors isolati" gia' applicato in
    LIVE-01/`run_prediction_snapshot_refresh`)."""
    cfg = load_app_config()
    days_ahead = days_ahead if days_ahead is not None else cfg.daily_refresh_days_ahead
    recently_finished_days = (
        recently_finished_days if recently_finished_days is not None else _RECENTLY_FINISHED_WINDOW_DAYS
    )

    history = JobHistory()
    params = {"days_ahead": days_ahead, "recently_finished_days": recently_finished_days}
    if job_id:
        history.mark_running(job_id=job_id, params=params)
    else:
        started = history.create_job(
            job_type="model_consensus_refresh", status="running", params=params, started_at=JobHistory._now_iso()
        )
        job_id = started["job_id"]

    start = time.perf_counter()
    try:
        today = datetime.now(timezone.utc).date()
        window_start_iso = today.isoformat()
        window_end_iso = (today + timedelta(days=days_ahead + 1)).isoformat()
        finished_window_start_iso = (today - timedelta(days=recently_finished_days)).isoformat()
        finished_window_end_iso = (today + timedelta(days=1)).isoformat()

        try:
            with SessionLocal() as session:
                upcoming_fixture_ids = [
                    row[0]
                    for row in session.query(Match.id_fixture)
                    .filter(Match.id_fixture.is_not(None))
                    .filter(Match.status == "NS")
                    .filter(Match.date_match >= window_start_iso)
                    .filter(Match.date_match < window_end_iso)
                    .all()
                ]
                finished_fixture_ids = [
                    row[0]
                    for row in session.query(Match.id_fixture)
                    .filter(Match.id_fixture.is_not(None))
                    .filter(Match.status.in_(FINAL_STATUSES))
                    .filter(Match.date_match >= finished_window_start_iso)
                    .filter(Match.date_match < finished_window_end_iso)
                    .all()
                ]
        except (OperationalError, ProgrammingError):
            upcoming_fixture_ids = []
            finished_fixture_ids = []

        markets = ModelRegistry().list_active_markets()
        repo = ModelConsensusSnapshotRepository()
        already_covered = repo.get_latest_bulk(finished_fixture_ids, markets=markets)

        work: list[tuple[int, str]] = [(fid, market) for fid in upcoming_fixture_ids for market in markets]
        work += [
            (fid, market)
            for fid in finished_fixture_ids
            for market in markets
            if (fid, market) not in already_covered
        ]

        pairs_total = len(work)
        pairs_done = 0
        computed = 0
        errors: list[dict] = []
        reports: dict[tuple[int, str], dict] = {}

        def _publish_progress() -> None:
            percent = 100.0 if pairs_total <= 0 else round(100.0 * pairs_done / pairs_total, 1)
            history.update_job(
                job_id,
                summary={
                    "pairs_total": pairs_total,
                    "pairs_done": pairs_done,
                    "percent": percent,
                    "computed": computed,
                    "errors_count": len(errors),
                },
            )

        _publish_progress()
        for fixture_id, market in work:
            pairs_done += 1
            try:
                report = build_model_consensus_for_fixture(market=market, fixture_id=fixture_id)
                reports[(fixture_id, market)] = {
                    "experts": report.experts,
                    "oracle_final": report.oracle_final,
                    "consensus": report.consensus,
                    "warnings": report.warnings,
                }
                computed += 1
            except Exception as exc:
                errors.append({"fixture_id": fixture_id, "market": market, "message": str(exc)})
            # Progresso pubblicato ogni 25 coppie (non ad ogni singola, per
            # non spammare `JobHistory` su una finestra che puo' contenere
            # centinaia di coppie fixture/mercato).
            if pairs_done % 25 == 0 or pairs_done == pairs_total:
                _publish_progress()

        repo.upsert_many(reports)

        summary = {
            "days_ahead": days_ahead,
            "recently_finished_days": recently_finished_days,
            "pairs_total": pairs_total,
            "pairs_done": pairs_done,
            "percent": 100.0,
            "fixtures_upcoming": len(upcoming_fixture_ids),
            "fixtures_recently_finished": len(finished_fixture_ids),
            "computed": computed,
            "errors": errors,
            "duration_seconds": time.perf_counter() - start,
        }
        history.mark_success(job_id=job_id, summary=summary)
        return {"job_id": job_id, **summary}
    except Exception as exc:
        history.mark_failed(
            job_id=job_id,
            error={
                "message": str(exc),
                "duration_seconds": time.perf_counter() - start,
                "params": params,
            },
        )
        raise


def _add_job(
    scheduler: BlockingScheduler,
    func,
    trigger,
    job_id: str,
    misfire_grace_time: int,
) -> None:
    """Registra un job con `max_instances=1`/`coalesce=True` SEMPRE
    espliciti (acceptance criteria "max_instances/coalesce corretti"),
    centralizzati qui una volta sola invece che ripetuti (e potenzialmente
    disallineati) ad ogni chiamata di `add_job` - stesso principio "niente
    duplicazione" gia' seguito nel resto del progetto.

    - `max_instances=1`: mai due esecuzioni sovrapposte dello STESSO job
      (es. un data sync che dura piu' del previsto non ne fa partire un
      secondo in parallelo).
    - `coalesce=True`: se il trigger "perde" piu' esecuzioni per qualunque
      motivo (container fermo, scheduler in pausa), ne recupera SOLO UNA
      al riavvio - mai un burst di esecuzioni accumulate in coda.
    """
    scheduler.add_job(
        func,
        trigger=trigger,
        id=job_id,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=misfire_grace_time,
    )


# Fuso orario SOLO per decidere "e' l'ora X locale?"/"e' passato abbastanza
# tempo?" nel self-gating sotto - MAI usato per i timestamp persistiti
# nello storico job (`JobHistory`, sempre UTC), stesso principio gia'
# applicato in `DashboardService` per la finestra oraria del pool API.
_SCHEDULER_TIMEZONE = ZoneInfo("Europe/Rome")

# Cadenza dell'heartbeat unico che rimpiazza i vecchi trigger per-job
# (`IntervalTrigger`/`CronTrigger` con orario fissato una volta sola
# all'avvio): ad OGNI tick, ogni job si auto-valuta (`_is_job_due`) contro
# lo `schedule` CORRENTE (`resolve_job_schedule`, riletto da disco ad ogni
# chiamata) - un cambio di orario/intervallo da Impostazioni ha quindi
# effetto immediato, senza restart del container `scheduler` (2026-09-09,
# richiesto esplicitamente dall'operatore per "maggiore controllo").
# 30s e' abbastanza fine da non introdurre ritardi percepibili nemmeno sul
# job piu' frequente (`data_sync_live`, minimo 30s per via di
# `_SCHEDULE_FIELD_BOUNDS`), restando comunque leggero (nessuna query DB,
# solo lettura di due JSON piccoli + una lista in memoria).
_HEARTBEAT_SECONDS = 30
_MISFIRE_GRACE_SECONDS = 300


def _last_completed_run(job_history_type: str) -> Optional[dict]:
    """Ultima esecuzione TERMINATA (success o failed) di un job, riusando
    lo storico JSONL gia' esistente (`JobHistory`, la stessa fonte
    mostrata in Data Center/ML Lab) come unica fonte di verita' per "quando
    e' girato l'ultima volta" - nessun nuovo tracking parallelo introdotto
    apposta per lo scheduling."""
    history = JobHistory()
    rows = [row for row in history.tail(limit=200, job_type=job_history_type) if row.get("status") in ("success", "failed")]
    return rows[-1] if rows else None


def _parse_history_timestamp(row: dict) -> datetime:
    raw = row.get("finished_at") or row.get("timestamp") or row.get("started_at")
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _is_job_due(job_id: str, cfg: AppConfig) -> bool:
    """Vero se, secondo lo `schedule` EFFETTIVO corrente (override salvato
    da Impostazioni se presente, altrimenti default `AppConfig` - vedi
    `resolve_job_schedule`), e' il momento di eseguire `job_id`:

    - `schedule_kind == "daily"`: vero se l'ora locale (Europe/Rome) e'
      gia' oltre `hour:minute` di OGGI, e l'ultima esecuzione riuscita/
      fallita risale a un giorno locale precedente (mai due volte lo
      stesso giorno, anche con molti tick di heartbeat).
    - `schedule_kind in ("interval_minutes", "interval_seconds")`: vero se
      e' trascorso almeno l'intervallo configurato dall'ultima esecuzione
      (confronto in UTC, fuso irrilevante per una durata relativa).

    Nessuna esecuzione precedente in `JobHistory` → sempre dovuto (un job
    appena abilitato/promosso parte al primo tick utile, mai in attesa di
    un giro storico che non esiste)."""
    definition = JOB_DEFINITIONS[job_id]
    schedule_kind = definition["schedule_kind"]
    schedule = resolve_job_schedule(job_id, cfg=cfg)
    last_run = _last_completed_run(definition["job_history_type"])

    if schedule_kind == "daily":
        now_local = datetime.now(_SCHEDULER_TIMEZONE)
        target_today = now_local.replace(hour=schedule["hour"], minute=schedule["minute"], second=0, microsecond=0)
        if now_local < target_today:
            return False
        if last_run is None:
            return True
        last_run_local = _parse_history_timestamp(last_run).astimezone(_SCHEDULER_TIMEZONE)
        return last_run_local.date() < now_local.date()

    if schedule_kind == "interval_minutes":
        interval_seconds = schedule["interval_minutes"] * 60
    elif schedule_kind == "interval_seconds":
        interval_seconds = schedule["interval_seconds"]
    else:
        raise ValueError(f"schedule_kind sconosciuto per '{job_id}': {schedule_kind}")

    if last_run is None:
        return True
    elapsed = (datetime.now(timezone.utc) - _parse_history_timestamp(last_run)).total_seconds()
    return elapsed >= interval_seconds


# Intervallo minimo fra due riallineamenti quota/Impostazioni fatti dallo
# scheduler. Ogni riallineamento legge due oggetti dal bucket
# (`api_quota_state.json`, `quota_pause_state.json`; tre a quota esaurita,
# anche `job_settings.json`) e NON chiama mai il provider. Con i 7 job
# sensibili alla quota (`QUOTA_SENSITIVE_JOB_IDS`) su un heartbeat di 30s,
# farlo ad ogni tick di ogni job sarebbero 24-36 letture al minuto per
# un'informazione che cambia poche volte al giorno: cosi' sono 2-3. 60s
# bastano perche' la pausa scatti entro due tick.
_QUOTA_SYNC_MIN_INTERVAL_SECONDS = 60.0
_last_quota_sync_monotonic: Optional[float] = None
# I job dello stesso tick girano su thread diversi (executor di APScheduler):
# chi arriva mentre un riallineamento e' in corso deve ASPETTARLO, non
# saltarlo, altrimenti legge `is_job_enabled` prima che la pausa sia stata
# scritta e parte comunque.
_quota_sync_lock = threading.Lock()


def _sync_quota_pause_if_needed(job_id: str) -> None:
    """Riallinea le Impostazioni con lo stato della quota API-Sports PRIMA
    di decidere se un job che chiama il provider va eseguito.

    Prima di questa modifica `sync_job_settings_with_quota` veniva chiamata
    solo dagli endpoint delle Impostazioni (`src/api/main.py`): a quota
    esaurita lo scheduler continuava a lanciare gli import finche' qualcuno
    non apriva quella pagina, e - peggio - dopo il reset UTC i job restavano
    in pausa finche' qualcuno non la riapriva. Ora pausa e ripristino
    avvengono anche senza alcun intervento.

    Solo per i job in `QUOTA_SENSITIVE_JOB_IDS` (gli altri non sono toccati
    dalla pausa) e al massimo una volta ogni
    `_QUOTA_SYNC_MIN_INTERVAL_SECONDS` per processo. Mai un'eccezione
    propagata: un problema qui non deve fermare il tick."""
    global _last_quota_sync_monotonic
    if job_id not in QUOTA_SENSITIVE_JOB_IDS:
        return
    with _quota_sync_lock:
        now = time.monotonic()
        if (
            _last_quota_sync_monotonic is not None
            and now - _last_quota_sync_monotonic < _QUOTA_SYNC_MIN_INTERVAL_SECONDS
        ):
            return
        _last_quota_sync_monotonic = now
        try:
            sync_job_settings_with_quota()
        except Exception as exc:  # la funzione gia' non solleva: difesa in piu'
            logging.warning("Riallineamento quota/Impostazioni fallito (ignorato): %s", exc)


def _run_if_due(job_id: str, func, *, cfg: AppConfig, **kwargs) -> Optional[dict]:
    """Esegue `func` SOLO se il job e' (1) abilitato in `job_settings.json`
    (pagina Impostazioni) E (2) dovuto secondo lo `schedule` corrente
    (`_is_job_due`) - entrambi controllati ad OGNI tick dell'heartbeat, non
    solo alla registrazione: un toggle o un cambio orario da frontend ha
    quindi effetto immediato, senza richiedere il restart del container
    `scheduler`.

    Per i job che chiamano API-Sports, prima del controllo (1) viene
    riallineata l'auto-pausa per quota esaurita
    (`_sync_quota_pause_if_needed`)."""
    _sync_quota_pause_if_needed(job_id)
    if not is_job_enabled(job_id):
        logging.debug("Job '%s' disabilitato da Impostazioni: skip.", job_id)
        return None
    if not _is_job_due(job_id, cfg):
        return None
    logging.info("Job '%s': schedulato ed abilitato, esecuzione in corso.", job_id)
    return func(**kwargs)


def build_scheduler(cfg: Optional[AppConfig] = None) -> BlockingScheduler:
    """Costruisce lo scheduler con TUTTI i job registrati, SENZA avviarlo
    (`.start()` bloccherebbe il processo): separato da `start_scheduler`
    apposta per restare ispezionabile/testabile (`scheduler.get_jobs()`)
    senza dover mockare un loop bloccante.

    OPS-01 (REFACTOR) + orario editabile (2026-09-09): ogni job resta
    COMPLETAMENTE separato e indipendente (nessun retrain automatico
    innescato dal completamento di un data job - acceptance criteria "No
    retrain automatico ad ogni import"), ma NESSUNO ha piu' un trigger
    APScheduler con orario fissato all'avvio (`CronTrigger`/`IntervalTrigger`
    calcolato una volta da `cfg.*`): tutti condividono un unico heartbeat
    (`IntervalTrigger(seconds=_HEARTBEAT_SECONDS)`) e si auto-valutano ad
    ogni tick tramite `_run_if_due`/`_is_job_due` contro lo `schedule`
    EFFETTIVO corrente (`resolve_job_schedule`, che riflette un eventuale
    override salvato da Impostazioni) - un cambio di orario/intervallo da
    frontend ha quindi effetto immediato, senza richiedere il restart del
    container `scheduler` (vedi `job_settings.py::update_job_schedule`).

    - `data_sync_today` (`schedule_kind="interval_minutes"`): sincronizza
      le fixture odierne (NS/live/final) — l'unico job che deve girare
      spesso, per tenere aggiornati punteggi/stati in tempo quasi reale.
    - `data_settlement` (`schedule_kind="interval_minutes"`): riconcilia le
      partite concluse per il settlement (BET-06/dashboard), indipendente
      dal training.
    - `data_quality_report` (`schedule_kind="interval_minutes"`, default 60):
      ricalcola il report Data Quality (coverage/anomalie/distribuzione) e
      lo logga - STESSA funzione (`run_data_quality_report`) invocata dal
      bottone "Aggiorna report" della pagina Data Quality. Nessuna chiamata
      al provider esterno (solo dati gia' a DB).
    - `data_future_sync` (`schedule_kind="daily"`): importa le fixture
      future in una finestra di N giorni — non richiede la frequenza dei
      due job precedenti (le partite future non cambiano stato spesso).
    - `data_daily_refresh` (`schedule_kind="daily"`): STESSO job invocato
      dal bottone "Aggiorna tutto" della Sidebar (sempre visibile, in ogni
      pagina) - chiama `run_daily_refresh` per importare le partite di IERI
      (tutti i campionati censiti) + sincronizzare il calendario prossimo
      (`cfg.daily_refresh_days_ahead` giorni, default 7 — NON editabile da
      Impostazioni, solo orario/intervallo lo sono). Si sovrappone
      volutamente alla finestra futura di `data_future_sync`: se entrambi
      abilitati il calendario prossimo viene risincronizzato due volte al
      giorno (quote piu' fresche, ma doppio consumo quota API-Sports) - chi
      preferisce un solo giro puo' disattivare uno dei due da Impostazioni.
    - `ml_training` (`schedule_kind="daily"`, orario INDIPENDENTE dai data
      job): l'UNICO job che fa retrain — MAI innescato dal completamento di
      un data job, gira col proprio orario/frequenza configurabile
      separatamente (acceptance criteria "No retrain automatico ad ogni
      import").

    LIVE-01 aggiunge un job aggiuntivo, anch'esso indipendente:
    - `data_sync_live` (`schedule_kind="interval_seconds"`): sincronizza il
      dataset LIVE distinto (`src/data/live/`, tabelle `live_*`) - MAI le
      tabelle pre-match `match`/`statistics`/`odds` (nessun impatto sul
      training).

    2026-09-09 aggiunge un ultimo job, indipendente anch'esso:
    - `prediction_snapshot_refresh` (`schedule_kind="interval_minutes"`):
      ricalcola in background le predizioni delle fixture NS nella stessa
      finestra di `data_daily_refresh`/`data_future_sync` (solo dove la
      fingerprint delle feature o il modello sono cambiati dall'ultimo
      giro), E (2026-09-10, punto 2/4 di
      `PROMPT_fast_historical_predictions.md`) chiude in automatico il
      buco di copertura per le fixture APPENA concluse (finestra piccola,
      `_RECENTLY_FINISHED_WINDOW_DAYS` giorni) che non hanno ancora nessuna
      riga salvata - riusando `PredictionSnapshotService` (vedi
      `run_prediction_snapshot_refresh`). Non chiama alcun provider
      esterno (solo dati gia' a DB + inferenza ML locale).
    """
    cfg = cfg or load_app_config()
    scheduler = BlockingScheduler(timezone="Europe/Rome")
    heartbeat = IntervalTrigger(seconds=_HEARTBEAT_SECONDS)

    # --- Data jobs (frequenti, indipendenti dal training) ---
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "data_sync_today", run_manual_today_update, cfg=cfg),
        trigger=heartbeat,
        job_id="data_sync_today",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "data_settlement", run_manual_settlement, cfg=cfg),
        trigger=heartbeat,
        job_id="data_settlement",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "data_quality_report", run_data_quality_report, cfg=cfg),
        trigger=heartbeat,
        job_id="data_quality_report",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "data_future_sync", run_manual_future_sync, cfg=cfg),
        trigger=heartbeat,
        job_id="data_future_sync",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(
            _run_if_due,
            "data_daily_refresh",
            run_daily_refresh,
            cfg=cfg,
            days_ahead=cfg.daily_refresh_days_ahead,
        ),
        trigger=heartbeat,
        job_id="data_daily_refresh",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    # --- Training job (indipendente, orario SEPARATO dai data job) ---
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "ml_training", run_manual_retrain, cfg=cfg),
        trigger=heartbeat,
        job_id="ml_training",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    # --- Marcatori: formazioni ufficiali + predizioni "il giocatore segna" ---
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "scorer_predictions", run_scorer_predictions, cfg=cfg),
        trigger=heartbeat,
        job_id="scorer_predictions",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    _add_job(
        scheduler,
        functools.partial(_run_if_due, "scorer_training", run_scorer_training, cfg=cfg),
        trigger=heartbeat,
        job_id="scorer_training",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "player_cards_predictions", run_player_cards_predictions, cfg=cfg),
        trigger=heartbeat,
        job_id="player_cards_predictions",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "player_cards_training", run_player_cards_training, cfg=cfg),
        trigger=heartbeat,
        job_id="player_cards_training",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "sportapi7_predicted_lineups", run_sportapi7_predicted_lineups, cfg=cfg),
        trigger=heartbeat,
        job_id="sportapi7_predicted_lineups",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    # --- Live job (LIVE-01, dataset SEPARATO, polling frequente in secondi) ---
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "data_sync_live", run_manual_live_sync, cfg=cfg),
        trigger=heartbeat,
        job_id="data_sync_live",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    # --- Banca dati predizioni (2026-09-09, background, indipendente) ---
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "prediction_snapshot_refresh", run_prediction_snapshot_refresh, cfg=cfg),
        trigger=heartbeat,
        job_id="prediction_snapshot_refresh",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "official_prediction_capture", run_official_prediction_capture, cfg=cfg),
        trigger=heartbeat,
        job_id="official_prediction_capture",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "closing_odds_capture", run_closing_odds_capture, cfg=cfg),
        trigger=heartbeat,
        job_id="closing_odds_capture",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "team_rating_refresh", run_team_rating_refresh, cfg=cfg),
        trigger=heartbeat,
        job_id="team_rating_refresh",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )
    _add_job(
        scheduler,
        functools.partial(_run_if_due, "model_consensus_refresh", run_model_consensus_refresh, cfg=cfg),
        trigger=heartbeat,
        job_id="model_consensus_refresh",
        misfire_grace_time=_MISFIRE_GRACE_SECONDS,
    )

    return scheduler


def start_scheduler() -> None:
    cfg = load_app_config()
    scheduler = build_scheduler(cfg)

    schedule_summary = ", ".join(
        f"{job_id}={resolve_job_schedule(job_id, cfg=cfg)}" for job_id in JOB_DEFINITIONS
    )
    logging.info(
        "Scheduler started: heartbeat ogni %d sec, ogni job si auto-valuta contro il proprio "
        "schedule effettivo (editabile da Impostazioni senza restart) - %s",
        _HEARTBEAT_SECONDS,
        schedule_summary,
    )
    # Rapporto dei modelli in produzione a ogni avvio (in background: non ritarda i job).
    threading.Thread(target=_log_production_report, args=("avvio scheduler",), daemon=True).start()
    scheduler.start()


if __name__ == "__main__":
    start_scheduler()





