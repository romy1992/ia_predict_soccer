import functools
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from apscheduler.triggers.interval import IntervalTrigger

from src.jobs import scheduler as scheduler_module
from src.service_ia.config.app_config import AppConfig


def _target_func(job):
    """I job sono registrati come `functools.partial(_run_if_due, job_id,
    func, cfg=cfg, ...)` (vedi `_run_if_due` in `src/jobs/scheduler.py`,
    controllo enabled/disabled + schedule da Impostazioni): questo helper
    estrae la funzione VERA da confrontare nei test, a prescindere dal
    wrapping."""
    func = job.func
    if isinstance(func, functools.partial):
        return func.args[-1]
    return func


import contextlib


@contextlib.contextmanager
def _no_lock(*_args, **_kwargs):
    """Lock sempre preso: i test di orchestrazione non devono dipendere dal DB dei lock."""
    yield True


def _cfg(**overrides) -> AppConfig:
    base = dict(
        leagues=[39],
        seasons=[2026],
        data_sync_interval_minutes=30,
        settlement_interval_minutes=60,
        future_sync_hour=4,
        future_sync_minute=30,
        daily_refresh_hour=5,
        daily_refresh_minute=0,
        daily_refresh_days_ahead=7,
        training_hour=23,
        training_minute=0,
        live_sync_interval_seconds=90,
        live_cache_ttl_seconds=20,
        api_sports_daily_limit=7500,
        database_url="sqlite://",
        database_schema="public",
        data_quality_interval_minutes=60,
        prediction_snapshot_interval_minutes=30,
    )
    base.update(overrides)
    return AppConfig(**base)


def _fixed_datetime_class(fixed_now: datetime):
    """Sottoclasse di `datetime` che risponde SEMPRE `fixed_now` a `.now()`
    (con conversione di fuso se richiesta), lasciando intatti gli altri
    classmethod ereditati (`fromisoformat`, `replace`, ...) - usata per
    rendere `_is_job_due` deterministico nei test senza dipendere
    dall'orario reale in cui girano."""

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is not None:
                return fixed_now.astimezone(tz)
            return fixed_now

    return _FixedDateTime



@contextlib.contextmanager
def _nuove_fasi_daily_refresh(order=None):
    """Le 4 fasi aggiunte il 2026-12-10 ad "Aggiorna tutto" (rating, consensus, PLAY ufficiali, formazioni
    probabili): finte, con l'ordine registrato in `order` se passato."""
    order = order if order is not None else []
    with mock.patch.object(scheduler_module, "run_team_rating_refresh",
                           side_effect=lambda: order.append("ratings") or {"teams": 1}), \
         mock.patch.object(scheduler_module, "run_model_consensus_refresh",
                           side_effect=lambda: order.append("consensus") or {"fixtures": 1}), \
         mock.patch.object(scheduler_module, "run_official_prediction_capture",
                           side_effect=lambda: order.append("official") or {"captured": 2}), \
         mock.patch.object(scheduler_module, "run_sportapi7_predicted_lineups",
                           side_effect=lambda: order.append("lineups") or {"fixtures": 3}):
        yield order

class TestBuildSchedulerJobsSeparation(unittest.TestCase):
    """OPS-01 (acceptance criteria): scheduler leggibile/configurabile, con
    job SEPARATI per data sync (frequenti) e training (indipendente) - mai
    un job unico che incatena import+retrain."""

    def test_registers_exactly_seventeen_independent_jobs(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        job_ids = {job.id for job in sched.get_jobs()}
        self.assertEqual(
            job_ids,
            {
                "data_sync_today",
                "data_settlement",
                "data_quality_report",
                "data_future_sync",
                "data_daily_refresh",
                "ml_training",
                "data_sync_live",
                "prediction_snapshot_refresh",
                "official_prediction_capture",
                "closing_odds_capture",
                "team_rating_refresh",
                "model_consensus_refresh",
                "scorer_predictions",
                "scorer_training",
                "player_cards_predictions",
                "player_cards_training",
                "sportapi7_predicted_lineups",
            },
        )

    def test_build_scheduler_uses_default_config_when_none_given(self):
        sched = scheduler_module.build_scheduler()
        self.assertEqual(len(sched.get_jobs()), 17)


class TestMaxInstancesAndCoalesce(unittest.TestCase):
    """Acceptance criteria "max_instances/coalesce corretti": OGNI job,
    senza eccezioni, deve avere max_instances=1 e coalesce=True."""

    def test_every_job_has_max_instances_one_and_coalesce_true(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        jobs = sched.get_jobs()
        self.assertEqual(len(jobs), 17)
        for job in jobs:
            self.assertEqual(job.max_instances, 1, f"{job.id} deve avere max_instances=1")
            self.assertTrue(job.coalesce, f"{job.id} deve avere coalesce=True")


class TestAllJobsShareHeartbeatTrigger(unittest.TestCase):
    """Redesign 2026-09-09 (orario editabile da Impostazioni senza restart):
    nessun job ha piu' un trigger APScheduler calcolato da `cfg.*` — TUTTI
    condividono un unico heartbeat, e l'orario/intervallo EFFETTIVO e'
    deciso ad ogni tick da `_is_job_due` (self-gating) contro lo schedule
    corrente (`resolve_job_schedule`, che riflette un eventuale override
    salvato da Impostazioni)."""

    def test_every_job_uses_the_shared_heartbeat_interval(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        for job in sched.get_jobs():
            self.assertIsInstance(job.trigger, IntervalTrigger)
            self.assertEqual(job.trigger.interval.total_seconds(), scheduler_module._HEARTBEAT_SECONDS)

    def test_changing_cfg_schedule_values_does_not_change_the_trigger(self):
        """`cfg.*` resta solo il DEFAULT usato da `resolve_job_schedule`
        quando non c'e' un override salvato — MAI piu' il trigger
        APScheduler in se' (che resta il battito fisso, uguale per tutti)."""
        sched_a = scheduler_module.build_scheduler(cfg=_cfg(training_hour=1, data_sync_interval_minutes=10))
        sched_b = scheduler_module.build_scheduler(cfg=_cfg(training_hour=20, data_sync_interval_minutes=50))
        for job_id in ("ml_training", "data_sync_today"):
            self.assertEqual(
                sched_a.get_job(job_id).trigger.interval,
                sched_b.get_job(job_id).trigger.interval,
            )


class TestJobTargetsAreCorrectAndIndependent(unittest.TestCase):
    """Verifica esplicita che il training NON sia agganciato ai data job
    (acceptance criteria "No retrain automatico ad ogni import")."""

    def test_training_job_targets_only_run_manual_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        training_job = sched.get_job("ml_training")
        self.assertIs(_target_func(training_job), scheduler_module.run_manual_retrain)

    def test_data_sync_job_targets_today_update_never_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        data_job = sched.get_job("data_sync_today")
        self.assertIs(_target_func(data_job), scheduler_module.run_manual_today_update)
        self.assertIsNot(_target_func(data_job), scheduler_module.run_manual_retrain)

    def test_settlement_job_targets_run_manual_settlement_never_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        settlement_job = sched.get_job("data_settlement")
        self.assertIs(_target_func(settlement_job), scheduler_module.run_manual_settlement)
        self.assertIsNot(_target_func(settlement_job), scheduler_module.run_manual_retrain)

    def test_data_quality_report_job_targets_run_data_quality_report_never_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        quality_job = sched.get_job("data_quality_report")
        self.assertIs(_target_func(quality_job), scheduler_module.run_data_quality_report)
        self.assertIsNot(_target_func(quality_job), scheduler_module.run_manual_retrain)

    def test_future_sync_job_targets_run_manual_future_sync(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        future_job = sched.get_job("data_future_sync")
        self.assertIs(_target_func(future_job), scheduler_module.run_manual_future_sync)

    def test_daily_refresh_job_targets_run_daily_refresh_never_retrain(self):
        """Il job "Aggiorna tutto" (ieri + prossimi giorni) deve puntare a
        `run_daily_refresh` - MAI a `run_manual_retrain` (nessun retrain
        agganciato a questo job, stesso principio degli altri data job)."""
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        daily_refresh_job = sched.get_job("data_daily_refresh")
        self.assertIs(_target_func(daily_refresh_job), scheduler_module.run_daily_refresh)
        self.assertIsNot(_target_func(daily_refresh_job), scheduler_module.run_manual_retrain)

    def test_daily_refresh_also_runs_settlement_as_third_phase(self):
        """2026-10-06, richiesto esplicitamente dall'operatore: il bottone
        "Aggiorna tutto" della sidebar prima importava i risultati di ieri
        ma non li riconciliava mai, lasciando le schedine simulate bloccate
        su "Sim. In corso" finche' qualcuno non lanciava il settlement a
        parte. Verifica che `run_manual_settlement` sia chiamata come terza
        sotto-fase e che il suo report finisca nel summary sotto
        "settlement"."""
        with mock.patch.object(scheduler_module, "run_manual_import", return_value={"updated": 1}) as import_mock, \
             mock.patch.object(scheduler_module, "run_manual_future_sync", return_value={"synced": 2}) as future_mock, \
             mock.patch.object(scheduler_module, "run_prediction_snapshot_refresh", return_value={"computed": 4}), \
             mock.patch.object(scheduler_module, "run_scorer_predictions", return_value={"predicted": 9}), \
             mock.patch.object(scheduler_module, "run_player_cards_predictions", return_value={"predicted": 5}), \
             _nuove_fasi_daily_refresh(), \
             mock.patch.object(
                 scheduler_module, "run_manual_settlement", return_value={"shadow_settled": 3}
             ) as settlement_mock:
            result = scheduler_module.run_daily_refresh(
                seasons=[2026], leagues=[39], days_ahead=7
            )

        import_mock.assert_called_once()
        future_mock.assert_called_once()
        settlement_mock.assert_called_once_with(seasons=[2026], leagues=[39])
        self.assertEqual(result["settlement"], {"shadow_settled": 3})

    def test_daily_refresh_also_refreshes_predictions_and_scorers(self):
        """Fasi 4 e 5 di "Aggiorna tutto": predizioni salvate di tutti i mercati + marcatori, dopo
        la sincronizzazione (quote fresche) e il settlement."""
        order = []
        with mock.patch.object(scheduler_module, "job_lock", _no_lock), \
             mock.patch.object(scheduler_module, "run_manual_import", return_value={}), \
             mock.patch.object(scheduler_module, "run_manual_future_sync", side_effect=lambda **k: order.append("future") or {}), \
             mock.patch.object(scheduler_module, "run_manual_settlement", side_effect=lambda **k: order.append("settle") or {}), \
             mock.patch.object(
                 scheduler_module, "run_prediction_snapshot_refresh",
                 side_effect=lambda: order.append("predictions") or {"computed": 4},
             ), \
             mock.patch.object(
                 scheduler_module, "run_scorer_predictions",
                 side_effect=lambda: order.append("scorers") or {"predicted": 9},
             ), \
             mock.patch.object(
                 scheduler_module, "run_player_cards_predictions",
                 side_effect=lambda: order.append("cards") or {"predicted": 5},
             ), \
             _nuove_fasi_daily_refresh(order):
            result = scheduler_module.run_daily_refresh(seasons=[2026], leagues=[39], days_ahead=7)

        # 2026-12-10: rating e consensus prima delle predizioni, PLAY ufficiali dopo, formazioni probabili prima
        # dei marcatori: il tasto "Aggiorna tutto" dell'app aggiorna tutto quello che l'app mostra.
        self.assertEqual(order, ["future", "settle", "ratings", "consensus", "predictions", "official",
                                 "lineups", "scorers", "cards"])
        self.assertEqual(result["official_plays"], {"captured": 2})
        self.assertEqual(result["predicted_lineups"], {"fixtures": 3})
        self.assertEqual(result["predictions"], {"computed": 4})
        self.assertEqual(result["scorers"], {"predicted": 9})
        self.assertEqual(result["player_cards"], {"predicted": 5})
        self.assertEqual(result["prediction_errors"], {})
        self.assertEqual(result["phase"], "Completato")
        self.assertEqual(result["progress_pct"], 100)

    def test_daily_refresh_prediction_failure_keeps_data_and_reports_warning(self):
        with mock.patch.object(scheduler_module, "job_lock", _no_lock), \
             mock.patch.object(scheduler_module, "run_manual_import", return_value={}), \
             mock.patch.object(scheduler_module, "run_manual_future_sync", return_value={}), \
             mock.patch.object(scheduler_module, "run_manual_settlement", return_value={}), \
             mock.patch.object(scheduler_module, "run_prediction_snapshot_refresh", return_value={"computed": 1}), \
             mock.patch.object(scheduler_module, "run_player_cards_predictions", return_value={"predicted": 5}), \
             _nuove_fasi_daily_refresh(), \
             mock.patch.object(scheduler_module, "run_scorer_predictions", side_effect=RuntimeError("quota")):
            result = scheduler_module.run_daily_refresh(seasons=[2026], leagues=[39], days_ahead=7)

        self.assertEqual(result["prediction_errors"], {"scorers": "quota"})
        self.assertEqual(result["phase"], "Completato con avvisi: scorers")
        self.assertEqual(result["predictions"], {"computed": 1})

    def test_live_sync_job_targets_run_manual_live_sync_never_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        live_job = sched.get_job("data_sync_live")
        self.assertIs(_target_func(live_job), scheduler_module.run_manual_live_sync)
        self.assertIsNot(_target_func(live_job), scheduler_module.run_manual_retrain)

    def test_prediction_snapshot_refresh_job_targets_correct_function_never_retrain(self):
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        snapshot_job = sched.get_job("prediction_snapshot_refresh")
        self.assertIs(_target_func(snapshot_job), scheduler_module.run_prediction_snapshot_refresh)
        self.assertIsNot(_target_func(snapshot_job), scheduler_module.run_manual_retrain)

    def test_official_capture_job_targets_correct_function(self):
        job = scheduler_module.build_scheduler(cfg=_cfg()).get_job("official_prediction_capture")
        self.assertIs(_target_func(job), scheduler_module.run_official_prediction_capture)

    def test_closing_odds_capture_job_targets_correct_function(self):
        job = scheduler_module.build_scheduler(cfg=_cfg()).get_job("closing_odds_capture")
        self.assertIs(_target_func(job), scheduler_module.run_closing_odds_capture)

    def test_no_single_job_bundles_import_and_retrain(self):
        # Nessuno dei job registrati deve puntare a `run_daily_pipeline`
        # (l'anti-pattern rimosso da OPS-01: import+retrain nello stesso job).
        sched = scheduler_module.build_scheduler(cfg=_cfg())
        targets = {_target_func(job) for job in sched.get_jobs()}
        self.assertNotIn(scheduler_module.run_daily_pipeline, targets)


class TestSettlementIncludesLedger(unittest.TestCase):
    def test_data_settlement_runs_prediction_ledger_settlement(self):
        history = mock.Mock()
        match_service = mock.Mock()
        match_service.run_settlement.return_value = {
            "final_matches_seen": 2,
            "updated": 1,
            "complete": 1,
            "incomplete": 1,
        }
        ledger_service = mock.Mock()
        ledger_service.settle_pending.return_value = {
            "ledger_candidates": 1,
            "ledger_settled_win": 1,
            "ledger_settled_loss": 0,
            "ledger_void": 0,
            "ledger_still_pending": 0,
            "errors": [],
        }
        betslip_service = mock.Mock()
        betslip_service.settle_pending.return_value = {
            "betslips_candidates": 1,
            "betslips_settled": 1,
            "betslips_pending": 0,
            "errors": [],
        }
        shadow_service = mock.Mock()
        shadow_service.settle_pending.return_value = {
            "shadow_candidates": 1,
            "shadow_settled": 1,
            "shadow_pending": 0,
            "errors": [],
        }
        with (
            mock.patch.object(scheduler_module, "JobHistory", return_value=history),
            mock.patch.object(scheduler_module, "SettlementService", return_value=match_service),
            mock.patch.object(scheduler_module, "PredictionLedgerService", return_value=ledger_service),
            mock.patch.object(scheduler_module, "OfficialBetslipService", return_value=betslip_service),
            mock.patch.object(
                scheduler_module,
                "BetslipProposalSnapshotService",
                return_value=shadow_service,
            ),
        ):
            report = scheduler_module.run_manual_settlement(job_id="job-1")

        ledger_service.settle_pending.assert_called_once_with()
        betslip_service.settle_pending.assert_called_once_with()
        shadow_service.settle_pending.assert_called_once_with()
        self.assertEqual(report["ledger_settled_win"], 1)
        self.assertEqual(report["betslips_settled"], 1)
        self.assertIn("ledger_settlement_seconds", report["phase_durations"])
        self.assertIn("betslip_settlement_seconds", report["phase_durations"])
        self.assertEqual(report["shadow_betslips"]["shadow_settled"], 1)
        self.assertIn("shadow_betslip_settlement_seconds", report["phase_durations"])


class TestLastCompletedRun(unittest.TestCase):
    """`_last_completed_run` e' l'unica fonte di verita' per "quando e'
    girato l'ultima volta" un job - isolata da file reali tramite un
    `JobHistory` finto, cosi' i test non toccano mai
    `best_models/jobs_history.jsonl`."""

    def test_filters_to_success_and_failed_and_returns_the_last_one(self):
        class FakeHistory:
            def tail(self, limit, job_type):
                return [
                    {"job_type": job_type, "status": "running"},
                    {"job_type": job_type, "status": "success", "finished_at": "2026-09-09T10:00:00+00:00"},
                    {"job_type": job_type, "status": "failed", "finished_at": "2026-09-09T11:00:00+00:00"},
                ]

        with mock.patch.object(scheduler_module, "JobHistory", FakeHistory):
            result = scheduler_module._last_completed_run("today_update")
        self.assertEqual(result["status"], "failed")

    def test_returns_none_when_no_completed_rows(self):
        class FakeHistory:
            def tail(self, limit, job_type):
                return [{"job_type": job_type, "status": "running"}]

        with mock.patch.object(scheduler_module, "JobHistory", FakeHistory):
            result = scheduler_module._last_completed_run("today_update")
        self.assertIsNone(result)


class TestParseHistoryTimestamp(unittest.TestCase):
    def test_uses_finished_at_when_present(self):
        row = {"finished_at": "2026-09-09T10:00:00+00:00", "timestamp": "2026-09-09T09:00:00+00:00"}
        parsed = scheduler_module._parse_history_timestamp(row)
        self.assertEqual(parsed.hour, 10)

    def test_falls_back_to_timestamp_when_finished_at_missing(self):
        row = {"timestamp": "2026-09-09T09:00:00+00:00"}
        parsed = scheduler_module._parse_history_timestamp(row)
        self.assertEqual(parsed.hour, 9)

    def test_naive_timestamp_assumed_utc(self):
        row = {"finished_at": "2026-09-09T10:00:00"}
        parsed = scheduler_module._parse_history_timestamp(row)
        self.assertEqual(parsed.tzinfo, timezone.utc)


class TestIsJobDue(unittest.TestCase):
    """Logica di self-gating (`_is_job_due`), il cuore del redesign
    "orario editabile senza restart": `resolve_job_schedule` e
    `_last_completed_run` sono mockati per isolare il test dal filesystem,
    `datetime.now()` e' fissato per rendere i confronti deterministici."""

    def setUp(self):
        self.cfg = _cfg()

    def _is_due(self, job_id, schedule, last_run, fixed_now):
        with mock.patch.object(scheduler_module, "resolve_job_schedule", return_value=schedule), \
             mock.patch.object(scheduler_module, "_last_completed_run", return_value=last_run), \
             mock.patch.object(scheduler_module, "datetime", _fixed_datetime_class(fixed_now)):
            return scheduler_module._is_job_due(job_id, self.cfg)

    def test_daily_not_due_before_target_hour_today(self):
        fixed_now = datetime(2026, 9, 9, 10, 0, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        due = self._is_due("ml_training", {"hour": 23, "minute": 0}, last_run=None, fixed_now=fixed_now)
        self.assertFalse(due)

    def test_daily_due_after_target_hour_with_no_previous_run(self):
        fixed_now = datetime(2026, 9, 9, 23, 30, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        due = self._is_due("ml_training", {"hour": 23, "minute": 0}, last_run=None, fixed_now=fixed_now)
        self.assertTrue(due)

    def test_daily_not_due_again_same_local_day(self):
        fixed_now = datetime(2026, 9, 9, 23, 30, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        last_run_local = datetime(2026, 9, 9, 8, 0, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        last_run = {"status": "success", "finished_at": last_run_local.astimezone(timezone.utc).isoformat()}
        due = self._is_due("ml_training", {"hour": 23, "minute": 0}, last_run=last_run, fixed_now=fixed_now)
        self.assertFalse(due)

    def test_daily_due_again_next_local_day(self):
        fixed_now = datetime(2026, 9, 10, 23, 30, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        last_run_local = datetime(2026, 9, 9, 8, 0, tzinfo=scheduler_module._SCHEDULER_TIMEZONE)
        last_run = {"status": "success", "finished_at": last_run_local.astimezone(timezone.utc).isoformat()}
        due = self._is_due("ml_training", {"hour": 23, "minute": 0}, last_run=last_run, fixed_now=fixed_now)
        self.assertTrue(due)

    def test_interval_minutes_not_due_before_elapsed(self):
        fixed_now = datetime(2026, 9, 9, 12, 0, tzinfo=timezone.utc)
        last_run = {"status": "success", "finished_at": (fixed_now - timedelta(minutes=5)).isoformat()}
        due = self._is_due("data_sync_today", {"interval_minutes": 30}, last_run=last_run, fixed_now=fixed_now)
        self.assertFalse(due)

    def test_interval_minutes_due_after_elapsed(self):
        fixed_now = datetime(2026, 9, 9, 12, 0, tzinfo=timezone.utc)
        last_run = {"status": "success", "finished_at": (fixed_now - timedelta(minutes=31)).isoformat()}
        due = self._is_due("data_sync_today", {"interval_minutes": 30}, last_run=last_run, fixed_now=fixed_now)
        self.assertTrue(due)

    def test_interval_seconds_due_with_no_previous_run(self):
        fixed_now = datetime(2026, 9, 9, 12, 0, tzinfo=timezone.utc)
        due = self._is_due("data_sync_live", {"interval_seconds": 90}, last_run=None, fixed_now=fixed_now)
        self.assertTrue(due)

    def test_interval_seconds_not_due_before_elapsed(self):
        fixed_now = datetime(2026, 9, 9, 12, 0, 0, tzinfo=timezone.utc)
        last_run = {"status": "failed", "finished_at": (fixed_now - timedelta(seconds=30)).isoformat()}
        due = self._is_due("data_sync_live", {"interval_seconds": 90}, last_run=last_run, fixed_now=fixed_now)
        self.assertFalse(due)


class TestRunIfDue(unittest.TestCase):
    """`_run_if_due` combina enabled (Impostazioni) + due (`_is_job_due`) -
    entrambi devono essere veri perche' la funzione reale venga chiamata."""

    def setUp(self):
        # Il riallineamento quota legge il bucket: qui non e' l'oggetto del test.
        patcher = mock.patch.object(scheduler_module, "sync_job_settings_with_quota", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_skips_when_disabled_even_if_due(self):
        called = []
        with mock.patch.object(scheduler_module, "is_job_enabled", return_value=False), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due(
                "data_sync_today", lambda: called.append(True) or {"ran": True}, cfg=_cfg()
            )
        self.assertIsNone(result)
        self.assertEqual(called, [])

    def test_skips_when_enabled_but_not_due(self):
        called = []
        with mock.patch.object(scheduler_module, "is_job_enabled", return_value=True), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=False):
            result = scheduler_module._run_if_due(
                "data_sync_today", lambda: called.append(True) or {"ran": True}, cfg=_cfg()
            )
        self.assertIsNone(result)
        self.assertEqual(called, [])

    def test_runs_when_enabled_and_due(self):
        with mock.patch.object(scheduler_module, "is_job_enabled", return_value=True), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_sync_today", lambda: {"ran": True}, cfg=_cfg())
        self.assertEqual(result, {"ran": True})

    def test_passes_through_extra_kwargs_to_target_func(self):
        received = {}

        def fake(days_ahead):
            received["days_ahead"] = days_ahead
            return "done"

        with mock.patch.object(scheduler_module, "is_job_enabled", return_value=True), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_daily_refresh", fake, cfg=_cfg(), days_ahead=7)
        self.assertEqual(received["days_ahead"], 7)
        self.assertEqual(result, "done")


class TestQuotaSyncInScheduler(unittest.TestCase):
    """Lo scheduler riallinea l'auto-pausa per quota esaurita PRIMA di
    valutare un job che chiama API-Sports. Prima succedeva solo aprendo la
    pagina Impostazioni: a quota esaurita gli import continuavano a partire
    e, dopo il reset UTC, i job restavano in pausa finche' qualcuno non
    riapriva quella pagina."""

    def setUp(self):
        scheduler_module._last_quota_sync_monotonic = None
        self.addCleanup(setattr, scheduler_module, "_last_quota_sync_monotonic", None)

    def test_sync_chiamata_prima_del_controllo_enabled_per_job_sensibili(self):
        ordine = []
        with mock.patch.object(
            scheduler_module, "sync_job_settings_with_quota", side_effect=lambda: ordine.append("sync") or True
        ), mock.patch.object(
            scheduler_module, "is_job_enabled", side_effect=lambda job_id: ordine.append("enabled") or False
        ), mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_sync_today", lambda: {"ran": True}, cfg=_cfg())
        self.assertIsNone(result)
        self.assertEqual(ordine, ["sync", "enabled"])

    def test_job_messo_in_pausa_dalla_sync_non_viene_eseguito(self):
        """Scenario completo: la sync rileva quota esaurita e disattiva il
        job; `is_job_enabled`, letto DOPO, lo vede disattivato."""
        stato = {"data_sync_today": True}
        chiamato = []

        def fake_sync():
            stato["data_sync_today"] = False
            return True

        with mock.patch.object(scheduler_module, "sync_job_settings_with_quota", side_effect=fake_sync), \
             mock.patch.object(scheduler_module, "is_job_enabled", side_effect=lambda job_id: stato[job_id]), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due(
                "data_sync_today", lambda: chiamato.append(True) or {"ran": True}, cfg=_cfg()
            )
        self.assertIsNone(result)
        self.assertEqual(chiamato, [])

    def test_job_ripristinato_dalla_sync_dopo_il_reset_riparte(self):
        stato = {"data_sync_today": False}

        def fake_sync():
            stato["data_sync_today"] = True
            return False

        with mock.patch.object(scheduler_module, "sync_job_settings_with_quota", side_effect=fake_sync), \
             mock.patch.object(scheduler_module, "is_job_enabled", side_effect=lambda job_id: stato[job_id]), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_sync_today", lambda: {"ran": True}, cfg=_cfg())
        self.assertEqual(result, {"ran": True})

    def test_job_non_sensibili_alla_quota_non_innescano_la_sync(self):
        self.assertNotIn("data_settlement", scheduler_module.QUOTA_SENSITIVE_JOB_IDS)
        with mock.patch.object(scheduler_module, "sync_job_settings_with_quota") as sync, \
             mock.patch.object(scheduler_module, "is_job_enabled", return_value=True), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_settlement", lambda: {"ran": True}, cfg=_cfg())
        sync.assert_not_called()
        self.assertEqual(result, {"ran": True})

    def test_sync_limitata_a_una_volta_per_intervallo(self):
        orologio = [100.0]
        with mock.patch.object(scheduler_module.time, "monotonic", side_effect=lambda: orologio[0]), \
             mock.patch.object(scheduler_module, "sync_job_settings_with_quota") as sync, \
             mock.patch.object(scheduler_module, "is_job_enabled", return_value=False):
            scheduler_module._run_if_due("data_sync_today", lambda: None, cfg=_cfg())
            scheduler_module._run_if_due("data_future_sync", lambda: None, cfg=_cfg())
            self.assertEqual(sync.call_count, 1)
            orologio[0] += scheduler_module._QUOTA_SYNC_MIN_INTERVAL_SECONDS + 1
            scheduler_module._run_if_due("data_sync_today", lambda: None, cfg=_cfg())
            self.assertEqual(sync.call_count, 2)

    def test_errore_nella_sync_non_ferma_il_job(self):
        with mock.patch.object(
            scheduler_module, "sync_job_settings_with_quota", side_effect=RuntimeError("bucket giu'")
        ), mock.patch.object(scheduler_module, "is_job_enabled", return_value=True), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            result = scheduler_module._run_if_due("data_sync_today", lambda: {"ran": True}, cfg=_cfg())
        self.assertEqual(result, {"ran": True})

    def test_job_dello_stesso_tick_aspetta_la_sync_in_corso(self):
        """I job dello stesso heartbeat girano su thread diversi. Il secondo
        job sensibile non deve leggere `is_job_enabled` mentre la sync del
        primo e' ancora in corso (limitata a una per minuto, prima veniva
        semplicemente SALTATA): altrimenti partirebbe con lo stato pre-pausa."""
        import threading

        sync_iniziata = threading.Event()
        lascia_finire = threading.Event()
        stato = {"data_sync_today": True, "data_future_sync": True}
        eseguiti = []
        letture_prima_della_fine_sync = []

        def fake_sync():
            sync_iniziata.set()
            self.assertTrue(lascia_finire.wait(timeout=5))
            for job_id in stato:
                stato[job_id] = False
            return True

        def fake_enabled(job_id):
            if not lascia_finire.is_set():
                letture_prima_della_fine_sync.append(job_id)
            return stato[job_id]

        def run(job_id):
            scheduler_module._run_if_due(job_id, lambda: eseguiti.append(job_id), cfg=_cfg())

        with mock.patch.object(scheduler_module, "sync_job_settings_with_quota", side_effect=fake_sync) as sync, \
             mock.patch.object(scheduler_module, "is_job_enabled", side_effect=fake_enabled), \
             mock.patch.object(scheduler_module, "_is_job_due", return_value=True):
            primo = threading.Thread(target=run, args=("data_sync_today",))
            primo.start()
            self.assertTrue(sync_iniziata.wait(timeout=5))
            secondo = threading.Thread(target=run, args=("data_future_sync",))
            secondo.start()
            secondo.join(timeout=0.3)
            # Il secondo job e' fermo in attesa della sync del primo.
            self.assertTrue(secondo.is_alive())
            lascia_finire.set()
            primo.join(timeout=5)
            secondo.join(timeout=5)

        self.assertEqual(sync.call_count, 1)
        self.assertEqual(letture_prima_della_fine_sync, [])
        self.assertEqual(eseguiti, [])


class TestSingleFixtureRefreshEQuota(unittest.TestCase):
    """`run_single_fixture_refresh` (aggiornamento puntuale di una partita):
    non passa da `_run_if_due`, quindi l'auto-pausa per quota non lo tocca. A
    quota esaurita `download_import_matches` non solleva: l'esito va dichiarato
    in chiaro, e le fasi locali devono girare lo stesso."""

    def _run(self, import_report, *, lock=_no_lock):
        sessione = mock.MagicMock()
        riga = mock.Mock(current_league=135, season=2026, date_match="2026-11-15T19:45:00+00:00")
        sessione.__enter__.return_value.query.return_value.filter.return_value.first.return_value = riga
        chiamate = {"import": [], "sync": 0}

        def fake_import(**kwargs):
            chiamate["import"].append(kwargs)
            return import_report

        def conta_sync(*_a, **_k):
            chiamate["sync"] += 1
            return False

        with mock.patch("src.repository.base.repository_db.SessionLocal", return_value=sessione), \
             mock.patch.object(scheduler_module, "job_lock", lock), \
             mock.patch.object(scheduler_module, "download_import_matches", side_effect=fake_import), \
             mock.patch.object(scheduler_module, "sync_job_settings_with_quota", side_effect=conta_sync), \
             mock.patch.object(scheduler_module, "PredictionLedgerService") as ledger, \
             mock.patch.object(scheduler_module, "OfficialBetslipService") as betslip, \
             mock.patch.object(scheduler_module, "BetslipProposalSnapshotService") as shadow, \
             mock.patch("src.api.dashboard_service.DashboardService") as dashboard, \
             mock.patch.object(scheduler_module, "run_scorer_predictions", return_value={"ok": True}), \
             mock.patch.object(scheduler_module, "run_player_cards_predictions", return_value={"ok": True}):
            ledger.return_value.settle_pending.return_value = {"ledger_settled": 2}
            betslip.return_value.settle_pending.return_value = {"betslips_settled": 1}
            shadow.return_value.settle_pending.return_value = {"settled": 0}
            dashboard.return_value.recompute_predictions.return_value = {"found": True, "predictions": {"h2h": {}}}
            result = scheduler_module.run_single_fixture_refresh(1234)
        return result, chiamate, ledger, dashboard

    def test_import_riuscito_dichiara_provider_ok(self):
        result, chiamate, _, _ = self._run({"fixtures_seen": 1, "updated": 1, "quota_exceeded": False, "failed_leagues": 0})
        self.assertTrue(result["found"])
        self.assertEqual(result["provider_status"], "ok")
        self.assertEqual(result["errors"], {})
        self.assertEqual(chiamate["import"][0]["only_fixture_ids"], [1234])
        self.assertEqual(chiamate["import"][0]["leagues"], [135])
        # L'azione esplicita non passa dal riallineamento quota dello scheduler.
        self.assertEqual(chiamate["sync"], 0)

    def test_quota_esaurita_dichiarata_in_chiaro_e_fasi_locali_eseguite(self):
        report = {
            "fixtures_seen": 0,
            "updated": 0,
            "quota_exceeded": True,
            "failed_leagues": 0,
            "errors": [{"fixture_id": None, "error": "API-Sports quota esaurita (season=2026, league=135)"}],
        }
        result, _, ledger, dashboard = self._run(report)
        self.assertTrue(result["found"])
        self.assertEqual(result["provider_status"], "quota_exhausted")
        self.assertIn("quota giornaliera esaurita", result["errors"]["import"])
        # Il report originale dell'import resta invariato (campi solo aggiunti).
        self.assertEqual(result["import"], report)
        # Settlement e ricalcolo predizioni girano comunque sui dati gia' a DB.
        ledger.return_value.settle_pending.assert_called_once()
        dashboard.return_value.recompute_predictions.assert_called_once_with(fixture_id=1234)
        self.assertEqual(result["settlement"]["ledger_settled"], 2)

    def test_provider_non_disponibile_dichiarato_in_chiaro(self):
        result, _, _, _ = self._run({"fixtures_seen": 0, "quota_exceeded": False, "failed_leagues": 1})
        self.assertEqual(result["provider_status"], "unavailable")
        self.assertIn("non disponibile", result["errors"]["import"])

    def test_lock_occupato_resta_skipped_busy(self):
        @contextlib.contextmanager
        def occupato(*_a, **_k):
            yield False

        result, chiamate, _, _ = self._run({"quota_exceeded": False}, lock=occupato)
        self.assertTrue(result["skipped_busy"])
        self.assertEqual(chiamate["import"], [])

    def test_esito_import_da_report_non_dizionario_e_ok(self):
        self.assertEqual(scheduler_module.provider_import_status(None), ("ok", None))


if __name__ == "__main__":
    unittest.main()
