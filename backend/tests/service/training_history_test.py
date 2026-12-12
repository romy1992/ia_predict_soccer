"""Storico addestramenti: contesto del training, ricette del retrain di produzione, tabella `model_training_run`."""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.service_ia.training import production_recipes as pr
from src.service_ia.training import training_context as tc
from src.service_ia.training.training_history import (
    ModelTrainingRun,
    build_record,
    list_history,
    sync_training_history,
)

# --- contesto del training -------------------------------------------------------------------------


def _frame():
    return pd.DataFrame({
        "season": [2019, 2019, 2020, 2026],
        "league": [135, 39, 135, 140],
        "prediction_at": ["2019-08-20T18:00:00Z", "2019-09-01T15:00:00Z", "2020-10-01T18:00:00Z", "2026-11-30T20:00:00Z"],
    })


def test_record_frame_outside_a_run_is_a_no_op():
    assert tc.record_frame(_frame()) is None
    assert set(tc.current()) == {"source"}


def test_training_run_records_seasons_rows_and_dates(monkeypatch):
    monkeypatch.delenv("RAILWAY_ENVIRONMENT_ID", raising=False)
    monkeypatch.delenv("RAILWAY_PROJECT_ID", raising=False)
    with tc.training_run(recipe={"trainer": "x"}, seasons=[2026, 2019], job_id="j1") as context:
        tc.record_frame(_frame())
        snapshot = tc.current()
    assert context["source"] == "locale"
    assert snapshot["seasons_requested"] == [2019, 2026]
    data = snapshot["data"]
    assert data["rows"] == 4
    assert data["rows_by_season"] == {"2019": 2, "2020": 1, "2026": 1}
    assert data["seasons"] == [2019, 2020, 2026]
    assert data["leagues"] == [39, 135, 140]
    assert data["date_from"].startswith("2019-08-20") and data["date_to"].startswith("2026-11-30")
    assert tc.current() == {"source": "locale"}  # contesto chiuso


def test_source_is_produzione_inside_railway(monkeypatch):
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "x")
    assert tc.detect_source() == "produzione"


# --- ricette del retrain di produzione -------------------------------------------------------------


def test_default_training_seasons_start_in_2019(monkeypatch):
    import datetime as dt

    monkeypatch.delenv("TRAINING_SEASONS", raising=False)
    assert pr.default_training_seasons(dt.date(2026, 12, 11)) == list(range(2019, 2027))
    monkeypatch.setenv("TRAINING_SEASONS", "2024,2025")
    assert pr.default_training_seasons() == [2024, 2025]


def test_recipes_match_the_local_training():
    recipes = pr.RECIPES
    assert recipes["h2h"].kwargs["feature_set"] == "from_1x2_logit_v1"
    assert recipes["dc"].kwargs["feature_set"] == "from_1x2_logit_v1"
    for market in ("goal_no_goal", "under_over_1_5", "under_over_2_5", "under_over_3_5"):
        assert recipes[market].kwargs["feature_set"] == "goal_dist_v1"
    for market in ("corners_line_8_5", "corners_line_9_5", "corners_line_10_5", "corners_line_11_5"):
        assert recipes[market].kwargs["feature_set"] == "corners_dist_v1"
    assert recipes["1x2"].trainer == "train_market_1x2"
    assert recipes["1x2"].kwargs == {"only_models": ("market_logit",), "calibrate": False}
    assert recipes["multigol"] is recipes["risultato_esatto"]


class _FakeRegistry:
    def __init__(self, production: dict[str, str], gate_passes: dict[str, bool]):
        self.production = production
        self.gate_passes = gate_passes
        self.runs: dict[str, dict] = {}
        self.promotions: list[tuple[str, str]] = []

    def list_markets(self):
        return sorted(self.production)

    def get_production(self, market):
        path = self.production.get(market)
        return {"model_path": path} if path else None

    def add_run(self, market):
        import datetime as dt

        run = {"run_id": f"{market}_new", "market": market, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
               "metrics": {"same_fold_gate": {"passed": self.gate_passes.get(market, True), "reasons": []}}}
        self.runs[market] = run

    def get_latest(self, market=None):
        return self.runs.get(market)

    def promote_with_policy(self, run_id, to_stage, policy, reason, actor):
        market = run_id.rsplit("_new", 1)[0]
        allowed = self.gate_passes.get(market, True)
        if allowed:
            self.promotions.append((run_id, actor))
        return {"promoted": allowed, "evaluation": {"blocking_reasons": [] if allowed else ["peggiore sugli stessi fold"]}}


def test_retrain_markets_trains_each_recipe_once_and_promotes_only_through_the_gate(monkeypatch):
    registry = _FakeRegistry(
        production={"h2h": "best_models/h2h.pkl", "multigol": "m.pkl", "risultato_esatto": "r.pkl",
                    "cards": "best_models/archivio/cards.pkl", "mercato_ignoto": "x.pkl"},
        gate_passes={"h2h": True, "multigol": True, "risultato_esatto": False},
    )
    calls = []

    def fake_trainer(name):
        def run(seasons, save_model, **kwargs):
            calls.append((name, tuple(seasons), kwargs.get("market")))
            tc.record_frame(_frame())
            for market in (["multigol", "risultato_esatto"] if name == "train_derived_markets" else [kwargs["market"]]):
                registry.add_run(market)
            return {"status": "trained"}
        return run

    monkeypatch.setattr(pr, "_trainer", fake_trainer)
    monkeypatch.setattr(pr, "markets_to_retrain", lambda reg: (
        ["h2h", "multigol", "risultato_esatto"],
        [{"market": "mercato_ignoto", "status": "skipped_no_recipe", "reason": "nessuna ricetta"}],
    ))
    out = pr.retrain_markets(seasons=[2019, 2026], registry=registry, job_id="j1")

    assert [c[0] for c in calls] == ["train_market", "train_derived_markets"]  # derivati addestrati una volta
    assert all(c[1] == (2019, 2026) for c in calls)
    by_market = {r["market"]: r for r in out["results"]}
    assert by_market["h2h"]["promoted"] is True
    assert by_market["multigol"]["promoted"] is True
    assert by_market["risultato_esatto"]["promoted"] is False
    assert by_market["risultato_esatto"]["promotion_reasons"] == ["peggiore sugli stessi fold"]
    assert by_market["h2h"]["data"]["rows_by_season"] == {"2019": 2, "2020": 1, "2026": 1}
    assert out["skipped"][0]["market"] == "mercato_ignoto"
    assert {actor for _, actor in registry.promotions} == {"retrain_automatico"}


def test_markets_to_retrain_skips_archived_and_reports_markets_without_recipe(monkeypatch):
    import src.service_ia.training.train_multi_market as tmm

    monkeypatch.setattr(tmm, "BOOTSTRAP_MARKETS", [])
    registry = _FakeRegistry(
        production={"h2h": "best_models/h2h.pkl", "cards": "best_models/archivio/cards.pkl", "mercato_ignoto": "x.pkl"},
        gate_passes={},
    )
    with_recipe, without = pr.markets_to_retrain(registry)
    assert with_recipe == ["h2h"]
    assert [item["market"] for item in without] == ["mercato_ignoto"]


# --- tabella storico ----------------------------------------------------------------------------------


def _run(run_id, market, **extra_fields):
    run = {
        "run_id": run_id, "market": market, "created_at": "2026-12-08T22:46:32+00:00", "model_name": "market_logit",
        "model_path": f"best_models/{market}.pkl", "git_sha": "98509dc", "feature_names": ["a", "b"],
        "params": {"C": 1.0}, "metrics": {"log_loss": 0.6, "same_fold_gate": {"passed": True}},
        "extra": {"feature_set": "from_1x2_logit_v1"}, "stage": "candidate", "current_stage": "candidate",
        "promotion_history": [],
    }
    run.update(extra_fields)
    return run


def test_build_record_uses_the_training_context():
    run = _run("h2h_1", "h2h", extra={"feature_set": "from_1x2_logit_v1", "training": {
        "source": "produzione", "recipe": {"trainer": "train_market"}, "seasons_requested": [2019, 2026], "job_id": "j9",
        "data": {"rows": 3, "rows_by_season": {"2019": 2, "2026": 1}, "seasons": [2019, 2026], "leagues": [135],
                 "date_from": "2019-08-20T18:00:00+00:00", "date_to": "2026-11-30T20:00:00+00:00"}}})
    record = build_record(run)
    assert record["source"] == "produzione"
    assert record["seasons"] == [2019, 2026] and record["rows"] == 3
    assert record["rows_by_season"] == {"2019": 2, "2026": 1}
    assert record["job_id"] == "j9" and record["n_features"] == 2
    assert record["feature_set"] == "from_1x2_logit_v1"
    assert record["gate"] == {"passed": True}
    assert record["data_note"] is None
    assert record["log_loss"] == 0.6 and record["in_production"] is False


def test_main_metrics_fall_back_to_the_same_fold_candidate():
    from src.service_ia.training.training_history import main_metrics

    pooled = {"same_fold_gate": {"candidate": {"pooled": {"log_loss": 0.65, "brier": 0.22, "ece": 0.01, "auc": 0.6}}}}
    assert main_metrics(pooled) == {"log_loss": 0.65, "brier": 0.22, "ece": 0.01, "auc": 0.6, "selection_score": None}
    derived = {"same_fold_gate": {"candidate": {"log_loss": 2.9, "brier": 0.9}}}
    assert main_metrics(derived)["log_loss"] == 2.9
    one_x_two = {"selection_score": 0.605, "post_log_loss": None, "log_loss": 0.99}
    assert main_metrics(one_x_two)["selection_score"] == 0.605 and main_metrics(one_x_two)["log_loss"] == 0.99


def test_build_record_reconstructs_old_local_runs_from_the_promotion_actor():
    run = _run("h2h_old", "h2h", metrics={"rows": 16759}, current_stage="production", promotion_history=[
        {"changed_at": "2026-12-09T08:00:00+00:00", "from_stage": "candidate", "to_stage": "production",
         "actor": "locale:notte-20261208", "reason": "Gate in produzione"}])
    record = build_record(run)
    assert record["source"] == "locale"
    assert record["seasons"] == list(range(2019, 2027))
    assert record["rows"] == 16759 and record["stage"] == "production"
    assert record["in_production"] is True and record["promoted_at"].isoformat().startswith("2026-12-09T08:00")
    assert "locale:notte-20261208" in record["data_note"]
    assert record["promotions"][0]["actor"] == "locale:notte-20261208"


class _TailRegistry:
    def __init__(self, runs):
        self.runs = runs

    def tail(self, limit=100, market=None):
        return self.runs


def test_sync_is_idempotent_and_updates_the_stage():
    engine = create_engine("sqlite://")
    ModelTrainingRun.metadata.create_all(engine, tables=[ModelTrainingRun.__table__])
    runs = [_run("h2h_2", "h2h", created_at="2026-12-10T10:00:00+00:00"), _run("h2h_1", "h2h"), _run("dc_1", "dc")]
    with Session(engine) as session:
        assert sync_training_history(session=session, registry=_TailRegistry(runs))["inserted"] == 3
        assert session.get(ModelTrainingRun, "h2h_1").version == 1
        assert session.get(ModelTrainingRun, "h2h_2").version == 2
        runs[1]["current_stage"] = "production"
        result = sync_training_history(session=session, registry=_TailRegistry(runs))
        assert result["inserted"] == 0 and result["updated"] >= 1
        assert session.get(ModelTrainingRun, "h2h_1").stage == "production"
        assert session.get(ModelTrainingRun, "h2h_1").in_production is True
        page = list_history(session, market="h2h")
        assert [item["run_id"] for item in page["items"]] == ["h2h_2", "h2h_1"]  # piu' recente prima
        assert [item["run_id"] for item in list_history(session, in_production=True)["items"]] == ["h2h_1"]
        assert "feature_names" not in page["items"][0]
        assert list_history(session, with_features=True)["items"][0]["feature_names"] == ["a", "b"]


@pytest.mark.parametrize("kind", ["multigol", "exact_score"])
def test_derived_gate_compares_with_the_production_on_the_same_folds(monkeypatch, kind):
    from src.ml.markets.goal_model import derived_markets as dm

    def evaluation(ll):
        line = {"modello": {"log_loss": ll, "brier": 0.2, "ece": 0.01}, "ha_senso": True}
        return {"multigol": {"1-2": line, "1-3": line},
                "risultato_esatto": {"modello": {"log_loss": ll * 4, "brier": 0.8}, "ha_senso": True}}

    class _Goal:
        def get_params(self):
            return {"alpha": 1}

    monkeypatch.setattr(dm, "_production_goal_model", lambda market: ("prod_1", _Goal(), None))
    monkeypatch.setattr(dm, "clone", lambda est: est)
    monkeypatch.setattr(dm, "evaluate_derived_markets", lambda frame, splits, model: evaluation(0.66))

    gate = dm.derived_same_fold_gate("m", kind, pd.DataFrame(), [], evaluation(0.66))
    assert gate["passed"] is True and gate["production_run_id"] == "prod_1"

    worse = dm.derived_same_fold_gate("m", kind, pd.DataFrame(), [], evaluation(0.70))
    assert worse["passed"] is False
    assert any("log loss" in reason for reason in worse["reasons"])

    monkeypatch.setattr(dm, "_production_goal_model", lambda market: (None, None, "nessun modello in produzione"))
    missing = dm.derived_same_fold_gate("m", kind, pd.DataFrame(), [], evaluation(0.66))
    assert missing["passed"] is None and missing["reasons"] == ["nessun modello in produzione"]


def test_inside_a_training_run_model_files_are_never_overwritten(monkeypatch):
    import src.service_ia.training.train_multi_market as tmm
    from src.ml.markets import market_1x2

    class _EmptyRegistry:
        def tail(self, limit=1000, market=None):
            return []

    monkeypatch.setattr("src.service_ia.training.model_registry.ModelRegistry", lambda *a, **k: _EmptyRegistry())
    assert tmm._model_key_protected("h2h", "h2h", "h2h_champion", "from_1x2_logit_v1") is False
    assert market_1x2._model_key_for_save(_EmptyRegistry()) == "best_models/1x2_champion.pkl"
    with tc.training_run(seasons=[2026]):
        assert tmm._model_key_protected("h2h", "h2h", "h2h_champion", "from_1x2_logit_v1") is True
        assert market_1x2._model_key_for_save(_EmptyRegistry()).startswith("best_models/1x2_champion_")


def test_production_check_detects_missing_changed_and_valid_model_files(monkeypatch):
    import hashlib

    from sklearn.dummy import DummyClassifier

    from src.service_ia.training import model_integrity as mi
    from src.storage import bucket_store

    bucket_store.put_joblib("best_models/h2h/h2h_champion_1.pkl", DummyClassifier().fit([[0], [1]], [0, 1]))
    raw = bucket_store.get_bytes("best_models/h2h/h2h_champion_1.pkl")
    good = {"market": "h2h", "run_id": "h2h_1", "model_path": "best_models/h2h/h2h_champion_1.pkl",
            "model_sha256": hashlib.sha256(raw).hexdigest()}
    assert mi.verify_run(good)["ok"] is True
    assert mi.verify_run({**good, "model_sha256": "0" * 64})["problem"].startswith("il file sul bucket non e'")
    assert mi.verify_run({**good, "model_path": "best_models/h2h/assente.pkl"})["ok"] is False

    class _Reg:
        def list_markets(self):
            return ["h2h", "dc"]

        def get_production(self, market):
            return good if market == "h2h" else None

    report = mi.verify_production_models(registry=_Reg())
    assert report == {**report, "ok": True, "checked": 1, "problems": 0}


# --- modelli giocatore (marcatori, cartellini): registri a parte -----------------------------------------


def test_player_registries_are_the_ones_the_models_use():
    from src.service_ia.player_cards import model_store as cards
    from src.service_ia.scorer import model_store as scorer
    from src.service_ia.training.model_registry import PLAYER_REGISTRY_DIRS

    assert set(PLAYER_REGISTRY_DIRS) == {scorer.REGISTRY_DIR, cards.REGISTRY_DIR}


def test_summarize_frame_reads_the_dates_of_player_datasets():
    frame = pd.DataFrame({"season": [2024, 2025], "league": [135, 2],
                          "match_date": pd.to_datetime(["2024-09-01", "2025-05-30"], utc=True)})
    summary = tc.summarize_frame(frame)
    assert summary["rows_by_season"] == {"2024": 1, "2025": 1}
    assert summary["date_from"].startswith("2024-09-01") and summary["date_to"].startswith("2025-05-30")


def test_sync_reads_every_registry_and_records_the_baseline_gate(monkeypatch):
    main = _TailRegistry([_run("h2h_1", "h2h")])
    scorer_metrics = {"log_loss": 0.30, "baseline_log_loss": 0.32, "ece": 0.01, "rows": 250_000,
                      "groups": {"top5": {"log_loss": 0.3}}, "by_role": {"F": {"n": 10}}}
    scorer = _TailRegistry([_run("scorer_2", "player_anytime_goalscorer", metrics=scorer_metrics,
                                 created_at="2026-12-10T10:00:00+00:00"),
                            _run("scorer_1", "player_anytime_goalscorer", metrics=scorer_metrics)])
    cards = _TailRegistry([_run("cards_1", "player_yellow_card")])
    monkeypatch.setattr("src.service_ia.training.model_registry.all_registries", lambda: [main, scorer, cards])
    engine = create_engine("sqlite://")
    ModelTrainingRun.metadata.create_all(engine, tables=[ModelTrainingRun.__table__])
    with Session(engine) as session:
        assert sync_training_history(session=session)["inserted"] == 4
        row = session.get(ModelTrainingRun, "scorer_2")
        assert row.version == 2 and row.rows == 250_000 and row.log_loss == 0.30
        assert row.gate["baseline_log_loss"] == 0.32 and row.gate["groups"] == {"top5": {"log_loss": 0.3}}
        assert session.get(ModelTrainingRun, "cards_1").version == 1


def test_production_check_loads_player_bundles_and_reads_every_registry(monkeypatch):
    import hashlib

    from sklearn.dummy import DummyClassifier

    from src.service_ia.training import model_integrity as mi
    from src.storage import bucket_store

    key = "best_models/player_anytime_scorer/v202612110400.joblib"
    bucket_store.put_joblib(key, {"model": DummyClassifier().fit([[0], [1]], [0, 1]), "feature_columns": ["a"]})
    good = {"market": "player_anytime_goalscorer", "run_id": "s_1", "model_path": key,
            "model_sha256": hashlib.sha256(bucket_store.get_bytes(key)).hexdigest()}
    assert mi.verify_run(good)["ok"] is True
    bucket_store.put_joblib("best_models/player_anytime_scorer/vuoto.joblib", {"feature_columns": ["a"]})
    assert mi.verify_run({**good, "model_path": "best_models/player_anytime_scorer/vuoto.joblib",
                          "model_sha256": None})["ok"] is False

    class _Reg:
        def __init__(self, run):
            self.run = run

        def list_markets(self):
            return [self.run["market"]]

        def get_production(self, market):
            return self.run

    monkeypatch.setattr("src.service_ia.training.model_registry.all_registries", lambda: [_Reg(good), _Reg(good)])
    assert mi.verify_production_models()["checked"] == 2


def test_player_model_training_records_data_checks_bucket_and_syncs_history(monkeypatch):
    import types

    from src.jobs import scheduler

    seen = {}

    def train_candidate(dataset):
        seen["training"] = tc.current()
        return {"run_id": "s_1", "metrics": {}}

    store = types.SimpleNamespace(
        __name__="src.service_ia.scorer.model_store", MARKET="player_anytime_goalscorer",
        FAMILIES=("logreg", "hgb"), HOLDOUT_FRACTION=0.2, registry=lambda: "registro_marcatori",
        train_candidate=train_candidate, auto_promote=lambda run: {"promoted": True, "reasons": []},
    )
    calls = {}
    monkeypatch.setattr("src.service_ia.training.model_integrity.verify_production_models",
                        lambda registry, markets: calls.setdefault("verify", (registry, markets)) and {"ok": True})
    monkeypatch.setattr("src.service_ia.training.training_history.sync_training_history",
                        lambda: {"inserted": 1})
    dataset = pd.DataFrame({"season": [2025, 2026], "league": [135, 135],
                            "match_date": pd.to_datetime(["2025-09-01", "2026-11-30"], utc=True)})
    run, promotion, checks = scheduler._train_player_model(store, dataset, "job-1")
    assert run["run_id"] == "s_1" and promotion["promoted"] is True
    assert seen["training"]["job_id"] == "job-1"
    assert seen["training"]["data"]["rows_by_season"] == {"2025": 1, "2026": 1}
    assert seen["training"]["recipe"]["famiglie"] == ["logreg", "hgb"]
    assert calls["verify"] == ("registro_marcatori", ["player_anytime_goalscorer"])
    assert checks == {"bucket_check": {"ok": True}, "training_history": {"inserted": 1}}


# --- rapporto dei modelli in produzione nei log ----------------------------------------------------------


def _gate(before, after):
    return {"production_run_id": "h2h_old", "passed": True,
            "production": {"pooled": dict(zip(("log_loss", "brier", "ece"), before))},
            "candidate": {"pooled": dict(zip(("log_loss", "brier", "ece"), after))}}


def test_report_compares_each_production_model_with_the_one_it_replaced():
    from src.service_ia.training import production_report as rep

    run = _run("h2h_new", "h2h", current_stage="production",
               metrics={"log_loss": 0.58, "same_fold_gate": _gate((0.5815, 0.201, 0.013), (0.5812, 0.2009, 0.012))},
               promotion_history=[{"changed_at": "2026-12-11T16:59:52+00:00", "to_stage": "production",
                                   "actor": "retrain_automatico"}])
    item = rep.market_item(run, has_recipe=True)
    assert item["vs_replaced"]["better_or_equal"] is True
    assert item["vs_replaced"]["metrics"]["log_loss"] == (0.5815, 0.5812)
    line = rep.format_item(item)
    assert "stessi fold vs h2h_old: LL 0.5815->0.5812" in line and "(uguale o migliore)" in line
    assert "da retrain_automatico" in line

    worse = rep.market_item({**run, "metrics": {"same_fold_gate": _gate((0.58, 0.2, 0.01), (0.5803, 0.2, 0.01))}})
    assert worse["vs_replaced"]["better_or_equal"] is False
    assert "(entro la tolleranza)" in rep.format_item(worse)


def test_report_lists_player_models_markets_without_recipe_and_last_player_jobs():
    from src.service_ia.training import production_report as rep

    class _Reg:
        def __init__(self, runs):
            self.runs = runs

        def list_markets(self):
            return list(self.runs)

        def get_production(self, market):
            return self.runs[market]

    class _History:
        def tail(self, limit=20, job_type=None):
            if job_type != "scorer_training":
                return []
            return [{"status": "success", "finished_at": "2026-12-11T17:20:30+00:00",
                     "summary": {"run_id": "s_2", "promoted": False,
                                 "not_promoted_reasons": ["policy di promozione: non supera il confronto"]}},
                    {"status": "success", "finished_at": "2026-12-10T08:20:00+00:00", "summary": {"promoted": True}}]

    main = _Reg({"cards_line_4_5": _run("c_1", "cards_line_4_5", metrics={"log_loss": 0.6})})
    scorer = _Reg({"player_anytime_goalscorer": _run("s_1", "player_anytime_goalscorer",
                                                     metrics={"log_loss": 0.30, "baseline_log_loss": 0.32})})
    report = rep.build_report(registries=[main, scorer], history=_History())
    lines = [rep.format_item(item) for item in report["items"]]
    assert "SENZA ricetta di retrain" in lines[0]
    assert "vs media storica: LL 0.3200->0.3000" in lines[1] and "SENZA ricetta" not in lines[1]
    assert report["player_jobs"] == [{"job_type": "scorer_training", "finished_at": "2026-12-11T17:20:30+00:00",
                                      "status": "success", "run_id": "s_2", "promoted": False,
                                      "reasons": ["policy di promozione: non supera il confronto"], "error": None}]


def test_log_production_report_never_raises(monkeypatch, caplog):
    from src.service_ia.training import production_report as rep

    monkeypatch.setattr(rep, "build_report", lambda: (_ for _ in ()).throw(RuntimeError("bucket giu'")))
    assert rep.log_production_report("test") is None


def test_main_metrics_read_the_1x2_out_of_fold_metrics():
    from src.service_ia.training.training_history import main_metrics

    metrics = main_metrics({"selection_score": 0.6, "oof_log_loss": 0.97, "oof_brier": 0.57, "oof_ece": 0.02})
    assert metrics == {"log_loss": 0.97, "brier": 0.57, "ece": 0.02, "auc": None, "selection_score": 0.6}


def test_report_shows_the_selection_score_when_there_is_no_same_fold_gate():
    from src.service_ia.training import production_report as rep

    item = rep.market_item(_run("1x2_1", "1x2", metrics={"selection_score": 0.61234}))
    assert "punteggio di selezione 0.6123 (promosso solo se >= al sostituito)" in rep.format_item(item)


def test_report_shows_the_metrics_card_summary():
    from src.service_ia.training import production_report as rep

    card = {"status": "ok", "sample_size": 100,
            "probability": {"log_loss": 0.6, "brier": 0.2, "ece": 0.02, "auc": 0.7},
            "classification": {"positive_rate": 0.4, "thresholds": {"standard": {
                "accuracy": 0.66, "class1": {"precision": 0.6, "recall": 0.5}, "class0": {"precision": 0.7, "recall": 0.8}}}},
            "base_rate": {"log_loss": 0.67}, "market": {"bookmaker_no_vig": {"log_loss": 0.59}, "model": {"log_loss": 0.6}},
            "bets": {"value_edge_5pct": {"bets": 40, "roi": -0.03, "roi_ci95": [-0.1, 0.04]}}}
    gate = {"passed": True, "production_run_id": "p_1", "metrics_card": card,
            "candidate": {"pooled": {"log_loss": 0.6, "brier": 0.2, "ece": 0.02}},
            "production": {"pooled": {"log_loss": 0.61, "brier": 0.21, "ece": 0.02}}}
    line = rep.format_item(rep.market_item(_run("r_1", "under_over_2_5", metrics={"same_fold_gate": gate}), has_recipe=True))
    assert "acc 66.0% (sempre la classe piu' frequente 60.0%)" in line
    assert "LL bookmaker 0.5900 vs modello 0.6000" in line
    assert "value bet 5%: 40 giocate ROI -3.0% [-10.0%; 4.0%]" in line

