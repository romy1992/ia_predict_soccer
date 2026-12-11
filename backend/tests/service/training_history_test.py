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
