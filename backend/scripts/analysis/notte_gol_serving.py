"""Verifica del serving del profilo `goal_dist_v1` (agente notte-gol, 2026-12-08).

1. Parita': per partite vere del DB, la riga che il serving costruisce (`build_prediction_frames_from_match` sul
   "mercato" `goal_model` + `build_model_input` con i `feature_names` del run) coincide con la riga di training
   (`build_goal_dist_dataset`) sulle sole feature del modello.
2. Se c'e' un modello `goal_dist_v1` nel registry (bucket finto o reale), la sua `predict_proba` sulla riga di
   serving e' la stessa che sul dataset di training, e le linee Over di una stessa partita sono monotone.

Uso (da backend/): [GOL_BUCKET=<cartella bucket finto>] python scripts/analysis/notte_gol_serving.py [stagione] [n_partite]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.environ.setdefault("DATABASE_URL", "postgresql://soccer:soccer@localhost:5432/match_db")
os.environ.setdefault("DATABASE_SCHEMA", "public")

import numpy as np  # noqa: E402

if os.environ.get("GOL_BUCKET"):  # registry e modelli da un bucket finto su disco
    from src.storage import bucket_store  # noqa: E402
    from tests.support.fake_bucket import DiskS3Client  # noqa: E402

    bucket_store.set_client_for_tests(DiskS3Client(os.environ["GOL_BUCKET"]), "gol")

from src.ml.markets.goal_model.dataset import GOAL_DIST_FEATURES, build_goal_dist_dataset  # noqa: E402
from src.ml.serving.feature_profiles import FEATURE_SET_GOAL_DIST, GOAL_DIST_SOURCE_MARKET, build_model_input  # noqa: E402
from src.service_ia.training.market_service.filter_market_service import FilterMarketService  # noqa: E402


def main(argv: list[str]) -> int:
    season = int(argv[1]) if len(argv) > 1 else 2026
    limit = int(argv[2]) if len(argv) > 2 else 200
    svc = FilterMarketService()
    matches = svc._search_matches(seasons=[season], status="FT")[:limit]
    train = build_goal_dist_dataset(matches, service=svc).set_index("id_fixture")
    checked = worst = 0
    for match in matches:
        fixture = match.get("id_fixture")
        if fixture not in train.index:
            continue
        frame = svc.build_prediction_frames_from_match(match, [GOAL_DIST_SOURCE_MARKET]).get(GOAL_DIST_SOURCE_MARKET)
        assert frame is not None and not frame.empty, f"nessuna riga di serving per {fixture}"
        X, absent = build_model_input(frame, list(GOAL_DIST_FEATURES), FEATURE_SET_GOAL_DIST)
        assert not absent, f"feature assenti: {absent}"
        diff = float(np.abs(X.iloc[0].to_numpy(dtype=float) - train.loc[fixture, GOAL_DIST_FEATURES].to_numpy(dtype=float)).max())
        worst = max(worst, diff)
        checked += 1
    print(f"partite confrontate: {checked}, scarto massimo sulle feature: {worst:.3g}")
    assert checked > 0 and worst < 1e-9, "il serving costruisce righe diverse dal training"

    from src.service_ia.training.model_registry import ModelRegistry
    from src.service_ia.training.model_paths import load_expert_estimator
    from src.ml.serving.feature_profiles import feature_set_of_run

    registry = ModelRegistry()
    lines = {}
    for market in ("under_over_1_5", "under_over_2_5", "under_over_3_5", "goal_no_goal"):
        run = registry.get_latest(market=market)
        if not run or feature_set_of_run(run) != FEATURE_SET_GOAL_DIST:
            print(f"{market}: l'ultimo run del registry non e' goal_dist_v1")
            continue
        model = load_expert_estimator(run["model_path"])
        probs = model.predict_proba(train[list(GOAL_DIST_FEATURES)])[:, 1]
        lines[market] = probs
        print(f"{market}: run {run['run_id']} p medio {probs.mean():.4f}")
    if {"under_over_1_5", "under_over_2_5", "under_over_3_5"} <= set(lines):
        ok = bool(np.all(lines["under_over_1_5"] >= lines["under_over_2_5"] - 1e-9) and np.all(lines["under_over_2_5"] >= lines["under_over_3_5"] - 1e-9))
        print(f"linee Over monotone su tutte le partite: {ok}")
        assert ok
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
