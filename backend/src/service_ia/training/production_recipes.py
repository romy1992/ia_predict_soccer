"""Ricette di addestramento dei mercati in produzione e retrain che le applica.

Sono le stesse usate in locale per i modelli promossi l'8-10/12/2026 (run con 16.116-17.373 righe,
stagioni 2019-2026). Il retrain di produzione («Retrain modelli ML») e gli addestramenti in locale passano
entrambi da `retrain_markets`: stessa funzione, stesse stagioni, stesse metriche e stesso controllo di
promozione. Cambia solo la sorgente registrata nel run (`locale`/`produzione`).
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.ml.serving.feature_profiles import (
    CORNERS_DIST_MARKETS,
    FEATURE_SET_CORNERS_DIST,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_GOAL_DIST,
    GOAL_DIST_MARKETS,
)
from src.service_ia.training import training_context

logger = logging.getLogger(__name__)

FIRST_TRAINING_SEASON = 2019
DERIVED_GOAL_MARKETS = ("multigol", "risultato_esatto")


def default_training_seasons(today: dt.date | None = None) -> list[int]:
    """Dal 2019 alla stagione in corso; `TRAINING_SEASONS` (es. "2019,2020,...") la sostituisce."""
    raw = os.environ.get("TRAINING_SEASONS", "").strip()
    if raw:
        return sorted({int(part) for part in raw.replace(";", ",").split(",") if part.strip()})
    year = (today or dt.datetime.now(dt.UTC).date()).year
    return list(range(FIRST_TRAINING_SEASON, year + 1))


@dataclass(frozen=True)
class Recipe:
    """`trainer`: nome della funzione di training; `kwargs`: argomenti fissi; `markets`: mercati che una
    chiamata registra (Multigol e Risultato esatto escono dallo stesso training)."""

    trainer: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    markets: tuple[str, ...] = ()

    def describe(self) -> dict[str, Any]:
        return {"trainer": self.trainer, "kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in self.kwargs.items()}}


def _recipes() -> dict[str, Recipe]:
    recipes: dict[str, Recipe] = {}
    for market in ("h2h", "dc"):
        recipes[market] = Recipe("train_market", {"feature_set": FEATURE_SET_FROM_1X2_LOGIT}, (market,))
    for market in GOAL_DIST_MARKETS:
        recipes[market] = Recipe("train_market", {"feature_set": FEATURE_SET_GOAL_DIST}, (market,))
    for market in CORNERS_DIST_MARKETS:
        recipes[market] = Recipe("train_market", {"feature_set": FEATURE_SET_CORNERS_DIST}, (market,))
    recipes["1x2"] = Recipe("train_market_1x2", {"only_models": ("market_logit",), "calibrate": False}, ("1x2",))
    derived = Recipe("train_derived_markets", {}, DERIVED_GOAL_MARKETS)
    for market in DERIVED_GOAL_MARKETS:
        recipes[market] = derived
    return recipes


RECIPES: dict[str, Recipe] = _recipes()


def _trainer(name: str) -> Callable[..., Any]:
    if name == "train_market":
        from src.service_ia.training.train_multi_market import train_market

        return train_market
    if name == "train_market_1x2":
        from src.ml.markets.market_1x2 import train_market_1x2

        return train_market_1x2
    if name == "train_derived_markets":
        from src.ml.markets.goal_model.derived_markets import train_derived_markets

        return train_derived_markets
    raise ValueError(f"Addestratore sconosciuto: {name}")


def markets_to_retrain(registry: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Mercati con un modello in production (non archiviato) piu' i nuovi da avviare (`BOOTSTRAP_MARKETS`).
    Ritorna (con ricetta, senza ricetta): questi ultimi finiscono nel rapporto, mai saltati in silenzio."""
    from src.service_ia.training.model_paths import is_archived_model_path
    from src.service_ia.training.train_multi_market import BOOTSTRAP_MARKETS

    in_production: list[str] = []
    for market in registry.list_markets():
        production = registry.get_production(market=market)
        if production is not None and not is_archived_model_path(production.get("model_path")):
            in_production.append(market)
    wanted = in_production + [m for m in BOOTSTRAP_MARKETS if m not in in_production]
    with_recipe = [m for m in wanted if m in RECIPES]
    without = [
        {"market": m, "status": "skipped_no_recipe", "reason": "nessuna ricetta allineata al training locale"}
        for m in wanted
        if m not in RECIPES
    ]
    return with_recipe, without


def _new_run(registry: Any, market: str, started_at: str) -> dict[str, Any] | None:
    run = registry.get_latest(market=market)
    if run and str(run.get("created_at") or "") >= started_at:
        return run
    return None


def _gate_summary(run: dict[str, Any]) -> dict[str, Any] | None:
    gate = (run.get("metrics") or {}).get("same_fold_gate")
    if not isinstance(gate, dict):
        return None
    return {"passed": gate.get("passed"), "reasons": gate.get("reasons")}


def retrain_markets(
    markets: list[str] | None = None,
    seasons: list[int] | None = None,
    *,
    promote: bool = True,
    save_model: bool = True,
    job_id: str | None = None,
    registry: Any = None,
    progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Riaddestra con le ricette di `RECIPES` e, se `promote`, promuove ogni candidato SOLO se supera il
    controllo (`promote_with_policy`, stessa policy della promozione manuale). Ritorna il rapporto per
    mercato: stagioni, righe per stagione, date, secondi, run, controllo, promozione e motivi."""
    from src.ml.registry.promotion_policy import DEFAULT_PROMOTION_POLICY
    from src.service_ia.training.model_registry import ModelRegistry

    registry = registry or ModelRegistry()
    seasons = sorted(seasons or default_training_seasons())
    if markets:
        selected = [m for m in markets if m in RECIPES]
        skipped = [{"market": m, "status": "skipped_no_recipe", "reason": "nessuna ricetta allineata al training locale"}
                   for m in markets if m not in RECIPES]
    else:
        selected, skipped = markets_to_retrain(registry)

    report: list[dict[str, Any]] = []
    done: set[str] = set()
    groups = [RECIPES[m] for m in selected]
    for index, recipe in enumerate(groups):
        if set(recipe.markets) & done:
            continue
        done.update(recipe.markets)
        label = "+".join(recipe.markets)
        if progress:
            progress(int(100 * index / max(1, len(groups))), label)
        started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        t0 = time.perf_counter()
        entry_base = {"recipe": recipe.describe(), "seasons_requested": seasons}
        try:
            with training_context.training_run(recipe=recipe.describe(), seasons=seasons, job_id=job_id) as context:
                result = _trainer(recipe.trainer)(seasons=seasons, save_model=save_model, **(
                    {"market": recipe.markets[0], **recipe.kwargs} if recipe.trainer == "train_market" else recipe.kwargs
                ))
                data = context.get("data")
        except Exception as exc:
            logger.exception("Retrain %s fallito", label)
            for market in recipe.markets:
                report.append({**entry_base, "market": market, "status": "failed", "error": str(exc),
                               "seconds": round(time.perf_counter() - t0, 1)})
            continue

        seconds = round(time.perf_counter() - t0, 1)
        status = getattr(result, "status", None) or (result.get("status") if isinstance(result, dict) else None) or "trained"
        for market in recipe.markets:
            entry: dict[str, Any] = {**entry_base, "market": market, "status": status, "seconds": seconds, "data": data}
            run = _new_run(registry, market, started_at) if save_model else None
            if run is None:
                entry["promoted"] = False
                entry["promotion_reasons"] = ["nessun run nuovo registrato"] if save_model else ["save_model=False"]
                report.append(entry)
                continue
            entry["run_id"] = run.get("run_id")
            entry["gate"] = _gate_summary(run)
            if promote:
                try:
                    outcome = registry.promote_with_policy(
                        run["run_id"], to_stage="production", policy=DEFAULT_PROMOTION_POLICY,
                        reason="retrain automatico: promosso solo se supera il controllo", actor="retrain_automatico",
                    )
                    evaluation = outcome.get("evaluation") or {}
                    entry["promoted"] = bool(outcome.get("promoted"))
                    entry["promotion_reasons"] = evaluation.get("blocking_reasons") or evaluation.get("reasons") or []
                except Exception as exc:
                    logger.exception("Promozione %s fallita", market)
                    entry["promoted"] = False
                    entry["promotion_reasons"] = [f"errore: {exc}"]
            report.append(entry)
            logger.info(
                "Retrain %s: %s, righe %s, stagioni %s, promosso=%s %s", market, status,
                (data or {}).get("rows"), (data or {}).get("seasons"), entry.get("promoted"), entry.get("promotion_reasons"),
            )
    if progress:
        progress(100, "fine")
    return {"seasons": seasons, "results": report, "skipped": skipped}
