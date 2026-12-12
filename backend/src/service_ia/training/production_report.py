"""Rapporto dei modelli in produzione scritto nei log (Railway): all'avvio dello scheduler e a fine retrain.

Per ogni mercato: run in produzione, da dove arriva (locale/produzione), quando e da chi e' stato promosso,
righe e stagioni, metriche e, se c'e', il confronto sugli STESSI fold con il modello che ha sostituito
(log loss, Brier, ECE: prima -> dopo). Per marcatori e cartellini giocatori: il confronto con la media storica
e l'esito dell'ultimo retrain (promosso o no, con i motivi). Serve a verificare dai soli log che ogni modello
promosso sia uguale o migliore di quello che c'era prima, senza accedere a DB, bucket o API.
"""

from __future__ import annotations

import logging
from typing import Any

from src.ml.evaluation.metrics_card import card_line
from src.service_ia.training.training_history import build_record

logger = logging.getLogger(__name__)

_GATE_METRICS = ("log_loss", "brier", "ece")
PLAYER_JOBS = ("scorer_training", "player_cards_training")


def _pooled(side: Any) -> dict[str, Any]:
    if not isinstance(side, dict):
        return {}
    pooled = side.get("pooled")
    return pooled if isinstance(pooled, dict) else side


def _num(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def market_item(run: dict[str, Any], has_recipe: bool | None = None) -> dict[str, Any]:
    """Run in produzione -> voce del rapporto (dati del run + confronto con il modello sostituito)."""
    record = build_record(run)
    promotions = [p for p in record.get("promotions") or [] if (p.get("to_stage") or "") == "production"]
    last = promotions[-1] if promotions else {}
    seasons = record.get("seasons") or []
    item: dict[str, Any] = {
        "market": record["market"],
        "run_id": record["run_id"],
        "source": record["source"],
        "promoted_at": last.get("changed_at"),
        "promoted_by": last.get("actor"),
        "rows": record.get("rows"),
        "seasons": f"{min(seasons)}-{max(seasons)}" if seasons else None,
        "model_name": record.get("model_name"),
        "feature_set": record.get("feature_set"),
        "metrics": {k: record.get(k) for k in _GATE_METRICS},
        "selection_score": record.get("selection_score"),
        "has_recipe": has_recipe,
    }
    gate = (run.get("metrics") or {}).get("same_fold_gate")
    if isinstance(gate, dict) and isinstance(gate.get("candidate"), dict) and isinstance(gate.get("production"), dict):
        before, after = _pooled(gate["production"]), _pooled(gate["candidate"])
        comparison = {k: (_num(before.get(k)), _num(after.get(k))) for k in _GATE_METRICS}
        item["vs_replaced"] = {
            "replaced_run_id": gate.get("production_run_id"),
            "metrics": comparison,
            "passed": gate.get("passed"),
            "better_or_equal": all(b is None or a is None or a <= b for b, a in comparison.values()),
        }
    elif isinstance(gate, dict) and gate.get("passed") is not None:
        item["vs_replaced"] = {"replaced_run_id": gate.get("production_run_id"), "passed": gate.get("passed"),
                               "metrics": None, "note": "; ".join(gate.get("reasons") or []) or None}
    metrics = run.get("metrics") or {}
    card = (gate or {}).get("metrics_card") if isinstance(gate, dict) else None
    card = card or metrics.get("metrics_card")
    if isinstance(card, dict) and card.get("status") == "ok":
        item["card"] = card_line(card)
    if metrics.get("baseline_log_loss") is not None:
        item["vs_baseline"] = {"baseline_log_loss": _num(metrics.get("baseline_log_loss")),
                               "log_loss": _num(metrics.get("log_loss"))}
    return item


def _fmt(value: float | None) -> str:
    return "n.d." if value is None else f"{value:.4f}"


def _pct(value: float | None) -> str:
    return "n.d." if value is None else f"{value * 100:.1f}%"


def _format_card(card: dict[str, Any]) -> str:
    """Sintesi della scheda metriche: accuracy contro "dire sempre la classe piu' frequente", precision/recall,
    bookmaker senza margine e value bet (margine 5%) con intervallo."""
    text = (f"scheda: acc {_pct(card.get('acc'))} (sempre la classe piu' frequente {_pct(card.get('acc_maggioranza'))})"
            f" prec/rec si' {_fmt(card.get('prec_si'))}/{_fmt(card.get('rec_si'))}"
            f" no {_fmt(card.get('prec_no'))}/{_fmt(card.get('rec_no'))}")
    if card.get("LL_book") is not None:
        text += f" LL bookmaker {_fmt(card['LL_book'])} vs modello {_fmt(card.get('LL_model_su_righe_book'))}"
    if card.get("value_edge_5pct_n"):
        lo, hi = card["value_edge_5pct_ci"]
        text += (f" value bet 5%: {card['value_edge_5pct_n']} giocate ROI {_pct(card['value_edge_5pct_roi'])}"
                 f" [{_pct(lo)}; {_pct(hi)}]")
    return text


def format_item(item: dict[str, Any]) -> str:
    parts = [
        item["market"],
        f"run {item['run_id']}",
        f"fonte {item['source']}",
        f"promosso {str(item.get('promoted_at') or 'n.d.')[:16]} da {item.get('promoted_by') or 'n.d.'}",
        f"righe {item.get('rows') or 'n.d.'}" + (f" stagioni {item['seasons']}" if item.get("seasons") else ""),
        "LL {} Brier {} ECE {}".format(*(_fmt(item["metrics"].get(k)) for k in _GATE_METRICS)),
    ]
    replaced = item.get("vs_replaced")
    if replaced and replaced.get("metrics"):
        deltas = " ".join(
            f"{name} {_fmt(b)}->{_fmt(a)}" for name, (b, a) in zip(("LL", "Brier", "ECE"), replaced["metrics"].values())
        )
        verdict = "uguale o migliore" if replaced["better_or_equal"] else "entro la tolleranza"
        parts.append(f"stessi fold vs {replaced.get('replaced_run_id') or 'precedente'}: {deltas} ({verdict})")
    elif replaced:
        parts.append(f"controllo stessi fold: {'superato' if replaced.get('passed') else 'non superato'}")
    elif item.get("selection_score") is not None:
        # Senza confronto sugli stessi fold (1X2) la policy confronta il punteggio di selezione: promosso solo
        # se non inferiore a quello del modello sostituito.
        parts.append(f"punteggio di selezione {_fmt(item['selection_score'])} (promosso solo se >= al sostituito)")
    baseline = item.get("vs_baseline")
    if baseline:
        parts.append(f"vs media storica: LL {_fmt(baseline['baseline_log_loss'])}->{_fmt(baseline['log_loss'])}")
    card = item.get("card")
    if card:
        parts.append(_format_card(card))
    if item.get("has_recipe") is False:
        parts.append("SENZA ricetta di retrain")
    return " | ".join(parts)


def _last_player_jobs(history: Any) -> list[dict[str, Any]]:
    out = []
    for job_type in PLAYER_JOBS:
        rows = [r for r in history.tail(limit=20, job_type=job_type) if r.get("status") in {"success", "failed"}]
        if not rows:
            continue
        row = max(rows, key=lambda r: str(r.get("finished_at") or r.get("timestamp") or ""))
        summary = row.get("summary") or {}
        out.append({
            "job_type": job_type, "finished_at": row.get("finished_at"), "status": row.get("status"),
            "run_id": summary.get("run_id"), "promoted": summary.get("promoted"),
            "reasons": summary.get("not_promoted_reasons") or [],
            "error": (row.get("error") or {}).get("message") if isinstance(row.get("error"), dict) else row.get("error"),
        })
    return out


def build_report(registries: list[Any] | None = None, history: Any | None = None) -> dict[str, Any]:
    from src.service_ia.training.model_registry import all_registries
    from src.service_ia.training.production_recipes import RECIPES

    registries = registries if registries is not None else all_registries()
    items = []
    for index, registry in enumerate(registries):
        for market in sorted(registry.list_markets()):
            run = registry.get_production(market=market)
            if run is not None:
                items.append(market_item(run, has_recipe=(market in RECIPES) if index == 0 else None))
    if history is None:
        from src.jobs.job_history import JobHistory

        history = JobHistory()
    try:
        player_jobs = _last_player_jobs(history)
    except Exception as exc:  # noqa: BLE001 - il rapporto non deve mai fermarsi per lo storico job
        player_jobs = [{"error": str(exc)}]
    return {"items": items, "player_jobs": player_jobs}


def log_production_report(where: str) -> dict[str, Any] | None:
    """Scrive il rapporto nei log, una riga per mercato. Mai solleva."""
    try:
        report = build_report()
    except Exception:
        logger.exception("Rapporto modelli in produzione non disponibile (%s)", where)
        return None
    logger.info("Rapporto modelli in produzione (%s): %d mercati", where, len(report["items"]))
    for item in report["items"]:
        logger.info("Modello in produzione: %s", format_item(item))
    for job in report["player_jobs"]:
        if job.get("job_type"):
            esito = "promosso" if job.get("promoted") else "non promosso"
            motivi = "; ".join(job.get("reasons") or []) or "-"
            logger.info("Ultimo %s (%s): %s, run %s, %s, motivi: %s", job["job_type"],
                        str(job.get("finished_at") or "")[:16], job.get("status"), job.get("run_id"), esito, motivi)
    return report
