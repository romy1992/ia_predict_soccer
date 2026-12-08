"""Esecuzione manuale di job di addestramento all'avvio dello scheduler.

Serve quando i job sono spenti da Impostazioni ma si vuole un giro subito,
senza accenderli. Si usa come startCommand temporaneo del servizio
scheduler su Railway, poi si rimette `python -m src.jobs.scheduler`:

    python -m src.jobs.manual_run scorer_training player_cards_training ml_training

I job indicati girano in sequenza in un thread separato (ognuno scrive il
proprio JobHistory come nel giro schedulato), mentre lo scheduler parte
subito come al solito: i job accesi continuano a girare.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from typing import Callable, Sequence

from src.jobs import scheduler

JOBS: dict[str, Callable[[], dict]] = {
    "ml_training": scheduler.run_manual_retrain,
    "scorer_training": scheduler.run_scorer_training,
    "player_cards_training": scheduler.run_player_cards_training,
}


def run_jobs(job_ids: Sequence[str]) -> None:
    """Esegue i job in ordine; un fallimento viene registrato e non ferma i successivi."""
    for job_id in job_ids:
        logging.info("manual_run: avvio %s", job_id)
        try:
            result = JOBS[job_id]()
            logging.info("manual_run: %s terminato: %s", job_id, json.dumps(result, default=str)[:4000])
        except Exception:
            logging.exception("manual_run: %s fallito", job_id)
    logging.info("manual_run: tutti i job richiesti sono terminati (%s)", ", ".join(job_ids))


def main(argv: Sequence[str]) -> None:
    unknown = [job_id for job_id in argv if job_id not in JOBS]
    if not argv or unknown:
        raise SystemExit(f"Uso: python -m src.jobs.manual_run {' '.join(JOBS)} (sconosciuti: {unknown})")
    threading.Thread(target=run_jobs, args=(list(argv),), name="manual_run", daemon=True).start()
    scheduler.start_scheduler()


if __name__ == "__main__":
    main(sys.argv[1:])
