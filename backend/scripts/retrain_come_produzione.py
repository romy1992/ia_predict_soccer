"""Addestramento in locale con la STESSA pipeline del job «Retrain modelli ML» di produzione.

Stesse ricette (`production_recipes.RECIPES`), stesse stagioni (dal 2019 alla stagione in corso, o
`--seasons`), stesso controllo di promozione. Ogni run registrato porta con se' fonte (`locale`), ricetta,
stagioni, righe per stagione, date e campionati (`extra["training"]`): caricato sul bucket di produzione,
finisce nella tabella `model_training_run` al primo retrain o con POST /models/training-history/sync.

Esempi:
    python -m scripts.retrain_come_produzione                      # tutti i mercati in produzione
    python -m scripts.retrain_come_produzione --markets h2h dc --no-promote
"""

from __future__ import annotations

import argparse
import json
import logging

from src.service_ia.training.production_recipes import (
    default_training_seasons,
    retrain_markets,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markets", nargs="*", default=None, help="mercati (default: tutti quelli in produzione)")
    parser.add_argument("--seasons", nargs="*", type=int, default=None, help="stagioni (default: 2019..oggi)")
    parser.add_argument("--no-promote", action="store_true", help="registra i candidati senza promuoverli")
    parser.add_argument("--sync-history", action="store_true", help="aggiorna anche la tabella storico del DB")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = retrain_markets(
        markets=args.markets or None,
        seasons=args.seasons or default_training_seasons(),
        promote=not args.no_promote,
        job_id="locale",
    )
    if args.sync_history:
        from src.service_ia.training.training_history import sync_training_history

        out["training_history"] = sync_training_history()
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
