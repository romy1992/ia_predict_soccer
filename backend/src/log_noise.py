"""Riduce le righe di log ripetitive, comune ad API e scheduler.

Railway accetta al massimo 500 righe/s per replica e scarta le altre, anche quelle utili: in un
"Aggiorna tutto" ne ha scartate ~17.500, quasi tutte avvisi ripetuti di scikit-learn."""

from __future__ import annotations

import logging
import warnings

NOISY_LOGGERS = ("botocore", "boto3", "s3transfer", "urllib3")


def quiet_noisy_logs() -> None:
    # Alcune basicConfig(level=DEBUG) nel codice accendono il DEBUG di botocore/urllib3: centinaia di righe
    # per ogni lettura dal bucket.
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    # Emesso a ogni predizione di un modello ad alberi (migliaia per giro), non cambia il risultato:
    # dice solo che la configurazione di scikit-learn non viene passata ai thread di joblib.
    warnings.filterwarnings(
        "ignore",
        message=r".*sklearn\.utils\.parallel\.delayed.*should be used with.*",
        category=UserWarning,
    )
