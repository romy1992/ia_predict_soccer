"""Validazione del gate di promozione e della ricerca iperparametri.

Regola (PIANO "banco di prova comune"): si allena sul passato e si verifica
sul futuro. Una CV mescolata (`StratifiedKFold(shuffle=True)`) mette nel
training partite successive a quelle di test e rende le metriche ottimistiche.

L'impostazione `promotion_cv` sceglie lo schema:
- "temporal" (DEFAULT): fold espansivi ordinati per data della partita,
  nessuna riga di training con data >= della prima riga di test;
- "stratified_shuffle": il vecchio comportamento, SOLO per confrontare i
  numeri vecchi con quelli nuovi.

Valore letto da `PROMOTION_CV` (env) o, se passato, dal chiamante; un valore
sconosciuto fallisce subito (mai un ripiego silenzioso sullo schema ottimistico).
"""
from __future__ import annotations

import os
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import pandas as pd

PROMOTION_CV_TEMPORAL = "temporal"
PROMOTION_CV_STRATIFIED_SHUFFLE = "stratified_shuffle"
PROMOTION_CV_MODES = (PROMOTION_CV_TEMPORAL, PROMOTION_CV_STRATIFIED_SHUFFLE)
DEFAULT_PROMOTION_CV = PROMOTION_CV_TEMPORAL
PROMOTION_CV_ENV = "PROMOTION_CV"

Split = tuple[np.ndarray, np.ndarray]


def resolve_promotion_cv(value: Optional[str] = None) -> str:
    """`value` esplicito > variabile `PROMOTION_CV` > default "temporal"."""
    raw = value if value not in (None, "") else os.environ.get(PROMOTION_CV_ENV)
    if raw in (None, ""):
        return DEFAULT_PROMOTION_CV
    mode = str(raw).strip().lower()
    if mode not in PROMOTION_CV_MODES:
        raise ValueError(f"promotion_cv non valido: {raw!r}. Valori ammessi: {', '.join(PROMOTION_CV_MODES)}")
    return mode


def _to_datetime_array(dates: Sequence[Any]) -> np.ndarray:
    parsed = pd.to_datetime(pd.Series(list(dates)), utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError("Date della partita mancanti o non valide: impossibile ordinare nel tempo")
    return parsed.to_numpy(dtype="datetime64[ns]")


def temporal_expanding_splits(
    dates: Sequence[Any],
    n_splits: int = 5,
    min_train_size: Optional[int] = None,
    min_valid_size: Optional[int] = None,
) -> list[Split]:
    """Fold espansivi (walk-forward). Gli indici restituiti sono POSIZIONI
    nell'ordine ORIGINALE di `dates` (il chiamante non deve riordinare X/y).

    Garanzie: ordinamento stabile per data; il confine tra training e test
    non spezza mai un gruppo di partite con la stessa data/ora, quindi
    `max(data train) < min(data test)` in ogni fold. Default come in
    `train_multi_market._build_temporal_cv`: training minimo 45% (>=30 righe),
    finestra di test 10% (>=10 righe).
    """
    arr = _to_datetime_array(dates)
    n = len(arr)
    min_train = int(min_train_size) if min_train_size else max(30, int(n * 0.45))
    min_valid = int(min_valid_size) if min_valid_size else max(10, int(n * 0.1))
    if n < min_train + min_valid:
        return []

    order = np.argsort(arr, kind="stable")
    sorted_dates = arr[order]

    def _snap_forward(pos: int) -> int:
        # Sposta il confine in avanti finche' non cade tra due date diverse.
        while 0 < pos < n and sorted_dates[pos] == sorted_dates[pos - 1]:
            pos += 1
        return pos

    max_splits = max(1, (n - min_train) // min_valid)
    n_splits = min(int(n_splits), max_splits)

    splits: list[Split] = []
    last_valid_end = 0
    for idx in range(n_splits):
        train_end = _snap_forward(min_train + idx * min_valid)
        train_end = max(train_end, last_valid_end)
        valid_end = _snap_forward(min(train_end + min_valid, n))
        if train_end >= n or valid_end <= train_end:
            break
        splits.append((order[:train_end].copy(), order[train_end:valid_end].copy()))
        last_valid_end = valid_end
    return splits


def stratified_shuffle_splits(y: Sequence[Any], n_splits: int = 5, random_state: int = 42) -> list[Split]:
    """Vecchio schema (solo confronto): StratifiedKFold mescolato."""
    from sklearn.model_selection import StratifiedKFold

    y_arr = np.asarray(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y_arr)), y_arr)]


def build_promotion_splits(
    mode: Optional[str],
    dates: Optional[Sequence[Any]],
    y: Sequence[Any],
    n_splits: int = 5,
) -> list[Split]:
    mode = resolve_promotion_cv(mode)
    if mode == PROMOTION_CV_STRATIFIED_SHUFFLE:
        return stratified_shuffle_splits(y, n_splits=n_splits)
    if dates is None:
        raise ValueError("promotion_cv='temporal' richiede le date delle partite")
    return temporal_expanding_splits(dates, n_splits=n_splits)


def assert_no_lookahead(dates: Sequence[Any], splits: Sequence[Split]) -> None:
    """Solleva ValueError se un fold ha righe di training non strettamente
    precedenti a tutte quelle di test, o se train e test si sovrappongono."""
    arr = _to_datetime_array(dates)
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_idx = np.asarray(train_idx)
        test_idx = np.asarray(test_idx)
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"fold {fold}: training o test vuoto")
        if np.intersect1d(train_idx, test_idx).size:
            raise ValueError(f"fold {fold}: righe sia in training sia in test")
        if arr[train_idx].max() >= arr[test_idx].min():
            raise ValueError(f"fold {fold}: training contiene righe non precedenti al test")


class TemporalExpandingCV:
    """Splitter compatibile con scikit-learn (GridSearchCV, cross_validate,
    cross_val_score). NON e' una partizione: le righe iniziali non sono mai
    in test, quindi `cross_val_predict` non e' utilizzabile (vedi
    `FitUtility._oof_predict`)."""

    is_temporal = True

    def __init__(self, dates: Sequence[Any], n_splits: int = 5,
                 min_train_size: Optional[int] = None, min_valid_size: Optional[int] = None):
        self.dates = list(dates)
        self.n_splits = n_splits
        self.min_train_size = min_train_size
        self.min_valid_size = min_valid_size
        self._splits = temporal_expanding_splits(self.dates, n_splits, min_train_size, min_valid_size)
        if not self._splits:
            raise ValueError("Righe insufficienti per una validazione temporale")

    def split(self, X=None, y=None, groups=None) -> Iterator[Split]:
        if X is not None and len(X) != len(self.dates):
            raise ValueError(f"X ha {len(X)} righe ma le date sono {len(self.dates)}")
        yield from ((tr.copy(), te.copy()) for tr, te in self._splits)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self._splits)
