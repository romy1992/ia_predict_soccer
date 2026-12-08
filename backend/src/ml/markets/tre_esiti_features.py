"""Feature di forza e forma per il modello 1X2 a tre esiti (casa/pareggio/trasferta).

Tutte point-in-time: per una partita si usano solo partite con data/ora
STRETTAMENTE precedente (i gruppi con lo stesso istante vedono lo stesso
stato). Modulo puro: riceve DataFrame, nessun accesso a DB/bucket.

- `compute_ppg_form`: punti a partita, differenza reti e giorni di riposo
  delle ultime 5 e 10 partite di ogni squadra (la forma gia' presente in
  `team_form_features` e' solo sui gol, non sui punti).
- `build_strength_frame`: unisce Elo + Dixon-Coles online (`pit_strength`),
  la forma sui gol (`team_form_features`) e la forma sui punti, indicizzate
  per `id_fixture`.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Optional

import numpy as np
import pandas as pd

from src.ml.experts.team_strength.pit_strength import FEATURE_COLUMNS as PIT_COLUMNS
from src.ml.experts.team_strength.pit_strength import compute_pit_strength_features
from src.ml.features.team_form_features import build_team_form_features

PPG_SHORT = 5
PPG_LONG = 10
MIN_PPG_HISTORY = 3
PPG_COLUMNS = tuple(
    f"{name}_{tag}"
    for tag in ("home", "away")
    for name in (f"ppg_{PPG_SHORT}", f"ppg_{PPG_LONG}", f"gd_{PPG_LONG}", "rest_days")
) + ("ppg_diff_10", "gd_diff_10")

_REQUIRED = ("id_fixture", "date", "home_id", "away_id", "goals_home", "goals_away")


def _side(hist: deque, short: int, long_: int) -> tuple[float, float, float]:
    games = list(hist)
    if len(games) < MIN_PPG_HISTORY:
        return (np.nan, np.nan, np.nan)
    pts = [g[0] for g in games]
    gd = [g[1] for g in games]
    return (float(np.mean(pts[-short:])), float(np.mean(pts[-long_:])), float(np.mean(gd[-long_:])))


def compute_ppg_form(matches: pd.DataFrame) -> pd.DataFrame:
    """Forma sui punti pre-partita. `matches`: colonne `id_fixture`, `date`,
    `home_id`, `away_id`, `goals_home`, `goals_away` (gol NaN = partita non
    giocata: produce le feature ma non aggiorna lo storico). Restituisce un
    DataFrame indicizzato per `id_fixture` con `PPG_COLUMNS`; sotto
    `MIN_PPG_HISTORY` partite la forma e' NaN."""
    missing = [c for c in _REQUIRED if c not in matches.columns]
    if missing:
        raise ValueError(f"Colonne mancanti: {missing}")
    df = matches.loc[:, list(_REQUIRED)].copy()
    df["_ts"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    if df["_ts"].isna().any():
        raise ValueError("Date della partita mancanti o non valide")
    df = df.drop_duplicates("id_fixture").sort_values(["_ts", "id_fixture"], kind="stable").reset_index(drop=True)

    hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=PPG_LONG))
    last_seen: dict[int, pd.Timestamp] = {}
    rows = []
    for _, group in df.groupby("_ts", sort=True):
        ts = group["_ts"].iloc[0]
        for r in group.itertuples(index=False):
            feat: dict = {"id_fixture": r.id_fixture}
            for tag, team in (("home", int(r.home_id)), ("away", int(r.away_id))):
                p5, p10, gd10 = _side(hist[team], PPG_SHORT, PPG_LONG)
                feat[f"ppg_{PPG_SHORT}_{tag}"] = p5
                feat[f"ppg_{PPG_LONG}_{tag}"] = p10
                feat[f"gd_{PPG_LONG}_{tag}"] = gd10
                seen = last_seen.get(team)
                feat[f"rest_days_{tag}"] = float(min((ts - seen).total_seconds() / 86400.0, 30.0)) if seen is not None else np.nan
            feat["ppg_diff_10"] = feat["ppg_10_home"] - feat["ppg_10_away"]
            feat["gd_diff_10"] = feat["gd_10_home"] - feat["gd_10_away"]
            rows.append(feat)
        for r in group.itertuples(index=False):
            if pd.isna(r.goals_home) or pd.isna(r.goals_away):
                continue
            gh, ga = int(r.goals_home), int(r.goals_away)
            ph, pa = (3, 0) if gh > ga else (1, 1) if gh == ga else (0, 3)
            hist[int(r.home_id)].append((ph, gh - ga))
            hist[int(r.away_id)].append((pa, ga - gh))
            last_seen[int(r.home_id)] = ts
            last_seen[int(r.away_id)] = ts
    return pd.DataFrame(rows).set_index("id_fixture")[list(PPG_COLUMNS)]


def build_strength_frame(matches: pd.DataFrame, league: Optional[pd.Series] = None) -> pd.DataFrame:
    """Elo/Dixon-Coles + forma gol + forma punti, per `id_fixture`.

    `matches`: come `compute_ppg_form`; per la forma sui gol serve anche
    `league` (colonna `league` di `matches`, opzionale: se assente tutte le
    partite sono nella stessa lega)."""
    pit = compute_pit_strength_features(matches)
    ppg = compute_ppg_form(matches)
    form_in = pd.DataFrame(
        {
            "id_fixture": matches["id_fixture"].to_numpy(),
            "date_match": matches["date"].to_numpy(),
            "league": matches["league"].to_numpy() if "league" in matches.columns else 0,
            "id_team_home": matches["home_id"].to_numpy(),
            "id_team_away": matches["away_id"].to_numpy(),
            "gh": matches["goals_home"].to_numpy(),
            "ga": matches["goals_away"].to_numpy(),
        }
    )
    played = form_in.dropna(subset=["gh", "ga"])
    form = build_team_form_features(played)
    return pit.join(ppg, how="outer").join(form, how="left")


STRENGTH_COLUMNS = tuple(PIT_COLUMNS) + PPG_COLUMNS
