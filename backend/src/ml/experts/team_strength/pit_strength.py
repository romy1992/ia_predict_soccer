"""Elo e Dixon-Coles "online" point-in-time, come feature per gli esiti (1X2, dc).

Per ogni partita si emette lo stato PRE-partita delle due squadre (calcolato
solo con partite con data/ora strettamente precedente) e solo dopo lo si
aggiorna con il risultato. Le partite con lo stesso istante sono trattate
come un gruppo: tutte vedono lo stesso stato, nessuna vede l'altra.

- Elo: scala 400, K fisso, bonus casa in punti Elo, moltiplicatore per scarto
  reti (formula World Football Elo). Parametri FISSI (non ottimizzati sui
  fold di test: scegliere K/ha sui fold sarebbe selezione sul test).
- Dixon-Coles online: attacco/difesa per squadra con aggiornamento a
  gradiente della log-verosimiglianza di Poisson e piccolo decadimento verso
  zero (equivale a un decadimento temporale esponenziale). NON e' la massima
  verosimiglianza congiunta di Dixon-Coles: usa la stessa struttura
  (lambda = exp(mu + attacco + debolezza difensiva avversaria)) e la stessa
  correzione di dipendenza tau sui punteggi bassi (rho fisso).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0
DC_ETA = 0.03          # passo di aggiornamento
DC_DECAY = 0.002       # ritorno verso zero a ogni partita giocata
DC_RHO = -0.10         # correzione Dixon-Coles sui punteggi bassi
DC_MAX_GOALS = 8
MU_PRIOR_HOME = 1.45
MU_PRIOR_AWAY = 1.15
MU_PRIOR_WEIGHT = 200.0  # pseudo-partite del prior sulle medie gol

REQUIRED_COLUMNS = ("id_fixture", "date", "home_id", "away_id", "goals_home", "goals_away")

FEATURE_COLUMNS = (
    "elo_home", "elo_away", "elo_diff", "elo_exp_home", "elo_n_home", "elo_n_away",
    "dc_lambda_home", "dc_lambda_away", "dc_p_home", "dc_p_draw", "dc_p_away", "dc_p_1x",
)


def _goal_multiplier(goal_diff: int) -> float:
    gd = abs(int(goal_diff))
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def dixon_coles_1x2(lam_home: float, lam_away: float, rho: float = DC_RHO,
                    max_goals: int = DC_MAX_GOALS) -> tuple[float, float, float]:
    """(P casa, P pareggio, P trasferta) dalla matrice Poisson con correzione tau."""
    k = np.arange(max_goals + 1)
    log_fact = np.array([math.lgamma(i + 1) for i in k])
    ph = np.exp(-lam_home + k * math.log(max(lam_home, 1e-9)) - log_fact)
    pa = np.exp(-lam_away + k * math.log(max(lam_away, 1e-9)) - log_fact)
    mat = np.outer(ph, pa)
    mat[0, 0] *= max(1.0 - lam_home * lam_away * rho, 0.0)
    mat[0, 1] *= 1.0 + lam_home * rho
    mat[1, 0] *= 1.0 + lam_away * rho
    mat[1, 1] *= 1.0 - rho
    total = mat.sum()
    if total <= 0:
        return 1 / 3, 1 / 3, 1 / 3
    mat = mat / total
    home = float(np.tril(mat, -1).sum())
    away = float(np.triu(mat, 1).sum())
    draw = float(np.trace(mat))
    return home, draw, away


class _State:
    __slots__ = ("elo", "att", "dfn", "n")

    def __init__(self) -> None:
        self.elo = ELO_START
        self.att = 0.0
        self.dfn = 0.0
        self.n = 0


def compute_pit_strength_features(matches: pd.DataFrame) -> pd.DataFrame:
    """`matches`: colonne REQUIRED_COLUMNS (date parsabile; gol finali interi).
    Righe senza gol (partite non giocate) producono le feature pre-partita ma
    NON aggiornano lo stato. Restituisce un DataFrame indicizzato come
    `id_fixture` con FEATURE_COLUMNS."""
    missing = [c for c in REQUIRED_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"Colonne mancanti: {missing}")

    frame = matches.loc[:, list(REQUIRED_COLUMNS)].copy()
    frame["_ts"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    if frame["_ts"].isna().any():
        raise ValueError("Date della partita mancanti o non valide")
    frame = frame.sort_values(["_ts", "id_fixture"], kind="stable").reset_index(drop=True)

    states: dict[int, _State] = {}
    sum_gh = MU_PRIOR_HOME * MU_PRIOR_WEIGHT
    sum_ga = MU_PRIOR_AWAY * MU_PRIOR_WEIGHT
    n_games = MU_PRIOR_WEIGHT

    out_rows: list[tuple] = []
    ts_values = frame["_ts"].to_numpy()
    start = 0
    total = len(frame)
    while start < total:
        end = start
        while end < total and ts_values[end] == ts_values[start]:
            end += 1
        group = frame.iloc[start:end]
        mu_h = math.log(sum_gh / n_games)
        mu_a = math.log(sum_ga / n_games)
        pending = []
        for row in group.itertuples(index=False):
            h = states.setdefault(int(row.home_id), _State())
            a = states.setdefault(int(row.away_id), _State())
            lam_h = math.exp(mu_h + h.att + a.dfn)
            lam_a = math.exp(mu_a + a.att + h.dfn)
            p_h, p_d, p_a = dixon_coles_1x2(lam_h, lam_a)
            diff = h.elo - a.elo
            exp_home = 1.0 / (1.0 + 10.0 ** (-(diff + ELO_HOME_ADV) / 400.0))
            out_rows.append((
                row.id_fixture, h.elo, a.elo, diff, exp_home, h.n, a.n,
                lam_h, lam_a, p_h, p_d, p_a, p_h + p_d,
            ))
            pending.append((row, lam_h, lam_a, exp_home))
        for row, lam_h, lam_a, exp_home in pending:
            if pd.isna(row.goals_home) or pd.isna(row.goals_away):
                continue
            gh, ga = int(row.goals_home), int(row.goals_away)
            h = states[int(row.home_id)]
            a = states[int(row.away_id)]
            actual = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
            delta = ELO_K * _goal_multiplier(gh - ga) * (actual - exp_home)
            h.elo += delta
            a.elo -= delta
            h.att = h.att * (1 - DC_DECAY) + DC_ETA * (gh - lam_h)
            a.dfn = a.dfn * (1 - DC_DECAY) + DC_ETA * (gh - lam_h)
            a.att = a.att * (1 - DC_DECAY) + DC_ETA * (ga - lam_a)
            h.dfn = h.dfn * (1 - DC_DECAY) + DC_ETA * (ga - lam_a)
            h.n += 1
            a.n += 1
            sum_gh += gh
            sum_ga += ga
            n_games += 1.0
        start = end

    result = pd.DataFrame(out_rows, columns=["id_fixture", *FEATURE_COLUMNS])
    return result.set_index("id_fixture")
