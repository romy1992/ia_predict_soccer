"""Distribuzione dei punteggi da gol attesi e mercati derivati (modulo puro, senza DB).

Matrice dei punteggi P(casa=i, trasferta=j), i, j = 0..`max_goals`:
- Poisson indipendente con medie `lam_home`, `lam_away`;
- correzione Dixon-Coles (1997) `rho` sui quattro punteggi bassi (0-0, 1-0, 0-1, 1-1);
- opzionale componente comune `lam3` (Poisson bivariato, correlazione positiva):
  casa = X1 + Z, trasferta = X2 + Z con Z ~ Poisson(lam3); le medie MARGINALI
  restano `lam_home`, `lam_away` (X1 ha media lam_home - lam3).

Ogni mercato e' una somma di celle della stessa matrice, quindi le linee Over
sono monotone (P(>1,5) >= P(>2,5) >= P(>3,5)) e P(Goal)+P(No Goal)=1 per costruzione.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10
LINES: tuple[float, ...] = (1.5, 2.5, 3.5)
# Multigol proposti (somma gol di ENTRAMBE le squadre nell'intervallo, estremi inclusi).
MULTIGOL_RANGES: tuple[tuple[int, int], ...] = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 5))
# Risultati esatti mostrati; tutto il resto e' "altro".
EXACT_SCORES: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2), (3, 0), (0, 3), (3, 1), (1, 3),
)
OTHER_LABEL = "altro"


def _as_1d(values) -> np.ndarray:
    return np.atleast_1d(np.asarray(values, dtype=float))


def score_matrices(
    lam_home,
    lam_away,
    rho=0.0,
    lam3=0.0,
    max_goals: int = MAX_GOALS,
) -> np.ndarray:
    """Matrici (n, max_goals+1, max_goals+1) normalizzate a somma 1.

    `rho` e `lam3` possono essere scalari o vettori di lunghezza n."""
    lh = np.clip(_as_1d(lam_home), 1e-3, 12.0)
    la = np.clip(_as_1d(lam_away), 1e-3, 12.0)
    n = len(lh)
    rho = np.broadcast_to(_as_1d(rho), (n,)).astype(float)
    lam3 = np.broadcast_to(_as_1d(lam3), (n,)).astype(float)
    # la componente comune non puo' superare la media di nessuna delle due squadre
    lam3 = np.clip(lam3, 0.0, np.minimum(lh, la) * 0.95)
    g = np.arange(max_goals + 1)

    l1 = (lh - lam3)[:, None]
    l2 = (la - lam3)[:, None]
    ph = poisson.pmf(g[None, :], l1)
    pa = poisson.pmf(g[None, :], l2)
    mat = ph[:, :, None] * pa[:, None, :]
    if np.any(lam3 > 0):
        pz = poisson.pmf(g[None, :], lam3[:, None])  # (n, g)
        out = np.zeros_like(mat)
        for k in range(max_goals + 1):
            shifted = np.zeros_like(mat)
            shifted[:, k:, k:] = mat[:, : max_goals + 1 - k, : max_goals + 1 - k]
            out += pz[:, k][:, None, None] * shifted
        mat = out

    lh_, la_ = lh, la
    tau = np.ones_like(mat)
    tau[:, 0, 0] = 1.0 - lh_ * la_ * rho
    tau[:, 0, 1] = 1.0 + lh_ * rho
    tau[:, 1, 0] = 1.0 + la_ * rho
    tau[:, 1, 1] = 1.0 - rho
    mat = np.clip(mat * tau, 0.0, None)
    return mat / mat.sum(axis=(1, 2), keepdims=True)


def total_goals_grid(max_goals: int = MAX_GOALS) -> np.ndarray:
    g = np.arange(max_goals + 1)
    return g[:, None] + g[None, :]


def p_btts(mat: np.ndarray) -> np.ndarray:
    """P(Goal) = P(casa >= 1 e trasferta >= 1)."""
    return mat[:, 1:, 1:].sum(axis=(1, 2))


def p_over(mat: np.ndarray, line: float) -> np.ndarray:
    """P(gol totali > line)."""
    grid = total_goals_grid(mat.shape[1] - 1)
    return (mat * (grid > line)).sum(axis=(1, 2))


def p_total_between(mat: np.ndarray, low: int, high: int) -> np.ndarray:
    """P(low <= gol totali <= high)."""
    grid = total_goals_grid(mat.shape[1] - 1)
    return (mat * ((grid >= low) & (grid <= high))).sum(axis=(1, 2))


def p_1x2(mat: np.ndarray) -> np.ndarray:
    """(n, 3): casa, pareggio, trasferta."""
    g = mat.shape[1]
    i, j = np.indices((g, g))
    return np.stack(
        [(mat * (i > j)).sum(axis=(1, 2)), (mat * (i == j)).sum(axis=(1, 2)), (mat * (i < j)).sum(axis=(1, 2))],
        axis=1,
    )


def over_lines(mat: np.ndarray, lines: Sequence[float] = LINES) -> dict[float, np.ndarray]:
    return {float(line): p_over(mat, line) for line in lines}


def multigol_label(low: int, high: int) -> str:
    return f"{low}-{high}"


def multigol_probabilities(mat: np.ndarray, ranges: Sequence[tuple[int, int]] = MULTIGOL_RANGES) -> dict[str, np.ndarray]:
    return {multigol_label(lo, hi): p_total_between(mat, lo, hi) for lo, hi in ranges}


def exact_score_label(home: int, away: int) -> str:
    return f"{home}-{away}"


def exact_score_probabilities(
    mat: np.ndarray, scores: Sequence[tuple[int, int]] = EXACT_SCORES
) -> dict[str, np.ndarray]:
    """Probabilita' dei punteggi indicati + "altro" (il resto: somma esatta 1)."""
    out = {exact_score_label(h, a): mat[:, h, a] for h, a in scores}
    covered = sum(out.values())
    out[OTHER_LABEL] = np.clip(1.0 - covered, 0.0, 1.0)
    return out


def exact_score_target(goals_home, goals_away, scores: Sequence[tuple[int, int]] = EXACT_SCORES) -> np.ndarray:
    """Indice di classe del risultato esatto reale (ultimo indice = "altro")."""
    gh = np.asarray(goals_home).astype(int)
    ga = np.asarray(goals_away).astype(int)
    out = np.full(len(gh), len(scores), dtype=int)
    for idx, (h, a) in enumerate(scores):
        out[(gh == h) & (ga == a)] = idx
    return out


def score_bias_weights(bias: np.ndarray, max_goals: int = MAX_GOALS,
                       scores: Sequence[tuple[int, int]] = EXACT_SCORES) -> np.ndarray:
    """Pesi per cella exp(b): uno per ogni punteggio di `scores`, l'ultimo per tutte le altre celle ("altro")."""
    bias = np.asarray(bias, dtype=float)
    weights = np.full((max_goals + 1, max_goals + 1), np.exp(bias[-1]))
    for k, (h, a) in enumerate(scores):
        weights[h, a] = np.exp(bias[k])
    return weights


def apply_score_bias(mat: np.ndarray, bias: Optional[np.ndarray]) -> np.ndarray:
    """Matrice corretta per classe e rinormalizzata: sui punteggi di `EXACT_SCORES` + "altro" equivale a
    softmax(log p + b). Tutti i mercati restano somme di celle della stessa matrice (coerenti fra loro)."""
    if bias is None:
        return mat
    out = mat * score_bias_weights(bias, mat.shape[1] - 1)[None, :, :]
    return out / out.sum(axis=(1, 2), keepdims=True)


def fit_score_bias(mat: np.ndarray, goals_home, goals_away, l2: float = 1e-3) -> np.ndarray:
    """Correzione per classe dei punteggi (massima verosimiglianza con penalita' L2).

    La GLM con Dixon-Coles sbaglia in modo sistematico alcuni punteggi (12/12/2026, 8.062 partite di test:
    0-0 previsto 7,5% contro 6,4% reale, 2-2 4,8% contro 6,1%). Stimata sul training, sugli stessi 5 fold
    temporali: log loss del risultato esatto -0,0029 (IC95 -0,0043/-0,0015), U/O, Goal, 1X2 e multigol
    invariati o migliori."""
    from scipy.optimize import minimize

    labels = [exact_score_label(h, a) for h, a in EXACT_SCORES]
    probs = exact_score_probabilities(mat)
    logp = np.log(np.clip(np.column_stack([probs[label] for label in labels] + [probs[OTHER_LABEL]]), 1e-9, 1.0))
    y = exact_score_target(goals_home, goals_away)
    rows = np.arange(len(y))

    def nll(b: np.ndarray) -> float:
        z = logp + b
        z = z - z.max(axis=1, keepdims=True)
        return float(-(z[rows, y] - np.log(np.exp(z).sum(axis=1))).mean() + l2 * (b ** 2).sum())

    return minimize(nll, np.zeros(logp.shape[1]), method="L-BFGS-B").x


def fit_rho(
    goals_home, goals_away, lam_home, lam_away, grid: Optional[np.ndarray] = None
) -> float:
    """rho Dixon-Coles per massima verosimiglianza dei punteggi bassi, date le
    medie previste (ricerca su griglia, solo sulle 4 celle corrette: le altre
    hanno tau=1 e la normalizzazione e' trascurabile)."""
    gh = np.asarray(goals_home).astype(int)
    ga = np.asarray(goals_away).astype(int)
    lh = np.clip(_as_1d(lam_home), 1e-3, 12.0)
    la = np.clip(_as_1d(lam_away), 1e-3, 12.0)
    grid = np.linspace(-0.3, 0.1, 41) if grid is None else grid
    best_rho, best_ll = 0.0, -np.inf
    for r in grid:
        tau = np.ones(len(gh))
        m00 = (gh == 0) & (ga == 0)
        m01 = (gh == 0) & (ga == 1)
        m10 = (gh == 1) & (ga == 0)
        m11 = (gh == 1) & (ga == 1)
        tau[m00] = 1.0 - lh[m00] * la[m00] * r
        tau[m01] = 1.0 + lh[m01] * r
        tau[m10] = 1.0 + la[m10] * r
        tau[m11] = 1.0 - r
        if np.any(tau <= 0):
            continue
        ll = np.log(tau).sum()
        # normalizzazione: la matrice somma 1 + (effetto di tau sulle 4 celle)
        base = poisson.pmf(0, lh) * poisson.pmf(0, la)
        p01 = poisson.pmf(0, lh) * poisson.pmf(1, la)
        p10 = poisson.pmf(1, lh) * poisson.pmf(0, la)
        p11 = poisson.pmf(1, lh) * poisson.pmf(1, la)
        norm = 1.0 + base * (-lh * la * r) + p01 * (lh * r) + p10 * (la * r) + p11 * (-r)
        ll -= np.log(norm).sum()
        if ll > best_ll:
            best_ll, best_rho = ll, float(r)
    return best_rho
