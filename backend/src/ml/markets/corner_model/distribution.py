"""Distribuzione congiunta dei corner (casa, trasferta) e mercati che ne derivano.

- margini Binomiale Negativa (media dal modello, dispersione `size` per massima
  verosimiglianza) oppure Poisson (`size=None`);
- dipendenza con una copula di Frank (`theta` < 0 = correlazione negativa: sui dati
  la correlazione fra corner di casa e di trasferta e' circa -0,26);
- matrice P(casa=i, trasferta=j), i, j = 0..MAX_CORNERS: ogni mercato e' una somma di celle,
  quindi le linee sono coerenti fra loro per costruzione.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson

MAX_CORNERS = 30

# Linee dei mercati derivati (studio del 2026-12-09, stessi fold temporali delle linee totali).
TOTAL_LINES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5)
TEAM_HOME_LINES = (3.5, 4.5, 5.5, 6.5)
TEAM_AWAY_LINES = (2.5, 3.5, 4.5, 5.5)
# Handicap sulla squadra di casa (convenzione delle quote): casa -0,5 vince se fa almeno un corner in
# piu', casa +2,5 vince se ne fa al massimo due in meno.
HOME_HANDICAPS = (-2.5, -0.5, 0.5, 2.5)


def line_label(value: float) -> str:
    """7.5 -> '7_5'; -2.5 -> 'm2_5'; +2.5 con segno esplicito lo aggiunge chi chiama."""
    text = f"{abs(float(value)):.1f}".replace(".", "_")
    return f"m{text}" if value < 0 else text


def frank_copula(u, v, theta: float):
    if abs(theta) < 1e-6:
        return u * v
    num = np.expm1(-theta * u) * np.expm1(-theta * v)
    return -np.log1p(num / np.expm1(-theta)) / theta


def _cdf(k, mu, size: Optional[float]):
    k = np.asarray(k, dtype=float)
    out = poisson.cdf(k, mu) if size is None else nbinom.cdf(k, size, size / (size + mu))
    return np.where(k < 0, 0.0, out)


def fit_nb_size(y, mu) -> float:
    """Dispersione della Binomiale Negativa (varianza = mu + mu^2/size) per massima verosimiglianza."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)

    def nll(log_size: float) -> float:
        size = np.exp(log_size)
        return float(-nbinom.logpmf(y, size, size / (size + mu)).sum())

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(5000.0)), method="bounded")
    return float(np.exp(res.x))


def cell_probability(i, j, mu_h, mu_a, size_h, size_a, theta: float) -> np.ndarray:
    """P(casa=i, trasferta=j) riga per riga."""
    i = np.asarray(i, dtype=float)
    j = np.asarray(j, dtype=float)
    fi, fi1 = _cdf(i, mu_h, size_h), _cdf(i - 1, mu_h, size_h)
    gj, gj1 = _cdf(j, mu_a, size_a), _cdf(j - 1, mu_a, size_a)
    p = (frank_copula(fi, gj, theta) - frank_copula(fi1, gj, theta)
         - frank_copula(fi, gj1, theta) + frank_copula(fi1, gj1, theta))
    return np.clip(p, 1e-12, None)


def fit_theta(corners_home, corners_away, mu_h, mu_a, size_h, size_a) -> float:
    res = minimize_scalar(
        lambda t: -np.log(cell_probability(corners_home, corners_away, mu_h, mu_a, size_h, size_a, t)).sum(),
        bounds=(-8.0, 8.0), method="bounded",
    )
    return float(res.x)


def joint_matrices(mu_h, mu_a, size_h, size_a, theta: float, max_corners: int = MAX_CORNERS) -> np.ndarray:
    """(n, G+1, G+1): matrici congiunte normalizzate (la coda oltre G e' redistribuita)."""
    mu_h = np.atleast_1d(np.asarray(mu_h, dtype=float))
    mu_a = np.atleast_1d(np.asarray(mu_a, dtype=float))
    k = np.arange(-1, max_corners + 1, dtype=float)
    kk = np.maximum(k, 0)[None, :]
    fh = poisson.cdf(kk, mu_h[:, None]) if size_h is None else nbinom.cdf(kk, size_h, size_h / (size_h + mu_h[:, None]))
    fa = poisson.cdf(kk, mu_a[:, None]) if size_a is None else nbinom.cdf(kk, size_a, size_a / (size_a + mu_a[:, None]))
    fh[:, 0] = 0.0
    fa[:, 0] = 0.0
    c = frank_copula(fh[:, :, None], fa[:, None, :], theta)
    m = c[:, 1:, 1:] - c[:, :-1, 1:] - c[:, 1:, :-1] + c[:, :-1, :-1]
    m = np.clip(m, 0.0, None)
    return m / m.sum(axis=(1, 2), keepdims=True)


def p_total_over(mat: np.ndarray, line: float) -> np.ndarray:
    """P(corner totali > line) per ogni matrice di `mat` (n, G+1, G+1) o per una sola (G+1, G+1)."""
    g = mat.shape[-1]
    i, j = np.indices((g, g))
    return (mat * ((i + j) > line)).sum(axis=(-2, -1))


def corner_matrix_markets(mat: np.ndarray) -> dict[str, dict[str, float]]:
    """Mercati derivati da UNA matrice (righe = corner casa, colonne = corner trasferta).

    - `corners_team_home_{3_5..6_5}`, `corners_team_away_{2_5..5_5}`: {"OVER", "UNDER"} sui corner
      di una squadra;
    - `corners_handicap_home_{m2_5,m0_5,p0_5,p2_5}`: handicap asiatico sui corner della squadra di
      casa (m = meno, p = piu'), {"HOME", "AWAY"}: HOME = la casa copre l'handicap, cioe'
      corner casa + handicap > corner trasferta (linee .5: niente rimborso, somma 1)."""
    g = mat.shape[0]
    i, j = np.indices((g, g))
    home, away = mat.sum(axis=1), mat.sum(axis=0)
    k = np.arange(g)
    out: dict[str, dict[str, float]] = {}
    for line in TEAM_HOME_LINES:
        p = float(home[k > line].sum())
        out[f"corners_team_home_{line_label(line)}"] = {"OVER": p, "UNDER": 1.0 - p}
    for line in TEAM_AWAY_LINES:
        p = float(away[k > line].sum())
        out[f"corners_team_away_{line_label(line)}"] = {"OVER": p, "UNDER": 1.0 - p}
    for hcap in HOME_HANDICAPS:
        p = float(mat[(i - j) + hcap > 0].sum())
        sign = "m" if hcap < 0 else "p"
        out[f"corners_handicap_home_{sign}{f'{abs(hcap):.1f}'.replace('.', '_')}"] = {"HOME": p, "AWAY": 1.0 - p}
    return out
