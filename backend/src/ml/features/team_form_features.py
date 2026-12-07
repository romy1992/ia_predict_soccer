"""Feature "gol" non di quota, senza informazioni future (agente calcio-gol).

Tre pezzi, tutti puntuali nel tempo (point-in-time):

1. `mask_missing_xg`: l'xG medio mancante e' registrato come 0 (nel 2020-22
   le medie stagionali xG valgono 0 sul ~99% delle righe, perche' il provider
   non lo forniva). Per il modello "non lo sappiamo" diventa "squadra che non
   crea occasioni". Qui lo 0 esatto diventa NaN e si aggiunge `xg_available`.
2. `build_team_form_features`: forma recente di ogni squadra (gol fatti e
   subiti, quota di Over 2,5 e di Goal, xG medio) calcolata SOLO su partite
   con data strettamente precedente: le partite con la stessa data/ora non
   si vedono tra loro.
3. `poisson_goal_features`: forze d'attacco/difesa "alla Maher" dalle stesse
   medie recenti (ritirate verso la media di lega) -> lambda casa/trasferta
   -> matrice dei punteggi con correzione Dixon-Coles -> probabilita' di
   Over 1,5/2,5/3,5 e Goal. Funzione deterministica delle feature di forma:
   nessun parametro appreso, quindi nessuna fuga di informazione.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import poisson

XG_MEAN_COLUMNS = (
    "mean_expected_goals_home_stat",
    "mean_expected_goals_away_stat",
    "mean_expected_goals_diff_stat",
)
XG_AVAILABLE_COLUMN = "xg_available"

DEFAULT_WINDOW = 10
SHORT_WINDOW = 5
MIN_HISTORY = 3  # sotto questo numero di partite la forma e' "non nota" (NaN)
PRIOR_MATCHES = 3.0  # peso (in partite) della media di lega nel ritiro Poisson
DEFAULT_RHO = -0.08  # Dixon-Coles: stabilmente tra -0,05 e -0,12 su questi dati (report_prototipo_dixon_coles)
MAX_GOALS = 10


# ----------------------------------------------------------------------------
# 1) xG mancante = vuoto, non 0
# ----------------------------------------------------------------------------
def mask_missing_xg(frame: pd.DataFrame) -> pd.DataFrame:
    """Copia di `frame` con xG medio 0 esatto -> NaN e colonna `xg_available`.

    Una media stagionale di xG esattamente 0 non e' un dato reale (nessuna
    squadra crea in media 0 xG): e' l'assenza della statistica. La colonna
    differenza e' ricalcolata solo dove casa e trasferta sono entrambe note.
    """
    out = frame.copy()
    home, away, diff = XG_MEAN_COLUMNS
    if home not in out.columns or away not in out.columns:
        out[XG_AVAILABLE_COLUMN] = 0.0
        return out
    h = pd.to_numeric(out[home], errors="coerce")
    a = pd.to_numeric(out[away], errors="coerce")
    h = h.where(h != 0.0)
    a = a.where(a != 0.0)
    out[home] = h
    out[away] = a
    out[diff] = h - a  # NaN se uno dei due manca
    out[XG_AVAILABLE_COLUMN] = (h.notna() & a.notna()).astype(float)
    return out


# ----------------------------------------------------------------------------
# 2) Forma recente point-in-time
# ----------------------------------------------------------------------------
def _mean_or_nan(values: Sequence[float], min_n: int = MIN_HISTORY) -> float:
    vals = [v for v in values if v == v]  # scarta NaN
    return float(np.mean(vals)) if len(vals) >= min_n else float("nan")


def _team_side_stats(history: Iterable[tuple], window: int) -> dict[str, float]:
    """Statistiche sulle ultime `window` partite di una squadra.
    Ogni elemento: (gol_fatti, gol_subiti, xg_fatti, xg_subiti)."""
    recent = list(history)[-window:]
    gf = [r[0] for r in recent]
    ga = [r[1] for r in recent]
    xgf = [r[2] for r in recent]
    xga = [r[3] for r in recent]
    n = len(recent)
    ok = n >= MIN_HISTORY
    return {
        "n": float(n),
        "gf": float(np.mean(gf)) if ok else float("nan"),
        "ga": float(np.mean(ga)) if ok else float("nan"),
        "over25": float(np.mean([(f + s) > 2.5 for f, s in zip(gf, ga)])) if ok else float("nan"),
        "btts": float(np.mean([(f > 0 and s > 0) for f, s in zip(gf, ga)])) if ok else float("nan"),
        "xgf": _mean_or_nan(xgf),
        "xga": _mean_or_nan(xga),
    }


def build_team_form_features(
    matches: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    short_window: int = SHORT_WINDOW,
) -> pd.DataFrame:
    """Forma pre-partita per ogni fixture.

    `matches`: una riga per partita FINITA con colonne `id_fixture`,
    `date_match` (ordinabile; stringa ISO o datetime), `league`,
    `id_team_home`, `id_team_away`, `gh`, `ga` (gol casa/trasferta) e
    opzionali `xgh`, `xga` (xG; 0/NaN = non disponibile).

    Restituisce un DataFrame indicizzato per `id_fixture`. Tutte le feature
    di una partita usano solo partite con data STRETTAMENTE precedente
    (i gruppi con la stessa data/ora sono calcolati prima di aggiornare lo
    storico). Con meno di `MIN_HISTORY` partite la forma e' NaN.
    """
    required = {"id_fixture", "date_match", "league", "id_team_home", "id_team_away", "gh", "ga"}
    missing = required - set(matches.columns)
    if missing:
        raise ValueError(f"Colonne mancanti per la forma: {sorted(missing)}")

    df = matches.copy()
    if "xgh" not in df.columns:
        df["xgh"] = np.nan
    if "xga" not in df.columns:
        df["xga"] = np.nan
    # xG 0 = assente (vedi mask_missing_xg)
    for col in ("xgh", "xga"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].where(df[col] != 0.0)
    df["_ts"] = pd.to_datetime(df["date_match"], utc=True, errors="coerce")
    df = df.dropna(subset=["_ts"]).drop_duplicates(subset=["id_fixture"])
    df = df.sort_values(["_ts", "id_fixture"], kind="stable").reset_index(drop=True)

    team_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(window, short_window)))
    league_n: dict = defaultdict(float)
    league_h: dict = defaultdict(float)
    league_a: dict = defaultdict(float)
    rows: list[dict] = []

    for _, group in df.groupby("_ts", sort=True):
        pending: list[tuple] = []
        for r in group.itertuples(index=False):
            home_hist = team_hist[r.id_team_home]
            away_hist = team_hist[r.id_team_away]
            feat: dict = {"id_fixture": r.id_fixture}
            for tag, hist in (("home", home_hist), ("away", away_hist)):
                long_ = _team_side_stats(hist, window)
                short = _team_side_stats(hist, short_window)
                feat[f"form_n_{tag}"] = long_["n"]
                feat[f"form_gf_{window}_{tag}"] = long_["gf"]
                feat[f"form_ga_{window}_{tag}"] = long_["ga"]
                feat[f"form_gf_{short_window}_{tag}"] = short["gf"]
                feat[f"form_ga_{short_window}_{tag}"] = short["ga"]
                feat[f"form_over25_rate_{tag}"] = long_["over25"]
                feat[f"form_btts_rate_{tag}"] = long_["btts"]
                feat[f"form_xgf_{tag}"] = long_["xgf"]
                feat[f"form_xga_{tag}"] = long_["xga"]
            n_lg = league_n[r.league]
            feat["league_n"] = n_lg
            feat["league_home_goals"] = league_h[r.league] / n_lg if n_lg >= 30 else float("nan")
            feat["league_away_goals"] = league_a[r.league] / n_lg if n_lg >= 30 else float("nan")
            feat["form_total_goals_sum"] = feat[f"form_gf_{window}_home"] + feat[f"form_ga_{window}_home"] + \
                feat[f"form_gf_{window}_away"] + feat[f"form_ga_{window}_away"]
            rows.append(feat)
            pending.append(r)
        # aggiorna lo storico SOLO dopo aver calcolato tutto il gruppo
        for r in pending:
            team_hist[r.id_team_home].append((r.gh, r.ga, r.xgh, r.xga))
            team_hist[r.id_team_away].append((r.ga, r.gh, r.xga, r.xgh))
            league_n[r.league] += 1.0
            league_h[r.league] += float(r.gh)
            league_a[r.league] += float(r.ga)

    out = pd.DataFrame(rows).set_index("id_fixture")
    # media dei gol totali "attesi" dalle due forme (4 medie, 2 per squadra)
    out["form_total_goals_avg"] = out["form_total_goals_sum"] / 2.0
    return out.drop(columns=["form_total_goals_sum"])


# ----------------------------------------------------------------------------
# 3) Poisson / Dixon-Coles come feature esperta
# ----------------------------------------------------------------------------
def dixon_coles_score_matrix(lam_home, lam_away, rho: float = DEFAULT_RHO, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Matrice (n, max_goals+1, max_goals+1) dei punteggi con correzione
    Dixon-Coles sui punteggi bassi, rinormalizzata a somma 1."""
    lh = np.clip(np.asarray(lam_home, dtype=float).reshape(-1), 1e-3, None)
    la = np.clip(np.asarray(lam_away, dtype=float).reshape(-1), 1e-3, None)
    k = np.arange(max_goals + 1)
    ph = poisson.pmf(k[None, :], lh[:, None])  # (n, G)
    pa = poisson.pmf(k[None, :], la[:, None])
    mat = ph[:, :, None] * pa[:, None, :]
    tau = np.ones_like(mat)
    tau[:, 0, 0] = 1.0 - lh * la * rho
    tau[:, 0, 1] = 1.0 + lh * rho
    tau[:, 1, 0] = 1.0 + la * rho
    tau[:, 1, 1] = 1.0 - rho
    mat = np.clip(mat * tau, 0.0, None)
    return mat / mat.sum(axis=(1, 2), keepdims=True)


def poisson_goal_features(
    form: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    rho: float = DEFAULT_RHO,
    prior_matches: float = PRIOR_MATCHES,
) -> pd.DataFrame:
    """Lambda e probabilita' di mercato da `build_team_form_features`.

    Forza d'attacco = media gol fatti recenti ritirata verso la media di
    lega (`prior_matches` partite di peso); forza di difesa idem sui subiti.
    lambda_casa = media_casa_di_lega * att_casa/media * dif_trasferta/media.
    Dove la forma o la lega non sono note le colonne sono NaN.
    """
    n_h = form["form_n_home"].clip(upper=window)
    n_a = form["form_n_away"].clip(upper=window)
    lg_h = form["league_home_goals"]
    lg_a = form["league_away_goals"]
    lg_mean = (lg_h + lg_a) / 2.0

    def shrink(avg: pd.Series, n: pd.Series) -> pd.Series:
        return (avg * n + lg_mean * prior_matches) / (n + prior_matches)

    att_h = shrink(form[f"form_gf_{window}_home"], n_h) / lg_mean
    def_h = shrink(form[f"form_ga_{window}_home"], n_h) / lg_mean
    att_a = shrink(form[f"form_gf_{window}_away"], n_a) / lg_mean
    def_a = shrink(form[f"form_ga_{window}_away"], n_a) / lg_mean

    lam_h = lg_h * att_h * def_a
    lam_a = lg_a * att_a * def_h
    valid = lam_h.notna() & lam_a.notna() & (lam_h > 0) & (lam_a > 0)

    out = pd.DataFrame(index=form.index, columns=[
        "poi_lambda_home", "poi_lambda_away", "poi_lambda_total",
        "poi_p_over_1_5", "poi_p_over_2_5", "poi_p_over_3_5", "poi_p_btts",
    ], dtype=float)
    if valid.any():
        mat = dixon_coles_score_matrix(lam_h[valid].to_numpy(), lam_a[valid].to_numpy(), rho=rho)
        g = mat.shape[1]
        total = np.add.outer(np.arange(g), np.arange(g))  # gol totali per cella
        out.loc[valid, "poi_lambda_home"] = lam_h[valid].to_numpy()
        out.loc[valid, "poi_lambda_away"] = lam_a[valid].to_numpy()
        out.loc[valid, "poi_lambda_total"] = (lam_h + lam_a)[valid].to_numpy()
        for label, thr in (("1_5", 1.5), ("2_5", 2.5), ("3_5", 3.5)):
            out.loc[valid, f"poi_p_over_{label}"] = (mat * (total > thr)).sum(axis=(1, 2))
        both = np.zeros((g, g), dtype=bool)
        both[1:, 1:] = True
        out.loc[valid, "poi_p_btts"] = (mat * both).sum(axis=(1, 2))
    return out


# Insiemi di colonne per gli esperimenti.
def form_columns(window: int = DEFAULT_WINDOW, short_window: int = SHORT_WINDOW, with_xg: bool = False) -> list[str]:
    cols = []
    for tag in ("home", "away"):
        cols += [
            f"form_gf_{window}_{tag}", f"form_ga_{window}_{tag}",
            f"form_gf_{short_window}_{tag}", f"form_ga_{short_window}_{tag}",
            f"form_over25_rate_{tag}", f"form_btts_rate_{tag}",
        ]
        if with_xg:
            cols += [f"form_xgf_{tag}", f"form_xga_{tag}"]
    cols.append("form_total_goals_avg")
    return cols


POISSON_COLUMNS = [
    "poi_lambda_home", "poi_lambda_away", "poi_lambda_total",
    "poi_p_over_1_5", "poi_p_over_2_5", "poi_p_over_3_5", "poi_p_btts",
]


def attach_features(
    frame: pd.DataFrame,
    form: pd.DataFrame,
    poisson_feats: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Unisce le feature (indicizzate per id_fixture) a `frame` (colonna
    `id_fixture`), mantenendo l'ordine delle righe di `frame`."""
    extra = form if poisson_feats is None else form.join(poisson_feats)
    return frame.join(extra, on="id_fixture", how="left")
