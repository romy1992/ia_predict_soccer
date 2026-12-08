"""Dataset del modello sui gol: UNA riga per partita con quote U/O 2,5 + statistiche.

Le righe sono quelle del dataset in produzione di Under/Over 2,5 e del Goal/No
Goal largo (`gg_wide_v1`), cosi' il confronto sugli stessi fold e' sulle stesse
partite. Alle feature di quel dataset (quote U/O 2,5, medie stagionali) si
aggiungono, tutte PRE-partita:
- probabilita' di mercato senza margine di 1X2, U/O 1,5, U/O 3,5, Goal/No Goal (vuote se la quota manca);
- gol attesi impliciti nelle quote (`mkt_lam_*`, `mkt_*`): vedi `market_implied_lambdas`;
- forza squadre (Elo e Dixon-Coles online, `pit_strength`) e forma recente (`team_form_features`);
- bersagli: gol di casa e trasferta (`GOALS_HOME_COL`/`GOALS_AWAY_COL`) e `y_*` dei mercati.

Il modulo non scrive nulla: le righe dipendono solo da partite con data precedente.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

from src.ml.experts.team_strength.pit_strength import compute_pit_strength_features
from src.ml.features.team_form_features import (
    attach_features,
    build_team_form_features,
    mask_missing_xg,
    poisson_goal_features,
)
from src.ml.markets.goal_model import distribution as dist
from src.ml.markets.goal_model.model import GOALS_AWAY_COL, GOALS_HOME_COL
from src.ml.serving.feature_profiles import GOAL_DIST_MARKETS, GOAL_DIST_SOURCE_MARKET  # noqa: F401
from src.service_ia.training.market_service.filter_market_service import FilterMarketService

BASE_MARKET = "under_over_2_5"
# (mercato delle quote, colonne da portare nella riga larga)
EXTRA_ODDS: dict[str, list[str]] = {
    "h2h": ["prob_norm_home", "prob_norm_draw", "prob_norm_away"],
    "under_over_1_5": ["prob_norm_over_1_5"],
    "under_over_3_5": ["prob_norm_over_3_5"],
    "goal_no_goal": ["prob_norm_goal"],
}
META_COLUMNS = ["id_fixture", "season", "league", "market", "prediction_at"]


def history_query() -> str:
    return """
        select m.id_fixture, m.date_match, m.current_league as league, m.season, m.id_team_home, m.id_team_away,
               sh.score_ft as gh, sa.score_ft as ga,
               (sh.generic_statistics->>'expected_goals') as xgh, (sa.generic_statistics->>'expected_goals') as xga
        from match m
        join statistics sh on sh.id_match=m.id_match_fk and sh.statistics_team_id=m.id_team_home
        join statistics sa on sa.id_match=m.id_match_fk and sa.statistics_team_id=m.id_team_away
        where m.status='FT' and sh.score_ft is not null and sa.score_ft is not null
    """


def load_history() -> pd.DataFrame:
    """Tutte le partite finite con gol (anche senza quote: piu' storico per forma e forza)."""
    from src.repository.base.repository_db import engine

    return pd.read_sql(history_query(), engine).drop_duplicates("id_fixture")


def history_features(hist: pd.DataFrame) -> pd.DataFrame:
    """Forma, Poisson di forma e forza squadre (Elo + Dixon-Coles online), indicizzati per id_fixture."""
    form = build_team_form_features(hist)
    poi = poisson_goal_features(form)
    pit = compute_pit_strength_features(
        hist.rename(columns={"date_match": "date", "id_team_home": "home_id", "id_team_away": "away_id",
                             "gh": "goals_home", "ga": "goals_away"})[
            ["id_fixture", "date", "home_id", "away_id", "goals_home", "goals_away"]
        ]
    )
    pit = pit.set_index("id_fixture") if "id_fixture" in pit.columns else pit
    return form.join(poi).join(pit, how="left")


def market_implied_lambdas(
    p_over_25: np.ndarray, p_home: np.ndarray, p_draw: np.ndarray, p_away: np.ndarray, rho: float = -0.08
) -> pd.DataFrame:
    """Gol attesi (casa, trasferta) coerenti con le quote senza margine.

    Totale: lam tale che P(gol > 2,5) = p_over_25 (Poisson sul totale).
    Ripartizione: quota `s` del totale alla casa tale che P(1) - P(2) del modello
    Poisson/Dixon-Coles uguagli quella del mercato (ricerca monodimensionale).
    Dove manca U/O 2,5 la riga e' vuota; dove manca la 1X2 la ripartizione e' 50/50 corretta
    dal vantaggio casa medio (s=0,55)."""
    n = len(p_over_25)
    lam_tot = np.full(n, np.nan)
    for i in range(n):
        p = p_over_25[i]
        if not (0.02 < p < 0.98):
            continue
        f = lambda lam: 1.0 - poisson.cdf(2, lam) - p  # noqa: E731
        try:
            lam_tot[i] = brentq(f, 0.3, 9.0)
        except ValueError:
            continue
    share = np.full(n, 0.55)
    for i in range(n):
        if np.isnan(lam_tot[i]):
            continue
        ph, pd_, pa = p_home[i], p_draw[i], p_away[i]
        if not (np.isfinite(ph) and np.isfinite(pd_) and np.isfinite(pa)) or ph <= 0 or pa <= 0:
            continue
        tot = ph + pd_ + pa
        target = (ph - pa) / tot

        def g(s: float) -> float:
            m = dist.score_matrices(lam_tot[i] * s, lam_tot[i] * (1 - s), rho)
            r = dist.p_1x2(m)[0]
            return float(r[0] - r[2]) - target

        try:
            share[i] = brentq(g, 0.08, 0.92, xtol=1e-3)
        except ValueError:
            continue
    out = pd.DataFrame({"mkt_lam_total": lam_tot, "mkt_share_home": share})
    out["mkt_lam_home"] = out["mkt_lam_total"] * out["mkt_share_home"]
    out["mkt_lam_away"] = out["mkt_lam_total"] * (1.0 - out["mkt_share_home"])
    return out


def build_goal_rows(matches: list[dict[str, Any]], service: Optional[FilterMarketService] = None) -> pd.DataFrame:
    """Righe larghe (senza feature di storico) da partite gia' convertite in dict."""
    svc = service or FilterMarketService()
    rows = []
    for match in matches:
        base = svc._build_row(match=match, market=BASE_MARKET, with_target=False, keep_missing=True)
        if not base:
            continue
        sh, sa = svc._resolve_team_stats(match=match, with_full_stats=True)
        if not sh or not sa or sh.get("score_ft") is None or sa.get("score_ft") is None:
            continue
        row = dict(base)
        for market, columns in EXTRA_ODDS.items():
            extra = svc._build_row(match=match, market=market, with_target=False, keep_missing=True) or {}
            for col in columns:
                row[col] = extra.get(col, np.nan)
        row["market"] = "goal_model"
        row[GOALS_HOME_COL] = int(sh["score_ft"])
        row[GOALS_AWAY_COL] = int(sa["score_ft"])
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    frame["prediction_at"] = pd.to_datetime(frame["prediction_at"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["prediction_at"]).sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    return frame


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    gh, ga = out[GOALS_HOME_COL], out[GOALS_AWAY_COL]
    out["y_btts"] = ((gh > 0) & (ga > 0)).astype(int)
    for line in dist.LINES:
        out[f"y_over_{str(line).replace('.', '_')}"] = ((gh + ga) > line).astype(int)
    return out


def add_odds_probabilities(frame: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Gol attesi impliciti nelle quote + forma/forza squadre, uniti per id_fixture."""
    out = frame.copy()
    for col in ("prob_norm_home", "prob_norm_draw", "prob_norm_away", "prob_norm_over_2_5"):
        out[col] = pd.to_numeric(out.get(col), errors="coerce")
    for col in ("prob_norm_home", "prob_norm_draw", "prob_norm_away", "prob_norm_over_2_5"):
        out.loc[~((out[col] > 0) & (out[col] < 1)), col] = np.nan
    implied = market_implied_lambdas(
        out["prob_norm_over_2_5"].to_numpy(), out["prob_norm_home"].to_numpy(),
        out["prob_norm_draw"].to_numpy(), out["prob_norm_away"].to_numpy(),
    )
    for col in implied.columns:
        out[col] = implied[col].to_numpy()
    out = attach_features(out, history)
    return out


def build_goal_model_frame(seasons: Optional[list[int]] = None, service: Optional[FilterMarketService] = None) -> pd.DataFrame:
    """Dataset completo dal DB (righe ordinate per data, con bersagli e feature di storico)."""
    svc = service or FilterMarketService()
    matches = svc._search_matches(seasons=seasons, status="FT")
    frame = build_goal_rows(matches, service=svc)
    if frame.empty:
        return frame
    frame = add_odds_probabilities(frame, history_features(load_history()))
    return add_targets(frame)


def feature_columns_for(frame: pd.DataFrame, groups: tuple[str, ...]) -> list[str]:
    """Colonne feature per gruppo: stats, uo, h2h, mkt, form, pit, xg."""
    cols: list[str] = []
    stat = [c for c in frame.columns if c.endswith("_stat")]
    for g in groups:
        if g == "stats":
            cols += [c for c in stat if c not in ("mean_expected_goals_home_stat", "mean_expected_goals_away_stat",
                                                    "mean_expected_goals_diff_stat")]
        elif g == "xg":
            cols += ["mean_expected_goals_home_stat", "mean_expected_goals_away_stat", "mean_expected_goals_diff_stat", "xg_available"]
        elif g == "uo":
            cols += ["prob_norm_over_2_5", "odds_mean_over_2_5", "odds_mean_under_2_5", "overround"]
        elif g == "uo_lines":
            cols += ["prob_norm_over_1_5", "prob_norm_over_3_5"]
        elif g == "h2h":
            cols += ["prob_norm_home", "prob_norm_draw", "prob_norm_away"]
        elif g == "mkt":
            cols += ["mkt_lam_total", "mkt_share_home", "mkt_lam_home", "mkt_lam_away"]
        elif g == "form":
            cols += ["form_gf_10_home", "form_ga_10_home", "form_gf_5_home", "form_ga_5_home",
                     "form_gf_10_away", "form_ga_10_away", "form_gf_5_away", "form_ga_5_away",
                     "form_over25_rate_home", "form_over25_rate_away", "form_btts_rate_home", "form_btts_rate_away",
                     "form_total_goals_avg", "league_home_goals", "league_away_goals"]
        elif g == "poi":
            cols += ["poi_lambda_home", "poi_lambda_away", "poi_lambda_total"]
        elif g == "pit":
            cols += ["elo_diff", "elo_exp_home", "dc_lambda_home", "dc_lambda_away"]
        else:
            raise ValueError(g)
    return [c for c in dict.fromkeys(cols) if c in frame.columns]


def prepare_xg(frame: pd.DataFrame) -> pd.DataFrame:
    """xG medio 0 = assente (vedi `mask_missing_xg`): vuoto + colonna `xg_available`."""
    return mask_missing_xg(frame)


# ---------------------------------------------------------------------------
# Profilo `goal_dist_v1`: SOLO quote (nessuna statistica, nessuno storico).
# Stesso codice in training e in previsione: il serving costruisce la riga con
# `goal_dist_prediction_row` e il training con `build_goal_dist_dataset`, che la
# richiama partita per partita.
# ---------------------------------------------------------------------------
GOAL_DIST_FEATURES: list[str] = [
    "mkt_lam_total", "mkt_share_home",
    "prob_norm_over_2_5", "prob_norm_home", "prob_norm_draw", "prob_norm_away",
]
# Colonne di quote tenute nella riga solo per il confronto col mercato (non sono feature).
GOAL_DIST_MARKET_COLUMNS: list[str] = ["prob_norm_over_1_5", "prob_norm_over_3_5", "prob_norm_goal"]
GOAL_DIST_LINE_ODDS: dict[str, str] = {
    "under_over_1_5": "prob_norm_over_1_5",
    "under_over_2_5": "prob_norm_over_2_5",
    "under_over_3_5": "prob_norm_over_3_5",
    "goal_no_goal": "prob_norm_goal",
}
GOAL_DIST_TARGET_BY_MARKET: dict[str, str] = {
    "goal_no_goal": "btts",
    "under_over_1_5": "over_1_5",
    "under_over_2_5": "over_2_5",
    "under_over_3_5": "over_3_5",
}


def goal_dist_prediction_row(match: dict[str, Any], service: Optional[FilterMarketService] = None) -> Optional[dict]:
    """Riga di quote della partita (U/O 2,5 + 1X2 + linee vicine) con i gol attesi impliciti.
    None se mancano le quote U/O 2,5 (senza di quelle non c'e' il totale atteso)."""
    svc = service or FilterMarketService()
    base = svc._build_row(match=match, market=BASE_MARKET, with_target=False, keep_missing=True)
    if not base:
        return None
    row: dict[str, Any] = {k: base.get(k) for k in META_COLUMNS}
    row["market"] = "goal_model"
    row["prob_norm_over_2_5"] = base.get("prob_norm_over_2_5", np.nan)
    for market, columns in EXTRA_ODDS.items():
        extra = svc._build_row(match=match, market=market, with_target=False, keep_missing=True) or {}
        for col in columns:
            row[col] = extra.get(col, np.nan)
    frame = pd.DataFrame([row])
    frame = _with_market_lambdas(frame)
    out = frame.iloc[0].to_dict()
    if not (out.get("mkt_lam_total") and np.isfinite(out["mkt_lam_total"])):
        return None
    return out


def _with_market_lambdas(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in ("prob_norm_home", "prob_norm_draw", "prob_norm_away", "prob_norm_over_2_5"):
        out[col] = pd.to_numeric(out.get(col), errors="coerce")
        out.loc[~((out[col] > 0) & (out[col] < 1)), col] = np.nan
    implied = market_implied_lambdas(
        out["prob_norm_over_2_5"].to_numpy(), out["prob_norm_home"].to_numpy(),
        out["prob_norm_draw"].to_numpy(), out["prob_norm_away"].to_numpy(),
    )
    for col in implied.columns:
        out[col] = implied[col].to_numpy()
    return out


def build_goal_dist_dataset(matches: list[dict[str, Any]], service: Optional[FilterMarketService] = None) -> pd.DataFrame:
    """Dataset di training del profilo `goal_dist_v1`: una riga per partita finita con
    quote U/O 2,5 e gol noti. Colonne: meta, feature (mancanti = 0 come in `build_dataset`),
    quote di confronto (vuote se assenti), gol (`GOALS_*_COL`) e `y_*` per mercato."""
    svc = service or FilterMarketService()
    rows = []
    for match in matches:
        sh, sa = svc._resolve_team_stats(match=match, with_full_stats=True)
        if not sh or not sa or sh.get("score_ft") is None or sa.get("score_ft") is None:
            continue
        row = goal_dist_prediction_row(match, svc)
        if row is None:
            continue
        row[GOALS_HOME_COL] = int(sh["score_ft"])
        row[GOALS_AWAY_COL] = int(sa["score_ft"])
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    frame["prediction_at"] = pd.to_datetime(frame["prediction_at"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["prediction_at"]).sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    frame["id_fixture"] = frame["id_fixture"].astype(int)
    frame = add_targets(frame)
    frame[GOAL_DIST_FEATURES] = frame[GOAL_DIST_FEATURES].fillna(0.0)
    return frame
