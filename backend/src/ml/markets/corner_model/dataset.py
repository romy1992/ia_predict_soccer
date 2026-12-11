"""Riga di feature del profilo `corners_dist_v1`: UNA riga per partita, stessa funzione in training
e in previsione (`corner_dist_prediction_row`; il training la richiama partita per partita).

Contenuto, tutto PRE-partita e calcolabile dal DB per una partita futura:
- forma corner, medie di lega, rating online (`history.CornerHistory`, solo partite precedenti);
- gol attesi impliciti nelle quote gol (U/O 2,5 + 1X2, stessa funzione del profilo `goal_dist_v1`);
- corner attesi impliciti nelle quote corner: SOLO quote sports-api (le chiavi `corner_*` di odds-api
  sono placeholder costanti per ogni bookmaker, Pinnacle compreso), senza i bookmaker contaminati,
  sole linee .5, margine proporzionale tolto per bookmaker e mediato fra bookmaker;
- probabilita' senza margine per linea (`prob_norm_corners_over_*`): solo per il confronto col
  bookmaker, non sono feature.
I valori mancanti restano vuoti (NaN): il modello li imputa. In serving il frame passa da
`fillna(0)`: per il modello 0 = mancante (tutte le feature sono positive).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import nbinom, poisson

from src.ml.features.sportapi7_form import CORNER_S7_FEATURES, SportApi7Form, get_cached_form, load_form
from src.ml.markets.corner_model.distribution import TOTAL_LINES, line_label
from src.ml.markets.corner_model.history import HISTORY_FEATURES, CornerHistory, get_cached_corner_history
from src.ml.markets.corner_model.model import CORNERS_AWAY_COL, CORNERS_HOME_COL
from src.ml.serving.feature_profiles import CORNERS_DIST_SOURCE_MARKET

# Da `corners_market.py`: quote placeholder costanti (overround identico su migliaia di partite).
CONTAMINATED_BOOKMAKERS = frozenset({"BetMGM", "BetRivers", "Bovada"})
ODDS_API_SOURCE = "odds-api"
ODDS_API_KEY_PREFIX = "corner_"
# Chiavi sports-api: "over 9.5_Bet365", "under 9.5_Bet365" (a volte con "corner " davanti).
SPORTS_API_KEY = re.compile(r"^(?:corner )?(over|under) ([0-9]+(?:\.[0-9]+)?)_(.+)$", re.IGNORECASE)
MAIN_LINE_RANGE = (6.5, 14.5)
LADDER_SIZE = 40.0  # dispersione fissa della Binomiale Negativa usata per leggere la scala di linee
_MU_GRID = np.linspace(5.0, 16.0, 111)

META_COLUMNS = ["id_fixture", "season", "league", "market", "prediction_at"]
GOAL_ODDS_FEATURES = ["mkt_lam_home", "mkt_lam_away", "mkt_lam_total", "prob_norm_home", "prob_norm_away"]
CORNER_ODDS_FEATURES = ["mkt_c_lam", "mkt_c_mu_ladder"]
STAGE1_FEATURES = list(HISTORY_FEATURES) + GOAL_ODDS_FEATURES
# Forma recente da statistiche SportAPI7 (corner, cross tentati, tocchi in area avversaria): nello stadio 1
# dei modelli addestrati dal 2026-12-11 (`training.default_estimator`). STAGE1_FEATURES resta invariata:
# i modelli gia' salvati senza elenco esplicito la leggono da qui.
S7_STAGE1_FEATURES: list[str] = list(CORNER_S7_FEATURES)
CORNERS_DIST_FEATURES: list[str] = STAGE1_FEATURES + S7_STAGE1_FEATURES + CORNER_ODDS_FEATURES
# Informative (non feature): linea principale e numero di bookmaker; probabilita' senza margine per linea.
CORNER_ODDS_INFO = ["mkt_c_line", "mkt_c_nbook"]
CORNERS_MARKET_COLUMNS = [f"prob_norm_corners_over_{line_label(line)}" for line in TOTAL_LINES]

CORNERS_DIST_LINE_BY_MARKET: dict[str, float] = {
    "corners_line_8_5": 8.5,
    "corners_line_9_5": 9.5,
    "corners_line_10_5": 10.5,
    "corners_line_11_5": 11.5,
}


def _odds_dict(value: Any) -> Optional[dict]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) and value else None


def corner_book_lines(match: dict[str, Any]) -> pd.DataFrame:
    """Probabilita' senza margine per linea .5 (media fra bookmaker puliti): colonne
    line, p_book, n_book. Vuoto se la partita non ha quote corner sports-api."""
    rows = []
    for odds in match.get("odds") or []:
        if not isinstance(odds, dict) or str(odds.get("odds_from") or "").lower() == ODDS_API_SOURCE:
            continue
        corners = _odds_dict(odds.get("corners"))
        if not corners:
            continue
        for key, value in corners.items():
            if str(key).startswith(ODDS_API_KEY_PREFIX):
                continue
            m = SPORTS_API_KEY.match(str(key).strip())
            if not m:
                continue
            try:
                price = float(value)
            except (TypeError, ValueError):
                continue
            rows.append((m.group(3).strip(), float(m.group(2)), m.group(1).lower(), price))
    if not rows:
        return pd.DataFrame(columns=["line", "p_book", "n_book"])
    long = pd.DataFrame(rows, columns=["bookmaker", "line", "side", "price"])
    long = long[~long["bookmaker"].isin(CONTAMINATED_BOOKMAKERS) & ((long["line"] % 1) == 0.5)]
    wide = long.pivot_table(index=["bookmaker", "line"], columns="side", values="price", aggfunc="first")
    if wide.empty or "over" not in wide.columns or "under" not in wide.columns:
        return pd.DataFrame(columns=["line", "p_book", "n_book"])
    wide = wide.dropna(subset=["over", "under"])
    wide = wide[(wide["over"] > 1.0) & (wide["under"] > 1.0)]
    margin = 1.0 / wide["over"] + 1.0 / wide["under"] - 1.0
    wide = wide[(margin > -0.01) & (margin < 0.25)]
    if wide.empty:
        return pd.DataFrame(columns=["line", "p_book", "n_book"])
    p = (1.0 / wide["over"]) / (1.0 / wide["over"] + 1.0 / wide["under"])
    agg = p.groupby(level="line").agg(["mean", "size"]).reset_index()
    return agg.rename(columns={"mean": "p_book", "size": "n_book"})


def implied_lambda_poisson(line: float, p_over: float) -> float:
    if not (0.02 < p_over < 0.98):
        return np.nan
    try:
        return float(brentq(lambda lam: poisson.sf(np.floor(line), lam) - p_over, 0.5, 40.0))
    except ValueError:
        return np.nan


def implied_mu_ladder(lines: np.ndarray, probs: np.ndarray, weights: np.ndarray, size: float = LADDER_SIZE) -> float:
    """Media della Binomiale Negativa (dispersione fissa) piu' vicina, in logit, a tutte le linee quotate."""
    target = np.log(probs / (1.0 - probs))

    def losses(grid: np.ndarray) -> np.ndarray:
        p = nbinom.sf(np.floor(lines)[None, :], size, size / (size + grid[:, None]))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return (weights[None, :] * (np.log(p / (1 - p)) - target[None, :]) ** 2).sum(axis=1)

    m0 = _MU_GRID[int(np.argmin(losses(_MU_GRID)))]
    fine = np.linspace(m0 - 0.1, m0 + 0.1, 41)
    return float(fine[int(np.argmin(losses(fine)))])


def corner_odds_features(match: dict[str, Any]) -> dict[str, float]:
    """Corner attesi impliciti nelle quote (linea principale e scala di linee) + probabilita' per linea."""
    out: dict[str, float] = {c: np.nan for c in CORNER_ODDS_FEATURES + CORNER_ODDS_INFO + CORNERS_MARKET_COLUMNS}
    book = corner_book_lines(match)
    if book.empty:
        return out
    for line in TOTAL_LINES:
        hit = book[np.isclose(book["line"], line)]
        if not hit.empty:
            out[f"prob_norm_corners_over_{line_label(line)}"] = float(hit["p_book"].iloc[0])
    d = book[(book["p_book"] > 0.03) & (book["p_book"] < 0.97)
             & (book["line"] >= MAIN_LINE_RANGE[0]) & (book["line"] <= MAIN_LINE_RANGE[1])]
    if d.empty:
        return out
    main = d.iloc[int((d["p_book"] - 0.5).abs().to_numpy().argmin())]
    out["mkt_c_line"] = float(main["line"])
    out["mkt_c_nbook"] = float(main["n_book"])
    out["mkt_c_lam"] = implied_lambda_poisson(float(main["line"]), float(main["p_book"]))
    ladder = d[(d["p_book"] > 0.08) & (d["p_book"] < 0.92)]
    if len(ladder) >= 2:
        out["mkt_c_mu_ladder"] = implied_mu_ladder(
            ladder["line"].to_numpy(dtype=float), ladder["p_book"].to_numpy(dtype=float), ladder["n_book"].to_numpy(dtype=float)
        )
    return out


def _goal_odds_features(match: dict[str, Any], service) -> dict[str, float]:
    from src.ml.markets.goal_model.dataset import goal_dist_prediction_row

    try:
        row = goal_dist_prediction_row(match, service) or {}
    except Exception:  # quote gol illeggibili: il modello imputa
        row = {}
    return {c: row.get(c, np.nan) for c in GOAL_ODDS_FEATURES}


def _meta(match: dict[str, Any]) -> dict[str, Any]:
    return {
        "id_fixture": match.get("id_fixture"),
        "season": match.get("season"),
        "league": match.get("current_league"),
        "market": CORNERS_DIST_SOURCE_MARKET,
        "prediction_at": match.get("date_match"),
    }


def _history_frame(metas: list[dict[str, Any]], matches: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({
        "id_fixture": pd.to_numeric(pd.Series([m["id_fixture"] for m in metas]), errors="coerce"),
        "date": [m["prediction_at"] for m in metas],
        "home": [x.get("id_team_home") for x in matches],
        "away": [x.get("id_team_away") for x in matches],
        "league": [m["league"] for m in metas],
    })


def _usable(row: dict[str, Any]) -> bool:
    """Serve almeno il mercato corner oppure la forma di entrambe le squadre."""
    has_odds = np.isfinite(row.get("mkt_c_lam", np.nan))
    has_form = np.isfinite(row.get("cf10_h", np.nan)) and np.isfinite(row.get("cf10_a", np.nan))
    return bool(has_odds or has_form)


def _s7_features(form: Optional[SportApi7Form], frame: pd.DataFrame) -> Optional[pd.DataFrame]:
    if form is None or frame.empty:
        return None
    try:
        return form.features(frame)
    except Exception:  # statistiche SportAPI7 illeggibili: feature vuote, il modello imputa
        return None


def corner_dist_rows(
    matches: list[dict[str, Any]], service=None, history: Optional[CornerHistory] = None,
    s7_form: Optional[SportApi7Form] = None,
) -> list[Optional[dict[str, Any]]]:
    """Righe (o None se inutilizzabili) per piu' partite gia' convertite in dict."""
    if service is None:
        from src.service_ia.training.market_service.filter_market_service import FilterMarketService

        service = FilterMarketService()
    metas = [_meta(m) for m in matches]
    hist_feats = s7_feats = None
    if matches:
        frame = _history_frame(metas, matches)
        if history is not None:
            hist_feats = history.features(frame)
        s7_feats = _s7_features(s7_form, frame)
    out: list[Optional[dict[str, Any]]] = []
    for pos, (match, meta) in enumerate(zip(matches, metas)):
        row = dict(meta)
        if hist_feats is not None:
            row.update(hist_feats.iloc[pos].to_dict())
        else:
            row.update({c: np.nan for c in HISTORY_FEATURES})
        if s7_feats is not None:
            row.update(s7_feats.iloc[pos].to_dict())
        else:
            row.update({c: np.nan for c in S7_STAGE1_FEATURES})
        row.update(_goal_odds_features(match, service))
        row.update(corner_odds_features(match))
        out.append(row if _usable(row) else None)
    return out


def corner_dist_prediction_row(
    match: dict[str, Any], service=None, history: Optional[CornerHistory] = None
) -> Optional[dict[str, Any]]:
    """Riga di previsione di UNA partita (serving): storico dalla cache di modulo."""
    return corner_dist_rows([match], service=service, history=history or get_cached_corner_history(),
                            s7_form=get_cached_form())[0]


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    total = out[CORNERS_HOME_COL] + out[CORNERS_AWAY_COL]
    for line in TOTAL_LINES:
        out[f"y_over_{line_label(line)}"] = (total > line).astype(int)
    return out


def build_corner_dist_dataset(
    matches: list[dict[str, Any]], service=None, history: Optional[CornerHistory] = None
) -> pd.DataFrame:
    """Dataset di training: partite finite con corner noti (0-0 scartati: dato mancante). Colonne:
    meta, feature (vuote se mancanti), quote di confronto, corner reali (`CORNERS_*_COL`), `y_over_*`."""
    from src.service_ia.training.market_service.filter_market_service import FilterMarketService

    svc = service or FilterMarketService()
    kept, targets = [], []
    for match in matches:
        sh, sa = svc._resolve_team_stats(match=match, with_full_stats=True)
        if not sh or not sa or sh.get("corners") is None or sa.get("corners") is None:
            continue
        ch, ca = int(sh["corners"]), int(sa["corners"])
        if ch == 0 and ca == 0:
            continue
        kept.append(match)
        targets.append((ch, ca))
    if not kept:
        return pd.DataFrame()
    if history is None:
        from src.ml.markets.corner_model.history import load_history_frame

        history = CornerHistory(load_history_frame())
    try:
        s7_form = load_form()
    except Exception:  # tabella assente o DB irraggiungibile: colonne vuote
        s7_form = None
    rows = []
    for row, (ch, ca) in zip(corner_dist_rows(kept, service=svc, history=history, s7_form=s7_form), targets):
        if row is None:
            continue
        row[CORNERS_HOME_COL], row[CORNERS_AWAY_COL] = ch, ca
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    frame["prediction_at"] = pd.to_datetime(frame["prediction_at"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["prediction_at", "id_fixture"])
    frame["id_fixture"] = frame["id_fixture"].astype("int64")
    frame = frame.drop_duplicates("id_fixture").sort_values(["prediction_at", "id_fixture"]).reset_index(drop=True)
    return add_targets(frame)
