"""Gol attesi dalle quote per il modello marcatori (2026-12-09).

Stessa fonte del modello gol `goal_dist_v1`: quote Under/Over 2,5 e 1X2 senza margine ->
`market_implied_lambdas` (gol attesi di casa e trasferta). Dai gol attesi della squadra del
giocatore si ricavano 5 colonne in piu' rispetto a v3.

Prova walk-forward in locale (4 fold espansivi, 189.647 righe giocatore-partita, voting):
log loss 0,26151 -> 0,26056 (IC 95% del delta [-0,00111; -0,00076]), 4 fold su 4, AUC 0,748 -> 0,751.
Dove le quote mancano (circa 16% delle righe) il modello con le quote va un filo peggio (+0,0008):
per quelle righe il bundle usa un modello di riserva addestrato senza queste colonne
(`model_store.train_bundle`)."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

MARKET_FEATURES = ["team_lam_mkt", "opp_lam_mkt", "mkt_known", "mkt_team_ratio", "p_poisson_mkt"]
_CHUNK = 2000


def fixture_market_lambdas(session: Session, fixture_ids: Iterable[int]) -> pd.DataFrame:
    """Gol attesi dalle quote per ogni partita (`fixture_id`, `mkt_lam_home`, `mkt_lam_away`).
    Le partite senza quote Under/Over 2,5 non compaiono."""
    from src.ml.markets.goal_model.dataset import goal_dist_prediction_row
    from src.service_ia.model.match import Match, Odds
    from src.service_ia.training.market_service.filter_market_service import FilterMarketService

    ids = sorted({int(f) for f in fixture_ids})
    svc = FilterMarketService()
    out: list[tuple[int, float, float]] = []
    seen: set[int] = set()
    for start in range(0, len(ids), _CHUNK):
        rows = session.execute(
            select(Match.id_fixture, Match.date_match, Match.season, Match.current_league,
                   Odds.h2h, Odds.under_over_2_5)
            .join(Odds, Odds.id_match == Match.id_match_fk)
            .where(Match.id_fixture.in_(ids[start:start + _CHUNK]), Odds.under_over_2_5.isnot(None))
        ).all()
        for r in rows:
            fid = int(r.id_fixture)
            if fid in seen:
                continue
            match = {
                "id_fixture": fid, "date_match": r.date_match, "season": r.season,
                "current_league": r.current_league,
                "odds": [{"h2h": r.h2h, "under_over_2_5": r.under_over_2_5}],
            }
            row = goal_dist_prediction_row(match, svc)
            if row is None:
                continue
            seen.add(fid)
            out.append((fid, float(row["mkt_lam_home"]), float(row["mkt_lam_away"])))
    return pd.DataFrame(out, columns=["fixture_id", "mkt_lam_home", "mkt_lam_away"])


def add_market_features(frame: pd.DataFrame, lambdas: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge `MARKET_FEATURES` (righe senza quote: valori vuoti e `mkt_known` = 0)."""
    out = frame.drop(columns=[c for c in MARKET_FEATURES if c in frame.columns])
    lam = lambdas.drop_duplicates("fixture_id").set_index("fixture_id")
    fid = out["fixture_id"].astype(int)
    lam_home = fid.map(lam["mkt_lam_home"]).to_numpy(dtype=float)
    lam_away = fid.map(lam["mkt_lam_away"]).to_numpy(dtype=float)
    home = out["is_home"].to_numpy() == 1
    out["team_lam_mkt"] = np.where(home, lam_home, lam_away)
    out["opp_lam_mkt"] = np.where(home, lam_away, lam_home)
    out["mkt_known"] = np.isfinite(out["team_lam_mkt"].to_numpy()).astype(int)
    # Prior Poisson: tasso del giocatore (gol/90, ristretto) x minuti attesi x forza della squadra in
    # QUESTA partita rispetto alla sua media recente (gol fatti nelle ultime 10).
    min_frac = (out["avg_minutes_last5"].fillna(0) / 90).clip(0, 1)
    out["mkt_team_ratio"] = out["team_lam_mkt"] / out["team_gf10"].clip(lower=0.3)
    out["p_poisson_mkt"] = 1 - np.exp(-out["rate_last10_shrunk"].fillna(0) * min_frac * out["mkt_team_ratio"])
    return out
