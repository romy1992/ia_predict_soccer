"""Dataset di training per profilo di feature (agente calcio-integrazione).

`build_profile_dataset` e' l'UNICO punto in cui `train_market` sceglie come
costruire le righe di un mercato: `legacy` = `FilterMarketService.build_dataset`
(invariato), gli altri profili sono definiti in
`src/ml/serving/feature_profiles.py` e qui si costruisce il dataset che
rispecchia, riga per riga, la stessa trasformazione applicata in previsione.

Il formato di uscita e' quello di `build_dataset`: metadati
(`id_fixture`, `season`, `league`, `market`, `prediction_at`), feature con i
mancanti a 0, target `y`. Il profilo `dc_from_1x2_v1` aggiunge `y_1x2`
(0 casa, 1 pareggio, 2 trasferta), usata SOLO come target del modello a tre
classi (`Derived1x2Binary`), mai come feature.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.ml.markets.esiti_derivations import label_1x2
from src.ml.markets.goal_no_goal_wide import build_wide_rows
from src.ml.serving.feature_profiles import (
    CORNERS_DIST_MARKETS,
    FEATURE_SET_CORNERS_DIST,
    FEATURE_SET_DC_FROM_1X2,
    FEATURE_SET_FROM_1X2_LOGIT,
    FEATURE_SET_GG_WIDE,
    FEATURE_SET_GOAL_DIST,
    FEATURE_SET_LEGACY,
    FEATURE_SET_XG_NAN,
    LABEL_1X2_COLUMN,
    apply_feature_set,
    source_market,
)
from src.service_ia.training.market_service.filter_market_service import FilterMarketService


def build_1x2_rows(matches: list[dict], service: Optional[FilterMarketService] = None) -> pd.DataFrame:
    """Righe h2h (quote 1X2 per esito + statistiche stagionali) con target
    dc (`y` = casa >= trasferta) e target a tre classi (`y_1x2`). Mancanti = 0
    come in `build_dataset`. Scarta le partite senza quote 1X2 o senza gol."""
    svc = service or FilterMarketService()
    rows = []
    for match in matches:
        row = svc._build_row(match=match, market="h2h", with_target=False, keep_missing=False)
        if not row:
            continue
        stat_home, stat_away = svc._resolve_team_stats(match=match, with_full_stats=True)
        if not stat_home or not stat_away:
            continue
        goals_home, goals_away = stat_home.get("score_ft"), stat_away.get("score_ft")
        if goals_home is None or goals_away is None:
            continue
        label = int(label_1x2(goals_home, goals_away))
        row["market"] = "dc"
        row[LABEL_1X2_COLUMN] = label
        row["y"] = int(label in (0, 1))
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0)
    frame[LABEL_1X2_COLUMN] = frame[LABEL_1X2_COLUMN].astype(int)
    return frame


def build_profile_dataset(
    service: FilterMarketService,
    market: str,
    seasons: Optional[list[int]],
    feature_set: str,
) -> pd.DataFrame:
    if feature_set == FEATURE_SET_LEGACY:
        return service.build_dataset(market=market, seasons=seasons)

    if feature_set == FEATURE_SET_XG_NAN:
        frame = service.build_dataset(market=market, seasons=seasons)
        return frame if frame.empty else apply_feature_set(frame, feature_set)

    if feature_set == FEATURE_SET_GG_WIDE:
        if source_market(market, feature_set) != "under_over_2_5":
            raise ValueError(f"profilo {feature_set} non applicabile a {market}")
        frame = build_wide_rows(service._search_matches(seasons=seasons, status="FT"), service=service, keep_missing=False)
        if frame.empty:
            return frame
        frame["market"] = market
        return frame.fillna(0)

    if feature_set == FEATURE_SET_GOAL_DIST:
        from src.ml.markets.goal_model.dataset import build_goal_dist_dataset

        return build_goal_dist_dataset(service._search_matches(seasons=seasons, status="FT"), service=service)

    if feature_set == FEATURE_SET_CORNERS_DIST:
        if market not in CORNERS_DIST_MARKETS:
            raise ValueError(f"profilo {feature_set} non applicabile a {market}")
        from src.ml.markets.corner_model.dataset import build_corner_dist_dataset

        # Una riga per partita finita con corner noti (anche senza quote corner: servono allo stadio 1);
        # le medie stagionali non servono, quindi non si scartano le partite che non le hanno.
        matches = service._search_matches(seasons=seasons, status="FT", require_mean_statistics=False)
        return build_corner_dist_dataset(matches, service=service)

    if feature_set == FEATURE_SET_DC_FROM_1X2:
        return build_1x2_rows(service._search_matches(seasons=seasons, status="FT"), service=service)

    if feature_set == FEATURE_SET_FROM_1X2_LOGIT:
        frame = build_1x2_rows(service._search_matches(seasons=seasons, status="FT"), service=service)
        if frame.empty:
            return frame
        # Stesse righe e colonne del profilo dc; cambia solo il target binario del mercato.
        if market == "h2h":
            frame["y"] = (frame[LABEL_1X2_COLUMN] == 0).astype(int)
        elif market != "dc":
            raise ValueError(f"profilo {feature_set} non applicabile a {market}")
        frame["market"] = market
        return frame

    raise ValueError(f"feature_set non gestito: {feature_set}")
