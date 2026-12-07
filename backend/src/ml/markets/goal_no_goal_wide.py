"""Dataset largo per Goal/No Goal (agente calcio-gol, 2026-12-07).

Il modello in produzione usa 6 colonne di sole quote Goal/No Goal: esistono
solo su ~2.100 partite (il lato "goal" non e' stato scritto a DB fino al fix
del 2026-09-08). Qui si costruiscono le righe sulle partite che hanno le quote
Under/Over 2,5 e le statistiche stagionali (~16.000), col target Goal letto
dai gol veri (`score_ft` delle due squadre), che coincide al 100% col target
delle righe con quote Goal/No Goal.

Sugli stessi fold temporali (test = le 2.081 partite con quote GG, training
solo su partite precedenti) questo dataset batte le 6 quote: log loss -0,012,
Brier -0,0042, ECE -0,014, 4 fold su 5, e pareggia il mercato senza margine
(vedi docs/piano-miglioramento/agenti/calcio-gol.md). Funziona anche dove le
quote Goal/No Goal mancano.

Nessuna feature dipende dal risultato: le righe sono costruite con
`FilterMarketService._build_row(..., with_target=False)` (quote + medie
stagionali PRECEDENTI alla partita); il target e' aggiunto a parte.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.service_ia.training.market_service.filter_market_service import FilterMarketService

QUOTE_MARKET = "under_over_2_5"
TARGET_MARKET = "goal_no_goal"
WIDE_MARKET_NAME = "goal_no_goal_wide"


def build_wide_rows(matches: list[dict], service: Optional[FilterMarketService] = None,
                    keep_missing: bool = True) -> pd.DataFrame:
    """Righe (feature U/O 2,5 + statistiche, target Goal) da partite gia'
    convertite in dict (`convert_orm_match_to_dict`). Scarta le partite senza
    quote U/O 2,5 o senza gol per entrambe le squadre."""
    svc = service or FilterMarketService()
    rows = []
    for match in matches:
        row = svc._build_row(match=match, market=QUOTE_MARKET, with_target=False, keep_missing=keep_missing)
        if not row:
            continue
        stat_home, stat_away = svc._resolve_team_stats(match=match, with_full_stats=True)
        if not stat_home or not stat_away:
            continue
        target = svc._label_by_market(TARGET_MARKET, stat_home, stat_away)
        if target is None:
            continue
        row["market"] = WIDE_MARKET_NAME
        row["y"] = int(target)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def build_wide_dataset(seasons: Optional[list[int]] = None, service: Optional[FilterMarketService] = None,
                       keep_missing: bool = True) -> pd.DataFrame:
    """Come `build_wide_rows` partendo dal DB (partite FT con statistiche, quote e medie)."""
    svc = service or FilterMarketService()
    return build_wide_rows(svc._search_matches(seasons=seasons, status="FT"), service=svc, keep_missing=keep_missing)
