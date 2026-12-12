"""Quote del risultato esatto e dei gol per squadra, riassunte per esito (tabella `odds_score_market`).

API-Football manda questi mercati nella stessa risposta di `/odds?fixture=` che gli import gia'
scaricano: nessuna chiamata in piu'. Non vanno in `odds_snapshot`, che ha una riga per bookmaker e
per aggiornamento: 27 risultati x ~9 bookmaker sono ~330 righe a ogni aggiornamento, su una tabella
che occupa gia' due terzi del database. Non vanno nemmeno nella riga piatta `odds`, dove
diventerebbero colonne di feature. Qui c'e' una riga per esito e partita, con mediana, massimo e
probabilita' implicita media fra i bookmaker: all'apertura (la prima volta che la quota compare) e
all'ultimo aggiornamento prima del calcio d'inizio.

Servono a riaddestrare il modello dei gol (risultato esatto e mercati derivati): oggi lo storico ha
le quote dei gol per squadra solo nell'1,6% delle partite e nessuna quota del risultato esatto.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from statistics import median
from typing import Any, Optional

# Bet id API-Sports (src/service_ia/json/base_bet.json) -> mercato salvato.
SCORE_MARKET_BETS = {
    10: "exact_score",  # "1:0", "2:1", ...
    16: "team_total_home",  # "Over 1.5" / "Under 1.5" sui gol della squadra di casa
    17: "team_total_away",
    40: "team_goals_home",  # gol esatti della squadra di casa: "0", "1", "more 2", ...
    41: "team_goals_away",
}
# Risultati esatti oltre i 6 gol di una squadra: li elenca un solo bookmaker (fino a 10-x), a quote
# da centinaia, inutili per il modello e solo righe in piu'.
MAX_EXACT_SCORE_GOALS = 6
_SCORE = re.compile(r"^(\d+):(\d+)$")
# Solo quote pre-partita: a partita iniziata l'ultimo valore salvato resta quello di chiusura.
PRE_MATCH_STATUSES = frozenset({"NS", "TBD"})


def _parse_update(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _odd(value: Any) -> Optional[float]:
    try:
        odd = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return odd if odd > 1.0 else None


def _line(outcome: str) -> str:
    found = re.findall(r"([0-9]+(?:\.[0-9]+)?)", outcome)
    return found[-1] if found else ""


def _keep_score(outcome: str) -> bool:
    score = _SCORE.match(outcome)
    return bool(score) and max(int(score.group(1)), int(score.group(2))) <= MAX_EXACT_SCORE_GOALS


def summarize_score_odds(id_match: Optional[str], id_fixture: int, fixture_bookmakers: list[dict]) -> list[dict]:
    """Una riga per (mercato, linea, esito) con le quote di tutti i bookmaker riassunte."""
    if not fixture_bookmakers or not isinstance(fixture_bookmakers[0], dict):
        return []
    payload = fixture_bookmakers[0]
    captured_at = _parse_update(payload.get("update")) or datetime.now(timezone.utc)

    prices: dict[tuple[str, str, str], dict[str, float]] = {}
    for bookmaker in payload.get("bookmakers") or []:
        name = bookmaker.get("name") or "unknown"
        for bet in bookmaker.get("bets") or []:
            try:
                market = SCORE_MARKET_BETS.get(int(bet.get("id")))
            except (TypeError, ValueError):
                continue
            if not market:
                continue
            for value in bet.get("values") or []:
                raw = value.get("value")
                outcome = "" if raw is None else str(raw).strip()
                odd = _odd(value.get("odd"))
                if not outcome or odd is None:
                    continue
                if market == "exact_score" and not _keep_score(outcome):
                    continue
                line = _line(outcome) if market.startswith("team_total_") else ""
                prices.setdefault((market, line, outcome), {})[name] = odd

    rows = []
    for (market, line, outcome), by_bookmaker in sorted(prices.items()):
        odds = list(by_bookmaker.values())
        rows.append({
            "fixture_id": int(id_fixture),
            "market": market,
            "line": line,
            "outcome": outcome,
            "id_match": id_match,
            "bookmakers": len(odds),
            "odd_median": round(float(median(odds)), 4),
            "odd_max": max(odds),
            "implied_mean": round(sum(1.0 / odd for odd in odds) / len(odds), 6),
            "captured_at": captured_at,
        })
    return rows
