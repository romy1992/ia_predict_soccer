"""Forma recente da statistiche SportAPI7 (`sportapi7_match_stats`): stesso calcolo in training e serving.

Per ogni squadra, dopo ogni partita: media delle ultime `WINDOW` partite (fatte e subite). Una partita da
prevedere usa lo stato DOPO l'ultima partita della squadra giocata PRIMA del suo inizio (mai la stessa
partita ne' quelle successive), con almeno `MIN_MATCHES` partite e l'ultima entro `MAX_AGE_DAYS`;
altrimenti la feature e' vuota. Per la partita: valore casa = (fatti casa + subiti trasferta) / 2,
trasferta = (fatti trasferta + subiti casa) / 2.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Sequence

import numpy as np
import pandas as pd

WINDOW = 10
MIN_MATCHES = 3
MAX_AGE_DAYS = 120
CORNER_STATS = ("corners", "cross", "box_touch")
CORNER_S7_FEATURES: list[str] = [f"s7_{stat}_{side}" for stat in CORNER_STATS for side in ("h", "a")]

_CACHE_TTL_SECONDS = 1800.0
_cache: dict[str, object] = {}
_lock = threading.Lock()


def team_match_frame(rows: pd.DataFrame, stats: Sequence[str] = CORNER_STATS) -> pd.DataFrame:
    """Da righe (home, away, id_team_home, id_team_away, date_match) a una riga per squadra e partita."""
    out = []
    for side, other, team in (("home", "away", "id_team_home"), ("away", "home", "id_team_away")):
        part = pd.DataFrame({"team": pd.to_numeric(rows[team], errors="coerce"),
                             "kickoff": pd.to_datetime(rows["date_match"], utc=True, errors="coerce")})
        for stat in stats:
            part[f"{stat}_for"] = pd.to_numeric(rows[side].map(lambda d, s=stat: (d or {}).get(s)), errors="coerce")
            part[f"{stat}_against"] = pd.to_numeric(rows[other].map(lambda d, s=stat: (d or {}).get(s)), errors="coerce")
        out.append(part)
    frame = pd.concat(out, ignore_index=True).dropna(subset=["team", "kickoff"])
    frame["team"] = frame["team"].astype(int)
    return frame.sort_values(["team", "kickoff"]).reset_index(drop=True)


class SportApi7Form:
    def __init__(self, team_match: pd.DataFrame, stats: Sequence[str] = CORNER_STATS):
        self.stats = tuple(stats)
        cols = [f"{s}_{k}" for s in self.stats for k in ("for", "against")]
        tm = team_match.sort_values(["team", "kickoff"]).reset_index(drop=True)
        state = tm[["team", "kickoff"]].copy()
        if len(tm):
            rolled = tm.groupby("team", sort=False)[cols].rolling(WINDOW, min_periods=1).mean()
            state[cols] = rolled.reset_index(level=0, drop=True)[cols]
            state["n"] = tm.groupby("team", sort=False).cumcount() + 1
            state.loc[state["n"] < MIN_MATCHES, cols] = np.nan
        else:
            for c in cols + ["n"]:
                state[c] = pd.Series(dtype=float)
        self._cols = cols
        self._state = state.rename(columns={"kickoff": "_last"}).sort_values("_last").reset_index(drop=True)

    def _side(self, keys: pd.DataFrame, team_col: str) -> pd.DataFrame:
        left = pd.DataFrame({"team": keys[team_col], "_k": keys["_k"], "_row": np.arange(len(keys))})
        left = left.dropna(subset=["team", "_k"])
        left["team"] = left["team"].astype(int)
        merged = pd.merge_asof(left.sort_values("_k"), self._state, left_on="_k", right_on="_last", by="team",
                               allow_exact_matches=False, direction="backward")
        stale = (merged["_k"] - merged["_last"]).dt.days > MAX_AGE_DAYS
        merged.loc[stale, self._cols] = np.nan
        return merged.set_index("_row")[self._cols].reindex(np.arange(len(keys)))

    def features(self, frame: pd.DataFrame, date_col: str = "date", home_col: str = "home",
                 away_col: str = "away") -> pd.DataFrame:
        """Colonne `s7_{stat}_h` / `s7_{stat}_a` allineate a `frame` (vuote se manca lo storico)."""
        keys = pd.DataFrame({
            "home": pd.to_numeric(frame[home_col], errors="coerce").to_numpy(),
            "away": pd.to_numeric(frame[away_col], errors="coerce").to_numpy(),
            "_k": pd.to_datetime(frame[date_col], utc=True, errors="coerce").to_numpy(),
        })
        keys["_k"] = pd.to_datetime(keys["_k"], utc=True)
        out = pd.DataFrame(index=np.arange(len(frame)))
        if len(self._state) and len(keys):
            h, a = self._side(keys, "home"), self._side(keys, "away")
            for s in self.stats:
                out[f"s7_{s}_h"] = ((h[f"{s}_for"] + a[f"{s}_against"]) / 2).to_numpy()
                out[f"s7_{s}_a"] = ((a[f"{s}_for"] + h[f"{s}_against"]) / 2).to_numpy()
        else:
            for s in self.stats:
                out[f"s7_{s}_h"] = np.nan
                out[f"s7_{s}_a"] = np.nan
        out.index = frame.index
        return out


def load_stats_rows() -> pd.DataFrame:
    """Statistiche salvate con squadre e data della partita (DB)."""
    from sqlalchemy import select

    from src.repository.base.repository_db import SessionLocal
    from src.service_ia.model.match import Match
    from src.service_ia.sportapi7.models import SportApi7MatchStats

    with SessionLocal() as session:
        rows = session.execute(
            select(SportApi7MatchStats.home, SportApi7MatchStats.away, Match.id_team_home, Match.id_team_away,
                   Match.date_match)
            .join(Match, Match.id_fixture == SportApi7MatchStats.fixture_id)
        ).all()
    return pd.DataFrame(rows, columns=["home", "away", "id_team_home", "id_team_away", "date_match"])


def load_form() -> SportApi7Form:
    rows = load_stats_rows()
    if rows.empty:
        return SportApi7Form(pd.DataFrame(columns=["team", "kickoff"]))
    return SportApi7Form(team_match_frame(rows))


def get_cached_form(ttl_seconds: float = _CACHE_TTL_SECONDS) -> Optional[SportApi7Form]:
    """Forma per il serving, ricaricata al piu' ogni `ttl_seconds`; None se il DB non risponde."""
    with _lock:
        hit = _cache.get("form")
        if hit is not None and time.monotonic() - float(_cache["at"]) < ttl_seconds:
            return hit  # type: ignore[return-value]
        try:
            form = load_form()
        except Exception:
            return hit  # type: ignore[return-value]
        _cache["form"], _cache["at"] = form, time.monotonic()
        return form


def reset_cache() -> None:
    with _lock:
        _cache.clear()
