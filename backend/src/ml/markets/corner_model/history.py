"""Storico corner per le feature PRE-partita del modello corner (forma, medie di lega, rating online).

Una sola funzione calcola le feature sia in training sia in previsione: `CornerHistory.features`
riceve le partite (anche future, senza corner) e usa SOLO le partite dello storico con data
strettamente precedente a quella di ciascuna partita.

- forma: media dei corner fatti/subiti nelle ultime `FORM_WINDOW` partite (minimo `FORM_MIN`),
  nelle ultime `FORM_WINDOW` in casa (per la squadra di casa) o in trasferta (per l'ospite) e media
  esponenziale (emivita `EWM_HALFLIFE` partite);
- lega: media dei corner di casa e di trasferta nelle ultime `LEAGUE_WINDOW` partite della lega
  (minimo `LEAGUE_MIN`);
- rating online: log lam_casa = log(media) + attacco[casa] + difesa[trasferta] (e simmetrico),
  aggiornato partita per partita; le partite con lo stesso orario vedono lo stesso stato.

In previsione lo storico arriva da `get_cached_corner_history` (una query, cache di modulo con TTL),
come l'indice arbitri dei cartellini.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

FORM_WINDOW = 10
FORM_MIN = 3
EWM_HALFLIFE = 8.0
EWM_MAX_MATCHES = 400  # peso oltre questa distanza < 1e-15: troncamento senza effetto
LEAGUE_WINDOW = 300
LEAGUE_MIN = 30
RATING_ETA = 0.02
RATING_DECAY = 0.002
RATING_PRIOR = (5.3, 4.5, 50.0)  # media corner casa, trasferta, peso del prior
RATING_MAX_WEIGHT = 2000.0
REPLAY_CACHE_SIZE = 64  # stati di rating ricostruiti per data (partite non nello storico ma con partite successive)

HISTORY_COLUMNS = ["id_fixture", "date", "league", "home", "away", "ch", "ca"]
FORM_COLUMNS = [
    f"{stat}_{side}"
    for side in ("h", "a")
    for stat in (f"cf{FORM_WINDOW}", f"ca{FORM_WINDOW}", f"cf_ven{FORM_WINDOW}", f"ca_ven{FORM_WINDOW}", "cf_ewm", "ca_ewm")
]
LEAGUE_COLUMNS = ["lg_ch", "lg_ca"]
RATING_COLUMNS = ["rt_lam_h", "rt_lam_a"]
HISTORY_FEATURES = FORM_COLUMNS + LEAGUE_COLUMNS + RATING_COLUMNS


def history_query() -> str:
    return """
        select m.id_fixture, m.date_match, m.current_league as league, m.id_team_home as home,
               m.id_team_away as away, sh.corners as ch, sa.corners as ca
        from match m
        join statistics sh on sh.id_match=m.id_match_fk and sh.statistics_team_id=m.id_team_home
        join statistics sa on sa.id_match=m.id_match_fk and sa.statistics_team_id=m.id_team_away
        where m.status='FT' and m.id_fixture is not null and sh.corners is not null and sa.corners is not null
    """


def clean_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Una riga per partita: scarta le partite con piu' righe di statistiche in disaccordo e quelle a
    0-0 corner (dato mancante registrato come zero)."""
    df = raw.rename(columns={"date_match": "date"}).copy()
    if df.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df["id_fixture"] = pd.to_numeric(df["id_fixture"], errors="coerce")
    df = df.dropna(subset=["id_fixture", "ch", "ca"])
    df["id_fixture"] = df["id_fixture"].astype("int64")
    spread = df.groupby("id_fixture")[["ch", "ca"]].nunique().max(axis=1)
    df = df[~df["id_fixture"].isin(spread[spread > 1].index)].drop_duplicates("id_fixture")
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date", "home", "away"])
    df = df[~((df["ch"] == 0) & (df["ca"] == 0))]
    df["ch"] = df["ch"].astype(int)
    df["ca"] = df["ca"].astype(int)
    return df[HISTORY_COLUMNS].sort_values(["date", "id_fixture"]).reset_index(drop=True)


def load_history_frame() -> pd.DataFrame:
    from src.repository.base.repository_db import engine

    return clean_history(pd.read_sql(history_query(), engine))


def _ns(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values), utc=True, errors="coerce").to_numpy(dtype="datetime64[ns]").astype("int64")


class CornerHistory:
    """Storico (partite finite con corner) indicizzato per squadra e per lega + replay dei rating."""

    def __init__(self, frame: pd.DataFrame):
        df = clean_history(frame) if "date_match" in frame.columns else frame
        df = df.sort_values(["date", "id_fixture"]).reset_index(drop=True)
        self.frame = df
        self._alpha = 1.0 - np.exp(-np.log(2.0) / EWM_HALFLIFE)
        dates = _ns(df["date"]) if len(df) else np.array([], dtype="int64")
        self.last_date = int(dates.max()) if len(dates) else None
        self._dates = dates
        self._replay_states: dict[int, Any] = {}
        long = pd.DataFrame({
            "team": np.concatenate([df["home"].to_numpy(), df["away"].to_numpy()]),
            "date": np.concatenate([dates, dates]),
            "fx": np.concatenate([df["id_fixture"].to_numpy(), df["id_fixture"].to_numpy()]),
            "cf": np.concatenate([df["ch"].to_numpy(), df["ca"].to_numpy()]).astype(float),
            "ca": np.concatenate([df["ca"].to_numpy(), df["ch"].to_numpy()]).astype(float),
            "home": np.concatenate([np.ones(len(df), bool), np.zeros(len(df), bool)]),
        }).sort_values(["team", "date", "fx"], kind="mergesort")
        self._teams: dict[Any, tuple[np.ndarray, ...]] = {
            team: (g["date"].to_numpy(), g["cf"].to_numpy(), g["ca"].to_numpy(), g["home"].to_numpy())
            for team, g in long.groupby("team", sort=False)
        }
        self._leagues: dict[Any, tuple[np.ndarray, ...]] = {}
        for league, g in df.assign(_d=dates).groupby("league", sort=False):
            self._leagues[league] = (
                g["_d"].to_numpy(),
                np.concatenate([[0.0], np.cumsum(g["ch"].to_numpy(dtype=float))]),
                np.concatenate([[0.0], np.cumsum(g["ca"].to_numpy(dtype=float))]),
            )
        self._pre_rating, self._final_state = self._replay(df, dates)

    # ------------------------------------------------------------ rating
    @staticmethod
    def _replay(df: pd.DataFrame, dates: np.ndarray, until: Optional[int] = None):
        """Rating PRE-partita per ogni partita dello storico (stesso stato per lo stesso orario) e
        stato finale; con `until` si fermano alle partite con data < until."""
        att: dict[Any, float] = {}
        dif: dict[Any, float] = {}
        gm_h, gm_a, gn = RATING_PRIOR
        homes, aways = df["home"].to_numpy(), df["away"].to_numpy()
        chs, cas = df["ch"].to_numpy(dtype=float), df["ca"].to_numpy(dtype=float)
        fxs = df["id_fixture"].to_numpy()
        pre: dict[int, tuple[float, float]] = {}
        n = len(df) if until is None else int(np.searchsorted(dates, until, side="left"))
        i = 0
        while i < n:
            j = i
            while j < n and dates[j] == dates[i]:
                j += 1
            block = []
            for r in range(i, j):
                h, a = homes[r], aways[r]
                lh = gm_h * np.exp(att.get(h, 0.0) + dif.get(a, 0.0))
                la = gm_a * np.exp(att.get(a, 0.0) + dif.get(h, 0.0))
                pre[int(fxs[r])] = (lh, la)
                block.append((h, a, lh, la, chs[r], cas[r]))
            for h, a, lh, la, ch, ca in block:
                for t in (h, a):
                    att[t] = att.get(t, 0.0) * (1.0 - RATING_DECAY)
                    dif[t] = dif.get(t, 0.0) * (1.0 - RATING_DECAY)
                eh = RATING_ETA * (ch - lh) / max(lh, 0.5)
                ea = RATING_ETA * (ca - la) / max(la, 0.5)
                att[h] += eh
                dif[a] += eh
                att[a] += ea
                dif[h] += ea
                gm_h = (gm_h * gn + ch) / (gn + 1.0)
                gm_a = (gm_a * gn + ca) / (gn + 1.0)
                gn = min(gn + 1.0, RATING_MAX_WEIGHT)
            i = j
        return pre, (att, dif, gm_h, gm_a)

    @staticmethod
    def _rating_from_state(state, home, away) -> tuple[float, float]:
        att, dif, gm_h, gm_a = state
        return (gm_h * np.exp(att.get(home, 0.0) + dif.get(away, 0.0)),
                gm_a * np.exp(att.get(away, 0.0) + dif.get(home, 0.0)))

    def _ratings(self, fixtures: pd.DataFrame, stamps: np.ndarray) -> np.ndarray:
        out = np.full((len(fixtures), 2), np.nan)
        for r, (fx, home, away, ts) in enumerate(zip(fixtures["id_fixture"], fixtures["home"], fixtures["away"], stamps)):
            if ts < 0:  # data mancante
                continue
            key = int(fx) if pd.notna(fx) else None
            if key is not None and key in self._pre_rating:
                out[r] = self._pre_rating[key]
                continue
            if self.last_date is None or ts > self.last_date:
                state = self._final_state
            else:  # partita non nello storico ma con partite successive: replay fino alla sua data
                # (~0,3 s sullo storico intero): memorizzato per data, l'oggetto vive nella cache di modulo
                state = self._replay_states.get(int(ts))
                if state is None:
                    state = self._replay(self.frame, self._dates, until=int(ts))[1]
                    if len(self._replay_states) >= REPLAY_CACHE_SIZE:
                        self._replay_states.clear()
                    self._replay_states[int(ts)] = state
            out[r] = self._rating_from_state(state, home, away)
        return out

    # ------------------------------------------------------------ forma e lega
    def _team_form(self, team, ts: int, at_home: bool) -> list[float]:
        arrays = self._teams.get(team)
        if arrays is None:
            return [np.nan] * 6
        dates, cf, ca, is_home = arrays
        k = int(np.searchsorted(dates, ts, side="left"))
        if k < FORM_MIN:
            return [np.nan] * 6
        last = slice(max(0, k - FORM_WINDOW), k)
        venue = np.flatnonzero(is_home[:k] == at_home)
        if len(venue) >= FORM_MIN:
            v = venue[-FORM_WINDOW:]
            cf_ven, ca_ven = float(cf[v].mean()), float(ca[v].mean())
        else:
            cf_ven = ca_ven = np.nan
        lo = max(0, k - EWM_MAX_MATCHES)
        w = (1.0 - self._alpha) ** np.arange(k - lo - 1, -1, -1)
        return [float(cf[last].mean()), float(ca[last].mean()), cf_ven, ca_ven,
                float(np.dot(w, cf[lo:k]) / w.sum()), float(np.dot(w, ca[lo:k]) / w.sum())]

    def _league(self, league, ts: int) -> list[float]:
        arrays = self._leagues.get(league)
        if arrays is None:
            return [np.nan, np.nan]
        dates, cum_h, cum_a = arrays
        k = int(np.searchsorted(dates, ts, side="left"))
        lo = max(0, k - LEAGUE_WINDOW)
        n = k - lo
        if n < LEAGUE_MIN:
            return [np.nan, np.nan]
        return [(cum_h[k] - cum_h[lo]) / n, (cum_a[k] - cum_a[lo]) / n]

    def features(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Feature storiche per `fixtures` (colonne id_fixture, date, home, away, league), stesso indice."""
        stamps = _ns(fixtures["date"])
        stamps = np.where(pd.isna(pd.to_datetime(pd.Series(fixtures["date"]), utc=True, errors="coerce")).to_numpy(), -1, stamps)
        rows = []
        for home, away, league, ts in zip(fixtures["home"], fixtures["away"], fixtures["league"], stamps):
            if ts < 0:
                rows.append([np.nan] * (len(FORM_COLUMNS) + len(LEAGUE_COLUMNS)))
                continue
            rows.append(self._team_form(home, ts, True) + self._team_form(away, ts, False) + self._league(league, ts))
        out = pd.DataFrame(rows, columns=FORM_COLUMNS + LEAGUE_COLUMNS, index=fixtures.index)
        ratings = self._ratings(fixtures, stamps)
        out["rt_lam_h"], out["rt_lam_a"] = ratings[:, 0], ratings[:, 1]
        return out[HISTORY_FEATURES]


_HISTORY_CACHE: dict[str, Any] = {"history": None, "computed_at": None}
_HISTORY_CACHE_TTL_SECONDS = 900.0
_HISTORY_LOCK = threading.Lock()


def get_cached_corner_history(ttl_seconds: float = _HISTORY_CACHE_TTL_SECONDS) -> Optional[CornerHistory]:
    """Storico corner CACHED a livello di modulo (TTL 15 minuti, come l'indice arbitri): una query
    leggera (solo corner e squadre) e un replay dei rating per finestra di cache, non per partita.
    None se il DB non e' leggibile (la riga resta senza feature storiche, il modello le imputa)."""

    def fresh() -> Optional[CornerHistory]:
        history, at = _HISTORY_CACHE.get("history"), _HISTORY_CACHE.get("computed_at")
        if history is None or at is None or (datetime.now(timezone.utc) - at).total_seconds() >= ttl_seconds:
            return None
        return history

    cached = fresh()
    if cached is not None:
        return cached
    with _HISTORY_LOCK:
        cached = fresh()
        if cached is not None:
            return cached
        try:
            history = CornerHistory(load_history_frame())
        except Exception:
            logging.exception("Storico corner non caricabile")
            return None
        _HISTORY_CACHE["history"] = history
        _HISTORY_CACHE["computed_at"] = datetime.now(timezone.utc)
        return history


def reset_corner_history_cache() -> None:
    _HISTORY_CACHE["history"] = None
    _HISTORY_CACHE["computed_at"] = None
