"""Gruppi di feature candidate per marcatori e cartellini giocatori (SPENTI: fuori da FEATURE_COLUMNS).

Ogni gruppo si valuta da solo con `ml/evaluation/player_walk_forward.py`. Tutte le feature sono
POINT-IN-TIME: per la partita P usano solo partite con data strettamente precedente (`shift(1)` sulle serie
ordinate per data, sia per giocatore sia per squadra); le uniche informazioni della partita stessa sono
quelle note prima del calcio d'inizio (la formazione ufficiale: quanti attaccanti/centrocampisti/difensori
schierano le due squadre).

Gruppi:
- minuti/titolarita'/ruolo (`MINUTES_FEATURES`): quanto gioca di solito, se partiva titolare di recente, carico di
  partite ravvicinate, composizione della formazione (ruoli) della squadra;
- forma recente (`FORM_FEATURES_SCORER`, `FORM_FEATURES_CARDS`): medie pesate sulle partite piu' recenti (ewm),
  gol/gialli nelle ultime 3, partite dall'ultimo gol/giallo;
- avversario (`OPP_FEATURES_SCORER`, `OPP_FEATURES_CARDS`): tiri e gol concessi, falli e gialli presi dagli
  avversari (tabella `statistics`), esperienza dell'arbitro e falli per partita dell'arbitro.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

KEYS = ["fixture_id", "player_id"]
EWM_HALFLIFE = 4  # partite
MINUTES_FEATURES = [
    "starts_last10", "min_share_last10", "minutes_prev", "started_prev", "sub_minutes_last10",
    "days_span_last3", "lineup_n_f", "lineup_n_m", "lineup_n_d", "opp_lineup_n_f",
]
FORM_FEATURES_SCORER = ["goal_rate_ewm", "goals_last3", "games_since_goal", "season_rate_shrunk",
                        "shots_p90_ewm", "sot_p90_ewm"]
FORM_FEATURES_CARDS = ["yellow_rate_ewm", "yellows_last3", "games_since_yellow", "season_yrate_shrunk",
                       "fouls_c_p90_ewm"]
OPP_FEATURES_SCORER = ["opp_shots_conc10", "opp_sot_conc10", "opp_ga5", "opp_cs_rate10",
                       "team_shots10", "team_sot10"]
OPP_FEATURES_CARDS = ["opp_yc_against10", "team_yc_against10", "team_fouls10", "opp_fouls_drawn10",
                      "ref_n_matches", "ref_fouls_per_match"]
RATE_SHRINK = 3.0
FALLBACK_TOTAL_FOULS = 24.0  # falli totali per partita, solo prima della prima partita con statistiche (mai il futuro)


def load_team_stats(session: Session, fixture_ids: Sequence[int]) -> pd.DataFrame:
    """Statistiche di squadra per partita dalla tabella `statistics` (tiri, tiri in porta, falli, gialli)."""
    cols = ["fixture_id", "team_id", "shots", "shots_on", "fouls", "yellows"]
    ids = list(fixture_ids)
    rows: list = []
    sql = text(
        "SELECT m.id_fixture, s.statistics_team_id, (s.shots->>'Total Shots')::float, "
        "(s.shots->>'Shots on Goal')::float, s.fouls, s.yellow_cards "
        "FROM statistics s JOIN match m ON m.id_match_fk = s.id_match WHERE m.id_fixture = ANY(:ids)"
    )
    for i in range(0, len(ids), 5000):
        rows.extend(tuple(r) for r in session.execute(sql, {"ids": ids[i:i + 5000]}).all())
    out = pd.DataFrame(rows, columns=cols)
    return out.drop_duplicates(["fixture_id", "team_id"]) if len(out) else out


def _shift_roll(g, col: str, window: int, how: str = "mean", min_periods: int = 1) -> pd.Series:
    return g[col].transform(lambda s: getattr(s.shift(1).rolling(window, min_periods=min_periods), how)())


def _shift_ewm(g, col: str) -> pd.Series:
    return g[col].transform(lambda s: s.shift(1).ewm(halflife=EWM_HALFLIFE, min_periods=1).mean())


def _games_since(event: pd.Series, player: pd.Series, cap: int = 20) -> pd.Series:
    """Partite giocate dall'ultimo evento, esclusa la partita corrente (1 = evento nella partita precedente);
    `cap` se non c'e' mai stato. Usa solo eventi di partite precedenti."""
    def f(s: pd.Series) -> pd.Series:
        hit = s.fillna(0).to_numpy() > 0
        out = np.empty(len(hit))
        last = -1
        for i in range(len(hit)):
            out[i] = cap if last < 0 else min(cap, i - last)
            if hit[i]:
                last = i
        return pd.Series(out, index=s.index)
    return event.groupby(player, sort=False).transform(f)


def minutes_features(played: pd.DataFrame) -> pd.DataFrame:
    """Minuti attesi / titolarita' / ruolo dalla storia recente. `played` e' il frame di `_appearances`
    (solo chi ha giocato) con colonne minutes, is_starter, position, team_id, opp_id, match_date."""
    p = played.sort_values(["player_id", "match_date", "fixture_id"]).copy()
    p["_start"] = p["is_starter"].astype(float)
    p["_min"] = p["minutes"].astype(float)
    p["_sub_min"] = p["_min"].where(p["_start"] == 0)
    g = p.groupby("player_id", sort=False)
    p["starts_last10"] = _shift_roll(g, "_start", 10)
    p["min_share_last10"] = _shift_roll(g, "_min", 10) / 90.0
    p["minutes_prev"] = g["_min"].shift(1)
    p["started_prev"] = g["_start"].shift(1)
    p["sub_minutes_last10"] = _shift_roll(g, "_sub_min", 10)
    p["days_span_last3"] = ((p["match_date"] - g["match_date"].shift(3)).dt.total_seconds() / 86400.0).clip(upper=60)
    # Composizione della formazione (nota con la formazione ufficiale): ruoli dei titolari.
    st = p[p["_start"] == 1]
    counts = st.groupby(["fixture_id", "team_id", "position"]).size().unstack("position", fill_value=0)
    for role in ("F", "M", "D"):
        if role not in counts.columns:
            counts[role] = 0
    counts = counts[["F", "M", "D"]].rename(columns={"F": "lineup_n_f", "M": "lineup_n_m", "D": "lineup_n_d"}).reset_index()
    p = p.merge(counts, on=["fixture_id", "team_id"], how="left")
    opp = counts[["fixture_id", "team_id", "lineup_n_f"]].rename(columns={"team_id": "opp_id", "lineup_n_f": "opp_lineup_n_f"})
    p = p.merge(opp, on=["fixture_id", "opp_id"], how="left")
    return p[KEYS + MINUTES_FEATURES]


def form_features(played: pd.DataFrame, event_col: str, kind: str) -> pd.DataFrame:
    """Forma recente. `event_col`: 'goals' (marcatori) o 'yellows' (cartellini); `kind`: 'scorer' | 'cards'."""
    p = played.sort_values(["player_id", "match_date", "fixture_id"]).copy()
    p["_m90"] = p["minutes"].astype(float) / 90.0
    p["_ev"] = p[event_col].astype(float)
    g = p.groupby("player_id", sort=False)
    num, den = _shift_ewm(g, "_ev"), _shift_ewm(g, "_m90")
    last3 = _shift_roll(g, "_ev", 3, "sum")
    since = _games_since(p["_ev"], p["player_id"])
    # tasso della stagione in corso (solo partite precedenti della stessa stagione), ristretto verso il ruolo
    gs = p.groupby(["player_id", "season"], sort=False)
    s_ev = gs["_ev"].transform(lambda s: s.shift(1).cumsum()).fillna(0)
    s_m = gs["_m90"].transform(lambda s: s.shift(1).cumsum()).fillna(0)
    prior = p["role_rate"] if "role_rate" in p.columns else p[event_col].mean() / max(p["_m90"].mean(), 1e-9)
    shrunk = (s_ev + RATE_SHRINK * prior) / (s_m + RATE_SHRINK)
    if kind == "scorer":
        out = pd.DataFrame({
            "goal_rate_ewm": (num + 0.3 * prior) / (den + 0.3), "goals_last3": last3, "games_since_goal": since,
            "season_rate_shrunk": shrunk,
        }, index=p.index)
        for col, name in (("shots_total", "shots_p90_ewm"), ("shots_on", "sot_p90_ewm")):
            has = p[col].notna()
            q = p.assign(_x=p[col], _mm=p["_m90"].where(has))
            gq = q.groupby("player_id", sort=False)
            out[name] = (_shift_ewm(gq, "_x") / _shift_ewm(gq, "_mm")).where(lambda s: np.isfinite(s))
    else:
        out = pd.DataFrame({
            "yellow_rate_ewm": (num + 0.15 * prior) / (den + 0.3), "yellows_last3": last3,
            "games_since_yellow": since, "season_yrate_shrunk": shrunk,
        }, index=p.index)
        has = p["fouls_committed"].notna()
        q = p.assign(_x=p["fouls_committed"], _mm=p["_m90"].where(has))
        gq = q.groupby("player_id", sort=False)
        out["fouls_c_p90_ewm"] = (_shift_ewm(gq, "_x") / _shift_ewm(gq, "_mm")).where(lambda s: np.isfinite(s))
    return pd.concat([p[KEYS], out], axis=1)


def _team_rows(matches: pd.DataFrame, team_stats: pd.DataFrame, goals_for: pd.DataFrame) -> pd.DataFrame:
    """Una riga per squadra e partita con stat proprie e dell'avversario, ordinata per squadra/data.
    `goals_for`: colonne fixture_id, team_id, gf (gol non autogol nei 90')."""
    m = matches.copy()
    m["match_date"] = pd.to_datetime(m["date_match"], utc=True, errors="coerce")
    rows = []
    for side, other in (("home_id", "away_id"), ("away_id", "home_id")):
        rows.append(m[["fixture_id", "match_date", side, other]].rename(columns={side: "team_id", other: "opp_id"}))
    t = pd.concat(rows, ignore_index=True).dropna(subset=["match_date"])
    t = t.merge(goals_for, on=["fixture_id", "team_id"], how="left")
    t = t.merge(goals_for.rename(columns={"team_id": "opp_id", "gf": "ga"}), on=["fixture_id", "opp_id"], how="left")
    if team_stats is not None and len(team_stats):
        own = team_stats.rename(columns={"shots": "sh", "shots_on": "sot", "fouls": "fo", "yellows": "yc"})
        t = t.merge(own, on=["fixture_id", "team_id"], how="left")
        opp = team_stats.rename(columns={"team_id": "opp_id", "shots": "sh_a", "shots_on": "sot_a",
                                         "fouls": "fo_a", "yellows": "yc_a"})
        t = t.merge(opp, on=["fixture_id", "opp_id"], how="left")
    for c in ("sh", "sot", "fo", "yc", "sh_a", "sot_a", "fo_a", "yc_a"):
        if c not in t.columns:
            t[c] = np.nan
    t["cs"] = (t["ga"] == 0).astype(float).where(t["ga"].notna())
    return t.sort_values(["team_id", "match_date", "fixture_id"]).reset_index(drop=True)


def opponent_features(played: pd.DataFrame, matches: pd.DataFrame, team_stats: pd.DataFrame,
                      goals_for: pd.DataFrame, kind: str, referee_fouls: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forza dell'avversario. Restituisce una riga per (fixture_id, player_id)."""
    t = _team_rows(matches, team_stats, goals_for)
    g = t.groupby("team_id", sort=False)
    own = pd.DataFrame({"fixture_id": t["fixture_id"], "team_id": t["team_id"]})
    if kind == "scorer":
        own["team_shots10"] = _shift_roll(g, "sh", 10, min_periods=3)
        own["team_sot10"] = _shift_roll(g, "sot", 10, min_periods=3)
        own["shots_conc10"] = _shift_roll(g, "sh_a", 10, min_periods=3)
        own["sot_conc10"] = _shift_roll(g, "sot_a", 10, min_periods=3)
        own["ga5"] = _shift_roll(g, "ga", 5, min_periods=3)
        own["cs_rate10"] = _shift_roll(g, "cs", 10, min_periods=3)
        opp = own[["fixture_id", "team_id", "shots_conc10", "sot_conc10", "ga5", "cs_rate10"]].rename(columns={
            "team_id": "opp_id", "shots_conc10": "opp_shots_conc10", "sot_conc10": "opp_sot_conc10",
            "ga5": "opp_ga5", "cs_rate10": "opp_cs_rate10"})
        base = played[KEYS + ["team_id", "opp_id"]].merge(own[["fixture_id", "team_id", "team_shots10", "team_sot10"]],
                                                            on=["fixture_id", "team_id"], how="left")
        base = base.merge(opp, on=["fixture_id", "opp_id"], how="left")
        return base[KEYS + OPP_FEATURES_SCORER]
    own["yc_against10"] = _shift_roll(g, "yc_a", 10, min_periods=3)
    own["fouls10"] = _shift_roll(g, "fo", 10, min_periods=3)
    own["fouls_drawn10"] = _shift_roll(g, "fo_a", 10, min_periods=3)
    opp = own[["fixture_id", "team_id", "yc_against10", "fouls10", "fouls_drawn10"]].rename(columns={
        "team_id": "opp_id", "yc_against10": "opp_yc_against10", "fouls10": "_opp_fouls10",
        "fouls_drawn10": "opp_fouls_drawn10"})
    base = played[KEYS + ["team_id", "opp_id"]].merge(
        own[["fixture_id", "team_id", "yc_against10", "fouls10"]].rename(
            columns={"yc_against10": "team_yc_against10", "fouls10": "team_fouls10"}),
        on=["fixture_id", "team_id"], how="left")
    base = base.merge(opp, on=["fixture_id", "opp_id"], how="left")
    if referee_fouls is not None and len(referee_fouls):
        base = base.merge(referee_fouls, on="fixture_id", how="left")
    for c in ("ref_n_matches", "ref_fouls_per_match"):
        if c not in base.columns:
            base[c] = np.nan
    return base[KEYS + OPP_FEATURES_CARDS]


def referee_fouls_form(matches: pd.DataFrame, team_stats: pd.DataFrame, referees: pd.DataFrame) -> pd.DataFrame:
    """Per partita: quante partite precedenti ha arbitrato lo stesso arbitro e i suoi falli medi per partita
    (restringimento verso la media generale delle partite precedenti, peso 5 partite)."""
    if team_stats is None or team_stats.empty:
        return pd.DataFrame(columns=["fixture_id", "ref_n_matches", "ref_fouls_per_match"])
    fouls = team_stats.groupby("fixture_id")["fouls"].sum(min_count=2).rename("fouls_tot")
    fx = matches[["fixture_id", "date_match"]].copy()
    fx["match_date"] = pd.to_datetime(fx["date_match"], utc=True, errors="coerce")
    fx = fx.join(fouls, on="fixture_id").merge(referees.drop_duplicates("fixture_id"), on="fixture_id", how="left")
    fx["referee"] = fx["referee"].fillna("").astype(str).str.strip()
    fx = fx.dropna(subset=["match_date"]).sort_values(["match_date", "fixture_id"]).reset_index(drop=True)
    has = fx["fouls_tot"].notna().astype(int)
    f0 = fx["fouls_tot"].fillna(0)
    g_n = has.cumsum() - has
    gm = ((f0.cumsum() - f0) / g_n.where(g_n > 0)).fillna(FALLBACK_TOTAL_FOULS)
    named = fx["referee"] != ""
    grp = fx.assign(_f=f0, _h=has).groupby("referee", sort=False)
    r_sum = (grp["_f"].cumsum() - f0).where(named, 0.0)
    r_n = (grp["_h"].cumsum() - has).where(named, 0)
    fx["ref_n_matches"] = r_n
    fx["ref_fouls_per_match"] = (r_sum + 5.0 * gm) / (r_n + 5.0)
    return fx[["fixture_id", "ref_n_matches", "ref_fouls_per_match"]]


SCORER_EXTRA_FEATURES = MINUTES_FEATURES + FORM_FEATURES_SCORER + OPP_FEATURES_SCORER


def team_goals_table(matches: pd.DataFrame, events: pd.DataFrame, extra_fixture_ids=()) -> pd.DataFrame:
    """Gol (non autogol, nei 90') per squadra e partita. Le partite senza eventi (da giocare) hanno `gf` NaN."""
    typ = events["event_type"].fillna("").str.lower()
    det = events["event_detail"].fillna("")
    com = events["comments"].fillna("")
    el = pd.to_numeric(events["elapsed"], errors="coerce")
    goals = events[(typ == "goal") & (~det.isin(["Own Goal", "Missed Penalty"])) & (com != "Penalty Shootout") & (el <= 90)]
    by_team = goals.groupby(["fixture_id", "team_id"]).size().rename("gf").reset_index()
    with_events = set(events["fixture_id"].unique())
    m = matches[matches["fixture_id"].isin(with_events | set(extra_fixture_ids))]
    sides = pd.concat([m[["fixture_id"]].assign(team_id=m["home_id"]), m[["fixture_id"]].assign(team_id=m["away_id"])])
    out = sides.merge(by_team, on=["fixture_id", "team_id"], how="left")
    out["gf"] = out["gf"].fillna(0.0).where(out["fixture_id"].isin(with_events))
    return out


def scorer_extra_frame(feats: pd.DataFrame, matches: pd.DataFrame, events: pd.DataFrame,
                       team_stats: pd.DataFrame, upcoming_fixture_ids=()) -> pd.DataFrame:
    """Colonne `SCORER_EXTRA_FEATURES` per le righe di `feats` (frame dei giocatori che hanno giocato, con
    role_rate, season e le colonne di statistiche grezze)."""
    gf = team_goals_table(matches, events, upcoming_fixture_ids)
    m = matches[matches["fixture_id"].isin(set(gf["fixture_id"]))]
    out = minutes_features(feats)
    out = out.merge(form_features(feats, "goals", "scorer"), on=KEYS, how="left")
    out = out.merge(opponent_features(feats, m, team_stats, gf, "scorer"), on=KEYS, how="left")
    return out[KEYS + SCORER_EXTRA_FEATURES]


# Solo la forma: il gruppo avversario/arbitro da solo passa ma insieme alla forma peggiora l'ECE (docs/player_features_v3.md).
CARDS_EXTRA_FEATURES = FORM_FEATURES_CARDS


def cards_extra_frame(feats: pd.DataFrame) -> pd.DataFrame:
    """Colonne `CARDS_EXTRA_FEATURES` (forma dei gialli). I gruppi "minuti" e "avversario/arbitro" non sono
    inclusi: vedi docs/player_features_v3.md."""
    return form_features(feats, "yellows", "cards")[KEYS + CARDS_EXTRA_FEATURES]
