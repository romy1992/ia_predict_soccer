"""Tabelle SportAPI7: stagione corrente per torneo, squadre e partite abbinate agli ID API-Sports.

Le formazioni vanno in `lineup_snapshot` / `lineup_player` (predicted_lineups.models) con
`provider = "sportapi7"`: cosi' pannello, `/players/*` e apprendimento dalle ufficiali restano uno solo.
"""

from __future__ import annotations

from sqlalchemy import JSON, Column, DateTime, Integer, String, func

from src.service_ia.model.match import Base


class SportApi7Season(Base):
    __tablename__ = "sportapi7_season"

    unique_tournament_id = Column(Integer, primary_key=True)
    season_id = Column(Integer, nullable=False)
    season_name = Column(String, nullable=True)
    checked_at = Column(DateTime(timezone=True), nullable=False)


class SportApi7TeamMap(Base):
    """Squadra SportAPI7 -> squadra API-Sports. Imparata una volta: per nome o per eliminazione."""

    __tablename__ = "sportapi7_team_map"

    sportapi7_team_id = Column(Integer, primary_key=True)
    team_id = Column(Integer, nullable=False, index=True)
    sportapi7_name = Column(String, nullable=True)
    method = Column(String, nullable=False)
    mapped_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class SportApi7MatchMap(Base):
    __tablename__ = "sportapi7_match_map"

    fixture_id = Column(Integer, primary_key=True)
    event_id = Column(Integer, nullable=False, index=True)
    method = Column(String, nullable=False)
    mapped_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class SportApi7MatchStats(Base):
    """Statistiche di squadra di una partita finita (`event/{id}/statistics`), gia' ridotte alle chiavi usate
    dalle feature (`match_stats.STAT_KEYS`): `home`/`away` = {nome breve: valore}. Una riga per partita."""

    __tablename__ = "sportapi7_match_stats"

    event_id = Column(Integer, primary_key=True)
    fixture_id = Column(Integer, nullable=False, unique=True, index=True)
    home = Column(JSON, nullable=False)
    away = Column(JSON, nullable=False)
    fetched_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
