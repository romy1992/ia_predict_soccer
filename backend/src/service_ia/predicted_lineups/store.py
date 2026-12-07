"""Aiuti comuni per salvare uno snapshot di formazione prevista: rosa storica, hash, righe giocatore, modelli."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.data.player.player_lineup_models import PlayerLineup
from src.service_ia.model.match import Match
from src.service_ia.predicted_lineups.models import LineupPlayer
from src.service_ia.predicted_lineups.parsed import ParsedLineup, ParsedPlayer
from src.service_ia.predicted_lineups.roster import TeamRoster, add_appearance, empty_roster

logger = logging.getLogger(__name__)


def utc(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def team_roster(session: Session, team_ids: list[int]) -> TeamRoster:
    roster = empty_roster()
    if not team_ids:
        return roster
    rows = session.execute(
        select(PlayerLineup.player_id, PlayerLineup.player_name, PlayerLineup.team_id,
               PlayerLineup.position, Match.date_match)
        .join(Match, Match.id_fixture == PlayerLineup.fixture_id)
        .where(PlayerLineup.team_id.in_(team_ids))
    ).all()
    for player_id, name, team_id, position, date_match in rows:
        add_appearance(
            roster, team_id=int(team_id), player_id=int(player_id), name=name,
            position=position, last_seen=utc(date_match),
        )
    player_ids = list(roster.latest_team)
    if not player_ids:
        return roster
    global_rows = session.execute(
        select(PlayerLineup.player_id, PlayerLineup.team_id, Match.date_match)
        .join(Match, Match.id_fixture == PlayerLineup.fixture_id)
        .where(PlayerLineup.player_id.in_(player_ids))
    ).all()
    roster.latest_team = {}
    for player_id, team_id, date_match in global_rows:
        seen = utc(date_match)
        previous = roster.latest_team.get(int(player_id))
        if previous is None or (seen or datetime.min.replace(tzinfo=timezone.utc)) >= (previous[1] or datetime.min.replace(tzinfo=timezone.utc)):
            roster.latest_team[int(player_id)] = (int(team_id), seen)
    return roster


def lineup_hash(lineup: ParsedLineup) -> str:
    body = {
        "type": lineup.lineup_type,
        "home_xi": [player.provider_id for player in lineup.home.starters],
        "away_xi": [player.provider_id for player in lineup.away.starters],
        "home_formation": lineup.home.formation,
        "away_formation": lineup.away.formation,
        "home_out": [(player.provider_id, player.unavailability_type) for player in lineup.home.unavailable],
        "away_out": [(player.provider_id, player.unavailability_type) for player in lineup.away.unavailable],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def player_row(snapshot_id: int, side: str, role: str, player: ParsedPlayer, api_team_id: int, mapped) -> LineupPlayer:
    return LineupPlayer(
        snapshot_id=snapshot_id, side=side, role=role, provider_player_id=player.provider_id,
        name=player.name, shirt_number=player.shirt, position_id=player.position_id,
        market_value=player.market_value, api_player_id=None if mapped is None else mapped.api_player_id,
        api_team_id=api_team_id, map_method=None if mapped is None else mapped.method,
        historical_position=None if mapped is None else mapped.position,
        unavailability_type=player.unavailability_type, expected_return=player.expected_return,
        expected_return_date=player.expected_return_date, return_certainty=player.return_certainty,
    )


def load_bundles() -> tuple[Optional[dict], Optional[dict]]:
    from src.service_ia.player_cards import model_store as cards_store
    from src.service_ia.scorer import model_store as scorer_store

    return scorer_store.load_production_bundle(), cards_store.load_production_bundle()


def starter_rows(team, maps, team_id: int, team_name: Optional[str]) -> list[dict]:
    rows = []
    for player, mapped in zip(team.starters, maps):
        if mapped.api_player_id is None or mapped.warning:
            continue
        rows.append({
            "player_id": int(mapped.api_player_id),
            "team_id": int(team_id),
            "player_name": player.name,
            "team_name": team_name,
            "position": mapped.position,
        })
    return rows


def refresh_identities(session: Session, now: datetime) -> dict[str, Any]:
    """Anagrafica: nuovi giocatori API-Sports e apprendimento dalle formazioni ufficiali arrivate dopo l'ultimo giro."""
    from src.service_ia.players import identity, lineups

    out: dict[str, Any] = {}
    try:
        out.update(identity.sync_api_sports_identities(session))
        out["learned"] = lineups.learn_recent(session, now=now)
    except Exception as exc:  # noqa: BLE001 - mai bloccare il job
        logger.exception("Formazioni previste: aggiornamento anagrafica fallito")
        session.rollback()
        out["error"] = type(exc).__name__
    return out
