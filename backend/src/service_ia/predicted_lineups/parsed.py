"""Formazione letta da un provider (oggi SportAPI7), indipendente dal formato del JSON di origine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

_FORMATION = re.compile(r"^\d+(?:-\d+)+$")


@dataclass
class ParsedPlayer:
    provider_id: Optional[int]
    name: Optional[str]
    position_id: Optional[int]
    shirt: Optional[str]
    market_value: Optional[int]
    unavailability_type: Optional[str] = None
    expected_return: Optional[str] = None
    expected_return_date: Optional[str] = None
    return_certainty: Optional[str] = None
    short_name: Optional[str] = None  # SportAPI7 "L. Martínez"


@dataclass
class ParsedTeam:
    provider_id: Optional[int]
    name: Optional[str]
    formation: Optional[str]
    starters: list[ParsedPlayer] = field(default_factory=list)
    unavailable: list[ParsedPlayer] = field(default_factory=list)
    bench: list[ParsedPlayer] = field(default_factory=list)
    coach_name: Optional[str] = None


@dataclass
class ParsedLineup:
    lineup_type: str
    raw_lineup_type: Optional[str]
    source: Optional[str]
    home: ParsedTeam
    away: ParsedTeam


def formation_valid(value: Optional[str]) -> bool:
    if not value or not _FORMATION.match(value.strip()):
        return False
    return sum(int(part) for part in value.split("-")) == 10
