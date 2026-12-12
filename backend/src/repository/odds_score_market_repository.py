"""Scrittura di `odds_score_market` (vedi `src/service_ia/pre_processing/score_odds.py`)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from src.repository.base.repository_db import SessionLocal
from src.service_ia.model.match import OddsScoreMarket

_KEY = ("fixture_id", "market", "line", "outcome")
_LATEST = ("id_match", "bookmakers", "odd_median", "odd_max", "implied_mean", "captured_at", "updated_at")
_OPENING = {
    "open_bookmakers": "bookmakers",
    "open_odd_median": "odd_median",
    "open_implied_mean": "implied_mean",
    "open_captured_at": "captured_at",
}


class OddsScoreMarketRepository:
    def __init__(self, session_factory=None):
        self._session_factory = session_factory or SessionLocal

    def save_many(self, rows: list[dict]) -> int:
        """Upsert per esito: la prima scrittura fissa l'apertura, le successive aggiornano solo
        l'ultimo valore, e mai con un aggiornamento del provider piu' vecchio di quello salvato."""
        prepared = self._prepare(rows, datetime.now(timezone.utc))
        if not prepared:
            return 0
        table = OddsScoreMarket.__table__
        session = self._session_factory()
        try:
            insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else pg_insert
            for start in range(0, len(prepared), 500):
                stmt = insert(table).values(prepared[start:start + 500])
                stmt = stmt.on_conflict_do_update(
                    index_elements=list(_KEY),
                    set_={col: getattr(stmt.excluded, col) for col in _LATEST},
                    where=table.c.captured_at <= stmt.excluded.captured_at,
                )
                session.execute(stmt)
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        return len(prepared)

    @staticmethod
    def _prepare(rows: list[dict], now: datetime) -> list[dict]:
        """Una riga per chiave (l'ultima ricevuta), in ordine di chiave: due import in parallelo
        bloccano le righe nello stesso ordine invece di andare in deadlock."""
        by_key: dict[tuple, dict] = {}
        for row in rows:
            item = {**row, "line": row.get("line") or "", "updated_at": now}
            for opening, latest in _OPENING.items():
                item[opening] = row[latest]
            by_key[tuple(item[col] for col in _KEY)] = item
        return [by_key[key] for key in sorted(by_key)]
