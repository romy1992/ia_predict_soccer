"""Quote risultato esatto e gol per squadra (odds_score_market)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.repository.odds_score_market_repository import OddsScoreMarketRepository
from src.service_ia.model.match import Base, OddsScoreMarket
from src.service_ia.pre_processing.score_odds import summarize_score_odds

UPDATE = "2026-12-12T10:00:00+00:00"


def _payload(update=UPDATE, exact=(("1:0", "7.0", "8.0", "6.5"),)):
    bookmakers = []
    for i, name in enumerate(("A", "B", "C")):
        bets = [
            {"id": 10, "name": "Exact Score", "values": [{"value": e[0], "odd": e[1 + i]} for e in exact]},
            {"id": 16, "name": "Total - Home", "values": [{"value": "Over 1.5", "odd": "2.10"}]},
            {"id": 40, "name": "Home Team Exact Goals Number", "values": [{"value": 0, "odd": "3.00"}]},
            {"id": 1, "name": "Match Winner", "values": [{"value": "Home", "odd": "2.0"}]},
        ]
        bookmakers.append({"name": name, "bets": bets})
    return [{"update": update, "bookmakers": bookmakers}]


def test_summarizes_each_outcome_across_bookmakers():
    rows = {(r["market"], r["line"], r["outcome"]): r for r in summarize_score_odds("m1", 77, _payload())}

    assert set(rows) == {
        ("exact_score", "", "1:0"),
        ("team_total_home", "1.5", "Over 1.5"),
        ("team_goals_home", "", "0"),  # il valore 0 non va perso
    }
    score = rows[("exact_score", "", "1:0")]
    assert score["bookmakers"] == 3 and score["odd_median"] == 7.0 and score["odd_max"] == 8.0
    assert abs(score["implied_mean"] - (1 / 7 + 1 / 8 + 1 / 6.5) / 3) < 1e-6
    assert score["captured_at"] == datetime(2026, 12, 12, 10, tzinfo=timezone.utc)
    assert score["fixture_id"] == 77 and score["id_match"] == "m1"


def test_real_api_sports_payload_has_all_scores():
    raw = json.loads((Path(__file__).parent / "json_test" / "odds_sports_api_test.json").read_text())
    payload = raw["response"] if isinstance(raw, dict) else raw
    rows = summarize_score_odds(None, payload[0]["fixture"]["id"], payload)
    markets = {r["market"] for r in rows}
    scores = [r for r in rows if r["market"] == "exact_score"]

    assert markets == {"exact_score", "team_total_home", "team_total_away", "team_goals_home", "team_goals_away"}
    # 7 bookmaker su 9 quotano il risultato esatto; uno elenca fino a 10-x, tenuti solo fino a 6 gol
    assert 27 <= len(scores) <= 49 and max(r["bookmakers"] for r in scores) == 7
    assert all(max(map(int, r["outcome"].split(":"))) <= 6 for r in scores)
    assert len(rows) < 100  # righe per partita, una sola volta (non a ogni aggiornamento)
    assert all(r["odd_median"] > 1 for r in rows)


def test_empty_or_malformed_payload():
    assert summarize_score_odds(None, 1, []) == []
    assert summarize_score_odds(None, 1, [{"bookmakers": [{"bets": [{"id": "x"}]}]}]) == []


def _sqlite_factory():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine, tables=[OddsScoreMarket.__table__])
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


def test_upsert_keeps_opening_and_never_goes_back_in_time():
    factory = _sqlite_factory()
    repo = OddsScoreMarketRepository(session_factory=factory)
    later = (datetime.fromisoformat(UPDATE) + timedelta(hours=5)).isoformat()
    earlier = (datetime.fromisoformat(UPDATE) - timedelta(hours=5)).isoformat()

    repo.save_many(summarize_score_odds("m1", 77, _payload()))
    repo.save_many(summarize_score_odds("m1", 77, _payload(update=later, exact=(("1:0", "9.0", "9.0", "9.0"),))))
    repo.save_many(summarize_score_odds("m1", 77, _payload(update=earlier, exact=(("1:0", "5.0", "5.0", "5.0"),))))

    with factory() as session:
        row = session.scalars(select(OddsScoreMarket).where(OddsScoreMarket.outcome == "1:0")).one()
        total = len(session.scalars(select(OddsScoreMarket)).all())
    assert total == 3  # una riga per esito, non una per aggiornamento
    assert row.odd_median == 9.0 and row.open_odd_median == 7.0


def test_prepare_dedupes_and_sorts_by_key():
    rows = summarize_score_odds("m1", 77, _payload()) + summarize_score_odds("m1", 76, _payload())
    prepared = OddsScoreMarketRepository._prepare(rows + rows[:1], datetime.now(timezone.utc))
    keys = [(r["fixture_id"], r["market"], r["line"], r["outcome"]) for r in prepared]
    assert keys == sorted(set(keys))


@patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
@patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
@patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
@patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
@patch("src.service_ia.pre_processing.download_match_service.repo_score_odds.save_many", return_value=0)
@patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
@patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
@patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture",
       return_value=("id-1", True))
@patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
def test_import_saves_score_odds_only_before_kickoff(mock_filter_by, _upsert, _save, _snap, mock_score, *_):
    from tests.service.download_match_test import FakeProvider, _sample_fixture, _sample_statistics

    from src.service_ia.pre_processing.download_match_service import download_import_matches

    mock_filter_by.return_value.first.return_value = None
    for status, expected in (("NS", 3), ("FT", 0)):
        mock_score.reset_mock()
        provider = FakeProvider(fixtures=[_sample_fixture(status=status)], statistics=_sample_statistics(),
                                odds=_payload())
        report = download_import_matches(seasons=[2026], leagues=[135], fixture_date="2026-09-01",
                                         statuses=status, provider=provider)
        assert report["failed"] == 0
        mock_score.assert_called_once()
        assert len(mock_score.call_args.args[0]) == expected
