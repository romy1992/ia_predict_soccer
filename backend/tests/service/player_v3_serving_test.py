"""Serving dei bundle v3 (marcatori e cartellini): le colonne extra vanno costruite quando il bundle le usa, e
solo allora. Copre il percorso delle predizioni ufficiali (`predict_upcoming`) e quello delle formazioni
probabili (`predicted_lineups.predict.apply_initial_predictions`), piu' lo stato misto (variabile v3 con bundle
production v1). SQLite in-memory; `load_team_stats` usa SQL specifico di PostgreSQL ed e' sostituita da una
tabella finta (stessa forma)."""

from __future__ import annotations

import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.data.player import cards_dataset, scoring_dataset
from src.data.player.card_prediction_models import PlayerCardPrediction
from src.data.player.player_lineup_models import Base, PlayerLineup
from src.data.player.player_models import PlayerMatchEvent
from src.data.player.player_stats_models import PlayerMatchStats
from src.data.player.scorer_prediction_models import PlayerScorerPrediction
from src.service_ia.model.match import Match
from src.service_ia.player_cards import model_store as cards_store
from src.service_ia.player_cards import prediction_service as cards_service
from src.service_ia.predicted_lineups import predict as predicted
from src.service_ia.scorer import model_store as scorer_store
from src.service_ia.scorer import prediction_service as scorer_service
from tests.service.player_cards_dataset_test import _events as _card_events
from tests.service.player_scoring_dataset_test import _events, _lineup, _lineups, _matches


def _team_stats() -> pd.DataFrame:
    rows = []
    for f in (1, 2, 3, 4):
        for team, k in ((1, 0), (2, 1)):
            rows.append((f, team, 10.0 + f + k, 4.0 + k, 11.0 + f + 2 * k, 1.0 + k))
    return pd.DataFrame(rows, columns=["fixture_id", "team_id", "shots", "shots_on", "fouls", "yellows"])


def _bundle(history: pd.DataFrame, columns: list[str], target: str) -> dict:
    history = history.fillna(0)
    medians = history[columns].median().fillna(0)
    model = LogisticRegression(max_iter=500).fit(history[columns].to_numpy(dtype=float), history[target])
    return {"model": model, "medians": medians, "feature_columns": list(columns),
            "sklearn_version": sklearn.__version__, "version": "test"}


class _ServingBase(unittest.TestCase):
    prediction_model = None
    events = None

    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine, tables=[Match.__table__, PlayerLineup.__table__, PlayerMatchEvent.__table__,
                                                 PlayerMatchStats.__table__, self.prediction_model.__table__])
        self.s = sessionmaker(bind=engine)()
        self.now = datetime(2026, 10, 13, 12, 0, tzinfo=timezone.utc)
        for r in _matches().itertuples():
            self.s.add(Match(id_fixture=r.fixture_id, date_match=r.date_match, league_match=135, season=2025,
                             id_team_home=r.home_id, id_team_away=r.away_id, status="FT"))
        for r in _lineups().itertuples():
            if r.fixture_id != 5:
                self.s.add(self._pl(r))
        for i, r in enumerate(self.events().itertuples()):
            self.s.add(PlayerMatchEvent(id_event=f"e{i}", fixture_id=r.fixture_id, event_type=r.event_type,
                                        event_detail=r.event_detail, comments=r.comments, elapsed_minute=r.elapsed,
                                        team_id=r.team_id, player_id=r.player_id, assist_id=r.assist_id))
        self.ko = (self.now + timedelta(hours=2)).isoformat()
        self.s.add(Match(id_fixture=99, date_match=self.ko, league_match=135, season=2026,
                         id_team_home=1, id_team_away=2, status="NS"))
        for r in _lineup(99).itertuples():
            self.s.add(self._pl(r))
        self.s.commit()

    @staticmethod
    def _pl(r):
        return PlayerLineup(fixture_id=r.fixture_id, player_id=r.player_id, team_id=r.team_id,
                            position=r.position, is_starter=r.is_starter, player_name=f"P{r.player_id}",
                            team_name=f"T{r.team_id}")

    def _starters(self) -> list[dict]:
        rows = _lineup(99)
        rows = rows[rows["is_starter"]]
        return [{"player_id": int(r.player_id), "team_id": int(r.team_id), "position": r.position,
                 "player_name": f"P{r.player_id}", "team_name": f"T{r.team_id}"} for r in rows.itertuples()]


class ScorerV3ServingTest(_ServingBase):
    prediction_model = PlayerScorerPrediction
    events = staticmethod(_events)

    def setUp(self):
        super().setUp()
        hist = scoring_dataset.build_dataset(_matches().iloc[:4], _lineups().query("fixture_id<=4"),
                                             _events().query("fixture_id<=4"), team_stats=_team_stats())
        self.v3 = _bundle(hist, scoring_dataset.FEATURE_COLUMNS_V3, scoring_dataset.TARGET)
        self.v1 = _bundle(hist, scoring_dataset.FEATURE_COLUMNS, scoring_dataset.TARGET)

    def test_v3_bundle_builds_extra_columns_and_loads_team_stats(self):
        with mock.patch.object(scorer_service, "load_team_stats", return_value=_team_stats()) as lts:
            out = scorer_service.predict_upcoming(self.s, self.v3, leagues=[135], now=self.now,
                                                  finished_statuses=["FT"])
        self.assertEqual(out["predicted"], 1)
        lts.assert_called_once()
        rows = self.s.execute(select(PlayerScorerPrediction)).scalars().all()
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(0.0 < r.probability < 1.0 for r in rows))

    def test_v1_production_bundle_with_v3_variable_does_not_need_team_stats(self):
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3"}), \
                mock.patch.object(scorer_service, "load_team_stats", side_effect=AssertionError("non serve")):
            self.assertEqual(scorer_store.feature_set_name(), "v3")
            out = scorer_service.predict_upcoming(self.s, self.v1, leagues=[135], now=self.now,
                                                  finished_statuses=["FT"])
        self.assertEqual(out["predicted"], 1)

    def test_training_dataset_follows_the_variable(self):
        for value, expect_extra in (("v1", False), ("v2", False), ("v3", True)):
            with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": value}), \
                    mock.patch("src.data.player.scoring_dataset.build_from_session", return_value=pd.DataFrame()) as b:
                scorer_service.dataset_for_training(self.s)
            self.assertEqual(b.call_args.kwargs["with_extra"], expect_extra, value)

    def test_predicted_lineup_path_builds_v3_columns(self):
        with mock.patch.object(predicted, "load_team_stats", return_value=_team_stats()) as lts:
            out = predicted.apply_initial_predictions(
                self.s, fixture_id=99, kickoff=self.ko, league=135, season=2026, home_id=1, away_id=2,
                starters=self._starters(), scorer_bundle=self.v3, cards_bundle=None, now=self.now)
        self.assertEqual(out["scorers"], "predicted")
        lts.assert_called_once()
        rows = self.s.execute(select(PlayerScorerPrediction)).scalars().all()
        self.assertEqual(len(rows), 20)
        self.assertEqual({r.lineup_type for r in rows}, {"predicted"})

    def test_predicted_lineup_path_with_v1_bundle_does_not_load_extra(self):
        with mock.patch.object(predicted, "load_team_stats", side_effect=AssertionError("non serve")):
            out = predicted.apply_initial_predictions(
                self.s, fixture_id=99, kickoff=self.ko, league=135, season=2026, home_id=1, away_id=2,
                starters=self._starters(), scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        self.assertEqual(out["scorers"], "predicted")

    def test_v3_serving_matches_training_features_for_the_same_player(self):
        """Stessa riga costruita come in training (con la partita nel dataset) e come in serving (partita da giocare):
        le colonne extra coincidono."""
        full = scoring_dataset.build_dataset(_matches(), _lineups(), _events(), team_stats=_team_stats())
        hist_m, hist_l = _matches().query("fixture_id<=3"), _lineups().query("fixture_id<=3")
        up_m = _matches().query("fixture_id==4")
        serve = scoring_dataset.build_dataset(
            pd.concat([hist_m, up_m]), pd.concat([hist_l, _lineup(4)]), _events().query("fixture_id<=3"),
            upcoming_fixture_ids=[4], team_stats=_team_stats())
        a = full[full["fixture_id"] == 4].set_index("player_id")
        b = serve[serve["fixture_id"] == 4].set_index("player_id")
        common = a.index.intersection(b.index)
        self.assertGreater(len(common), 10)
        for col in scoring_dataset.SCORER_EXTRA_FEATURES:
            x, y = a.loc[common, col].astype(float), b.loc[common, col].astype(float)
            self.assertTrue(np.allclose(x.fillna(-9), y.fillna(-9), atol=1e-9), col)


class CardsV3ServingTest(_ServingBase):
    prediction_model = PlayerCardPrediction
    events = staticmethod(_card_events)

    def setUp(self):
        super().setUp()
        hist = cards_dataset.build_dataset(_matches().iloc[:4], _lineups().query("fixture_id<=4"),
                                           _card_events().query("fixture_id<=4"), with_extra=True)
        self.v3 = _bundle(hist, cards_dataset.FEATURE_COLUMNS_V3, cards_dataset.TARGET)
        self.v1 = _bundle(hist, cards_dataset.FEATURE_COLUMNS, cards_dataset.TARGET)

    def test_training_dataset_follows_the_variable(self):
        for value, expect_extra in (("v1", False), ("v2", False), ("v3", True)):
            with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": value}), \
                    mock.patch.object(cards_service, "build_from_session", return_value=pd.DataFrame()) as b:
                cards_service.dataset_for_training(self.s)
            self.assertEqual(b.call_args.kwargs["with_extra"], expect_extra, value)

    def test_cards_variable_overrides_the_shared_one(self):
        both_v3 = {"PLAYER_FEATURE_SET": "v3"}
        with mock.patch.dict(os.environ, both_v3):
            os.environ.pop("PLAYER_CARDS_FEATURE_SET", None)
            self.assertEqual((scorer_store.feature_set_name(), cards_store.feature_set_name()), ("v3", "v3"))
            self.assertEqual(cards_store.active_columns(), list(cards_dataset.FEATURE_COLUMNS_V3))
        with mock.patch.dict(os.environ, {**both_v3, "PLAYER_CARDS_FEATURE_SET": "v1"}):
            self.assertEqual((scorer_store.feature_set_name(), cards_store.feature_set_name()), ("v3", "v1"))
            self.assertEqual(cards_store.active_columns(), list(cards_dataset.FEATURE_COLUMNS))
            with mock.patch.object(cards_service, "build_from_session", return_value=pd.DataFrame()) as b:
                cards_service.dataset_for_training(self.s)
            self.assertFalse(b.call_args.kwargs["with_extra"])
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v1", "PLAYER_CARDS_FEATURE_SET": "v3"}):
            self.assertEqual((scorer_store.feature_set_name(), cards_store.feature_set_name()), ("v1", "v3"))

    def test_v3_bundle_builds_form_columns(self):
        out = cards_service.predict_upcoming(self.s, self.v3, leagues=[135], now=self.now, finished_statuses=["FT"])
        self.assertEqual(out["predicted"], 1)
        rows = self.s.execute(select(PlayerCardPrediction)).scalars().all()
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(0.0 < r.probability < 1.0 for r in rows))

    def test_v1_production_bundle_with_v3_variable_still_predicts(self):
        with mock.patch.dict(os.environ, {"PLAYER_FEATURE_SET": "v3"}):
            out = cards_service.predict_upcoming(self.s, self.v1, leagues=[135], now=self.now,
                                                 finished_statuses=["FT"])
        self.assertEqual(out["predicted"], 1)

    def test_predicted_lineup_path_builds_v3_columns(self):
        out = predicted.apply_initial_predictions(
            self.s, fixture_id=99, kickoff=self.ko, league=135, season=2026, home_id=1, away_id=2,
            starters=self._starters(), scorer_bundle=None, cards_bundle=self.v3, now=self.now)
        self.assertEqual(out["cards"], "predicted")
        rows = self.s.execute(select(PlayerCardPrediction)).scalars().all()
        self.assertEqual({r.lineup_type for r in rows}, {"predicted"})

    def test_v3_serving_matches_training_features_for_the_same_player(self):
        full = cards_dataset.build_dataset(_matches(), _lineups(), _card_events(), with_extra=True)
        hist_m, hist_l = _matches().query("fixture_id<=3"), _lineups().query("fixture_id<=3")
        up_m = _matches().query("fixture_id==4")
        serve = cards_dataset.build_dataset(
            pd.concat([hist_m, up_m]), pd.concat([hist_l, _lineup(4)]), _card_events().query("fixture_id<=3"),
            upcoming_fixture_ids=[4], with_extra=True)
        a = full[full["fixture_id"] == 4].set_index("player_id")
        b = serve[serve["fixture_id"] == 4].set_index("player_id")
        common = a.index.intersection(b.index)
        self.assertGreater(len(common), 10)
        for col in cards_dataset.CARDS_EXTRA_FEATURES:
            x, y = a.loc[common, col].astype(float), b.loc[common, col].astype(float)
            self.assertTrue(np.allclose(x.fillna(-9), y.fillna(-9), atol=1e-9), col)


if __name__ == "__main__":
    unittest.main()
