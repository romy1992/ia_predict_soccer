"""Formazioni probabili in blocco: lo storico si carica e le feature si costruiscono una volta per giro, non una
volta per partita (prima 1,5-3 minuti a partita). Stesso risultato della previsione singola."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from sqlalchemy import select

from src.data.player import scoring_dataset
from src.data.player.scorer_prediction_models import PlayerScorerPrediction
from src.service_ia.model.match import Match
from src.service_ia.predicted_lineups import predict as predicted
from src.service_ia.predicted_lineups.predict import _waves
from tests.service.player_scoring_dataset_test import _events, _lineups, _matches
from tests.service.player_v3_serving_test import _ServingBase, _bundle


def _item(fixture_id, home, away):
    return {"fixture_id": fixture_id, "home_id": home, "away_id": away}


class WavesTest(unittest.TestCase):
    def test_disjoint_matches_share_one_wave(self):
        waves = _waves([_item(1, 1, 2), _item(2, 3, 4), _item(3, 5, 6)])
        self.assertEqual([[i["fixture_id"] for i in w] for w in waves], [[1, 2, 3]])

    def test_a_team_never_appears_twice_in_a_wave(self):
        waves = _waves([_item(1, 1, 2), _item(2, 2, 3), _item(3, 4, 5), _item(4, 3, 1)])
        self.assertEqual([[i["fixture_id"] for i in w] for w in waves], [[1, 3], [2], [4]])
        for wave in waves:
            teams = [t for i in wave for t in (i["home_id"], i["away_id"])]
            self.assertEqual(len(teams), len(set(teams)))


class BatchPredictionTest(_ServingBase):
    prediction_model = PlayerScorerPrediction
    events = staticmethod(_events)

    def setUp(self):
        super().setUp()
        hist = scoring_dataset.build_dataset(_matches().iloc[:4], _lineups().query("fixture_id<=4"),
                                             _events().query("fixture_id<=4"))
        self.v1 = _bundle(hist, scoring_dataset.FEATURE_COLUMNS, scoring_dataset.TARGET)
        # Seconda partita da giocare con altre squadre (3 e 4) e altri giocatori.
        self.s.add(Match(id_fixture=98, date_match=self.ko, league_match=135, season=2026,
                         id_team_home=3, id_team_away=4, status="NS"))
        self.s.commit()

    def _item99(self):
        return {"fixture_id": 99, "kickoff": self.ko, "league": 135, "season": 2026, "home_id": 1, "away_id": 2,
                "starters": self._starters()}

    def _item98(self):
        starters = [{**s, "player_id": s["player_id"] + 1000, "team_id": s["team_id"] + 2,
                     "player_name": f"Q{s['player_id']}", "team_name": f"U{s['team_id']}"} for s in self._starters()]
        return {"fixture_id": 98, "kickoff": self.ko, "league": 135, "season": 2026, "home_id": 3, "away_id": 4,
                "starters": starters}

    def _probabilities(self, fixture_id):
        rows = self.s.execute(select(PlayerScorerPrediction).where(PlayerScorerPrediction.fixture_id == fixture_id)
                              ).scalars().all()
        return {r.player_id: r.probability for r in rows}

    def test_history_is_loaded_once_for_many_fixtures(self):
        with mock.patch.object(predicted, "load_raw", wraps=predicted.load_raw) as raw, \
                mock.patch.object(predicted, "build_scorers", wraps=predicted.build_scorers) as build:
            out = predicted.apply_predictions_batch(
                self.s, [self._item99(), self._item98()], scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        self.assertEqual(out[99], {"scorers": "predicted", "cards": "nessun_modello"})
        self.assertEqual(out[98]["scorers"], "predicted")
        self.assertEqual(raw.call_count, 1)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(len(self._probabilities(99)), 20)
        self.assertEqual(len(self._probabilities(98)), 20)

    def test_batch_gives_the_same_probabilities_as_single_calls(self):
        single = predicted.apply_initial_predictions(
            self.s, fixture_id=99, kickoff=self.ko, league=135, season=2026, home_id=1, away_id=2,
            starters=self._starters(), scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        self.assertEqual(single["scorers"], "predicted")
        alone = self._probabilities(99)
        self.s.query(PlayerScorerPrediction).delete()
        self.s.commit()
        predicted.apply_predictions_batch(self.s, [self._item99(), self._item98()], scorer_bundle=self.v1,
                                          cards_bundle=None, now=self.now)
        together = self._probabilities(99)
        self.assertEqual(set(alone), set(together))
        for pid in alone:
            self.assertTrue(np.isclose(alone[pid], together[pid], atol=1e-9), pid)

    def test_fixtures_sharing_a_team_are_computed_in_separate_groups(self):
        other = {**self._item98(), "home_id": 1, "away_id": 4}
        with mock.patch.object(predicted, "load_raw", wraps=predicted.load_raw) as raw, \
                mock.patch.object(predicted, "build_scorers", wraps=predicted.build_scorers) as build:
            out = predicted.apply_predictions_batch(
                self.s, [self._item99(), other], scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        self.assertEqual((out[99]["scorers"], out[98]["scorers"]), ("predicted", "predicted"))
        self.assertEqual(raw.call_count, 1)    # storico sempre una volta sola
        self.assertEqual(build.call_count, 2)  # ma due gruppi: la squadra 1 non si contamina con se stessa

    def test_incomplete_lineup_is_reported_and_does_not_block_the_others(self):
        broken = {**self._item98(), "starters": self._item98()["starters"][:20]}
        out = predicted.apply_predictions_batch(self.s, [broken, self._item99()], scorer_bundle=self.v1,
                                                cards_bundle=None, now=self.now)
        self.assertEqual(out[98], {"scorers": "formazione_incompleta", "cards": "formazione_incompleta"})
        self.assertEqual(out[99]["scorers"], "predicted")

    def test_a_failing_group_falls_back_to_single_fixtures(self):
        real = predicted.build_scorers

        def flaky(matches, lineups, events, **kwargs):
            if len(kwargs["upcoming_fixture_ids"]) > 1:
                raise RuntimeError("difetto del gruppo")
            return real(matches, lineups, events, **kwargs)

        with mock.patch.object(predicted, "build_scorers", side_effect=flaky):
            out = predicted.apply_predictions_batch(
                self.s, [self._item99(), self._item98()], scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        self.assertEqual((out[99]["scorers"], out[98]["scorers"]), ("predicted", "predicted"))

    def test_second_round_with_same_lineups_does_not_add_revisions(self):
        items = [self._item99(), self._item98()]
        predicted.apply_predictions_batch(self.s, items, scorer_bundle=self.v1, cards_bundle=None, now=self.now)
        out = predicted.apply_predictions_batch(self.s, items, scorer_bundle=self.v1, cards_bundle=None,
                                                now=self.now)
        self.assertEqual({o["scorers"] for o in out.values()}, {"stessa_formazione"})


if __name__ == "__main__":
    unittest.main()
