import unittest
from unittest.mock import patch

from src.service_ia.model.match import Match, Statistics
from src.service_ia.pre_processing.api_sports_provider import (
    ApiSportsQuotaExceededError,
    ApiSportsUnavailableError,
)
from src.service_ia.pre_processing.download_match_service import (
    calculate_mean,
    download_import_matches,
    map_base_match,
    map_odds,
    map_odds_snapshots,
)


class FakeProvider:
    def __init__(self, fixtures=None, statistics=None, odds=None):
        self._fixtures = fixtures or []
        self._statistics = statistics or []
        self._odds = odds or []

    def get_fixtures(self, **params):
        return list(self._fixtures)

    def get_fixture_statistics(self, fixture_id):
        return list(self._statistics)

    def get_fixture_odds(self, fixture_id):
        return list(self._odds)

    def get_fixture_events(self, fixture_id):
        return []

    def get_fixture_lineups(self, fixture_id):
        return []


def _sample_fixture(fixture_id=1326590, status="FT"):
    return {
        "fixture": {
            "id": fixture_id,
            "date": "2026-09-01T18:45:00+00:00",
            "referee": "Referee Test",
            "status": {"short": status},
        },
        "league": {"id": 135, "round": "Regular Season - 1"},
        "teams": {
            "home": {"id": 505, "name": "Inter"},
            "away": {"id": 487, "name": "Lazio"},
        },
        "score": {
            "halftime": {"home": 1, "away": 0},
            "fulltime": {"home": 2, "away": 1},
        },
    }


def _sample_statistics():
    return [
        {
            "team": {"id": 505},
            "statistics": [
                {"type": "Shots on Goal", "value": 5},
                {"type": "Total Shots", "value": 11},
                {"type": "Corner Kicks", "value": 7},
            ],
        },
        {
            "team": {"id": 487},
            "statistics": [
                {"type": "Shots on Goal", "value": 3},
                {"type": "Total Shots", "value": 9},
                {"type": "Corner Kicks", "value": 4},
            ],
        },
    ]


def _sample_odds_payload():
    return [
        {
            "update": "2026-09-01T17:00:00+00:00",
            "bookmakers": [
                {
                    "name": "BookA",
                    "bets": [
                        {
                            "id": 1,
                            "name": "Match Winner",
                            "values": [
                                {"value": "Home", "odd": "1.80"},
                                {"value": "Draw", "odd": "3.20"},
                                {"value": "Away", "odd": "4.20"},
                            ],
                        }
                    ],
                }
            ],
        }
    ]


class TestDownloadMatch(unittest.TestCase):
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save_all")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_download_import_matches_insert_report(
        self,
        mock_filter_by,
        mock_upsert,
        mock_save,
        mock_save_all,
        mock_snapshot_save,
        _mock_form,
        _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        """Bug fix 2026-09-15: una fixture NUOVA non viene piu' accodata in una
        lista scritta con `save_all` a fine job (invisibile per minuti a un
        import concorrente, da cui le righe duplicate) ma persistita subito
        con `upsert_base_by_fixture`. Il conteggio `inserted` arriva ora dal
        flag restituito dall'upsert, non da `match is None`."""
        mock_filter_by.return_value.first.return_value = None
        mock_upsert.return_value = ("nuovo-id", True)
        provider = FakeProvider(
            fixtures=[_sample_fixture()],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        self.assertEqual(report["fixtures_seen"], 1)
        self.assertEqual(report["inserted"], 1)
        self.assertEqual(report["updated"], 0)
        self.assertEqual(report["failed"], 0)
        mock_upsert.assert_called_once()
        # `save` (merge) serve alle relazioni statistics/odds e viene ora
        # chiamato per OGNI fixture, non solo per quelle gia' esistenti.
        mock_save.assert_called_once()
        # La vecchia scrittura massiva finale non deve piu' esistere.
        mock_save_all.assert_not_called()
        mock_snapshot_save.assert_called_once()

    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_snapshot_agganciati_all_id_restituito_dall_upsert(
        self, mock_filter_by, mock_upsert, _mock_save, mock_snapshot_save, _mock_form, _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        """Il cuore del fix sulle righe duplicate: quando un ALTRO processo ha
        vinto la corsa sull'insert, l'upsert restituisce l'`id_match_fk` DI
        QUELLO (via `RETURNING`), diverso dall'uuid generato localmente. Gli
        `odds_snapshot` devono agganciarsi a quell'id: legati all'uuid locale
        punterebbero a una riga `match` che non esiste (violazione FK)."""
        mock_filter_by.return_value.first.return_value = None
        mock_upsert.return_value = ("id-del-vincitore", False)
        provider = FakeProvider(
            fixtures=[_sample_fixture()],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026], leagues=[135], fixture_date="2026-09-01", statuses="FT", provider=provider,
        )

        # Chi ha perso la corsa conta come "aggiornata", non come "inserita".
        self.assertEqual(report["inserted"], 0)
        self.assertEqual(report["updated"], 1)
        snapshots = mock_snapshot_save.call_args[0][0]
        self.assertGreater(len(snapshots), 0)
        self.assertEqual({s.id_match for s in snapshots}, {"id-del-vincitore"})

    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save_all")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture",
           return_value=("existing-id", False))
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_download_import_matches_update_report(
        self,
        mock_filter_by,
        _mock_upsert,
        mock_save,
        _mock_save_all,
        _mock_snapshot_save,
        _mock_form,
        _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        existing = Match(
            id_match_fk="existing-id",
            id_fixture=1326590,
            id_team_home=505,
            id_team_away=487,
            name_home="Inter",
            name_away="Lazio",
            date_match="2026-09-01T18:45:00+00:00",
            status="FT",
            season=2026,
            current_league=135,
            league_match=135,
            round="Regular Season - 1",
        )
        mock_filter_by.return_value.first.return_value = existing

        provider = FakeProvider(
            fixtures=[_sample_fixture()],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        self.assertEqual(report["inserted"], 0)
        self.assertEqual(report["updated"], 1)
        self.assertEqual(report["failed"], 0)
        mock_save.assert_called_once()

    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save_all")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture",
           return_value=("nuovo-id", True))
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_download_import_matches_continue_on_fixture_error(
        self,
        mock_filter_by,
        _mock_upsert,
        _mock_save,
        _mock_save_all,
        _mock_snapshot_save,
        _mock_form,
        _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        mock_filter_by.return_value.first.return_value = None
        broken_fixture = {"fixture": {"id": 999}, "league": {"id": 135}, "teams": {}}
        provider = FakeProvider(
            fixtures=[broken_fixture, _sample_fixture(1326591)],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        self.assertEqual(report["fixtures_seen"], 2)
        self.assertGreaterEqual(report["failed"], 1)
        self.assertGreaterEqual(report["inserted"], 1)

    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    def test_map_odds_snapshots_includes_player_goalscorer_market(self):
        """Cantiere 'giocatori che segnano': il mercato 'Anytime Goal Scorer'
        (bet id 92, API-Sports) deve finire negli snapshot anche se
        BET_BOOKMAKERS/bet.json (patchato qui a solo id 1, come le altre
        fixture di questo file) non lo contiene - PLAYER_MARKET_BET_IDS si
        unisce sempre, indipendentemente dalla whitelist team-level."""
        payload = [
            {
                "update": "2026-10-10T13:00:00+00:00",
                "bookmakers": [
                    {
                        "name": "Bet365",
                        "bets": [
                            {
                                "id": 92,
                                "name": "Anytime Goal Scorer",
                                "values": [
                                    {"value": "Milutin Osmajic", "odd": "3.40"},
                                    {"value": "Nicolo Fagioli", "odd": "7.00"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]

        snapshots = map_odds_snapshots(id_match="match-1", id_fixture=1550140, fixture_bookmakers=payload)

        self.assertEqual(len(snapshots), 2)
        self.assertTrue(all(s.market == "player_anytime_goalscorer" for s in snapshots))
        self.assertEqual({s.outcome for s in snapshots}, {"Milutin Osmajic", "Nicolo Fagioli"})
        self.assertTrue(all(s.line is None for s in snapshots))

    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    def test_map_odds_ignores_player_goalscorer_market(self):
        """Il mercato giocatore NON deve finire nella riga piatta di feature
        pre-match (`map_odds`/`switch_bet`): quella whitelist resta solo
        `BET_BOOKMAKERS`, mai unita a `PLAYER_MARKET_BET_IDS` - altrimenti 40+
        giocatori per partita diventerebbero colonne della tabella Odds."""
        payload = [
            {
                "bookmakers": [
                    {
                        "name": "Bet365",
                        "bets": [
                            {
                                "id": 92,
                                "name": "Anytime Goal Scorer",
                                "values": [{"value": "Milutin Osmajic", "odd": "3.40"}],
                            }
                        ],
                    }
                ]
            }
        ]

        result = map_odds(match=None, id_fix=1550140, fixture_bookmakers=payload)

        self.assertIsNotNone(result)
        self.assertNotIn("player_anytime_goalscorer", result)

    @patch("src.service_ia.pre_processing.download_match_service.repo_match.massive_update_bulk")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.search_filter")
    def test_calculate_mean_runs_bulk_update(self, mock_search_filter, mock_update_bulk):
        match = Match(
            id_match_fk="m1",
            id_fixture=1,
            id_team_home=10,
            id_team_away=20,
            name_home="A",
            name_away="B",
            date_match="2026-01-01T12:00:00+00:00",
            season=2026,
            status="FT",
        )
        match.statistics = []

        match_2 = Match(
            id_match_fk="m2",
            id_fixture=2,
            id_team_home=10,
            id_team_away=30,
            name_home="A",
            name_away="C",
            date_match="2026-01-02T12:00:00+00:00",
            season=2026,
            status="FT",
        )
        match_2.statistics = []

        mock_search_filter.return_value = [match, match_2]

        calculate_mean(with_season=2026, force_mean=True, teams=[10])

        mock_search_filter.assert_called()
        mock_update_bulk.assert_called()

    @patch("src.service_ia.pre_processing.download_match_service.repo_match.massive_update_bulk")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.search_filter")
    def test_calculate_mean_with_teams_does_not_recompute_opponent_mean(self, mock_search_filter, mock_update_bulk):
        """Bug fix 2026-09-07 (era un TODO esplicito nel codice): con
        `teams=[10]`, il filtro OR usato per popolare `all_match` include
        anche le partite dell'avversario 20 (andata/ritorno contro la 10).
        PRIMA del fix, 20 finiva comunque in `id_teams` e la sua media
        veniva ricalcolata usando SOLO le partite contro la 10 (sottoinsieme
        parziale, mai lo storico stagionale reale di 20) - sovrascrivendo un
        valore sbagliato. Con `teams` specificato il ricalcolo deve restare
        limitato ESATTAMENTE alle squadre richieste: per il match di
        ritorno, `mean_statistics` deve contenere SOLO l'aggiornamento della
        10 (un dict singolo), MAI una lista con dentro anche la 20."""
        match_1 = Match(
            id_match_fk="m1", id_fixture=1, id_team_home=10, id_team_away=20,
            name_home="A", name_away="B", date_match="2026-01-01T12:00:00+00:00",
            season=2026, status="FT",
        )
        match_1.statistics = [
            Statistics(id_statistics_fk="s1", statistics_team_id=10),
            Statistics(id_statistics_fk="s2", statistics_team_id=20),
        ]

        match_2 = Match(
            id_match_fk="m2", id_fixture=2, id_team_home=20, id_team_away=10,
            name_home="B", name_away="A", date_match="2026-02-01T12:00:00+00:00",
            season=2026, status="FT",
        )
        match_2.statistics = [
            Statistics(id_statistics_fk="s3", statistics_team_id=20),
            Statistics(id_statistics_fk="s4", statistics_team_id=10),
        ]

        mock_search_filter.return_value = [match_1, match_2]

        calculate_mean(with_season=2026, force_mean=True, teams=[10])

        list_obj = mock_update_bulk.call_args[0][0]
        entry_m2 = next(e for e in list_obj if e["id_match_fk"] == "m2")
        mean_stats = entry_m2["mean_statistics"]

        self.assertIsInstance(mean_stats, dict)  # MAI una lista (che indicherebbe il ricalcolo anche di 20)
        self.assertEqual(mean_stats["id_team"], 10)


class TestDownloadImportOnlyFixtureIds(unittest.TestCase):
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_only_requested_fixture_is_processed(
        self, mock_filter_by, mock_upsert, _mock_save, _mock_snapshot, _mock_form, _ev, _lu, _st
    ):
        """Aggiornamento puntuale: dell'elenco della lega/data si elabora solo la fixture richiesta."""
        mock_filter_by.return_value.first.return_value = None
        mock_upsert.return_value = ("id-x", True)
        provider = FakeProvider(
            fixtures=[_sample_fixture(fixture_id=111), _sample_fixture(fixture_id=222)],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026], leagues=[135], fixture_date="2026-09-01", statuses="FT",
            provider=provider, only_fixture_ids=[222],
        )

        self.assertEqual(report["fixtures_seen"], 1)
        self.assertEqual(report["inserted"], 1)
        mock_upsert.assert_called_once()
        self.assertEqual(mock_upsert.call_args[0][0]["id_fixture"], 222)

    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture")
    def test_fixture_not_in_provider_list_processes_nothing(self, mock_upsert):
        provider = FakeProvider(fixtures=[_sample_fixture(fixture_id=111)])

        report = download_import_matches(
            seasons=[2026], leagues=[135], fixture_date="2026-09-01", statuses="FT",
            provider=provider, only_fixture_ids=[999],
        )

        self.assertEqual(report["fixtures_seen"], 0)
        mock_upsert.assert_not_called()


class FakeProviderQuotaExceededOnOdds(FakeProvider):
    """Simula la quota GIORNALIERA che si esaurisce DURANTE il processing
    di una fixture (su `get_fixture_odds`), non durante `get_fixtures`."""

    def get_fixture_odds(self, fixture_id):
        raise ApiSportsQuotaExceededError("quota esaurita (test)")


class TestDownloadImportMatchesQuotaExceededMidway(unittest.TestCase):
    """BUGFIX 2026-09-06: quando la quota si esaurisce DENTRO il loop
    per-fixture (get_fixture_statistics/get_fixture_odds), PRIMA veniva
    inghiottita dal blocco `except Exception` generico e il loop
    CONTINUAVA su tutte le fixture/leghe rimanenti senza mai impostare
    `quota_exceeded=True` - causa principale per cui "Aggiorna tutto"
    restava "in esecuzione" per decine di minuti/ore invece di fermarsi
    subito, come gia' avveniva per l'eccezione sollevata da
    `get_fixtures`."""

    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save_all")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_stops_immediately_and_flags_quota_exceeded(
        self,
        mock_filter_by,
        _mock_save,
        _mock_save_all,
        _mock_snapshot_save,
        _mock_form,
    ):
        mock_filter_by.return_value.first.return_value = None
        # 3 fixture nella stessa lega: la quota si esaurisce SULLA PRIMA
        # (get_fixture_odds) - le altre 2 non devono essere processate.
        provider = FakeProviderQuotaExceededOnOdds(
            fixtures=[_sample_fixture(1326590), _sample_fixture(1326591), _sample_fixture(1326592)],
            statistics=_sample_statistics(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        self.assertTrue(report["quota_exceeded"])
        # Nessuna fixture completata: la primissima ha gia' fatto scattare
        # l'interruzione immediata (nessun `continue` sulle successive).
        self.assertEqual(report["inserted"], 0)
        self.assertEqual(report["updated"], 0)

    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save_all")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_stops_across_multiple_leagues(
        self,
        mock_filter_by,
        _mock_save,
        _mock_save_all,
        _mock_snapshot_save,
        _mock_form,
    ):
        """La quota esaurita durante la lega 135 deve fermare ANCHE il
        tentativo sulla lega successiva (136) - mai una chiamata HTTP in
        piu' dopo che la quota giornaliera e' gia' segnalata esaurita."""
        mock_filter_by.return_value.first.return_value = None
        provider = FakeProviderQuotaExceededOnOdds(
            fixtures=[_sample_fixture(1326590)],
            statistics=_sample_statistics(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135, 136],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        self.assertTrue(report["quota_exceeded"])
        # Una sola lega vista: fixtures_seen conta SOLO la prima lega (135),
        # la seconda (136) non viene nemmeno interrogata.
        self.assertEqual(report["fixtures_seen"], 1)


class TestMapOddsGoalNoGoalBugfix(unittest.TestCase):
    """BUGFIX 2026-09-08: `alternate_value` viene lowercased PRIMA del
    confronto con 'Yes'/'Draw/away' (maiuscole) - il confronto era sempre
    falso, quindi sia "Yes" che "No" di Both Teams Score finivano sulla
    STESSA chiave 'no_goal_{bookmaker}', con la seconda occorrenza che
    sovrascriveva silenziosamente la prima (dati persi, non solo
    etichettati male)."""

    def _fixture_bookmakers(self, bet_id: int, bet_name: str, values: list[dict]) -> list[dict]:
        return [{"bookmakers": [{"name": "Bet365", "bets": [{"id": bet_id, "name": bet_name, "values": values}]}]}]

    def test_goal_and_no_goal_odds_stored_under_distinct_keys(self):
        fixture_bookmakers = self._fixture_bookmakers(
            bet_id=8,
            bet_name="Both Teams Score",
            values=[{"value": "Yes", "odd": "1.75"}, {"value": "No", "odd": "2.05"}],
        )
        result = map_odds(match=None, id_fix=123, fixture_bookmakers=fixture_bookmakers)

        gg_odds = result["goal_no_goal"]
        # Nota: 'goal_'/'no_goal_' hanno gia' un underscore finale, +
        # quello aggiunto da head_title = f'{alternate_value}_{name_book}'
        # -> doppio underscore, comportamento preesistente e innocuo (non
        # e' il bug qui sotto test), invariato da questo fix.
        self.assertIn("goal__Bet365", gg_odds)
        self.assertIn("no_goal__Bet365", gg_odds)
        self.assertEqual(gg_odds["goal__Bet365"], "1.75")
        self.assertEqual(gg_odds["no_goal__Bet365"], "2.05")

    def test_double_chance_draw_away_labeled_correctly(self):
        fixture_bookmakers = self._fixture_bookmakers(
            bet_id=12,
            bet_name="Double Chance",
            values=[{"value": "Draw/Away", "odd": "1.40"}],
        )
        result = map_odds(match=None, id_fix=123, fixture_bookmakers=fixture_bookmakers)

        self.assertIn("X2_Bet365", result["dc"])
        self.assertEqual(result["dc"]["X2_Bet365"], "1.40")


class TestMapBaseMatchScore(unittest.TestCase):
    """`map_base_match` (2026-09-10, richiesto esplicitamente dall'operatore
    dopo aver segnalato partite "Finita" senza alcun punteggio mostrato in
    Dashboard): il punteggio finale va salvato SEMPRE dalla risposta
    'fixtures' leggera (`score.fulltime`), indipendentemente da eventuali
    statistiche dettagliate (`fixtures/statistics`, spesso assenti per
    campionati minori) - stessa fonte gia' usata da `map_statistic` per
    `Statistics.score_ft`, cosi' i due valori restano coerenti."""

    def test_extracts_score_from_fixture_score_fulltime(self):
        dict_match = map_base_match(match=None, id_fix=1326590, fixture=_sample_fixture(), league=135, season=2026)
        self.assertEqual(dict_match["score_home"], 2)
        self.assertEqual(dict_match["score_away"], 1)

    def test_none_when_fixture_not_yet_played(self):
        fixture = _sample_fixture(status="NS")
        fixture["score"] = {"halftime": {"home": None, "away": None}, "fulltime": {"home": None, "away": None}}
        dict_match = map_base_match(match=None, id_fix=1326590, fixture=fixture, league=135, season=2026)
        self.assertIsNone(dict_match["score_home"])
        self.assertIsNone(dict_match["score_away"])

    def test_none_when_score_key_missing_entirely(self):
        fixture = _sample_fixture()
        del fixture["score"]
        dict_match = map_base_match(match=None, id_fix=1326590, fixture=fixture, league=135, season=2026)
        self.assertIsNone(dict_match["score_home"])
        self.assertIsNone(dict_match["score_away"])


class TestMapBaseMatchTitleLeague(unittest.TestCase):
    """`title_league` (2026-10-04): questo import API-Sports non lo
    popolava mai, lasciandolo valorizzato solo dall'import storico
    odds-api (`migrate_df_to_db.py`) - le fixture mai toccate da
    quell'import mostravano in UI l'id numerico di `current_league`
    invece del nome del campionato."""

    def test_uses_api_sports_league_name_when_title_league_never_set(self):
        fixture = _sample_fixture()
        fixture["league"]["name"] = "Serie A"
        dict_match = map_base_match(match=None, id_fix=1326590, fixture=fixture, league=135, season=2026)
        self.assertEqual(dict_match["title_league"], "Serie A")

    def test_none_when_fixture_has_no_league_name(self):
        dict_match = map_base_match(match=None, id_fix=1326590, fixture=_sample_fixture(), league=135, season=2026)
        self.assertIsNone(dict_match["title_league"])

    def test_never_overwrites_a_title_league_already_set_by_odds_api(self):
        fixture = _sample_fixture()
        fixture["league"]["name"] = "Serie A"
        existing_match = Match(title_league="Italy Serie A")
        dict_match = map_base_match(match=existing_match, id_fix=1326590, fixture=fixture, league=135, season=2026)
        self.assertEqual(dict_match["title_league"], "Italy Serie A")


class TestDownloadImportMatchesScoreWithoutStatistics(unittest.TestCase):
    """Regressione reale segnalata dall'operatore (2026-09-10): una fixture
    "Finita" per cui l'endpoint statistiche dedicato non ha dati (leghe
    minori) deve comunque finire a DB con `score_home`/`score_away`
    popolati - non piu' un punteggio "- - -" in Dashboard."""

    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture",
           return_value=("nuovo-id", True))
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_score_saved_even_when_statistics_endpoint_returns_nothing(
        self, mock_filter_by, mock_upsert, mock_save, _mock_snapshot_save, _mock_form, _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        mock_filter_by.return_value.first.return_value = None
        provider = FakeProvider(
            fixtures=[_sample_fixture(status="FT")],
            statistics=[],  # esattamente il gap segnalato: nessuna statistica disponibile
            odds=[],
        )

        report = download_import_matches(
            seasons=[2026], leagues=[135], fixture_date="2026-09-01", statuses="FT", provider=provider,
        )

        self.assertEqual(report["inserted"], 1)
        # 2026-09-15: il punteggio non passa piu' da `save_all` (rimosso) ma
        # dalle colonne base dell'upsert; `save` porta comunque l'oggetto
        # completo per le relazioni, quindi il controllo vale su entrambi.
        colonne_upsert = mock_upsert.call_args[0][0]
        self.assertEqual(colonne_upsert["score_home"], 2)
        self.assertEqual(colonne_upsert["score_away"], 1)
        salvato = mock_save.call_args[0][0]
        self.assertEqual(salvato.score_home, 2)
        self.assertEqual(salvato.score_away, 1)
        self.assertEqual(salvato.statistics, [])


class TestDownloadImportMatchesLegaNonDisponibile(unittest.TestCase):
    """Bug fix 2026-09-15. Quando il provider non risponde per una lega (retry
    esauriti), `request()` ora solleva `ApiSportsUnavailableError` invece di
    restituire `[]` - vedi `api_sports_provider_test.py`. Qui si verifica il
    lato chiamante: il fallimento deve essere REGISTRATO (`failed_leagues` +
    `errors`) ma NON interrompere il giro sulle leghe successive, a differenza
    della quota giornaliera esaurita che invece ferma tutto perche'
    riguardera' identicamente ogni chiamata seguente."""

    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_stats_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_lineup_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.repo_player.has_events_for_fixture", return_value=True)
    @patch("src.service_ia.pre_processing.download_match_service.BET_BOOKMAKERS", [{"id": 1}])
    @patch("src.service_ia.pre_processing.download_match_service.form_last_5_tot", return_value=None)
    @patch("src.service_ia.pre_processing.download_match_service.repo_snapshot.save_many")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.save")
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.upsert_base_by_fixture",
           return_value=("nuovo-id", True))
    @patch("src.service_ia.pre_processing.download_match_service.repo_match.filter_by")
    def test_lega_non_disponibile_registrata_e_giro_continua(
        self, mock_filter_by, _mock_upsert, _mock_save, _mock_snapshot_save, _mock_form, _mock_has_events, _mock_has_lineup, _mock_has_stats,
    ):
        mock_filter_by.return_value.first.return_value = None

        class ProviderConLegaRotta(FakeProvider):
            def get_fixtures(self, **params):
                if params.get("league") == 135:
                    raise ApiSportsUnavailableError("503 per 3 tentativi")
                return super().get_fixtures(**params)

        provider = ProviderConLegaRotta(
            fixtures=[_sample_fixture()],
            statistics=_sample_statistics(),
            odds=_sample_odds_payload(),
        )

        report = download_import_matches(
            seasons=[2026],
            leagues=[135, 140],
            fixture_date="2026-09-01",
            statuses="FT",
            provider=provider,
        )

        # La lega rotta e' contata a parte e lascia traccia...
        self.assertEqual(report["failed_leagues"], 1)
        self.assertTrue(any("non disponibile" in e["error"] for e in report["errors"]))
        # ...e NON e' una quota esaurita, quindi il giro non si ferma:
        self.assertFalse(report["quota_exceeded"])
        # la seconda lega e' stata importata regolarmente.
        self.assertEqual(report["fixtures_seen"], 1)
        self.assertEqual(report["inserted"], 1)


if __name__ == "__main__":
    unittest.main()
