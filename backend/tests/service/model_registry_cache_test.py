"""Cache del registro modelli: una copia scaduta non fa aspettare la richiesta."""

import threading
import unittest
from unittest import mock

from src.service_ia.training import model_registry as mr
from src.service_ia.training.model_registry import ModelRegistry

PREFIX = "test_registry_cache/runs/"


class RegistryCacheTest(unittest.TestCase):
    def setUp(self):
        ModelRegistry._ROWS_CACHE.pop(PREFIX, None)
        ModelRegistry._REFRESHING.discard(PREFIX)

    tearDown = setUp

    def test_first_read_loads_then_expired_copy_is_served_while_refreshing(self):
        calls = []
        release = threading.Event()

        def fake_list_json(prefix):
            calls.append(prefix)
            if len(calls) > 1:
                release.wait(2)
            return [{"run_id": f"r{len(calls)}"}]

        with mock.patch.object(mr.bucket_store, "list_json", side_effect=fake_list_json):
            self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "r1"}])
            stamp, rows = ModelRegistry._ROWS_CACHE[PREFIX]
            ModelRegistry._ROWS_CACHE[PREFIX] = (stamp - mr._CACHE_TTL_SECONDS - 1, rows)

            # Scaduta: risposta immediata con la copia vecchia, un solo aggiornamento in corso.
            self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "r1"}])
            self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "r1"}])
            release.set()
            for _ in range(200):
                if PREFIX not in ModelRegistry._REFRESHING:
                    break
                threading.Event().wait(0.01)

        self.assertEqual(len(calls), 2)
        self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "r2"}])

    def test_invalidation_during_refresh_is_not_overwritten(self):
        release = threading.Event()
        results = iter([[{"run_id": "old"}], [{"run_id": "stale"}], [{"run_id": "new"}]])

        def fake_list_json(prefix):
            value = next(results)
            if value == [{"run_id": "stale"}]:
                release.wait(2)
            return value

        with mock.patch.object(mr.bucket_store, "list_json", side_effect=fake_list_json):
            ModelRegistry._list_rows(PREFIX)
            stamp, rows = ModelRegistry._ROWS_CACHE[PREFIX]
            ModelRegistry._ROWS_CACHE[PREFIX] = (stamp - mr._CACHE_TTL_SECONDS - 1, rows)
            ModelRegistry._list_rows(PREFIX)  # parte l'aggiornamento lento
            ModelRegistry._invalidate_cache(PREFIX)  # una scrittura nel processo
            self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "new"}])
            release.set()
            for _ in range(200):
                if PREFIX not in ModelRegistry._REFRESHING:
                    break
                threading.Event().wait(0.01)

        self.assertEqual(ModelRegistry._list_rows(PREFIX), [{"run_id": "new"}])


if __name__ == "__main__":
    unittest.main()
