"""Quota mensile SportAPI7: riserva per l'altro progetto, header RapidAPI, stato per Impostazioni."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from src.service_ia.sportapi7 import quota_state
from src.service_ia.sportapi7.client import SportApi7Client, SportApi7ReserveError

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


class _Resp:
    status_code = 200

    def __init__(self, headers):
        self.headers = headers

    def json(self):
        return {"seasons": []}


class ReserveGuardTest(unittest.TestCase):
    def _client(self, remaining):
        calls = []

        def transport(path):
            calls.append(path)
            return 200, {"ok": True}

        return SportApi7Client(api_key="k", transport=transport, reserve=1000, known_remaining=remaining), calls

    def test_stops_at_reserve_without_calling(self):
        client, calls = self._client(1000)
        with self.assertRaises(SportApi7ReserveError):
            client.get("/api/v1/x")
        self.assertEqual((calls, client.requests_made), ([], 0))

    def test_calls_above_reserve_and_without_known_value(self):
        client, calls = self._client(1001)
        client.get("/api/v1/x")
        self.assertEqual(len(calls), 1)
        unknown = SportApi7Client(api_key="k", transport=lambda _p: (200, {}), reserve=1000)
        self.assertEqual(unknown.get("/api/v1/y"), {})  # rimaste sconosciute: la prima chiamata le legge

    def test_headers_give_limit_remaining_and_reset(self):
        client = SportApi7Client(api_key="k", host="h", reserve=1000)
        headers = {"X-Ratelimit-Requests-Limit": "15000", "X-Ratelimit-Requests-Remaining": "999",
                   "X-Ratelimit-Requests-Reset": "86400"}
        with mock.patch("src.service_ia.sportapi7.client.requests.get", return_value=_Resp(headers)):
            client.get("/api/v1/x")
        self.assertEqual((client.quota_limit, client.quota_remaining, client.quota_reset_seconds), (15000, 999, 86400))
        with self.assertRaises(SportApi7ReserveError):  # ora sotto la riserva
            client.get("/api/v1/other")


class QuotaStateTest(unittest.TestCase):
    def test_reserve_default_and_env(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("SPORTAPI7_QUOTA_RESERVE", None)
            self.assertEqual(quota_state.reserve_calls(), 1000)
            os.environ["SPORTAPI7_QUOTA_RESERVE"] = "1500"
            self.assertEqual(quota_state.reserve_calls(), 1500)
            os.environ.pop("SPORTAPI7_QUOTA_RESERVE")

    def test_summary_numbers_and_threshold(self):
        snap = {"remaining": 6861, "limit": 15000, "reset_at": (NOW + timedelta(days=30)).isoformat(),
                "updated_at": NOW.isoformat()}
        out = quota_state.summary(snap, reserve=1000, now=NOW)
        self.assertEqual((out["used"], out["usable_remaining"], out["reserve_reached"]), (8139, 5861, False))
        self.assertEqual((out["used_percentage"], out["reserve_threshold_percentage"]), (54.3, 93.3))
        self.assertFalse(out["renewed_since_snapshot"])
        low = quota_state.summary({**snap, "remaining": 900}, reserve=1000, now=NOW)
        self.assertEqual((low["usable_remaining"], low["reserve_reached"]), (0, True))
        self.assertFalse(quota_state.summary({}, reserve=1000)["available"])

    def test_known_remaining_expires_at_reset(self):
        snap = {"remaining": 1200, "reset_at": (NOW + timedelta(hours=1)).isoformat()}
        self.assertEqual(quota_state.known_remaining(snap, now=NOW), 1200)
        self.assertIsNone(quota_state.known_remaining(snap, now=NOW + timedelta(hours=2)))
        self.assertIsNone(quota_state.known_remaining({}, now=NOW))

    def test_record_from_client_merges_into_bucket(self):
        store = {quota_state.STATE_KEY: {"other": 1}}
        client = SportApi7Client(api_key="k", transport=lambda _p: (200, {}))
        client.quota_remaining, client.quota_limit, client.quota_reset_seconds = 5000, 15000, 3600
        with mock.patch.object(quota_state.bucket_store, "get_json", side_effect=lambda k, default=None: store.get(k, default)), \
                mock.patch.object(quota_state.bucket_store, "put_json", side_effect=lambda k, v: store.__setitem__(k, v)):
            quota_state.record_from_client(client, now=NOW)
            quota_state.record_from_client(SportApi7Client(api_key="k"), now=NOW)  # mai chiamato: niente
        saved = store[quota_state.STATE_KEY]
        self.assertEqual((saved["other"], saved["remaining"], saved["limit"]), (1, 5000, 15000))
        self.assertEqual(saved["reset_at"], (NOW + timedelta(hours=1)).isoformat())


class SettingsEndpointTest(unittest.TestCase):
    def test_refresh_reads_headers_and_get_reads_saved_value(self):
        from src.api import main

        store: dict = {}
        headers = {"X-Ratelimit-Requests-Limit": "15000", "X-Ratelimit-Requests-Remaining": "6000",
                   "X-Ratelimit-Requests-Reset": "86400"}
        with mock.patch.object(quota_state.bucket_store, "get_json", side_effect=lambda k, default=None: store.get(k, default)), \
                mock.patch.object(quota_state.bucket_store, "put_json", side_effect=lambda k, v: store.__setitem__(k, v)), \
                mock.patch.dict("os.environ", {"RAPIDAPI_KEY": "k"}), \
                mock.patch("src.service_ia.sportapi7.client.requests.get", return_value=_Resp(headers)) as get:
            empty = main.get_settings_sportapi7_quota()
            self.assertFalse(empty.available)
            live = main.post_settings_sportapi7_quota_refresh()
            again = main.get_settings_sportapi7_quota()
        self.assertEqual(get.call_count, 1)
        self.assertEqual((live.remaining, live.usable_remaining, live.reserve_calls), (6000, 5000, 1000))
        self.assertEqual((again.remaining, again.monthly_limit), (6000, 15000))


if __name__ == "__main__":
    unittest.main()
