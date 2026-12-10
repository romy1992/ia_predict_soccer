import itertools
import logging
import warnings
from types import SimpleNamespace
from unittest import mock

from src.log_noise import NOISY_LOGGERS, quiet_noisy_logs
from src.service_ia.pre_processing import api_sports_provider as provider_module
from src.service_ia.pre_processing.api_sports_provider import ApiSportsProvider

SKLEARN_DELAYED = (
    "`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel` to make it "
    "possible to propagate the scikit-learn configuration of the current thread to the joblib workers."
)


def test_quiet_noisy_logs_drops_only_the_sklearn_delayed_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet_noisy_logs()
        warnings.warn(SKLEARN_DELAYED, UserWarning)
        warnings.warn("un altro avviso", UserWarning)
    assert [str(w.message) for w in caught] == ["un altro avviso"]
    assert all(logging.getLogger(name).level == logging.WARNING for name in NOISY_LOGGERS)


def test_quota_is_logged_once_every_fifty_requests(caplog):
    response = SimpleNamespace(headers={
        "x-ratelimit-requests-remaining": "6000", "x-ratelimit-requests-limit": "7500",
        "x-ratelimit-limit": "300", "x-ratelimit-remaining": "200",
    })
    with mock.patch.object(provider_module, "_QUOTA_LOG_COUNTER", itertools.count()), \
            mock.patch.object(provider_module, "record_quota_snapshot") as snapshot, \
            caplog.at_level(logging.INFO):
        for _ in range(120):
            ApiSportsProvider._handle_quota_headers(response, skip_minute_sleep=True)
    quota_lines = [r for r in caplog.records if "API-Sports quota" in r.getMessage()]
    assert len(quota_lines) == 3  # richieste 1, 51 e 101
    assert snapshot.call_count == 120  # il pannello quota resta aggiornato a ogni richiesta
