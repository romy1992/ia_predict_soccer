"""Client di test autenticato.

Il middleware dell'API rifiuta con 401 ogni richiesta senza il cookie di login, tranne le rotte pubbliche
(`auth.PUBLIC_PATHS`). I test degli endpoint usano un segreto JWT e credenziali fissi, solo per il test.
"""

from unittest import mock

from fastapi.testclient import TestClient

from src.api import auth

TEST_SECRET = "unit-test-secret"
TEST_CREDENTIALS = auth.Credentials("test-admin", "", 0)


def start_test_auth(test_case) -> None:
    """Segreto JWT e credenziali fissi per la durata del test (ripristinati a fine test)."""
    for patcher in (
        mock.patch.object(auth, "JWT_SECRET", TEST_SECRET),
        mock.patch.object(auth, "current_credentials", return_value=TEST_CREDENTIALS),
    ):
        patcher.start()
        test_case.addCleanup(patcher.stop)


def authed_client(app) -> TestClient:
    client = TestClient(app)
    token = auth.create_access_token(TEST_CREDENTIALS.username, TEST_CREDENTIALS.version)
    client.cookies.set(auth.AUTH_COOKIE_NAME, token)
    return client
