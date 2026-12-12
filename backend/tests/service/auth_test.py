from __future__ import annotations

import time
from unittest import mock

import bcrypt
import jwt
from fastapi.testclient import TestClient

from src.api import auth


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def test_verify_password_correct_and_wrong():
    password_hash = _hash("correct-password")
    assert auth.verify_password("correct-password", password_hash) is True
    assert auth.verify_password("wrong-password", password_hash) is False


def test_verify_password_empty_hash_rejects():
    assert auth.verify_password("anything", "") is False


def test_create_and_decode_access_token_roundtrip():
    with mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"):
        token = auth.create_access_token("admin")
        assert auth.decode_token(token) == "admin"


def test_decode_token_rejects_tampered_token():
    with mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"):
        token = auth.create_access_token("admin")
    assert auth.decode_token(token + "tampered") is None


def test_decode_token_rejects_expired_token():
    with mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"):
        expired_payload = {"sub": "admin", "exp": int(time.time()) - 10}
        expired_token = jwt.encode(expired_payload, auth.JWT_SECRET, algorithm=auth.JWT_ALGORITHM)
        assert auth.decode_token(expired_token) is None


def test_decode_token_none_or_garbage_returns_none():
    assert auth.decode_token("not-a-jwt") is None


def test_cookie_kwargs_secure_uses_samesite_none():
    with mock.patch.object(auth, "COOKIE_SECURE", True):
        kwargs = auth.cookie_kwargs()
    assert kwargs["secure"] is True
    assert kwargs["samesite"] == "none"
    assert kwargs["httponly"] is True


def test_cookie_kwargs_insecure_falls_back_to_samesite_lax():
    with mock.patch.object(auth, "COOKIE_SECURE", False):
        kwargs = auth.cookie_kwargs()
    assert kwargs["secure"] is False
    assert kwargs["samesite"] == "lax"


def test_login_logout_and_protected_route_end_to_end():
    with (
        mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"),
        mock.patch.object(auth, "ADMIN_USERNAME", "admin"),
        mock.patch.object(auth, "COOKIE_SECURE", False),
        mock.patch.object(auth, "load_override", return_value=auth.Credentials("admin", _hash("s3cret"), 0)),
    ):
        auth.reset_credentials_cache()
        from src.api.main import app

        client = TestClient(app)

        # Pubblico senza cookie.
        assert client.get("/health").status_code == 200

        # Una route protetta qualsiasi, senza cookie, deve essere negata.
        assert client.get("/jobs/history").status_code == 401

        # Login con credenziali sbagliate: 401, nessun cookie settato.
        wrong = client.post("/auth/login", json={"username": "admin", "password": "wrong"})
        assert wrong.status_code == 401
        assert auth.AUTH_COOKIE_NAME not in wrong.cookies

        # Login corretto: 200 + cookie settato.
        ok = client.post("/auth/login", json={"username": "admin", "password": "s3cret"})
        assert ok.status_code == 200
        assert ok.json() == {"username": "admin"}
        assert auth.AUTH_COOKIE_NAME in client.cookies

        # Con il cookie, la stessa route protetta ora risponde.
        assert client.get("/auth/me").status_code == 200
        assert client.get("/auth/me").json() == {"username": "admin"}

        # Logout cancella il cookie: la route torna negata.
        logout_response = client.post("/auth/logout")
        assert logout_response.status_code == 200
        assert client.get("/auth/me").status_code == 401


def test_change_credentials_end_to_end():
    store = {}

    def fake_save(username, password_hash, password_plain=None):
        version = (store["creds"].version + 1) if "creds" in store else 1
        store["creds"] = auth.Credentials(username, password_hash, version)
        auth.reset_credentials_cache()
        return store["creds"]

    with (
        mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"),
        mock.patch.object(auth, "ADMIN_USERNAME", "admin"),
        mock.patch.object(auth, "COOKIE_SECURE", False),
        mock.patch.object(
            auth, "load_override",
            side_effect=lambda: store.get("creds") or auth.Credentials("admin", _hash("s3cret"), 0),
        ),
        mock.patch.object(auth, "save_override", side_effect=fake_save),
    ):
        auth.reset_credentials_cache()
        from src.api.main import app

        client = TestClient(app)
        assert client.post("/auth/login", json={"username": "admin", "password": "s3cret"}).status_code == 200
        old_cookie = client.cookies.get(auth.AUTH_COOKIE_NAME)

        # Senza login: negato. Password attuale errata: 403, nulla cambia.
        anonymous = TestClient(app)
        assert anonymous.post("/auth/credentials", json={"current_password": "s3cret", "new_password": "nuova-password"}).status_code == 401
        wrong = client.post("/auth/credentials", json={"current_password": "no", "new_password": "nuova-password"})
        assert wrong.status_code == 403
        assert "creds" not in store

        # Nessuna modifica richiesta / password troppo corta: 422.
        assert client.post("/auth/credentials", json={"current_password": "s3cret"}).status_code == 422
        assert client.post("/auth/credentials", json={"current_password": "s3cret", "new_password": "corta"}).status_code == 422

        ok = client.post(
            "/auth/credentials",
            json={"current_password": "s3cret", "new_username": "capo", "new_password": "nuova-password"},
        )
        assert ok.status_code == 200 and ok.json() == {"username": "capo"}
        assert client.get("/auth/me").json() == {"username": "capo"}

        # Il cookie precedente al cambio non vale piu'.
        stale = TestClient(app)
        stale.cookies.set(auth.AUTH_COOKIE_NAME, old_cookie)
        assert stale.get("/auth/me").status_code == 401

        # Vecchie credenziali rifiutate, nuove accettate.
        fresh = TestClient(app)
        assert fresh.post("/auth/login", json={"username": "admin", "password": "s3cret"}).status_code == 401
        assert fresh.post("/auth/login", json={"username": "capo", "password": "nuova-password"}).status_code == 200
    auth.reset_credentials_cache()


def test_agent_token_is_admin_but_never_sees_credentials_or_keys():
    token = "agent-token-for-tests-0123456789abcdef"
    with (
        mock.patch.object(auth, "JWT_SECRET", "unit-test-secret"),
        mock.patch.dict("os.environ", {"AGENT_API_TOKEN": token}),
    ):
        from src.api.main import app

        client = TestClient(app)
        agent = {auth.AGENT_TOKEN_HEADER: token}
        assert client.get("/jobs/history").status_code == 401
        assert client.get("/jobs/history", headers={auth.AGENT_TOKEN_HEADER: "wrong"}).status_code == 401
        assert client.get("/jobs/history", headers=agent).status_code != 401
        for path in ("/auth/credentials/reveal", "/settings/provider-keys", "/settings/provider-keys/x/reveal"):
            assert client.get(path, headers=agent).status_code == 403
        assert client.post("/auth/credentials", headers=agent, json={}).status_code == 403
        assert client.put("/settings/provider-keys/x", headers=agent, json={}).status_code == 403

    with mock.patch.dict("os.environ", {"AGENT_API_TOKEN": "short"}):
        assert not auth.agent_token_valid("short")
    with mock.patch.dict("os.environ", {"AGENT_API_TOKEN": ""}):
        assert not auth.agent_token_valid("")
