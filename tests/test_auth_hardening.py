from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import security
from backend.database import initialize_database
from backend.routers import auth as auth_module

ADMIN = {"username": "admin", "password": "correct-horse"}
NEW_PASSWORD = "a-longer-new-password"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    db_path = tmp_path / "auth-hardening.db"
    initialize_database(str(db_path))
    monkeypatch.setattr(auth_module, "DB_PATH", str(db_path))
    monkeypatch.setattr(security, "DB_PATH", str(db_path))
    monkeypatch.setenv("MANDALA_LOGIN_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("MANDALA_LOGIN_LOCKOUT_SECONDS", "300")
    auth_module.reset_login_throttle()

    app = FastAPI()
    app.include_router(auth_module.router)
    with TestClient(app) as test_client:
        yield test_client
    auth_module.reset_login_throttle()


def _login(client: TestClient, password: str):
    return client.post(
        "/api/auth/login", json={"username": ADMIN["username"], "password": password}
    )


def test_repeated_failures_lock_the_client_out(client: TestClient) -> None:
    # Given: an existing account and three wrong passwords in a row.
    client.post("/api/auth/setup", json=ADMIN)
    for _ in range(3):
        assert _login(client, "wrong-password").status_code == 401

    # Then: even the correct password is refused, with a retry hint.
    locked = _login(client, ADMIN["password"])
    assert locked.status_code == 429
    assert "Too many failed logins" in locked.json()["detail"]
    assert int(locked.headers["retry-after"]) > 0


def test_a_successful_login_clears_the_failure_count(client: TestClient) -> None:
    # Given: two failures (below the limit) and then a correct password.
    client.post("/api/auth/setup", json=ADMIN)
    assert _login(client, "wrong").status_code == 401
    assert _login(client, "wrong").status_code == 401
    assert _login(client, ADMIN["password"]).status_code == 200

    # Then: the earlier failures no longer count toward the lockout.
    assert _login(client, "wrong").status_code == 401
    assert _login(client, "wrong").status_code == 401


def test_password_change_ends_every_older_session(client: TestClient) -> None:
    # Given: a second browser signed in with the old password.
    assert client.post("/api/auth/setup", json=ADMIN).status_code == 201
    other_browser = TestClient(client.app)
    assert _login(other_browser, ADMIN["password"]).status_code == 200
    assert other_browser.get("/api/auth/me").status_code == 200

    # When: the password is rotated.
    changed = client.post(
        "/api/auth/password",
        json={"current_password": ADMIN["password"], "new_password": NEW_PASSWORD},
    )

    # Then: this browser stays signed in on its fresh token...
    assert changed.status_code == 200
    assert client.get("/api/auth/me").status_code == 200

    # ...while the token minted before the change is refused.
    assert other_browser.get("/api/auth/me").status_code == 401

    # And only the new password can log in afterwards.
    client.cookies.clear()
    assert _login(client, ADMIN["password"]).status_code == 401
    assert _login(client, NEW_PASSWORD).status_code == 200


def test_password_change_requires_the_current_password(client: TestClient) -> None:
    client.post("/api/auth/setup", json=ADMIN)

    response = client.post(
        "/api/auth/password",
        json={"current_password": "not-the-password", "new_password": NEW_PASSWORD},
    )

    assert response.status_code == 401
    assert client.get("/api/auth/me").status_code == 200


def test_password_change_rejects_reusing_the_same_password(client: TestClient) -> None:
    client.post("/api/auth/setup", json=ADMIN)

    response = client.post(
        "/api/auth/password",
        json={"current_password": ADMIN["password"], "new_password": ADMIN["password"]},
    )

    assert response.status_code == 400


def test_secure_cookies_refuse_the_shipped_signing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: HTTPS cookies enabled and no private key configured.
    monkeypatch.setenv("MANDALA_COOKIE_SECURE", "1")
    monkeypatch.delenv("MANDALA_SECRET_KEY", raising=False)

    # Then: startup is refused instead of signing sessions with a public key.
    with pytest.raises(RuntimeError, match="MANDALA_SECRET_KEY"):
        security.reject_default_secret_in_secure_mode()

    # A private key (or plain http://localhost) is accepted.
    monkeypatch.setenv("MANDALA_SECRET_KEY", "a-private-signing-key-for-this-host")
    security.reject_default_secret_in_secure_mode()
    monkeypatch.setenv("MANDALA_COOKIE_SECURE", "0")
    security.reject_default_secret_in_secure_mode()
