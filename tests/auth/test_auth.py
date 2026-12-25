"""Tests for the auth module: registration, login, token refresh, protected routes."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nifty_quant.auth.models import User, RefreshToken, ensure_demo_user, init_db, db
from nifty_quant.auth.service import (
    hash_password,
    verify_password,
    create_access_token,
    decode_token,
    get_demo_credentials,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def fresh_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ensure every test gets an empty SQLite database isolated from .env.local."""
    monkeypatch.delenv("DEMO_USER_EMAIL", raising=False)
    monkeypatch.delenv("DEMO_USER_PASSWORD", raising=False)
    monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)
    db_path = str(tmp_path / "test_auth.db")
    init_db(db_path)
    yield
    db.close()


# ── Service layer tests ──────────────────────────────────────────────────────


class TestPasswordHashing:
    def test_hash_and_verify(self) -> None:
        pw = "s3cureP@ssw0rd!"
        hashed = hash_password(pw)
        assert hashed != pw
        assert verify_password(pw, hashed)

    def test_wrong_password_fails(self) -> None:
        hashed = hash_password("correct")
        assert not verify_password("wrong", hashed)


class TestJWT:
    def test_create_and_decode(self) -> None:
        data = {"sub": "user-123", "email": "a@b.com"}
        token = create_access_token(data)
        payload = decode_token(token)
        assert payload["sub"] == "user-123"
        assert payload["email"] == "a@b.com"
        assert payload["type"] == "access"


# ── API tests (via TestClient) ───────────────────────────────────────────────


@pytest.fixture()
def client():
    from nifty_quant.web.app import app
    with TestClient(app) as c:
        yield c


class TestAuthAPI:
    def _register(self, client, email="test@example.com", username="testuser", password="password123"):
        return client.post("/auth/register", json={
            "email": email,
            "username": username,
            "password": password,
        })

    def test_register_success(self, client) -> None:
        resp = self._register(client)
        assert resp.status_code == 201
        data = resp.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["user"]["email"] == "test@example.com"
        assert data["user"]["username"] == "testuser"
        # Cookies should be set
        assert "access_token" in resp.cookies
        assert "refresh_token" in resp.cookies

    def test_register_duplicate_email(self, client) -> None:
        self._register(client, email="dupe@example.com", username="user1")
        resp = self._register(client, email="dupe@example.com", username="user2")
        assert resp.status_code == 409

    def test_register_duplicate_username(self, client) -> None:
        self._register(client, email="a@example.com", username="sameuser")
        resp = self._register(client, email="b@example.com", username="sameuser")
        assert resp.status_code == 409

    def test_register_short_password(self, client) -> None:
        resp = self._register(client, password="short")
        assert resp.status_code == 422

    def test_register_invalid_email(self, client) -> None:
        resp = self._register(client, email="notanemail")
        assert resp.status_code == 422

    def test_login_success(self, client) -> None:
        self._register(client)
        resp = client.post("/auth/login", json={
            "email": "test@example.com",
            "password": "password123",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["user"]["email"] == "test@example.com"

    def test_login_wrong_password(self, client) -> None:
        self._register(client)
        resp = client.post("/auth/login", json={
            "email": "test@example.com",
            "password": "wrongpassword",
        })
        assert resp.status_code == 401

    def test_login_nonexistent_user(self, client) -> None:
        resp = client.post("/auth/login", json={
            "email": "nobody@example.com",
            "password": "password123",
        })
        assert resp.status_code == 401

    def test_me_authenticated(self, client) -> None:
        reg = self._register(client)
        token = reg.json()["access_token"]
        resp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.json()["email"] == "test@example.com"

    def test_me_no_token(self, client) -> None:
        resp = client.get("/auth/me")
        assert resp.status_code == 401

    def test_me_via_cookie(self, client) -> None:
        self._register(client)
        # Login sets cookies
        login_resp = client.post("/auth/login", json={
            "email": "test@example.com",
            "password": "password123",
        })
        # TestClient carries cookies forward automatically
        resp = client.get("/auth/me")
        assert resp.status_code == 200

    def test_refresh_rotates_tokens(self, client) -> None:
        self._register(client)
        login_resp = client.post("/auth/login", json={
            "email": "test@example.com",
            "password": "password123",
        })
        old_rt = login_resp.json()["refresh_token"]

        refresh_resp = client.post("/auth/refresh")
        assert refresh_resp.status_code == 200
        new_data = refresh_resp.json()
        assert new_data["refresh_token"] != old_rt

    def test_logout_clears_cookies(self, client) -> None:
        self._register(client)
        client.post("/auth/login", json={
            "email": "test@example.com",
            "password": "password123",
        })
        logout_resp = client.post("/auth/logout")
        assert logout_resp.status_code == 204

        # After logout, /auth/me should fail
        me_resp = client.get("/auth/me")
        assert me_resp.status_code == 401

    def test_dashboard_redirects_when_unauthenticated(self, client) -> None:
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code == 302
        assert "/login" in resp.headers["location"]

    def test_login_page_accessible(self, client) -> None:
        resp = client.get("/login")
        assert resp.status_code == 200
        assert "Sign In" in resp.text
        assert resp.headers.get("cache-control") == "no-store"


class TestDemoCredentials:
    def test_login_page_hides_demo_card_when_unconfigured(self, monkeypatch) -> None:
        monkeypatch.delenv("DEMO_USER_EMAIL", raising=False)
        monkeypatch.delenv("DEMO_USER_PASSWORD", raising=False)
        monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            resp = c.get("/login")

        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-store"
        assert 'id="fillDemoBtn"' not in resp.text
        assert "demo-credentials-box" not in resp.text
        assert "Demo Account" not in resp.text

    def test_demo_credentials_seeded_and_displayed_on_login_page(self, monkeypatch) -> None:
        monkeypatch.setenv("DEMO_USER_EMAIL", "demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "DemoQuant2026!")
        monkeypatch.setenv("DEMO_USER_USERNAME", "demo_trader")

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            page = c.get("/login")
            assert page.status_code == 200
            assert "Demo Account" in page.text
            assert 'id="fillDemoBtn"' in page.text
            assert 'data-demo-email="demo@niftyquant.dev"' in page.text
            assert 'data-demo-password="DemoQuant2026!"' in page.text
            assert "demo@niftyquant.dev" in page.text
            assert "DemoQuant2026!" in page.text

            login_resp = c.post(
                "/auth/login",
                json={
                    "email": "demo@niftyquant.dev",
                    "password": "DemoQuant2026!",
                },
            )
            assert login_resp.status_code == 200
            data = login_resp.json()
            assert data["user"]["email"] == "demo@niftyquant.dev"
            assert data["user"]["username"] == "demo_trader"

            me_resp = c.get("/auth/me")
            assert me_resp.status_code == 200
            assert me_resp.json()["email"] == "demo@niftyquant.dev"

    def test_demo_user_seeding_is_idempotent_and_syncs_rotated_password(self, monkeypatch) -> None:
        monkeypatch.setenv("DEMO_USER_EMAIL", "demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "InitialDemoPass1!")
        monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)

        first = ensure_demo_user()
        second = ensure_demo_user()
        assert first is not None
        assert second is not None
        assert first.id == second.id
        assert first.username == "demo"

        monkeypatch.setenv("DEMO_USER_PASSWORD", "RotatedDemoPass2!")
        updated = ensure_demo_user()
        assert updated is not None
        assert updated.id == first.id

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            old_resp = c.post(
                "/auth/login",
                json={"email": "demo@niftyquant.dev", "password": "InitialDemoPass1!"},
            )
            assert old_resp.status_code == 401

            new_resp = c.post(
                "/auth/login",
                json={"email": "demo@niftyquant.dev", "password": "RotatedDemoPass2!"},
            )
            assert new_resp.status_code == 200

    def test_invalid_demo_credentials_config_is_ignored(self, monkeypatch) -> None:
        monkeypatch.setenv("DEMO_USER_EMAIL", "not-an-email")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "ValidPass123!")
        assert get_demo_credentials() is None

        monkeypatch.setenv("DEMO_USER_EMAIL", "demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "short")
        assert get_demo_credentials() is None

        monkeypatch.setenv("DEMO_USER_PASSWORD", "ValidPass123!")
        monkeypatch.setenv("DEMO_USER_USERNAME", "bad username!")
        assert get_demo_credentials() is None

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            resp = c.get("/login")
            assert resp.status_code == 200
            assert 'id="fillDemoBtn"' not in resp.text
            assert "demo-credentials-box" not in resp.text

    def test_demo_credentials_html_escaped_on_login_page(self, monkeypatch) -> None:
        monkeypatch.setenv("DEMO_USER_EMAIL", "demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", '<script>alert("x")</script>')
        monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            resp = c.get("/login")

        assert resp.status_code == 200
        assert '<script>alert("x")</script>' not in resp.text
        assert "&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt;" in resp.text

    def test_demo_seeding_handles_existing_username_collision(self, monkeypatch) -> None:
        User.create(
            email="existing@example.com",
            username="demo",
            hashed_password=hash_password("ExistingPass123!"),
        )
        monkeypatch.setenv("DEMO_USER_EMAIL", "demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "DemoQuant2026!")
        monkeypatch.delenv("DEMO_USER_USERNAME", raising=False)

        seeded = ensure_demo_user()
        assert seeded is not None
        assert seeded.email == "demo@niftyquant.dev"
        assert seeded.username.startswith("demo_")
        assert verify_password("DemoQuant2026!", seeded.hashed_password)

    def test_legacy_schema_without_defaults_supports_demo_seed_and_login(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import sqlite3

        legacy_db = tmp_path / "legacy_peewee.db"
        with sqlite3.connect(legacy_db) as conn:
            conn.execute(
                'CREATE TABLE "users" ('
                '"id" TEXT NOT NULL PRIMARY KEY, '
                '"email" VARCHAR(255) NOT NULL UNIQUE, '
                '"username" VARCHAR(100) NOT NULL UNIQUE, '
                '"hashed_password" VARCHAR(255) NOT NULL, '
                '"is_active" INTEGER NOT NULL, '
                '"created_at" DATETIME NOT NULL)'
            )
            conn.execute(
                'CREATE TABLE "refresh_tokens" ('
                '"id" TEXT NOT NULL PRIMARY KEY, '
                '"user_id" TEXT NOT NULL, '
                '"token_hash" VARCHAR(64) NOT NULL UNIQUE, '
                '"expires_at" DATETIME NOT NULL, '
                '"revoked" INTEGER NOT NULL, '
                '"created_at" DATETIME NOT NULL)'
            )
            conn.commit()

        monkeypatch.setenv("DEMO_USER_EMAIL", "legacy-demo@niftyquant.dev")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "LegacyPass2026!")
        monkeypatch.setenv("DEMO_USER_USERNAME", "legacy_demo")

        init_db(str(legacy_db))

        from nifty_quant.web.app import app

        with TestClient(app) as c:
            resp = c.post(
                "/auth/login",
                json={
                    "email": "legacy-demo@niftyquant.dev",
                    "password": "LegacyPass2026!",
                },
            )
            assert resp.status_code == 200
            assert resp.json()["user"]["email"] == "legacy-demo@niftyquant.dev"


