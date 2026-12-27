"""Password sign-in for the app-directory review account: off unless both env
vars are set, and never a way in for any other email. The database-backed
success path is exercised against prod after deploy."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cloud import auth


def _client():
    app = FastAPI()
    app.include_router(auth.router)
    return TestClient(app)


def test_disabled_without_both_env_vars(monkeypatch):
    monkeypatch.delenv("REVIEW_LOGIN_EMAIL", raising=False)
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "pw")
    assert not auth.review_login_enabled()
    r = _client().post("/api/auth/review-login", json={"email": "a@b.com", "password": "pw"})
    assert r.status_code == 401


def test_wrong_email_or_password_is_refused(monkeypatch):
    monkeypatch.setenv("REVIEW_LOGIN_EMAIL", "Review@Example.com")
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "correct-horse")
    c = _client()
    assert c.post("/api/auth/review-login",
                  json={"email": "other@example.com", "password": "correct-horse"}).status_code == 401
    assert c.post("/api/auth/review-login",
                  json={"email": "review@example.com", "password": "wrong"}).status_code == 401


def test_login_method_flags_only_the_review_account(monkeypatch):
    monkeypatch.setenv("REVIEW_LOGIN_EMAIL", "Review@Example.com")
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "correct-horse")
    c = _client()
    assert c.post("/api/auth/login-method", json={"email": "review@example.com"}).json() == {"password": True}
    assert c.post("/api/auth/login-method", json={"email": "other@example.com"}).json() == {"password": False}
    monkeypatch.delenv("REVIEW_LOGIN_PASSWORD")
    assert c.post("/api/auth/login-method", json={"email": "review@example.com"}).json() == {"password": False}


def test_non_ascii_email_is_refused_not_a_500(monkeypatch):
    monkeypatch.setenv("REVIEW_LOGIN_EMAIL", "Review@Example.com")
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "correct-horse")
    c = _client()
    r = c.post("/api/auth/login-method", json={"email": "josé@example.com"})
    assert r.status_code == 200 and r.json() == {"password": False}
    r = c.post("/api/auth/review-login", json={"email": "josé@example.com", "password": "correct-horse"})
    assert r.status_code == 401
    assert c.post("/api/auth/login-method", json={"email": "review@example.com"}).json() == {"password": True}


def test_wrong_passwords_run_out(monkeypatch):
    monkeypatch.setenv("REVIEW_LOGIN_EMAIL", "review@example.com")
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(auth, "_review_failures", [])
    c = _client()
    body = {"email": "review@example.com", "password": "guess"}
    for _ in range(auth.REVIEW_LOGIN_MAX_PER_ADDRESS):
        assert c.post("/api/auth/review-login", json=body).status_code == 401
    assert c.post("/api/auth/review-login", json=body).status_code == 429
    # The right password is refused too while the address is blocked: a count
    # that let it through would stop nobody.
    assert c.post("/api/auth/review-login",
                  json={"email": "review@example.com", "password": "correct-horse"}).status_code == 429


def test_the_block_is_per_address_with_a_ceiling_for_all(monkeypatch):
    monkeypatch.setenv("REVIEW_LOGIN_EMAIL", "review@example.com")
    monkeypatch.setenv("REVIEW_LOGIN_PASSWORD", "correct-horse")
    monkeypatch.setattr(auth, "_review_failures", [])
    for _ in range(auth.REVIEW_LOGIN_MAX_PER_ADDRESS):
        auth._review_login_failed("203.0.113.5", now=1000.0)
    assert auth._review_login_blocked("203.0.113.5", now=1001.0)
    assert not auth._review_login_blocked("198.51.100.7", now=1001.0)
    # It lifts when the window has passed.
    assert not auth._review_login_blocked("203.0.113.5",
                                          now=1001.0 + auth.REVIEW_LOGIN_WINDOW_SECONDS)
    # Many addresses, one guess each: the ceiling for all of them.
    monkeypatch.setattr(auth, "_review_failures", [])
    for i in range(auth.REVIEW_LOGIN_MAX_TOTAL):
        auth._review_login_failed(f"203.0.113.{i}", now=2000.0)
    assert auth._review_login_blocked("192.0.2.1", now=2001.0)


def test_nothing_is_counted_while_the_login_is_off(monkeypatch):
    monkeypatch.delenv("REVIEW_LOGIN_EMAIL", raising=False)
    monkeypatch.delenv("REVIEW_LOGIN_PASSWORD", raising=False)
    monkeypatch.setattr(auth, "_review_failures", [])
    c = _client()
    for _ in range(20):
        assert c.post("/api/auth/review-login",
                      json={"email": "a@b.com", "password": "x"}).status_code == 401
    assert auth._review_failures == []
