"""/api/process turns away a caller that submits in a loop.

A client can retry a refused submission in a loop. The limit is per
credential and per address, counted before anything else of the route runs,
and far above what a person or an agent submits.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("dotenv")
import app  # noqa: E402
from fastapi import HTTPException  # noqa: E402


def _req(auth="", key="", host="203.0.113.7"):
    headers = {}
    if auth:
        headers["Authorization"] = auth
    if key:
        headers["X-API-Key"] = key
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host) if host else None)


@pytest.fixture(autouse=True)
def _cloud(monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    monkeypatch.setattr(app, "_submit_times", {})


def _burst(request, n, start=1000.0):
    for i in range(n):
        app._check_submit_rate(request, now=start + i)


def test_a_credential_gets_its_budget_then_a_429_with_retry_after():
    r = _req(auth="Bearer osk_a")
    _burst(r, app.SUBMITS_PER_CREDENTIAL)
    with pytest.raises(HTTPException) as e:
        app._check_submit_rate(r, now=1000.0 + app.SUBMITS_PER_CREDENTIAL)
    assert e.value.status_code == 429
    assert int(e.value.headers["Retry-After"]) > 0


def test_the_window_slides():
    r = _req(auth="Bearer osk_a")
    _burst(r, app.SUBMITS_PER_CREDENTIAL)
    app._check_submit_rate(r, now=1000.0 + app.SUBMIT_WINDOW_SECONDS + 1)


def test_two_accounts_behind_one_address_each_have_their_own_budget():
    _burst(_req(auth="Bearer osk_a"), app.SUBMITS_PER_CREDENTIAL)
    _burst(_req(key="osk_b"), app.SUBMITS_PER_CREDENTIAL, start=2000.0)


def test_rotating_credentials_from_one_address_stops_at_the_address_budget():
    n = app.SUBMITS_PER_ADDRESS
    for i in range(n):
        app._check_submit_rate(_req(auth=f"Bearer osk_{i}"), now=1000.0 + i)
    with pytest.raises(HTTPException):
        app._check_submit_rate(_req(auth="Bearer osk_new"), now=1000.0 + n)


def test_refused_attempts_do_not_extend_the_wait():
    r = _req(auth="Bearer osk_a")
    _burst(r, app.SUBMITS_PER_CREDENTIAL)
    for i in range(500):                 # the loop keeps going
        with pytest.raises(HTTPException):
            app._check_submit_rate(r, now=1100.0 + i * 0.1)
    app._check_submit_rate(r, now=1000.0 + app.SUBMIT_WINDOW_SECONDS + 1)


def test_the_credential_is_not_kept_in_clear():
    app._check_submit_rate(_req(auth="Bearer osk_secret_value"), now=1.0)
    assert not any("osk_secret_value" in k for k in app._submit_times)


def test_self_host_is_never_limited(monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    _burst(_req(), app.SUBMITS_PER_ADDRESS * 2)
