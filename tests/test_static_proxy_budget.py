"""The static proxies' fair-usage cap: told apart from a balance problem,
warned about before it bites, and the period restarted when it lifts."""
import asyncio
import json

import pytest

alerts = pytest.importorskip("cloud.alerts")
from cloud import static_proxy_budget as budget  # noqa: E402

CAP_JOB_ERROR = ("ERROR: [youtube] abcdefghijk: Unable to download API page: ('Unable to "
                 "connect to proxy', OSError('Tunnel connection failed: 429 Too Many "
                 "Requests'))")
CAP_PROBE_ERROR = "ProxyError: 429 Too Many Requests"


# --- counting ------------------------------------------------------------------

def test_counts_only_bytes_through_a_static_exit():
    detail = {"attempts": [
        {"label": "HD-static1", "ok": False, "bytes": 5, "paid": False, "static": True},
        {"label": "HD-static2", "ok": True, "bytes": 100, "paid": False, "static": True},
        {"label": "HD", "ok": True, "bytes": 1000, "paid": True, "static": False},
        {"label": "HD-direct", "ok": False, "bytes": 7, "paid": False, "static": False},
        # The fallback runs through statics[0] when there is no paid proxy.
        {"label": "fallback", "ok": True, "bytes": 40, "paid": False, "static": True},
    ]}
    assert budget.static_bytes_of(detail) == 145


def test_rows_from_before_the_flag_are_judged_by_label():
    detail = {"attempts": [
        {"label": "HD-static3", "ok": True, "bytes": 10, "paid": False},
        {"label": "fallback-static", "ok": True, "bytes": 3, "paid": False},
        {"label": "HD", "ok": True, "bytes": 99, "paid": False},
        {"label": "cache", "bytes": "junk"},
    ]}
    assert budget.static_bytes_of(detail) == 13
    assert budget.static_bytes_of(None) == 0


def test_levels_go_out_once_each():
    gb = int(1e9)
    assert budget.due_level(700 * gb, [], budget_gb=1000) is None
    assert budget.due_level(850 * gb, [], budget_gb=1000) == "early"
    assert budget.due_level(850 * gb, ["early"], budget_gb=1000) is None
    assert budget.due_level(1000 * gb, ["early"], budget_gb=1000) == "full"
    assert budget.due_level(1500 * gb, [], budget_gb=1000) == "full"
    assert budget.due_level(2000 * gb, ["early", "full"], budget_gb=1000) is None
    assert budget.due_level(10 ** 15, [], budget_gb=0) is None


def test_state_survives_and_reset_starts_a_new_period(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("STATIC_PROXY_PERIOD_START", raising=False)
    first = budget.read_state()
    assert budget.read_state()["start"] == first["start"]      # not slid forward
    budget.mark_alerted("early")
    assert budget.read_state()["alerted"] == ["early"]
    budget.reset(now=first["start"] + 100)
    st = budget.read_state()
    assert st == {"start": first["start"] + 100, "alerted": []}
    assert json.loads((tmp_path / ".static-proxy-period.json").read_text())["start"] == st["start"]


def test_env_seeds_a_host_without_state(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("STATIC_PROXY_PERIOD_START", "2026-11-30T13:00:00Z")
    assert budget.read_state()["start"] == 1796043600.0


def test_check_warns_once_per_level(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1")
    monkeypatch.setattr(budget, "PERIOD_GB", 100.0)
    used = {"b": int(85e9)}

    async def fake_bytes(start):
        return used["b"]
    monkeypatch.setattr(budget, "bytes_this_period", fake_bytes)
    sent = []

    async def fake_send(title, body, **kw):
        sent.append((title, kw.get("urgent")))
    monkeypatch.setattr(alerts, "send_admin_alert", fake_send)

    asyncio.run(budget.check())
    asyncio.run(budget.check())
    assert len(sent) == 1 and sent[0][0].startswith("🟠") and not sent[0][1]
    used["b"] = int(101e9)
    asyncio.run(budget.check())
    asyncio.run(budget.check())
    assert len(sent) == 2 and sent[1][0].startswith("🔴") and sent[1][1] is True


def test_check_is_off_without_a_budget(monkeypatch):
    monkeypatch.setattr(budget, "PERIOD_GB", 0.0)

    async def boom(start):
        raise AssertionError("must not query")
    monkeypatch.setattr(budget, "bytes_this_period", boom)
    asyncio.run(budget.check())


# --- classification --------------------------------------------------------------

def test_a_429_tunnel_is_the_cap_not_a_balance():
    assert alerts._looks_like_static_cap(CAP_JOB_ERROR)
    assert alerts._looks_like_static_cap(CAP_PROBE_ERROR)
    assert not alerts._looks_like_proxy_error(CAP_JOB_ERROR)
    assert alerts._classify_failure(CAP_JOB_ERROR) == "static proxy cap"
    # YouTube's own 429 and a dead or unpaid proxy keep their meaning.
    assert not alerts._looks_like_static_cap("HTTP Error 429: Too Many Requests")
    assert alerts._classify_failure("HTTP Error 429: Too Many Requests") == "youtube download"
    assert alerts._looks_like_proxy_error("Tunnel connection failed: 407 Proxy Authentication Required")


@pytest.fixture()
def sent(monkeypatch, tmp_path):
    out = []

    async def fake_send(title, body, **kw):
        out.append((title, body, kw.get("urgent")))
    monkeypatch.setattr(alerts, "send_admin_alert", fake_send)
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1,http://s2")
    monkeypatch.setenv("PROXY_URL", "http://paid")
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    for d in (alerts._watch_down, alerts._watch_nag, alerts._watch_strikes,
              alerts._watch_paged, alerts._last_alert):
        d.clear()
    alerts._static_capped["since"] = None
    yield out
    alerts._static_capped["since"] = None


def test_job_failing_on_the_cap_says_renew_and_opens_no_paid_incident(sent):
    asyncio.run(alerts.record_job_outcome(False, CAP_JOB_ERROR))
    title, body, urgent = sent[-1]
    assert "fair-usage cap" in title and "renew" in title and urgent
    assert "balance" not in title.lower()
    assert not alerts._watch_down.get(alerts._PAID_TARGET)


def test_probe_seeing_the_cap_pages_at_once_and_recovery_restarts_the_period(sent, tmp_path):
    asyncio.run(alerts._watch_update(alerts._STATIC_TARGET, False, CAP_PROBE_ERROR))
    title, body, urgent = sent[-1]
    assert title.startswith("🔴") and "fair-usage cap" in title and urgent
    assert "Renew" in body
    budget.mark_alerted("full")
    asyncio.run(alerts._watch_update(alerts._STATIC_TARGET, True, ""))
    assert sent[-1][0].startswith("✅") and "period counter restarts" in sent[-1][1]
    assert budget.read_state()["alerted"] == []


def test_a_job_429_the_probe_never_saw_restarts_nothing(sent):
    asyncio.run(alerts.record_job_outcome(False, CAP_JOB_ERROR))
    budget.mark_alerted("full")
    asyncio.run(alerts._watch_update(alerts._STATIC_TARGET, True, ""))
    assert budget.read_state()["alerted"] == ["full"]
    assert alerts._static_capped["since"] is None
