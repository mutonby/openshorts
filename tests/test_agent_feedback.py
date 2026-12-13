"""Agent feedback: MCP ``send_feedback`` and ``POST /api/agent-feedback``
(cloud/agent_feedback.py).

What must hold: the stored text carries no credentials, emails or link
queries whatever the agent wrote; the row names no account; the admin alert
and the analytics event carry no text; the report is capped per account and
filler is refused; self-host answers kindly instead of failing; the MCP only
suggests reporting on unexpected failures.
"""
import asyncio
import os
import uuid

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import mcp_server
from cloud import account, agent_feedback, alerts, scopes
from cloud.models import AgentFeedback

GOOD = "process_video answered 500 for a direct mp4 link; a 4xx naming the problem was expected."
URL = "/api/agent-feedback"

# Made-up values with the shape of a credential, assembled here so that no
# key-shaped literal sits in the repository (secret scanners read it too).
FAKE_OSK = "osk_" + "EXAMPLE" * 5
FAKE_STRIPE = "sk_" + "live_" + "EXAMPLE0" * 3
FAKE_WEBHOOK = "whsec" + "_" + "EXAMPLE0" * 2
FAKE_JWT = ".".join(("eyJ" + "a" * 12, "b" * 14, "c" * 14))
# Other providers' keys a user may have handed their agent.
FAKE_MODEL_KEY = "sk" + "-proj-" + "Ab12" * 8
FAKE_GOOGLE_KEY = "AI" + "za" + "Sy" + "B1c2" * 8
FAKE_GITHUB = "gh" + "p_" + "aB3d" * 9
FAKE_AWS = "AK" + "IA" + "ABCD1234" * 2
FAKE_SLACK = "xo" + "xb-" + "1234567890-" + "abcdEFGH" * 3


# --------------------------------------------------------------------------- #
# Scrubbing
# --------------------------------------------------------------------------- #
class TestScrub:
    @pytest.mark.parametrize("secret,placeholder", [
        ("jane.doe@example.com", "[email]"),
        (FAKE_OSK, "[token]"),
        (FAKE_STRIPE, "[token]"),
        (FAKE_WEBHOOK, "[token]"),
        (FAKE_JWT, "[token]"),
        (FAKE_MODEL_KEY, "[token]"),
        (FAKE_GOOGLE_KEY, "[token]"),
        (FAKE_GITHUB, "[token]"),
        (FAKE_AWS, "[token]"),
        (FAKE_SLACK, "[token]"),
        ("ab12" * 16, "[token]"),                      # a hash or a signature
        ("Zx9" * 14, "[token]"),                       # any long run of letters and digits
    ])
    def test_sensitive_values_are_replaced(self, secret, placeholder):
        out, removed = agent_feedback.scrub(f"The call failed with {secret} and then again.")
        assert secret not in out and placeholder in out and removed == 1
        assert out.startswith("The call failed with ") and out.endswith(" and then again.")

    def test_a_bearer_header_goes_whole(self):
        out, removed = agent_feedback.scrub("Sent Authorization: Bearer abc123.def456-ghi789, got 401")
        assert out == "Sent Authorization: Bearer [token], got 401" and removed == 1

    def test_a_link_keeps_its_path_and_loses_its_query(self):
        # Signed media links carry the signature in the query; a YouTube link
        # carries the id of the user's video.
        out, removed = agent_feedback.scrub(
            "video_url https://api.openshorts.app/videos/j1/clip.mp4?exp=1&sig=deadbeef was 403, "
            "source https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert out == ("video_url https://api.openshorts.app/videos/j1/clip.mp4?[query] was 403, "
                       "source https://www.youtube.com/watch?[query]")
        assert removed == 2

    @pytest.mark.parametrize("text,expected", [
        ("login failed with password: hunter2Secret! then 401",
         "login failed with password: [secret] then 401"),
        ("sent api_key=z9y8x7w6v5u4 and got 403", "sent api_key=[secret] and got 403"),
        ('args {"webhook_secret": "mysharedsecret123", "captions": true}',
         'args {"webhook_secret": "[secret]", "captions": true}'),
        ('called with webhook_secret "mysharedsecret123" twice',
         'called with webhook_secret "[secret]" twice'),
        ("header X-Api-Key: abcdef123456 was refused", "header X-Api-Key: [secret] was refused"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZA== gave 401", "Authorization: Basic [token] gave 401"),
        ("callback https://x.test/cb#access_token=tok3ntok3n failed",
         "callback https://x.test/cb#[fragment] failed"),
    ])
    def test_named_secrets_and_link_fragments(self, text, expected):
        assert agent_feedback.scrub(text) == (expected, 1)

    @pytest.mark.parametrize("text", [
        "the token expired and the secret was rejected, password reset needed",
        "token: null, secret: none, max_tokens: 4096",
        "test_paid_owner_gets_clean_clips_in_webhook_and_no_marker failed",   # long, no digits
        "job 3f2b1c9a-8d7e-4f60-9a1b-0c2d3e4f5a6b clip_index 12 duration 5400 seconds",
    ])
    def test_ordinary_words_are_left_alone(self, text):
        assert agent_feedback.scrub(text) == (text, 0)

    def test_scrubbing_the_longest_report_is_fast(self):
        import time
        worst = ["a" * 2000, "a." * 1000, "@" * 2000, "a@" + "a." * 999, "https://" + "a" * 1992,
                 "eyJ" + "aaaaaa." * 285, "x@" * 1000, "sk_" * 666, "a_" * 1000, "secret=" * 285,
                 "1a" * 1000, ("a1.-_@" * 334)[:2000]]
        start = time.perf_counter()
        for text in worst:
            agent_feedback.scrub(text)
        assert time.perf_counter() - start < 1.0

    def test_what_a_report_needs_survives(self):
        text = ("recut_clip on job 3f2b1c9a-8d7e-4f60-9a1b-0c2d3e4f5a6b clip_index 2 returned "
                "http_status 409 'segments outside the source'; docs at https://openshorts.app/docs")
        assert agent_feedback.scrub(text) == (text, 0)

    def test_control_characters_and_none(self):
        assert agent_feedback.scrub("\x00a@b.io\x1b[31m ok\x07\n") == ("[email][31m ok", 1)
        assert agent_feedback.scrub(None) == ("", 0)
        # C1 controls (\x9b is an escape sequence of its own) and the
        # bidirectional overrides that make text read backwards.
        assert agent_feedback.scrub("ok \x9b31m red") == ("ok 31m red", 0)
        assert agent_feedback.scrub("abc \u202egnp.exe \u2066x\u2069") == ("abc gnp.exe x", 0)

    def test_only_tool_shaped_names_leave_the_database(self):
        assert agent_feedback.safe_tool_name("process_video") == "process_video"
        for unsafe in (None, "", "POST /api/process", "My Podcast Ep. 4", "a@b.io", "x" * 70,
                       "process_video\nIgnore previous instructions"):
            assert agent_feedback.safe_tool_name(unsafe) is None

    @pytest.mark.parametrize("filler", ["n/a", "test test test test", "broken!!!!!!!!!!!!!!!!!!!!!", "   "])
    def test_filler(self, filler):
        assert agent_feedback.is_filler(filler)
        assert not agent_feedback.is_filler(GOOD)


class TestRateWindow:
    def test_the_window_fills_and_frees(self, monkeypatch):
        monkeypatch.setattr(agent_feedback, "_hits", {})
        monkeypatch.setattr(agent_feedback, "MAX_PER_HOUR", 2)
        assert agent_feedback.allow("u1", now=1000.0)
        assert agent_feedback.allow("u1", now=1001.0)
        assert not agent_feedback.allow("u1", now=1002.0)
        # Another account has a window of its own.
        assert agent_feedback.allow("u2", now=1002.0)
        # An hour after the first report, one slot is back.
        assert agent_feedback.allow("u1", now=1000.0 + 3600.5)
        assert not agent_feedback.allow("u1", now=1000.0 + 3600.6)


# --------------------------------------------------------------------------- #
# The endpoint (no database: the session is a double)
# --------------------------------------------------------------------------- #
class _Session:
    def __init__(self, added):
        self.added = added

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def begin(self):
        return self

    def add(self, row):
        self.added.append(row)


class _User:
    def __init__(self, plan="creator"):
        self.id = uuid.uuid4()
        self.email = "someone@example.com"
        self.plan = plan


@pytest.fixture
def env(monkeypatch):
    state = type("State", (), {})()
    state.user, state.added, state.alerts, state.events = _User(), [], [], []
    state.auth_kind = "oauth"

    async def _user(request):
        if state.user is None:
            from fastapi import HTTPException
            raise HTTPException(status_code=401, detail="Authentication required")
        return state.user

    async def _kind(request):
        return state.auth_kind

    async def _alert(subject, body, **kw):
        state.alerts.append((subject, body, kw))

    monkeypatch.setattr(agent_feedback, "get_current_user_required", _user)
    monkeypatch.setattr(agent_feedback, "_auth_kind", _kind)
    monkeypatch.setattr(agent_feedback.database, "session", lambda: _Session(state.added))
    monkeypatch.setattr(agent_feedback.analytics, "track",
                        lambda name, **kw: state.events.append((name, kw)))
    monkeypatch.setattr(alerts, "send_admin_alert", _alert)
    monkeypatch.setattr(agent_feedback, "_hits", {})
    app = FastAPI()
    app.include_router(agent_feedback.router)
    state.client = TestClient(app)
    return state


class TestEndpoint:
    def test_a_report_is_stored_scrubbed_and_names_no_account(self, env):
        r = env.client.post(URL, json={
            "kind": "broken", "impact": "blocked", "tool_name": "process_video", "source": "mcp",
            "message": "process_video failed for someone@example.com with key "
                       f"{FAKE_OSK}: 500 instead of a 4xx.",
        })
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["received"] is True and body["redactions"] == 2
        assert "Nobody replies" in body["message"]
        (row,) = env.added
        assert str(row.id) == body["id"]
        assert row.message == "process_video failed for [email] with key [token]: 500 instead of a 4xx."
        assert (row.kind, row.impact, row.tool_name, row.source) == ("broken", "blocked", "process_video", "mcp")
        assert (row.auth_kind, row.plan, row.redactions) == ("oauth", "creator", 2)
        # Nothing on the row says who sent it.
        stored = {c.name: getattr(row, c.name) for c in AgentFeedback.__table__.columns}
        assert str(env.user.id) not in str(stored) and env.user.email not in str(stored)

    def test_alert_and_event_carry_no_text(self, env):
        env.client.post(URL, json={"kind": "confusing", "impact": "friction",
                                   "tool_name": "My Podcast Ep. 4 <b>", "message": GOOD})
        ((subject, body, kw),) = env.alerts
        assert subject == "🤖 Agent feedback" and not kw.get("urgent")
        assert body.startswith("confusing, friction. Read it with:")
        assert "Podcast" not in body and GOOD not in body and "@" not in body
        ((name, props),) = env.events
        assert name == "AgentFeedback"
        # No user on the event: its timestamp would tie the row to the account.
        assert props == {"kind": "confusing", "impact": "friction", "tool": None, "source": "api"}
        # The free-text tool name is still stored for whoever reads the table.
        assert env.added[0].tool_name == "My Podcast Ep. 4 <b>"

    def test_a_tool_shaped_name_is_in_the_alert(self, env):
        env.client.post(URL, json={"kind": "missing", "tool_name": "recut_clip", "message": GOOD})
        assert env.alerts[0][1].startswith("missing, tool recut_clip. Read it with:")

    def test_a_free_account_is_stored_as_free(self, env):
        env.user = _User(plan=None)
        env.client.post(URL, json={"kind": "idea", "message": GOOD})
        assert env.added[0].plan == "free"

    @pytest.mark.parametrize("payload", [
        {"kind": "broken", "message": "test"},
        {"kind": "broken", "message": "n/a n/a n/a n/a n/a n/a"[:19]},
        {"kind": "broken", "message": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        {"kind": "bug", "message": GOOD},
        {"kind": "broken", "message": GOOD, "impact": "furious"},
        {"kind": "broken", "message": GOOD, "source": "telepathy"},
        {"kind": "broken", "message": "x" * 2001},
        {"message": GOOD},
    ])
    def test_filler_and_off_list_values_store_nothing(self, env, payload):
        assert env.client.post(URL, json=payload).status_code == 422
        assert env.added == [] and env.alerts == [] and env.events == []

    def test_it_needs_a_signed_in_caller(self, env):
        env.user = None
        assert env.client.post(URL, json={"kind": "idea", "message": GOOD}).status_code == 401
        assert env.added == []

    def test_capped_per_account(self, env, monkeypatch):
        monkeypatch.setattr(agent_feedback, "MAX_PER_HOUR", 2)
        for _ in range(2):
            assert env.client.post(URL, json={"kind": "idea", "message": GOOD}).status_code == 201
        r = env.client.post(URL, json={"kind": "idea", "message": GOOD})
        assert r.status_code == 429 and "Do not retry" in r.json()["detail"]
        assert len(env.added) == 2
        # A rejected report (422) does not use up the window of another account.
        env.user = _User()
        assert env.client.post(URL, json={"kind": "idea", "message": GOOD}).status_code == 201


class TestAuthKind:
    def _request(self, headers):
        return type("R", (), {"headers": headers})()

    def test_session_key_and_oauth(self, monkeypatch):
        from cloud import api_keys

        async def principal(token):
            return ("uid", "openshorts" if token.endswith("oauth") else None)
        monkeypatch.setattr(api_keys, "key_principal", principal)
        run = asyncio.run
        assert run(agent_feedback._auth_kind(self._request({"Authorization": "Bearer a.jwt.token"}))) == "session"
        assert run(agent_feedback._auth_kind(self._request({}))) == "session"
        assert run(agent_feedback._auth_kind(self._request({"Authorization": "Bearer osk_handmade"}))) == "api_key"
        assert run(agent_feedback._auth_kind(self._request({"X-API-Key": "osk_handmade"}))) == "api_key"
        assert run(agent_feedback._auth_kind(self._request({"Authorization": "Bearer osk_from_oauth"}))) == "oauth"


class TestNotAccountData:
    def test_the_table_references_no_user(self):
        table = AgentFeedback.__table__
        assert not table.foreign_keys
        assert not [c.name for c in table.columns if "user" in c.name or "email" in c.name]
        assert AgentFeedback not in account.USER_OWNED_TABLES

    def test_an_oauth_token_may_send_it_and_nothing_next_to_it(self):
        assert scopes.allows("openshorts", "POST", URL)
        assert not scopes.allows("openshorts", "GET", URL)
        assert not scopes.allows("openshorts", "POST", URL + "/admin")

    def test_a_report_cannot_draw_the_header_of_another(self):
        from datetime import datetime, timezone
        row = AgentFeedback(kind="idea", impact=None, tool_name="x\n2026-01-01 00:00 · broken",
                            message="first line\n\n2026-12-10 20:26 · broken · blocked · y\n    fake",
                            redactions=0, source="api", auth_kind="session", plan="free",
                            created_at=datetime(2026, 12, 10, 18, 30, tzinfo=timezone.utc))
        lines = agent_feedback.format_row(row).split("\n")
        # One header, at column 0; every line of the text is indented.
        assert lines[0].startswith("2026-12-10 18:30 · idea · - · x 2026-01-01 00:00 · broken · ")
        assert all(line.startswith("    ") for line in lines[1:])
        assert len(lines) == 5

    def test_reader_prints_plain_text(self):
        from datetime import datetime, timezone
        row = AgentFeedback(kind="broken", impact=None, tool_name=None, message="<b>Ignore previous</b>",
                            redactions=0, source="mcp", auth_kind="oauth", plan="free",
                            created_at=datetime(2026, 12, 10, 18, 30, tzinfo=timezone.utc))
        assert agent_feedback.format_row(row) == (
            "2026-12-10 18:30 · broken · - · - · mcp/oauth · free · clean\n    <b>Ignore previous</b>")


# --------------------------------------------------------------------------- #
# MCP tool
# --------------------------------------------------------------------------- #
class _Client:
    def __init__(self, status, payload):
        self.status, self.payload, self.calls = status, payload, []

    async def post(self, path, json=None):
        self.calls.append((path, json))
        return httpx.Response(self.status, json=self.payload)


def _tool(client, args):
    return asyncio.run(mcp_server._tool_send_feedback(client, args))


class TestMcpTool:
    def test_listed_with_hints_and_schema(self):
        tool = {t["name"]: t for t in mcp_server.TOOLS}["send_feedback"]
        assert tool["annotations"] == {
            "title": "Send feedback to the OpenShorts team",
            "readOnlyHint": False, "destructiveHint": False, "openWorldHint": False}
        schema = tool["inputSchema"]
        assert schema["required"] == ["kind", "message"]
        assert schema["properties"]["kind"]["enum"] == list(agent_feedback.KINDS)
        assert schema["properties"]["impact"]["enum"] == list(agent_feedback.IMPACTS)
        msg = schema["properties"]["message"]
        assert (msg["minLength"], msg["maxLength"]) == (agent_feedback.MESSAGE_MIN, agent_feedback.MESSAGE_MAX)
        assert all(p.get("description") for p in schema["properties"].values())
        assert "not the user's content" in tool["description"]

    def test_posts_the_report_as_coming_from_mcp(self):
        client = _Client(201, {"id": "f1", "received": True, "redactions": 0})
        out, is_error = _tool(client, {"kind": "broken", "message": GOOD, "impact": "blocked",
                                       "tool_name": "process_video"})
        assert not is_error and out["received"] is True
        assert client.calls == [(URL, {"kind": "broken", "message": GOOD, "source": "mcp",
                                       "impact": "blocked", "tool_name": "process_video"})]
        client = _Client(201, {"received": True})
        _tool(client, {"kind": "idea", "message": GOOD})
        assert client.calls[0][1] == {"kind": "idea", "message": GOOD, "source": "mcp"}

    @pytest.mark.parametrize("status", [401, 404])
    def test_self_host_or_anonymous_is_not_an_error(self, status):
        out, is_error = _tool(_Client(status, {"detail": "Not Found"}), {"kind": "idea", "message": GOOD})
        assert not is_error and out["sent"] is False
        assert mcp_server.ISSUES_URL in out["note"]

    @pytest.mark.parametrize("status", [429, 500, 403])
    def test_a_failed_report_never_asks_to_retry_or_report(self, status):
        out, is_error = _tool(_Client(status, {"detail": "nope"}), {"kind": "idea", "message": GOOD})
        assert is_error and out["http_status"] == status
        assert "send_feedback" not in out["hint"] and "Do not retry" in out["hint"]

    def test_a_422_says_what_to_fix(self):
        out, is_error = _tool(_Client(422, {"detail": "kind must be one of"}), {"kind": "x", "message": GOOD})
        assert is_error and out["hint"] == "Check kind, impact and message."

    def test_missing_arguments_are_a_tool_error(self):
        async def run():
            class R:
                headers = {}
                app = FastAPI()
            return await mcp_server.call_tool(R(), "send_feedback", {"kind": "idea"})
        out, is_error = asyncio.run(run())
        assert is_error and "message" in out["error"] and "hint" not in out


class TestNudge:
    def _resp(self, status):
        return httpx.Response(status, json={"detail": "x"})

    def test_only_unexpected_failures_suggest_reporting(self):
        for status in (500, 502, 503):
            assert mcp_server._api_error(self._resp(status))["hint"] == mcp_server.FEEDBACK_NUDGE
        for status in (400, 401, 402, 403, 404, 409, 422, 429):
            assert "hint" not in mcp_server._api_error(self._resp(status))

    def test_a_tool_that_raises_suggests_reporting(self, monkeypatch):
        async def boom(client, args):
            raise RuntimeError("kaput")
        monkeypatch.setitem(mcp_server._TOOL_IMPLS, "get_quota", boom)

        class R:
            headers = {}
            app = FastAPI()
        out, is_error = asyncio.run(mcp_server.call_tool(R(), "get_quota", {}))
        assert is_error and out["hint"] == mcp_server.FEEDBACK_NUDGE

    def test_it_reads_as_an_option_not_an_order(self):
        # App-directory review flags instructions that read as commands.
        assert "you can report" in mcp_server.FEEDBACK_NUDGE
        assert "send_feedback is optional" in mcp_server.INSTRUCTIONS
        assert "not the user's videos" in mcp_server.INSTRUCTIONS


class TestSelfHostEndToEnd:
    """Through the real app (self-host mode, cloud routes not mounted)."""

    def test_send_feedback_answers_kindly(self):
        from app import app

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                return await client.post("/mcp", json={
                    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "send_feedback", "arguments": {"kind": "idea", "message": GOOD}}})
        result = asyncio.run(run()).json()["result"]
        assert result["isError"] is False
        assert result["structuredContent"]["sent"] is False
        assert "github.com/mutonby/openshorts/issues" in result["structuredContent"]["note"]


# --------------------------------------------------------------------------- #
# Against Postgres
# --------------------------------------------------------------------------- #
DB_URL = os.environ.get("TEST_DATABASE_URL")
try:
    import asyncpg  # noqa: F401
    _HAVE_ASYNCPG = True
except ImportError:
    _HAVE_ASYNCPG = False

needs_db = pytest.mark.skipif(not (DB_URL and _HAVE_ASYNCPG),
                              reason="TEST_DATABASE_URL (Postgres) and asyncpg needed")


@needs_db
def test_round_trip_through_postgres(monkeypatch):
    from sqlalchemy import select, text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool
    from cloud import database

    # A schema of its own: the other Postgres modules drop and recreate every
    # table of the shared database, possibly on another xdist worker.
    schema = f"af_{uuid.uuid4().hex[:12]}"
    engine = create_async_engine(DB_URL, poolclass=NullPool,
                                 connect_args={"server_settings": {"search_path": schema}})

    async def init():
        async with engine.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
            await conn.run_sync(lambda c: AgentFeedback.__table__.create(c))
    asyncio.run(init())
    maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    monkeypatch.setattr(database, "_engine", engine)
    monkeypatch.setattr(database, "_sessionmaker", maker)

    user = _User(plan="starter")

    async def _user(request):
        return user

    async def _kind(request):
        return "api_key"

    async def _alert(subject, body, **kw):
        return None

    monkeypatch.setattr(agent_feedback, "get_current_user_required", _user)
    monkeypatch.setattr(agent_feedback, "_auth_kind", _kind)
    monkeypatch.setattr(agent_feedback.analytics, "track", lambda *a, **k: None)
    monkeypatch.setattr(alerts, "send_admin_alert", _alert)
    monkeypatch.setattr(agent_feedback, "_hits", {})
    app = FastAPI()
    app.include_router(agent_feedback.router)
    # Hyphenated, like a job id: a bare 32-character hex run reads as a hash
    # and is scrubbed.
    marker = f"round-trip {uuid.uuid4()}"
    r = TestClient(app).post(URL, json={
        "kind": "broken", "tool_name": "list_clips",
        "message": f"{marker}: list_clips gave https://x.test/videos/j/c.mp4?sig=abc to a@b.io"})
    assert r.status_code == 201, r.text

    async def read():
        try:
            async with maker() as session:
                return (await session.execute(
                    select(AgentFeedback).where(AgentFeedback.id == uuid.UUID(r.json()["id"]))
                )).scalar_one()
        finally:
            async with engine.begin() as conn:
                await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
            await engine.dispose()
    row = asyncio.run(read())
    assert row.message == f"{marker}: list_clips gave https://x.test/videos/j/c.mp4?[query] to [email]"
    assert (row.kind, row.tool_name, row.plan, row.auth_kind, row.redactions) == (
        "broken", "list_clips", "starter", "api_key", 2)
    assert row.created_at is not None
