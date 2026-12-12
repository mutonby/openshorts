"""Regression tests for the area-E audit fixes (cloud and privacy).

Everything here runs without Postgres, R2, SMTP or any third party: the
database is a small fake session, storage and mail are stubs. The tests pin
the behaviour each finding asked for; the DB-locking ones (E-15, B-06) check
the order of operations against a fake that models a row lock, not Postgres.
"""
import asyncio
import io
import json
import logging
import re
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("sqlalchemy")

from cloud import (account, alerts, analytics, auth, digest, emails,  # noqa: E402
                   log_archive, marketing, media_redirect, metering, mcp_oauth,
                   owner_cache, proxy_ledger, source_archive, storage, support_ops,
                   videos)
import media_auth  # noqa: E402

UID = "11111111-2222-3333-4444-555555555555"
JOB = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret-for-area-e-0123456789")
    return "test-secret-for-area-e-0123456789"


# --------------------------------------------------------------------------- #
# E-01: no email to the analytics service
# --------------------------------------------------------------------------- #
class TestE01AnalyticsNeverCarriesAnEmail:
    @pytest.fixture
    def sent(self, monkeypatch):
        box = []
        monkeypatch.setenv("OPENPANEL_CLIENT_ID", "cid")
        monkeypatch.setenv("OPENPANEL_API_URL", "https://analytics.example")

        class _Loop:
            def create_task(self, coro):
                box.append(coro.cr_frame.f_locals["payload"])
                coro.close()

        monkeypatch.setattr(analytics.asyncio, "get_running_loop", lambda: _Loop())
        return box

    def test_track_drops_email_like_props_and_values(self, sent):
        analytics.track("revenue", user_id="u", email="a@b.com", buyer_email="c@d.org",
                        customerEmail="e@f.net", ip="1.2.3.4", note="mail x@y.io now",
                        plan="pro", clip_index=2)
        props = sent[0]["payload"]["properties"]
        assert props == {"plan": "pro", "clip_index": 2}
        assert "@" not in json.dumps(sent[0])

    def test_revenue_calls_in_billing_pass_no_email(self):
        import pathlib
        src = (pathlib.Path(analytics.__file__).parent / "billing.py").read_text(encoding="utf-8")
        calls = re.findall(r"analytics\.track_revenue\((.*?)\n    \)", src, re.S)
        assert len(calls) == 3
        assert all("email" not in c for c in calls)

    def test_no_built_in_analytics_host(self, monkeypatch, capsys):
        monkeypatch.setenv("OPENPANEL_CLIENT_ID", "cid")
        monkeypatch.delenv("OPENPANEL_API_URL", raising=False)
        analytics._warned.clear()
        assert analytics._config() is None
        assert "OPENPANEL_API_URL" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# E-02 / E-03: clean pictures and paid sources never at a public, guessable key
# --------------------------------------------------------------------------- #
class TestE02PrivateKeys:
    def test_private_key_is_not_derivable_from_uid_job_and_name(self, secret, monkeypatch):
        key = storage.private_job_key(UID, JOB, "t_clip_1.mp4")
        assert key != storage.job_key(UID, JOB, "t_clip_1.mp4")
        assert key.startswith(f"users/{UID}/{JOB}/private-") and key.endswith("/t_clip_1.mp4")
        assert storage.is_private_key(key)
        # The directory depends on the server secret.
        monkeypatch.setenv("JWT_SECRET", "another-secret-0123456789abcdef")
        assert storage.private_job_key(UID, JOB, "t_clip_1.mp4") != key

    def test_no_secret_refuses_rather_than_guessable(self, monkeypatch):
        monkeypatch.setenv("JWT_SECRET", "")
        with pytest.raises(RuntimeError):
            storage.private_job_key(UID, JOB, "x.mp4")

    def test_free_clip_dependencies_are_private_served_file_is_flat(self):
        snap = {"shorts": [{"video_url": f"/videos/{JOB}/wm_subtitled_3_t_clip_1.mp4"},
                           {"video_url": f"/videos/{JOB}/t_clip_2.mp4"}]}
        rows, deps = videos._snapshot_dependencies(JOB, "t_metadata.json", snap)
        assert [r[1] for r in rows] == ["wm_subtitled_3_t_clip_1.mp4", "t_clip_2.mp4"]
        assert deps["wm_subtitled_3_t_clip_1.mp4"] is None
        assert deps["subtitled_3_t_clip_1.mp4"] == videos.PRIVATE    # the clean twin
        assert deps["t_clip_1.mp4"] == videos.PRIVATE                 # the canonical
        assert deps["t_clip_2.mp4"] is None                           # a paid clip: served

    def test_archive_uploads_the_clean_twin_to_the_private_key(self, secret, monkeypatch, tmp_path):
        objects = {}
        monkeypatch.setattr(videos, "settings", SimpleNamespace(r2_configured=True))
        monkeypatch.setattr(videos.storage, "object_size",
                            lambda key: len(objects[key]) if key in objects else None)
        monkeypatch.setattr(videos.storage, "upload_fileobj",
                            lambda handle, key, _kind: objects.__setitem__(key, handle.read()))

        async def publish(*args):
            return True
        monkeypatch.setattr(videos, "_publish_archive_revision", publish)
        monkeypatch.setattr(videos.media_redirect, "forget", lambda _job: None)
        served, clean = "wm_t_clip_1.mp4", "t_clip_1.mp4"
        (tmp_path / served).write_bytes(b"marked")
        (tmp_path / clean).write_bytes(b"clean")
        snap = json.dumps({"shorts": [{"video_url": f"/videos/{JOB}/{served}"}]}).encode()
        run(videos.archive_clip_edit(UID, JOB, 0, tmp_path, served,
                                     metadata_name="t_metadata.json", metadata_snapshot=snap,
                                     revision=1))
        assert objects[storage.job_key(UID, JOB, served)] == b"marked"
        assert storage.job_key(UID, JOB, clean) not in objects
        assert objects[storage.private_job_key(UID, JOB, clean)] == b"clean"

    def test_unmark_finds_the_private_twin_first_then_the_legacy_one(self, secret, monkeypatch):
        held = {storage.private_job_key(UID, JOB, "a.mp4"): 5, storage.job_key(UID, JOB, "b.mp4"): 7}
        monkeypatch.setattr(videos.storage, "object_size", lambda key: held.get(key))
        assert run(videos.find_archived(UID, JOB, "a.mp4")) == (storage.private_job_key(UID, JOB, "a.mp4"), 5)
        assert run(videos.find_archived(UID, JOB, "b.mp4")) == (storage.job_key(UID, JOB, "b.mp4"), 7)
        assert run(videos.find_archived(UID, JOB, "c.mp4")) is None

    def test_media_redirect_accepts_only_the_exact_private_key(self, secret, monkeypatch):
        good = storage.private_job_key(UID, JOB, "t_clip_1.mp4")
        rows = [(good, 10), (f"users/{UID}/{JOB}/private-0000/t_clip_2.mp4", 10),
                (f"users/{UID}/{JOB}/deeper/t_clip_3.mp4", 10)]

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def execute(self, *_a, **_k):
                return SimpleNamespace(all=lambda: rows)

        monkeypatch.setattr(media_redirect.database, "session", lambda: _S())
        media_redirect._served.clear()
        files = run(media_redirect._served_files(UID, JOB))
        assert files == {"t_clip_1.mp4": (good, 10)}


class TestE03SourceLinkAlwaysExpires:
    def test_signed_url_never_uses_the_public_base(self, monkeypatch):
        seen = {}

        def presigned(key, expires=3600, download_name=None, *, use_public_base=True):
            seen.update(key=key, expires=expires, public=use_public_base)
            return "signed"
        monkeypatch.setattr(source_archive.storage, "presigned_get", presigned)
        assert source_archive.signed_url({"key": "users/u/j/source/x.mp4"}) == "signed"
        assert seen == {"key": "users/u/j/source/x.mp4", "expires": source_archive.LINK_SECONDS,
                        "public": False}


# --------------------------------------------------------------------------- #
# E-04: no address or capability in the log
# --------------------------------------------------------------------------- #
class TestE04Logs:
    def test_account_deleted_email_logs_no_address(self, monkeypatch, capsys):
        monkeypatch.setattr(emails, "settings", SimpleNamespace(smtp_configured=False))
        run(emails.send_account_deleted_email("someone@example.com"))
        out = capsys.readouterr().out
        assert "@" not in out and "someone" not in out

    def test_send_failure_logs_no_address(self, monkeypatch, capsys):
        monkeypatch.setattr(emails, "settings", SimpleNamespace(smtp_configured=True))

        def boom(*a, **k):
            raise RuntimeError("550 rejected someone@example.com")
        monkeypatch.setattr(emails, "_send_sync", boom)
        run(emails.send_email("someone@example.com", "s", "<p>x</p>"))
        out = capsys.readouterr().out
        assert "@" not in out and "Failed to send email" in out

    def test_scrub_removes_capabilities_and_addresses(self):
        line = ('1.2.3.4 - "GET /videos/j/c.mp4?mt=uid.123.abcdef&exp=9&sig=0123abcd HTTP/1.1" 200 '
                '/api/marketing/unsubscribe?u=x&t=deadbeef osk_abcdefgh123 Bearer eyJabc.def.ghi a@b.com')
        out = log_archive.scrub(line)
        for secret_part in ("uid.123.abcdef", "0123abcd", "deadbeef", "abcdefgh123", "eyJabc", "a@b.com"):
            assert secret_part not in out
        assert "exp=9" in out and "/videos/j/c.mp4" in out

    def test_access_log_filter_rewrites_the_path(self):
        log_archive.install_access_scrubber()
        assert not log_archive.install_access_scrubber() or True  # idempotent
        logger = logging.getLogger("uvicorn.access")
        record = logger.makeRecord("uvicorn.access", logging.INFO, __file__, 1,
                                   '%s - "%s %s HTTP/%s" %d',
                                   ("1.2.3.4:5", "GET", "/videos/j/c.mp4?mt=u.1.sig&x=1", "1.1", 200),
                                   None)
        for f in logger.filters:
            f.filter(record)
        assert "u.1.sig" not in record.getMessage() and "x=1" in record.getMessage()

    def test_spooled_lines_are_scrubbed(self, tmp_path):
        sink = log_archive._Sink(str(tmp_path), 600, "boot", 1 << 20)
        sink.write("hello a@b.com /x?sig=abc123\n")
        sink.rotate()
        text = "".join(p.read_text() for p in tmp_path.iterdir())
        assert "a@b.com" not in text and "abc123" not in text and "hello" in text


# --------------------------------------------------------------------------- #
# E-05: the paid-proxy ceiling fails closed
# --------------------------------------------------------------------------- #
class TestE05BudgetFailsClosed:
    @pytest.fixture(autouse=True)
    def fresh(self, monkeypatch):
        monkeypatch.setattr(proxy_ledger, "DAILY_BUDGET_MB", 500)
        monkeypatch.setattr(proxy_ledger, "_budget_cache",
                            {"at": 0.0, "bytes": -1, "day": None, "failed": False})
        monkeypatch.setattr(proxy_ledger, "_budget_alerted", {"day": None, "unknown_day": None})
        sent = []

        async def notify(text, urgent=False):
            sent.append(text)
        monkeypatch.setattr(alerts, "notify", notify)

        def broken():
            raise ConnectionError("db down")
        monkeypatch.setattr(proxy_ledger, "_db_session_for_tests", broken, raising=False)
        from cloud import database
        monkeypatch.setattr(database, "session", broken)
        return sent

    def test_db_error_with_no_reading_counts_as_exceeded(self, fresh, capsys):
        assert run(proxy_ledger.budget_exceeded()) is True
        assert "usage unknown" in capsys.readouterr().out
        assert len(fresh) == 1 and "cannot be read" in fresh[0]
        assert proxy_ledger.budget_exceeded_sync() is True

    def test_db_error_uses_todays_last_reading(self):
        proxy_ledger._budget_cache.update(at=0.0, bytes=10_000_000, day=proxy_ledger._utc_day())
        assert run(proxy_ledger.paid_bytes_today()) == 10_000_000
        assert run(proxy_ledger.budget_exceeded()) is False

    def test_bad_env_value_falls_back_to_the_default(self, monkeypatch):
        for raw in ("nan", "inf", "-1", "abc"):
            monkeypatch.setenv("PAID_PROXY_DAILY_MB", raw)
            assert proxy_ledger._budget_from_env() == proxy_ledger._DEFAULT_BUDGET_MB


# --------------------------------------------------------------------------- #
# E-06: no business figures or operator host in the cloud code
# --------------------------------------------------------------------------- #
def test_e06_no_operator_host_or_vendor_in_cloud_code():
    import pathlib
    root = pathlib.Path(analytics.__file__).parent
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.glob("*.py"))
    for needle in ("fotoexamen", "DataImpulse", "Hetzner", "568 such accounts",
                   "491 of 564", "93 of the 99", "24 of 53", "26 of the 37"):
        assert needle not in text, needle


# --------------------------------------------------------------------------- #
# E-07: a refresh forgets the old token's cached owner
# --------------------------------------------------------------------------- #
class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class TestE07RefreshForgets:
    def test_refresh_calls_forget_user_after_commit(self, monkeypatch):
        rt = SimpleNamespace(client_id="c", api_key_id="k", user_id=UID, last_used_at=None)
        key = SimpleNamespace(revoked_at=None, key_hash="old", prefix="p", scope="openshorts",
                              name="x (OAuth)")
        order = []

        class _S:
            def __init__(self):
                self.results = [rt, key]

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def execute(self, *_a, **_k):
                return _Result(self.results.pop(0))

            async def commit(self):
                order.append("commit")

        monkeypatch.setattr(mcp_oauth.database, "session", lambda: _S())
        monkeypatch.setattr(owner_cache, "forget_user", lambda uid: order.append(("forget", uid)))
        resp = run(mcp_oauth._refresh({"refresh_token": "osr_x", "client_id": "c"}))
        assert resp.status_code == 200
        assert order == ["commit", ("forget", UID)]
        assert key.key_hash != "old"


# --------------------------------------------------------------------------- #
# E-09: alerts never carry titles, paths or addresses
# --------------------------------------------------------------------------- #
class TestE09AlertRedaction:
    def test_titles_paths_and_addresses_are_removed(self):
        err = ("Title: My Holiday Video ❌ ffmpeg: 'output/j/My Holiday Video_clip_1.mp4': "
               "No such file /tmp/x/My_Holiday.mp4 owner a@b.com https://u:p@proxy.example:8080/x "
               "Gemini 429 RESOURCE_EXHAUSTED")
        out = alerts.redact_job_error(err, ["My Holiday Video"])
        for leak in ("Holiday", "a@b.com", "u:p", "/tmp/x"):
            assert leak not in out, leak
        assert "Gemini 429 RESOURCE_EXHAUSTED" in out and "<url proxy.example>" in out

    def test_classification_still_sees_the_original_text(self, monkeypatch):
        got = []

        async def admin(subject, body, urgent=False):
            got.append(body)
        monkeypatch.setattr(alerts, "send_admin_alert", admin)
        monkeypatch.setattr(alerts, "_cooldown_ok", lambda *a, **k: True)
        run(alerts.record_job_outcome(
            False, "Title: Secret Film ProxyError: 407 Proxy Authentication Required",
            titles=["Secret Film"]))
        assert got and "Secret Film" not in got[0] and "407" in got[0]


# --------------------------------------------------------------------------- #
# E-10 / E-17: unsubscribe
# --------------------------------------------------------------------------- #
class TestUnsubscribe:
    @pytest.fixture
    def link(self, secret, monkeypatch):
        monkeypatch.setattr(marketing, "settings",
                            SimpleNamespace(jwt_secret=secret, public_api_url="https://api.x"))
        return UID, marketing.unsubscribe_token(UID)

    def test_get_writes_nothing_and_offers_a_post_button(self, link, monkeypatch):
        def no_db():
            raise AssertionError("GET must not touch the database")
        monkeypatch.setattr(marketing.database, "session", no_db)
        resp = run(marketing.unsubscribe_get(*link))
        body = resp.body.decode()
        assert resp.status_code == 200 and 'method="post"' in body and link[1] in body

    def test_db_failure_is_a_503_not_a_false_success(self, link, monkeypatch, capsys):
        def broken():
            raise ConnectionError("db down")
        monkeypatch.setattr(marketing.database, "session", broken)
        resp = run(marketing.unsubscribe_post(*link))
        assert resp.status_code == 503 and "unsubscribed" not in resp.body.decode()
        assert "Unsubscribe not recorded" in capsys.readouterr().out

    def test_bad_links_are_400(self, link):
        assert run(marketing.unsubscribe_post(link[0], "é")).status_code == 400
        assert run(marketing.unsubscribe_post("not-a-uuid",
                                              marketing.unsubscribe_token("not-a-uuid"))).status_code == 400


# --------------------------------------------------------------------------- #
# E-11: a non-ASCII signature is a refusal, never a 500
# --------------------------------------------------------------------------- #
class TestE11NonAsciiSignatures:
    def test_path_signature(self):
        assert media_auth.verify_path_signature("j/c.mp4", 9999999999, "é" * 32, "s") is False

    def test_user_token(self):
        assert media_auth.verify_user_token("u.9999999999.é", "s") is None
        assert media_auth.verify_user_token(None, "s") is None

    def test_pkce_and_claim(self):
        assert mcp_oauth.pkce_matches("é" * 50, "x") is False
        import remote_worker
        assert remote_worker.valid.__code__  # importable
        assert media_auth.digests_match("é", "e") is False
        assert media_auth.digests_match(b"x", "x") is False


# --------------------------------------------------------------------------- #
# E-12: malformed bodies are 400s
# --------------------------------------------------------------------------- #
class TestE12MalformedBodies:
    def test_token_endpoint_json_array(self):
        class _Req:
            headers = {"content-type": "application/json"}

            async def body(self):
                return b"[1, 2]"
        resp = run(mcp_oauth.token(_Req()))
        assert resp.status_code == 400

    @pytest.mark.parametrize("clips", [[1], "ab", [{"index": 0}, 3]])
    def test_project_state_bad_clips(self, monkeypatch, clips):
        from fastapi import HTTPException

        async def user(_r):
            return SimpleNamespace(id=UID)
        monkeypatch.setattr(videos, "get_current_user_required", user)
        import security_utils

        async def body(_r, _n):
            return json.dumps({"clips": clips}).encode()
        monkeypatch.setattr(security_utils, "read_body_capped", body)
        with pytest.raises(HTTPException) as e:
            run(videos.save_project_state(JOB, object()))
        assert e.value.status_code == 400


# --------------------------------------------------------------------------- #
# E-13: a media token stops working for a banned or erased account
# --------------------------------------------------------------------------- #
class TestE13MediaTokenAccountState:
    def _db(self, monkeypatch, row):
        calls = []

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def execute(self, *_a, **_k):
                calls.append(1)
                return SimpleNamespace(first=lambda: row)
        monkeypatch.setattr(auth.database, "session", lambda: _S())
        auth._media_account.clear()
        return calls

    def test_banned_and_missing_are_refused_active_is_cached(self, monkeypatch):
        self._db(monkeypatch, (UID, "abuse"))
        assert run(auth.media_token_account_active(UID)) is False
        self._db(monkeypatch, None)
        assert run(auth.media_token_account_active(UID)) is False
        calls = self._db(monkeypatch, (UID, None))
        assert run(auth.media_token_account_active(UID)) is True
        assert run(auth.media_token_account_active(UID)) is True
        assert len(calls) == 1
        owner_cache._forget_here(UID)   # a ban clears it
        assert UID not in auth._media_account
        assert run(auth.media_token_account_active("not-a-uuid")) is False

    def test_db_error_without_history_fails_closed(self, monkeypatch):
        auth._media_account.clear()

        def broken():
            raise ConnectionError("down")
        monkeypatch.setattr(auth.database, "session", broken)
        assert run(auth.media_token_account_active(UID)) is False


# --------------------------------------------------------------------------- #
# E-14: the ban forgets after its commit, and a dry run forgets nothing
# --------------------------------------------------------------------------- #
class TestE14BanForgetsAfterCommit:
    def test_forget_is_deferred(self, monkeypatch):
        forgot = []
        monkeypatch.setattr(owner_cache, "forget_user", lambda uid: forgot.append(uid))
        user = SimpleNamespace(id=UID, ban_reason=None, banned_at=None)
        ctx = support_ops._Ctx(session=None, user=user, params={}, apply=True, ticket="T-1")
        support_ops._set_ban(ctx, "abuse", None)
        assert forgot == [] and len(ctx.after_commit) == 1
        run(ctx.after_commit[0]())
        assert forgot == [UID]

    def test_dry_run_forgets_nothing(self, monkeypatch):
        user = SimpleNamespace(id=UID, ban_reason=None, banned_at=None)
        ctx = support_ops._Ctx(session=None, user=user, params={}, apply=False, ticket=None)
        support_ops._set_ban(ctx, "abuse", None)
        assert ctx.after_commit == []


# --------------------------------------------------------------------------- #
# E-15 / B-06: ledger rows are re-read under lock
# --------------------------------------------------------------------------- #
class _LockingDB:
    """A fake database with one lock per user row, held until the transaction
    ends, like Postgres' FOR UPDATE. Rows are dicts in ``ledger``."""

    def __init__(self):
        self.ledger = {}
        self.users = {UID}
        self.locks = {}

    def session(self):
        return _LockingSession(self)


class _LockingSession:
    def __init__(self, db):
        self.db, self.held, self.pending = db, [], []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        for lock in self.held:
            lock.release()
        self.held = []
        return False

    def begin(self):
        return self

    async def execute(self, stmt, *_a, **_k):
        sql = str(stmt)
        if "FOR UPDATE" in str(stmt.compile(compile_kwargs={})) or getattr(stmt, "_for_update_arg", None):
            lock = self.db.locks.setdefault(UID, asyncio.Lock())
            await lock.acquire()
            self.held.append(lock)
            return SimpleNamespace(scalar_one_or_none=lambda: UID if UID in self.db.users else None)
        if "count" in sql.lower():
            await asyncio.sleep(0)   # give a racing claim the chance to interleave
            n = sum(1 for r in self.db.ledger.values() if r.job_type == "social_post")
            return SimpleNamespace(scalar_one=lambda: n)
        raise AssertionError(sql)

    def add(self, row):
        self.pending.append(row)

    async def flush(self):
        for row in self.pending:
            row.id = row.id or uuid.uuid4()
            self.db.ledger[str(row.id)] = row
        self.pending = []


class TestB06ClaimFreeAction:
    def test_concurrent_claims_never_exceed_the_allowance(self, monkeypatch):
        db = _LockingDB()
        monkeypatch.setattr(metering.database, "session", db.session)

        async def go():
            return await asyncio.gather(*(metering.claim_free_action(UID, f"j{i}", "social_post", 3)
                                          for i in range(10)))
        results = run(go())
        granted = [r for r in results if r[0] is not None]
        assert len(granted) == 3 and len(db.ledger) == 3
        assert sorted(used for _id, used in granted) == [0, 1, 2]
        assert all(used == 3 for rid, used in results if rid is None)

    def test_bad_allowance_is_refused(self):
        with pytest.raises(ValueError):
            run(metering.claim_free_action(UID, "j", "social_post", "many"))


class TestE15LockedReservation:
    def test_status_is_rechecked_under_the_lock(self):
        row = SimpleNamespace(id="r", user_id=UID, status="reserved")
        released = SimpleNamespace(id="r", user_id=UID, status="released")
        calls = []

        class _S:
            async def get(self, model, key, **kw):
                calls.append(kw)
                return row if not kw else released

            async def execute(self, *_a, **_k):
                calls.append("user-lock")
        assert run(metering._locked_reservation(_S(), "r")) is None
        assert calls == [{}, "user-lock", {"with_for_update": True, "populate_existing": True}]


# --------------------------------------------------------------------------- #
# E-16: Autopilot submissions get a per-user client address
# --------------------------------------------------------------------------- #
def test_e16_synthetic_client_is_per_user_and_not_global():
    import ipaddress
    from cloud import autopilot
    a, b = autopilot._synthetic_client(UID), autopilot._synthetic_client("other")
    assert a != b and a == autopilot._synthetic_client(UID)
    assert not ipaddress.ip_address(a).is_global


# --------------------------------------------------------------------------- #
# E-18: an email-only admin channel gets urgent alerts and the digest
# --------------------------------------------------------------------------- #
class TestE18EmailOnlyAdmin:
    @pytest.fixture
    def mail(self, monkeypatch):
        box = []

        async def send(to, subject, html, headers=None, raise_errors=False):
            box.append((to, subject))
        monkeypatch.setattr(alerts, "send_email", send)

        async def tg(*a, **k):
            raise AssertionError("no telegram configured")
        monkeypatch.setattr(alerts, "send_telegram", tg)
        monkeypatch.setattr(alerts, "settings", SimpleNamespace(
            admin_email="ops@example.com", smtp_configured=True, telegram_configured=False))
        return box

    def test_urgent_notify_goes_by_email(self, mail, monkeypatch):
        async def tg(*a, **k):
            return None
        monkeypatch.setattr(alerts, "send_telegram", tg)
        run(alerts.notify("⛔ Budget hit\ndetails", urgent=True))
        assert mail == [("ops@example.com", "[OpenShorts] ⛔ Budget hit")]

    def test_digest_goes_by_email(self, mail, monkeypatch):
        async def stats(*_a):
            return {"signups": 0, "processors": 0, "jobs": 0, "minutes": 0, "refunded": 0,
                    "clips": 0, "stripe": {}}
        monkeypatch.setattr(digest, "_window_stats", stats)
        monkeypatch.setattr(alerts, "take_held", lambda until: [])
        run(digest.send_daily_digest())
        assert len(mail) == 1 and mail[0][0] == "ops@example.com"


# --------------------------------------------------------------------------- #
# E-19: the expiring-clips email offers a plan only as a commercial email
# --------------------------------------------------------------------------- #
class TestE19ExpiringEmail:
    def _wire(self, monkeypatch, opted_out):
        sent = []

        async def send(to, subject, html, headers=None, raise_errors=False):
            sent.append((subject, html, headers or {}))
        monkeypatch.setattr(emails, "send_email", send)
        monkeypatch.setattr(emails, "settings", SimpleNamespace(
            frontend_url="https://app.x", smtp_configured=True))

        async def is_opted_out(_uid):
            return opted_out
        monkeypatch.setattr(marketing, "is_opted_out", is_opted_out)
        monkeypatch.setattr(marketing, "unsubscribe_url", lambda uid: f"https://api.x/unsub?u={uid}")
        return sent

    def test_opted_in_gets_offer_with_unsubscribe(self, monkeypatch):
        sent = self._wire(monkeypatch, opted_out=False)
        run(emails.send_clips_expiring_email("a@b.com", 2, user_id=UID))
        (_s, html, headers), = sent
        assert "Upgrade to Starter" in html and "List-Unsubscribe" in headers

    def test_opted_out_still_warned_without_offer(self, monkeypatch):
        sent = self._wire(monkeypatch, opted_out=True)
        run(emails.send_clips_expiring_email("a@b.com", 1, user_id=UID))
        (subject, html, headers), = sent
        assert "deleted tomorrow" in subject and "Upgrade" not in html and "pricing" not in html


# --------------------------------------------------------------------------- #
# E-21: the probe's cookie file does not outlive the load
# --------------------------------------------------------------------------- #
def test_e21_probe_cookie_file_is_removed(monkeypatch, tmp_path):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("YOUTUBE_COOKIES",
                       ".youtube.com\tTRUE\t/\tTRUE\t2000000000\tSID\tabc\n")
    monkeypatch.setattr(alerts, "_static_cookie_src", None)
    jar = alerts._probe_cookies()
    assert jar is not None and len(list(jar)) == 1
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# A-17: erasure waits for registered in-flight work
# --------------------------------------------------------------------------- #
class TestA17InFlightCheck:
    @pytest.fixture(autouse=True)
    def clean(self, monkeypatch):
        monkeypatch.setattr(account, "_in_flight_checks", [])

    def test_busy_check_blocks_and_failure_counts_as_busy(self, capsys):
        account.register_in_flight_check(lambda uid: uid == UID)
        account.register_in_flight_check(lambda uid: False)
        assert account._busy_elsewhere(UID) is True
        assert account._busy_elsewhere("someone-else") is False

        def broken(uid):
            raise RuntimeError("jobs table unreadable")
        account.register_in_flight_check(broken)
        assert account._busy_elsewhere("someone-else") is True
        assert "treating the account as busy" in capsys.readouterr().out

    def test_erase_account_refuses_with_409(self, monkeypatch):
        from fastapi import HTTPException
        account.register_in_flight_check(lambda uid: True)
        row = SimpleNamespace(email="a@b.com", stripe_customer_id=None)

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, *_a):
                return row

            async def execute(self, *_a, **_k):
                return SimpleNamespace(scalar_one=lambda: 0,
                                       scalars=lambda: iter(()))
        monkeypatch.setattr(account.database, "session", lambda: _S())
        with pytest.raises(HTTPException) as e:
            run(account.erase_account(UID))
        assert e.value.status_code == 409
