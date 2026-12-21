"""Tests for the backend growth, conversion and retention upgrade."""
import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from cloud import account, cancellation, config, database, emails, marketing, metering, models, videos

UTC = timezone.utc


def run(coro):
    return asyncio.run(coro)


class TestPlanConfigAndLimits:
    def test_plan_minutes_and_free_limits(self):
        assert config.PLAN_MINUTES["starter"] == 150
        assert config.PLAN_MINUTES["creator"] == 300
        assert config.PLAN_MINUTES["pro"] == 750
        assert config.FIRST_VIDEO_MAX_MINUTES == 30
        assert config.SLOW_LANE_FIRST_VIDEO_MAX_MINUTES == 15
        assert config.FREE_DOWNLOAD_LIMIT_PER_JOB == 2
        assert config.ROLLOVER_MAX_MULTIPLIER == 2

    def test_slow_lane_first_video_cap(self):
        app_module = pytest.importorskip("app")
        # 20-minute video on a 10-minute remaining balance:
        # normal lane (30 min cap) grants whole; slow lane (15 min cap) clips to balance.
        assert app_module.free_overflow(
            "free", 20, 10.0, None, False,
            first_video_max_minutes=config.FIRST_VIDEO_MAX_MINUTES,
        ) == (10, None)
        assert app_module.free_overflow(
            "free", 20, 10.0, None, False,
            first_video_max_minutes=config.SLOW_LANE_FIRST_VIDEO_MAX_MINUTES,
        ) == (None, 10.0)
        assert app_module.free_overflow(
            "free", 15, 10.0, None, False,
            first_video_max_minutes=config.SLOW_LANE_FIRST_VIDEO_MAX_MINUTES,
        ) == (10, None)


class TestBillingAnnualAndTopups:
    def test_catalog_upfront_annual_minutes_and_topup_watermark_free(self, monkeypatch):
        billing = pytest.importorskip("cloud.billing")
        fake_prices = SimpleNamespace(data=[
            SimpleNamespace(id="p_sm", lookup_key="starter_monthly", recurring={"interval": "month"},
                            metadata={"plan": "starter", "interval": "month"}, unit_amount=1200, currency="usd"),
            SimpleNamespace(id="p_sy", lookup_key="starter_yearly", recurring={"interval": "year"},
                            metadata={"plan": "starter", "interval": "year"}, unit_amount=11500, currency="usd"),
            SimpleNamespace(id="p_cy", lookup_key="creator_yearly", recurring={"interval": "year"},
                            metadata={"plan": "creator", "interval": "year"}, unit_amount=22000, currency="usd"),
            SimpleNamespace(id="p_py", lookup_key="pro_yearly", recurring={"interval": "year"},
                            metadata={"plan": "pro", "interval": "year"}, unit_amount=47000, currency="usd"),
            SimpleNamespace(id="p_t60", lookup_key="topup_60", recurring=None,
                            metadata={"topup_minutes": "60"}, unit_amount=900, currency="usd"),
        ])
        monkeypatch.setattr(billing, "_catalog", None)
        monkeypatch.setattr(billing, "_init_stripe", lambda: None)
        monkeypatch.setattr(billing.stripe.Price, "list", lambda **kw: fake_prices)

        cat = run(billing.get_catalog(force=True))
        by_key = {p["lookup_key"]: p for p in cat["plans"]}
        assert by_key["starter_monthly"]["minutes"] == 150
        assert by_key["starter_monthly"]["monthly_minutes"] == 150
        assert by_key["starter_monthly"]["upfront_annual"] is False

        assert by_key["starter_yearly"]["minutes"] == 1800
        assert by_key["starter_yearly"]["monthly_minutes"] == 150
        assert by_key["starter_yearly"]["upfront_annual"] is True

        assert by_key["creator_yearly"]["minutes"] == 3600
        assert by_key["creator_yearly"]["monthly_minutes"] == 300
        assert by_key["creator_yearly"]["upfront_annual"] is True

        assert by_key["pro_yearly"]["minutes"] == 9000
        assert by_key["pro_yearly"]["monthly_minutes"] == 750
        assert by_key["pro_yearly"]["upfront_annual"] is True

        (topup,) = cat["topups"]
        assert topup["minutes"] == 60
        assert topup["watermark_free"] is True

    def test_upsert_subscription_sets_12x_minutes_for_yearly(self, monkeypatch):
        billing = pytest.importorskip("cloud.billing")
        uid = uuid.uuid4()
        added = []

        class _Res:
            def __init__(self, val):
                self._val = val

            def scalar_one_or_none(self):
                return self._val

        class _Sess:
            def __init__(self):
                self._step = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def begin(self):
                return self

            async def execute(self, stmt):
                self._step += 1
                if self._step == 1:
                    return _Res(uid)
                return _Res(None)

            def add(self, obj):
                added.append(obj)

        monkeypatch.setattr(billing.database, "session", lambda: _Sess())
        monkeypatch.setattr(billing, "plan_info_for_price", lambda pid: {
            "kind": "subscription", "plan": "creator", "interval": "year", "minutes": 3600,
        })
        monkeypatch.setattr(billing, "_unmark_after_upgrade", lambda _u: asyncio.sleep(0))

        async def _reprio(_u, _p):
            return None

        async def _alert(*a, **k):
            return None

        monkeypatch.setattr(billing, "_reprioritize_waiting_jobs", _reprio)
        monkeypatch.setattr("cloud.alerts.send_admin_alert", _alert)

        now_ts = int(datetime(2026, 6, 1, tzinfo=UTC).timestamp())
        sub_obj = {
            "id": "sub_yr_1",
            "customer": "cus_1",
            "status": "active",
            "current_period_start": now_ts,
            "current_period_end": now_ts + 365 * 86400,
            "cancel_at_period_end": False,
            "items": {"data": [{"price": {"id": "p_cy"}}]},
        }
        run(billing._upsert_subscription(sub_obj, datetime(2026, 6, 1, tzinfo=UTC)))
        assert len(added) == 1
        assert added[0].minutes_per_period == 3600
        assert added[0].interval == "year"

    def test_apply_topup_unmarks_library_and_reprioritizes_to_starter(self, monkeypatch):
        billing = pytest.importorskip("cloud.billing")
        uid = uuid.uuid4()
        calls = {"unmark": [], "reprio": []}

        class _Res:
            def __init__(self, val):
                self._val = val

            def scalar_one_or_none(self):
                return self._val

        class _Sess:
            def __init__(self):
                self._step = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def begin(self):
                return self

            async def execute(self, stmt):
                self._step += 1
                if self._step == 1:
                    return _Res(None)  # no existing CreditTopup
                if self._step == 2:
                    return _Res(uid)   # User.id lookup
                return _Res("buyer@example.com")

            async def get(self, _model, _pk):
                return None

            def add(self, _obj):
                pass

        async def _unmark(u):
            calls["unmark"].append(u)

        async def _reprio(u, plan):
            calls["reprio"].append((u, plan))

        async def _alert(*a, **k):
            return None

        monkeypatch.setattr(billing.database, "session", lambda: _Sess())
        monkeypatch.setattr(billing, "_unmark_after_upgrade", _unmark)
        monkeypatch.setattr(billing, "_reprioritize_waiting_jobs", _reprio)
        monkeypatch.setattr(billing.analytics, "track_revenue", lambda *a, **k: None)
        monkeypatch.setattr("cloud.alerts.send_admin_alert", _alert)

        async def _run():
            await billing._apply_topup({
                "id": "cs_topup_1",
                "customer": "cus_1",
                "amount_total": 900,
                "currency": "usd",
                "metadata": {"kind": "topup", "minutes": "60", "user_id": str(uid)},
            })
            await asyncio.sleep(0)

        run(_run())
        assert calls["unmark"] == [uid]
        assert calls["reprio"] == [(uid, "starter")]


class TestRolloverAndWatermarkEntitlement:
    def _run_balance(self, monkeypatch, *, sub, prev_period_end=None, prev_used=0,
                     curr_used=0, topups=(), user=None):
        now = datetime(2026, 7, 15, tzinfo=UTC)
        monkeypatch.setattr(metering, "_now", lambda: now)

        async def _sub_row(_s, _uid):
            return sub

        async def _used(_s, _uid, period_end):
            if prev_period_end is not None and period_end == prev_period_end:
                return metering._D(prev_used)
            return metering._D(curr_used)

        async def _topups(_s, _uid):
            return list(topups)

        class _Res:
            def __init__(self, val):
                self._val = val

            def scalar_one_or_none(self):
                return self._val

        class _Sess:
            async def execute(self, _stmt):
                return _Res(prev_period_end)

            async def get(self, _model, _uid):
                return user

        monkeypatch.setattr(metering, "_subscription_row", _sub_row)
        monkeypatch.setattr(metering, "_plan_used_this_period", _used)
        monkeypatch.setattr(metering, "_topups_fifo", _topups)
        return run(metering._balance(_Sess(), "user-1", user=user))

    def test_first_month_gets_zero_rollover(self, monkeypatch):
        start = datetime(2026, 7, 1, tzinfo=UTC)
        end = datetime(2026, 8, 1, tzinfo=UTC)
        sub = SimpleNamespace(
            plan="starter", interval="month", status="active",
            minutes_per_period=150, created_at=start,
            current_period_start=start, current_period_end=end,
            cancel_at_period_end=False,
        )
        bal = self._run_balance(monkeypatch, sub=sub)
        assert bal["rollover_minutes"] == 0.0
        assert bal["plan_allowance"] == 150.0
        assert bal["watermark_free"] is True

    def test_second_month_rolls_over_unused_capped_at_2x(self, monkeypatch):
        created = datetime(2026, 6, 1, tzinfo=UTC)
        start = datetime(2026, 7, 1, tzinfo=UTC)
        end = datetime(2026, 8, 1, tzinfo=UTC)
        sub = SimpleNamespace(
            plan="starter", interval="month", status="active",
            minutes_per_period=150, created_at=created,
            current_period_start=start, current_period_end=end,
            cancel_at_period_end=False,
        )
        # Unused 150 -> full 150 rollover -> 300 total (2x cap)
        bal0 = self._run_balance(monkeypatch, sub=sub, prev_period_end=None, prev_used=0)
        assert bal0["rollover_minutes"] == 150.0
        assert bal0["plan_allowance"] == 300.0

        # Used 60 last month -> 90 rollover -> 240 total
        bal60 = self._run_balance(monkeypatch, sub=sub, prev_period_end=start, prev_used=60)
        assert bal60["rollover_minutes"] == 90.0
        assert bal60["plan_allowance"] == 240.0

        # Used 200 last month (more than monthly base) -> 0 rollover -> 150 total
        bal200 = self._run_balance(monkeypatch, sub=sub, prev_period_end=start, prev_used=200)
        assert bal200["rollover_minutes"] == 0.0
        assert bal200["plan_allowance"] == 150.0

    def test_yearly_plan_gets_zero_rollover(self, monkeypatch):
        created = datetime(2025, 7, 1, tzinfo=UTC)
        start = datetime(2026, 7, 1, tzinfo=UTC)
        end = datetime(2027, 7, 1, tzinfo=UTC)
        sub = SimpleNamespace(
            plan="creator", interval="year", status="active",
            minutes_per_period=3600, created_at=created,
            current_period_start=start, current_period_end=end,
            cancel_at_period_end=False,
        )
        bal = self._run_balance(monkeypatch, sub=sub)
        assert bal["rollover_minutes"] == 0.0
        assert bal["plan_allowance"] == 3600.0

    def test_topup_grants_watermark_free_for_free_user(self, monkeypatch):
        user = SimpleNamespace(google_sub="g1", email="u@example.com", free_plan_denied=None)
        bal_free = self._run_balance(monkeypatch, sub=None, user=user, topups=[])
        assert bal_free["watermark_free"] is False
        assert bal_free["free_download_limit"] == 2

        topup = SimpleNamespace(minutes_total=60, minutes_consumed=10)
        bal_topup = self._run_balance(monkeypatch, sub=None, user=user, topups=[topup])
        assert bal_topup["watermark_free"] is True
        assert bal_topup["topup_remaining"] == 50.0

    def test_deliver_skips_watermark_when_user_watermark_free(self, tmp_path, monkeypatch):
        app = pytest.importorskip("app")
        import watermarked
        monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
        monkeypatch.setattr(app, "BILLING_ENABLED", True)
        (tmp_path / "j1").mkdir()
        (tmp_path / "j1" / "t_clip_1.mp4").write_bytes(b"clean")
        watermarked.mark_job(str(tmp_path / "j1"))

        async def _user(_req):
            return SimpleNamespace(plan="free", watermark_free=True)

        monkeypatch.setattr(app, "_user_from_request", _user)
        assert run(app._deliver(None, "j1", "t_clip_1.mp4")) == "t_clip_1.mp4"

    def test_clean_size_retries_transient_r2_error(self, monkeypatch):
        calls = {"n": 0}

        def _obj_size(key):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient R2 timeout")
            return 12345

        async def _fast_sleep(_s):
            return None

        monkeypatch.setattr(videos.storage, "object_size", _obj_size)
        monkeypatch.setattr(videos.asyncio, "sleep", _fast_sleep)
        proj = SimpleNamespace(job_id="j1")
        assert run(videos._clean_size("u1", proj, "clip_1.mp4")) == 12345
        assert calls["n"] == 2


class TestBrandKit:
    def test_schema_and_additive_ddl_present(self):
        assert "brand_kit_json" in models.User.__table__.columns
        assert any("brand_kit_json" in stmt for stmt in database._ADDITIVE_COLUMNS)

    def test_validation_rules(self):
        kit = account.validate_brand_kit({
            "vocabulary": [" OpenShorts ", "openshorts", "FastAPI"],
            "censored_words": ["damn", "heck"],
            "default_caption_style": "hormozi",
        })
        assert kit == {
            "vocabulary": ["OpenShorts", "FastAPI"],
            "censored_words": ["damn", "heck"],
            "default_caption_style": "hormozi",
        }
        # Too many vocabulary entries (>30)
        with pytest.raises(Exception) as e:
            account.validate_brand_kit({"vocabulary": [f"w{i}" for i in range(31)]})
        assert e.value.status_code == 422
        # Vocabulary entry too long (>60)
        with pytest.raises(Exception) as e:
            account.validate_brand_kit({"vocabulary": ["x" * 61]})
        assert e.value.status_code == 422
        # Too many censored words (>50)
        with pytest.raises(Exception) as e:
            account.validate_brand_kit({"censored_words": [f"c{i}" for i in range(51)]})
        assert e.value.status_code == 422
        # Censored word too long (>40)
        with pytest.raises(Exception) as e:
            account.validate_brand_kit({"censored_words": ["y" * 41]})
        assert e.value.status_code == 422
        # Style too long (>40)
        with pytest.raises(Exception) as e:
            account.validate_brand_kit({"default_caption_style": "z" * 41})
        assert e.value.status_code == 422

    def test_get_and_put_brand_kit_endpoints(self, monkeypatch):
        from fastapi import FastAPI
        user_row = SimpleNamespace(id="u1", brand_kit_json=None)

        class _Sess:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def begin(self):
                return self

            async def get(self, _model, _uid):
                return user_row

        async def _req_user(_req):
            return SimpleNamespace(id="u1", email="u@example.com")

        monkeypatch.setattr(account.database, "session", lambda: _Sess())
        monkeypatch.setattr("cloud.auth.get_current_user_required", _req_user)
        monkeypatch.setattr("cloud.auth.forget_current_user", lambda _u=None: None)

        api = FastAPI()
        api.include_router(account.router)

        async def _call():
            transport = httpx.ASGITransport(app=api)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
                r1 = await c.get("/api/account/brand-kit")
                r2 = await c.put("/api/account/brand-kit", json={
                    "vocabulary": ["OpenShorts"],
                    "censored_words": ["darn"],
                    "default_caption_style": "cine",
                })
                r3 = await c.get("/api/account/brand-kit")
                r4 = await c.put("/api/account/brand-kit", json={"vocabulary": ["x" * 61]})
                return r1, r2, r3, r4

        r1, r2, r3, r4 = run(_call())
        assert r1.status_code == 200 and r1.json()["brand_kit"] == {}
        assert r2.status_code == 200 and r2.json()["ok"] is True
        assert json.loads(user_row.brand_kit_json)["vocabulary"] == ["OpenShorts"]
        assert r3.status_code == 200 and r3.json()["vocabulary"] == ["OpenShorts"]
        assert r3.json()["censored_words"] == ["darn"]
        assert r3.json()["default_caption_style"] == "cine"
        assert r4.status_code == 422

    def test_apply_brand_kit_to_transcript(self):
        tr = {
            "text": "Welcome to openshorts, damn that is fast!",
            "segments": [{
                "start": 0.0, "end": 2.0,
                "text": "Welcome to openshorts, damn that is fast!",
                "words": [
                    {"word": "openshorts", "start": 0.5, "end": 0.9},
                    {"word": "damn", "start": 1.0, "end": 1.3},
                ],
            }],
        }
        out = account.apply_brand_kit_to_transcript(tr, {
            "vocabulary": ["OpenShorts"],
            "censored_words": ["damn"],
        })
        assert "OpenShorts" in out["text"]
        assert "d***" in out["text"]
        assert "damn" not in out["text"].lower()
        assert out["segments"][0]["words"][0]["word"] == "OpenShorts"
        assert out["segments"][0]["words"][1]["word"] == "d***"
        # Original dict is not mutated.
        assert tr["segments"][0]["words"][1]["word"] == "damn"


class TestEmailsAndCancelUpdates:
    def test_clips_expiring_email_uses_commercial_list_unsubscribe(self, monkeypatch):
        sent = []

        async def _send(to, subject, html, headers=None):
            sent.append((to, subject, html, headers))

        async def _not_opted_out(_uid):
            return False

        monkeypatch.setattr(emails, "send_email", _send)
        monkeypatch.setattr(marketing, "is_opted_out", _not_opted_out)
        monkeypatch.setattr(marketing, "unsubscribe_url", lambda uid: f"https://api/unsub?u={uid}")

        ok = run(emails.send_clips_expiring_email("u@example.com", 3, user_id="u1"))
        assert ok is True
        (to, subject, html, headers), = sent
        assert to == "u@example.com"
        assert "deleted tomorrow" not in subject.lower()
        assert "gone for good" not in html.lower()
        assert "ready to save before they expire" in subject.lower()
        assert headers["List-Unsubscribe"] == "<https://api/unsub?u=u1>"
        assert headers["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"
        assert "https://api/unsub?u=u1" in html

    def test_clips_expiring_email_skips_opted_out(self, monkeypatch):
        sent = []

        async def _send(*a, **k):
            sent.append(a)

        async def _opted_out(_uid):
            return True

        monkeypatch.setattr(emails, "send_email", _send)
        monkeypatch.setattr(marketing, "is_opted_out", _opted_out)
        assert run(emails.send_clips_expiring_email("u@example.com", 2, user_id="u1")) is False
        assert sent == []

    def test_paid_idle_email_mentions_rollover_and_autopilot(self, monkeypatch):
        sent = []

        async def _send(uid, to, subject, html):
            sent.append((subject, html))
            return True

        monkeypatch.setattr(emails, "send_commercial_email", _send)
        end = datetime(2026, 11, 3, tzinfo=UTC)
        run(emails.send_paid_idle_email("u", "e@example.com", 150, end, ending=False))
        (subject, html), = sent
        assert subject == "Your 150 minutes are waiting"
        assert "don't carry over" not in html.lower()
        assert "roll over" in html.lower()
        assert "tab=autopilot" in html

    def test_pause_reasons_expanded(self):
        assert set(cancellation.PAUSE_REASONS) == {
            "not_using_it", "one_off_project", "too_expensive", "other", "too_complex",
        }


class TestSocialPostErrorHandlingAndRetry:
    def _setup_job(self, tmp_path, monkeypatch, job_id="job-social-test"):
        app_module = pytest.importorskip("app")
        job_dir = tmp_path / job_id
        job_dir.mkdir()
        (job_dir / "t_clip_1.mp4").write_bytes(b"video-bytes")
        app_module.jobs[job_id] = {
            "status": "completed",
            "result": {"clips": [{"video_url": f"/videos/{job_id}/t_clip_1.mp4", "title": "Clip 1"}]},
        }
        monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
        monkeypatch.setattr(app_module, "_SOCIAL_POST_RETRY_DELAY", 0.0)

        async def fake_ensure(_jid, _req):
            return True

        async def fake_resolve(_req, _key=None):
            return "up-key", None

        monkeypatch.setattr(app_module, "_ensure_job_files", fake_ensure)
        monkeypatch.setattr(app_module, "resolve_upload_post", fake_resolve)
        return app_module, job_id

    def _post(self, app_module, job_id, clip_index=0):
        async def _do():
            transport = httpx.ASGITransport(app=app_module.app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
                return await c.post("/api/social/post", json={
                    "job_id": job_id, "clip_index": clip_index,
                    "platforms": ["tiktok"], "user_id": "prof1",
                })
        return run(_do())

    def test_preserves_4xx_and_parses_json_error(self, tmp_path, monkeypatch):
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)

        class _ErrResp:
            status_code = 429
            text = json.dumps({"message": "Daily TikTok post limit reached"})

            def json(self):
                return json.loads(self.text)

        monkeypatch.setattr(app_module, "_post_video_blocking", lambda *a, **k: _ErrResp())
        try:
            resp = self._post(app_module, job_id)
        finally:
            app_module.jobs.pop(job_id, None)
        assert resp.status_code == 429
        assert resp.json()["detail"] == "Daily TikTok post limit reached"

    def test_preserves_409_reconnect_error(self, tmp_path, monkeypatch):
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)

        class _ReauthResp:
            status_code = 400
            text = json.dumps({"reauth_required": True, "detail": "TikTok token expired"})

            def json(self):
                return json.loads(self.text)

        monkeypatch.setattr(app_module, "_post_video_blocking", lambda *a, **k: _ReauthResp())
        try:
            resp = self._post(app_module, job_id)
        finally:
            app_module.jobs.pop(job_id, None)
        assert resp.status_code == 409
        assert "TikTok token expired" in resp.json()["detail"]

    def test_preserves_404_when_clip_index_or_file_missing(self, tmp_path, monkeypatch):
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)
        try:
            resp_bad_idx = self._post(app_module, job_id, clip_index=9)
            (tmp_path / job_id / "t_clip_1.mp4").unlink()
            resp_missing = self._post(app_module, job_id, clip_index=0)
        finally:
            app_module.jobs.pop(job_id, None)
        assert resp_bad_idx.status_code == 404
        assert resp_missing.status_code == 404

    def test_retries_once_on_502_then_succeeds(self, tmp_path, monkeypatch):
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)
        attempts = {"n": 0}

        class _Resp:
            def __init__(self, code, body):
                self.status_code = code
                self.text = json.dumps(body)

            def json(self):
                return json.loads(self.text)

        def _upload(*a, **k):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return _Resp(502, {"error": "Bad gateway"})
            return _Resp(200, {"ok": True, "request_id": "req-1"})

        monkeypatch.setattr(app_module, "_post_video_blocking", _upload)
        try:
            resp = self._post(app_module, job_id)
        finally:
            app_module.jobs.pop(job_id, None)
        assert attempts["n"] == 2
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    def test_retries_once_on_timeout_then_returns_503(self, tmp_path, monkeypatch):
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)
        attempts = {"n": 0}

        def _timeout(*a, **k):
            attempts["n"] += 1
            raise httpx.ConnectTimeout("timed out")

        monkeypatch.setattr(app_module, "_post_video_blocking", _timeout)
        try:
            resp = self._post(app_module, job_id)
        finally:
            app_module.jobs.pop(job_id, None)
        assert attempts["n"] == 2
        assert resp.status_code == 503

    def test_read_timeout_is_not_retried(self, tmp_path, monkeypatch):
        # Upload-Post already has the whole clip when the answer times out:
        # a second POST would publish the same clip twice.
        app_module, job_id = self._setup_job(tmp_path, monkeypatch)
        attempts = {"n": 0}

        def _read_timeout(*a, **k):
            attempts["n"] += 1
            raise httpx.ReadTimeout("timed out")

        monkeypatch.setattr(app_module, "_post_video_blocking", _read_timeout)
        try:
            resp = self._post(app_module, job_id)
        finally:
            app_module.jobs.pop(job_id, None)
        assert attempts["n"] == 1
        assert resp.status_code == 504
