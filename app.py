import os
import logging
from pathlib import Path
import llm_backend
import re
import sys
import uuid
import subprocess
import collections
import copy
import concurrent.futures
import threading
import json
import shutil
import glob
import hashlib
import hmac
import time
import zipfile
import math
import itertools
import functools
import heapq
import asyncio
import zlib
import signal
import socket
import tempfile
from weakref import WeakValueDictionary
from urllib.parse import quote, unquote, urlsplit
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from typing import Annotated, Any, Dict, Optional, List, Literal
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Header, BackgroundTasks, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (HTMLResponse, FileResponse, JSONResponse, StreamingResponse,
                               RedirectResponse)
from starlette.background import BackgroundTask
from pydantic import AwareDatetime, BaseModel, Field, StrictInt, HttpUrl
from s3_uploader import upload_job_artifacts, upload_actor_to_s3, list_actor_gallery, upload_video_to_gallery, list_video_gallery
import recut
import speech_cleanup
import project_files
import local_origin
import broll
import broll_context
import campaigns
import caption_vocabulary
import cue_effects
import contextual_graphics
import endcard
from creation_presets import caption_style as generation_caption_style
import media_library
import video_looks
import music
import stock_media
import layout_ranges
import portable_layout
import framing as visual_framing
import candidate_review
import review_transcript
import chat_hype
import learning
import highlight_signals
import livestream
import clip_collections
import postiz_publish
import content_types
import moment_search
import obs_chat
import obs_gameplay
import obs_replay
import obs_voice
import clean_twin
import watermarked
import light_source
import media_auth
import operation_status
import rate_limit
import regenerate
import remote_worker
import renderer_auth
import export_quality
import source_cache
import yt_account
import api_role as _api_role
from jsonfile import write_json_atomic
import fdlimit

load_dotenv()

# A soft limit of 1024 descriptors runs out under load (client sockets, job
# pipes, served files) and uvicorn then refuses every new connection.
_nofile = fdlimit.raise_nofile_limit()
if _nofile:
    print(f"📂 Open-file limit: soft={_nofile[0]} hard={_nofile[1]}")

# Constants
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "output"

# Gemini: every call counted and held to the spending limits; answers kept
# across jobs (ai_usage.py, ai_cache.py), under OUTPUT_DIR/.ai.
import ai_cache  # noqa: E402
import ai_usage  # noqa: E402
ai_cache.configure(os.environ.get("OUTPUT_DIR") or OUTPUT_DIR)
ai_usage.configure(os.environ.get("OUTPUT_DIR") or OUTPUT_DIR)
ai_usage.install()
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configuration
# Default to 1 if not set, but user can set higher for powerful servers
MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "5"))
MAX_FILE_SIZE_MB = 2048  # 2GB limit

# How TikTok receives our uploads. MEDIA_UPLOAD lands the video in the user's
# TikTok drafts so they finish the post inside TikTok's own editor; DIRECT_POST
# publishes straight to their feed, which is Upload-Post's default.
#
# Drafts are the safer default for an automated pipeline: nothing reaches an
# audience without the account owner seeing it first, and TikTok's own editor is
# where covers, sounds and hashtags actually get chosen. The UI must say so —
# a user who expects a published post and finds a draft will read it as a bug.
TIKTOK_POST_MODE = os.environ.get("TIKTOK_POST_MODE", "MEDIA_UPLOAD").strip()
# Ceiling for the working directory once it lives on a persistent volume: the
# age-based sweep alone can't stop a burst of long videos from filling the disk.
# 0 disables the cap.
OUTPUT_MAX_GB = int(os.environ.get("OUTPUT_MAX_GB", "25"))
# A job dir touched this recently is left alone by the size cap. Where the
# jobs still queued or running hold more than the cap by themselves, the cap
# purged every finished job at the next sweep: an edit made minutes after the
# clips were ready lost its files before its archive upload ended, and a
# project restored from the library was purged again while it was open.
OUTPUT_CAP_GRACE_SECONDS = int(os.environ.get("OUTPUT_CAP_GRACE_SECONDS", "1800"))
# Same idea for source uploads, which are the biggest single files on disk.
UPLOADS_MAX_GB = int(os.environ.get("UPLOADS_MAX_GB", "15"))
# Pre-flight quality gate: warn before processing a YouTube source below this
# height (0 disables). Only applies to URLs; uploads are whatever the user gave.
QUALITY_GATE_MIN_HEIGHT = int(os.environ.get("QUALITY_GATE_MIN_HEIGHT", "720"))
# Reject sources shorter than this before starting (0 disables). A 24s YouTube
# Short cannot yield 15-60s clips: Gemini returns nothing, the job burns
# managed minutes and dies with "no usable clips" (prod 20-ago: 3 of 5 recent
# failures were exactly this, one user retrying the same 24s video).
MIN_SOURCE_SECONDS = int(os.environ.get("MIN_SOURCE_SECONDS", "45"))
QUALITY_PROBE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quality_probe.py")

# Server credentials the pipeline subprocesses (main.py, quality_probe.py) never
# read: main.py and everything it imports use GEMINI_API_KEY / LLM_* / the
# proxies / YOUTUBE_COOKIES and nothing from cloud/. A child that runs yt-dlp
# and ffmpeg on user-supplied URLs and files has no business holding the
# Stripe key, the JWT signing secret or the database password; one exploit
# in that stack would otherwise hand over all of them.
CHILD_ENV_DENYLIST = frozenset({
    "DATABASE_URL", "POSTGRES_PASSWORD", "JWT_SECRET",
    "STRIPE_SECRET_KEY", "STRIPE_WEBHOOK_SECRET",
    "SMTP_USER", "SMTP_PASSWORD",
    "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
    "GOOGLE_CLIENT_SECRET",
    "AGENTLEDGER_API_KEY",
    "MANAGED_UPLOAD_POST_API_KEY", "MANAGED_GEMINI_API_KEY", "UPLOAD_POST_API_KEY", "POSTIZ_API_KEY",
    "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
    "OPENPANEL_CLIENT_SECRET", "ELEVENLABS_API_KEY",
    "REMOTE_WORKER_TOKEN", "PEXELS_API_KEY",
    "MARKETPLACE_STRIPE_KEY", "MARKETPLACE_STRIPE_WEBHOOK_SECRET", "LOCAL_GENERATION_LLM_KEY", "TWITCH_CHAT_USER_TOKEN",
})

# Job options the pipeline does read, but only as the job's own option (the
# caller adds them after child_env): a value in the server's environment must
# never reach every job. Not secrets, so kept apart from the list above, which
# the pipeline must never read at all.
CHILD_ENV_JOB_ONLY = frozenset({caption_vocabulary.OPTION})


def child_env(base=None):
    """A copy of the environment for a pipeline subprocess, minus the server
    secrets in CHILD_ENV_DENYLIST and the job-only options. Callers add
    GEMINI_API_KEY and the job's options themselves."""
    env = dict(os.environ if base is None else base)
    for name in CHILD_ENV_DENYLIST | CHILD_ENV_JOB_ONLY:
        env.pop(name, None)
    return env


DISABLE_YOUTUBE_URL = os.environ.get("DISABLE_YOUTUBE_URL", "false").lower() in ("1", "true", "yes")

# Every log line in this module is emoji-prefixed, and a Windows console is
# cp1252 by default. _recover_jobs_from_disk() prints one during startup, so
# without this the server dies before it ever listens:
#
#   UnicodeEncodeError: 'charmap' codec can't encode characters in position 0-1
#   ERROR:    Application startup failed. Exiting.
#
# subtitles._configure_stdio solved this for the transcription path; the server
# needs it too, and needs it before the first print.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ---- Cloud billing (paid / managed-keys) integration --------------------------
# All paid-mode code lives in the optional `cloud/` package and is imported ONLY
# when BILLING_ENABLED is set. With the flag off, the app behaves exactly as the
# self-hosted BYOK app does today (no extra dependencies required).
BILLING_ENABLED = os.environ.get("BILLING_ENABLED", "").lower() in ("1", "true", "yes")

if not BILLING_ENABLED:
    import local_settings
    local_settings.load_environment(OUTPUT_DIR)

# Job/file retention (issue #46). Self-host defaults to 24h: the 1h sweep kept
# deleting finished projects under users who never touched their env, and the
# OUTPUT_MAX_GB / UPLOADS_MAX_GB caps below already bound the disk. Cloud keeps
# the tight default because clips are archived to R2 as soon as a job finishes.
JOB_RETENTION_SECONDS = int(
    os.environ.get("JOB_RETENTION_SECONDS", "3600" if BILLING_ENABLED else "86400")
)
# The retained download of a URL job (--keep-original) is the one artifact that
# is a full copy of someone else's video rather than something we made, so it
# can be aged out ahead of the clips it produced. Defaults to the job clock,
# i.e. no change: dropping it earlier costs the clip editor, whose rerender,
# reframe, scenes and EDL endpoints all read that file and answer 409 once it
# is gone. Lower it only if you would rather lose in-session re-edits than
# keep the original around. Uploads are deliberately untouched: that file is
# the user's own content, which they attested to owning.
SOURCE_RETENTION_SECONDS = int(
    os.environ.get("SOURCE_RETENTION_SECONDS", str(JOB_RETENTION_SECONDS))
)
# Force full pipeline logs to the client even under billing (local debugging).
DEBUG_LOGS = os.environ.get("DEBUG_LOGS", "").lower() in ("1", "true", "yes")

if BILLING_ENABLED:
    import cloud
    from cloud import managed_keys, metering as _metering, config as _cloud_config, alerts as _alerts
    from cloud import source_archive as _source_archive
    from cloud.auth import get_current_user_optional
else:
    cloud = None
    managed_keys = None
    _metering = None
    _cloud_config = None
    _alerts = None
    _source_archive = None

    async def get_current_user_optional(request: Request):
        # No-op dependency in self-host mode: every request is anonymous / BYOK.
        return None

# The free queue's saturation mode (lanes, newest first, brake). Plain policy
# with no dependencies, importable with billing off; inert unless configured.
from cloud import queue_mode as _queue_mode


def _saturation_on() -> bool:
    return BILLING_ENABLED and _queue_mode.enabled()


async def _user_from_request(request: Request):
    """Load the authenticated cloud user (or None). Cheap indexed lookup."""
    return await get_current_user_optional(request)


async def resolve_gemini(request: Request) -> Optional[str]:
    """Resolve the Gemini API key for a request.

    Cloud (hosted) is PAID-ONLY: there is no BYOK for the core pipeline, so the
    ``X-Gemini-Key`` header is ignored — an entitled user (active plan or trial)
    gets the managed server key, everyone else gets ``None`` (→ 402, start trial).
    Self-host keeps BYOK: header wins, else the env fallback.
    """
    if BILLING_ENABLED:
        user = await _user_from_request(request)
        if managed_keys.has_active_entitlement(user):
            key = managed_keys.gemini_key()
            if not key:
                # The user has a plan; the server is missing its key. A 402
                # "needs an active plan" sent paying users to the pricing page.
                print("❌ GEMINI_API_KEY is not set on this server: entitled users cannot run jobs.")
                raise HTTPException(status_code=503, detail="Clip generation is temporarily "
                                    "unavailable on the server. Try again later.")
            return key
        return None
    header = request.headers.get("X-Gemini-Key")
    if header:
        return header
    return os.environ.get("GEMINI_API_KEY")


async def resolve_upload_post(request: Request, body_key: Optional[str] = None):
    """Resolve the Upload-Post key and the profile to post as.

    Returns ``(api_key, forced_profile_username_or_None)``. Cloud: an entitled
    user gets the managed key + their own forced profile (body key / user_id
    ignored); a non-entitled user gets ``(None, None)``. Self-host keeps BYOK:
    header, then body key, then env.

    The profile is the one already stored for the user, or None: it is created
    only when the user opens the connect page (/api/social/connect), since a
    profile with nothing connected cannot post anything. Creating it here, on
    every dashboard load, made one vendor profile per sign-up.
    """
    if BILLING_ENABLED:
        user = await _user_from_request(request)
        if managed_keys.has_active_entitlement(user):
            return managed_keys.upload_post_key(), user.upload_post_profile
        return None, None
    header = request.headers.get("X-Upload-Post-Key")
    key = header or body_key or os.environ.get("UPLOAD_POST_API_KEY")
    return key, None


def resolve_post_profile(forced_profile: Optional[str], client_profile: Optional[str]) -> str:
    """The Upload-Post profile to act as, for posting/scheduling/analytics.

    Fails closed on purpose. Every call site used to read
    ``forced_profile or client_profile``, which quietly honours whatever
    profile the *client* asked for if the server ever failed to resolve its
    own — one refactor of ``resolve_upload_post`` away from letting a cloud
    user schedule into someone else's connected accounts. In cloud mode the
    client value is never consulted: either the server knows the caller's
    profile or the request is refused.
    """
    if BILLING_ENABLED:
        if not forced_profile:
            raise HTTPException(
                status_code=409,
                detail="Connect a social account first: use \"connect socials\" and try again.")
        return forced_profile
    # Self-host: no user model, the caller owns the Upload-Post account whose
    # key resolved above, so it picks its own profile.
    profile = forced_profile or client_profile
    if not profile:
        raise HTTPException(status_code=400, detail="Missing Upload-Post user profile")
    return profile


def upgrade_url(src: str = "api", plan: str = "starter") -> str:
    """Pricing link that opens the plan's checkout (after sign-in if needed).

    `src` tags the checkout events with where the link was handed out."""
    return f"{_cloud_config.settings.frontend_url}/#/pricing?plan={plan}&src={src}"


def request_uses_api_key(request: Request) -> bool:
    """True when the caller authenticated with an osk_ key (REST, MCP, OAuth
    clients) rather than a dashboard session."""
    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    return token.startswith("osk_") or request.headers.get("X-API-Key", "").startswith("osk_")


def payment_required(error: str, message: str, **extra) -> HTTPException:
    """402 an AI agent can act on: ``upgrade_url`` plus the same link inside
    ``message``, since MCP clients and SDKs often surface only the message."""
    url = upgrade_url()
    return HTTPException(status_code=402, detail={
        "error": error,
        "message": f"{message} Ask the user to choose a plan here: {url}",
        "upgrade_url": url,
        **extra,
    })


# An unexpected failure is answered without its raw text: an exception's
# message can carry server paths, a provider's reply or internal state. The
# full error goes to the server log under a short reference the user can quote;
# the answer says what failed and, when the cause is recognisable, what to do.
_FAILURE_HINTS = (
    (re.compile(r"API[_ ]?KEY|api key|unauthori[sz]ed|UNAUTHENTICATED|PERMISSION_DENIED|"
                r"\b(?:401|403)\b", re.I),
     "the provider refused the API key, check it in settings"),
    (re.compile(r"\b429\b|RESOURCE_EXHAUSTED|quota|rate.?limit|insufficient|credits|"
                r"exhausted balance", re.I),
     "the provider's quota or credits ran out, try again later or check the account"),
    (re.compile(r"\b(?:500|502|503|504)\b|UNAVAILABLE|DEADLINE_EXCEEDED|overloaded|"
                r"high demand|timed? ?out", re.I),
     "the provider is unavailable right now, try again shortly"),
)


def _failure(exc: BaseException, action: str) -> HTTPException:
    """The 500 for an unexpected ``exc`` while doing ``action``."""
    import secrets as _secrets
    ref = _secrets.token_hex(4)
    print(f"❌ {action} failed [ref {ref}]: {type(exc).__name__}: {exc}")
    hint = ""
    if isinstance(exc, FileNotFoundError):
        hint = "a file it needed is missing, reload the project"
    elif isinstance(exc, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)):
        hint = "it took too long, try again"
    elif isinstance(exc, httpx.ConnectError):
        hint = "a service it needs could not be reached, try again shortly"
    else:
        text = f"{getattr(exc, 'status_code', '') or getattr(exc, 'code', '') or ''} {exc}"
        hint = next((advice for pattern, advice in _FAILURE_HINTS if pattern.search(text)), "")
    reason = f": {hint}" if hint else ""
    return HTTPException(status_code=500, detail=(
        f"{action} failed{reason}. ({type(exc).__name__}, reference {ref} in the server log)"))


def _vendor_error(response, doing: str) -> HTTPException:
    """Upload-Post refused a call: its own short message, never the raw body
    (a profile listing is megabytes), and never its status as ours. A vendor
    401/402/403/429/5xx is the provider's account or outage (on the Cloud the
    key is the managed one), so a 502: passed through as is, a 402 opened
    OpenShorts' plans modal and a 401 read like an expired session. Its
    validation refusals (400, 404, 409, 413, 422) stay a 400 for the user."""
    message = ""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        for key in ("message", "error", "detail", "msg"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                message = value
                break
    message = " ".join(message.split())[:300]
    status = 400 if response.status_code in (400, 404, 409, 413, 422) else 502
    print(f"❌ Upload-Post {doing}: HTTP {response.status_code} {response.text[:300]}")
    return HTTPException(status_code=status, detail=(
        f"Upload-Post could not {doing}" + (f": {message}" if message else f" (HTTP {response.status_code}).")))


def _provider_key(header_value, env_name):
    """A provider key for this request: the browser's own (the header) first;
    on self-host, else the one saved under Settings → Server providers (kept
    in this process's environment, read now so a key saved after start
    works). Cloud has no such fallback: a server key there is the operator's."""
    header_value = (header_value or "").strip()
    if header_value:
        return header_value
    if BILLING_ENABLED:
        return None
    return (os.environ.get(env_name) or "").strip() or None


def gemini_missing_error():
    """The right 4xx when no Gemini key could be resolved.

    402 for a signed-in-but-not-entitled cloud user (needs a plan); 400 otherwise
    (BYOK header simply missing).
    """
    if BILLING_ENABLED:
        return payment_required(
            "no_plan", "This action needs an active OpenShorts plan (or the user's own API key).")
    return HTTPException(status_code=400, detail="Missing X-Gemini-Key header")


# Probe rate limiter. In-memory, resets on restart by design — the hard monthly
# quota lives in the metering ledger; this only stops someone hammering the
# proxy with metadata probes.
_probe_times: dict = {}  # user_id -> [monotonic timestamps]
PROBES_PER_HOUR = 15

# Out-of-minutes upsell email: at most one per user per day (a client may
# retry the same 402 many times).
_last_quota_email: dict = {}
_QUOTA_EMAIL_COOLDOWN = 24 * 3600


def _maybe_send_quota_email(user):
    if user is None or user.plan != "free" or not user.email:
        return
    now = time.monotonic()
    last = _last_quota_email.get(str(user.id))
    if last is not None and now - last < _QUOTA_EMAIL_COOLDOWN:
        return
    _last_quota_email[str(user.id)] = now
    for stale in [k for k, t in _last_quota_email.items() if now - t >= _QUOTA_EMAIL_COOLDOWN]:
        _last_quota_email.pop(stale, None)
    upgrade_url = f"{_cloud_config.settings.frontend_url}/#/pricing?src=email_quota"
    asyncio.create_task(_send_quota_email_once(user, upgrade_url))


async def _send_quota_email_once(user, upgrade_url):
    """Once per account per month, claimed in the database (lifecycle_emails):
    the map above is only a cheap filter, emptied by every restart and not
    shared with the other instance during a handover, so it alone sent the
    upsell again after each deploy."""
    from cloud.emails import send_out_of_minutes_email
    from cloud import lifecycle as _lifecycle
    try:
        kind = f"out_of_minutes:{datetime.now(timezone.utc):%Y-%m}"
        if not await _lifecycle.claim(user.id, kind):
            return
        await send_out_of_minutes_email(user.email, upgrade_url, user.id)
    except Exception as e:
        print(f"⚠️  Out-of-minutes email error: {type(e).__name__}")


# Free editor actions (reserve_managed_action with 0 minutes): same in-memory
# window as the probes, sized well above real use (cloud.config).
_editor_action_times: dict = {}  # owner id -> [monotonic timestamps]


def _check_editor_rate(owner_id, bucket=""):
    """``bucket`` gives an action its own hourly budget (same size), so a
    preview that precedes an edit does not halve what the edits get."""
    if not BILLING_ENABLED or not owner_id:
        return
    now = time.monotonic()
    times = _editor_action_times.setdefault(f"{bucket}:{owner_id}" if bucket else str(owner_id), [])
    times[:] = [t for t in times if now - t < 3600]
    if len(times) >= _cloud_config.EDITOR_ACTIONS_PER_HOUR:
        raise HTTPException(status_code=429,
                            detail="Too many edits this hour. Please wait a few minutes.")
    times.append(now)


# Gemini-backed editor actions (AI edit, AI effects) used today, per owner.
# Each free one is a committed 0-minute ledger row (AI_EDIT_FREE_JOB_TYPE), so
# the allowance survives restarts and deploys; this in-memory map,
# (owner id, UTC date) -> count, is only the fallback when the DB is down.
AI_EDIT_FREE_JOB_TYPE = "ai_edit_free"
_ai_edit_counts: dict = {}
# Count-then-record must not interleave for one owner: N parallel requests
# each read "used < allowance" and all ran free. A fixed set of locks picked
# by owner (not one per user, which only ever grows).
_AI_EDIT_LOCKS = tuple(asyncio.Lock() for _ in range(64))


async def _ai_edit_minutes(request, job_id=""):
    """Minutes an AI edit/effects call costs: 0 for the first
    ``AI_EDITS_FREE_PER_DAY`` of the day, ``MANAGED_ANALYSIS_MINUTES`` after."""
    owner = await _owner_id(request)
    if not owner:
        return _cloud_config.MANAGED_ANALYSIS_MINUTES
    today = datetime.now(timezone.utc).date().isoformat()
    for k in [k for k in _ai_edit_counts if k[1] != today]:
        _ai_edit_counts.pop(k, None)
    key = (str(owner), today)
    async with _AI_EDIT_LOCKS[zlib.crc32(str(owner).encode()) % len(_AI_EDIT_LOCKS)]:
        try:
            used = await _metering.free_actions_today(owner, AI_EDIT_FREE_JOB_TYPE)
        except Exception as e:
            print(f"⚠️ AI edit count unavailable ({e}); using the in-memory count")
            used = None
        if used is None:
            used = _ai_edit_counts.get(key, 0)
        if used >= _cloud_config.AI_EDITS_FREE_PER_DAY:
            return _cloud_config.MANAGED_ANALYSIS_MINUTES
        _ai_edit_counts[key] = used + 1
        try:
            await _metering.record_free_action(owner, job_id or "ai_edit", AI_EDIT_FREE_JOB_TYPE)
        except Exception as e:
            print(f"⚠️ Could not record a free AI edit: {e}")
    return _cloud_config.EDITOR_ACTION_MINUTES


def _check_probe_rate(user_id):
    now = time.monotonic()
    times = _probe_times.setdefault(str(user_id), [])
    times[:] = [t for t in times if now - t < 3600]
    if len(times) >= PROBES_PER_HOUR:
        raise HTTPException(status_code=429,
                            detail="Too many requests this hour. Please slow down.")
    times.append(now)


def _prune_account_buckets():
    now = time.monotonic()
    for bucket in (_probe_times, _editor_action_times, _social_post_times, _analytics_times, _thumbnail_text_times):
        for key, times in list(bucket.items()):
            if not times or now - times[-1] >= 3600:
                bucket.pop(key, None)
    for key, stamp in list(_last_quota_email.items()):
        if now - stamp >= _QUOTA_EMAIL_COOLDOWN:
            _last_quota_email.pop(key, None)


def partial_offer(minutes_required: float, minutes_remaining: float) -> int:
    """Minutes of the source we can offer to clip instead of a 402, or 0.

    The offer is the caller's whole remaining balance, floored to full minutes
    (the reservation is in whole minutes), and only when it is both worth
    clipping (``PARTIAL_MIN_MINUTES``) and actually shorter than the source.
    """
    from cloud import config as _cfg  # plain constants; importable with billing off
    offer = int(math.floor(max(0.0, float(minutes_remaining or 0))))
    if offer < _cfg.PARTIAL_MIN_MINUTES or offer >= minutes_required:
        return 0
    return offer


def _parse_max_minutes(value):
    """``max_minutes`` of a submission as a positive finite number, or None
    when absent. "nan" passed ``float()`` and then broke ``math.floor`` (a
    500 after the checks); anything that is not a usable number is a 400."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise HTTPException(status_code=400, detail="max_minutes must be a number of minutes.")
    try:
        minutes = float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="max_minutes must be a number of minutes.")
    if not math.isfinite(minutes) or minutes < 0:
        raise HTTPException(status_code=400, detail="max_minutes must be a positive number of minutes.")
    # 0 has always meant "no cut" (the planner fell through to the whole video).
    return minutes or None


def plan_partial_minutes(minutes_required: int, minutes_remaining: float, max_minutes):
    """How many minutes to reserve for a source of ``minutes_required``.

    Returns ``(reserve, partial)``: ``partial`` is None for a normal whole-video
    job, or ``{"processed_minutes", "total_minutes"}`` when the caller asked
    (``max_minutes``) to clip only the first part. The slice is capped by the
    balance as well as by the request, so a client cannot name a bigger cut
    than it can pay for; when the slice would be too small the request falls
    through to the ordinary quota check (and its 402).
    """
    if max_minutes is None:
        return minutes_required, None
    try:
        asked = float(max_minutes)
    except (TypeError, ValueError):
        return minutes_required, None
    if not math.isfinite(asked):
        # Not a cut the caller can name: the whole-video path and its quota
        # check apply (the submit endpoint refuses it with a 400 earlier).
        return minutes_required, None
    from cloud import config as _cfg
    remaining = float(minutes_remaining or 0)
    remaining = remaining if math.isfinite(remaining) else 0.0
    cap = int(math.floor(min(asked, max(0.0, remaining))))
    if minutes_required <= cap or cap < _cfg.PARTIAL_MIN_MINUTES:
        return minutes_required, None
    return cap, {"processed_minutes": cap, "total_minutes": minutes_required}


def free_overflow(plan, minutes_required, minutes_remaining, max_minutes, processed_before):
    """What a free account gets for a source longer than its balance.

    Returns ``(grant, max_minutes)``:

    * ``grant`` is the whole (floored) balance when this is the account's first
      video and it fits ``FIRST_VIDEO_MAX_MINUTES``: the video is clipped whole
      and only the balance is charged, so it lands at zero.
    * otherwise ``max_minutes`` becomes the balance, so the job clips the first
      N minutes (``plan_partial_minutes``) instead of answering with the wall.

    Anything else (a paid plan, a source that fits, a client that already named
    its own cut) passes through untouched.
    """
    from cloud import config as _cfg
    remaining = max(0.0, float(minutes_remaining or 0))
    if plan != "free" or max_minutes is not None or minutes_required <= remaining:
        return None, max_minutes
    if (not processed_before and remaining >= 1
            and minutes_required <= _cfg.FIRST_VIDEO_MAX_MINUTES):
        return int(math.floor(remaining)), None
    return None, remaining


def plan_source_range(probed_minutes, source_range, *, exact_range=False):
    """Validate the dashboard's "clip only this part" range against the source.

    ``source_range`` is ``(start_s, end_s)`` (either may be None for "from the
    start" / "to the end"). Returns ``{"start_seconds", "end_seconds"}``, or
    None when no range was asked or it covers the whole video (then the job is
    an ordinary whole-video one). Raises 400 for a range shorter than
    ``MIN_RANGE_SECONDS`` or one that starts past the end.
    """
    if not source_range:
        return None
    start_raw, end_raw = source_range
    duration = max(0.0, float(probed_minutes) * 60.0)
    try:
        start = float(start_raw) if start_raw not in (None, "") else 0.0
        end = float(end_raw) if end_raw not in (None, "") else duration
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(status_code=400, detail="source_start / source_end must be seconds.")
    if not (math.isfinite(start) and math.isfinite(end)):
        raise HTTPException(status_code=400, detail="source_start / source_end must be seconds.")
    start = max(0.0, start)
    end = min(duration, end) if duration else end
    tolerance = 0.001 if exact_range else 1.0
    if start <= tolerance and (not duration or end >= duration - tolerance):
        return None
    minimum = 1 if exact_range else MIN_RANGE_SECONDS
    if end - start < minimum:
        detail = ("Pick at least 1 second of the video." if exact_range
                  else f"Pick at least {minimum} seconds of the video to clip.")
        raise HTTPException(status_code=400, detail=detail)
    return {"start_seconds": round(start, 3), "end_seconds": round(end, 3)}


def _apply_source_cut(env, partial):
    """Put a partial job's cut in the main.py env (MAX_SOURCE_MINUTES, and
    SOURCE_START_SECONDS for a chosen range), or clear it.

    A chosen range is cut to its exact length, not the rounded-down minutes it
    was billed: the user paid for "from 2:10 to 7:40", not for 5 minutes.
    """
    env.pop("SOURCE_START_SECONDS", None)
    if not partial or not partial.get("processed_minutes"):
        env.pop("MAX_SOURCE_MINUTES", None)
        return
    if partial.get("start_seconds") is not None and partial.get("end_seconds") is not None:
        start, end = float(partial["start_seconds"]), float(partial["end_seconds"])
        precision = 8 if env.get("CLIP_EXACT_RANGE") == "1" else 4
        env["MAX_SOURCE_MINUTES"] = f"{(end - start) / 60.0:.{precision}f}"
        if start > 0:
            env["SOURCE_START_SECONDS"] = f"{start:.3f}"
    else:
        env["MAX_SOURCE_MINUTES"] = str(partial["processed_minutes"])


def _discard_rejected_source(input_path, job_output_dir, upload_slot=None, upload_id=None):
    """Undo what /api/process wrote to disk for a job that was refused."""
    if input_path and os.path.exists(input_path):
        try:
            if upload_slot is not None and upload_id:
                os.replace(input_path, upload_slot["path"])
                upload_slot.pop("claimed_by", None)
                pending_uploads[upload_id] = upload_slot
            else:
                os.remove(input_path)
        except OSError as e:
            print(f"⚠️ Could not undo the stored source {os.path.basename(input_path)}: {type(e).__name__}: {e}")
    if job_output_dir:
        shutil.rmtree(job_output_dir, ignore_errors=True)
        _end_job_dir(os.path.basename(str(job_output_dir).rstrip(os.sep)))


def _parse_source_range(start, end):
    """``(start, end)`` from the request fields, or None when neither was sent."""
    if start in (None, "") and end in (None, ""):
        return None
    return (start, end)


# A stretch shorter than this cannot hold a few 15-60 s clips.
MIN_RANGE_SECONDS = 60

# URL probes made for the dashboard's cost line, reused by /api/process when
# the user submits the same link: (owner, url) -> (monotonic, minutes).
_probe_cache: dict = {}
_PROBE_CACHE_TTL = 15 * 60


def _cached_probe(owner_id, url):
    hit = _probe_cache.get((str(owner_id), url))
    if hit and time.monotonic() - hit[0] < _PROBE_CACHE_TTL:
        return hit[1]
    return None


def _store_probe(owner_id, url, minutes):
    now = time.monotonic()
    for k in [k for k, v in _probe_cache.items() if now - v[0] >= _PROBE_CACHE_TTL]:
        _probe_cache.pop(k, None)
    _probe_cache[(str(owner_id), url)] = (now, float(minutes))


def estimate_outcome(plan, source_minutes, remaining, processed_before):
    """What submitting a source of ``source_minutes`` would do, for the cost line.

    Mirrors reserve_process_minutes without reserving anything: ``outcome`` is
    ``whole`` (the balance covers it), ``first_video_free`` (a free account's
    first video, clipped whole past the balance), ``first_part`` (clipped to
    the first ``processed_minutes``) or ``needs_more`` (the quota wall).
    """
    cost = _cloud_config.billable_minutes(source_minutes) if _cloud_config else max(
        1, int(math.floor(float(source_minutes))))
    remaining = max(0.0, float(remaining or 0))
    out = {"source_minutes": round(float(source_minutes), 2),
           "source_seconds": round(float(source_minutes) * 60, 3), "cost_minutes": cost,
           "remaining": round(remaining, 1), "plan": plan}
    if cost <= remaining:
        return {**out, "outcome": "whole"}
    grant, max_minutes = free_overflow(plan, cost, remaining, None, processed_before)
    if grant is not None:
        return {**out, "outcome": "first_video_free", "cost_minutes": grant}
    if max_minutes is not None:
        reserve, partial = plan_partial_minutes(cost, remaining, max_minutes)
        if partial:
            return {**out, "outcome": "first_part", "cost_minutes": reserve,
                    "processed_minutes": partial["processed_minutes"]}
    return {**out, "outcome": "needs_more", "partial_minutes": partial_offer(cost, remaining)}


async def reserve_process_minutes(request, url, input_path, job_id, max_minutes=None,
                                  source_range=None, exact_range=False):
    """Meter a managed /api/process request.

    Returns (user_id, priority, reservation_id, plan, partial).

    ``partial`` is None unless the caller asked (``max_minutes``) to clip only
    the first part of a source its balance cannot cover whole; then it is the
    ``plan_partial_minutes`` dict and only that many minutes are reserved.
    ``source_range`` (``(start_s, end_s)`` from the dashboard's range picker)
    clips only that stretch: it is billed alone and comes back as a partial
    with ``start_seconds`` and ``chosen``.

    BYOK / self-host requests don't consume minutes (priority 2, no reservation).
    For a managed (entitled, no BYOK header) request this probes the input
    duration, enforces the per-user concurrent-job limit, and reserves minutes —
    raising 402 (quota) or 429 (too many jobs) as needed.

    NOTE: in cloud mode ``resolve_gemini`` ignores ``X-Gemini-Key`` (paid-only,
    no BYOK), so we must NOT skip metering just because that header is present —
    otherwise a client could send a dummy header and run unlimited managed jobs
    on the operator's key for free. Only skip metering when billing is off.
    """
    if not BILLING_ENABLED:
        partial = None
        if source_range:
            if url:
                probe = await _probe_youtube_quality(url)
                request.state.source_probe = probe
                duration = float(probe.get("duration") or 0)
            else:
                duration = await asyncio.to_thread(_media_duration_seconds, input_path)
            if not math.isfinite(duration) or duration <= 0:
                raise HTTPException(status_code=400, detail="Could not determine the duration for this range.")
            chosen = plan_source_range(duration / 60, source_range, exact_range=exact_range)
            if chosen:
                minutes = (chosen["end_seconds"] - chosen["start_seconds"]) / 60
                partial = {"processed_minutes": minutes if exact_range else round(minutes, 2),
                           "total_minutes": round(duration / 60, 2),
                           **chosen, "chosen": True}
        return None, 2, None, None, partial
    user = await _user_from_request(request)
    if not managed_keys.has_active_entitlement(user):
        return None, 2, None, None, None  # shouldn't happen (resolve_gemini would have 402'd)

    priority = _cloud_config.PLAN_PRIORITY.get(user.plan, 1)

    # Per-user simultaneous job cap. Submissions still between this check and
    # their entry in `jobs` (probe, reservation, quality gate) count too, or a
    # burst of parallel requests would all pass it.
    limit = _cloud_config.PLAN_JOB_LIMIT.get(user.plan, 2)
    active = sum(1 for j in list(jobs.values())
                 if j.get('user_id') == user.id and j.get('status') in ('queued', 'processing'))
    active += _submissions_in_flight(user.id)
    if active >= limit:
        raise HTTPException(status_code=429,
                            detail="You already have the maximum number of jobs running. Please wait.")
    _begin_submission(job_id, user.id)
    try:
        return await _reserve_after_job_limit(request, user, url, input_path, job_id,
                                              max_minutes, source_range, priority,
                                              exact_range=exact_range)
    except BaseException:
        _end_submission(job_id)
        raise


# job_id -> (owner id, monotonic start) for /api/process submissions that
# passed the job-limit check and are not in `jobs` yet. Entries end when the
# job is registered or refused; the age cap only covers a request that died
# without either.
_submissions: dict = {}
_SUBMISSION_MAX_AGE = 600


def _begin_submission(job_id, owner_id):
    _submissions[str(job_id)] = (str(owner_id), time.monotonic())


def _end_submission(job_id):
    _submissions.pop(str(job_id), None)


# job_id -> monotonic start for /api/process requests that created their job
# dir and are not in `jobs` yet. The source can take minutes to stream in, and
# the disk sweeps run meanwhile: a size cap over its limit deleted the half-
# written upload and the empty dir under the request. Entries end when the job
# is registered or refused; the age cap only covers a request that died.
_dirs_in_flight: dict = {}
_DIR_IN_FLIGHT_MAX_AGE = 3 * 3600


def _begin_job_dir(job_id):
    _dirs_in_flight[str(job_id)] = time.monotonic()


def _end_job_dir(job_id):
    _dirs_in_flight.pop(str(job_id), None)


def _job_dir_in_flight(job_id) -> bool:
    started = _dirs_in_flight.get(str(job_id))
    if started is None:
        return False
    if time.monotonic() - started > _DIR_IN_FLIGHT_MAX_AGE:
        _dirs_in_flight.pop(str(job_id), None)
        return False
    return True


def _submissions_in_flight(owner_id) -> int:
    now = time.monotonic()
    for k in [k for k, (_, t) in _submissions.items() if now - t > _SUBMISSION_MAX_AGE]:
        _submissions.pop(k, None)
    return sum(1 for o, _ in _submissions.values() if o == str(owner_id))


async def _reserve_after_job_limit(request, user, url, input_path, job_id, max_minutes,
                                   source_range, priority, *, exact_range=False):
    """The rest of reserve_process_minutes, once the job limit admitted it."""

    # Out of minutes -> 402 before probing. The probe is a real yt-dlp metadata
    # fetch through the download proxies, and every job costs at least one
    # minute, so a user at zero can be turned away without spending bandwidth on
    # a duration we are about to reject anyway (4 of 12 submissions in the
    # 21-aug-2026 sample were quota 402s that had already paid for their probe).
    balance = await _metering.get_balance(user.id)
    if balance["remaining"] < 1:
        _maybe_send_quota_email(user)
        raise payment_required(
            "quota_exceeded", "The user is out of OpenShorts processing minutes for this period.",
            minutes_required=1, minutes_remaining=balance["remaining"], partial_minutes=0)

    # Free queue lane, then the brake: before the probe, the reservation and
    # the first-video grant, so a refused submission spends none of them.
    priority = _assign_queue_lane(request, user, balance, priority)

    # The dashboard's cost line probed this URL a moment ago (/api/process/
    # estimate): reuse it rather than fetching the same metadata twice.
    cached = _cached_probe(user.id, url) if url else None
    # Probe rate limit: probing costs a (cheap) proxied metadata call. The
    # 20-minute monthly quota is the real bound on free usage; there is no daily
    # job cap.
    if cached is None:
        _check_probe_rate(user.id)

    # Probe input duration (blocking → run in a thread). When today's paid
    # traffic is over budget, the probe (and below, the job itself) runs
    # without the per-GB proxy: statics or nothing.
    paid_allowed = not await _paid_proxy_budget_exceeded()
    # process_endpoint drops PROXY_URL from the job env when this is False.
    request.state.paid_allowed = paid_allowed
    loop = asyncio.get_event_loop()
    try:
        if cached is not None:
            minutes = cached
        elif url:
            minutes = await _metering.run_probe(url, allow_paid=paid_allowed)
        else:
            minutes = await loop.run_in_executor(None, _metering.probe_file_minutes, input_path)
    except Exception as e:
        from yt_clients import LiveStreamOnAir, NotASingleVideo
        if isinstance(e, LiveStreamOnAir):
            raise HTTPException(status_code=400, detail=str(e))
        if isinstance(e, NotASingleVideo):
            raise HTTPException(status_code=400, detail=(
                f"{e} Paste the link of one video (youtube.com/watch?v=... "
                "or youtu.be/...)."))
        raise HTTPException(status_code=400,
                            detail="Could not determine the video duration. Try a different source.")
    finally:
        # A probe that had to reach the paid proxy leaves an event behind;
        # record it (DB row + Telegram) whether or not the probe succeeded.
        try:
            from cloud import proxy_ledger as _pl
            await _pl.drain_probe_events()
        except Exception:
            pass
    probed = float(minutes)
    # Billed in whole minutes rounded DOWN (a 4.6-min video costs 4); the
    # download's safety cap below still covers the whole file, rounded up.
    minutes = _cloud_config.billable_minutes(probed)
    whole_cap = max(1, math.ceil(probed))
    # The probe already learned whether this video is bot-checked on every
    # static IP; the download skips those attempts then (DOWNLOAD_SKIP_STATICS).
    request.state.skip_statics = bool(url) and _metering.pop_statics_bot_checked(url)

    # A stretch picked in the dashboard: only that part is billed and cut.
    chosen = plan_source_range(probed, source_range, exact_range=exact_range)
    if chosen is not None:
        chosen_minutes = _cloud_config.billable_minutes(
            (chosen["end_seconds"] - chosen["start_seconds"]) / 60.0)
        try:
            reservation_id = await _metering.reserve_minutes(user.id, chosen_minutes, job_id)
        except _metering.QuotaExceeded as e:
            _maybe_send_quota_email(user)
            raise payment_required(
                "quota_exceeded",
                f"This part of the video needs {e.required:g} minutes and the user has "
                f"{float(e.remaining):.1f} left.",
                minutes_required=e.required, minutes_remaining=e.remaining, partial_minutes=0)
        request.state.reserved_minutes = chosen_minutes
        request.state.first_video = False
        partial = {"processed_minutes": chosen_minutes, "total_minutes": minutes,
                   "start_seconds": chosen["start_seconds"],
                   "end_seconds": chosen["end_seconds"], "chosen": True}
        return user.id, priority, reservation_id, user.plan, partial

    # Free account past its balance: the first video (up to
    # FIRST_VIDEO_MAX_MINUTES) is clipped whole for the balance; any other is
    # clipped to the first N minutes. Neither sees the wall.
    grant = None
    ip_hash = ""
    if balance.get("plan") == "free" and minutes > balance["remaining"] and max_minutes is None:
        processed_before = await _metering.has_processed_before(user.id)
        if not processed_before:
            # One whole first video per network (FIRST_VIDEO_IP_WINDOW_DAYS),
            # so a stack of Google accounts from one IP gets one, not many.
            ip_hash = _metering.ip_fingerprint(request.client.host if request.client else "")
            if await _metering.ip_had_first_video(ip_hash):
                processed_before = True
        grant, max_minutes = free_overflow("free", minutes, balance["remaining"],
                                           max_minutes, processed_before)

    # A source longer than the balance can be clipped in part instead of
    # refused: the wall offers "the first N minutes" (``partial_minutes`` in
    # the 402 below) and the client resubmits with ``max_minutes``.
    if grant is not None:
        reserve, partial = grant, None
    else:
        reserve, partial = plan_partial_minutes(minutes, balance["remaining"], max_minutes)
    try:
        reservation_id = await _metering.reserve_minutes(user.id, reserve, job_id)
        # Read by process_endpoint for the download's safety cut
        # (SOURCE_CAP_MINUTES); kept off the return tuple on purpose. A video
        # processed whole (granted first video included) is capped at its
        # probed length rounded up, not at the rounded-down minutes it costs.
        request.state.reserved_minutes = whole_cap if (grant is not None or partial is None) else reserve
        request.state.first_video = grant is not None
        if grant is not None:
            try:
                await _metering.record_first_video(ip_hash, job_id)
            except Exception as e:  # the grant stands; only the IP memory is lost
                print(f"⚠️  Could not record first-video grant: {e}")
    except _metering.QuotaExceeded as e:
        _maybe_send_quota_email(user)
        raise payment_required(
            "quota_exceeded",
            f"This video needs {e.required:g} minutes and the user has {float(e.remaining):.1f} left.",
            minutes_required=e.required, minutes_remaining=e.remaining,
            partial_minutes=partial_offer(e.required, e.remaining))

    return user.id, priority, reservation_id, user.plan, partial


FREE_QUEUE_FULL_MESSAGE = ("The free queue is full right now. Come back later, "
                           "or skip the line with a plan.")


def free_queue_full_error() -> HTTPException:
    """The brake's refusal: the 402 pattern (``upgrade_url`` in the body and
    in the message) so the dashboard opens its plan wall and an agent can hand
    the link over. It names no country or region."""
    return payment_required("free_queue_full", FREE_QUEUE_FULL_MESSAGE, retry_later=True)


def _slow_lane_of(request, user, balance) -> bool:
    """Whether a submission of this account from this client joins the slow
    lane: a free-plan account with no top-up credit from a slow-lane country,
    with the mode on."""
    if not _saturation_on() or user.plan != "free":
        return False
    if float(balance.get("topup_remaining") or 0) > 0:
        return False
    country = _queue_mode.request_country(
        request.headers, request.client.host if request.client else None)
    return _queue_mode.lane_for(user.plan, country) == _queue_mode.SLOW


def _assign_queue_lane(request, user, balance, priority) -> int:
    """The lane of a new managed job (``request.state.queue_lane``) and its
    queue priority. Slow only for a free-plan account with no top-up credit
    whose request comes from a slow-lane country (its address in the local
    country database, ``cloud/geoip.py``). While the slow lane's brake is on, such
    a submission is refused here (``free_queue_full``).

    With the mode on, a free-plan account with top-up credit has paid: its
    job queues with the paid plans (``request.state.queue_topup``, kept in the
    manifest), so neither the newest-first order nor the expiry of starved
    free jobs, which only exist below the paid priorities, can reach it."""
    request.state.queue_lane = _queue_mode.NORMAL
    request.state.queue_topup = False
    if not _saturation_on() or user.plan != "free":
        return priority
    if float(balance.get("topup_remaining") or 0) > 0:
        request.state.queue_topup = True
        return min(priority, _queue_mode.PAID_PRIORITY)
    if not _slow_lane_of(request, user, balance):
        return priority
    lane = _queue_mode.SLOW
    if _queue_mode.brake_active():
        _queue_mode.note_rejected()
        # Who was refused, by account prefix only (no address, no country):
        # enough to audit refusals against plans and top-ups.
        print(f"[queue-full] refused {str(user.id).replace('-', '')[:8]}")
        try:
            from cloud import analytics as _an
            _an.track("FreeQueueFull", user_id=user.id, via_api=request_uses_api_key(request))
        except Exception:
            pass
        raise free_queue_full_error()
    request.state.queue_lane = lane
    return _queue_mode.priority_for(priority, lane)


async def reserve_managed_action(request, minutes, job_id, job_type):
    """Reserve quota for a synchronous managed action (e.g. thumbnail image gen).

    Returns a reservation_id to commit/release around the work, or None for
    BYOK / self-host. Raises 402 when the user is out of minutes.
    """
    if not BILLING_ENABLED:
        return None
    if minutes <= 0:
        # Free action (captions, and every editor action on an existing clip:
        # EDITOR_ACTION_MINUTES). Skip the ledger entirely rather than writing
        # a 0-minute row on every call; the endpoint's own entitlement gate and
        # the per-user hourly cap below are what bound it.
        _check_editor_rate(await _owner_id(request))
        return None
    user = await _user_from_request(request)
    if not managed_keys.has_active_entitlement(user):
        return None  # BYOK header path (self-host) — not metered
    try:
        return await _metering.reserve_minutes(user.id, minutes, job_id, job_type)
    except _metering.QuotaExceeded as e:
        _maybe_send_quota_email(user)
        raise payment_required(
            "quota_exceeded",
            f"This needs {e.required:g} minutes and the user has {float(e.remaining):.1f} left.",
            minutes_required=e.required, minutes_remaining=e.remaining)


async def require_managed_entitlement(request):
    """Gate a managed compute endpoint that doesn't resolve a Gemini key itself.

    Some endpoints (subtitle/hook FFmpeg re-encodes, render proxy, the thumbnail
    upload that kicks off a YouTube download + Whisper) do expensive server work
    without ever calling ``resolve_gemini``, so nothing was stopping an anonymous
    or non-entitled caller from driving unbounded compute in cloud mode. In cloud
    mode this rejects them with 402; it's a no-op for self-host (BILLING off).
    """
    if not BILLING_ENABLED:
        return None
    user = await _user_from_request(request)
    if not managed_keys.has_active_entitlement(user):
        raise gemini_missing_error()
    return user


async def _owner_id(request):
    """The authenticated cloud user's id to stamp on a new job/session, or None
    for self-host / BYOK / anonymous (BILLING off → nothing to scope)."""
    if not BILLING_ENABLED:
        return None
    user = await _user_from_request(request)
    return user.id if user else None


async def _assert_job_owner(request, record):
    """Cloud multi-tenant guard: reject unless the caller owns this in-memory
    job/session record.

    No-op for self-host (BILLING off; BYOK jobs never set ``user_id``). On
    cloud a record with no owner stamped is resolved through ``.owner`` / the
    Project row, and refused when neither names one. Returns 404 rather than 403 so
    a non-owner can't even confirm the id exists. UUID ids already make these
    stores hard to enumerate; this closes the gap for a shared/leaked id.
    """
    if not BILLING_ENABLED:
        return
    owner = record.get("user_id") if isinstance(record, dict) else None
    if owner is None:
        # On cloud every job and session is made by a signed-in user, so a
        # record with no owner is legacy or an anomaly (a manifest resumed
        # without user_id, a restore that lost it): anyone who learned its id
        # read its status and could edit or post it. Its owner is looked up
        # where /videos looks (.owner, the Project row); with none, nobody
        # gets it.
        job_dir = record.get("output_dir") if isinstance(record, dict) else None
        job_id = os.path.basename(str(job_dir).rstrip(os.sep)) if job_dir else None
        if not job_id:
            # A job record without output_dir: its id is its key in `jobs`.
            job_id = next((key for key, value in list(jobs.items()) if value is record), None)
        found = await _media_owner("videos", job_id) if job_id else None
        if found is None:
            raise HTTPException(status_code=404, detail="Not found")
        owner = found
    # Compare as strings: live jobs store a uuid.UUID, but jobs recovered from
    # the .owner sidecar store its string form — UUID != str is always True.
    if await _owner_id_from_request(request) != str(owner):
        raise HTTPException(status_code=404, detail="Not found")


# Who the caller of a GET is, remembered per credential for the owner check
# alone, with a cap on how many of those lookups hold a pool connection at once
# (cloud/owner_cache.py). A ban, a revoked key or an erased account forgets it.
from cloud import owner_cache as _owner_cache
from cloud import scopes as _scopes


async def _owner_id_from_request(request):
    credential = (request.headers.get("Authorization", "")
                  + "\n" + request.headers.get("X-API-Key", ""))
    if request.method != "GET" or not credential.strip():
        user = await _user_from_request(request)
        return str(user.id) if user is not None else None
    # A scoped (OAuth) token passes its scope check only on the full lookup.
    # Remembered from a route its scope covers, its owner id answered routes
    # outside it from the cache, the check skipped. The routes outside the MCP
    # scope keep their own entries, filled only by a lookup that passed there.
    if BILLING_ENABLED and not _scopes.allows(_scopes.MCP_SCOPE, request.method, request.url.path):
        credential += "\nfull"
    try:
        return await _owner_cache.owner_id(credential,
                                           lambda: _user_from_request(request))
    except _owner_cache.Busy:
        raise HTTPException(status_code=503, detail="Busy, retry shortly.",
                            headers={"Retry-After": "3"})

# Application State
# PriorityQueue holds (priority, key, job_id). Lower priority dispatches first:
# pro=0, starter/creator=1, free/BYOK/anonymous/self-host=2, and the free slow
# lane 3 (cloud/queue_mode.py, off unless configured). The key orders a
# priority: the job's submission time (``submitted_at``, which travels in the
# resume manifest, so a job enqueued again after a deploy keeps its place),
# or minus that time in a free lane that serves its newest job first. With
# BILLING disabled every job enqueues at priority 2 → plain FIFO as before.
job_queue = asyncio.PriorityQueue()
_job_seq = itertools.count()  # kept for callers that reset it; keys are times now
jobs: Dict[str, Dict] = {}
thumbnail_sessions: Dict[str, Dict] = {}
# Semester to limit concurrency to MAX_CONCURRENT_JOBS
concurrency_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)


# Queue position + ETA for /api/status. ``_admitting`` holds jobs already taken
# off the queue that wait for a free slot / GPU room: they go before anything
# still queued. Durations are a rolling sample of this instance's finished jobs.
_admitting: set = set()
_recent_job_seconds: list = []
DEFAULT_JOB_SECONDS = 240


def _record_job_duration(seconds):
    if seconds and seconds > 0:
        _recent_job_seconds.append(float(seconds))
        del _recent_job_seconds[:-30]


def queue_estimate(ahead: int, running: int, slots: int, typical_seconds: float) -> int:
    """Seconds until a job with ``ahead`` jobs in front of it starts.

    With a slot free it starts right away (a few seconds of admission);
    otherwise each full round of ``slots`` jobs ahead costs about one typical
    job, since the running ones are on average half done.
    """
    slots = max(1, int(slots))
    free = max(0, slots - int(running))
    if ahead < free:
        return 15
    waiting = ahead - free + 1
    rounds = waiting / slots
    return int(max(30, round(typical_seconds * (0.5 + rounds - 1 / slots))))


# Every change this module makes to the heap bumps this, so /api/status (polled
# every 2 s by each open tab) ranks a queue of thousands once per change, not
# once per poll.
_queue_version = 0
_rank_cache = {"key": None, "rank": {}}


def _queue_changed():
    global _queue_version
    _queue_version += 1


def _queue_ranks() -> dict:
    """``{job_id: (index, priority)}`` of the queued entries in dispatch order.
    Cached on the heap's identity, version and size, and for one second at
    most (a status flip nobody announced)."""
    heap = job_queue._queue
    key = (id(job_queue), _queue_version, len(heap), int(time.monotonic()))
    if _rank_cache["key"] != key:
        rank, i = {}, 0
        for prio, _k, jid in sorted(heap):
            if jid in rank or (jobs.get(jid) or {}).get('status') != 'queued':
                continue
            rank[jid] = (i, prio)
            i += 1
        _rank_cache.update(key=key, rank=rank)
    return _rank_cache["rank"]


def _overtakable(priority) -> bool:
    """Whether jobs that arrive later can still go in front of this one beyond
    paid plans: a free lane serving its newest first, or the slow lane (the
    normal lane goes before it). Its ETA is then a minimum, not an estimate."""
    if not _saturation_on() or priority is None or priority < _queue_mode.FREE_PRIORITY:
        return False
    lane = _queue_mode.lane_of_priority(priority)
    return lane == _queue_mode.SLOW or _queue_mode.recent_first(lane)


def queue_snapshot(job_id):
    """``{position, ahead, eta_seconds, eta_is_minimum}`` for a queued job,
    else None. Position is in the real dispatch order (lanes and newest-first
    included); ``eta_is_minimum`` says later arrivals can still pass it."""
    job = jobs.get(job_id) or {}
    if job.get('status') != 'queued':
        return None
    try:
        ranks = _queue_ranks()
    except Exception:
        ranks = {}
    prio = None
    if job_id in _admitting:
        ahead = len([j for j in _admitting if j != job_id])
    elif job_id in ranks:
        idx, prio = ranks[job_id]
        ahead = len(_admitting) + idx
    else:
        return None
    sample = sorted(_recent_job_seconds)
    typical = sample[len(sample) // 2] if sample else DEFAULT_JOB_SECONDS
    return {
        "position": ahead + 1,
        "ahead": ahead,
        "eta_seconds": queue_estimate(ahead, len(_running_jobs), MAX_CONCURRENT_JOBS, typical),
        "eta_is_minimum": _overtakable(prio),
    }


_last_arrival = 0.0


def _arrival_now() -> float:
    """Now, strictly after the last arrival handed out (equal keys would fall
    back to comparing job ids)."""
    global _last_arrival
    _last_arrival = max(time.time(), _last_arrival + 1e-6)
    return _last_arrival


def _job_arrival(job_id) -> float:
    """When the job was submitted (stamped on its record the first time)."""
    job = jobs.get(job_id)
    if job is None:
        return _arrival_now()
    t = job.get('submitted_at')
    if t is None:
        t = job['submitted_at'] = _arrival_now()
    return float(t)


def _job_last_run(job) -> float:
    """When the job last started running (here, or before a resume), or 0."""
    return float((job or {}).get('last_run') or (job or {}).get('run_started') or 0)


def _entry_key(priority, job_id, old_key=None) -> float:
    """Heap key of ``job_id`` at ``priority``. FIFO: its submission time.
    Newest first: minus the later of its submission and its last run, so a
    video cut by a drain or auto-retried counts as recent there and is not
    left at the back behind every newer arrival. Without a record the old
    key's time stands (``abs``: keys are signed times)."""
    job = jobs.get(job_id)
    if job is not None:
        sub, last = _job_arrival(job_id), _job_last_run(job)
    elif old_key is not None:
        sub = last = abs(float(old_key))
    else:
        sub = last = _arrival_now()
    if (_saturation_on() and priority >= _queue_mode.FREE_PRIORITY
            and _queue_mode.recent_first(_queue_mode.lane_of_priority(priority))):
        return -max(sub, last)
    return sub


def _enqueue_job(job_id: str, priority: int = 2):
    # Queued again (a retry, a clip replacement): an earlier cancel is over.
    job = jobs.get(job_id)
    if job is not None:
        job.pop('cancelled', None)
        job.pop('cancel_requested', None)
    # A slow-lane job folds into the normal lane while the slow lane is off.
    priority = _queue_mode.effective_priority(priority)
    job_queue.put_nowait((priority, _entry_key(priority, job_id), job_id))
    _queue_changed()


def _fold_slow_lane() -> int:
    """With the slow lane switched off (kill switch, empty country list), the
    jobs already in it join the normal lane by their submission time, live.
    Loop thread only; their manifests keep their lane, and enqueueing folds
    them again (``_enqueue_job``). Returns how many moved."""
    if _queue_mode.slow_lane_on():
        return 0
    heap = job_queue._queue
    moved = 0
    for i, (prio, key, jid) in enumerate(heap):
        if prio >= _queue_mode.SLOW_PRIORITY:
            heap[i] = (_queue_mode.FREE_PRIORITY,
                       _entry_key(_queue_mode.FREE_PRIORITY, jid, key), jid)
            moved += 1
    if moved:
        heapq.heapify(heap)
        _queue_changed()
        print(f"🚦 Slow lane off: {moved} job(s) moved to the normal free lane.")
    return moved


# --- The backlog follows the slow lane -----------------------------------------
# A lane is decided at submit, from the request. A job enqueued again from its
# manifest was submitted to an earlier instance, maybe before the slow lane
# existed or under another country list: it sits in the normal lane whatever
# its owner's country, and takes the spare capacity that lane gets from the
# people the list does not cover. Once per job and per boot, such a job is
# checked against the list with the country of its owner's last recorded
# request (``cloud/evidence.py``); unknown = it stays where it is.
_BOOTED_AT = time.time()
_lane_rechecked: set = set()


async def _owner_countries(owner_ids) -> dict:
    """``{owner_id: country code or ""}`` from each owner's last recorded
    address, looked up in the local country database (one batch, no call)."""
    from cloud import evidence as _evidence
    ips = await _evidence.last_ips(owner_ids)
    return {u: _queue_mode.request_country({}, ip) for u, ip in ips.items()}


def _rewrite_manifest_lanes(job_ids, running: set) -> set:
    """Worker thread: the manifests of ``job_ids`` that nobody runs move to
    the slow lane, so the next instance enqueues them there."""
    rewritten = set()
    for name in job_ids:
        m = _read_manifest(name)
        if (not m or name in running or _manifest_busy_elsewhere(m)
                or m.get("stage") == "delivering"):
            continue
        try:
            if int(m.get("priority", _queue_mode.FREE_PRIORITY)) != _queue_mode.FREE_PRIORITY:
                continue  # raised by a payment meanwhile: the payment wins
        except (TypeError, ValueError):
            continue
        if name in _running_jobs or name in _delivering_jobs:
            continue
        m["priority"] = _queue_mode.SLOW_PRIORITY
        m["lane"] = _queue_mode.SLOW
        try:
            write_json_atomic(_manifest_path(name), m)
            rewritten.add(name)
        except Exception as e:
            print(f"⚠️ Could not move the manifest of {name} to the slow lane: {e}")
    return rewritten


async def _move_backlog_to_slow_lane() -> int:
    """Queued free jobs of the normal lane that this instance did not take at
    submit go to the slow lane when their owner's country is on the list.
    Paid and top-up jobs sit above the free priority and are never looked at;
    a job only ever moves down here once, and paying moves it up as usual.
    Returns how many moved."""
    if not _saturation_on() or not _queue_mode.slow_lane_on() or _draining:
        return 0
    heap = job_queue._queue
    _lane_rechecked.intersection_update({e[2] for e in heap})
    cand = {}
    for prio, _key, jid in heap:
        if prio != _queue_mode.FREE_PRIORITY or jid in _lane_rechecked:
            continue
        job = jobs.get(jid)
        if not job or job.get('status') != 'queued' or job.get('user_id') is None:
            continue
        if float(job.get('submitted_at') or 0) >= _BOOTED_AT:
            continue  # submitted here: its lane was decided from its request
        cand[jid] = str(job['user_id'])
    if not cand:
        return 0
    try:
        countries = await _owner_countries(set(cand.values()))
    except Exception as e:
        print(f"⚠️ Country lookup for the queued backlog failed, lanes kept: {type(e).__name__}")
        return 0
    _lane_rechecked.update(cand)
    slow = {jid for jid, owner in cand.items()
            if _queue_mode.lane_for("free", countries.get(owner)) == _queue_mode.SLOW}
    moved = []
    for i, (prio, key, jid) in enumerate(heap):
        if (jid in slow and prio == _queue_mode.FREE_PRIORITY
                and (jobs.get(jid) or {}).get('status') == 'queued'):
            heap[i] = (_queue_mode.SLOW_PRIORITY,
                       _entry_key(_queue_mode.SLOW_PRIORITY, jid, key), jid)
            jobs[jid]['lane'] = _queue_mode.SLOW
            moved.append(jid)
    if not moved:
        return 0
    heapq.heapify(heap)
    _queue_changed()
    await asyncio.to_thread(_rewrite_manifest_lanes, moved, set(_running_jobs))
    print(f"🚦 Moved {len(moved)} waiting free job(s) of the backlog to the slow lane.")
    return len(moved)


def _rekey_lanes(lanes=None):
    """Re-sort the free lanes after their order changed (newest first on or
    off): each entry's key is its arrival time with the sign of its lane's
    mode. The queue's size and waiters do not change. Loop thread only."""
    heap = job_queue._queue
    changed = False
    for i, (prio, key, jid) in enumerate(heap):
        if prio < _queue_mode.FREE_PRIORITY:
            continue
        if lanes is not None and _queue_mode.lane_of_priority(prio) not in lanes:
            continue
        new = _entry_key(prio, jid, key)
        if new != key:
            heap[i] = (prio, new, jid)
            changed = True
    if changed:
        heapq.heapify(heap)
        _queue_changed()
    return changed


_queue_mode.register_on_change(_rekey_lanes)


# --- Paying moves a waiting video up (billing webhook -> here) ---------------
# The priority is decided at enqueue, so a free user who paid while their video
# waited kept waiting behind every paid job. ``reprioritize_user_jobs`` re-keys
# their queued entries and their resume manifests; running jobs are left alone.
#
# Whatever reads or rewrites manifests here runs in a worker thread
# (``asyncio.to_thread``): with thousands of job dirs that is a lot of open() +
# json.load, and the API and its health check share this event loop. The heap
# itself is only ever touched on the loop thread.
def _raise_queued(new_priority_for) -> list:
    """Re-key queued entries in place. ``new_priority_for(job_id, priority)``
    returns the priority the entry should have, or None; an entry only ever
    moves up. Each entry keeps its arrival time, so inside its new priority a
    job keeps its arrival order (keyed the way that priority orders: a job
    leaving the slow lane while the normal one serves newest first takes that
    order). The queue's size and waiters do not change, so editing the heap
    and re-heapifying is all it takes. Returns the job ids moved.
    Loop thread only."""
    heap = job_queue._queue
    moved = []
    for i, (prio, key, jid) in enumerate(heap):
        new = new_priority_for(jid, prio)
        if new is not None and int(new) < prio:
            heap[i] = (int(new), _entry_key(int(new), jid, key), jid)
            moved.append(jid)
    if moved:
        heapq.heapify(heap)
        _queue_changed()
    return moved


def _manifest_names() -> list:
    """Job dirs holding a resume manifest. OUTPUT_DIR also has loose files (the
    instance marker, the queue watch state and lock, lock files): skip them
    instead of reading ``<file>/.resume.json``."""
    try:
        entries = os.listdir(OUTPUT_DIR)
    except FileNotFoundError:
        return []
    return [n for n in entries
            if not n.startswith(".") and os.path.isfile(_manifest_path(n))]


# Changes whenever some instance raises manifest priorities, so the other one
# reads the manifests of its queue only then (``_follow_manifest_priorities``).
_PRIORITY_GEN_FILE = ".priority_gen"
_UNSEEN = object()
_seen_priority_gen = _UNSEEN


def _priority_generation():
    try:
        with open(os.path.join(OUTPUT_DIR, _PRIORITY_GEN_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _bump_priority_generation():
    try:
        write_json_atomic(os.path.join(OUTPUT_DIR, _PRIORITY_GEN_FILE), uuid.uuid4().hex)
    except Exception as e:
        print(f"⚠️ Could not stamp the priority generation: {e}")


def _rewrite_manifest_priorities(want: dict, running: set, raised_at: float) -> set:
    """Worker thread: raise the manifests of ``want``'s owners that nobody
    runs (``running`` is a copy of ``_running_jobs``). Returns the job ids."""
    rewritten = set()
    for name in _manifest_names():
        m = _read_manifest(name)
        uid = str((m or {}).get("user_id"))
        if (not m or uid not in want or name in running
                or _manifest_busy_elsewhere(m) or m.get("stage") == "delivering"):
            continue  # a delivering job is past the queue; its stamps win
        if int(m.get("priority", 2)) <= want[uid]:
            continue
        if name in _running_jobs or name in _delivering_jobs:
            continue  # dispatched since the copy was taken: its heartbeat wins
        m["priority"] = want[uid]
        m["raised_at"] = raised_at
        try:
            write_json_atomic(_manifest_path(name), m)
            rewritten.add(name)
        except Exception as e:
            print(f"⚠️ Could not reprioritize manifest for {name}: {e}")
    if rewritten:
        _bump_priority_generation()
    return rewritten


async def reprioritize_user_jobs(user_id, priority) -> int:
    """Move every job of ``user_id`` that is still waiting up to ``priority``.

    In this instance's queue and in every resume manifest on the shared disk
    that nobody is running, so the job keeps the new priority when the other
    instance of a deploy (or the next one) enqueues it from its manifest; the
    other instance's own queue follows its manifests (``_follow_manifest_priorities``).
    Running jobs and their manifests are not touched. Returns how many jobs moved.
    """
    return await _raise_users_jobs({str(user_id): int(priority)})


async def _raise_users_jobs(priority_by_user: dict) -> int:
    """``reprioritize_user_jobs`` for many owners at once: one pass over the
    heap (here, on the loop) and one over the manifests (in a thread)."""
    want = {str(u): int(p) for u, p in priority_by_user.items()}
    if not want:
        return 0
    owner = {jid: str(j.get('user_id')) for jid, j in list(jobs.items())
             if str(j.get('user_id')) in want}
    moved = _raise_queued(lambda jid, _p: want[owner[jid]] if jid in owner else None)
    raised_at = time.time()
    for jid in moved:
        job = jobs.get(jid) or {}
        # The queue watch measures a paid wait from here, not from submission.
        job['raised_at'] = raised_at
        logs = job.get('logs')
        if logs is not None:
            logs.append("⚡ Your plan moved this video up the line.")
    rewritten = await asyncio.to_thread(
        _rewrite_manifest_priorities, want, set(_running_jobs), raised_at)
    n = len(set(moved) | rewritten)
    if n:
        print(f"⚡ Moved {n} waiting job(s) of {len(want)} paying user(s) up the line.")
    return n


# Jobs enqueued again from a manifest (startup, resume scan) whose owner's plan
# has not been looked up yet: the manifest holds the priority of the plan at
# submit, and the owner may have paid since (while it waited, or while it ran
# and a deploy's drain cut it).
_owner_plan_pending: set = set()


async def _owner_live_plans(owner_ids) -> dict:
    """``{owner_id: plan}`` of the owners on a live paid plan (one batch)."""
    return await _metering.live_plans(owner_ids)


async def _raise_to_owner_plans(job_ids=None) -> int:
    """Give each re-enqueued job the better of its manifest's priority and the
    one its owner's plan has NOW. ``job_ids`` defaults to (and drains)
    ``_owner_plan_pending``. One lookup for all the owners; if it fails the
    jobs keep their manifest's priority."""
    if job_ids is None:
        job_ids = set(_owner_plan_pending)
        _owner_plan_pending.difference_update(job_ids)
    if not BILLING_ENABLED:
        return 0
    owners = {str(jobs[j]['user_id']) for j in job_ids
              if (jobs.get(j) or {}).get('user_id') is not None}
    if not owners:
        return 0
    try:
        plans = await _owner_live_plans(owners)
    except Exception as e:
        print(f"⚠️ Plan lookup for re-enqueued jobs failed, keeping their priority: {e}")
        return 0
    # Paid plans only: a "free" row must never pull a slow-lane job up.
    want = {u: _cloud_config.PLAN_PRIORITY[p] for u, p in plans.items()
            if p in _cloud_config.PLAN_PRIORITY
            and _cloud_config.PLAN_PRIORITY[p] < _queue_mode.FREE_PRIORITY}
    if _saturation_on():
        # Free-plan owners with top-up minutes queue as paid (as a submit does
        # with the mode on): covers jobs queued before their manifests said so.
        try:
            topped = await _owner_topups(owners - set(want))
        except Exception as e:
            print(f"⚠️ Top-up lookup for re-enqueued jobs failed, keeping their priority: {e}")
            topped = set()
        for u in topped:
            want[u] = min(want.get(u, _queue_mode.PAID_PRIORITY), _queue_mode.PAID_PRIORITY)
    return await _raise_users_jobs(want)


async def _owner_topups(owner_ids) -> set:
    """Owners among ``owner_ids`` with top-up minutes left (one batch)."""
    return await _metering.topup_owners(owner_ids)


def _manifest_priorities(job_ids) -> dict:
    """Worker thread: ``{job_id: priority}`` from the manifests of ``job_ids``."""
    out = {}
    for jid in job_ids:
        m = _read_manifest(jid) or {}
        try:
            if "priority" in m:
                out[jid] = int(m["priority"])
        except (TypeError, ValueError):
            pass
    return out


async def _follow_manifest_priorities() -> list:
    """Raise queued entries whose manifest now says a better priority: the
    webhook that upgraded their owner reached the other instance of a deploy,
    which can rewrite the manifests on the shared disk but not our heap. Reads
    the manifests only when the generation stamp changed since the last look
    (it is read first, so a rewrite racing the read is seen next time)."""
    global _seen_priority_gen
    gen = await asyncio.to_thread(_priority_generation)
    if gen == _seen_priority_gen:
        return []
    queued = [e[2] for e in job_queue._queue]
    prios = await asyncio.to_thread(_manifest_priorities, queued)
    _seen_priority_gen = gen
    return _raise_queued(lambda jid, _p: prios.get(jid))

def _relocate_root_job_artifacts(job_id: str, job_output_dir: str) -> bool:
    """
    Backward-compat rescue:
    If main.py accidentally wrote metadata/clips into OUTPUT_DIR root (e.g. output/<jobid>_...),
    move them into output/<job_id>/ so the API can find and serve them.
    """
    try:
        os.makedirs(job_output_dir, exist_ok=True)
        root = OUTPUT_DIR
        pattern = os.path.join(root, f"{job_id}_*_metadata.json")
        meta_candidates = sorted(glob.glob(pattern), key=lambda p: os.path.getmtime(p), reverse=True)
        if not meta_candidates:
            return False

        # Move the newest metadata and its associated clips.
        metadata_path = meta_candidates[0]
        base_name = os.path.basename(metadata_path).replace("_metadata.json", "")

        # Move metadata
        dest_metadata = os.path.join(job_output_dir, os.path.basename(metadata_path))
        if os.path.abspath(metadata_path) != os.path.abspath(dest_metadata):
            shutil.move(metadata_path, dest_metadata)

        # Move any clips that match the same base_name into the job folder
        clip_pattern = os.path.join(root, f"{base_name}_clip_*.mp4")
        for clip_path in glob.glob(clip_pattern):
            dest_clip = os.path.join(job_output_dir, os.path.basename(clip_path))
            if os.path.abspath(clip_path) != os.path.abspath(dest_clip):
                shutil.move(clip_path, dest_clip)

        # Also move any temp_ clips that might remain
        temp_clip_pattern = os.path.join(root, f"temp_{base_name}_clip_*.mp4")
        for clip_path in glob.glob(temp_clip_pattern):
            dest_clip = os.path.join(job_output_dir, os.path.basename(clip_path))
            if os.path.abspath(clip_path) != os.path.abspath(dest_clip):
                shutil.move(clip_path, dest_clip)

        return True
    except Exception:
        return False

def _canonical_clip_file(output_dir, base_name, index):
    """The file to serve for clip ``index``, preferring a derived version.

    The pipeline writes the clean reframe as ``<base>_clip_<n>.mp4`` and any
    post-processing (auto-captions, /api/subtitle re-styles, and clip-editor
    recuts) as ``subtitled_<ts>_<clean>.mp4`` / ``recut_<ts>_<clean>.mp4``,
    keeping the original for re-styling. Every place that rebuilds the
    canonical name from disk — restore after a restart, the R2 upload, the
    download bundle — must therefore resolve to the newest derived file, or
    clips silently lose their captions (or their recut) on a redeploy.
    """
    clean = f"{base_name}_clip_{index + 1}.mp4"
    # A completed metadata write is the commit point. A newer file on disk
    # may belong to an edit that failed validation before it was published.
    try:
        with open(os.path.join(output_dir, f"{base_name}_metadata.json")) as handle:
            clips = json.load(handle).get("shorts", [])
        current = os.path.basename(str(clips[index].get("video_url") or "").split("?")[0])
        if current.endswith(clean) and os.path.isfile(os.path.join(output_dir, current)):
            return current
    except (OSError, ValueError, IndexError, AttributeError, TypeError):
        pass
    try:
        # subtitled_*_{clean} also matches subtitled_<ts>_recut_<ts>_{clean}
        # and subtitled_<ts>_hooked_<ts>_{clean}, i.e. captioned recuts and
        # captioned hooks; the bare recut_/hooked_/hook_ patterns cover
        # derivations that shipped uncaptioned (hook_ is the legacy manual-
        # hook prefix, kept so old jobs still resolve).
        # wm_*{clean} is the free plan's marked copy of any of those (or of
        # the clean file itself: the * matches nothing), written last.
        derived = (glob.glob(os.path.join(output_dir, f"subtitled_*_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"recut_*_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"hooked_*_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"hook_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"endcard_*_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"intro_*_{clean}"))
                   + glob.glob(os.path.join(output_dir, f"wm_*{clean}")))
    except Exception:
        derived = []
    if not derived:
        return clean
    # Highest timestamp wins — that's the most recent styling.
    return os.path.basename(max(derived, key=os.path.getmtime))


def _result_clip(job, clip_index):
    """Find a source clip ID in a result that may omit failed renders."""
    return next((clip for position, clip in enumerate(((job or {}).get("result") or {}).get("clips") or [])
                 if clip.get("clip_index", position) == clip_index), None)


def _clips_actually_rendered(job_id, output_dir, base_name, clips):
    """Keep only the clips whose file is really on disk. Returns (kept, missing).

    The metadata JSON is written BEFORE any clip renders, and main.py's worker
    pool swallows a per-clip exception (it only prints "❌ Clip N failed") and
    still exits 0. So ``shorts`` is what Gemini promised, not what ffmpeg
    produced, and ``_canonical_clip_file`` happily returns the name of a file
    that was never written.

    Handing those back as delivered clips is what let a job that rendered
    NOTHING be marked completed: the minutes were committed, ClipsDelivered
    fired, ``archive_job`` skipped every missing file and uploaded the metadata
    alone — which, because it returns before writing the Project row, left the
    job unrestorable and invisible in history — and the dashboard offered clips
    whose only existence was a title, so "download all" answered 404 "No clip
    files found for this job". A sizeable share of archived jobs turned out to
    hold a metadata file and not one clip.

    Trust the disk, not the promise.
    """
    # main.py announces the file it actually finished for each clip
    # (CLIP_READY, printed after the whole reframe/watermark/hook/caption
    # chain). Prefer it over rebuilding the name: the marker is what the file
    # IS, _canonical_clip_file is a guess from the naming convention.
    job = jobs.get(job_id) or {}
    ready_files = job.get('ready_files') or {}
    # A remote worker wrote this metadata: its ``video_url`` is data from
    # another machine and must not outrank the files it announced (CLIP_READY
    # is held to marked plain names on a free job), or a free job's clean
    # twin could become the delivered and archived clip.
    remote = job_id in _remote_jobs or bool(job.get('remote'))
    kept = []
    for i, clip in enumerate(clips):
        if not isinstance(clip, dict):
            print(f"⚠️  Clip {i + 1} of {job_id} has no metadata record, dropping it from the result.")
            continue
        if (clip.get("quality") or {}).get("valid") is False:
            continue
        saved_url = clip.get("video_url") if isinstance(clip.get("video_url"), str) else ""
        saved_name = saved_url.rsplit("/", 1)[-1] if saved_url.startswith(f"/videos/{job_id}/") else ""
        if saved_name.startswith(".") or "\\" in saved_name or (remote and saved_name != ready_files.get(i)):
            saved_name = ""
        clip_filename = (saved_name
                         or ready_files.get(i)
                         or _canonical_clip_file(output_dir, base_name, i))
        clip_path = os.path.join(output_dir, clip_filename)
        try:
            present = os.path.getsize(clip_path) > 0
        except OSError:
            present = False
        if not present:
            print(f"⚠️  Clip {i + 1} of {job_id} never rendered "
                  f"({clip_filename}) — dropping it from the result.")
            continue
        clip['video_url'] = f"/videos/{job_id}/{clip_filename}"
        clip['clip_index'] = i
        kept.append(clip)
    return kept, len(clips) - len(kept)


def _validation_issues(clips):
    if BILLING_ENABLED:
        return []
    return [{"index": i, "start": clip.get("start"), "end": clip.get("end"),
             "title": clip.get("video_title_for_youtube_short") or f"Clip {i + 1}",
             "issues": clip["quality"].get("issues") or []}
            for i, clip in enumerate(clips) if (clip.get("quality") or {}).get("valid") is False]


def _strip_watermark_copy(output_dir, filename):
    """``wm_<final>`` -> ``<final>`` when the clean twin is on disk or kept
    as a recipe (clean_twin.py: a name only, nothing is encoded here).

    The free plan serves a marked copy of the final file and keeps the clean
    one next to it (see the ``watermarked`` module); every derivation starts
    from the clean one, so the mark is always the outermost layer to strip.
    Same fail-safe contract as the other walk-backs: unchanged when there is
    nothing to strip or the twin is gone."""
    if watermarked.is_marked(filename):
        clean = watermarked.clean_name(filename)
        if clean_twin.available(output_dir, clean):
            return clean
    return filename


def _clip_body_filename(filename):
    name = watermarked.clean_name(filename)
    while (body := media_library.intro_body_name(endcard.body_name(name))) != name:
        name = body
    return name


def _clip_edit_body(output_dir, filename):
    clean = watermarked.clean_name(filename)
    body = _clip_body_filename(clean)
    if body != clean:
        if not os.path.isfile(os.path.join(output_dir, body)):
            clean_twin.materialize(output_dir, body)
        if not os.path.isfile(os.path.join(output_dir, body)):
            raise HTTPException(status_code=409, detail="The editable body of this clip is unavailable.")
        return body
    return _strip_watermark_copy(output_dir, filename)


async def _append_endcard(directory, filename, config):
    if not config:
        return filename
    try:
        path = await asyncio.to_thread(endcard.append, os.path.join(directory, filename), config)
        return path.name
    except endcard.EndCardError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _intro_duration(ident):
    try:
        return media_library.intro_duration(ident)
    except media_library.MediaLibraryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _apply_clip_bumpers(directory, filename, clip):
    intro = None
    try:
        if clip.get("intro_id"):
            intro = await asyncio.to_thread(media_library.prepend_intro, os.path.join(directory, filename), clip["intro_id"])
            filename = intro.name
        return await _append_endcard(directory, filename, clip.get("endcard"))
    except media_library.MediaLibraryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        if intro is not None:
            intro.unlink(missing_ok=True)
        raise


def _strip_burned_captions(output_dir, filename, materialize=True):
    """Walk ``subtitled_<ts>_`` prefixes back to the file without burned captions.

    Returns the name unchanged when there is nothing to strip (or when the
    underlying file is gone, e.g. a library restore that only kept the current
    version). A hooked-only picture the pipeline kept as a recipe
    (hooks.materialize) counts as there and is encoded here, unless
    ``materialize`` is False (the caller strips the hook next and never opens
    it). A free clip's clean captioned twin kept as a recipe (clean_twin.py)
    is encoded only when the walk stops on it. Encodes: call it off the
    event loop.
    """
    import hooks
    filename = _strip_watermark_copy(output_dir, filename)

    def stop(name):
        if not os.path.exists(os.path.join(output_dir, name)):
            clean_twin.materialize(output_dir, name)
        return name

    while True:
        m = re.match(r'^subtitled_\d+_(.+)$', filename)
        if not m:
            return stop(filename)
        under = m.group(1)
        if not os.path.exists(os.path.join(output_dir, under)):
            if not hooks.has_recipe(output_dir, under):
                return stop(filename)
            if materialize and not hooks.materialize(output_dir, under):
                return stop(filename)
        filename = under


def _strip_burned_hook(output_dir, filename):
    """Walk ``hooked_<ts>_`` (and legacy ``hook_``) prefixes back to the file
    without a burned hook. Same fail-safe contract as _strip_burned_captions:
    the name is returned unchanged when there is nothing to strip or the
    underlying file is gone."""
    filename = _strip_watermark_copy(output_dir, filename)
    while True:
        m = re.match(r'^(?:hooked_\d+_|hook_)(.+)$', filename)
        if not m or not os.path.exists(os.path.join(output_dir, m.group(1))):
            return filename
        filename = m.group(1)


async def _deliver(request, job_id, filename):
    """The name to serve for a freshly derived clip file: the file itself, or
    on the free plan its ``wm_`` copy (``main.mark_delivery``).

    Decided from the caller's plan right now, not from the job's flag: the
    flag is lost on a restart/restore, and a user who upgraded mid-session
    must get clean files from their next edit on. Self-host never marks."""
    if not BILLING_ENABLED:
        return filename
    user = await _user_from_request(request)
    if user is None or user.plan != "free":
        return filename
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    # Only jobs the pipeline rendered under this scheme (marker file). A job
    # from before it has the mark burned into its canonical, so every
    # derivative already carries one and a copy would stack a second.
    if not watermarked.job_is_marked(output_dir):
        return filename
    import main as _main
    marked = await asyncio.get_event_loop().run_in_executor(
        None, _main.mark_delivery, os.path.join(output_dir, filename))
    return os.path.basename(marked)


def _media_guard(path: str) -> bool:
    """``/videos`` allowlist: deliverable types only (media_auth), and on a
    job rendered for the free plan never the clean twin of a served clip.
    The twins exist so an upgrade can re-point at them, not for stripping
    ``wm_`` off a URL."""
    if not media_auth.is_servable(path):
        return False
    job_id, _, filename = path.replace("\\", "/").strip("/").partition("/")
    if project_files.deleted(OUTPUT_DIR, job_id):
        return False
    if not filename or not watermarked.is_clean_deliverable(filename):
        return True
    return not watermarked.job_is_marked(os.path.join(OUTPUT_DIR, job_id))


def _unmark_local_job(job_id, clip_index, clean_filename):
    """After an upgrade: point the working copy of a clip at its clean twin.

    Called by cloud/videos.unmark_user_library for every clip it re-pointed
    in R2, so a dashboard still open on the job polls clean URLs from the
    in-memory result and a later restore/recovery reads them from the
    metadata. The marked file and the marker go, so the /videos guard opens
    the twins again."""
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    url = f"/videos/{job_id}/{clean_filename}"
    job = jobs.get(job_id)
    mem_clip = _result_clip(job, clip_index)
    if mem_clip is not None:
        mem_clip['video_url'] = url
    ready = (job or {}).get('ready_files')
    if isinstance(ready, dict) and clip_index in ready:
        ready[clip_index] = clean_filename
    for meta_path in glob.glob(os.path.join(job_dir, "*_metadata.json")):
        try:
            with open(meta_path, 'r') as f:
                data = json.load(f)
            shorts = data.get('shorts', [])
            if clip_index < len(shorts):
                shorts[clip_index]['video_url'] = url
                write_json_atomic(meta_path, data, indent=4)
        except Exception as e:
            print(f"⚠️ Could not unmark metadata of {job_id}: {e}")
    watermarked.unmark_job(job_dir)
    marked_path = os.path.join(job_dir, watermarked.marked_name(clean_filename))
    if os.path.exists(marked_path):
        try:
            os.remove(marked_path)
        except OSError:
            pass


# Clean twins encoded at once by upgrades: the card's encoder is shared with
# the jobs in flight.
_clean_twin_sem = asyncio.Semaphore(2)


async def _render_clean_twin(user_id, proj, clean_filename):
    """For cloud/videos.unmark_user_library: encode the clean twin of a free
    clip from its recipe (clean_twin.py) and put it in R2 next to the clip.

    The job's working files are brought back from R2 first when they are
    gone (the recipe rides there with the clip). True when the twin is in R2
    afterwards; any failure is False and the clip keeps its mark, as a clip
    whose twin is missing always has."""
    from cloud import storage as cloud_storage
    job_id = str(proj.job_id)
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    clean_filename = os.path.basename(clean_filename)
    lease = None
    try:
        lease = _project_lease(job_id)
        if not clean_twin.available(job_dir, clean_filename):
            recipe = os.path.basename(clean_twin.recipe_paths(job_dir, clean_filename)[0])
            # The archive keeps a free clip's clean recipe under the job's
            # private key now (E-02); older archives used the flat one.
            from cloud import videos as _videos
            if await _videos.find_archived(user_id, job_id, recipe) is None:
                print(f"⚠️ Clean twin {clean_filename} of {job_id}: no archived recipe to encode it from.")
                return False
            await _restore_job_files(job_id, proj, str(user_id))
        async with _clean_twin_sem:
            if not await asyncio.to_thread(clean_twin.materialize, job_dir, clean_filename):
                return False
        await asyncio.to_thread(
            cloud_storage.upload_file, os.path.join(job_dir, clean_filename),
            cloud_storage.job_key(user_id, job_id, clean_filename))
        return True
    except Exception as e:
        print(f"⚠️ Clean twin {clean_filename} of {job_id} not made: {e}")
        return False
    finally:
        if lease is not None:
            lease.close()


def _reapply_captions(job_id, clip_index, video_path, *, metadata=None):
    """Re-burn the default captions onto a freshly derived file.

    Captions must always be the LAST layer. Editing or hooking a clip that
    already had them burned in produced `edited_subtitled_<...>`, and the next
    subtitle pass then stacked a second caption layer on top of the first —
    visibly doubled and unreadable in real user clips (26-jul-2026). So the
    derivation runs on the clean file and captions go back on afterwards.

    Returns the captioned path, or None if there was nothing to caption.
    """
    try:
        if metadata is None:
            meta_files = glob.glob(os.path.join(OUTPUT_DIR, job_id, "*_metadata.json"))
            if not meta_files:
                return None
            with open(meta_files[0], 'r') as f:
                data = json.load(f)
        else:
            data = metadata
        transcript = data.get('transcript')
        clips = data.get('shorts', [])
        if not transcript or clip_index >= len(clips):
            return None
        clip = clips[clip_index]
        # A recut clip is a concatenation of source segments, so the flat
        # start..end window is wrong for it — caption against the clip-relative
        # remapped transcript instead (same trick /api/subtitle uses).
        recipe_segments = (clip.get('recipe') or {}).get('segments')
        if recipe_segments:
            transcript = recut.virtual_transcript(transcript, recipe_segments)
            start, end = 0.0, recut.total_duration(recipe_segments)
        else:
            start, end = clip['start'], clip['end']
        if clip.get('caption_words'):
            transcript = _words_transcript(clip['caption_words'],
                                           clip.get('caption_language') or transcript.get('language', 'en'))
            start, end = 0.0, transcript['segments'][0]['end']
        transcript = caption_controls.with_overrides(transcript, clip.get('caption_overrides'), clip.get('caption_speakers'))
        if clip.get('caption_style'):
            return _restyle_captions(video_path, transcript, start, end,
                                     clip['caption_style'],
                                     clip.get('layout_ranges'))
        import main as _main
        return _main.auto_caption_clip(video_path, transcript, start, end)
    except Exception as e:
        print(f"⚠️  Could not re-apply captions to {video_path}: {e}")
        return None


# The /api/subtitle request fields that make up a caption look. The endpoint
# records them on the clip ('caption_style' in the metadata) so the paths that
# put captions back on a freshly derived file (hook, AI edit, recut) burn the
# look the user picked. They used to burn the default one, so adding a hook
# silently swapped someone's small serif captions for big yellow Anton
# (github issue #82).
CAPTION_STYLE_FIELDS = (
    "style", "position", "font_size", "font_name", "font_color",
    "border_color", "border_width", "bg_color", "bg_opacity",
    "highlight_color", "effect", "base_opacity", "uppercase", "reveal",
    "shadow", "max_chars", "max_duration", "max_words")


def _words_transcript(words, language="en"):
    """A one-segment transcript from clip-relative caption words
    ({word, start, end}, word with its leading space), so the generators burn
    user-edited text verbatim."""
    words = sorted(words, key=lambda w: w["start"])
    return {
        "language": language,
        "segments": [{
            "start": words[0]["start"], "end": max(w["end"] for w in words),
            "text": " ".join(w["word"] for w in words),
            "words": words,
        }],
    }


def _burn_caption_style(video_path, out_path, sub_path, transcript, start, end,
                        style, split_ranges=None):
    """Generate the caption file for ``style`` (CAPTION_STYLE_FIELDS, a
    missing field takes the SubtitleRequest default) and burn it onto
    ``video_path``. Returns False when no words fall in the range."""
    s = {k: SubtitleRequest.model_fields[k].default for k in CAPTION_STYLE_FIELDS}
    s.update({k: v for k, v in (style or {}).items() if k in s})
    max_chars = (max(1, min(40, int(s["max_chars"])))
                 if s["max_chars"] is not None else None)
    max_duration = (max(0.5, min(5.0, float(s["max_duration"])))
                    if s["max_duration"] is not None else None)
    karaoke = s["style"] == "karaoke"
    if karaoke or transcript.get("caption_overrides"):
        opts = dict(
            split_ranges=split_ranges,
            alignment=s["position"], fontsize=s["font_size"],
            font_name=s["font_name"], font_color=s["font_color"],
            border_color=s["border_color"], border_width=s["border_width"],
            highlight_color=s["highlight_color"], bg_color=s["bg_color"],
            bg_opacity=s["bg_opacity"], effect=s["effect"],
            base_opacity=s["base_opacity"], uppercase=s["uppercase"],
            reveal=s["reveal"], shadow=s["shadow"])
        if max_chars is not None:
            opts["max_chars"] = max_chars
        if max_duration is not None:
            opts["max_duration"] = max_duration
        if s["max_words"] is not None:
            opts["max_words"] = s["max_words"]
        if not karaoke:
            opts["karaoke"] = False
        ok = generate_ass(transcript, start, end, sub_path, **opts)
    else:
        opts = {"max_words": s["max_words"]} if s["max_words"] is not None else {}
        ok = generate_srt(transcript, start, end, sub_path,
                          max_chars or 20, max_duration or 2.0, **opts)
    if not ok:
        return False
    burn_subtitles(video_path, sub_path, out_path,
                   alignment=s["position"], fontsize=s["font_size"],
                   font_name=s["font_name"], font_color=s["font_color"],
                   border_color=s["border_color"], border_width=s["border_width"],
                   bg_color=s["bg_color"], bg_opacity=s["bg_opacity"])
    return True


def _restyle_captions(video_path, transcript, start, end, style,
                      layout=None):
    """Burn a recorded caption style next to ``video_path`` with the naming
    auto_caption_clip uses (``subtitled_<ts>_<file>``, so the walk-backs find
    the clean file). Returns the captioned path, or None (no words, failure)."""
    output_dir = os.path.dirname(video_path)
    generation_id = time.time_ns()
    use_ass = (style or {}).get("style") == "karaoke" or bool(transcript.get("caption_overrides"))
    # Neutral name: the path goes inside an ffmpeg filter string, where an
    # apostrophe from a clip title would close the quote.
    sub_path = os.path.join(
        output_dir,
        f"subs_restyle_{generation_id}_{uuid.uuid4().hex[:8]}.{'ass' if use_ass else 'srt'}")
    out_path = os.path.join(
        output_dir, f"subtitled_{generation_id}_{os.path.basename(video_path)}")
    seams = layout_ranges.split_ranges(layout or layout_ranges.read(video_path))
    try:
        if not _burn_caption_style(video_path, out_path, sub_path, transcript,
                                   start, end, style, seams):
            return None
        return out_path
    except Exception as e:
        print(f"⚠️  Could not burn the recorded caption style on {video_path}: {e}")
        return None


def _recut_captioner(clip):
    """perform_recut's ``captioner`` for a clip whose captions were styled
    in the modal, or None for the default look. Edited words are not carried:
    their timings belong to the previous cut."""
    style = clip.get('caption_style')
    if not style:
        return None
    return lambda path, transcript, start, end: _restyle_captions(
        path, transcript, start, end, style)


def _recover_jobs_from_disk(only=None):
    """Rebuild completed jobs from OUTPUT_DIR after a restart (issue #46 / #18).

    Jobs live in memory, so a restart used to orphan finished clips that are
    still on disk: the frontend restores the job_id from localStorage but every
    endpoint answers 404 "Job not found". Rebuild a minimal completed record
    for each job directory that has a metadata JSON.
    """
    recovered = 0
    if only is not None:
        # One job asked for by a request: its own directory, not a walk of all
        # of them (every poll of a job that will not recover rescanned the
        # whole output dir on the event loop).
        entries = [only] if _upload_prefix_ok(only) else []
    else:
        try:
            entries = os.listdir(OUTPUT_DIR)
        except FileNotFoundError:
            return
    for job_id in entries:
        job_path = os.path.join(OUTPUT_DIR, job_id)
        if not os.path.isdir(job_path) or job_id in jobs or project_files.deleted(OUTPUT_DIR, job_id):
            continue
        if not BILLING_ENABLED and (os.path.isfile(os.path.join(job_path, _FIRST_EXPORT_FILE))
                                    or obs_replay.is_project(job_path)):
            continue
        if os.path.isfile(os.path.join(job_path, _RESUME_FILE)):
            continue  # in flight (interrupted or on the other instance): resume, not recover
        if os.path.exists(os.path.join(job_path, _EXPIRED_MARKER)):
            continue  # ended unrun in the queue; /api/status answers from disk
        json_files = glob.glob(os.path.join(job_path, "*_metadata.json"))
        if not json_files:
            continue
        try:
            with open(json_files[0], 'r') as f:
                data = json.load(f)
            base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
            clips = data.get('shorts', [])
            for i, clip in enumerate(clips):
                clip['clip_index'] = i
                if not clip.get('video_url'):
                    clip['video_url'] = (
                        f"/videos/{job_id}/"
                        f"{_canonical_clip_file(job_path, base_name, i)}")
            owner = None
            owner_path = os.path.join(job_path, ".owner")
            if os.path.exists(owner_path):
                with open(owner_path) as f:
                    raw = f.read().strip()
                owner = int(raw) if raw.isdigit() else (raw or None)
            jobs[job_id] = {
                'status': 'completed',
                'logs': _TimedLog(["♻️ Job recovered from disk after server restart."]),
                'output_dir': job_path,
                'user_id': owner,
                'result': {'clips': [c for c in clips if (c.get('quality') or {}).get('valid') is not False],
                           'cost_analysis': data.get('cost_analysis'),
                           "validation_issues": _validation_issues(clips),
                           **_result_notes(data),
                           **({"no_highlights": True} if data.get("no_highlights") is True else {})},
            }
            recovered += 1
        except Exception as e:
            print(f"⚠️ Could not recover job {job_id}: {e}")
    if recovered:
        print(f"♻️  Recovered {recovered} completed job(s) from disk.")


# --- Mid-flight job resume (survive a redeploy without losing work) ----------
# A job lives only in memory, so killing the container mid-processing used to
# lose it: the user's clip just stops. We persist a tiny manifest per job and,
# on startup, re-enqueue any that were interrupted — the user sees it resume
# instead of vanish. Bounded by MAX_RESUME_ATTEMPTS so a video that reliably
# crashes the worker can't crashloop the service; only resumes of a run that
# had started count (a queued video survives any number of deploys).
_RESUME_FILE = ".resume.json"
_GENERATION_FILE = ".generation.json"
_FIRST_EXPORT_FILE = ".first-export"
MAX_RESUME_ATTEMPTS = 2

# --- Deploy handover (two instances, one disk) -------------------------------
# Coolify starts the NEW container before it stops the old one (rolling
# update), and both see the same OUTPUT_DIR. Without coordination the new one
# re-enqueued, at startup, the very jobs the old one was still rendering —
# and the old one had 30 s to live anyway. Now:
#   * every instance stamps OUTPUT_DIR/.instance with its id at startup; an
#     instance that sees another id there knows it is the OLD one and DRAINS:
#     it finishes what it is running, starts nothing new, and leaves queued
#     manifests for the new instance to pick up;
#   * a running job writes a heartbeat into its manifest every few seconds,
#     so the new instance skips manifests that are alive elsewhere and resumes
#     only the stale ones (an instance killed mid-job stops heartbeating);
#   * SIGTERM (docker stop) also drains, up to DRAIN_TIMEOUT_SECONDS — keep it
#     under the Coolify stop grace period — before letting uvicorn exit.
INSTANCE_ID = os.environ.get("INSTANCE_ID") or socket.gethostname()
_INSTANCE_MARKER = ".instance"


def _deploy_generation(env=os.environ) -> str:
    """Which deploy this container belongs to, comparable as text: the newer
    deploy has the larger value. DEPLOY_GENERATION, else the timestamp Coolify
    puts at the end of the container name (<app>-20261118T204041). Empty when
    unknown (self-host): the marker then works as before, the last to boot is
    the newer one."""
    gen = (env.get("DEPLOY_GENERATION") or "").strip()
    if gen:
        return gen
    m = re.search(r"-(\d{8}T\d{6})$", env.get("COOLIFY_CONTAINER_NAME") or "")
    return m.group(1) if m else ""


# 18-nov-2026: the old container of a deploy, draining, had its process killed
# by the kernel (host out of memory); Docker restarted it, it booted and wrote
# the marker, and the NEW container read that as "a newer instance is up" and
# drained for good: nobody started jobs. The marker now carries the deploy
# generation, and only a newer (or unknown) deploy makes an instance drain.
DEPLOY_GENERATION = _deploy_generation()
HEARTBEAT_EVERY = 10                 # seconds between manifest heartbeats
HEARTBEAT_STALE_AFTER = 60           # no heartbeat for this long = nobody has it
RESUME_SCAN_INTERVAL = 30            # seconds between looks for stale manifests
HANDOVER_CHECK_INTERVAL = 5          # seconds between looks at the marker
DRAIN_TIMEOUT_SECONDS = int(os.environ.get("DRAIN_TIMEOUT_SECONDS", "840"))
# After the jobs are drained, keep SERVING this long with /health/ready at 503
# before closing the socket: the proxy only drops a container once its Docker
# healthcheck has failed interval*retries times (15 s with the Coolify
# settings), and closing the socket earlier sends that many seconds of
# requests to a dead port. Measured 2026-08-25: ~60 s of alternating 502/200
# per deploy with retries=12 and no grace at all.
PROXY_DRAIN_SECONDS = float(os.environ.get("PROXY_DRAIN_SECONDS", "20"))
# Once uvicorn has the signal it closes within --timeout-graceful-shutdown
# (15 s), but the interpreter then waits for non-daemon threads, and a
# request cancelled mid-flight can leave an executor thread stuck in a
# network probe (yt-dlp) for as long as that takes. Seen 2026-08-25: "Finished
# server process" printed, container alive until the 900 s SIGKILL, deploy
# stuck in "Removing old containers". So the process is ended outright a
# little after uvicorn was told to stop. Jobs are already drained by then.
HARD_EXIT_SECONDS = float(os.environ.get("HARD_EXIT_SECONDS", "30"))
_draining = False
_stopping = False                    # SIGTERM received: report not-ready so the
                                     # proxy stops routing here before the
                                     # listening socket closes
_running_jobs: set = set()           # job ids with a live subprocess here


# --- Remote CPU worker (remote_worker.py, worker.py) -------------------------
# Off unless REMOTE_WORKER_TOKEN is set and REMOTE_WORKER_SLOTS > 0. A remote
# job is dispatched and delivered by this instance like any other (it is in
# ``_running_jobs``: a drain waits for it, its manifest is heartbeated), but
# its main.py runs on the worker, so it holds none of the GPU slots.
def _int_env(name, default):
    try:
        return max(0, int(os.environ.get(name, str(default)).strip()))
    except (TypeError, ValueError):
        return default


REMOTE_WORKER_TOKEN = os.environ.get("REMOTE_WORKER_TOKEN", "").strip()
REMOTE_WORKER_SLOTS = _int_env("REMOTE_WORKER_SLOTS", 0)
# No call from the worker for this long: the job comes back to this host.
REMOTE_LEASE_SECONDS = _int_env("REMOTE_LEASE_SECONDS", 180)
# What one job may send back: a clip is tens of MB, a job a few hundred.
REMOTE_MAX_FILE_MB = _int_env("REMOTE_MAX_FILE_MB", 1024)
REMOTE_MAX_JOB_MB = _int_env("REMOTE_MAX_JOB_MB", 3072)
# A render that takes longer than this on the worker comes back to this host.
REMOTE_MAX_SECONDS = _int_env("REMOTE_MAX_SECONDS", 3600)
# A local main.py run had no limit at all: one that hung (a network read with
# no timeout, a wedged decoder) kept its slot, heartbeated its manifest so no
# other instance took it, and stalled the queue until the next deploy. 24 h,
# when the metering sweeper releases a hung job's reservation anyway; 0 = off.
LOCAL_MAX_SECONDS = _int_env("LOCAL_MAX_SECONDS", 24 * 3600)
# This many of the last remote jobs did not end well: no more claims for a
# while (a worker that is broken, or not ours any more, must not chew through
# the queue: every claim costs a download and delays a user's video). A
# window, not a streak: one good job in between does not reset it.
REMOTE_BREAKER_FAILURES = _int_env("REMOTE_BREAKER_FAILURES", 4)
REMOTE_BREAKER_WINDOW = 10           # ...counted over the last this many
REMOTE_BREAKER_SECONDS = _int_env("REMOTE_BREAKER_SECONDS", 1800)


def _quiet_minutes(spec):
    """Minutes of the hour (UTC) given as "55-5,28-32": wrap-around ranges."""
    out = set()
    for part in (spec or "").split(","):
        try:
            a, _, b = part.strip().partition("-")
            a, b = int(a) % 60, int(b or a) % 60
        except ValueError:
            continue
        m = a
        while True:
            out.add(m)
            if m == b:
                break
            m = (m + 1) % 60
    return out


# No new claim in these minutes of the hour: a worker's host may also carry
# another service whose scheduled work fills its link at fixed minutes. A claim
# is a ~1 GB source sent over that link a minute or two later.
REMOTE_QUIET_MINUTES = _quiet_minutes(os.environ.get("REMOTE_QUIET_MINUTES", ""))
# The workers those minutes are for, by the name they claim with ("a,b").
# Empty: every worker. A worker on a host of its own keeps claiming.
REMOTE_QUIET_WORKERS = frozenset(
    w.strip() for w in os.environ.get("REMOTE_QUIET_WORKERS", "").split(",") if w.strip())


def _remote_quiet(worker, minute=None) -> bool:
    """Whether this worker gets no new job this minute of the hour (UTC)."""
    if REMOTE_QUIET_WORKERS and str(worker or "") not in REMOTE_QUIET_WORKERS:
        return False
    return (time.gmtime().tm_min if minute is None else minute) in REMOTE_QUIET_MINUTES


# Workers kept in reserve, by the name they claim with ("a,b"): one on a host
# it shares with another service stays idle while the others keep up, and is
# handed work only while a job it could take has waited this long.
REMOTE_STANDBY_WORKERS = frozenset(
    w.strip() for w in os.environ.get("REMOTE_STANDBY_WORKERS", "").split(",") if w.strip())
REMOTE_STANDBY_AFTER_SECONDS = _int_env("REMOTE_STANDBY_AFTER_SECONDS", 1800)


def _remote_standby_idle(worker, now=None) -> bool:
    """Whether a worker in reserve gets nothing for now: no queued job it
    could take has waited ``REMOTE_STANDBY_AFTER_SECONDS`` since the later of
    its submission and its last run (a job handed back a moment ago is not a
    queue that backed up)."""
    if str(worker or "") not in REMOTE_STANDBY_WORKERS:
        return False
    line = (time.time() if now is None else now) - REMOTE_STANDBY_AFTER_SECONDS
    for prio, _key, job_id in list(job_queue._queue):
        job = jobs.get(job_id)
        if job is None or max(float(job.get('submitted_at') or 0), _job_last_run(job)) > line:
            continue
        if _remote_eligible(job_id, prio):
            return False
    return True


# Per-transfer cap on the source sent to the worker, in Mbit/s (0: none).
REMOTE_SOURCE_MBPS = _int_env("REMOTE_SOURCE_MBPS", 0)
_remote_jobs: set = set()            # the subset of _running_jobs run remotely
_remote_breaker = {"recent": [], "until": 0.0}


def _remote_enabled() -> bool:
    return (len(REMOTE_WORKER_TOKEN) >= remote_worker.MIN_TOKEN_LENGTH
            and REMOTE_WORKER_SLOTS > 0)


def _remote_outcome(ok: bool):
    """Count a finished remote job towards the breaker."""
    recent = _remote_breaker["recent"]
    recent.append(bool(ok))
    del recent[:-REMOTE_BREAKER_WINDOW]
    if REMOTE_BREAKER_FAILURES and recent.count(False) >= REMOTE_BREAKER_FAILURES:
        _remote_breaker.update(recent=[], until=time.time() + REMOTE_BREAKER_SECONDS)
        print(f"🛰️ {REMOTE_BREAKER_FAILURES} of the last remote jobs did not end well: "
              f"no job goes to the remote worker for {REMOTE_BREAKER_SECONDS // 60} min.")


def _local_running() -> int:
    """Jobs whose main.py runs on this host: what the GPU slots count."""
    return len(_running_jobs - _remote_jobs)


def _manifest_path(job_id):
    return os.path.join(OUTPUT_DIR, job_id, _RESUME_FILE)


def _read_manifest(job_id):
    try:
        with open(_manifest_path(job_id)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"⚠️ Bad resume manifest for {job_id}: {e}")
        return None


def _touch_manifest(job_id, now=None, started=False):
    """Stamp 'this instance is running it, as of now' into the manifest.
    ``started`` (at dispatch) also stamps ``run_started``: a heartbeat says the
    worker is alive, not that the job is moving, so the metering sweeper's
    hung-job cap counts from the start of the run."""
    m = _read_manifest(job_id)
    if m is None:
        return
    m["heartbeat"] = now if now is not None else time.time()
    m["instance"] = INSTANCE_ID
    if started:
        m["run_started"] = m["heartbeat"]
    try:
        # Atomic: the other instance reads it at any time (resume scan, GPU
        # admission, the metering sweeper's live set), and a half-written
        # manifest reads as no manifest at all.
        write_json_atomic(_manifest_path(job_id), m)
    except Exception as e:
        print(f"⚠️ Could not heartbeat manifest for {job_id}: {e}")


def _manifest_busy_elsewhere(m, now=None):
    """True when ANOTHER instance heartbeated this job recently. Our own id
    with a fresh heartbeat is a job WE were running before a restart of this
    same container (same hostname) — that one must be resumed, not skipped."""
    now = time.time() if now is None else now
    return (m.get("instance") not in (None, INSTANCE_ID)
            and now - float(m.get("heartbeat") or 0) < HEARTBEAT_STALE_AFTER)


def _jobs_busy_elsewhere(now=None) -> int:
    """How many jobs another instance is running right now (fresh heartbeat).

    During a deploy the old container keeps running its jobs while it drains,
    on the same GPU. Counting them is what stops the new container from
    stacking its own full MAX_CONCURRENT_JOBS on top: 22-sep-2026, 7 old + 3
    new jobs filled the 20 GB card and 5 of 12 jobs died of CUDA OOM.
    """
    now = time.time() if now is None else now
    busy = 0
    try:
        entries = os.listdir(OUTPUT_DIR)
    except FileNotFoundError:
        return 0
    for name in entries:
        path = os.path.join(OUTPUT_DIR, name, _RESUME_FILE)
        if not os.path.exists(path):
            continue
        m = _read_manifest(name)
        # A job delivering elsewhere has left the card: it holds no GPU slot.
        # Nor does one a remote worker is rendering.
        if (m and _manifest_busy_elsewhere(m, now) and m.get("stage") != "delivering"
                and not remote_worker.is_remote(os.path.join(OUTPUT_DIR, name))):
            busy += 1
    return busy


SHARED_GPU_WAIT_SECONDS = 5
SHARED_GPU_MAX_WAIT = DRAIN_TIMEOUT_SECONDS + 120
# Free VRAM a new job needs before it starts. A job peaks at ~4-6 GB while it
# transcribes; starting one on a nearly full card is what made NVENC and
# TransNetV2 of the jobs already running fail with CUDA OOM. 0 disables.
GPU_MIN_FREE_MB = int(os.environ.get("GPU_MIN_FREE_MB", "4500"))
_gpu_free_cache = {"at": 0.0, "mb": None}


def _gpu_free_mb():
    """Free memory on GPU 0 in MiB, or None when there is no nvidia-smi (CPU
    host, self-host without a GPU): then only the job count limits."""
    now = time.monotonic()
    if now - _gpu_free_cache["at"] < 2:
        return _gpu_free_cache["mb"]
    mb = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", "0"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            mb = int(float(out.stdout.strip().splitlines()[0]))
    except Exception:
        mb = None
    _gpu_free_cache.update(at=now, mb=mb)
    return mb


def gpu_has_room(running_here: int, busy_elsewhere: int, free_mb) -> bool:
    """Whether a new job may start now.

    The job count covers both instances during a deploy handover. The free
    VRAM check covers what the count cannot see: jobs differ by an order of
    magnitude in memory. With nothing running anywhere the job always starts,
    so a card held by something outside our control can never stall the queue.
    """
    total = running_here + busy_elsewhere
    if total >= MAX_CONCURRENT_JOBS:
        return False
    if total == 0 or GPU_MIN_FREE_MB <= 0 or free_mb is None:
        return True
    return free_mb >= GPU_MIN_FREE_MB


async def _wait_for_shared_gpu():
    """Hold a new job until the GPU has room for it: this instance's jobs
    plus the ones another instance is still draining must fit
    MAX_CONCURRENT_JOBS, and the card must have GPU_MIN_FREE_MB free.
    Bounded: a killed instance stops heartbeating within
    HEARTBEAT_STALE_AFTER, a drain cannot outlive DRAIN_TIMEOUT_SECONDS, and
    past SHARED_GPU_MAX_WAIT the job starts anyway rather than wait forever."""
    waited = 0.0
    logged = False
    loop = asyncio.get_event_loop()
    while waited < SHARED_GPU_MAX_WAIT:
        # Reads every manifest on the shared disk: off the loop.
        elsewhere = await loop.run_in_executor(None, _jobs_busy_elsewhere)
        free_mb = await loop.run_in_executor(None, _gpu_free_mb)
        if gpu_has_room(_local_running(), elsewhere, free_mb):
            return
        if not logged:
            print(f"⏳ Holding the next job: {_local_running()} running here, "
                  f"{elsewhere} on a draining instance, "
                  f"{free_mb if free_mb is not None else '?'} MiB GPU free "
                  f"(needs {GPU_MIN_FREE_MB}).")
            logged = True
        await asyncio.sleep(SHARED_GPU_WAIT_SECONDS)
        waited += SHARED_GPU_WAIT_SECONDS


def _write_instance_marker():
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        # "<id> <generation>": an instance from before the generation existed
        # reads the whole line as an id that is not its own, and drains.
        line = f"{INSTANCE_ID} {DEPLOY_GENERATION}".strip()
        with open(os.path.join(OUTPUT_DIR, _INSTANCE_MARKER), "w") as f:
            f.write(line)
    except Exception as e:
        print(f"⚠️ Could not write instance marker: {e}")


def _read_instance_marker_full():
    """``(id, generation)`` of the instance in the marker; (None, "") if none."""
    try:
        with open(os.path.join(OUTPUT_DIR, _INSTANCE_MARKER)) as f:
            parts = f.read().split()
    except Exception:
        return None, ""
    if not parts:
        return None, ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


def _read_instance_marker():
    return _read_instance_marker_full()[0]


def _marker_holder_is_newer(other_gen: str) -> bool:
    """Whether the instance in the marker belongs to a newer (or the same)
    deploy than this one. Without our own generation (self-host) the old rule
    holds: whoever wrote the marker last is the newer one. A marker with no
    generation, read by an instance that has one, was written by code from
    before generations, which can only be an older deploy."""
    if not DEPLOY_GENERATION:
        return True
    if not other_gen:
        return False
    return other_gen >= DEPLOY_GENERATION


def _newer_deploy_holds_marker() -> bool:
    other, gen = _read_instance_marker_full()
    return bool(other) and other != INSTANCE_ID and bool(DEPLOY_GENERATION) \
        and bool(gen) and gen > DEPLOY_GENERATION


def _begin_drain(reason):
    global _draining
    if not _draining:
        _draining = True
        print(f"⏸️ Draining ({reason}): finishing {len(_running_jobs)} running job(s), "
              f"starting none.")


def _still_ours_to_run(job_id) -> bool:
    """Whether this instance may start ``job_id`` now. During a handover both
    instances can hold the same queued job (the new one adopts every manifest
    without a fresh heartbeat, queued ones included, while the old one is
    still dispatching): without this check it ran twice, rendered and was
    delivered twice (webhook, email, archive)."""
    job = jobs.get(job_id) or {}
    m = _read_manifest(job_id)
    if m is None:
        # A job adopted from a manifest that is gone was finished elsewhere.
        # One that never had a manifest (an export) is ours.
        return not job.get("adopted")
    return not _manifest_busy_elsewhere(m)


def _check_instance_marker():
    """Another instance of a newer (or the same) deploy in the marker: drain.
    One of an older deploy (its container restarted after we took over)
    gets the marker taken back instead."""
    other, gen = _read_instance_marker_full()
    if other and other != INSTANCE_ID:
        if _marker_holder_is_newer(gen):
            _begin_drain(f"newer instance {other} is up")
            return True
        print(f"🚦 Instance {other} of an older deploy ({gen or 'no generation'}) took "
              f"the marker: taking it back ({DEPLOY_GENERATION}).")
        _write_instance_marker()
    return False


async def _llm_route_watch():
    """Every LLM_ROUTE_WATCH_SECONDS: refresh the xAI balance in the shared
    state (in a thread: it is an HTTP call) and send the spending guard's
    pause/resume and account alerts. Stops when this instance drains; the
    alerts wait in the state file for the next instance."""
    import llm_route
    interval = max(30.0, float(os.environ.get("LLM_ROUTE_WATCH_SECONDS", "120") or 120))
    while not _draining:
        try:
            for text in await asyncio.to_thread(llm_route.watch_tick):
                await _alerts.notify(f"🧮 {text}")
        except Exception as e:
            print(f"⚠️  LLM route watch error: {type(e).__name__}: {e}")
        await asyncio.sleep(interval)


async def _handover_watch():
    while not _draining:
        await asyncio.sleep(HANDOVER_CHECK_INTERVAL)
        _check_instance_marker()


async def _resume_scan():
    """Keep looking for manifests nobody is running (the old instance left
    them queued, or was killed at the end of its grace period)."""
    while True:
        await asyncio.sleep(RESUME_SCAN_INTERVAL)
        if _draining:
            continue
        try:
            await _resume_interrupted_jobs_async()
            _fold_slow_lane()
            await _raise_to_owner_plans()
            await _follow_manifest_priorities()
            await _move_backlog_to_slow_lane()
            await _expire_starved_jobs()
        except Exception as e:
            print(f"⚠️ Resume scan failed: {e}")


_DRAIN_POLL_SECONDS = 1.0


async def _drain_then_exit(previous_handler, timeout=None, proxy_grace=None,
                           hard_exit_after=None):
    """Wait for running jobs (bounded), let the proxy notice we are not ready,
    then hand the signal to uvicorn."""
    timeout = DRAIN_TIMEOUT_SECONDS if timeout is None else timeout
    proxy_grace = PROXY_DRAIN_SECONDS if proxy_grace is None else proxy_grace
    hard_exit_after = HARD_EXIT_SECONDS if hard_exit_after is None else hard_exit_after
    deadline = time.time() + timeout
    # A delivery (R2 upload, webhook, emails) runs after its job left the GPU
    # slot: wait for those too, so a deploy cuts none of them.
    while (_running_jobs or _delivering_jobs or _webhook_tasks) and time.time() < deadline:
        await asyncio.sleep(min(_DRAIN_POLL_SECONDS, max(0.01, deadline - time.time())))
    if _running_jobs or _delivering_jobs:
        print(f"⏱️ Drain timeout after {timeout}s with {len(_running_jobs)} job(s) still "
              f"running and {len(_delivering_jobs)} delivering — they will resume on "
              f"the next instance.")
    else:
        print("✅ Drained: no running jobs.")
    if proxy_grace > 0:
        print(f"⏳ Serving {proxy_grace:.0f}s more while the proxy drops this instance.")
        await asyncio.sleep(proxy_grace)
    print("👋 Shutting down.")
    if hard_exit_after > 0:
        import threading
        threading.Timer(hard_exit_after, _hard_exit).start()
    if callable(previous_handler):
        previous_handler(signal.SIGTERM, None)
    else:
        os._exit(0)


def _hard_exit():
    print(f"⛔ Still alive {HARD_EXIT_SECONDS:.0f}s after the stop signal (a thread "
          f"is hanging) — exiting now.", flush=True)
    os._exit(0)


def _install_drain_signal_handler():
    """Replace uvicorn's SIGTERM handler with drain-first. uvicorn's own
    handler closes the listening socket at once, which would make Traefik
    send half the traffic to a refused port for the whole drain."""
    previous = signal.getsignal(signal.SIGTERM)
    loop = asyncio.get_running_loop()

    def on_sigterm():
        global _stopping
        _stopping = True
        _begin_drain("SIGTERM")
        asyncio.ensure_future(_drain_then_exit(previous))

    try:
        loop.add_signal_handler(signal.SIGTERM, on_sigterm)
    except (NotImplementedError, RuntimeError, ValueError) as e:
        print(f"⚠️ Drain-on-SIGTERM unavailable ({e}); jobs will resume on restart instead.")


def _undo_replacement(output_dir, cmd):
    """Put back what a replacement run (``--replace-clip N``) did not commit.
    Nothing for any other command."""
    cmd = cmd if isinstance(cmd, list) else []
    if "--replace-clip" not in cmd:
        return
    at = cmd.index("--replace-clip") + 1
    if at < len(cmd) and str(cmd[at]).isdigit():
        with suppress(OSError):
            regenerate.restore_pending(output_dir, int(cmd[at]))


def _replacement_ended(job_id):
    """A replacement that stopped outside its own run (an error in the runner,
    a deploy handing it over) leaves the finished job as it was: its clip is
    put back and the job stays completed. True when ``job_id`` was one."""
    job = jobs.get(job_id) or {}
    cmd = job.get('cmd') or []
    if "--replace-clip" not in cmd:
        return False
    _undo_replacement(job.get('output_dir') or os.path.join(OUTPUT_DIR, job_id), cmd)
    job['status'] = 'completed'
    job.pop('queue_expired', None)
    if job.get('logs') is not None:
        job['logs'].append("❌ The clip could not be replaced. Your clips are as they were.")
    return True


def _local_option(name, value):
    """Whether a saved job setting may come back into a job run on THIS host
    (a resume, a candidate render, a replaced clip): what may cross to the
    remote worker, plus the campaign, which never does (campaigns.py) and is
    validated again like anything a user sends, and on self-host an end card
    with uploaded artwork. Without it a resumed campaign job rendered with no
    watermark or ending."""
    if name == campaigns.OPTION:
        try:
            return isinstance(value, str) and campaigns.parse(value) is not None
        except campaigns.CampaignError:
            return False
    if name == "CLIP_ENDCARD_JSON" and not BILLING_ENABLED:
        # Uploaded end-card artwork stays on this host, like the campaign.
        try:
            endcard.generation_config(value, allow_asset=True)
            return isinstance(value, str)
        except endcard.EndCardError:
            return False
    return remote_worker.allowed_option(name, value)


def _write_resume_manifest(job_id, cmd, priority, user_id, reservation_id, watermark,
                           webhook_url=None, webhook_secret=None, base_url=None,
                           partial=None, source_cap_minutes=None, skip_statics=False,
                           via_api_key=False, lane=None, submitted_at=None, topup=False,
                           generation_options=None):
    try:
        path = os.path.join(OUTPUT_DIR, job_id, _RESUME_FILE)
        # Atomic like every manifest write: the other instance reads them.
        write_json_atomic(path, {
                "cmd": cmd, "priority": priority,
                "user_id": None if user_id is None else str(user_id),
                "reservation_id": reservation_id,
                "watermark": bool(watermark), "attempts": 0,
                # The caller's webhook must survive a redeploy: a pipeline that
                # relies on the callback would otherwise hang forever on a job
                # that resumed fine. The secret is the caller's own HMAC value,
                # stored next to their video on the same disk — not a server
                # credential (those are rebuilt from os.environ on resume).
                "webhook_url": webhook_url,
                "webhook_secret": webhook_secret,
                "base_url": base_url,
                # A resumed job downloads the source again, so the cut must
                # travel with it: only these minutes were reserved.
                "partial": partial,
                # Same reason for the whole-video jobs' safety cap.
                "source_cap_minutes": source_cap_minutes,
                "generation_options": generation_options or {},
                # The probe's "statics bot-checked for this video" verdict.
                "skip_statics": bool(skip_statics),
                "via_api_key": bool(via_api_key),
                # Free queue lane and submission time: a job enqueued again
                # (deploy, resume scan) keeps its lane and its place in it.
                "lane": lane or _queue_mode.NORMAL,
                "submitted_at": submitted_at,
                "topup": bool(topup),
        })
    except Exception as e:
        print(f"⚠️ Could not write resume manifest for {job_id}: {e}")
    if generation_options and not BILLING_ENABLED:
        # The manifest goes when the job ends; replacing one of its clips
        # later (regenerate.py) renders it with the same settings.
        try:
            write_json_atomic(os.path.join(OUTPUT_DIR, job_id, _GENERATION_FILE),
                              {"generation_options": generation_options})
        except Exception as e:
            print(f"⚠️ Could not keep the generation settings of {job_id}: {type(e).__name__}")


def _clear_resume_manifest(job_id):
    """Drop the manifest once a job reaches a terminal state, so it is never
    re-run on a later restart. Only an interrupted (still-running) job keeps it."""
    try:
        os.remove(os.path.join(OUTPUT_DIR, job_id, _RESUME_FILE))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"⚠️ Could not clear resume manifest for {job_id}: {e}")
    _forget_resume_key(job_id)


# --- Self-host: the browser's Gemini key across a restart --------------------
# The dashboard keeps the key in the browser and sends it with each submission
# (X-Gemini-Key). The manifest holds no secret, so a job resumed after a
# restart had no key and failed with "GEMINI_API_KEY not found". On self-host
# the key is the owner's own, on the owner's own disk: it is kept for the
# job's life in the private settings directory (0700, file 0600, never in the
# job dir, which is served and may be synced), and removed with the manifest.
# Cloud never uses it: a managed job gets the server key on resume.

def _resume_key_path(job_id):
    if BILLING_ENABLED or not _is_uuid_id(str(job_id)):
        return None
    try:
        import local_store
        directory = Path(local_store.Store(OUTPUT_DIR).directory) / "resume-keys"
    except Exception as e:
        print(f"⚠️ No private directory for {job_id}'s resume key: {type(e).__name__}: {e}")
        return None
    return directory / str(job_id)


def _keep_resume_key(job_id, key):
    path = _resume_key_path(job_id)
    if path is None or not key:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        if path.parent.is_symlink():
            raise OSError("the resume key directory is a symbolic link")
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(key))
    except OSError as e:
        print(f"⚠️ Could not keep the Gemini key of {job_id} for a restart "
              f"(it would need the key again after one): {type(e).__name__}: {e}")


def _resume_key(job_id):
    path = _resume_key_path(job_id)
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip() or None
    except FileNotFoundError:
        return None
    except OSError as e:
        print(f"⚠️ Could not read the kept Gemini key of {job_id}: {type(e).__name__}: {e}")
        return None


def _forget_resume_key(job_id):
    path = _resume_key_path(job_id)
    if path is None:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"⚠️ Could not remove the kept Gemini key of {job_id}: {type(e).__name__}: {e}")


def _legacy_submitted_at(job_id, manifest_mtime=None):
    """Submission time of a manifest written before ``submitted_at`` existed:
    the ``.owner`` sidecar is written at submit; else the manifest's own mtime
    (its last write, the best left); else now."""
    try:
        return os.path.getmtime(os.path.join(OUTPUT_DIR, job_id, ".owner"))
    except OSError:
        pass
    return manifest_mtime if manifest_mtime else time.time()


def _manifest_reservation_ids() -> set:
    """Reservation ids of every resume manifest on disk, read-only."""
    out = set()
    for job_id in _manifest_names():
        try:
            with open(_manifest_path(job_id)) as f:
                m = json.load(f)
        except Exception:
            continue
        if isinstance(m, dict) and m.get("reservation_id"):
            out.add(str(m["reservation_id"]))
    return out


def _resume_candidates(held: set, now: float):
    """Disk part of the resume scan (a worker thread on the periodic scan):
    ``(keep_reservations, [(job_id, manifest)])``. ``held`` is a copy of the
    ids this instance already has. Each picked manifest is rewritten with its
    attempt count, ``resumed_at`` and, for one written before it existed, the
    submission time, so its place in the queue is fixed from now on."""
    keep_reservations: set = set()
    picked = []
    for job_id in _manifest_names():
        manifest_path = _manifest_path(job_id)
        # A manifest outlives only an interrupted run (the job wrapper drops it
        # at every terminal state), so a metadata file next to it means the job
        # was stopped mid-render, not that it finished: resume it too.
        try:
            with open(manifest_path) as f:
                m = json.load(f)
            mtime = os.path.getmtime(manifest_path)
        except Exception as e:
            print(f"⚠️ Bad resume manifest for {job_id}: {e}")
            continue
        if not isinstance(m, dict):
            continue

        if m.get("stage") in (candidate_review.STATUS, "paused"):
            continue  # this job is waiting for the editor, not for a worker

        if m.get("reservation_id"):
            keep_reservations.add(str(m["reservation_id"]))
        if job_id in held:
            continue  # already ours (queued, running or recovered)
        if _manifest_busy_elsewhere(m, now):
            continue  # the other instance is on it; we take over if it goes stale

        # Only a run that STARTED since the last resume counts as an attempt:
        # the limit is there for a video that crashes the worker, and a video
        # that only waited in the queue through deploys has crashed nothing.
        # Counting every resume dropped long-queued videos that never ran
        # once a few deploys had gone by.
        ran = (float(m.get("run_started") or m.get("heartbeat") or 0)
               > float(m.get("resumed_at") or 0))
        attempts = int(m.get("attempts", 0)) + (1 if ran else 0)
        reservation_id = m.get("reservation_id")
        # A cut delivery runs no main.py again (nothing there can crash the
        # worker) and its render is done: never dropped as a poison job.
        if attempts > MAX_RESUME_ATTEMPTS and m.get("stage") != _DELIVERY_STAGE:
            # Poison job: don't resume. Leaving its reservation out of the keep
            # set lets the orphan sweep refund it, and the user can retry by hand.
            print(f"🛑 Job {job_id} exceeded {MAX_RESUME_ATTEMPTS} resume attempts — giving up.")
            _undo_replacement(os.path.join(OUTPUT_DIR, job_id), m.get("cmd"))
            _clear_resume_manifest(job_id)
            if reservation_id:
                keep_reservations.discard(str(reservation_id))  # let the sweep refund it
            continue

        m["attempts"] = attempts
        m["resumed_at"] = now
        if m.get("submitted_at") is None:
            m["submitted_at"] = _legacy_submitted_at(job_id, mtime)
        try:
            write_json_atomic(manifest_path, m)
        except Exception:
            pass
        picked.append((job_id, m))
    return keep_reservations, picked


# Free-plan jobs render at up to FREE_MAX_FPS (0 = source rate): the cut that
# every later pass reads is made at that rate (ffmpeg_utils.cut_rate_filter),
# so a 60 fps source costs about half the decoder and encoder time. Paid plans
# keep the source's rate.
def _free_max_fps() -> int:
    try:
        return max(0, int(os.environ.get("FREE_MAX_FPS", "30")))
    except ValueError:
        return 30


def _apply_rate_cap(env) -> None:
    cap = _free_max_fps() if env.get("WATERMARK") == "1" else 0
    if cap:
        env["CUT_MAX_FPS"] = str(cap)
    else:
        env.pop("CUT_MAX_FPS", None)


# main.py's options as this API writes them: name -> how many values follow.
_RESUME_OPTIONS = {
    "-i": 1, "--input": 1, "-u": 1, "--url": 1, "-o": 1, "--output": 1,
    "--keep-original": 0, "--skip-analysis": 0, "--format": 1, "--framing-method": 1,
    "--transcript": 1, "--source-audio-language": 1, "--highlight-discovery": 0,
    "--chat-offset": 1, "--audio-first": 0, "--prepare-only": 0, "--review-candidates": 0,
    "--replace-clip": 1, "--index-review-transcript": 0, "--fetch-windows": 0,
}
_RESUME_MULTI = {"--render-candidates"}  # one or more numbers


def _resumable_command(job_id, cmd):
    """A manifest's command, rebuilt as this API would write it, or None.

    The manifest is a file in the job's directory: the command in it was run
    as is, so a write into a job dir would have been code execution on the
    next restart. Only ``main.py`` under this interpreter (a reinstall may
    have moved the old one) with its own options is resumed, and every path
    it names stays in this job's directories. A command that passes is
    resumed exactly as written."""
    if not (isinstance(cmd, list) and len(cmd) >= 2
            and all(isinstance(part, str) for part in cmd)):
        return None
    # This server's interpreter, or a bare "python" looked up on PATH like any
    # command it runs; never a path the manifest chose.
    if cmd[0] != sys.executable and not re.fullmatch(r"python[0-9.]*", cmd[0]):
        return None
    start = 3 if cmd[1:3] == ["-u", "main.py"] else 2 if cmd[1] == "main.py" else None
    if start is None:
        return None
    allowed_roots = [os.path.realpath(OUTPUT_DIR), os.path.realpath(UPLOAD_DIR)]

    def inside(path):
        real = os.path.realpath(path)
        return any(real == root or real.startswith(root + os.sep) for root in allowed_roots)

    args = cmd[start:]
    at = 0
    while at < len(args):
        option = args[at]
        if option in _RESUME_MULTI:
            at += 1
            if at >= len(args) or not args[at].isdigit():
                return None
            while at < len(args) and args[at].isdigit():
                at += 1
            continue
        if option not in _RESUME_OPTIONS:
            return None
        count = _RESUME_OPTIONS[option]
        values = args[at + 1: at + 1 + count]
        if len(values) != count or any(v.startswith("-") and not _is_number(v) for v in values):
            return None
        if option in ("-i", "--input", "--transcript") and not inside(values[0]):
            return None
        if option in ("-o", "--output") and os.path.realpath(values[0]) != os.path.realpath(
                os.path.join(OUTPUT_DIR, job_id)):
            return None
        if option in ("-u", "--url") and not values[0].lower().startswith(("http://", "https://")):
            return None
        at += 1 + count
    return list(cmd)


def _is_number(text) -> bool:
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def _refuse_manifest(job_id):
    """Set aside a manifest whose command is not one this API writes: never
    run, kept for inspection under another name, out of later scans."""
    path = os.path.join(OUTPUT_DIR, job_id, _RESUME_FILE)
    print(f"🛑 Not resuming {job_id}: its manifest's command is not one this server writes "
          f"(kept as {_RESUME_FILE}.refused).")
    try:
        os.replace(path, path + ".refused")
    except OSError as e:
        print(f"⚠️ Could not set the manifest of {job_id} aside: {type(e).__name__}: {e}")


def _register_resumed(picked, *, environment=None, announce=True, on_enqueue=None) -> int:
    """Loop part of the resume scan: a record and a heap entry per picked
    manifest. The heap orders them by submission time, whatever order the
    directory listing gave."""
    resumed = 0
    # os.environ decodes every variable on each read: one snapshot per scan,
    # then a plain-dict copy per job (800 jobs: ~290 ms of loop time -> ~10).
    environment = dict(os.environ) if environment is None else environment
    for job_id, m in picked:
        if job_id in jobs:
            continue  # registered while the disk was being read
        user_id = m.get("user_id")
        reservation_id = m.get("reservation_id")
        attempts = int(m.get("attempts", 0))
        job_path = os.path.join(OUTPUT_DIR, job_id)
        # Rebuild env from scratch — the manifest holds no secrets. Managed
        # (cloud) jobs get the server key; self-host falls back to its env key.
        env = child_env(environment)
        if BILLING_ENABLED:
            try:
                from cloud import proxy_ledger as _pl
                if _pl.budget_exceeded_sync():
                    env.pop("PROXY_URL", None)  # daily paid-proxy budget hit
            except Exception as e:
                # Unknown budget: the paid route stays off rather than on.
                env.pop("PROXY_URL", None)
                print(f"⚠️ Resume {job_id}: paid-proxy budget unreadable, paid route off: "
                      f"{type(e).__name__}: {e}")
        if BILLING_ENABLED and user_id is not None:
            try:
                env["GEMINI_API_KEY"] = managed_keys.gemini_key()
            except Exception as e:
                print(f"⚠️ Resume {job_id}: managed Gemini key unavailable: {type(e).__name__}: {e}")
        elif not BILLING_ENABLED:
            kept = _resume_key(job_id)
            if kept:
                env["GEMINI_API_KEY"] = kept
        if m.get("watermark"):
            env["WATERMARK"] = "1"
            env["CLEAN_LAZY"] = "1"
        else:
            env.pop("WATERMARK", None)
            env.pop("CLEAN_LAZY", None)
        _apply_rate_cap(env)
        generation_options = m.get("generation_options")
        if isinstance(generation_options, dict):
            env.update({key: value for key, value in generation_options.items()
                        if key in _GENERATION_ENV and isinstance(value, str)
                        and _local_option(key, value)})
        partial = m.get("partial")
        _apply_source_cut(env, partial)
        _apply_light_source(env, bool(m.get("watermark")), partial,
                            remote_worker.source_url(m.get("cmd")))
        if m.get("source_cap_minutes"):
            env["SOURCE_CAP_MINUTES"] = str(m["source_cap_minutes"])
        else:
            env.pop("SOURCE_CAP_MINUTES", None)
        if m.get("skip_statics"):
            env["DOWNLOAD_SKIP_STATICS"] = "1"
        else:
            env.pop("DOWNLOAD_SKIP_STATICS", None)

        command = _resumable_command(job_id, m.get("cmd"))
        if command is None:
            _refuse_manifest(job_id)
            continue
        priority = int(m.get("priority", 2))
        # Whatever a remote worker was doing for the instance that held this
        # job is void now: its next call is refused and it drops the job. A
        # job cut during its delivery keeps the clips it is delivering.
        remote_worker.clear(job_path, purge=m.get("stage") != _DELIVERY_STAGE)
        jobs[job_id] = {
            'status': 'queued',
            'logs': _TimedLog([f"♻️ Resuming your video after a server update (attempt {attempts})."]),
            'cmd': command,
            'env': env,
            'output_dir': job_path,
            'user_id': None if user_id is None else user_id,
            'reservation_id': reservation_id,
            'watermark': bool(m.get("watermark")),
            'partial': partial or None,
            'webhook_url': m.get("webhook_url"),
            'webhook_secret': m.get("webhook_secret"),
            'base_url': m.get("base_url"),
            'via_api_key': bool(m.get("via_api_key")),
            'topup': bool(m.get("topup")),
            # It ran before (drain-cut, or an instance that died): its expiry
            # clock and its newest-first place count from that run.
            'last_run': float(m.get("run_started") or m.get("heartbeat") or 0) or None,
            # A manifest without a lane predates the lanes: normal lane.
            'lane': _queue_mode.lane_of_priority(_queue_mode.effective_priority(priority)),
            'submitted_at': float(m["submitted_at"] if m.get("submitted_at") is not None else time.time()),
            # Taken over from a manifest: if that manifest is gone by dispatch,
            # the instance that wrote it finished the job (_still_ours_to_run).
            'adopted': True,
        }
        if m.get("stage") == _DELIVERY_STAGE:
            # Rendered already, cut during its delivery: finish the delivery
            # (from the first step not done), never run main.py again.
            jobs[job_id]['logs'] = _TimedLog(["♻️ Finishing your video after a server update."])
            _resume_delivery_record(job_id, jobs[job_id], m)
            _pending_deliveries.append(job_id)
            resumed += 1
            continue
        if on_enqueue is None:
            _enqueue_job(job_id, priority)
        else:
            on_enqueue(job_id, priority)
        if user_id is not None:
            _owner_plan_pending.add(job_id)  # raised to the owner's plan now
        resumed += 1
    if resumed and announce:
        print(f"♻️  Re-enqueued {resumed} interrupted job(s) after restart.")
    return resumed


def _resume_interrupted_jobs() -> set:
    """Re-enqueue jobs that were mid-processing when the server last stopped.

    Runs after _recover_jobs_from_disk: a job whose clips already finished has a
    metadata JSON and is recovered as 'completed', so we only resume manifests
    with no metadata yet (analysis never finished). Also called periodically
    (_resume_scan, through ``_resume_interrupted_jobs_async``): a manifest
    another instance is heartbeating is left alone until that heartbeat goes
    stale, and a job this instance already holds is never enqueued twice.

    Returns the set of reservation ids for every manifest still on disk —
    resumed here or alive on the other instance — so the caller can keep them
    out of the orphaned-reservation refund. Does NO DB work — the DB engine
    isn't up yet at this point in startup. A poison job (too many attempts) is
    simply not resumed; its reservation is then refunded as a normal orphan.
    """
    keep, picked = _resume_candidates(set(jobs), time.time())
    _register_resumed(picked)
    _sweep_resume_keys()
    return keep


def _sweep_resume_keys():
    """Remove kept keys whose job has no manifest any more (a project deleted
    while queued, a job that ended on another path): a key lives only as long
    as a job that may resume with it."""
    if BILLING_ENABLED:
        return
    probe = _resume_key_path("00000000-0000-0000-0000-000000000000")
    directory = probe.parent if probe is not None else None
    if directory is None or not directory.is_dir():
        return
    for path in directory.iterdir():
        if not os.path.exists(os.path.join(OUTPUT_DIR, path.name, _RESUME_FILE)):
            _forget_resume_key(path.name)


async def _resume_interrupted_jobs_async() -> set:
    """The periodic resume scan: the manifests are read (and rewritten) in a
    worker thread; bounded registration batches yield to HTTP/status work."""
    keep, picked = await asyncio.to_thread(_resume_candidates, set(jobs), time.time())
    environment = dict(os.environ)
    resumed = 0
    pending = []
    try:
        for start in range(0, len(picked), 8):
            resumed += _register_resumed(picked[start:start + 8], environment=environment,
                announce=False, on_enqueue=lambda job_id, priority: pending.append((job_id, priority)))
            await asyncio.sleep(0)
    finally:
        # Do not dispatch from a partial batch before older/higher-priority
        # recovered jobs are visible. Preserve a cancellation made meanwhile.
        for job_id, priority in pending:
            if (jobs.get(job_id) or {}).get("status") == "queued":
                _enqueue_job(job_id, priority)
    if resumed:
        print(f"♻️  Re-enqueued {resumed} interrupted job(s) after restart.")
    _start_pending_deliveries()
    return keep


QUEUE_EXPIRED_LOG = ("❌ The free queue was too busy to start this video in time. "
                     "No minutes were used: submit it again whenever you like, "
                     "or skip the line with a plan.")
QUEUE_EXPIRED_RAN_LOG = ("❌ The free queue was too busy to finish this video in time. "
                         "No minutes were used: submit it again whenever you like, "
                         "or skip the line with a plan.")


_EXPIRED_MARKER = ".queue_expired"


def _expired_marker(job_id):
    return os.path.join(OUTPUT_DIR, job_id, _EXPIRED_MARKER)


def _expired_log(marker_text) -> str:
    return QUEUE_EXPIRED_RAN_LOG if str(marker_text).startswith("ran") else QUEUE_EXPIRED_LOG


def _remove_marker(path, tries=3) -> bool:
    for _ in range(tries):
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(0.05)
    return False


def _claim_expiry(last_runs: dict):
    """Worker thread: claim each job's expiry on the shared disk before
    anything is released. ``last_runs`` maps job id -> the last run this
    instance knows of (0 = never ran).

    - Manifest gone: the job ended on the other instance (or never had one):
      not claimed (``finished`` when its dir says it is done or gone, else
      ``keep``).
    - Running elsewhere, or run since we last knew: ``keep``.
    - Marker already there: the other instance claimed it (``elsewhere``).
    - Otherwise the marker is created exclusively (so two instances never
      both end it), the manifest is read again (a run that started meanwhile
      hands it back), and the manifest is dropped: ``claimed``. A marker that
      cannot be removed when handing back leaves the job ``stuck``, out of the
      queue until a later pass removes it, so dispatch never refuses a job
      whose reservation is still live.
    """
    out = {"claimed": [], "elsewhere": [], "keep": [], "finished": [], "stuck": []}

    def ran_since(m, last):
        return (_manifest_busy_elsewhere(m)
                or float(m.get("run_started") or 0) > float(last or 0) + 1)

    def gone(jid):
        d = os.path.join(OUTPUT_DIR, jid)
        return not os.path.isdir(d) or bool(glob.glob(os.path.join(d, "*_metadata.json")))

    for jid, last in last_runs.items():
        m = _read_manifest(jid)
        if m is None:
            out["finished" if gone(jid) else "keep"].append(jid)
            continue
        if ran_since(m, last):
            out["keep"].append(jid)
            continue
        marker = _expired_marker(jid)
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            out["elsewhere"].append(jid)
            continue
        except OSError:
            out["keep"].append(jid)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(f"{'ran' if last else 'unrun'} {int(time.time())}")
        m = _read_manifest(jid)
        if m is None or ran_since(m, last):
            out["keep" if _remove_marker(marker) else "stuck"].append(jid)
            continue
        _clear_resume_manifest(jid)
        out["claimed"].append(jid)
    return out


def _unstick_markers(job_ids) -> list:
    """Worker thread: retry removing markers left by a hand-back."""
    return [jid for jid in job_ids if _remove_marker(_expired_marker(jid))]


# Jobs handed back by a claim whose marker could not be removed yet:
# job id -> heap entry. Out of the queue until the marker is gone.
_unclaim_pending: dict = {}


# Seconds between two expiry notices: a jam ends hundreds of jobs in one
# pass, and the mailbox throttles bursts.
QUEUE_EXPIRED_EMAIL_GAP = float(os.environ.get("QUEUE_EXPIRED_EMAIL_GAP", "2"))
_expiry_notices: set = set()   # strong refs to the running notice tasks


async def _notify_queue_expired(job_ids) -> int:
    """Email the owners of free jobs the queue never reached: no minutes
    used, send it again. A job notice like clips-ready, so not for jobs sent
    with an API key (the webhook told them), and once per account
    (``lifecycle.claim``) however many of its videos expired. Returns how
    many were sent."""
    if not BILLING_ENABLED:
        return 0
    sent = 0
    for jid in job_ids:
        job = jobs.get(jid) or {}
        if not job.get('user_id') or job.get('via_api_key'):
            continue
        try:
            from cloud.database import session as cloud_session
            from cloud.models import User
            from cloud.emails import send_queue_expired_email
            from cloud import lifecycle as _lifecycle
            async with cloud_session() as s:
                user = await s.get(User, job['user_id'])
            if not user or not user.email:
                continue
            if not await _lifecycle.claim(user.id, "queue_expired"):
                continue
            await send_queue_expired_email(
                user.email, f"{_cloud_config.settings.frontend_url}/#app")
            sent += 1
        except Exception as e:
            print(f"⚠️  Queue-expired email error for {jid}: {type(e).__name__}")
        await asyncio.sleep(QUEUE_EXPIRED_EMAIL_GAP)
    return sent


def _expiry_clock(job) -> float:
    """When a queued job's 24 h start: the latest of its submission, the
    switching on of the mode (the jobs already waiting then get the whole
    window) and its last run (a drain-cut or retried video waits from there)."""
    return max(float(job.get('submitted_at') or 0),
               float(_queue_mode.enabled_since() or 0),
               _job_last_run(job))


async def _expire_starved_jobs(now=None) -> list:
    """End, cleanly, the free jobs that have waited ``ACTIVE_JOB_MAX_SECONDS``
    since ``_expiry_clock`` (only with the saturation mode on, where a lane
    serving its newest first, or the slow lane, can keep a job waiting; never
    before the mode's activation time is known). Paid jobs, top-up jobs
    included, sit above the free priorities and are never considered.

    The same end as any job that did not complete: off the heap, status
    ``failed`` with a line saying why, resume manifest dropped (so neither
    instance resumes it and the disk sweeps may age the dir out), reservation
    released (minutes back; a released reservation keeps the first-video
    grant for the retry), the caller's webhook told ``job.failed``. No
    clips-ready email (nothing completed) and not counted as a pipeline
    failure. A draining instance leaves its queue to the next one."""
    if not _saturation_on() or _draining:
        return []
    if _unclaim_pending:
        freed = await asyncio.to_thread(_unstick_markers, list(_unclaim_pending))
        for jid in freed:
            entry = _unclaim_pending.pop(jid)
            if (jobs.get(jid) or {}).get('status') == 'queued':
                job_queue.put_nowait(entry)
                _queue_changed()
    if _queue_mode.enabled_since() is None:
        return []
    now = time.time() if now is None else now
    heap = job_queue._queue
    cand = {}
    for prio, _key, jid in heap:
        if prio < _queue_mode.FREE_PRIORITY:
            continue
        job = jobs.get(jid)
        if not job or job.get('status') != 'queued' or jid in _running_jobs:
            continue
        if now - _expiry_clock(job) > ACTIVE_JOB_MAX_SECONDS:
            cand[jid] = _job_last_run(job)
    if not cand:
        return []
    # Off the heap before the disk is touched, so the worker cannot take one
    # while its claim is being made; the ones handed back are put again.
    entries = {e[2]: e for e in heap if e[2] in cand}
    heap[:] = [e for e in heap if e[2] not in cand]
    heapq.heapify(heap)
    for _ in entries:
        try:
            job_queue.task_done()  # each entry was put once and will not be got
        except ValueError:
            break
    _queue_changed()
    res = await asyncio.to_thread(_claim_expiry, {j: cand[j] for j in sorted(entries)})
    for jid in res["keep"]:
        job_queue.put_nowait(entries[jid])
    if res["keep"]:
        _queue_changed()
    for jid in res["stuck"]:
        _unclaim_pending[jid] = entries[jid]
    for jid in res["finished"]:
        # Ended on the other instance: /api/status answers from disk now.
        if (jobs.get(jid) or {}).get('status') == 'queued':
            jobs.pop(jid, None)
    for jid in res["claimed"] + res["elsewhere"]:
        job = jobs[jid]
        job['status'] = 'failed'
        job['queue_expired'] = True
        if job.get('logs') is not None:
            job['logs'].append(QUEUE_EXPIRED_RAN_LOG if cand[jid] else QUEUE_EXPIRED_LOG)
        _replacement_ended(jid)
    # Only the claimer settles and tells: one release, one job.failed.
    for jid in res["claimed"]:
        await _settle_reservation(jid, jobs[jid])
        await _autopilot_job_finished(jid, jobs[jid])
        await _notify_job_webhook(jid)
    # The normal lane's owners are told by email (the slow lane's would be
    # refused again by the brake): most left the tab hours ago.
    told = [jid for jid in res["claimed"] if entries[jid][0] == _queue_mode.FREE_PRIORITY]
    if told:
        task = asyncio.get_running_loop().create_task(_notify_queue_expired(told))
        _expiry_notices.add(task)
        task.add_done_callback(_expiry_notices.discard)
    if res["claimed"]:
        print(f"⌛ Expired {len(res['claimed'])} free job(s) that waited over "
              f"{ACTIVE_JOB_MAX_SECONDS // 3600} h in the queue.")
    return res["claimed"]


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


# A job dir older than JOB_RETENTION_SECONDS can still be alive: on a busy day
# a free job waits over an hour in the queue, and a long render runs past the
# hour too. The sweeps used to delete those by age alone, under the worker's
# feet: no clips, and the minute reservation stayed held until the 3 h stuck
# sweep (22-sep-2026: 21 free jobs lost that way, most of them the user's
# first). A manifest pins its dir for at most this long, so one nobody will
# ever resume cannot keep a directory on disk forever.
ACTIVE_JOB_MAX_SECONDS = int(os.environ.get("ACTIVE_JOB_MAX_SECONDS", str(24 * 3600)))


def _job_is_active(job_id, now=None) -> bool:
    """True while a job is queued or running here, or its resume manifest says
    it has not reached a terminal state yet (the other instance's jobs during a
    handover included). The disk sweeps must never touch such a job."""
    if job_id in _running_jobs or job_id in _delivering_jobs or _job_dir_in_flight(job_id):
        return True
    now = time.time() if now is None else now
    if (jobs.get(job_id) or {}).get('status') in ('queued', 'processing'):
        return True
    if job_id.startswith("saas_") and (saas_jobs.get(job_id[5:]) or {}).get("status") == "processing":
        return True
    try:
        age = now - os.path.getmtime(_manifest_path(job_id))
    except OSError:
        return False
    return age <= ACTIVE_JOB_MAX_SECONDS


def _manifest_reservations(running: set, queued: set, now: float) -> dict:
    """Worker thread: ``{reservation_id: alive_since}`` from every manifest.

    Queued here: alive now (the memory pass says so too). Running here or
    heartbeated by another instance: since the start of that run. Waiting for
    an instance to resume it: since it was last written or heartbeated.
    """
    live = {}
    for name in _manifest_names():
        m = _read_manifest(name)
        rid = (m or {}).get("reservation_id")
        if not rid:
            continue
        if name in queued:
            since = now
        elif name in running or _manifest_busy_elsewhere(m, now):
            since = float(m.get("run_started") or now)
        else:
            try:
                mtime = os.path.getmtime(_manifest_path(name))
            except OSError:
                continue
            since = max(mtime, float(m.get("heartbeat") or 0))
        live[str(rid)] = max(since, live.get(str(rid), since))
    return live


async def _live_reservation_ids(now=None) -> dict:
    """Reservations of jobs that are not over, for the metering sweeper, each
    with the moment it was last known to be moving (``alive_since``; the
    sweeper frees one alive too long as hung).

    Queued or running here, or with a resume manifest on the shared disk: that
    covers the other instance of a deploy (its running jobs have manifests)
    and jobs left for the next instance. A manifest is live whatever this
    instance's record says: a drain-cancelled job can read 'failed' here and
    still be resumed elsewhere with its reservation (it must never be
    refunded). A job queued here is never hung, however long the queue: only
    a run that does not end, or a manifest nobody takes, gets old. The memory
    is read here on the loop, the disk in a thread.
    """
    now = time.time() if now is None else now
    running = set(_running_jobs)
    queued, live = set(), {}
    for jid, j in list(jobs.items()):
        if jid in running:
            since = float(j.get('run_started') or now)
        elif j.get('status') in ('queued', 'processing'):
            since = now
            queued.add(jid)
        else:
            continue
        if j.get('reservation_id'):
            live[str(j['reservation_id'])] = since
    on_disk = await asyncio.to_thread(_manifest_reservations, running, queued, now)
    for rid, since in on_disk.items():
        live[rid] = max(since, live.get(rid, since))
    return live


def _upload_job_id(filename: str) -> str:
    """Source uploads are stored as ``<job_id>_<name>``."""
    return filename.split("_", 1)[0]


def _upload_is_live(filename: str, now=None) -> bool:
    """A source the sweeps must keep: its job is live, or it is an agent
    upload slot (``pending_<upload_id>_<name>``) that has not expired, still
    streaming in or waiting for /api/process. _sweep_pending_uploads expires
    those slots."""
    if filename.startswith("pending_"):
        slot = pending_uploads.get(_upload_job_id(filename[len("pending_"):]))
        return slot is not None and (time.time() if now is None else now) - slot["created"] <= UPLOAD_TTL_SECONDS
    return _job_is_active(_upload_job_id(filename), now)


def _output_jobs_size() -> int:
    """Bytes under OUTPUT_DIR that the size cap can free: the job dirs (and
    loose files), not the dot entries. Those are never purged by it, and one
    of them is the download cache (``.source_cache``, source_cache.py) with a
    cap of its own: counting it here would purge finished jobs to make room
    for files this cap may not delete."""
    total = 0
    try:
        names = os.listdir(OUTPUT_DIR)
    except OSError:
        return 0
    for name in names:
        if _not_a_job_dir(name):
            continue
        path = os.path.join(OUTPUT_DIR, name)
        try:
            total += _dir_size(path) if os.path.isdir(path) else os.path.getsize(path)
        except OSError:
            pass
    return total


def _not_a_job_dir(name) -> bool:
    """Dot entries of OUTPUT_DIR are the instances' shared state, never a job:
    the country database (``.geoip/``), the queue watch and mode files, the
    priority stamp, lock files. No sweep, size cap or purge touches them."""
    return str(name).startswith(".")


def _remove_work_dir(path):
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        if not os.path.lexists(path):
            return True
        print(f"⚠️ Could not fully remove {Path(path).name}")
        return False
    except OSError as error:
        print(f"⚠️ Could not remove {Path(path).name} ({type(error).__name__})")
        return False
    return True


def _forget_work_dir(name):
    jobs.pop(name, None)
    if name.startswith("saas_"):
        entry = saas_jobs.get(name[5:])
        if entry and entry.get("status") in ("completed", "failed"):
            saas_jobs.pop(name[5:], None)


def _active_render_lease(job_id, now):
    if not _is_uuid_id(job_id):
        return False
    for marker in Path(OUTPUT_DIR, job_id).glob(f"{_RENDER_LEASE_PREFIX}*"):
        if not _is_uuid_id(marker.name.removeprefix(_RENDER_LEASE_PREFIX)):
            continue
        with suppress(FileNotFoundError):
            if now - marker.stat().st_mtime <= ACTIVE_JOB_MAX_SECONDS:
                return True
    return False


@contextmanager
def _sweep_hold(job_id):
    """Yields whether a sweep may remove ``job_id``'s files now, holding the
    project's exclusive lease meanwhile. An edit, reframe or dub holds the
    shared lease (and the clip's re-render lock) for minutes before it writes
    anything, so the directory's mtime alone said "old" mid-request and the
    sweep removed the project under it. delete_project honours both; so do
    the sweeps now."""
    lock = _rerender_locks.get(job_id)
    if lock is not None and lock.locked():
        yield False
        return
    try:
        lease = project_files.lock(OUTPUT_DIR, job_id, exclusive=True)
    except project_files.Busy:
        yield False
        return
    try:
        yield True
    finally:
        if lease is not None:
            lease.close()


def _sweep_expired_job_dirs(now):
    """Drop job dirs older than JOB_RETENTION_SECONDS, except live jobs."""
    if JOB_RETENTION_SECONDS <= 0:
        return
    for job_id in os.listdir(OUTPUT_DIR):
        # Not a job: the thumbnails dir backs a StaticFiles mount, so
        # deleting it would 500 every /thumbnails request until reboot.
        if (job_id == os.path.basename(THUMBNAILS_DIR) or _not_a_job_dir(job_id)
                or job_id == "actor_uploads" or job_id.startswith("saas_actors_")):
            continue
        job_path = os.path.join(OUTPUT_DIR, job_id)
        if not os.path.isdir(job_path):
            continue
        try:
            expired = now - os.path.getmtime(job_path) > JOB_RETENTION_SECONDS
        except OSError:
            continue
        if not expired or _job_is_active(job_id, now) or _active_render_lease(job_id, now):
            continue
        with _sweep_hold(job_id) as free:
            if free and _remove_work_dir(job_path):
                _forget_work_dir(job_id)
                print(f"🧹 Purged old job: {job_id}")


def _sweep_expired_uploads(now):
    """Drop source uploads older than JOB_RETENTION_SECONDS, except the source
    of a job that is still queued or running."""
    if JOB_RETENTION_SECONDS <= 0:
        return
    for filename in os.listdir(UPLOAD_DIR):
        file_path = os.path.join(UPLOAD_DIR, filename)
        try:
            if (now - os.path.getmtime(file_path) > JOB_RETENTION_SECONDS
                    and not _upload_is_live(filename, now)):
                os.remove(file_path)
        except Exception:
            pass


def _job_dir_is_fresh(job_id, now=None) -> bool:
    """The job's output dir was written within OUTPUT_CAP_GRACE_SECONDS: its
    clips just came out or someone is editing them, so the size caps leave
    the job and its source alone."""
    try:
        mtime = os.path.getmtime(os.path.join(OUTPUT_DIR, job_id))
    except OSError:
        return False
    return (time.time() if now is None else now) - mtime < OUTPUT_CAP_GRACE_SECONDS


def _enforce_uploads_size_cap():
    """Delete the oldest source uploads while UPLOAD_DIR is over UPLOADS_MAX_GB.

    Sources are only needed while a job runs (and for the preview afterwards),
    but they're the biggest files on disk — up to MAX_FILE_SIZE_MB each. The
    source of a job whose clips are fresh stays (_job_dir_is_fresh): with the
    queued jobs alone over the cap, every upload went minutes after its job
    ended, and with it the source preview and every edit that cuts from it.
    """
    if not BILLING_ENABLED and JOB_RETENTION_SECONDS <= 0:
        return
    cap = UPLOADS_MAX_GB * 1024 ** 3
    if cap <= 0:
        return
    used = _dir_size(UPLOAD_DIR)
    if used <= cap:
        return
    files = []
    for name in os.listdir(UPLOAD_DIR):
        p = os.path.join(UPLOAD_DIR, name)
        if (os.path.isfile(p) and not _upload_is_live(name)
                and not _job_dir_is_fresh(_upload_job_id(name))):
            try:
                files.append((os.path.getmtime(p), p, os.path.getsize(p)))
            except OSError:
                pass
    files.sort()
    print(f"🧹 Uploads at {used / 1024**3:.1f} GB (cap {UPLOADS_MAX_GB} GB) — trimming.")
    for _mtime, path, size in files:
        if used <= cap:
            break
        try:
            os.remove(path)
            used -= size
            print(f"🧹 Size cap: removed upload {os.path.basename(path)}")
        except OSError:
            pass


def _enforce_output_size_cap():
    """Delete the oldest job dirs while OUTPUT_DIR is over OUTPUT_MAX_GB.
    Live jobs and dirs touched within OUTPUT_CAP_GRACE_SECONDS are kept, so
    the directory can sit over the cap by what those hold."""
    if not BILLING_ENABLED and JOB_RETENTION_SECONDS <= 0:
        return
    cap = OUTPUT_MAX_GB * 1024 ** 3
    if cap <= 0:
        return
    used = _output_jobs_size()
    if used <= cap:
        return
    thumbs = os.path.basename(THUMBNAILS_DIR)
    fresh_after = time.time() - OUTPUT_CAP_GRACE_SECONDS
    candidates = []
    for job_id in os.listdir(OUTPUT_DIR):
        if job_id == thumbs or _not_a_job_dir(job_id):
            continue
        p = os.path.join(OUTPUT_DIR, job_id)
        if os.path.isdir(p) and not _job_is_active(job_id):
            try:
                mtime = os.path.getmtime(p)
            except OSError:
                continue
            if mtime <= fresh_after:
                candidates.append((mtime, p, job_id))
    candidates.sort()  # oldest first
    print(f"🧹 Output dir at {used / 1024**3:.1f} GB (cap {OUTPUT_MAX_GB} GB) — trimming.")
    for _mtime, path, job_id in candidates:
        if used <= cap:
            break
        size = _dir_size(path)
        with _sweep_hold(job_id) as free:
            removed = (free and not _job_is_active(job_id)
                       and not _active_render_lease(job_id, time.time()) and _remove_work_dir(path))
        if not removed:
            continue
        _forget_work_dir(job_id)
        used -= size
        print(f"🧹 Size cap: purged {job_id} ({size / 1024**2:.0f} MB)")


def _sweep_retained_sources(now=None):
    """Delete retained downloads older than SOURCE_RETENTION_SECONDS.

    Only the ``source_video`` a URL job kept in its own directory: an upload is
    the user's own file and ages out with the job like everything else. Yields
    the job ids it emptied. A no-op unless the knob is set below the job clock.
    """
    if SOURCE_RETENTION_SECONDS <= 0 or (JOB_RETENTION_SECONDS > 0 and SOURCE_RETENTION_SECONDS >= JOB_RETENTION_SECONDS):
        return
    now = time.time() if now is None else now
    for job_id in os.listdir(OUTPUT_DIR):
        if job_id == os.path.basename(THUMBNAILS_DIR) or _not_a_job_dir(job_id):
            continue
        try:
            metas = glob.glob(os.path.join(OUTPUT_DIR, job_id, "*_metadata.json"))
            if not metas:
                continue
            with open(metas[0]) as f:
                name = json.load(f).get('source_video')
            if not name:
                continue
            src = os.path.join(OUTPUT_DIR, job_id, os.path.basename(name))
            if not (os.path.exists(src)
                    and now - os.path.getmtime(src) > SOURCE_RETENTION_SECONDS):
                continue
            # Like the other sweeps: never under a job still running (main.py
            # writes its metadata early, and a resumed job has it) or an edit
            # reading its source.
            if _job_is_active(job_id, now) or _active_render_lease(job_id, now):
                continue
            with _sweep_hold(job_id) as free:
                if not free:
                    continue
                os.remove(src)
            yield job_id
        except Exception:
            continue


async def cleanup_jobs():
    """Background task to remove old jobs and files."""
    import time
    print("🧹 Cleanup task started.")
    while True:
        try:
            await asyncio.sleep(300) # Check every 5 minutes
            now = time.time()
            
            # Simple directory cleanup based on modification time
            # Check OUTPUT_DIR
            # Disk walks and rmtree of whole job dirs: in a thread, so the
            # API keeps answering while they run.
            await asyncio.to_thread(_sweep_expired_job_dirs, now)

            for job_id in await asyncio.to_thread(lambda: list(_sweep_retained_sources(now))):
                print(f"🧹 Dropped retained source for job {job_id}")

            # Hard disk cap. The time-based sweep above bounds the *age* of what
            # we keep, not its size: a burst of long videos can fill the volume
            # inside one retention window. Drop the oldest jobs until we're back
            # under the cap — clips are already archived to R2 and get restored
            # on demand, so this only costs a re-download.
            await asyncio.to_thread(_enforce_output_size_cap)
            await asyncio.to_thread(_enforce_uploads_size_cap)

            for job_id, entry in list(saas_jobs.items()):
                if entry.get("status") in ("completed", "failed") and not os.path.isdir(entry["output_dir"]):
                    saas_jobs.pop(job_id, None)
            await asyncio.to_thread(_sweep_thumbnail_sessions, now)
            await asyncio.to_thread(_sweep_actor_uploads, now)
            expired_renders = await asyncio.to_thread(operation_status.purge, OUTPUT_DIR, now)
            await asyncio.to_thread(_remove_expired_renders, expired_renders)
            await asyncio.to_thread(source_cache.prune, now)
            await asyncio.to_thread(source_cache.prune_light, now)
            await asyncio.to_thread(source_cache.prune_staged_audio, OUTPUT_DIR)
            await asyncio.to_thread(rate_limit.purge, OUTPUT_DIR, now)
            _prune_account_buckets()

            # Agent upload slots: expire with their file (the file sweep below
            # removes it; a slot whose file is gone or too old is dropped).
            for uid in _sweep_pending_uploads(now):
                print(f"🧹 Expired agent upload slot {uid}")

            # Cleanup Uploads
            await asyncio.to_thread(_sweep_expired_uploads, now)

        except Exception as e:
            print(f"⚠️ Cleanup error: {e}")

BRAKE_CLIPS_LOG = ("⏳ The free queue is very busy right now, so this video gets its "
                   "{n} best clips. Plans get every clip and skip the line.")
FREE_CLIPS_LOG = ("⏳ On the free plan a video gets its {n} best clips. "
                  "Plans get every clip and skip the line.")


def _apply_brake_clips(job, cap=None, log=BRAKE_CLIPS_LOG):
    """A slow-lane free job dispatched while the brake is on renders at most
    ``SLOW_LANE_BRAKE_CLIPS`` clips. Through ``CLIP_TARGET_MIN/MAX`` like the
    user's own ``target_clips``: the scoring pass still ranks every window,
    the floor stays enforced in code (here equal to the cap) and the extra
    clips are dropped by score (``trim_to_best``). Decided at dispatch, so a
    job resumed after the brake let go gets the full set. ``cap``/``log``:
    another cap decided at dispatch (``_cap_clips_at_dispatch``)."""
    if not job or job.get('env') is None:
        return
    if cap is None:
        cap = _queue_mode.limits()["brake_clips"]
    env = job['env']
    try:
        cap = min(cap, int(env["CLIP_TARGET_MAX"])) if env.get("CLIP_TARGET_MAX") else cap
        low = min(cap, int(env["CLIP_TARGET_MIN"])) if env.get("CLIP_TARGET_MIN") else cap
    except ValueError:
        low = cap
    env["CLIP_TARGET_MAX"] = str(cap)
    env["CLIP_TARGET_MIN"] = str(low)
    job['clips_capped'] = cap
    logs = job.get('logs')
    if logs is not None:
        logs.append(log.format(n=cap))


def _light_source_link(url) -> bool:
    """A link light_source.py can fetch windows for: YouTube only."""
    from urllib.parse import urlparse
    try:
        host = (urlparse(str(url or "")).hostname or "").lower()
    except ValueError:
        return False
    return host in ("youtube.com", "youtu.be") or host.endswith((".youtube.com",))


# A partial job's light copy is the whole video at a seventh to a fifteenth of
# the bytes per minute (fast-moving footage is the dear end), while the whole
# download it replaces reads only up to the stretch's end once the video is
# far longer (main.py's ranged fetch). Past this many times the stretch's
# reach, that ranged fetch can be the cheaper one (measured in production: a
# 4 h video for 20 min cost about the same either way at 12 times).
try:
    LIGHT_PARTIAL_MAX_RATIO = float(os.environ.get("LIGHT_PARTIAL_MAX_RATIO", "5") or 5)
except ValueError:
    LIGHT_PARTIAL_MAX_RATIO = 5.0


def _light_partial_ok(partial) -> bool:
    """Whether a partial job is cheaper with a light copy of the whole video
    than with today's download (see ``LIGHT_PARTIAL_MAX_RATIO``)."""
    if not partial:
        return True
    try:
        total = float(partial.get("total_minutes") or 0)
        if partial.get("end_seconds") is not None:
            reach = float(partial["end_seconds"]) / 60.0
        else:
            reach = float(partial.get("processed_minutes") or 0)
    except (TypeError, ValueError):
        return False
    return total > 0 and reach > 0 and total <= LIGHT_PARTIAL_MAX_RATIO * reach


def _apply_light_source(env, free, partial, url=None):
    """Download a light copy and fetch only the clips' windows in full quality
    (light_source.py) for eligible YouTube links: free jobs when
    ``FREE_LIGHT_SOURCE=1`` and paid jobs when ``PAID_LIGHT_SOURCE=1``.
    Partial jobs also qualify while the light copy of the whole video is the
    cheaper fetch (``_light_partial_ok``). Never with on-screen discovery
    (``CLIP_VISUAL_DISCOVERY``: it watches the whole source). Uploads never run
    light: an upload has no windows to fetch, and main.py reads
    ``LIGHT_SOURCE`` with ``-i`` as a remote worker's light job (it would wait
    for windows nobody sends). A remote worker is sent the light copy only if
    it asks for windows (``_remote_light_source``)."""
    want_free = free and os.environ.get("FREE_LIGHT_SOURCE", "").strip() == "1"
    want_paid = (not free) and os.environ.get("PAID_LIGHT_SOURCE", "").strip() == "1"
    if ((want_free or want_paid) and env.get("CLIP_VISUAL_DISCOVERY") != "1"
            and _light_partial_ok(partial) and _light_source_link(url)):
        env["LIGHT_SOURCE"] = "1"
    else:
        env.pop("LIGHT_SOURCE", None)


def _cap_clips_at_dispatch(job, priority):
    """The clip caps of a free job, decided when it is dispatched (here or to
    the remote worker) so a job already waiting gets today's setting: the
    free plan's own cap (``FREE_MAX_CLIPS``, or ``FREE_QUIET_MAX_CLIPS`` while
    the queue is short; never a job that carries no mark
    or whose owner bought a top-up) and the slow lane's brake, whichever is
    lower."""
    if not job or priority is None or priority < _queue_mode.FREE_PRIORITY:
        return
    cap, log = 0, FREE_CLIPS_LOG
    if job.get('watermark') and not job.get('topup'):
        cap = _queue_mode.free_clip_cap()
    if priority >= _queue_mode.SLOW_PRIORITY and _queue_mode.brake_active():
        brake = _queue_mode.limits()["brake_clips"]
        if not cap or brake < cap:
            cap, log = brake, BRAKE_CLIPS_LOG
    if cap:
        _apply_brake_clips(job, cap, log)


async def process_queue():
    """Background worker to process jobs from the queue with concurrency limit."""
    print(f"🚀 Job Queue Worker started with {MAX_CONCURRENT_JOBS} concurrent slots.")
    while True:
        try:
            # Wait for a job (priority, seq, job_id) — lowest priority first.
            _priority, _seq, job_id = await job_queue.get()
            _queue_changed()

            if (jobs.get(job_id) or {}).get('cancelled') or job_id in _running_jobs:
                # Withdrawn by its owner while queued (delivered as cancelled
                # already, POST /api/jobs/{id}/cancel), or the stale entry of a
                # job queued again since and already running: nothing to run.
                job_queue.task_done()
                continue

            if _draining:
                # Leave it on disk for the next instance (manifest, no heartbeat).
                print(f"⏸️ Draining — leaving {job_id} for the next instance.")
                job_queue.task_done()
                continue

            # Acquire semaphore slot (waits if max jobs are running)
            _admitting.add(job_id)
            await concurrency_semaphore.acquire()
            if _draining:
                _admitting.discard(job_id)
                concurrency_semaphore.release()
                job_queue.task_done()
                print(f"⏸️ Draining — leaving {job_id} for the next instance.")
                continue
            # The old container may still be draining its jobs on this GPU.
            await _wait_for_shared_gpu()
            _admitting.discard(job_id)
            if (jobs.get(job_id) or {}).get('cancelled') or job_id in _running_jobs:
                concurrency_semaphore.release()
                job_queue.task_done()
                continue
            if _draining:
                concurrency_semaphore.release()
                job_queue.task_done()
                print(f"⏸️ Draining — leaving {job_id} for the next instance.")
                continue
            # The old instance of a deploy learns of the new one every few
            # seconds; asking again here, right before running, keeps it from
            # starting a job the new instance has just adopted too.
            if _check_instance_marker() or _draining or not _still_ours_to_run(job_id):
                concurrency_semaphore.release()
                job_queue.task_done()
                if not _draining:
                    # Gone from memory: the periodic resume scan adopts it
                    # again if the instance running it dies.
                    jobs.pop(job_id, None)
                    print(f"⏭️ {job_id} is running or done on another instance: not run here.")
                else:
                    print(f"⏸️ Draining — leaving {job_id} for the next instance.")
                continue
            print(f"🔄 Acquired slot for job: {job_id}")
            _cap_clips_at_dispatch(jobs.get(job_id), _priority)
            _running_jobs.add(job_id)
            if job_id in jobs:
                jobs[job_id]['run_started'] = time.time()
            _touch_manifest(job_id, started=True)
            if os.path.exists(_expired_marker(job_id)):
                # The other instance of a deploy ended it as starved a moment
                # ago (and released its reservation): do not run it.
                _running_jobs.discard(job_id)
                concurrency_semaphore.release()
                job_queue.task_done()
                if job_id in jobs:
                    jobs[job_id]['status'] = 'failed'
                    jobs[job_id]['queue_expired'] = True
                    _replacement_ended(job_id)
                    try:
                        with open(_expired_marker(job_id)) as f:
                            kind = f.read()
                    except OSError:
                        kind = ""
                    jobs[job_id]['logs'].append(_expired_log(kind))
                continue

            # Process in background task to not block the loop (allowing other slots to fill)
            asyncio.create_task(run_job_wrapper(job_id))
            
        except Exception as e:
            print(f"❌ Queue dispatch error: {e}")
            await asyncio.sleep(1)

# Monthly proxy bandwidth counter (in-memory; an alert threshold, not a bill —
# losing it on a deploy just means the alert re-arms from 0 mid-month).
_proxy_month = {"month": None, "bytes": 0, "alerted": False}
PROXY_ALERT_GB = 100


def _job_source_url(job) -> Optional[str]:
    """The ``-u`` argument of the job's main.py command, if it was a URL job."""
    cmd = list((job or {}).get('cmd') or [])
    # The command is ``python -u main.py -u <url>``: skip past the script
    # name first or the interpreter's own ``-u`` flag is what gets matched.
    start = next((i + 1 for i, a in enumerate(cmd) if str(a).endswith('main.py')), 0)
    for i in range(start, len(cmd) - 1):
        if cmd[i] in ('-u', '--url'):
            return cmd[i + 1]
    return None


async def _track_proxy_usage(job_id):
    job = jobs.get(job_id) or {}
    # Durable trail + Telegram page whenever the per-GB proxy carried bytes
    # (cloud mode only: self-host has no DB and pays nobody per GB).
    if BILLING_ENABLED and job.get('proxy_route'):
        try:
            from cloud import proxy_ledger as _pl
            await _pl.record_download(job_id, job.get('proxy_route'), _job_source_url(job))
        except Exception as e:
            print(f"⚠️ proxy ledger failed for {job_id}: {e}")
    nbytes = job.get('proxy_bytes') or 0
    if not nbytes:
        return
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    if _proxy_month["month"] != month:
        _proxy_month.update(month=month, bytes=0, alerted=False)
    _proxy_month["bytes"] += nbytes
    gb = _proxy_month["bytes"] / 1e9
    if gb >= PROXY_ALERT_GB and not _proxy_month["alerted"] and _alerts:
        _proxy_month["alerted"] = True
        try:
            await _alerts.send_admin_alert(
                "Proxy bandwidth threshold",
                f"Managed downloads have used {gb:.1f} GB of proxy bandwidth in {month} "
                f"(threshold {PROXY_ALERT_GB} GB). Review free-plan usage.",
            )
        except Exception as e:
            print(f"⚠️ Proxy alert failed: {e}")


def _release_slot(job_id):
    """The job left the running set: free what it held. A remote job held a
    worker slot, never one of the GPU's."""
    _running_jobs.discard(job_id)
    if job_id in _remote_jobs:
        _remote_jobs.discard(job_id)
    else:
        concurrency_semaphore.release()
    job_queue.task_done()


def _stopped_by_shutdown(job) -> bool:
    """Whether a job that did not complete while the server stops may have
    been ended by the stop itself (left for the next instance), rather than
    failing on its own (delivered as failed, its reservation released).

    The job's process runs in its own session: the stop's signal does not
    reach it, so a process that exited with a code of its own (> 0) failed
    for a real reason, and re-running it on the next instance only repeated
    a permanent failure with the minutes held. A process killed by a signal
    (< 0) or with no exit code recorded may have been the stop's doing."""
    code = job.get('exit_code')
    if job.get('timed_out') or job.get('cancelled'):
        return False
    return not (isinstance(code, int) and code > 0)


async def run_job_wrapper(job_id):
    """Wrapper to run job and release semaphore"""
    # Keep the record itself: run_job writes its status into this same dict,
    # and if the entry is dropped from ``jobs`` mid-run the reservation must
    # still be settled (released) instead of staying held for hours.
    job = jobs.get(job_id)
    started = time.monotonic()
    try:
        try:
            if job:
                await run_job(job_id, job)
                # The queue's ETA measures this host's slots.
                if job.get('status') == 'completed' and job_id not in _remote_jobs:
                    _record_job_duration(time.monotonic() - started)
        except asyncio.CancelledError:
            # Leave the manifest intact so the next instance can resume.
            print(f"♻️ Server stopping: leaving {job_id} for the next instance.")
            raise
        except Exception as error:
            print(f"❌ Job wrapper error {job_id}: {error}")
        if _stopping and job and job.get('status') != 'completed' and _stopped_by_shutdown(job):
            print(f"♻️ Server stopping: leaving {job_id} for the next instance.")
            return
        if _should_auto_retry(job):
            _schedule_auto_retry(job_id, job)
            print(f"🔁 Auto-retry scheduled for job {job_id}.")
            return
        # Stamp the delivery stage while the job still holds its slot so a
        # drain or a scan always sees the job in one of the running sets.
        if job is not None and job.get("status") not in (candidate_review.STATUS, "paused"):
            _begin_delivery(job_id, job)
    finally:
        _release_slot(job_id)
        print(f"✅ Released slot for job: {job_id}")
    if job is not None and job.get("status") in (candidate_review.STATUS, "paused"):
        return
    if job is not None:
        await _deliver_job(job_id, job)
    else:
        _clear_resume_manifest(job_id)


# --- Delivery, outside the GPU slot -------------------------------------------
# A finished job still has to settle its minutes, upload its clips to R2, be
# unmarked if its owner paid meanwhile and tell the caller (webhook, email).
# That used to run while the job held its GPU slot, so the card sat idle for it
# on every job. Now it runs after the slot is released, at most
# DELIVERY_CONCURRENCY at a time (a slow R2 queues deliveries instead of piling
# up uploads), and:
#   * the user sees 'processing' until the clips are archived and unmarked
#     (``_presented_status``): no finished job with half of its delivery done;
#   * the resume manifest stays on disk, stamped ``stage: delivering`` with the
#     outcome and each step done, and is heartbeated, until the last step: a
#     drain waits for deliveries like for running jobs, and a delivery cut
#     anyway (drain timeout, killed container) is resumed by the next instance
#     from the first step not done, without running main.py again.
def _env_int(name, default, minimum=0):
    try:
        return max(minimum, int(os.environ.get(name, str(default)).strip()))
    except (TypeError, ValueError):
        return default


DELIVERY_CONCURRENCY = _env_int("DELIVERY_CONCURRENCY", 4, minimum=1)
_delivery_semaphore = asyncio.Semaphore(DELIVERY_CONCURRENCY)
_delivering_jobs: set = set()        # job ids whose delivery has not ended here
_pending_deliveries: list = []       # resumed deliveries waiting for the DB (boot)
_DELIVERY_STAGE = "delivering"
# Steps in order; the job reads finished to the user after the step named by
# _DELIVERY_VISIBLE_AFTER, before anything tells the caller (webhook, email),
# so a caller that polls on the webhook already reads 'completed'.
_DELIVERY_STEPS = (
    # Commit the minutes on success, release them otherwise.
    ("settle", lambda jid, job: _settle_step(jid, job)),
    # The completed clips to the user's durable R2 library (history).
    ("archive", lambda jid, job: _archive_managed_job(jid)),
    # Rendered for the free plan but the owner pays now: deliver it clean.
    ("unmark", lambda jid, job: _unmark_if_owner_paid(jid, job)),
    # Autopilot bookkeeping + autopublish (before the clips-ready email,
    # which it replaces for its own jobs).
    ("autopilot", lambda jid, job: _autopilot_job_finished(jid, job)),
    # The caller's webhook (after the archive, so durable links exist).
    ("webhook", lambda jid, job: _notify_job_webhook(jid)),
    # Operational alerting (proxy out of credits / failures) and analytics.
    ("alert", lambda jid, job: _record_job_alert(jid)),
    # Proxy bandwidth for the monthly cost alert.
    ("proxy", lambda jid, job: _track_proxy_usage(jid)),
    # Tell the owner their clips are ready (once per job).
    ("email", lambda jid, job: _notify_clips_ready(jid)),
    # Telegram pulse for a paid user's clips.
    ("activity", lambda jid, job: _notify_clip_activity(jid)),
)
_DELIVERY_VISIBLE_AFTER = "unmark"


def _stamp_delivery(job_id, job, done):
    """Write the delivery stage into the job's manifest: outcome, the files
    main.py announced, the error text of a failed job and the steps done, so
    another instance can finish the delivery. No manifest: nothing to do."""
    m = _read_manifest(job_id)
    if m is None:
        return
    m["stage"] = _DELIVERY_STAGE
    m["outcome"] = job.get('status') if job.get('status') in ('completed', 'failed') else 'failed'
    m["ready_files"] = {str(k): v for k, v in (job.get('ready_files') or {}).items()}
    if m["outcome"] != 'completed':
        m["error"] = _job_error_text(list(job.get('logs') or []))[-500:]
    m["delivered"] = sorted(done)
    m["heartbeat"] = time.time()
    m["instance"] = INSTANCE_ID
    try:
        write_json_atomic(_manifest_path(job_id), m)
    except Exception as e:
        print(f"⚠️ Could not stamp the delivery of {job_id}: {e}")


def _begin_delivery(job_id, job):
    """Enter the delivery stage (on the loop, before the slot is released)."""
    _delivering_jobs.add(job_id)
    job['delivering'] = True
    _stamp_delivery(job_id, job, set(job.get('delivered') or ()))


async def _delivery_heartbeat(job_id):
    while True:
        await asyncio.sleep(HEARTBEAT_EVERY)
        _touch_manifest(job_id)


async def _deliver_job(job_id, job):
    """Run the delivery steps not done yet, then drop the manifest. Each step
    already guards its own errors; one that raises anyway is logged and the
    delivery goes on. Cancelled (the process is going away): the manifest
    stays, so the next instance finishes the delivery."""
    if job_id not in _delivering_jobs:
        _begin_delivery(job_id, job)
    done = set(job.get('delivered') or ())
    heartbeat = asyncio.create_task(_delivery_heartbeat(job_id))
    cancelled = False
    unfinished = False
    try:
        async with _delivery_semaphore:
            for name, step in _DELIVERY_STEPS:
                if name not in done:
                    try:
                        await step(job_id, job)
                    except asyncio.CancelledError:
                        raise
                    except _StepMustRepeat as e:
                        # Not done: the manifest stays at this step and the
                        # next resume scan picks the delivery up from here.
                        print(f"❌ Delivery of {job_id} stopped at {name}, kept for the next "
                              f"resume scan: {e}")
                        unfinished = True
                        break
                    except Exception as e:
                        print(f"⚠️ Delivery step {name} failed for {job_id}: {type(e).__name__}: {e}")
                    done.add(name)
                    job['delivered'] = sorted(done)
                    _stamp_delivery(job_id, job, done)
                if name == _DELIVERY_VISIBLE_AFTER:
                    job.pop('delivering', None)
    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        heartbeat.cancel()
        if not cancelled and not unfinished:
            _clear_resume_manifest(job_id)
            job.pop('delivering', None)
        _delivering_jobs.discard(job_id)
    if unfinished:
        _deliver_again_later(job_id, job)


# A delivery stopped at a step that must not be skipped (the settle) is tried
# again from that step while this instance holds the job (the resume scan
# skips jobs in memory), for about an hour; then an admin alert says so and
# the manifest stays for the next instance.
DELIVERY_RETRY_SECONDS = 300
DELIVERY_RETRY_LIMIT = 12


def _deliver_again_later(job_id, job):
    attempts = int(job.get('delivery_retries') or 0) + 1
    job['delivery_retries'] = attempts
    if attempts > DELIVERY_RETRY_LIMIT:
        print(f"❌ Delivery of {job_id} still unfinished after {DELIVERY_RETRY_LIMIT} tries; "
              "its manifest is kept for the next instance.")
        if _alerts:
            task = asyncio.get_running_loop().create_task(_alerts.send_admin_alert(
                "Job delivery stuck",
                f"A finished job could not settle its minutes after {DELIVERY_RETRY_LIMIT} tries "
                "(database unreachable?). It is kept and settles on the next restart.",
                urgent=True))
            _webhook_tasks.add(task)
            task.add_done_callback(_webhook_tasks.discard)
        return

    async def later():
        try:
            await asyncio.sleep(DELIVERY_RETRY_SECONDS)
        except asyncio.CancelledError:
            return  # shutting down: the manifest stays for the next instance
        if jobs.get(job_id) is job and job_id not in _delivering_jobs:
            await _deliver_job(job_id, job)

    # Not in _webhook_tasks: a drain must not wait out this sleep (the
    # manifest carries the delivery to the next instance).
    task = asyncio.get_running_loop().create_task(later())
    _delivery_retry_tasks.add(task)
    task.add_done_callback(_delivery_retry_tasks.discard)


_delivery_retry_tasks: set = set()


def _result_from_disk(job_id, output_dir):
    """The result of a job whose main.py exited 0, rebuilt from its dir (the
    clips main.py announced, or the canonical files). None: nothing rendered."""
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        return None
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
    rendered, _missing = _clips_actually_rendered(
        job_id, output_dir, base_name, data.get('shorts', []))
    if not rendered:
        return None
    return {'clips': rendered, 'cost_analysis': data.get('cost_analysis'), **_result_notes(data)}


def _result_notes(data):
    """How the clips were chosen, for the results page: how many were asked
    for, how many the source gave and why (gaming_moments.report)."""
    selection = data.get("selection")
    out = {"selection": selection} if isinstance(selection, dict) else {}
    if not BILLING_ENABLED:
        # How many moments a clip can still be replaced with (regenerate.py),
        # and what the last replacement did. Read back from the job's own
        # metadata: a count and a short message, shown as text.
        if isinstance(data.get("reserve"), list):
            out["reserve_left"] = len(data["reserve"])
        last = data.get("replacement")
        if (isinstance(last, dict) and type(last.get("clip")) is int
                and last.get("status") in ("replaced", "none", "failed")):
            out["replacement"] = {"clip": last["clip"], "status": last["status"],
                                  "message": " ".join(str(last.get("message") or "").split())[:300]}
    return out


def _resume_delivery_record(job_id, job, m):
    """Turn a resumed record into a delivery: outcome from the manifest, the
    result from the disk. Called with ``jobs[job_id]`` already set."""
    job['ready_files'] = {}
    for k, v in (m.get("ready_files") or {}).items():
        try:
            job['ready_files'][int(k)] = v
        except (TypeError, ValueError):
            pass
    job['delivered'] = list(m.get("delivered") or [])
    job['delivering'] = True
    status = m.get("outcome") if m.get("outcome") in ('completed', 'failed') else 'failed'
    if status == 'completed':
        try:
            job['result'] = _result_from_disk(job_id, job['output_dir'])
        except Exception as e:
            print(f"⚠️ Could not rebuild the result of {job_id}: {e}")
            job['result'] = None
        if not job['result']:
            status = 'failed'
            job['logs'].append("No clips could be rendered from this video.")
    elif m.get("error"):
        job['logs'].append(str(m["error"]))
    job['status'] = status


def _start_pending_deliveries():
    """Start the deliveries resumed from manifests (the DB is up by now)."""
    while _pending_deliveries:
        jid = _pending_deliveries.pop(0)
        job = jobs.get(jid)
        if job is not None and jid not in _delivering_jobs:
            _begin_delivery(jid, job)   # ours now: our instance id, fresh heartbeat
            print(f"📦 Finishing the delivery of {jid} left by another instance.")
            asyncio.create_task(_deliver_job(jid, job))


# --- Automatic retry of transient failures ----------------------------------
# A job that dies of a condition on OUR side (a full GPU, an NVENC session
# refused, a Gemini 5xx) is run once more by itself instead of showing the user
# "failed". Content problems (no audio, private video, nothing clip-shaped,
# policy block) fail as before: retrying cannot fix them.
AUTO_RETRY_LIMIT = int(os.environ.get("AUTO_RETRY_LIMIT", "1"))
AUTO_RETRY_DELAY_SECONDS = float(os.environ.get("AUTO_RETRY_DELAY_SECONDS", "30"))
_TRANSIENT_MARKERS = (
    "out of memory", "outofmemory", "cuda", "cublas", "cudnn", "nvenc",
    "generic error in an external library", "exit code 187", "broken pipe",
    "no clips could be rendered", "resource_exhausted", "resource exhausted",
    "503", "502", "500 internal", "overloaded", "deadline exceeded",
    "exit code -9", "exit code -15", "killed",
)
_PERMANENT_MARKERS = (
    "no audio", "no_audio", "video unavailable", "private video", "members-only",
    "prohibited_content", "blocked this video", "blocked its answer",
    "did not return usable clips", "clip detection failed", "short-form content",
    "sign in to confirm your age", "not available in your country",
    # The owner's own Gemini limits (ai_usage): a second run hits them again.
    "spending limit", "call limit for this job",
)


def is_transient_failure(logs) -> bool:
    """Whether a failed job's logs describe something a second run can fix."""
    text = _job_error_text(list(logs or [])).lower()
    if any(m in text for m in _PERMANENT_MARKERS):
        return False
    return any(m in text for m in _TRANSIENT_MARKERS)


def _duration_words(seconds) -> str:
    """``LOCAL_MAX_SECONDS`` for a person: "2 h", "45 min", "30 s" (an hour
    cap under 3600 s used to read "0 h")."""
    seconds = int(seconds)
    if seconds >= 3600 and seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{round(seconds / 60)} min"
    return f"{seconds} s"


def _should_auto_retry(job) -> bool:
    # A run on the remote worker that did not complete is always run again
    # here, whatever it printed: this host decides what a video's failure is.
    # Draining included: the retry is queued and process_queue leaves it on
    # disk for the next instance (its resume counts the attempts). Refusing it
    # made every transient failure of a deploy final, typically the CUDA OOM
    # of two containers sharing the card, and the job.failed went out.
    if not (job and job.get('status') == 'failed' and job.get('cmd')):
        return False
    # A replacement runs in a finished job's directory: the retry's clean-up
    # would delete the clips it was asked to keep.
    if "--replace-clip" in job['cmd']:
        return False
    # Stopped by LOCAL_MAX_SECONDS: its "-9"/"killed" lines read as transient,
    # but another run of the same source takes as long again. A job its owner
    # cancelled is not run again either.
    if job.get('timed_out') or job.get('cancelled'):
        return False
    # YouTube limiting the account is neither the video's fault nor a server
    # fault: the job waits out the cooldown, a few times at most, on its own
    # counter (it has not used its one retry for real failures).
    if job.get('yt_limited'):
        return int(job.get('yt_retries') or 0) < YT_LIMIT_RETRIES
    return bool(int(job.get('auto_retries') or 0) < AUTO_RETRY_LIMIT
                and (job.get('remote_failed') or is_transient_failure(job.get('logs'))))


def _clean_for_retry(output_dir):
    """Drop the half-made outputs of a failed run; keep the source, the
    transcript checkpoint (the retry skips transcription), owner and manifest."""
    try:
        names = os.listdir(output_dir)
    except OSError as e:
        print(f"⚠️ Retry clean-up could not list {os.path.basename(output_dir)}: {type(e).__name__}: {e}")
        return
    for name in names:
        if _is_failed_run_output(name, names):
            try:
                os.remove(os.path.join(output_dir, name))
            except FileNotFoundError:
                pass
            except OSError as e:
                print(f"⚠️ Retry clean-up could not remove {name}: {type(e).__name__}: {e}")


_CLIP_NUMBER_RE = re.compile(r"_clip_\d+(?:[._]|$)")


def _is_failed_run_output(name, names) -> bool:
    """Whether ``name`` in a failed job's directory is something its run made
    (a clip, its derivatives, the metadata, temp files) rather than what the
    retry keeps (the source, its transcript, owner and manifest).

    A source is saved under its title, so "My funny clip compilation" is
    ``My_funny_clip_compilation.mp4``: plain ``"_clip_" in name`` deleted it
    and its transcript. A clip is ``<base>_clip_<n>...``, and the base is the
    source's own name, so a file whose stem is the base of other files' clips,
    or the base of a ``_transcript.json``, is the source and stays."""
    if name.startswith(".") or name == "source_transcript.json":
        return False
    if name.endswith("_metadata.json") or name.startswith(("temp_", "hooked_", "autosubs_")):
        return True
    if not _CLIP_NUMBER_RE.search(name):
        return False
    stem = os.path.splitext(name)[0]
    if name.endswith("_transcript.json"):
        # The source's transcript: kept while its source is there.
        base = stem[: -len("_transcript")]
        return not any(other != name and other.startswith(f"{base}.") for other in names)
    return not any(other != name and (other.startswith(f"{stem}_clip_")
                                      or other == f"{stem}_transcript.json")
                   for other in names)


YT_LIMIT_RETRIES = _int_env("YT_LIMIT_RETRIES", 3)
YT_LIMITED_LOG = ("⏳ YouTube is limiting downloads right now. Your video keeps its place "
                  "and starts again in about {n} min, no minutes are charged twice.")


def _schedule_auto_retry(job_id, job):
    delay = AUTO_RETRY_DELAY_SECONDS
    if job.pop('yt_limited', None):
        # Back in line for when the account's cooldown is over (plus a spread,
        # so the videos that waited do not all ask YouTube in the same second).
        job['yt_retries'] = int(job.get('yt_retries') or 0) + 1
        # ...or, with every account resting, for when the first one wakes:
        # trying again before that asks a limited account once more.
        delay = (max(delay, yt_account.cooling_down(), yt_account.all_resting())
                 + 20 + (hash(job_id) % 120))
        job['logs'].append(YT_LIMITED_LOG.format(n=max(1, round(delay / 60))))
        print(f"⏳ {job_id} waits {delay:.0f}s for the YouTube account "
              f"({job['yt_retries']}/{YT_LIMIT_RETRIES}).")
    else:
        job['auto_retries'] = int(job.get('auto_retries') or 0) + 1
        job['logs'].append("🔁 A temporary server problem interrupted your video. "
                           "Retrying it automatically, no minutes are charged twice.")
        print(f"🔁 Auto-retry {job['auto_retries']}/{AUTO_RETRY_LIMIT} for {job_id} "
              f"in {AUTO_RETRY_DELAY_SECONDS:.0f}s.")
    job.pop('remote_failed', None)
    job['status'] = 'queued'
    job['result'] = None
    job['ready_files'] = {}
    _clean_for_retry(job.get('output_dir') or os.path.join(OUTPUT_DIR, job_id))

    async def _later():
        await asyncio.sleep(delay)
        if job_id in jobs and jobs[job_id].get('status') == 'queued':
            # Read now, not when scheduled: an upgrade in between rewrote it.
            m = _read_manifest(job_id) or {}
            _enqueue_job(job_id, int(m.get("priority", 1)))
            await _raise_to_owner_plans([job_id])

    asyncio.create_task(_later())


async def _archive_managed_job(job_id):
    if not BILLING_ENABLED:
        return
    job = jobs.get(job_id) or {}
    if not job.get('user_id') or job.get('status') != 'completed':
        return
    clips = (job.get('result') or {}).get('clips') or []
    if not clips:
        return
    try:
        with _project_lease(job_id) or nullcontext():
            await cloud.videos.archive_job(job['user_id'], job_id, clips, job['output_dir'])
    except Exception as e:
        print(f"⚠️  R2 archive error for {job_id}: {e}")
    _archive_source_bg(job_id, job)


_source_archive_tasks: set = set()


def _archive_source_bg(job_id, job):
    """Upload a paid job's source to R2 for SOURCE_ARCHIVE_DAYS, in the
    background (``cloud/source_archive.py``).

    Never awaited by the delivery: the clips are ready, and a source of
    hundreds of MB must not hold the job in 'processing' nor a delivery slot.
    The plan check, the open and the upload all happen in the task; at most
    ``UPLOAD_CONCURRENCY`` uploads run at once in the process. A drain or a
    restart that cuts it short loses only this copy: the job is delivered.
    """
    if not BILLING_ENABLED or _source_archive is None or not _source_archive.enabled():
        return
    owner = job.get('user_id')
    if owner is None or not _JOB_ID_RE.match(job_id or ""):
        return
    path = _locate_source(job_id)
    if not path:
        print(f"ℹ️  No source on disk to archive for {job_id}.")
        return
    try:
        lease = _project_lease(job_id)
    except HTTPException:
        return

    async def _run():
        try:
            await _source_archive.archive_source(
                owner, job_id, path, duration_probe=_source_duration_seconds)
        except Exception as e:
            print(f"⚠️  Source archive error for {job_id}: {e}")
        finally:
            if lease is not None:
                lease.close()

    task = asyncio.create_task(_run())
    _source_archive_tasks.add(task)
    task.add_done_callback(_source_archive_tasks.discard)


async def _unmark_if_owner_paid(job_id, job):
    """A job queued (or running) on the free plan carries the mark; if its owner
    is on a live paid plan when it lands, the upgrade's promise covers it too.

    The upgrade webhook unmarks only the clips that exist at that moment, so
    this runs at delivery, after the archive and before the webhook and the
    clips-ready email: the same re-pointing as an upgrade
    (``videos.unmark_user_library``) limited to this job. Canonical files were
    never marked; the twins are re-pointed only when they are in R2, and
    ``_unmark_local_job`` drops ``.marked`` with them. Never raises: a failure
    leaves the job marked, as it was.
    """
    if not BILLING_ENABLED or not job or job.get('status') != 'completed':
        return
    owner = job.get('user_id')
    job_dir = job.get('output_dir') or os.path.join(OUTPUT_DIR, job_id)
    if owner is None or not watermarked.job_is_marked(job_dir):
        return
    try:
        if str(owner) not in await _owner_live_plans([str(owner)]):
            return
        n = await cloud.videos.unmark_user_library(owner, job_id=job_id)
        if n:
            print(f"🏷️ Delivered {job_id} clean: its owner paid while it waited.")
    except Exception as e:
        print(f"⚠️ Could not unmark {job_id} for its paying owner: {e}")


# Earlier renders of an edited clip that nothing names any more are removed
# once they are this old, the newest few kept: every save used to stay on disk
# (15 saves of a 12 s clip: 35 files, 84 MB) until the age sweep.
CLIP_RENDER_KEEP = _int_env("CLIP_RENDER_KEEP", 2)
CLIP_RENDER_PRUNE_AGE = _int_env("CLIP_RENDER_PRUNE_AGE", 3600)


def _prune_clip_renders(job_id, clip_index, current):
    """Delete superseded renders of one clip of ``job_id``.

    Only ``.mp4`` files of THIS clip (their name ends with the clip's clean
    name) are candidates, and never: the clean file, the file just made, a
    file any JSON of the job directory names (metadata, undo checkpoints,
    pro mode's ``pro_before``, sidecars), the clean twin of a named ``wm_``
    copy, a file the job's in-memory result names, one modified within
    ``CLIP_RENDER_PRUNE_AGE`` (an open editor tab may still chain from it), or
    the newest ``CLIP_RENDER_KEEP`` of the rest."""
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    try:
        metadata = next(iter(glob.glob(os.path.join(output_dir, "*_metadata.json"))), None)
        if metadata is None:
            return
        base = os.path.basename(metadata)[:-len("_metadata.json")]
        clean = f"{base}_clip_{int(clip_index) + 1}.mp4"
        names = os.listdir(output_dir)
        referenced = set()
        for name in names:
            if name.endswith(".json"):
                try:
                    with open(os.path.join(output_dir, name), encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except OSError as e:
                    print(f"⚠️ Render clean-up of {job_id} skipped: {name} unreadable ({type(e).__name__}).")
                    return  # a reference cannot be ruled out
                referenced.update(n for n in names if n.endswith(".mp4") and n in text)
        job = jobs.get(job_id) or {}
        for clip in ((job.get("result") or {}).get("clips") or []):
            if isinstance(clip, dict):
                referenced.add(os.path.basename(str(clip.get("video_url") or "").split("?")[0]))
        referenced.update(str(v) for v in (job.get("ready_files") or {}).values())
        referenced.update(n[len("wm_"):] for n in list(referenced) if n.startswith("wm_"))
        referenced.update({clean, os.path.basename(str(current or ""))})
        now = time.time()
        stale = []
        for name in names:
            if not name.endswith(clean) or name in referenced or name.startswith("."):
                continue
            path = os.path.join(output_dir, name)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            stale.append((mtime, name, path))
        stale.sort(reverse=True)
        for mtime, name, path in stale[max(0, CLIP_RENDER_KEEP):]:
            if now - mtime < CLIP_RENDER_PRUNE_AGE:
                continue
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                print(f"⚠️ Could not remove the old render {name} of {job_id}: {type(e).__name__}: {e}")
    except Exception as e:
        print(f"⚠️ Render clean-up of {job_id} clip {clip_index} failed: {type(e).__name__}: {e}")


def _archive_clip_edit_bg(job_id: str, clip_index: int, filename: str):
    """Fire-and-forget R2 re-archive of an edited clip (managed jobs only).

    Keeps the user's durable library (history/projects) pointing at the current
    version of each clip without blocking the edit response. Every edit also
    passes here, so it starts the clean-up of the clip's superseded renders."""
    try:
        asyncio.get_running_loop().run_in_executor(
            _EDIT_POOL, _prune_clip_renders, job_id, clip_index, filename)
    except RuntimeError:
        _prune_clip_renders(job_id, clip_index, filename)  # called outside the loop
    if not BILLING_ENABLED:
        return
    user_id = (jobs.get(job_id) or {}).get('user_id')
    if not user_id:
        return
    try:
        lease = _project_lease(job_id)
    except HTTPException:
        return
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    try:
        metadata_path = next(iter(glob.glob(os.path.join(output_dir, "*_metadata.json"))))
        with open(metadata_path, "rb") as handle:
            metadata_snapshot = handle.read()
            revision = os.fstat(handle.fileno()).st_mtime_ns
        metadata_name = os.path.basename(metadata_path)
        snapshot = json.loads(metadata_snapshot)
        current_clips = {
            clip.get("clip_index", index): clip
            for index, clip in enumerate(((jobs.get(job_id) or {}).get("result") or {}).get("clips", []))}
        for index, clip in enumerate(snapshot.get("shorts", [])):
            if not clip.get("video_url") and current_clips.get(index, {}).get("video_url"):
                clip["video_url"] = current_clips[index]["video_url"]
        metadata_snapshot = json.dumps(snapshot, ensure_ascii=False).encode("utf-8")
    except (OSError, StopIteration, ValueError, TypeError, AttributeError) as exc:
        if lease is not None:
            lease.close()
        print(f"⚠️  R2 edit snapshot error for {job_id}: {exc}")
        return
    # The local file is already the new one and storage is not yet: nobody is
    # sent there for this job until the upload has reported back.
    from cloud import media_redirect
    media_redirect.hold(job_id)

    async def _run():
        try:
            await cloud.videos.archive_clip_edit(
                user_id, job_id, clip_index, output_dir, filename,
                metadata_name=metadata_name, metadata_snapshot=metadata_snapshot,
                revision=revision)
            # A payment may have removed the local mark while this older
            # snapshot was uploading. Reconcile the durable pointer too.
            if watermarked.is_marked(filename) and str(user_id) in await _owner_live_plans([str(user_id)]):
                await cloud.videos.unmark_user_library(user_id, job_id=job_id)
        except Exception as e:
            print(f"⚠️  R2 edit archive error for {job_id}: {e}")
        finally:
            media_redirect.forget(job_id)
            if lease is not None:
                lease.close()

    asyncio.create_task(_run())


def _archive_metadata_edit_bg(job_id, data):
    """Advance the same immutable snapshot for edits that keep the video."""
    current = (((jobs.get(job_id) or {}).get("result") or {}).get("clips") or [])
    for index, clip in enumerate(data.get("shorts", [])):
        url = clip.get("video_url") or next((item.get("video_url") for position, item in enumerate(current)
            if item.get("clip_index", position) == index), None)
        if url and (clip.get("quality") or {}).get("valid") is not False:
            _archive_clip_edit_bg(job_id, index, os.path.basename(url))
            break


async def _autopilot_job_finished(job_id, job):
    if not BILLING_ENABLED or not job or not job.get('user_id'):
        return
    try:
        reason = None
        if job.get('status') != 'completed':
            reason = _alerts._classify_failure(_job_error_text(job.get('logs', [])))
        await cloud.autopilot.on_job_finished(job_id, job, reason)
    except Exception as e:
        print(f"⚠️  Autopilot completion error for {job_id}: {e}")


def _clips_ready_url():
    """Where "View my clips" lands: the History tab, which lists every job's
    clips. Plain #app opened the Clip Generator, which shows a finished job
    only in the browser that ran it, so the email opened on a phone showed an
    empty generator. Signed out, the dashboard asks to sign in and comes back
    to History afterwards (rememberTabAfterLogin in the dashboard)."""
    return f"{_cloud_config.settings.frontend_url}/#app?tab=history"


async def _notify_clips_ready(job_id):
    """Email the owner when their clips finish — processing takes minutes, so
    this lets them close the tab. Once per job (email_sent flag). Jobs sent
    with an API key skip it: the caller polls or gets the webhook, and a
    script running daily would mail its owner on every run."""
    if not BILLING_ENABLED:
        return
    job = jobs.get(job_id) or {}
    if not job.get('user_id') or job.get('status') != 'completed' or job.get('email_sent'):
        return
    if job.get('via_api_key'):
        return
    clips = (job.get('result') or {}).get('clips') or []
    if not clips:
        return
    job['email_sent'] = True
    try:
        from cloud.database import session as cloud_session
        from cloud.models import User
        from cloud.emails import send_clips_ready_email
        async with cloud_session() as s:
            user = await s.get(User, job['user_id'])
        if not user or not user.email:
            return
        title = clips[0].get('video_title_for_youtube_short') or clips[0].get('title') or "Your video"
        await send_clips_ready_email(user.email, title, len(clips), _clips_ready_url())
    except Exception as e:
        print(f"⚠️  Clips-ready email error for {job_id}: {e}")


async def _notify_clip_activity(job_id):
    """Telegram pulse when a PAID user's clips are created. Free-tier activity
    (including first clips) is deliberately silent: at current signup volume it
    drowned the ops channel without being actionable.
    Telegram-only (best effort, no email)."""
    if not BILLING_ENABLED:
        return
    job = jobs.get(job_id) or {}
    if not job.get('user_id') or job.get('status') != 'completed':
        return
    clips = (job.get('result') or {}).get('clips') or []
    if not clips:
        return
    try:
        from cloud.database import session as cloud_session
        from cloud.models import User
        from cloud import metering
        async with cloud_session() as s:
            user = await s.get(User, job['user_id'])
            if not user:
                return
            sub = await metering._active_subscription(s, user.id)
        if sub is None:
            return
        # Counted in the daily digest; never the user's email or the video's
        # title (personal data in a chat run from outside the EEA, alerts.user_ref).
        await _alerts.notify(f"🎬 Clips created by a paying user ({sub.plan})")
    except Exception as e:
        print(f"⚠️  Clip-activity notify error for {job_id}: {e}")


# Markers that identify a line as an actual error rather than progress noise.
# "Error:" (capital E) catches raised exception lines — RuntimeError:,
# DownloadError:, GeminiBlockedError: — which "ERROR:" alone missed, leaving
# alerts with a bare "Traceback ... exit code 1" and no cause (prod 20-ago).
_ERROR_MARKERS = ("❌", "ERROR:", "Error:", "Traceback", "FATAL", "Exception",
                  "Process failed with exit code", "No metadata file generated",
                  "Execution error:",
                  # A clip render dies in two steps: reframe_v2 raises (it has
                  # no False return, only `return True`), main.py prints this
                  # and falls back to the v1 loop, and only if v1 ALSO fails
                  # does "❌ Clip N failed" appear. The ❌ line then carries
                  # v1's exception, not the one that started it, so without
                  # this marker the alert names the fallback and hides the
                  # cause. Both lines are wanted.
                  "Reframe v2 failed")


def _job_error_text(logs) -> str:
    """The lines that explain WHY a job failed, for the alert's classifier.

    The tail of the log is usually progress noise (scene detection, ffmpeg
    banners), which made alerts blame whatever word happened to be nearby —
    a silent upload got reported as a broken download path, and a Gemini blip
    as an ffmpeg problem. Pick the error-bearing lines instead, newest last.
    """
    # Per-attempt download warnings are only noise when a later attempt
    # RECOVERED: HD-direct fails on every job (banned server IP) and a static
    # proxy takes over, yet its "Video unavailable" made whole alerts read as
    # download outages when the job actually died in Gemini. When no attempt
    # succeeded, those lines carry the real cause and must stay.
    recovered = any("Download succeeded" in ln for ln in logs)
    hits = [ln for ln in logs
            if any(m in ln for m in _ERROR_MARKERS)
            and not (recovered and "Download attempt" in ln)]
    if not hits:
        return " ".join(logs[-10:])  # nothing recognisable — fall back to the tail
    return " ".join(hits[-6:])


def _job_titles(job_id, job):
    """Names of a job's video as they may appear in its log: the title kept
    in its metadata (the source's file stem) and the uploaded file's name."""
    titles = set()
    try:
        metadata = next(iter(glob.glob(os.path.join(OUTPUT_DIR, str(job_id), "*_metadata.json"))), None)
        if metadata:
            stem = os.path.basename(metadata)[:-len("_metadata.json")]
            titles.update({stem, stem.replace("_", " ")})
    except OSError as e:
        print(f"⚠️ Could not read the title of {job_id} for its alert: {type(e).__name__}")
    for part in (job.get("cmd") or [])[1:]:
        if isinstance(part, str) and part.startswith(UPLOAD_DIR):
            name = os.path.splitext(os.path.basename(part))[0]
            titles.add(name.split("_", 1)[1] if name.startswith(f"{job_id}_") else name)
    return [t for t in titles if t and len(t) >= 3]


async def _record_job_alert(job_id):
    if not BILLING_ENABLED:
        return
    job = jobs.get(job_id) or {}
    if not job.get('user_id'):
        return  # only track managed jobs
    ok = job.get('status') == 'completed'
    err = "" if ok else _job_error_text(job.get('logs', []))
    try:
        # The video's title is the user's content: named so the alert drops
        # it even where it appears bare (never a title in an alert).
        await _alerts.record_job_outcome(ok, err, titles=_job_titles(job_id, job))
    except Exception as e:
        print(f"⚠️  Alert recording error for {job_id}: {e}")
    await _track_job_outcome(job, ok, err)


async def _track_job_outcome(job, ok, err):
    """Report the job to OpenPanel, with the user's job index.

    The index is what makes the retention question answerable: most users who
    ever processed a video did it exactly once. Counting
    distinct users at index 1 versus index >= 2 measures whether the clip
    quality work moved that, which nothing in the stack could do before.

    Client-side analytics cannot cover this: a render finishes minutes later,
    often after the tab is closed, and ad-blockers eat a share of the rest.
    """
    try:
        from cloud import analytics as _an
        from sqlalchemy import text as _sa_text
        from cloud import database as _db
        user_id = job.get('user_id')
        job_index = None
        try:
            async with _db.session() as s:
                job_index = (await s.execute(_sa_text(
                    "select count(*) from usage_ledger "
                    "where user_id = :uid and job_type = 'process'"),
                    {"uid": user_id})).scalar()
        except Exception:
            pass  # an index we cannot read is not worth failing a job over
        clips = len(((job.get('result') or {}).get('clips')) or [])
        _an.track(
            "ClipsDelivered" if ok else "JobFailed",
            user_id=user_id,
            job_index=job_index,
            clips=clips if ok else None,
            plan=job.get('user_plan'),
            source="url" if _job_source_url(job) else "upload",
            reason=(_alerts._classify_failure(err) if not ok and err else None),
        )
    except Exception as e:
        print(f"⚠️  Analytics error: {e}")


# --- Job completion webhooks --------------------------------------------------
# Agents and pipelines (n8n, cron, MCP clients) need push, not poll: a caller
# passes webhook_url on /api/process and gets one POST when the job reaches a
# terminal state. The URL goes through assert_public_url both at submit and at
# delivery time — the second check is what defeats DNS rebinding between them.
WEBHOOK_TIMEOUT = 10.0
WEBHOOK_RETRY_DELAYS = (0, 10, 60)  # seconds before each attempt


def _sign_webhook(body: bytes, secret: str) -> str:
    import hmac as _hmac
    import hashlib as _hashlib
    return "sha256=" + _hmac.new(secret.encode(), body, _hashlib.sha256).hexdigest()


async def _webhook_clip_entries(job_id, job):
    """The payload's clip list: absolute URLs, plus durable R2 links when the
    job was archived (a webhook consumer usually fetches later, after the
    1-hour local retention would have expired the /videos path)."""
    base = (job.get('base_url') or os.environ.get("PUBLIC_API_URL", "")).rstrip("/")
    clips = (job.get('result') or {}).get('clips') or []
    entries = []
    for i, clip in enumerate(clips):
        rel = clip.get('video_url') or ""
        entries.append({
            "index": i,
            "title": clip.get('title') or clip.get('video_title_for_youtube_short'),
            # Signed: a webhook consumer has no session to show /videos.
            "video_url": _signed_media_url(rel, base) if rel.startswith("/") else rel,
        })
    if BILLING_ENABLED and job.get('user_id'):
        try:
            from sqlalchemy import select as _select
            from cloud.database import session as cloud_session
            from cloud.models import UserVideo
            from cloud import storage as _storage
            async with cloud_session() as s:
                vids = list((await s.execute(
                    _select(UserVideo).where(UserVideo.job_id == job_id)
                )).scalars())
            for v in vids:
                if v.clip_index is not None and v.clip_index < len(entries):
                    # Signed and expiring as promised (24 h), never the public
                    # base: with R2_PUBLIC_BASE that link was permanent.
                    entries[v.clip_index]["download_url"] = _storage.presigned_get(
                        v.r2_key, expires=24 * 3600, use_public_base=False)
        except Exception as e:
            print(f"⚠️ Webhook R2 links failed for {job_id}: {e}")
    return entries


_webhook_tasks: set = set()


def _webhook_error_text(logs) -> str:
    """Why a job failed, for its webhook: what the job's owner may see.

    The webhook goes to the caller, so it carries the same view of the logs
    the dashboard shows them (``_visible_logs``): on cloud the curated lines,
    never download routes, proxy words, paths or model internals; on
    self-host the error lines, as the owner reads the full log anyway. Always
    scrubbed of credentials and capped."""
    logs = list(logs or [])
    if BILLING_ENABLED and not DEBUG_LOGS:
        visible = [str(line) for line in _visible_logs(logs) if str(line).strip()]
        text = " ".join(visible[-3:]) or "The job failed."
    else:
        text = _job_error_text(logs)
    return _scrub_secrets(text)[-500:]


def _caused_by(error, kind) -> bool:
    """True when ``kind`` is anywhere in ``error``'s cause/context chain
    (httpx wraps the resolver's error in its own, twice)."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, kind):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


async def _deliver_webhook(url, body: bytes, secret):
    headers = {"Content-Type": "application/json", "User-Agent": "OpenShorts-Webhook/1.0"}
    if secret:
        headers["X-OpenShorts-Signature"] = _sign_webhook(body, secret)
    from security_utils import assert_public_url, UnsafeURLError
    # Only the host in the logs: Slack, Discord and Zapier hooks carry their
    # secret in the path or the query, and the logs are archived.
    try:
        where = urlsplit(url).hostname or "?"
    except ValueError:
        where = "?"
    import ssrf_guard

    def post_once():
        # Re-check on every attempt (the submit-time check is stale by now),
        # then connect inside the guard: the async client resolved the name a
        # second time on its own, so a rebinding answer (public for the check,
        # private for the connect) reached internal addresses. Inside
        # ``guarded()`` this thread's lookups return only public addresses, so
        # the address connected is one that passed the check.
        assert_public_url(url)
        with ssrf_guard.guarded(), httpx.Client(timeout=WEBHOOK_TIMEOUT,
                                                 follow_redirects=False) as client:
            return client.post(url, content=body, headers=headers)

    for attempt, delay in enumerate(WEBHOOK_RETRY_DELAYS, 1):
        if delay:
            await asyncio.sleep(delay)
        try:
            resp = await asyncio.to_thread(post_once)
            if resp.status_code < 300:
                print(f"🪝 Webhook delivered to {where} (attempt {attempt})")
                return
            print(f"⚠️ Webhook attempt {attempt} to {where}: HTTP {resp.status_code}")
        except (UnsafeURLError, ssrf_guard.BlockedAddressError):
            print(f"🛑 Webhook URL to {where} no longer resolves to a public address, dropping.")
            return
        except httpx.ConnectError as e:
            if _caused_by(e, ssrf_guard.BlockedAddressError):
                print(f"🛑 Webhook URL to {where} resolved to a non-public address at connect, dropping.")
                return
            print(f"⚠️ Webhook attempt {attempt} to {where} failed: {type(e).__name__}")
        except Exception as e:
            # The type only: httpx puts the whole URL in its messages.
            print(f"⚠️ Webhook attempt {attempt} to {where} failed: {type(e).__name__}")
    print(f"❌ Webhook to {where} gave up after {len(WEBHOOK_RETRY_DELAYS)} attempts.")


async def _notify_job_webhook(job_id):
    """Fire the caller's webhook for a terminal job. Runs inside run_job_wrapper's
    finally AFTER the R2 archive, so durable links exist; the actual delivery
    (with its retry sleeps) is detached so the worker slot frees immediately."""
    job = jobs.get(job_id) or {}
    url = job.get('webhook_url')
    if not url or job.get('webhook_sent'):
        return
    job['webhook_sent'] = True
    completed = job.get('status') == 'completed'
    payload = {
        "event": "job.completed" if completed else "job.failed",
        "job_id": job_id,
        "status": job.get('status'),
        "clips": (await _webhook_clip_entries(job_id, job)) if completed else [],
    }
    if not completed:
        payload["error"] = _webhook_error_text(job.get('logs', []))
    body = json.dumps(payload).encode()
    # Tracked, so a drain waits for its retries (up to the drain timeout):
    # the delivery step is marked done and the manifest cleared right after
    # this, so a retry cancelled by the stop was the caller's job.completed
    # lost for good.
    task = asyncio.create_task(_deliver_webhook(url, body, job.get('webhook_secret')))
    _webhook_tasks.add(task)
    task.add_done_callback(_webhook_tasks.discard)


# How much shorter than its reservation a downloaded source must be before the
# difference goes back: one whole minute, so the rounding of the probe and of
# the container's own duration never moves a charge.
SOURCE_SHORTFALL_MINUTES = 1.0


def _billable_for_downloaded_source(job_id, reserved):
    """The minutes a completed job should cost when its source on disk is
    clearly shorter than ``reserved`` (a live stream's last seconds, a
    download cut short), else None. Blocking: run it in an executor."""
    path = _locate_source(job_id)
    if not path:
        return None
    try:
        actual = cloud.metering.probe_file_minutes(path)
    except Exception:
        return None
    if actual <= 0 or actual + SOURCE_SHORTFALL_MINUTES > float(reserved):
        return None
    return _cloud_config.billable_minutes(actual)


async def _trim_to_downloaded_source(job_id, reservation_id):
    """Charge a finished job for the source it really got, never for more."""
    try:
        row = await cloud.metering.reservation_minutes(reservation_id)
        if not row:
            return
        loop = asyncio.get_running_loop()
        charge = await loop.run_in_executor(
            None, _billable_for_downloaded_source, job_id, row)
        if charge is None:
            return
        given = await cloud.metering.trim_reservation(reservation_id, charge)
        if given:
            print(f"↩️  {job_id}: source shorter than reserved, "
                  f"{given:g} min back ({charge:g} charged).")
    except Exception as e:
        print(f"⚠️  Source-length check failed for {job_id}: {e}")


async def _settle_reservation(job_id, job=None, *, raise_errors=False):
    """Commit a completed job's minutes, release a failed one's.

    ``raise_errors``: the delivery's settle step must know it failed. Marked
    done anyway, the manifest went, the reservation was no longer live and
    the orphan sweep released it: the clips delivered and the minutes given
    back."""
    if not BILLING_ENABLED:
        return
    job = job if job is not None else (jobs.get(job_id) or {})
    reservation_id = job.get('reservation_id')
    if not reservation_id:
        return
    try:
        if job.get('status') == 'completed':
            await _trim_to_downloaded_source(job_id, reservation_id)
            await cloud.metering.commit_reservation(reservation_id)
        else:
            await cloud.metering.release_reservation(reservation_id)
    except Exception as e:
        print(f"⚠️  Reservation settle error for {job_id}: {type(e).__name__}: {e}")
        if raise_errors:
            raise


# A settle that fails is tried again a few times; past that the delivery
# stops at that step and keeps its manifest, so the reservation stays live
# (never released as an orphan) and the next resume scan settles it.
SETTLE_RETRY_DELAYS = (0, 2, 10)


async def _settle_step(job_id, job):
    last = None
    for delay in SETTLE_RETRY_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        try:
            await _settle_reservation(job_id, job, raise_errors=True)
            return
        except asyncio.CancelledError:
            raise
        except Exception as e:
            last = e
    raise _StepMustRepeat(f"settling the minutes failed: {type(last).__name__}")


class _StepMustRepeat(RuntimeError):
    """A delivery step whose failure must not be marked done."""

def _user_has_delivery_in_flight(user_id) -> bool:
    """Whether a job of ``user_id`` is between its end and its delivery's end
    (settle, archive, webhook...): erasing the account then would race the
    archive."""
    uid = str(user_id)
    return any(str((jobs.get(job_id) or {}).get('user_id')) == uid
               for job_id in list(_delivering_jobs))


def _owned_by(record, uid: str) -> bool:
    owner = record.get('user_id') if isinstance(record, dict) else None
    return owner is not None and str(owner) == uid


def _rm_under(base_dir: str, relative: str):
    """Remove a file or directory, refusing anything that escapes ``base_dir``."""
    target = _safe_under(base_dir, relative)
    if not target or target == os.path.realpath(base_dir):
        return
    if os.path.isdir(target):
        shutil.rmtree(target, ignore_errors=True)
    else:
        try:
            os.remove(target)
        except OSError:
            pass


def _support_ops_local_jobs(user_id) -> dict:
    """This process's in-memory jobs of one user, for the support back-office's
    activity view (cloud/support_ops.py): live status, why a failed one failed,
    where its source came from. Read-only."""
    uid = str(user_id)
    out = {}
    for job_id, job in list(jobs.items()):
        if str(job.get('user_id')) != uid:
            continue
        status = job.get('status')
        error = None
        if status == 'failed':
            try:
                error = _job_error_text(list(job.get('logs') or []))[-500:]
            except Exception:
                error = None
        out[job_id] = {
            'status': status,
            'error': error,
            'source': (job.get('attestation') or {}).get('source'),
            'created_at': job.get('submitted_at'),
        }
    return out


def _purge_local_jobs_for_user(user_id) -> int:
    """Delete this user's working files and in-memory records from local disk.

    Called by cloud/account.py when an account is erased. The durable copies
    live on R2 and are deleted there; these are the working files on the API's
    own disk, which would otherwise sit around until the one-hour cleanup sweep
    — and thumbnails not even then, because that sweep skips their directory.

    Three stores, because each records ownership differently:
      - clip jobs: the ``.owner`` file every managed job writes, so jobs
        recovered from disk after a restart (no in-memory record) count too;
      - SaaSShorts jobs (``output/saas_<id>``): ``saas_jobs`` only, no marker
        file, so a restart loses the link and those age out on the sweep;
      - thumbnail sessions (``output/thumbnails/<id>`` plus the source video in
        ``uploads/``): likewise in-memory only.

    Blocking: rmtree over gigabytes of video. Callers must run it in a thread.
    """
    uid = str(user_id)
    operation_status.forget_owner(OUTPUT_DIR, uid)
    removed = 0

    job_ids = {jid for jid, job in list(jobs.items()) if _owned_by(job, uid)}
    thumbs_dir_name = os.path.basename(THUMBNAILS_DIR)
    try:
        entries = os.listdir(OUTPUT_DIR)
    except OSError:
        entries = []
    for job_id in entries:
        # Never a job, and it backs a StaticFiles mount: deleting the directory
        # itself 500s every /thumbnails request until the process restarts.
        if job_id == thumbs_dir_name or _not_a_job_dir(job_id):
            continue
        try:
            with open(os.path.join(OUTPUT_DIR, job_id, ".owner")) as f:
                if f.read().strip() == uid:
                    job_ids.add(job_id)
        except OSError:
            continue

    for job_id in job_ids:
        _rm_under(OUTPUT_DIR, job_id)
        jobs.pop(job_id, None)
        # Source uploads are named "<job_id>_<filename>" (see /api/process).
        for path in glob.glob(os.path.join(UPLOAD_DIR, f"{glob.escape(job_id)}_*")):
            try:
                os.remove(path)
            except OSError:
                pass
        removed += 1

    for jid, job in list(saas_jobs.items()):
        if not _owned_by(job, uid):
            continue
        out = job.get('output_dir')
        # Only a SaaSShorts job folder, never a shared one it may have been pointed at.
        if out and os.path.basename(out).startswith("saas_"):
            _rm_under(OUTPUT_DIR, os.path.basename(out))
        saas_jobs.pop(jid, None)
        removed += 1

    for sid, sess in list(thumbnail_sessions.items()):
        if not _owned_by(sess, uid):
            continue
        # Generated thumbnails are served publicly at /thumbnails/<id>/... and
        # nothing else ever deletes them.
        _rm_under(THUMBNAILS_DIR, sid)
        video_path = sess.get('video_path')
        if video_path:
            _rm_under(UPLOAD_DIR, os.path.basename(video_path))
        thumbnail_sessions.pop(sid, None)
        removed += 1

    if removed:
        print(f"🗑️  Purged {removed} local work item(s) for erased user {uid}.")
    return removed


# --- Queue watch hooks (cloud/queue_watch.py pages when the queue backs up) ---

# Where the last jobs' Parakeet ran ("cuda"/"cpu"), oldest first, from each
# job's JOB_CPU line. A job that never loaded Parakeet (whisper backend, a
# retry that reused its transcript) reports nothing and is not counted.
_recent_asr_devices: list = []


def _note_job_asr(payload):
    try:
        device = json.loads(payload).get("asr_device")
    except Exception:
        return
    if device in ("cuda", "cpu"):
        _recent_asr_devices.append(device)
        del _recent_asr_devices[:-12]


def _queue_watch_snapshot():
    """This instance's queue as the queue watch measures it (in memory, plus
    the manifest of the one or two jobs already off the queue)."""
    try:
        entries = list(job_queue._queue)  # (priority, seq, job_id)
    except Exception:
        entries = []
    prio = {}
    for p, _seq, jid in entries:
        prio[jid] = min(p, prio.get(jid, p))
    plans = getattr(_cloud_config, "PLAN_PRIORITY", None) or {}
    free_priority = plans.get("free", 2)
    waiting = []
    for jid in set(prio) | set(_admitting):
        job = jobs.get(jid)
        if not job or job.get('status') != 'queued':
            continue
        p = prio.get(jid)
        if p is None:  # taken off the queue, waiting for a slot
            p = (_read_manifest(jid) or {}).get("priority")
            if p is None:
                p = plans.get(job.get('user_plan'), free_priority)
        waiting.append({"id": jid, "paid": int(p) < free_priority,
                        "lane": (_queue_mode.lane_of_priority(p) if int(p) >= free_priority
                                 else None),
                        "attempt": int(job.get('auto_retries') or 0)})
    # Output rate: finished jobs whose last log line is from the last hour. A
    # job recovered from disk at boot carries a single synthetic line: skip it.
    cutoff = time.time() - 3600
    done = 0
    for job in list(jobs.values()):
        if job.get('status') not in ('completed', 'failed'):
            continue
        if job.get('queue_expired'):
            continue  # never ran: not output, and a batch of them is no rate
        times = getattr(job.get('logs'), 'times', None)
        if times and len(times) > 1 and times[-1] >= cutoff:
            done += 1
    sample = sorted(_recent_job_seconds)
    typical = sample[len(sample) // 2] if sample else DEFAULT_JOB_SECONDS
    paid = sum(1 for w in waiting if w["paid"])
    normal = sum(1 for w in waiting if w["lane"] == _queue_mode.NORMAL)
    slow = sum(1 for w in waiting if w["lane"] == _queue_mode.SLOW)
    running = len(_running_jobs)
    # What a job joining the back of each free lane would wait in FIFO: the
    # normal lane has the paid jobs in front, the slow lane everything.
    lanes = {
        _queue_mode.NORMAL: {"queued": normal, "wait": queue_estimate(
            paid + normal, running, MAX_CONCURRENT_JOBS, typical)},
        _queue_mode.SLOW: {"queued": slow, "wait": queue_estimate(
            len(waiting), running, MAX_CONCURRENT_JOBS, typical)},
    }
    return {
        "waiting": waiting,
        "running": len(_running_jobs),
        "slots": MAX_CONCURRENT_JOBS,
        "done_last_hour": done,
        "eta_free": queue_estimate(len(waiting), len(_running_jobs), MAX_CONCURRENT_JOBS, typical),
        "eta_paid": queue_estimate(paid, len(_running_jobs), MAX_CONCURRENT_JOBS, typical),
        # nvidia-smi answered at the last admission check (cached, no call here).
        "gpu": _gpu_free_cache["mb"] is not None,
        "asr_devices": list(_recent_asr_devices),
        "lanes": lanes,
    }


def _queue_wait_started(job_id):
    """When a queued job's current wait began, read from disk so a redeploy
    does not reset it: its submission (``.owner`` is written at submit) or,
    if any instance has run it since (resumed after a deploy, auto-retried),
    the last heartbeat of that run. None when the disk says nothing."""
    job = jobs.get(job_id) or {}
    out_dir = job.get('output_dir') or os.path.join(OUTPUT_DIR, job_id)
    stamps = []
    try:
        stamps.append(os.path.getmtime(os.path.join(out_dir, ".owner")))
    except OSError:
        pass
    m = _read_manifest(job_id) or {}
    # A heartbeat (it ran since) or a raise to a paid priority (its owner paid
    # while it waited: its wait as a paid job starts there) restarts the clock.
    for stamp in (m.get("heartbeat"), m.get("raised_at"), job.get('raised_at')):
        if stamp:
            stamps.append(float(stamp))
    if not stamps:
        times = getattr(job.get('logs'), 'times', None)
        if times:
            stamps.append(times[-1])
    return max(stamps) if stamps else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if _api_role.is_front():
        # A front process of a split API (front.py) serves only routes that
        # need none of the engine's memory: no queue, no jobs, no handover,
        # no sweeps or background loops here. The engine of the same
        # container runs all of that once.
        if BILLING_ENABLED:
            await cloud.setup_front()
            # An alert held here reaches the engine's digest through the file.
            _alerts.configure_digest(OUTPUT_DIR)
        yield
        return
    if BILLING_ENABLED:
        from cloud import database
        # Validate the schema before touching recovery manifests or handing
        # off the engine from a healthy deployment.
        await database.init_engine()
    else:
        from local_store import Store
        # A damaged store is moved aside by local_store; if even that fails,
        # the API still starts, on the environment's retention, and says so.
        try:
            saved = Store(OUTPUT_DIR).get("settings", "desktop")
            if saved is None:
                keep = "JOB_RETENTION_SECONDS" not in os.environ or JOB_RETENTION_SECONDS <= 0
                saved = {"keep_projects": keep, "retention_days": None if keep else max(1, math.ceil(JOB_RETENTION_SECONDS / 86400)),
                         "retention_seconds": 0 if keep else JOB_RETENTION_SECONDS,
                         "source_retention_seconds": 0 if keep else SOURCE_RETENTION_SECONDS}
                Store(OUTPUT_DIR).put("settings", "desktop", saved)
        except Exception as e:
            print(f"⚠️ Local settings unavailable ({type(e).__name__}: {e}); using the environment's retention.",
                  flush=True)
            saved = None
        if saved is not None:
            _apply_local_settings(saved)
    # Rehydrate finished jobs from disk before serving (survives restarts).
    _recover_jobs_from_disk()
    # Re-enqueue jobs that were mid-processing when we stopped (redeploy). Their
    # reservations must survive the orphan sweep so the resumed run can settle them.
    _booted_at = datetime.now(timezone.utc)
    if _newer_deploy_holds_marker():
        # This container is the old one of a deploy, restarted (crash, OOM
        # kill) after the new one took over: the queue is the new one's.
        _begin_drain(f"a newer deploy holds the marker ({_read_instance_marker()})")
        # Adopt nothing, but keep every reservation on disk out of the orphan
        # refund below: those jobs are the newer instance's, alive.
        _resumed_reservation_ids = _manifest_reservation_ids()
    else:
        _resumed_reservation_ids = _resume_interrupted_jobs()
    _install_drain_signal_handler()
    if BILLING_ENABLED:
        await cloud.setup_async(keep_reservation_ids=_resumed_reservation_ids,
                                live_reservation_ids=_live_reservation_ids,
                                sweep_active=lambda: not _draining,
                                booted_at=_booted_at)
        # The jobs resumed above carry the priority of the plan at submit;
        # the DB is up now: owners who paid since go first (one lookup, which
        # never raises: a failure keeps the manifests' priorities).
        await _raise_to_owner_plans()
    if not _draining and _newer_deploy_holds_marker():
        _begin_drain(f"a newer deploy holds the marker ({_read_instance_marker()})")
    if not _draining:
        # The older instance drains once a ready engine claims the marker.
        _write_instance_marker()
        _start_pending_deliveries()
    # The worker starts only now, so the first job it takes off the queue was
    # already ranked by its owner's current plan.
    local_tasks = [asyncio.create_task(task()) for task in
                   (_handover_watch, _resume_scan, cleanup_jobs, process_queue)]
    if _api_role.is_engine():
        # The front processes answer /api/status from what this publishes.
        local_tasks.append(asyncio.create_task(_status_publisher()))
    if BILLING_ENABLED:
        # Account erasure lives in cloud/, which can't import app.py; hand it the
        # one thing only this module can do — wipe the local working files.
        cloud.account.register_local_purge(_purge_local_jobs_for_user)
        # ...and refuse an erasure while one of the user's finished jobs is
        # still being delivered (its archive would upload under the erased id).
        if hasattr(cloud.account, "register_in_flight_check"):
            cloud.account.register_in_flight_check(_user_has_delivery_in_flight)
        # The support back-office's activity view reads live job state too.
        cloud.support_ops.register_local_jobs(_support_ops_local_jobs)
        # Same arrangement for the watermark: when a user upgrades, cloud/videos
        # re-points their clips at the clean twins in R2 and hands us each
        # one so the working copy (and an open dashboard) follows.
        cloud.videos.register_local_unmark(_unmark_local_job)
        # The free plan's clean twins are encoded at the upgrade (clean_twin.py).
        cloud.videos.register_clean_render(_render_clean_twin)
        # And for the queue: paying moves the user's waiting videos up.
        cloud.billing.register_local_reprioritize(reprioritize_user_jobs)
        # Autopilot: watch connected YouTube channels for new videos. Paused
        # while this instance drains so only the new container submits jobs.
        cloud.autopilot.start(app, is_active=lambda: not _draining)
        # Welcome / first-clip / win-back emails (cloud/lifecycle.py).
        cloud.lifecycle.start(is_active=lambda: not _draining)
        # Nag on Telegram while the residential proxy is down/out of credits —
        # a single job-failure alert is easy to miss and ingest stays broken
        # until someone tops the balance up.
        asyncio.create_task(_alerts.proxy_watch_loop())
        # Text model calls routed to xAI (llm_route): keep the cached credit
        # balance fresh for the job processes and say when the spending guard
        # pauses or resumes them. Idle unless a stage is routed.
        asyncio.create_task(_llm_route_watch())
        # One Telegram message a day with the figures and every alert that was
        # not urgent (cloud/alerts.hold); only the active instance sends it.
        _alerts.configure_digest(OUTPUT_DIR)
        from cloud import digest as _digest
        _digest.start_digest(
            is_active=lambda: not _draining and _read_instance_marker() in (None, INSTANCE_ID))
        # Page when the render queue backs up (paid job waiting, free backlog).
        # Only the newest instance measures; state is shared through output/.
        from cloud import queue_watch as _queue_watch
        if not _queue_mode.enabled():
            # Off at boot: switching it on later starts a fresh expiry window.
            _queue_mode.forget_activation(OUTPUT_DIR)
        _queue_watch.start(
            snapshot=_queue_watch_snapshot, wait_started=_queue_wait_started,
            busy_elsewhere=_jobs_busy_elsewhere, state_dir=OUTPUT_DIR,
            is_active=lambda: not _draining and _read_instance_marker() in (None, INSTANCE_ID))
        # Client country for the free slow lane: a local database, kept on
        # the shared disk and refreshed only while a slow-lane country is set.
        from cloud import geoip as _geoip
        _geoip.start(OUTPUT_DIR, wanted=lambda: bool(_queue_mode.slow_countries())
                     and not _queue_mode.killed())
    if not BILLING_ENABLED:
        local_tasks.extend(asyncio.create_task(task()) for task in
                           (_local_runner.run, _campaign_runner.run, _local_marketplace_payment_loop,
                            _montage_runner.run))
    try:
        yield
    finally:
        for task in local_tasks:
            task.cancel()
        for task in local_tasks:
            try:
                await task
            except asyncio.CancelledError:
                continue
            except Exception as error:
                print(f"⚠️ API background task stopped ({type(error).__name__})")
        if BILLING_ENABLED:
            await asyncio.to_thread(cloud.log_archive.flush)

_PROJECT_LEASES_KEY = "openshorts.project_leases"


class _ProjectLeaseMiddleware:
    """Release each job file lease after its request and response finish."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        leases = scope[_PROJECT_LEASES_KEY] = {}
        try:
            await self.app(scope, receive, send)
        finally:
            for lease in leases.values():
                if lease is not None:
                    lease.close()


def _project_lease(job_id, *, exclusive=False):
    try:
        lease = project_files.lock(OUTPUT_DIR, job_id, exclusive=exclusive)
    except project_files.Busy:
        raise HTTPException(status_code=409, detail="This project is busy. Try again when it finishes.") from None
    if not exclusive and project_files.deleted(OUTPUT_DIR, job_id):
        if lease is not None:
            lease.close()
        raise HTTPException(status_code=404, detail="Project not found")
    return lease


def _lease_project_request(request, job_id):
    leases = request.scope.get(_PROJECT_LEASES_KEY) if isinstance(request, Request) else None
    if leases is not None and job_id not in leases:
        leases[job_id] = _project_lease(job_id)


# The biggest body /api/process can legitimately carry: the video, a chat
# replay and the form's text fields.
PROCESS_BODY_MAX_BYTES = (MAX_FILE_SIZE_MB + 33) * 1024 * 1024


class _BodyTooLarge(HTTPException):
    def __init__(self):
        super().__init__(status_code=413,
                         detail=f"File too large. Max size {MAX_FILE_SIZE_MB}MB")


class _ProcessBodyGuard:
    """Refuse a submission before its body is stored, not after.

    FastAPI parses ``/api/process``'s multipart form (Starlette spools the
    file part to /tmp) before the endpoint runs, so a caller with no plan or
    a body far over the limit had the whole of it written to disk first. On
    cloud a caller the endpoint would refuse (402 ``no_plan``: the answer
    depends only on the request's credentials) is refused here from the
    headers; and every caller's body is capped as it streams in, chunked
    bodies included, not only by ``Content-Length``."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") != "POST"
                or scope.get("path") != "/api/process"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers") or []}
        try:
            declared = int(headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > PROCESS_BODY_MAX_BYTES:
            return await self._refuse(scope, receive, send, _BodyTooLarge())
        if BILLING_ENABLED and headers.get("content-type", "").startswith("multipart/"):
            try:
                key = await resolve_gemini(Request(scope))
            except HTTPException as refusal:
                return await self._refuse(scope, receive, send, refusal)
            if not key:
                return await self._refuse(scope, receive, send, gemini_missing_error())
        seen = 0

        async def capped_receive():
            nonlocal seen
            message = await receive()
            if message.get("type") == "http.request":
                seen += len(message.get("body") or b"")
                if seen > PROCESS_BODY_MAX_BYTES:
                    raise _BodyTooLarge()
            return message

        await self.app(scope, capped_receive, send)

    @staticmethod
    async def _refuse(scope, receive, send, refusal):
        from fastapi.responses import JSONResponse
        response = JSONResponse({"detail": refusal.detail}, status_code=refusal.status_code,
                                headers=getattr(refusal, "headers", None))
        await response(scope, receive, send)


app = FastAPI(lifespan=lifespan)
app.add_middleware(_ProcessBodyGuard)
app.add_middleware(_ProjectLeaseMiddleware)
app.add_middleware(rate_limit.TrafficPolicy, output_dir=lambda: OUTPUT_DIR)

# Swagger UI, ReDoc and the OpenAPI schema stay out of search results
# (X-Robots-Tag: noindex). Outermost, so every response on those paths has it.
import robots_headers


class _QuietAccessLog(logging.Filter):
    """Drop the access-log line of a successful status poll, config read or
    remote-worker call: they are most of the traffic, and every line is a
    write on the event loop (and into the log spool). Errors (>= 400) on
    those paths are still logged."""

    QUIET_PREFIXES = ("/api/status/", "/api/config", "/internal/worker/")

    def filter(self, record):
        try:
            args = record.args
            if (isinstance(args, tuple) and len(args) >= 5 and int(args[4]) < 400
                    and str(args[2]).startswith(self.QUIET_PREFIXES)):
                return False
        except Exception:
            pass
        return True


logging.getLogger("uvicorn.access").addFilter(_QuietAccessLog())

# Cloud mode: attach middleware + routers at import time (before the app serves).
if BILLING_ENABLED:
    cloud.setup_sync(app)

# MCP server (/mcp): the pipeline as agent-callable tools. Works in both modes —
# cloud requires an osk_ API key, self-host keeps BYOK (see mcp_server.py).
import mcp_server as _mcp_server
app.include_router(_mcp_server.router)

# Free public tools behind the /tools SEO pages: YouTube transcript (existing
# captions only, never the GPU) and the title/description/tag generator.
import free_tools as _free_tools
app.include_router(_free_tools.router)

# Enable CORS for frontend. Cloud mode locks this down to the configured origins.
# Self-host answers this computer, the private network and ALLOWED_ORIGINS
# ("*" for the old wildcard): any web page used to be able to read the local
# API and drive it with the stored keys (local_origin.py).
if not BILLING_ENABLED:
    # Added first so it runs after CORS: a preflight still gets its answer.
    app.add_middleware(local_origin.OriginGuard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=(cloud.settings.allowed_origins if BILLING_ENABLED
                   else (["*"] if local_origin.allows_any() else local_origin.configured_origins())),
    allow_origin_regex=None if BILLING_ENABLED else local_origin.LOCAL_ORIGIN_RE,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # Without this the browser hides them from fetch(), so the clip download had
    # no total to measure against and could not show progress. Safelisted or not,
    # they only become readable to JS once they are named here.
    expose_headers=["Content-Length", "Content-Range", "Accept-Ranges"],
)
if BILLING_ENABLED:
    # Outside CORS: the support-ops routes never answer a browser.
    app.add_middleware(cloud.support_ops.CorsGuard)
app.add_middleware(robots_headers.NoindexDocs)

# --- Who may read /videos and /thumbnails ------------------------------------
# A job id used to be the whole lock on a job's clips and on the untouched
# source sitting next to them. In cloud mode a request now needs one of:
#   * a path signature (?exp=&sig=, media_auth.sign_media_url): what the MCP
#     tools, the webhook payload and the API's download_url hand out;
#   * the owner's media token (?mt= or the os_media cookie, /api/media-token):
#     what the dashboard's <video>/<img> tags carry;
#   * the owner's own Authorization / X-API-Key header (agents, curl).
# Bare links to jobs older than MEDIA_LEGACY_CUTOFF keep working until
# MEDIA_LEGACY_UNTIL: those went out in webhooks and MCP answers before any of
# this existed. Self-host (no billing) stays open, as before.
_MEDIA_LEGACY_CUTOFF = media_auth.parse_instant(media_auth.MEDIA_LEGACY_CUTOFF)
_MEDIA_LEGACY_UNTIL = media_auth.parse_instant(media_auth.MEDIA_LEGACY_UNTIL)
# job_id -> (owner uid or None, created_at epoch or None, cached_at). Owners
# never change, so a hit is kept; a miss is re-asked after a minute (the
# Project row appears when the job completes).
_media_project_cache: Dict[str, tuple] = {}
_MEDIA_PROJECT_CACHE_MAX = 5000
_MEDIA_PROJECT_MISS_TTL = 60.0
_media_legacy_logged: set = set()


def _media_secret() -> str:
    if not BILLING_ENABLED:
        return ""
    return (_cloud_config.settings.jwt_secret or "") if _cloud_config else ""


def _write_owner_marker(directory: str, user_id) -> None:
    """``.owner`` sidecar: lets /videos (and the account purge) find the owner
    of a directory after a restart has emptied the in-memory stores."""
    if user_id is None:
        return
    # Callers join a client-influenced id onto OUTPUT_DIR or THUMBNAILS_DIR, so
    # the marker may only land in a direct child of one of those two: a "../x"
    # or absolute id must not plant ownership of somebody else's directory.
    real = os.path.realpath(directory)
    bases = (os.path.realpath(OUTPUT_DIR), os.path.realpath(THUMBNAILS_DIR))
    if os.path.dirname(real) not in bases or real in bases:
        print(f"⚠️ Refusing owner marker outside the output dirs: {os.path.basename(directory)!r}")
        return
    # Ownership is set once. A directory that already names another user keeps it.
    existing = _read_owner_marker(real)
    if existing is not None and existing != str(user_id):
        print(f"⚠️ Refusing to change the owner of {os.path.basename(real)}")
        return
    try:
        os.makedirs(real, exist_ok=True)
        with open(os.path.join(real, ".owner"), "w") as f:
            f.write(str(user_id))
    except OSError as e:
        print(f"⚠️ Could not write owner marker in {os.path.basename(directory)}: {e}")


def _is_uuid_id(value) -> bool:
    """Job, SaaSShorts and thumbnail-session ids are lowercase uuid4 strings."""
    return isinstance(value, str) and bool(_JOB_ID_RE.match(value))


async def _assert_disk_job_owner(request, job_id: str) -> None:
    """Owner check for a job this instance holds no in-memory record of (it
    finished on the other container during a deploy, or memory was swept):
    resolve the owner from ``.owner`` / the Project row, like /videos does."""
    if not BILLING_ENABLED:
        return
    owner = await _media_owner("videos", job_id)
    if owner is None:
        # No owner on disk or in the database: nobody's (see _assert_job_owner).
        raise HTTPException(status_code=404, detail="Not found")
    user = await _user_from_request(request)
    if user is None or str(user.id) != owner:
        raise HTTPException(status_code=404, detail="Not found")


async def _claim_thumbnail_session_id(request, session_id) -> str:
    """The thumbnail session id the caller may use: their own existing one, or
    a fresh server-minted id when the client sent none or a malformed one (the
    id becomes a directory name, so only uuid4 strings are accepted)."""
    session = thumbnail_sessions.get(session_id) if session_id else None
    if session is not None:
        await _assert_job_owner(request, session)
        _touch_thumbnail_session(session_id)
        return session_id
    if not _is_uuid_id(session_id):
        return str(uuid.uuid4())
    if BILLING_ENABLED:
        disk_owner = _read_owner_marker(os.path.join(THUMBNAILS_DIR, session_id))
        if disk_owner is not None:
            caller = await _owner_id(request)
            if caller is None or str(caller) != disk_owner:
                raise HTTPException(status_code=404, detail="Not found")
    return session_id


def _touch_thumbnail_session(session_id):
    now = time.time()
    session = thumbnail_sessions.get(session_id)
    if session is not None:
        session["last_used"] = now
    if _is_uuid_id(session_id):
        directory = Path(THUMBNAILS_DIR, session_id)
        if not directory.is_symlink():
            with suppress(FileNotFoundError):
                os.utime(directory, (now, now), follow_symlinks=False)


async def _thumbnail_accessed(path):
    try:
        await asyncio.to_thread(_touch_thumbnail_session, path.split("/", 1)[0])
    except OSError as error:
        print(f"⚠️ Could not refresh thumbnail expiry ({type(error).__name__})")


def _read_owner_marker(directory: str) -> Optional[str]:
    try:
        with open(os.path.join(directory, ".owner")) as f:
            return f.read().strip() or None
    except OSError:
        return None


async def _media_project(job_id: str):
    """(owner, created_at) of the Project row for ``job_id``, cached."""
    now = time.time()
    hit = _media_project_cache.get(job_id)
    if hit is not None and (hit[0] is not None or now - hit[2] < _MEDIA_PROJECT_MISS_TTL):
        return hit[0], hit[1]
    owner = created = None
    if BILLING_ENABLED and _JOB_ID_RE.match(job_id or ""):
        try:
            from sqlalchemy import select
            from cloud.models import Project
            from cloud import database as cloud_db
            async with cloud_db.session() as s:
                row = (await s.execute(
                    select(Project.user_id, Project.created_at).where(Project.job_id == job_id)
                )).first()
            if row is not None:
                owner = str(row[0])
                created = row[1].timestamp() if row[1] is not None else None
        except Exception as e:
            print(f"⚠️ /videos owner lookup failed: {e}")
            return None, None
    if len(_media_project_cache) >= _MEDIA_PROJECT_CACHE_MAX:
        _media_project_cache.clear()
    _media_project_cache[job_id] = (owner, created, now)
    return owner, created


async def _media_owner(kind: str, segment: str) -> Optional[str]:
    """The user who owns ``/<kind>/<segment>/...``, or None if nobody we know."""
    def _uid(record):
        owner = record.get("user_id") if isinstance(record, dict) else None
        return str(owner) if owner is not None else None

    if kind == "thumbnails":
        owner = _uid(thumbnail_sessions.get(segment))
        return owner or _read_owner_marker(os.path.join(THUMBNAILS_DIR, segment))
    if project_files.deleted(OUTPUT_DIR, segment):
        return None
    owner = _uid(jobs.get(segment))
    if owner is None and segment.startswith("saas_"):
        owner = _uid(saas_jobs.get(segment[len("saas_"):]))
    if owner is None:
        owner = _read_owner_marker(os.path.join(OUTPUT_DIR, segment))
    if owner is None:
        owner, _ = await _media_project(segment)
    return owner


async def _media_legacy_ok(segment: str) -> bool:
    """A bare link to a job made before signing existed, inside the grace."""
    if _MEDIA_LEGACY_UNTIL is None or time.time() >= _MEDIA_LEGACY_UNTIL:
        return False
    if _MEDIA_LEGACY_CUTOFF is None:
        return False
    owner, created = await _media_project(segment)
    return owner is not None and created is not None and created < _MEDIA_LEGACY_CUTOFF


def _media_denied():
    return HTTPException(status_code=403, detail=(
        "This media link is missing its signature or has expired. Fetch a fresh "
        "link (get_job_status / list_clips, or GET /api/status/{job_id} and use "
        "download_url), or send your API key in the Authorization header."))


async def _authorize_media(kind: str, path: str, scope) -> Optional[str]:
    """``authorize`` hook of the /videos and /thumbnails mounts. Returns what
    let the caller in (``_media_redirect`` only acts for the owner)."""
    secret = _media_secret()
    if not secret:
        return None
    request = Request(scope)
    params = request.query_params
    cleaned = path.replace("\\", "/").strip("/")
    sig = params.get("sig")
    signed = bool(sig and media_auth.verify_path_signature(
        f"{kind}/{cleaned}", params.get("exp"), sig, secret))
    segment = cleaned.split("/", 1)[0]
    tokens = [t for t in (params.get("mt"), request.cookies.get(media_auth.MEDIA_COOKIE_NAME)) if t]
    if signed and not tokens:
        return "signature"
    owner = await _media_owner(kind, segment)
    if owner is not None:
        # Also behind a valid signature: the dashboard plays a fresh job
        # through the signed links of its status, with the owner's cookie.
        for candidate in tokens:
            if media_auth.verify_user_token(candidate, secret) == owner:
                # A token lives 12 h: a banned or erased account's must stop
                # working when the account does.
                if BILLING_ENABLED:
                    from cloud import auth as _cloud_auth
                    if not await _cloud_auth.media_token_account_active(owner):
                        continue
                return "owner"
        if signed:
            return "signature"
        if request.headers.get("authorization") or request.headers.get("x-api-key"):
            user = await _user_from_request(request)
            if user is not None and str(user.id) == owner:
                return "owner"
    if signed:
        return "signature"
    name = os.path.basename(cleaned)
    is_edit_asset = (broll.is_asset_file(name) or endcard.is_asset_file(name)
                     or bool(re.fullmatch(rf"music_asset_{music.ID}\.(?:m4a|json)", name)))
    if (kind == "videos" and not is_edit_asset
            and await _media_legacy_ok(segment)):
        if segment not in _media_legacy_logged and len(_media_legacy_logged) < 10000:
            _media_legacy_logged.add(segment)
            print(f"🔓 Unsigned /videos link to a pre-signing job served ({segment[:8]}…)")
        return "legacy"
    raise _media_denied()


def _signed_media_url(url_path: str, base: str = "") -> str:
    """A ``/videos`` or ``/thumbnails`` path, signed when there is a secret,
    absolute when ``base`` is given. Unchanged in self-host."""
    secret = _media_secret()
    if not secret:
        return f"{base.rstrip('/')}{url_path}" if base and url_path.startswith("/") else url_path
    return media_auth.sign_absolute_url(base, url_path, secret)


# What a browser sends for a player, an image or a link it follows by itself.
# A script's fetch says "cors" and gets the bytes from here: across two hosts
# its redirect arrives at storage with no origin, and storage would refuse it.
_MEDIA_REDIRECT_MODES = frozenset({"no-cors", "navigate"})


async def _storage_media_url(owner, job_id: str, filename: str, *, download=False) -> Optional[str]:
    """The archived copy of a job's file, when storage holds exactly that file
    (``cloud/media_redirect``); None in self-host and whenever this host has
    to serve it."""
    if not BILLING_ENABLED or not owner:
        return None
    if not _JOB_ID_RE.match(job_id or "") or not filename or "/" in filename or "\\" in filename:
        return None
    from cloud import media_redirect
    flags = {"download": True} if download else {}
    return await media_redirect.storage_url(
        owner, job_id, filename, local_path=os.path.join(OUTPUT_DIR, job_id, filename), **flags)


async def _media_redirect(path: str, scope, granted: Optional[str] = None) -> Optional[str]:
    """``redirect`` hook of the /videos mount. It runs after the guard and
    the authorization, for a browser's own GET only: an API client, a HEAD and
    a script's fetch keep getting the file from this host as before. And only
    for the owner (media token or credentials, with or without a signature):
    a signed link by itself expires, and the storage link it would be traded
    for does not."""
    if granted != "owner" or scope.get("method") != "GET":
        return None
    request = Request(scope)
    if request.query_params.get("download") == "1":
        return None
    mode = request.headers.get("sec-fetch-mode", "").strip().lower()
    if mode not in _MEDIA_REDIRECT_MODES:
        return None
    job_id, _, filename = path.replace("\\", "/").strip("/").partition("/")
    if not filename:
        return None
    return await _storage_media_url(await _media_owner("videos", job_id), job_id, filename)


@app.get("/api/media-url")
async def media_url(job_id: str, filename: str, request: Request, download: bool = False):
    """Where the caller can fetch one of their own clips from storage:
    ``{"url": ...}``, or null when only this host has that file as it is now.
    The dashboard's download asks here first, so the bytes of a finished clip
    do not go through the API."""
    user = await _user_from_request(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    owner = await _media_owner("videos", job_id) if _JOB_ID_RE.match(job_id or "") else None
    if owner is None or owner != str(user.id) or not _media_guard(f"{job_id}/{filename}"):
        raise HTTPException(status_code=404, detail="Not found")
    return {"url": await _storage_media_url(owner, job_id, filename, download=True)
            if download else await _storage_media_url(owner, job_id, filename)}


@app.post("/api/media-token")
async def issue_media_token(request: Request):
    """A short-lived token for the caller's own media, for the places that
    cannot send a header: the dashboard appends it to /videos and /thumbnails
    URLs (``mt=``) and also gets it as an HttpOnly cookie on this host."""
    secret = _media_secret()
    if not secret:
        return {"token": None, "expires_in": None}
    user = await _user_from_request(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    ttl = media_auth.MEDIA_TOKEN_TTL_SECONDS
    token = media_auth.mint_user_token(user.id, secret, ttl)
    response = JSONResponse({"token": token, "expires_in": ttl,
                             "expires_at": int(time.time()) + ttl})
    public = os.environ.get("PUBLIC_API_URL", "")
    response.set_cookie(media_auth.MEDIA_COOKIE_NAME, token, max_age=ttl, path="/",
                        httponly=True, samesite="lax",
                        secure=public.startswith("https://") or request.url.scheme == "https")
    return response


# Mount static files for serving videos. A miss under /videos/<job_id>/ first
# tries to bring the job back from R2 (see restoring_static.py): the players
# of a reopened project used to 404 while the transcript requests were still
# restoring it. Late-bound lambda: the restorer is defined further down.
from restoring_static import RestoringStaticFiles
import media_auth
app.mount("/videos", RestoringStaticFiles(
    directory=OUTPUT_DIR,
    guard=_media_guard,
    authorize=lambda path, scope: _authorize_media("videos", path, scope),
    redirect=lambda path, scope, granted: _media_redirect(path, scope, granted),
    restorer=lambda job_id: _restore_for_public_path(job_id)), name="videos")

# Mount static files for serving thumbnails
THUMBNAILS_DIR = os.path.join(OUTPUT_DIR, "thumbnails")
os.makedirs(THUMBNAILS_DIR, exist_ok=True)
THUMBNAIL_RETENTION_SECONDS = int(os.getenv("THUMBNAIL_RETENTION_SECONDS", "86400"))
ACTOR_UPLOAD_RETENTION_SECONDS = int(os.getenv("ACTOR_UPLOAD_RETENTION_SECONDS", "3600"))
# Same allowlist as /videos: images only, never a session's scratch files.
app.mount("/thumbnails", RestoringStaticFiles(
    directory=THUMBNAILS_DIR, guard=media_auth.is_servable,
    authorize=lambda path, scope: _authorize_media("thumbnails", path, scope),
    accessed=_thumbnail_accessed), name="thumbnails")


def _sweep_thumbnail_sessions(now):
    if THUMBNAIL_RETENTION_SECONDS <= 0:
        return
    cutoff = now - THUMBNAIL_RETENTION_SECONDS
    root = Path(THUMBNAILS_DIR)
    names = set(thumbnail_sessions)
    if root.is_dir():
        names.update(path.name for path in root.iterdir() if _is_uuid_id(path.name))
    for session_id in names:
        session = thumbnail_sessions.get(session_id)
        event = (session or {}).get("transcript_event")
        if event is not None and not event.is_set():
            continue
        directory = root / session_id if _is_uuid_id(session_id) else None
        exists = directory is not None and directory.is_dir() and not directory.is_symlink()
        last_used = session.get("last_used", 0) if session is not None else 0
        if exists:
            try:
                last_used = max(last_used, directory.stat().st_mtime)
            except FileNotFoundError:
                exists = False
        if not last_used and session is not None:
            last_used = session.setdefault("last_used", now)
        if last_used < cutoff and (not exists or _remove_work_dir(directory)):
            if thumbnail_sessions.get(session_id) is session:
                thumbnail_sessions.pop(session_id, None)


def _sweep_actor_uploads(now):
    if ACTOR_UPLOAD_RETENTION_SECONDS <= 0:
        return
    cutoff = now - ACTOR_UPLOAD_RETENTION_SECONDS
    root = Path(OUTPUT_DIR)
    for directory in root.glob("saas_actors_*"):
        if (_is_uuid_id(directory.name.removeprefix("saas_actors_")) and not directory.is_symlink()
                and directory.is_dir() and directory.stat().st_mtime < cutoff):
            _remove_work_dir(directory)
    legacy = root / "actor_uploads"
    if legacy.is_dir() and not legacy.is_symlink():
        for path in legacy.glob("custom_*.png"):
            with suppress(FileNotFoundError):
                if not path.is_symlink() and path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()


def _safe_under(base_dir: str, user_rel_path: str) -> Optional[str]:
    """Resolve ``user_rel_path`` under ``base_dir`` and reject path traversal.

    Returns the absolute path only if it stays inside ``base_dir`` (after
    following ``..``); otherwise None. Used to sanitize client-supplied file
    references so ``../../.env`` can't escape the output directories.
    """
    base = os.path.realpath(base_dir)
    target = os.path.realpath(os.path.join(base, user_rel_path))
    if target == base or target.startswith(base + os.sep):
        return target
    return None

class ProcessRequest(BaseModel):
    url: str

# Masks user:password credentials embedded in any URL (e.g. the residential
# proxy URL that yt-dlp echoes in its verbose debug output) before the line is
# ever printed to the server console or stored in the job log.
# ``scheme://user:password@host``. The password runs to the LAST ``@`` that is
# followed by a host: a proxy password with an unencoded ``/`` or ``@`` used to
# keep its tail in the log. ``host:443/@channel`` (a port, then a path with an
# ``@``) is not userinfo and is left alone.
_CREDENTIAL_URL_RE = re.compile(
    r'(\w+://)[^:/@\s]+:(?!\d+(?:[/?#\s]|$))\S*@(?=[\w.\-\[\]]+(?:[:/?#\s]|$))')


def _scrub_secrets(line: str) -> str:
    return _CREDENTIAL_URL_RE.sub(r'\1***:***@', line)


# Cloud users don't need (and shouldn't see) implementation details: the ingest
# plumbing (proxy / downloader / cookies) OR which AI model powers it, token
# usage and cost. These are dropped from the client view even when the line is
# emoji-prefixed. Never applied under DEBUG_LOGS (local dev sees everything).
_SENSITIVE_LOG_RE = re.compile(
    # Ingest plumbing
    r'proxy|yt[-_ ]?dlp|youtube-?dl|cookie|residential|po[_ ]?token'
    r'|player_client|extractor|\bdownload|descarg'
    # AI model / provider / cost / pipeline internals
    r'|gemini|openai|anthropic|\bflash\b|\bmodel\b|token|thinking'
    r'|\bcost\b|\$\s*[0-9]|scoring window|shortlist',
    re.IGNORECASE,
)


class _TimedLog(list):
    """A job's log lines plus the time each one arrived (``.times``).

    The dashboard used to stamp every line with the time it was RENDERED, so
    all of them showed the same clock and it changed on every poll.
    """

    def __init__(self, lines=()):
        super().__init__(lines)
        self.times = [time.time()] * len(self)

    def append(self, line):
        super().append(line)
        self.times.append(time.time())

    def extend(self, lines):
        lines = list(lines)
        super().extend(lines)
        self.times.extend([time.time()] * len(lines))


_log_fold_lock = threading.Lock()


def _visible_logs_timed(logs):
    """(lines, times) to surface to the client; see _visible_logs."""
    times = getattr(logs, "times", None)
    if times is not None and len(times) != len(logs):
        times = None
    if not BILLING_ENABLED or DEBUG_LOGS:
        return list(logs), list(times) if times is not None else None
    from log_view import FriendlyLogFold, friendly_logs_timed
    if isinstance(logs, _TimedLog):
        # Polled every 2 s by each open tab: fold only the lines that arrived
        # since the last poll (the fold lives on the log itself, so it goes
        # away with the job). A line whose time is not stamped yet (another
        # thread is between the two appends) waits for the next poll.
        raw_times = logs.times
        fold = getattr(logs, "_friendly", None)
        if fold is None:
            fold = logs._friendly = FriendlyLogFold()
        with _log_fold_lock:
            pairs = fold.feed(logs, raw_times, min(len(logs), len(raw_times))).view()
        return [p[0] for p in pairs], [p[1] for p in pairs]
    pairs = friendly_logs_timed(logs, times)
    return [p[0] for p in pairs], ([p[1] for p in pairs] if times is not None else None)


def _visible_logs(logs):
    """Logs to surface to the client.

    Self-host (BILLING off) shows the full pipeline output so people running
    their own instance can debug. Cloud shows a curated whitelist view
    (log_view.friendly_logs): plain progress for normal users — transcription
    percentage, clip counters — with no file paths, model names or pipeline
    internals.

    DEBUG_LOGS=true forces the full output even under billing — for local dev
    where you run in paid mode but still want the raw logs.
    """
    if not BILLING_ENABLED or DEBUG_LOGS:
        return logs
    from log_view import friendly_logs
    return friendly_logs(logs)


def _handle_job_line(job_id, line, remote=False):
    """One output line of a job's main.py: internal markers are consumed, the
    rest goes to the job's log. ``remote``: the line came from the worker."""
    decoded_line = _scrub_secrets(line.strip())
    if not decoded_line:
        return
    # Internal marker: a clip finished its whole chain and this is the file to
    # serve for it. Consumed here like PROXY_BYTES so it never reaches the
    # user's log.
    if decoded_line.startswith("CLIP_READY "):
        try:
            _, index, filename = decoded_line.split(" ", 2)
            # From the worker, only a plain .mp4 name of the job's own dir.
            plain = not remote or (os.sep not in filename and "/" not in filename
                                   and filename.lower().endswith(".mp4")
                                   and remote_worker.safe_relpath(filename) == filename)
            if remote and plain and (jobs.get(job_id) or {}).get('watermark'):
                # Free plan: only the marked copy is ever announced.
                plain = watermarked.is_marked(filename)
            if job_id in jobs and plain:
                jobs[job_id].setdefault('ready_files', {})[int(index)] = filename
        except ValueError:
            pass
        return
    if decoded_line.startswith("JOB_CPU "):
        # Internal marker: the job's CPU time (main.py, at exit).
        print(f"📊 [job-cpu{'-remote' if remote else ''}] {job_id} {decoded_line[8:]}")
        if not remote:
            # The worker transcribes on its CPU by design: only this host's
            # jobs say whether the GPU build of onnxruntime is the one loaded.
            _note_job_asr(decoded_line[8:])
        return
    if remote and decoded_line.startswith(("SOURCE_READY ", "PROXY_BYTES=", "PROXY_ROUTE=",
                                           "YT_ACCOUNT_LIMITED")):
        return        # this host's own markers: the worker has no say in them
    if decoded_line.startswith("SOURCE_READY "):
        # Internal marker of ``main.py --prepare-only``: where the source is.
        if job_id in jobs:
            jobs[job_id]['remote_source'] = decoded_line.split(" ", 1)[1].strip()
        return
    if decoded_line.startswith("YT_ACCOUNT_LIMITED"):
        # Internal marker from main.py's downloader: the download failed only
        # because YouTube is limiting the account (yt_account). The job goes
        # back in line for when the cooldown is over (_schedule_auto_retry).
        if job_id in jobs:
            jobs[job_id]['yt_limited'] = True
        return
    if decoded_line.startswith("PROXY_BYTES="):
        # Internal marker from main.py's downloader, not a log line.
        try:
            if job_id in jobs:
                jobs[job_id]['proxy_bytes'] = int(decoded_line.split("=", 1)[1])
        except ValueError:
            pass
        return
    if decoded_line.startswith("PROXY_ROUTE="):
        # Which download attempt won and why the free ones failed;
        # persisted at job end (cloud/proxy_ledger). Not shown to clients.
        try:
            from cloud import proxy_ledger as _pl
            route = _pl.parse_route_line(decoded_line)
            if route is not None and job_id in jobs:
                jobs[job_id]['proxy_route'] = route
        except Exception:
            pass
        return
    if remote and job_id in jobs and len(jobs[job_id]['logs']) >= REMOTE_MAX_LOG_LINES:
        return        # a render prints a few hundred lines; the rest is noise
    if _DOWNLOADER_CHATTER.match(decoded_line):
        return
    print(f"📝 [Job Output] {decoded_line}")
    if job_id in jobs:
        jobs[job_id]['logs'].append(decoded_line)


REMOTE_MAX_LOG_LINES = 5000

# ffmpeg fetching a segmented (HLS) source says one line per request and per
# connection: tens of thousands for a long video. They are kept out of the
# job's log, which every status poll reads from start to end, and out of the
# server's own log. The downloader's errors and its summary still print.
_DOWNLOADER_CHATTER = re.compile(r'\[(?:hls|tcp|tls|https?|AVIOContext) @ 0x[0-9a-f]+\] ')


def enqueue_output(out, job_id):
    """Reads output from a subprocess and appends it to jobs logs."""
    try:
        for line in iter(out.readline, b''):
            _handle_job_line(job_id, line.decode('utf-8', 'replace'))
    except Exception as e:
        print(f"Error reading output for job {job_id}: {e}")
    finally:
        out.close()

def _job_nice():
    """Niceness for a job process and everything it starts (ffmpeg, ASR...).

    A job is batch work: when the host is short of CPU it should yield to the
    API answering a user, editor renders included, which run in this process
    at the normal priority. JOB_NICE=0 turns it off."""
    try:
        return max(0, min(19, int(os.environ.get("JOB_NICE", "10"))))
    except ValueError:
        return 10


def _lower_priority():
    n = _job_nice()
    if n:
        os.nice(n)


def _job_encode_env(env):
    """Job env plus the NVENC encode cap that bin/ffmpeg enforces.

    JOB_NVENC_SLOTS (default 4) job encodes at once on the card, host-wide:
    the lock files live on the shared output/ volume, so both containers of a
    deploy handover count against the same slots. Only job processes get it;
    editor renders in this process stay uncapped, like JOB_NICE. 0 turns it
    off."""
    env = dict(env)
    slots = os.environ.get("JOB_NVENC_SLOTS", "4").strip()
    env["NVENC_SLOTS"] = slots if slots.isdigit() else "4"
    env["NVENC_LOCK_DIR"] = os.path.abspath(OUTPUT_DIR)
    return env


async def _paid_proxy_budget_exceeded() -> bool:
    """Today's per-GB proxy budget (PAID_PROXY_DAILY_MB) is spent. Cloud only.
    Fails closed, like proxy_ledger.budget_exceeded: an unknown spend is the
    hard daily ceiling's to protect, so the paid route stays off."""
    if not BILLING_ENABLED:
        return False
    try:
        from cloud import proxy_ledger as _pl
        return bool(await _pl.budget_exceeded())
    except Exception as e:
        print(f"⚠️ Paid-proxy budget check failed, paid route off: {type(e).__name__}: {e}")
        return True


# job id -> (metadata mtime, size, clips announced) of the last read that
# published every announced clip. Ticked every 2 s for every running job,
# local and remote; the metadata JSON is large, so it is parsed again only
# when it changed or a new clip was announced.
_partial_seen: Dict[str, tuple] = {}


def _refresh_partial_result(job_id, output_dir):
    """While a job runs: the clips main.py has announced so far, so the user
    sees each one as it lands."""
    try:
        json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
        if not json_files:
            return
        target_json = json_files[0]
        # It might be being written to: a partial file fails json.load and
        # the next look reads it whole.
        st = os.stat(target_json)
        if st.st_size <= 0:
            return
        announced = len((jobs.get(job_id) or {}).get('ready_files') or {})
        seen_key = (st.st_mtime_ns, st.st_size, announced)
        if _partial_seen.get(job_id) == seen_key:
            return
        with open(target_json, 'r') as f:
            data = json.load(f)
        clips = data.get('shorts', [])
        cost_analysis = data.get('cost_analysis')
        # Only clips main.py has announced as finished. It names the file
        # itself, so a clip shows up WITH its hook and captions instead of as
        # the bare reframe, and it is never served while ffmpeg is still
        # writing it. A clip whose marker never arrives (it failed) simply
        # stays hidden until the job ends and the result is rebuilt from disk.
        ready_files = (jobs.get(job_id) or {}).get('ready_files') or {}
        ready_clips = []
        for i, clip in enumerate(clips):
            clip_filename = ready_files.get(i)
            if not clip_filename:
                continue
            clip_path = os.path.join(output_dir, clip_filename)
            if os.path.exists(clip_path) and os.path.getsize(clip_path) > 0:
                clip['video_url'] = f"/videos/{job_id}/{clip_filename}"
                ready_clips.append(clip)
        if ready_clips:
            jobs[job_id]['result'] = {'clips': ready_clips, 'cost_analysis': cost_analysis, **_result_notes(data)}
        if len(ready_clips) >= announced:
            if len(_partial_seen) > 5000:
                _partial_seen.clear()
            _partial_seen[job_id] = seen_key
    except Exception:
        # Ignore read errors during processing
        pass


FINISHED_LOG_LINES = 1500


def _compact_finished_log(job):
    """Keep the last FINISHED_LOG_LINES of a finished job's log. Self-hosted
    jobs stay in ``jobs`` for as long as the server runs (projects are kept),
    and every line of every job stayed in memory with them."""
    logs = job.get("logs")
    if not isinstance(logs, list) or len(logs) <= FINISHED_LOG_LINES:
        return
    dropped = len(logs) - FINISHED_LOG_LINES
    times = getattr(logs, "times", None)
    del logs[:dropped + 1]
    logs.insert(0, f"… {dropped + 1} earlier log lines are not kept.")
    if times is not None:
        del times[:dropped]


def _finish_job(job_id, returncode, output_dir):
    """main.py exited (here or on the remote worker): the job's final status
    and result, from the exit code and what is on disk."""
    try:
        _finish_job_status(job_id, returncode, output_dir)
    finally:
        if job_id in jobs:
            _compact_finished_log(jobs[job_id])


def _finish_job_status(job_id, returncode, output_dir):
    job = jobs[job_id]
    job['exit_code'] = returncode
    if job.pop('cancel_requested', False) and returncode != 0:
        job['cancelled'] = True
        job['status'] = 'failed'
        job['logs'].append(CANCELLED_LOG)
        return
    cmd = job.get("cmd") or []
    indexing = "--index-review-transcript" in cmd
    if indexing or (returncode == 0 and "--review-candidates" in cmd):
        plan = candidate_review.read(output_dir)
        manifest = _read_manifest(job_id)
        if plan is None or manifest is None:
            job["status"] = "failed"
            job["logs"].append("❌ The candidate review could not be saved.")
            return
        manifest["stage"] = candidate_review.STATUS
        if indexing and returncode:
            manifest["transcript_index_error"] = "Full transcription did not finish. Saved clips and captions are available. You can retry."
        else:
            manifest.pop("transcript_index_error", None)
        write_json_atomic(_manifest_path(job_id), manifest)
        job["status"] = candidate_review.STATUS
        job["result"] = candidate_review.public_result(plan, directory=output_dir)
        if indexing and returncode:
            job["result"]["transcript_index_error"] = manifest["transcript_index_error"]
        if not indexing:
            _learn(lambda: learning.record_review(job_id, plan["shorts"]))
        return
    if "--replace-clip" in cmd:
        # A replacement never fails the finished job: what it did not commit
        # is put back, and the clips are read from disk as before.
        if returncode != 0:
            _undo_replacement(output_dir, cmd)
            job["logs"].append("❌ The clip could not be replaced. Your clips are as they were.")
        returncode = 0
    if returncode == 0:
        jobs[job_id]['status'] = 'completed'
        jobs[job_id]['logs'].append("Process finished successfully.")

        # Find result JSON
        json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
        if not json_files:
            # Backward-compat rescue if outputs were written to OUTPUT_DIR root
            if _relocate_root_job_artifacts(job_id, output_dir):
                json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
        if json_files:
            target_json = json_files[0]
            with open(target_json, 'r') as f:
                data = json.load(f)

            # Enhance result with video URLs
            base_name = os.path.basename(target_json).replace('_metadata.json', '')
            clips = data.get('shorts', [])
            cost_analysis = data.get('cost_analysis')
            if not clips and data.get("no_highlights") is True:
                if BILLING_ENABLED:
                    job["status"] = "failed"  # release the reservation
                    job["logs"].append("❌ No moments with a clear payoff were found.")
                else:
                    job["result"] = {"clips": [], "no_highlights": True, "cost_analysis": cost_analysis, **_result_notes(data)}
                return

            rendered, missing = _clips_actually_rendered(
                job_id, output_dir, base_name, clips)
            validation_issues = _validation_issues(clips)
            if validation_issues:
                job["result"] = {"clips": rendered, "cost_analysis": cost_analysis,
                                 "validation_issues": validation_issues}
            if not rendered:
                # Nothing to hand over: fail the job so _settle_reservation
                # releases the minutes instead of committing them.
                jobs[job_id]['status'] = 'failed'
                jobs[job_id]['logs'].append(
                    "No clips could be rendered from this video.")
            else:
                if missing:
                    jobs[job_id]['logs'].append(
                        f"⚠️ {missing} of {len(clips)} clips failed to render.")
                jobs[job_id]['result'] = {'clips': rendered, 'cost_analysis': cost_analysis, **_result_notes(data),
                                          **({"validation_issues": validation_issues} if validation_issues else {})}
                if not BILLING_ENABLED:
                    loop = asyncio.get_event_loop()
                    loop.run_in_executor(None, upload_job_artifacts, output_dir, job_id)
        else:
            jobs[job_id]['status'] = 'failed'
            jobs[job_id]['logs'].append("No metadata file generated.")
    else:
        jobs[job_id]['status'] = 'failed'
        jobs[job_id]['logs'].append(_scrub_secrets(f"Process failed with exit code {returncode}"))
        if returncode == -9 and not job.get('timed_out'):
            job["logs"].append("❌ The system killed the processing job (SIGKILL). "
                               "Check the host or container logs for the cause. "
                               "A shorter source range can reduce resource use.")


# Editor renders, zips, dubbing and link downloads run for minutes. They used
# the loop's default pool (cpu + 4 threads), the same one that the short tasks
# every request waits on use (rate-limit claims, GPU admission, status writes,
# URL checks), so a dozen renders at once made logins and submissions hang.
EDITOR_RENDER_WORKERS = max(1, _int_env("EDITOR_RENDER_WORKERS", max(2, (os.cpu_count() or 4) // 2)))
_EDIT_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=EDITOR_RENDER_WORKERS,
                                                   thread_name_prefix="editor")


def _kill_job_group(process):
    """SIGKILL a job's whole process group (main.py and everything it started)."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        with suppress(OSError):
            process.kill()


async def _run_main(job_id, cmd, env, tick=None):
    """Run a main.py command of ``job_id`` to its end and return its exit
    code: output lines into the job's log, the manifest heartbeated, ``tick``
    called every couple of seconds. Cancelled (the server is stopping): the
    child is killed so it cannot keep writing into the job dir while the next
    instance resumes the same job."""
    # The job's Gemini calls are counted against its own limit and share the
    # cache and ledger of this instance (ai_usage.py, ai_cache.py).
    env = {**env, "AI_USAGE_JOB": str(job_id), "AI_USAGE_DB": ai_usage.db_path(), "AI_CACHE_DIR": ai_cache.root()}
    # Started off the event loop and without preexec_fn: a preexec_fn makes
    # Python fork() this whole process (GPU mappings and all) instead of a
    # cheap vfork, and that fork stalled every request for a few hundred ms
    # per job start. The niceness comes from nice(1), which execs the job in
    # place (same pid, so kill() still reaches main.py).
    nice = _job_nice()
    launch = (["nice", "-n", str(nice), *cmd]
              if nice and shutil.which("nice") else list(cmd))
    pausable = not BILLING_ENABLED and "--audio-first" in cmd
    # Every job in its own process group, stopped as a group: killing only
    # main.py left its ffmpeg, renderer and range downloads running, holding
    # CPU and encoder locks and writing into a directory that the next run of
    # the job (or the next job in the slot) was already using.
    process = await asyncio.to_thread(
        subprocess.Popen,
        launch,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, # Merge stderr to stdout
        env=env,
        cwd=os.getcwd(),
        preexec_fn=(_lower_priority if nice and launch[0] != "nice" else None),
    )
    # We need to capture logs in a thread because Popen isn't async
    t_log = threading.Thread(target=enqueue_output, args=(process.stdout, job_id))
    t_log.daemon = True
    t_log.start()

    last_heartbeat = time.time()
    deadline = time.time() + LOCAL_MAX_SECONDS if LOCAL_MAX_SECONDS > 0 else None
    while process.poll() is None:
        if deadline is not None and time.time() > deadline:
            print(f"⏱️ {job_id} ran past LOCAL_MAX_SECONDS ({LOCAL_MAX_SECONDS}s): stopping it.")
            job = jobs.get(job_id)
            if job is not None:
                # Marked, so the failure is final: a second run of the same
                # source would take as long again (``_should_auto_retry``), and
                # the exit code below is the API's own kill, not the system's.
                job['timed_out'] = True
                job['logs'].append(f"❌ Processing took longer than {_duration_words(LOCAL_MAX_SECONDS)} "
                                   "and was stopped. Try a shorter range of the source.")
            _kill_job_group(process)
            await asyncio.to_thread(process.wait)
            break
        if (jobs.get(job_id) or {}).get("cancel_requested") or (
                pausable and (jobs.get(job_id) or {}).get("pause_requested")):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.to_thread(process.wait, 4)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await asyncio.to_thread(process.wait)
            break
        try:
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            _kill_job_group(process)
            raise
        if time.time() - last_heartbeat >= HEARTBEAT_EVERY:
            _touch_manifest(job_id)
            last_heartbeat = time.time()
        if tick is not None:
            tick()
    # The exit code can be read before the reader thread saw the last lines
    # (SOURCE_READY is printed right before the exit).
    await asyncio.to_thread(t_log.join, 5)
    return process.returncode


async def run_job(job_id, job_data):
    """Executes the subprocess for a specific job."""
    if job_id in _remote_jobs:
        return await _run_job_remote(job_id, job_data)

    cmd = job_data['cmd']
    env = _job_encode_env(job_data['env'])
    if await _paid_proxy_budget_exceeded():
        # The daily paid-proxy budget ran out while this job was queued.
        env.pop("PROXY_URL", None)
    output_dir = job_data['output_dir']

    jobs[job_id]['status'] = 'processing'
    jobs[job_id]['logs'].append("Job started by worker.")
    print(f"🎬 [run_job] Executing command for {job_id}: {_scrub_secrets(' '.join(map(str, cmd)))}")

    try:
        returncode = await _run_main(
            job_id, cmd, env, tick=lambda: _refresh_partial_result(job_id, output_dir))
        log_tail = list(jobs[job_id]["logs"])[-12:]
        paused_for_ai = returncode != 0 and any("ANALYSIS_RESUMABLE" in line for line in log_tail)
        paused_for_download = returncode != 0 and any(
            line.startswith("DISCOVERY_DOWNLOAD_RESUMABLE ") for line in log_tail)
        requested = jobs[job_id].pop("pause_requested", False)
        if returncode != 0 and "--audio-first" in cmd and (requested or paused_for_ai or paused_for_download):
            reason = ("The audio connection was interrupted. Resume discovery to continue the download."
                      if paused_for_download else None)
            if _pause_discovery(job_id, jobs[job_id], reason):
                return
        _finish_job(job_id, returncode, output_dir)
    except Exception as e:
        jobs[job_id]['status'] = 'failed'
        _replacement_ended(job_id)
        # Exception text can embed URLs with credentials (e.g. the proxy URL
        # inside a yt-dlp/httpx error) — scrub before it reaches client logs.
        jobs[job_id]['logs'].append(_scrub_secrets(f"Execution error: {str(e)}"))


# --- A job rendered by the remote worker -------------------------------------
REMOTE_LOST_LOG = "Execution error: the remote worker stopped answering (killed)."


def _server_gemini_key():
    """The model key this server gives its own jobs, or None."""
    try:
        if BILLING_ENABLED:
            return managed_keys.gemini_key()
    except Exception:
        return None
    return os.environ.get("GEMINI_API_KEY") or None


def _remote_eligible(job_id, priority) -> bool:
    """Whether a queued entry may go to the remote worker: a free job that
    never failed here, whose command the worker can repeat, and that uses the
    server's own model key (a caller's key never leaves this host)."""
    job = jobs.get(job_id)
    if not job or job.get('status') != 'queued' or job.get('env') is None:
        return False
    try:
        card = endcard.generation_config(job['env'].get("CLIP_ENDCARD_JSON"), allow_asset=True)
        if card and card.get("asset_id"):
            # The worker's input protocol transfers source/transcript/scenes,
            # not project-owned artwork. Keep this render on the local host.
            return False
        if job['env'].get(campaigns.OPTION):
            return False
    except endcard.EndCardError:
        return False
    if priority < _queue_mode.FREE_PRIORITY or job.get('auto_retries'):
        return False
    if job_id in _running_jobs or job_id in _admitting:
        return False
    if "--replace-clip" in (job.get('cmd') or []):
        return False             # it renders into this host's finished job
    parsed = remote_worker.worker_args(job.get('cmd'))
    if parsed is None:
        return False
    if "twitch.tv" in parsed[0].lower():
        return False             # its viewer-clip signal needs this host's keys
    key = job['env'].get("GEMINI_API_KEY")
    if not key or key != _server_gemini_key():
        return False
    return os.path.exists(_manifest_path(job_id))


def _claim_remote_job(worker, source_only=False, downloads=False, hook_recipes=False,
                      light_windows=False):
    """Hand the next eligible queued job to the remote worker, or None.
    ``(job_id, claim)``. Loop thread only: it edits the heap.
    ``source_only``: the worker wants the source alone (it has its own card).
    ``downloads``: it fetches a video link itself (``_worker_link``).
    ``hook_recipes``: it sends hook recipes (remote_worker.adopt_recipe).
    ``light_windows``: it asks for a light job's windows (light_source.py).

    Only while a job is already waiting for a GPU slot: with room on the card
    the job runs here, where it is faster."""
    if not _remote_enabled() or _draining or _stopping:
        return None
    if len(_remote_jobs) >= REMOTE_WORKER_SLOTS or not _admitting:
        return None
    if time.time() < _remote_breaker["until"]:
        return None
    if _remote_quiet(worker) or _remote_standby_idle(worker):
        return None
    heap = job_queue._queue
    for entry in sorted(heap):
        prio, _key, job_id = entry
        if not _remote_eligible(job_id, prio):
            continue
        heap.remove(entry)
        heapq.heapify(heap)
        _queue_changed()
        job = jobs[job_id]
        if os.path.exists(_expired_marker(job_id)):
            # The other instance of a deploy ended it as starved a moment ago.
            job_queue.task_done()
            job['status'] = 'failed'
            job['queue_expired'] = True
            try:
                with open(_expired_marker(job_id)) as f:
                    kind = f.read()
            except OSError:
                kind = ""
            job['logs'].append(_expired_log(kind))
            continue
        _cap_clips_at_dispatch(job, prio)
        _running_jobs.add(job_id)
        _remote_jobs.add(job_id)
        job['remote'] = True  # its metadata was written on another machine
        job['run_started'] = time.time()
        _touch_manifest(job_id, started=True)
        claim = remote_worker.begin(job['output_dir'], worker, source_only=source_only,
                                    downloads=downloads, hook_recipes=hook_recipes,
                                    light_windows=light_windows)
        print(f"🛰️ Job {job_id} goes to the remote worker {str(worker)[:40]!r}.")
        asyncio.create_task(run_job_wrapper(job_id))
        return job_id, claim
    return None


_SOURCE_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov", ".m4v")


def _worker_link(output_dir, cmd, env):
    """The link the worker that claimed the job fetches on its own, or None
    when this host prepares the source as usual: the worker did not ask to
    download, the job is not a link of a site on the closed list, a whole
    copy is already in the download cache here (sending that costs no
    request of anybody's account), or an earlier run on this host left the
    job's video in its directory (a job resumed after a deploy): fetched
    again, it could not come back, since a worker never replaces a file that
    was there before it."""
    if "--source-audio-language" in cmd or env.get("CLIP_EXACT_RANGE") == "1":
        return None
    if not remote_worker.downloads(output_dir):
        return None
    link = remote_worker.link_of(cmd)
    if link is None:
        return None
    try:
        left = os.listdir(output_dir)
    except OSError:
        left = []
    if any(not name.startswith(".") and os.path.splitext(name)[1].lower() in _SOURCE_SUFFIXES
           for name in left):
        return None
    capped = any(str(env.get(name) or "").strip() not in ("", "0")
                 for name in ("MAX_SOURCE_MINUTES", "SOURCE_CAP_MINUTES"))
    if not capped and source_cache.has(link):
        return None
    return link


def _remote_light_source(output_dir) -> bool:
    """A light-source job stays light on the remote worker only when the
    worker holding it said it asks for the windows (an older build drops the
    option and would render the light copy as the source), and while
    ``REMOTE_LIGHT_SOURCE`` is not ``0``. Otherwise it gets the whole source."""
    return (os.environ.get("REMOTE_LIGHT_SOURCE", "1").strip() != "0"
            and remote_worker.light_windows(output_dir))


async def _run_job_remote(job_id, job_data):
    """A job whose main.py runs on the remote worker. This host fetches the
    source (download and cut, ``main.py --prepare-only``) unless the worker
    fetches the link itself (``_worker_link``), publishes the command, then
    follows the files the worker sends into the job dir exactly as it follows
    a subprocess. A worker that goes quiet fails the job as a transient error,
    so it is retried here."""
    cmd = list(job_data['cmd'])
    output_dir = job_data['output_dir']
    jobs[job_id]['status'] = 'processing'
    jobs[job_id]['logs'].append("Job started by worker.")
    handed = False               # the worker was given the job (not just a claim)
    worker_stopped = False       # ...and gave it back because it is restarting
    log_mark = len(job_data['logs'])
    try:
        parsed = remote_worker.worker_args(cmd)
        env = dict(job_data['env'])
        if not _remote_light_source(output_dir):
            # A worker older than light_source.py drops the option and
            # renders the light copy as if it were the source.
            env.pop("LIGHT_SOURCE", None)
        if await _paid_proxy_budget_exceeded():
            env.pop("PROXY_URL", None)
        if remote_worker.source_only(output_dir):
            # A worker with a card of its own transcribes and finds the scenes
            # faster than it can wait for this host to do it for it.
            env.update(remote_worker.source_only_env(env))
        jobs[job_id].pop('remote_source', None)
        link = _worker_link(output_dir, cmd, job_data['env'])
        source = None
        if link is None:
            returncode = await _run_main(job_id, cmd + ["--prepare-only"], env)
            source = jobs[job_id].get('remote_source')
            if returncode != 0 or not source or parsed is None:
                _finish_job(job_id, returncode or 1, output_dir)
                return
        else:
            print(f"🛰️ Job {job_id}: the worker fetches the source itself.")
        options = remote_worker.job_options(job_data['env'], os.environ,
                                            link=link is not None)
        if link is None and job_data['env'].get("CLIP_EXACT_RANGE") == "1":
            options["CLIP_EXACT_RANGE"] = "1"
            options.pop("MAX_SOURCE_MINUTES", None)
            options.pop("SOURCE_CAP_MINUTES", None)
        # A light copy was prepared (light_source.py): the worker renders from
        # it and asks this host for the clips' windows. Never told otherwise,
        # nor when it fetches the link itself (it downloads the whole source).
        if link is None and os.path.isfile(os.path.join(output_dir, light_source.HANDLE_FILE)):
            options["LIGHT_SOURCE"] = "1"
        else:
            options.pop("LIGHT_SOURCE", None)
        # A worker that sends hook recipes skips the hooked-only picture like
        # this host does: the editor's first ask encodes it here from the
        # recipe, which remote_worker.adopt_recipe has read as numbers. One
        # that does not (an older worker) encodes it itself.
        options["HOOK_LAZY"] = "1" if remote_worker.hook_recipes(output_dir) else "0"
        if job_data['env'].get("WATERMARK") == "1":
            # Free plan: the mark is this host's to set, and it is set before
            # the worker can send anything, so /videos refuses the clean
            # deliverables from the first file on.
            watermarked.mark_job(output_dir)
        ready = (remote_worker.set_ready_link(output_dir, link, parsed[1], options)
                 if link is not None
                 else remote_worker.set_ready(output_dir, source, parsed[1], options))
        if not ready:
            jobs[job_id]['status'] = 'failed'
            jobs[job_id]['logs'].append(REMOTE_LOST_LOG)
            return
        remote_worker.touch_seen(output_dir)
        handed = True

        offset = 0
        last_heartbeat = time.time()
        ready_at = time.time()
        returncode = None
        while returncode is None:
            await asyncio.sleep(2)
            if time.time() - last_heartbeat >= HEARTBEAT_EVERY:
                _touch_manifest(job_id)
                last_heartbeat = time.time()
            done = remote_worker.read_done(output_dir)
            lines, offset = remote_worker.read_log(output_dir, offset)
            for line in lines:
                _handle_job_line(job_id, line, remote=True)
            _refresh_partial_result(job_id, output_dir)
            if done is not None:
                returncode = done
                worker_stopped = remote_worker.read_stopping(output_dir)
            elif not remote_worker.is_remote(output_dir):
                returncode = -15            # the claim was dropped under us
            elif (time.time() - remote_worker.last_seen(output_dir) > REMOTE_LEASE_SECONDS
                  or time.time() - ready_at > REMOTE_MAX_SECONDS):
                print(f"🛰️ Remote worker went quiet or too slow on {job_id}; "
                      f"taking the job back.")
                jobs[job_id]['status'] = 'failed'
                jobs[job_id]['logs'].append(REMOTE_LOST_LOG)
                return
        _finish_job(job_id, returncode, output_dir)
        if returncode == 0:
            # The worker's run is the job: the transcript and scenes prepared
            # for it have no reader left (a failed run keeps them for the retry
            # here).
            remote_worker.drop_transcript(output_dir)
        if (returncode == 0 and source and remote_worker.source_is_url(cmd)
                and "--keep-original" not in cmd):
            with suppress(OSError):
                os.remove(source)
    except Exception as e:
        jobs[job_id]['status'] = 'failed'
        jobs[job_id]['logs'].append(_scrub_secrets(f"Execution error: {str(e)}"))
    finally:
        # Whatever happened, the worker's claim ends here, and unless the job
        # completed so does everything the worker uploaded: the retry on this
        # host starts from this host's files. On a cancel (the server is
        # stopping) it all stays: the next instance clears it on resume.
        ok = job_data.get('status') == 'completed'
        if ok or not _stopping:
            # A job that completed is done with its worker even while this
            # instance is being stopped: no claim may outlive the job.
            remote_worker.clear(output_dir, purge=not ok)
            # A worker being restarted hands its jobs back: they run again and
            # say nothing about the worker, so they do not trip the breaker
            # (a restart used to park the worker for its full 30 minutes).
            if handed and not worker_stopped:
                _remote_outcome(ok)
            if not ok:
                # What the worker printed is not this host's diagnosis: the
                # run that follows here writes the log the user, the retry
                # rules and the alerts read.
                job_data['remote_failed'] = True
                logs = job_data['logs']
                del logs[log_mark:]
                times = getattr(logs, 'times', None)
                if times is not None:
                    del times[log_mark:]
                logs.append(REMOTE_LOST_LOG)


@app.get("/health")
async def health():
    """Lightweight liveness probe for uptime monitoring."""
    return {"status": "ok"}


@app.get("/health/ready")
async def health_ready():
    """Readiness probe for the Docker HEALTHCHECK (Dockerfile). Traefik's docker
    provider drops a container from the load balancer as soon as it turns
    unhealthy, so answering 503 from the moment SIGTERM arrives pulls this
    instance out of rotation while it can still serve, instead of after its
    socket is gone. Only SIGTERM flips it: a drain triggered by the instance
    marker starts while the new container is still booting, and going
    unready then would leave nobody routable."""
    if _stopping:
        return JSONResponse({"status": "stopping"}, status_code=503)
    return {"status": "ready"}

# --- Remote worker endpoints (worker.py calls them; nothing else does) --------
# Bearer REMOTE_WORKER_TOKEN, and a per-job claim id for everything after the
# claim. Every refusal is a 404 (the feature may as well not exist) except a
# claim that is no longer the job's, which is 410: the worker drops the job.
# The handlers only read and write the job directory (remote_worker.py), so
# either container of a deploy can answer.
def _worker_auth(request: Request):
    if not _remote_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    header = request.headers.get("authorization") or ""
    token = header[7:].strip() if header[:7].lower() == "bearer " else ""
    if not token or not hmac.compare_digest(token.encode(), REMOTE_WORKER_TOKEN.encode()):
        raise HTTPException(status_code=404, detail="Not found")


def _worker_job(request: Request, job_id: str):
    """``(job dir, claim record)`` of a job this worker holds."""
    _worker_auth(request)
    try:
        ok = str(uuid.UUID(job_id)) == job_id
    except (ValueError, AttributeError, TypeError):
        ok = False
    if not ok:
        raise HTTPException(status_code=404, detail="Not found")
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    data = remote_worker.valid(job_dir, request.headers.get("x-worker-claim") or "")
    if data is None:
        raise HTTPException(status_code=410, detail="This job is no longer yours.")
    return job_dir, data


_WORKER_BODY_MAX = 1024 * 1024


async def _worker_body(request: Request) -> dict:
    """The small JSON body of a worker call, read with a hard size limit."""
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        declared = 0
    if declared > _WORKER_BODY_MAX:
        raise HTTPException(status_code=413, detail="Body too large")
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > _WORKER_BODY_MAX:
            raise HTTPException(status_code=413, detail="Body too large")
    try:
        body = json.loads(bytes(raw) or b"{}")
    except ValueError:
        body = {}
    return body if isinstance(body, dict) else {}


@app.post("/internal/worker/claim")
async def worker_claim(request: Request):
    _worker_auth(request)
    body = await _worker_body(request)
    claimed = _claim_remote_job(str(body.get("worker") or "worker"),
                                source_only=body.get("source_only") is True,
                                downloads=body.get("downloads") is True,
                                hook_recipes=body.get("hook_recipes") is True,
                                light_windows=body.get("light_windows") is True)
    if claimed is None:
        return JSONResponse({"job_id": None})
    return {"job_id": claimed[0], "claim": claimed[1]}


@app.get("/internal/worker/jobs/{job_id}")
async def worker_job(job_id: str, request: Request):
    job_dir, data = _worker_job(request, job_id)
    remote_worker.touch_seen(job_dir)
    if data.get("state") != remote_worker.READY:
        return {"state": remote_worker.PREPARING}
    info = {"state": remote_worker.READY, "source": data.get("source"),
            "source_size": data.get("source_size"), "args": data.get("args") or [],
            "env": data.get("env") or {},
            "transcript_size": int(data.get("transcript_size") or 0),
            "scenes_size": int(data.get("scenes_size") or 0)}
    if data.get("link"):
        info["link"] = data["link"]      # the worker fetches the source itself
    return info


@app.get("/internal/worker/jobs/{job_id}/transcript")
async def worker_transcript(job_id: str, request: Request):
    """The transcript this host prepared for the job (``main.py
    --prepare-only``), as data: the worker reuses it instead of transcribing
    on its CPU. Only for a live claim on a ready job, like the source."""
    job_dir, data = _worker_job(request, job_id)
    body = None
    if data.get("state") == remote_worker.READY:
        body = await asyncio.to_thread(remote_worker.read_transcript, job_dir)
    if body is None:
        raise HTTPException(status_code=404, detail="Not found")
    remote_worker.touch_seen(job_dir)
    return Response(content=body, media_type="application/json")


@app.get("/internal/worker/jobs/{job_id}/scenes")
async def worker_scenes(job_id: str, request: Request):
    """The scene probabilities this host's card prepared for the job's source
    (``main.prepare_scenes``), as data: the worker maps them onto its clips
    instead of running TransNetV2 on its CPU. Same rules as the transcript."""
    job_dir, data = _worker_job(request, job_id)
    body = None
    if data.get("state") == remote_worker.READY:
        body = await asyncio.to_thread(remote_worker.read_scenes, job_dir)
    if body is None:
        raise HTTPException(status_code=404, detail="Not found")
    remote_worker.touch_seen(job_dir)
    return Response(content=body, media_type="application/json")


@app.get("/internal/worker/jobs/{job_id}/source")
async def worker_source(job_id: str, request: Request):
    job_dir, data = _worker_job(request, job_id)
    source = data.get("source") if data.get("state") == remote_worker.READY else None
    real = os.path.realpath(source) if source else ""
    roots = [os.path.realpath(job_dir), os.path.realpath(UPLOAD_DIR)]
    if not real or not any(real.startswith(r + os.sep) for r in roots) or not os.path.isfile(real):
        raise HTTPException(status_code=404, detail="Not found")
    remote_worker.touch_seen(job_dir)
    return StreamingResponse(_source_chunks(real, job_dir), media_type="application/octet-stream",
                             headers={"Content-Length": str(os.path.getsize(real))})


def _window_fetch_state(job_dir):
    try:
        with open(os.path.join(job_dir, light_source.FETCH_FILE)) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _set_window_fetch_state(job_dir, state):
    write_json_atomic(os.path.join(job_dir, light_source.FETCH_FILE),
                      {"state": state, "at": time.time()})


async def _fetch_windows_for_worker(job_id, job_dir):
    """``main.py --fetch-windows`` for a worker's light job: this host's routes
    and the extraction it kept (light_source.HANDLE_FILE). Its PROXY_ROUTE
    line lands in the job like the download's, windows' bytes included."""
    ok = False
    try:
        job = jobs.get(job_id) or {}
        url = remote_worker.source_url(job.get('cmd') or [])
        if url:
            env = dict(job.get('env') or child_env())
            if await _paid_proxy_budget_exceeded():
                env.pop("PROXY_URL", None)
            cmd = [sys.executable, "-u", "main.py", "--fetch-windows", "-u", url, "-o", job_dir]
            ok = await _run_main(job_id, cmd, env) == 0
    except Exception as e:
        print(f"⚠️ Windows for the worker of {job_id} not fetched: {type(e).__name__}: {e}")
    ok = ok and light_source.read_plan(job_dir) is not None
    _set_window_fetch_state(job_dir, "ready" if ok else "failed")


@app.post("/internal/worker/jobs/{job_id}/windows")
async def worker_windows_ask(job_id: str, request: Request):
    """A worker's light job asks for the full-quality windows around its
    clips (numbers only). Fetched once, here, through this host's routes."""
    job_dir, data = _worker_job(request, job_id)
    if (data.get("state") != remote_worker.READY or data.get("link")
            or not os.path.isfile(os.path.join(job_dir, light_source.HANDLE_FILE))):
        raise HTTPException(status_code=404, detail="Not found")
    body = await _worker_body(request)
    spans = light_source.valid_spans(body.get("spans"))
    if spans is None:
        raise HTTPException(status_code=400, detail="Bad windows")
    remote_worker.touch_seen(job_dir)
    state = _window_fetch_state(job_dir).get("state")
    if state in ("running", "ready"):
        return {"state": state}
    light_source.write_want(job_dir, spans)
    _set_window_fetch_state(job_dir, "running")
    asyncio.create_task(_fetch_windows_for_worker(job_id, job_dir))
    return {"state": "running"}


@app.get("/internal/worker/jobs/{job_id}/windows")
async def worker_windows_state(job_id: str, request: Request):
    job_dir, data = _worker_job(request, job_id)
    remote_worker.touch_seen(job_dir)
    state = _window_fetch_state(job_dir).get("state") or "none"
    if state != "ready":
        return {"state": state}
    plan = light_source.read_plan(job_dir)
    if plan is None:
        return {"state": "failed"}
    out = []
    for w in plan["windows"].windows:
        try:
            size = os.path.getsize(os.path.join(job_dir, w["file"]))
        except OSError:
            return {"state": "failed"}
        out.append({"file": w["file"], "start": w["start"], "end": w["end"], "size": size})
    return {"state": "ready", "source": plan["source"], "windows": out}


@app.get("/internal/worker/jobs/{job_id}/windows/{name}")
async def worker_window_file(job_id: str, name: str, request: Request):
    job_dir, data = _worker_job(request, job_id)
    plan = light_source.read_plan(job_dir) if data.get("state") == remote_worker.READY else None
    names = {w["file"] for w in plan["windows"].windows} if plan else set()
    path = os.path.join(job_dir, name)
    if name not in names or os.path.islink(path) or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Not found")
    remote_worker.touch_seen(job_dir)
    return StreamingResponse(_source_chunks(path, job_dir), media_type="application/octet-stream",
                             headers={"Content-Length": str(os.path.getsize(path))})


# Each chunk is one hop through the event loop: big chunks keep the cost of
# feeding the remote worker its sources off the API's one core.
SOURCE_CHUNK = max(256 * 1024, _int_env("SOURCE_CHUNK_BYTES", 4 * 1024 * 1024))
# REMOTE_SOURCE_MBPS is for all transfers together: when a quiet window ends,
# up to REMOTE_WORKER_SLOTS sources leave at once for the same link.
_source_bucket = {"free_at": 0.0}
_source_lock = threading.Lock()


def _source_turn(nbytes) -> float:
    """Seconds this chunk's sender sleeps so the sum stays under the cap."""
    with _source_lock:
        now = time.time()
        start = max(now, _source_bucket["free_at"])
        _source_bucket["free_at"] = start + nbytes * 8 / (REMOTE_SOURCE_MBPS * 1e6)
        return max(0.0, _source_bucket["free_at"] - now)
SOURCE_SEEN_EVERY = 10           # seconds between lease touches while sending


def _source_chunks(path, job_dir):
    """The source file in chunks, touching the worker's lease while it is sent.

    The worker makes no other call during the download, and a source of
    ~1 GB sent from a busy host took more than REMOTE_LEASE_SECONDS (16-nov):
    the job was taken back mid-transfer, four of them tripped the breaker and
    the worker sat idle while this host was the one out of CPU. A sync
    generator: Starlette reads it in a thread, off the event loop."""
    last = time.time()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(SOURCE_CHUNK)
            if not chunk:
                break
            yield chunk
            if REMOTE_SOURCE_MBPS:
                time.sleep(_source_turn(len(chunk)))
            if time.time() - last >= SOURCE_SEEN_EVERY:
                remote_worker.touch_seen(job_dir)
                last = time.time()
    remote_worker.touch_seen(job_dir)


@app.post("/internal/worker/jobs/{job_id}/log")
async def worker_log(job_id: str, request: Request):
    job_dir, _data = _worker_job(request, job_id)
    lines = (await _worker_body(request)).get("lines")
    await asyncio.to_thread(remote_worker.append_log, job_dir,
                            lines if isinstance(lines, list) else [])
    return {"ok": True}


@app.put("/internal/worker/jobs/{job_id}/file")
async def worker_file(job_id: str, request: Request):
    """One chunk of an output file (``name``), appended at ``offset``.
    ``size`` on the last chunk: the file is complete and moves into the job
    dir. Only a job that is rendering takes files, within its budget."""
    job_dir, data = _worker_job(request, job_id)
    q = request.query_params
    name = q.get("name") or ""
    try:
        offset = max(0, int(q.get("offset") or 0))
        size = int(q["size"]) if q.get("size") is not None else None
    except ValueError:
        raise HTTPException(status_code=400, detail="offset and size are numbers")
    if data.get("state") != remote_worker.READY:
        raise HTTPException(status_code=409, detail="The job is not rendering yet.")
    file_max, job_max = REMOTE_MAX_FILE_MB * 1024 * 1024, REMOTE_MAX_JOB_MB * 1024 * 1024
    written = 0
    try:
        # One upload request per job at a time (both containers of a deploy):
        # the room granted below is then really this request's.
        with remote_worker.upload_lock(job_dir):
            rel, tmp, room = remote_worker.open_upload(job_dir, name, offset, file_max, job_max)
            # Disk writes in a thread, 1 MB at a time: written straight from
            # the loop they stalled every request whenever the disk was busy.
            f = await asyncio.to_thread(open, tmp, "ab")
            try:
                buf = bytearray()
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > room:
                        raise remote_worker.UploadError(413, "file too large")
                    buf += chunk
                    if len(buf) >= 1024 * 1024:
                        await asyncio.to_thread(f.write, bytes(buf))
                        buf.clear()
                if buf:
                    await asyncio.to_thread(f.write, bytes(buf))
            finally:
                await asyncio.to_thread(f.close)
            remote_worker.touch_seen(job_dir)
            if size is not None:
                remote_worker.finish_upload(
                    job_dir, rel, size, request.headers.get("x-worker-claim") or "",
                    file_max, job_max)
    except remote_worker.UploadError as e:
        if e.status == 413:
            remote_worker.discard_upload(job_dir, name)
        raise HTTPException(status_code=e.status, detail=e.detail)
    return {"ok": True, "received": offset + written}


@app.post("/internal/worker/jobs/{job_id}/done")
async def worker_done(job_id: str, request: Request):
    job_dir, data = _worker_job(request, job_id)
    ready = data.get("state") == remote_worker.READY
    try:
        body = await _worker_body(request)
        returncode = int(body["returncode"])
    except HTTPException:
        raise  # 413: a body over the limit is not a missing returncode
    except Exception:
        if not ready:
            raise HTTPException(status_code=409, detail="The job is not rendering yet.")
        raise HTTPException(status_code=400, detail="returncode required")
    stopping = returncode != 0 and body.get("stopping") is True
    # The worker could not fetch the link it was given: the job runs here,
    # with this host's routes, and says nothing about the worker.
    no_source = returncode != 0 and ready and body.get("no_source") is True
    if not ready and not stopping:
        raise HTTPException(status_code=409, detail="The job is not rendering yet.")
    # A worker that is being restarted hands back every job it holds, also
    # the ones whose source this host is still preparing: refused, those
    # stayed claimed by nobody until the lease ran out and each counted as a
    # failure of the worker (a restart parked it for the breaker's 30 min).
    remote_worker.mark_done(job_dir, returncode, stopping=stopping, no_source=no_source)
    return {"ok": True}


# Fixed for the life of the process (env only), and asked for by every page
# load: the browser may reuse it for a few minutes.
PUBLIC_CONFIG_CACHE = "public, max-age=300"


@app.get("/api/config")
async def get_config(response: Response):
    response.headers["Cache-Control"] = PUBLIC_CONFIG_CACHE
    return {
        "youtubeUrlEnabled": not DISABLE_YOUTUBE_URL,
        "billingEnabled": BILLING_ENABLED,
        "googleAuthEnabled": bool(BILLING_ENABLED and cloud.settings.google_auth_enabled),
        "jobRetentionSeconds": JOB_RETENTION_SECONDS,
        "candidateReview": not BILLING_ENABLED,
        "highlightDiscovery": not BILLING_ENABLED and livestream.enabled(),
        # This API picks, checks and explains clips without a review step, and
        # runs campaigns. The dashboard keeps its older form without it.
        "autoClips": not BILLING_ENABLED,
        "exportResolutions": (export_quality.BASIC_RESOLUTION_PRESETS if BILLING_ENABLED
                              else export_quality.RESOLUTION_PRESETS),
        # Self-host only: tells the dashboard the Gemini key is optional
        # because the moment picker runs on an OpenAI-compatible server.
        "localLlm": None if BILLING_ENABLED else llm_backend.describe(),
    }

async def _probe_youtube_quality(url: str, *, include_audio=False) -> dict:
    """What the source offers ({max_height, duration, ...}); {} on any failure
    (fail-open). The metering probe a moment ago already asked YouTube for
    this very video: its answer is reused, so a submission costs the account
    one request here instead of two. Otherwise quality_probe.py runs in a
    worker thread."""
    try:
        facts = _metering.probe_facts(url) if BILLING_ENABLED else None
    except Exception:
        facts = None
    if include_audio and BILLING_ENABLED and not facts:
        try:
            await asyncio.wait_for(_metering.run_probe(url, allow_paid=False), ESTIMATE_PROBE_TIMEOUT)
            facts = _metering.probe_facts(url)
        except Exception:
            pass
    if facts and (not include_audio or "audio_languages" in facts):
        return facts

    def _run():
        try:
            proc = subprocess.run(
                [sys.executable, QUALITY_PROBE_SCRIPT, "--url", url],
                capture_output=True, timeout=75, env=child_env(),
            )
            return json.loads(proc.stdout.decode(errors="replace").strip() or "{}")
        except Exception as e:
            print(f"⚠️ Quality probe failed ({e}); starting job without gate.")
            return {}

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _run)


async def _validate_source_url(url: str):
    """400 unless ``url`` is safe to hand to yt-dlp: http(s) on a globally
    routable host (security_utils) and, on YouTube, one video rather than a
    search / playlist / channel page (yt_clients). The download and the
    metering probe check the same things again; this is the one in front of
    the quality probe, which used to have none."""
    from security_utils import assert_public_url, UnsafeURLError
    from yt_clients import youtube_non_video_reason
    try:
        await asyncio.get_event_loop().run_in_executor(None, assert_public_url, url)
    except UnsafeURLError as e:
        raise HTTPException(status_code=400, detail=f"This URL can't be processed: {e}")
    reason = youtube_non_video_reason(url)
    if reason:
        raise HTTPException(status_code=400, detail=(
            f"This link is {reason}. Paste the link of one video "
            "(youtube.com/watch?v=... or youtu.be/...)."))


async def _quality_gate(url: str, force_low: bool, probe=None, *, exact_range=False):
    """Run the pre-flight probe: raises 400 for a too-short source, returns
    the needs_confirmation response for a low-resolution one, else None."""
    if probe is None:
        probe = await _probe_youtube_quality(url)
    # Hard reject, no confirm-and-retry: a too-short source fails the same
    # way on every retry, so letting the user force it just burns the job.
    source_duration = int(probe.get("duration") or 0)
    if not exact_range and MIN_SOURCE_SECONDS > 0 and 0 < source_duration < MIN_SOURCE_SECONDS:
        _reject_short_source(source_duration)
    max_height = int(probe.get("max_height") or 0)
    if not force_low and QUALITY_GATE_MIN_HEIGHT > 0 \
            and 0 < max_height < QUALITY_GATE_MIN_HEIGHT:
        print(f"⚠️ Quality gate: only {max_height}p available for {url} — asking user first.")
        return JSONResponse({
            "needs_confirmation": True,
            "quality_check": {
                "max_height": max_height,
                "min_height": QUALITY_GATE_MIN_HEIGHT,
                "cookies_invalid": bool(probe.get("cookies_invalid")),
            },
        })
    return None


async def _drop_unstarted_job(reservation_id, job_output_dir):
    """Undo a submission refused after its minutes were reserved."""
    _end_submission(os.path.basename(str(job_output_dir or "").rstrip(os.sep)))
    _end_job_dir(os.path.basename(str(job_output_dir or "").rstrip(os.sep)))
    if reservation_id:
        try:
            await _metering.release_reservation(reservation_id)
        except Exception as e:
            print(f"⚠️ Could not release reservation {reservation_id}: {e}")
    # A worker thread: the directory can hold a whole downloaded source.
    await asyncio.to_thread(shutil.rmtree, job_output_dir, True)


MAX_UPLOAD_NAME_BYTES = 120


def _clamp_upload_name(name: str, max_bytes: int = MAX_UPLOAD_NAME_BYTES) -> str:
    """Shorten a client-supplied file name so "<id>_<name>" fits the 255-byte
    limit most filesystems put on a name. The limit is in BYTES, not characters,
    and emoji or math-alphabet letters take 4 each. The extension is kept and
    the cut never lands inside a multi-byte character."""
    if len(name.encode("utf-8")) <= max_bytes:
        return name
    stem, ext = os.path.splitext(name)
    if len(ext.encode("utf-8")) > 16:
        stem, ext = name, ""
    room = max_bytes - len(ext.encode("utf-8"))
    stem = stem.encode("utf-8")[:room].decode("utf-8", "ignore").rstrip()
    return (stem or "upload") + ext


def _media_duration_seconds(path: str) -> float:
    """Container duration via ffprobe; 0.0 on any failure (fail-open)."""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, timeout=30)
        return float(proc.stdout.decode().strip() or 0)
    except Exception:
        return 0.0


def _reject_short_source(duration: float):
    raise HTTPException(status_code=400, detail=(
        f"This video is only {int(duration)}s long — clip generation needs at "
        f"least {MIN_SOURCE_SECONDS}s of material to cut from. It already is "
        f"short-form content."))


# Layouts the caller can let the renderer choose from, mapped to the env var
# each one is gated on. The renderer only ever picks between layouts that are
# switched on here.
#
# This is opt-in per job, not a detector running on every video, because the
# detection is not good enough to be trusted unprompted: measured over the
# 48-clip corpus, routing every video through the on-screen-content check fixed
# 13 clips and spoiled 13 others (talking heads and corner tickers demoted to a
# layout they do not need). Asking the person who knows what they uploaded costs
# them one click and removes that whole class of error. It is also what OpusClip
# does — its "applicable auto layout" panel lets the user pick which layouts the
# AI may apply.
LAYOUT_ENV = {
    "split": "SPLIT_LAYOUT",          # two speakers stacked
    "screencast": "SCREENCAST_LAYOUT",  # slides/screen share over the speaker
    "speaker_cut": "SPEAKER_CUT",     # hard cuts to whoever is talking
    "punch_in": "PUNCH_IN",           # small push on the clip's beats
}

# Stacking and cutting both need to know who is speaking.
LAYOUT_IMPLIES = {
    "split": ["SPEAKER_SIGNAL"],
    "speaker_cut": ["SPEAKER_SIGNAL"],
}

_GENERATION_ENV = {
    *LAYOUT_ENV.values(), "AUTO_LAYOUT", "SPEAKER_SIGNAL", "FRAMING_METHOD", "FRAMING_FOCUS",
    "AUTO_HOOK", "AUTO_HOOK_STYLE", "AUTO_HOOK_DESIGN_JSON", "AUTO_CAPTIONS", "CLIP_ENDCARD_JSON", "CLIP_INTRO_ID", "CLIP_COLOR_LOOK",
    "CLIP_CAPTION_PRESET", "CLIP_CAPTION_ACCENT", caption_vocabulary.OPTION,
    "CLIP_TARGET_MIN", "CLIP_TARGET_MAX", "CLIP_MIN_SECONDS", "CLIP_MAX_SECONDS", "CLIP_EXACT_RANGE",
    # The viral edit for game framings (viral_edit.py).
    "CLIP_VIRAL_EDIT", "CLIP_SFX", "CLIP_MOMENT_BRIEF", "CLIP_VISUAL_DISCOVERY", "CLIP_EXPORT_DETAIL",
    "CLIP_EXPORT_RESOLUTION", content_types.OPTION,
    # Self-host only: a campaign's files and rules, and the whole-file checks.
    campaigns.OPTION, campaigns.RIGHTS_OPTION, "CLIP_QA",
}


# --------------------------------------------------------------------------- #
# Agent uploads: a two-step path for callers that hold a video FILE, not a URL
# (an MCP client handed the file by the user). POST reserves an id and returns
# a PUT URL; the client streams the raw bytes there with no auth beyond the
# unguessable id (so `curl -T` works from any agent runtime); /api/process then
# takes the upload_id. Files live in UPLOAD_DIR under the same retention sweep
# as every other source upload, and the owner recorded at POST is checked at
# process time so a leaked id cannot start a job on someone else's account.
# --------------------------------------------------------------------------- #
pending_uploads: Dict[str, Dict] = {}
# Unconsumed slots are gone after this; a consumed one becomes the job's
# input and follows the job's own retention instead.
UPLOAD_TTL_SECONDS = int(os.environ.get("UPLOAD_TTL_SECONDS", str(6 * 3600)))


def _upload_url_base(request):
    return os.environ.get("PUBLIC_API_URL", "").rstrip("/") or str(request.base_url).rstrip("/")


@app.post("/api/uploads")
async def create_upload(request: Request):
    """Reserve an upload slot. Body (JSON, optional): {"filename": "..."}."""
    user_id = await _owner_id(request)
    if BILLING_ENABLED and user_id is None:
        raise HTTPException(status_code=401, detail="Sign in or use an API key to upload")
    try:
        body = await request.json()
    except Exception:
        body = {}
    filename = _clamp_upload_name(os.path.basename(str((body or {}).get("filename") or "video.mp4")) or "video.mp4")
    if BILLING_ENABLED:
        # Each slot can hold MAX_FILE_SIZE_MB on disk until it expires.
        now = time.time()
        open_slots = sum(1 for sl in pending_uploads.values()
                         if sl.get("user_id") == user_id
                         and now - sl["created"] <= UPLOAD_TTL_SECONDS)
        cap = _cloud_config.MAX_PENDING_UPLOADS_PER_USER
        if open_slots >= cap:
            raise HTTPException(status_code=429, detail=(
                f"You have {open_slots} unused upload slots open (the most is {cap}). "
                "Process or DELETE one, or wait for it to expire."))
    upload_id = str(uuid.uuid4())
    pending_uploads[upload_id] = {
        "user_id": user_id,
        "filename": filename,
        "path": os.path.join(UPLOAD_DIR, f"pending_{upload_id}_{filename}"),
        "created": time.time(),
        "bytes": 0,
        "complete": False,
    }
    return {
        "upload_id": upload_id,
        "upload_url": f"{_upload_url_base(request)}/api/uploads/{upload_id}",
        "method": "PUT",
        "max_mb": MAX_FILE_SIZE_MB,
        "expires_in": UPLOAD_TTL_SECONDS,
        "hint": "PUT the raw video bytes to upload_url (e.g. curl -T video.mp4 <upload_url>), "
                "then call /api/process (or the process_video tool) with this upload_id. "
                "The slot and file are deleted after expires_in seconds if unused, or "
                "DELETE this URL to drop them sooner.",
    }


def _remove_if_present(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


@app.put("/api/uploads/{upload_id}")
async def put_upload(upload_id: str, request: Request):
    """Receive the raw video body for a reserved slot. Streams to disk, capped
    at MAX_FILE_SIZE_MB; a second PUT replaces the first."""
    slot = pending_uploads.get(upload_id)
    if not slot or time.time() - slot["created"] > UPLOAD_TTL_SECONDS:
        pending_uploads.pop(upload_id, None)
        raise HTTPException(status_code=404, detail="Unknown or expired upload_id")
    limit_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    size = 0
    # Disk writes in a thread, 1 MB at a time (as worker_file): written from
    # the loop, a large upload on a busy disk stalled every other request.
    with open(slot["path"], "wb") as out:
        pending = bytearray()
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit_bytes:
                out.close()
                _remove_if_present(slot["path"])
                raise HTTPException(status_code=413, detail=f"File too large. Max size {MAX_FILE_SIZE_MB}MB")
            pending += chunk
            if len(pending) >= 1024 * 1024:
                await asyncio.to_thread(out.write, bytes(pending))
                pending.clear()
        if pending:
            await asyncio.to_thread(out.write, bytes(pending))
    if size == 0:
        _remove_if_present(slot["path"])
        raise HTTPException(status_code=400, detail="Empty body")
    slot.update({"bytes": size, "complete": True})
    duration = await asyncio.get_event_loop().run_in_executor(None, _media_duration_seconds, slot["path"])
    if duration <= 0:
        _remove_if_present(slot["path"])
        slot["complete"] = False
        raise HTTPException(status_code=400, detail="The body is not a readable video file")
    return {"upload_id": upload_id, "bytes": size, "duration_seconds": round(duration, 1),
            "hint": "Now call /api/process with upload_id."}


@app.delete("/api/uploads/{upload_id}")
async def delete_upload(upload_id: str, request: Request):
    """Drop a slot and its file before it expires (owner only in cloud mode)."""
    slot = pending_uploads.get(upload_id)
    if not slot or (BILLING_ENABLED and slot.get("user_id") != await _owner_id(request)):
        raise HTTPException(status_code=404, detail="Unknown or expired upload_id")
    pending_uploads.pop(upload_id, None)
    try:
        os.remove(slot["path"])
    except OSError:
        pass
    return {"deleted": upload_id}


def _sweep_pending_uploads(now=None):
    """Expire agent upload slots older than UPLOAD_TTL_SECONDS (file included).
    Returns the ids removed. Called from the cleanup loop; pure enough to test."""
    now = now or time.time()
    gone = []
    for uid, slot in list(pending_uploads.items()):
        if now - slot["created"] > UPLOAD_TTL_SECONDS:
            pending_uploads.pop(uid, None)
            try:
                os.remove(slot["path"])
            except OSError:
                pass
            gone.append(uid)
    return gone


def _take_pending_upload(upload_id, user_id):
    """The completed upload for this caller, or an HTTPException."""
    slot = pending_uploads.get(upload_id)
    if not slot or (BILLING_ENABLED and slot.get("user_id") != user_id):
        raise HTTPException(status_code=404, detail="Unknown or expired upload_id")
    if not slot.get("complete") or not os.path.exists(slot["path"]):
        raise HTTPException(status_code=409, detail="Upload not received yet: PUT the video to upload_url first")
    if slot.get("claimed_by"):
        raise HTTPException(status_code=409, detail="This upload is already being used by another submission.")
    return slot


def _release_upload_claim(slot, job_id):
    """A refused submission gives its upload back for another try."""
    if slot is not None and slot.get("claimed_by") == job_id:
        slot.pop("claimed_by", None)


def layout_env(requested):
    """Env overrides for the layouts this job allows. Unknown names are ignored
    rather than rejected: a newer dashboard must not break an older API.

    The special value "auto" hands the choice to Gemini (one call per video).
    It composes with explicit picks: layout_picker only ever adds, so asking for
    "auto,punch_in" means "decide the layout yourself, and punch in regardless".
    "none" is the opposite: it switches the picker OFF for this job even when
    the deployment runs with AUTO_LAYOUT=1, for the user who wants the plain
    single crop and nothing clever.
    """
    env = {}
    for name in requested or []:
        key = str(name).strip().lower()
        if key == "auto":
            env["AUTO_LAYOUT"] = "1"
            continue
        if key == "none":
            env["AUTO_LAYOUT"] = "0"
            continue
        var = LAYOUT_ENV.get(key)
        if not var:
            continue
        env[var] = "1"
        for extra in LAYOUT_IMPLIES.get(key, []):
            env[extra] = "1"
    return env


class EstimateRequest(BaseModel):
    url: Optional[str] = None
    seconds: Optional[float] = None  # a local file: the browser read its duration


class AudioTracksRequest(BaseModel):
    url: str


@app.post("/api/process/audio-tracks")
async def process_audio_tracks(req: AudioTracksRequest, request: Request):
    """List language codes a YouTube video offers without downloading media."""
    if DISABLE_YOUTUBE_URL:
        raise HTTPException(status_code=403, detail="YouTube URL ingest is disabled on this deployment.")
    user = await _user_from_request(request) if BILLING_ENABLED else None
    if BILLING_ENABLED and not managed_keys.has_active_entitlement(user):
        raise gemini_missing_error()
    url = req.url.strip()
    if not livestream.youtube_url(url):
        raise HTTPException(status_code=400, detail="Audio track selection requires a YouTube video URL.")
    actor = user.id if user else (request.client.host if request.client else "local")
    _check_probe_rate(f"audio-tracks:{actor}")
    await _validate_source_url(url)
    facts = await _probe_youtube_quality(url, include_audio=True)
    languages = facts.get("audio_languages") or []
    if not (languages or facts.get("duration") or facts.get("max_height")):
        raise HTTPException(status_code=502, detail="Could not check the video's audio tracks. Try again or use default audio.")
    return {"audio_languages": languages}



# The cost line under the link box waits at most this long for the probe.
ESTIMATE_PROBE_TIMEOUT = _int_env("ESTIMATE_PROBE_TIMEOUT", 20)

@app.post("/api/process/estimate")
async def process_estimate(req: EstimateRequest, request: Request):
    """Cost line for the dashboard: what this source would cost before it runs.

    Probes a URL's duration the same way /api/process does (and caches it so
    the submit does not probe twice), or takes the duration of a local file the
    browser already read. Never on the per-GB proxy: a link only that proxy
    can read gets no estimate (``outcome`` None) and is probed again on submit
    with every route. Reserves nothing.
    """
    if not BILLING_ENABLED:
        return {"billing": False}
    user = await _user_from_request(request)
    if not managed_keys.has_active_entitlement(user):
        return {"billing": True, "outcome": None}
    url = (req.url or "").strip()
    balance = None
    if url:
        minutes = _cached_probe(user.id, url)
        if minutes is None:
            # An account the slow lane's brake refuses on submit gets no cost
            # line: its probe would spend a request of a YouTube account on a
            # job that cannot be queued, and those accounts are what every
            # download waits for.
            balance = await _metering.get_balance(user.id)
            if _slow_lane_of(request, user, balance) and _queue_mode.brake_active():
                return {"billing": True, "outcome": None}
            # Its own hourly window: pasting a few links must not use up the
            # probes the submit itself needs.
            _check_probe_rate(f"estimate:{user.id}")
            try:
                minutes = await asyncio.wait_for(
                    _metering.run_probe(url, allow_paid=False), ESTIMATE_PROBE_TIMEOUT)
            except asyncio.TimeoutError:
                # Only the cost line waits on it: without a number the page
                # says nothing, and the submit probes for itself.
                return {"billing": True, "outcome": None}
            except Exception as e:
                from yt_clients import NotASingleVideo
                if isinstance(e, NotASingleVideo):
                    return {"billing": True, "outcome": None, "error": str(e)}
                return {"billing": True, "outcome": None}
            _store_probe(user.id, url, minutes)
    elif req.seconds and req.seconds > 0:
        minutes = float(req.seconds) / 60.0
    else:
        raise HTTPException(status_code=400, detail="Send a url or the file's seconds.")
    if balance is None:
        balance = await _metering.get_balance(user.id)
    processed_before = True
    if balance.get("plan") == "free":
        processed_before = await _metering.has_processed_before(user.id)
        if not processed_before:
            ip_hash = _metering.ip_fingerprint(request.client.host if request.client else "")
            processed_before = await _metering.ip_had_first_video(ip_hash)
    return {"billing": True, **estimate_outcome(
        balance.get("plan"), minutes, balance["remaining"], processed_before)}


def _require_free_disk():
    """507 before a job starts when the projects disk is nearly full.

    Self-hosted projects are kept until deleted, so neither the age sweep nor
    the size caps run, and a long stream needs gigabytes on the way: without
    this check a full disk showed up as a job failing mid-render."""
    try:
        need = float(os.environ.get("MIN_FREE_DISK_GB", "5") or 0) * 1024 ** 3
    except ValueError:
        need = 5 * 1024 ** 3
    if need <= 0:
        return
    try:
        free = shutil.disk_usage(OUTPUT_DIR).free
    except OSError:
        return
    if free < need:
        raise HTTPException(status_code=507, detail=(
            f"Only {free / 1024 ** 3:.1f} GB is free on the disk that holds your projects "
            f"(at least {need / 1024 ** 3:.0f} GB is needed for a new job). "
            "Delete old projects or free some space, then try again."))


@app.post("/api/process")
async def process_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    acknowledged: Optional[str] = Form(None),
    output_format: Optional[str] = Form(None),
    layouts: Optional[str] = Form(None),
    framing_method: Optional[str] = Form(None),
    framing_focus: Optional[str] = Form(None),
    source_audio_language: Optional[str] = Form(None),
    viral_edit: Optional[str] = Form(None),
    sound_effects: Optional[str] = Form(None),
    review_candidates: Optional[str] = Form(None),
    highlight_discovery: Optional[str] = Form(None),
    audio_first: Optional[str] = Form(None),
    chat_replay: Optional[UploadFile] = File(None),
    chat_offset: Optional[float] = Form(None),
    force_low_quality: Optional[str] = Form(None),
    webhook_url: Optional[str] = Form(None),
    webhook_secret: Optional[str] = Form(None),
    target_clips: Optional[str] = Form(None),
    moment_brief: Optional[str] = Form(None),
    video_type_option: Optional[str] = Form(None, alias="content_type"),
    visual_discovery: Optional[str] = Form(None),
    export_detail: Optional[str] = Form(None),
    export_resolution: Optional[str] = Form(None),
    clip_min_seconds: Optional[str] = Form(None),
    clip_max_seconds: Optional[str] = Form(None),
    auto_hook: Optional[str] = Form(None),
    auto_hook_style: Optional[str] = Form(None),
    auto_hook_design: Optional[str] = Form(None),
    thumbnail_session_id: Optional[str] = Form(None),
    captions: Optional[str] = Form(None),
    caption_preset: Optional[str] = Form(None),
    caption_accent: Optional[str] = Form(None),
    upload_id: Optional[str] = Form(None),
    max_minutes: Optional[str] = Form(None),
    source_start: Optional[str] = Form(None),
    source_end: Optional[str] = Form(None),
    exact_range: Optional[str] = Form(None),
    endcard_settings: Optional[str] = Form(None),
    intro_id: Optional[str] = Form(None),
    color_filter: Optional[str] = Form(None),
    campaign_id: Optional[str] = Form(None),
    source_rights: Optional[str] = Form(None),
):
    api_key = await resolve_gemini(request)
    if not BILLING_ENABLED:
        _require_free_disk()

    ack_flag = str(acknowledged).lower() in ("1", "true", "yes")
    force_low = str(force_low_quality).lower() in ("1", "true", "yes")

    # Handle JSON body manually for URL payload
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = await request.json()
        except ValueError:
            # Malformed JSON (or undecodable bytes) is the caller's mistake.
            raise HTTPException(status_code=400, detail="Request body is not valid JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        url = body.get("url")
        ack_flag = bool(body.get("acknowledged"))
        force_low = bool(body.get("force_low_quality"))
        output_format = body.get("output_format")
        layouts = body.get("layouts")
        framing_method = body.get("framing_method")
        framing_focus = body.get("framing_focus")
        source_audio_language = body.get("source_audio_language")
        viral_edit = body.get("viral_edit")
        sound_effects = body.get("sound_effects")
        review_candidates = body.get("review_candidates")
        highlight_discovery = body.get("highlight_discovery")
        audio_first = body.get("audio_first")
        chat_offset = body.get("chat_offset")
        webhook_url = body.get("webhook_url")
        webhook_secret = body.get("webhook_secret")
        target_clips = body.get("target_clips")
        moment_brief = body.get("moment_brief")
        video_type_option = body.get("content_type")
        visual_discovery = body.get("visual_discovery")
        export_detail = body.get("export_detail")
        export_resolution = body.get("export_resolution")
        clip_min_seconds = body.get("clip_min_seconds")
        clip_max_seconds = body.get("clip_max_seconds")
        auto_hook = body.get("auto_hook")
        auto_hook_style = body.get("auto_hook_style")
        auto_hook_design = body.get("auto_hook_design")
        thumbnail_session_id = body.get("thumbnail_session_id")
        captions = body.get("captions")
        caption_preset = body.get("caption_preset")
        caption_accent = body.get("caption_accent")
        upload_id = body.get("upload_id")
        max_minutes = body.get("max_minutes")
        source_start = body.get("source_start")
        source_end = body.get("source_end")
        exact_range = body.get("exact_range")
        endcard_settings = body.get("endcard_settings")
        intro_id = body.get("intro_id")
        color_filter = body.get("color_filter")
        campaign_id = body.get("campaign_id")
        source_rights = body.get("source_rights")

    if source_rights and (not isinstance(source_rights, str) or source_rights not in campaigns.RIGHTS):
        raise HTTPException(status_code=400, detail=f"source_rights must be one of {', '.join(campaigns.RIGHTS)}")
    max_minutes = _parse_max_minutes(max_minutes)
    if campaign_id:
        if BILLING_ENABLED:
            raise HTTPException(status_code=400, detail="Campaign exports are available on self-hosted installations.")
        from local_store import require_local_admin
        import local_campaigns
        require_local_admin(request)
        if endcard_settings or intro_id:
            raise HTTPException(status_code=400, detail="A campaign sets the ending itself. Turn off the intro and end card.")
        try:
            rules = (await asyncio.to_thread(local_campaigns.find, OUTPUT_DIR, campaign_id))["settings"]
        except campaigns.CampaignError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if needed := campaigns.missing_assets(rules):
            raise HTTPException(status_code=400, detail=f"Upload the campaign's {' and '.join(needed)} before generating.")
        # What the request leaves out comes from the campaign.
        output_format = output_format or rules["output_format"]
        video_type_option = video_type_option or rules["content_type"]
        clip_min_seconds = rules["min_seconds"] if clip_min_seconds in (None, "") else clip_min_seconds
        clip_max_seconds = rules["max_seconds"] if clip_max_seconds in (None, "") else clip_max_seconds
        captions = captions if captions not in (None, "") else str(rules["burn_captions"]).lower()

    exact = str(exact_range).lower() in ("1", "true", "yes")
    try:
        brief = moment_search.normalize_query(moment_brief)
        video_type = content_types.normalize(video_type_option)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    visual_scan = str(visual_discovery).lower() in ("1", "true", "yes")
    if exact and (brief or visual_scan):
        raise HTTPException(status_code=400, detail="Moment discovery and exact-range export are separate modes.")
    if visual_scan and not api_key:
        raise HTTPException(status_code=400, detail="On-screen discovery needs a Gemini key.")
    try:
        generation_endcard = endcard.generation_config(endcard_settings, allow_asset=not BILLING_ENABLED)
        if generation_endcard and generation_endcard.get("asset_id"):
            from local_store import require_local_admin
            import local_endcard_assets
            require_local_admin(request)
            await asyncio.to_thread(local_endcard_assets.require_asset, OUTPUT_DIR, generation_endcard["asset_id"])
    except endcard.EndCardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from hook_design import GenerationHookStyle, generation_config as parse_hook_design
    try:
        generation_hook_design = (GenerationHookStyle.model_validate(auto_hook_design).model_dump()
                                  if isinstance(auto_hook_design, dict) else parse_hook_design(auto_hook_design))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid opening title design.") from exc
    _intro_duration(intro_id)
    if color_filter is not None and (not isinstance(color_filter, str) or color_filter not in video_looks.LOOKS):
        raise HTTPException(status_code=400, detail="Choose an available visual look.")
    try:
        caption_look = generation_caption_style(caption_preset, caption_accent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    available_resolutions = (export_quality.BASIC_RESOLUTION_PRESETS if BILLING_ENABLED
                             else export_quality.RESOLUTION_PRESETS)
    if export_resolution is not None and export_resolution not in available_resolutions:
        raise HTTPException(status_code=400, detail="Choose an available export resolution.")
    if not api_key and (BILLING_ENABLED or not (exact or llm_backend.active())):
        raise gemini_missing_error()

    # Normalize output format (auto = keep pipeline default).
    if output_format not in ("vertical", "horizontal", "square"):
        output_format = "auto"

    # Accepts a JSON list or a comma-separated form field.
    if isinstance(layouts, str):
        layouts = [p for p in layouts.split(",") if p.strip()]
    elif not isinstance(layouts, list):
        layouts = []

    if framing_method is not None:
        if not isinstance(framing_method, str) or framing_method not in visual_framing.FRAMING_METHODS:
            choices = ", ".join(sorted(visual_framing.FRAMING_METHODS))
            raise HTTPException(status_code=400, detail=f"framing_method must be one of {choices}")
    if framing_focus is not None and framing_focus != "":
        import composition as _composition
        if not isinstance(framing_focus, str) or framing_focus not in _composition.FOCUSES:
            raise HTTPException(status_code=400,
                                detail=f"framing_focus must be one of {', '.join(_composition.FOCUSES)}")

    if source_audio_language is not None:
        from youtube_io import normalize_audio_language
        source_audio_language = normalize_audio_language(source_audio_language)
        if not source_audio_language:
            raise HTTPException(status_code=400, detail="source_audio_language must be a language code such as en or pt-BR.")
        if not livestream.youtube_url(url):
            raise HTTPException(status_code=400, detail="Audio track selection requires a YouTube video URL.")

    wants_review = str(review_candidates).lower() in ("1", "true", "yes")
    if exact and wants_review:
        raise HTTPException(status_code=400, detail="Export one clip and candidate review are separate modes.")
    if wants_review and BILLING_ENABLED:
        raise HTTPException(status_code=400, detail="Candidate review is available on self-hosted installations.")

    wants_staged = str(audio_first).lower() in ("1", "true", "yes")
    if wants_staged and visual_scan:
        raise HTTPException(status_code=400, detail="On-screen discovery needs full-source review.")
    wants_discovery = wants_staged or chat_replay is not None or str(highlight_discovery).lower() in ("1", "true", "yes")
    if wants_discovery and (BILLING_ENABLED or not livestream.enabled() or not wants_review):
        raise HTTPException(status_code=400, detail="Enable self-hosted highlight discovery and review first.")
    if wants_staged and not livestream.staged_url(url):
        raise HTTPException(status_code=400, detail="Audio-first review requires a completed YouTube video or Twitch VOD URL.")
    if wants_staged and (source_start is not None or source_end is not None or max_minutes):
        raise HTTPException(status_code=400, detail="Use full-source review when setting a source range.")
    replay_ext = None
    if chat_replay is not None:
        replay_ext = Path(chat_replay.filename or "").suffix.lower()
        if replay_ext == ".jsonl":
            replay_ext = ".json"
        if replay_ext not in (".csv", ".json"):
            raise HTTPException(status_code=400, detail="Upload a timestamped CSV, JSON or JSONL replay.")
        if (chat_replay.size or 0) > chat_hype.MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Chat replay files can be up to 32 MiB.")
    try:
        chat_alignment = float(chat_offset or 0)
        if not math.isfinite(chat_alignment):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(status_code=400, detail="Chat offset must be a number of seconds.")

    # Validate generation settings before allocating a job directory.
    def _gen_control(raw, name, lo, hi, integer=False):
        if raw in (None, ""):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(status_code=400, detail=f"{name} must be a number")
        if not (lo <= val <= hi):
            raise HTTPException(status_code=400,
                                detail=f"{name} must be between {lo:g} and {hi:g}")
        if integer and not val.is_integer():
            raise HTTPException(status_code=400, detail=f"{name} must be an integer")
        return int(val) if integer else val

    n_clips = _gen_control(target_clips, "target_clips", 1, 15 if BILLING_ENABLED else 60, integer=True)
    min_secs = _gen_control(clip_min_seconds, "clip_min_seconds", 5, int(recut.MAX_TOTAL_SECONDS) - 5)
    max_secs = _gen_control(clip_max_seconds, "clip_max_seconds", 10, int(recut.MAX_TOTAL_SECONDS))
    if min_secs is not None and max_secs is not None and max_secs < min_secs + 5:
        raise HTTPException(status_code=400,
                            detail="clip_max_seconds must be at least 5s above clip_min_seconds")

    # Module handover (issue #68): reuse the Thumbnail Studio source video and
    # its transcript so publishing to YouTube can flow straight into clip
    # generation without re-uploading or re-transcribing.
    thumb_session = None
    if thumbnail_session_id and not url and not file:
        thumb_session = thumbnail_sessions.get(thumbnail_session_id)
        if not thumb_session:
            raise HTTPException(status_code=404, detail="Thumbnail session not found or expired")
        await _assert_job_owner(request, thumb_session)
        src = thumb_session.get("video_path")
        if not src or not os.path.exists(src):
            raise HTTPException(status_code=404, detail="Source video for this session is no longer on disk")

    # Agent upload (POST /api/uploads + PUT): the file is already on disk.
    upload_slot = None
    if upload_id and not url and not file and not thumb_session:
        upload_slot = _take_pending_upload(upload_id, await _owner_id(request))

    if not url and not file and not thumb_session and not upload_slot:
        raise HTTPException(status_code=400, detail="Must provide URL, File or upload_id")

    # Completion callback: reject unsafe targets NOW (clear 400) — delivery
    # re-validates anyway, but failing at submit is the debuggable behavior.
    if webhook_url:
        from security_utils import assert_public_url, UnsafeURLError
        try:
            await asyncio.get_event_loop().run_in_executor(
                None, assert_public_url, webhook_url)
        except UnsafeURLError as e:
            raise HTTPException(status_code=400, detail=f"Invalid webhook_url: {e}")

    if not ack_flag:
        raise HTTPException(status_code=400, detail="You must confirm you own the content or have rights to process it.")

    if url and DISABLE_YOUTUBE_URL:
        raise HTTPException(status_code=403, detail="YouTube URL ingest is disabled on this deployment. Please upload a file you own.")

    # Refuse a URL no server-side fetch may touch before anything fetches it:
    # the quality probe below used to run yt-dlp on it unvalidated (tailnet
    # hosts included) and ahead of the balance / rate checks.
    if url:
        await _validate_source_url(url)

    vocabulary_option = (None if BILLING_ENABLED else
                         await asyncio.to_thread(local_caption_vocabulary.snapshot, OUTPUT_DIR))

    # Capture attestation context for legal record (IP + timestamp + UA)
    # Resolved by uvicorn from the trusted proxies only (the front forwards
    # what its uvicorn resolved). The raw header's first entry is whatever the
    # caller typed, and this is a legal record.
    client_ip = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "")
    attestation = {
        "acknowledged": True,
        "ip": client_ip,
        "user_agent": user_agent,
        "timestamp": time.time(),
        "source": ("thumbnail_session" if thumb_session else "upload_id" if upload_slot
                   else "url" if url else "file"),
    }

    job_id = str(uuid.uuid4())
    job_output_dir = os.path.join(OUTPUT_DIR, job_id)
    _begin_job_dir(job_id)  # the sweeps keep its dir and source until it is in `jobs`
    os.makedirs(job_output_dir, exist_ok=True)
    if generation_endcard and generation_endcard.get("asset_id"):
        try:
            await asyncio.to_thread(local_endcard_assets.copy_into_job, OUTPUT_DIR, job_output_dir, generation_endcard["asset_id"])
        except endcard.EndCardError as exc:
            await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
            raise
    campaign_spec = None
    if campaign_id:
        try:
            campaign_spec = await asyncio.to_thread(local_campaigns.snapshot, OUTPUT_DIR, job_output_dir, campaign_id)
        except campaigns.CampaignError as exc:
            await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
            raise
    if replay_ext:
        replay_path = livestream.workspace(job_output_dir) / f"imported-chat{replay_ext}"
        total = 0
        try:
            with open(replay_path, "xb") as handle:
                while chunk := await chat_replay.read(1024 * 1024):
                    total += len(chunk)
                    if total > chat_hype.MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Chat replay files can be up to 32 MiB.")
                    handle.write(chunk)
        except BaseException:
            await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
            raise

    # Prepare Command
    # sys.executable, not "python": bare "python" resolves against PATH, which
    # outside Docker is whatever interpreter happens to be first — not the venv
    # running this server. Every job then dies on `import cv2`. The quality
    # probe above already gets this right.
    cmd = [sys.executable, "-u", "main.py"] # -u for unbuffered
    env = child_env()
    if api_key:
        env["GEMINI_API_KEY"] = api_key # Override with key from request
    else:
        env.pop("GEMINI_API_KEY", None)  # local-LLM job: main.py must not find a stale key
    # The stdio fix above only covers this process. main.py prints an emoji on
    # its first line and configures nothing, so on a cp1252 console the child
    # still dies before it renders anything -- the server starts and every job
    # fails instead. setdefault, so an explicit PYTHONIOENCODING still wins.
    env.setdefault("PYTHONIOENCODING", "utf-8")

    # Optional layouts are per job. The renderer reads these at import time in
    # the subprocess, so they must be set before Popen — same path WATERMARK
    # already takes.
    generation_options = layout_env(layouts)
    generation_options["CLIP_ENDCARD_JSON"] = json.dumps(generation_endcard, ensure_ascii=False)
    generation_options["CLIP_INTRO_ID"] = intro_id or ""
    generation_options["CLIP_COLOR_LOOK"] = color_filter or "original"
    if generation_options:
        print(f"[layouts] job={job_id} enabled={sorted(generation_options)}")
    if framing_method is not None:
        generation_options["FRAMING_METHOD"] = framing_method
    if framing_focus:
        generation_options["FRAMING_FOCUS"] = framing_focus
    if exact:
        generation_options["CLIP_EXACT_RANGE"] = "1"
    # Stated both ways by the dashboard; absent keeps the deployment default (on).
    for field, env_name in ((viral_edit, "CLIP_VIRAL_EDIT"), (sound_effects, "CLIP_SFX")):
        flag = str(field).strip().lower()
        if flag in ("1", "true", "yes"):
            generation_options[env_name] = "1"
        elif flag in ("0", "false", "no"):
            generation_options[env_name] = "0"

    hook_flag = str(auto_hook).lower()
    if hook_flag in ("1", "true", "yes") or (generation_hook_design and auto_hook is None):
        generation_options["AUTO_HOOK"] = "1"
        generation_options["AUTO_HOOK_DESIGN_JSON"] = json.dumps(generation_hook_design, separators=(",", ":"))
        from hooks import HOOK_STYLES
        if isinstance(auto_hook_style, str) and auto_hook_style in HOOK_STYLES:
            generation_options["AUTO_HOOK_STYLE"] = auto_hook_style
    elif hook_flag in ("0", "false", "no"):
        generation_options["AUTO_HOOK"] = "0"

    # Optional targets for the clip selection prompts (clip_selection.py).
    if n_clips is not None:
        generation_options["CLIP_TARGET_MIN"] = generation_options["CLIP_TARGET_MAX"] = str(n_clips)
    if min_secs is not None:
        generation_options["CLIP_MIN_SECONDS"] = str(min_secs)
    if max_secs is not None:
        generation_options["CLIP_MAX_SECONDS"] = str(max_secs)
    if brief:
        generation_options["CLIP_MOMENT_BRIEF"] = brief
    if video_type and not exact:
        generation_options[content_types.OPTION] = video_type
    if visual_scan:
        generation_options["CLIP_VISUAL_DISCOVERY"] = "1"
    if str(export_detail).lower() in ("1", "true", "yes"):
        generation_options["CLIP_EXPORT_DETAIL"] = "1"
    if export_resolution is not None:
        generation_options["CLIP_EXPORT_RESOLUTION"] = export_resolution
    if n_clips is not None or min_secs is not None or max_secs is not None:
        print(f"[gen-controls] job={job_id} clips={n_clips} band={min_secs}-{max_secs}")

    caption_flag = str(captions).lower()
    if caption_flag in ("1", "true", "yes"):
        generation_options["AUTO_CAPTIONS"] = "1"
    elif caption_flag in ("0", "false", "no"):
        generation_options["AUTO_CAPTIONS"] = "0"
        print(f"[captions] job={job_id} auto-captions off")
    if caption_look is not None:
        generation_options["CLIP_CAPTION_PRESET"] = caption_preset
        if caption_accent is not None:
            generation_options["CLIP_CAPTION_ACCENT"] = caption_look["highlight_color"]
    if vocabulary_option:
        generation_options[caption_vocabulary.OPTION] = vocabulary_option
    if campaign_spec:
        generation_options[campaigns.OPTION] = json.dumps(campaign_spec, ensure_ascii=False)
    if source_rights:
        generation_options[campaigns.RIGHTS_OPTION] = source_rights
    if not BILLING_ENABLED:
        generation_options["CLIP_QA"] = "1"
    env.update(generation_options)

    input_path = None
    try:
        if url:
            # Keep the downloaded source inside the job dir: the clip editor's
            # re-render path cuts new segments from it, and it ages out with the
            # rest of the job (retention window + OUTPUT_MAX_GB cap) either way.
            cmd.extend(["-u", url, "--keep-original"])
            if source_audio_language:
                cmd.extend(["--source-audio-language", source_audio_language])
        elif thumb_session:
            # Hardlink (or copy) the session's video under the job's name so source
            # lookup, the clip editor and the preview treat it exactly like a normal
            # upload; the transcript rides along so the pipeline skips Whisper.
            src = thumb_session["video_path"]
            src_duration = await asyncio.to_thread(_media_duration_seconds, src)
            if not exact and MIN_SOURCE_SECONDS > 0 and 0 < src_duration < MIN_SOURCE_SECONDS:
                await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
                _reject_short_source(src_duration)
            input_path = os.path.join(UPLOAD_DIR, f"{job_id}_{_clamp_upload_name(os.path.basename(src))}")
            try:
                os.link(src, input_path)
            except OSError:
                # Another filesystem: a full copy of the source, off the event
                # loop (inline it stalled every request for the length of the copy).
                await asyncio.to_thread(shutil.copyfile, src, input_path)
            cmd.extend(["-i", input_path])
            # An empty transcript (e.g. a silent or music-only source) is not worth
            # forwarding: main.py would reject it and retranscribe anyway.
            if thumb_session.get("transcript_ready") and (thumb_session.get("transcript") or {}).get("segments"):
                transcript_path = os.path.join(job_output_dir, "source_transcript.json")
                with open(transcript_path, "w") as f:
                    json.dump(thumb_session["transcript"], f)
                cmd.extend(["--transcript", transcript_path])
        elif upload_slot:
            # Move the pre-uploaded file under the job's name so it is cleaned up
            # with the job like any other upload; the slot is consumed.
            if upload_slot.get("claimed_by") not in (None, job_id):
                await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
                raise HTTPException(status_code=409, detail="This upload is already being used by another submission.")
            upload_slot["claimed_by"] = job_id  # before the first await: one submission per upload
            src = upload_slot["path"]
            src_duration = await asyncio.to_thread(_media_duration_seconds, src)
            if not exact and MIN_SOURCE_SECONDS > 0 and 0 < src_duration < MIN_SOURCE_SECONDS:
                await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
                _reject_short_source(src_duration)
            input_path = os.path.join(UPLOAD_DIR, f"{job_id}_{upload_slot['filename']}")
            os.replace(src, input_path)
            pending_uploads.pop(upload_id, None)
            cmd.extend(["-i", input_path])
        else:
            # Save uploaded file with size limit check.
            # basename() strips any path components from the client-supplied
            # filename so a name like "../../main.py" can't escape UPLOAD_DIR.
            raw_name = os.path.basename(file.filename or "upload") or "upload"
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_name):
                await asyncio.to_thread(_discard_rejected_source, None, job_output_dir)
                raise HTTPException(status_code=400, detail="The file name contains control characters. Rename the file and upload it again.")
            safe_name = _clamp_upload_name(raw_name)
            input_path = os.path.join(UPLOAD_DIR, f"{job_id}_{safe_name}")

            # Read file in chunks to check size
            size = 0
            limit_bytes = MAX_FILE_SIZE_MB * 1024 * 1024

            with open(input_path, "wb") as buffer:
                while content := await file.read(1024 * 1024): # Read 1MB chunks
                    size += len(content)
                    if size > limit_bytes:
                        await asyncio.to_thread(_discard_rejected_source, input_path, job_output_dir)
                        raise HTTPException(status_code=413, detail=f"File too large. Max size {MAX_FILE_SIZE_MB}MB")
                    await asyncio.to_thread(buffer.write, content)  # off the loop

            upload_duration = await asyncio.to_thread(_media_duration_seconds, input_path)
            if not exact and MIN_SOURCE_SECONDS > 0 and 0 < upload_duration < MIN_SOURCE_SECONDS:
                await asyncio.to_thread(_discard_rejected_source, input_path, job_output_dir)
                _reject_short_source(upload_duration)

            cmd.extend(["-i", input_path])
    except HTTPException:
        # Every refusal above already undid what it wrote; a claimed upload
        # slot goes back to its owner for another try.
        _release_upload_claim(upload_slot, job_id)
        raise
    except BaseException as exc:
        # Disk full, a vanished upload, a bad name: nothing of this job may
        # stay behind (an empty dir counted "in flight" for hours, a half
        # copied source), and the caller gets a clear answer, not a 500.
        await asyncio.to_thread(_discard_rejected_source, input_path, job_output_dir,
                                 upload_slot=upload_slot if upload_slot and input_path
                                 and os.path.exists(input_path) else None,
                                 upload_id=upload_id)
        _release_upload_claim(upload_slot, job_id)
        if isinstance(exc, (OSError, ValueError)):
            print(f"⚠️ [process] job={job_id} could not store its source: {type(exc).__name__}: "
                  f"{_scrub_secrets(str(exc))}")
            raise HTTPException(status_code=500 if isinstance(exc, OSError) else 400,
                                detail="The source could not be stored on the server. Try again; "
                                       "if it keeps failing, check the server's free disk space.") from exc
        raise

    cmd.extend(["-o", job_output_dir])
    if output_format and output_format != "auto":
        cmd.extend(["--format", output_format])
    if wants_review:
        cmd.append("--review-candidates")
    if wants_discovery:
        cmd.append("--highlight-discovery")
        if chat_alignment:
            cmd.extend(["--chat-offset", str(chat_alignment)])
    if wants_staged:
        cmd.append("--audio-first")

    print(f"[attestation] job={job_id} ip={attestation['ip']} source={attestation['source']} ack=true")

    # Meter + reserve minutes for managed users (no-op for BYOK / self-host).
    # A refusal (402 quota, 429 job limit, 400 unreadable source) deletes the
    # source it was handed instead of leaving up to MAX_FILE_SIZE_MB on disk
    # until the retention sweep; an agent upload goes back to its slot.
    try:
        range_options = {"exact_range": True} if exact else {}
        user_id, priority, reservation_id, user_plan, partial = await reserve_process_minutes(
            request, url, input_path, job_id, max_minutes=max_minutes,
            source_range=_parse_source_range(source_start, source_end), **range_options)
    except BaseException:
        await asyncio.to_thread(_discard_rejected_source, input_path, job_output_dir,
                                 upload_slot=upload_slot, upload_id=upload_id)
        raise
    if getattr(request.state, "paid_allowed", True) is False:
        # Daily paid-proxy budget hit: this job runs on the free routes only.
        env.pop("PROXY_URL", None)

    # Pre-flight quality gate: probe the offered resolution BEFORE starting, so
    # the user can abort (refresh cookies / update yt-dlp) instead of burning
    # 20 min on a 360p-only source. Fail-open: any probe error starts normally.
    # The probe also runs under force_low_quality so the short-source check
    # can't be bypassed through the quality-gate confirm. It runs AFTER the
    # metering step (entitlement, job limit, balance, the hourly probe cap), so
    # an account with no minutes cannot use it as a free yt-dlp runner; a
    # rejection hands the reservation back.
    if url and (QUALITY_GATE_MIN_HEIGHT > 0 or MIN_SOURCE_SECONDS > 0):
        try:
            gate_options = {"exact_range": True} if exact else {}
            gate = await _quality_gate(url, force_low, probe=getattr(request.state, "source_probe", None), **gate_options)
        except BaseException:
            await _drop_unstarted_job(reservation_id, job_output_dir)
            raise
        if gate is not None:
            await _drop_unstarted_job(reservation_id, job_output_dir)
            return gate

    # A metered URL job never processes more than it paid for: the duration
    # came from the metering probe, but the download is a second request and
    # a server can answer it with a much longer file. main.py cuts anything
    # clearly past the reserved minutes (partial jobs already carry a cut).
    source_cap = getattr(request.state, "reserved_minutes", None)
    if url and source_cap and not partial:
        env["SOURCE_CAP_MINUTES"] = str(source_cap)
    else:
        env.pop("SOURCE_CAP_MINUTES", None)
        source_cap = None
    skip_statics = bool(url) and bool(getattr(request.state, "skip_statics", False))
    if skip_statics:
        env["DOWNLOAD_SKIP_STATICS"] = "1"
    else:
        env.pop("DOWNLOAD_SKIP_STATICS", None)
    if partial:
        # main.py cuts the source down to this many minutes before anything
        # reads it, so the whole pipeline (and the editor) sees a short video.
        _apply_source_cut(env, partial)
        if "--transcript" in cmd:
            # Thumbnail Studio's transcript uses the full source timeline.
            index = cmd.index("--transcript")
            del cmd[index:index + 2]
    if user_plan == "free":
        # Free-plan clips carry a burned-in watermark (applied by the main.py
        # subprocess after each clip renders). The clean twin an upgrade
        # needs is kept as a recipe, not encoded (clean_twin.py); a remote
        # worker is never told so (not a job option) and encodes it.
        env["WATERMARK"] = "1"
        env["CLEAN_LAZY"] = "1"
    _apply_rate_cap(env)
    _apply_light_source(env, user_plan == "free", partial, url)

    # Absolute-URL base for the webhook payload: explicit env wins (the API may
    # sit behind a proxy whose forwarded headers we can't trust), else what the
    # caller connected to.
    api_base = os.environ.get("PUBLIC_API_URL", "").rstrip("/") or str(request.base_url).rstrip("/")

    # Enqueue Job
    _end_submission(job_id)  # from here the job counts in `jobs` itself
    jobs[job_id] = {
        'status': 'queued',
        'logs': _TimedLog([f"Job {job_id} queued."]),
        'cmd': cmd,
        'env': env,
        'output_dir': job_output_dir,
        'attestation': attestation,
        'user_id': user_id,
        'reservation_id': reservation_id,
        'watermark': env.get("WATERMARK") == "1",
        'partial': partial,
        'webhook_url': webhook_url,
        'webhook_secret': webhook_secret,
        'base_url': api_base,
        # Read by the ClipsDelivered/JobFailed analytics event (plan).
        'user_plan': user_plan,
        # API callers poll or get the webhook; the clips-ready email is for
        # people who left the dashboard tab.
        'via_api_key': request_uses_api_key(request),
        # Free queue lane (cloud/queue_mode.py) and the submission time that
        # orders the queue; both travel in the resume manifest.
        'lane': getattr(request.state, "queue_lane", _queue_mode.NORMAL),
        'submitted_at': _arrival_now(),
        # A free-plan job paid with top-up minutes queues with the paid plans.
        'topup': bool(getattr(request.state, "queue_topup", False)),
    }
    _end_job_dir(job_id)  # `jobs` keeps it live now

    # Persist the owner so recovered jobs keep their multi-tenant guard after a
    # restart (see _recover_jobs_from_disk).
    if user_id is not None:
        try:
            os.makedirs(job_output_dir, exist_ok=True)
            with open(os.path.join(job_output_dir, ".owner"), "w") as f:
                f.write(str(user_id))
        except Exception as e:
            print(f"⚠️ Could not persist job owner for {job_id}: {e}")

    # Resume manifest: enough to re-run this job if the container dies mid-flight
    # (a redeploy). No secrets — the env is rebuilt from os.environ on resume.
    _write_resume_manifest(job_id, cmd, priority, user_id, reservation_id,
                           watermark=jobs[job_id]['watermark'],
                           webhook_url=webhook_url, webhook_secret=webhook_secret,
                           base_url=api_base, partial=partial,
                           source_cap_minutes=source_cap, skip_statics=skip_statics,
                           via_api_key=jobs[job_id]['via_api_key'],
                           lane=jobs[job_id]['lane'], submitted_at=jobs[job_id]['submitted_at'],
                           topup=jobs[job_id]['topup'], generation_options=generation_options)
    if not BILLING_ENABLED and api_key and api_key != os.environ.get("GEMINI_API_KEY"):
        # A key the browser sent (not this server's own): kept for a resume.
        await asyncio.to_thread(_keep_resume_key, job_id, api_key)

    _enqueue_job(job_id, priority)
    if _saturation_on():
        print(f"[lane] job={job_id} lane={jobs[job_id]['lane']} priority={priority} "
              f"topup={int(jobs[job_id]['topup'])}")

    return {"job_id": job_id, "status": "queued", "partial": partial,
            "first_video": bool(getattr(request.state, "first_video", False))}

_review_results: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
_review_results_lock = threading.Lock()


def _review_result_from_disk(job_path):
    """A review's public result, rebuilt only when its plan file changes.
    After a restart a review is answered from disk, and every 2-second poll
    parsed the whole plan (the stream's transcript included) again."""
    plan_path = os.path.join(job_path, candidate_review.PLAN_FILE)
    try:
        st = os.stat(plan_path)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    with _review_results_lock:
        cached = _review_results.get(job_path)
    if stamp is not None and cached and cached[0] == stamp:
        return copy.deepcopy(cached[1])
    plan = candidate_review.read(job_path)
    if plan is None:
        return None
    result = candidate_review.public_result(plan, directory=job_path)
    if stamp is not None:
        with _review_results_lock:
            _review_results[job_path] = (stamp, copy.deepcopy(result))
            _review_results.move_to_end(job_path)
            while len(_review_results) > 32:
                _review_results.popitem(last=False)
    return result


def _job_view_from_disk(job_id):
    """What the disk says about a job this instance does not hold in memory.

    During a deploy handover a poll can land on either instance; the one that
    did not accept the job must still answer from the shared directory: a
    metadata JSON means completed (recovered like at startup), a manifest
    means the other instance has it (heartbeat) or will pick it up (queued).
    """
    job_path = os.path.join(OUTPUT_DIR, job_id)
    if not os.path.isdir(job_path) or project_files.deleted(OUTPUT_DIR, job_id):
        return None
    m = _read_manifest(job_id)
    if m and m.get("stage") == "paused" and not BILLING_ENABLED:
        return {"status": "paused", "user_id": None, "result": None, "cmd": m.get("cmd"),
                "logs": _TimedLog(["Discovery paused. Resume to continue from saved work."])}
    if m and m.get("stage") == candidate_review.STATUS and not BILLING_ENABLED:
        result = _review_result_from_disk(job_path)
        if result is None:
            return None
        if m.get("transcript_index_error"):
            result["transcript_index_error"] = m["transcript_index_error"]
        return {"status": candidate_review.STATUS, "user_id": None,
                "logs": _TimedLog(["Candidate review ready."]),
                "result": result, "partial": m.get("partial")}
    if m is None and os.path.exists(os.path.join(job_path, _EXPIRED_MARKER)):
        owner = None
        try:
            with open(os.path.join(job_path, ".owner")) as f:
                owner = f.read().strip() or None
        except OSError:
            pass
        try:
            with open(os.path.join(job_path, _EXPIRED_MARKER)) as f:
                kind = f.read()
        except OSError:
            kind = ""
        return {'status': 'failed', 'logs': _TimedLog([_expired_log(kind)]),
                'user_id': owner, 'result': None, 'queue_expired': True}
    if m is None:
        local_replay = not BILLING_ENABLED and obs_replay.is_project(job_path)
        if local_replay or (not BILLING_ENABLED and os.path.isfile(os.path.join(job_path, _FIRST_EXPORT_FILE))):
            try:
                result = _result_from_disk(job_id, job_path)
                if result and any((clip.get("quality") or {}).get("valid") is not True for clip in result["clips"]):
                    result = None
            except (OSError, ValueError, TypeError, AttributeError):
                result = None
            label = "OBS replay" if local_replay else "Early clip"
            return {"status": "completed" if result else "failed", "user_id": None, "result": result,
                    "logs": _TimedLog([f"{label} recovered from disk." if result else f"{label} did not finish rendering."])}
        if glob.glob(os.path.join(job_path, "*_metadata.json")):
            _recover_jobs_from_disk(only=job_id)
            return jobs.get(job_id)
        return None
    alive = time.time() - float(m.get("heartbeat") or 0) < HEARTBEAT_STALE_AFTER
    owner = m.get("user_id")
    return {
        # Rendered, delivery pending: the next instance finishes it, no queue.
        'status': 'processing' if alive or m.get("stage") == "delivering" else 'queued',
        'logs': _TimedLog(["♻️ The server was updated; your video continues on the new instance."]),
        'user_id': (int(owner) if isinstance(owner, str) and owner.isdigit() else owner),
        'cmd': m.get("cmd"),
        'result': None,
    }


def _with_download_urls(result):
    """The job result plus, per clip, a signed absolute ``download_url``: what
    an API caller hands to a downloader that cannot send its API key. A copy,
    never the live record (the dashboard keeps editing that one)."""
    secret = _media_secret()
    clips = (result or {}).get('clips') if isinstance(result, dict) else None
    if not secret or not clips:
        return result
    base = os.environ.get("PUBLIC_API_URL", "").rstrip("/")
    out = dict(result)
    out['clips'] = []
    for clip in clips:
        rel = clip.get('video_url') if isinstance(clip, dict) else None
        if isinstance(rel, str) and rel.startswith("/videos/"):
            clip = {**clip, 'download_url': _signed_media_url(rel, base)}
        out['clips'].append(clip)
    return out


def _presented_status(job_id, job):
    """A job we hold as 'queued' while draining is really the next instance's:
    if it has started it, say so instead of showing a queue that never moves."""
    if job.get('status') == 'queued' and _draining:
        m = _read_manifest(job_id)
        if m and _manifest_busy_elsewhere(m):
            return 'processing'
    if job.get('delivering'):
        # main.py is done but the clips are not archived/unmarked yet: not
        # finished for the user until the delivery says so.
        return 'processing'
    return job['status']


# --- Status snapshots for the front processes (split API) ---------------------
# With the API split (api_role, serve.py) the front processes answer
# /api/status from files this engine publishes, so the polls of every open
# tab never reach the engine's one core. Only jobs still waiting or running
# have a snapshot (those are the polls: a finished job is read once and the
# dashboard stops), rewritten when what a poll would show changes, at most
# every STATUS_PUBLISH_SECONDS; the queue positions of all waiting jobs go in
# one file with it. A front uses a snapshot only while the queue view says
# this same instance published it within STATUS_SNAPSHOT_FRESH_SECONDS, so
# a busy, stopped or draining engine sends the polls back to an engine,
# which answers from memory or disk as before. Dot files: /videos never
# serves them, and the remote worker cannot write them (safe_relpath).
STATUS_SNAPSHOT_FILE = ".status.json"
QUEUE_VIEW_FILE = ".queue_view.json"
# Touched every publish (no content): the queue view itself is rewritten only
# when a position or an ETA changed, so a long quiet queue costs no writes.
QUEUE_BEAT_FILE = ".queue_view.beat"
STATUS_PUBLISH_SECONDS = max(0.2, float(os.environ.get("STATUS_PUBLISH_SECONDS", "1") or 1))
STATUS_SNAPSHOT_FRESH_SECONDS = max(3.0, float(os.environ.get("STATUS_SNAPSHOT_FRESH_SECONDS", "10") or 10))
_published: Dict[str, tuple] = {}   # job id -> signature of the snapshot on disk
_queue_view_written: dict = {}      # the last queue view written (publisher thread only)
_STATUS_VIEW_KEY = "openshorts.status_view"   # ASGI scope key front.py fills


def _status_signature(job_id, job):
    """What a poll would show, cheaply: a change rewrites the snapshot."""
    result = job.get('result')
    clips = result.get('clips') if isinstance(result, dict) else None
    return (_presented_status(job_id, job), len(job.get('logs') or ()),
            len(clips) if isinstance(clips, list) else -1,
            json.dumps(job.get('partial'), sort_keys=True, default=str),
            str(job.get('user_id')))


def _status_snapshot(job_id, job):
    lines, times = _visible_logs_timed(job['logs'])
    owner = job.get('user_id')
    return {"instance": INSTANCE_ID,
            "owner": None if owner is None else str(owner),
            "status": _presented_status(job_id, job),
            "logs": lines, "log_times": times,
            "result": job.get('result'), "partial": job.get('partial'),
            **_transcript_index_status(job.get("status"), job.get("cmd")),
            **({"can_pause": True} if _can_pause_discovery(job) else {})}


def _write_status_files(writes, removes, queue_view):
    """Off the loop: the snapshots that changed, the ones to drop (only if we
    wrote them: the next instance may own that job now) and the queue view."""
    for job_id, snap in writes:
        job_dir = os.path.join(OUTPUT_DIR, job_id)
        if not os.path.isdir(job_dir):
            continue
        try:
            write_json_atomic(os.path.join(job_dir, STATUS_SNAPSHOT_FILE), snap, default=str)
        except OSError:
            pass   # the job dir went away meanwhile
    for job_id in removes:
        path = os.path.join(OUTPUT_DIR, job_id, STATUS_SNAPSHOT_FILE)
        try:
            with open(path) as f:
                mine = (json.load(f) or {}).get("instance") == INSTANCE_ID
            if mine:
                os.remove(path)
        except (OSError, ValueError, AttributeError):
            pass
    if queue_view is not None:
        path = os.path.join(OUTPUT_DIR, QUEUE_VIEW_FILE)
        try:
            if queue_view != _queue_view_written.get("view") or not os.path.exists(path):
                write_json_atomic(path, queue_view, default=str)
                _queue_view_written["view"] = queue_view
            beat = os.path.join(OUTPUT_DIR, QUEUE_BEAT_FILE)
            with open(beat, "a"):
                pass
            os.utime(beat, None)
        except OSError:
            pass


_boot_snapshots = {"swept": False}


def _snapshot_job_ids():
    try:
        names = os.listdir(OUTPUT_DIR)
    except OSError:
        return []
    return [n for n in names if _JOB_ID_RE.match(n)
            and os.path.isfile(os.path.join(OUTPUT_DIR, n, STATUS_SNAPSHOT_FILE))]


async def _publish_statuses():
    active = not _draining and _read_instance_marker() in (None, INSTANCE_ID)
    writes, live, queue = [], set(), {}
    if active:
        for job_id, job in list(jobs.items()):
            if job.get('status') not in ('queued', 'processing') or not _JOB_ID_RE.match(job_id):
                continue
            live.add(job_id)
            if job.get('status') == 'queued':
                q = queue_snapshot(job_id)
                if q is not None:
                    queue[job_id] = q
            sig = _status_signature(job_id, job)
            if _published.get(job_id) != sig:
                writes.append((job_id, _status_snapshot(job_id, job)))
                _published[job_id] = sig
    removes = [j for j in list(_published) if j not in live]
    for job_id in removes:
        _published.pop(job_id, None)
    if active and not _boot_snapshots["swept"]:
        # Once per boot: _published starts empty, so the snapshots this
        # instance id wrote before an in-place restart (same hostname) for
        # jobs it no longer runs were never removed, and the fronts kept
        # answering "processing" for them. Only our own are removed.
        _boot_snapshots["swept"] = True
        left = await asyncio.to_thread(_snapshot_job_ids)
        removes += [j for j in left if j not in live and j not in removes]
    view = {"instance": INSTANCE_ID, "jobs": queue} if active else None
    await asyncio.to_thread(_write_status_files, writes, removes, view)


async def _status_publisher():
    while True:
        await asyncio.sleep(STATUS_PUBLISH_SECONDS)
        try:
            await _publish_statuses()
        except Exception as e:
            print(f"⚠️ Status snapshot publish failed: {type(e).__name__}: {e}")


_queue_view_cache = {"stamp": None, "data": None}


def _queue_view():
    """The engine's queue view, re-read only when the file changes."""
    path = os.path.join(OUTPUT_DIR, QUEUE_VIEW_FILE)
    try:
        st = os.stat(path)
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
    if _queue_view_cache["stamp"] != stamp:
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        _queue_view_cache.update(stamp=stamp, data=data if isinstance(data, dict) else None)
    return _queue_view_cache["data"]


def _publisher_alive() -> bool:
    try:
        beat = os.stat(os.path.join(OUTPUT_DIR, QUEUE_BEAT_FILE)).st_mtime
    except OSError:
        return False
    return time.time() - beat <= STATUS_SNAPSHOT_FRESH_SECONDS


def front_status_view(job_id):
    """``(snapshot, queue entry)`` a front process may answer a poll from, or
    None when only an engine can (no snapshot, a stale one, another
    instance's, or no live publisher)."""
    if not _JOB_ID_RE.match(job_id or "") or not _publisher_alive():
        return None
    view = _queue_view()
    if not view:
        return None
    try:
        with open(os.path.join(OUTPUT_DIR, job_id, STATUS_SNAPSHOT_FILE)) as f:
            snap = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(snap, dict) or snap.get("instance") != view.get("instance"):
        return None
    queue = (view.get("jobs") or {}).get(job_id)
    return snap, (queue if isinstance(queue, dict) else None)


def _first_export_id(job_id):
    return str(uuid.uuid5(uuid.UUID(job_id), "openshorts/first-export"))


def _discovery_preview_status(job_id, status, can_pause):
    if BILLING_ENABLED or not job_id or not _JOB_ID_RE.fullmatch(job_id):
        return {}
    result = {}
    export_id = _first_export_id(job_id)
    export_deleted = project_files.deleted(OUTPUT_DIR, export_id)
    if not export_deleted and os.path.isfile(os.path.join(OUTPUT_DIR, export_id, _FIRST_EXPORT_FILE)):
        result["first_export_id"] = export_id
    if can_pause or status in ("paused", candidate_review.STATUS):
        preview = livestream.first_preview(os.path.join(OUTPUT_DIR, job_id))
        if preview is not None:
            result["first_preview"] = {**preview, "can_export": preview.get("can_export") is True and not export_deleted}
    return result


def _transcript_index_status(status, cmd):
    if status in ("queued", "processing") and "--index-review-transcript" in (cmd or []):
        return {"operation": "index_transcript"}
    return {}


async def _status_from_snapshot(request, snap, queue, *, job_id=None):
    await _assert_job_owner(request, {"user_id": snap.get("owner")})
    status = snap.get("status")
    return {
        "status": status,
        "logs": snap.get("logs") or [],
        "log_times": snap.get("log_times"),
        "result": _with_download_urls(snap.get("result")),
        "queue": queue if status == 'queued' else None,
        "partial": snap.get("partial"),
        **({"operation": snap["operation"]} if snap.get("operation") else {}),
        **({"can_pause": True} if snap.get("can_pause") else {}),
        **_discovery_preview_status(job_id, status, snap.get("can_pause")),
    }


@app.get("/api/status/{job_id}")
async def get_status(job_id: str, request: Request):
    if project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    _guard_obs_project(job_id, request)
    front_view = request.scope.get(_STATUS_VIEW_KEY)
    if front_view is not None:
        return await _status_from_snapshot(request, *front_view, job_id=job_id)
    job = jobs.get(job_id)
    if job is None:
        job = _job_view_from_disk(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    await _assert_job_owner(request, job)
    _logs_view = _visible_logs_timed(job['logs'])
    status = _presented_status(job_id, job)
    can_pause = _can_pause_discovery(job)
    return {
        "status": status,
        "logs": _logs_view[0],
        # When each line arrived (epoch seconds, parallel to "logs"), or None.
        "log_times": _logs_view[1],
        "result": _with_download_urls(job.get('result')),
        # Position in line and a rough wait while the job is still queued.
        "queue": queue_snapshot(job_id),
        # Set when only the first part of the source was clipped (quota wall
        # offer), so the dashboard can say so next to the clips.
        "partial": job.get('partial'),
        **_transcript_index_status(status, job.get("cmd")),
        **({"can_pause": True} if can_pause else {}),
        **_discovery_preview_status(job_id, status, can_pause),
    }


@app.get("/api/jobs")
async def list_jobs(request: Request, limit: int = 50):
    """This caller's live jobs, most recent first.

    Self-host keeps no project history (that lives in the cloud DB behind
    BILLING_ENABLED, served by /api/projects and /api/history), so an agent or
    CLI that lost a job_id mid-session had no way to recover it. Lists the
    in-memory job registry — owner-filtered exactly like /api/status, so a
    cloud caller only ever sees their own jobs.
    """
    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 50
    # One owner lookup for the whole listing (it holds a pooled connection).
    caller = await _owner_id_from_request(request) if BILLING_ENABLED else None
    out = []
    for job_id in reversed(list(jobs.keys())):
        job = jobs.get(job_id)
        if not isinstance(job, dict) or project_files.deleted(OUTPUT_DIR, job_id):
            continue
        if BILLING_ENABLED:
            # Cloud: only an authenticated caller's own jobs. list_jobs
            # enumerates, so (unlike the per-id guard) it can't lean on UUID
            # unguessability — never list an ownerless job, and never to an
            # anonymous caller.
            owner = job.get("user_id")
            if caller is None or owner is None or str(owner) != str(caller):
                continue
        out.append({
            "job_id": job_id,
            "status": _presented_status(job_id, job),
            "clips": len((job.get("result") or {}).get("clips") or []),
            "partial": job.get("partial"),
        })
        if len(out) >= limit:
            break
    return {"jobs": out, "count": len(out)}


_FOREIGN_UPLOAD_PREFIXES = ("pending", "thumb")


def _upload_prefix_ok(job_id) -> bool:
    """Whether ``uploads/{job_id}_*`` can only name this job's own source."""
    if not isinstance(job_id, str) or not job_id or job_id in (".", ".."):
        return False
    if any(ch in job_id for ch in ("/", "\\", "\0")):
        return False
    lowered = job_id.lower()
    return not any(lowered == p or lowered.startswith(p + "_") for p in _FOREIGN_UPLOAD_PREFIXES)


_json_names: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
_json_names_lock = threading.Lock()


def _json_field(path, read):
    """``read(path)``, remembered while the file's mtime and size stay the same.
    The source player sends dozens of range requests while seeking, and each
    parsed the job's metadata or review plan (a stream's transcript included)
    to learn a name that does not change. The lookup order is untouched."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    with _json_names_lock:
        hit = _json_names.get(path)
        if hit and hit[0] == stamp:
            _json_names.move_to_end(path)
            return hit[1]
    value = read(path)
    with _json_names_lock:
        _json_names[path] = (stamp, value)
        _json_names.move_to_end(path)
        while len(_json_names) > 256:
            _json_names.popitem(last=False)
    return value


def _metadata_source_name(path):
    with open(path, 'r') as f:
        return json.load(f).get('source_video')


def _plan_source_name(plan_path):
    plan = candidate_review.read(os.path.dirname(plan_path))
    return plan["source_video"] if plan else None


def _locate_source(job_id: str):
    """Find a job's source video on disk, or None.

    Upload jobs keep it in uploads/{job_id}_*; URL jobs keep the download in
    the job dir (--keep-original) under the name recorded as ``source_video``
    in metadata.json. Either way it ages out with the normal retention caps.

    uploads/ also holds the agent upload slots (``pending_{upload}_{name}``)
    and the Thumbnail Studio's files (``thumb_...``): an id such as "pending"
    matched them, with no owner to check, serving someone else's upload to
    anyone. Real job ids are UUIDs (and the public route requires one); this
    refuses what could collide.
    """
    if not _upload_prefix_ok(job_id):
        return None
    matches = [
        f for f in glob.glob(os.path.join(UPLOAD_DIR, f"{glob.escape(job_id)}_*"))
        if not os.path.basename(f).startswith("thumb_")
    ]
    if matches:
        return matches[0]
    try:
        meta_files = glob.glob(os.path.join(OUTPUT_DIR, job_id, "*_metadata.json"))
        if meta_files:
            name = _json_field(meta_files[0], _metadata_source_name)
            if name:
                candidate = os.path.join(OUTPUT_DIR, job_id, os.path.basename(name))
                if os.path.exists(candidate):
                    return candidate
    except Exception:
        pass
    if not BILLING_ENABLED:
        job_dir = os.path.join(OUTPUT_DIR, job_id)
        name = _json_field(os.path.join(job_dir, candidate_review.PLAN_FILE), _plan_source_name)
        if name:
            retained = os.path.join(job_dir, name)
            if os.path.isfile(retained):
                return retained
    # A paid job's source brought back from R2 (_locate_or_fetch_source): a
    # fixed dot name, never one read from the job directory.
    if _source_archive is not None:
        for candidate in _source_archive.local_candidates(os.path.join(OUTPUT_DIR, job_id)):
            if os.path.exists(candidate):
                return candidate
    return None


_source_fetch_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def _can_pause_discovery(job):
    return (not BILLING_ENABLED and job.get("status") == "processing"
            and "--audio-first" in (job.get("cmd") or []))


def _pause_discovery(job_id, job, reason=None):
    manifest = _read_manifest(job_id)
    if not manifest:
        return False
    manifest["stage"] = "paused"
    write_json_atomic(_manifest_path(job_id), manifest)
    job["status"] = "paused"
    job["logs"].append(reason or "Discovery paused. Resume to continue from saved work.")
    return True


CANCELLED_LOG = "🛑 Cancelled. Nothing more is processed and no minutes are charged for it."


@app.post("/api/jobs/{job_id}/cancel", status_code=202)
async def cancel_job(job_id: str, request: Request):
    """Stop a clip job its owner no longer wants: a queued one never starts,
    a running one is stopped (its whole process group). Either way it ends
    failed as "cancelled", its minutes are released (never committed), its
    webhook says job.failed, and it is not retried or resumed."""
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    if job.get('cancelled') or job.get('cancel_requested'):
        return {"job_id": job_id, "status": "cancelling" if job.get('cancel_requested') else "cancelled"}
    status = job.get('status')
    if status == 'queued' and job_id not in _running_jobs:
        job['cancelled'] = True
        job['status'] = 'failed'
        job['logs'].append(CANCELLED_LOG)
        _replacement_ended(job_id)  # a replacement leaves the finished job as it was
        if job.get('status') == 'failed':
            _begin_delivery(job_id, job)
            asyncio.create_task(_deliver_job(job_id, job))
        else:
            _clear_resume_manifest(job_id)
        _queue_changed()
        return {"job_id": job_id, "status": "cancelled"}
    if status in ('queued', 'processing') and job_id in _running_jobs:
        if job_id in _remote_jobs:
            raise HTTPException(status_code=409, detail="This video is being processed on another "
                                "machine and cannot be stopped from here. It finishes on its own.")
        job['cancel_requested'] = True
        job['logs'].append("Stopping…")
        return {"job_id": job_id, "status": "cancelling"}
    raise HTTPException(status_code=409, detail="Only a queued or running video can be cancelled.")


@app.post("/api/jobs/{job_id}/pause-discovery", status_code=202)
async def pause_discovery(job_id: str, request: Request):
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Discovery job not found")
    job = jobs.get(job_id)
    if not job or "--audio-first" not in (job.get("cmd") or []):
        raise HTTPException(status_code=404, detail="Discovery job not found")
    await _assert_job_owner(request, job)
    if job.get("status") != "processing" or job_id not in _running_jobs:
        raise HTTPException(status_code=409, detail="Only a running discovery can be paused.")
    job["pause_requested"] = True
    return {"job_id": job_id, "status": "pausing"}


@app.post("/api/jobs/{job_id}/resume-discovery", status_code=202)
async def resume_discovery(job_id: str, request: Request):
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Discovery job not found")
    if _draining or _stopping:
        raise HTTPException(status_code=503, detail="The server is restarting. Try again shortly.")
    key = await resolve_gemini(request)
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        job = jobs.get(job_id) or _job_view_from_disk(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Discovery job not found")
        await _assert_job_owner(request, job)
        manifest = _read_manifest(job_id)
        if (not manifest or "--audio-first" not in (manifest.get("cmd") or [])
                or manifest.get("stage") != "paused" or job_id in _running_jobs):
            raise HTTPException(status_code=409, detail="This discovery is no longer paused.")
        key = key or (job.get("env") or {}).get("GEMINI_API_KEY")
        if not key and not llm_backend.active():
            raise gemini_missing_error()
        for field in ("stage", "heartbeat", "run_started", "resumed_at", "instance", "retry_at"):
            manifest.pop(field, None)
        manifest["submitted_at"] = _arrival_now()
        write_json_atomic(_manifest_path(job_id), manifest)
        jobs.pop(job_id, None)
        _register_resumed([(job_id, manifest)])
        if job_id not in jobs:
            raise HTTPException(status_code=409, detail="This discovery's saved state cannot be "
                                                        "continued. Start it again from the video.")
        if key:
            jobs[job_id]["env"]["GEMINI_API_KEY"] = key
        jobs[job_id]["logs"].append("Continuing this discovery from its saved work.")
        return {"job_id": job_id, "status": "queued"}


class CandidateApproval(BaseModel):
    candidate_ids: list[StrictInt] = Field(min_length=1, max_length=candidate_review.MAX_REVIEW_CLIPS)
    candidate_revisions: dict[str, Annotated[StrictInt, Field(ge=0)]] | None = Field(
        default=None, max_length=candidate_review.MAX_REVIEW_CLIPS)


class MomentQuery(BaseModel):
    query: str = Field(max_length=moment_search.MAX_BRIEF)
    mode: Literal["keyword", "semantic"] = "keyword"


class RequestedMoment(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)


class CandidateBounds(RequestedMoment):
    revision: StrictInt | None = Field(default=None, ge=0)


class RequestedMarker(BaseModel):
    kind: Literal["chat", "voice", "audio", "viewer", "replay", "visual", "gameplay"]
    time: float = Field(ge=0, allow_inf_nan=False)


_moment_preview_slots = asyncio.Semaphore(2)
_semantic_search_slot = asyncio.Semaphore(1)
_obs_import_slot = asyncio.Semaphore(1)


def _require_local_obs(request):
    if BILLING_ENABLED:
        raise HTTPException(404, "OBS replay inbox is unavailable")
    from local_store import require_local_admin

    require_local_admin(request)


def _guard_obs_project(job_id, request):
    if not BILLING_ENABLED and _JOB_ID_RE.fullmatch(job_id) and obs_replay.is_project(Path(OUTPUT_DIR, job_id)):
        _require_local_obs(request)
        return True
    return False


@app.get("/api/local/ai-usage")
async def local_ai_usage(request: Request):
    """Gemini usage on this computer: estimated costs per day, month and job,
    the spending limits, and what the AI cache saved (ai_usage.py)."""
    if BILLING_ENABLED:
        raise HTTPException(404, "Not available")
    from local_store import require_local_admin

    require_local_admin(request)
    data = await asyncio.to_thread(ai_usage.summary)
    data["cache"] = {"enabled": ai_cache.enabled(), "max_mb": ai_cache.max_bytes() // 2 ** 20}
    return data


class AiLimits(BaseModel):
    job_usd: float = Field(ge=0, le=1000)
    day_usd: float = Field(ge=0, le=10000)
    month_usd: float = Field(ge=0, le=100000)
    job_calls: int = Field(ge=0, le=100000)


@app.put("/api/local/ai-usage/limits")
async def save_local_ai_limits(req: AiLimits, request: Request):
    """Spending limits for Gemini on this computer (0 turns one off)."""
    if BILLING_ENABLED:
        raise HTTPException(404, "Not available")
    from local_store import require_local_admin

    require_local_admin(request)
    try:
        return {"limits": await asyncio.to_thread(ai_usage.save_limits, req.model_dump())}
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/api/local/obs-replays")
async def list_obs_replays(request: Request):
    _require_local_obs(request)
    directory = obs_replay.inbox(OUTPUT_DIR)

    def visible(capture):
        return not project_files.deleted(OUTPUT_DIR, capture.job_id) and not obs_replay.dismissed(OUTPUT_DIR, capture.job_id)

    try:
        captures = await asyncio.to_thread(obs_replay.recent, directory, include=visible)
    except OSError as exc:
        raise HTTPException(503, "The OBS replay folder is unavailable. Check that OpenShorts can access it.") from exc
    return {"directory": str(directory), "voice": {"available": obs_voice.available(OUTPUT_DIR), "phrase": obs_voice.PHRASE},
            "chat": {"token_configured": bool(obs_chat.configured_token()), "delay": obs_chat.DEFAULT_DELAY},
            "gameplay": {"port": obs_gameplay.DEFAULT_PORT}, "replays": [
        {"job_id": capture.job_id, "title": capture.title, "marked_at": capture.marked_at,
         "trigger": capture.trigger, "chat": capture.chat, "gameplay": capture.gameplay,
         "opened": obs_replay.is_project(Path(OUTPUT_DIR, capture.job_id))}
        for capture in captures
    ]}


async def _accept_local_obs(socket):
    try:
        _require_local_obs(socket)
    except HTTPException:
        await socket.close(code=1008)
        return False
    await socket.accept()
    if _draining or _stopping:
        await socket.send_json({"type": "error", "detail": "OpenShorts is restarting. Arm markers again when it is ready."})
        await socket.close()
        return False
    return True


@app.websocket("/api/local/obs-replays/voice")
async def obs_voice_markers(socket: WebSocket):
    if await _accept_local_obs(socket):
        await obs_voice.listen(socket, OUTPUT_DIR, obs_replay.inbox(OUTPUT_DIR), lambda: _draining or _stopping)


@app.websocket("/api/local/obs-replays/chat")
async def obs_chat_markers(socket: WebSocket):
    if await _accept_local_obs(socket):
        await obs_chat.listen(socket, obs_replay.inbox(OUTPUT_DIR), lambda: _draining or _stopping)


@app.websocket("/api/local/obs-replays/gameplay")
async def obs_gameplay_markers(socket: WebSocket):
    if await _accept_local_obs(socket):
        await obs_gameplay.listen(socket, obs_replay.inbox(OUTPUT_DIR), lambda: _draining or _stopping)


@app.get("/api/local/obs-replays/script")
async def download_obs_script(request: Request):
    _require_local_obs(request)
    return FileResponse(obs_replay.SCRIPT, filename=obs_replay.SCRIPT.name, media_type="text/plain")


class ObsReplayDismissal(BaseModel):
    dismissed: bool


@app.put("/api/local/obs-replays/{job_id}/dismissal")
async def dismiss_obs_replay(job_id: str, req: ObsReplayDismissal, request: Request):
    _require_local_obs(request)
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(404, "OBS replay not found")
    with _project_lease(job_id, exclusive=True):
        if project_files.deleted(OUTPUT_DIR, job_id):
            raise HTTPException(404, "OBS replay not found")
        if obs_replay.is_project(Path(OUTPUT_DIR, job_id)):
            raise HTTPException(409, "This replay already has a review project.")
        try:
            capture = await asyncio.to_thread(obs_replay.find, obs_replay.inbox(OUTPUT_DIR), job_id)
            if capture is None or capture.trigger not in ("chat", "gameplay"):
                raise HTTPException(404, "Automatic OBS replay not found")
            obs_replay.set_dismissed(OUTPUT_DIR, job_id, req.dismissed)
        except OSError as exc:
            raise HTTPException(503, "Could not update the saved replay. Check that OpenShorts can access it.") from exc
    return {"dismissed": req.dismissed}


@app.post("/api/local/obs-replays/{job_id}/review")
async def open_obs_review(job_id: str, request: Request):
    _require_local_obs(request)
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(404, "OBS replay not found")
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        with _project_lease(job_id, exclusive=True):
            if project_files.deleted(OUTPUT_DIR, job_id):
                raise HTTPException(404, "OBS replay project was deleted")
            if obs_replay.dismissed(OUTPUT_DIR, job_id):
                raise HTTPException(404, "This OBS replay was dismissed.")
            output = Path(OUTPUT_DIR, job_id)
            imported = obs_replay.is_project(output)
            if output.exists() and not imported:
                raise HTTPException(409, "The OBS replay project could not be opened.")
            existing = (jobs.get(job_id) or _job_view_from_disk(job_id)) if imported else None
            if existing and (status := _presented_status(job_id, existing)) != "failed":
                return {"job_id": job_id, "status": status}
            if _draining or _stopping:
                raise HTTPException(503, "The server is restarting. Try again shortly.")

            manifest = {"stage": candidate_review.STATUS, "priority": 2, "attempts": 0, "user_id": None,
                        "watermark": False, "submitted_at": _arrival_now(),
                        "generation_options": {"CLIP_EXACT_RANGE": "1", "AUTO_CAPTIONS": "1", "AUTO_HOOK": "0"}}
            previous_manifest = (_read_manifest(job_id) if imported else None) or {}
            previous_options = previous_manifest.get("generation_options")
            vocabulary_option = (previous_options.get(caption_vocabulary.OPTION) if isinstance(previous_options, dict)
                                 else await asyncio.to_thread(local_caption_vocabulary.snapshot, OUTPUT_DIR))
            if vocabulary_option:
                manifest["generation_options"][caption_vocabulary.OPTION] = vocabulary_option
            try:
                if imported:
                    plan = candidate_review.read(output)
                    if not plan or not (output / plan["source_video"]).is_file():
                        raise HTTPException(409, "The original for this OBS replay is unavailable.")
                    _clean_for_retry(output)
                    write_json_atomic(_manifest_path(job_id), manifest)
                    jobs.pop(job_id, None)
                else:
                    async with _obs_import_slot:
                        directory = obs_replay.inbox(OUTPUT_DIR)
                        capture = await asyncio.to_thread(obs_replay.find, directory, job_id)
                        if capture is None:
                            raise HTTPException(404, "OBS replay not found")
                        with tempfile.TemporaryDirectory(prefix=".obs-import-", dir=OUTPUT_DIR) as staging:
                            await asyncio.to_thread(obs_replay.prepare, directory, staging, capture, MAX_FILE_SIZE_MB * 1024**2)
                            if _draining or _stopping:
                                raise HTTPException(503, "The server is restarting. Try again shortly.")
                            write_json_atomic(Path(staging, _RESUME_FILE), manifest)
                            os.rename(staging, output)
            except obs_replay.ReplayError as exc:
                raise HTTPException(409, str(exc)) from exc
            except OSError as exc:
                print(f"Could not open OBS replay {job_id} ({type(exc).__name__}).")
                raise HTTPException(503, "Could not save or load the OBS replay. Check the folder and try again.") from exc
            return {"job_id": job_id, "status": candidate_review.STATUS}


async def _moment_review_job(job_id, request):
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id) or project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Review not found")
    _guard_obs_project(job_id, request)
    job = jobs.get(job_id) or _job_view_from_disk(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Review not found")
    await _assert_job_owner(request, job)
    return job


@functools.lru_cache(maxsize=4)
def _review_search_index(directory, _version):
    plan = candidate_review.read(directory)
    if plan is None:
        raise HTTPException(status_code=404, detail="Review not found")
    return plan, moment_search.index_transcript(plan)


@app.post("/api/jobs/{job_id}/search-moments")
async def search_review_moments(job_id: str, req: MomentQuery, request: Request):
    await _moment_review_job(job_id, request)
    directory = os.path.join(OUTPUT_DIR, job_id)
    try:
        query = moment_search.normalize_query(req.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not query:
        raise HTTPException(status_code=400, detail="Enter a word or phrase to search.")

    def search_plan():
        try:
            stat = os.stat(os.path.join(directory, candidate_review.PLAN_FILE))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Review not found") from exc
        plan, units = _review_search_index(directory, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
        if req.mode == "semantic":
            import semantic_moments

            model = llm_backend.embedding_model()
            duration = plan["source_duration"]
            if not model or review_transcript.missing(plan.get("transcript"), [(0, duration)], duration):
                raise HTTPException(status_code=409, detail="Search by meaning needs a full transcript and a configured embedding model.")
            try:
                return semantic_moments.search(directory, plan, units, query, model)
            except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=502, detail="The embedding model did not return results. Try keyword search or retry.") from exc
        return moment_search.search(plan, query, units=units)

    if req.mode == "semantic":
        async with _semantic_search_slot:
            pending = asyncio.create_task(asyncio.to_thread(search_plan))
            try:
                return await asyncio.shield(pending)
            except asyncio.CancelledError:
                await asyncio.gather(pending, return_exceptions=True)
                raise
    return await asyncio.to_thread(search_plan)


async def _awaiting_review(job_id, request):
    job = await _moment_review_job(job_id, request)
    manifest = _read_manifest(job_id) or {}
    if job.get("status") != candidate_review.STATUS or manifest.get("stage") != candidate_review.STATUS:
        raise HTTPException(status_code=409, detail="This job is no longer awaiting candidate selection.")
    directory = os.path.join(OUTPUT_DIR, job_id)
    plan = await asyncio.to_thread(candidate_review.read, directory)
    if plan is None:
        raise HTTPException(status_code=404, detail="Review not found")
    return job, manifest, directory, plan


async def _prepare_review_preview(directory, plan, manifest, slot, start, end, revision=0):
    url = livestream.staged_url(_job_source_url(manifest))
    if not url:
        raise HTTPException(status_code=409, detail="The saved recording URL is unavailable.")

    def prepare():
        source = livestream.inspect_source(url, previous=plan["deferred"])
        span, _ = source.section(directory, slot, start, end, preview=True)
        livestream.make_preview(span, livestream.preview_file(directory, slot, revision), start, end)

    try:
        async with _moment_preview_slots:
            pending = asyncio.create_task(asyncio.to_thread(prepare))
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                await asyncio.gather(pending, return_exceptions=True)
                raise
    except (livestream.DiscoveryUnavailable, livestream.range_media.RangeUnavailable, OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code=422, detail="Could not prepare the preview for this moment.") from exc


async def _save_review_change(job_id, directory, plan):
    await asyncio.to_thread(candidate_review.write, directory, plan)
    result = candidate_review.public_result(plan, directory=directory)
    if job_id in jobs:
        jobs[job_id]["result"] = result
    return result


@app.post("/api/jobs/{job_id}/add-moment")
async def add_review_moment(job_id: str, req: RequestedMoment | RequestedMarker, request: Request):
    await _moment_review_job(job_id, request)
    if _draining or _stopping:
        raise HTTPException(status_code=503, detail="The server is restarting. Try again shortly.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        job, manifest, directory, plan = await _awaiting_review(job_id, request)
        marker = isinstance(req, RequestedMarker)
        if marker:
            bounds = highlight_signals.marker_draft(plan.get("signals"), req.kind, req.time, plan["source_duration"])
            if bounds is None:
                raise HTTPException(status_code=404, detail="This highlight marker is no longer available.")
        else:
            bounds = req.start, req.end
        start, end = (round(bound, 3) for bound in bounds)
        if end > plan["source_duration"] + 0.001 or not 4.999 <= end - start <= 45.001:
            raise HTTPException(status_code=400, detail="Choose a 5–45 second moment inside the source.")
        end = min(end, plan["source_duration"])
        for index, existing in enumerate(plan["shorts"], 1):
            if abs(existing["start"] - start) < 1 and abs(existing["end"] - end) < 1:
                return {"candidate_id": index, "result": job.get("result") or candidate_review.public_result(plan, directory=directory)}
        if len(plan["shorts"]) >= candidate_review.MAX_REVIEW_CLIPS:
            raise HTTPException(status_code=409, detail=f"This review already has {candidate_review.MAX_REVIEW_CLIPS} candidates.")
        candidate = {"start": start, "end": end, "video_title_for_youtube_short": "Manually selected moment",
                     "assessment": {"verdict": "review", "evidence": "uncertain", "ratings": {}}}
        if marker:
            candidate["manual_marker"] = {"kind": req.kind, "time": req.time}
        if plan.get("deferred"):
            used = {clip.get("preview_slot") for clip in plan["shorts"]}
            slot = next((number for number in range(1, candidate_review.MAX_REVIEW_CLIPS + 1) if number not in used), None)
            if slot is None:
                raise HTTPException(status_code=409, detail="This review has no unused preview slots.")
            await _prepare_review_preview(directory, plan, manifest, slot, start, end)
            candidate.update(preview_slot=slot, preview_origin=start, preview_end=end)
        else:
            source = _locate_source(job_id)
            if not source or os.path.basename(source) != plan["source_video"]:
                raise HTTPException(status_code=409, detail="The retained source is unavailable.")
        plan["shorts"].append(candidate)
        result = await _save_review_change(job_id, directory, plan)
        return {"candidate_id": len(plan["shorts"]), "result": result}


@app.patch("/api/jobs/{job_id}/candidates/{candidate_id}/bounds")
async def edit_candidate_bounds(job_id: str, candidate_id: int, req: CandidateBounds, request: Request):
    await _moment_review_job(job_id, request)
    if _draining or _stopping:
        raise HTTPException(status_code=503, detail="The server is restarting. Try again shortly.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        _, manifest, directory, plan = await _awaiting_review(job_id, request)
        if not 1 <= candidate_id <= len(plan["shorts"]):
            raise HTTPException(status_code=404, detail="Candidate not found")
        clip = plan["shorts"][candidate_id - 1]
        duration = plan["source_duration"]
        start, end = round(req.start, 3), min(duration, round(req.end, 3))
        if req.end > duration + 0.001 or not (0 < end - start and min(5, duration) - 0.001 <= end - start <= 180.001):
            raise HTTPException(status_code=400, detail="Choose a 5–180 second range inside the recording.")
        revision = candidate_review.revision(clip)
        if (start, end) == (clip["start"], clip["end"]):
            return {"candidate_id": candidate_id, "result": candidate_review.public_result(plan, directory=directory)}
        if req.revision is not None and req.revision != revision:
            raise HTTPException(status_code=409, detail="This clip changed in another review. Reopen it and try again.")
        previous_preview = None
        if plan.get("deferred"):
            slot = clip["preview_slot"]
            preview_revision = candidate_review.revision(clip, "preview_revision")
            path = livestream.preview_file(directory, slot, preview_revision)
            origin = clip.get("preview_origin", clip["start"])
            limit = clip.get("preview_end", clip["end"])
            if not (path.is_file() and type(origin) in (int, float) and type(limit) in (int, float)
                    and origin <= start < end <= limit):
                await _prepare_review_preview(directory, plan, manifest, slot, start, end, revision + 1)
                old_revision = candidate_review.revision(clip, "previous_preview_revision")
                previous_preview = livestream.preview_file(directory, slot, old_revision) if old_revision else None
                clip.update(preview_origin=start, preview_end=end, preview_revision=revision + 1,
                            previous_preview_revision=preview_revision)
            else:
                clip.update(preview_origin=origin, preview_end=limit)
        clip.setdefault("original_bounds", {"start": clip["start"], "end": clip["end"]})
        clip.update(start=start, end=end, edit_revision=revision + 1)
        result = await _save_review_change(job_id, directory, plan)
        if previous_preview:
            with suppress(OSError):
                previous_preview.unlink()
        return {"candidate_id": candidate_id, "result": result}


@app.get("/api/jobs/{job_id}/source-transcript/{fmt}")
async def download_review_transcript(job_id: str, fmt: Literal["srt", "txt"], request: Request):
    await _moment_review_job(job_id, request)
    directory = os.path.join(OUTPUT_DIR, job_id)

    def export():
        plan = candidate_review.read(directory)
        if plan is None:
            return ""
        offset = plan.get("source_offset") or 0
        return review_transcript.export_source(plan.get("transcript"), plan["source_duration"], offset, fmt)

    content = await asyncio.to_thread(export)
    if not content:
        raise HTTPException(status_code=404, detail="No speech has been transcribed for this recording.")
    return Response(content, media_type="application/x-subrip" if fmt == "srt" else "text/plain",
                    headers={"Content-Disposition": f'attachment; filename="source-transcript.{fmt}"',
                             "Cache-Control": "private, no-store"})


@app.post("/api/jobs/{job_id}/index-transcript", status_code=202)
async def index_review_transcript(job_id: str, request: Request):
    await _moment_review_job(job_id, request)
    if _draining or _stopping:
        raise HTTPException(status_code=503, detail="The server is restarting. Try again shortly.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        job, manifest, directory, plan = await _awaiting_review(job_id, request)
        duration = plan["source_duration"]
        if not review_transcript.missing(plan.get("transcript"), [(0, duration)], duration):
            return {"job_id": job_id, "status": candidate_review.STATUS}
        url = livestream.staged_url(_job_source_url(manifest)) if plan.get("deferred") else None
        if not url or livestream.retained_audio(directory, plan["deferred"]) is None:
            raise HTTPException(status_code=409, detail="The saved audio needed to complete this transcript is unavailable.")
        cmd = [sys.executable, "-u", "main.py", "-u", url, "-o", directory, "--index-review-transcript"]
        submitted_at = _arrival_now()
        manifest.update(cmd=cmd, attempts=0, submitted_at=submitted_at)
        for name in ("stage", "heartbeat", "run_started", "resumed_at", "instance", "retry_at", "transcript_index_error"):
            manifest.pop(name, None)
        write_json_atomic(_manifest_path(job_id), manifest)
        job.update(status="queued", result=None, cmd=cmd, env=child_env(), output_dir=directory, submitted_at=submitted_at)
        job["logs"].append("Queued the remaining source audio for transcription.")
        jobs[job_id] = job
        _enqueue_job(job_id, int(manifest.get("priority", 2)))
        return {"job_id": job_id, "status": "queued"}


def _candidate_render_env(job, manifest, key):
    env = child_env()
    options = manifest.get("generation_options")
    if isinstance(options, dict):
        env.update({name: value for name, value in options.items()
                    if name in _GENERATION_ENV and isinstance(value, str)
                    and _local_option(name, value)})
    # A live review can reuse its original BYOK key. It stays out of the manifest.
    key = key or (job.get("env") or {}).get("GEMINI_API_KEY")
    if key:
        env["GEMINI_API_KEY"] = key
    return env


def _candidate_render_command(plan, input_args, directory, ids):
    mode = visual_framing.resolve(plan.get("framing_method", "legacy"))
    fmt = plan.get("output_format")
    if fmt not in ("auto", "vertical", "square", "horizontal"):
        fmt = "auto"
    return [sys.executable, "-u", "main.py", *input_args, "-o", directory,
            "--format", fmt, "--framing-method", mode, "--render-candidates", *(str(i) for i in ids)]


@app.post("/api/jobs/{job_id}/render-candidates", status_code=202)
async def render_candidates(job_id: str, req: CandidateApproval, request: Request):
    """Queue the selected candidates against the source and transcript already on disk."""
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Review not found")
    if _guard_obs_project(job_id, request):
        _lease_project_request(request, job_id)
    if _draining or _stopping:
        raise HTTPException(status_code=503, detail="The server is restarting. Try again shortly.")
    key = await resolve_gemini(request)
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        job = jobs.get(job_id) or _job_view_from_disk(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Review not found")
        await _assert_job_owner(request, job)
        manifest = _read_manifest(job_id)
        if job.get("status") != candidate_review.STATUS or (manifest or {}).get("stage") != candidate_review.STATUS:
            raise HTTPException(status_code=409, detail="This job is no longer awaiting candidate selection.")

        output_dir = os.path.join(OUTPUT_DIR, job_id)
        plan = candidate_review.read(output_dir)
        source = _locate_source(job_id)
        deferred = (plan or {}).get("deferred")
        if isinstance(deferred, dict):
            url = livestream.staged_url(_job_source_url(manifest))
            if url is None:
                raise HTTPException(status_code=409, detail="The saved recording URL is unavailable.")
            input_args = ["-u", url]
        elif plan and source and os.path.basename(source) == plan["source_video"]:
            input_args = ["-i", source]
        else:
            raise HTTPException(status_code=409, detail="The saved review or its source is unavailable.")
        try:
            candidate_review.select(plan, req.candidate_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # Approving is what spends the render: every selected clip must be
        # the revision the client saw (no revisions sent counts as revision 0,
        # an unedited clip). The status result carries each one's "revision".
        for candidate_id in req.candidate_ids:
            current = candidate_review.revision(plan["shorts"][candidate_id - 1])
            expected = (0 if req.candidate_revisions is None
                        else req.candidate_revisions.get(str(candidate_id)))
            if expected != current:
                raise HTTPException(409, "A selected clip changed. Reopen the review before approving it.")
        _learn(lambda: learning.record_approval(job_id, plan["shorts"], req.candidate_ids))

        env = _candidate_render_env(job, manifest, key)
        cmd = _candidate_render_command(plan, input_args, output_dir, req.candidate_ids)
        submitted_at = _arrival_now()
        manifest.update(cmd=cmd, attempts=0, submitted_at=submitted_at)
        for name in ("stage", "heartbeat", "run_started", "resumed_at", "instance", "retry_at"):
            manifest.pop(name, None)
        write_json_atomic(_manifest_path(job_id), manifest)
        job.update(
            status="queued", result=None, cmd=cmd, env=env, output_dir=output_dir,
            submitted_at=submitted_at, webhook_url=manifest.get("webhook_url"),
            webhook_secret=manifest.get("webhook_secret"), base_url=manifest.get("base_url"),
        )
        job["logs"].append(f"Queued {len(req.candidate_ids)} approved moment(s) for rendering.")
        jobs[job_id] = job
        _enqueue_job(job_id, int(manifest.get("priority", 2)))
        return {"job_id": job_id, "status": "queued"}


def _retain_first_export_inputs(parent, directory, plan, env):
    def retain(source, dest):
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)

    clip = plan["shorts"][0]
    if review_transcript.missing(plan.get("transcript"), [(clip["start"], clip["end"])], plan["source_duration"], native=True):
        audio = livestream.retained_audio(parent, plan["deferred"])
        if audio is not None:
            retain(audio, livestream.workspace(directory) / audio.name)
    card = endcard.generation_config(env.get("CLIP_ENDCARD_JSON"), allow_asset=True)
    if card and card.get("asset_id"):
        for asset in endcard.asset_files(parent, card["asset_id"]):
            retain(asset, Path(directory, asset.name))
    campaigns.copy_files(campaigns.parse(env.get(campaigns.OPTION)), parent, directory)


@app.post("/api/jobs/{job_id}/render-first-preview", status_code=202)
async def render_first_preview(job_id: str, request: Request):
    """Approve the frozen early cut without changing the discovery job."""
    job = await _moment_review_job(job_id, request)
    _lease_project_request(request, job_id)
    export_id = _first_export_id(job_id)
    key = await resolve_gemini(request)
    async with _rerender_locks.setdefault(export_id, asyncio.Lock()):
        with _project_lease(export_id, exclusive=True):
            if project_files.deleted(OUTPUT_DIR, export_id):
                raise HTTPException(409, "This early export was deleted.")
            parent = os.path.join(OUTPUT_DIR, job_id)
            directory = os.path.join(OUTPUT_DIR, export_id)
            exists = os.path.isfile(os.path.join(directory, _FIRST_EXPORT_FILE))
            if exists:
                existing = jobs.get(export_id) or _job_view_from_disk(export_id)
                if existing and (status := _presented_status(export_id, existing)) != "failed":
                    return {"job_id": export_id, "status": status}
            if _draining or _stopping:
                raise HTTPException(503, "The server is restarting. Try again shortly.")

            manifest = _read_manifest(job_id) or {}
            url = livestream.staged_url(_job_source_url(manifest)) if manifest else None
            plan = livestream.first_export_plan(parent)
            if (not plan or not url or not (_can_pause_discovery(job)
                    or manifest.get("stage") in ("paused", candidate_review.STATUS))):
                raise HTTPException(409, "This recording no longer has an early cut available for approval.")

            env = _candidate_render_env(job, manifest, key)
            cmd = _candidate_render_command(plan, ["-u", url], directory, [1])
            priority = int(manifest.get("priority", 2))
            submitted_at = _arrival_now()
            export_manifest = {"cmd": cmd, "priority": priority, "attempts": 0,
                               "user_id": None, "watermark": False, "submitted_at": submitted_at,
                               "generation_options": manifest.get("generation_options") or {}}
            try:
                if exists:
                    _clean_for_retry(directory)
                    write_json_atomic(_manifest_path(export_id), export_manifest)
                else:
                    with tempfile.TemporaryDirectory(prefix=".early-export-", dir=OUTPUT_DIR) as staging:
                        await asyncio.to_thread(_retain_first_export_inputs, parent, staging, plan, env)
                        if _draining or _stopping:
                            raise HTTPException(503, "The server is restarting. Try again shortly.")
                        candidate_review.write(staging, plan)
                        Path(staging, _FIRST_EXPORT_FILE).touch()
                        write_json_atomic(os.path.join(staging, _RESUME_FILE), export_manifest)
                        os.rename(staging, directory)
            except (OSError, endcard.EndCardError) as exc:
                print(f"Could not save early export {export_id} ({type(exc).__name__}).")
                raise HTTPException(503, "Could not save the early export. Try again shortly.") from exc

            jobs[export_id] = {"status": "queued", "cmd": cmd, "env": env, "output_dir": directory,
                               "user_id": None, "submitted_at": submitted_at,
                               "logs": _TimedLog(["Queued the approved early cut for rendering."])}
            _enqueue_job(export_id, priority)
            return {"job_id": export_id, "status": "queued"}


@app.get("/api/jobs/{job_id}/first-preview")
async def discovery_first_preview(job_id: str, request: Request):
    await _moment_review_job(job_id, request)
    directory = os.path.join(OUTPUT_DIR, job_id)
    if livestream.first_preview(directory) is None:
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(livestream.first_preview_file(directory), media_type="video/mp4",
                        headers={"Cache-Control": "private, no-store"})


@app.get("/api/jobs/{job_id}/candidate-preview/{candidate_id}")
async def candidate_preview(job_id: str, candidate_id: int, request: Request):
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Preview not found")
    job = jobs.get(job_id) or _job_view_from_disk(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Preview not found")
    await _assert_job_owner(request, job)
    directory = os.path.join(OUTPUT_DIR, job_id)
    plan = candidate_review.read(directory)
    if not plan or not plan.get("deferred") or not 1 <= candidate_id <= len(plan["shorts"]):
        raise HTTPException(status_code=404, detail="Preview not found")
    clip = plan["shorts"][candidate_id - 1]
    slot = clip.get("preview_slot")
    if type(slot) is not int or not 1 <= slot <= candidate_review.MAX_REVIEW_CLIPS:
        raise HTTPException(status_code=404, detail="Preview not found")
    path = livestream.preview_file(directory, slot, candidate_review.revision(clip, "preview_revision"))
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})


@app.get("/api/jobs/{job_id}/candidate-layout/{candidate_id}")
async def candidate_layout(job_id: str, candidate_id: int, request: Request):
    """A still of the candidate composed as the render will compose it
    (viral_edit.layout_still: the same facecam detection, sizing and
    filtergraph), so the review shows the vertical clip, not only the 16:9
    source. Game framings only; cached per candidate and focus."""
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Preview not found")
    _guard_obs_project(job_id, request)
    job = jobs.get(job_id) or _job_view_from_disk(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Preview not found")
    await _assert_job_owner(request, job)
    directory = os.path.join(OUTPUT_DIR, job_id)
    plan = candidate_review.read(directory)
    if (not plan or not 1 <= candidate_id <= len(plan["shorts"])
            or not visual_framing.gameplay_like(plan.get("framing_method"))
            or plan.get("output_format") == "horizontal"):
        raise HTTPException(status_code=404, detail="Preview not found")
    cand = plan["shorts"][candidate_id - 1]
    start, end = float(cand["start"]), float(cand["end"])
    if plan.get("deferred"):
        slot = cand.get("preview_slot")
        if type(slot) is not int or not 1 <= slot <= candidate_review.MAX_REVIEW_CLIPS:
            raise HTTPException(status_code=404, detail="Preview not found")
        source = str(livestream.preview_file(directory, slot, candidate_review.revision(cand, "preview_revision")))
        origin = cand.get("preview_origin")
        origin = float(origin) if type(origin) in (int, float) and 0 <= origin <= start else start
    else:
        source, origin = _locate_source(job_id), 0.0
        if not source or os.path.basename(source) != plan["source_video"]:
            raise HTTPException(status_code=404, detail="Preview not found")
    if not os.path.isfile(source):
        raise HTTPException(status_code=404, detail="Preview not found")
    manifest = _read_manifest(job_id)
    options = (manifest or {}).get("generation_options") if isinstance(manifest, dict) else None
    focus = options.get("FRAMING_FOCUS") if isinstance(options, dict) else None
    export_preset = options.get("CLIP_EXPORT_RESOLUTION") if isinstance(options, dict) else None
    if export_preset not in export_quality.RESOLUTION_PRESETS:
        export_preset = None
    import composition as _composition
    if focus not in _composition.FOCUSES:
        focus = None
    edit_revision = candidate_review.revision(cand)
    revision_suffix = f"-{edit_revision}" if edit_revision else ""
    size_suffix = f"-{export_preset}" if export_preset else ""
    still = os.path.join(livestream.workspace(directory),
                         f"layout-{candidate_id}-{focus or 'auto'}{size_suffix}{revision_suffix}.jpg")
    if not os.path.isfile(still):
        hype = cand.get("hype") if isinstance(cand.get("hype"), dict) else {}
        ratings = (cand.get("assessment") or {}).get("ratings")
        aspect = 1.0 if plan.get("output_format") == "square" else 9 / 16
        if aspect >= 1.0:
            raise HTTPException(status_code=404, detail="Preview not found")
        import viral_edit as _viral

        def render_still():
            tmp = still + ".tmp.jpg"
            source_size = None
            if export_preset == "source":
                staged = plan.get("deferred")
                if isinstance(staged, dict):
                    size = (staged.get("width"), staged.get("height"))
                    if all(type(edge) is int and edge >= 2 for edge in size):
                        source_size = size
                elif not staged:
                    meta = export_quality.inspect(source)
                    source_size = export_quality.oriented_size(export_quality.video_track(meta))
            output_size = (export_quality.resolution_size(export_preset, plan.get("output_format"), source_size)
                           if export_preset != "source" or source_size else None)
            _viral.layout_still(source, tmp, aspect=aspect, start=start, end=end, origin=origin,
                                layout=visual_framing.resolve(plan.get("framing_method")), focus=focus,
                                signals=hype.get("signals"), output_size=output_size,
                                ratings=ratings if isinstance(ratings, dict) else None)
            os.replace(tmp, still)

        try:
            await asyncio.to_thread(render_still)
        except Exception as e:
            print(f"[candidate-layout] job={job_id} candidate={candidate_id} failed: {type(e).__name__}")
            raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(still, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


async def _archived_source(job_id: str):
    """``{"key", "duration"}`` of this job's source in R2, or None.

    Looked up under the prefix of the job's owner as the server knows it
    (memory, ``.owner``, the Project row), never one the caller names, so a
    signed link or an owner check that passed for this job can only ever reach
    this job's own object. Callers have done that check already.
    """
    if (not BILLING_ENABLED or _source_archive is None or not _source_archive.enabled()
            or not _JOB_ID_RE.match(job_id or "")):
        return None
    owner = await _media_owner("videos", job_id)
    if owner is None:
        return None
    return await _source_archive.find(owner, job_id)


async def _locate_or_fetch_source(job_id: str):
    """``_locate_source``, falling back to downloading the archived source into
    the job directory. Off the loop, and once per job however many requests
    ask at the same time. The job directory must exist (``_ensure_job_files``
    runs first in every caller)."""
    path = _locate_source(job_id)
    if path or not BILLING_ENABLED or _source_archive is None:
        return path
    if not _source_archive.enabled() or not _JOB_ID_RE.match(job_id or ""):
        return None
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    if not os.path.isdir(job_dir):
        return None
    lock = _source_fetch_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        path = _locate_source(job_id)
        if path:
            return path
        owner = await _media_owner("videos", job_id)
        if owner is None:
            return None
        return await _source_archive.fetch(owner, job_id, job_dir)


# How long a signed source URL stays valid. Long enough to survive an editing
# session and a page reload, short enough that a link leaked through a log, a
# referer or a shared screenshot is dead by the time anyone tries it.
SOURCE_URL_TTL_SECONDS = int(os.environ.get("SOURCE_URL_TTL_SECONDS", "21600"))


def _source_signature(job_id: str, exp: int) -> str:
    """HMAC tying a job id to an expiry, keyed on the app's JWT secret."""
    secret = (_cloud_config.settings.jwt_secret if BILLING_ENABLED else "") or ""
    msg = f"{job_id}:{exp}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()[:32]


def _job_record(job_id: str):
    """The in-memory job record, or what the shared disk says about it."""
    if project_files.deleted(OUTPUT_DIR, job_id):
        return None
    return jobs.get(job_id) or _job_view_from_disk(job_id)


def _signed_source_url(job_id: str) -> str:
    """The URL to hand a `<video>` tag for this job's source.

    Every place that returns a source URL to the browser must go through here:
    a caller that builds the bare path instead ships a player that cannot
    authenticate, and the clip editor's source monitor 404s in cloud while
    working perfectly in self-host and in every test.
    """
    if not BILLING_ENABLED:
        return f"/api/source/{job_id}"
    exp = int(time.time()) + SOURCE_URL_TTL_SECONDS
    return f"/api/source/{job_id}?exp={exp}&sig={_source_signature(job_id, exp)}"


@app.get("/api/source-url/{job_id}")
async def get_source_url(job_id: str, request: Request):
    """Mint a short-lived signed URL for this job's source video.

    A `<video src>` cannot carry an Authorization header, which is why
    /api/source was left open in the first place. So the owner asks for a
    capability URL here, with the bearer token, and hands the player that.
    """
    if project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Source not found")
    record = _job_record(job_id)
    if record is None:
        # No record means no owner to check, and minting anyway would hand out
        # a working key to whoever asked: the one door in this design that
        # gives a capability without asking who you are. A real job resolves
        # here (metadata recovers it, an in-flight one has a manifest naming
        # its owner), so the only callers this turns away are asking about a
        # job that does not exist. Off billing there is nothing to protect and
        # the self-host preview must keep working.
        #
        # One exception: a paid job whose directory is gone but whose source is
        # archived in R2. Its owner is still known (.owner / the Project row),
        # so the check is the same as for any other job, not a blind mint.
        if BILLING_ENABLED:
            owner = await _media_owner("videos", job_id) if _JOB_ID_RE.match(job_id or "") else None
            if owner is None:
                raise HTTPException(status_code=404, detail="Source not found")
            await _assert_disk_job_owner(request, job_id)
            if await _archived_source(job_id) is None:
                raise HTTPException(status_code=404, detail="Source not found")
    else:
        await _assert_job_owner(request, record)
    return {"url": _signed_source_url(job_id)}


@app.get("/api/source/{job_id}")
async def get_source_video(job_id: str, request: Request,
                           exp: int = 0, sig: str = ""):
    """Stream a job's original source video for the live-analysis preview and
    the clip editor's source monitor.

    Uploaded sources are blob URLs in the browser and don't survive a reload,
    so the recovered session points the preview here instead.

    This one endpoint serves the untouched original, which for a URL job is the
    file we downloaded. Left open it is a public downloader wearing a UUID, so
    a cloud job with an owner needs either a signed URL from /api/source-url or
    a bearer token on the request. Self-host and ownerless BYOK jobs are
    unchanged: there is no owner to check and no secret to sign with.
    """
    if not _upload_prefix_ok(job_id) or project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Source not found")
    signed = (
        BILLING_ENABLED and sig
        and exp > time.time()
        and media_auth.digests_match(sig, _source_signature(job_id, exp))
    )
    # Gated on BILLING_ENABLED, not just on `signed`: _job_record falls through
    # to _job_view_from_disk, which rescans the whole output directory. Off
    # billing there is no owner to find, so that scan would run on every single
    # preview load and buy nothing.
    if not signed and BILLING_ENABLED:
        record = _job_record(job_id)
        if record is not None and record.get("user_id") is not None:
            await _assert_job_owner(request, record)
        else:
            # The job folder can be gone (size cap, sweep) while uploads/<id>_*
            # is still there: the owner then comes from .owner / the Project row.
            await _assert_disk_job_owner(request, job_id)
    source_path = (Path(OUTPUT_DIR, job_id, obs_replay.PREVIEW_FILE)
                   if _guard_obs_project(job_id, request) else _locate_source(job_id))
    if not source_path:
        # Gone from the server but archived (paid plan): send the player to a
        # short-lived R2 link instead of pulling hundreds of MB back here just
        # to stream them out again. Only reached past the checks above.
        archived = await _archived_source(job_id)
        if archived is not None:
            return RedirectResponse(_source_archive.signed_url(archived), status_code=307,
                                    headers={"Cache-Control": "no-store",
                                             "Referrer-Policy": "no-referrer"})
        raise HTTPException(status_code=404, detail="Source not found")
    # The retention sweep can drop the file between _locate_source and the send.
    # FileResponse stats lazily and raises RuntimeError (a 500) when it is gone,
    # so stat here and hand the result over: a vanished source is a 404.
    try:
        stat_result = os.stat(source_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Source not found")
    return FileResponse(source_path, media_type="video/mp4", stat_result=stat_result)


@app.get("/api/jobs/{job_id}/download-all")
async def download_all_clips(job_id: str, request: Request):
    """Bundle the current version of every clip of a job into one ZIP."""
    await _ensure_job_files(job_id, request)
    if job_id in jobs and jobs[job_id].get("user_id") is not None:
        await _assert_job_owner(request, jobs[job_id])
    else:
        await _assert_disk_job_owner(request, job_id)

    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Job not found")

    with open(json_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)

    # The metadata file on disk never carries video_url — the pipeline doesn't
    # write it, it's injected into the in-memory job record. So prefer the live
    # record (it also tracks edits like subtitled_/hook_ renames) and fall back
    # to the canonical name a job/restore rebuilds, instead of finding nothing.
    base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')

    files = []
    for i, clip in enumerate(data.get('shorts', [])):
        if (clip.get("quality") or {}).get("valid") is False:
            continue
        url = (_result_clip(jobs.get(job_id), i) or {}).get('video_url')
        url = url or clip.get('video_url')
        filename = (os.path.basename(url.split('/')[-1]) if url
                    else _canonical_clip_file(output_dir, base_name, i))
        path = os.path.join(output_dir, filename)
        if filename and os.path.exists(path):
            files.append((i, path))

    if not files:
        raise HTTPException(status_code=404, detail="No clip files found for this job")

    # One file per request: two downloads of the same job in the same second
    # used to share a timestamped name, so the second truncated the ZIP the
    # first was still streaming and the first cleanup deleted it under the second.
    zip_path = os.path.join(output_dir, f"clips_{uuid.uuid4().hex}.zip")

    def build_zip():
        # Videos are already compressed; store instead of deflate for speed.
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_STORED) as zf:
            for i, path in files:
                zf.write(path, arcname=f"clip_{i + 1:02d}_{os.path.basename(path)}")

    def remove_zip():
        with suppress(FileNotFoundError):
            os.remove(zip_path)

    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(_EDIT_POOL, build_zip)
    except FileNotFoundError:
        # The retention/size sweep removed the job folder while we were
        # zipping: the clips are gone, which is a 404, not a server error.
        remove_zip()
        raise HTTPException(status_code=404, detail="Job files were removed")
    except BaseException:
        remove_zip()
        raise

    if not os.path.exists(zip_path):
        # Same sweep, just after the ZIP was written: FileResponse would raise
        # RuntimeError("File at path ... does not exist") and answer 500.
        raise HTTPException(status_code=404, detail="Job files were removed")

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"openshorts_clips_{job_id[:8]}.zip",
        background=BackgroundTask(remove_zip),
    )


# --- Project restore (paid mode) --------------------------------------------
# Re-hydrates an archived project from R2 back into output/{job_id}/ so every
# edit endpoint works on it again. Restored files land with a fresh mtime, so
# the retention clock restarts; re-restoring after a purge is cheap.
_restore_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
# Job ids are uuid4 strings; anything else under /videos is not a job dir
# (thumbnails, stray probes) and must not reach the database.
_JOB_ID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')


@app.delete("/api/projects/{job_id}")
async def delete_project(job_id: str, request: Request):
    """Delete one terminal project and its generated files."""
    if not BILLING_ENABLED:
        from local_store import require_local_admin
        require_local_admin(request)
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Project not found")
    directory = Path(OUTPUT_DIR, job_id)
    job = jobs.get(job_id)
    owner = (job or {}).get("user_id")
    disk_owner = None if directory.is_symlink() else _read_owner_marker(str(directory))
    if owner is not None and disk_owner is not None and str(owner) != disk_owner:
        raise HTTPException(status_code=404, detail="Project not found")
    local_owner = disk_owner or owner
    if BILLING_ENABLED:
        from cloud import project_deletion
        user = await _user_from_request(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        await project_deletion.require_owner(user.id, job_id, local_owner)
    elif job is None and not directory.is_dir() and not project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Project not found")

    with _project_lease(job_id, exclusive=True):
        render_lock = _rerender_locks.get(job_id)
        if _job_is_active(job_id) or (render_lock and render_lock.locked()) or await _project_render_pending(job_id):
            raise HTTPException(status_code=409, detail="Wait for this project to finish processing.")
        complete = archived = False
        if BILLING_ENABLED:
            complete, archived = await project_deletion.begin(user.id, job_id, local_owner)
        try:
            project_files.mark_deleted(OUTPUT_DIR, job_id)
            if BILLING_ENABLED and not complete:
                await project_deletion.purge_archive(user.id, job_id, archived)
            await asyncio.to_thread(project_files.remove_local, OUTPUT_DIR, UPLOAD_DIR, job_id)
            if BILLING_ENABLED and not complete:
                await project_deletion.finish(user.id, job_id)
        except Exception as error:
            print(f"⚠️ Project deletion incomplete for {job_id}: {type(error).__name__}")
            raise HTTPException(status_code=503, detail="Could not finish deleting this project. Try again.") from error
        jobs.pop(job_id, None)
        _media_project_cache.pop(job_id, None)
    return {"deleted": True, "job_id": job_id}


@app.post("/api/projects/{job_id}/restore")
async def restore_project(job_id: str, request: Request):
    if not BILLING_ENABLED:
        import local_projects
        from local_store import require_local_admin
        require_local_admin(request)
        _lease_project_request(request, job_id)
        async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
            path = local_projects.directory(OUTPUT_DIR, job_id)
            project = await asyncio.to_thread(local_projects.read_project, path, _canonical_clip_file)
            if project is None or not project["clip_count"]:
                raise HTTPException(404, "Project files are unavailable")
            existing = jobs.get(job_id, {})
            if existing.get("status") in ("queued", "processing", "review"):
                raise HTTPException(409, "Project is still processing")
            jobs[job_id] = {**existing, "job_id": job_id, "status": "completed", "progress": 100,
                            "result": project["result"], "output_dir": str(path),
                            "logs": existing.get("logs", []), "created_at": time.time()}
            os.utime(path, None)
            return {**{key: project[key] for key in ("job_id", "status", "result", "project_state", "title")},
                    **_discovery_preview_status(job_id, "completed", False)}
    from sqlalchemy import select
    from cloud.auth import get_current_user_required
    from cloud.models import Project
    from cloud import database as cloud_db

    user = await get_current_user_required(request)
    async with cloud_db.session() as s:
        proj = (await s.execute(
            select(Project).where(Project.job_id == job_id)
        )).scalar_one_or_none()
    if proj is None or str(proj.user_id) != str(user.id):
        raise HTTPException(status_code=404, detail="Project not found")

    await _restore_job_files(job_id, proj, str(user.id))
    return {
        "job_id": job_id,
        "status": "completed",
        "result": jobs[job_id]['result'],
        "project_state": proj.state,
        "title": proj.title,
    }


async def _restore_job_files(job_id: str, proj, user_id: str) -> bool:
    """Bring a project's working files back from R2 and register the job.

    The ownership check is the caller's job: ``restore_project`` (the
    endpoint) verifies the session, ``_restore_for_public_path`` serves files
    that are public by job id anyway. Returns True when files were actually
    pulled, False on the idempotent fast path (everything already on disk).
    """
    with _project_lease(job_id) or nullcontext():
        if BILLING_ENABLED:
            from cloud import project_deletion
            if await project_deletion.is_deleted(job_id):
                raise HTTPException(status_code=404, detail="Project not found")
        return await _restore_project_files(job_id, proj, user_id)


async def _restore_project_files(job_id: str, proj, user_id: str) -> bool:
    from cloud import storage as cloud_storage

    pulled = False
    # Per-job lock: a double click must not download the project twice.
    lock = _restore_locks.setdefault(job_id, asyncio.Lock())
    async with lock, _rerender_locks.setdefault(job_id, asyncio.Lock()):
        job_dir = os.path.join(OUTPUT_DIR, job_id)
        metadata_path = Path(job_dir, os.path.basename(proj.metadata_r2_key))
        stamp_path = Path(job_dir, ".restored-metadata.json")
        stamp = {}
        unchanged_restore = False
        try:
            stamp = json.loads(stamp_path.read_text())
            unchanged_restore = stamp.get("sha256") == hashlib.sha256(metadata_path.read_bytes()).hexdigest()
        except (OSError, ValueError, AttributeError):
            stamp = {}
        stale_metadata = unchanged_restore and stamp.get("key") != proj.metadata_r2_key

        # Idempotent fast path: everything the project needs is already on disk.
        needed = {os.path.basename(proj.metadata_r2_key)}
        for c in (proj.state or {}).get("clips", []):
            for k in ("original_file", "server_file"):
                if c.get(k):
                    needed.add(c[k])
        if not stale_metadata and os.path.isdir(job_dir) and all(
            os.path.exists(os.path.join(job_dir, f)) for f in needed
        ):
            os.utime(job_dir, None)  # restart the retention clock
        else:
            prefix = cloud_storage.job_key(user_id, job_id, "")
            keys = await asyncio.to_thread(cloud_storage.list_keys, prefix)
            keys = [key for key in keys if not key.endswith("_metadata.json")
                    or key == proj.metadata_r2_key]
            # Never the archived source: hundreds of MB that most reopened
            # projects never touch; the editor fetches it when it needs it
            # (_locate_or_fetch_source) and the preview plays it from R2.
            if _source_archive is not None:
                keys = [k for k in keys if not _source_archive.is_source_key(k)]
            if not keys:
                raise HTTPException(status_code=502,
                                    detail="Project files are no longer available")
            # Download into a temp dir first so a partial failure never leaves a
            # half-restored job dir that the fast path would mistake for complete.
            tmp_dir = job_dir + ".restoring"
            await asyncio.to_thread(shutil.rmtree, tmp_dir, True)
            os.makedirs(tmp_dir, exist_ok=True)
            sem = asyncio.Semaphore(3)

            async def _download(key):
                fname = os.path.basename(key)
                if not fname:
                    return
                async with sem:
                    await asyncio.to_thread(
                        cloud_storage.download_file, key, os.path.join(tmp_dir, fname))

            downloads = asyncio.gather(*(_download(k) for k in keys), return_exceptions=True)
            try:
                results = await asyncio.shield(downloads)
            except asyncio.CancelledError:
                # to_thread downloads cannot be cancelled. Drain them before
                # removing their directory or releasing the restore lock.
                await downloads
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            failures = [result for result in results if isinstance(result, BaseException)]
            if failures:
                await asyncio.to_thread(shutil.rmtree, tmp_dir, True)
                raise HTTPException(status_code=502, detail="Project download failed. Please try again.") from failures[0]
            def _settle():
                # Owner sidecar keeps the multi-tenant guard after a server restart.
                with open(os.path.join(tmp_dir, ".owner"), "w") as f:
                    f.write(user_id)
                if os.path.isdir(job_dir):
                    for fname in os.listdir(tmp_dir):
                        shutil.move(os.path.join(tmp_dir, fname), os.path.join(job_dir, fname))
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    os.utime(job_dir, None)
                else:
                    os.rename(tmp_dir, job_dir)
            # Moves, a tree removal and a rename: in a thread, not on the loop.
            await asyncio.to_thread(_settle)
            pulled = True

        # Register (or refresh) the in-memory job — same shape as
        # _recover_jobs_from_disk, so every edit endpoint works unchanged.
        json_files = glob.glob(os.path.join(job_dir, "*_metadata.json"))
        if not json_files:
            raise HTTPException(status_code=502, detail="Project metadata missing")
        with open(json_files[0], 'r') as f:
            data = json.load(f)
        # Older snapshots retain their assets for concurrent readers. The
        # current snapshot records removals so restoring it cannot resurrect
        # assets the editor deleted.
        for name in data.get("deleted_editor_assets", []):
            if isinstance(name, str) and re.fullmatch(r"(?:broll|music|endcard)_asset_[a-f0-9]{32}\.(?:mp4|m4a|png|json)", name):
                Path(job_dir, name).unlink(missing_ok=True)
        base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
        clips = data.get('shorts', [])
        # Upgrades can advance the served pointer without changing the frozen
        # metadata snapshot. Apply that pointer on restore, but preserve newer
        # local edits while their archive is still in flight.
        authoritative = pulled or (unchanged_restore and stamp.get("key") == proj.metadata_r2_key)
        served = {entry.get("index"): entry.get("server_file")
                  for entry in (proj.state or {}).get("clips", [])} if authoritative else {}
        changed = False
        for i, clip in enumerate(clips):
            name = served.get(i)
            if (isinstance(name, str) and name == os.path.basename(name)
                    and name.endswith(f"{base_name}_clip_{i + 1}.mp4")
                    and os.path.isfile(os.path.join(job_dir, name))):
                current_url = f"/videos/{job_id}/{name}"
                changed = changed or clip.get("video_url") != current_url
                clip["video_url"] = current_url
            if not clip.get('video_url'):
                clip['video_url'] = (
                    f"/videos/{job_id}/"
                    f"{_canonical_clip_file(job_dir, base_name, i)}")
        if changed:
            write_json_atomic(json_files[0], data)
        if authoritative:
            write_json_atomic(stamp_path, {"key": proj.metadata_r2_key,
                "sha256": hashlib.sha256(Path(json_files[0]).read_bytes()).hexdigest()})
        if any(watermarked.is_marked(c.get("server_file") or "")
               for c in (proj.state or {}).get("clips", [])):
            watermarked.mark_job(job_dir)
        elif authoritative and (proj.state or {}).get("clips"):
            watermarked.unmark_job(job_dir)
        clips, _missing = _clips_actually_rendered(job_id, job_dir, base_name, clips)
        jobs[job_id] = {
            'status': 'completed',
            'logs': _TimedLog(["♻️ Project restored from your library."]),
            'output_dir': job_dir,
            'user_id': user_id,
            'result': {'clips': clips, 'cost_analysis': data.get('cost_analysis'), **_result_notes(data)},
        }
    if pulled:
        print(f"♻️  Restored {job_id} from the library (working files were gone).")
    return pulled


async def _restore_for_public_path(job_id: str) -> bool:
    """Restorer for the /videos mount: a miss under /videos/<job_id>/ pulls
    the project back from R2 for its owner. It only runs once the mount's
    authorize hook has accepted the request (a signature, the owner's media
    token or credentials), so it grants nothing new; it stops a reopened
    project's players from 404ing while the API side is still restoring it.
    True means "look again".
    """
    if not BILLING_ENABLED or not _JOB_ID_RE.match(job_id or ""):
        return False
    from sqlalchemy import select
    from cloud.models import Project
    from cloud import database as cloud_db
    async with cloud_db.session() as s:
        proj = (await s.execute(
            select(Project).where(Project.job_id == job_id)
        )).scalar_one_or_none()
    if proj is None:
        return False
    try:
        await _restore_job_files(job_id, proj, str(proj.user_id))
    except HTTPException as e:
        print(f"⚠️  /videos restore of {job_id} failed: {e.detail}")
        return False
    except Exception as e:
        print(f"⚠️  /videos restore of {job_id} failed: {e}")
        return False
    return True


async def _ensure_job_files(job_id: str, request: Request) -> bool:
    """Make a completed job usable again after its working files vanished.

    OUTPUT_DIR is not durable — a container restart or redeploy wipes it — so
    endpoints that read a job's files would 404 on a project the user can still
    see in their library. Pull it back from R2 on demand (same path as the
    explicit /restore), so editing keeps working instead of dead-ending.

    Returns True when the job is available afterwards. A deletion lease or
    marker is reported before a caller can touch any project files.
    """
    if project_files.deleted(OUTPUT_DIR, job_id):
        raise HTTPException(status_code=404, detail="Project not found")
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    if job_id in jobs and glob.glob(os.path.join(job_dir, "*_metadata.json")):
        _lease_project_request(request, job_id)
        return True
    if not BILLING_ENABLED:
        return False
    try:
        await restore_project(job_id, request)
    except HTTPException:
        return False
    except Exception as e:
        print(f"⚠️  Auto-restore failed for {job_id}: {e}")
        return False
    _lease_project_request(request, job_id)
    return True


from editor import VideoEditor
import caption_controls
from subtitles import generate_srt, generate_ass, burn_subtitles, generate_srt_from_video, CAPTION_PRESETS
from hooks import add_hook_and_cta_to_video, add_hook_to_video, create_hook_image, HOOK_SIZE_SCALE
from translate import translate_video, get_supported_languages
from thumbnail import (analyze_video_for_titles, refine_titles, generate_thumbnail,
                       generate_youtube_description, extract_face_frames)

class EditRequest(BaseModel):
    job_id: str
    clip_index: int
    api_key: Optional[str] = None
    input_filename: Optional[str] = None

@app.post("/api/edit")
async def edit_clip(
    req: EditRequest,
    request: Request,
):
    # Cloud (paid) mode disables BYOK: ignore any body api_key so it can't skip
    # the entitlement gate or metering (mirrors resolve_gemini ignoring the
    # header). Self-host keeps BYOK — the body key wins there.
    body_key = None if BILLING_ENABLED else req.api_key
    final_api_key = body_key or await resolve_gemini(request)

    if not final_api_key:
        raise gemini_missing_error()

    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _edit_clip_locked(req, request, job, body_key, final_api_key)


async def _edit_clip_locked(req, request, job, body_key, final_api_key):
    if not isinstance(job.get('result'), dict) or 'clips' not in job['result']:
        raise HTTPException(status_code=400, detail="Job result not available")
    current_clip = next((clip for index, clip in enumerate(job['result']['clips'])
                         if clip.get('clip_index', index) == req.clip_index), None)
    if current_clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")

    # Meter the managed Gemini call so it can't be looped for free. Skip only for
    # genuine BYOK (self-host body key) — in cloud, body_key is always None.
    edit_minutes = await _ai_edit_minutes(request, req.job_id) if BILLING_ENABLED else 0
    reservation_id = None if body_key else await reserve_managed_action(
        request, edit_minutes, req.job_id, "edit")

    try:
        # Resolve Input Path: Prefer explict input_filename from frontend (chaining edits)
        if req.input_filename:
            # Security: just a file name, and one of this clip's own files
            safe_name = _clip_input_name(os.path.join(OUTPUT_DIR, req.job_id), req.clip_index,
                                         req.input_filename)
            input_path = os.path.join(OUTPUT_DIR, req.job_id, safe_name)
            filename = safe_name
        else:
            # Fallback to original clip
            filename = current_clip['video_url'].split('/')[-1]
            input_path = os.path.join(OUTPUT_DIR, req.job_id, filename)
        filename = _clip_edit_body(os.path.join(OUTPUT_DIR, req.job_id), filename)
        input_path = os.path.join(OUTPUT_DIR, req.job_id, filename)
        if not os.path.isfile(input_path) and clean_twin.available(os.path.dirname(input_path), filename):
            await asyncio.to_thread(clean_twin.materialize, os.path.dirname(input_path), filename)
        
        if not os.path.exists(input_path):
             raise HTTPException(status_code=404, detail="Video file not found")

        # Edit the clip WITHOUT its burned captions, then put them back on top —
        # otherwise the captions are baked into the edit and the next subtitle
        # pass stacks a second layer over them (see _reapply_captions).
        clean_name = await asyncio.to_thread(
            _strip_burned_captions, os.path.join(OUTPUT_DIR, req.job_id), filename)
        had_captions = clean_name != filename
        if had_captions:
            filename = clean_name
            input_path = os.path.join(OUTPUT_DIR, req.job_id, clean_name)

        # Define output path for edited video
        edited_filename = f"edited_{uuid.uuid4().hex[:12]}_{filename}"
        output_path = os.path.join(OUTPUT_DIR, req.job_id, edited_filename)
        
        # Run editing in a thread to avoid blocking main loop
        # Since VideoEditor uses blocking calls (subprocess, API wait)
        def run_edit():
            editor = VideoEditor(api_key=final_api_key)
            
            # SAFE FILE RENAMING STRATEGY (Avoid UnicodeEncodeError in Docker)
            # Create a safe ASCII filename in the same directory. Unique per
            # request: with one name per job, two clips of a job edited at the
            # same time copied over each other's input while it was being
            # uploaded, deleted it under the other, and moved each other's
            # result (a clip could end up with another clip's edit, or none).
            token = uuid.uuid4().hex[:8]
            safe_filename = f"temp_input_{req.job_id}_{token}.mp4"
            safe_input_path = os.path.join(OUTPUT_DIR, req.job_id, safe_filename)
            safe_output_path = os.path.join(
                OUTPUT_DIR, req.job_id, f"temp_output_{req.job_id}_{token}.mp4")
            
            # Copy original file to safe path
            # (Copy is safer than rename if something crashes, we keep original)
            shutil.copy(input_path, safe_input_path)
            vid_file = None
            
            try:
                # 1. Upload (using safe path)
                vid_file = editor.upload_video(safe_input_path)
                
                # 2. Get duration
                import cv2
                cap = cv2.VideoCapture(safe_input_path)
                try:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    duration = frame_count / fps if fps else 0
                finally:
                    cap.release()
                
                # Load transcript from metadata
                transcript = None
                try:
                    meta_files = glob.glob(os.path.join(OUTPUT_DIR, req.job_id, "*_metadata.json"))
                    if meta_files:
                        with open(meta_files[0], 'r') as f:
                            data = json.load(f)
                            transcript = data.get('transcript')
                except Exception as e:
                    print(f"⚠️ Could not load transcript for editing context: {e}")

                # 3. Get Plan (Filter String)
                # Zooms would crop burned-in captions/hooks off screen, so tell
                # the editor when the source already carries them. `filename` is
                # the original clip name (safe_input_path is an ASCII temp copy).
                has_captions = ("subtitled_" in filename) or ("hook_" in filename) or ("hooked_" in filename)
                filter_data = editor.get_ffmpeg_filter(vid_file, duration, fps=fps, width=width, height=height, transcript=transcript, has_captions=has_captions)
                
                # 4. Apply (safe output name first)
                editor.apply_edits(safe_input_path, safe_output_path, filter_data)
                
                # Move result to final destination (rename works even if dest name has unicode if filesystem supports it, 
                # but python might still struggle if locale is broken? No, os.rename usually handles it better than subprocess args)
                # Actually, output_path is defined above: f"edited_{filename}"
                # If filename has unicode, output_path has unicode.
                # Let's hope shutil.move / os.rename works.
                # No file is a failed edit, not a finished one: answering 200
                # here left the clip pointing at a video that was never
                # written, and every later action on it (post, download,
                # restyle) failed on a missing file.
                if not os.path.exists(safe_output_path) or os.path.getsize(safe_output_path) == 0:
                    raise RuntimeError("the edit produced no video")
                shutil.move(safe_output_path, output_path)

                return filter_data
            finally:
                # The upload is a full copy of the clip on the provider's
                # servers (kept 48 h unless deleted): drop it, whatever happened.
                editor.delete_uploaded(vid_file)
                # Cleanup the temp copies, whatever happened.
                for temp_path in (safe_input_path, safe_output_path):
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

        # Run in thread pool
        loop = asyncio.get_event_loop()
        plan = await loop.run_in_executor(_EDIT_POOL, run_edit)

        # Captions back on top, so the clip the user sees keeps them and the
        # clean edited file stays available for a later restyle.
        if had_captions:
            recap = await loop.run_in_executor(
                None, _reapply_captions, req.job_id, req.clip_index, output_path)
            if recap:
                edited_filename = os.path.basename(recap)

        edited_filename = await _apply_clip_bumpers(os.path.join(OUTPUT_DIR, req.job_id), edited_filename, current_clip)
        edited_filename = await _deliver(request, req.job_id, edited_filename)
        new_video_url = f"/videos/{req.job_id}/{edited_filename}"

        # Persist the new current file like /api/subtitle does: in-memory job
        # result + metadata.json, so reload/recovery/re-archive see this version.
        if (view_clip := _result_clip(job, req.clip_index)) is not None:
            view_clip['video_url'] = new_video_url
        try:
            meta_files = glob.glob(os.path.join(OUTPUT_DIR, req.job_id, "*_metadata.json"))
            if meta_files:
                with open(meta_files[0], 'r') as f:
                    meta = json.load(f)
                shorts = meta.get('shorts', [])
                if req.clip_index < len(shorts):
                    shorts[req.clip_index]['video_url'] = new_video_url
                    meta['shorts'] = shorts
                    write_json_atomic(meta_files[0], meta, indent=4)
        except Exception as e:
            print(f"⚠️ Failed to update metadata.json: {e}")

        _archive_clip_edit_bg(req.job_id, req.clip_index, edited_filename)

        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {
            "success": True,
            "new_video_url": new_video_url,
            "edit_plan": plan
        }

    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        # Its own refusals (a missing file, a quota or rate wall from a
        # helper) keep their status; they used to come back as 500s.
        if isinstance(e, HTTPException):
            raise
        print(f"❌ Edit Error: {e}")
        raise _failure(e, "The AI edit") from e

class CaptionWordIn(BaseModel):
    """One user-edited caption word, clip-relative ms — the same shape the
    /transcript endpoint hands the subtitle modal."""
    text: str = Field(max_length=500)
    startMs: int
    endMs: int


class CaptionVocabularyDraft(BaseModel):
    words: list[CaptionWordIn] = Field(max_length=2000)
    caption_overrides: list[dict] = Field(default_factory=list, max_length=caption_controls.MAX_OVERRIDES)


class SpeakerCaptionCue(BaseModel):
    startMs: StrictInt = Field(ge=0)
    endMs: StrictInt = Field(gt=0)


class CaptionSpeakerScan(BaseModel):
    cues: list[SpeakerCaptionCue] = Field(min_length=1, max_length=caption_controls.MAX_OVERRIDES)


_speaker_scan_slot = asyncio.Semaphore(1)


def _caption_word_records(words, duration):
    if len(words) > 2000:
        raise HTTPException(status_code=400, detail="Too many caption words (max 2000).")
    # Whisper's leading space keeps adjacent words separate in the renderer.
    limit = round(duration * 1000)
    return [{"word": " " + word.text.strip(), "start": word.startMs / 1000,
             "end": min(word.endMs, limit) / 1000}
            for word in words if word.text.strip() and 0 <= word.startMs < min(word.endMs, limit)]


class SubtitleRequest(BaseModel):
    job_id: str
    clip_index: int
    position: str = "bottom" # top, middle, bottom
    font_size: int = 16
    font_name: str = "Verdana"
    font_color: str = "#FFFFFF"
    border_color: str = "#000000"
    border_width: int = 2
    bg_color: str = "#000000"
    bg_opacity: float = 0.0
    style: str = "classic"  # classic (uniform color) or karaoke (word highlight)
    highlight_color: str = "#FFD700"
    effect: str = "none"  # none | glow | pop | box (karaoke only)
    base_opacity: float = 1.0  # opacity of non-active words (dimmed modern look)
    uppercase: bool = False
    reveal: bool = False  # karaoke: words appear as they are spoken
    shadow: int = 0  # karaoke: drop shadow depth, 0-6
    # Words per line, as a character budget (1 = one word at a time). None
    # keeps the generator's defaults, which is what old clients send.
    max_chars: Optional[int] = None
    max_duration: Optional[float] = None
    max_words: Optional[int] = Field(default=None, ge=1, le=12, strict=True)
    # Named look (subtitles.CAPTION_PRESETS); any field sent explicitly
    # alongside it overrides that field of the preset.
    preset: Optional[str] = None
    input_filename: Optional[str] = None
    # User-edited caption words. When present, the burn uses them VERBATIM
    # instead of regenerating from the stored transcript — without this, text
    # edits in the modal were silently discarded on the server render path.
    words: Optional[List[CaptionWordIn]] = None
    caption_overrides: Optional[List[dict]] = Field(default=None, max_length=caption_controls.MAX_OVERRIDES)
    caption_speakers: Optional[dict] = Field(default=None, max_length=len(caption_controls.SPEAKER_IDS))
    caption_language: Optional[str] = Field(default=None, pattern=r"^[a-z]{2,3}$")


async def _clip_caption_timeline(job_id, clip_index, request, *, include_saved_words=False):
    await _ensure_job_files(job_id, request)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    await _assert_job_owner(request, jobs[job_id])
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))

    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")

    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if not 0 <= clip_index < len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")

    clip = clips[clip_index]
    transcript = data.get('transcript') or {}
    saved_words = clip.get('caption_words') if include_saved_words else None
    if not transcript and not saved_words:
        raise HTTPException(status_code=400, detail="Transcript not found in metadata")

    # Recut clips are concatenations of source segments; remap the transcript
    # onto the clip timeline so every consumer keeps its flat start..end logic.
    recipe_segments = (clip.get('recipe') or {}).get('segments')
    if saved_words:
        duration = (recut.total_duration(recipe_segments) if recipe_segments
                    else clip.get('end', 0) - clip.get('start', 0))
        transcript = _words_transcript(saved_words, clip.get('caption_language') or transcript.get('language', 'en'))
        clip_start, clip_end = 0.0, duration
    elif recipe_segments:
        transcript = recut.virtual_transcript(transcript, recipe_segments)
        clip_start, clip_end = 0.0, recut.total_duration(recipe_segments)
    else:
        clip_start, clip_end = clip.get('start', 0), clip.get('end', 0)

    return transcript, clip_start, clip_end, clip


@app.post("/api/clip/{job_id}/{clip_index}/caption-vocabulary")
async def preview_caption_vocabulary(job_id: str, clip_index: int, body: CaptionVocabularyDraft, request: Request):
    if BILLING_ENABLED:
        raise HTTPException(404, "Local caption vocabulary is unavailable.")
    from local_store import require_local_admin

    require_local_admin(request)
    _, clip_start, clip_end, _ = await _clip_caption_timeline(job_id, clip_index, request, include_saved_words=True)
    duration = clip_end - clip_start
    records = _caption_word_records(body.words, duration)
    if len(records) != len(body.words) or any(word.endMs > round(duration * 1000) for word in body.words):
        raise HTTPException(400, "Give each word valid timing within this clip.")
    try:
        overrides = caption_controls.normalize_overrides(body.caption_overrides, duration)
    except caption_controls.CaptionControlError as exc:
        raise HTTPException(400, str(exc)) from exc
    boundaries = sorted({cue[key] / 1000 for cue in overrides for key in ("startMs", "endMs")})
    library = await asyncio.to_thread(local_caption_vocabulary.read, OUTPUT_DIR)
    index = caption_vocabulary.compile_rules(caption_vocabulary.Correction.model_validate(rule) for rule in library["rules"])
    corrected, matches = caption_vocabulary.correct_words(sorted(records, key=lambda word: word["start"]), index, boundaries)
    if len(corrected) > 2000:
        raise HTTPException(400, "These corrections would exceed this clip's limit of 2000 caption words.")
    captions = [{"text": word["word"].strip(), "startMs": round(word["start"] * 1000), "endMs": round(word["end"] * 1000)}
                for word in corrected]
    return {"captions": captions, "matches": [{**rule.model_dump(), "count": count} for rule, count in matches.items()]}


@app.post("/api/clip/{job_id}/{clip_index}/caption-speakers/suggest")
async def suggest_caption_speakers(job_id: str, clip_index: int, body: CaptionSpeakerScan, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    import speaker_captions

    if _speaker_scan_slot.locked():
        raise HTTPException(429, "A speaker scan is already running. Try again when it finishes.")
    async with _speaker_scan_slot, _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, _, _, clip, _, delivered = _local_clip_edit_context(job_id, clip_index, job)
        spans, _ = _clip_recipe_parts(clip)
        duration = recut.total_duration(spans)
        if not speaker_captions.MIN_SECONDS <= duration <= speaker_captions.MAX_SECONDS:
            return {"assignments": [], "message": "Speaker suggestions work on clips from 3 to 75 seconds."}
        if any(not cue.startMs < cue.endMs <= round(duration * 1000) for cue in body.cues):
            raise HTTPException(400, "Caption times must stay within this clip.")
        name = _clip_body_filename(delivered.name)
        original = _local_edit_file(directory, name)
        clean = await asyncio.to_thread(_strip_burned_captions, directory, name, False)
        clean = _strip_burned_hook(directory, clean)
        if (directory / clean).is_file():
            original = _local_edit_file(directory, clean)
        try:
            suggestions, message = await asyncio.to_thread(
                speaker_captions.analyze, str(original), duration, [cue.model_dump() for cue in body.cues])
        except (ImportError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
            print(f"⚠️ Caption speaker scan failed for {job_id}/{clip_index} ({type(exc).__name__}).")
            raise HTTPException(422, "Could not scan speakers in this clip. You can assign speakers by hand.") from exc
        return {"assignments": suggestions, "message": message}


@app.get("/api/clip/{job_id}/{clip_index}/transcript")
async def get_clip_transcript(job_id: str, clip_index: int, request: Request):
    """Return word-level captions for a specific clip, formatted for Remotion."""
    from subtitles import merge_continuation_words

    # ?format=srt|vtt downloads standard captions (grouped like the burned-in
    # text, same CAPTION_OFFSET_SECONDS nudge); default stays the Remotion JSON.
    fmt = (request.query_params.get("format") or "json").lower()
    saved = fmt == 'json' and request.query_params.get('original') != '1'
    transcript, clip_start, clip_end, clip = await _clip_caption_timeline(
        job_id, clip_index, request, include_saved_words=saved)
    if fmt in ("srt", "vtt"):
        from subtitles import clip_subtitle_text
        text = clip_subtitle_text(transcript, clip_start, clip_end, fmt=fmt)
        media = ("text/vtt; charset=utf-8" if fmt == "vtt"
                 else "application/x-subrip; charset=utf-8")
        filename = f"{job_id}_clip_{clip_index + 1:02d}.{fmt}"
        return Response(content=text, media_type=media,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    # Match the caption renderer's word boundaries, including old Whisper data.
    words = (word for segment in transcript.get('segments', []) for word in segment.get('words', []))
    captions = []
    for word in merge_continuation_words(words):
        if word['end'] <= clip_start or word['start'] >= clip_end:
            continue
        text = " ".join(str(word.get('word') or '').split())
        if text:
            captions.append({
                "text": text,
                "startMs": round(max(0, word['start'] - clip_start) * 1000),
                "endMs": round(max(0, min(word['end'], clip_end) - clip_start) * 1000),
            })

    duration_sec = clip_end - clip_start
    preview_url = None
    preview_has_hook = False
    view = _result_clip(jobs.get(job_id), clip_index) or {}
    delivered_url = clip.get('video_url') or view.get('video_url')
    if request.query_params.get('preview') == '1' and delivered_url:
        directory = os.path.join(OUTPUT_DIR, job_id)
        name = os.path.basename(delivered_url.split('?', 1)[0])
        try:
            body = await asyncio.to_thread(_clip_edit_body, directory, name)
            plain = await asyncio.to_thread(_strip_burned_captions, directory, body)
            if (os.path.isfile(os.path.join(directory, plain))
                    and not re.match(r'^subtitled_\d+_', watermarked.clean_name(plain))):
                preview = await _deliver(request, job_id, plain)
                preview_url = f"/videos/{job_id}/{preview}"
                preview_has_hook = bool(re.match(r'^(?:hooked_\d+_|hook_)', watermarked.clean_name(plain)))
        except (HTTPException, OSError, RuntimeError):
            pass

    response = {
        "captions": captions,
        "durationSec": duration_sec,
        "language": transcript.get('language', 'en'),
    }
    if saved and (clip.get('caption_language') or clip.get('caption_overrides')):
        response.update(captionLanguage=clip.get('caption_language'),
                        captionOverrides=clip.get('caption_overrides') or [])
    if saved and clip.get('caption_speakers'):
        response['captionSpeakers'] = clip['caption_speakers']
    if request.query_params.get('preview') == '1':
        response['previewUrl'] = preview_url
        if preview_has_hook:
            response['previewHasHook'] = True
    return response


def _clip_caption_blocks(transcript, clip_start, clip_end, clip):
    """The visible caption blocks of a saved cut and their text, grouped like
    the burned-in captions (the clip's caption style, overrides, speakers)."""
    import subtitles as _subs
    transcript = caption_controls.with_overrides(transcript, clip.get('caption_overrides'), clip.get('caption_speakers'))
    style = clip.get('caption_style') or {}
    defaults = _subs.AUTO_CAPTION_STYLE if not style else {"max_chars": 20, "max_duration": 2.0}
    max_chars = max(1, min(40, int(style.get("max_chars") or defaults["max_chars"])))
    max_duration = max(0.5, min(5.0, float(style.get("max_duration") or defaults["max_duration"])))
    blocks = _subs._collect_word_blocks(transcript, clip_start, clip_end, max_chars, max_duration,
                                        max_words=style.get("max_words"))
    return blocks, [" ".join(word['word'] for word in block) for block in blocks]


def _caption_srt(blocks, lines, duration, offset=0.0):
    import subtitles as _subs
    return "".join(
        _subs.format_srt_block(index, offset + block[0]['start'],
                               offset + min(duration, max(word['end'] for word in block)), text)
        for index, (block, text) in enumerate(zip(blocks, lines), 1))


@app.get("/api/clip/{job_id}/{clip_index}/captions")
async def export_clip_captions(job_id: str, clip_index: int, request: Request,
                               format: Literal["srt", "txt"] = "srt"):
    """Export visible caption text from the saved cut."""
    transcript, clip_start, clip_end, clip = await _clip_caption_timeline(
        job_id, clip_index, request, include_saved_words=True)
    blocks, lines = _clip_caption_blocks(transcript, clip_start, clip_end, clip)
    if not blocks:
        raise HTTPException(status_code=404, detail="This clip has no caption text.")

    if format == "txt":
        content, media_type = "\n".join(lines) + "\n", "text/plain"
    else:
        content = _caption_srt(blocks, lines, clip_end - clip_start, _intro_duration(clip.get("intro_id")))
        media_type = "application/x-subrip; charset=utf-8"
    filename = f"{job_id}_clip_{clip_index + 1:02d}.{format}"
    return Response(content=content, media_type=media_type, headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "private, no-store",
    })


PROJECT_EXPORT_WALL = "project_export_requires_plan"
_CANVAS_FOR_FORMAT = {"vertical": (1080, 1920), "square": (1080, 1080)}


def _probe_video(path):
    """``(width, height, fps, duration, has_audio)`` of a media file, or None."""
    try:
        data = export_quality.inspect(path)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    video = export_quality.video_track(data)
    width, height = export_quality.oriented_size(video)
    if width <= 0 or height <= 0:
        return None
    try:
        duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    has_audio = any(isinstance(st, dict) and st.get("codec_type") == "audio"
                    for st in data.get("streams") or [])
    return width, height, export_quality.frame_rate(video), duration, has_audio


@app.get("/api/clip/{job_id}/{clip_index}/project-export")
async def export_clip_project(job_id: str, clip_index: int, request: Request):
    """The clip as an editor's project: Premiere XML, FCPXML (Final Cut Pro,
    DaVinci Resolve), a CMX 3600 EDL and its captions as SRT, in one zip
    (nle_export.py). Built from the clip's source segments; the source itself
    is named, not included. Paid plans on the Cloud: the cut list rebuilds the
    clip without the free plan's mark."""
    import nle_export

    if BILLING_ENABLED:
        user = await _user_from_request(request)
        plan = getattr(user, "plan", None)
        if user is None or (plan in (None, "free") and not (plan is None and getattr(user, "entitled", False))):
            raise HTTPException(status_code=402, detail={
                "error": PROJECT_EXPORT_WALL,
                "message": "Exporting a clip to Premiere, Final Cut or DaVinci Resolve is part of the paid plans."})
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise HTTPException(status_code=404, detail="Job not found")
    await _ensure_job_files(job_id, request)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    clips = data.get('shorts', [])
    if not 0 <= clip_index < len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip = clips[clip_index]
    segments, _ = _clip_recipe_parts(clip)

    # The rendered clip gives the canvas (and the rate when the source is gone).
    current = os.path.basename((clip.get('video_url') or '').split('?', 1)[0])
    if not current:
        base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
        current = _canonical_clip_file(output_dir, base_name, clip_index)
    current = watermarked.clean_name(current)
    rendered = None
    for name in (current, watermarked.PREFIX + current):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            rendered = await asyncio.to_thread(_probe_video, path)
            if rendered:
                break
    canvas = (rendered[0], rendered[1]) if rendered else _CANVAS_FOR_FORMAT.get(data.get("output_format"))

    source_path = _locate_source(job_id)
    probed = await asyncio.to_thread(_probe_video, source_path) if source_path else None
    if probed:
        width, height, fps, duration, has_audio = probed
    else:
        archived = await _archived_source(job_id)
        profile = clip.get("export_resolution") if isinstance(clip.get("export_resolution"), dict) else {}
        width = int(profile.get("source_width") or 1920)
        height = int(profile.get("source_height") or 1080)
        fps = rendered[2] if rendered else None
        duration = float((archived or {}).get("duration") or 0) or max(float(s["end"]) for s in segments)
        has_audio = True
    if canvas is None:
        canvas = (width, height)
    source = nle_export.Source(
        name=os.path.basename(source_path) if source_path else f"{job_id}_source.mp4",
        duration=duration, width=width, height=height, fps=fps, has_audio=has_audio)

    srt = None
    try:
        transcript, clip_start, clip_end, _ = await _clip_caption_timeline(
            job_id, clip_index, request, include_saved_words=True)
        blocks, lines = _clip_caption_blocks(transcript, clip_start, clip_end, clip)
        if blocks:
            srt = _caption_srt(blocks, lines, clip_end - clip_start)
    except HTTPException:
        srt = None  # no transcript (a silent clip): the project needs none

    title = (clip.get('video_title_for_youtube_short') or clip.get('title')
             or f"Clip {clip_index + 1}")
    hook = clip.get('hook_text') or clip.get('viral_hook_text')
    try:
        filename, payload = await asyncio.to_thread(
            nle_export.build_archive, title, segments, source, canvas[0], canvas[1],
            srt_text=srt, hook_text=hook, probed=bool(probed))
    except nle_export.NleExportError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    plain = re.sub(r'[^A-Za-z0-9 ._-]', '_', filename)
    return Response(content=payload, media_type="application/zip", headers={
        "Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(filename)}",
        "Cache-Control": "private, no-store",
    })


async def _collections_job(job_id, request):
    """(job dir, clips, language) of a job the caller owns, for collections."""
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise HTTPException(status_code=404, detail="Job not found")
    await _ensure_job_files(job_id, request)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    return job, output_dir, data.get('shorts') or [], (data.get('transcript') or {}).get('language')


@app.get("/api/jobs/{job_id}/collections")
async def get_clip_collections(job_id: str, request: Request):
    """The saved grouping of this job's clips into collections, or null."""
    _, output_dir, clips, _ = await _collections_job(job_id, request)
    saved = await asyncio.to_thread(clip_collections.load, output_dir, len(clips))
    return {"collections": saved["collections"] if saved else None}


@app.post("/api/jobs/{job_id}/collections")
async def build_clip_collections(job_id: str, request: Request):
    """Group a finished job's clips into themed collections with one model
    call (clip_collections.py) and save the grouping with the job."""
    job, output_dir, clips, language = await _collections_job(job_id, request)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Wait for the job to finish before grouping its clips.")
    if len(clips) < clip_collections.MIN_CLIPS:
        raise HTTPException(status_code=400,
                            detail=f"Grouping needs at least {clip_collections.MIN_CLIPS} clips.")
    user = await require_managed_entitlement(request)
    _check_editor_rate(user.id if user else None, bucket="collections")
    local_model = not BILLING_ENABLED and llm_backend.active()
    api_key = None if local_model else await resolve_gemini(request)
    if not api_key and not local_model:
        raise gemini_missing_error()
    try:
        groups = await asyncio.to_thread(clip_collections.build, clips, api_key, language)
    except clip_collections.CollectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        print(f"⚠️ Collections for {job_id} failed: {type(exc).__name__}")
        raise HTTPException(status_code=502, detail="The model could not group these clips. Try again.") from exc
    saved = await asyncio.to_thread(clip_collections.save, output_dir, groups, len(clips))
    return {"collections": saved["collections"]}


@app.post("/api/clip/{job_id}/{clip_index}/translate-captions")
async def translate_clip_captions(job_id: str, clip_index: int, request: Request):
    """Translate caption text for an SRT download or a burn-ready word draft."""
    import translate as _translate
    import subtitles as _subs

    try:
        body = await request.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Translation options must be a JSON object.")
    target = str(body.get("target_lang") or body.get("lang") or "").strip().lower()
    if target not in _translate.SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400,
                            detail="Unsupported target_lang; see translate.SUPPORTED_LANGUAGES")

    fmt = body.get("format", "srt")
    if fmt not in ("srt", "json"):
        raise HTTPException(status_code=400, detail="Caption translation format must be srt or json.")
    user = await require_managed_entitlement(request)
    _check_editor_rate(user.id if user else None, bucket="caption-translation")
    local_model = not BILLING_ENABLED and llm_backend.active()
    api_key = None if local_model else await resolve_gemini(request)
    if not api_key and not local_model:
        raise gemini_missing_error()

    transcript, clip_start, clip_end, clip = await _clip_caption_timeline(job_id, clip_index, request)

    if body.get("words") is not None:
        words = body['words']
        if not isinstance(words, list) or len(words) > 2000:
            raise HTTPException(status_code=400, detail="Enter up to 2000 valid caption words.")
        try:
            records = _caption_word_records([CaptionWordIn.model_validate(w) for w in words], clip_end - clip_start)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Enter valid caption words and timings.") from exc
        if records:
            transcript = _words_transcript(records, transcript.get('language', 'en'))
            clip_start, clip_end = 0.0, clip_end - clip_start
    if clip.get('caption_speakers'):
        transcript = caption_controls.with_overrides(transcript, clip.get('caption_overrides'), clip['caption_speakers'])
    blocks = _subs._collect_word_blocks(transcript, clip_start, clip_end, apply_offset=fmt == "srt")
    lines = [" ".join(w['word'] for w in block).strip() for block in blocks]
    if not lines:
        raise HTTPException(status_code=400, detail="This clip has no caption text")

    def _call_model(prompt):
        from google import genai
        client = genai.Client(api_key=api_key)
        model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
        resp = client.models.generate_content(model=model, contents=prompt)
        return getattr(resp, "text", "") or ""

    def translate_batches():
        language = _translate.SUPPORTED_LANGUAGES[target]
        result = []
        for start in range(0, len(lines), 64):
            batch = lines[start:start + 64]
            result.extend(_translate.translate_caption_lines_local(batch, language) if local_model else
                          _translate.translate_caption_lines(batch, language, _call_model))
        return result

    try:
        translated = await asyncio.to_thread(translate_batches)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="The caption translation provider did not complete the request.") from exc
    if fmt == "json":
        return {"captions": caption_controls.translated_words(blocks, translated), "language": target}

    intro_offset = _intro_duration(clip.get("intro_id"))
    duration = clip_end - clip_start
    srt = "".join(
        _subs.format_srt_block(i, intro_offset + block[0]['start'],
                              intro_offset + min(duration, block[-1]['end']), text)
        for i, (block, text) in enumerate(zip(blocks, translated), 1))
    filename = f"{job_id}_clip_{clip_index + 1:02d}.{target}.srt"
    return Response(content=srt, media_type="application/x-subrip; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# --- Clip editor: EDL + re-render ---

# The editor ships the WHOLE source transcript, not a window around the clip:
# the point of the source track is extending a cut into material the clip never
# covered, and you cannot pick a new in-point from words you were not sent.
# Cost is about 7 KB of JSON per minute of speech, fetched once per editor open.


def _retained_clip_span(output_dir, clip):
    if BILLING_ENABLED:
        return None
    span = clip.get("source_span")
    if not isinstance(span, dict):
        return None
    ident, start, end = span.get("id"), span.get("offset"), span.get("end")
    if (type(ident) is not int or not 1 <= ident <= candidate_review.MAX_REVIEW_CLIPS
            or type(start) not in (float, int) or type(end) not in (float, int)
            or not math.isfinite(start) or not math.isfinite(end) or not -0.1 <= start < end):
        return None
    path = livestream.original_file(output_dir, ident)
    return (str(path), start, end) if path.is_file() else None


def _span_segments(segments, span):
    if not span:
        return segments
    _, start, end = span
    if not recut.within_range(segments, start, end):
        raise HTTPException(
            status_code=409, detail="The edit extends beyond the retained source range.")
    return [{"start": max(0.0, s["start"] - start), "end": s["end"] - start} for s in segments]


def _saved_export_size(clip, output_format):
    profile = clip.get("export_resolution")
    if not isinstance(profile, dict):
        return None
    source_size = (profile.get("source_width"), profile.get("source_height"))
    if profile.get("preset") == "source" and not all(type(edge) is int and edge >= 2 for edge in source_size):
        return None
    return export_quality.resolution_size(profile.get("preset"), output_format, source_size)


async def _check_edited_export(directory, filename, duration, format_name, source, *, required, clip):
    output_size = _saved_export_size(clip, format_name)
    fps = ((clip.get("quality") or {}).get("video") or {}).get("fps")
    expected_fps = fps if type(fps) in (float, int) and fps >= 48 else None
    if not (required or output_size or expected_fps) and os.environ.get("HIGHLIGHT_VALIDATE_EXPORTS") != "1":
        return None

    def check():
        expect_audio = bool(source) and export_quality.has_audio(source)
        return export_quality.validate(os.path.join(directory, filename), expected_duration=duration,
                                       output_format=format_name, audio_expected=expect_audio,
                                       expected_size=output_size, expected_fps=expected_fps)

    assessment = await asyncio.to_thread(check)
    if not assessment["valid"]:
        raise HTTPException(status_code=422, detail=" ".join(assessment["issues"]))
    return assessment


def _source_duration_seconds(path):
    """Probe a video's duration; None when it can't be read."""
    cap = None
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        # OpenCV reports -1/-1 for files it can't read — a naive truthiness
        # check would turn that into a phantom 1.0s duration.
        if fps > 0 and frames > 0:
            return round(frames / fps, 3)
    except Exception:
        pass
    finally:
        if cap is not None:
            cap.release()
    return None


def _clip_recipe_parts(clip):
    """(segments, canonical_range) for a clip — synthesized from the flat
    start/end for clips that were never recut."""
    recipe = clip.get('recipe') or {}
    fallback = {"start": float(clip.get('start', 0) or 0),
                "end": float(clip.get('end', 0) or 0)}
    segments = recipe.get('segments') or [dict(fallback)]
    canonical_range = recipe.get('canonical_range') or dict(fallback)
    return segments, canonical_range


def _canonical_framing(data):
    return ('sports' if data.get('framing_method') == 'sports'
            and data.get('output_format') != 'horizontal' else 'auto')


def _clip_framing(clip, data):
    return (clip.get('recipe') or {}).get('framing') or _canonical_framing(data)


def _clip_framing_method(data, framing):
    method = data.get('framing_method', 'legacy')
    return 'auto' if method == 'sports' and framing == 'auto' else method


def _broll_asset_view(job_id, asset):
    video, _ = broll.asset_files(OUTPUT_DIR, asset["id"])
    return {**asset, "url": f"/videos/{job_id}/{video.name}"}


async def _broll_job(request, job_id, clip_index):
    await require_managed_entitlement(request)
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    await _ensure_job_files(job_id, request)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Wait for the job to finish before adding B-roll.")
    _check_editor_rate(await _owner_id(request))
    directory = Path(OUTPUT_DIR, job_id)
    meta = next(directory.glob("*_metadata.json"), None)
    if meta is None:
        raise HTTPException(status_code=404, detail="Clip metadata not found")
    clips = json.loads(meta.read_text()).get("shorts", [])
    if not 0 <= clip_index < len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    return job, directory


from media_library_routes import build_router as build_media_library_router

app.include_router(build_media_library_router(
    _broll_job, lambda job_id: _rerender_locks.setdefault(job_id, asyncio.Lock()), lambda: BILLING_ENABLED))


@app.post("/api/clip/{job_id}/{clip_index}/broll/assets", status_code=201)
async def upload_broll_asset(job_id: str, clip_index: int, request: Request, file: UploadFile = File(...)):
    job, directory = await _broll_job(request, job_id, clip_index)
    if not broll.input_format(file.filename):
        raise HTTPException(status_code=400, detail="Upload a video in MP4, MOV, or WebM format.")
    if (file.size or 0) > broll.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="B-roll video exceeds 40 MB.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        if len(broll.assets(directory)) >= broll.MAX_ASSETS:
            raise HTTPException(status_code=409, detail="This job has reached its B-roll asset limit.")
        raw = directory / f"temp_broll_upload_{uuid.uuid4().hex}"
        size = 0
        try:
            with raw.open("xb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > broll.MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="B-roll video exceeds 40 MB.")
                    await asyncio.to_thread(handle.write, chunk)
            asset = await asyncio.to_thread(broll.prepare_asset, raw, file.filename, directory)
        except broll.BrollError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            raw.unlink(missing_ok=True)

        owner = job.get("user_id")
        if BILLING_ENABLED and owner and cloud.settings.r2_configured:
            from cloud import storage as cloud_storage
            paths = broll.asset_files(directory, asset["id"])
            keys = [cloud_storage.job_key(owner, job_id, path.name) for path in paths]
            try:
                for path, key in zip(paths, keys):
                    await asyncio.to_thread(cloud_storage.upload_file, str(path), key)
            except Exception as exc:
                for path, key in zip(paths, keys):
                    path.unlink(missing_ok=True)
                    with suppress(Exception):
                        await asyncio.to_thread(cloud_storage.delete_key, key)
                raise HTTPException(status_code=502, detail="Could not save the B-roll asset. Try uploading it again.") from exc
        return _broll_asset_view(job_id, asset)


@app.get("/api/clip/{job_id}/{clip_index}/stock/videos")
async def search_stock_videos(job_id: str, clip_index: int, request: Request, query: str, page: int = 1):
    await _broll_job(request, job_id, clip_index)
    if not 1 <= len(query.strip()) <= 120 or not 1 <= page <= 100:
        raise HTTPException(status_code=400, detail="Enter a stock search of 1–120 characters and a valid page.")
    if not stock_media.configured():
        return {"configured": False, "videos": []}
    try:
        result = await asyncio.to_thread(stock_media.search, query.strip(), page)
        return {"configured": True, **result}
    except stock_media.StockMediaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class StockVideoImport(BaseModel):
    video_id: int = Field(gt=0, strict=True)


@app.post("/api/clip/{job_id}/{clip_index}/stock/videos", status_code=201)
async def import_stock_video(job_id: str, clip_index: int, req: StockVideoImport, request: Request):
    job, directory = await _broll_job(request, job_id, clip_index)
    if not stock_media.configured():
        raise HTTPException(status_code=503, detail="Stock import needs a configured Pexels API key.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        if len(broll.assets(directory)) >= broll.MAX_ASSETS:
            raise HTTPException(status_code=409, detail="This job has reached its B-roll asset limit.")
        raw = directory / f"temp_stock_{uuid.uuid4().hex}.mp4"
        try:
            video = await asyncio.to_thread(stock_media.download, req.video_id, raw)
            asset = await asyncio.to_thread(broll.prepare_asset, raw, f"Pexels {req.video_id}.mp4", directory)
        except (stock_media.StockMediaError, broll.BrollError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            raw.unlink(missing_ok=True)
        paths = broll.asset_files(directory, asset["id"])
        asset["attribution"] = {"provider": "Pexels", "creator": video["creator"], "source_url": video["source_url"],
                                "license_url": "https://www.pexels.com/license/"}
        write_json_atomic(paths[1], asset)
        if BILLING_ENABLED and job.get("user_id") and cloud.settings.r2_configured:
            from cloud import storage as cloud_storage
            keys = [cloud_storage.job_key(job["user_id"], job_id, path.name) for path in paths]
            try:
                for path, key in zip(paths, keys):
                    await asyncio.to_thread(cloud_storage.upload_file, str(path), key)
            except Exception as exc:
                for path, key in zip(paths, keys):
                    path.unlink(missing_ok=True)
                    with suppress(Exception):
                        await asyncio.to_thread(cloud_storage.delete_key, key)
                raise HTTPException(status_code=502, detail="Could not save the stock asset. Try again.") from exc
        return _broll_asset_view(job_id, asset)


@app.post("/api/clip/{job_id}/{clip_index}/music/assets", status_code=201)
async def upload_music_asset(job_id: str, clip_index: int, request: Request, file: UploadFile = File(...)):
    job, directory = await _broll_job(request, job_id, clip_index)
    if Path(file.filename or "").suffix.lower() not in music.FORMATS:
        raise HTTPException(status_code=400, detail="Choose MP3, WAV, M4A, Ogg, or FLAC music.")
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        if len(music.assets(directory)) >= 20:
            raise HTTPException(status_code=409, detail="This project has reached its music asset limit.")
        raw = directory / f"temp_music_upload_{uuid.uuid4().hex}"
        size = 0
        try:
            with raw.open("xb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > music.MAX_BYTES:
                        raise HTTPException(status_code=413, detail="Choose music up to 40 MB.")
                    await asyncio.to_thread(handle.write, chunk)
            asset = await asyncio.to_thread(music.prepare, raw, file.filename, directory)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            raw.unlink(missing_ok=True)
        owner = job.get("user_id")
        if BILLING_ENABLED and owner and cloud.settings.r2_configured:
            from cloud import storage as cloud_storage
            paths = music.asset_paths(directory, asset["id"])
            keys = [cloud_storage.job_key(owner, job_id, path.name) for path in paths]
            try:
                for path, key in zip(paths, keys):
                    await asyncio.to_thread(cloud_storage.upload_file, str(path), key)
            except Exception as exc:
                for path, key in zip(paths, keys):
                    path.unlink(missing_ok=True)
                    with suppress(Exception):
                        await asyncio.to_thread(cloud_storage.delete_key, key)
                raise HTTPException(status_code=502, detail="Could not save the music. Try uploading it again.") from exc
        return _music_asset_view(job_id, asset)


def _endcard_asset_view(job_id, asset):
    image, _ = endcard.asset_files(OUTPUT_DIR, asset["id"])
    return {**asset, "url": f"/videos/{job_id}/{image.name}"}


@app.post("/api/clip/{job_id}/{clip_index}/endcard/assets", status_code=201)
async def upload_endcard_asset(job_id: str, clip_index: int, request: Request, file: UploadFile = File(...)):
    job, directory = await _broll_job(request, job_id, clip_index)
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        if len(endcard.assets(directory)) >= endcard.MAX_ASSETS:
            raise HTTPException(status_code=409, detail="This project has reached its end-card image limit.")
        raw = directory / f"temp_endcard_upload_{uuid.uuid4().hex}"
        size = 0
        try:
            with raw.open("xb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > endcard.MAX_ASSET_BYTES:
                        raise HTTPException(status_code=413, detail="Choose an end-card image up to 10 MB.")
                    await asyncio.to_thread(handle.write, chunk)
            asset = await asyncio.to_thread(endcard.prepare_asset, raw, file.filename, directory)
        except endcard.EndCardError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            raw.unlink(missing_ok=True)

        owner = job.get("user_id")
        if BILLING_ENABLED and owner and cloud.settings.r2_configured:
            from cloud import storage as cloud_storage
            paths = endcard.asset_files(directory, asset["id"])
            keys = [cloud_storage.job_key(owner, job_id, path.name) for path in paths]
            try:
                for path, key in zip(paths, keys):
                    await asyncio.to_thread(cloud_storage.upload_file, str(path), key)
            except Exception as exc:
                for path, key in zip(paths, keys):
                    path.unlink(missing_ok=True)
                    with suppress(Exception):
                        await asyncio.to_thread(cloud_storage.delete_key, key)
                raise HTTPException(status_code=502, detail="Could not save the end-card image.") from exc
        return _endcard_asset_view(job_id, asset)


def _music_asset_view(job_id, asset):
    path, _ = music.asset_paths(OUTPUT_DIR, asset["id"])
    return {**asset, "url": f"/videos/{job_id}/{path.name}"}


def _music_layer(config, directory):
    if not config:
        return ()
    try:
        # Possibly read back from metadata: checked values only (music.settings).
        config = music.settings(config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"This clip's music settings are not valid: {e}") from e
    asset = music.assets(directory).get(config["asset_id"])
    if asset is None or config["offset"] >= asset["duration"]:
        raise HTTPException(status_code=400, detail="Choose available music and an in-point within the track.")
    return (functools.partial(music.render, config=config),)


def _cue_picture_layers(cues, segments, directory):
    if cue_effects.missing_audio_assets(cues, directory):
        raise HTTPException(status_code=400, detail="Choose available audio for the uploaded sound cues.")
    placed = cue_effects.placements(cues, segments)
    return (functools.partial(cue_effects.render, placed=placed),) if placed else ()


@app.get("/api/clip-cues/sounds/{kind}")
async def get_clip_cue_sound(kind: str):
    """Preview one of the editor's built-in sounds."""
    import sfx
    path = await asyncio.to_thread(sfx.path, kind)
    if path is None:
        raise HTTPException(status_code=404, detail="Sound effect not available")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "public, max-age=3600"})


@app.delete("/api/clip/{job_id}/{clip_index}/assets/{kind}/{asset_id}")
async def delete_editor_asset(job_id: str, clip_index: int, kind: Literal["broll", "music", "endcard"],
                              asset_id: str, request: Request):
    job, directory = await _broll_job(request, job_id, clip_index)
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        module, asset_paths = {
            "broll": (broll, broll.asset_files), "music": (music, music.asset_paths),
            "endcard": (endcard, endcard.asset_files),
        }[kind]
        if asset_id not in module.assets(directory):
            raise HTTPException(status_code=404, detail="Asset not found")
        meta = next(directory.glob("*_metadata.json"))
        data = json.loads(meta.read_text())
        clips = data.get("shorts", [])
        for clip in clips:
            references = (clip.get(kind) or []) if kind == "broll" else [clip.get(kind) or {}]
            if kind == "music":
                references.extend(cue for cue in cue_effects.normalize(clip.get("cue_effects"))
                                  if cue["kind"] == cue_effects.CUSTOM_SOUND)
            used_as_bottom_video = kind == "broll" and clip.get("bottom_video_asset_id") == asset_id
            if used_as_bottom_video or any(item.get("asset_id") == asset_id for item in references):
                raise HTTPException(status_code=409, detail="Remove this asset from saved clips before deleting it.")
        paths = asset_paths(directory, asset_id)
        data["deleted_editor_assets"] = sorted(set(data.get("deleted_editor_assets", [])) | {path.name for path in paths})
        write_json_atomic(meta, data, indent=2)
        _archive_metadata_edit_bg(job_id, data)
        for path in paths:
            path.unlink(missing_ok=True)
    return {"deleted": True}


def _broll_picture_layers(layers, directory, segments):
    try:
        saved = broll.normalize_layers(layers, broll.assets(directory)) if layers else []
    except broll.BrollError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    active = list(broll.active_layers(saved, segments))
    return saved, (functools.partial(broll.render, layers=active),) if active else ()


def _bottom_video_layer(asset_id, directory):
    if asset_id is None:
        return ()
    if asset_id not in broll.assets(directory):
        raise HTTPException(status_code=400, detail="Choose an available video for the bottom panel.")
    return (functools.partial(broll.render_bottom_video, asset_id=asset_id),)


@app.get("/api/clip/{job_id}/{clip_index}/edl")
async def get_clip_edl(job_id: str, clip_index: int, request: Request):
    """The clip's editable recipe: which source segments it was cut from, the
    word timeline around them, and whether the source is still available for
    cuts outside the original range."""
    await _ensure_job_files(job_id, request)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    await _assert_job_owner(request, job)

    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if clip_index < 0 or clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip = clips[clip_index]

    segments, canonical_range = _clip_recipe_parts(clip)
    transcript = data.get('transcript') or {}
    words = recut.transcript_words(transcript)

    source_path = _locate_source(job_id)
    source_duration = (await asyncio.to_thread(_source_duration_seconds, source_path)) if source_path else None
    # Not on the server but archived in R2: still available, played from
    # there by /api/source and fetched back by the endpoints that cut from it.
    archived = None if source_path else await _archived_source(job_id)
    if archived is not None:
        source_duration = archived.get("duration")
    span = _retained_clip_span(output_dir, clip)
    duration_estimated = source_duration is None
    if duration_estimated:
        # Best remaining scale for the source track: the last spoken word or
        # the furthest point any recipe touches.
        candidates = [canonical_range['end']] + [s['end'] for s in segments]
        if words:
            candidates.append(words[-1]['e'])
        source_duration = round(max(candidates), 3)

    words_out = [
        {"w": w["w"], "s": round(w["s"], 3), "e": round(w["e"], 3)}
        for w in words
    ]

    current_file = os.path.basename((clip.get('video_url') or '').split('?', 1)[0])
    if not current_file:
        base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
        current_file = _canonical_clip_file(output_dir, base_name, clip_index)

    total = recut.total_duration(segments)
    return {
        "job_id": job_id,
        "clip_index": clip_index,
        "title": clip.get('video_title_for_youtube_short') or '',
        "segments": segments,
        "framing": _clip_framing(clip, data),
        "canonical_range": canonical_range,
        "duration": total,
        "current_file": current_file,
        "broll": clip.get("broll") or [],
        "broll_assets": [_broll_asset_view(job_id, asset) for asset in broll.assets(output_dir).values()],
        "broll_max_layers": broll.MAX_LAYERS,
        "bottom_video_asset_id": clip.get("bottom_video_asset_id"),
        "color_filter": clip.get("color_filter", "original"),
        "color_filters": [{"id": key, "label": item[0]} for key, item in video_looks.LOOKS.items()],
        "music": clip.get("music"),
        "music_assets": [_music_asset_view(job_id, asset) for asset in music.assets(output_dir).values()],
        "cue_effects": cue_effects.normalize(clip.get("cue_effects")),
        "cue_effects_catalog": cue_effects.catalog(),
        "cue_max_effects": cue_effects.MAX_CUES,
        "intro_id": clip.get("intro_id"),
        "intro_duration": _intro_duration(clip.get("intro_id")),
        "endcard": clip.get("endcard"),
        "endcard_assets": [_endcard_asset_view(job_id, asset) for asset in endcard.assets(output_dir).values()],
        "has_captions": bool(re.match(r'^subtitled_\d+_', _clip_body_filename(current_file))),
        "speech_cleanup": (not BILLING_ENABLED and job.get("status") == "completed"),
        "contextual_broll": (not BILLING_ENABLED and job.get("status") == "completed"),
        "contextual_graphics": (not BILLING_ENABLED and job.get("status") == "completed"),
        "graphics": clip.get("graphics") or [],
        **(_local_clip_edit_actions(output_dir, clip_index, clip, current_file) if not BILLING_ENABLED else {}),
        "words": words_out,
        "source": {
            "available": bool(source_path or archived),
            "url": _signed_source_url(job_id) if (source_path or archived) else None,
            "duration": source_duration,
            "duration_estimated": duration_estimated,
            "retained_range": {"start": span[1], "end": span[2]} if span else None,
        },
        "limits": {
            "max_segments": recut.MAX_SEGMENTS,
            "min_segment_seconds": recut.MIN_SEGMENT_SECONDS,
            "max_total_seconds": recut.MAX_TOTAL_SECONDS,
        },
        "rerender_minutes": _cloud_config.EDITOR_ACTION_MINUTES if BILLING_ENABLED else 0,
    }


class RerenderSegment(BaseModel):
    start: float
    end: float


BrollAssetId = Annotated[str, Field(pattern=f"^{broll.ASSET_ID}$")]


class BrollPlacement(BaseModel):
    asset_id: BrollAssetId
    start: float = Field(ge=0, le=recut.MAX_TOTAL_SECONDS, allow_inf_nan=False)
    duration: float = Field(ge=broll.MIN_LAYER_SECONDS, le=broll.MAX_ASSET_SECONDS, allow_inf_nan=False)
    offset: float = Field(default=0, ge=0, le=broll.MAX_ASSET_SECONDS, allow_inf_nan=False)
    source_time: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class MusicSettings(BaseModel):
    asset_id: str = Field(pattern=f"^{music.ID}$")
    volume: float = Field(default=0.15, ge=0, le=1, allow_inf_nan=False)
    offset: float = Field(default=0, ge=0, le=music.MAX_SECONDS, allow_inf_nan=False)
    ducking: bool = True


class ClipCue(BaseModel):
    kind: cue_effects.CueKind
    asset_id: Optional[BrollAssetId] = None
    source_time: float = Field(ge=0, allow_inf_nan=False)
    duration: float = Field(ge=cue_effects.MIN_SECONDS, le=cue_effects.MAX_SECONDS, allow_inf_nan=False)
    volume: float = Field(default=cue_effects.DEFAULT_VOLUME, ge=0, le=1, allow_inf_nan=False)


class EndCardSettings(BaseModel):
    text: str = Field(default="Follow for more", max_length=96)
    handle: str = Field(default="", max_length=40)
    duration: Literal[1, 2, 3] = 2
    sound: Literal["silent", "chime"] = "chime"
    asset_id: Optional[str] = Field(default=None, pattern=f"^{endcard.ASSET_ID}$")


class RerenderRequest(BaseModel):
    job_id: str
    clip_index: int
    segments: List[RerenderSegment]
    snap_to_words: bool = False
    reapply_captions: bool = True
    # None = inherit the recipe's framing (so plain trims keep the look);
    # 'auto' resets to the classifier; 'full'/'track' force a layout.
    framing: Optional[str] = None
    broll: Optional[List[BrollPlacement]] = Field(default=None, max_length=broll.MAX_LAYERS)
    bottom_video_asset_id: Optional[BrollAssetId] = None
    color_filter: Optional[Literal["original", "vivid", "warm", "cool", "cinematic", "monochrome"]] = None
    music: Optional[MusicSettings] = None
    cue_effects: Optional[List[ClipCue]] = Field(default=None, max_length=cue_effects.MAX_CUES)
    intro_id: Optional[str] = Field(default=None, max_length=40)
    endcard: Optional[EndCardSettings] = None


# Manual framing -> reframe-engine strategy. 'full' shows the whole source
# frame (WIDE: no side-cropping, blurred filler bands); 'track' forces the
# subject-tracking crop. Anything non-auto needs the retained source video.
_FRAMING_STRATEGIES = {
    "auto": None, "full": "WIDE", "track": "TRACK", "gameplay": "GAMEPLAY", "sports": "SPORTS",
}


# One lock per job (same pattern as _restore_locks): rerenders on the same job
# share metadata.json and the canonical files, so they must not interleave.
_rerender_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

# Scene-listing builds write stable preview/thumbnail names per job; serialize
# them so overlapping editor opens don't tear each other's files.
_scenes_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


@app.post("/api/clip/rerender")
async def rerender_clip(req: RerenderRequest, request: Request):
    """Re-render a clip from an edited EDL (the clip editor's save button).

    Two paths, chosen automatically:
    - FAST: every segment stays inside the range the canonical clip was cut
      from → recut straight from the already-reframed canonical file. No ML,
      no source needed.
    - SOURCE: a segment reaches outside → recut from the retained source and
      re-reframe with the same engine the pipeline used. 409 when the source
      already aged out.
    """
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)

    # Serialize rerenders per job: concurrent saves (easy for an MCP agent to
    # produce) would otherwise race on the shared metadata.json
    # read-modify-write below, with the last writer silently reverting the
    # other clip's recipe/video_url.
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _rerender_locked(req, request, job)


async def _rerender_locked(req: RerenderRequest, request: Request, job):
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if req.clip_index < 0 or req.clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip = clips[req.clip_index]
    repairing = (clip.get("quality") or {}).get("valid") is False
    transcript = data.get('transcript') or {}

    base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
    clean_name = f"{base_name}_clip_{req.clip_index + 1}.mp4"
    canonical_path = os.path.join(output_dir, clean_name)

    previous_segments, canonical_range = _clip_recipe_parts(clip)
    span = _retained_clip_span(output_dir, clip)
    source_path = span[0] if span else _locate_source(req.job_id)
    source_duration = span[2] if span else (await asyncio.to_thread(_source_duration_seconds, source_path)) if source_path else None
    # Archived in R2 (paid plan) counts as available, but is only downloaded
    # below once the edit really needs it: a trim inside the range stays on
    # the fast path and never pulls the source back.
    archived = None if source_path else await _archived_source(req.job_id)
    if archived is not None:
        source_duration = archived.get("duration")

    framing = req.framing or _clip_framing(clip, data)
    if framing not in _FRAMING_STRATEGIES:
        raise HTTPException(status_code=400,
                            detail=f"framing must be one of: {', '.join(_FRAMING_STRATEGIES)}")
    if framing == 'sports' and data.get('output_format') == 'horizontal':
        raise HTTPException(status_code=400, detail="Sports framing needs vertical or square output.")
    force_strategy = _FRAMING_STRATEGIES[framing]
    panel_layout = None
    if clip.get("panel_layout") and framing == _clip_framing(clip, data):
        try:
            panel_layout = portable_layout.Layout.model_validate(clip["panel_layout"])
        except ValueError as exc:
            raise HTTPException(409, "Open Reframe and apply a valid panel layout before editing this clip.") from exc

    try:
        segments = recut.normalize_segments(
            [{"start": s.start, "end": s.end} for s in req.segments],
            source_duration, allowed_short_segments=previous_segments)
        if req.snap_to_words:
            snap_bound = source_duration or max(s['end'] for s in segments)
            segments = recut.snap_segments(segments, transcript, snap_bound)
            if not source_path and archived is None:
                # Snapping trails into silence and may nudge a boundary past
                # the canonical range; without a source the fast path is the
                # only path, so clamp back instead of failing with a 409.
                segments = [
                    {"start": round(max(s['start'], canonical_range['start']), 3),
                     "end": round(min(s['end'], canonical_range['end']), 3)}
                    for s in segments]
            # Re-validate after snapping/clamping: a segment fully outside the
            # canonical range clamps to an inverted (end < start) window, and
            # snapping can stretch the total past the cap. Without this it
            # reaches ffmpeg and dies as a 500 instead of a clean 400.
            segments = recut.normalize_segments(segments, source_duration,
                                                allowed_short_segments=previous_segments)
    except recut.RecutError as e:
        raise HTTPException(status_code=400, detail=str(e))

    same_cut = segments == previous_segments
    requested_layers = [layer.model_dump() for layer in req.broll] if req.broll is not None else clip.get("broll")
    broll_layers, picture_layers = _broll_picture_layers(requested_layers, output_dir, segments)
    color_filter = req.color_filter or clip.get("color_filter", "original")
    if color_filter != "original":
        picture_layers = (functools.partial(video_looks.render, look=color_filter), *picture_layers)
    bottom_video_changed = "bottom_video_asset_id" in req.model_fields_set
    bottom_video_asset_id = req.bottom_video_asset_id if bottom_video_changed else clip.get("bottom_video_asset_id")
    picture_layers = (*picture_layers, *_bottom_video_layer(bottom_video_asset_id, output_dir))
    music_config = (req.music.model_dump() if req.music else None) if "music" in req.model_fields_set else clip.get("music")
    picture_layers = (*picture_layers, *_music_layer(music_config, output_dir))
    if any(cue.kind == cue_effects.CUSTOM_SOUND and cue.asset_id is None for cue in req.cue_effects or ()):
        raise HTTPException(status_code=400, detail="Each uploaded sound cue needs an audio asset.")
    requested_cues = [cue.model_dump() for cue in req.cue_effects] if req.cue_effects is not None else clip.get("cue_effects")
    saved_cues = cue_effects.normalize(requested_cues)
    picture_layers = (*picture_layers, *_cue_picture_layers(saved_cues, segments, output_dir))
    graphics = contextual_graphics.for_cut(clip.get('graphics') or [], previous_segments, segments)
    if graphics:
        picture_layers = (*picture_layers, functools.partial(contextual_graphics.render, graphics=graphics))
    intro_changed = "intro_id" in req.model_fields_set
    intro_id = req.intro_id if intro_changed else clip.get("intro_id")
    intro_duration = _intro_duration(intro_id)
    endcard_changed = "endcard" in req.model_fields_set
    endcard_config = (req.endcard.model_dump() if req.endcard else None) if endcard_changed else clip.get("endcard")
    if campaigns.is_layer(clip.get("endcard")):
        # The sponsor's watermark and ending are not the editor's to remove.
        endcard_config = clip["endcard"]
    if endcard_config and endcard_config.get("asset_id") and endcard_config["asset_id"] not in endcard.assets(output_dir):
        raise HTTPException(status_code=400, detail="Choose an available end-card image.")
    overrides = None
    editing_layers = (req.broll is not None or req.color_filter is not None or bottom_video_changed
                      or req.cue_effects is not None
                      or "music" in req.model_fields_set or intro_changed or endcard_changed)
    if editing_layers and same_cut and framing == _clip_framing(clip, data):
        overrides = {int(key): value for key, value in (clip.get("crop_overrides") or {}).items()
                     if str(key).isdigit()} or None

    # The gameplay canonical may already contain a teaser and reordered cuts.
    # Map the requested source EDL onto that file's own clock before reusing it.
    viral = clip.get("viral_edit") or {}
    canonical_segments = viral.get("segments")
    if not canonical_segments and (viral.get("teaser") or viral.get("cuts")):
        canonical_segments = recut.legacy_canonical_segments(canonical_range, viral)
        # Older initial renders kept the map only in the recipe. Once a recut
        # replaced that recipe it is ambiguous; use the source in that case.
        served_body = _clip_body_filename(os.path.basename(clip.get("video_url") or ""))
        try:
            legacy_duration = float(viral.get("duration") or 0)
        except (TypeError, ValueError):
            legacy_duration = 0
        if not canonical_segments and "recut_" not in served_body and abs(recut.total_duration(previous_segments) - legacy_duration) < 0.05:
            canonical_segments = previous_segments
    elif not canonical_segments:
        canonical_segments = [canonical_range]
    canonical_cut = recut.remap_canonical_segments(segments, canonical_segments) if canonical_segments else None
    if not viral:
        canonical_cut = (recut.rebase_segments(segments, canonical_range['start'], canonical_range['end'])
                         if recut.within_range(segments, canonical_range['start'], canonical_range['end']) else None)

    # A trim can reuse the canonical file when its baked framing matches.
    canonical_framing = _canonical_framing(data)
    fast = (framing == canonical_framing
            and not overrides
            and panel_layout is None
            and os.path.exists(canonical_path)
            and canonical_cut is not None)
    if not fast and not source_path and archived is not None:
        source_path = await _locate_or_fetch_source(req.job_id)
    if not fast and not source_path:
        raise HTTPException(
            status_code=409,
            detail=("The retained source video is needed to render this framing."
                    if panel_layout or framing != canonical_framing else
                    "The source video is no longer on the server, so segments "
                    "must stay within the original clip range."))

    render_source, render_segments = source_path, _span_segments(segments, span) if not fast else segments
    if not fast and not span:
        light = _light_edit_source(req.job_id, data, segments)
        if light is not None:
            render_source, render_segments = light

    total = recut.total_duration(segments)
    rerender_minutes = _cloud_config.EDITOR_ACTION_MINUTES if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(
        request, rerender_minutes, req.job_id, "rerender")

    keep_source_captions = force_strategy == "GAMEPLAY" and (
        data.get("source_subtitle_band") or (clip.get("assessment") or {}).get("source_captions"))
    caption_words, caption_overrides = clip.get("caption_words"), clip.get("caption_overrides")
    caption_language = clip.get("caption_language")
    if not same_cut and (caption_words or caption_overrides):
        # A trim or reorder within the existing cut can keep its clip-relative
        # text and positions. New source material needs a fresh caption draft.
        caption_cut = recut.remap_canonical_segments(segments, previous_segments) or []
        caption_words, caption_overrides = caption_controls.recut_caption_state(
            caption_words, caption_overrides, caption_cut)
        if not caption_words:
            caption_language = None
    v_transcript = (recut.virtual_transcript(transcript, segments)
                    if req.reapply_captions and not keep_source_captions else None)
    if v_transcript is not None and caption_words:
        v_transcript = _words_transcript(caption_words, caption_language or transcript.get("language", "en"))
    if v_transcript is not None:
        v_transcript = caption_controls.with_overrides(v_transcript, caption_overrides, clip.get('caption_speakers'))
    text_overlay = _recut_text_overlay(clip, data)

    def run_recut():
        if fast:
            return recut.perform_recut(
                input_path=canonical_path,
                segments=canonical_cut,
                output_dir=output_dir, clean_name=clean_name,
                reframe=False, captions_transcript=v_transcript,
                captioner=_recut_captioner(clip), text_overlay=text_overlay, picture_layers=picture_layers)
        return recut.perform_recut(
            input_path=render_source, segments=render_segments,
            output_dir=output_dir, clean_name=clean_name,
            reframe=True, output_format=data.get('output_format', 'auto'),
            output_size=_saved_export_size(clip, data.get('output_format', 'auto')),
            force_strategy=force_strategy,
            crop_overrides=overrides,
            panel_layout=panel_layout,
            captions_transcript=v_transcript,
            captioner=_recut_captioner(clip),
            text_overlay=text_overlay,
            framing_method=_clip_framing_method(data, framing),
            # Trim the source's own subtitles only when ours go back on.
            subtitle_band=(data.get('source_subtitle_band')
                           if v_transcript else None), picture_layers=picture_layers)

    try:
        loop = asyncio.get_event_loop()
        served_name, _clean_recut_name = await loop.run_in_executor(_EDIT_POOL, run_recut)
        served_name = await _apply_clip_bumpers(output_dir, served_name, {"intro_id": intro_id, "endcard": endcard_config})
        export_duration = total + intro_duration + (endcard_config["duration"] if endcard_config else 0)
        qa = await _check_edited_export(
            output_dir, served_name, export_duration, data.get("output_format", "auto"),
            canonical_path if fast else source_path, required=bool(span) or repairing or panel_layout is not None,
            clip=clip)
        served_name = await _deliver(request, req.job_id, served_name)

        new_video_url = f"/videos/{req.job_id}/{served_name}"
        new_recipe = {"v": 1, "segments": segments,
                      "canonical_range": canonical_range}
        if framing != 'auto' or canonical_framing == 'sports':
            new_recipe["framing"] = framing
        # Covering range, deliberately not segments[0]/segments[-1]: segments
        # may legally be out of source order, and downstream consumers only
        # need a sane positive window (the recipe is the real timeline).
        new_start = min(s['start'] for s in segments)
        new_end = max(s['end'] for s in segments)

        updates = {'video_url': new_video_url, 'start': new_start,
                   'end': new_end, 'recipe': new_recipe,
                   'color_filter': color_filter,
                   'music': music_config,
                   'cue_effects': saved_cues,
                   'intro_id': intro_id,
                   'intro_duration': intro_duration,
                   'endcard': endcard_config,
                   'bottom_video_asset_id': bottom_video_asset_id,
                   # The stacked stretches of THIS render (empty on the fast
                   # path, which never reframes): captions follow them.
                   'layout_ranges': layout_ranges.read(
                       os.path.join(output_dir, _clean_recut_name))}
        if viral and canonical_segments and not viral.get("segments"):
            updates["viral_edit"] = {**viral, "segments": [dict(segment) for segment in canonical_segments]}
        # Per-scene manual framing is keyed by scene indices of a specific cut;
        # this render neither applied it nor can it survive a changed cut, so
        # clear it rather than let /scenes serve stale overrides against the
        # wrong shots (re-frame after trimming to re-apply by hand).
        if clip.get('crop_overrides') and not overrides:
            updates['crop_overrides'] = None
        if not same_cut:
            (job.get('scene_counts') or {}).pop(req.clip_index, None)  # new shots
        if clip.get("panel_layout") and panel_layout is None:
            updates["panel_layout"] = None
        if not same_cut and any(clip.get(key) for key in ('caption_words', 'caption_overrides', 'caption_language')):
            updates.update(caption_words=caption_words or None, caption_overrides=caption_overrides or None,
                           caption_language=caption_language if caption_words else None)
        if req.broll is not None or clip.get('broll'):
            updates['broll'] = broll_layers
        if 'graphics' in clip:
            updates['graphics'] = graphics
        if qa:
            updates["quality"] = qa
        updates.update(_leaves_pro_mode(clip))
        clip.update(updates)
        data['shorts'] = clips
        write_json_atomic(json_files[0], data, indent=2)
        mem_clips = (job.get('result') or {}).get('clips') or []
        for index, view_clip in enumerate(mem_clips):
            if view_clip.get("clip_index", index) == req.clip_index:
                view_clip.update(updates)
                break

        if repairing and qa and not BILLING_ENABLED:
            job.setdefault("ready_files", {})[req.clip_index] = served_name
            rendered, _ = _clips_actually_rendered(req.job_id, output_dir, base_name, clips)
            job["result"] = {**(job.get("result") or {}), "clips": rendered,
                             "validation_issues": _validation_issues(clips)}
            job["status"] = "completed"
        _archive_clip_edit_bg(req.job_id, req.clip_index, served_name)
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {
            "success": True,
            "new_video_url": new_video_url,
            "recipe": new_recipe,
            "framing": framing,
            "start": new_start,
            "end": new_end,
            "duration": total,
            "export_duration": export_duration,
            "has_captions": bool(re.match(r"^subtitled_\d+_", _clip_body_filename(served_name))),
            "broll": broll_layers,
            "graphics": graphics,
            "bottom_video_asset_id": bottom_video_asset_id,
            "color_filter": color_filter,
            "music": music_config,
            "cue_effects": saved_cues,
            "intro_id": intro_id,
            "intro_duration": intro_duration,
            "endcard": endcard_config,
            "render_path": "fast" if fast else "source",
            "mode": "normal",
            "burned_hook": clip.get('auto_hook'),
        }
    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(e, HTTPException):
            raise
        print(f"❌ Rerender Error: {e}")
        raise _failure(e, "Re-rendering the clip") from e


class SpeechCleanupApply(BaseModel):
    plan: str = Field(pattern=r"^[a-f0-9]{32}$")
    selected: list[StrictInt] = Field(min_length=1, max_length=recut.MAX_SEGMENTS)


class UndoLocalClipEdit(BaseModel):
    current_file: str = Field(min_length=1, max_length=255)


async def _local_clip_editor_job(request, job_id):
    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(404, "Project not found.")
    from local_store import require_local_admin
    require_local_admin(request)
    if not await _ensure_job_files(job_id, request):
        raise HTTPException(404, "Project not found.")
    job = jobs[job_id]
    await _assert_job_owner(request, job)
    if job.get("status") != "completed":
        raise HTTPException(409, "Wait for the clip to finish rendering before editing it.")
    return job


def _local_edit_file(directory, name):
    if not isinstance(name, str) or os.path.basename(name) != name or not media_auth.is_servable(name):
        raise HTTPException(409, "The saved clip file is unavailable.")
    path = Path(directory, name)
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise HTTPException(409, "The saved clip file is unavailable.")
    return path


def _local_clip_edit_context(job_id, index, job):
    directory = Path(OUTPUT_DIR, job_id)
    metadata = next(directory.glob("*_metadata.json"), None)
    if metadata is None or metadata.is_symlink():
        raise HTTPException(404, "Clip metadata not found.")
    data = json.loads(metadata.read_text())
    if not 0 <= index < len(data.get("shorts", [])):
        raise HTTPException(404, "Clip not found.")
    clip = data["shorts"][index]
    base = metadata.name.removesuffix("_metadata.json")
    saved = os.path.basename(str(clip.get("video_url") or "").split("?", 1)[0])
    delivered = _local_edit_file(directory, saved or _served_clip_file(job, directory, base, clip, index))
    return directory, metadata, data, clip, base, delivered


def _local_clip_revision(delivered, clip):
    stat = delivered.stat()
    return hashlib.sha256(json.dumps([delivered.name, stat.st_size, stat.st_mtime_ns, clip],
                                    sort_keys=True).encode()).hexdigest()


def _local_clip_checkpoint(directory, index, clip, current, feature):
    marker = clip.get(feature)
    if not isinstance(marker, dict) or marker.get("file") != current:
        return None
    ident = marker.get("id")
    if not isinstance(ident, str) or not re.fullmatch(r"[a-f0-9]{32}", ident):
        return None
    path = Path(directory, f".{feature.replace('_', '-')}-undo-{index}-{ident}.json")
    return path if not path.is_symlink() and path.is_file() else None


def _local_clip_edit_actions(directory, index, clip, current):
    return {f"can_undo_{feature}": _local_clip_checkpoint(directory, index, clip, current, feature) is not None
            for feature in ("speech_cleanup", "contextual_broll", "contextual_graphics")}


def _local_clip_edit_response(directory, index, data, clip, delivered):
    segments, canonical = _clip_recipe_parts(clip)
    duration = recut.total_duration(segments)
    intro_duration = _intro_duration(clip.get("intro_id"))
    return {"new_video_url": clip["video_url"], "start": clip["start"], "end": clip["end"],
            "recipe": clip.get("recipe") or {"v": 1, "segments": segments, "canonical_range": canonical},
            "framing": _clip_framing(clip, data), "duration": duration,
            "export_duration": duration + intro_duration + (clip.get("endcard") or {}).get("duration", 0),
            "has_captions": bool(re.match(r"^subtitled_\d+_", _clip_body_filename(delivered))),
            "broll": clip.get("broll") or [], "graphics": clip.get("graphics") or [],
            "color_filter": clip.get("color_filter", "original"),
            "music": clip.get("music"), "cue_effects": cue_effects.normalize(clip.get("cue_effects")),
            "bottom_video_asset_id": clip.get("bottom_video_asset_id"), "intro_id": clip.get("intro_id"),
            "intro_duration": intro_duration, "endcard": clip.get("endcard"),
            "mode": clip.get("mode") or "normal", "burned_hook": clip.get("auto_hook"),
            **_local_clip_edit_actions(directory, index, clip, delivered)}


def _save_local_clip_edit(metadata, data, index, clip, job):
    data["shorts"][index] = clip
    write_json_atomic(metadata, data, indent=2)
    result = _result_clip(job, index)
    if result is not None:
        result.clear()
        result.update(clip, clip_index=index)


async def _local_clip_edit_base(directory, delivered, clip, data):
    body = _local_edit_file(directory, _clip_body_filename(delivered.name))
    had_captions = bool(re.match(r"^subtitled_\d+_", body.name))
    uncaptioned = await asyncio.to_thread(_strip_burned_captions, directory, body.name, False)
    clean = _local_edit_file(directory, _strip_burned_hook(directory, uncaptioned))
    if had_captions and clean == body:
        raise HTTPException(409, "The editable caption layer for this clip is unavailable.")
    title = _recut_text_overlay(clip, data) if clean.name != uncaptioned else None
    if clean.name != uncaptioned and title is None:
        # A legacy hook can still be kept as pixels when its style is missing.
        base = await asyncio.to_thread(_strip_burned_captions, directory, body.name)
        clean = _local_edit_file(directory, base)
    return clean, had_captions, title


async def _local_clip_edit_bumpers(directory, staging, filename, clip):
    asset_id = (clip.get("endcard") or {}).get("asset_id")
    artwork = None
    if asset_id:
        asset, _ = endcard.asset_files(directory, asset_id)
        artwork = asset.name
        os.link(_local_edit_file(directory, artwork), Path(staging, artwork))
    finished = await _apply_clip_bumpers(staging, filename, clip)
    return finished, artwork


def _publish_local_clip_edit(staging, directory, metadata, data, index, job, original, delivered, updated,
                             finished, feature, artwork):
    ident = uuid.uuid4().hex
    checkpoint = directory / f".{feature.replace('_', '-')}-undo-{index}-{ident}.json"
    before = {**original, "video_url": f"/videos/{directory.name}/{delivered.name}"}
    updated.update(video_url=f"/videos/{directory.name}/{finished}", **{feature: {"id": ident, "file": finished}})
    published = []
    try:
        write_json_atomic(checkpoint, before)
        for artifact in Path(staging).iterdir():
            if artifact.is_file() and artifact.name != artwork:
                target = directory / artifact.name
                os.link(artifact, target)
                published.append(target)
        _save_local_clip_edit(metadata, data, index, updated, job)
    except BaseException:
        for path in [checkpoint, *published]:
            with suppress(OSError):
                path.unlink()
        raise


async def _undo_local_clip_edit(job_id, index, request, current, feature, label):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, metadata, data, clip, _, delivered = _local_clip_edit_context(job_id, index, job)
        checkpoint = _local_clip_checkpoint(directory, index, clip, delivered.name, feature)
        if delivered.name != current or checkpoint is None:
            raise HTTPException(409, f"The current clip has no {label} to undo.")
        try:
            original = json.loads(checkpoint.read_text())
            if not isinstance(original, dict):
                raise ValueError
            previous = _local_edit_file(directory, str(original.get("video_url") or "").rsplit("/", 1)[-1])
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "The previous export is unavailable.") from exc
        _save_local_clip_edit(metadata, data, index, original, job)
        return _local_clip_edit_response(directory, index, data, original, previous.name)


class ClipCheckRequest(BaseModel):
    caption: Optional[str] = Field(default=None, max_length=5000)


@app.post("/api/clip/{job_id}/{clip_index}/qa")
async def check_clip(job_id: str, clip_index: int, req: ClipCheckRequest, request: Request):
    """Check the clip's current file again: after an edit, or with the
    caption the user is about to post."""
    import clip_qa
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, metadata, data, clip, _, delivered = _local_clip_edit_context(job_id, clip_index, job)
        ending = (clip.get("endcard") or {}).get("duration", 0)
        intro = _intro_duration(clip.get("intro_id"))
        total = await asyncio.to_thread(_media_duration_seconds, str(delivered))
        options = data.get("generation") or {}
        caption = req.caption if req.caption is not None else clip.get("video_description_for_tiktok")
        body = _local_edit_file(directory, endcard.body_name(delivered.name)) if clip.get("campaign") else None
        try:
            report = await asyncio.to_thread(
                clip_qa.check, delivered, output_format=data.get("output_format", "auto"),
                body_seconds=max(0.0, total - ending - intro), intro_seconds=intro,
                limits=tuple(options.get("limits") or (None, None)),
                expected_size=_saved_export_size(clip, data.get("output_format", "auto")),
                campaign=clip.get("campaign"), body=body, caption=caption, rights=options.get("rights"), clip=clip)
        except campaigns.CampaignError as exc:
            raise HTTPException(409, str(exc)) from exc
        updated = {**clip, "qa": report}
        updated["tiers"] = clip_qa.tiers(updated)
        if req.caption is not None:
            updated.update(video_description_for_tiktok=caption, video_description_for_instagram=caption)
        _save_local_clip_edit(metadata, data, clip_index, updated, job)
        return {"qa": report, "tiers": updated["tiers"]}


def _replacing_clip(job):
    """The 0-based index of the clip a running replacement re-renders, or None."""
    cmd = job.get('cmd') or []
    if job.get('status') in ('completed', 'failed', 'cancelled') or "--replace-clip" not in cmd:
        return None
    at = cmd.index("--replace-clip") + 1
    return int(cmd[at]) - 1 if at < len(cmd) and str(cmd[at]).isdigit() else None


def _refuse_while_replacing(job, clip_index):
    """Refuse an edit that the job's own run would undo.

    The clip being replaced: the replacement (or, if it fails, its clean-up)
    rewrites it. Any clip of a job still being made: main.py writes the whole
    metadata again when it ends, so an edit made meanwhile was answered
    "success", charged, and then lost (``/api/clip/mode`` already refused it).
    A replacement leaves the job's other clips editable: its metadata write
    merges only its own clip (regenerate.merge)."""
    if clip_index is not None and _replacing_clip(job) == clip_index:
        raise HTTPException(status_code=409, detail="This clip is being replaced. Edit it once that is finished.")
    if _job_still_writing(job):
        raise HTTPException(status_code=409, detail="This video is still being processed. "
                                                    "Edit its clips once all of them are ready.")


def _job_still_writing(job) -> bool:
    """Whether the job's main.py may still rewrite its metadata."""
    if not isinstance(job, dict) or "--replace-clip" in (job.get('cmd') or []):
        return False
    return job.get('status') in ('queued', 'processing')


def _replacement_env(job, job_id, key):
    """The job process environment for replacing one of ``job_id``'s clips:
    the settings the job was made with (its ``.generation.json``, read back
    as data and held to the same option list as any job), or None."""
    try:
        with open(os.path.join(OUTPUT_DIR, job_id, _GENERATION_FILE)) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return None, None
    options = saved.get("generation_options") if isinstance(saved, dict) else None
    if not isinstance(options, dict):
        return None, None
    options = {name: value for name, value in options.items()
               if name in _GENERATION_ENV and isinstance(value, str) and _local_option(name, value)}
    env = child_env()
    env.update(options)
    key = key or (job.get("env") or {}).get("GEMINI_API_KEY")
    if key:
        env["GEMINI_API_KEY"] = key
    return env, options


@app.post("/api/clip/{job_id}/{clip_index}/replace", status_code=202)
async def replace_clip(job_id: str, clip_index: int, request: Request):
    """Swap one clip of a finished automatic job for the next moment the job
    found that holds up (regenerate.py): no new watch of the footage, one
    check per moment tried, and only that clip is rendered again. When none
    holds up the clip stays and the job says why."""
    job = await _local_clip_editor_job(request, job_id)
    if _draining or _stopping:
        raise HTTPException(503, "The server is restarting. Try again shortly.")
    key = await resolve_gemini(request)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        if job.get("status") != "completed":
            raise HTTPException(409, "Wait for the clips to finish rendering.")
        directory = os.path.join(OUTPUT_DIR, job_id)
        metadata = next(iter(glob.glob(os.path.join(directory, "*_metadata.json"))), None)
        try:
            with open(metadata) as f:
                data = json.load(f)
        except (TypeError, OSError, ValueError):
            raise HTTPException(404, "Project not found.") from None
        clips = data.get("shorts") if isinstance(data.get("shorts"), list) else []
        if not 0 <= clip_index < len(clips):
            raise HTTPException(404, "Clip not found")
        if not visual_framing.gameplay_like(data.get("framing_method")):
            raise HTTPException(409, "Only clips chosen by watching gameplay can be replaced.")
        if not data.get("reserve"):
            raise HTTPException(409, "This video has no other moment left to use.")
        source = _locate_source(job_id)
        if not source or os.path.basename(source) != data.get("source_video"):
            raise HTTPException(409, "The source video is no longer on this computer.")
        env, options = _replacement_env(job, job_id, key)
        if env is None:
            raise HTTPException(409, "This job was made before clips could be replaced.")
        fmt = data.get("output_format") if data.get("output_format") in ("auto", "vertical", "square", "horizontal") else "auto"
        cmd = [sys.executable, "-u", "main.py", "-i", source, "-o", directory, "--format", fmt,
               "--framing-method", visual_framing.resolve(data.get("framing_method")),
               "--replace-clip", str(clip_index + 1)]
        submitted_at = _arrival_now()
        _write_resume_manifest(job_id, cmd, 2, job.get("user_id"), None, False,
                               submitted_at=submitted_at, generation_options=options)
        used_key = env.get("GEMINI_API_KEY")
        if not BILLING_ENABLED and used_key and used_key != os.environ.get("GEMINI_API_KEY"):
            await asyncio.to_thread(_keep_resume_key, job_id, used_key)
        # The other clips stay on the page while this one is made again.
        base = os.path.basename(metadata)[:-len("_metadata.json")]
        ready = {i: (job.get("ready_files") or {}).get(i) or _canonical_clip_file(directory, base, i)
                 for i in range(len(clips)) if i != clip_index}
        job.update(status="queued", cmd=cmd, env=env, output_dir=directory, submitted_at=submitted_at,
                   ready_files=ready)
        job["logs"].append(f"Queued a replacement for clip {clip_index + 1}.")
        jobs[job_id] = job
        _enqueue_job(job_id, 2)
        return {"job_id": job_id, "status": "queued", "clip": clip_index + 1}


@app.post("/api/clip/{job_id}/{clip_index}/speech-cleanup")
async def analyze_speech_cleanup(job_id: str, clip_index: int, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, _, data, clip, _, delivered = _local_clip_edit_context(job_id, clip_index, job)
        segments, _ = _clip_recipe_parts(clip)
        try:
            segments = recut.normalize_segments(segments, allowed_short_segments=segments)
        except recut.RecutError as exc:
            raise HTTPException(422, str(exc)) from exc
        duration = recut.total_duration(segments)
        transcript = data.get("transcript") or {}
        if not any(segment.get("words") for segment in transcript.get("segments", [])):
            return {"suggestions": [], "message": "This clip needs a timed transcript for speech cleanup."}
        if len(segments) >= recut.MAX_SEGMENTS:
            return {"suggestions": [], "message": "This clip already uses all available cut segments."}
        body = _local_edit_file(directory, _clip_body_filename(delivered.name))
        if not await asyncio.to_thread(export_quality.has_audio, body):
            return {"suggestions": [], "message": "This clip has no readable audio track."}
        plan_path = directory / f".speech-cleanup-plan-{clip_index}.json"
        key = _local_clip_revision(delivered, clip)
        try:
            plan = json.loads(plan_path.read_text()) if not plan_path.is_symlink() else None
        except (OSError, ValueError):
            plan = None
        if not isinstance(plan, dict) or plan.get("key") != key:
            try:
                quiet = await asyncio.to_thread(speech_cleanup.silence_windows, body, duration)
            except (OSError, subprocess.SubprocessError) as exc:
                raise HTTPException(422, "Could not scan the saved clip audio.") from exc
            cuts = speech_cleanup.suggestions(segments, transcript, quiet)
            plan = {"key": key, "plan": uuid.uuid4().hex, "suggestions": cuts}
            write_json_atomic(plan_path, plan)
        return {"plan": plan["plan"], "suggestions": plan["suggestions"], "duration": duration,
                "intro_duration": _intro_duration(clip.get("intro_id"))}


@app.post("/api/clip/{job_id}/{clip_index}/speech-cleanup/apply")
async def apply_speech_cleanup(job_id: str, clip_index: int, req: SpeechCleanupApply, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, metadata, data, clip, base, delivered = _local_clip_edit_context(job_id, clip_index, job)
        plan_path = directory / f".speech-cleanup-plan-{clip_index}.json"
        try:
            plan = json.loads(plan_path.read_text()) if not plan_path.is_symlink() else {}
        except (OSError, ValueError):
            plan = {}
        if (not isinstance(plan, dict) or plan.get("plan") != req.plan
                or plan.get("key") != _local_clip_revision(delivered, clip)):
            raise HTTPException(409, "The clip changed. Review its cleanup suggestions again.")
        cuts = [cut for cut in plan["suggestions"] if cut["id"] in req.selected]
        if len(cuts) != len(req.selected):
            raise HTTPException(400, "Choose distinct cuts from the current suggestions.")
        segments, canonical = _clip_recipe_parts(clip)
        kept_source, kept_body = speech_cleanup.timelines(segments, cuts)
        clean, had_captions, text_layer = await _local_clip_edit_base(directory, delivered, clip, data)
        words, overrides = caption_controls.recut_caption_state(
            clip.get("caption_words"), clip.get("caption_overrides"), kept_body)
        language = clip.get("caption_language") if words else None
        transcript = None
        if had_captions:
            original = data.get("transcript") or {}
            transcript = (_words_transcript(words, language or original.get("language", "en")) if words
                          else recut.virtual_transcript(original, kept_source))
            transcript = caption_controls.with_overrides(transcript, overrides, clip.get('caption_speakers'))
        layout = clip.get("layout_ranges") or layout_ranges.read(clean)
        try:
            with tempfile.TemporaryDirectory(prefix=".speech-cleanup-", dir=directory, ignore_cleanup_errors=True) as staging:
                finished, raw = await asyncio.to_thread(
                    recut.perform_recut, input_path=str(clean), segments=kept_body,
                    output_dir=staging, clean_name=f"{base}_clip_{clip_index + 1}.mp4",
                    captions_transcript=transcript, captioner=_recut_captioner(clip), text_overlay=text_layer,
                    input_layout=layout, normalize_audio=False)
                if had_captions and not finished.startswith("subtitled_"):
                    raise HTTPException(422, "Could not rebuild the clip captions. The saved clip is still available.")
                finished, artwork = await _local_clip_edit_bumpers(directory, staging, finished, clip)
                runtime = (recut.total_duration(kept_source) + _intro_duration(clip.get("intro_id"))
                           + (clip.get("endcard") or {}).get("duration", 0))
                quality = await _check_edited_export(staging, finished, runtime, data.get("output_format", "auto"),
                                                     clean, required=True, clip=clip)
                recipe = {**(clip.get("recipe") or {}), "v": 1, "segments": kept_source, "canonical_range": canonical}
                updated = {**clip, **_leaves_pro_mode(clip),
                           "start": min(s["start"] for s in kept_source), "end": max(s["end"] for s in kept_source),
                           "recipe": recipe, "quality": quality, "crop_overrides": None,
                           "caption_words": words or None, "caption_overrides": overrides or None,
                           "caption_language": language, "layout_ranges": layout_ranges.read(Path(staging, raw))}
                if clip.get('graphics'):
                    updated['graphics'] = contextual_graphics.retime(clip['graphics'], kept_body)
                _publish_local_clip_edit(staging, directory, metadata, data, clip_index, job, clip, delivered,
                                         updated, finished, "speech_cleanup", artwork)
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            print(f"Speech cleanup could not render {job_id}/{clip_index}: {type(exc).__name__}")
            raise HTTPException(422, "Could not render speech cleanup. The saved clip is still available.") from exc
        return _local_clip_edit_response(directory, clip_index, data, updated, finished)


@app.post("/api/clip/{job_id}/{clip_index}/speech-cleanup/undo")
async def undo_speech_cleanup(job_id: str, clip_index: int, req: UndoLocalClipEdit, request: Request):
    return await _undo_local_clip_edit(job_id, clip_index, request, req.current_file, "speech_cleanup", "speech cleanup")


class BrollDescription(BaseModel):
    description: str = Field(max_length=160)


class ContextualBrollApply(BaseModel):
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    asset_id: BrollAssetId
    start: float = Field(ge=0, le=recut.MAX_TOTAL_SECONDS, allow_inf_nan=False)
    duration: float = Field(ge=broll_context.MIN_SECONDS, le=broll_context.MAX_SECONDS, allow_inf_nan=False)


@app.put("/api/clip/{job_id}/{clip_index}/broll/assets/{asset_id}/description")
async def describe_broll_asset(job_id: str, clip_index: int, asset_id: str,
                               req: BrollDescription, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    try:
        description = moment_search.normalize_query(req.description)
    except ValueError as exc:
        raise HTTPException(400, "Enter a plain-text description.") from exc
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, *_ = _local_clip_edit_context(job_id, clip_index, job)
        asset = broll.assets(directory).get(asset_id)
        if asset is None:
            raise HTTPException(404, "B-roll asset not found.")
        _, manifest = broll.asset_files(directory, asset_id)
        record = json.loads(manifest.read_text())
        if description:
            record["description"] = description
            asset["description"] = description
        else:
            record.pop("description", None)
            asset.pop("description", None)
        write_json_atomic(manifest, record)
        return _broll_asset_view(job_id, asset)


async def _contextual_broll_plan(directory, delivered, clip, data):
    segments, _ = _clip_recipe_parts(clip)
    try:
        segments = recut.normalize_segments(segments, allowed_short_segments=segments)
    except recut.RecutError as exc:
        raise HTTPException(422, str(exc)) from exc
    assets = broll.assets(directory)
    suggestions, message = await asyncio.to_thread(
        broll_context.suggest, clip, segments, data.get("transcript") or {}, assets)
    revision = hashlib.sha256(json.dumps([_local_clip_revision(delivered, clip), assets, suggestions],
                                         sort_keys=True).encode()).hexdigest()
    return revision, suggestions, message, assets, segments


@app.post("/api/clip/{job_id}/{clip_index}/broll/suggestions")
async def suggest_contextual_broll(job_id: str, clip_index: int, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, _, data, clip, _, delivered = _local_clip_edit_context(job_id, clip_index, job)
        revision, rows, message, assets, segments = await _contextual_broll_plan(directory, delivered, clip, data)
        return {"revision": revision, "message": message, "duration": recut.total_duration(segments),
                "intro_duration": _intro_duration(clip.get("intro_id")),
                "suggestions": [{**row, "asset": _broll_asset_view(job_id, assets[row["asset_id"]])} for row in rows]}


def _render_local_picture_layer(clean, target, clip, segments, layer, had_captions, title, original):
    # Keep the framed picture, mixed audio and existing artwork in the editable body.
    shutil.copyfile(clean, target)
    ranges = layout_ranges.normalise(clip.get("layout_ranges") or layout_ranges.read(clean))
    layout_ranges.write(target, [(r["start"], r["end"], r["layout"], r.get("content"), r) for r in ranges])
    layer(target)
    delivered = title(str(target), has_captions=had_captions) if title else str(target)
    if had_captions:
        if clip.get("caption_words"):
            transcript = _words_transcript(clip["caption_words"], clip.get("caption_language") or original.get("language", "en"))
        else:
            transcript = recut.virtual_transcript(original, segments)
        transcript = caption_controls.with_overrides(transcript, clip.get("caption_overrides"), clip.get('caption_speakers'))
        captioner = _recut_captioner(clip)
        if captioner is None:
            from main import auto_caption_clip as captioner
        captioned = captioner(delivered, transcript, 0.0, recut.total_duration(segments))
        if not captioned:
            raise HTTPException(422, "Could not rebuild the captions. The saved clip is still available.")
        delivered = captioned
    return os.path.basename(delivered)


def _render_contextual_broll(directory, clean, target, clip, segments, placement, had_captions, title, original):
    return _render_local_picture_layer(clean, target, clip, segments,
        functools.partial(broll.render, layers=[placement], assets_dir=directory), had_captions, title, original)


@app.post("/api/clip/{job_id}/{clip_index}/broll/suggestions/apply")
async def apply_contextual_broll(job_id: str, clip_index: int, req: ContextualBrollApply, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, metadata, data, clip, base, delivered = _local_clip_edit_context(job_id, clip_index, job)
        revision, rows, _, assets, segments = await _contextual_broll_plan(directory, delivered, clip, data)
        if revision != req.revision:
            raise HTTPException(409, "The clip or its assets changed. Review the B-roll suggestions again.")
        proposal = next((row for row in rows if row["asset_id"] == req.asset_id), None)
        if proposal is None:
            raise HTTPException(400, "Choose one of the current B-roll suggestions.")
        start, duration = round(req.start, 3), round(req.duration, 3)
        if (start < proposal["earliest"] or round(start + duration, 3) > proposal["latest_end"]
                or duration > proposal["max_duration"]):
            raise HTTPException(422, "Keep the cutaway within the suggested time range.")
        placement = {"asset_id": req.asset_id, "start": start, "duration": duration, "offset": 0, "source_time": None}
        try:
            # Existing cutaways are already baked into the retained picture.
            placements = [*(clip.get("broll") or []), *broll.normalize_layers([placement], assets)]
        except broll.BrollError as exc:
            raise HTTPException(422, str(exc)) from exc
        clean, had_captions, title = await _local_clip_edit_base(directory, delivered, clip, data)
        try:
            with tempfile.TemporaryDirectory(prefix=".contextual-broll-", dir=directory, ignore_cleanup_errors=True) as staging:
                raw = Path(staging, f"recut_{int(time.time())}_{uuid.uuid4().hex[:6]}_{base}_clip_{clip_index + 1}.mp4")
                edited = await asyncio.to_thread(_render_contextual_broll, directory, clean, raw, clip, segments,
                                               placements[-1], had_captions, title, data.get("transcript") or {})
                finished, artwork = await _local_clip_edit_bumpers(directory, staging, edited, clip)
                runtime = (recut.total_duration(segments) + _intro_duration(clip.get("intro_id"))
                           + (clip.get("endcard") or {}).get("duration", 0))
                quality = await _check_edited_export(staging, finished, runtime, data.get("output_format", "auto"),
                                                     clean, required=True, clip=clip)
                updated = {**clip, "broll": placements, "quality": quality}
                _publish_local_clip_edit(staging, directory, metadata, data, clip_index, job, clip, delivered,
                                         updated, finished, "contextual_broll", artwork)
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            print(f"Contextual B-roll could not render {job_id}/{clip_index}: {type(exc).__name__}")
            raise HTTPException(422, "Could not render the cutaway. The saved clip is still available.") from exc
        return _local_clip_edit_response(directory, clip_index, data, updated, finished)


@app.post("/api/clip/{job_id}/{clip_index}/broll/suggestions/undo")
async def undo_contextual_broll(job_id: str, clip_index: int, req: UndoLocalClipEdit, request: Request):
    return await _undo_local_clip_edit(job_id, clip_index, request, req.current_file, "contextual_broll", "suggested cutaway")


class ContextualGraphicApply(BaseModel):
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    suggestion_id: StrictInt = Field(ge=1, le=contextual_graphics.MAX_SUGGESTIONS)
    start: float = Field(ge=0, le=recut.MAX_TOTAL_SECONDS, allow_inf_nan=False)
    duration: float = Field(ge=contextual_graphics.MIN_SECONDS, le=contextual_graphics.MAX_SECONDS, allow_inf_nan=False)
    position: Literal['upper-left', 'upper-right', 'middle-left']


async def _contextual_graphics_plan(delivered, clip, data):
    segments, _ = _clip_recipe_parts(clip)
    try:
        segments = recut.normalize_segments(segments, allowed_short_segments=segments)
    except recut.RecutError as exc:
        raise HTTPException(422, str(exc)) from exc

    def match():
        source = data.get('transcript') or {}
        transcript = (_words_transcript(clip['caption_words'], clip.get('caption_language') or source.get('language', 'en'))
                      if clip.get('caption_words') else recut.virtual_transcript(source, segments))
        rows, message = contextual_graphics.suggest(clip, segments, transcript)
        revision = hashlib.sha256(json.dumps([_local_clip_revision(delivered, clip), rows], sort_keys=True).encode()).hexdigest()
        return revision, rows, message

    revision, rows, message = await asyncio.to_thread(match)
    return revision, rows, message, segments


@app.post('/api/clip/{job_id}/{clip_index}/graphics/suggestions')
async def suggest_clip_graphics(job_id: str, clip_index: int, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        _, _, data, clip, _, delivered = _local_clip_edit_context(job_id, clip_index, job)
        revision, rows, message, segments = await _contextual_graphics_plan(delivered, clip, data)
        frame = None
        if rows:
            try:
                track = await asyncio.to_thread(lambda: export_quality.video_track(export_quality.inspect(delivered)))
                frame = contextual_graphics.geometry(track['width'], track['height'])
                rows = await asyncio.to_thread(lambda: [{**row, 'artwork': contextual_graphics.artwork_url(row)} for row in rows])
            except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                raise HTTPException(422, 'Could not prepare a graphic preview for this export.') from exc
        return {'revision': revision, 'message': message, 'duration': recut.total_duration(segments), 'frame': frame,
                'intro_duration': _intro_duration(clip.get('intro_id')), 'suggestions': rows}


@app.post('/api/clip/{job_id}/{clip_index}/graphics/suggestions/apply')
async def apply_clip_graphic(job_id: str, clip_index: int, req: ContextualGraphicApply, request: Request):
    job = await _local_clip_editor_job(request, job_id)
    async with _rerender_locks.setdefault(job_id, asyncio.Lock()):
        directory, metadata, data, clip, base, delivered = _local_clip_edit_context(job_id, clip_index, job)
        revision, rows, _, segments = await _contextual_graphics_plan(delivered, clip, data)
        if revision != req.revision:
            raise HTTPException(409, 'The clip changed. Review the graphic suggestions again.')
        proposal = next((row for row in rows if row['id'] == req.suggestion_id), None)
        if proposal is None:
            raise HTTPException(400, 'Choose one of the current graphics.')
        start, seconds = round(req.start, 3), round(req.duration, 3)
        if (not proposal['earliest'] <= start <= proposal['latest_start']
                or not proposal['earliest_end'] <= round(start + seconds, 3) <= proposal['latest_end']):
            raise HTTPException(422, 'Keep the graphic within the suggested range around the caption.')
        graphic = {**{key: proposal[key] for key in ('kind', 'label', 'value', 'progress')},
                   'start': start, 'duration': seconds, 'position': req.position}
        clean, had_captions, title = await _local_clip_edit_base(directory, delivered, clip, data)
        try:
            with tempfile.TemporaryDirectory(prefix='.contextual-graphics-', dir=directory, ignore_cleanup_errors=True) as staging:
                target = Path(staging, f'recut_{int(time.time())}_{uuid.uuid4().hex[:6]}_{base}_clip_{clip_index + 1}.mp4')
                layer = functools.partial(contextual_graphics.render, graphics=[graphic])
                edited = await asyncio.to_thread(_render_local_picture_layer, clean, target, clip, segments,
                                                 layer, had_captions, title, data.get('transcript') or {})
                finished, artwork = await _local_clip_edit_bumpers(directory, staging, edited, clip)
                runtime = (recut.total_duration(segments) + _intro_duration(clip.get('intro_id'))
                           + (clip.get('endcard') or {}).get('duration', 0))
                quality = await _check_edited_export(staging, finished, runtime, data.get('output_format', 'auto'),
                                                     clean, required=True, clip=clip)
                graphics = sorted([*(clip.get('graphics') or []), graphic], key=lambda row: row['start'])
                updated = {**clip, 'graphics': graphics, 'quality': quality}
                _publish_local_clip_edit(staging, directory, metadata, data, clip_index, job, clip, delivered,
                                         updated, finished, 'contextual_graphics', artwork)
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            print(f'Contextual graphic could not render {job_id}/{clip_index}: {type(exc).__name__}')
            raise HTTPException(422, 'Could not render the graphic. You can still open the saved export.') from exc
        return _local_clip_edit_response(directory, clip_index, data, updated, finished)


@app.post('/api/clip/{job_id}/{clip_index}/graphics/suggestions/undo')
async def undo_clip_graphic(job_id: str, clip_index: int, req: UndoLocalClipEdit, request: Request):
    return await _undo_local_clip_edit(job_id, clip_index, request, req.current_file, 'contextual_graphics', 'saved graphic')


# --- Pro mode -----------------------------------------------------------------
#
# pro_mode.py re-edits a talking-head clip (dead air cut, a tighter frame that
# changes scale on every cut, graded picture with the background dimmed). The
# job pipeline flags the clips it fits (``pro_suggested``); this is the switch
# the dashboard puts on every clip, both ways. The pro file is a recut of the
# clip's current clean file, so the layers above it (hook, captions, the free
# plan's mark) are put back exactly as the other derivations put them back.

class ClipModeRequest(BaseModel):
    job_id: str
    clip_index: int
    mode: str  # "pro" | "normal"
    # The file the dashboard is showing for this clip (same field as
    # /api/hook and /api/subtitle).
    input_filename: Optional[str] = None


def _clip_input_name(output_dir, clip_index, asked):
    """A chained edit's ``input_filename`` as a file name of THIS clip.

    Every render of a clip keeps the clip's clean name as its tail
    (``recut_…_<base>_clip_<n>.mp4``, ``subtitled_…``, ``translated_…``), so a
    name of another clip, the metadata file or a dotfile is refused instead of
    becoming this clip's input (and then its video_url)."""
    name = os.path.basename(str(asked or "").split("?", 1)[0])
    metadata = next(iter(glob.glob(os.path.join(output_dir, "*_metadata.json"))), None)
    clean = (f"{os.path.basename(metadata)[:-len('_metadata.json')]}_clip_{int(clip_index) + 1}.mp4"
             if metadata else None)
    if not name or name.startswith(".") or (clean and not name.endswith(clean)):
        raise HTTPException(status_code=400, detail="That file is not one of this clip's files.")
    return name


def _served_clip_file(job, output_dir, base_name, clip, index, asked=None):
    """The file a clip is served from right now. The metadata only learns it
    at the first edit (the job writes no ``video_url``), so ask in order: the
    caller, the job's in-memory result, the metadata, the newest derived file
    on disk. Each has to exist; the clean reframe is the last resort."""
    clean = f"{base_name}_clip_{index + 1}.mp4"
    mem = _result_clip(job, index) or {}
    # What the caller names has to be a file of THIS clip: every derivation
    # keeps the clean name as its tail.
    asked = os.path.basename(str(asked or ''))
    candidates = [asked if asked.endswith(clean) else None,
                  mem.get('video_url'), clip.get('video_url'),
                  _canonical_clip_file(output_dir, base_name, index)]
    for candidate in candidates:
        name = os.path.basename(str(candidate or '').split('?')[0])
        if name and os.path.isfile(os.path.join(output_dir, name)):
            return name
    return clean


# How long a switch to pro waits for a render slot of this host (pro_mode.slot)
# before answering "busy": a person is looking at a spinner.
PRO_WAIT_SECONDS = float(os.environ.get("PRO_WAIT_SECONDS", "20"))


def _leaves_pro_mode(clip):
    """Metadata updates for a clip rebuilt from the canonical file or the
    source (rerender, manual reframe): that render is the normal look."""
    if clip.get('mode') != 'pro':
        return {}
    return {'mode': 'normal', 'pro_before': None}


def _clip_layers(clip, had_hook, had_captions):
    """What sits on top of a clip's clean file, as one comparable value: a
    served file can be reused only for the layers it was burned with."""
    layers = [had_hook and clip.get('auto_hook'), had_captions,
              had_captions and clip.get('caption_style'),
              had_captions and clip.get('caption_words'),
              had_captions and clip.get('caption_overrides'),
              had_captions and clip.get('caption_language')]
    if had_captions and clip.get('caption_speakers'):
        layers.append(clip['caption_speakers'])
    return json.dumps(layers, sort_keys=True, default=str)


@app.post("/api/clip/mode")
async def set_clip_mode(req: ClipModeRequest, request: Request):
    """Switch a clip between its normal render and pro mode."""
    if req.mode not in ("pro", "normal"):
        raise HTTPException(status_code=400, detail="mode must be 'pro' or 'normal'")
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    if job.get('status') != 'completed':
        # The job rewrites the metadata when it ends: a switch made while it
        # runs would be undone under the user's eyes.
        raise HTTPException(
            status_code=409,
            detail="This video is still processing. Pro mode is available "
                   "once all its clips are ready.")
    _check_editor_rate(await _owner_id(request))

    # Same lock as the rerenders: they all read-modify-write the metadata and
    # replace the clip's files. It also makes a repeated click wait for the
    # first one and get its result.
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _set_clip_mode_locked(req, request, job)


async def _set_clip_mode_locked(req: ClipModeRequest, request: Request, job):
    import pro_mode
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    clips = data.get('shorts', [])
    if req.clip_index < 0 or req.clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip = clips[req.clip_index]
    if req.mode == "pro" and (
        visual_framing.resolve(data.get('framing_method', 'legacy')) != "legacy"
        or (clip.get("recipe") or {}).get("framing") in ("gameplay", "sports")
        or any(r["layout"] == "gameplay" for r in layout_ranges.normalise(clip.get("layout_ranges")))
    ):
        raise HTTPException(status_code=400, detail="Pro mode requires face tracking.")

    base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
    clean_name = f"{base_name}_clip_{req.clip_index + 1}.mp4"
    served = _served_clip_file(job, output_dir, base_name, clip, req.clip_index,
                               req.input_filename)

    def answer(**extra):
        return {"success": True, "mode": clip.get('mode') or 'normal',
                "new_video_url": clip.get('video_url') or f"/videos/{req.job_id}/{served}",
                "start": clip.get('start'), "end": clip.get('end'),
                "burned_hook": clip.get('auto_hook'), **extra}

    if (clip.get('mode') or 'normal') == req.mode:
        return answer(unchanged=True)
    if not os.path.exists(os.path.join(output_dir, served)):
        raise HTTPException(status_code=404, detail="Video file not found")
    served = _clip_edit_body(output_dir, served)
    # Walk the layers back to the clean file, noting which ones to put back.
    uncaptioned = await asyncio.to_thread(
        _strip_burned_captions, output_dir, served, False)
    had_captions = uncaptioned != _strip_watermark_copy(output_dir, served)
    base = _strip_burned_hook(output_dir, uncaptioned)
    hook = clip.get('auto_hook') or {}
    had_hook = base != uncaptioned and bool(hook.get('text') or hook.get('cta'))
    loop = asyncio.get_event_loop()

    reservation_id = None
    reuse = None
    if req.mode == "pro":
        base_path = os.path.join(output_dir, base)
        # A restored project may only have the served file: with captions or
        # a hook still burned in, the reframing would crop and scale them.
        if (not os.path.exists(base_path) or watermarked.is_marked(base)
                or re.match(r'^(?:subtitled_\d+_|hooked_\d+_|hook_)', base)):
            raise HTTPException(
                status_code=409,
                detail="The clean render of this clip is no longer on the server, "
                       "so it cannot be converted.")
        minutes = _cloud_config.EDITOR_ACTION_MINUTES if BILLING_ENABLED else 0
        reservation_id = await reserve_managed_action(request, minutes, req.job_id, "pro")
        layers = _clip_layers(clip, had_hook, had_captions)
        # Keyword titles need a model: the caller's entitlement decides, as
        # for every other Gemini-backed action. None just means no titles.
        api_key = await resolve_gemini(request)
        hook_seconds = 0.0
        if had_hook and hook.get('text'):
            try:
                segments, _ = _clip_recipe_parts(clip)
                total = recut.total_duration(segments)
                duration = hook.get('duration_seconds')
                cta_duration = (hook.get('cta') or {}).get('duration_seconds', 0)
                hook_seconds = min(float(duration) if duration is not None else total,
                                   max(0.0, total - float(cta_duration)))
            except (TypeError, ValueError):
                hook_seconds = 5.0
        try:
            new_base, updates = await loop.run_in_executor(
                None, lambda: pro_mode.convert(
                    base_path, clean_name, clip, data.get('transcript') or {},
                    wait=PRO_WAIT_SECONDS, api_key=api_key, hook_seconds=hook_seconds,
                    caption_style=CAPTION_PRESETS["cine"] if had_captions else None))
        except Exception as e:
            if reservation_id:
                await _metering.release_reservation(reservation_id)
            if isinstance(e, pro_mode.Busy):
                raise HTTPException(
                    status_code=503, headers={"Retry-After": "60"},
                    detail="Pro mode is busy right now. Try again in a minute.")
            if isinstance(e, pro_mode.NotApplicable):
                raise HTTPException(status_code=400,
                                    detail="Pro mode needs a vertical clip.")
            print(f"❌ Pro mode error: {e}")
            raise HTTPException(status_code=500, detail="Pro mode could not render this clip.")
        # Going back reuses the file served today when nothing on it changed.
        updates['pro_before'].update(served=_strip_watermark_copy(output_dir, served),
                                     layers=layers)
    else:
        before = clip.get('pro_before') or {}
        new_base = before.get('base') or clean_name
        if not os.path.exists(os.path.join(output_dir, new_base)):
            new_base = clean_name
        if not os.path.exists(os.path.join(output_dir, new_base)):
            raise HTTPException(status_code=409,
                                detail="The normal render of this clip is no longer on the server.")
        updates = pro_mode.restore(clip)
        kept = before.get('served')
        if (kept and os.path.exists(os.path.join(output_dir, kept))
                and before.get('layers') == _clip_layers(
                    {**clip, **updates}, had_hook, had_captions)):
            reuse = kept

    try:
        # Keep pending mode changes in memory until the complete delivery is
        # available, so a failed end card can be retried from the saved state.
        clip.update(updates)
        clip['video_url'] = f"/videos/{req.job_id}/{new_base}"
        data['shorts'] = clips

        def layer():
            name = new_base
            if had_hook:
                try:
                    burned_path = _burn_clip_text(
                        os.path.join(output_dir, name), hook, ranges=clip.get('layout_ranges'),
                        has_captions=had_captions,
                        face_aware=visual_framing.resolve(data.get('framing_method', 'legacy')) == "legacy")
                    name = os.path.basename(burned_path)
                except Exception as e:
                    # The clip without its hook beats no clip.
                    print(f"⚠️ Could not put the hook back on {new_base}: {e}")
            if had_captions:
                recap = _reapply_captions(req.job_id, req.clip_index,
                                          os.path.join(output_dir, name), metadata=data)
                if recap:
                    name = os.path.basename(recap)
            return name

        final = reuse or await loop.run_in_executor(_EDIT_POOL, layer)
        final = await _apply_clip_bumpers(output_dir, final, clip)
        final = await _deliver(request, req.job_id, final)
        clip['video_url'] = f"/videos/{req.job_id}/{final}"
        write_json_atomic(json_files[0], data, indent=2)
        mem_clips = (job.get('result') or {}).get('clips') or []
        for index, view_clip in enumerate(mem_clips):
            if view_clip.get("clip_index", index) == req.clip_index:
                view_clip.update(updates)
                view_clip["video_url"] = clip["video_url"]
                break
        _archive_clip_edit_bg(req.job_id, req.clip_index, final)
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return answer(recipe=clip.get('recipe'))
    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(e, HTTPException):
            raise
        print(f"❌ Clip mode error: {e}")
        raise HTTPException(status_code=500, detail="Could not switch the clip's mode.")


# --- Manual framing -----------------------------------------------------------
#
# The reframe engine picks the crop automatically, and on a podcast it is right
# most of the time and grossly wrong occasionally: a wide shot of the whole
# table averages over one face, so the scene falls to GENERAL (letterboxed) or
# tracks the wrong person. There was no way to say "no, frame it here".
#
# The unit is the SCENE, not the clip, because a podcast cuts between a fixed
# close camera and a fixed wide one, and the right crop differs per camera.
# Scene boundaries already are the camera changes: PySceneDetect finds them.
#
# Scenes the user never touches keep the automatic camera, so correcting one
# bad shot cannot spoil the ones the tracker got right.

class ReframeRequest(BaseModel):
    job_id: str
    clip_index: int
    # scene index (string key, JSON-style) -> either a crop centre as a
    # fraction of the source width, or {"top": f, "bottom": f} to stack two
    # regions. Fractions travel instead of pixels so the editor never needs to
    # know the source dimensions.
    crop_overrides: Dict[str, Any] = Field(default_factory=dict)
    panel_layout: Optional[portable_layout.Layout] = None
    reapply_captions: bool = True


class LayoutPreviewRequest(BaseModel):
    scene: StrictInt = Field(ge=0, le=10000)
    panel_layout: portable_layout.Layout


LIGHT_EDIT_OUTSIDE = ("This free clip keeps the full-quality video only around each "
                      "clip, so the edit has to stay close to the clip's own range.")


def _light_edit_source(job_id, data, segments):
    """For a light-source job (light_source.py; the file on disk is a small
    copy): the full-quality window holding every segment and the segments
    rebased onto it. None for any other job. A light job whose segments leave
    the windows gets a 409: rendering from the light copy would be blurry."""
    if not (data or {}).get('light_source'):
        return None
    plan = light_source.read_plan(os.path.join(OUTPUT_DIR, job_id))
    if plan is not None and segments:
        found = plan["windows"].locate(min(s['start'] for s in segments),
                                       max(s['end'] for s in segments))
        if found is not None:
            path, offset = found
            return path, recut.rebase_segments(segments, offset)
    raise HTTPException(status_code=409, detail=LIGHT_EDIT_OUTSIDE)


def _clip_scene_workfile(source_path, segments, output_dir, token):
    """Cut the clip out of the source so scenes can be detected on it.

    The name is unique per call, unlike the thumbnails and the preview: two
    editor opens on the same clip would otherwise write the same temp file at
    once, and the first to finish deletes it out from under the second.
    """
    work_path = os.path.join(output_dir, f"scenes_{token}.mp4")
    recut.run_cut_concat(source_path, segments, work_path, output_dir)
    return work_path


@app.get("/api/clip/{job_id}/{clip_index}/scenes")
async def get_clip_scenes(job_id: str, clip_index: int, request: Request):
    """Scenes of a clip, each with a SOURCE frame to frame it against.

    The frames come from the uncropped cut, not the delivered clip: the point
    is to show what the automatic crop threw away, which the 9:16 file no
    longer contains.
    """
    # Entitlement too, not just ownership: listing scenes cuts the clip from
    # source, runs scene detection and encodes a preview — real compute.
    await require_managed_entitlement(request)
    await _ensure_job_files(job_id, request)
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    await _assert_job_owner(request, job)
    # An hourly editor budget of its own: each call cuts the clip from
    # source, runs scene detection and encodes a preview.
    _check_editor_rate(await _owner_id(request), bucket="scenes")

    output_dir = os.path.join(OUTPUT_DIR, job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if clip_index < 0 or clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")

    if data.get('output_format') == 'horizontal':
        raise HTTPException(
            status_code=400,
            detail="Horizontal clips keep the full frame; there is no crop to reframe.")

    clip = clips[clip_index]
    segments, _canonical_range = _clip_recipe_parts(clip)
    # What was applied last time. Without this the editor reopens blank, and
    # since a re-render rebuilds from source using ONLY what it is sent, the
    # next save would silently drop every earlier adjustment.
    saved_overrides = clip.get('crop_overrides') or {}
    span = _retained_clip_span(output_dir, clip)
    source_path = span[0] if span else await _locate_or_fetch_source(job_id)
    source_segments = _span_segments(segments, span)
    if not source_path:
        raise HTTPException(
            status_code=409,
            detail="The source video is no longer on the server, so the "
                   "framing of this clip can no longer be changed.")
    scene_source, scene_segments = source_path, source_segments
    light = _light_edit_source(job_id, data, segments) if not span else None
    if light is not None:
        scene_source, scene_segments = light

    def build():
        import cv2
        import main as m

        # Stable for the files the browser fetches (no accumulation), unique
        # for the temp cut (no collision between overlapping requests).
        # temp_ prefix keeps these editor-only artifacts out of the self-host
        # S3 backup (it skips temp_*); stable names still avoid accumulation.
        token = str(clip_index)
        work_token = f"{clip_index}_{uuid.uuid4().hex[:8]}"
        preview_name = f"temp_preview_{clip_index}.mp4"
        preview_path = os.path.join(output_dir, preview_name)
        work_path = _clip_scene_workfile(scene_source, scene_segments, output_dir, work_token)
        cap = None
        try:
            scenes, fps = m.detect_scenes(work_path)
            fps = float(fps) or 30.0
            orig_w, orig_h = m.get_video_resolution(work_path)

            cap = cv2.VideoCapture(work_path)
            if not scenes:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                bounds = [(0, total)]
            else:
                bounds = [(s.get_frames(), e.get_frames()) for s, e in scenes]

            framing = _clip_framing(clip, data)
            method = ('sports' if framing == 'sports'
                      else visual_framing.resolve(_clip_framing_method(data, framing)))
            offsets = ()
            if method in ("auto", "motion", "detail", "sports"):
                import reframe_v2
                aspect = 1.0 if data.get('output_format') == 'square' else 9 / 16
                crop_w = min(int(orig_h * aspect), orig_w)
                if crop_w < orig_w:
                    offsets = reframe_v2.visual_trajectory(
                        work_path, bounds, ["TRACK"] * len(bounds),
                        fps, orig_w, orig_h, crop_w, method)

            out = []
            for idx, (start_f, end_f) in enumerate(bounds):
                mid = (start_f + end_f) // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
                ok, frame = cap.read()
                thumb_name = f"temp_scene_{token}_{idx:03d}.jpg"
                suggested = 0.5
                suggested_y = 0.5
                if ok:
                    temp_thumb = Path(output_dir, f"temp_scene_{work_token}_{idx:03d}.jpg")
                    try:
                        if cv2.imwrite(str(temp_thumb), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]):
                            os.replace(temp_thumb, Path(output_dir, thumb_name))
                        else:
                            thumb_name = None
                    finally:
                        temp_thumb.unlink(missing_ok=True)
                    if mid < len(offsets) and offsets[mid] is not None:
                        suggested = (offsets[mid] + crop_w / 2) / orig_w
                    elif method == "legacy":
                        try:
                            faces = m.detect_face_candidates(frame)
                            if faces:
                                box = max(faces,
                                          key=lambda f: f['box'][2] * f['box'][3])['box']
                                suggested = min(1.0, max(0.0, (box[0] + box[2] / 2) / orig_w))
                                suggested_y = min(1.0, max(0.0, (box[1] + box[3] / 2) / orig_h))
                        except Exception:
                            pass
                else:
                    thumb_name = None

                out.append({
                    "index": idx,
                    "start": round(start_f / fps, 3),
                    "end": round(end_f / fps, 3),
                    "thumbnail_url": (f"/videos/{job_id}/{thumb_name}"
                                      if thumb_name else None),
                    "suggested_center": round(suggested, 4),
                    "suggested_center_y": round(suggested_y, 4),
                })
            return orig_w, orig_h, out, preview_name
        finally:
            if cap is not None:
                cap.release()
            # The uncropped cut becomes a light preview instead of being
            # discarded: judging the framing means knowing who is talking, and
            # the delivered 9:16 file no longer shows the rest of the room.
            try:
                if os.path.exists(work_path):
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-i", work_path,
                         "-vf", "scale=640:-2", "-c:v", "libx264", "-preset",
                         "veryfast", "-crf", "30", "-c:a", "aac", "-b:a", "96k",
                         # faststart: the editor's <video> streams the preview;
                         # a tail moov would stall it until fully downloaded.
                         "-movflags", "+faststart",
                         preview_path], check=True, timeout=600)
            except Exception as exc:
                print(f"Scene preview failed: {exc}")
            finally:
                if os.path.exists(work_path):
                    os.remove(work_path)

    # Serialized per job: two overlapping opens would run two ffmpeg writers
    # on the same stable preview/thumbnail names and serve a torn file.
    lock = _scenes_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        try:
            loop = asyncio.get_event_loop()
            orig_w, orig_h, scenes_out, preview_name = await loop.run_in_executor(_EDIT_POOL, build)
        except Exception as e:
            print(f"Scene listing error: {type(e).__name__}: {e}")
            raise _failure(e, "Reading the clip's scenes") from e
    # The scene numbers the editor was given: a reframe naming others is
    # refused before its render (B-08).
    job.setdefault('scene_counts', {})[clip_index] = len(scenes_out or [])

    # Width of the crop window as a fraction of the source width: the editor
    # draws the rectangle with it and needs no pixel arithmetic of its own.
    # The aspect follows the job's output format (9:16, or 1:1 for square).
    aspect = 1.0 if data.get('output_format') == 'square' else 9.0 / 16.0
    crop_w = min(orig_w, orig_h * aspect)
    return {
        "job_id": job_id,
        "clip_index": clip_index,
        "source_width": orig_w,
        "source_height": orig_h,
        "crop_width_fraction": round(crop_w / orig_w, 4),
        "preview_url": f"/videos/{job_id}/{preview_name}",
        "saved_overrides": saved_overrides,
        "panel_layout": clip.get("panel_layout"),
        "output_format": "square" if aspect == 1 else "vertical",
        "scenes": scenes_out,
    }


@app.post("/api/clip/{job_id}/{clip_index}/layout-preview")
async def preview_panel_layout(job_id: str, clip_index: int, req: LayoutPreviewRequest, request: Request):
    """Compose one source scene frame with the same crop graph as the export."""
    from local_store import require_local_admin

    if BILLING_ENABLED or not _JOB_ID_RE.fullmatch(job_id) or clip_index < 0:
        raise HTTPException(404, "Layout preview not found.")
    require_local_admin(request)
    await _ensure_job_files(job_id, request)
    job = jobs.get(job_id)
    directory = Path(OUTPUT_DIR, job_id)
    metadata = next(directory.glob("*_metadata.json"), None)
    if job is None or metadata is None:
        raise HTTPException(404, "Layout preview not found.")
    await _assert_job_owner(request, job)
    data = json.loads(metadata.read_text())
    clips = data.get("shorts", [])
    sample = directory / f"temp_scene_{clip_index}_{req.scene:03d}.jpg"
    if clip_index >= len(clips) or sample.is_symlink() or not sample.is_file():
        raise HTTPException(404, "No preview frame is available for this scene.")
    if data.get("output_format") == "horizontal":
        raise HTTPException(400, "Two-panel layouts need vertical or square output.")

    def build():
        from PIL import Image
        from reframe_v2 import delivery_size

        with Image.open(sample) as image:
            source_size = image.size
        aspect = 1.0 if data.get("output_format") == "square" else 9 / 16
        size = _saved_export_size(clips[clip_index], data.get("output_format", "auto"))
        graph, anchors = portable_layout.filtergraph(
            req.panel_layout, source_size, size or delivery_size(*source_size, aspect))
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1", "-threads", "1",
             "-i", str(sample), "-filter_complex", f"{graph};[v]scale=360:-2[preview]", "-map", "[preview]",
             "-frames:v", "1", "-c:v", "mjpeg", "-threads", "1", "-q:v", "3", "-f", "image2pipe", "pipe:1"],
            capture_output=True, check=True, timeout=15)
        return result.stdout, anchors["caption_y"]

    try:
        image, caption_y = await asyncio.to_thread(build)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Layout preview for {job_id}/{clip_index}: {type(exc).__name__}")
        raise HTTPException(422, "Could not preview this frame with the current layout.") from exc
    return Response(image, media_type="image/jpeg", headers={
        "Cache-Control": "private, no-store", "X-OpenShorts-Caption-Y": f"{caption_y:.5f}",
        "Access-Control-Expose-Headers": "X-OpenShorts-Caption-Y",
    })


@app.post("/api/clip/reframe")
async def reframe_clip(req: ReframeRequest, request: Request):
    """Re-render a clip with hand-framed scenes, leaving its cut untouched.

    Deliberately separate from /api/clip/rerender: the overrides are keyed by
    scene index, and a scene index only means anything against a given cut. If
    framing rode along with a trim save, changing the trim would silently move
    every override onto the wrong shot.
    """
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    panel_edit = "panel_layout" in req.model_fields_set
    if panel_edit:
        from local_store import require_local_admin
        if BILLING_ENABLED:
            raise HTTPException(404, "Layout presets are available on self-hosted installations.")
        require_local_admin(request)

    def _fraction(v):
        if isinstance(v, bool):
            raise ValueError(v)
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(v)  # NaN read as 0 and inf as 1, silently
        return min(1.0, max(0.0, f))

    overrides = {}
    for key, value in (req.crop_overrides or {}).items():
        try:
            idx = int(key)
            if isinstance(value, dict):
                def _half(h):
                    if isinstance(h, dict):
                        return {"x": _fraction(h["x"]), "y": _fraction(h.get("y", 0.5))}
                    return {"x": _fraction(h), "y": 0.5}
                overrides[idx] = {"top": _half(value["top"]),
                                  "bottom": _half(value["bottom"])}
            else:
                overrides[idx] = _fraction(value)
        except (KeyError, TypeError, ValueError, OverflowError):
            # A crop that was asked for and cannot be used must not be
            # dropped silently (the render ran and "nothing changed").
            raise HTTPException(status_code=400, detail=(
                f"Scene {key}: crop positions must be numbers between 0 and 1.")) from None
    known = (job.get('scene_counts') or {}).get(req.clip_index)
    if isinstance(known, int):
        unknown = sorted(idx for idx in overrides if not 0 <= idx < known)
        if unknown:
            raise HTTPException(status_code=400, detail=(
                f"This clip has {known} scene(s); scene {unknown[0]} does not exist. "
                "Reopen the framing editor and try again."))
    elif any(idx < 0 for idx in overrides):
        raise HTTPException(status_code=400, detail="Scene numbers start at 0.")
    if req.panel_layout and overrides:
        raise HTTPException(400, "Choose a panel layout or scene crops.")
    if not overrides and not panel_edit:
        raise HTTPException(status_code=400,
                            detail="No scene framing was provided.")

    # Same lock as /rerender: both read-modify-write the job's metadata.json,
    # and the metadata must be read INSIDE the lock or a rerender committing
    # in between gets clobbered by a write of stale data.
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _reframe_locked(req, request, job, overrides)


async def _reframe_locked(req: ReframeRequest, request: Request, job, overrides):
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if req.clip_index < 0 or req.clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip = clips[req.clip_index]
    if not overrides and req.panel_layout is None and not clip.get("panel_layout"):
        raise HTTPException(400, "This clip has no panel layout to remove.")

    if data.get('output_format') == 'horizontal':
        raise HTTPException(
            status_code=400,
            detail="Horizontal clips keep the full frame; there is no crop to reframe.")

    segments, canonical_range = _clip_recipe_parts(clip)
    span = _retained_clip_span(output_dir, clip)
    source_path = span[0] if span else await _locate_or_fetch_source(req.job_id)
    source_segments = _span_segments(segments, span)
    if not source_path:
        raise HTTPException(
            status_code=409,
            detail="The source video is no longer on the server, so the "
                   "framing of this clip can no longer be changed.")

    # Whole-clip framing (recipe.framing, the clip editor's selector) still
    # applies to the scenes the user did NOT hand-position: apply_crop_overrides
    # runs after force_strategy, so a per-scene choice beats the whole-clip one.
    framing = _clip_framing(clip, data)
    force_strategy = _FRAMING_STRATEGIES.get(framing)
    _, picture_layers = _broll_picture_layers(clip.get("broll"), output_dir, segments)
    color_filter = clip.get("color_filter", "original")
    if color_filter != "original":
        picture_layers = (functools.partial(video_looks.render, look=color_filter), *picture_layers)
    picture_layers = (*picture_layers, *_bottom_video_layer(clip.get("bottom_video_asset_id"), output_dir))
    picture_layers = (*picture_layers, *_music_layer(clip.get("music"), output_dir))
    saved_cues = cue_effects.normalize(clip.get("cue_effects"))
    picture_layers = (*picture_layers, *_cue_picture_layers(saved_cues, segments, output_dir))
    if clip.get('graphics'):
        picture_layers = (*picture_layers, functools.partial(contextual_graphics.render, graphics=clip['graphics']))

    # A reframe re-renders the full cut from source — same work as a source-path
    # rerender, so it meters the same.
    total = recut.total_duration(segments)
    rerender_minutes = _cloud_config.EDITOR_ACTION_MINUTES if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(
        request, rerender_minutes, req.job_id, "reframe")

    # Every default clip ships with burned captions; re-rendering without them
    # would silently hand back a caption-less file.
    v_transcript = (recut.virtual_transcript(data.get('transcript') or {}, segments)
                    if req.reapply_captions else None)
    if v_transcript is not None and clip.get("caption_words"):
        v_transcript = _words_transcript(clip["caption_words"],
                                         clip.get("caption_language") or v_transcript.get("language", "en"))
    if v_transcript is not None:
        v_transcript = caption_controls.with_overrides(v_transcript, clip.get("caption_overrides"), clip.get('caption_speakers'))

    base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
    # The CLEAN base name, exactly as /api/clip/rerender does — never the
    # current derived file. perform_recut prefixes whatever it is given, so
    # feeding it the newest derivative made every re-render add another
    # recut_<ts>_<hex>_ in front of the previous one. A few rounds of framing
    # and captioning and the path blew past the filesystem limit:
    # "Error opening output ...: File name too long".
    clean_name = f"{base_name}_clip_{req.clip_index + 1}.mp4"
    text_overlay = _recut_text_overlay(clip, data)

    render_source, render_segments = source_path, source_segments
    light = _light_edit_source(req.job_id, data, segments) if not span else None
    if light is not None:
        render_source, render_segments = light

    def run():
        return recut.perform_recut(
            input_path=render_source, segments=render_segments,
            output_dir=output_dir, clean_name=clean_name,
            reframe=True, output_format=data.get('output_format', 'auto'),
            output_size=_saved_export_size(clip, data.get('output_format', 'auto')),
            force_strategy=force_strategy,
            crop_overrides=overrides,
            panel_layout=req.panel_layout,
            captions_transcript=v_transcript,
            captioner=_recut_captioner(clip),
            text_overlay=text_overlay,
            framing_method=_clip_framing_method(data, framing),
            # Trim the source's own subtitles only when ours go back on.
            subtitle_band=(data.get('source_subtitle_band')
                           if v_transcript else None), picture_layers=picture_layers)

    try:
        loop = asyncio.get_event_loop()
        served_name, _clean = await loop.run_in_executor(_EDIT_POOL, run)
        endcard_config = clip.get("endcard")
        intro_id = clip.get("intro_id")
        intro_duration = _intro_duration(intro_id)
        served_name = await _apply_clip_bumpers(output_dir, served_name, clip)
        export_duration = total + intro_duration + (endcard_config["duration"] if endcard_config else 0)
        qa = await _check_edited_export(
            output_dir, served_name, export_duration, data.get("output_format", "auto"),
            source_path, required=bool(span) or req.panel_layout is not None, clip=clip)
        served_name = await _deliver(request, req.job_id, served_name)

        new_video_url = f"/videos/{req.job_id}/{served_name}"
        new_recipe = {"v": 1, "segments": segments,
                      "canonical_range": canonical_range}
        if framing != 'auto' or _canonical_framing(data) == 'sports':
            new_recipe["framing"] = framing
        updates = {
            'video_url': new_video_url,
            'recipe': new_recipe,
            'crop_overrides': {str(k): v for k, v in overrides.items()},
            'layout_ranges': layout_ranges.read(os.path.join(output_dir, _clean)),
        }
        if req.panel_layout is not None or clip.get("panel_layout"):
            updates["panel_layout"] = req.panel_layout.model_dump() if req.panel_layout else None
        if qa:
            updates["quality"] = qa
        updates.update(_leaves_pro_mode(clip))
        clip.update(updates)
        data['shorts'] = clips
        write_json_atomic(json_files[0], data, indent=2)
        mem_clips = (job.get('result') or {}).get('clips') or []
        for index, view_clip in enumerate(mem_clips):
            if view_clip.get("clip_index", index) == req.clip_index:
                view_clip.update(updates)
                break

        _archive_clip_edit_bg(req.job_id, req.clip_index, served_name)
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        # The cut is untouched, but the response mirrors /rerender's shape
        # so the dashboard can reuse one handler without clearing the
        # clip's timing fields.
        return {
            "success": True,
            "new_video_url": new_video_url,
            "recipe": new_recipe,
            "start": min(s['start'] for s in segments),
            "end": max(s['end'] for s in segments),
            "duration": total,
            "export_duration": export_duration,
            "cue_effects": saved_cues,
            "intro_id": intro_id,
            "intro_duration": intro_duration,
            "endcard": endcard_config,
            "framed_scenes": sorted(overrides),
            "mode": "normal",
            "burned_hook": clip.get('auto_hook'),
        }
    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(e, HTTPException):
            raise
        print(f"Reframe Error: {e}")
        raise _failure(e, "Reframing the clip") from e


# --- Remotion Render Proxy ---
RENDER_SERVICE_URL = os.getenv("RENDER_SERVICE_URL", "http://renderer:3100")
_RENDER_LEASE_PREFIX = ".remotion-"
RENDER_MAX_FRAMES = int(os.getenv("RENDER_MAX_FRAMES", str(60 * 60 * 5)))
RENDER_MAX_SIDE = min(export_quality.UHD_MAX_SIDE,
                      int(os.getenv("RENDER_MAX_SIDE", "2160" if BILLING_ENABLED else str(export_quality.UHD_MAX_SIDE))))


def _rendered_file(record):
    job_id, filename = record["job_id"], record["filename"]
    directory = Path(OUTPUT_DIR, job_id)
    path = directory / filename
    if (not directory.is_symlink() and not path.is_symlink() and path.is_file()
            and _media_guard(f"{job_id}/{filename}")):
        return path
    return None


def _remove_expired_renders(records):
    for render_id, record in records:
        filename, job_id = record["filename"], record["job_id"]
        directory = Path(OUTPUT_DIR, job_id)
        if (_is_uuid_id(job_id) and _is_uuid_id(render_id) and not directory.is_symlink()
                and filename in (f"remotion_{render_id}.mp4", f"wm_remotion_{render_id}.mp4")):
            try:
                for name in (filename, f".{filename}", f"{_RENDER_LEASE_PREFIX}{render_id}"):
                    (directory / name).unlink(missing_ok=True)
            except OSError as error:
                print(f"⚠️ Could not expire render {render_id} ({type(error).__name__})")
                continue
        operation_status.remove(OUTPUT_DIR, operation_status.RENDER, render_id)


async def _project_render_pending(job_id):
    """Check outstanding asynchronous renders that could still write here."""
    directory = Path(OUTPUT_DIR, job_id)
    if directory.is_symlink():
        return False
    markers = [
        marker for marker in directory.glob(f"{_RENDER_LEASE_PREFIX}*")
        if _is_uuid_id(marker.name.removeprefix(_RENDER_LEASE_PREFIX))
    ]
    if not markers:
        return False
    try:
        headers = await asyncio.to_thread(renderer_auth.headers, OUTPUT_DIR)
        async with httpx.AsyncClient(timeout=5.0, headers=headers, trust_env=False) as client:
            for marker in markers:
                render_id = marker.name.removeprefix(_RENDER_LEASE_PREFIX)
                if time.time() - marker.stat().st_mtime > ACTIVE_JOB_MAX_SECONDS:
                    marker.unlink(missing_ok=True)
                    continue
                resp = await client.get(f"{RENDER_SERVICE_URL}/render/{render_id}")
                if resp.status_code != 404:
                    result = resp.json() if resp.status_code == 200 else None
                    if not isinstance(result, dict) or result.get("status") not in ("done", "error"):
                        return True
                marker.unlink(missing_ok=True)
    except (httpx.HTTPError, ValueError, OSError):
        return True
    return False


async def _check_render_body(request, body):
    if not isinstance(body, dict) or not isinstance(body.get("props"), dict):
        raise HTTPException(400, "Invalid render request")
    job_id, clip_index = body.get("jobId"), body.get("clipIndex")
    if not _is_uuid_id(job_id) or type(clip_index) is not int or not 0 <= clip_index <= 10000:
        raise HTTPException(400, "Choose a project and clip to render")
    props = body["props"]
    try:
        frames, fps = int(props.get("durationInFrames")), float(props.get("fps"))
        width, height = int(props.get("width")), int(props.get("height"))
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(400, "Invalid render dimensions") from None
    if not (0 < frames <= RENDER_MAX_FRAMES and 0 < fps <= 60 and 0 < width <= RENDER_MAX_SIDE
            and 0 < height <= RENDER_MAX_SIDE and width * height <= export_quality.UHD_MAX_PIXELS):
        raise HTTPException(413, "The requested render exceeds the frame or resolution limit.")
    try:
        source = unquote(urlsplit(str(props.get("videoUrl") or "")).path)
    except ValueError:
        raise HTTPException(400, "Invalid video URL") from None
    match = re.fullmatch(r"/(?:videos|output)/([^/]+)/([^/]+\.mp4)", source)
    if match is None or match[1] != job_id:
        raise HTTPException(400, "Choose a video belonging to this project")
    filename = match[2]
    if BILLING_ENABLED:
        record = _job_record(job_id)
        if record is None:
            raise HTTPException(404, "Project not found")
        await _assert_job_owner(request, record)
    await _ensure_job_files(job_id, request)
    directory = Path(OUTPUT_DIR, job_id)
    path = directory / filename
    if (directory.is_symlink() or path.is_symlink() or not path.is_file()
            or not _media_guard(f"{job_id}/{filename}")
            or (watermarked.job_is_marked(directory) and not watermarked.is_marked(filename))):
        raise HTTPException(404, "The render source is unavailable")
    props["videoUrl"] = f"/videos/{job_id}/{quote(filename, safe='')}"
    return job_id, clip_index, watermarked.is_marked(filename)


def _renderer_result(response):
    if not 200 <= response.status_code < 300:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        status = response.status_code if response.status_code in (400, 404, 409, 413, 422, 429, 503) else 502
        error = payload.get("error") if isinstance(payload, dict) and status < 500 else None
        raise HTTPException(status, error if isinstance(error, str) else "The render service could not complete the request")
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Invalid renderer response")
    return result


@app.post("/api/render", status_code=202)
async def proxy_render(request: Request):
    """Start a render and record its owner before exposing the render ID."""
    await require_managed_entitlement(request)
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "Invalid render request") from None
    job_id, clip_index, marked = await _check_render_body(request, body)
    _lease_project_request(request, job_id)
    owner = await _owner_id(request)
    render_minutes = _cloud_config.RENDER_MINUTES if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(request, render_minutes, str(uuid.uuid4()), "render")
    try:
        headers = await asyncio.to_thread(renderer_auth.headers, OUTPUT_DIR)
        async with httpx.AsyncClient(timeout=30.0, headers=headers, trust_env=False) as client:
            resp = await client.post(f"{RENDER_SERVICE_URL}/render", json=body)
        result = _renderer_result(resp)
        render_id = result.get("renderId")
        if not _is_uuid_id(render_id):
            raise ValueError("The renderer returned no render ID")
        marker = Path(OUTPUT_DIR, job_id, f"{_RENDER_LEASE_PREFIX}{render_id}")
        marker.touch()
        filename = f"remotion_{render_id}.mp4"
        record = {"user_id": str(owner) if owner is not None else None,
                  "job_id": job_id, "clip_index": clip_index,
                  "filename": watermarked.marked_name(filename) if marked else filename}
        await asyncio.to_thread(operation_status.save, OUTPUT_DIR, operation_status.RENDER, render_id, record)
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {"renderId": render_id, "status": result.get("status", "queued")}
    except BaseException as error:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(error, (httpx.HTTPError, ValueError, OSError)):
            raise HTTPException(502, "The render service is unavailable") from error
        raise


@app.get("/api/render/{render_id}")
async def proxy_render_status(render_id: str, request: Request):
    if not _is_uuid_id(render_id):
        raise HTTPException(404, "Render not found")
    record = await asyncio.to_thread(operation_status.read, OUTPUT_DIR, operation_status.RENDER, render_id)
    if (record is None or (BILLING_ENABLED and record["user_id"] is None)
            or project_files.deleted(OUTPUT_DIR, record["job_id"])):
        raise HTTPException(404, "Render not found")
    await _assert_job_owner(request, record)
    marker = Path(OUTPUT_DIR, record["job_id"], f"{_RENDER_LEASE_PREFIX}{render_id}")
    completed = _rendered_file(record)
    if completed is not None:
        marker.unlink(missing_ok=True)
        return {"renderId": render_id, "status": "done", "progress": 100,
                "outputUrl": f"/videos/{record['job_id']}/{quote(completed.name, safe='')}"}
    try:
        headers = await asyncio.to_thread(renderer_auth.headers, OUTPUT_DIR)
        async with httpx.AsyncClient(timeout=10.0, headers=headers, trust_env=False) as client:
            resp = await client.get(f"{RENDER_SERVICE_URL}/render/{render_id}")
        result = _renderer_result(resp)
    except HTTPException as error:
        if error.status_code == 404:
            marker.unlink(missing_ok=True)
        raise
    except (httpx.HTTPError, ValueError, OSError) as error:
        raise HTTPException(502, "The render service is unavailable") from error
    if result.get("status") == "done":
        completed = _rendered_file(record)
        if completed is None:
            raise HTTPException(502, "The renderer did not produce an available video")
        marker.unlink(missing_ok=True)
        return {"renderId": render_id, "status": "done", "progress": 100,
                "outputUrl": f"/videos/{record['job_id']}/{quote(completed.name, safe='')}"}
    if result.get("status") == "error":
        marker.unlink(missing_ok=True)
        return {"renderId": render_id, "status": "error", "error": "The renderer could not complete the video."}
    return {"renderId": render_id, "status": result.get("status"), "progress": result.get("progress")}


class EffectsGenerateRequest(BaseModel):
    job_id: str
    clip_index: int
    input_filename: Optional[str] = None

@app.post("/api/effects/generate")
async def generate_effects_config(
    req: EffectsGenerateRequest,
    request: Request,
):
    """Generate structured EffectsConfig JSON for Remotion rendering via Gemini AI."""
    final_api_key = await resolve_gemini(request)

    if not final_api_key:
        raise gemini_missing_error()

    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    if not isinstance(job.get('result'), dict) or 'clips' not in job['result']:
        raise HTTPException(status_code=400, detail="Job result not available")

    # Meter the managed Gemini call (no-op for self-host).
    fx_minutes = await _ai_edit_minutes(request, req.job_id) if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(request, fx_minutes, req.job_id, "effects")

    try:
        # Resolve input path
        if req.input_filename:
            safe_name = _clip_input_name(os.path.join(OUTPUT_DIR, req.job_id), req.clip_index,
                                         req.input_filename)
            input_path = os.path.join(OUTPUT_DIR, req.job_id, safe_name)
        else:
            clip = _result_clip(job, req.clip_index)
            if clip is None:
                raise HTTPException(status_code=404, detail="Clip not found")
            filename = clip['video_url'].split('/')[-1]
            input_path = os.path.join(OUTPUT_DIR, req.job_id, filename)

        if not os.path.exists(input_path):
            raise HTTPException(status_code=404, detail="Video file not found")

        def run_effects_generation():
            editor = VideoEditor(api_key=final_api_key)

            # Create safe ASCII filename to avoid encoding issues
            safe_filename = f"temp_effects_{req.job_id}_{uuid.uuid4().hex[:12]}.mp4"
            safe_input_path = os.path.join(OUTPUT_DIR, req.job_id, safe_filename)
            shutil.copy(input_path, safe_input_path)
            vid_file = None

            try:
                # Upload video to Gemini
                vid_file = editor.upload_video(safe_input_path)

                # Get video metadata via ffprobe
                probe_cmd = [
                    'ffprobe', '-v', 'error',
                    '-select_streams', 'v:0',
                    '-show_entries', 'stream=width,height,r_frame_rate,duration',
                    '-show_entries', 'format=duration',
                    '-of', 'json',
                    safe_input_path
                ]
                probe_result = subprocess.check_output(probe_cmd).decode().strip()
                probe_data = json.loads(probe_result)

                stream = probe_data.get('streams', [{}])[0]
                width = int(stream.get('width', 1080))
                height = int(stream.get('height', 1920))

                # Parse fps from r_frame_rate (e.g. "30/1")
                r_frame_rate = stream.get('r_frame_rate', '30/1')
                num, den = r_frame_rate.split('/')
                fps = round(int(num) / int(den), 2)

                # Get duration from stream or format
                duration = float(stream.get('duration', 0))
                if duration == 0:
                    duration = float(probe_data.get('format', {}).get('duration', 0))

                # Load transcript from metadata
                transcript = None
                try:
                    meta_files = glob.glob(os.path.join(OUTPUT_DIR, req.job_id, "*_metadata.json"))
                    if meta_files:
                        with open(meta_files[0], 'r') as f:
                            data = json.load(f)
                            transcript = data.get('transcript')
                except Exception as e:
                    print(f"⚠️ Could not load transcript for effects config: {e}")

                # Generate effects config
                effects_config = editor.get_effects_config(
                    vid_file, duration, fps=fps, width=width, height=height, transcript=transcript
                )

                return effects_config
            finally:
                editor.delete_uploaded(vid_file)  # never leave the clip with the provider
                if os.path.exists(safe_input_path):
                    os.remove(safe_input_path)

        loop = asyncio.get_event_loop()
        effects_config = await loop.run_in_executor(_EDIT_POOL, run_effects_generation)

        if effects_config is None:
            raise HTTPException(status_code=500, detail="Failed to generate effects config from Gemini")

        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {"effects": effects_config}

    except HTTPException:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        raise
    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        print(f"❌ Effects Generation Error: {e}")
        raise _failure(e, "Generating the effects") from e


@app.post("/api/subtitle")
async def add_subtitles(req: SubtitleRequest, request: Request):
    if req.preset:
        preset = CAPTION_PRESETS.get(req.preset.strip().lower())
        if preset is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset. Use one of: {', '.join(CAPTION_PRESETS)}.")
        req = req.model_copy(update={k: v for k, v in preset.items()
                                     if k not in req.model_fields_set})
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Reload job data from disk just in case metadata was updated
    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _apply_subtitles(req, request, job)

async def _apply_subtitles(req, request, job):
    # We need to access metadata.json to get the transcript
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
        
    with open(json_files[0], 'r') as f:
        data = json.load(f)
        
    transcript = data.get('transcript')
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript not found in metadata. Please process a new video.")
        
    clips = data.get('shorts', [])
    if not 0 <= req.clip_index < len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
        
    clip_data = clips[req.clip_index]

    # Recut clips concatenate several source segments, so their caption window
    # is not the flat start..end range — restyle against the clip-relative
    # remapped transcript instead.
    recipe_segments = (clip_data.get('recipe') or {}).get('segments')
    if recipe_segments:
        sub_transcript = recut.virtual_transcript(transcript, recipe_segments)
        sub_start, sub_end = 0.0, recut.total_duration(recipe_segments)
    else:
        sub_transcript = transcript
        sub_start = clip_data.get('start', 0)
        sub_end = clip_data.get('end', 0)

    # Edited words and clip-relative cue controls override the source transcript.
    body_duration = sub_end - sub_start
    caption_words = clip_data.get('caption_words')
    caption_language = clip_data.get('caption_language')
    if 'caption_language' in req.model_fields_set:
        caption_language = req.caption_language
        if caption_language:
            from translate import SUPPORTED_LANGUAGES
            if caption_language not in SUPPORTED_LANGUAGES:
                raise HTTPException(status_code=400, detail="Unsupported caption language.")
        elif clip_data.get('caption_language') and req.words is None:
            caption_words = None
    if req.words is not None:
        caption_words = _caption_word_records(req.words, body_duration)
    if caption_language and not caption_words:
        raise HTTPException(status_code=400, detail="Translated caption words are required.")
    try:
        speakers = caption_controls.normalize_speakers(
            req.caption_speakers if 'caption_speakers' in req.model_fields_set else clip_data.get('caption_speakers'))
        caption_overrides = caption_controls.normalize_overrides(
            req.caption_overrides if 'caption_overrides' in req.model_fields_set else clip_data.get('caption_overrides'),
            body_duration, speakers=speakers)
    except caption_controls.CaptionControlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if caption_words:
        sub_transcript = _words_transcript(caption_words, caption_language or transcript.get("language", "en"))
        sub_start, sub_end = 0.0, body_duration
        caption_words = sub_transcript["segments"][0]["words"]
    sub_transcript = caption_controls.with_overrides(sub_transcript, caption_overrides, speakers)

    # Video Path
    if req.input_filename:
        # Use chained file (one of this clip's own)
        filename = _clip_input_name(output_dir, req.clip_index, req.input_filename)
    else:
        # Freshly generated clips may have their delivered filename only in
        # the job result. Start from that composition to keep its hook and look.
        delivered_clip = _result_clip(job, req.clip_index) or {}
        current_url = clip_data.get('video_url') or delivered_clip.get('video_url') or ''
        filename = os.path.basename(current_url.split('?', 1)[0])
        if not filename:
            base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
            filename = _canonical_clip_file(output_dir, base_name, req.clip_index)

    # Re-subtitling must replace previous subtitles instead of burning over them.
    filename = _clip_edit_body(output_dir, filename)
    filename = await asyncio.to_thread(_strip_burned_captions, output_dir, filename)

    input_path = os.path.join(output_dir, filename)
    if not os.path.exists(input_path):
        # Try looking for edited version if url implied it?
        # Just fail if not found.
        raise HTTPException(status_code=404, detail="Video file not found")

    # Define outputs
    generation_id = time.time_ns()
    is_karaoke = req.style == "karaoke"
    use_ass = is_karaoke or bool(caption_overrides)
    srt_filename = f"subs_{req.clip_index}_{generation_id}.{'ass' if use_ass else 'srt'}"
    srt_path = os.path.join(output_dir, srt_filename)

    # Style options shared by the karaoke ASS generator paths.
    # Stacked (SPLIT) stretches put their captions on the seam. The metadata
    # copy is authoritative; the sidecar covers clips rendered before it was
    # recorded there.
    seam_ranges = layout_ranges.split_ranges(
        clip_data.get('layout_ranges') or layout_ranges.read(input_path))
    caption_style = {k: getattr(req, k) for k in CAPTION_STYLE_FIELDS}
    karaoke_opts = dict(
        split_ranges=seam_ranges,
        alignment=req.position, fontsize=req.font_size, font_name=req.font_name,
        font_color=req.font_color, border_color=req.border_color,
        border_width=req.border_width, highlight_color=req.highlight_color,
        bg_color=req.bg_color, bg_opacity=req.bg_opacity,
        effect=req.effect, base_opacity=req.base_opacity, uppercase=req.uppercase,
        reveal=req.reveal, shadow=req.shadow,
    )
    if req.max_chars is not None:
        karaoke_opts["max_chars"] = max(1, min(40, int(req.max_chars)))
    if req.max_duration is not None:
        karaoke_opts["max_duration"] = max(0.5, min(5.0, float(req.max_duration)))
    if req.max_words is not None:
        karaoke_opts["max_words"] = req.max_words

    # Output video
    # We create a new file "subtitled_..."
    output_filename = f"subtitled_{generation_id}_{filename}"
    output_path = os.path.join(output_dir, output_filename)

    # Burning captions is FREE. They're table stakes for short-form — a clip
    # without them barely works on any platform — and the cost is nil: the SRT
    # comes from the transcript already sitting in metadata.json, and the burn is
    # a single short FFmpeg pass (4s on CPU for a 12s clip, 1-2s on the GPU).
    # Charging 2 minutes for that meant 10% of the whole free monthly quota per
    # captioned clip, roughly what generating the clip cost in the first place —
    # so people skipped it: only 9% of delivered clips had captions (prod audit,
    # 25-jul-2026). The endpoint is already gated by require_managed_entitlement
    # above, so this is not an open door.
    #
    # The dubbed path is the exception and keeps the charge: it runs a fresh
    # Whisper transcription over the translated audio, which is real work.
    is_dubbed = (filename.startswith("translated_") and req.words is None
                 and not caption_language and not caption_overrides)
    subtitle_minutes = (_cloud_config.subtitle_minutes_for(filename) if BILLING_ENABLED and is_dubbed else 0)
    reservation_id = await reserve_managed_action(
        request, subtitle_minutes, req.job_id, "subtitle")

    try:
        # 1. Generate SRT — from the existing transcript, or a fresh
        # transcription when the audio was dubbed (see the metering note above).
        if is_dubbed:
            print(f"🎙️ Dubbed video detected, transcribing audio for subtitles...")
            def run_transcribe_srt():
                if is_karaoke:
                    return generate_srt_from_video(input_path, srt_path, style="karaoke", **karaoke_opts)
                return generate_srt_from_video(input_path, srt_path)

            loop = asyncio.get_event_loop()
            try:
                success = await loop.run_in_executor(_EDIT_POOL, run_transcribe_srt)
            finally:
                # The ASR models must not stay resident in the API process:
                # they held 7.7 GB of VRAM idle (transcribe_backends.release_models).
                import transcribe_backends
                await loop.run_in_executor(None, transcribe_backends.release_models)
            if not success:
                raise HTTPException(status_code=400, detail="No words found for this clip range.")

            # 2. Burn Subtitles
            def run_burn():
                burn_subtitles(input_path, srt_path, output_path,
                               alignment=req.position, fontsize=req.font_size,
                               font_name=req.font_name, font_color=req.font_color,
                               border_color=req.border_color, border_width=req.border_width,
                               bg_color=req.bg_color, bg_opacity=req.bg_opacity)
            await loop.run_in_executor(_EDIT_POOL, run_burn)
        else:
            # Same code path the hook / edit / recut re-burn uses, so the look
            # recorded below is the look that was burned here.
            success = await asyncio.get_event_loop().run_in_executor(
                None, _burn_caption_style, input_path, output_path, srt_path,
                sub_transcript, sub_start, sub_end, caption_style, seam_ranges)
            if not success:
                raise HTTPException(status_code=400, detail="No words found for this clip range.")
        output_filename = await _apply_clip_bumpers(output_dir, output_filename, clip_data)
        output_filename = await _deliver(request, req.job_id, output_filename)
    except Exception as e:
        print(f"❌ Subtitle Error: {e}")
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(e, HTTPException):
            raise
        raise _failure(e, "Adding the captions") from e

    new_url = f"/videos/{req.job_id}/{output_filename}"
    edits = {"caption_words": caption_words or None, "caption_overrides": caption_overrides,
             "caption_language": caption_language}
    if speakers or 'caption_speakers' in clip_data:
        edits['caption_speakers'] = speakers
    updates = {"video_url": new_url, "caption_style": caption_style, **edits}
    clips[req.clip_index] = {**clip_data, **updates}
    try:
        write_json_atomic(json_files[0], data, indent=4)
    except OSError as exc:
        # Keep the previous delivery authoritative, including the fallback
        # for older jobs that have no saved filename in metadata yet.
        pattern = os.path.join(glob.escape(output_dir), "*" + glob.escape(os.path.basename(output_path)))
        for partial in [srt_path, *glob.glob(pattern)]:
            with suppress(OSError):
                os.unlink(partial)
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        print(f"⚠️ Could not persist captions for {req.job_id}/{req.clip_index}: {exc}")
        raise HTTPException(500, "Could not save the edited captions. Your previous clip is still available.") from exc

    if (view_clip := _result_clip(job, req.clip_index)) is not None:
        view_clip.update(updates)
    if reservation_id:
        await _metering.commit_reservation(reservation_id)

    _archive_clip_edit_bg(req.job_id, req.clip_index, output_filename)

    return {
        "success": True,
        "new_video_url": new_url,
        "caption_style": caption_style,
    }

class RemoveSubtitlesRequest(BaseModel):
    job_id: str
    clip_index: int
    input_filename: Optional[str] = None


@app.post("/api/subtitle/remove")
async def remove_subtitles(req: RemoveSubtitlesRequest, request: Request):
    """Return to the uncaptioned body and preserve any attached end card."""
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    _check_editor_rate(await _owner_id(request))
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _remove_subtitles_locked(req, request, job)


async def _remove_subtitles_locked(req, request, job):
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    clips = data.get('shorts', [])
    if req.clip_index < 0 or req.clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")

    # A file of THIS clip only (every derivation keeps the clean name as its
    # tail): any name of the job dir used to pass, "..", the metadata file or
    # a dotfile then became the clip's video_url.
    base_name = os.path.basename(json_files[0])[:-len("_metadata.json")]
    asked = os.path.basename(str(req.input_filename or "").split("?")[0])
    if asked and (asked.startswith(".") or not asked.endswith(f"{base_name}_clip_{req.clip_index + 1}.mp4")):
        raise HTTPException(status_code=400, detail="That file is not one of this clip's files.")
    filename = _served_clip_file(job, output_dir, base_name, clips[req.clip_index],
                                 req.clip_index, asked or None)

    # Same walk-back the burn path uses, so this undoes any number of restyles.
    filename = _clip_edit_body(output_dir, filename)
    filename = await asyncio.to_thread(_strip_burned_captions, output_dir, filename)

    if not os.path.exists(os.path.join(output_dir, filename)):
        raise HTTPException(status_code=404,
                            detail="The original clip is no longer available.")

    # Free plan: the un-captioned file is served through its wm_ copy, which
    # is reused when the clip shipped that way (no encode).
    filename = await _apply_clip_bumpers(output_dir, filename, clips[req.clip_index])
    filename = await _deliver(request, req.job_id, filename)
    new_url = f"/videos/{req.job_id}/{filename}"
    if (view_clip := _result_clip(job, req.clip_index)) is not None:
        view_clip['video_url'] = new_url
    try:
        clips[req.clip_index]['video_url'] = new_url
        data['shorts'] = clips
        write_json_atomic(json_files[0], data, indent=4)
    except Exception as e:
        print(f"⚠️ Failed to update metadata.json of {req.job_id} after removing captions: "
              f"{type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="The captions were removed but the change could "
                            "not be saved. Try again.") from e

    _archive_clip_edit_bg(req.job_id, req.clip_index, filename)
    return {"success": True, "new_video_url": new_url}


from hook_design import HookDesign


HOOK_DESIGN_TEXT_LIMIT = 240


class HookDesignPreviewRequest(BaseModel):
    width: int = Field(ge=64, le=8192)
    text: str = Field(default="", max_length=HOOK_DESIGN_TEXT_LIMIT)
    size: Literal["S", "M", "L"] = "M"
    cta_text: str = Field(default="", max_length=180)
    cta_size: Literal["S", "M", "L"] = "M"
    font: Optional[Literal["montserrat", "anton", "serif"]] = None
    design: HookDesign


@app.post("/api/hook/design-preview")
async def preview_hook_design(req: HookDesignPreviewRequest, request: Request):
    """Return the same artwork used by the text overlay renderer."""
    import base64
    import io

    user = await require_managed_entitlement(request)
    _check_editor_rate(user.id if user else None, bucket="hook-preview")
    design = req.design.model_dump()

    def artwork(text, size):
        if not text.strip():
            return None
        png = io.BytesIO()
        _, width, height = create_hook_image(text.strip(), int(req.width * 0.9), png,
                                             font_scale=HOOK_SIZE_SCALE[size], font=req.font,
                                             design=design)
        data = base64.b64encode(png.getvalue()).decode("ascii")
        return {"src": f"data:image/png;base64,{data}", "width": width, "height": height}

    def render():
        return {"opening": artwork(req.text, req.size), "closing": artwork(req.cta_text, req.cta_size)}

    result = await asyncio.to_thread(render)
    return JSONResponse(result, headers={"Cache-Control": "private, no-store"})


class ClosingTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=180)
    duration_seconds: float = Field(default=3, gt=0, le=15, allow_inf_nan=False)
    position: Literal["auto", "top", "center", "bottom"] = "auto"
    size: Literal["S", "M", "L"] = "M"


class HookRequest(BaseModel):
    job_id: str
    clip_index: int
    text: Optional[str] = ""
    input_filename: Optional[str] = None
    # auto (off the faces and the captions, hooks/hook_placement), or an
    # explicit top / center / bottom, which is drawn exactly there.
    position: Optional[str] = "auto"
    size: Optional[str] = "M" # S, M, L
    duration_seconds: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    style: Optional[str] = "pill"  # pill/classic/dark/yellow/red/outline/outline_yellow
    font: Optional[str] = None  # montserrat/anton/serif (hooks.HOOK_FONTS); None = the style's own
    design: Optional[HookDesign] = None
    cta: Optional[ClosingTextRequest] = None
    remove: Optional[bool] = False  # strip the burned hook instead of adding one


def _burn_clip_text(video_path, hook, *, ranges, has_captions, face_aware):
    """Render the editor's text from the clean clip and return the new path."""
    directory, filename = os.path.split(video_path)
    output_path = os.path.join(directory, f"hooked_{time.time_ns()}_{filename}")
    temp_path = os.path.join(directory, f"temp_hook_{uuid.uuid4().hex}.mp4")
    cta = hook.get("cta")
    options = dict(position=hook.get("position") or "auto",
                   font_scale=HOOK_SIZE_SCALE.get(hook.get("size"), 1.0),
                   duration=hook.get("duration_seconds"), style=hook.get("style") or "pill",
                   font=hook.get("font"), layout_ranges=ranges,
                   has_captions=has_captions, face_aware=face_aware)
    if hook.get("design"):
        options["design"] = HookDesign.model_validate(hook["design"]).model_dump()
    try:
        if cta:
            add_hook_and_cta_to_video(video_path, hook.get("text") or "", temp_path,
                                      cta=ClosingTextRequest.model_validate(cta).model_dump(),
                                      **options)
        else:
            add_hook_to_video(video_path, hook["text"], temp_path, **options)
        os.replace(temp_path, output_path)
    finally:
        with suppress(FileNotFoundError):
            os.remove(temp_path)
    with suppress(OSError):
        shutil.copyfile(layout_ranges.sidecar_path(video_path),
                        layout_ranges.sidecar_path(output_path))
    return output_path


def _recut_text_overlay(clip, metadata):
    hook = clip.get('auto_hook') or {}
    if not (hook.get('text') or hook.get('cta')):
        return None
    return functools.partial(
        _burn_clip_text, hook=hook, ranges=None,
        face_aware=visual_framing.resolve(metadata.get('framing_method', 'legacy')) == "legacy")


@app.post("/api/hook")
async def add_hook(req: HookRequest, request: Request):
    await require_managed_entitlement(request)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    if req.remove:
        _check_editor_rate(await _owner_id(request))
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _save_clip_text(req, request, job)


async def _save_clip_text(req: HookRequest, request: Request, job):
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))
    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    clips = data.get('shorts', [])
    if not 0 <= req.clip_index < len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")
    clip_data = clips[req.clip_index]
    base_name = os.path.basename(json_files[0]).removesuffix('_metadata.json')
    filename = _served_clip_file(job, output_dir, base_name, clip_data, req.clip_index,
                                 req.input_filename)
    if not os.path.isfile(os.path.join(output_dir, filename)):
        raise HTTPException(status_code=404, detail="Video file not found")

    text = (req.text or "").strip()
    if not req.remove and not (text or req.cta):
        raise HTTPException(status_code=400, detail="Enter an opening hook or a call to action.")
    hook = None
    if not req.remove:
        hook = {"text": text, "style": req.style, "font": req.font,
                "position": req.position, "size": req.size,
                "duration_seconds": req.duration_seconds}
        if req.design:
            if len(text) > HOOK_DESIGN_TEXT_LIMIT:
                raise HTTPException(status_code=400, detail=f"Custom hooks support up to {HOOK_DESIGN_TEXT_LIMIT} characters.")
            hook["design"] = req.design.model_dump()
        if req.cta:
            if not req.cta.text.strip():
                raise HTTPException(status_code=400, detail="Enter call-to-action text.")
            hook["cta"] = {**req.cta.model_dump(), "text": req.cta.text.strip()}

    # Captions are the last layer. Start from the clean picture and put them
    # back after replacing the opening and closing text.
    body = _clip_edit_body(output_dir, filename)
    uncaptioned = _strip_burned_captions(output_dir, body, materialize=False)
    had_captions = uncaptioned != body
    clean_name = _strip_burned_hook(output_dir, uncaptioned)
    input_path = os.path.join(output_dir, clean_name)
    if (not os.path.isfile(input_path) or watermarked.is_marked(clean_name)
            or re.match(r'^(?:subtitled_\d+_|hooked_\d+_|hook_)', clean_name)):
        raise HTTPException(status_code=409, detail="The clean render of this clip is unavailable.")

    reservation_id = None
    if hook is not None:
        minutes = _cloud_config.EDITOR_ACTION_MINUTES if BILLING_ENABLED else 0
        reservation_id = await reserve_managed_action(
            request, minutes, req.job_id, "hook")
    edited_path = None
    try:
        output_path = input_path
        if hook is not None:
            output_path = await asyncio.to_thread(
                _burn_clip_text, input_path, hook, ranges=clip_data.get('layout_ranges'),
                has_captions=had_captions,
                face_aware=visual_framing.resolve(data.get('framing_method', 'legacy')) == "legacy")
            edited_path = output_path
        if had_captions:
            captioned = await asyncio.to_thread(
                _reapply_captions, req.job_id, req.clip_index, output_path)
            if not captioned:
                raise HTTPException(status_code=409, detail="The clip's captions could not be reapplied.")
            output_path = captioned

        output_filename = await _apply_clip_bumpers(output_dir, os.path.basename(output_path), clip_data)
        output_filename = await _deliver(request, req.job_id, output_filename)
        new_url = f"/videos/{req.job_id}/{output_filename}"
        clip_data['video_url'] = new_url
        if hook is None:
            clip_data.pop('auto_hook', None)
        else:
            clip_data['auto_hook'] = hook
        write_json_atomic(json_files[0], data, indent=4)
    except Exception as e:
        if edited_path:
            for path in {edited_path, layout_ranges.sidecar_path(edited_path), output_path}:
                with suppress(OSError):
                    os.remove(path)
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        if isinstance(e, HTTPException):
            raise
        print(f"❌ Hook error: {e}")
        raise HTTPException(status_code=500, detail="Could not save the clip's text overlays.") from e

    if reservation_id:
        await _metering.commit_reservation(reservation_id)
    if 'ready_files' in job:
        job['ready_files'][req.clip_index] = output_filename
    for index, mem_clip in enumerate((job.get('result') or {}).get('clips') or []):
        if mem_clip.get('clip_index', index) == req.clip_index:
            mem_clip['video_url'] = new_url
            if hook is None:
                mem_clip.pop('auto_hook', None)
            else:
                mem_clip['auto_hook'] = hook
            break
    _archive_clip_edit_bg(req.job_id, req.clip_index, output_filename)
    return {"success": True, "new_video_url": new_url, "burned_hook": hook}

class TranslateRequest(BaseModel):
    job_id: str
    clip_index: int
    target_language: str
    source_language: Optional[str] = None
    input_filename: Optional[str] = None

@app.get("/api/translate/languages")
async def get_languages():
    """Return supported languages for translation."""
    return {"languages": get_supported_languages()}

@app.post("/api/translate")
async def translate_clip(
    req: TranslateRequest,
    request: Request,
    x_elevenlabs_key: Optional[str] = Header(None, alias="X-ElevenLabs-Key")
):
    """Translate a video clip to a different language using ElevenLabs dubbing."""
    x_elevenlabs_key = _provider_key(x_elevenlabs_key, "ELEVENLABS_API_KEY")
    if not x_elevenlabs_key:
        raise HTTPException(status_code=400, detail=(
            "No ElevenLabs key: add one under Settings → Server providers, or in this browser."
            if not BILLING_ENABLED else "Missing X-ElevenLabs-Key header"))

    # Validate target_language against the allowlist to prevent path traversal.
    # An unvalidated language code would be embedded directly in the output
    # filename; a value like "../other-job/clip" would escape output_dir.
    from translate import SUPPORTED_LANGUAGES as _SUPPORTED_LANGUAGES
    if req.target_language not in _SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported target_language '{req.target_language}'. "
                "Use the list_dub_languages endpoint to get valid codes."
            ),
        )

    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[req.job_id]
    await _assert_job_owner(request, job)
    _refuse_while_replacing(job, req.clip_index)
    lock = _rerender_locks.setdefault(req.job_id, asyncio.Lock())
    async with lock:
        return await _translate_clip_locked(req, request, job, x_elevenlabs_key)


async def _translate_clip_locked(req, request, job, x_elevenlabs_key):
    output_dir = os.path.join(OUTPUT_DIR, req.job_id)
    json_files = glob.glob(os.path.join(output_dir, "*_metadata.json"))

    if not json_files:
        raise HTTPException(status_code=404, detail="Metadata not found")

    with open(json_files[0], 'r') as f:
        data = json.load(f)

    clips = data.get('shorts', [])
    if req.clip_index < 0 or req.clip_index >= len(clips):
        raise HTTPException(status_code=404, detail="Clip not found")

    clip_data = clips[req.clip_index]

    # Video Path
    if req.input_filename:
        filename = _clip_input_name(output_dir, req.clip_index, req.input_filename)
    else:
        filename = clip_data.get('video_url', '').split('/')[-1]
        if not filename:
             base_name = os.path.basename(json_files[0]).replace('_metadata.json', '')
             filename = f"{base_name}_clip_{req.clip_index+1}.mp4"

    # The validated language and unique token keep dubbed exports immutable.
    filename = _clip_edit_body(output_dir, filename)
    input_path = os.path.join(output_dir, filename)
    if not os.path.isfile(input_path) and clean_twin.available(output_dir, filename):
        await asyncio.to_thread(clean_twin.materialize, output_dir, filename)
    if not os.path.isfile(input_path):
        raise HTTPException(status_code=404, detail="Video file not found")
    base, ext = os.path.splitext(filename)
    safe_lang = os.path.basename(req.target_language)
    output_filename = f"translated_{safe_lang}_{uuid.uuid4().hex[:12]}_{base}{ext}"
    output_path = os.path.join(output_dir, output_filename)

    try:
        # Run translation in thread pool (blocking API calls)
        def run_translate():
            return translate_video(
                video_path=input_path,
                output_path=output_path,
                target_language=req.target_language,
                api_key=x_elevenlabs_key,
                source_language=req.source_language,
            )

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_EDIT_POOL, run_translate)

    except Exception as e:
        print(f"❌ Translation Error: {e}")
        raise _failure(e, "Dubbing the clip") from e

    # AI Act art. 50(2): the voice in this file was synthesised, so the file
    # says so in a way a machine can read. Best-effort by design — see
    # ffmpeg_utils.mark_ai_generated.
    from ffmpeg_utils import mark_ai_generated
    await loop.run_in_executor(
        None, lambda: mark_ai_generated(output_path, "AI voice dubbing"))

    output_filename = await _apply_clip_bumpers(output_dir, output_filename, clip_data)
    await loop.run_in_executor(
        None, lambda: mark_ai_generated(os.path.join(output_dir, output_filename), "AI voice dubbing"))
    output_filename = await _deliver(request, req.job_id, output_filename)
    await loop.run_in_executor(
        None, lambda: mark_ai_generated(os.path.join(output_dir, output_filename), "AI voice dubbing"))

    # Update InMemory Jobs
    if (view_clip := _result_clip(job, req.clip_index)) is not None:
        view_clip['video_url'] = f"/videos/{req.job_id}/{output_filename}"

    # Update Metadata on Disk
    try:
        if req.clip_index < len(clips):
            clips[req.clip_index]['video_url'] = f"/videos/{req.job_id}/{output_filename}"
            data['shorts'] = clips
            write_json_atomic(json_files[0], data, indent=4)
            print(f"✅ Metadata updated with translated video for clip {req.clip_index}")
    except Exception as e:
        print(f"⚠️ Failed to update metadata.json: {e}")

    _archive_clip_edit_bg(req.job_id, req.clip_index, output_filename)

    return {
        "success": True,
        "new_video_url": f"/videos/{req.job_id}/{output_filename}"
    }

class PublishingSettings(BaseModel):
    source_credit_url: Optional[HttpUrl] = None


async def _publishing_project(job_id, request):
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Project not found")
    await _ensure_job_files(job_id, request)
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Project not found")
    await _assert_job_owner(request, job)
    path = next(Path(OUTPUT_DIR, job_id).glob("*_metadata.json"), None)
    if path is None:
        raise HTTPException(status_code=404, detail="Project metadata not found")
    return job, path


@app.get("/api/projects/{job_id}/publishing")
async def get_publishing_settings(job_id: str, request: Request):
    _, path = await _publishing_project(job_id, request)
    return PublishingSettings.model_validate(json.loads(path.read_text()).get("publishing") or {}).model_dump(mode="json")


@app.put("/api/projects/{job_id}/publishing")
async def save_publishing_settings(job_id: str, req: PublishingSettings, request: Request):
    await require_managed_entitlement(request)
    job, path = await _publishing_project(job_id, request)
    lock = _rerender_locks.setdefault(job_id, asyncio.Lock())
    async with lock:
        data = json.loads(path.read_text())
        settings = req.model_dump(mode="json")
        data["publishing"] = settings
        write_json_atomic(path, data, indent=2)
        _archive_metadata_edit_bg(job_id, data)
    return settings


import social_platforms


class SocialPostRequest(BaseModel):
    job_id: str
    clip_index: int
    api_key: Optional[str] = None  # BYOK; ignored for managed users
    user_id: Optional[str] = None  # BYOK profile; ignored for managed users
    platforms: List[str]  # social_platforms.PLATFORMS
    # Optional overrides if frontend wants to edit them
    title: Optional[str] = None
    description: Optional[str] = None
    scheduled_date: Optional[str] = None # ISO-8601 string
    timezone: Optional[str] = "UTC"
    source_credit_url: Optional[HttpUrl] = None
    pinterest_board_id: Optional[str] = Field(default=None, pattern=social_platforms.PINTEREST_BOARD_ID)
    render_id: Optional[str] = Field(default=None, max_length=36)

import httpx


def _post_video_blocking(url, headers, data, file_path, filename, timeout):
    """Multipart POST of a video to Upload-Post. Blocking: call it through
    asyncio.to_thread from a request handler, never inline."""
    with open(file_path, "rb") as f, httpx.Client(timeout=timeout) as client:
        return client.post(url, headers=headers, data=data, files={"video": (filename, f, "video/mp4")})


from social_platforms import YOUTUBE_TITLE_MAX, youtube_title  # noqa: F401  (re-exported)


def _checked_platforms(platforms) -> List[str]:
    """The request's platforms, or a 400 naming the ones OpenShorts does not post to."""
    bad = social_platforms.unknown(platforms)
    if bad or not platforms:
        raise HTTPException(status_code=400, detail=(
            f"Unsupported platform: {', '.join(map(str, bad))}. " if bad else "No platform chosen. ")
            + f"Choose from {', '.join(social_platforms.PLATFORMS)}.")
    return social_platforms.clean(platforms)


async def _platforms_needing_reconnect(profile, platforms):
    """Requested platforms whose Upload-Post login has expired (reauth_required).

    Upload-Post accepts an async upload to such an account and fails it later,
    out of sight: "it worked once and never again" (cancel survey, 1-oct-2026).
    Fail-open: any error reading the accounts lets the upload go ahead.
    """
    try:
        from cloud.autopilot import fetch_social_accounts
        accounts = await fetch_social_accounts(profile)
    except Exception:
        return []
    return [p for p in platforms if (accounts.get(p) or {}).get("reauth_required")]


# Posts through the managed Upload-Post account, per owner: monotonic times of
# the last hour. In memory: a restart forgets them, which only ever errs in the
# user's favour.
_social_post_times: dict = {}


async def _check_social_post_rate(request):
    """429 past SOCIAL_POSTS_PER_HOUR (any plan). Cloud only; counts the post
    being attempted."""
    if not BILLING_ENABLED:
        return
    user = await _user_from_request(request)
    if user is None:
        return
    key = str(user.id)
    now = time.monotonic()
    times = _social_post_times.setdefault(key, [])
    times[:] = [t for t in times if now - t < 3600]
    if len(times) >= _cloud_config.SOCIAL_POSTS_PER_HOUR:
        raise HTTPException(status_code=429, detail=(
            f"You have sent {len(times)} posts in the last hour, the most allowed. "
            "Please wait a few minutes and try again."))
    times.append(now)


# Posting to socials is part of the paid plans. A free account gets
# FREE_SOCIAL_POSTS posts in total to try it, counted as zero-minute ledger rows
# so a restart or a second instance cannot reset them; past them every post is
# a 402 the dashboard turns into the plans modal. A post that fails before
# Upload-Post takes it gives its try back.
FREE_POST_JOB_TYPE = "social_post"
_free_post_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


async def _claim_free_post(request, job_id):
    """``(ledger_id, posts_left)`` for a free account's post, ``(None, None)``
    for a paid plan or self-host; a 402 once the free posts are used."""
    if not BILLING_ENABLED:
        return None, None
    user = await _user_from_request(request)
    if user is None or getattr(user, "plan", None) != "free":
        return None, None
    if getattr(user, "has_topup", False):
        return None, None  # bought minutes count as paid
    allowance = _cloud_config.FREE_SOCIAL_POSTS
    lock = _free_post_locks.setdefault(str(user.id), asyncio.Lock())
    async with lock:
        claim = getattr(_metering, "claim_free_action", None)
        if claim is not None:
            # Count and record in one transaction under the user's row lock:
            # the asyncio lock covers one process only, and during a deploy
            # handover two engines share the database.
            ledger_id, used = await claim(user.id, job_id, FREE_POST_JOB_TYPE, allowance)
        else:
            used = await _metering.free_actions_total(user.id, FREE_POST_JOB_TYPE)
            ledger_id = None
        if ledger_id is None and used >= allowance:
            raise HTTPException(status_code=402, detail={
                "error": "post_requires_plan",
                "free_posts": allowance,
                "message": (f"Posting to your socials is part of the paid plans, and this account "
                            f"has used its {allowance} free posts. Pick a plan to keep posting."),
                "upgrade_url": upgrade_url("post_wall"),
            })
        if ledger_id is None:
            ledger_id = await _metering.record_free_action(user.id, job_id, FREE_POST_JOB_TYPE)
    return ledger_id, allowance - used - 1


async def _give_back_free_post(ledger_id):
    if not ledger_id:
        return
    try:
        await _metering.undo_free_action(ledger_id)
    except Exception as e:
        print(f"⚠️ Could not give back free post {ledger_id}: {type(e).__name__}: {e}")


@app.post("/api/social/post")
async def post_to_socials(req: SocialPostRequest, request: Request):
    req.platforms = _checked_platforms(req.platforms)
    await _ensure_job_files(req.job_id, request)
    if req.job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    # Resolve the Upload-Post key + profile. For managed users the server key is
    # used and their own profile is forced (body api_key / user_id are ignored).
    upload_key, forced_profile = await resolve_upload_post(request, req.api_key)
    if not upload_key:
        raise HTTPException(status_code=400, detail="Missing Upload-Post API key")
    post_user = resolve_post_profile(forced_profile, req.user_id)

    # The awaits above can let cleanup or an account delete drop the job.
    job = jobs.get(req.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    if not isinstance(job.get('result'), dict) or 'clips' not in job['result']:
        raise HTTPException(status_code=400, detail="Job result not available")
    clip = next((item for index, item in enumerate(job['result']['clips'])
                 if item.get('clip_index', index) == req.clip_index), None)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")
    rendered = None
    if req.render_id is not None:
        record = await asyncio.to_thread(operation_status.read, OUTPUT_DIR,
                                         operation_status.RENDER, req.render_id)
        if (record is None or record["job_id"] != req.job_id or record["clip_index"] != req.clip_index):
            raise HTTPException(404, "Rendered clip not found")
        await _assert_job_owner(request, record)
        rendered = _rendered_file(record)
        if rendered is None:
            raise HTTPException(409, "Finish rendering the edited clip before publishing.")
    credit_url = req.source_credit_url
    if "source_credit_url" not in req.model_fields_set:
        meta = next(Path(OUTPUT_DIR, req.job_id).glob("*_metadata.json"), None)
        if meta:
            credit_url = (json.loads(meta.read_text()).get("publishing") or {}).get("source_credit_url")
    await _check_social_post_rate(request)
    if "pinterest" in req.platforms:
        try:
            await social_platforms.validate_pinterest_board(upload_key, post_user, req.pinterest_board_id)
        except social_platforms.PinterestBoardError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    if BILLING_ENABLED and forced_profile:
        stale = await _platforms_needing_reconnect(post_user, req.platforms)
        if stale:
            print(f"[social-post-failed] request=none platform={','.join(stale)} "
                  f"status=reauth_required message='refused before upload: reconnect needed'")
            names = ", ".join(social_platforms.label(p) for p in stale)
            raise HTTPException(status_code=409, detail=(
                f"Reconnect {names} first: its login has expired, so the post would "
                "fail. Use \"connect socials\" and try again."))

    free_claim, free_left = await _claim_free_post(request, req.job_id)
    try:
        # Video URL is relative /videos/..., we need absolute file path
        # clip['video_url'] is like "/videos/{job_id}/{filename}"
        # We constructed it as: f"/videos/{job_id}/{clip_filename}"
        # And file is at f"{OUTPUT_DIR}/{job_id}/{clip_filename}"
        
        filename = clip['video_url'].split('/')[-1]
        file_path = os.path.join(OUTPUT_DIR, req.job_id, filename)

        if rendered is not None:
            filename, file_path = rendered.name, str(rendered)
        elif not os.path.exists(file_path):
            # The recorded file is not there (an edit that failed used to
            # record a name it never wrote): post the newest file this clip
            # does have, and point the clip back at it.
            job_dir = os.path.join(OUTPUT_DIR, req.job_id)
            meta_files = glob.glob(os.path.join(job_dir, "*_metadata.json"))
            if meta_files:
                base_name = os.path.basename(meta_files[0]).replace('_metadata.json', '')
                newest = _canonical_clip_file(job_dir, base_name, req.clip_index)
                if os.path.exists(os.path.join(job_dir, newest)):
                    filename, file_path = newest, os.path.join(job_dir, newest)
                    clip['video_url'] = f"/videos/{req.job_id}/{newest}"
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Video file not found")

        # Construct parameters for Upload-Post API
        # Fallbacks
        final_title = req.title or clip.get('title', 'Viral Short')
        final_description = req.description or clip.get('video_description_for_instagram') or clip.get('video_description_for_tiktok') or "Check this out!"
        if clip.get("campaign"):
            try:
                final_description = campaigns.for_posting(clip["campaign"], req.platforms, final_description)
            except campaigns.CampaignError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        
        # Prepare form data
        url = "https://api.upload-post.com/api/upload"
        headers = {
            "Authorization": f"Apikey {upload_key}"
        }

        # Prepare data as dict (httpx handles lists for multiple values)
        data_payload = {
            "user": post_user,
            "title": final_title,
            "platform[]": req.platforms, # Pass list directly
            "async_upload": "true"  # Enable async upload
        }

        # Add scheduling if present
        if req.scheduled_date:
            data_payload["scheduled_date"] = req.scheduled_date
            if req.timezone:
                data_payload["timezone"] = req.timezone
        
        data_payload.update(social_platforms.upload_fields(
            req.platforms, title=final_title, description=final_description,
            yt_title=req.title or clip.get('video_title_for_youtube_short', final_title),
            pinterest_board_id=req.pinterest_board_id, source_credit_url=credit_url,
            tiktok_post_mode=TIKTOK_POST_MODE))

        # The upload is a blocking multipart POST of the whole clip (tens of
        # seconds for TikTok+YouTube). Run inline, it froze the event loop:
        # 23-sep-2026 19:47:48 UTC one post stalled every request, /health
        # included, for 42 s and the uptime monitor paged "openshorts-api
        # down". It runs in a worker thread so the API keeps answering.
        print(f"📡 Sending to Upload-Post for platforms: {req.platforms}")
        response = await asyncio.to_thread(
            _post_video_blocking, url, headers, data_payload, file_path, filename, 120.0
        )

        if response.status_code not in [200, 201, 202]:
             raise _vendor_error(response, "take the post")

        out = response.json()
        if isinstance(out, dict) and out.get("request_id"):
            owner = job.get("user_id") if BILLING_ENABLED else None
            try:
                await asyncio.to_thread(operation_status.save, OUTPUT_DIR, operation_status.SOCIAL_POST,
                                        str(out["request_id"]), {"user_id": str(owner) if owner is not None else None})
            except Exception as error:
                # Upload-Post already accepted the file. Report the lost status
                # tracking without turning a successful submission into a retry.
                print(f"⚠️ Could not save social post status ownership ({type(error).__name__})")
                out["status_tracking"] = False
            _learn(lambda: learning.record_post(req.job_id, clip, out["request_id"]))
        if isinstance(out, dict) and free_left is not None:
            out["free_posts_left"] = free_left
        return out

    except HTTPException:
        await _give_back_free_post(free_claim)
        raise
    except Exception as e:
        await _give_back_free_post(free_claim)
        print(f"❌ Social Post Exception: {e}")
        raise _failure(e, "Posting the clip") from e


# Posting through the user's own Postiz (postiz_publish.py): self-hosted only.
# The Cloud posts through its managed Upload-Post account, where the free-post
# allowance and plan checks live; these routes do not exist there.
class PostizPostRequest(BaseModel):
    job_id: str = Field(max_length=64)
    clip_index: int = Field(ge=0)
    channel_ids: List[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        min_length=1, max_length=postiz_publish.MAX_CHANNELS)
    title: str = Field(default="", max_length=300)
    text: str = Field(default="", max_length=5000)
    mode: Literal["now", "schedule", "draft"] = "now"
    scheduled_date: Optional[datetime] = None
    private: bool = False
    render_id: Optional[str] = Field(default=None, max_length=36)


def _postiz_available():
    if BILLING_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")


@app.get("/api/postiz/channels")
async def postiz_channels(request: Request):
    """The channels connected in the configured Postiz."""
    _postiz_available()
    if not postiz_publish.configured():
        return {"configured": False, "channels": []}
    try:
        found = await asyncio.to_thread(postiz_publish.channels)
    except postiz_publish.PostizError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"configured": True, "channels": found}


@app.post("/api/postiz/post")
async def postiz_post(req: PostizPostRequest, request: Request):
    """Upload one clip (or its finished edit) to Postiz and post, schedule or
    draft it on the chosen channels."""
    _postiz_available()
    if not _JOB_ID_RE.fullmatch(req.job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    await _ensure_job_files(req.job_id, request)
    job = jobs.get(req.job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    await _assert_job_owner(request, job)
    clips = (job.get("result") or {}).get("clips") if isinstance(job.get("result"), dict) else None
    clip = next((item for index, item in enumerate(clips or [])
                 if item.get("clip_index", index) == req.clip_index), None)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")
    job_dir = os.path.join(OUTPUT_DIR, req.job_id)
    if req.render_id is not None:
        record = await asyncio.to_thread(operation_status.read, OUTPUT_DIR,
                                         operation_status.RENDER, req.render_id)
        if record is None or record["job_id"] != req.job_id or record["clip_index"] != req.clip_index:
            raise HTTPException(404, "Rendered clip not found")
        rendered = _rendered_file(record)
        if rendered is None:
            raise HTTPException(409, "Finish rendering the edited clip before publishing.")
        filename, file_path = rendered.name, str(rendered)
    else:
        filename = os.path.basename(str(clip.get("video_url") or ""))
        file_path = os.path.join(job_dir, filename)
        if not filename or not os.path.isfile(file_path):
            meta_files = glob.glob(os.path.join(job_dir, "*_metadata.json"))
            if meta_files:
                base_name = os.path.basename(meta_files[0]).replace("_metadata.json", "")
                filename = _canonical_clip_file(job_dir, base_name, req.clip_index)
                file_path = os.path.join(job_dir, filename)
        if not filename or not os.path.isfile(file_path):
            raise HTTPException(status_code=404, detail="Video file not found")
    when = req.scheduled_date
    if when is not None and when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    title = req.title.strip() or clip.get("video_title_for_youtube_short") or clip.get("title") or ""
    text = req.text if req.text.strip() else (clip.get("video_description_for_instagram")
                                              or clip.get("video_description_for_tiktok") or title)
    allowed = None
    if clip.get("campaign"):
        # The channels' platforms are checked by postiz_publish against the
        # list Postiz gives, before the upload.
        try:
            text = campaigns.for_posting(clip["campaign"], (), text)
            allowed = campaigns.parse(clip["campaign"])["settings"]["platforms"]
        except campaigns.CampaignError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        result = await asyncio.to_thread(
            postiz_publish.publish, file_path, filename, req.channel_ids, text, title,
            req.mode, when if req.mode != "now" else None, not req.private,
            **({"platforms": allowed} if allowed is not None else {}))
    except postiz_publish.PostizError as exc:
        print(f"⚠️ Postiz post for {req.job_id} failed: {exc}")
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return result


@app.get("/api/social/post-status/{request_id}")
async def social_post_status(request_id: str, request: Request):
    """Where an async upload started by /api/social/post really ended up.

    A 200 from the upload only means Upload-Post accepted the file; the post
    itself can still fail per platform, and the dashboard used to say "Posted
    successfully!" either way.
    """
    if len(request_id) > 200:
        return {"status": "unknown"}
    record = await asyncio.to_thread(operation_status.read, OUTPUT_DIR, operation_status.SOCIAL_POST, request_id)
    if record is None or (BILLING_ENABLED and record["user_id"] is None):
        return {"status": "unknown"}
    await _assert_job_owner(request, record)
    upload_key, _ = await resolve_upload_post(request, None)
    if not upload_key:
        return {"status": "unknown"}
    try:
        async with social_platforms.upload_post_client(20.0) as client:
            resp = await client.get("https://api.upload-post.com/api/uploadposts/status",
                                    headers={"Authorization": f"Apikey {upload_key}"},
                                    params={"request_id": request_id})
        if resp.status_code == 404:
            return {"status": "unknown"}
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid publishing status")
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, "Publishing status is temporarily unavailable.", headers={"Retry-After": "5"}) from error
    rows = data.get("results")
    results = [
        {"platform": r.get("platform"), "success": r.get("success"),
         "message": r.get("message") or r.get("error")}
        for r in (rows if isinstance(rows, list) else []) if isinstance(r, dict)
    ]
    status = data.get("status") or "unknown"
    _log_post_failures(request_id, status, results)
    return {"status": status, "results": results}


# request_ids whose failure is already in the log: the dashboard polls every
# 5 s, so the same failed post would otherwise be logged a dozen times.
_logged_post_failures: set = set()


def _log_post_failures(request_id, status, results):
    """One greppable line per failed platform of a post ("[social-post-failed]").

    The dashboard shows the reason to the user, but nothing kept it server-side:
    12 failures in a day (mostly TikTok, 25-oct-2026) left no trace of why.
    Platform, Upload-Post status and its message only: no user data.
    """
    failed = [r for r in results if r.get("success") is False]
    if status == "failed" and not failed:
        failed = [{"platform": "all", "message": "status failed without per-platform results"}]
    if not failed or request_id in _logged_post_failures:
        return
    if len(_logged_post_failures) > 5000:
        _logged_post_failures.clear()
    _logged_post_failures.add(request_id)
    for r in failed:
        msg = " ".join(str(r.get("message") or "").split())[:300]
        print(f"[social-post-failed] request={request_id} platform={r.get('platform')} "
              f"status={status} message={msg!r}")

SOCIAL_PLATFORMS = social_platforms.PLATFORMS


async def _managed_social_user(request, api_key, profile):
    """The caller's own profile and what it has connected, fetched alone (the
    account-wide list holds every user's profile). With no profile yet there is
    nothing to fetch: the name it will get is returned with nothing connected,
    and the connect page creates it."""
    if not profile:
        user = await _user_from_request(request)
        name = cloud.social_profiles.profile_username_for(user.id)
        return {"profiles": [{"username": name, "connected": []}]}
    async with social_platforms.upload_post_client(30.0) as client:
        resp = await client.get(f"https://api.upload-post.com/api/uploadposts/users/{profile}",
                                headers={"Authorization": f"Apikey {api_key}"})
    if resp.status_code == 404:
        return {"profiles": [{"username": profile, "connected": []}]}
    if resp.status_code != 200:
        raise _vendor_error(resp, "load your social profile")
    socials = ((resp.json() or {}).get("profile") or {}).get("social_accounts") or {}
    connected = [p for p in SOCIAL_PLATFORMS if isinstance(socials.get(p), dict)]
    return {"profiles": [{"username": profile, "connected": connected}]}


@app.get("/api/social/user")
async def get_social_user(request: Request):
    """Proxy to fetch user profiles from Upload-Post.

    BYOK: uses the caller's key and returns all profiles on that account.
    Managed: uses the server key but returns ONLY the caller's own profile.
    """
    api_key, forced_profile = await resolve_upload_post(request, None)
    if not api_key:
         raise HTTPException(status_code=400, detail="Missing X-Upload-Post-Key header")

    if BILLING_ENABLED:
        return await _managed_social_user(request, api_key, forced_profile)

    url = "https://api.upload-post.com/api/uploadposts/users"
    print(f"🔍 Fetching User ID from: {url}")
    headers = {"Authorization": f"Apikey {api_key}"}
    
    async with social_platforms.upload_post_client(30.0) as client:
        try:
            resp = await client.get(url, headers=headers)
            if resp.status_code != 200:
                print(f"❌ Upload-Post User Fetch Error: HTTP {resp.status_code} {resp.text[:200]}")
                if resp.status_code in (401, 403):
                    raise HTTPException(status_code=401, detail="Upload-Post refused the API key: check it in settings.")
                raise HTTPException(status_code=502, detail=f"Upload-Post could not list profiles (HTTP {resp.status_code}).")

            data = resp.json()
            # Never log the body: on the managed key it lists every profile
            # on the account (usernames, redirect URLs), ~2 MB per call.
            _n = len(data.get('profiles') or []) if isinstance(data, dict) else 0
            print(f"🔍 Upload-Post users: {_n} profiles")
            
            # The structure is {'success': True, 'profiles': [{'username': '...'}, ...]}
            profiles_list = []
            if isinstance(data, dict):
                 raw_profiles = data.get('profiles', [])
                 if isinstance(raw_profiles, list):
                     for p in raw_profiles:
                         username = p.get('username') if isinstance(p, dict) else None
                         if username:
                             # Determine connected platforms
                             socials = p.get('social_accounts') or {}
                             if not isinstance(socials, dict):
                                 socials = {}
                             connected = []
                             # Check typical platforms
                             for platform in SOCIAL_PLATFORMS:
                                 account_info = socials.get(platform)
                                 # If it's a dict and typically has data, or just not empty string
                                 if isinstance(account_info, dict):
                                     connected.append(platform)
                             
                             profiles_list.append({
                                 "username": username,
                                 "connected": connected
                             })
            
            # Managed users must only ever see their own profile.
            if forced_profile is not None:
                profiles_list = [p for p in profiles_list if p.get("username") == forced_profile]

            if not profiles_list:
                # Fallback if no profiles found
                return {"profiles": [], "error": "No profiles found"}

            return {"profiles": profiles_list}

        except HTTPException:
            # Its own refusals above keep their status: a bad key used to
            # come back as a 500 carrying the vendor's raw answer.
            raise
        except (httpx.HTTPError, ValueError) as e:
            print(f"❌ Upload-Post User Fetch Error: {type(e).__name__}")
            raise HTTPException(status_code=502, detail="Could not reach Upload-Post to list profiles.") from e


# --- Social analytics (thin proxies over Upload-Post) ---
# Read-only mirrors of the posting flow above: managed users are locked to their
# own profile (the body/query profile is ignored), BYOK callers bring their own
# key and pick the profile with ?user=.

# Separate bucket from _probe_times: analytics polling must not eat into the
# metering-probe allowance, and vice versa. Protects the managed Upload-Post
# key's vendor rate limits from a runaway polling loop.
_analytics_times: dict = {}  # user_id -> [monotonic timestamps]
ANALYTICS_PER_HOUR = 60


def _check_analytics_rate(user_id):
    now = time.monotonic()
    times = _analytics_times.setdefault(str(user_id), [])
    times[:] = [t for t in times if now - t < 3600]
    if len(times) >= ANALYTICS_PER_HOUR:
        raise HTTPException(status_code=429,
                            detail="Too many analytics requests this hour. Please slow down.")
    times.append(now)


async def _social_analytics_auth(request: Request, byok_profile: Optional[str]):
    api_key, forced_profile = await resolve_upload_post(request, None)
    if not api_key:
        if BILLING_ENABLED:
            # Signed-in free user (or no auth at all): social posting is
            # paid-only in cloud, so there are no posts to measure either.
            raise payment_required("no_plan", "Social analytics needs an active OpenShorts plan.")
        raise HTTPException(status_code=400, detail="Missing X-Upload-Post-Key header")
    if forced_profile:
        user = await _user_from_request(request)
        if user:
            _check_analytics_rate(user.id)
    return api_key, resolve_post_profile(forced_profile, byok_profile)


async def _upload_post_get(api_key: str, url: str, params: dict):
    headers = {"Authorization": f"Apikey {api_key}"}
    async with social_platforms.upload_post_client(60.0) as client:
        resp = await client.get(url, headers=headers, params=params)
    if resp.status_code != 200:
        raise _vendor_error(resp, "load the data")
    return resp.json()


@app.get("/api/social/pinterest-boards")
async def social_pinterest_boards(request: Request, user: Optional[str] = None):
    api_key, profile = await _social_analytics_auth(request, user)
    try:
        boards = await social_platforms.pinterest_boards(api_key, profile)
    except social_platforms.PinterestBoardError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {"boards": boards}


@app.get("/api/social/analytics")
async def social_profile_analytics(
    request: Request,
    platforms: str = "tiktok,instagram,youtube",
    user: Optional[str] = None,
):
    """Aggregated profile analytics: followers, views, engagement per platform."""
    api_key, profile = await _social_analytics_auth(request, user)
    return await _upload_post_get(
        api_key,
        f"https://api.upload-post.com/api/analytics/{profile}",
        {"platforms": platforms},
    )


@app.get("/api/social/analytics/posts")
async def social_post_analytics(
    request: Request,
    platform: Optional[str] = None,
    limit: Optional[int] = None,
    cursor: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    user: Optional[str] = None,
):
    """Per-post metrics for the profile's published posts (Upload-Post cache)."""
    api_key, profile = await _social_analytics_auth(request, user)
    params = {"user": profile}
    for key, value in (("platform", platform), ("limit", limit),
                       ("cursor", cursor), ("since", since), ("until", until)):
        if value is not None:
            params[key] = value
    result = await _upload_post_get(
        api_key,
        "https://api.upload-post.com/api/uploadposts/post-analytics/cached",
        params,
    )
    # Self-host: the views of clips posted from here teach the ranking (learning.py).
    _learn(lambda: learning.sync_views(_analytics_rows(result)))
    return result


def _analytics_rows(result):
    """The post rows of an Upload-Post analytics answer, whatever it wraps them in."""
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        for value in result.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return []


def _learn(action):
    """Run a learning.py update; it must never fail or slow a request."""
    if not BILLING_ENABLED:
        learning.enqueue(action)


@app.get("/api/learning")
async def learning_status(request: Request):
    """What the ranking has learned from this install's picks and views."""
    if BILLING_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")
    return await asyncio.to_thread(learning.status)


_PERIOD_DAYS = {"last_day": 1, "last_week": 7, "last_month": 30,
                "last_3months": 90, "last_year": 365}


@app.get("/api/social/analytics/impressions")
async def social_total_impressions(
    request: Request,
    period: Optional[str] = None,     # last_day | last_week | last_month | last_3months | last_year
    start_date: Optional[str] = None,  # YYYY-MM-DD
    end_date: Optional[str] = None,
    platform: Optional[str] = None,
    breakdown: Optional[bool] = None,
    user: Optional[str] = None,
):
    """Views of the posts published through OpenShorts in a window.

    Computed by aggregating the profile-scoped post cache instead of proxying
    Upload-Post's /total-impressions: that endpoint echoes the requested
    profile but returns account-wide numbers (observed 2026-08-21 — a profile
    with zero posts got 85K Instagram impressions), which for managed users
    would leak other tenants' aggregates. The cache endpoint IS scoped by
    ?user=, but its ``since`` is the snapshot date and it carries the creator's
    native posts too: social_metrics.summarise keeps only our posts published
    in the window, latest snapshot each.
    """
    import social_metrics

    days = _PERIOD_DAYS.get(period or "", 30)
    window_start = (datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
                    if start_date else datetime.now(timezone.utc) - timedelta(days=days))

    try:
        api_key, profile = await _social_analytics_auth(request, user)
    except HTTPException as exc:
        # Cloud user who never connected a social account: the profile is
        # only created on "connect socials", so there is nothing published
        # to measure. Answer the empty card instead of a 409.
        if exc.status_code != 409:
            raise
        return {"profile_username": None, **social_metrics.summarise([], window_start),
                "refreshing": False}
    # A post published in the window can only have been captured after it.
    params = {"user": profile, "since": window_start.strftime("%Y-%m-%d"), "limit": 200}
    if end_date:
        params["until"] = end_date
    if platform:
        params["platform"] = platform

    rows = []
    for _page in range(5):  # 1000 rows is far beyond any real profile window
        data = await _upload_post_get(
            api_key,
            "https://api.upload-post.com/api/uploadposts/post-analytics/cached",
            params,
        )
        rows.extend(data.get("posts") or data.get("data") or data.get("items") or [])
        cursor = data.get("next_cursor")
        if not cursor or not data.get("has_more"):
            break
        params["cursor"] = cursor

    summary = social_metrics.summarise(rows, window_start)
    refreshing = False
    if BILLING_ENABLED and social_metrics.refresh_due(summary["updated_at"]):
        refreshing = _start_post_metrics_refresh(api_key, profile, window_start)
    return {"profile_username": profile, **summary, "refreshing": refreshing}


# Live re-reads of a profile's recent posts, so the snapshot cache the card sums
# moves forward (social_metrics.REFRESH_AFTER explains why it otherwise froze).
# One refresh at a time across the process: every live read spends the managed
# account's shared rate budget. Per profile, at most one attempt per window.
_metrics_refresh_lock = asyncio.Lock()
_metrics_refresh_tried: dict = {}
_METRICS_REFRESH_RETRY_SECONDS = 6 * 3600


def _start_post_metrics_refresh(api_key, profile, since) -> bool:
    now = time.monotonic()
    last = _metrics_refresh_tried.get(profile)
    if last is not None and now - last < _METRICS_REFRESH_RETRY_SECONDS:
        return False
    _metrics_refresh_tried[profile] = now
    asyncio.create_task(_refresh_post_metrics(api_key, profile, since))
    return True


async def _refresh_post_metrics(api_key, profile, since):
    import social_metrics
    from cloud.social_profiles import profile_token
    async with _metrics_refresh_lock:
        try:
            token = await profile_token(profile)
            if not token:
                return
            history = []
            async with httpx.AsyncClient(timeout=60.0) as client:
                for page in range(1, 6):
                    resp = await client.get(
                        "https://api.upload-post.com/api/uploadposts/history",
                        headers={"Authorization": f"Bearer {token}"},
                        params={"page": page, "limit": 100})
                    if resp.status_code != 200:
                        break
                    rows = resp.json().get("history") or []
                    history.extend(rows)
                    oldest = rows[-1].get("upload_timestamp") if rows else None
                    if len(rows) < 100 or (oldest and str(oldest) < since.isoformat()):
                        break
                ids = social_metrics.request_ids_to_refresh(history, since)
                done = 0
                for rid in ids:
                    resp = await client.get(
                        f"https://api.upload-post.com/api/uploadposts/post-analytics/{rid}",
                        headers={"Authorization": f"Apikey {api_key}"}, timeout=90.0)
                    if resp.status_code == 429:
                        break  # shared budget spent: the next window carries on
                    done += 1
                    await asyncio.sleep(0.5)
            print(f"[social-metrics] {profile}: refreshed {done}/{len(ids)} post(s)")
        except Exception as e:
            print(f"[social-metrics] {profile}: refresh failed ({e})")


async def _scheduled_posts_for(api_key: str, profile: str) -> list:
    """The caller's pending scheduled posts.

    Ask Upload-Post to filter upstream and verify the profile on every returned
    row. The managed key has access to every OpenShorts user's queue.
    """
    data = await _upload_post_get(
        api_key, "https://api.upload-post.com/api/uploadposts/schedule",
        {"profile_username": profile},
    )
    rows = data.get("scheduled_posts") or data.get("data") or []
    return [r for r in rows
            if isinstance(r, dict) and r.get("profile_username") == profile]


async def _require_scheduled_post(api_key: str, profile: str, job_id: str):
    rows = await _scheduled_posts_for(api_key, profile)
    if not any(r.get("job_id") == job_id for r in rows):
        raise HTTPException(status_code=404, detail="Scheduled post not found")


@app.get("/api/social/scheduled")
async def social_scheduled(request: Request, user: Optional[str] = None):
    """Pending scheduled posts for the caller's profile, soonest first."""
    api_key, profile = await _social_analytics_auth(request, user)
    rows = await _scheduled_posts_for(api_key, profile)
    rows.sort(key=lambda r: r.get("scheduled_date") or "")
    return {"profile_username": profile, "scheduled_posts": rows}


@app.delete("/api/social/scheduled/{job_id}")
async def social_cancel_scheduled(job_id: str, request: Request, user: Optional[str] = None):
    """Cancel one pending scheduled post, if it belongs to the caller."""
    api_key, profile = await _social_analytics_auth(request, user)
    await _require_scheduled_post(api_key, profile, job_id)
    headers = {"Authorization": f"Apikey {api_key}"}
    async with social_platforms.upload_post_client(30.0) as client:
        resp = await client.delete(
            f"https://api.upload-post.com/api/uploadposts/schedule/{job_id}",
            headers=headers)
    if resp.status_code not in (200, 202, 204):
        raise _vendor_error(resp, "cancel the scheduled post")
    return {"success": True, "job_id": job_id}


class SocialRescheduleRequest(BaseModel):
    scheduled_date: AwareDatetime


@app.patch("/api/social/scheduled/{job_id}")
async def social_reschedule(job_id: str, req: SocialRescheduleRequest, request: Request,
                            user: Optional[str] = None):
    """Move the publish time of the caller's pending post."""
    api_key, profile = await _social_analytics_auth(request, user)
    scheduled_date = req.scheduled_date.astimezone(timezone.utc)
    if scheduled_date <= datetime.now(timezone.utc):
        raise HTTPException(status_code=400, detail="Choose a future publish time.")
    await _require_scheduled_post(api_key, profile, job_id)
    headers = {"Authorization": f"Apikey {api_key}"}
    async with social_platforms.upload_post_client(30.0) as client:
        resp = await client.patch(
            f"https://api.upload-post.com/api/uploadposts/schedule/{job_id}",
            headers=headers,
            json={"scheduled_date": scheduled_date.isoformat()},
        )
    if resp.status_code == 409:
        raise HTTPException(status_code=409, detail="This post is publishing or is too close to reschedule.")
    if resp.status_code != 200:
        raise _vendor_error(resp, "reschedule the post")
    return {"success": True, "job_id": job_id, "scheduled_date": scheduled_date.isoformat()}


# --- Thumbnail Studio Endpoints ---

def thumbnail_transcribe_minutes(source_minutes) -> int:
    """Minutes a Thumbnail Studio transcription costs: one per
    THUMBNAIL_SOURCE_MINUTES_PER_CHARGED minutes of source, never less than the
    flat TRANSCRIBE_MINUTES a typical video always cost."""
    from cloud import config as _cfg  # plain constants; importable with billing off
    per = max(1, int(_cfg.THUMBNAIL_SOURCE_MINUTES_PER_CHARGED))
    minutes = max(0.0, float(source_minutes or 0))
    return max(int(_cfg.TRANSCRIBE_MINUTES), int(math.ceil(minutes / per - 1e-9)))


def _check_thumbnail_length(minutes):
    from cloud import config as _cfg
    cap = int(_cfg.THUMBNAIL_MAX_SOURCE_MINUTES)
    if cap > 0 and float(minutes) > cap + 0.5:
        raise HTTPException(status_code=413, detail=(
            f"This video is {float(minutes):.0f} minutes long. Thumbnail Studio takes videos "
            f"up to {cap} minutes: upload the part you want titles for."))


async def _probe_thumbnail_url(request, url, user):
    """Check a Thumbnail Studio link before anything downloads it.

    Returns ``(minutes, paid_allowed)``. The URL passes the same validation as
    /api/process; in cloud mode the caller needs at least a minute left, the
    probe counts against the hourly probe cap, never uses the per-GB proxy past
    its daily budget, and a source longer than THUMBNAIL_MAX_SOURCE_MINUTES is
    refused. Self-host only validates (``minutes`` None)."""
    if DISABLE_YOUTUBE_URL:
        raise HTTPException(status_code=403, detail="YouTube URL ingest is disabled on this deployment. Please upload a file you own.")
    await _validate_source_url(url)
    if not BILLING_ENABLED:
        return None, True
    balance = await _metering.get_balance(user.id)
    if balance["remaining"] < 1:
        _maybe_send_quota_email(user)
        raise payment_required(
            "quota_exceeded", "The user is out of OpenShorts processing minutes for this period.",
            minutes_required=1, minutes_remaining=balance["remaining"])
    _check_probe_rate(user.id)
    paid_allowed = not await _paid_proxy_budget_exceeded()
    try:
        minutes = await _metering.run_probe(url, allow_paid=paid_allowed)
    except Exception as e:
        from yt_clients import NotASingleVideo
        if isinstance(e, NotASingleVideo):
            raise HTTPException(status_code=400, detail=str(e))
        raise HTTPException(status_code=400,
                            detail="Could not determine the video duration. Try a different source.")
    finally:
        try:
            from cloud import proxy_ledger as _pl
            await _pl.drain_probe_events()
        except Exception:
            pass
    _check_thumbnail_length(minutes)
    return float(minutes), paid_allowed


async def _download_thumbnail_source(url, session_id, paid_allowed=True, cap_minutes=None):
    """Download a Thumbnail Studio link in a worker thread (never on the event
    loop) and record any per-GB proxy bytes in the ledger, like a job does."""
    from main import download_youtube_video
    route = {}
    loop = asyncio.get_event_loop()
    try:
        vpath, _ = await loop.run_in_executor(_EDIT_POOL, functools.partial(
            download_youtube_video, url, UPLOAD_DIR, allow_paid=paid_allowed,
            cap_minutes=cap_minutes, route_out=route))
    finally:
        if BILLING_ENABLED and route:
            try:
                from cloud import proxy_ledger as _pl
                await _pl.record_download(session_id, route, url)
            except Exception as e:
                print(f"⚠️ Could not record thumbnail download route: {e}")
    if BILLING_ENABLED and cap_minutes:
        # The download is a second request: a server may answer it with more
        # than the probe saw. Transcribe only what was paid for.
        try:
            got = await loop.run_in_executor(None, _metering.probe_file_minutes, vpath)
        except Exception:
            got = 0.0
        if got > float(cap_minutes) + 5:
            try:
                os.remove(vpath)
            except OSError:
                pass
            raise RuntimeError("The downloaded video is longer than the link reported.")
    return vpath


async def _save_thumbnail_upload(file, session_id):
    """Stream an uploaded file to UPLOAD_DIR (size-capped) and, in cloud mode,
    probe its length. Returns ``(path, minutes)``; the file is deleted when it
    is refused (too big, unreadable or too long)."""
    # basename() stops a "../../x" filename from escaping UPLOAD_DIR; the
    # chunked read caps memory so a huge body can't OOM.
    safe_name = _clamp_upload_name(os.path.basename(file.filename or "upload") or "upload")
    video_path = os.path.join(UPLOAD_DIR, f"thumb_{session_id}_{safe_name}")
    size = 0
    limit_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    with open(video_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit_bytes:
                buffer.close()
                # The uploads sweep may already have taken the partial file.
                _remove_quietly(video_path)
                raise HTTPException(status_code=413, detail=f"File too large. Max size {MAX_FILE_SIZE_MB}MB")
            await asyncio.to_thread(buffer.write, chunk)  # off the loop
    if not BILLING_ENABLED:
        return video_path, None
    try:
        minutes = await asyncio.get_event_loop().run_in_executor(
            None, _metering.probe_file_minutes, video_path)
    except Exception:
        _remove_quietly(video_path)
        raise HTTPException(status_code=400, detail="The upload is not a readable video file.")
    try:
        _check_thumbnail_length(minutes)
    except HTTPException:
        _remove_quietly(video_path)
        raise
    return video_path, float(minutes)


def _remove_quietly(path):
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


@app.post("/api/thumbnail/upload")
async def thumbnail_upload(
    request: Request,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
):
    """Upload video and start background Whisper transcription immediately."""
    user = await require_managed_entitlement(request)
    url = (url or "").strip() or None
    if not url and not file:
        raise HTTPException(status_code=400, detail="Must provide URL or File")

    session_id = str(uuid.uuid4())
    transcript_event = asyncio.Event()

    # Everything is checked and reserved BEFORE the background download or
    # Whisper start: the URL, the source length and the balance.
    video_path = None
    source_minutes = None
    paid_allowed = True
    if file:
        url = None
        video_path, source_minutes = await _save_thumbnail_upload(file, session_id)
    else:
        source_minutes, paid_allowed = await _probe_thumbnail_url(request, url, user)

    # Meter the background download + Whisper transcription by the source's
    # length so an entitled user can't loop it for free. Settled when the job
    # finishes.
    transcribe_minutes = thumbnail_transcribe_minutes(source_minutes) if BILLING_ENABLED else 0
    try:
        reservation_id = await reserve_managed_action(
            request, transcribe_minutes, session_id, "thumbnail_transcribe")
    except BaseException:
        _remove_quietly(video_path)
        raise

    # Initialize session
    _thumb_owner = await _owner_id(request)
    _write_owner_marker(os.path.join(THUMBNAILS_DIR, session_id), _thumb_owner)
    thumbnail_sessions[session_id] = {
        "user_id": _thumb_owner,
        "video_path": video_path,
        "transcript_event": transcript_event,
        "transcript_ready": False,
        "transcript": None,
        "transcript_segments": [],
        "video_duration": 0,
        "language": "en",
        "context": "",
        "titles": [],
        "conversation": [],
        "_url": url,  # Store URL for deferred download
        "last_used": time.time(),
    }

    async def run_background_whisper():
        try:
            vpath = video_path
            # Download the video if a URL was provided
            if not vpath and url:
                vpath = await _download_thumbnail_source(
                    url, session_id, paid_allowed=paid_allowed, cap_minutes=source_minutes)
                thumbnail_sessions[session_id]["video_path"] = vpath

            from main import transcribe_video
            loop = asyncio.get_event_loop()
            try:
                transcript = await loop.run_in_executor(None, transcribe_video, vpath)
            finally:
                # See transcribe_backends.release_models: the API process is
                # long-lived and the GPU is shared with every running job.
                import transcribe_backends
                await loop.run_in_executor(None, transcribe_backends.release_models)
            segments = transcript.get("segments", [])
            duration = segments[-1]["end"] if segments else 0

            thumbnail_sessions[session_id].update({
                "transcript_ready": True,
                "transcript": transcript,
                "transcript_segments": segments,
                "video_duration": duration,
                "language": transcript.get("language", "en"),
                "metered": True,  # the transcription was paid for
            })
            print(f"✅ [Thumbnail] Background Whisper complete for session {session_id}")
            if reservation_id:
                await _metering.commit_reservation(reservation_id)
        except Exception as e:
            print(f"❌ [Thumbnail] Background Whisper failed: {e}")
            thumbnail_sessions[session_id]["transcript_error"] = str(e)
            if reservation_id:
                await _metering.release_reservation(reservation_id)
        finally:
            transcript_event.set()

    asyncio.create_task(run_background_whisper())

    return {"session_id": session_id}


@app.post("/api/thumbnail/analyze")
async def thumbnail_analyze(
    request: Request,
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    x_gemini_key: Optional[str] = Header(None, alias="X-Gemini-Key")
):
    """Analyze a video and suggest viral YouTube titles."""
    api_key = await resolve_gemini(request)
    if not api_key:
        raise gemini_missing_error()

    pre_transcript = None
    url = (url or "").strip() or None
    # Managed Gemini analysis (no-op for self-host); a source analysed here
    # directly also pays for its transcription, as /upload would have.
    analyze_minutes = _cloud_config.MANAGED_ANALYSIS_MINUTES if BILLING_ENABLED else 0
    download_url = None
    paid_allowed = True
    source_minutes = None
    video_path = None

    # Check for pre-existing session with background Whisper
    if session_id and session_id in thumbnail_sessions:
        session = thumbnail_sessions[session_id]
        await _assert_job_owner(request, session)
        _touch_thumbnail_session(session_id)

        # Wait for background Whisper to complete
        transcript_event = session.get("transcript_event")
        if transcript_event:
            print(f"⏳ [Thumbnail] Waiting for background Whisper to finish...")
            await transcript_event.wait()

        if session.get("transcript_error"):
            raise HTTPException(status_code=500, detail=f"Transcription failed: {session['transcript_error']}")

        video_path = session["video_path"]
        if not video_path or not os.path.exists(video_path):
            raise HTTPException(status_code=404, detail="Video file not found in session")

        if session.get("transcript_ready"):
            pre_transcript = session["transcript"]
    else:
        # No pre-existing session — need file or URL
        if not url and not file:
            raise HTTPException(status_code=400, detail="Must provide URL, File, or session_id")

        session_id = str(uuid.uuid4())

        if file:
            video_path, source_minutes = await _save_thumbnail_upload(file, session_id)
        else:
            user = await _user_from_request(request) if BILLING_ENABLED else None
            source_minutes, paid_allowed = await _probe_thumbnail_url(request, url, user)
            download_url = url
        if BILLING_ENABLED:
            analyze_minutes += thumbnail_transcribe_minutes(source_minutes)

    try:
        reservation_id = await reserve_managed_action(request, analyze_minutes, session_id, "thumbnail_analyze")
    except BaseException:
        if not pre_transcript and video_path and session_id not in thumbnail_sessions:
            _remove_quietly(video_path)
        raise

    try:
        if download_url:
            video_path = await _download_thumbnail_source(
                download_url, session_id, paid_allowed=paid_allowed, cap_minutes=source_minutes)

        # Run analysis in thread pool (skips Whisper if pre_transcript is available)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, analyze_video_for_titles, api_key, video_path, pre_transcript)

        # Store/update session context
        if session_id not in thumbnail_sessions:
            thumbnail_sessions[session_id] = {"user_id": await _owner_id(request), "last_used": time.time()}
            _write_owner_marker(os.path.join(THUMBNAILS_DIR, session_id),
                                thumbnail_sessions[session_id]["user_id"])

        thumbnail_sessions[session_id].update({
            "context": result.get("transcript_summary", ""),
            "titles": result.get("titles", []),
            "thumbnail_texts": result.get("thumbnail_texts", []),
            "language": result.get("language", "en"),
            "conversation": thumbnail_sessions[session_id].get("conversation", []),
            "video_path": video_path,
            "transcript_segments": result.get("segments", []),
            "video_duration": result.get("video_duration", 0),
            # A metered analysis ran on this session: its follow-up text calls
            # (refine, describe) are part of what was paid for.
            "metered": True,
        })

        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {
            "session_id": session_id,
            "titles": result.get("titles", []),
            "thumbnail_texts": result.get("thumbnail_texts", []),
            "context": result.get("transcript_summary", ""),
            "language": result.get("language", "en"),
            "recommended": result.get("recommended", [])
        }

    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        print(f"❌ Thumbnail Analyze Error: {e}")
        raise _failure(e, "Analysing the video") from e


def _cloud_cfg():
    """cloud.config: plain env-backed constants, importable with billing off."""
    from cloud import config as _cfg
    return _cfg


def _check_text_length(value, limit, field):
    if value and limit > 0 and len(value) > limit:
        raise HTTPException(status_code=413, detail=(
            f"The {field} is {len(value)} characters long; the limit is {limit}."))


_thumbnail_text_times: dict = {}  # owner id -> [monotonic timestamps]


async def _thumbnail_text_gate(request, session):
    """Bounds on the Gemini text calls of Thumbnail Studio (refine, describe).

    Cloud only. An hourly cap per user, and a free account at zero minutes can
    only keep working on a session it already paid for (analysis or
    transcription); a
    manual-title session (no analysis, no charge) needs a minute left."""
    if not BILLING_ENABLED:
        return
    user = await _user_from_request(request)
    if user is None:
        return
    now = time.monotonic()
    times = _thumbnail_text_times.setdefault(str(user.id), [])
    times[:] = [t for t in times if now - t < 3600]
    if len(times) >= _cloud_config.THUMBNAIL_TEXT_CALLS_PER_HOUR:
        raise HTTPException(status_code=429,
                            detail="Too many title requests this hour. Please wait a few minutes.")
    if user.plan == "free" and not (session or {}).get("metered"):
        balance = await _metering.get_balance(user.id)
        if balance["remaining"] < 1:
            _maybe_send_quota_email(user)
            raise payment_required(
                "quota_exceeded",
                "The user is out of OpenShorts minutes; analyze a video to get title suggestions.",
                minutes_required=1, minutes_remaining=balance["remaining"])
    times.append(now)


class ThumbnailTitlesRequest(BaseModel):
    session_id: Optional[str] = None
    message: Optional[str] = None
    title: Optional[str] = None

@app.post("/api/thumbnail/titles")
async def thumbnail_titles(
    req: ThumbnailTitlesRequest,
    request: Request,
):
    """Refine title suggestions or accept a manual title."""
    api_key = await resolve_gemini(request)
    if not api_key:
        raise gemini_missing_error()
    _check_text_length(req.title, _cloud_cfg().THUMBNAIL_TITLE_MAX_CHARS, "title")
    _check_text_length(req.message, _cloud_cfg().THUMBNAIL_MESSAGE_MAX_CHARS, "message")

    # Manual title mode - just create a session with the user's title
    if req.title:
        session_id = await _claim_thumbnail_session_id(request, req.session_id)
        if session_id not in thumbnail_sessions:
            thumbnail_sessions[session_id] = {
                "user_id": await _owner_id(request),
                "context": "",
                "titles": [req.title],
                "language": "en",
                "conversation": []
            }
            _write_owner_marker(os.path.join(THUMBNAILS_DIR, session_id),
                                thumbnail_sessions[session_id]["user_id"])
        else:
            await _assert_job_owner(request, thumbnail_sessions[session_id])
        return {"session_id": session_id, "titles": [req.title]}

    # Refinement mode
    if not req.session_id or req.session_id not in thumbnail_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    if not req.message:
        raise HTTPException(status_code=400, detail="Must provide message or title")

    session = thumbnail_sessions[req.session_id]
    await _assert_job_owner(request, session)
    await _thumbnail_text_gate(request, session)
    refines = int(session.get("refines", 0))
    if refines >= _cloud_cfg().THUMBNAIL_REFINES_PER_SESSION:
        raise HTTPException(status_code=429, detail=(
            f"This video has had {refines} title refinements, the most per analysis. "
            "Analyze the video again to keep refining."))
    session["refines"] = refines + 1

    # Add user message to conversation history; only the latest turns go back
    # to the model, so the prompt stays bounded however long the chat runs.
    session["conversation"].append({"role": "user", "content": req.message})
    del session["conversation"][:-_cloud_cfg().THUMBNAIL_CONVERSATION_MAX_TURNS]

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            refine_titles,
            api_key,
            session["context"],
            req.message,
            session["conversation"]
        )

        new_titles = result.get("titles", [])
        session["titles"] = new_titles
        session["thumbnail_texts"] = result.get("thumbnail_texts", [])
        # The user may have asked for another language ("in English"): the
        # thumbnail text must follow the titles, not the transcript.
        if result.get("language"):
            session["language"] = result["language"]
        session["conversation"].append({"role": "assistant", "content": json.dumps(new_titles)})
        del session["conversation"][:-_cloud_cfg().THUMBNAIL_CONVERSATION_MAX_TURNS]

        return {"titles": new_titles, "thumbnail_texts": session["thumbnail_texts"],
                "language": session["language"]}

    except Exception as e:
        print(f"❌ Thumbnail Titles Error: {e}")
        raise _failure(e, "Writing title ideas") from e


@app.post("/api/thumbnail/generate")
async def thumbnail_generate(
    request: Request,
    session_id: str = Form(...),
    title: str = Form(...),
    extra_prompt: str = Form(""),
    count: int = Form(3),
    burn_text: bool = Form(True),
    frame: str = Form(""),
    face: Optional[UploadFile] = File(None),
    background: Optional[UploadFile] = File(None),
):
    """Generate YouTube thumbnails with Gemini image generation.

    burn_text: the image model paints the scene with clean negative space and
    PIL sets the hook text (Anton, black stroke). Off = the model renders the
    text itself, which is prettier when it works and misspelled when it does
    not. frame: url of a frame from /api/thumbnail/frames to use as the
    person reference when no face photo is uploaded."""
    api_key = await resolve_gemini(request)
    if not api_key:
        raise gemini_missing_error()

    # Image generation is the one expensive managed Gemini call — paid plans only.
    if BILLING_ENABLED:
        user = await _user_from_request(request)
        if user is not None and user.plan == "free":
            raise HTTPException(status_code=403, detail={
                "error": "plan_required",
                "message": "AI thumbnail generation is available on paid plans.",
            })
    # The session carries someone's transcript, titles and frames: only its
    # owner may generate from it (and be billed for it).
    # The id becomes output/thumbnails/<id>: an unknown or malformed one
    # ("manual", "../x") gets a fresh id of its own instead of a shared folder.
    session_id = await _claim_thumbnail_session_id(request, session_id)
    _write_owner_marker(os.path.join(THUMBNAILS_DIR, session_id), await _owner_id(request))

    # Clamp count
    count = min(max(1, count), 6)

    # Gemini image generation is the expensive managed call — meter it against the
    # plan quota (a batch ≈ THUMBNAIL_MINUTES). No-op for BYOK / self-host.
    thumb_minutes = _cloud_config.THUMBNAIL_MINUTES if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(request, thumb_minutes, session_id, "thumbnail")

    # Save optional uploaded images. basename() on the session id and filenames
    # keeps everything inside UPLOAD_DIR (no "../" escape from client input).
    face_path = None
    bg_path = None
    safe_session = os.path.basename(session_id) or "session"
    thumb_upload_dir = os.path.join(UPLOAD_DIR, f"thumb_{safe_session}")
    os.makedirs(thumb_upload_dir, exist_ok=True)

    try:
        if face and face.filename:
            face_name = os.path.basename(face.filename)
            face_path = os.path.join(thumb_upload_dir, f"face_{face_name}")
            with open(face_path, "wb") as f:
                f.write(await face.read())

        if background and background.filename:
            bg_name = os.path.basename(background.filename)
            bg_path = os.path.join(thumb_upload_dir, f"bg_{bg_name}")
            with open(bg_path, "wb") as f:
                f.write(await background.read())

        # Session context: transcript summary, the thumbnail text the critic
        # paired with this title, the language, and the chosen video frame.
        video_context, text_hint, language, frame_reference = "", "", "en", None
        session = thumbnail_sessions.get(session_id)
        if session:
            video_context = session.get("context", "")
            language = session.get("language", "en")
            titles = session.get("titles", [])
            texts = session.get("thumbnail_texts", [])
            if title in titles and titles.index(title) < len(texts):
                text_hint = texts[titles.index(title)]
            if frame:
                frame_reference = next((f for f in session.get("frames", []) if f["url"] == frame), None)

        loop = asyncio.get_event_loop()
        thumbnails = await loop.run_in_executor(
            None,
            functools.partial(
                generate_thumbnail, api_key, title, session_id, face_path, bg_path,
                extra_prompt, count, video_context, burn_text=burn_text,
                thumbnail_text_hint=text_hint, language=language,
                frame_reference=frame_reference),
        )

        if not thumbnails:
            raise HTTPException(status_code=500, detail="Thumbnail generation failed. Please check your Gemini API key has access to image generation (gemini-3.1-flash-image-preview model).")

        # Success — charge the reserved minutes.
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return {"thumbnails": thumbnails}

    except HTTPException:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        raise
    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        print(f"❌ Thumbnail Generate Error: {e}")
        raise _failure(e, "Generating the thumbnail") from e


@app.get("/api/thumbnail/frames/{session_id}")
async def thumbnail_frames(session_id: str, request: Request):
    """Frames of the session's video with a large, sharp face, as candidates
    for the thumbnail's person reference. Computed once and cached."""
    session = thumbnail_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    await _assert_job_owner(request, session)
    if "frames" in session:
        return {"frames": session["frames"]}

    # A URL session downloads in the background before transcribing; the
    # event fires after both, so waiting on it means the file is on disk.
    transcript_event = session.get("transcript_event")
    if transcript_event:
        await transcript_event.wait()
    video_path = session.get("video_path")
    if not video_path or not os.path.exists(video_path):
        return {"frames": []}

    lock = session.setdefault("_frames_lock", asyncio.Lock())
    async with lock:
        if "frames" not in session:
            loop = asyncio.get_event_loop()
            try:
                frames = await loop.run_in_executor(None, extract_face_frames, video_path, session_id)
            except Exception as e:
                print(f"❌ [Thumbnail] Frame extraction failed: {e}")
                frames = []
            session["frames"] = frames
    return {"frames": session["frames"]}


class ThumbnailDescribeRequest(BaseModel):
    session_id: str
    title: str

@app.post("/api/thumbnail/describe")
async def thumbnail_describe(
    req: ThumbnailDescribeRequest,
    request: Request,
):
    """Generate a YouTube description with chapters from the transcript."""
    api_key = await resolve_gemini(request)
    if not api_key:
        raise gemini_missing_error()

    _check_text_length(req.title, _cloud_cfg().THUMBNAIL_TITLE_MAX_CHARS, "title")
    if req.session_id not in thumbnail_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = thumbnail_sessions[req.session_id]
    await _assert_job_owner(request, session)
    await _thumbnail_text_gate(request, session)
    segments = session.get("transcript_segments", [])
    if not segments:
        raise HTTPException(status_code=400, detail="No transcript segments available. Please analyze a video first.")

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            generate_youtube_description,
            api_key,
            req.title,
            segments,
            session.get("language", "en"),
            session.get("video_duration", 0),
            _cloud_cfg().DESCRIBE_TRANSCRIPT_MAX_CHARS,
        )
        return {"description": result.get("description", "")}

    except Exception as e:
        print(f"❌ Thumbnail Describe Error: {e}")
        raise _failure(e, "Describing the thumbnail") from e


@app.post("/api/thumbnail/publish")
async def thumbnail_publish(
    request: Request,
    background_tasks: BackgroundTasks,
    session_id: str = Form(...),
    title: str = Form(...),
    description: str = Form(...),
    thumbnail_url: str = Form(...),
    api_key: Optional[str] = Form(None),   # BYOK; ignored for managed users
    user_id: Optional[str] = Form(None),   # BYOK profile; ignored for managed users
):
    """Kick off a background upload to YouTube via Upload-Post and return immediately."""
    if session_id not in thumbnail_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    # Managed users: server key + forced own profile; body fields ignored.
    upload_key, forced_profile = await resolve_upload_post(request, api_key)
    if not upload_key:
        raise HTTPException(status_code=400, detail="Missing Upload-Post API key")
    post_user = resolve_post_profile(forced_profile, user_id)
    await _check_social_post_rate(request)

    session = thumbnail_sessions[session_id]
    await _assert_job_owner(request, session)
    video_path = session.get("video_path")
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Original video file not found")

    # Resolve thumbnail path from URL — sanitize against path traversal so a
    # crafted thumbnail_url (e.g. "thumbnails/../../.env") can't read server
    # files and exfiltrate them via the Upload-Post multipart body.
    # Only an image of THIS session may be attached: resolving under all of
    # OUTPUT_DIR let "thumbnails/../<other job>/x.jpg" pick another tenant's file.
    thumb_relative = thumbnail_url.split("?", 1)[0].lstrip("/")
    if thumb_relative.startswith("thumbnails/"):
        thumb_relative = thumb_relative[len("thumbnails/"):]
    session_prefix = f"{session_id}/"
    thumb_path = None
    if thumb_relative.startswith(session_prefix) and \
            thumb_relative.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        thumb_path = _safe_under(os.path.join(THUMBNAILS_DIR, session_id),
                                 thumb_relative[len(session_prefix):])

    if not thumb_path:
        raise HTTPException(status_code=400, detail="Invalid thumbnail path")
    if not os.path.exists(thumb_path):
        raise HTTPException(status_code=404, detail="Thumbnail file not found")

    free_claim, _ = await _claim_free_post(request, session_id)
    publish_id = str(uuid.uuid4())
    owner = session.get("user_id")
    state = {"status": "uploading", "result": None, "error": None, "submitted_at": time.time(),
             "user_id": str(owner) if owner is not None else None}
    try:
        await asyncio.to_thread(operation_status.save, OUTPUT_DIR, operation_status.THUMBNAIL_POST, publish_id, state)
    except Exception:
        await _give_back_free_post(free_claim)
        raise

    def do_upload():
        """Runs in a thread via BackgroundTasks — does the actual multipart upload."""
        try:
            upload_url = "https://api.upload-post.com/api/upload"
            headers = {"Authorization": f"Apikey {upload_key}"}
            data_payload = {
                "user": post_user,
                "platform[]": ["youtube"],
                "title": title,          # required base field (fallback)
                "async_upload": "true",
                "youtube_title": youtube_title(title),
                "youtube_description": description,
                "privacyStatus": "public",
            }
            video_filename = os.path.basename(video_path)
            thumb_filename = os.path.basename(thumb_path)

            print(f"📡 [Thumbnail] Publishing to YouTube via Upload-Post... (publish_id={publish_id})")
            with open(video_path, "rb") as vf, open(thumb_path, "rb") as tf, httpx.Client(timeout=600.0) as client:
                files = {
                    "video": (video_filename, vf, "video/mp4"),
                    "thumbnail": (thumb_filename, tf, "image/jpeg"),
                }
                response = client.post(upload_url, headers=headers, data=data_payload, files=files)

            if response.status_code not in [200, 201, 202]:
                state.update(status="failed", error=f"Upload-Post rejected the upload ({response.status_code}).")
            else:
                try:
                    result = response.json()
                except ValueError:
                    result = None
                state.update(status="done", result=result)
        except Exception as error:
            print(f"⚠️ Thumbnail publishing could not be confirmed ({type(error).__name__})")
            state.update(status="unconfirmed", error="Check the publishing provider before trying again.")
        try:
            operation_status.save(OUTPUT_DIR, operation_status.THUMBNAIL_POST, publish_id, state)
        except Exception as error:
            print(f"⚠️ Thumbnail publish {publish_id}: its status could not be saved "
                  f"({type(error).__name__}: {error}); the poll will read 'unconfirmed'.")

    async def publish():
        await asyncio.to_thread(do_upload)
        if state["status"] == "failed":
            # Upload-Post refused it: the post never happened, so a free
            # account's try comes back ("unconfirmed" keeps it: it may be live).
            await _give_back_free_post(free_claim)

    background_tasks.add_task(publish)
    return {"publish_id": publish_id, "status": "uploading"}


@app.get("/api/thumbnail/publish/status/{publish_id}")
async def thumbnail_publish_status(publish_id: str, request: Request):
    """Poll the status of a background publish job (owner only in cloud mode)."""
    record = await asyncio.to_thread(operation_status.read, OUTPUT_DIR, operation_status.THUMBNAIL_POST, publish_id)
    if record is None or (BILLING_ENABLED and record["user_id"] is None):
        raise HTTPException(status_code=404, detail="Publish job not found")
    await _assert_job_owner(request, record)
    if (record["status"] == "uploading" and record.get("submitted_at")
            and time.time() - record["submitted_at"] > 12 * 60):
        record.update(status="unconfirmed", error="Check the publishing provider before trying again.")
    return {k: v for k, v in record.items() if k not in ("user_id", "submitted_at")}


# ═══════════════════════════════════════════════════════════════════════
# SaaSShorts: AI UGC Video Generator for SaaS Products
# ═══════════════════════════════════════════════════════════════════════

from saasshorts import (
    scrape_website,
    research_saas_online,
    analyze_saas,
    generate_scripts,
    generate_full_video,
    generate_actor_images,
    get_elevenlabs_voices,
    DEFAULT_VOICES,
)

# State for SaaSShorts jobs (separate from video processing jobs)
saas_jobs: Dict[str, Dict] = {}


class SaaSAnalyzeRequest(BaseModel):
    url: Optional[str] = None
    description: Optional[str] = None  # Manual product/business description
    num_scripts: int = 3
    style: str = "ugc"
    language: str = "en"
    actor_gender: str = "female"


@app.post("/api/saasshorts/analyze")
async def saasshorts_analyze(
    req: SaaSAnalyzeRequest,
    request: Request,
):
    """Analyze a URL or manual description and generate video scripts."""
    gemini_key = await resolve_gemini(request)
    if not gemini_key:
        raise gemini_missing_error()

    if not req.url and not req.description:
        raise HTTPException(status_code=400, detail="Provide a URL or a product description")
    max_scripts = _cloud_cfg().SAAS_MAX_SCRIPTS
    if not 1 <= int(req.num_scripts) <= max_scripts:
        raise HTTPException(status_code=400,
                            detail=f"num_scripts must be between 1 and {max_scripts}.")
    _check_text_length(req.description, _cloud_cfg().SAAS_DESCRIPTION_MAX_CHARS, "description")

    # Meter the managed Gemini research/analysis (no-op for self-host).
    saas_minutes = _cloud_config.MANAGED_ANALYSIS_MINUTES if BILLING_ENABLED else 0
    reservation_id = await reserve_managed_action(request, saas_minutes, "saasshorts", "saasshorts_analyze")

    try:
        loop = asyncio.get_event_loop()

        def run_analysis():
            web_research = None

            if req.url and req.url.strip():
                # URL provided: full scrape + research pipeline
                scraped = scrape_website(req.url)
                web_research = research_saas_online(req.url, gemini_key)
                analysis = analyze_saas(scraped, gemini_key, web_research=web_research)
            else:
                # Manual description: build analysis from description
                analysis = {
                    "product_name": req.description.split(",")[0].strip()[:60] if req.description else "Product",
                    "description": req.description,
                    "value_proposition": req.description,
                    "target_audience": "general audience",
                    "key_features": [req.description],
                    "pain_points": [],
                    "tone": "casual and authentic",
                }

            scripts = generate_scripts(analysis, gemini_key, req.num_scripts, req.style, req.language, req.actor_gender)
            return {
                "analysis": analysis,
                "scripts": scripts,
                "web_research": web_research,
            }

        result = await loop.run_in_executor(None, run_analysis)
        if reservation_id:
            await _metering.commit_reservation(reservation_id)
        return result

    except Exception as e:
        if reservation_id:
            await _metering.release_reservation(reservation_id)
        raise _failure(e, "Analysing the website") from e


class SaaSActorRequest(BaseModel):
    actor_description: str
    num_options: int = 3
    product_description: Optional[str] = None


@app.post("/api/saasshorts/actor-upload")
async def saasshorts_actor_upload(request: Request, file: UploadFile = File(...)):
    """Upload a custom actor image (stored locally only, not S3)."""
    # SaaSShorts is part of the paid product — require entitlement in cloud mode
    # (no-op for self-host) so anonymous callers can't drive server work.
    await require_managed_entitlement(request)
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Bounded read: an actor image has no business being large. Cap it so an
        # anonymous caller can't stream a multi-GB body into RAM (OOM DoS).
        content = await file.read(ACTOR_IMAGE_MAX_BYTES + 1)
        if len(content) > ACTOR_IMAGE_MAX_BYTES:
            raise HTTPException(status_code=413, detail="Image too large (max 25 MB)")

        # Validate minimum size
        if len(content) < 1000:
            raise HTTPException(status_code=400, detail="File too small to be a valid image")

        upload_id = uuid.uuid4().hex[:8]
        # Its own directory with an owner marker, like generated actors: a
        # shared "actor_uploads" folder had no owner for /videos to check.
        dir_name = f"saas_actors_{uuid.uuid4()}"
        upload_dir = os.path.join(OUTPUT_DIR, dir_name)
        os.makedirs(upload_dir, exist_ok=True)
        _write_owner_marker(upload_dir, await _owner_id(request))
        filename = f"custom_{upload_id}.png"
        file_path = os.path.join(upload_dir, filename)

        with open(file_path, "wb") as f:
            f.write(content)

        return {"url": f"/videos/{dir_name}/{filename}"}

    except HTTPException:
        raise
    except Exception as e:
        raise _failure(e, "Uploading the actor image") from e


@app.post("/api/saasshorts/actor-options")
async def saasshorts_actor_options(
    req: SaaSActorRequest,
    request: Request,
    x_fal_key: Optional[str] = Header(None, alias="X-Fal-Key"),
):
    """Generate multiple actor image options for the user to choose from."""
    await require_managed_entitlement(request)
    fal_key = x_fal_key
    if not fal_key:
        raise HTTPException(status_code=400, detail="Missing fal.ai API Key")

    try:
        job_id = str(uuid.uuid4())
        out_dir = os.path.join(OUTPUT_DIR, f"saas_actors_{job_id}")
        os.makedirs(out_dir, exist_ok=True)
        _write_owner_marker(out_dir, await _owner_id(request))

        loop = asyncio.get_running_loop()
        import functools
        paths = await loop.run_in_executor(
            None,
            functools.partial(
                generate_actor_images,
                req.actor_description, fal_key, out_dir, "actor", req.num_options,
                product_description=req.product_description,
            ),
        )

        # Upload each actor image to public S3 with description
        desc = req.actor_description
        if req.product_description:
            desc += f" (holding {req.product_description})"
        urls = []
        owner_tag = _actor_owner_tag(await _owner_id(request))
        for p in paths:
            s3_url = upload_actor_to_s3(p, description=desc, owner_tag=owner_tag)
            if s3_url:
                urls.append(s3_url)
            else:
                # Fallback to local URL if S3 fails
                urls.append(f"/videos/saas_actors_{job_id}/{os.path.basename(p)}")

        return {"images": urls}

    except Exception as e:
        raise _failure(e, "Generating actor options") from e


@app.get("/api/saasshorts/gallery")
async def saasshorts_video_gallery(limit: int = 50):
    """List all UGC videos from the public gallery."""
    try:
        loop = asyncio.get_running_loop()
        videos = await loop.run_in_executor(None, list_video_gallery, limit)
        return {"videos": videos, "total": len(videos)}
    except Exception as e:
        raise _failure(e, "Loading the video gallery") from e


class SaaSPostRequest(BaseModel):
    job_id: str
    api_key: Optional[str] = None  # BYOK; ignored for managed users
    user_id: Optional[str] = None  # BYOK profile; ignored for managed users
    platforms: List[str]
    title: Optional[str] = None
    description: Optional[str] = None
    scheduled_date: Optional[str] = None
    timezone: Optional[str] = "UTC"


@app.post("/api/saasshorts/post")
async def saasshorts_post_to_socials(req: SaaSPostRequest, request: Request):
    """Post an AI Shorts video to social media via Upload-Post."""
    req.platforms = _checked_platforms(req.platforms)
    if req.job_id not in saas_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    upload_key, forced_profile = await resolve_upload_post(request, req.api_key)
    if not upload_key:
        raise HTTPException(status_code=400, detail="Missing Upload-Post API key")
    post_user = resolve_post_profile(forced_profile, req.user_id)

    job = saas_jobs[req.job_id]
    await _assert_job_owner(request, job)
    await _check_social_post_rate(request)
    result = job.get("result")
    if not result or not result.get("video_url"):
        raise HTTPException(status_code=400, detail="No video available for this job")
    free_claim, _ = await _claim_free_post(request, req.job_id)

    taken = False  # Upload-Post accepted the video: the free post is spent
    try:
        # Resolve video file path
        video_url = result["video_url"]  # e.g. /videos/saas_xxx/slug_final.mp4
        rel_path = video_url.replace("/videos/", "")
        file_path = os.path.join(OUTPUT_DIR, rel_path)

        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Video file not found")

        script = result.get("script", {})
        final_title = req.title or script.get("title", "AI Short")
        final_description = req.description or script.get("caption", "")
        if not final_description:
            final_description = script.get("full_narration", "Check this out!")

        url = "https://api.upload-post.com/api/upload"
        headers = {"Authorization": f"Apikey {upload_key}"}

        data_payload = {
            "user": post_user,
            "title": final_title,
            "platform[]": req.platforms,
            "async_upload": "true",
        }

        if req.scheduled_date:
            data_payload["scheduled_date"] = req.scheduled_date
            if req.timezone:
                data_payload["timezone"] = req.timezone

        data_payload.update(social_platforms.upload_fields(
            req.platforms, title=final_title, description=final_description,
            tiktok_post_mode=TIKTOK_POST_MODE))

        filename = os.path.basename(file_path)
        print(f"📡 [AI Shorts] Sending to Upload-Post: {req.platforms}")
        response = await asyncio.to_thread(
            _post_video_blocking, url, headers, data_payload, file_path, filename, 120.0
        )

        if response.status_code not in [200, 201, 202]:
            raise _vendor_error(response, "take the post")
        taken = True
        try:
            return response.json()
        except ValueError:
            print("⚠️ [AI Shorts] Upload-Post accepted the post with a body that is not JSON.")
            return {"success": True}

    except HTTPException:
        if not taken:
            # A post that fails before Upload-Post takes it gives its try back.
            await _give_back_free_post(free_claim)
        raise
    except Exception as e:
        print(f"❌ [AI Shorts] Post Exception: {type(e).__name__}: {_scrub_secrets(str(e))}")
        if not taken:
            await _give_back_free_post(free_claim)
        raise _failure(e, "Posting the video") from e


# The gallery and the per-video pages are rendered by this API service, but the
# app they advertise lives on www. A relative href on `api.` host resolves
# against `api.`, where `/` is not the app (it is a 404), so every link that
# crosses hosts is written absolute. `www.openshorts.app/gallery` and
# `/video/...` 301 to the api host (dashboard/nginx.conf), so the api host is
# the final domain for those two and the app host is final for everything else.
APP_HOST = "https://www.openshorts.app"
GALLERY_HOST = "https://api.openshorts.app"


def _json_ld(payload: dict) -> str:
    """Serialise a JSON-LD payload for an inline <script> block.

    `html.escape()` is the wrong tool here: inside JSON-LD it produces
    `&amp;quot;` and friends, which is still valid JSON *text* but no longer
    means what it said, so the crawler reads a literal entity instead of a
    quote. The right escaping for this context is JSON's own, plus `<>` and `&`
    as unicode escapes so a title can never close the script tag.
    """
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


# The gallery and per-video pages are user-generated output (scraped product
# pages, model-written scripts) on the API host. They stay crawlable so their
# links still count, but are kept out of the index: thin, near-duplicate UGC on
# a second host only dilutes the site's own pages.
UGC_ROBOTS = "noindex,follow"


def _ugc_html_response(html: str) -> HTMLResponse:
    return HTMLResponse(content=html, headers={"X-Robots-Tag": "noindex, follow"})


@app.get("/gallery", response_class=HTMLResponse)
async def gallery_html_page():
    """SEO gallery page with all generated UGC videos."""
    import html as html_mod
    loop = asyncio.get_running_loop()
    videos = await loop.run_in_executor(None, list_video_gallery, 100)

    cards_html = ""
    ld_items = []
    for i, v in enumerate(videos):
        # Two versions of the same string on purpose: the HTML one is escaped
        # for markup, the JSON-LD one is serialised as JSON. Escaping once and
        # reusing the result in both places is what produced `&amp;amp;`.
        raw_title = v.get("title", "Untitled")
        title = html_mod.escape(raw_title)
        video_url = html_mod.escape(_http_url_or_empty(v.get("video_url", "")))
        actor_url = html_mod.escape(_http_url_or_empty(v.get("actor_url", "")))
        video_id = html_mod.escape(str(v.get("video_id", "")))
        duration = v.get("duration", 0)
        mode = v.get("video_mode", "")
        product = html_mod.escape(v.get("product_name", ""))

        mode_badge = '<span style="background:#22c55e;color:#000;padding:2px 8px;border-radius:9999px;font-size:10px;font-weight:700">LOW COST</span>' if mode == "lowcost" else '<span style="background:#8b5cf6;color:#fff;padding:2px 8px;border-radius:9999px;font-size:10px;font-weight:700">PREMIUM</span>'

        cards_html += f'''
        <a href="/video/{video_id}" style="text-decoration:none;color:inherit">
          <div style="background:#18181b;border-radius:16px;overflow:hidden;border:1px solid #27272a;transition:transform 0.2s" onmouseover="this.style.transform='scale(1.02)'" onmouseout="this.style.transform='scale(1)'">
            <div style="position:relative;aspect-ratio:9/16;background:#000">
              <video src="{video_url}" poster="{actor_url}" muted playsinline preload="metadata"
                     onmouseenter="this.play()" onmouseleave="this.pause();this.currentTime=0"
                     style="width:100%;height:100%;object-fit:cover"></video>
              <div style="position:absolute;top:8px;right:8px">{mode_badge}</div>
            </div>
            <div style="padding:12px">
              <h2 style="font-size:14px;font-weight:600;margin:0 0 4px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{title}</h2>
              <p style="font-size:11px;color:#71717a;margin:0">{duration:.0f}s · {product}</p>
            </div>
          </div>
        </a>'''

        ld_items.append(
            {
                "@type": "ListItem",
                "position": i + 1,
                # The apex 301s to www, which 301s to here: name the host the
                # page is actually served from.
                "url": f"{GALLERY_HOST}/video/{video_id}",
                "name": raw_title,
            }
        )

    ld_json = _json_ld(
        {
            "@context": "https://schema.org",
            "@type": "CollectionPage",
            "name": "AI UGC Video Gallery",
            "mainEntity": {
                "@type": "ItemList",
                "numberOfItems": len(videos),
                "itemListElement": ld_items,
            },
        }
    )

    return _ugc_html_response(f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI UGC Video Gallery | OpenShorts</title>
<meta name="description" content="Browse {len(videos)} AI-generated UGC marketing videos. Create viral TikTok and Instagram Reels for your SaaS product.">
<meta name="robots" content="{UGC_ROBOTS}">
<link rel="canonical" href="{GALLERY_HOST}/gallery">
<meta property="og:title" content="AI UGC Video Gallery | OpenShorts">
<meta property="og:type" content="website">
<meta property="og:description" content="Browse AI-generated UGC marketing videos for SaaS products.">
<script type="application/ld+json">{ld_json}</script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#0a0a0c;color:#e4e4e7;font-family:-apple-system,BlinkMacSystemFont,sans-serif}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:20px;padding:20px;max-width:1400px;margin:0 auto}}
nav{{padding:20px 40px;border-bottom:1px solid #27272a;display:flex;align-items:center;justify-content:space-between}}
h1{{font-size:28px;font-weight:700;padding:40px 20px 0;text-align:center}}
.subtitle{{text-align:center;color:#71717a;font-size:14px;padding:8px 20px 20px}}
.cta{{display:inline-block;background:#8b5cf6;color:#fff;padding:10px 24px;border-radius:12px;text-decoration:none;font-weight:600;font-size:14px}}
</style>
</head>
<body>
<nav><strong style="font-size:18px">OpenShorts</strong><a href="{APP_HOST}/" class="cta">Create Your Video</a></nav>
<h1>AI-Generated UGC Videos</h1>
<p class="subtitle">{len(videos)} videos generated · Low Cost & Premium modes</p>
<div class="grid">{cards_html}</div>
<div style="text-align:center;padding:40px"><a href="{APP_HOST}/" class="cta">Create Your Own UGC Video</a></div>
</body></html>''')


def _http_url_or_empty(value) -> str:
    """``value`` if it is an http(s) URL, else "" (no javascript:/data:)."""
    value = str(value or "").strip()
    return value if re.match(r"(?i)^https?://", value) else ""


@app.get("/video/{video_id}", response_class=HTMLResponse)
async def video_html_page(video_id: str):
    """SEO individual video page with og:video meta tags."""
    import html as html_mod
    loop = asyncio.get_running_loop()
    videos = await loop.run_in_executor(None, list_video_gallery, 200)
    meta = next((v for v in videos if v.get("video_id") == video_id), None)
    if not meta:
        raise HTTPException(status_code=404, detail="Video not found")

    # Raw values feed the JSON-LD (serialised as JSON by _json_ld) while the
    # escaped ones feed the markup; they are not interchangeable.
    raw_title = meta.get("title", "Untitled")
    raw_caption = meta.get("caption", "")
    title = html_mod.escape(raw_title)
    caption = html_mod.escape(raw_caption)
    narration = html_mod.escape(meta.get("full_narration", ""))
    # Everything below lands in markup, generated from user input (product
    # page scrape, Gemini output): escape it all, and only let http(s) URLs
    # into src/href/content so a javascript: URL cannot ride along either.
    raw_video_url = _http_url_or_empty(meta.get("video_url", ""))
    raw_actor_url = _http_url_or_empty(meta.get("actor_url", ""))
    video_url = html_mod.escape(raw_video_url)
    actor_url = html_mod.escape(raw_actor_url)
    duration = meta.get("duration", 0)
    mode = meta.get("video_mode", "")
    product = html_mod.escape(meta.get("product_name", ""))
    product_url = html_mod.escape(_http_url_or_empty(meta.get("product_url", "")))
    raw_language = str(meta.get("language", "en") or "en")
    language = raw_language if re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?", raw_language) else "en"
    hashtags = html_mod.escape(" ".join(str(h) for h in (meta.get("hashtags") or [])))
    cost = meta.get("cost_estimate", {}).get("total", 0)
    created = meta.get("created_at", "")
    actor_desc = html_mod.escape(meta.get("actor_description", ""))

    ld_json = _json_ld(
        {
            "@context": "https://schema.org",
            "@type": "VideoObject",
            "name": raw_title,
            "description": raw_caption,
            "thumbnailUrl": raw_actor_url,
            "contentUrl": raw_video_url,
            "uploadDate": created,
            "duration": f"PT{int(duration)}S",
            "width": 1080,
            "height": 1920,
            "inLanguage": language,
        }
    )

    mode_label = "Low Cost" if mode == "lowcost" else "Premium"

    return _ugc_html_response(f'''<!DOCTYPE html>
<html lang="{language}">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} - AI UGC Video | OpenShorts</title>
<meta name="description" content="{caption} {hashtags}">
<meta name="robots" content="{UGC_ROBOTS}">
<link rel="canonical" href="{GALLERY_HOST}/video/{video_id}">
<meta property="og:type" content="video.other">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{caption}">
<meta property="og:video" content="{video_url}">
<meta property="og:video:type" content="video/mp4">
<meta property="og:video:width" content="1080">
<meta property="og:video:height" content="1920">
<meta property="og:image" content="{actor_url}">
<meta name="twitter:card" content="player">
<meta name="twitter:title" content="{title}">
<meta name="twitter:image" content="{actor_url}">
<script type="application/ld+json">{ld_json}</script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#0a0a0c;color:#e4e4e7;font-family:-apple-system,BlinkMacSystemFont,sans-serif}}
nav{{padding:20px 40px;border-bottom:1px solid #27272a;display:flex;align-items:center;gap:16px}}
nav a{{color:#a1a1aa;text-decoration:none;font-size:14px}}
.container{{max-width:1000px;margin:0 auto;padding:40px 20px;display:grid;grid-template-columns:1fr 1fr;gap:40px}}
@media(max-width:768px){{.container{{grid-template-columns:1fr}}}}
video{{width:100%;border-radius:16px;background:#000}}
h1{{font-size:22px;font-weight:700;margin-bottom:8px}}
.meta{{color:#71717a;font-size:13px;margin-bottom:20px}}
.section{{margin-bottom:20px}}
.section h2{{font-size:13px;color:#71717a;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px}}
.section p{{font-size:14px;line-height:1.6}}
.badge{{display:inline-block;padding:3px 10px;border-radius:9999px;font-size:11px;font-weight:700}}
.cta{{display:inline-block;background:#8b5cf6;color:#fff;padding:10px 24px;border-radius:12px;text-decoration:none;font-weight:600;font-size:14px;margin-top:20px}}
</style>
</head>
<body>
<nav><strong>OpenShorts</strong><a href="{GALLERY_HOST}/gallery">Gallery</a><span style="color:#3f3f46">›</span><span style="color:#e4e4e7;font-size:14px">{title}</span></nav>
<div class="container">
<div><video src="{video_url}" poster="{actor_url}" controls autoplay playsinline style="aspect-ratio:9/16;object-fit:cover"></video></div>
<div>
<h1>{title}</h1>
<p class="meta">{duration:.0f}s · {mode_label} · ${cost:.2f} · {product}</p>
<div class="section"><h2>Caption</h2><p>{caption}</p><p style="color:#8b5cf6;margin-top:4px">{hashtags}</p></div>
<div class="section"><h2>Script</h2><p>{narration}</p></div>
<div class="section"><h2>Actor</h2><p>{actor_desc}</p></div>
{f'<div class="section"><h2>Product</h2><p><a href="{product_url}" style="color:#8b5cf6" target="_blank">{product}</a></p></div>' if product_url else ''}
<a href="{GALLERY_HOST}/gallery">← Back to Gallery</a>
<br><a href="{APP_HOST}/" class="cta">Create Your Own</a>
</div>
</div>
</body></html>''')


def _actor_owner_tag(user_id) -> Optional[str]:
    """Opaque per-user folder name for private actor images (no user id in
    the bucket). None off cloud, where actors stay in the shared gallery."""
    secret = _media_secret()
    if not secret or user_id is None:
        return None
    return hmac.new(secret.encode(), f"actor:{user_id}".encode(),
                    hashlib.sha256).hexdigest()[:24]


@app.get("/api/saasshorts/actor-gallery")
async def saasshorts_actor_gallery(request: Request):
    """The shared actor gallery, plus the signed-in caller's own actors."""
    try:
        owner_tag = _actor_owner_tag(await _owner_id(request))
        loop = asyncio.get_running_loop()
        images = await loop.run_in_executor(None, list_actor_gallery, owner_tag)
        return {"images": images}
    except Exception as e:
        raise _failure(e, "Loading the actor gallery") from e


class SaaSGenerateRequest(BaseModel):
    script: dict
    voice_id: Optional[str] = None
    actor_description: Optional[str] = None
    selected_actor_url: Optional[str] = None  # Pre-selected actor image URL
    retry_job_id: Optional[str] = None
    video_mode: str = "lowcost"  # "lowcost" or "premium"
    # Publishing to the public /gallery is opt-in: generated videos carry the
    # user's product name, URL and full script.
    share_to_gallery: bool = False


ACTOR_IMAGE_MAX_BYTES = 25 * 1024 * 1024


async def _selected_saas_actor(url, owner):
    def read_image():
        if url.startswith(("http://", "https://")):
            from security_utils import assert_public_url
            import ssrf_guard

            with ssrf_guard.guarded(), httpx.Client(timeout=30.0) as client:
                with client.stream("GET", assert_public_url(url)) as response:
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        if len(data) + len(chunk) > ACTOR_IMAGE_MAX_BYTES:
                            raise ValueError("Actor image is too large")
                        data.extend(chunk)
                    return bytes(data)
        relative = unquote(urlsplit(url).path).removeprefix("/").removeprefix("videos/")
        directory, _, filename = relative.partition("/")
        if not filename or not media_auth.is_servable(relative):
            raise ValueError("Invalid actor image")
        root = Path(OUTPUT_DIR, directory)
        candidate = _safe_under(OUTPUT_DIR, relative)
        if root.is_symlink() or candidate is None or Path(OUTPUT_DIR, relative).is_symlink():
            raise ValueError("Invalid actor path")
        stored_owner = _read_owner_marker(str(root))
        if BILLING_ENABLED and (owner is None or stored_owner != str(owner)):
            raise ValueError("Actor image is unavailable")
        with open(candidate, "rb") as handle:
            return handle.read(ACTOR_IMAGE_MAX_BYTES + 1)

    try:
        actor = await asyncio.to_thread(read_image)
    except (HTTPException, httpx.HTTPError, OSError, ValueError) as error:
        raise HTTPException(400, "The selected actor could not be loaded. Choose or upload the actor again.") from error
    if not actor or len(actor) > ACTOR_IMAGE_MAX_BYTES:
        raise HTTPException(400, "The selected actor image is empty or too large.")
    return actor


@app.post("/api/saasshorts/generate")
async def saasshorts_generate(
    req: SaaSGenerateRequest,
    request: Request,
    x_fal_key: Optional[str] = Header(None, alias="X-Fal-Key"),
    x_elevenlabs_key: Optional[str] = Header(None, alias="X-ElevenLabs-Key"),
):
    """Generate a SaaS UGC video from a script. Returns a job_id for polling."""
    await require_managed_entitlement(request)
    fal_key = _provider_key(x_fal_key, "FAL_KEY")
    elevenlabs_key = _provider_key(x_elevenlabs_key, "ELEVENLABS_API_KEY")

    if not fal_key:
        raise HTTPException(status_code=400, detail="Missing fal.ai API Key (X-Fal-Key header)")
    if not elevenlabs_key:
        raise HTTPException(status_code=400, detail="Missing ElevenLabs API Key (X-ElevenLabs-Key header)")

    owner = await _owner_id(request)
    actor = await _selected_saas_actor(req.selected_actor_url, owner) if req.selected_actor_url else None
    selected_digest = hashlib.sha256(actor).hexdigest() if actor is not None else None

    # Reuse previous work only when the actor selection is unchanged.
    job_id = str(uuid.uuid4())
    old_dir = None
    if req.retry_job_id:
        if not _is_uuid_id(req.retry_job_id):
            raise HTTPException(400, "Invalid retry job")
        previous = saas_jobs.get(req.retry_job_id)
        old_dir = _safe_under(OUTPUT_DIR, f"saas_{req.retry_job_id}")
        if previous is not None:
            await _assert_job_owner(request, previous)
            if previous.get("status") == "processing":
                raise HTTPException(409, "This video is still being generated.")
        if old_dir and os.path.isdir(old_dir) and BILLING_ENABLED:
            previous_owner = _read_owner_marker(old_dir)
            if previous_owner is None or owner is None or previous_owner != str(owner):
                raise HTTPException(404, "Previous video not found")
        if old_dir and os.path.isdir(old_dir):
            if selected_digest is not None:
                marker = Path(old_dir, ".selected-actor")
                saved_digest = marker.read_text() if marker.is_file() and not marker.is_symlink() else None
                if saved_digest != selected_digest:
                    old_dir = None
            if old_dir is not None:
                job_id = req.retry_job_id
        else:
            old_dir = None

    job_output_dir = old_dir or os.path.join(OUTPUT_DIR, f"saas_{job_id}")
    output = Path(job_output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected_actor_path = None
    if actor is not None:
        selected_actor_path = str(output / "selected_actor.png")
        with open(selected_actor_path, "wb") as handle:
            handle.write(actor)
        (output / ".selected-actor").write_text(selected_digest)
    if old_dir:
        for video in output.glob("*_final.mp4"):
            if not video.is_symlink() and video.stat().st_size == 0:
                video.unlink()
    saas_jobs[job_id] = {
        "user_id": owner, "status": "processing", "result": None,
        "output_dir": job_output_dir,
        "logs": _TimedLog(["Retrying with cached video assets." if old_dir else "SaaSShorts job started."]),
    }
    _write_owner_marker(job_output_dir, owner)

    config = {
        "fal_key": fal_key,
        "elevenlabs_key": elevenlabs_key,
        "voice_id": req.voice_id or "21m00Tcm4TlvDq8ikWAM",
        "actor_description": req.actor_description,
        "selected_actor_path": selected_actor_path,
        "video_mode": req.video_mode,
    }

    async def run_generation():
        await concurrency_semaphore.acquire()
        try:
            loop = asyncio.get_running_loop()

            def log_msg(msg):
                print(f"[SaaSShorts Job {job_id[:8]}] {msg}")
                if job_id in saas_jobs:
                    saas_jobs[job_id]["logs"].append(msg)

            def run():
                return generate_full_video(req.script, config, job_output_dir, log_msg)

            result = await loop.run_in_executor(_EDIT_POOL, run)

            if job_id in saas_jobs:
                video_filename = result["video_filename"]
                saas_jobs[job_id]["status"] = "completed"
                saas_jobs[job_id]["result"] = {
                    "video_url": f"/videos/saas_{job_id}/{video_filename}",
                    "video_filename": video_filename,
                    "duration": result.get("duration", 0),
                    "cost_estimate": result.get("cost_estimate", {}),
                    "script": req.script,
                }
                saas_jobs[job_id]["logs"].append("Video generation completed!")

                # Upload to public gallery — opt-in only: the metadata carries
                # the user's product name, URL and full script.
                if req.share_to_gallery:
                    try:
                        gallery_meta = {
                            "title": req.script.get("title", "Untitled"),
                            "hook_text": req.script.get("hook_text", ""),
                            "caption": req.script.get("caption", ""),
                            "hashtags": req.script.get("hashtags", []),
                            "full_narration": req.script.get("full_narration", ""),
                            "actor_description": req.script.get("actor_description", ""),
                            "style": req.script.get("style", "ugc"),
                            "language": req.script.get("language", "en"),
                            "duration": result.get("duration", 0),
                            "video_mode": req.video_mode,
                            "product_name": req.script.get("_product_name", ""),
                            "product_url": req.script.get("_product_url", ""),
                            "segments": req.script.get("segments", []),
                            "cost_estimate": result.get("cost_estimate", {}),
                        }
                        gallery_result = upload_video_to_gallery(
                            video_path=result["video_path"],
                            actor_image_path=result.get("actor_image", ""),
                            metadata=gallery_meta,
                            video_id=job_id[:8],
                        )
                        if gallery_result:
                            saas_jobs[job_id]["result"]["gallery_video_id"] = gallery_result["video_id"]
                            log_msg("📤 Uploaded to public gallery.")
                    except Exception as gallery_err:
                        log_msg(f"⚠️ Gallery upload skipped: {gallery_err}")

        except Exception as e:
            print(f"[SaaSShorts] ❌ Job {job_id} failed: {e}")
            if job_id in saas_jobs:
                saas_jobs[job_id]["status"] = "failed"
                saas_jobs[job_id]["logs"].append(f"Error: {str(e)}")
        finally:
            concurrency_semaphore.release()

    asyncio.create_task(run_generation())

    return {"job_id": job_id, "status": "processing"}


@app.get("/api/saasshorts/status/{job_id}")
async def saasshorts_status(job_id: str, request: Request):
    """Poll SaaSShorts job status."""
    if job_id not in saas_jobs:
        raise HTTPException(status_code=404, detail="SaaSShorts job not found")

    job = saas_jobs[job_id]
    await _assert_job_owner(request, job)
    return {
        "status": job["status"],
        "logs": job["logs"],
        "result": job.get("result"),
    }


@app.get("/api/saasshorts/voices")
async def saasshorts_voices(
    x_elevenlabs_key: Optional[str] = Header(None, alias="X-ElevenLabs-Key"),
):
    """List available ElevenLabs voices."""
    if x_elevenlabs_key:
        try:
            loop = asyncio.get_event_loop()
            voices = await loop.run_in_executor(
                None, get_elevenlabs_voices, x_elevenlabs_key
            )
            if voices:
                return {"voices": voices, "source": "elevenlabs"}
        except Exception:
            pass

    # Fallback to default voices
    return {
        "voices": [
            {"voice_id": vid, "name": name, "category": "default"}
            for name, vid in DEFAULT_VOICES.items()
        ],
        "source": "defaults",
    }


def _apply_local_settings(settings):
    global JOB_RETENTION_SECONDS, SOURCE_RETENTION_SECONDS
    if BILLING_ENABLED:
        return
    days = settings.get("retention_days")
    JOB_RETENTION_SECONDS = 0 if settings.get("keep_projects", True) else int(settings.get("retention_seconds", int(days or 1) * 86400))
    import local_settings
    SOURCE_RETENTION_SECONDS = local_settings.source_retention_seconds(settings, JOB_RETENTION_SECONDS)


async def _local_api_post(path, body):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 0)),
                                base_url="http://localhost", timeout=600) as client:
        response = await client.post(path, json=body)
        if response.status_code >= 400:
            raise HTTPException(response.status_code, "The local workflow request could not be completed")
        return response.json()


async def _local_job_status(job_id):
    job = jobs.get(job_id)
    if job:
        return {"status": job["status"], "result": job.get("result")}
    return None


async def _local_probe_duration(url):
    facts = await _probe_youtube_quality(url)
    return facts.get("duration")


async def _local_publish(job_id, index, workflow, offset, dedupe_key):
    from zoneinfo import ZoneInfo
    local = datetime.now(ZoneInfo(workflow["timezone"]))
    when = local.replace(hour=workflow["publish_hour"], minute=0, second=0, microsecond=0)
    if when <= local:
        when += timedelta(days=1)
    when += timedelta(days=offset)
    # The durable runner claims publishing before calling here. An uncertain
    # response is held for manual reconciliation instead of replaying a post.
    return await _local_api_post("/api/social/post", {"job_id": job_id, "clip_index": index,
        "platforms": workflow["platforms"], "user_id": os.environ.get("UPLOAD_POST_USER"),
        "scheduled_date": when.isoformat(), "timezone": workflow["timezone"],
        "pinterest_board_id": workflow.get("pinterest_board_id")})


async def _local_render_generated(job_id, idea, settings):
    import local_generation
    import local_projects
    lease = _project_lease(job_id, exclusive=True)
    try:
        if project_files.deleted(OUTPUT_DIR, job_id):
            raise HTTPException(409, "The generated project was deleted")
        _begin_job_dir(job_id)
        jobs[job_id] = {"status": "processing", "logs": _TimedLog(["Rendering the local narrated template."]),
                        "output_dir": os.path.join(OUTPUT_DIR, job_id)}
        def progress(message):
            from local_store import Store
            if job_id in jobs:
                jobs[job_id]["logs"].append(message)
            store = Store(OUTPUT_DIR)
            mapping = store.get("queue_jobs", job_id)
            if mapping:
                with store.transaction() as connection:
                    entry = Store.read(connection, "queue", mapping["queue_id"])
                    if entry and entry["status"] == "cancelled":
                        raise local_generation.GenerationCancelled()
                    if entry and entry["status"] == "rendering":
                        entry["message"] = message
                        Store.write(connection, "queue", entry["id"], entry)
        task = asyncio.create_task(asyncio.to_thread(local_generation.render, OUTPUT_DIR, job_id, idea, settings,
                                                     on_progress=progress))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            # The encoder owns its files until it exits, including shutdown.
            await task
            raise
        project = local_projects.read_project(Path(OUTPUT_DIR, job_id), _canonical_clip_file)
        jobs[job_id].update(status="completed", result=project["result"])
        return result
    except local_generation.GenerationCancelled:
        if job_id in jobs:
            jobs[job_id]["status"] = "cancelled"
        raise
    except Exception:
        if job_id in jobs:
            jobs[job_id]["status"] = "failed"
        raise
    finally:
        _end_job_dir(job_id)
        if lease:
            lease.close()


async def _local_campaign_publish(clip, entry):
    from local_campaign_provider import campaign_file
    path = campaign_file(OUTPUT_DIR, clip)
    lease = _project_lease(clip["job_id"])
    try:
        # Revalidate after acquiring the lease; deletion takes an exclusive one.
        path = campaign_file(OUTPUT_DIR, clip)
        return await _campaign_provider.publish(clip, entry, path)
    finally:
        if lease:
            lease.close()


async def _local_marketplace_payment_loop():
    while True:
        if not _draining and _read_instance_marker() in (None, INSTANCE_ID):
            try:
                await _marketplace_payments.auto_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Provider claims and uncertainty are retained in the ledger.
                # No response body or credential belongs in a background log.
                pass
        await asyncio.sleep(60)


if not BILLING_ENABLED:
    import local_automation
    import local_generation
    import local_projects
    import local_marketplace
    import local_marketplace_public
    import local_marketplace_payments
    import local_campaign_rewards
    import local_campaign_provider
    from local_public_boundary import OwnerSurfaceGuard
    import local_endcard_assets
    import local_layout_presets
    import local_campaigns
    import local_creation_presets
    import local_caption_vocabulary
    import local_montages
    _local_runner = local_automation.Runner(lambda: OUTPUT_DIR,
        submit=lambda body: _local_api_post("/api/process", body), job_status=_local_job_status,
        publish=_local_publish, render_generated=_local_render_generated,
        preview=local_generation.preview, templates=local_generation.templates, probe=_local_probe_duration,
        is_active=lambda: not _draining and _read_instance_marker() in (None, INSTANCE_ID))
    _montage_runner = local_montages.Runner(lambda: OUTPUT_DIR, _canonical_clip_file,
        is_active=lambda: not _draining and _read_instance_marker() in (None, INSTANCE_ID))
    _campaign_provider = local_campaign_provider.Adapter(lambda: OUTPUT_DIR)
    _marketplace_payments = local_marketplace_payments.Payments(lambda: OUTPUT_DIR)
    _campaign_rewards = local_campaign_rewards.Rewards(lambda: OUTPUT_DIR)
    _campaign_runner = local_campaign_rewards.Runner(_campaign_rewards,
        submit=lambda body: _local_api_post("/api/process", body), job_status=_local_job_status,
        publish=_local_campaign_publish, post_status=_campaign_provider.post_status,
        connect_profile=_campaign_provider.connect_profile, metrics=_campaign_provider.metrics,
        enabled=lambda: all(local_marketplace_payments.settings(OUTPUT_DIR)[name]
                            for name in ("public_enabled", "native_enabled")),
        is_active=lambda: not _draining and _read_instance_marker() in (None, INSTANCE_ID),
        capabilities=lambda: {"clipping_configured": bool(os.environ.get("GEMINI_API_KEY") or llm_backend.active()),
            "publishing_configured": _campaign_provider.configured(),
            "metrics_configured": _campaign_provider.configured()})
    app.include_router(local_settings.build_router(lambda: OUTPUT_DIR, _apply_local_settings))
    app.include_router(local_projects.build_router(lambda: OUTPUT_DIR, _canonical_clip_file,
        lambda job_id: _rerender_locks.setdefault(job_id, asyncio.Lock())))
    app.include_router(local_automation.build_router(_local_runner))
    app.include_router(local_marketplace.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_marketplace_public.build_owner_router(lambda: OUTPUT_DIR))
    app.include_router(local_campaign_rewards.build_owner_router(lambda: OUTPUT_DIR))
    app.include_router(local_endcard_assets.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_layout_presets.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_creation_presets.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_campaigns.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_caption_vocabulary.build_router(lambda: OUTPUT_DIR))
    app.include_router(local_montages.build_router(_montage_runner))
    app.add_middleware(OwnerSurfaceGuard, output_dir=lambda: OUTPUT_DIR)
