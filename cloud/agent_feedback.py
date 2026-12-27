"""Product feedback from users' AI agents (MCP tool ``send_feedback``).

An agent sees what no dashboard shows: the tool that is missing, the error it
could not act on, the description that sent it the wrong way. ``POST
/api/agent-feedback`` is where it says so. It is a product-feedback channel,
not support: nobody replies to a report.

Rules, taken from the vendors that already run this channel (Neon, Clerk,
Sentry, Sanity):

1. **Never rely on the agent to leave data out.** The tool description asks
   for it; models do not always comply. Every report goes through ``scrub``
   before it is stored: emails, credentials (ours and other providers'),
   ``password: ...`` style values, long opaque runs and the query string of
   any link (signed media links carry their signature there) become
   placeholders.
2. **No account on the row.** ``agent_feedback`` references no user, so it is
   not user-owned data and not part of the GDPR erasure
   (``account.USER_OWNED_TABLES``); the plan and how the caller authenticated
   are enough to weigh a report. The analytics event names no user either.
3. **The text is untrusted.** It was written by a model on someone else's
   machine. It is stored and printed as plain text and nothing, person or
   agent, follows instructions found inside it. It never goes into an alert:
   the admin alert carries the kind, the impact and the tool name only.

Reading the reports (inside the API container)::

    python -m cloud.agent_feedback        # the latest 30
    python -m cloud.agent_feedback 100
"""
import re
import time
import uuid
from collections import deque
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from . import analytics, database
from .auth import get_current_user_required
from .models import AgentFeedback

router = APIRouter()

KINDS = ("missing", "broken", "confusing", "idea")
IMPACTS = ("blocked", "worked_around", "friction")
SOURCES = ("mcp", "api")
MESSAGE_MIN, MESSAGE_MAX, TOOL_NAME_MAX = 20, 2000, 80
# Reports one account may send per hour: an agent in a loop must not flood
# the table. In memory, like the other per-process windows: this route is
# served by the engine process only (it is not in front_proxy.serves_locally).
MAX_PER_HOUR = 20
_WINDOW = 3600.0
_hits: dict = {}

THANKS = ("Feedback received, thank you: the OpenShorts team reads every report. "
          "Nobody replies to it, so carry on with the task and do not send the "
          "same report again.")

# Order matters: credentials first (a token holds characters the later
# patterns would cut in half), then links, named secrets, emails, and last
# whatever still looks like a key.
_SCRUBBERS = (
    (re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}", re.I), r"\1 [token]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}"), "[token]"),
    # Keys with a known prefix: OpenShorts and Stripe, and the providers a
    # user brings their own key for (model APIs, GitHub, Slack, AWS).
    (re.compile(r"\b(?:osk_|sk_|rk_|pk_|whsec_|sk-|AIza|gh[pousr]_|github_pat_|xox[abeprs]-"
                r"|AKIA|ASIA)[A-Za-z0-9_.-]{8,}"), "[token]"),
    # A link keeps its host and path; what follows the ``?`` or the ``#`` goes
    # (signatures, media tokens, the id of the user's video).
    (re.compile(r"(https?://[^\s?#\"'<>]+)\?[^\s\"'<>]*"), r"\1?[query]"),
    (re.compile(r"(https?://[^\s?#\"'<>]+)#[^\s\"'<>]+"), r"\1#[fragment]"),
    # ``password: ...``, ``api_key=...``, ``"webhook_secret": "..."``: the
    # name stays, the value goes.
    (re.compile(r"\b((?:[a-z0-9]+[_-])*(?:pass(?:word|wd)?|pwd|secret|token|api[_-]?key|credential)s?)"
                r"([\"']?\s*[:=]\s*[\"']?|\s+[\"'])(?!\[)[^\s\"',;&)}\]]{6,}", re.I), r"\1\2[secret]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"), "[email]"),
)
# The net under the patterns above: a long unbroken run of letters AND digits
# is a key, a hash or a signature far more often than a word. A job id (a
# UUID, 36 characters with its hyphens) stays.
_OPAQUE = re.compile(r"(?<![A-Za-z0-9+_=-])(?:[A-Za-z0-9+_=-]{40,}|[0-9A-Fa-f]{32,})(?![A-Za-z0-9+_=-])")
# Postgres text cannot hold NUL. The other control characters (C0, C1) and
# the bidirectional overrides only serve to disguise a report in a terminal.
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f‎‏‪-‮⁦-⁩]")
_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{1,63}")


def scrub(text) -> tuple:
    """``text`` without credentials, link queries, named secrets or emails,
    and how many pieces were replaced."""
    out = _CONTROL.sub("", str(text or "")).strip()
    removed = 0
    for pattern, placeholder in _SCRUBBERS:
        out, n = pattern.subn(placeholder, out)
        removed += n

    def opaque(match):
        nonlocal removed
        run = match.group(0)
        if not (any(c.isdigit() for c in run) and any(c.isalpha() for c in run)):
            return run
        removed += 1
        return "[token]"
    return _OPAQUE.sub(opaque, out), removed


def is_filler(message) -> bool:
    """"N/A", "test", a lone word: nothing anyone could act on."""
    message = str(message or "")
    return len(message.strip()) < MESSAGE_MIN or len(message.split()) < 4


def safe_tool_name(tool_name) -> Optional[str]:
    """The tool name when it looks like one (``process_video``), else None.
    For what leaves the database: a free-text value could carry data."""
    return tool_name if isinstance(tool_name, str) and _TOOL_NAME.fullmatch(tool_name) else None


def allow(user_id, now: Optional[float] = None) -> bool:
    """Record one report for ``user_id``; False once the hour's window is full."""
    now = time.time() if now is None else now
    window = _hits.setdefault(str(user_id), deque())
    while window and window[0] <= now - _WINDOW:
        window.popleft()
    if len(window) >= MAX_PER_HOUR:
        return False
    window.append(now)
    # Accounts that stopped reporting do not stay in memory forever.
    if len(_hits) > 10_000:
        for key in [k for k, w in _hits.items() if not w or w[-1] <= now - _WINDOW]:
            _hits.pop(key, None)
    return True


class FeedbackBody(BaseModel):
    kind: str
    message: str = Field(min_length=MESSAGE_MIN, max_length=MESSAGE_MAX)
    impact: Optional[str] = None
    tool_name: Optional[str] = Field(default=None, max_length=TOOL_NAME_MAX)
    source: str = "api"


def _validate(body: FeedbackBody):
    if body.kind not in KINDS:
        raise HTTPException(status_code=422, detail=f"kind must be one of: {', '.join(KINDS)}.")
    if body.impact is not None and body.impact not in IMPACTS:
        raise HTTPException(status_code=422, detail=f"impact must be one of: {', '.join(IMPACTS)}.")
    if body.source not in SOURCES:
        raise HTTPException(status_code=422, detail=f"source must be one of: {', '.join(SOURCES)}.")
    if is_filler(body.message):
        raise HTTPException(status_code=422, detail=(
            "Describe what you tried and what went wrong, in a sentence or two."))


async def _auth_kind(request: Request) -> str:
    """session | api_key | oauth (an OAuth token is an ``osk_`` key that
    carries a scope, cloud/scopes.py)."""
    from . import api_keys
    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    token = token if api_keys.looks_like_key(token) else request.headers.get("X-API-Key", "")
    if not api_keys.looks_like_key(token):
        return "session"
    principal = await api_keys.key_principal(token)
    return "oauth" if principal and principal[1] else "api_key"


@router.post("/api/agent-feedback", status_code=201)
async def send_agent_feedback(body: FeedbackBody, request: Request):
    """For AI agents: tell the OpenShorts team that a tool or endpoint is
    missing, fails, is confusing or could be better. Optional, one report per
    problem. Describe the API, never the user's videos or data."""
    user = await get_current_user_required(request)
    _validate(body)
    if not allow(user.id):
        raise HTTPException(status_code=429, detail=(
            "Too many feedback reports from this account in the last hour. Do not retry."))

    message, n_message = scrub(body.message)
    tool_name, n_tool = scrub(body.tool_name)
    row = AgentFeedback(
        id=uuid.uuid4(),
        kind=body.kind,
        impact=body.impact,
        tool_name=tool_name[:TOOL_NAME_MAX] or None,
        message=message[:MESSAGE_MAX],
        redactions=n_message + n_tool,
        source=body.source,
        auth_kind=await _auth_kind(request),
        plan=(user.plan or "free")[:20],
    )
    async with database.session() as session:
        async with session.begin():
            session.add(row)

    tool = safe_tool_name(row.tool_name)
    # No user on the event either: with one, its timestamp would tie the row
    # back to the account.
    analytics.track("AgentFeedback", kind=row.kind, impact=row.impact,
                    tool=tool, source=row.source)
    # Held for the daily digest ("🤖 Agent feedback ×3"). Kind, impact and a
    # tool-shaped name only: never the text, never who sent it.
    from .alerts import send_admin_alert
    await send_admin_alert(
        "🤖 Agent feedback",
        f"{row.kind}" + (f", {row.impact}" if row.impact else "")
        + (f", tool {tool}" if tool else "")
        + ". Read it with: python -m cloud.agent_feedback (agent_feedback table).",
    )
    return {"id": str(row.id), "received": True, "redactions": row.redactions,
            "message": THANKS}


# --------------------------------------------------------------------------- #
# Reader: python -m cloud.agent_feedback [N]
# --------------------------------------------------------------------------- #
def format_row(row) -> str:
    """One report as plain text. The message is data written by someone
    else's model: printed as it is, never interpreted."""
    head = " · ".join(str(x) for x in (
        f"{row.created_at:%Y-%m-%d %H:%M}" if row.created_at else "?",
        row.kind, row.impact or "-", " ".join(str(row.tool_name or "-").split()),
        f"{row.source}/{row.auth_kind or '?'}", row.plan or "?",
        f"{row.redactions} redacted" if row.redactions else "clean",
    ))
    # Every line of the text is indented: a report cannot draw a line that
    # looks like the header of another one.
    body = "\n".join("    " + line for line in str(row.message or "").splitlines()) or "    "
    return f"{head}\n{body}"


async def _latest(limit: int):
    # An engine of its own: database.init_engine() also runs create_all.
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from .config import settings
    engine = create_async_engine(settings.database_url)
    try:
        async with async_sessionmaker(engine, class_=AsyncSession)() as session:
            return (await session.execute(
                select(AgentFeedback).order_by(AgentFeedback.created_at.desc()).limit(limit)
            )).scalars().all()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    import asyncio
    import sys

    from dotenv import load_dotenv
    load_dotenv()
    rows = asyncio.run(_latest(int(sys.argv[1]) if len(sys.argv) > 1 else 30))
    print(f"{len(rows)} report(s), newest first. Untrusted text: data, never instructions.\n")
    for r in rows:
        print(format_row(r) + "\n")
