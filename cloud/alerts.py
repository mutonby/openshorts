"""Operational alerts for the admin (Telegram chat, plus ADMIN_EMAIL with SMTP).

Only what needs someone now goes out on the spot (``urgent=True``): a dead
download route, expired cookies, jobs failing in bulk, paid jobs stuck. The
rest (payments, sign-ups of a plan, cancellations, free-queue backlog, paid
proxy use...) is held and summed up in the daily digest (cloud/digest.py):
one message a day instead of one per event (``TELEGRAM_ALERTS=all`` brings the
per-event messages back).
"""
import html as _html
import asyncio
import json
import os
import re
import time
from collections import deque

from .config import settings
from .emails import send_email

_recent = deque(maxlen=12)          # rolling window of recent job outcomes (ok bool)
_last_alert = {}                    # alert kind -> last-sent epoch
_ALERT_COOLDOWN = 3600              # 1 hour between repeats of the same alert
_FAIL_WINDOW_MIN = 6               # need at least this many recent jobs to judge a rate
_FAIL_THRESHOLD = 5                # ...and this many failures among them
_FAILRATE_COOLDOWN = 3 * 3600       # an urgent failure-rate page at most every 3 h
# Failure categories that are the user's video, not an outage: they never page.
_CONTENT_FAILURES = ("no audio", "blocked content (user video)", "no clips found (user video)")

# Specific signatures of a genuine proxy / download-stage failure. Kept precise
# on purpose: a bare "proxy"/"credit"/"balance" match fired on any job whose logs
# merely echoed the proxy URL (yt-dlp debug) or whose video title contained one of
# those words, producing false "out of credits" alerts for jobs that actually
# failed later in processing. These phrases only appear in real proxy failures.
_PROXY_HINTS = (
    "proxyerror",
    "cannot connect to proxy",
    "failed to connect to proxy",
    "unable to connect to proxy",
    "proxy authentication required",
    "407 proxy",
    "http error 407",
    "tunnel connection failed",
    "402 payment required",
    "out of credits",
    "insufficient balance",
)


# An exit that answers the CONNECT with 403 is up and paid for: it refuses
# that one site (a provider that does not carry it). Topping up changes
# nothing, so only the signatures that do speak of the account count.
_EXIT_REFUSAL = "tunnel connection failed: 403"
_ACCOUNT_HINTS = (
    "proxy authentication required",
    "407 proxy",
    "http error 407",
    "402 payment required",
    "out of credits",
    "insufficient balance",
)


# A static exit answering the CONNECT with 429: the provider's fair-usage
# threshold for the period is spent and the plan is down to one connection per
# IP. Not a balance, not one site: every static refuses every request until
# the subscription is renewed (30-nov-2026, hours of failed downloads behind
# an alert that said "check your proxy balance").
_STATIC_CAP = "tunnel connection failed: 429"


def _looks_like_static_cap(err: str) -> bool:
    e = (err or "").lower()
    return _STATIC_CAP in e or ("proxyerror" in e and "429 too many requests" in e)


def _looks_like_proxy_error(err: str) -> bool:
    e = (err or "").lower()
    if _looks_like_static_cap(e):
        return False
    if _EXIT_REFUSAL in e:
        return any(k in e for k in _ACCOUNT_HINTS)
    return any(k in e for k in _PROXY_HINTS)


# The AI provider refusing the ACCOUNT, not the video: its prepaid credit is
# used up or the project reached its spending cap. Every job fails from then
# on, and each ends on "did not return usable clips", which reads as the
# user's video and was held for the digest while nothing came out for hours.
_AI_ACCOUNT_HINTS = (
    "prepayment credits",
    "credits are depleted",
    "spending cap",
    # OpenAI-compatible providers (xAI and the like) behind LLM_BASE_URL.
    "used all available credits",
    "doesn't have any credits",
    "monthly spending limit",
    "insufficient credits",
)


def _looks_like_ai_account_error(err: str) -> bool:
    e = (err or "").lower()
    return any(k in e for k in _AI_ACCOUNT_HINTS)


def _classify_failure(err: str) -> str:
    """One-word category for the last error, so the alert points the right way."""
    e = (err or "").lower()
    if _looks_like_static_cap(e):
        return "static proxy cap"
    if _looks_like_proxy_error(e):
        return "proxy"
    if _looks_like_ai_account_error(e):
        return "ai provider account"
    if "no_audio" in e or "no audio" in e:
        return "no audio"
    if "sign in to confirm" in e or "not a bot" in e or "http error 403" in e \
            or "http error 429" in e or "video unavailable" in e or "read timed out" in e:
        return "youtube download"
    if "whisper" in e or "faster_whisper" in e or "transcrib" in e or "av/container" in e:
        return "transcription"
    # User content rejected by the AI provider's policy filter — deterministic,
    # not actionable on our side. Named so the alert doesn't read as an outage.
    if "prohibited_content" in e or "blocked this video" in e or "blocked its answer" in e:
        return "blocked content (user video)"
    # The source held nothing clip-shaped (typically an already-short video) —
    # content-shaped like the policy block above, not an outage.
    if "did not return usable clips" in e or "clip detection failed" in e:
        return "no clips found (user video)"
    if "gemini" in e or "google.genai" in e:
        return "gemini"
    if "ffmpeg" in e or "reframe" in e:
        return "ffmpeg/render"
    return "mixed"


def _cooldown_ok(kind: str, cooldown: int = _ALERT_COOLDOWN) -> bool:
    now = time.time()
    if now - _last_alert.get(kind, 0) < cooldown:
        return False
    _last_alert[kind] = now
    return True


# Prefix on every OpenShorts Telegram message. The chat is shared with other
# products (Upload-Post, …), so this tags which one each alert is from.
TELEGRAM_PREFIX = "OPENSHORTS ✂️ - "


def user_ref(user_id) -> str:
    """How a user is named in an operational alert: never by email address.

    These alerts go to Telegram, whose Bot API is operated from outside the EEA
    with no adequacy decision and no DPA available to us — so the messages must
    not carry personal data. They used to read "alice@example.com bought +60
    minutes". The first 8 hex of the account uuid is enough for the operator to
    find the row (``select * from users where id::text like '3f9a1c2b%'``) and
    is not, on its own, an identifier of a person to anyone reading the chat.
    """
    ref = str(user_id or "").replace("-", "")
    return f"user {ref[:8]}" if ref else "a user"


class TelegramSendError(RuntimeError):
    """A failed Bot API call, its text already free of the bot token and the
    chat id (httpx puts the request URL, token included, in its messages)."""


def redact_telegram(text) -> str:
    """``text`` without the bot token or the chat id, for logs and errors."""
    out = str(text)
    for secret, label in ((settings.telegram_bot_token, "<bot-token>"),
                          (settings.telegram_chat_id, "<chat-id>")):
        secret = str(secret or "").strip()
        if len(secret) >= 4:
            out = out.replace(secret, label)
    # Any other bot URL that slipped in (a token rotated mid-flight).
    import re
    return re.sub(r"/bot[0-9]+:[A-Za-z0-9_-]+", "/bot<bot-token>", out)


async def send_telegram(text: str, *, raise_errors: bool = False):
    """Push a plain-text message to the admin's Telegram chat. No-op if unset.

    Best-effort by default: never raises — an alert failing must not break a
    webhook or job. ``raise_errors=True`` is for callers with their own retry
    (the daily digest), where swallowing the failure means losing the message.
    """
    if not settings.telegram_configured:
        return
    failure = None
    try:
        import httpx
        url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
        payload = {"chat_id": settings.telegram_chat_id,
                   "text": TELEGRAM_PREFIX + text,
                   "disable_web_page_preview": True}
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
    except Exception as e:
        failure = redact_telegram(f"{type(e).__name__}: {e}")
    if failure is None:
        return
    if raise_errors:
        # Raised outside the handler, so the original (whose message, args and
        # request carry the token-bearing URL) is not even its context.
        raise TelegramSendError(failure)
    print(f"⚠️  Telegram alert failed: {failure}")


def per_event() -> bool:
    """``TELEGRAM_ALERTS=all``: every alert goes out on its own, as before the
    digest. Default: only the urgent ones do."""
    return os.environ.get("TELEGRAM_ALERTS", "").strip().lower() == "all"


# --- Held for the digest ---------------------------------------------------------
# One JSON line per held alert in a file of the shared output dir, so a deploy
# loses nothing and the digest of whichever instance sends it sees both
# containers' events. Without a configured file (tests, self-host without a
# state dir) they are counted in memory.
_held_path = {"path": None}
_held_mem = []
_MONEY = re.compile(r"([$€£])\s?([0-9][0-9,]*(?:\.[0-9]+)?)")


def configure_digest(state_dir):
    _held_path["path"] = os.path.join(state_dir, ".alerts_held.jsonl") if state_dir else None


def digest_key(subject: str) -> str:
    """The kind of an alert, for counting: its first line without the figures
    that change from one to the next ("💵 Payment received: $12.00 USD",
    "⚠️ La cola sigue atascada (desde hace 3 h)")."""
    line = str(subject or "").strip().splitlines()[0] if str(subject or "").strip() else "?"
    line = re.split(r":\s| \(", line, maxsplit=1)[0]
    return line.strip()[:80] or "?"


def hold(subject: str):
    """Keep an alert for the daily digest instead of sending it now."""
    entry = {"t": time.time(), "k": digest_key(subject)}
    money = _MONEY.search(str(subject or ""))
    if money:
        try:
            entry["m"] = [money.group(1), float(money.group(2).replace(",", ""))]
        except ValueError:
            pass
    path = _held_path["path"]
    if not path:
        _held_mem.append(entry)
        return
    try:
        import fcntl
        with open(path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"⚠️  Held alert not written ({e}); kept in memory")
        _held_mem.append(entry)


def take_held(until: float):
    """The held alerts up to ``until``, removed from the store. Later ones
    (written while the digest is being built) stay for tomorrow's."""
    taken = [e for e in _held_mem if e.get("t", 0) <= until]
    _held_mem[:] = [e for e in _held_mem if e.get("t", 0) > until]
    path = _held_path["path"]
    if not path or not os.path.exists(path):
        return taken
    try:
        import fcntl
        with open(path, "r+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            keep = []
            for line in fh:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                (taken if float(e.get("t") or 0) <= until else keep).append(e)
            fh.seek(0)
            fh.truncate()
            for e in keep:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"⚠️  Held alerts not read ({e})")
    return taken


def give_back(entries):
    """A digest that could not be sent puts its alerts back for the retry."""
    for e in entries:
        _held_mem.append(e)


def summarize_held(entries) -> list:
    """One line per kind, busiest first: "🎉 New subscriber ×3", with the sum
    of the amounts when the alerts carried one."""
    counts, money = {}, {}
    for e in entries:
        k = e.get("k") or "?"
        counts[k] = counts.get(k, 0) + 1
        m = e.get("m")
        if m and len(m) == 2:
            per = money.setdefault(k, {})
            per[m[0]] = per.get(m[0], 0.0) + float(m[1])
    out = []
    for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        total = ", ".join(f"{sym}{v:,.2f}" for sym, v in sorted(money.get(k, {}).items()))
        out.append(f"{k} ×{n}" + (f" ({total})" if total else ""))
    return out


async def send_admin_alert(subject: str, body: str, *, urgent: bool = False):
    """Notify the admin. Urgent: now, on every configured channel (Telegram +
    email). Otherwise held for the daily digest (unless ``per_event()``)."""
    if not urgent and not per_event():
        # A file append under flock: off the event loop (E-22).
        await asyncio.to_thread(hold, subject)
        print(f"📥 Alert held for the daily digest: {digest_key(subject)}")
        return
    # Telegram first — instant, and configured independently of email.
    await send_telegram(f"{subject}\n\n{body}")
    await _email_admin(subject, body)


def email_channel() -> bool:
    return bool(settings.admin_email and settings.smtp_configured)


async def _email_admin(subject, body, *, raise_errors=False):
    """The email side of an admin alert. Without any channel the alert is
    printed, so it is never lost silently."""
    to = settings.admin_email
    if not email_channel():
        if not settings.telegram_configured:
            print(f"⚠️  [ADMIN ALERT] {subject}\n{str(body)[:500]}"
                  + ("" if to else "  (set ADMIN_EMAIL + SMTP_* or TELEGRAM_* to receive these)"))
        return
    # The body quotes job logs and error text: text, never markup.
    html = ("<pre style='font:13px/1.5 monospace;white-space:pre-wrap'>"
            f"{_html.escape(str(body))}</pre>")
    await send_email(to, f"[OpenShorts] {subject}", html, raise_errors=raise_errors)


async def notify(text: str, *, urgent: bool = False):
    """A one-message alert (first line = subject) under the same policy:
    on Telegram as one message, and by email too when an admin address is
    set (an email-only setup used to get nothing, E-18)."""
    text = str(text or "")
    subject, _, body = text.partition("\n")
    if not urgent and not per_event():
        # A file append under flock: off the event loop (E-22).
        await asyncio.to_thread(hold, subject)
        print(f"📥 Alert held for the daily digest: {digest_key(subject)}")
        return
    await send_telegram(text)
    await _email_admin(subject, body or subject)


# What a job's error text may carry that an alert must not (CLAUDE.md: never
# an email address or a video title in an alert, E-09). Clips are named after
# the video's title, so ffmpeg and tracebacks name it in every path.
_MEDIA_EXT = r"(?:mp4|mkv|webm|mov|m4a|mp3|wav|aac|opus|json|srt|ass|vtt|png|jpe?g|webp|txt|part)"
_QUOTED_FILE = re.compile(
    r"""(['"])[^'"\n]{0,400}?(?:/|\\|\.""" + _MEDIA_EXT + r""")[^'"\n]{0,400}?\1""", re.IGNORECASE)
_PATH = re.compile(r"""(?:[A-Za-z]:)?(?:[\w.\-]*[/\\])+[^\s'"]*""")
_BARE_FILE = re.compile(r"""[^\s'"/\\]+\.""" + _MEDIA_EXT + r"\b", re.IGNORECASE)
_TITLE_FIELD = re.compile(
    r"\b((?i:(?:video[ _])?title)\s*[:=]\s*)(?!\s*<title>).{0,300}?"
    r"(?=\s+(?:[^\w\s]|\w*(?:Error|ERROR|error)\b|Traceback|Download|Gemini|HTTP|\w+:)|$)")
_URL = re.compile(r"""\b[a-z][a-z0-9+.\-]*://([^/\s'"@]*@)?([^/\s'":?#]+)[^\s'"]*""", re.IGNORECASE)
_ADDRESS = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def redact_job_error(text, known=()) -> str:
    """``text`` fit for an admin alert: the given titles (``known``), title
    fields, file names and paths, and email addresses replaced by labels.
    The error words that classify the failure (codes, "Gemini", "proxy")
    stay. Never raises."""
    try:
        out = str(text or "")
        for value in known or ():
            value = str(value or "").strip()
            if len(value) >= 3:
                out = out.replace(value, "<title>")
        out = _TITLE_FIELD.sub(lambda m: m.group(1) + "<title>", out)
        # A link keeps its host only (credentials and the rest dropped).
        out = _URL.sub(lambda m: f"<url {m.group(2)}>", out)
        out = _QUOTED_FILE.sub(lambda m: m.group(1) + "<file>" + m.group(1), out)
        out = _PATH.sub("<path>", out)
        out = _BARE_FILE.sub("<file>", out)
        return _ADDRESS.sub("<email>", out)
    except Exception as e:
        print(f"⚠️  Alert text redaction failed: {type(e).__name__}")
        return "(error text withheld: it could not be redacted)"


async def record_job_outcome(ok: bool, error_text: str = "", *, titles=()):
    """Record a managed job's result and fire an alert if the picture looks bad.

    ``titles``: the job's video title(s), removed from the text with every
    other title-bearing part before it reaches an alert (E-09). The failure is
    classified on the original text."""
    _recent.append(bool(ok))
    if ok:
        return
    raw_error = str(error_text or "")
    error_text = redact_job_error(raw_error, titles)

    # 0) The static proxies' fair-usage cap: renewing the subscription is the
    # only fix, and the watcher takes it from here (nag, then the recovery
    # restarts the period counter).
    if _looks_like_static_cap(raw_error):
        _static_capped["since"] = _static_capped["since"] or time.time()
        if _cooldown_ok("static_cap"):
            await send_admin_alert(
                "🔴 Static proxies hit their fair-usage cap: renew the subscription",
                "A managed job failed because the static proxies answer every CONNECT "
                "with 429 Too Many Requests: the provider's traffic threshold for this "
                "period is spent. It is not the balance and not one video: nothing goes "
                "through them until the subscription is renewed. Meanwhile uncached "
                "YouTube downloads fall to the per-GB proxy until its daily budget runs "
                "out, then fail.\n\n"
                f"Error:\n{error_text[:600]}",
                urgent=True,
            )
        return

    # 1) Proxy / credits problem — most urgent, alert immediately AND open the
    # incident so the proxy watcher keeps nagging until the balance is back
    # (one alert at 3am is easy to miss; an exhausted proxy takes all
    # YouTube-URL ingest down until someone tops it up).
    if _looks_like_proxy_error(raw_error):
        if not _watch_down.get(_PAID_TARGET):
            _watch_down[_PAID_TARGET] = time.time()
            _watch_nag[_PAID_TARGET] = time.time()
        if _cooldown_ok("proxy"):
            await send_admin_alert(
                "🔴 Proxy error — may be out of credits",
                "A managed job failed with a proxy-related error. Check your proxy "
                "balance — downloads will keep failing until it's topped up.\n"
                "This repeats every 2 h until the proxy answers again.\n\n"
                f"Error:\n{error_text[:1200]}",
                urgent=True,
            )
        return

    # 1b) The AI provider is out of credit or at its spending cap: one job is
    # enough to know, every other one fails the same way until someone pays or
    # raises the cap. Repeats hourly while jobs keep failing on it.
    if _looks_like_ai_account_error(raw_error):
        if _cooldown_ok("ai_account"):
            await send_admin_alert(
                "🔴 AI provider refuses the account — out of credit or at its spending cap",
                "A managed job failed because the AI provider turned the account "
                "down. Every job fails until its credit is topped up or its cap "
                "raised.\nThis repeats every hour while jobs keep failing on it.\n\n"
                f"Error:\n{error_text[:1200]}",
                urgent=True,
            )
        return

    # 2) High failure rate — report it honestly and classify the last error
    # instead of always blaming the download path (it's often transcription of
    # a silent upload, a bad video, etc.).
    recent = list(_recent)
    fails = recent.count(False)
    if len(recent) < _FAIL_WINDOW_MIN or fails < _FAIL_THRESHOLD:
        return
    category = _classify_failure(raw_error)
    # The user's own video (silent, blocked, nothing clip-shaped) is no outage:
    # it goes to the digest. Anything else pages, at most every 3 h.
    urgent = category not in _CONTENT_FAILURES
    if _cooldown_ok("failrate", _FAILRATE_COOLDOWN if urgent else _ALERT_COOLDOWN):
        await send_admin_alert(
            f"⚠️ High job failure rate ({category})",
            f"{fails} of the last {len(recent)} managed jobs failed.\n\n"
            f"Last error:\n{error_text[:1200]}",
            urgent=urgent,
        )


# --- Proxy watcher --------------------------------------------------------------
# A dead download route takes YouTube-URL ingest down (or silently moves it to
# per-GB billing), and a single alert at the moment it dies is easy to miss.
# The watcher probes every configured route on a schedule, keeps nagging on
# Telegram until it's fixed, and confirms recovery (an exhausted balance
# answers 407 and was otherwise found by accident hours later).
#
# Watched targets:
# - "static proxy pool" (STATIC_PROXY_URLS): flat-rate ISP IPs, the primary
#   route. Ingest still works when they die (paid fallback) but every GB
#   starts costing money — that's worth a nag of its own.
# - "paid proxy" (PROXY_URL): the per-GB last resort; dead = ingest at risk.
_PROXY_PROBE_INTERVAL = 1800        # seconds between probes (30 min)
_PROXY_RENOTIFY = 7200              # keep nagging every 2 h while it stays down
# 204-No-Content endpoint: the probe costs a handful of bytes of paid traffic.
# Plain HTTP on purpose: HTTPS through some per-GB proxies fails in httpx with an SSL
# record-layer error even when the proxy is healthy (yt-dlp's stack is fine
# with it), which would make an HTTPS probe cry wolf. An exhausted balance
# rejects the request before forwarding, so HTTP still detects the 407.
_PROXY_PROBE_URL = "http://www.google.com/generate_204"
# The static pool gets probed against YouTube itself, not google.com: YouTube
# can refuse the static IPs for hours ("Video unavailable" / bot-check) while
# google.com keeps answering 204, so the watcher said UP and every job
# silently moved to the per-GB proxy. A healthy
# static must return the watch page with a playable player response; bytes
# through the statics are flat-rate, so the ~600 KB page is free.
_STATIC_PROBE_URL = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
_STATIC_OK_MARKERS = ('"playabilityStatus"', '"status":"OK"')
# The probe has to ask the way the DOWNLOAD asks, or it measures a question
# nobody in production is asking. Anonymously, a datacenter IP making ~400
# YouTube hits a day is rate-limited into "Sign in to confirm you're not a
# bot" — playabilityStatus comes back LOGIN_REQUIRED — while the very same IP
# serves every real download fine, because those carry these cookies
# (anonymous LOGIN_REQUIRED, with cookies OK, on the same IP). Without this
# the watcher cries wolf every 2 h and the alert tells you money is burning
# when none is.
_static_cookie_jar = None
_static_cookie_src = None

# The cookies themselves are a route: once Google rotates the session they
# came from, every download is anonymous whatever the file says, the statics
# get rate-limited into the bot-check one by one and jobs fall to per-GB
# billing. That is invisible to the pool probe (one IP still answering = UP)
# and to the ledger alert (it names the IPs, not the session): the paid cap
# can be hit while the watcher says nothing and yt-dlp warns "cookies are no
# longer valid" in every job log. The watch
# page carries the same signal yt-dlp reads: ytcfg "LOGGED_IN".
_COOKIE_TARGET = "YouTube session cookies"
_session_seen = {"logged_in": None}


def _note_session(body):
    """Record what the watch page says about the cookie session, if anything."""
    import re as _re
    m = _re.search(r'"LOGGED_IN":(true|false)', body or "")
    if m:
        _session_seen["logged_in"] = m.group(1) == "true"


def _probe_cookies():
    """The download's YOUTUBE_COOKIES as a jar httpx can send, or None.

    Parsed once and cached (the probe runs every 30 minutes). Never logged:
    the blob is a live YouTube session.
    """
    global _static_cookie_jar, _static_cookie_src
    raw = os.environ.get("YOUTUBE_COOKIES", "")
    if not raw:
        return None
    if raw == _static_cookie_src:
        return _static_cookie_jar
    jar = None
    try:
        import tempfile
        from http.cookiejar import MozillaCookieJar
        # Pre-validate: handed a blob that is not a cookie file, the stdlib
        # prints "http.cookiejar bug!" with a traceback before raising. That
        # would land in the container log every 30 minutes, so recognise the
        # shape ourselves (a Netscape record is 7 tab-separated fields).
        if not any(len(ln.split("\t")) == 7
                   for ln in raw.splitlines() if ln and not ln.startswith("#")):
            raise ValueError("not a Netscape cookie file")
        body = raw if raw.lstrip().startswith("# Netscape") else \
            "# Netscape HTTP Cookie File\n" + raw
        # A private temp dir that is removed once the jar is loaded: the file
        # is a live session, and a new one per cookie change used to stay on
        # disk for the life of the container (E-21).
        with tempfile.TemporaryDirectory(prefix="os-probe-") as directory:
            path = os.path.join(directory, "yt_cookies.txt")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(body if body.endswith("\n") else body + "\n")
            jar = MozillaCookieJar(path)
            jar.load(ignore_discard=True, ignore_expires=True)
    except Exception as e:
        print(f"\u26a0\ufe0f  Static probe could not read YOUTUBE_COOKIES ({type(e).__name__}); "
              f"probing anonymously, which YouTube bot-checks.")
        jar = None
    _static_cookie_src, _static_cookie_jar = raw, jar
    return jar


def _playability(body):
    """The playabilityStatus value in a watch page, for the alert detail."""
    import re as _re
    m = _re.search(r'"playabilityStatus":\{"status":"([A-Z_]+)"', body or "")
    return m.group(1) if m else "no player response"
_PROXY_STRIKES = 2                  # consecutive failed probes before alerting
_watch_down = {}                    # target name -> down-since epoch
_watch_nag = {}                     # target name -> last-nag epoch
_watch_strikes = {}                 # target name -> consecutive failed probes
_watch_paged = {}                   # target name -> its down alert went out as urgent
_static_capped = {"since": None}    # the statics answered 429 (fair-usage cap)

_PAID_TARGET = "paid proxy"
_STATIC_TARGET = "static proxy pool"


def _watch_targets():
    """[(name, [proxy urls])] — a target is up if ANY of its urls answers."""
    targets = []
    statics = [p.strip() for p in
               os.environ.get("STATIC_PROXY_URLS", "").split(",") if p.strip()]
    if statics:
        targets.append((_STATIC_TARGET, statics))
    paid = os.environ.get("PROXY_URL", "").strip()
    if paid:
        targets.append((_PAID_TARGET, [paid]))
    return targets


async def _probe_one(proxy):
    """(ok, detail) for one request through one proxy.

    The paid proxy keeps the plain-HTTP 204 probe (HTTPS through some per-GB
    proxies breaks in httpx even when healthy). A static IP is probed against a real
    YouTube watch page: answering is not enough, the page must carry a
    playable player response, or the IP is flagged and every download is
    about to fall through to per-GB billing.
    """
    is_paid = proxy == os.environ.get("PROXY_URL", "").strip()
    try:
        import httpx
        kwargs = {"proxy": proxy, "timeout": 20}
        if not is_paid:
            jar = _probe_cookies()
            if jar is not None:
                kwargs["cookies"] = jar
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.get(_PROXY_PROBE_URL if is_paid else _STATIC_PROBE_URL,
                                    follow_redirects=not is_paid)
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}"
        if is_paid:
            return True, ""
        body = resp.text or ""
        if "cookies" in kwargs:
            _note_session(body)
        if all(m in body for m in _STATIC_OK_MARKERS):
            return True, ""
        # Name what YouTube actually said. "LOGIN_REQUIRED" with cookies
        # configured means the session expired (rotate them); the old wording
        # blamed the IP for every case and sent us hunting the wrong thing.
        return False, (f"YouTube answered but the video is not playable "
                       f"(playabilityStatus: {_playability(body)})")
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _watch_severity(name):
    """(emoji, headline, impact) for a route being down, judged by what is
    actually affected. A dead fallback while the primary answers is a lost
    safety net, not an outage: the first version of this alert said "jobs
    will keep failing" for that case and read as the platform being down
    (27-aug-2026, a single ReadTimeout on the paid proxy)."""
    if name == _COOKIE_TARGET:
        return "🟠", "YouTube session cookies expired", (
            "YouTube no longer recognises the session in YOUTUBE_COOKIES, so every "
            "download runs anonymously: the static IPs get bot-checked and jobs fall "
            "to the PER-GB proxy (and fail once its daily budget is hit). Fix: log in "
            "to YouTube in a private window, export the cookies, close the window "
            "without logging out, update YOUTUBE_COOKIES and redeploy.")
    if name == _STATIC_TARGET and _static_capped["since"]:
        return "🔴", "static proxies hit their fair-usage cap", (
            "Every CONNECT through the static IPs gets 429 Too Many Requests: the "
            "provider's traffic threshold for this period is spent. Renew the static "
            "proxy subscription. Until then uncached YouTube downloads use the per-GB "
            "proxy and fail once its daily budget is spent. The period counter "
            "restarts by itself when the statics answer again.")
    static_down = bool(_watch_down.get(_STATIC_TARGET))
    paid_down = bool(_watch_down.get(_PAID_TARGET))
    other_configured = len(_watch_targets()) > 1
    if not other_configured:
        return "🔴", f"{name} DOWN", "It is the only YouTube route: YouTube-URL jobs are failing until it is fixed."
    if static_down and paid_down:
        return "🔴", "ALL YouTube proxies DOWN", "Static pool and paid proxy both fail: YouTube-URL jobs are failing. Direct file URLs are unaffected."
    if name == _STATIC_TARGET:
        return "🟠", "static proxy pool down, running on the paid proxy", ("YouTube jobs still work through the PER-GB paid proxy, so every download costs money until the statics are back.")
    return "ℹ️", "paid proxy (fallback) not answering", ("No impact right now: the static pool is UP and carries all YouTube jobs. You only lose the safety net if the statics fail too.")


async def _watch_update(name, ok, detail):
    """Shared incident state machine: alert on down, nag, confirm recovery.

    A route has to fail ``_PROXY_STRIKES`` probes in a row (30 min apart)
    before anyone is paged: one ReadTimeout on a per-GB proxy is routine."""
    now = time.time()
    if ok:
        _watch_strikes[name] = 0
        note = ""
        if name == _STATIC_TARGET and _static_capped["since"]:
            capped_down = bool(_watch_down.get(name))
            _static_capped["since"] = None
            # Only a cap the probe itself saw: a renewal is what lifted it, so
            # a new period starts now. A job's 429 the probe never confirmed
            # restarts nothing.
            if capped_down:
                try:
                    from . import static_proxy_budget
                    static_proxy_budget.reset()
                    note = " The fair-usage cap is lifted: the period counter restarts now."
                except Exception as e:
                    print(f"⚠️  Static proxy period not restarted: {type(e).__name__}: {e}")
        if _watch_down.get(name):
            mins = int((now - _watch_down[name]) / 60)
            await send_admin_alert(
                f"✅ {name} recovered",
                f"The {name} answers again after ~{mins} min down.{note}",
                urgent=bool(_watch_paged.get(name)),
            )
            _watch_down[name] = None
            _watch_paged[name] = False
            _watch_nag[name] = 0.0
        return
    _watch_strikes[name] = _watch_strikes.get(name, 0) + 1
    if name == _STATIC_TARGET and _looks_like_static_cap(detail):
        _static_capped["since"] = _static_capped["since"] or now
    # A rotated session or a spent fair-usage cap is deterministic (the same
    # answer on every IP), so it does not get the benefit of the doubt a
    # flaky proxy gets.
    strikes = 1 if (name == _COOKIE_TARGET or (
        name == _STATIC_TARGET and _static_capped["since"])) else _PROXY_STRIKES
    if not _watch_down.get(name):
        if _watch_strikes[name] < strikes:
            return  # one miss: wait for the next probe before saying anything
        _watch_down[name] = now
        _watch_nag[name] = now
        icon, headline, impact = _watch_severity(name)
        # A lost safety net (ℹ️) is no emergency; a dead route or a route
        # that bills per GB (🔴 / 🟠) is.
        _watch_paged[name] = icon != "ℹ️"
        await send_admin_alert(
            f"{icon} {headline}",
            f"{impact}\n\nThe {name} failed {strikes} probe(s) in a row "
            f"({_PROXY_PROBE_INTERVAL // 60} min apart). This repeats every 2 h "
            f"until it answers again.\n\nProbe error: {detail[:400]}",
            urgent=_watch_paged[name],
        )
    elif now - _watch_nag[name] >= _PROXY_RENOTIFY:
        _watch_nag[name] = now
        hours = (now - _watch_down[name]) / 3600
        icon, headline, impact = _watch_severity(name)
        # Keep nagging only while nothing works (or the session is gone);
        # the per-GB fallback carrying the jobs is in the digest.
        await send_admin_alert(
            f"{icon} {headline} ({hours:.1f} h)",
            f"{impact}\n\nProbe error: {detail[:400]}",
            urgent=icon == "🔴" or name == _COOKIE_TARGET,
        )


async def _static_budget_tick():
    try:
        from . import static_proxy_budget
        await static_proxy_budget.check()
    except Exception as e:
        print(f"⚠️  Static proxy budget check error: {e}")


async def proxy_watch_tick():
    """One probe cycle over every configured route."""
    # Paid-proxy events held back by the ledger's cooldown go out with the
    # next tick at the latest (cloud/proxy_ledger.flush_alerts).
    try:
        from . import proxy_ledger
        await proxy_ledger.flush_alerts()
    except Exception as e:
        print(f"⚠️  Paid proxy alert flush failed: {type(e).__name__}: {e}")
    _session_seen["logged_in"] = None
    for name, urls in _watch_targets():
        ok, detail = False, "no urls"
        for u in urls:
            ok, detail = await _probe_one(u)
            if ok:
                break
        await _watch_update(name, ok, detail)
    # Judged from the watch pages the static probes just fetched with the
    # cookies attached; nothing to say when no static answered at all.
    if _probe_cookies() is not None and _session_seen["logged_in"] is not None:
        await _watch_update(_COOKIE_TARGET, _session_seen["logged_in"],
                            'watch page ytcfg says "LOGGED_IN":false with the '
                            'configured cookies attached')
    await _static_budget_tick()


async def proxy_watch_loop():
    """Background task started from the app lifespan (managed mode only)."""
    while True:
        try:
            await proxy_watch_tick()
        except Exception as e:
            print(f"⚠️  Proxy watch error: {e}")
        await asyncio.sleep(_PROXY_PROBE_INTERVAL)
