"""Server-side product events to OpenPanel.

The browser already reports the funnel (Signup, CheckoutStarted, Subscribed,
QuotaWall*, UpsellModal*). This module reports what the browser cannot be
trusted for:

* **Job outcomes.** Ad-blockers eat a chunk of client-side analytics, and the
  interesting moment — a render finishing minutes later — often happens after
  the tab is gone. Server-side is the only place these are complete.
* **Repeat usage.** The one number that decides whether the product retains:
  how many users who processed a video came back for a second one.
  ``job_index`` on each event answers it directly: count distinct users at
  index 1 versus index >= 2, before and after a change.

Fire-and-forget by design. Analytics must never slow down or break a job, so
no failure is raised and every send runs in the background; a failed send is
logged (without the payload) so a broken setup is visible.

Events carry the account uuid, never personal data: ``track`` drops any
property named like an email address, IP or phone (``_PERSONAL_PROPS``) and any
value that looks like an address, so a caller cannot leak one by mistake.
"""
import asyncio
import os
import re

import httpx

_TIMEOUT = 5.0


def _config():
    """(api_url, client_id, client_secret) or None when not configured.

    Absent config is the normal state for self-hosted installs, so this stays
    silent rather than warning.
    """
    client_id = os.environ.get("OPENPANEL_CLIENT_ID", "").strip()
    if not client_id:
        return None
    # No built-in default host: the endpoint is the operator's own setting.
    api = os.environ.get("OPENPANEL_API_URL", "").strip().rstrip("/")
    if not api:
        _warn_once("OPENPANEL_CLIENT_ID is set but OPENPANEL_API_URL is not: "
                   "server-side analytics are off")
        return None
    return api, client_id, os.environ.get("OPENPANEL_CLIENT_SECRET", "").strip()


_warned = set()


def _warn_once(msg):
    if msg in _warned:
        return
    _warned.add(msg)
    print(f"⚠️ analytics: {msg}")


# Property names that would carry personal data to a third party. Compared
# case-insensitively after dropping ``_``/``-`` so ``buyer_email`` and
# ``customerEmail`` match too.
_PERSONAL_PROPS = frozenset({
    "email", "mail", "emailaddress", "ip", "ipaddress", "clientip", "remoteip",
    "phone", "phonenumber", "fullname",
})
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def _is_personal(key, value):
    norm = re.sub(r"[_\-\s]", "", str(key)).lower()
    if norm in _PERSONAL_PROPS or norm.endswith("email"):
        return True
    return isinstance(value, str) and bool(_EMAIL_RE.search(value))


def _safe_props(props):
    out = {}
    for k, v in props.items():
        if v is None:
            continue
        if _is_personal(k, v):
            _warn_once(f"dropped a personal property ({str(k)[:40]}) from an event")
            continue
        out[k] = v
    return out


# One client for every event, kept open. A client per event built a new TLS
# context and handshake each time: with an event on most requests that was a
# good share of the API's one core. Bound to the loop it was made on (tests
# and the MCP stdio entry point run their own loops).
_client = None
_client_loop = None


def _shared_client():
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client_loop is not loop or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=_TIMEOUT,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10))
        _client_loop = loop
    return _client


async def _post(payload):
    cfg = _config()
    if not cfg:
        return
    api, client_id, secret = cfg
    headers = {"openpanel-client-id": client_id, "Content-Type": "application/json"}
    if secret:
        headers["openpanel-client-secret"] = secret
    try:
        resp = await _shared_client().post(f"{api}/track", json=payload, headers=headers)
    except Exception as e:
        # Analytics must never surface into a job: logged, not raised. The
        # payload and the headers (client secret) stay out of the line.
        name = (payload.get("payload") or {}).get("name")
        print(f"⚠️ analytics: sending event {name!r} failed: {type(e).__name__}")
        return
    if getattr(resp, "status_code", 200) >= 400:
        name = (payload.get("payload") or {}).get("name")
        print(f"⚠️ analytics: event {name!r} refused with HTTP {resp.status_code}")


def track(name: str, user_id=None, **props):
    """Queue an event. Returns immediately; never raises.

    ``user_id`` becomes OpenPanel's profileId, which is what makes retention
    and repeat-usage questions answerable per user.
    """
    if not _config():
        return
    payload = {
        "type": "track",
        "payload": {
            "name": name,
            "properties": _safe_props(props),
        },
    }
    if user_id is not None:
        payload["payload"]["profileId"] = str(user_id)
    try:
        asyncio.get_running_loop().create_task(_post(payload))
    except RuntimeError:
        pass  # no loop (CLI/self-host path) — nothing to report to anyway


def track_revenue(user_id, amount_cents, currency="usd", **props):
    """Queue a ``revenue`` event in OpenPanel's native shape. Never raises.

    ``amount_cents`` is Stripe's integer minor-unit amount, negative for a
    refund. OpenPanel stores ``__revenue`` in minor units and divides by 100 in
    its own views (Overview card, revenue trend), so a $59 sale is sent as 5900;
    ``amount`` (major units) rides along because custom reports read raw
    properties without that formatting. Same contract as every other product
    on this OpenPanel instance, so revenue is comparable across them.
    """
    try:
        cents = int(amount_cents or 0)
    except (TypeError, ValueError):
        return
    if cents == 0:
        return
    props["__revenue"] = cents
    props["amount"] = round(cents / 100, 2)
    props["currency"] = (currency or "usd").upper()
    track("revenue", user_id=user_id, **props)


def acquisition_properties(attribution):
    """Flatten a ``SignupAttribution`` row (or any object with the same
    attributes, or None) into the props a revenue event carries.

    A Stripe webhook has no browser session, so the only way to know where a
    paying user came from is the first-touch snapshot recorded at sign-up.
    ``channel`` collapses it to one label: utm_source > referring host > direct.
    """
    if attribution is None:
        return {"channel": "direct"}
    get = lambda k: (getattr(attribution, k, None) or "").strip() or None  # noqa: E731
    created = getattr(attribution, "created_at", None)
    props = {
        "channel": get("utm_source") or get("referrer_host") or "direct",
        "utm_source": get("utm_source"),
        "utm_medium": get("utm_medium"),
        "utm_campaign": get("utm_campaign"),
        "referrer": get("referrer_host"),
        "landing_path": get("landing_path"),
        "signup_date": created.isoformat() if hasattr(created, "isoformat") else None,
    }
    return {k: v for k, v in props.items() if v}
