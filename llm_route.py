"""Per-stage routing of text-only model calls to xAI (Grok), Gemini as fallback.

Every call this module routes has a Gemini path that already works; xAI is an
alternative provider for the same prompt and the same schema, chosen per stage
by environment and never required:

- ``LLM_ROUTE_CLIPS``  scoring + detail passes of ``main.get_viral_clips``
- ``LLM_ROUTE_TITLES`` pro-mode keyword titles (``pro_mode._ask_model``)
- ``LLM_ROUTE_TEXT``   the other text-only JSON calls (saasshorts scripts,
  free-tool metadata, thumbnail text passes, the editor's filter repair)

Each is ``gemini`` (default) or ``xai``, and ``xai`` only takes effect with
``XAI_API_KEY`` set. With none of them set nothing here runs: the callers go
straight to their Gemini code, as before. Nothing that sends an image, a frame
or a video goes through the xAI path.

A second, separate opt-in at the end of this module routes two stages that
send static frames (the 9:16 layout picker and Thumbnail Studio) to
OpenRouter: ``LLM_ROUTE_LAYOUT`` and ``LLM_ROUTE_THUMBNAIL``.

When a call is routed to xAI and xAI does not give a usable answer (HTTP
error, timeout, credit or rate limit, a body that is not JSON, JSON that does
not validate against the stage's schema), the SAME call is answered by Gemini
right away: the user never waits on, or sees, an xAI failure. Which provider
answered, and why a call fell back, is kept in the call's cost record and in
a small ledger shared by every process of the host.

Spending guard (``allowed``), checked before every xAI call:
- ``XAI_BALANCE_FLOOR_USD``: keep the team's prepaid credit balance above
  this. The balance is read from xAI's Management API (needs
  ``XAI_MANAGEMENT_KEY`` + ``XAI_TEAM_ID``): the month's invoice preview, net
  of what the month has used, never above the settled ledger. It is cached in
  the shared state file and refreshed at most every
  ``XAI_BALANCE_REFRESH_SECONDS``. At or under the
  floor every routed call goes to Gemini; calls come back to xAI once the
  balance is ``XAI_BALANCE_RESUME_MARGIN_USD`` above the floor (hysteresis).
  A balance older than ``XAI_BALANCE_MAX_AGE_SECONDS`` counts as unknown, and
  unknown means Gemini.
- ``XAI_MONTHLY_BUDGET_USD`` / ``XAI_DAILY_BUDGET_USD``: a cap on what THIS
  deployment spends on xAI per UTC month / day, counted from the real cost
  xAI reports on each response. They work with or without a management key;
  without one they are the only way to bound the spend, and a floor set with
  no way to read the balance and no budget sends everything to Gemini.
- A file named ``off`` in the state directory switches every stage back to
  Gemini at once, without a deploy; deleting it switches them on again.

State lives in ``LLM_ROUTE_STATE_DIR`` (default ``output/.llm_route``, a dot
entry of the output directory that no sweep touches): ``state.json``
(balance, pause flag, breaker, pending alerts) and ``ledger.json`` (per-day,
per-stage calls, tokens, USD, fallbacks and jobs). Both are small JSON files
updated under an exclusive ``flock``; reading them is the only thing a call
does on the hot path, besides the xAI request itself.
"""
from __future__ import annotations

import base64
import contextlib
import datetime as _dt
import fcntl
import json
import os
import time
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Type

import httpx

STAGES = ("clips", "titles", "text")

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MANAGEMENT_URL = "https://management-api.x.ai"
# A dated model id: an alias can be re-pointed to another release (and price).
DEFAULT_MODEL = "grok-4.20-0309-non-reasoning"
DEFAULT_TIMEOUT = 60.0

# USD per 1M tokens: (input, cached input, output), from xAI's model pricing.
# Only used when a response lacks ``usage.cost_in_usd_ticks`` (the billed cost,
# in units of 1e-10 USD), which xAI returns on every chat completion.
XAI_PRICES = {
    "grok-4.20-0309-non-reasoning": (1.25, 0.20, 2.50),
    "grok-4.20-0309-reasoning": (1.25, 0.20, 2.50),
    "grok-4.3": (1.25, 0.20, 2.50),
}
_FALLBACK_PRICES = (2.00, 0.50, 6.00)  # unknown model: the dearest listed tier
USD_PER_TICK = 1e-10

# Failures that send the next calls straight to Gemini for a while, so a dead
# key or a slow provider does not cost every call a failed request (or a
# timeout's wait) first.
_BREAKER_SECONDS = {"auth": 900, "credit": 900, "rate_limit": 120,
                    "timeout": 300, "connect": 120, "http_5xx": 60}

_STATE = "state.json"
_LEDGER = "ledger.json"
_OFF = "off"
_LEDGER_DAYS = 70
_MAX_EVENTS = 20

GUARD_REASONS = ("balance_floor", "balance_unknown", "monthly_budget",
                 "daily_budget", "no_balance_source")


# ------------------------------------------------------------------ settings
def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _num(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def api_key() -> str:
    return _env("XAI_API_KEY")


def base_url() -> str:
    return (_env("XAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def model_name() -> str:
    return _env("XAI_MODEL") or DEFAULT_MODEL


def timeout() -> float:
    return max(5.0, _num("XAI_TIMEOUT", DEFAULT_TIMEOUT))


def configured_route(stage: str) -> str:
    raw = _env(f"LLM_ROUTE_{stage.upper()}").lower()
    return "xai" if raw in ("xai", "grok") else "gemini"


def wants(stage: str) -> bool:
    """True when ``stage`` is configured to try xAI first (key present)."""
    return configured_route(stage) == "xai" and bool(api_key())


def any_wanted() -> bool:
    return any(wants(s) for s in STAGES)


def floor_usd() -> float:
    return max(0.0, _num("XAI_BALANCE_FLOOR_USD", 0))


def resume_margin_usd() -> float:
    default = max(1.0, floor_usd() * 0.1)
    return max(0.0, _num("XAI_BALANCE_RESUME_MARGIN_USD", default))


def monthly_budget_usd() -> float:
    return max(0.0, _num("XAI_MONTHLY_BUDGET_USD", 0))


def daily_budget_usd() -> float:
    return max(0.0, _num("XAI_DAILY_BUDGET_USD", 0))


def balance_readable() -> bool:
    return bool(_env("XAI_MANAGEMENT_KEY") and _env("XAI_TEAM_ID"))


def refresh_seconds() -> float:
    return max(30.0, _num("XAI_BALANCE_REFRESH_SECONDS", 300))


def max_age_seconds() -> float:
    return max(refresh_seconds(), _num("XAI_BALANCE_MAX_AGE_SECONDS", 1800))


# --------------------------------------------------------------------- state
def state_dir() -> Optional[str]:
    d = _env("LLM_ROUTE_STATE_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "output", ".llm_route")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return d if os.path.isdir(d) else None


def _read_json(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: str, data: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)


@contextlib.contextmanager
def _locked(name: str):
    """Yield the JSON document ``name`` of the state dir for update under an
    exclusive lock shared by every process of the host; written back on exit.
    Yields None (and writes nothing) when there is no usable state dir."""
    d = state_dir()
    if not d:
        yield None
        return
    path = os.path.join(d, name)
    fd = os.open(path + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = _read_json(path)
        before = json.dumps(data, sort_keys=True)
        yield data
        if json.dumps(data, sort_keys=True) != before:
            _write_json(path, data)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def read_state() -> dict:
    d = state_dir()
    return _read_json(os.path.join(d, _STATE)) if d else {}


def read_ledger() -> dict:
    d = state_dir()
    return _read_json(os.path.join(d, _LEDGER)) if d else {}


def switched_off() -> bool:
    d = state_dir()
    return bool(d) and os.path.exists(os.path.join(d, _OFF))


def _today(now: Optional[float] = None) -> str:
    return _dt.datetime.fromtimestamp(now or time.time(), _dt.timezone.utc).strftime("%Y-%m-%d")


def spent_usd(period: str, now: Optional[float] = None) -> float:
    """xAI USD this deployment spent in the current UTC ``day`` or ``month``."""
    today = _today(now)
    prefix = today if period == "day" else today[:7]
    total = 0.0
    for day, stages in (read_ledger().get("days") or {}).items():
        if not str(day).startswith(prefix):
            continue
        for rec in (stages or {}).values():
            if isinstance(rec, dict):
                total += float(rec.get("xai_usd") or 0)
    return total


# ------------------------------------------------------------------- balance
def _parse_balance(payload: dict) -> float:
    """USD of prepaid credit from the Management API's balance ledger.

    ``total.val`` is in US cents, as a string, and credit is NEGATIVE (a
    purchase is booked as a negative amount, spend as a positive one), so
    the ledger's credit is ``-total / 100``. Spend only reaches this ledger
    once a month is settled, so this figure overstates what is left by
    everything used since: see ``_parse_preview``."""
    total = (payload or {}).get("total") or {}
    return -float(total["val"]) / 100.0


def _parse_preview(payload: dict) -> float:
    """USD of prepaid credit left, from the current month's invoice preview.

    ``coreInvoice.prepaidCredits`` is the credit at the start of the billing
    month (negative cents, like the ledger) and ``prepaidCreditsUsed`` what
    this month has used of it so far (cents; xAI sends it negative). Their
    difference is the balance the console shows."""
    inv = (payload or {}).get("coreInvoice") or {}
    credits = -float((inv.get("prepaidCredits") or {})["val"])
    used = abs(float((inv.get("prepaidCreditsUsed") or {}).get("val") or 0))
    return (credits - used) / 100.0


def _management_client(**kwargs) -> httpx.Client:
    """Factory so tests can swap in ``httpx.MockTransport``."""
    return httpx.Client(timeout=10.0, **kwargs)


def refresh_balance(force: bool = False, now: Optional[float] = None) -> Optional[float]:
    """Read the prepaid balance from xAI and cache it in the shared state.

    Single flight across processes: a fresh value, or another process already
    fetching, means nothing is fetched here. Returns the cached balance (new
    or not), None when none is known. Never raises."""
    if not balance_readable():
        return None
    now = now or time.time()
    with _locked(_STATE) as st:
        if st is None:
            return None
        at = float(st.get("balance_at") or 0)
        if not force and now - at < refresh_seconds() and st.get("balance_usd") is not None:
            return float(st["balance_usd"])
        if float(st.get("refreshing_until") or 0) > now:
            return st.get("balance_usd")
        st["refreshing_until"] = now + 15
    usd, error = None, None
    try:
        base = (f"{(_env('XAI_MANAGEMENT_URL') or DEFAULT_MANAGEMENT_URL).rstrip('/')}"
                f"/v1/billing/teams/{_env('XAI_TEAM_ID')}")
        headers = {"Authorization": f"Bearer {_env('XAI_MANAGEMENT_KEY')}"}
        with _management_client() as client:
            # The preview is the source of truth (it includes this month's
            # unsettled spend); the ledger only ever lowers it, as a cross-check.
            resp = client.get(f"{base}/postpaid/invoice/preview", headers=headers)
            if resp.status_code >= 400:
                error = f"HTTP {resp.status_code}"
            else:
                usd = _parse_preview(resp.json())
                ledger = client.get(f"{base}/prepaid/balance", headers=headers)
                if ledger.status_code < 400:
                    try:
                        usd = min(usd, _parse_balance(ledger.json()))
                    except Exception:
                        pass
    except Exception as e:  # network, JSON, missing field
        usd, error = None, type(e).__name__
    with _locked(_STATE) as st:
        if st is None:
            return usd
        st.pop("refreshing_until", None)
        if usd is not None:
            st["balance_usd"] = round(usd, 2)
            st["balance_at"] = now
            st.pop("balance_error", None)
        else:
            st["balance_error"] = error
            st["balance_error_at"] = now
        return st.get("balance_usd")


# --------------------------------------------------------------------- guard
def _guard_reason(st: dict, now: float, refresh: bool) -> Optional[str]:
    """Why xAI must not be used now (one of GUARD_REASONS), or None."""
    monthly, daily = monthly_budget_usd(), daily_budget_usd()
    if monthly and spent_usd("month", now) >= monthly:
        return "monthly_budget"
    if daily and spent_usd("day", now) >= daily:
        return "daily_budget"
    floor = floor_usd()
    if not floor:
        return None
    if not balance_readable():
        # No way to see the balance: the budgets above are the only bound.
        return None if (monthly or daily) else "no_balance_source"
    at = float(st.get("balance_at") or 0)
    if refresh and now - at >= refresh_seconds():
        refresh_balance(now=now)
        st.update(read_state())
        at = float(st.get("balance_at") or 0)
    if st.get("balance_usd") is None or now - at > max_age_seconds():
        return "balance_unknown"
    balance = float(st["balance_usd"])
    paused_at_floor = st.get("paused") == "balance_floor"
    threshold = floor + (resume_margin_usd() if paused_at_floor else 0.0)
    return "balance_floor" if balance <= threshold else None


def _event(st: dict, kind: str, text: str, now: float) -> None:
    events = list(st.get("events") or [])
    events.append({"at": now, "kind": kind, "text": text})
    st["events"] = events[-_MAX_EVENTS:]


def _describe_pause(reason: str, st: dict) -> str:
    if reason == "balance_floor":
        return (f"xAI credit balance ${float(st.get('balance_usd') or 0):,.2f} is at or under "
                f"the floor (${floor_usd():,.0f}): text model calls answered by Gemini until it is "
                f"${floor_usd() + resume_margin_usd():,.0f} again.")
    if reason == "balance_unknown":
        return ("xAI credit balance could not be read for a while "
                f"({st.get('balance_error') or 'no value yet'}): text model calls answered by "
                "Gemini until it can.")
    if reason == "monthly_budget":
        return (f"xAI monthly budget (${monthly_budget_usd():,.0f}) used: text model calls "
                "answered by Gemini until the next UTC month.")
    if reason == "daily_budget":
        return (f"xAI daily budget (${daily_budget_usd():,.0f}) used: text model calls "
                "answered by Gemini until tomorrow (UTC).")
    return ("xAI floor set without a way to read the balance (no management key) and no "
            "budget: text model calls answered by Gemini.")


def allowed(stage: str, refresh: bool = True, now: Optional[float] = None) -> Tuple[bool, str]:
    """(may this call go to xAI, why not). ``refresh`` lets a stale balance be
    fetched inline (job processes); without it the cached value decides.
    Records pause/resume transitions as pending alerts. Never raises."""
    if not wants(stage):
        return False, "route"
    if switched_off():
        return False, "switched_off"
    now = now or time.time()
    try:
        st = read_state()
        if float(st.get("breaker_until") or 0) > now:
            return False, f"breaker_{st.get('breaker_reason') or 'open'}"
        reason = _guard_reason(st, now, refresh)
        _note_transition(reason, now)
        return (reason is None), (reason or "")
    except Exception as e:
        print(f"⚠️ [llm_route] guard error ({type(e).__name__}: {e}); using Gemini")
        return False, "guard_error"


def _note_transition(reason: Optional[str], now: float) -> None:
    with _locked(_STATE) as st:
        if st is None:
            return
        paused = st.get("paused")
        if reason and paused != reason:
            st["paused"] = reason
            st["paused_at"] = now
            _event(st, "paused", _describe_pause(reason, st), now)
        elif not reason and paused:
            st.pop("paused", None)
            st.pop("paused_at", None)
            _event(st, "resumed", "xAI back on for the routed text model calls "
                                  f"(was paused: {paused}).", now)


def _trip_breaker(reason: str, detail: str, now: Optional[float] = None) -> None:
    seconds = _BREAKER_SECONDS.get(reason)
    if not seconds:
        return
    now = now or time.time()
    with _locked(_STATE) as st:
        if st is None:
            return
        st["breaker_until"] = now + seconds
        st["breaker_reason"] = reason
        if reason in ("auth", "credit") and now - float(st.get("account_alert_at") or 0) > 6 * 3600:
            st["account_alert_at"] = now
            _event(st, "account", f"xAI refused the account ({reason}: {detail[:160]}). "
                                   f"Text model calls answered by Gemini; retrying xAI in "
                                   f"{seconds // 60} min.", now)


def take_events() -> List[str]:
    """Pending alert texts (pause, resume, account refusals), oldest first;
    each is handed out once."""
    with _locked(_STATE) as st:
        if not st or not st.get("events"):
            return []
        events = st.pop("events")
    return [str(e.get("text") or "") for e in events if isinstance(e, dict)]


def watch_tick(now: Optional[float] = None) -> List[str]:
    """Background check for the API process: refresh the balance when due,
    re-evaluate the guard (so a pause or resume is noticed without a job) and
    return the alerts to send. Blocking (HTTP); run it in a thread."""
    if not any_wanted():
        return []
    stage = next(s for s in STAGES if wants(s))
    if balance_readable() and floor_usd():
        refresh_balance(now=now)
    allowed(stage, refresh=False, now=now)
    return take_events()


# -------------------------------------------------------------------- ledger
def _bump(rec: dict, key: str, by: float = 1) -> None:
    total = (rec.get(key) or 0) + by
    rec[key] = total if isinstance(total, int) else round(float(total), 6)


def _record(stage: str, mutate: Callable[[dict], None], now: Optional[float] = None) -> None:
    try:
        with _locked(_LEDGER) as led:
            if led is None:
                return
            days = led.setdefault("days", {})
            rec = days.setdefault(_today(now), {}).setdefault(stage, {})
            mutate(rec)
            for old in sorted(days)[:-_LEDGER_DAYS]:
                days.pop(old, None)
    except Exception as e:  # the ledger must never fail a call
        print(f"⚠️ [llm_route] ledger not updated ({type(e).__name__}: {e})")


def _record_xai(stage: str, cost: dict) -> None:
    def m(rec):
        _bump(rec, "xai_calls")
        _bump(rec, "xai_input_tokens", cost.get("input_tokens") or 0)
        _bump(rec, "xai_cached_tokens", cost.get("cached_tokens") or 0)
        _bump(rec, "xai_output_tokens", cost.get("output_tokens") or 0)
        _bump(rec, "xai_usd", cost.get("total_cost") or 0)
        _bump(rec, "xai_seconds", cost.get("latency_s") or 0)
    _record(stage, m)


def _record_gemini(stage: str, kind: str, reason: str) -> None:
    def m(rec):
        bucket = rec.setdefault(kind, {})
        bucket[reason] = int(bucket.get(reason) or 0) + 1
    _record(stage, m)


def record_job(stage: str, costs: Iterable[dict]) -> str:
    """Count one job of ``stage`` by who answered its calls: ``xai`` (all),
    ``mixed`` (some fell back) or ``gemini`` (none on xAI)."""
    providers = {str((c or {}).get("provider") or "gemini") for c in costs or []}
    kind = "xai" if providers == {"xai"} else ("mixed" if "xai" in providers else "gemini")
    _record(stage, lambda rec: _bump(rec, f"jobs_{kind}"))
    return kind


# ---------------------------------------------------------------------- call
class XaiError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _client(**kwargs) -> httpx.Client:
    """Factory so tests can swap in ``httpx.MockTransport``."""
    t = timeout()
    return httpx.Client(timeout=httpx.Timeout(t, connect=min(10.0, t)), **kwargs)


_CREDIT_HINTS = ("credit", "spending limit", "spending cap", "billing", "insufficient")


def _classify_http(status: int, body: str) -> str:
    low = body.lower()
    if status == 402 or (status in (403, 429) and any(h in low for h in _CREDIT_HINTS)):
        return "credit"
    if status in (401, 403) or (status == 400 and "api key" in low):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status >= 500:
        return "http_5xx"
    return f"http_{status}"


def _cost(model: str, usage: dict, latency: float) -> dict:
    details = usage.get("prompt_tokens_details") or {}
    out_details = usage.get("completion_tokens_details") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int(details.get("cached_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0)
    reasoning = int(out_details.get("reasoning_tokens") or 0)
    p_in, p_cached, p_out = XAI_PRICES.get(model, _FALLBACK_PRICES)
    input_cost = ((prompt - cached) * p_in + cached * p_cached) / 1_000_000
    output_cost = (output + reasoning) * p_out / 1_000_000
    ticks = usage.get("cost_in_usd_ticks")
    billed = ticks is not None
    total = float(ticks) * USD_PER_TICK if billed else input_cost + output_cost
    return {
        "input_tokens": prompt,
        "cached_tokens": cached,
        "output_tokens": output,
        "thinking_tokens": reasoning,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total,
        "model": model,
        "provider": "xai",
        "price_estimated": not billed,
        "latency_s": round(latency, 2),
    }


def xai_generate(prompt: str, schema: Optional[Type] = None, *, stage: str = "text") -> Tuple[dict, dict]:
    """One chat completion that must come back as a JSON object (validated
    against the pydantic ``schema`` when given). Raises XaiError."""
    model = model_name()
    if schema is not None:
        fmt = {"type": "json_schema",
               "json_schema": {"name": getattr(schema, "__name__", "response").lower(),
                               "schema": schema.model_json_schema()}}
    else:
        fmt = {"type": "json_object"}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You answer with a single JSON object and nothing else."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "stream": False,
        "response_format": fmt,
    }
    effort = _env("XAI_REASONING_EFFORT")
    if effort:
        body["reasoning_effort"] = effort
    headers = {
        "Authorization": f"Bearer {api_key()}",
        "Content-Type": "application/json",
        # Same value for calls that share a prompt prefix: xAI caches prompts
        # per server and this routes them to the same one.
        "x-grok-conv-id": f"{stage}-{fmt['json_schema']['name'] if schema else 'json'}",
    }
    t0 = time.time()
    try:
        with _client() as client:
            resp = client.post(f"{base_url()}/chat/completions", json=body, headers=headers)
    except httpx.TimeoutException as e:
        raise XaiError("timeout", type(e).__name__)
    except httpx.HTTPError as e:
        raise XaiError("connect", f"{type(e).__name__}: {e}")
    latency = time.time() - t0
    if resp.status_code >= 400:
        raise XaiError(_classify_http(resp.status_code, resp.text), f"HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
    except Exception as e:
        raise XaiError("invalid_body", type(e).__name__)
    if choice.get("finish_reason") == "length":
        raise XaiError("truncated", "finish_reason=length")
    import gemini_worker  # local: keeps this module importable without the google SDK
    try:
        parsed = gemini_worker._parse_json_response_text(text)
    except Exception as e:
        raise XaiError("invalid_json", str(e)[:200])
    if not isinstance(parsed, dict):
        raise XaiError("invalid_json", "not a JSON object")
    if schema is not None:
        try:
            parsed = schema.model_validate(parsed).model_dump()
        except Exception as e:
            raise XaiError("schema", str(e)[:200])
    return parsed, _cost(model, data.get("usage") or {}, latency)


def run(stage: str, prompt: str, schema: Optional[Type], gemini_call: Callable[[], Tuple[dict, Optional[dict]]],
        *, refresh: bool = True) -> Tuple[dict, Optional[dict]]:
    """Answer one text call: xAI when routed and allowed, else (or when xAI
    fails) ``gemini_call()``, the caller's unchanged Gemini code. Returns
    ``(parsed, cost)``; the cost carries ``provider`` and, when Gemini
    answered a routed call, ``fallback_reason`` or ``gated_reason``.
    Exceptions from ``gemini_call`` propagate as they always did."""
    if not wants(stage):
        return gemini_call()
    ok, why = allowed(stage, refresh=refresh)
    fallback = None
    if ok:
        try:
            parsed, cost = xai_generate(prompt, schema, stage=stage)
            _record_xai(stage, cost)
            return parsed, cost
        except XaiError as e:
            fallback = e.reason
            _trip_breaker(e.reason, e.detail)
            print(f"   ↩️ xAI {stage} call failed ({e.reason}: {e.detail[:150]}); "
                  "answering it with Gemini.")
        except Exception as e:  # a bug here must cost a Gemini call, not the job
            fallback = "error"
            print(f"   ↩️ xAI {stage} call errored ({type(e).__name__}: {e}); "
                  "answering it with Gemini.")
        _record_gemini(stage, "fallbacks", fallback)
    else:
        _record_gemini(stage, "gated", why or "unknown")
    parsed, cost = gemini_call()
    cost = dict(cost) if isinstance(cost, dict) else {}
    cost.setdefault("provider", "gemini")
    if fallback:
        cost["fallback_reason"] = fallback
    else:
        cost["gated_reason"] = why
    return parsed, cost


class TextResponse:
    """What ``respond`` hands back when xAI answered: the one attribute the
    Gemini call sites read from a ``generate_content`` response."""

    def __init__(self, text: str):
        self.text = text


def respond(stage: str, prompt: str, gemini_call: Callable[[], object]):
    """For call sites that parse ``response.text`` themselves (JSON-object
    prompts): returns ``gemini_call()``'s own response when Gemini answers,
    or a ``TextResponse`` holding xAI's JSON. Always on the cached balance
    (these run inside API requests)."""
    if not wants(stage):
        return gemini_call()
    holder = {}

    def gemini():
        holder["response"] = gemini_call()
        return {}, None

    parsed, _ = run(stage, prompt, None, gemini, refresh=False)
    if "response" in holder:
        return holder["response"]
    return TextResponse(json.dumps(parsed, ensure_ascii=False))


def summarize(costs: Iterable[dict]) -> dict:
    """Per-provider totals of a job's call costs, for its cost record."""
    out: dict = {}
    fallbacks: dict = {}
    for c in costs or []:
        if not isinstance(c, dict):
            continue
        p = str(c.get("provider") or "gemini")
        rec = out.setdefault(p, {"calls": 0, "input_tokens": 0, "cached_tokens": 0,
                                 "output_tokens": 0, "total_cost": 0.0, "models": []})
        rec["calls"] += 1
        for k in ("input_tokens", "cached_tokens", "output_tokens"):
            rec[k] += int(c.get(k) or 0)
        rec["total_cost"] += float(c.get("total_cost") or 0)
        if c.get("model") and c["model"] not in rec["models"]:
            rec["models"].append(c["model"])
        why = c.get("fallback_reason") or c.get("gated_reason")
        if why:
            fallbacks[why] = fallbacks.get(why, 0) + 1
    result = {"by_provider": out}
    if fallbacks:
        result["gemini_because"] = fallbacks
    return result


# ----------------------------------------------------------------- openrouter
# Opt-in OpenRouter routing for static-frame vision (layout picker) and
# Thumbnail Studio (titles, concepts, description, image generation).
# Whole-video Gemini stages (silent-video clip selection, screencast
# detection, AI editor) stay on Google's Gemini SDK.
OPENROUTER_STAGES = ("layout", "thumbnail")
OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_LAYOUT_MODEL = "google/gemini-3.1-flash-lite"
OPENROUTER_DEFAULT_THUMBNAIL_MODEL = "google/gemini-3.7-flash"
OPENROUTER_DEFAULT_IMAGE_MODEL = "google/gemini-3.1-flash-image"
OPENROUTER_DEFAULT_TIMEOUT = 120.0


class OpenRouterError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def openrouter_api_key() -> str:
    key = _env("OPENROUTER_API_KEY")
    if key:
        return key
    import llm_backend
    if llm_backend.is_openrouter_url(llm_backend.base_url()):
        return _env("LLM_API_KEY")
    return ""


def openrouter_base_url() -> str:
    return (_env("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL).rstrip("/")


def openrouter_timeout() -> float:
    return max(5.0, _num("OPENROUTER_TIMEOUT", OPENROUTER_DEFAULT_TIMEOUT))


def openrouter_model(stage: str) -> str:
    if stage == "layout":
        return _env("OPENROUTER_LAYOUT_MODEL") or _env("OPENROUTER_MODEL") or OPENROUTER_DEFAULT_LAYOUT_MODEL
    if stage == "image":
        return _env("OPENROUTER_IMAGE_MODEL") or OPENROUTER_DEFAULT_IMAGE_MODEL
    return _env("OPENROUTER_THUMBNAIL_MODEL") or _env("OPENROUTER_MODEL") or OPENROUTER_DEFAULT_THUMBNAIL_MODEL


def configured_openrouter_route(stage: str) -> str:
    raw = _env(f"LLM_ROUTE_{stage.upper()}").lower()
    return "openrouter" if raw == "openrouter" else "gemini"


def wants_openrouter(stage: str) -> bool:
    """True when ``stage`` (``layout`` or ``thumbnail``) is opted in to
    OpenRouter and an API key is configured."""
    return configured_openrouter_route(stage) == "openrouter" and bool(openrouter_api_key())


def _openrouter_client(**kwargs) -> httpx.Client:
    """Factory so tests can swap in ``httpx.MockTransport``."""
    t = openrouter_timeout()
    return httpx.Client(timeout=httpx.Timeout(t, connect=min(10.0, t)), **kwargs)


def _openrouter_headers(url: Optional[str] = None) -> dict:
    import llm_backend
    headers = {
        "Authorization": f"Bearer {openrouter_api_key()}",
        "Content-Type": "application/json",
    }
    target = url if url is not None else openrouter_base_url()
    if llm_backend.is_openrouter_url(target):
        headers.update(llm_backend.openrouter_headers())
    return headers


def _image_data_url(data: bytes, mime_type: str = "image/jpeg") -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def _extract_message_text(message: dict) -> str:
    content = (message or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
        )
    return ""


def openrouter_chat(
    prompt: str,
    *,
    images: Optional[Sequence[bytes]] = None,
    schema: Optional[Type] = None,
    json_mode: bool = False,
    model: Optional[str] = None,
    stage: str = "thumbnail",
    temperature: float = 0.2,
) -> Tuple[str, dict]:
    """One OpenRouter ``/chat/completions`` call (text or static JPEG frames).

    Returns ``(content_text, usage_dict)``. Raises ``OpenRouterError``.
    """
    url = f"{openrouter_base_url()}/chat/completions"
    chosen_model = model or openrouter_model(stage)
    headers = _openrouter_headers(url)

    if images:
        user_content: object = [
            {"type": "image_url", "image_url": {"url": _image_data_url(b)}}
            for b in images
        ] + [{"type": "text", "text": prompt}]
    else:
        user_content = prompt

    messages = []
    if schema is not None or json_mode:
        messages.append({"role": "system", "content": "You answer with a single JSON object and nothing else."})
    messages.append({"role": "user", "content": user_content})

    formats: List[Optional[dict]] = []
    if schema is not None:
        formats.append({
            "type": "json_schema",
            "json_schema": {
                "name": getattr(schema, "__name__", "response").lower(),
                "schema": schema.model_json_schema(),
            },
        })
        formats.append({"type": "json_object"})
        formats.append(None)
    elif json_mode:
        formats.append({"type": "json_object"})
        formats.append(None)
    else:
        formats.append(None)

    last_rejection = ""
    try:
        with _openrouter_client() as client:
            for fmt in formats:
                body = {
                    "model": chosen_model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": False,
                }
                if fmt is not None:
                    body["response_format"] = fmt
                resp = client.post(url, json=body, headers=headers)
                if fmt is not None and resp.status_code in (400, 422):
                    low = resp.text.lower()
                    if any(k in low for k in ("response_format", "json_schema", "json_object", "format")):
                        last_rejection = resp.text[:200]
                        continue
                if resp.status_code >= 400:
                    raise OpenRouterError(
                        _classify_http(resp.status_code, resp.text),
                        f"HTTP {resp.status_code}: {resp.text[:200]}",
                    )
                data = resp.json()
                break
            else:
                raise OpenRouterError("http_400", f"response_format rejected: {last_rejection}")
    except OpenRouterError:
        raise
    except httpx.TimeoutException as e:
        raise OpenRouterError("timeout", type(e).__name__)
    except httpx.HTTPError as e:
        raise OpenRouterError("connect", f"{type(e).__name__}: {e}")
    except Exception as e:
        raise OpenRouterError("invalid_body", type(e).__name__)

    try:
        choice = (data.get("choices") or [{}])[0]
        text = _extract_message_text(choice.get("message") or {})
    except Exception as e:
        raise OpenRouterError("invalid_body", type(e).__name__)
    if choice.get("finish_reason") == "length":
        raise OpenRouterError("truncated", "finish_reason=length")
    return text, data.get("usage") or {}


def openrouter_json(
    prompt: str,
    *,
    images: Optional[Sequence[bytes]] = None,
    schema: Optional[Type] = None,
    model: Optional[str] = None,
    stage: str = "thumbnail",
) -> dict:
    """One OpenRouter JSON completion (optional static JPEG frames + optional
    pydantic schema validation). Raises ``OpenRouterError``."""
    text, _ = openrouter_chat(
        prompt, images=images, schema=schema, json_mode=True, model=model, stage=stage,
    )
    import gemini_worker  # local: keeps this module importable without the google SDK
    try:
        parsed = gemini_worker._parse_json_response_text(text)
    except Exception as e:
        raise OpenRouterError("invalid_json", str(e)[:200])
    if not isinstance(parsed, dict):
        raise OpenRouterError("invalid_json", "not a JSON object")
    if schema is not None:
        try:
            parsed = schema.model_validate(parsed).model_dump()
        except Exception as e:
            raise OpenRouterError("schema", str(e)[:200])
    return parsed


def _decode_data_url_image(url: str) -> Optional[bytes]:
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return None
    head, sep, payload = url.partition(",")
    if not sep or ";base64" not in head:
        return None
    try:
        return base64.b64decode(payload)
    except Exception:
        return None


def _extract_image_bytes(message: dict) -> Optional[bytes]:
    """Extract the first generated image's bytes from an OpenRouter message."""
    if not isinstance(message, dict):
        return None
    for item in message.get("images") or []:
        if isinstance(item, str):
            raw = _decode_data_url_image(item)
            if raw:
                return raw
            continue
        if not isinstance(item, dict):
            continue
        img_url = item.get("image_url")
        url = img_url.get("url") if isinstance(img_url, dict) else item.get("url")
        raw = _decode_data_url_image(url or "")
        if raw:
            return raw
        if isinstance(item.get("b64_json"), str):
            try:
                return base64.b64decode(item["b64_json"])
            except Exception:
                pass
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            img_url = part.get("image_url")
            url = img_url.get("url") if isinstance(img_url, dict) else part.get("url")
            raw = _decode_data_url_image(url or "")
            if raw:
                return raw
            inline = part.get("inline_data")
            if isinstance(inline, dict) and isinstance(inline.get("data"), str):
                try:
                    return base64.b64decode(inline["data"])
                except Exception:
                    pass
    return None


def openrouter_generate_image(
    prompt: str,
    *,
    reference_images: Optional[Sequence[bytes]] = None,
    aspect_ratio: str = "16:9",
    model: Optional[str] = None,
) -> bytes:
    """Generate one image via OpenRouter ``/chat/completions`` with
    ``modalities=["image", "text"]``. Returns raw image bytes or raises
    ``OpenRouterError``."""
    url = f"{openrouter_base_url()}/chat/completions"
    chosen_model = model or openrouter_model("image")
    headers = _openrouter_headers(url)

    if reference_images:
        user_content: object = [
            {"type": "image_url", "image_url": {"url": _image_data_url(b)}}
            for b in reference_images
        ] + [{"type": "text", "text": prompt}]
    else:
        user_content = prompt

    body = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": user_content}],
        "modalities": ["image", "text"],
        "image_config": {"aspect_ratio": aspect_ratio},
        "stream": False,
    }
    try:
        with _openrouter_client() as client:
            resp = client.post(url, json=body, headers=headers)
    except httpx.TimeoutException as e:
        raise OpenRouterError("timeout", type(e).__name__)
    except httpx.HTTPError as e:
        raise OpenRouterError("connect", f"{type(e).__name__}: {e}")
    if resp.status_code >= 400:
        raise OpenRouterError(
            _classify_http(resp.status_code, resp.text),
            f"HTTP {resp.status_code}: {resp.text[:200]}",
        )
    try:
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
    except Exception as e:
        raise OpenRouterError("invalid_body", type(e).__name__)
    raw = _extract_image_bytes(message)
    if not raw:
        reason = choice.get("finish_reason")
        raise OpenRouterError("no_image", f"OpenRouter returned no image (finish_reason={reason})")
    return raw
