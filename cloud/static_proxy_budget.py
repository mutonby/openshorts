"""How much of the static proxies' traffic allowance this period has used.

The flat-rate static ISP proxies (STATIC_PROXY_URLS) are sold as "unlimited",
but the provider applies a fair-usage threshold per subscription period: past
it the plan drops to one connection per IP and every CONNECT is answered
"429 Too Many Requests" until the subscription is renewed. On 30-nov-2026 that
took every uncached YouTube download down for hours, and the only alert said
"check your proxy balance", which pointed the wrong way.

The provider offers no API for this product's usage, so the count is ours:
the bytes every download attempt moved through a static exit, as recorded in
``proxy_usage`` (``main.py`` marks those attempts ``"static": true``). It
misses what never reaches the ledger (the early audio track, extraction
requests, the free tools), so it reads lower than the provider's dashboard:
set ``STATIC_PROXY_PERIOD_GB`` to the figure *of this count* at which you want
to be told, comfortably below the provider's threshold.

The period starts when the subscription is renewed. That cannot be seen from
here, so it is kept in a small state file in the output directory:
- the proxy watcher resets it when the statics answer again after a cap
  incident (a renewal is what lifts the cap);
- after a renewal made before the cap was hit, reset it by hand:
  ``python -m cloud.static_proxy_budget reset`` inside the API container.

Fail-open: a missing ledger or an unwritable state file never stops a job; at
worst the warning does not go out.
"""
from __future__ import annotations

import json
import os
import sys
import time

# The count (GB, as this module measures it) at which the urgent warning goes
# out. 0 disables the budget. An early, non-urgent heads-up goes out at
# EARLY_SHARE of it.
PERIOD_GB = float(os.environ.get("STATIC_PROXY_PERIOD_GB", "0") or 0)
EARLY_SHARE = 0.8
_STATE_FILE = ".static-proxy-period.json"
_CACHE_SECONDS = 600

_cache = {"at": 0.0, "start": None, "bytes": 0, "until": None}


def _state_path():
    d = os.environ.get("YT_ACCOUNT_STATE_DIR", "").strip() or "output"
    if not os.path.isdir(d):
        return None
    return os.path.join(d, _STATE_FILE)


def _env_start():
    """STATIC_PROXY_PERIOD_START (ISO date or epoch) seeds a host with no state."""
    raw = os.environ.get("STATIC_PROXY_PERIOD_START", "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        import datetime as _dt
        d = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=_dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def read_state() -> dict:
    """{"start": epoch, "alerted": [levels already sent this period]}."""
    path = _state_path()
    if path:
        try:
            with open(path) as f:
                st = json.load(f)
            if isinstance(st, dict) and float(st.get("start") or 0) > 0:
                alerted = st.get("alerted")
                return {"start": float(st["start"]),
                        "alerted": [str(a) for a in alerted] if isinstance(alerted, list) else []}
        except (OSError, ValueError, TypeError):
            pass
    start = _env_start()
    if start is None:
        # First run anywhere: count from now and remember it, so the period
        # does not slide forward on every restart.
        start = time.time()
        _write_state({"start": start, "alerted": []})
    return {"start": start, "alerted": []}


def _write_state(st: dict) -> bool:
    path = _state_path()
    if not path:
        return False
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def reset(now=None) -> float:
    """A new period starts now (the subscription was just renewed)."""
    now = time.time() if now is None else float(now)
    _write_state({"start": now, "alerted": []})
    _cache.update(at=0.0, start=None, bytes=0, until=None)
    return now


def mark_alerted(level: str):
    st = read_state()
    if level not in st["alerted"]:
        st["alerted"].append(level)
        _write_state(st)


def _is_static_attempt(a: dict) -> bool:
    """An attempt that went out through a static exit. Rows written before
    main.py recorded ``static`` are judged by their label (``HD-static2``,
    ``fallback-static``, ``static-fallback``)."""
    if "static" in a:
        return bool(a.get("static"))
    return "static" in str(a.get("label") or "")


def static_bytes_of(detail) -> int:
    """Bytes a download's route detail (PROXY_ROUTE) moved through the statics."""
    total = 0
    for a in (detail or {}).get("attempts") or []:
        if not isinstance(a, dict) or a.get("paid") or not _is_static_attempt(a):
            continue
        try:
            total += max(0, int(a.get("bytes") or 0))
        except (TypeError, ValueError):
            continue
    return total


async def bytes_this_period(start: float) -> int:
    """Static bytes recorded since ``start`` (cached a few minutes).

    Incremental: after the first read of a period only the rows newer than
    the last one counted are loaded, so the cost of a tick no longer grows
    with the whole period's history (E-23)."""
    now = time.time()
    same_period = _cache["start"] == start
    if same_period and now - _cache["at"] < _CACHE_SECONDS:
        return _cache["bytes"]
    import datetime as _dt
    from sqlalchemy import select
    from . import database as _db
    from .models import ProxyUsage
    since = _dt.datetime.fromtimestamp(start, _dt.timezone.utc)
    after = _cache.get("until") if same_period else None
    total = _cache["bytes"] if after is not None else 0
    latest = after
    q = (select(ProxyUsage.created_at, ProxyUsage.detail)
         .where(ProxyUsage.source == "download"))
    q = q.where(ProxyUsage.created_at > after) if after is not None \
        else q.where(ProxyUsage.created_at >= since)
    async with _db.session() as sess:
        rows = await sess.execute(q)
        for created_at, detail in rows:
            total += static_bytes_of(detail if isinstance(detail, dict) else None)
            if created_at is not None and (latest is None or created_at > latest):
                latest = created_at
    _cache.update(at=now, start=start, bytes=total, until=latest)
    return total


def due_level(used_bytes: int, alerted, budget_gb: float = None):
    """Which warning is due: "full", "early" or None."""
    budget_gb = PERIOD_GB if budget_gb is None else budget_gb
    if budget_gb <= 0:
        return None
    used_gb = used_bytes / 1e9
    if used_gb >= budget_gb and "full" not in alerted:
        return "full"
    if used_gb >= budget_gb * EARLY_SHARE and "early" not in alerted and "full" not in alerted:
        return "early"
    return None


async def check():
    """Warn once per level per period. Called by the proxy watcher tick."""
    if PERIOD_GB <= 0 or not os.environ.get("STATIC_PROXY_URLS", "").strip():
        return
    try:
        st = read_state()
        used = await bytes_this_period(st["start"])
    except Exception as e:
        print(f"⚠️ static proxy budget check failed ({type(e).__name__}: {e})")
        return
    level = due_level(used, st["alerted"])
    if not level:
        return
    import datetime as _dt
    since = _dt.datetime.fromtimestamp(st["start"], _dt.timezone.utc).strftime("%d %b %H:%M UTC")
    used_gb, budget = used / 1e9, PERIOD_GB
    from . import alerts
    if level == "full":
        title = "🔴 Static proxies near their fair-usage cap: renew now"
        body = (f"{used_gb:,.0f} GB through the static proxies since {since} "
                f"(warning set at {budget:,.0f} GB). Past the provider's threshold "
                "every CONNECT gets 429 and uncached YouTube downloads stop. Renew the "
                "static proxy subscription now, then reset the period: "
                "python -m cloud.static_proxy_budget reset")
    else:
        title = "🟠 Static proxies at 80% of this period's budget"
        body = (f"{used_gb:,.0f} GB through the static proxies since {since} "
                f"(urgent warning at {budget:,.0f} GB). Plan the renewal.")
    await alerts.send_admin_alert(title, body, urgent=level == "full")
    mark_alerted(level)


def _main(argv):
    if argv[:1] == ["reset"]:
        start = reset()
        print(f"Static proxy period restarted at {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(start))} UTC.")
        return 0
    st = read_state()
    print(json.dumps({"start": st["start"], "alerted": st["alerted"],
                      "period_gb": PERIOD_GB}))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
