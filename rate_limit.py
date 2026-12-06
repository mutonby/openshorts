"""Shared limits for public API entry points and HTTPS response headers."""
import asyncio
import hashlib
import logging
import os
import re
import sqlite3
import time

from starlette.responses import JSONResponse

from local_store import Store

_LOG = logging.getLogger(__name__)
_COLLECTION = "api_rate_limits"
_POLICIES = {
    "AUTH": ("RATE_LIMIT_AUTH", "30/600"),
    "PROCESS": ("RATE_LIMIT_PROCESS", "60/3600"),
    "MCP": ("RATE_LIMIT_MCP", "240/60"),
}


def _group(method, path):
    if path.startswith("/api/auth/") or path == "/.well-known/oauth-protected-resource":
        return "AUTH"
    if method == "POST" and (path == "/api/process" or path.startswith("/api/process/")):
        return "PROCESS"
    if path.rstrip("/") == "/mcp":
        return "MCP"
    return None


def _policy(group):
    name, default = _POLICIES[group]
    raw = os.getenv(name, default)
    if re.fullmatch(r"[0-9]{1,6}/[0-9]{1,6}", raw or ""):
        count, seconds = (int(value) for value in raw.split("/"))
        if 0 < count <= 10000 and 0 < seconds <= 86400:
            return count, seconds
    return tuple(int(value) for value in default.split("/"))


def _claim(output_dir, group, client, limit, window, now):
    ident = hashlib.sha256(f"{group}:{client}".encode()).hexdigest()
    with Store(output_dir).transaction() as connection:
        bucket = Store.read(connection, _COLLECTION, ident) or {"seen": []}
        times = [stamp for stamp in bucket["seen"] if now - stamp < window]
        if len(times) >= limit:
            return max(1, int(min(times) + window - now) + 1)
        times.append(now)
        Store.write(connection, _COLLECTION, ident, {"seen": times})
        return None


def purge(output_dir, now):
    store = Store(output_dir)
    if store.path.is_file():
        with store.transaction() as connection:
            connection.execute("DELETE FROM records WHERE collection=? AND updated<?", (_COLLECTION, now - 86400))


class TrafficPolicy:
    def __init__(self, app, output_dir):
        self.app = app
        self.output_dir = output_dir

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        hsts = os.getenv("HSTS_HEADER", "").strip()
        if scope.get("scheme") == "https" and hsts and all(32 <= ord(char) < 127 for char in hsts):
            downstream = send

            async def send(message):
                if message["type"] == "http.response.start":
                    headers = [(key, value) for key, value in message.get("headers", ())
                               if key.lower() != b"strict-transport-security"]
                    message = {**message, "headers": [*headers, (b"strict-transport-security", hsts.encode())]}
                await downstream(message)

        method, path = scope["method"], scope["path"]
        enabled = os.getenv("RATE_LIMIT_ENABLED", "1").strip().lower() not in ("0", "false", "off", "no")
        group = _group(method, path) if enabled and method != "OPTIONS" else None
        if group:
            client = scope.get("client")
            limit, window = _policy(group)
            try:
                retry = await asyncio.to_thread(_claim, self.output_dir(), group,
                                                client[0] if client else "", limit, window, time.time())
            except (sqlite3.Error, OSError, ValueError) as error:
                _LOG.warning("API rate-limit state unavailable (%s)", type(error).__name__)
                return await JSONResponse({"detail": "This endpoint is temporarily unavailable."},
                                          status_code=503, headers={"Retry-After": "3"})(scope, receive, send)
            if retry is not None:
                return await JSONResponse({"detail": "Too many requests. Try again shortly."},
                                          status_code=429, headers={"Retry-After": str(retry)})(scope, receive, send)
        return await self.app(scope, receive, send)
