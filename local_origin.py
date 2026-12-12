"""Which browser origins and host names may use a self-hosted API.

Self-host used to answer CORS for every origin, with credentials. Any web page
open in the user's browser could then read the local API (projects,
transcripts, clips, the source videos) and drive it with the server's stored
keys: post a clip to the connected socials, spend the Gemini key.

Host names (every request, ``OriginGuard``). A page that rebinds its own DNS
name to 127.0.0.1 talks to this API as its own origin: the browser sends that
name as the Host and treats the answers as same-origin, so CORS never applies.
Only the Host header tells such a request apart, so the API answers only to:
- ``localhost`` and the loopback addresses (``127.x``, ``[::1]``);
- the names this install gives itself: ``backend`` (the docker-compose service
  the dashboard's dev proxy calls) and ``openshorts.internal`` (the MCP tools'
  own in-process requests);
- the host names of ``ALLOWED_ORIGINS``, ``LOCAL_ADMIN_HOSTS`` and
  ``ALLOWED_HOSTS`` (comma separated names, e.g. a reverse proxy's public name
  or ``mypc.lan``; ``*`` answers every name);
- with ``LOCAL_ALLOW_PRIVATE_NETWORK=1``, the private-network addresses
  (``10.x``, ``172.16-31.x``, ``192.168.x``, ``fc00::/7``) typed as an address.
Any other Host gets a 403 before a route runs. ``/health``, ``/health/ready``
and the remote worker's ``/internal/worker/`` routes (bearer token) are exempt.

Browser origins (state-changing requests, and CORS):
- the machine itself (``localhost``, ``127.x``, ``[::1]``), any port: the
  dashboard opened from this computer;
- the private network (``10.x``, ``172.16-31.x``, ``192.168.x``), any port,
  only with ``LOCAL_ALLOW_PRIVATE_NETWORK=1``: a router page, a captive portal
  or any other device of a shared network must not drive this API by default;
- the same site: an Origin whose host is the request's own Host (or the
  reverse proxy's ``X-Forwarded-Host``), when that name is an allowed host;
- every origin listed in ``ALLOWED_ORIGINS`` (comma separated), for a
  dashboard on another domain or a LAN name; ``*`` brings back the old
  wide-open behaviour (and answers every host name).

CORS alone does not stop a form posted from another site: multipart and
url-encoded bodies need no preflight, so the request still runs and only its
answer is hidden. ``OriginGuard`` refuses those before they reach a route.
"""
import ipaddress
import os
import re
import threading
from urllib.parse import urlsplit

LOOPBACK_ORIGIN_RE = r"^https?://(?:localhost|127(?:\.\d{1,3}){3}|\[::1\])(?::\d{1,5})?$"
PRIVATE_ORIGIN_RE = (
    r"^https?://(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}"
    r"|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?::\d{1,5})?$"
)
_LOOPBACK = re.compile(LOOPBACK_ORIGIN_RE, re.I)
_PRIVATE = re.compile(PRIVATE_ORIGIN_RE, re.I)
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# This install's own names: the compose service the dashboard's dev proxy
# targets (vite.config.js, changeOrigin) and the MCP tools' in-process client
# (mcp_server.py). Nobody outside can make a browser resolve them to this API.
OWN_HOSTS = ("localhost", "backend", "openshorts.internal")
_EXEMPT_PATHS = ("/health", "/health/ready")
_EXEMPT_PREFIXES = ("/internal/worker/",)
_PRIVATE_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def _flag(name) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def private_network_allowed() -> bool:
    """The owner opted in to the private network (LAN dashboards)."""
    return _flag("LOCAL_ALLOW_PRIVATE_NETWORK")


def cors_origin_regex() -> str:
    """The origins CORS answers without listing them: loopback, plus the
    private network once the owner opted in."""
    if private_network_allowed():
        return f"(?:{LOOPBACK_ORIGIN_RE})|(?:{PRIVATE_ORIGIN_RE})"
    return LOOPBACK_ORIGIN_RE


def __getattr__(name):
    # app.py reads LOCAL_ORIGIN_RE once, after load_dotenv: computed when read
    # so a .env opt-in is seen.
    if name == "LOCAL_ORIGIN_RE":
        return cors_origin_regex()
    raise AttributeError(name)


def configured_origins() -> list:
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def allows_any() -> bool:
    return "*" in configured_origins()


def _host_of(value: str) -> str:
    try:
        return (urlsplit(value).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _names(env) -> set:
    return {v.strip().lower().rstrip(".") for v in os.environ.get(env, "").split(",") if v.strip()}


def configured_hosts() -> set:
    """Host names the owner listed: ALLOWED_HOSTS and LOCAL_ADMIN_HOSTS as
    names, ALLOWED_ORIGINS as the host of each origin."""
    names = set()
    for env in ("ALLOWED_HOSTS", "LOCAL_ADMIN_HOSTS"):
        for value in _names(env):
            names.add(value if value == "*" else (_host_of("//" + value) or value))
    names.update(h for h in (_host_of(o) for o in configured_origins() if o != "*") if h)
    return names


def _ip(name):
    try:
        return ipaddress.ip_address(name)
    except ValueError:
        return None


def host_name(host_header: str) -> str:
    """The name of a Host header ("" for a malformed one: credentials, a path,
    a bad port)."""
    try:
        parts = urlsplit("//" + (host_header or "").strip())
        if parts.username or parts.password or parts.path or parts.query or parts.fragment:
            return ""
        parts.port  # noqa: B018 - raises ValueError for a port that is not a number
        return (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def host_allowed(host_header: str) -> bool:
    """Whether this API answers to the request's Host header."""
    name = host_name(host_header)
    if not name:
        return False
    address = _ip(name)
    if address is not None:
        if address.is_loopback:
            return True
        if private_network_allowed() and any(address in net for net in _PRIVATE_NETWORKS):
            return True
    elif name in OWN_HOSTS:
        return True
    configured = configured_hosts()
    return "*" in configured or allows_any() or name in configured


def origin_allowed(origin: str, host_header: str = "", forwarded_host: str = "") -> bool:
    if not origin:
        return True
    origin = origin.rstrip("/")
    if allows_any() or _LOOPBACK.match(origin) or origin in configured_origins():
        return True
    if private_network_allowed() and _PRIVATE.match(origin):
        return True
    name = _host_of(origin)
    if not name:
        return False
    # Same site: the browser's Origin names the host the request was sent to.
    # Only for a name this API answers to: under DNS rebinding the page
    # controls both the Origin and the Host.
    for candidate in (host_header, forwarded_host.split(",")[0].strip() if forwarded_host else ""):
        if candidate and host_name(candidate) == name and host_allowed(candidate):
            return True
    return False


_logged_hosts = set()
_log_lock = threading.Lock()


def _note_refused_host(host_header: str):
    """One line per refused name (bounded), so the owner sees which name to
    add without a page flooding the log."""
    shown = re.sub(r"[^A-Za-z0-9.:\[\]_-]", "?", (host_header or "")[:80]) or "(none)"
    with _log_lock:
        if shown in _logged_hosts or len(_logged_hosts) >= 50:
            return
        _logged_hosts.add(shown)
    print(f"⚠️ Refused a request for host name {shown!r}: this API answers only to localhost, "
          "its own names and ALLOWED_HOSTS / ALLOWED_ORIGINS (LOCAL_ALLOW_PRIVATE_NETWORK=1 for "
          "private-network addresses).", flush=True)


def _exempt(path: str) -> bool:
    return path in _EXEMPT_PATHS or path.startswith(_EXEMPT_PREFIXES)


class OriginGuard:
    """Refuse a request for a host name this API does not answer to (DNS
    rebinding), and a state-changing request sent by a page of another site."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if not _exempt(scope.get("path", "")) and not host_allowed(headers.get("host", "")):
            _note_refused_host(headers.get("host", ""))
            return await self._refuse(scope, send, b'{"detail":"This server does not answer to this host '
                                      b'name. Add it to ALLOWED_HOSTS."}')
        if kind == "http" and scope.get("method", "GET").upper() in _SAFE_METHODS:
            return await self.app(scope, receive, send)
        if origin_allowed(headers.get("origin", ""), headers.get("host", ""),
                          headers.get("x-forwarded-host", "")):
            return await self.app(scope, receive, send)
        return await self._refuse(scope, send, b'{"detail":"This origin cannot use this OpenShorts server. '
                                  b'Add it to ALLOWED_ORIGINS."}')

    @staticmethod
    async def _refuse(scope, send, body):
        if scope["type"] == "websocket":
            # Closing before accepting answers the handshake with a 403.
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
