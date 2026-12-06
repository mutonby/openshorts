"""Which browser origins may use a self-hosted API.

Self-host used to answer CORS for every origin, with credentials. Any web page
open in the user's browser could then read the local API (projects,
transcripts, clips, the source videos) and drive it with the server's stored
keys: post a clip to the connected socials, spend the Gemini key.

Allowed by default:
- the machine itself and the private network (``localhost``, ``127.x``,
  ``[::1]``, ``10.x``, ``172.16-31.x``, ``192.168.x``), any port: the dashboard
  opened from this computer or another one at home;
- the same site: an Origin whose host is the request's own Host (a dashboard
  served behind the same reverse proxy as the API);
- every origin listed in ``ALLOWED_ORIGINS`` (comma separated), for a
  dashboard on another domain; ``*`` brings back the old wide-open behaviour.

CORS alone does not stop a form posted from another site: multipart and
url-encoded bodies need no preflight, so the request still runs and only its
answer is hidden. ``OriginGuard`` refuses those before they reach a route.
"""
import os
import re
from urllib.parse import urlsplit

LOCAL_ORIGIN_RE = (
    r"^https?://(?:localhost|127(?:\.\d{1,3}){3}|\[::1\]|10(?:\.\d{1,3}){3}"
    r"|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?::\d{1,5})?$"
)
_LOCAL = re.compile(LOCAL_ORIGIN_RE, re.I)
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def configured_origins() -> list:
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def allows_any() -> bool:
    return "*" in configured_origins()


def _host_of(value: str) -> str:
    try:
        return (urlsplit(value).hostname or "").lower()
    except ValueError:
        return ""


def origin_allowed(origin: str, host_header: str = "", forwarded_host: str = "") -> bool:
    if not origin:
        return True
    origin = origin.rstrip("/")
    if allows_any() or _LOCAL.match(origin) or origin in configured_origins():
        return True
    name = _host_of(origin)
    if not name:
        return False
    # Same site: the browser's Origin names the host the request was sent to.
    for candidate in (host_header, forwarded_host.split(",")[0].strip() if forwarded_host else ""):
        if candidate and _host_of("//" + candidate) == name:
            return True
    return False


class OriginGuard:
    """Refuse a state-changing request sent by a page of another site."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method", "GET").upper() in _SAFE_METHODS:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if origin_allowed(headers.get("origin", ""), headers.get("host", ""),
                          headers.get("x-forwarded-host", "")):
            return await self.app(scope, receive, send)
        body = b'{"detail":"This origin cannot use this OpenShorts server. Add it to ALLOWED_ORIGINS."}'
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
