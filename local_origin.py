"""Self-host has no login: whoever reaches the API may use it. This keeps other
web sites, open in the same browser, from being that whoever.

A browser says where a request comes from (``Origin``) and whether that is
another site than the one it goes to (``Sec-Fetch-Site``). One that another,
public site makes to an API on this machine or this network is refused; the
dashboard, wherever it is served from, programs (curl, n8n, MCP clients) and an
API with a public name of its own are not touched. ``SELF_HOST_ORIGINS`` lists
the sites let in, comma-separated (``https://panel.example.com``): a dashboard on
a domain of its own needs it when the API's proxy sends its target as ``Host``.

Browsers send ``Sec-Fetch-Site`` to https and to localhost only. A request to a
plain http address of the network comes without it and is answered: it looks the
same as the dashboard behind a proxy, and an API opened that far has the access
control the README asks for.
"""
import ipaddress
import os
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

_LOCAL_SUFFIXES = (".localhost", ".local", ".lan", ".internal", ".home", ".home.arpa", ".test")


def allowed_origins():
    return {o.strip().rstrip("/").lower()
            for o in os.environ.get("SELF_HOST_ORIGINS", "").split(",") if o.strip()}


def _is_local(netloc_url):
    """Whether this URL's host is this machine or a name of its network."""
    try:
        host = (urlsplit(netloc_url).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return bool(host) and ("." not in host or host.endswith(_LOCAL_SUFFIXES))


def refuses(headers, allowed=()):
    """``headers``: the request's, by lower-case name."""
    origin = (headers.get("origin") or "").strip().lower()
    return bool(origin
                and headers.get("sec-fetch-site") == "cross-site"
                and origin not in allowed
                and _is_local("//" + (headers.get("host") or ""))
                and not _is_local(origin))


class LocalOrigin:
    """ASGI middleware, only on self-host."""

    def __init__(self, app):
        self.app = app
        self.allowed = allowed_origins()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers") or ()}
            if refuses(headers, self.allowed):
                return await JSONResponse(
                    {"detail": "This OpenShorts does not answer other web sites. To let one in, "
                               "add its address to SELF_HOST_ORIGINS in .env."},
                    status_code=403)(scope, receive, send)
        await self.app(scope, receive, send)
