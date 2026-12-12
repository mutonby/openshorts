"""Keep the configured public storefront origin away from the owner API.

A request addressed to the storefront's host, or sent by a storefront page
(its Origin), is refused on every path of the owner API. The one exception is
the marketplace settings route for the owner on this computer
(``local_store.local_peer``), so a storefront origin saved by mistake can be
corrected through the API; the route still runs ``require_local_admin``.
"""
import ipaddress
import time
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from local_store import Store, local_peer

SETTINGS_PATH = "/api/local/marketplace/settings"


def _loopback(host):
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return host == "localhost"


def public_authority_matches(authority, public):
    try:
        parsed = urlsplit("//" + authority)
        if parsed.hostname != public.hostname:
            return False
        if _loopback(public.hostname):
            # The private desktop and public test service use separate ports.
            return (parsed.port or 80) == (public.port or (443 if public.scheme == "https" else 80))
        return True
    except ValueError:
        return False


class OwnerSurfaceGuard:
    def __init__(self, app, output_dir):
        self.app = app
        self.output_dir = output_dir
        self._last_config = None
        self._warned_at = 0.0

    def _config(self):
        """The saved storefront settings. A store that cannot be read keeps
        the last settings this process read (logged), so a damaged store
        never fails every request (local_store sets a damaged file aside)."""
        try:
            store = Store(self.output_dir())
            config = store.get("marketplace_settings", "public") if store.path.exists() else None
        except Exception as exc:  # noqa: BLE001 - logged, the API keeps serving
            now = time.monotonic()
            if now - self._warned_at > 300:
                self._warned_at = now
                print(f"⚠️ Owner surface guard: the local settings store could not be read "
                      f"({type(exc).__name__}: {exc}); using the last storefront settings read.", flush=True)
            return self._last_config
        self._last_config = config if isinstance(config, dict) else None
        return self._last_config

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            config = self._config()
            base = config.get("public_base_url") if config else None
            if config and config.get("public_enabled") and isinstance(base, str) and base:
                try:
                    public = urlsplit(base)
                except ValueError:
                    public = None
                headers = Headers(scope=scope)
                if public is not None and public.hostname:
                    try:
                        origin = urlsplit(headers.get("origin", ""))
                    except ValueError:
                        return await self._refuse(scope, receive, send, "Invalid request origin.")
                    if public_authority_matches(headers.get("host", ""), public) or (
                            origin.netloc and public_authority_matches(origin.netloc, public)):
                        client = scope.get("client")
                        if not (scope.get("path") == SETTINGS_PATH
                                and local_peer(client[0] if client else "", headers)):
                            return await self._refuse(scope, receive, send,
                                                      "Use the separate creator storefront service.")
        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(scope, receive, send, detail):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await JSONResponse({"detail": detail}, status_code=403)(scope, receive, send)
