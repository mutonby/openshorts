"""Keep the configured public storefront origin away from the owner API."""
import ipaddress
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from local_store import Store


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

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path", "").startswith((
                "/api/", "/videos/", "/thumbnails/", "/internal/", "/render", "/mcp")):
            store = Store(self.output_dir())
            config = store.get("marketplace_settings", "public") if store.path.exists() else None
            if config and config.get("public_enabled") and config.get("public_base_url"):
                public = urlsplit(config["public_base_url"])
                headers = Headers(scope=scope)
                try:
                    origin = urlsplit(headers.get("origin", ""))
                except ValueError:
                    return await JSONResponse({"detail": "Invalid request origin."}, status_code=403)(scope, receive, send)
                if public_authority_matches(headers.get("host", ""), public) or (
                        origin.netloc and public_authority_matches(origin.netloc, public)):
                    return await JSONResponse({"detail": "Use the separate creator storefront service."}, status_code=403)(scope, receive, send)
        await self.app(scope, receive, send)
