"""Public creator storefront, deliberately separate from the owner API.

Serve this app behind the configured marketplace's HTTPS origin. It exposes
only creator routes and compiled static website assets, never video projects,
provider settings, the editor API, MCP, or internal worker routes.

Behind a reverse proxy, start uvicorn with ``--forwarded-allow-ips <proxy
address>`` (or ``FORWARDED_ALLOW_IPS``; the default trusts only 127.0.0.1) so
the creator rate limits see each creator's address instead of the proxy's.
Logins and password changes are also limited per account.
"""
import os
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from local_marketplace_public import build_public_router
from local_campaign_rewards import build_public_router as build_native_router

_PUBLIC_PREFIX = "/api/marketplace"
_PRIVATE_PREFIXES = ("/videos", "/thumbnails", "/internal", "/render", "/mcp")
_MARKER = '<meta name="openshorts-public-marketplace" content="true">'


def _public_document(path, *, status_code=200):
    try:
        document = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return HTMLResponse("The creator storefront assets are unavailable.", status_code=503)
    # Insert a real, first-in-head marker even if this string occurs inside
    # a comment, example, or template elsewhere in a generated page.
    document, count = re.subn(r"(<head\b[^>]*>)", r"\1" + _MARKER, document, count=1, flags=re.I)
    if not count:
        # Never send a shared dashboard entry point in owner mode.
        return HTMLResponse("The creator storefront assets are unavailable.", status_code=503)
    return HTMLResponse(document, status_code=status_code,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


class _PublicStaticFiles(StaticFiles):
    def file_response(self, full_path, stat_result, scope, status_code=200):
        if Path(full_path).suffix.lower() in (".html", ".htm"):
            # Secondary SEO pages and directory indexes load the same bundle.
            # Do not reuse a source-file ETag that cached an owner-mode page.
            return _public_document(full_path, status_code=status_code)
        return super().file_response(full_path, stat_result, scope, status_code)

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        # StaticFiles serves its optional 404.html without file_response().
        if isinstance(response, FileResponse) and response.media_type == "text/html":
            return _public_document(response.path, status_code=response.status_code)
        return response


class _PublicSurfaceOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path", "")
            api = path == "/api" or path.startswith("/api/")
            public = path == _PUBLIC_PREFIX or path.startswith(_PUBLIC_PREFIX + "/")
            private = any(path == prefix or path.startswith(prefix + "/") for prefix in _PRIVATE_PREFIXES)
            if private or (api and not public):
                return await JSONResponse({"detail": "Not found"}, status_code=404)(scope, receive, send)
        await self.app(scope, receive, send)


def build_app(output_dir=None, dashboard_dir=None):
    output = output_dir or os.environ.get("OPENSHORTS_OUTPUT_DIR", "output")
    dashboard = Path(dashboard_dir or os.environ.get("PUBLIC_DASHBOARD_DIR") or
                     Path(__file__).parent / "dashboard" / "dist").resolve()
    result = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    result.add_middleware(_PublicSurfaceOnly)
    result.include_router(build_public_router(lambda: output))
    result.include_router(build_native_router(lambda: output))

    @result.get("/health")
    @result.get("/health/ready")
    async def health():
        ready = (dashboard / "index.html").is_file()
        return JSONResponse({"status": "ready" if ready else "assets_unavailable"}, status_code=200 if ready else 503)

    @result.get("/")
    @result.get("/index.html")
    async def index():
        return _public_document(dashboard / "index.html")

    # Unknown API paths must never fall through to a static SPA document.
    @result.api_route("/api/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def unknown_api(path: str):
        return JSONResponse({"detail": "Not found"}, status_code=404)

    if dashboard.is_dir():
        result.mount("/", _PublicStaticFiles(directory=dashboard, html=True, follow_symlink=False), name="public-assets")
    return result


app = build_app()
