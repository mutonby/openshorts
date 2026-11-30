"""Public creator storefront, deliberately separate from the owner API.

Serve this app behind the configured marketplace's HTTPS origin. It exposes
only creator routes and compiled static website assets, never video projects,
provider settings, the editor API, MCP, or internal worker routes.
"""
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from local_marketplace_public import build_public_router
from local_campaign_rewards import build_public_router as build_native_router

_PUBLIC_PREFIX = "/api/marketplace"
_PRIVATE_PREFIXES = ("/videos", "/thumbnails", "/internal", "/render", "/mcp")
_MARKER = '<meta name="openshorts-public-marketplace" content="true">'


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
        try:
            document = (dashboard / "index.html").read_text(encoding="utf-8")
        except OSError:
            return HTMLResponse("The creator storefront assets are unavailable.", status_code=503)
        document = document.replace("<head>", "<head>" + _MARKER, 1)
        return HTMLResponse(document, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    # Unknown API paths must never fall through to a static SPA document.
    @result.api_route("/api/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def unknown_api(path: str):
        return JSONResponse({"detail": "Not found"}, status_code=404)

    if dashboard.is_dir():
        result.mount("/", StaticFiles(directory=dashboard, html=True, follow_symlink=False), name="public-assets")
    return result


app = build_app()
