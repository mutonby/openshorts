import asyncio

import httpx
from fastapi import FastAPI

from local_public_boundary import OwnerSurfaceGuard
from local_store import Store
import marketplace_public_service


def test_public_service_exposes_static_storefront_but_never_owner_routes(tmp_path):
    dashboard = tmp_path / "website"
    dashboard.mkdir()
    (dashboard / "index.html").write_text('<html><head></head><body><div id="root"></div></body></html>')
    (dashboard / "assets").mkdir()
    (dashboard / "assets" / "app.js").write_text("/* public compiled code */")
    (dashboard / "alternative.html").write_text('<html><HEAD lang="en"></HEAD><body>SEO entry</body></html>')
    (dashboard / "nested").mkdir()
    (dashboard / "nested" / "index.html").write_text('<html><head></head><body>Nested entry</body></html>')
    (dashboard / "404.html").write_text('<html><head></head><body>Missing page</body></html>')
    marker = '<meta name="openshorts-public-marketplace" content="true">'
    (dashboard / "example.html").write_text('<html><head></head><body><!-- ' + marker + ' --></body></html>')
    (dashboard / "broken.html").write_text('<body>Missing head: ' + marker + '</body>')
    # Even a mistakenly copied static file cannot reopen an owner API path.
    (dashboard / "api" / "local").mkdir(parents=True)
    (dashboard / "api" / "local" / "settings").write_text("private-looking static data")
    service = marketplace_public_service.build_app(tmp_path / "output", dashboard)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service), base_url="http://localhost") as client:
            response = await client.get("/")
            assert response.status_code == 200
            assert '<meta name="openshorts-public-marketplace" content="true">' in response.text
            assert (await client.get("/assets/app.js")).status_code == 200
            for path, expected in (("/alternative.html", 200), ("/nested/", 200), ("/missing.html", 404), ("/example.html", 200)):
                response = await client.get(path, headers={"If-None-Match": "*", "If-Modified-Since": "Wed, 01 Jan 2100 00:00:00 GMT"})
                assert response.status_code == expected
                assert '<meta name="openshorts-public-marketplace" content="true">' in response.text
                assert response.headers["cache-control"] == "no-store"
            assert ('<head>' + marker) in (await client.get('/example.html')).text
            assert (await client.get('/broken.html')).status_code == 503
            for path in ("/api/config", "/api/jobs", "/api/local/settings", "/api/local/providers", "/api/social/user",
                         "/videos/example/clip.mp4", "/thumbnails/image.png", "/internal/worker/claim", "/render", "/mcp"):
                response = await client.get(path)
                assert response.status_code == 404, path
                assert "private-looking" not in response.text
            assert (await client.post("/api/process", json={})).status_code == 404
    asyncio.run(run())


def test_owner_api_rejects_public_origin_and_host_but_preserves_private_access(tmp_path):
    Store(tmp_path).put("marketplace_settings", "public", {"public_enabled": True, "public_base_url": "https://rewards.example"})
    service = FastAPI()
    @service.get("/api/jobs")
    async def jobs():
        return {"jobs": ["private"]}
    service.add_middleware(OwnerSurfaceGuard, output_dir=lambda: tmp_path)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service), base_url="http://localhost:8010") as client:
            assert (await client.get("/api/jobs")).status_code == 200
            assert (await client.get("/api/jobs", headers={"Origin": "https://rewards.example"})).status_code == 403
            assert (await client.get("/api/jobs", headers={"Host": "rewards.example"})).status_code == 403
            assert (await client.get("/api/jobs", headers={"Host": "rewards.example:443"})).status_code == 403
            assert (await client.get("/api/jobs", headers={"Origin": "http://[invalid"})).status_code == 403
    asyncio.run(run())


def test_loopback_public_service_does_not_block_the_private_desktop_port(tmp_path):
    Store(tmp_path).put("marketplace_settings", "public", {"public_enabled": True, "public_base_url": "http://localhost:11438"})
    service = FastAPI()
    @service.get("/api/config")
    async def config():
        return {"private": True}
    service.add_middleware(OwnerSurfaceGuard, output_dir=lambda: tmp_path)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service), base_url="http://localhost:8010") as client:
            assert (await client.get("/api/config", headers={"Origin": "http://localhost:5176"})).status_code == 200
            assert (await client.get("/api/config", headers={"Origin": "http://localhost:11438"})).status_code == 403
    asyncio.run(run())
