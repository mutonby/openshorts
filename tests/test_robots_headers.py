"""The API's documentation pages answer with X-Robots-Tag: noindex, and
nothing else does (robots_headers.py)."""
import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

import robots_headers


def _client():
    app = FastAPI()

    @app.get("/api/config")
    def config():
        return {"ok": True}

    @app.get("/docsearch")
    def lookalike():
        return {"ok": True}

    app.add_middleware(robots_headers.NoindexDocs)
    return TestClient(app)


def test_docs_pages_are_noindex():
    c = _client()
    for path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("x-robots-tag") == "noindex, nofollow", path


def test_other_routes_untouched():
    c = _client()
    for path in ("/api/config", "/docsearch"):
        r = c.get(path)
        assert r.status_code == 200
        assert "x-robots-tag" not in r.headers


def test_app_registers_the_middleware():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "app.py")) as f:
        src = f.read()
    assert "app.add_middleware(robots_headers.NoindexDocs)" in src
