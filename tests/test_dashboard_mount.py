"""DASHBOARD_DIR: the API serves a built dashboard at "/" on its own port (the
single origin Google Colab's port proxy needs), behind every API route."""
import json
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROBE = textwrap.dedent("""
    import json
    from fastapi.testclient import TestClient
    import app
    c = TestClient(app.app)
    root = c.get("/")
    asset = c.get("/assets/main.js")
    config = c.get("/api/config")
    last = app.app.routes[-1]
    print("RESULT " + json.dumps({
        "root": [root.status_code, root.text[:200]],
        "asset": [asset.status_code, asset.text],
        "config_json": config.headers.get("content-type", "").startswith("application/json"),
        "config_status": config.status_code,
        "last_route": getattr(last, "name", None),
    }))
""")


def _run(tmp_path, dashboard_dir):
    env = {**os.environ, "BILLING_ENABLED": "0", "PYTHONPATH": ROOT,
           "YT_ACCOUNT_STATE_DIR": str(tmp_path / "yt"), "PROBE_PROCESSES": "0"}
    env.pop("DASHBOARD_DIR", None)
    if dashboard_dir is not None:
        env["DASHBOARD_DIR"] = str(dashboard_dir)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    proc = subprocess.run([sys.executable, "-c", PROBE], cwd=work, env=env,
                          capture_output=True, text=True, timeout=180)
    line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, proc.stdout[-2000:] + proc.stderr[-4000:]
    return json.loads(line[-1][len("RESULT "):])


def test_built_dashboard_is_served_behind_the_api(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root>dashboard</div>")
    (dist / "assets" / "main.js").write_text("console.log('app')")
    out = _run(tmp_path, dist)
    assert out["root"][0] == 200 and "dashboard" in out["root"][1]
    assert out["asset"] == [200, "console.log('app')"]
    # The API still answers its own routes, not the static mount.
    assert out["config_status"] == 200 and out["config_json"]
    assert out["last_route"] == "dashboard"


def test_without_a_build_nothing_is_mounted(tmp_path):
    empty = tmp_path / "dist"
    empty.mkdir()
    out = _run(tmp_path, empty)
    assert out["root"][0] == 404
    assert out["last_route"] != "dashboard"
    assert out["config_status"] == 200


def test_cloud_edition_never_serves_it(monkeypatch, tmp_path):
    import app
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("x")
    monkeypatch.setenv("DASHBOARD_DIR", str(dist))
    assert app._dashboard_dir() == str(dist)
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    assert app._dashboard_dir() is None
