from concurrent.futures import ThreadPoolExecutor
import stat

import renderer_auth


def test_workers_share_one_private_renderer_token(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER_SERVICE_TOKEN", raising=False)
    with ThreadPoolExecutor(max_workers=4) as workers:
        headers = list(workers.map(renderer_auth.headers, [tmp_path] * 8))
    path = tmp_path / ".render-service-token"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(path.read_text()) >= 32
    assert all(item == {"Authorization": f"Bearer {path.read_text()}"} for item in headers)


def test_explicit_renderer_token_supports_separate_volumes(tmp_path, monkeypatch):
    monkeypatch.setenv("RENDER_SERVICE_TOKEN", "fixture-private-renderer")
    assert renderer_auth.headers(tmp_path) == {"Authorization": "Bearer fixture-private-renderer"}
    assert not (tmp_path / ".render-service-token").exists()
