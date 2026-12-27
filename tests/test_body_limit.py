"""body_limit.py: how much of a request's body the API reads."""
import asyncio
import inspect
import typing

import pytest

import body_limit

app_module = pytest.importorskip("app")
httpx = pytest.importorskip("httpx")

MB = 1024 * 1024


def _send(method, path, chunks=None, **kw):
    """Through the real app. ``chunks``: a body with no declared length."""
    sent = {"bytes": 0}

    async def stream():
        for c in chunks:
            sent["bytes"] += len(c)
            yield c

    async def go():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            content = stream() if chunks is not None else kw.pop("content", None)
            return await c.request(method, path, content=content, **kw)
    return asyncio.run(go()), sent["bytes"]


JSON = {"content-type": "application/json"}


def test_a_declared_body_past_the_ceiling_is_refused_unread():
    r, _ = _send("POST", "/api/hook", content=b"x",
                 headers={**JSON, "content-length": str(body_limit.MAX_BODY_BYTES + 1)})
    assert r.status_code == 413
    assert "too large" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/api/hook", "/api/subtitle", "/mcp", "/oauth/register",
                                  "/api/process", "/api/tools/youtube-metadata"])
def test_a_body_with_no_length_stops_at_the_ceiling(path):
    if path == "/oauth/register" and not app_module.BILLING_ENABLED:
        pytest.skip("cloud route")
    r, sent = _send("POST", path, chunks=[b" " * MB] * 64, headers=JSON)
    assert r.status_code in (400, 413)
    assert sent <= body_limit.MAX_BODY_BYTES + 2 * MB


def test_the_refusal_is_readable_from_the_dashboard():
    r, _ = _send("POST", "/api/hook", content=b"x", headers={
        **JSON, "origin": "http://localhost:5173",
        "content-length": str(body_limit.MAX_BODY_BYTES + 1)})
    assert r.status_code == 413 and r.headers.get("access-control-allow-origin")


def test_a_large_edited_project_still_goes_through():
    """Several times the largest body the dashboard sends reaches the route."""
    big = b'{"job_id": "x", "pad": "' + b"a" * (2 * MB) + b'"}'
    r, _ = _send("POST", "/api/hook", content=big, headers=JSON)
    assert r.status_code == 422          # the route's own check of its fields


def test_a_file_upload_keeps_the_upload_limit():
    scope = {"method": "POST", "path": "/api/process",
             "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}
    upload = app_module.MAX_FILE_SIZE_MB * MB
    assert body_limit.limit_for(scope, upload) > upload
    # The same route with a JSON body reads it into memory.
    scope["headers"] = [(b"content-type", b"application/json")]
    assert body_limit.limit_for(scope, upload) == body_limit.MAX_BODY_BYTES


def test_routes_that_stream_and_count_are_left_alone():
    for path in ("/api/uploads/abc", "/internal/worker/jobs/abc/file"):
        assert body_limit.limit_for({"method": "PUT", "path": path, "headers": []}, 1) is None
        assert body_limit.limit_for({"method": "POST", "path": path, "headers": []}, 1)


def test_every_route_that_takes_a_file_is_an_upload_path():
    from fastapi import UploadFile
    from fastapi.routing import APIRoute
    found = set()

    def walk(routes):
        for r in routes:
            if isinstance(r, APIRoute):
                hints = typing.get_type_hints(r.endpoint)
                if any(t is UploadFile or UploadFile in typing.get_args(t) for t in hints.values()):
                    found.add(r.path)
    walk(app_module.app.routes)
    assert found == set(body_limit.UPLOAD_PATHS)


def _form(n, filename=None):
    return [("f%d" % i, (filename, b"x")) for i in range(n)]


def test_a_form_stops_at_its_number_of_fields():
    r, _ = _send("POST", "/api/process", files=_form(body_limit.MAX_FORM_FIELDS + 1))
    assert r.status_code == 400 and "Too many fields" in r.text
    r, _ = _send("POST", "/api/process", files=_form(body_limit.MAX_FORM_FIELDS))
    assert "Too many" not in r.text


@pytest.mark.parametrize("path", sorted(body_limit.UPLOAD_PATHS))
def test_a_form_stops_at_its_number_of_files(path):
    r, _ = _send("POST", path, files=_form(body_limit.MAX_FORM_FILES + 1, "a.mp4"))
    assert r.status_code == 400 and "Too many files" in r.text
    r, _ = _send("POST", path, files=_form(body_limit.MAX_FORM_FILES, "a.mp4"))
    assert "Too many" not in r.text


def test_a_form_of_many_parts_is_not_read_to_the_end():
    """The refusal comes at the part past the limit, not once all have arrived."""
    def parts(head, n):
        for _ in range(n):
            yield b"--x\r\n" + head + b"\r\n\r\n" + b"a" * (MB // 2) + b"\r\n"
        yield b"--x--\r\n"
    ctype = {"content-type": "multipart/form-data; boundary=x"}
    for head, most in ((b'Content-Disposition: form-data; name="f"; filename="a"',
                        body_limit.MAX_FORM_FILES),
                       (b'Content-Disposition: form-data; name="f"', body_limit.MAX_FORM_FIELDS)):
        r, sent = _send("POST", "/api/process", chunks=parts(head, 100), headers=ctype)
        assert r.status_code == 400 and "Too many" in r.text
        assert sent <= (most + 2) * MB // 2 + MB


def test_every_form_fits_twice_in_the_limits():
    from fastapi import UploadFile
    from fastapi.params import File, Form
    from fastapi.routing import APIRoute
    largest = {"fields": 0, "files": 0}
    for r in app_module.app.routes:
        if not isinstance(r, APIRoute):
            continue
        hints = typing.get_type_hints(r.endpoint)
        params = inspect.signature(r.endpoint).parameters
        files = [n for n, t in hints.items()
                 if t is UploadFile or UploadFile in typing.get_args(t)]
        fields = [n for n, p in params.items()
                  if isinstance(p.default, Form) and not isinstance(p.default, File)]
        largest["files"] = max(largest["files"], len(files))
        largest["fields"] = max(largest["fields"], len(fields))
    assert 0 < largest["fields"] * 2 <= body_limit.MAX_FORM_FIELDS
    assert 0 < largest["files"] * 2 <= body_limit.MAX_FORM_FILES
