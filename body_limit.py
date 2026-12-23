"""How much of a request's body this API reads.

A route that takes JSON holds the whole body in memory. ``BodyLimit`` counts the
bytes as they arrive (declared length or not) and answers 413 past the ceiling:

* ``MAX_BODY_BYTES`` for everything (``REQUEST_BODY_MAX_MB``, 4): the largest
  bodies the dashboard sends, an edited project's state or a render's props,
  are a few hundred KB at most;
* the upload size limit for a multipart body on a route that takes a file
  (``UPLOAD_PATHS``): the parser writes a file to disk past its first MB, and
  the number of files and fields in one form is bounded below;
* none for the routes that read a raw stream and count it themselves
  (``STREAM_ROUTES``).

A new route that takes a file joins ``UPLOAD_PATHS`` (a test checks it).
"""
import os
import re

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse


def _env_mb(name, default):
    try:
        return max(1, int(os.environ.get(name, "") or default))
    except ValueError:
        return default


MAX_BODY_BYTES = _env_mb("REQUEST_BODY_MAX_MB", 4) * 1024 * 1024
# On top of the file itself: the other fields of the form and its boundaries.
UPLOAD_MARGIN_BYTES = 64 * 1024 * 1024

UPLOAD_PATHS = frozenset({
    "/api/process",
    "/api/thumbnail/upload",
    "/api/thumbnail/analyze",
    "/api/thumbnail/generate",
    "/api/saasshorts/actor-upload",
})
STREAM_ROUTES = (
    ("PUT", re.compile(r"^/api/uploads/[^/]+$")),
    ("PUT", re.compile(r"^/internal/worker/jobs/[^/]+/file$")),
)

# A form is read whole before its route runs, and each part may keep up to 1 MB
# in memory: a plain field all of it, a file its beginning. The parser's default
# is a thousand of each. The largest form here has 18 fields, and none takes
# more than 2 files (a test keeps twice that within these).
MAX_FORM_FIELDS = 40
MAX_FORM_FILES = 4
Request.form.__kwdefaults__.update(max_fields=MAX_FORM_FIELDS, max_files=MAX_FORM_FILES)


def limit_for(scope, upload_bytes):
    """The most bytes this request's body may have, or None for no limit."""
    method, path = scope.get("method"), scope.get("path") or ""
    if any(m == method and rx.match(path) for m, rx in STREAM_ROUTES):
        return None
    if path in UPLOAD_PATHS:
        ctype = next((v for k, v in scope.get("headers") or () if k.lower() == b"content-type"), b"")
        if ctype.strip().lower().startswith(b"multipart/form-data"):
            return upload_bytes + UPLOAD_MARGIN_BYTES
    return MAX_BODY_BYTES


class BodyLimit:
    """ASGI middleware. ``upload_bytes``: the size limit of an uploaded file."""

    def __init__(self, app, upload_bytes):
        self.app = app
        self.upload_bytes = upload_bytes

    async def __call__(self, scope, receive, send):
        limit = limit_for(scope, self.upload_bytes) if scope["type"] == "http" else None
        if limit is None:
            return await self.app(scope, receive, send)
        detail = f"Request too large. Max size {limit // (1024 * 1024)}MB"
        if limit > MAX_BODY_BYTES:
            detail = f"File too large. Max size {self.upload_bytes // (1024 * 1024)}MB"
        for k, v in scope.get("headers") or ():
            if k.lower() == b"content-length" and v.isdigit() and int(v) > limit:
                return await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body") or b"")
                if seen > limit:
                    # Raised where the route reads its body: FastAPI answers
                    # with it as with any HTTPException of the route's own.
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, counted, send)
