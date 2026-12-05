"""X-Robots-Tag: noindex for the API's own documentation pages.

FastAPI serves Swagger UI (/docs, /docs/oauth2-redirect), ReDoc (/redoc) and
the OpenAPI schema (/openapi.json) on the API host. They are for developers
and agents, not search results: indexed, they compete with the real docs
pages on the website for the same queries. Pure ASGI (no response buffering),
so it is safe in front of streamed responses too.
"""

NOINDEX_PREFIXES = ("/docs", "/redoc", "/openapi.json")
HEADER = (b"x-robots-tag", b"noindex, nofollow")


def is_docs_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in NOINDEX_PREFIXES)


class NoindexDocs:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not is_docs_path(scope.get("path", "")):
            return await self.app(scope, receive, send)

        async def send_noindex(message):
            if message.get("type") == "http.response.start":
                headers = [h for h in (message.get("headers") or []) if h[0].lower() != HEADER[0]]
                message = {**message, "headers": headers + [HEADER]}
            await send(message)

        return await self.app(scope, receive, send_noindex)
