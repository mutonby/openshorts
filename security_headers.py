"""Response headers every answer of the API carries.

``X-Content-Type-Options: nosniff`` so a browser never treats a file served
from /videos or an error body as something other than its declared type, and
on an https deployment ``Strict-Transport-Security`` so a browser that has
seen the host once does not try it over plain http again. Pure ASGI (no
response buffering): safe in front of streamed files.
"""

NOSNIFF = (b"x-content-type-options", b"nosniff")
HSTS = (b"strict-transport-security", b"max-age=31536000")


class SecurityHeaders:
    def __init__(self, app, hsts: bool = False):
        self.app = app
        self.headers = [NOSNIFF] + ([HSTS] if hsts else [])

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {h[0].lower() for h in headers}
                headers += [h for h in self.headers if h[0] not in present]
                message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_with_headers)
