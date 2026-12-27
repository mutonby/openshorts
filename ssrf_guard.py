"""Connect-time SSRF guard for fetches that follow redirects on their own.

``security_utils.assert_public_url`` checks the URL a caller hands us, once,
before the fetch. yt-dlp then follows HTTP redirects, reads URLs out of the
pages it extracts (the generic extractor) and resolves every host again when
it connects, so the checked URL is not the only one it ends up talking to: a
public page that 302s to a private address, or a hostname whose DNS answer
changes between the check and the connect, gets past a submit-time check.

The guard sits where every one of those connections has to pass: name
resolution. Inside ``with guarded():`` this thread's ``socket.getaddrinfo``
only returns globally routable addresses, so a redirect, an embedded URL or a
rebinding answer that points inside the network fails to resolve instead of
being fetched, and the address that gets connected is the one that was
checked. Outside the block (database, internal services, everything else in
the process) nothing changes.

Hosts the deployment itself configures (download proxies, the PO-token
provider) may legitimately be private; they are read from their env vars and
let through, plus anything listed in ``SSRF_ALLOW_HOSTS``. Each one only on
the port it was configured with (a bare ``SSRF_ALLOW_HOSTS`` name: 80 and
443): naming a proxy is not a pass for every service on that machine. A
fetch that has no business with them narrows the list further
(``exempt_only``): a link of another site never reaches the PO-token
provider, whatever it redirects to.

Name resolution done by another program (ffmpeg, node) is out of reach of a
Python hook: a fetch of a link nobody vetted stays inside yt-dlp's own
downloaders (``native_fetch_only``), and ``assert_public_urls`` covers the
URLs handed to the programs that remain.
"""
from __future__ import annotations

import contextlib
import os
import socket
import threading
import time
from urllib.parse import urlparse

from security_utils import _ip_is_public, assert_public_url

_state = threading.local()
_original_getaddrinfo = socket.getaddrinfo
_install_lock = threading.Lock()
_installed = False

# Env vars whose URLs name infrastructure the deployment chose on purpose.
_ALLOW_ENV = ("PROXY_URL", "STATIC_PROXY_URLS", "BGUTIL_BASE_URL", "SSRF_ALLOW_HOSTS")


class BlockedAddressError(socket.gaierror):
    """A guarded lookup that only resolved to non-public addresses."""


_DEFAULT_PORTS = {"http": 80, "https": 443, "socks": 1080, "socks4": 1080,
                  "socks4a": 1080, "socks5": 1080, "socks5h": 1080}


def _norm_host(host) -> str:
    if isinstance(host, (bytes, bytearray)):
        host = host.decode(errors="replace")
    return str(host or "").strip().strip("[]").lower().rstrip(".")


def _norm_port(port):
    """The port a lookup is for, as an int; None when it names none."""
    if isinstance(port, (bytes, bytearray)):
        port = port.decode(errors="replace")
    if isinstance(port, int):
        return port
    if isinstance(port, str):
        port = port.strip().lower()
        if port.isdigit():
            return int(port)
        return _DEFAULT_PORTS.get(port)
    return None


def _pairs_of(item: str):
    """``{(host, port)}`` an allowlist entry stands for. A URL or ``host:port``
    names one port (the scheme's default when it has none); a bare name, only
    possible in ``SSRF_ALLOW_HOSTS``, the web ports."""
    item = (item or "").strip()
    if not item:
        return set()
    try:
        parsed = urlparse(item if "://" in item else f"//{item}")
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return set()
    if not host:
        return set()
    host = _norm_host(host)
    if port is not None:
        return {(host, port)}
    default = _DEFAULT_PORTS.get((parsed.scheme or "").lower())
    if default is not None:
        return {(host, default)}
    return {(host, 80), (host, 443)}


def _configured_pairs() -> set:
    pairs = set()
    for var in _ALLOW_ENV:
        for item in os.environ.get(var, "").split(","):
            pairs |= _pairs_of(item)
    return pairs


def allowed_pairs() -> set:
    """``{(host, port)}`` that resolve to anything inside the guard: the
    configured infrastructure, narrowed by an ``exempt_only`` in force."""
    pairs = _configured_pairs()
    only = getattr(_state, "only", None)
    if only is not None:
        pairs &= only
    return pairs


def allowed_hosts() -> set:
    """Host names of ``allowed_pairs`` (whatever their port)."""
    return {host for host, _port in allowed_pairs()}


def is_allowed(host, port) -> bool:
    port = _norm_port(port)
    return port is not None and (_norm_host(host), port) in allowed_pairs()


@contextlib.contextmanager
def exempt_only(urls):
    """On this thread, for the duration, of the configured infrastructure only
    the endpoints of ``urls`` (a proxy this fetch goes through) resolve to a
    private address; the rest (the PO-token provider, the other proxies) are
    as off limits as any internal host. Nests: the inner list is narrowed by
    the outer one."""
    pairs = set()
    for url in urls or ():
        pairs |= _pairs_of(url) if url else set()
    before = getattr(_state, "only", None)
    _state.only = pairs if before is None else (before & pairs)
    try:
        yield
    finally:
        _state.only = before


def active() -> bool:
    return getattr(_state, "depth", 0) > 0


def _guarded_getaddrinfo(host, port, *args, **kwargs):
    infos = _original_getaddrinfo(host, port, *args, **kwargs)
    if not active() or host is None:
        return infos
    name = _norm_host(host)
    if not name or is_allowed(name, port):
        return infos
    public = [info for info in infos if _ip_is_public(info[4][0])]
    if not public:
        raise BlockedAddressError(
            socket.EAI_NONAME, f"{name} does not resolve to a public address")
    return public


def install():
    """Wrap ``socket.getaddrinfo`` once per process. Inert until ``guarded()``."""
    global _installed
    with _install_lock:
        if _installed:
            return
        socket.getaddrinfo = _guarded_getaddrinfo
        _installed = True


@contextlib.contextmanager
def guarded():
    """Only public addresses resolve on this thread for the duration."""
    install()
    _state.depth = getattr(_state, "depth", 0) + 1
    try:
        yield
    finally:
        _state.depth -= 1


class ExternalFetchRefused(Exception):
    """yt-dlp was about to hand a download under ``native_fetch_only`` to a
    program of its own (ffmpeg, rtmpdump, curl..), which resolves names and
    follows redirects where this guard cannot see. Not an ``OSError``: yt-dlp
    lets it through unwrapped."""


_native_installed = False


def _install_native_only():
    """Patch, once, the entry points through which yt-dlp starts a download
    in another program: every ``ExternalFD`` (ffmpeg included, also when the
    native HLS downloader delegates to it) and rtmpdump. Inert outside
    ``native_fetch_only``."""
    global _native_installed
    with _install_lock:
        if _native_installed:
            return
        from yt_dlp.downloader import external, rtmp

        def refusing(original):
            def real_download(self, filename, info_dict):
                if getattr(_state, "native_only", 0) > 0:
                    raise ExternalFetchRefused(
                        "This stream can only be fetched by an external program, "
                        "which is not allowed for this link. Upload the file instead.")
                return original(self, filename, info_dict)
            real_download.__wrapped__ = original
            return real_download

        for cls in (external.ExternalFD, rtmp.RtmpFD):
            cls.real_download = refusing(cls.real_download)
        _native_installed = True


@contextlib.contextmanager
def native_fetch_only():
    """On this thread, for the duration, yt-dlp downloads only with its own
    Python downloaders (HTTP, HLS, DASH fragments), whose every connection
    passes ``guarded()``; one that would start ffmpeg or another program
    raises ``ExternalFetchRefused`` instead. Pair it with the yt-dlp option
    ``external_downloader={'default': 'native'}`` so HLS picks the native
    downloader rather than ffmpeg whenever it can."""
    _install_native_only()
    _state.native_only = getattr(_state, "native_only", 0) + 1
    try:
        yield
    finally:
        _state.native_only -= 1


# Containers a fetched file may be opened as. No playlist or manifest format
# (hls, dash, concat..): those make ffmpeg fetch further URLs of the file's own
# choosing, so a "video" that is one of them is refused, not opened.
PLAIN_MEDIA_FORMATS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,avi,flv,"
                       "asf,mp3,wav,aac,ogg,flac")


def assert_plain_media_file(path: str, timeout: int = 60) -> None:
    """Raise ``ValueError`` unless ``path`` opens as a plain media container
    with codecs this service reads (``upload_media.check_codecs``), read with
    no network access at all. For a file fetched from a link nobody
    vetted, before any other ffmpeg, ffprobe or OpenCV call reads it: a
    playlist or manifest dressed as a video would have them fetch its URLs."""
    import json
    import subprocess
    import upload_media
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
             "-format_whitelist", PLAIN_MEDIA_FORMATS,
             "-show_entries", "stream=codec_type,codec_name:stream_disposition=attached_pic",
             "-of", "json", "file:" + os.path.abspath(path)],
            check=True, capture_output=True, timeout=timeout).stdout
        upload_media.check_codecs(json.loads(out or b"{}").get("streams") or [])
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as e:
        raise ValueError("The link did not lead to a video file this tool can read.") from e


_REDIRECTS = (301, 302, 303, 307, 308)


def final_public_url(url: str, max_hops: int = 5, timeout: float = 10.0) -> str:
    """Follow the redirects of ``url`` here, every hop checked and resolved
    under the guard, and return the address that answers with something else.

    For a URL about to be handed to a program that resolves and redirects on
    its own (ffprobe): given this address and told not to follow redirects,
    it is left with one host that was just seen to be public. Raises
    ``UnsafeURLError`` for a hop that is not public or a chain that does not
    end; a host that answers with an error is returned as it is, for the
    caller's tool to report.
    """
    import urllib.error
    import urllib.request
    from urllib.parse import urljoin
    from security_utils import UnsafeURLError

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    # No ProxyHandler: the hop must be resolved here, not by an env proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    for _hop in range(max_hops + 1):
        assert_public_url(url)
        request = urllib.request.Request(url, headers={
            "Range": "bytes=0-0", "User-Agent": "Mozilla/5.0 (OpenShorts probe)"})
        try:
            with guarded():
                opener.open(request, timeout=timeout).close()
            return url
        except urllib.error.HTTPError as e:
            location = e.headers.get("Location") if e.headers else None
            if e.code in _REDIRECTS and location:
                url = urljoin(url, location)
                continue
            return url
        except urllib.error.URLError as e:
            if isinstance(e.reason, BlockedAddressError):
                raise UnsafeURLError(str(e.reason)) from e
            return url
        except (OSError, ValueError):
            return url
    raise UnsafeURLError("Too many redirects")


def fetch_capped(client, url: str, max_bytes: int, headers=None, seconds: float = 60.0):
    """``client.get(url)`` (httpx) for a site nobody vetted: ``(response, body, whole)``.

    The body is read as it arrives, up to ``max_bytes`` once unpacked and for
    ``seconds`` at most; ``whole`` is False when either cut it short. The
    response has the status, the headers and the redirect, not the content. It
    comes plain or packed once with gzip or deflate, which bound what a piece
    unpacks to; anything else is a ``ValueError``."""
    asked = {**(headers or {}), "Accept-Encoding": "gzip, deflate"}
    with client.stream("GET", url, headers=asked) as response:
        if response.has_redirect_location:
            return response, b"", True
        packed = response.headers.get("content-encoding", "").strip().lower()
        if packed not in ("", "identity", "gzip", "deflate"):
            raise ValueError("The site answered in a format this tool does not read.")
        body, end = bytearray(), time.monotonic() + seconds
        for piece in response.iter_bytes():
            body += piece[:max_bytes + 1 - len(body)]
            if len(body) > max_bytes or time.monotonic() > end:
                return response, bytes(body[:max_bytes]), False
        return response, bytes(body), True


def assert_public_urls(info) -> None:
    """Check every URL an extracted yt-dlp ``info`` would hand to an external
    downloader (ffmpeg resolves and redirects on its own, past the hook)."""
    if not isinstance(info, dict):
        return
    seen = set()
    for fmt in [info] + list(info.get("formats") or []) + list(info.get("requested_formats") or []):
        if not isinstance(fmt, dict):
            continue
        for key in ("url", "manifest_url", "fragment_base_url"):
            url = fmt.get(key)
            if isinstance(url, str) and url.startswith(("http://", "https://")) and url not in seen:
                seen.add(url)
                try:
                    parsed = urlparse(url)
                    host, port = parsed.hostname, parsed.port or _DEFAULT_PORTS.get(parsed.scheme)
                except ValueError:
                    host = port = None
                if host and is_allowed(host, port):
                    continue
                assert_public_url(url)


@contextlib.contextmanager
def local_relay(url: str, timeout: float = 10.0,
                user_agent: str = "Mozilla/5.0 (OpenShorts probe)"):
    """A loopback URL that serves ``url`` to a program that would otherwise
    resolve its host itself (ffprobe).

    The address ``final_public_url`` checked is only good for that moment: a
    name can answer public to the check and private to the program's own
    lookup a second later. Behind the relay the program talks to this process
    only, and every request it makes (its range reads included) is made here,
    resolved under ``guarded()``, with no redirect followed and no header but
    the range passed on. Only ``url`` itself is served, at a random path;
    anything else is a 404.
    """
    import http.server
    import secrets
    import ssl
    import urllib.error
    import urllib.request
    from security_utils import UnsafeURLError

    if urlparse(url).scheme not in ("http", "https"):
        raise UnsafeURLError("Only http(s) links can be read")

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    # The program behind the relay checked no certificate either: the relay
    # changes where names resolve, not which sites can be read.
    tls = ssl.create_default_context()
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_NONE
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect,
                                         urllib.request.HTTPSHandler(context=tls))
    path = f"/{secrets.token_urlsafe(16)}/media"
    passed = ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges")

    class _Relay(http.server.BaseHTTPRequestHandler):
        def _relay(self, head):
            if self.path != path:
                self.send_error(404)
                return
            headers = {"User-Agent": user_agent}
            if self.headers.get("Range"):
                headers["Range"] = self.headers["Range"]
            request = urllib.request.Request(url, headers=headers,
                                             method="HEAD" if head else "GET")
            try:
                with guarded():
                    resp = opener.open(request, timeout=timeout)
            except urllib.error.HTTPError as e:
                resp = e
            except Exception:
                self.send_error(502)
                return
            with resp:
                self.send_response(resp.getcode() or 502)
                for name in passed:
                    value = resp.headers.get(name) if resp.headers else None
                    if value:
                        self.send_header(name, value)
                self.end_headers()
                if head:
                    return
                while True:
                    try:
                        chunk = resp.read(64 * 1024)
                    except Exception:
                        break
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except OSError:
                        break

        def do_GET(self):  # noqa: N802
            self._relay(head=False)

        def do_HEAD(self):  # noqa: N802
            self._relay(head=True)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Relay)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}{path}"
    finally:
        server.shutdown()
        server.server_close()
