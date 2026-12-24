"""Pages and pictures read from a link stop at a size and a time."""
import gzip
import itertools

import httpx
import pytest

import ssrf_guard


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _answer(body=b"", **kw):
    return lambda request: httpx.Response(200, content=body, **kw)


def test_a_body_under_the_limit_comes_whole():
    with _client(_answer(b"a" * 100)) as c:
        response, body, whole = ssrf_guard.fetch_capped(c, "https://example.com/", 100)
    assert (response.status_code, body, whole) == (200, b"a" * 100, True)


def test_a_longer_body_is_cut_and_the_rest_is_never_read():
    sent = []

    def stream():
        for _ in range(1000):
            sent.append(1)
            yield b"a" * 1000

    with _client(_answer(stream())) as c:
        _r, body, whole = ssrf_guard.fetch_capped(c, "https://example.com/", 2500)
    assert (len(body), whole) == (2500, False)
    assert len(sent) == 3


def test_a_slow_body_stops_at_its_time(monkeypatch):
    clock = itertools.count(0, 25)
    monkeypatch.setattr(ssrf_guard.time, "monotonic", lambda: next(clock))
    with _client(_answer(iter([b"a"] * 10))) as c:
        _r, body, whole = ssrf_guard.fetch_capped(c, "https://example.com/", 100, seconds=60)
    assert (body, whole) == (b"aaa", False)


def test_the_limit_counts_the_unpacked_body():
    packed = gzip.compress(b"a" * 100_000)
    with _client(_answer(packed, headers={"content-encoding": "gzip"})) as c:
        assert ssrf_guard.fetch_capped(c, "https://example.com/", 100_000)[2]
        _r, body, whole = ssrf_guard.fetch_capped(c, "https://example.com/", 5000)
    assert (body, whole) == (b"a" * 5000, False)


@pytest.mark.parametrize("packing", ["br", "zstd", "gzip, gzip"])
def test_a_packing_nobody_asked_for_is_refused(packing):
    def handler(request):
        assert request.headers["accept-encoding"] == "gzip, deflate"
        return httpx.Response(200, headers={"content-encoding": packing},
                              stream=httpx.ByteStream(b"x"))
    with _client(handler) as c, pytest.raises(ValueError):
        ssrf_guard.fetch_capped(c, "https://example.com/", 100)


# --- the reader of AI Shorts ------------------------------------------------

@pytest.fixture
def site(monkeypatch):
    pytest.importorskip("bs4")
    saasshorts = pytest.importorskip("saasshorts")
    import security_utils
    monkeypatch.setattr(security_utils, "assert_public_url", lambda url: url)

    def serve(handler):
        client = httpx.Client
        monkeypatch.setattr(saasshorts.httpx, "Client",
                            lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
        return saasshorts
    return serve


def test_a_page_reads_as_always(site):
    home = ("<html><head><title>Tool</title><meta name='description' content='Für alle'></head>"
            "<body><h1>Hola</h1><p>Text</p><a href='/pricing'>Pricing</a></body></html>")

    def handler(request):
        if request.url.path == "/pricing":
            return httpx.Response(200, html="<p>Ten a month</p>")
        if request.url.host == "example.com":
            return httpx.Response(301, headers={"location": "https://www.example.com/"})
        return httpx.Response(200, content=gzip.compress(home.encode("latin-1")),
                              headers={"content-type": "text/html; charset=iso-8859-1",
                                       "content-encoding": "gzip"})

    out = site(handler)._scrape_website("https://example.com/")
    assert (out["title"], out["meta_description"], out["headings"]) == ("Tool", "Für alle", ["Hola"])
    assert "Text" in out["main_content"] and "Ten a month" in out["additional_pages"]


def test_an_endless_page_is_read_up_to_the_limit(site, monkeypatch):
    sent = []

    def endless():
        yield b"<html><title>Big</title><h1>Hola</h1>"
        while len(sent) < 100_000:
            sent.append(1)
            yield b"<p>more</p>" * 100

    saasshorts = site(lambda request: httpx.Response(200, content=endless()))
    monkeypatch.setattr(saasshorts, "PAGE_MAX_BYTES", 20_000)
    out = saasshorts._scrape_website("https://example.com/")
    assert out["title"] == "Big" and len(sent) < 30
