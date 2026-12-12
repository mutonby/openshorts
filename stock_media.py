"""Pexels and CC0 Commons video discovery with bounded media imports."""

from html import unescape
import json
import os
from pathlib import Path
import re
from urllib.parse import urljoin, urlparse

import httpx

import broll
import ssrf_guard


API = "https://api.pexels.com/v1/videos"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
_COMMONS_HEADERS = {"User-Agent": "OpenShorts/1.0 (https://github.com/mutonby/openshorts)"}
_COMMONS_PAGE_SIZE = 12
_COMMONS_LICENSE = "https://creativecommons.org/publicdomain/zero/1.0/"
_COMMONS_TYPES = {"video/webm": ".webm", "video/mp4": ".mp4"}


class StockMediaError(ValueError):
    pass


def configured():
    return bool(os.getenv("PEXELS_API_KEY", "").strip())


def _metadata(path, params=None):
    key = os.getenv("PEXELS_API_KEY", "").strip()
    if not key:
        raise StockMediaError("Stock search needs a Pexels API key in the server settings.")
    with ssrf_guard.guarded(), httpx.Client(timeout=20, trust_env=False) as client:
        response = client.get(f"{API}/{path}", params=params, headers={"Authorization": key})
    if response.status_code == 429:
        raise StockMediaError("The stock provider's request limit has been reached. Try again later.")
    if response.status_code in (401, 403):
        raise StockMediaError("The stock provider rejected the configured API key.")
    if response.status_code != 200:
        raise StockMediaError("The stock provider is temporarily unavailable.")
    try:
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError
        return result
    except ValueError as exc:
        raise StockMediaError("The stock provider returned an unreadable response.") from exc


def _public_asset_url(url):
    if not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return False
    return parsed.scheme == "https" and port in (None, 443) and not parsed.username and not parsed.password and (
        host == "pexels.com" or host.endswith(".pexels.com") or host == "player.vimeo.com")


def _view(item):
    try:
        duration = float(item["duration"])
        if not 0.1 <= duration <= broll.MAX_ASSET_SECONDS:
            return None
        files = [entry for entry in item["video_files"]
                 if entry.get("file_type") == "video/mp4" and _public_asset_url(entry.get("link"))
                 and 0 < max(entry.get("width") or 0, entry.get("height") or 0) <= 1920]
        selected = max(files, key=lambda entry: (entry.get("width") or 0) * (entry.get("height") or 0), default=None)
        if selected is None or not _public_asset_url(item.get("url")) or not _public_asset_url(item.get("image")):
            return None
        return {"id": int(item["id"]), "duration": duration, "preview_url": selected["link"],
                "image": item["image"], "source_url": item["url"],
                "creator": str((item.get("user") or {}).get("name") or "Pexels contributor")[:120]}
    except (ValueError, TypeError, KeyError):
        return None


def search(query, page=1):
    try:
        data = _metadata("search", {"query": query, "page": page, "per_page": 12})
        videos = [result for item in data.get("videos", []) if (result := _view(item))]
        return {"videos": videos, "page": page, "has_more": page * 12 < int(data.get("total_results") or 0),
                "provider": "Pexels", "provider_url": "https://www.pexels.com/"}
    except httpx.HTTPError as exc:
        raise StockMediaError("Could not reach the stock provider.") from exc


def _download_video(video, target, allow_url, headers=None):
    options = {"headers": headers} if headers else {}
    with ssrf_guard.guarded(), httpx.Client(timeout=30, trust_env=False, **options) as client:
        url = video["preview_url"]
        if not allow_url(url):
            raise StockMediaError("The stock provider returned an unsupported download link.")
        for attempt in range(6):
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    redirect = urljoin(url, location or "")
                    if attempt == 5 or not location or not allow_url(redirect):
                        raise StockMediaError("The stock provider returned an unsupported download link.")
                    url = redirect
                    continue
                _download_response(response, target)
                return video


def download(video_id, target):
    """Resolve an ID through Pexels and download only its published file."""
    try:
        video = _view(_metadata(f"videos/{video_id}"))
        if video is None or video["id"] != video_id:
            raise StockMediaError("This stock video is unavailable or exceeds the supported duration.")
        return _download_video(video, target, _public_asset_url)
    except httpx.HTTPError as exc:
        raise StockMediaError("The stock video could not be downloaded.") from exc


def _download_response(response, target):
    if response.status_code != 200:
        raise StockMediaError("The stock video could not be downloaded.")
    try:
        length = int(response.headers.get("content-length") or 0)
    except ValueError as exc:
        raise StockMediaError("The stock provider returned an invalid file size.") from exc
    if length > broll.MAX_UPLOAD_BYTES:
        raise StockMediaError("This stock video exceeds the 40 MB asset limit.")
    size = 0
    created = False
    try:
        with Path(target).open("xb") as handle:
            created = True
            for block in response.iter_bytes(1024 * 1024):
                size += len(block)
                if size > broll.MAX_UPLOAD_BYTES:
                    raise StockMediaError("This stock video exceeds the 40 MB asset limit.")
                handle.write(block)
    except BaseException:
        if created:
            Path(target).unlink(missing_ok=True)
        raise


def _commons_metadata(params):
    base = {"action": "query", "format": "json", "formatversion": "2", "prop": "videoinfo",
            "viprop": "url|mime|size|mediatype|extmetadata", "viurlwidth": 320, "vilimit": 1, "maxlag": 5}
    limit = 2 * 1024 * 1024
    try:
        with ssrf_guard.guarded(), httpx.Client(timeout=18, trust_env=False, headers=_COMMONS_HEADERS) as client:
            with client.stream("GET", COMMONS_API, params={**base, **params}) as response:
                if response.status_code == 429:
                    raise StockMediaError("Wikimedia Commons is rate-limiting requests. Try again later.")
                if response.status_code != 200:
                    raise StockMediaError("Wikimedia Commons is temporarily unavailable.")
                body = bytearray()
                for chunk in response.iter_bytes(65536):
                    if len(body) + len(chunk) > limit:
                        raise StockMediaError("This Wikimedia Commons response was too large.")
                    body.extend(chunk)
        data = json.loads(body)
        if not isinstance(data, dict):
            raise StockMediaError("Wikimedia Commons returned an unreadable response.")
        if "error" in data:
            raise StockMediaError("Wikimedia Commons could not complete this request. Try again shortly.")
        return data
    except httpx.HTTPError as exc:
        raise StockMediaError("Could not reach Wikimedia Commons.") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise StockMediaError("Wikimedia Commons returned an unreadable response.") from exc


def _commons_pages(data):
    query = data.get("query")
    pages = query.get("pages", []) if isinstance(query, dict) else []
    if not isinstance(pages, list):
        raise StockMediaError("Wikimedia Commons returned an unreadable response.")
    return [page for page in pages if isinstance(page, dict)]


def _commons_url(url, *, image=False):
    if not isinstance(url, str) or len(url) > 2000:
        return False
    try:
        parts = urlparse(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return False
    hosts = {"upload.wikimedia.org", "thumb.wikimedia.org"} if image else {"upload.wikimedia.org"}
    suffixes = (".jpg", ".png", ".jpeg", ".webp") if image else tuple(_COMMONS_TYPES.values())
    return (parts.scheme == "https" and port in (None, 443) and not parts.username and not parts.password
            and host in hosts and parts.path.startswith("/wikipedia/commons/")
            and parts.path.lower().endswith(suffixes))


def _commons_video(page):
    try:
        if page["ns"] != 6 or page.get("imagerepository") != "local" or page["pageid"] <= 0:
            return None
        info = page["videoinfo"][0]
        tags = info["extmetadata"]
        license_url = urlparse(tags["LicenseUrl"]["value"])
        if (tags["License"]["value"].lower() != "cc0" or tags["LicenseShortName"]["value"].upper() != "CC0"
                or license_url.hostname != "creativecommons.org"
                or not license_url.path.startswith("/publicdomain/zero/1.0/")
                or tags["AttributionRequired"]["value"].lower() != "false"
                or tags.get("Restrictions", {}).get("value")):
            return None
        duration, size = float(info["duration"]), int(info["size"])
        if (info["mediatype"] != "VIDEO" or info["mime"] not in _COMMONS_TYPES
                or not broll.MIN_LAYER_SECONDS <= duration <= broll.MAX_ASSET_SECONDS
                or not 0 < size <= broll.MAX_UPLOAD_BYTES
                or not 0 < min(info["width"], info["height"]) <= max(info["width"], info["height"]) <= 4096
                or not _commons_url(info["url"])):
            return None
        title = str(page["title"]).removeprefix("File:").rsplit(".", 1)[0]
        creator = unescape(re.sub(r"<[^>]*>", "", str(tags.get("Artist", {}).get("value") or "")))
        return {
            "id": page["pageid"], "name": title[:120], "duration": duration, "preview_url": info["url"],
            "image": info["thumburl"] if _commons_url(info.get("thumburl"), image=True) else None,
            "creator": " ".join(creator.split())[:120] or "See the Commons file page",
            "source_url": f"https://commons.wikimedia.org/wiki/Special:Redirect/page/{page['pageid']}",
            "license": "CC0-1.0", "license_url": _COMMONS_LICENSE, "extension": _COMMONS_TYPES[info["mime"]],
        }
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def commons_search(query, page=1):
    """Search only Commons videos labelled CC0, then verify file metadata."""
    result = _commons_metadata({"generator": "search", "gsrnamespace": 6, "gsrlimit": _COMMONS_PAGE_SIZE,
                                "gsroffset": (page - 1) * _COMMONS_PAGE_SIZE,
                                "gsrsearch": f'{query} filetype:video incategory:"CC-Zero"'})
    rows = _commons_pages(result)
    rows.sort(key=lambda item: item["index"] if type(item.get("index")) is int else 0)
    videos = [video for row in rows if (video := _commons_video(row))]
    return {"provider": "Wikimedia Commons", "provider_url": "https://commons.wikimedia.org/", "page": page,
            "videos": videos, "has_more": "gsroffset" in (result.get("continue") or {})}


def commons_download(page_id, target):
    """Revalidate the license and resolve the current file from its page ID."""
    pages = _commons_pages(_commons_metadata({"pageids": page_id}))
    video = _commons_video(pages[0]) if len(pages) == 1 else None
    if video is None or video["id"] != page_id:
        raise StockMediaError("This Commons video is unavailable, unsupported, or missing a clear CC0 label.")
    try:
        return _download_video(video, target, _commons_url, _COMMONS_HEADERS)
    except httpx.HTTPError as exc:
        raise StockMediaError("The Commons video could not be downloaded.") from exc
