"""Optional BYOK portraits and vertical B-roll for self-hosted AI Shorts."""

import hashlib
import os
import re
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image

import ssrf_guard
from security_utils import assert_public_url


def _job(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if not response.is_success:
        raise RuntimeError(f"PixelDojo returned HTTP {response.status_code}")
    return response.json()


def _save(url, target, video):
    # Do not send provider credentials to the media host. The compositor only
    # checks file size on retry, so never expose an unfinished download.
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("Expected a PixelDojo HTTPS media URL")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "asset"
        with (
            ssrf_guard.guarded(),
            httpx.stream("GET", assert_public_url(url), timeout=120) as res,
        ):
            if not res.is_success:
                raise RuntimeError(
                    f"PixelDojo media download returned HTTP {res.status_code}"
                )
            with tmp.open("wb") as stream:
                for chunk in res.iter_bytes():
                    if stream.tell() + len(chunk) > 200 * 1024**2:
                        raise ValueError("PixelDojo asset exceeds 200 MB")
                    stream.write(chunk)
        if video:
            with tmp.open("rb") as f:
                if f.read(8)[4:] != b"ftyp":
                    raise ValueError("Expected a PixelDojo MP4")
        else:
            with Image.open(tmp) as image:
                image.convert("RGB").save(tmp.with_suffix(".png"), "PNG")
            tmp = tmp.with_suffix(".png")
        os.replace(tmp, target)


def generate_media(key, prompt, output_path, *, seconds=None):
    """One paid submission per asset. Retry the saved receipt after interrupted polling."""
    if not key.strip() or not prompt.strip():
        raise ValueError("PixelDojo requires a key and prompt")
    video = seconds is not None
    params = {"prompt": prompt, "aspect_ratio": "9:16"}
    if video:
        if type(seconds) is not int or not 1 <= seconds <= 5:
            raise ValueError("Expected 1 to 5 seconds of B-roll")
        params.update(duration=seconds, resolution="720p")
    model = "p-video" if video else "p-image"
    target = Path(output_path)
    receipt = target.with_suffix(".pixeldojo-job")
    with httpx.Client(
        base_url="https://pixeldojo.ai/api/v1/",
        headers={"Authorization": f"Bearer {key.strip()}"},
        timeout=120,
    ) as client:
        if receipt.exists():
            job_id = receipt.read_text().strip()
        else:
            # The API mints a UUID directory per run and reuses it for retries.
            # This protects a paid submission if the connection drops before its receipt arrives.
            token = hashlib.sha256(
                f"openshorts:{target.parent.name}/{target.name}".encode()
            ).hexdigest()
            job = _job(
                client,
                "POST",
                f"models/{model}/run",
                json=params,
                headers={"Idempotency-Key": token},
            )
            job_id = job.get("jobId")
        if not isinstance(job_id, str) or not re.fullmatch(
            r"job_[a-zA-Z0-9_-]+", job_id
        ):
            raise ValueError("Invalid PixelDojo job ID")
        receipt.write_text(job_id)
        deadline = time.monotonic() + 900
        while True:
            job = _job(client, "GET", f"jobs/{job_id}")
            if job["status"] == "completed":
                break
            if job["status"] == "failed":
                raise RuntimeError(f"PixelDojo job {job_id} failed")
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"PixelDojo job {job_id} is pending. Retry to resume."
                )
            time.sleep(3)
    output = job.get("output") or {}
    url = output.get("video") if video else (output.get("images") or [None])[0]
    _save(url, target, video)
    receipt.unlink(missing_ok=True)
    return output_path
