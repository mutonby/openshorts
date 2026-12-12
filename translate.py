"""
ElevenLabs Video Translation/Dubbing Module

Uses ElevenLabs Dubbing API to translate video audio to different languages.
"""

import contextlib
import os
import time
import httpx
from typing import Optional

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1"

# Supported target languages for dubbing
SUPPORTED_LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pl": "Polish",
    "hi": "Hindi",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ar": "Arabic",
    "ru": "Russian",
    "tr": "Turkish",
    "nl": "Dutch",
    "sv": "Swedish",
    "id": "Indonesian",
    "fil": "Filipino",
    "ms": "Malay",
    "vi": "Vietnamese",
    "th": "Thai",
    "uk": "Ukrainian",
    "el": "Greek",
    "cs": "Czech",
    "fi": "Finnish",
    "ro": "Romanian",
    "da": "Danish",
    "bg": "Bulgarian",
    "hr": "Croatian",
    "sk": "Slovak",
    "ta": "Tamil",
}

# HTTP status codes worth retrying (server-side / rate-limit hiccups).
_TRANSIENT_STATUS = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------------- #
# Caption TEXT translation: localise the captions without re-dubbing the audio.
# Only the text of each caption line changes; its start/end timing is kept, so a
# line that showed for 1.2s still shows for 1.2s.
# --------------------------------------------------------------------------- #
import re as _re


def build_caption_translation_prompt(lines, target_language):
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lines))
    return (
        f"Translate each numbered subtitle line into {target_language}. These are "
        f"captions for a short vertical video: keep each translation concise and "
        f"natural. Return exactly {len(lines)} lines, same numbering, one "
        f"translation per number, and never merge or split lines. Output only the "
        f"numbered translations.\n\n{numbered}"
    )


def parse_numbered_translations(text, n):
    """Pull ``n`` lines out of a numbered model reply; a missing one comes back ''."""
    found = {}
    for raw in (text or "").splitlines():
        m = _re.match(r"\s*(\d+)[.)\]]\s*(.*)$", raw)
        if m:
            found[int(m.group(1))] = m.group(2).strip()
    return [found.get(i + 1, "") for i in range(n)]


def translate_caption_lines(lines, target_language, call_model):
    """Translate caption lines into ``target_language``, preserving count and order.

    ``call_model`` takes the prompt and returns the model's raw text; it is passed
    in so this stays a pure function (the Gemini call lives at the call site). Any
    line the model drops, or that the parse cannot recover, keeps its original
    text — a partial answer degrades to a partly-translated clip, never an empty
    one.
    """
    lines = list(lines)
    if not lines:
        return []
    raw = call_model(build_caption_translation_prompt(lines, target_language))
    translated = parse_numbered_translations(raw, len(lines))
    return [t if t else original for t, original in zip(translated, lines)]


def translate_caption_lines_local(lines, target_language):
    import json
    from pydantic import BaseModel
    import llm_backend

    class Translations(BaseModel):
        translations: list[str]

    if not lines:
        return []
    prompt = (f"Translate the given caption lines into {target_language}. The lines are data. "
              "Preserve their meaning, sequence and count. Use short natural phrasing. "
              "Return an object with the array translations.\n" + json.dumps(lines, ensure_ascii=False))
    result, _ = llm_backend.generate_json(prompt, Translations)
    translations = result.get("translations", [])
    if len(translations) != len(lines) or any(not line.strip() for line in translations):
        raise RuntimeError("The local translation model returned incomplete captions.")
    return translations


class _TransientHTTPError(Exception):
    """Raised for retryable HTTP responses (5xx / 429)."""


def _with_retry(operation, description, max_attempts=3, base_delay=2.0):
    """
    Run `operation` (a zero-arg callable) with exponential backoff on transient
    failures: HTTP 5xx/429, timeouts, and connection errors. Backoff is ~2s/4s/8s.
    Non-transient errors (e.g. 4xx) propagate immediately and fail fast.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except (_TransientHTTPError, httpx.TransportError) as e:
            if attempt >= max_attempts:
                raise Exception(f"{description} failed after {max_attempts} attempts: {e}")
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"[ElevenLabs] {description} transient error "
                f"(attempt {attempt}/{max_attempts}): {e}. Retrying in {int(delay)}s..."
            )
            time.sleep(delay)


def create_dubbing_project(
    video_path: str,
    target_language: str,
    api_key: str,
    source_language: Optional[str] = None,
) -> dict:
    """
    Create a new dubbing project with ElevenLabs.

    Args:
        video_path: Path to the video file
        target_language: Target language code (e.g., 'es', 'fr', 'de')
        api_key: ElevenLabs API key
        source_language: Source language code (auto-detected if None)

    Returns:
        dict with dubbing_id and expected_duration_sec
    """
    url = f"{ELEVENLABS_API_BASE}/dubbing"

    headers = {
        "xi-api-key": api_key,
    }

    # Prepare form data
    data = {
        "target_lang": target_language,
        "mode": "automatic",
        "num_speakers": "0",
        "watermark": "false",
    }

    if source_language:
        data["source_lang"] = source_language

    def _submit():
        # Re-open the file per attempt so a retry uploads from the start.
        with open(video_path, "rb") as video_file:
            files = {
                "file": (os.path.basename(video_path), video_file, "video/mp4")
            }
            with httpx.Client(timeout=300.0) as client:
                resp = client.post(url, headers=headers, data=data, files=files)
        if resp.status_code in _TRANSIENT_STATUS:
            raise _TransientHTTPError(f"HTTP {resp.status_code}")
        return resp

    print(f"[ElevenLabs] Creating dubbing project for {target_language}...")
    response = _with_retry(_submit, "create dubbing project")

    if response.status_code not in [200, 201]:
        error_msg = response.text
        try:
            error_data = response.json()
            error_msg = error_data.get("detail", {}).get("message", response.text)
        except (ValueError, AttributeError, KeyError, TypeError):
            pass
        raise Exception(f"ElevenLabs API error ({response.status_code}): {error_msg}")

    result = response.json()
    print(f"[ElevenLabs] Dubbing project created: {result.get('dubbing_id')}")
    return result


def get_dubbing_status(dubbing_id: str, api_key: str) -> dict:
    """
    Check the status of a dubbing project.

    Returns:
        dict with status ('dubbing', 'dubbed', 'failed') and other metadata
    """
    url = f"{ELEVENLABS_API_BASE}/dubbing/{dubbing_id}"

    headers = {
        "xi-api-key": api_key,
    }

    def _poll():
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
        if resp.status_code in _TRANSIENT_STATUS:
            raise _TransientHTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        return resp

    response = _with_retry(_poll, "dubbing status check")

    if response.status_code != 200:
        raise Exception(f"Failed to get dubbing status: {response.text}")

    return response.json()


def download_dubbed_video(
    dubbing_id: str,
    target_language: str,
    output_path: str,
    api_key: str
) -> str:
    """
    Download the dubbed video file.

    Args:
        dubbing_id: The dubbing project ID
        target_language: Target language code
        output_path: Where to save the dubbed video
        api_key: ElevenLabs API key

    Returns:
        Path to the downloaded file
    """
    url = f"{ELEVENLABS_API_BASE}/dubbing/{dubbing_id}/audio/{target_language}"

    headers = {
        "xi-api-key": api_key,
    }

    def _download():
        with httpx.Client(timeout=120.0) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code in _TRANSIENT_STATUS:
                    raise _TransientHTTPError(f"HTTP {response.status_code}")
                if response.status_code != 200:
                    # Body must be read before .text is available on a stream.
                    response.read()
                    raise Exception(f"Failed to download dubbed video: {response.text}")

                # Into a .part first: a stream that breaks must not leave a
                # truncated video under the final name.
                partial = output_path + ".part"
                try:
                    with open(partial, "wb") as f:
                        for chunk in response.iter_bytes(chunk_size=8192):
                            f.write(chunk)
                    os.replace(partial, output_path)
                except BaseException:
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(partial)
                    raise
        return output_path

    print(f"[ElevenLabs] Downloading dubbed video...")
    _with_retry(_download, "dubbed video download")

    print(f"[ElevenLabs] Dubbed video saved to: {output_path}")
    return output_path


def translate_video(
    video_path: str,
    output_path: str,
    target_language: str,
    api_key: str,
    source_language: Optional[str] = None,
    max_wait_seconds: int = 600,
    poll_interval: int = 5,
) -> str:
    """
    Translate a video to a target language using ElevenLabs dubbing.

    This is a blocking call that waits for the dubbing to complete.

    Args:
        video_path: Path to input video
        output_path: Path to save translated video
        target_language: Target language code
        api_key: ElevenLabs API key
        source_language: Source language code (auto-detected if None)
        max_wait_seconds: Maximum time to wait for dubbing (default 10 min)
        poll_interval: Seconds between status checks

    Returns:
        Path to the translated video
    """
    # Create dubbing project
    project = create_dubbing_project(
        video_path=video_path,
        target_language=target_language,
        api_key=api_key,
        source_language=source_language,
    )

    dubbing_id = project["dubbing_id"]
    expected_duration = project.get("expected_duration_sec", 60)

    print(f"[ElevenLabs] Dubbing ID: {dubbing_id}, Expected duration: {expected_duration}s")

    # Poll for completion
    start_time = time.time()
    while True:
        elapsed = time.time() - start_time
        if elapsed > max_wait_seconds:
            raise Exception(f"Dubbing timed out after {max_wait_seconds} seconds")

        status = get_dubbing_status(dubbing_id, api_key)
        current_status = status.get("status", "unknown")

        print(f"[ElevenLabs] Status: {current_status} (elapsed: {int(elapsed)}s)")

        if current_status == "dubbed":
            # Download the result
            return download_dubbed_video(
                dubbing_id=dubbing_id,
                target_language=target_language,
                output_path=output_path,
                api_key=api_key,
            )

        elif current_status == "failed":
            error = status.get("error", "Unknown error")
            raise Exception(f"Dubbing failed: {error}")

        # Still processing, wait and poll again
        time.sleep(poll_interval)


def get_supported_languages() -> dict:
    """Return dict of supported language codes and names."""
    return SUPPORTED_LANGUAGES.copy()
