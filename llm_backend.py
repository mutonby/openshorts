"""Text-only LLM backend for the moment picker: any OpenAI-compatible server.

Ollama, LM Studio, vLLM, llama.cpp's server, LocalAI and OpenRouter all speak
``POST {base}/chat/completions``. When ``LLM_BASE_URL`` is set (or
``LLM_PROVIDER=openai``), the transcript scoring and detail passes in
``main.get_viral_clips`` go here instead of Gemini, so a self-hosted install
can run the whole pipeline without a Google key.

What stays on Gemini by default, because it needs a model that can look at
frames or a video file: the layout picker (``layout_picker.py``), the on-screen
content detector (``screencast_layout.py``) and the silent-video path
(``main.get_visual_clips``). Without a Gemini key those degrade the way they
already did: the first two return "none", the third fails the job with a clear
message. Nothing here is imported by them; the layout picker's optional
OpenRouter route lives in ``llm_route.py``.

Structured output: the prompts already spell out the exact JSON shape, so a
plain ``json_object`` mode is enough for most models. The request first asks
for ``json_schema`` (Ollama, vLLM, llama.cpp and LM Studio enforce it); a
server that rejects that field gets the same request again with
``json_object``, then with no ``response_format`` at all. Whatever comes back
is validated with the same pydantic model Gemini's ``response_schema`` uses,
so ``main.py`` sees one shape regardless of provider.

OpenRouter attribution: when the base URL targets ``openrouter.ai``, every
request carries ``HTTP-Referer`` and ``X-OpenRouter-Title`` (``is_openrouter_url()`` and
``openrouter_headers()``). Other hosts get no extra headers. The same two
helpers serve the opt-in OpenRouter route in ``llm_route.py``, which the
layout picker and Thumbnail Studio use when ``LLM_ROUTE_LAYOUT`` or
``LLM_ROUTE_THUMBNAIL`` is ``openrouter``.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple, Type
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_TIMEOUT = 600.0  # local models on CPU are slow; a scoring batch can take minutes
OPENROUTER_DEFAULT_REFERER = "https://openshorts.app"
OPENROUTER_DEFAULT_TITLE = "OpenShorts"


def is_openrouter_url(url: str) -> bool:
    """True when ``url`` targets an OpenRouter API host.

    ``openrouter.ai`` itself or a subdomain, whatever the scheme, port or
    user info. A URL without a scheme has no host, so it never matches.
    """
    try:
        host = (urlparse((url or "").strip()).hostname or "").lower()
    except ValueError:  # e.g. a malformed "[ipv6" host
        return False
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def openrouter_headers() -> dict:
    """Attribution headers sent when pointing at OpenRouter."""
    referer = (os.environ.get("OPENROUTER_HTTP_REFERER") or OPENROUTER_DEFAULT_REFERER).strip()
    title = (os.environ.get("OPENROUTER_APP_TITLE") or OPENROUTER_DEFAULT_TITLE).strip()
    headers = {}
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-OpenRouter-Title"] = title
    return headers


def provider() -> str:
    """``"openai"`` when a compatible endpoint is configured, else ``"gemini"``."""
    explicit = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if explicit in ("openai", "ollama", "local", "openai-compatible"):
        return "openai"
    if explicit == "gemini":
        return "gemini"
    return "openai" if base_url() else "gemini"


def base_url() -> str:
    return (os.environ.get("LLM_BASE_URL") or "").strip().rstrip("/")


def model_name() -> str:
    return (os.environ.get("LLM_MODEL") or "").strip() or DEFAULT_MODEL


def active() -> bool:
    """True when the moment picker should call the OpenAI-compatible server."""
    return provider() == "openai" and bool(base_url())


def describe() -> Optional[dict]:
    """What ``/api/config`` tells the dashboard, or ``None`` when inactive."""
    if not active():
        return None
    return {"provider": "openai", "model": model_name(), "baseUrl": base_url()}


def _timeout() -> float:
    try:
        return float(os.environ.get("LLM_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        return DEFAULT_TIMEOUT


def _headers(url: Optional[str] = None) -> dict:
    # Ollama ignores the key but the OpenAI client convention (and vLLM with
    # --api-key) wants the header present; "ollama" is the documented placeholder.
    key = (os.environ.get("LLM_API_KEY") or "ollama").strip()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if is_openrouter_url(base_url() if url is None else url):
        headers.update(openrouter_headers())
    return headers


def _client(**kwargs) -> httpx.Client:
    """Factory so tests can swap in ``httpx.MockTransport``."""
    return httpx.Client(timeout=_timeout(), **kwargs)


def _response_formats(schema: Type[BaseModel]):
    name = getattr(schema, "__name__", "response").lower()
    yield {"type": "json_schema",
           "json_schema": {"name": name, "schema": schema.model_json_schema()}}
    yield {"type": "json_object"}
    yield None


def _is_format_rejection(resp: httpx.Response) -> bool:
    if resp.status_code not in (400, 422):
        return False
    body = resp.text.lower()
    return "response_format" in body or "json_schema" in body or "json_object" in body \
        or "format" in body


def generate_json(prompt: str, schema: Type[BaseModel], model: Optional[str] = None,
                  ) -> Tuple[dict, Optional[dict]]:
    """One chat completion that must come back as JSON matching ``schema``.

    Returns ``(parsed_dict, cost_analysis)`` in the exact shape
    ``main._run_gemini_stage`` returns, so the caller does not branch on the
    provider. Raises on HTTP errors, empty bodies and schema violations; the
    retry policy lives in the caller, same as for Gemini.
    """
    import gemini_worker  # local import: keeps this module free of the google SDK

    url = f"{base_url()}/chat/completions"
    model = model or model_name()
    messages = [
        {"role": "system", "content": "You answer with a single JSON object and nothing else."},
        {"role": "user", "content": prompt},
    ]
    last_rejection: Optional[str] = None
    with _client() as client:
        for fmt in _response_formats(schema):
            body = {"model": model, "messages": messages, "temperature": 0.2, "stream": False}
            if fmt is not None:
                body["response_format"] = fmt
            resp = client.post(url, json=body, headers=_headers())
            if fmt is not None and _is_format_rejection(resp):
                # The server does not know this response_format flavour; the
                # next loop iteration asks for a looser one.
                last_rejection = resp.text[:200]
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM server {resp.status_code} from {url}: {resp.text[:300]}")
            data = resp.json()
            break
        else:
            raise RuntimeError(
                f"LLM server rejected every response_format variant: {last_rejection}")

    choices = data.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):  # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    parsed = gemini_worker._parse_json_response_text(text)
    # Validate against the same schema Gemini enforces server-side, so a
    # local model that drops a field fails here with a readable error
    # (retried by the caller) instead of deep inside the clip pipeline.
    validated = schema.model_validate(parsed).model_dump()

    usage = data.get("usage") or {}
    # A hosted endpoint may report what the call cost: xAI as
    # ``cost_in_usd_ticks`` (1e-10 USD), OpenRouter as ``cost`` (USD). A local
    # server reports nothing and costs nothing.
    billed = None
    if usage.get("cost_in_usd_ticks") is not None:
        billed = float(usage["cost_in_usd_ticks"]) * 1e-10
    elif isinstance(usage.get("cost"), (int, float)):
        billed = float(usage["cost"])
    cost = {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "thinking_tokens": 0,
        "input_cost": 0.0,
        "output_cost": 0.0,
        "total_cost": billed or 0.0,
        "model": model,
        "provider": "openai",
        "price_estimated": False,
        "local": billed is None,
    }
    return validated, cost
