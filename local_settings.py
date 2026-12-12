"""Self-hosted provider settings; secrets are write-only and stay on disk."""
import os
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from local_store import Store, require_local_admin


# Field: environment variable, label, secret, required.
PROVIDERS = {
    "gemini": ("Gemini", {"api_key": ("GEMINI_API_KEY", "API key", True, True)}),
    "upload_post": ("Upload-Post", {"api_key": ("UPLOAD_POST_API_KEY", "API key", True, True), "profile": ("UPLOAD_POST_USER", "Profile username", False, True)}),
    "postiz": ("Postiz", {"api_key": ("POSTIZ_API_KEY", "API key", True, True), "base_url": ("POSTIZ_URL", "Instance API URL (empty: Postiz Cloud)", False, False)}),
    "elevenlabs": ("ElevenLabs", {"api_key": ("ELEVENLABS_API_KEY", "API key", True, True)}),
    "fal": ("fal.ai", {"api_key": ("FAL_KEY", "API key", True, True)}),
    "pexels": ("Pexels", {"api_key": ("PEXELS_API_KEY", "API key", True, True)}),
    "local_llm": ("Local language model", {"base_url": ("LLM_BASE_URL", "OpenAI-compatible endpoint", False, True), "model": ("LLM_MODEL", "Model name", False, True), "api_key": ("LLM_API_KEY", "Optional API key", True, False)}),
    "local_generation": ("Local script generation", {"base_url": ("LOCAL_GENERATION_LLM_BASE_URL", "OpenAI-compatible endpoint", False, True), "model": ("LOCAL_GENERATION_LLM_MODEL", "Model name", False, True), "api_key": ("LOCAL_GENERATION_LLM_KEY", "Optional API key", True, False)}),
    "local_images": ("Local image model", {"base_url": ("LOCAL_IMAGE_BASE_URL", "Image endpoint", False, True), "model": ("LOCAL_IMAGE_MODEL", "Installed model name", False, True)}),
    "local_tts": ("Local speech", {"voice": ("LOCAL_TTS_VOICE", "Speech voice", False, False), "model": ("LOCAL_TTS_MODEL", "Optional Piper model file (.onnx)", False, False)}),
    "marketplace_stripe": ("Marketplace Stripe Connect", {"api_key": ("MARKETPLACE_STRIPE_KEY", "Secret API key", True, True)}),
}


def load_environment(output_dir):
    """Apply the saved provider settings to the environment. A store that
    cannot be read is logged and skipped: the API starts on its environment
    (local_store sets a damaged file aside and starts a fresh one)."""
    try:
        store = Store(output_dir)
        if not store.path.exists():
            return
        records = store.all("providers")
    except Exception as exc:  # noqa: BLE001 - startup must not stop on the optional store
        print(f"⚠️ Local provider settings could not be loaded ({type(exc).__name__}: {exc}); "
              "using the environment only.", flush=True)
        return
    for record in records:
        if not isinstance(record, dict):
            continue
        fields = PROVIDERS.get(record.get("id"), (None, {}))[1]
        values = record.get("values")
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if name not in fields:
                continue
            key = fields[name][0]
            if value is None:
                os.environ.pop(key, None)
            elif isinstance(value, str) and "\x00" not in value:
                os.environ[key] = value


def source_retention_seconds(settings, job_retention_seconds):
    """How long a retained download stays (0: no separate expiry).
    ``SOURCE_RETENTION_SECONDS`` set in the environment always wins (an
    explicit operator choice, also with projects kept). Otherwise kept
    projects keep their sources, and with a retention period the saved source
    retention applies, else the job's own."""
    raw = os.environ.get("SOURCE_RETENTION_SECONDS", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        print(f"⚠️ SOURCE_RETENTION_SECONDS={raw[:40]!r} is not a whole number of seconds; ignored.", flush=True)
    settings = settings if isinstance(settings, dict) else {}
    if settings.get("keep_projects", True):
        return 0
    saved = settings.get("source_retention_seconds")
    if isinstance(saved, int) and not isinstance(saved, bool) and saved > 0:
        return saved
    return int(job_retention_seconds)


def provider_views():
    result = []
    for ident, (label, fields) in PROVIDERS.items():
        entries = []
        for name, (env, title, secret, required) in fields.items():
            value = os.environ.get(env, "")
            item = {"name": name, "label": title, "secret": secret, "required": required, "configured": bool(value)}
            if not secret:
                item["value"] = value
            entries.append(item)
        configured = all(field["configured"] for field in entries if field["required"])
        if ident == "local_tts":
            from local_generation import speech_available
            configured = speech_available()
        result.append({"id": ident, "label": label, "configured": configured, "fields": entries})
    return result


class ProviderUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: dict[str, str | None] = Field(default_factory=dict, max_length=10)


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retention_days: int | None = Field(default=None, ge=1, le=3650, strict=True)
    keep_projects: bool = Field(default=True, strict=True)


def build_router(output_dir, apply_settings):
    router = APIRouter(prefix="/api/local")

    @router.get("/providers")
    async def providers(request: Request):
        require_local_admin(request)
        return {"providers": provider_views()}

    @router.put("/providers/{provider}")
    async def update_provider(provider: str, body: ProviderUpdate, request: Request):
        require_local_admin(request)
        if provider not in PROVIDERS:
            raise HTTPException(404, "Unknown provider")
        fields = PROVIDERS[provider][1]
        for name, value in body.values.items():
            if name not in fields or (value is not None and (len(value) > 8192 or "\x00" in value or "\n" in value or "\r" in value)):
                raise HTTPException(400, "Invalid provider setting")
            if name == "base_url" and value:
                try:
                    parsed = urlsplit(value.strip())
                    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                            or parsed.password or parsed.query or parsed.fragment or parsed.port == 0):
                        raise ValueError
                except ValueError:
                    raise HTTPException(400, "Enter an HTTP endpoint with a valid host and port, without embedded credentials or query parameters.") from None
        store = Store(output_dir())
        current = store.get("providers", provider) or {"id": provider, "values": {}}
        current["values"].update({name: value.strip() if value else None for name, value in body.values.items()})
        store.put("providers", provider, current)
        load_environment(output_dir())
        return next(item for item in provider_views() if item["id"] == provider)

    @router.delete("/providers/{provider}")
    async def clear_provider(provider: str, request: Request):
        if provider not in PROVIDERS:
            raise HTTPException(404, "Unknown provider")
        return await update_provider(provider, ProviderUpdate(values={name: None for name in PROVIDERS[provider][1]}), request)

    @router.get("/settings")
    async def settings(request: Request):
        require_local_admin(request)
        return Store(output_dir()).get("settings", "desktop") or SettingsUpdate().model_dump()

    @router.put("/settings")
    async def save_settings(body: SettingsUpdate, request: Request):
        require_local_admin(request)
        value = body.model_dump()
        if not value["keep_projects"] and value["retention_days"] is None:
            raise HTTPException(400, "Choose a retention period, or keep projects until deletion.")
        store = Store(output_dir())
        saved = store.get("settings", "desktop") or {}
        # Not edited here: a saved source retention survives the save.
        if isinstance(saved.get("source_retention_seconds"), int) and saved["source_retention_seconds"] > 0:
            value["source_retention_seconds"] = saved["source_retention_seconds"]
        store.put("settings", "desktop", value)
        apply_settings(value)
        return value

    return router
