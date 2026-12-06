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
    store = Store(output_dir)
    if not store.path.exists():
        return
    for record in store.all("providers"):
        fields = PROVIDERS.get(record["id"], (None, {}))[1]
        for name, value in record.get("values", {}).items():
            if name not in fields:
                continue
            key = fields[name][0]
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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
    keep_projects: bool = True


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
        Store(output_dir()).put("settings", "desktop", value)
        apply_settings(value)
        return value

    return router
