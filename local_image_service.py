"""Optional loopback-only Diffusers image endpoint for local story templates."""
import asyncio
import base64
import hashlib
import io
import logging
import os
import threading
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from local_store import require_local_admin

app = FastAPI()
_model_lock = threading.Lock()
_request_lock = asyncio.Lock()


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "local"
    prompt: str = Field(min_length=1, max_length=2000)
    size: str = Field(default="512x768", pattern=r"^(512x512|512x768|768x512)$")
    n: int = Field(default=1, ge=1, le=1, strict=True)
    response_format: str = Field(default="b64_json", pattern=r"^b64_json$")


@lru_cache(maxsize=1)
def pipeline():
    import torch
    from diffusers import StableDiffusionPipeline
    model = os.environ.get("LOCAL_IMAGE_MODEL_PATH")
    if not model:
        raise RuntimeError("Install a local Stable Diffusion model and set LOCAL_IMAGE_MODEL_PATH")
    torch.set_num_threads(max(1, min(8, int(os.environ.get("LOCAL_IMAGE_THREADS", "4")))))
    # Only installed local safetensors weights; no remote code or downloads
    # happen during a generation request. Preserve the model's safety checker.
    result = StableDiffusionPipeline.from_pretrained(model, local_files_only=True, use_safetensors=True,
                                                    dtype=torch.float32)
    if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        result.enable_attention_slicing()
    result.set_progress_bar_config(disable=True)
    return result.to("cpu")


def generate(body):
    import torch
    width, height = map(int, body.size.split("x"))
    seed = int.from_bytes(hashlib.sha256(body.prompt.encode()).digest()[:4])
    with _model_lock:
        result = pipeline()(prompt=body.prompt, width=width, height=height, num_inference_steps=20,
                            guidance_scale=7.5, generator=torch.Generator(device="cpu").manual_seed(seed))
        if result.nsfw_content_detected and any(result.nsfw_content_detected):
            raise HTTPException(422, "The local model did not return an approved image")
        output = io.BytesIO()
        result.images[0].save(output, format="PNG")
    return {"data": [{"b64_json": base64.b64encode(output.getvalue()).decode()}]}


@app.get("/health")
async def health():
    from pathlib import Path
    configured = bool(os.environ.get("LOCAL_IMAGE_MODEL_PATH") and Path(os.environ["LOCAL_IMAGE_MODEL_PATH"]).is_dir())
    return {"status": "ok", "model_installed": configured, "loaded": bool(pipeline.cache_info().currsize)}


@app.post("/images/generations")
async def images(body: ImageRequest, request: Request):
    require_local_admin(request)
    if body.model not in ("local", os.environ.get("LOCAL_IMAGE_MODEL", "local")):
        raise HTTPException(400, "This model is not installed in the local image service")
    if _request_lock.locked():
        raise HTTPException(429, "The local image model is busy. Retry after the current image finishes.")
    async with _request_lock:
        task = asyncio.create_task(asyncio.to_thread(generate, body))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        except HTTPException:
            raise
        except Exception as error:
            logging.getLogger(__name__).exception("Local image generation failed")
            raise HTTPException(503, "Local image generation failed. Check the installed model and runtime.") from error
