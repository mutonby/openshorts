"""Offline media catalog and owner-scoped imports into editor asset storage."""

import asyncio
from contextlib import suppress
from typing import Literal
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import broll
from jsonfile import write_json_atomic
import media_library
import music
import stock_media


class CommonsImport(BaseModel):
    video_id: int = Field(gt=0, strict=True)


async def _save_asset(asset, paths, attribution, job, job_id, is_managed):
    asset["attribution"] = attribution
    storage = None
    keys = []
    try:
        await asyncio.to_thread(write_json_atomic, paths[1], asset)
        if is_managed() and job.get("user_id"):
            from cloud import settings, storage as cloud_storage
            if settings.r2_configured:
                storage = cloud_storage
                owner = job["user_id"]
                keys = [storage.job_key(owner, job_id, path.name) for path in paths]
                for path, key in zip(paths, keys):
                    await asyncio.to_thread(storage.upload_file, str(path), key)
    except Exception as exc:
        for path in paths:
            path.unlink(missing_ok=True)
        for key in keys:
            with suppress(Exception):
                await asyncio.to_thread(storage.delete_key, key)
        raise HTTPException(status_code=502, detail="The library asset could not be saved. Try again.") from exc
    return {**asset, "url": f"/videos/{job_id}/{paths[0].name}"}


def build_router(resolve_job, job_lock, is_managed):
    router = APIRouter()

    @router.get("/api/media-library")
    async def catalog():
        return {"items": media_library.catalog()}

    @router.get("/api/media-library/{kind}/{ident}/preview")
    async def preview(kind: Literal["intro", "loop", "music"], ident: str):
        try:
            media_library.item(kind, ident)
        except media_library.MediaLibraryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            path = await asyncio.to_thread(media_library.asset_path, kind, ident)
        except media_library.MediaLibraryError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return FileResponse(path, media_type="audio/wav" if kind == "music" else "video/mp4",
                            headers={"Cache-Control": "public, max-age=3600"})

    @router.post("/api/clip/{job_id}/{clip_index}/library/{kind}/{ident}", status_code=201)
    async def import_original(job_id: str, clip_index: int, kind: Literal["loop", "music"], ident: str, request: Request):
        job, directory = await resolve_job(request, job_id, clip_index)
        try:
            entry = media_library.item(kind, ident)
        except media_library.MediaLibraryError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        prepare, assets, paths = ((music.prepare, music.assets, music.asset_paths) if kind == "music"
                                  else (broll.prepare_asset, broll.assets, broll.asset_files))
        async with job_lock(job_id):
            existing = assets(directory)
            for asset in existing.values():
                attribution = asset.get("attribution") or {}
                if attribution.get("provider") == "OpenShorts" and attribution.get("catalog_id") == ident:
                    path, _ = paths(directory, asset["id"])
                    return {**asset, "url": f"/videos/{job_id}/{path.name}"}
            if len(existing) >= (20 if kind == "music" else broll.MAX_ASSETS):
                raise HTTPException(status_code=409, detail="This project has reached its asset limit.")
            try:
                source = await asyncio.to_thread(media_library.asset_path, kind, ident)
                asset = await asyncio.to_thread(prepare, source, f"{entry.name}{source.suffix}", directory)
                asset["name"] = entry.name
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return await _save_asset(asset, paths(directory, asset["id"]),
                                     {**media_library.ATTRIBUTION, "catalog_id": ident}, job, job_id, is_managed)

    @router.get("/api/clip/{job_id}/{clip_index}/stock/commons")
    async def search_commons(job_id: str, clip_index: int, request: Request, query: str, page: int = 1):
        await resolve_job(request, job_id, clip_index)
        query = query.strip()
        if not 1 <= len(query) <= 120 or not 1 <= page <= 100:
            raise HTTPException(status_code=400, detail="Enter a stock search of 1–120 characters and a valid page.")
        try:
            result = await asyncio.to_thread(stock_media.commons_search, query, page)
        except stock_media.StockMediaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"configured": True, **result}

    @router.post("/api/clip/{job_id}/{clip_index}/stock/commons", status_code=201)
    async def import_commons(job_id: str, clip_index: int, payload: CommonsImport, request: Request):
        job, directory = await resolve_job(request, job_id, clip_index)
        async with job_lock(job_id):
            if len(broll.assets(directory)) >= broll.MAX_ASSETS:
                raise HTTPException(status_code=409, detail="This project has reached its B-roll asset limit.")
            raw = directory / f"temp_commons_{uuid.uuid4().hex}"
            try:
                video = await asyncio.to_thread(stock_media.commons_download, payload.video_id, raw)
                asset = await asyncio.to_thread(broll.prepare_asset, raw, f"Commons {payload.video_id}{video['extension']}", directory)
                asset["name"] = video["name"] or asset["name"]
            except (stock_media.StockMediaError, broll.BrollError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            finally:
                raw.unlink(missing_ok=True)
            attribution = {"provider": "Wikimedia Commons", "source_id": payload.video_id,
                           **{key: video[key] for key in ("creator", "source_url", "license", "license_url")}}
            return await _save_asset(asset, broll.asset_files(directory, asset["id"]), attribution, job, job_id, is_managed)

    return router
