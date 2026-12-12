"""Saved campaigns and the sponsor files they use, for a self-hosted install."""
import asyncio
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import campaigns
from local_store import Store, admin_upload, require_local_admin

COLLECTION = "clip-campaigns"


class SaveCampaign(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=60)
    settings: dict
    expected_revision: int | None = Field(default=None, ge=1)


def library(output_dir):
    store = Store(output_dir)
    with store.reader():
        pass
    root = store.directory / "campaign-files"
    if root.is_symlink():
        raise campaigns.CampaignError("The campaign library cannot be a symbolic link.")
    root.mkdir(mode=0o700, exist_ok=True)
    return root


@contextmanager
def library_lock(root):
    """One writer of the campaign library at a time (every process): the
    asset count before an upload, and the in-use check before a delete,
    hold until the change is made (audit F-18)."""
    descriptor = os.open(root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield root


def files(output_dir):
    root, found = library(output_dir), []
    for manifest in root.glob("*.json"):
        try:
            record = campaigns.read_asset(root, manifest.stem)[0]
            found.append({**record, "test": campaigns.is_test_asset(record)})
        except campaigns.CampaignError:
            continue
    return sorted(found, key=lambda record: record["name"].casefold())


def ready(record):
    return {**record, "missing": campaigns.missing_assets(record["settings"])}


def find(output_dir, ident):
    """A saved campaign or a template by id, or a CampaignError."""
    if not isinstance(ident, str) or len(ident) > 64:
        raise campaigns.CampaignError("Choose one of your saved campaigns.")
    record = Store(output_dir).get(COLLECTION, ident) or next(
        (item for item in campaigns.TEMPLATES if item["id"] == ident), None)
    if record is None:
        raise campaigns.CampaignError("This campaign no longer exists.")
    return record


def snapshot(output_dir, job_dir, ident):
    record = find(output_dir, ident)
    return campaigns.snapshot(library(output_dir), job_dir, record["settings"], preset_id=record["id"], name=record["name"])


def _save(output_dir, req, ident=None):
    name = " ".join(req.name.split())
    if not name:
        raise HTTPException(400, "Enter a campaign name.")
    try:
        settings = campaigns.CampaignSettings.model_validate(req.settings).model_dump()
        root = library(output_dir)
    except ValidationError as exc:
        message = exc.errors(include_url=False, include_context=False, include_input=False)[0]["msg"]
        raise HTTPException(422, message.removeprefix("Value error, ")) from exc
    except campaigns.CampaignError as exc:
        raise HTTPException(422, str(exc)) from exc
    # The files checked here cannot be deleted before the campaign is saved.
    with library_lock(root):
        try:
            for kind in campaigns.KINDS:
                if settings.get(kind) and settings[kind].get("asset_id"):
                    campaigns.read_asset(root, settings[kind]["asset_id"], kind)
        except campaigns.CampaignError as exc:
            raise HTTPException(422, str(exc)) from exc
        return _write(output_dir, name, settings, req, ident)


def _write(output_dir, name, settings, req, ident):
    with Store(output_dir).transaction() as connection:
        record = Store.read(connection, COLLECTION, ident) if ident else None
        if ident and record is None:
            raise HTTPException(404, "Campaign not found.")
        if record and req.expected_revision != record["revision"]:
            raise HTTPException(409, "This campaign was changed elsewhere. Reload it before saving.")
        for row in connection.execute("SELECT data FROM records WHERE collection=?", (COLLECTION,)):
            other = Store.decode(row)
            if other["id"] != ident and other["name"].casefold() == name.casefold():
                raise HTTPException(409, "A campaign already uses that name.")
        saved = {"id": ident or str(uuid4()), "name": name, "revision": (record["revision"] + 1 if record else 1),
                 "saved_at": time.time(), "settings": settings}
        return ready(Store.write(connection, COLLECTION, saved["id"], saved))


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/clip-campaigns")

    @router.get("")
    def everything(request: Request):
        require_local_admin(request)
        return {"templates": [ready(item) for item in campaigns.TEMPLATES],
                "saved": [ready(row) for row in Store(output_dir()).all(COLLECTION, limit=None)],
                "files": files(output_dir()), "positions": list(campaigns.POSITIONS), "rights": campaigns.RIGHTS}

    @router.post("", status_code=201)
    def create(req: SaveCampaign, request: Request):
        require_local_admin(request)
        return _save(output_dir(), req)

    @router.put("/{ident}")
    def update(ident: UUID, req: SaveCampaign, request: Request):
        require_local_admin(request)
        return _save(output_dir(), req, str(ident))

    @router.delete("/{ident}")
    def remove(ident: UUID, request: Request):
        # Finished clips keep their own copy of the campaign's files.
        require_local_admin(request)
        Store(output_dir()).delete(COLLECTION, str(ident))
        return {"deleted": True}

    @router.post("/files/{kind}", status_code=201)
    async def upload(kind: Literal["watermark", "ending"], request: Request, test: bool = False):
        limit = campaigns.MAX_BYTES[kind]
        async with admin_upload(request, limit) as file:
            root = await asyncio.to_thread(library, output_dir())
            if len(await asyncio.to_thread(files, output_dir())) >= campaigns.MAX_ASSETS:
                raise HTTPException(409, "Remove unused campaign files before uploading another.")
            descriptor, name = tempfile.mkstemp(prefix=".upload-", dir=root)
            total = 0
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    while chunk := await file.read(1024 * 1024):
                        total += len(chunk)
                        if total > limit:
                            raise HTTPException(413, f"This file can be up to {limit // 1024 ** 2} MB.")
                        await asyncio.to_thread(handle.write, chunk)

                def keep():
                    # Counted again under the lock: two uploads at once cannot
                    # both take the last place.
                    with library_lock(root):
                        if len(files(output_dir())) >= campaigns.MAX_ASSETS:
                            raise HTTPException(409, "Remove unused campaign files before uploading another.")
                        return campaigns.store_asset(name, file.filename, kind, root, test=test)
                return await asyncio.to_thread(keep)
            except campaigns.CampaignError as exc:
                raise HTTPException(400, str(exc)) from exc
            finally:
                Path(name).unlink(missing_ok=True)

    @router.get("/files/{ident}")
    def preview(ident: str, request: Request):
        require_local_admin(request)
        try:
            record, path = campaigns.read_asset(library(output_dir()), ident)
        except campaigns.CampaignError as exc:
            raise HTTPException(404, "File not found") from exc
        return FileResponse(path, media_type="image/png" if record["kind"] == "watermark" else "video/mp4",
                            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    @router.delete("/files/{ident}")
    def remove_file(ident: str, request: Request):
        require_local_admin(request)
        if not re.fullmatch(campaigns.ASSET_ID, ident):
            raise HTTPException(404, "File not found")
        root = library(output_dir())
        with library_lock(root):
            for row in Store(output_dir()).all(COLLECTION, limit=None):
                if any((row["settings"].get(kind) or {}).get("asset_id") == ident for kind in campaigns.KINDS):
                    raise HTTPException(409, f"This file is used by {row['name']}. Change that campaign first.")
            manifest, paths = campaigns.asset_paths(root, ident)
            manifest.unlink(missing_ok=True)
            for path in paths.values():
                path.unlink(missing_ok=True)
        return {"deleted": True}

    return router
