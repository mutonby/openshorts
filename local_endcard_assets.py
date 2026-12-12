"""Reusable self-hosted end-card artwork, copied into each generated project."""
import asyncio
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from fastapi import APIRouter, HTTPException, Request, Response

import endcard
from jsonfile import write_json_atomic
from local_store import Store, admin_upload, require_local_admin


@contextmanager
def library(output_dir):
    # Reuse the selected private state location, including explicit overrides
    # and the native/container OS-user boundary.
    store = Store(output_dir)
    with store.transaction():
        pass
    root = store.directory / "endcard-artwork"
    if root.is_symlink():
        raise endcard.EndCardError("The artwork library cannot be a symbolic link.")
    root.mkdir(mode=0o700, exist_ok=True)
    lock_path = root / ".lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield root


def available(output_dir):
    with library(output_dir) as root:
        return list(endcard.assets(root).values())


def require_asset(output_dir, ident):
    with library(output_dir) as root:
        if ident not in endcard.assets(root):
            raise endcard.EndCardError("This reusable end-card artwork is unavailable. Choose or upload it again.")


def copy_into_job(output_dir, job_dir, ident):
    """Commit an independent project-owned image before the job is queued."""
    with library(output_dir) as root:
        if ident not in endcard.assets(root):
            raise endcard.EndCardError("This reusable end-card artwork is unavailable. Choose or upload it again.")
        image, manifest = endcard.asset_files(root, ident)
        data = image.read_bytes()
        if not data or len(data) > endcard.MAX_ASSET_BYTES:
            raise endcard.EndCardError("The saved end-card artwork is invalid.")
        record = json.loads(manifest.read_text())
        destination, destination_manifest = endcard.asset_files(job_dir, ident)
        with tempfile.NamedTemporaryFile(prefix=".endcard-copy-", dir=job_dir, delete=False) as temporary:
            staging = Path(temporary.name)
            temporary.write(data)
        try:
            os.replace(staging, destination)
            write_json_atomic(destination_manifest, record)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        finally:
            staging.unlink(missing_ok=True)


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/endcard-assets")

    @router.get("")
    async def list_assets(request: Request):
        require_local_admin(request)
        values = await asyncio.to_thread(available, output_dir())
        return {"assets": [{**value, "preview_url": f"/api/local/endcard-assets/{value['id']}"} for value in values]}

    @router.post("")
    async def upload(request: Request):
        async with admin_upload(request, endcard.MAX_ASSET_BYTES) as file:
            if (file.size or 0) > endcard.MAX_ASSET_BYTES:
                raise HTTPException(413, "End-card artwork can be up to 10 MB.")
            raw = bytearray()
            while chunk := await file.read(1024 * 1024):
                raw.extend(chunk)
                if len(raw) > endcard.MAX_ASSET_BYTES:
                    raise HTTPException(413, "End-card artwork can be up to 10 MB.")
            filename = file.filename

        def save():
            with library(output_dir()) as root:
                if len(endcard.assets(root)) >= endcard.MAX_ASSETS:
                    raise HTTPException(409, "Remove unused artwork before uploading another image.")
                with tempfile.NamedTemporaryFile(prefix=".upload-", dir=root, delete=False) as temporary:
                    path = Path(temporary.name)
                    temporary.write(raw)
                try:
                    return endcard.prepare_asset(path, filename, root)
                except endcard.EndCardError as error:
                    raise HTTPException(400, str(error)) from error
                finally:
                    path.unlink(missing_ok=True)

        value = await asyncio.to_thread(save)
        return {**value, "preview_url": f"/api/local/endcard-assets/{value['id']}"}

    @router.get("/{ident}")
    async def preview(ident: str, request: Request):
        require_local_admin(request)

        def read():
            with library(output_dir()) as root:
                if ident not in endcard.assets(root):
                    raise HTTPException(404, "Artwork not found")
                image, _ = endcard.asset_files(root, ident)
                return image.read_bytes()

        # Read while holding the library lease so deletion cannot race a
        # deferred FileResponse open. Normalized artwork is bounded to 10 MB.
        return Response(await asyncio.to_thread(read), media_type="image/png", headers={"Cache-Control": "private, no-store"})

    @router.delete("/{ident}")
    async def remove(ident: str, request: Request):
        require_local_admin(request)

        def delete():
            with library(output_dir()) as root:
                if ident not in endcard.assets(root):
                    raise HTTPException(404, "Artwork not found")
                workflows = Store(output_dir()).all("workflows", None)
                for workflow in workflows:
                    card = (workflow.get("clip_settings") or {}).get("endcard_settings")
                    if isinstance(card, dict) and card.get("asset_id") == ident:
                        raise HTTPException(409, "This artwork is used by an automation. Change its end card before deleting it.")
                image, manifest = endcard.asset_files(root, ident)
                manifest.unlink(missing_ok=True)
                image.unlink(missing_ok=True)

        await asyncio.to_thread(delete)
        return {"deleted": True}

    return router
