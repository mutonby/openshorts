"""Versioned local recipes and brand kits for the Clip Generator."""

import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from creation_presets import BUILTIN_RECIPES, BrandSettings, RecipeSettings
from local_store import Store, require_local_admin


Kind = Literal["recipes", "brand-kits"]
_MODELS = {"recipes": RecipeSettings, "brand-kits": BrandSettings}
_COLLECTIONS = {"recipes": "clip-recipes", "brand-kits": "clip-brand-kits"}
MAX_VERSIONS = 50


class WritePreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=48)
    settings: dict


class RevisePreset(WritePreset):
    expected_revision: int = Field(ge=1)


def _latest(record):
    return {"id": record["id"], **record["versions"][-1]}


def _validated(kind, req, output_dir):
    name = " ".join(req.name.split())
    if not name:
        raise HTTPException(400, "Enter a preset name.")
    try:
        settings = _MODELS[kind].model_validate(req.settings).model_dump()
        if kind == "brand-kits" and (asset_id := (settings["end_card"] or {}).get("asset_id")):
            from local_endcard_assets import require_asset
            require_asset(output_dir, asset_id)
    except ValidationError as exc:
        message = exc.errors(include_url=False, include_context=False, include_input=False)[0]["msg"]
        raise HTTPException(422, message.removeprefix("Value error, ")) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return name, settings


def _save(kind, req, output_dir, preset_id=None):
    name, settings = _validated(kind, req, output_dir)
    collection = _COLLECTIONS[kind]
    store = Store(output_dir)
    with store.transaction() as connection:
        record = Store.read(connection, collection, preset_id) if preset_id else None
        if preset_id and record is None:
            raise HTTPException(404, "Preset not found.")
        latest = _latest(record) if record else None
        if latest and latest["revision"] != req.expected_revision:
            raise HTTPException(409, "This preset has a newer revision. Reload it before saving.")
        if latest and latest["name"] == name and latest["settings"] == settings:
            return latest
        rows = connection.execute("SELECT data FROM records WHERE collection=?", (collection,)).fetchall()
        for row in rows:
            other = _latest(Store.decode(row))
            if other["id"] != preset_id and other["name"].casefold() == name.casefold():
                raise HTTPException(409, "A saved preset already uses that name.")
        if record is None:
            record = {"id": str(uuid4()), "versions": []}
        revision = record["versions"][-1]["revision"] + 1 if record["versions"] else 1
        record["versions"].append({"name": name, "revision": revision,
                                   "saved_at": time.time(), "settings": settings})
        # The history keeps the newest versions; it no longer grows until
        # the record cap refuses every save.
        del record["versions"][:-MAX_VERSIONS]
        try:
            Store.write(connection, collection, record["id"], record)
        except ValueError as exc:
            raise HTTPException(409, "The preset history is too large. Save these settings as a new preset.") from exc
        return _latest(record)


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/creation-presets")

    @router.get("/{kind}")
    def list_presets(kind: Kind, request: Request):
        require_local_admin(request)
        return {"built_in": BUILTIN_RECIPES if kind == "recipes" else [],
                "saved": [_latest(row) for row in Store(output_dir()).all(_COLLECTIONS[kind], limit=None)]}

    @router.post("/{kind}", status_code=201)
    def create(kind: Kind, req: WritePreset, request: Request):
        require_local_admin(request)
        return _save(kind, req, output_dir())

    @router.put("/{kind}/{preset_id}")
    def revise(kind: Kind, preset_id: UUID, req: RevisePreset, request: Request):
        require_local_admin(request)
        return _save(kind, req, output_dir(), str(preset_id))

    @router.get("/{kind}/{preset_id}/versions")
    def versions(kind: Kind, preset_id: UUID, request: Request):
        require_local_admin(request)
        record = Store(output_dir()).get(_COLLECTIONS[kind], str(preset_id))
        if record is None:
            raise HTTPException(404, "Preset not found.")
        return {"id": record["id"], "versions": list(reversed(record["versions"]))}

    @router.delete("/{kind}/{preset_id}")
    def remove(kind: Kind, preset_id: UUID, request: Request):
        require_local_admin(request)
        store = Store(output_dir())
        with store.transaction() as connection:
            if Store.read(connection, _COLLECTIONS[kind], str(preset_id)) is None:
                raise HTTPException(404, "Preset not found.")
            connection.execute("DELETE FROM records WHERE collection=? AND id=?", (_COLLECTIONS[kind], str(preset_id)))
        return {"deleted": True}

    return router
