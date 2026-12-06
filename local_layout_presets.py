"""Named layout presets shared by projects on a self-hosted installation."""

import uuid

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from local_store import Store, require_local_admin
from portable_layout import BUILT_INS, Layout, PORTRAIT_GUIDE


COLLECTION = "layout-presets"
MAX_PRESETS = 50


class NewPreset(BaseModel):
    name: str = Field(min_length=1, max_length=48)
    layout: Layout


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/layout-presets")

    @router.get("")
    def presets(request: Request):
        require_local_admin(request)
        return {"built_in": BUILT_INS, "saved": Store(output_dir()).all(COLLECTION, MAX_PRESETS),
                "guide": PORTRAIT_GUIDE}

    @router.post("", status_code=201)
    def save(req: NewPreset, request: Request):
        require_local_admin(request)
        name = " ".join(req.name.split())
        if not name:
            raise HTTPException(400, "Enter a name for the preset.")
        store = Store(output_dir())
        with store.transaction() as connection:
            names = connection.execute("SELECT data FROM records WHERE collection=?", (COLLECTION,)).fetchall()
            if len(names) >= MAX_PRESETS:
                raise HTTPException(409, "Remove a saved preset before adding another.")
            if any(Store.decode(row)["name"].casefold() == name.casefold() for row in names):
                raise HTTPException(409, "A saved preset already uses that name.")
            preset = {"id": str(uuid.uuid4()), "name": name, "layout": req.layout.model_dump()}
            return store.write(connection, COLLECTION, preset["id"], preset)

    @router.delete("/{preset_id}", status_code=204)
    def delete(preset_id: uuid.UUID, request: Request):
        require_local_admin(request)
        Store(output_dir()).delete(COLLECTION, str(preset_id))
        return Response(status_code=204)

    return router
