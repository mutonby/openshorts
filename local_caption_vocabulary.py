"""The owner's reusable caption corrections, stored alongside local settings."""

import json
import sqlite3

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from caption_vocabulary import MAX_RULES, RuleList, unique_rules
from local_store import Store, require_local_admin


_COLLECTION = "caption-vocabulary"
_KEY = "desktop"
_EMPTY = {"revision": 0, "automatic": True, "rules": []}


class UpdateVocabulary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=0, strict=True)
    automatic: bool = Field(strict=True)
    rules: RuleList

    @field_validator("rules")
    @classmethod
    def distinct_phrases(cls, rules):
        return unique_rules(rules)


def read(output_dir):
    store = Store(output_dir)
    try:
        return (store.get(_COLLECTION, _KEY) if store.path.exists() else None) or _EMPTY
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise HTTPException(503, "Could not load the local caption vocabulary.") from exc


def snapshot(output_dir):
    library = read(output_dir)
    if library["automatic"] and library["rules"]:
        return json.dumps(library["rules"], ensure_ascii=False, separators=(",", ":"))
    return None


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/caption-vocabulary")

    @router.get("")
    def get_vocabulary(request: Request):
        require_local_admin(request)
        return {**read(output_dir()), "limit": MAX_RULES}

    @router.put("")
    def put_vocabulary(body: dict, request: Request):
        require_local_admin(request)
        try:
            update = UpdateVocabulary.model_validate(body)
        except ValidationError as exc:
            error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
            location = error["loc"]
            row = f"Correction {location[1] + 1}. " if len(location) > 1 and isinstance(location[1], int) else ""
            message = error["msg"].removeprefix("Value error, ")
            raise HTTPException(422, row + message) from exc
        desired = update.model_dump()
        try:
            store = Store(output_dir())
            with store.transaction() as connection:
                current = Store.read(connection, _COLLECTION, _KEY) or _EMPTY
                if current == desired:
                    return {**current, "limit": MAX_RULES}
                if current["revision"] != update.revision:
                    raise HTTPException(409, "The saved vocabulary changed. Reload it before saving your edits.")
                desired["revision"] += 1
                Store.write(connection, _COLLECTION, _KEY, desired)
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise HTTPException(503, "Could not save the local caption vocabulary.") from exc
        return {**desired, "limit": MAX_RULES}

    return router
