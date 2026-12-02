"""Validated, portable hook styling for local and worker renders."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class HookDesign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shape: Literal["pill", "box", "none"] = "pill"
    text_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    background_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    outline_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    outline_width: int = Field(default=0, ge=0, le=20)
    corner_radius: int = Field(default=24, ge=0, le=120)
    text_case: Literal["as_written", "uppercase"] = "as_written"


class GenerationHookStyle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    design: HookDesign
    font: Optional[Literal["montserrat", "anton", "serif"]] = None
    size: Literal["S", "M", "L"] = "M"
    position: Literal["auto", "top", "center", "bottom"] = "auto"
    style: Literal["pill", "classic", "dark", "yellow", "red", "outline", "outline_yellow"] = "pill"


def generation_config(raw):
    if raw in (None, "", "null"):
        return None
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("Invalid opening title design.")
    return GenerationHookStyle.model_validate_json(raw).model_dump()
