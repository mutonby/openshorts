"""Normalized source regions for a reusable two-panel clip layout."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(ge=0.04, le=1)
    height: float = Field(ge=0.04, le=1)

    @model_validator(mode="after")
    def inside_source(self):
        if self.x + self.width > 1.000001 or self.y + self.height > 1.000001:
            raise ValueError("Each region must fit inside the source frame.")
        return self


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: Literal[1] = 1
    top: Region
    bottom: Region
    top_share: float = Field(default=0.5, ge=0.25, le=0.72)
    gap: float = Field(default=0.08, ge=0, le=0.10)
    padding: float = Field(default=0.02, ge=0, le=0.08)
    background: str = Field(default="#111318", pattern=r"^#[0-9a-fA-F]{6}$")
    mask_top_in_bottom: bool = False
    safe_area: bool = False


BUILT_INS = (
    {"id": "game", "name": "Game + facecam", "layout": Layout(
        top=Region(x=0.01, y=0.01, width=0.24, height=0.23),
        bottom=Region(x=0, y=0, width=1, height=1), top_share=0.30, mask_top_in_bottom=True,
    ).model_dump()},
    {"id": "podcast", "name": "Two speakers", "layout": Layout(
        top=Region(x=0, y=0, width=0.50, height=1),
        bottom=Region(x=0.50, y=0, width=0.50, height=1),
    ).model_dump()},
)

# Shared with the preview guide. The lower margin follows the existing hook
# placement limit for portrait exports.
PORTRAIT_GUIDE = {"left": 0.06, "top": 0.08, "right": 0.14, "bottom": 0.20}


def _even(value):
    return int(value) // 2 * 2


def _crop(region, width, height):
    x = min(width - 2, _even(region.x * width))
    y = min(height - 2, _even(region.y * height))
    right = min(width, _even((region.x + region.width) * width))
    bottom = min(height, _even((region.y + region.height) * height))
    return max(2, right - x), max(2, bottom - y), x, y


def filtergraph(layout, source_size, output_size):
    """Build the same fit-and-stack graph for the preview still and the MP4."""
    source_w, source_h = map(_even, source_size)
    width, height = output_size
    if min(source_w, source_h, width, height) < 16 or width % 2 or height % 2:
        raise ValueError("This frame is too small or has incompatible dimensions for a two-panel layout.")

    pad = _even(layout.padding * min(width, height))
    safe = PORTRAIT_GUIDE if layout.safe_area and height > width else {}
    left = pad + 2 * math.ceil(safe.get("left", 0) * width / 2)
    right = pad + 2 * math.ceil(safe.get("right", 0) * width / 2)
    above = pad + 2 * math.ceil(safe.get("top", 0) * height / 2)
    below = pad + 2 * math.ceil(safe.get("bottom", 0) * height / 2)
    inner_w = width - left - right
    inner_h = height - above - below
    gap = _even(layout.gap * inner_h)
    panels_h = inner_h - gap
    top_h = _even(panels_h * layout.top_share)
    bottom_h = panels_h - top_h
    color = "0x" + layout.background[1:]
    filters = ["[0:v]split=2[top_src][bottom_src]"]
    top_crop = _crop(layout.top, source_w, source_h)

    for name, region, panel_h in (("top", layout.top, top_h), ("bottom", layout.bottom, bottom_h)):
        crop_w, crop_h, x, y = top_crop if name == "top" else _crop(region, source_w, source_h)
        scale = min(inner_w / crop_w, panel_h / crop_h)
        fit_w = max(2, min(inner_w, _even(round(crop_w * scale))))
        fit_h = max(2, min(panel_h, _even(round(crop_h * scale))))
        pad_x = _even((inner_w - fit_w) / 2)
        # Keep both visible pictures next to the caption gap even when one
        # panel is much taller than its fitted source region.
        pad_y = panel_h - fit_h if name == "top" else 0
        leading_gap = gap if name == "bottom" else 0
        mask = ""
        if name == "bottom" and layout.mask_top_in_bottom:
            mask_w, mask_h, mask_x, mask_y = top_crop
            mask = f"drawbox=x={mask_x}:y={mask_y}:w={mask_w}:h={mask_h}:color={color}:t=fill,"
        filters.append(
            f"[{name}_src]{mask}crop={crop_w}:{crop_h}:{x}:{y},scale={fit_w}:{fit_h}:flags=lanczos,setsar=1,"
            f"pad={inner_w}:{panel_h + leading_gap}:{pad_x}:{pad_y + leading_gap}:color={color}[{name}]")

    filters.append(f"[top][bottom]vstack=inputs=2,pad={width}:{height}:{left}:{above}:color={color},setsar=1[v]")
    seam = (above + top_h + gap / 2) / height
    return ";".join(filters), {"seam": seam, "caption_y": seam}
