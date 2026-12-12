"""Reusable Clip Generator settings and defaults for brand captions."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import endcard
import export_quality
import framing
import content_types
import moment_search
from composition import FOCUSES
from hook_design import GenerationHookStyle


_COLOR = re.compile(r"#[A-Fa-f0-9]{6}")


def caption_style(preset=None, accent=None):
    """Resolve a named ASS look using the caption editor's library."""
    if preset is None and accent is None:
        return None
    from subtitles import CAPTION_PRESETS

    if not isinstance(preset, str) or preset not in CAPTION_PRESETS:
        raise ValueError("Choose an available caption style.")
    style = dict(CAPTION_PRESETS[preset])
    if accent is not None:
        if not isinstance(accent, str) or not _COLOR.fullmatch(accent):
            raise ValueError("Choose a six-digit hex caption color.")
        style["highlight_color"] = accent.upper()
    return style


class RecipeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    output_format: Literal["vertical", "horizontal", "square"] = "vertical"
    export_resolution: str | None = None
    export_detail: bool = False
    framing_method: str = "auto"
    framing_focus: str = "auto"
    speaker_layout: Literal["auto", "split", "screencast", "none"] = "auto"
    target_clips: int | None = Field(default=None, ge=1, le=60)
    clip_min_seconds: int | None = Field(default=None, ge=5, le=595)
    clip_max_seconds: int | None = Field(default=None, ge=10, le=600)
    moment_brief: str = ""
    content_type: str = ""
    visual_discovery: bool = False
    viral_edit: bool = True
    sound_effects: bool = True

    @field_validator("moment_brief")
    @classmethod
    def normalize_brief(cls, value):
        return moment_search.normalize_query(value) or ""

    @field_validator("content_type")
    @classmethod
    def normalize_content_type(cls, value):
        return content_types.normalize(value)

    @model_validator(mode="after")
    def check_options(self):
        if self.export_resolution is not None and self.export_resolution not in export_quality.RESOLUTION_PRESETS:
            raise ValueError("Choose an available export resolution.")
        if self.framing_method not in framing.FRAMING_METHODS or self.framing_focus not in FOCUSES:
            raise ValueError("Choose an available framing option.")
        if (self.clip_min_seconds is not None and self.clip_max_seconds is not None
                and self.clip_max_seconds - self.clip_min_seconds < 5):
            raise ValueError("Set the maximum length at least five seconds above the minimum.")
        return self


class BrandSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    captions: bool = True
    caption_preset: str | None = None
    caption_accent: str | None = None
    auto_hook: bool = True
    hook_style: Literal["pill", "classic", "dark", "yellow", "red", "outline", "outline_yellow", "custom"] = "pill"
    hook_design: GenerationHookStyle | None = None
    intro_id: str | None = None
    end_card: dict | None = None
    color_filter: str = "original"

    @field_validator("end_card")
    @classmethod
    def check_end_card(cls, value):
        return endcard.generation_config(value, allow_asset=True)

    @model_validator(mode="after")
    def check_options(self):
        from media_library import ASSETS
        from video_looks import LOOKS

        style = caption_style(self.caption_preset, self.caption_accent)
        if self.caption_accent is not None:
            self.caption_accent = style["highlight_color"]
        if self.hook_style == "custom" and self.hook_design is None:
            raise ValueError("Choose an opening title design.")
        if self.intro_id is not None and self.intro_id not in ASSETS["intro"]:
            raise ValueError("Choose an available intro.")
        if self.color_filter not in LOOKS:
            raise ValueError("Choose an available visual look.")
        return self


BUILTIN_RECIPES = [
    {"id": "gameplay-highlights", "name": "Gameplay highlights", "revision": 1, "settings": RecipeSettings(
        framing_method="gameplay", clip_min_seconds=15, clip_max_seconds=45,
    ).model_dump()},
    {"id": "podcast-moments", "name": "Podcast moments", "revision": 1, "settings": RecipeSettings(
        framing_method="legacy", speaker_layout="split", clip_min_seconds=20, clip_max_seconds=60,
    ).model_dump()},
    {"id": "screen-recording", "name": "Screen recording", "revision": 1, "settings": RecipeSettings(
        framing_method="fit", clip_min_seconds=20, clip_max_seconds=60,
    ).model_dump()},
]
