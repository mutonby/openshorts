"""Paid-campaign exports: the sponsor's watermark over the footage, the
sponsor's ending after it, and proof in the rendered file that both are there.

The sponsor's files are never drawn, trimmed or re-timed. The ending is fitted
to the clip's canvas (scaled, with bars when its shape differs) and re-encoded
because two videos cannot be joined otherwise; ``verify`` then compares the
export with the original file from its first frame to its last, and its sound.

A campaign export is an ``endcard_`` derivative (endcard.py): every editor path
walks back to the clip body under it and puts it on again after an edit.
Nothing here can approve a clip: what a machine cannot establish (where the
footage comes from, the bio link, the audience) is listed for a person.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import content_types
from endcard import EndCardError, _probe
from ffmpeg_utils import METADATA_SCRUB, QUALITY_FAST, video_encode_args

OPTION = "CLIP_CAMPAIGN_JSON"
RIGHTS_OPTION = "CLIP_SOURCE_RIGHTS"
ASSET_ID = r"[a-f0-9]{32}"
KINDS = {"watermark": "png", "ending": "mp4"}
MAX_BYTES = {"watermark": 10 * 1024 ** 2, "ending": 300 * 1024 ** 2}
MAX_ENDING_SECONDS = 120.0
MAX_ASSETS = 40
PLATFORMS = ("tiktok", "instagram", "facebook", "youtube")
RIGHTS = {
    "owned": "My own footage",
    "licensed": "Licensed footage",
    "campaign": "Supplied by the campaign",
    "permission": "Permission from the creator",
    "unknown": "Not sure",
}
# (x, y) of the mark's centre line inside the safe area. Platform buttons cover
# the bottom fifth and the right edge of the lower half.
POSITIONS = {
    "top-left": (0.0, 0.0), "top-center": (0.5, 0.0), "top-right": (1.0, 0.0),
    "middle-left": (0.0, 0.5), "center": (0.5, 0.5), "middle-right": (1.0, 0.5),
    "bottom-left": (0.0, 1.0), "bottom-center": (0.5, 1.0), "bottom-right": (1.0, 1.0),
}
SAFE_X = 0.04
SAFE_TOP, SAFE_BOTTOM = 0.06, 0.78
# The sample watermark and ending used to try the campaign screens ("SAMPLE
# MARK", "SAMPLE ENDING (test file)"): recognised whatever they are called, so
# they can never pass for a sponsor's files.
KNOWN_TEST_DIGESTS = {
    "7d7e71da38c4d31435fa24ec22d91bc6fdff117236560c9b6a6b6e585d45ba39",
    "c9b4e964198525a2cf8b87b42a5ffbe703fdff7a144dba0c4935bd0c1a8a9f05",
}
_TEST_NAME = re.compile(r"(?<![a-z])(sample|test|placeholder|dummy|mock)(?![a-z])", re.IGNORECASE)


def is_test_asset(record):
    """A stored file that is for trying things out, not a sponsor's file."""
    return bool(record.get("test")) or record.get("sha256") in KNOWN_TEST_DIGESTS


class CampaignError(EndCardError):
    pass


def _line(value, limit):
    return " ".join(value.split())[:limit]


class Watermark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str | None = Field(default=None, pattern=f"^{ASSET_ID}$")
    position: Literal[tuple(POSITIONS)] = "top-right"
    width_share: float = Field(default=0.28, ge=0.08, le=0.8)
    opacity: float = Field(default=1.0, ge=0.3, le=1.0)


class Ending(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str | None = Field(default=None, pattern=f"^{ASSET_ID}$")


class CampaignSettings(BaseModel):
    """One campaign's rules. Free text is for people; it never reaches a prompt,
    a filter graph or a path."""
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    description: str = Field(default="", max_length=600)
    content_type: str = "gaming"
    output_format: Literal["vertical", "square", "horizontal"] = "vertical"
    min_seconds: int | None = Field(default=None, ge=5, le=595)
    max_seconds: int | None = Field(default=None, ge=10, le=600)
    watermark: Watermark | None = None
    ending: Ending | None = None
    burn_captions: bool = True
    require_audio: bool = True
    required_text: list[str] = Field(default_factory=list, max_length=10)
    hashtags: list[str] = Field(default_factory=list, max_length=20)
    disclosure: str = Field(default="#ad", max_length=60)
    platforms: list[Literal[PLATFORMS]] = Field(default_factory=lambda: list(PLATFORMS), min_length=1, max_length=4)
    footage_rule: str = Field(default="", max_length=300)
    manual_checks: list[str] = Field(default_factory=list, max_length=20)
    # A rehearsal with test files: every export is checked as "not for posting".
    test_run: bool = False

    @field_validator("content_type")
    @classmethod
    def known_type(cls, value):
        return content_types.normalize(value)

    @field_validator("required_text", "manual_checks")
    @classmethod
    def tidy(cls, values):
        return list(dict.fromkeys(line for value in values if (line := _line(value, 200))))

    @field_validator("hashtags")
    @classmethod
    def tags(cls, values):
        found = [re.sub(r"[^\w]", "", value, flags=re.UNICODE)[:60] for value in values]
        return list({value.casefold(): f"#{value}" for value in reversed(found) if value}.values())[::-1]

    @field_validator("disclosure", "footage_rule", "description")
    @classmethod
    def one_line(cls, value):
        return " ".join(value.split())

    @model_validator(mode="after")
    def band(self):
        if self.min_seconds and self.max_seconds and self.max_seconds - self.min_seconds < 5:
            raise ValueError("Set the maximum length at least five seconds above the minimum.")
        return self


# What the campaign asks for, without its files: those are the sponsor's and
# are uploaded by whoever was given them.
TEMPLATES = [{"id": "autofeed-gta6", "name": "AutoFeed × GTA 6", "revision": 1, "settings": CampaignSettings(
    description="GTA 6 clips with the official AutoFeed watermark, followed by the complete AutoFeed ending.",
    content_type="gaming", min_seconds=15, max_seconds=30,
    watermark=Watermark(), ending=Ending(),
    required_text=["autofeed.ai"], hashtags=["gta6"], disclosure="#ad",
    footage_rule="This is genuine GTA 6 footage, not GTA V, GTA Online, a mod, fan-made footage or a concept trailer.",
    manual_checks=[
        "The official AutoFeed website link is in the bio of the account that posts this.",
        "About 40–50% of this account's audience is in the US, UK, Canada and Australia.",
        "The post is public and stays up until the views are verified.",
    ]).model_dump()}]


def missing_assets(settings):
    """Which of the campaign's own files still have to be uploaded."""
    return [kind for kind in KINDS if settings.get(kind) and not settings[kind].get("asset_id")]


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def asset_paths(root, ident):
    if not isinstance(ident, str) or not re.fullmatch(ASSET_ID, ident):
        raise CampaignError("Invalid campaign file.")
    return Path(root, f"{ident}.json"), {kind: Path(root, f"{ident}.{ext}") for kind, ext in KINDS.items()}


def read_asset(root, ident, kind=None):
    """The stored record and file, or a CampaignError."""
    manifest, files = asset_paths(root, ident)
    try:
        record = json.loads(manifest.read_text())
        path = files[record["kind"]]
        if (kind and record["kind"] != kind) or path.is_symlink() or not path.is_file():
            raise ValueError
        return record, path
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CampaignError("A campaign file is missing. Upload it again.") from exc


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def store_asset(raw_path, filename, kind, root, *, test=False):
    """Check an uploaded file and keep it. The ending is kept byte for byte.
    ``test``: the uploader says it is a test file; a name that says so
    (sample, test, placeholder..) or a known sample file is one too."""
    if kind not in KINDS:
        raise CampaignError("Choose a watermark or an ending.")
    ident = uuid.uuid4().hex
    manifest, files = asset_paths(root, ident)
    target = files[kind]
    record = {"id": ident, "kind": kind, "name": Path((filename or kind).replace("\\", "/")).name.strip()[:120] or kind}
    if kind == "watermark":
        from PIL import Image
        try:
            with Image.open(raw_path) as image:
                if image.format not in ("PNG", "WEBP") or image.width * image.height > 16_000_000:
                    raise CampaignError("The watermark must be a PNG or WebP image under 16 megapixels.")
                if getattr(image, "n_frames", 1) > 1:
                    raise CampaignError("Animated watermarks are not supported.")
                picture = image.convert("RGBA")
                if picture.getextrema()[3][1] == 0:
                    raise CampaignError("This watermark is completely transparent.")
                record.update(width=image.width, height=image.height,
                              transparent=picture.getextrema()[3][0] < 255)
                picture.save(target, format="PNG")
        except CampaignError:
            raise
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise CampaignError("The watermark could not be opened.") from exc
    else:
        try:
            width, height, seconds, fps, has_audio, _overlap, _start = _probe(raw_path)
        except EndCardError as exc:
            raise CampaignError("The ending could not be read as a video.") from exc
        if not 0.5 <= seconds <= MAX_ENDING_SECONDS:
            raise CampaignError(f"The ending must last between half a second and {MAX_ENDING_SECONDS:.0f} seconds.")
        record.update(width=width, height=height, duration=round(seconds, 3), fps=round(float(fps), 3), audio=has_audio)
        shutil.copyfile(raw_path, target)
    record["sha256"] = digest(target)
    record["test"] = bool(test or _TEST_NAME.search(record["name"]) or record["sha256"] in KNOWN_TEST_DIGESTS)
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, manifest)
    return record


def retain(source, target):
    """Give a job its own name for a file nobody rewrites: a hard link when
    both are on one disk, a copy otherwise."""
    target = Path(target)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def copy_files(spec, source_dir, job_dir):
    """The campaign files of one job for another made from it."""
    for record in (spec or {}).get("files", {}).values():
        retain(_file(source_dir, record), Path(job_dir, record["file"]))


def snapshot(root, job_dir, settings, *, preset_id, name):
    """Copy a campaign's files into a job and return the job's own spec, so a
    later change to the preset cannot alter a job in flight."""
    settings = CampaignSettings.model_validate(settings).model_dump()
    needed = missing_assets(settings)
    if needed:
        raise CampaignError("Upload the campaign's " + " and ".join(needed) + " before generating.")
    records = {}
    for kind in KINDS:
        if settings.get(kind):
            records[kind] = read_asset(root, settings[kind]["asset_id"], kind)
    tests = [kind for kind, (record, _path) in records.items() if is_test_asset(record)]
    if tests and not settings.get("test_run"):
        raise CampaignError("This campaign uses a test " + " and a test ".join(tests) + ". Upload the sponsor's "
                            "files, or mark the campaign as a test run (its clips are then never ready to post).")
    files = {}
    for kind, (record, path) in records.items():
        local = f".campaign_{record['id']}.{KINDS[kind]}"
        retain(path, Path(job_dir, local))
        files[kind] = {**record, "file": local, "test": is_test_asset(record)}
    return {"id": str(preset_id)[:64], "name": _line(str(name), 80), "settings": settings, "files": files}


def parse(raw):
    """A job's campaign spec from its option, or None. It may come back from
    disk, so it is validated like anything a user sends."""
    if not raw:
        return None
    try:
        spec = json.loads(raw) if isinstance(raw, str) else raw
        settings = CampaignSettings.model_validate(spec["settings"]).model_dump()
        files = {}
        for kind, record in spec["files"].items():
            if (kind not in KINDS or not re.fullmatch(ASSET_ID, record["id"])
                    or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
                raise ValueError
            files[kind] = {"id": record["id"], "file": f".campaign_{record['id']}.{KINDS[kind]}",
                           "name": _line(str(record.get("name") or kind), 120), "sha256": record["sha256"],
                           "test": record.get("test") is True or record["sha256"] in KNOWN_TEST_DIGESTS}
            if kind == "ending":
                seconds = float(record["duration"])
                if not 0.5 <= seconds <= MAX_ENDING_SECONDS:
                    raise ValueError
                files[kind]["duration"] = seconds
        if any(settings.get(kind) and kind not in files for kind in KINDS):
            raise ValueError
        return {"id": _line(str(spec.get("id") or ""), 64), "name": _line(str(spec.get("name") or "Campaign"), 80),
                "settings": settings, "files": files}
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CampaignError("The campaign settings of this job could not be read.") from exc


def layer(spec):
    """The clip's ``endcard`` value for a campaign: what endcard.append puts
    on, with the seconds it adds. None when the campaign adds no picture."""
    if not spec or not spec["files"]:
        return None
    return {"campaign": spec, "duration": spec["files"].get("ending", {}).get("duration", 0)}


def is_layer(config):
    return isinstance(config, dict) and isinstance(config.get("campaign"), dict)


def _file(directory, record):
    """The job's copy of a campaign file. An editor renders in a staging
    directory inside the job, so its parent is looked at too."""
    for place in (Path(directory), Path(directory).parent):
        path = place / record["file"]
        if path.is_file() and not path.is_symlink():
            return path
    raise CampaignError("A campaign file is missing from this project.")


# --------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------

def mark_box(width, height, mark_w, mark_h, settings):
    """(x, y, w, h) of the watermark on the canvas, whole and even."""
    w = max(2, round(width * settings["width_share"] / 2) * 2)
    h = max(2, round(w * mark_h / mark_w / 2) * 2)
    room = round(height * (SAFE_BOTTOM - SAFE_TOP))
    if h > room:
        w, h = max(2, round(w * room / h / 2) * 2), room // 2 * 2
    fx, fy = POSITIONS[settings["position"]]
    left, right = round(width * SAFE_X), round(width * (1 - SAFE_X)) - w
    top, bottom = round(height * SAFE_TOP), round(height * SAFE_BOTTOM) - h
    return round(left + (right - left) * fx), round(top + (bottom - top) * fy), w, h


AUDIO_FORMAT = "aformat=sample_rates=48000:channel_layouts=stereo"


def compose(spec, directory, *, width, height, seconds, fps, body_video, body_sound, index, prefix=""):
    """The campaign layer as filter graph parts, shared by ``append`` and the
    single-pass render (single_pass.py), so both put the same mark at the same
    place and join the same ending the same way.

    ``body_video``: a chain that ends where the clip's picture is (``[0:v:0]``
    or a label); ``body_sound``: a chain that yields exactly ``seconds`` of the
    clip's sound. ``index``: the ffmpeg input number the campaign's first file
    gets. ``prefix`` keeps the labels apart inside a larger graph. Returns
    (inputs, filters, video label, sound label, total seconds)."""
    p = prefix
    inputs, filters = [], [f"{body_video}setpts=PTS-STARTPTS,setsar=1,format=yuv420p[{p}clip]"]
    picture = f"{p}clip"
    if "watermark" in spec["files"]:
        from PIL import Image
        settings = spec["settings"]["watermark"]
        path = _file(directory, spec["files"]["watermark"])
        with Image.open(path) as image:
            x, y, w, h = mark_box(width, height, *image.size, settings)
        inputs += ["-i", str(path)]
        filters += [f"[{index}:v:0]format=rgba,scale={w}:{h}:flags=lanczos,colorchannelmixer=aa={settings['opacity']:.3f}[{p}mark]",
                    f"[{p}clip][{p}mark]overlay={x}:{y}:eof_action=repeat,format=yuv420p[{p}marked]"]
        index, picture = index + 1, f"{p}marked"
    total = seconds
    if "ending" in spec["files"]:
        path = _file(directory, spec["files"]["ending"])
        _w, _h, length, _fps, ending_audio, ending_overlap, ending_start = _probe(path)
        inputs += ["-i", str(path)]
        filters += [f"[{index}:v:0]setpts=PTS-STARTPTS,scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={fps},format=yuv420p,"
                    f"tpad=stop_mode=clone:stop_duration=1,trim=duration={length:.6f}[{p}ending]",
                    f"[{picture}]fps={fps},trim=duration={seconds:.6f}[{p}first]",
                    f"[{p}first][{p}ending]concat=n=2:v=1:a=0[{p}video]",
                    f"{body_sound}[{p}sound1]",
                    (f"[{index}:a:0]atrim=start={ending_start:.6f},asetpts=PTS-({ending_start:.6f})/TB,"
                     f"aresample=async=1:first_pts=0,{AUDIO_FORMAT},apad,atrim=duration={length:.6f}"
                     if ending_audio and ending_overlap else f"anullsrc=r=48000:cl=stereo:d={length:.6f}") + f"[{p}sound2]",
                    f"[{p}sound1][{p}sound2]concat=n=2:v=0:a=1[{p}sound]"]
        picture, total = f"{p}video", seconds + length
    else:
        filters.append(f"{body_sound}[{p}sound]")
    return inputs, filters, picture, f"{p}sound", total


def append(body, config):
    """Write the campaign export of ``body`` next to it; ``body`` is kept."""
    spec = parse(config["campaign"])
    body = Path(body)
    width, height, seconds, fps, has_audio, audio_overlap, start = _probe(body)
    body_sound = (f"[0:a:0]atrim=start={start:.6f}:end={start + seconds:.6f},asetpts=PTS-({start:.6f})/TB,"
                  f"aresample=async=1:first_pts=0,{AUDIO_FORMAT},apad,atrim=duration={seconds:.6f}"
                  if has_audio and audio_overlap else f"anullsrc=r=48000:cl=stereo:d={seconds:.6f}")
    inputs, filters, picture, sound, total = compose(
        spec, body.parent, width=width, height=height, seconds=seconds, fps=fps,
        body_video="[0:v:0]", body_sound=body_sound, index=1)
    target = body.with_name(f"endcard_{uuid.uuid4().hex[:8]}_{body.name}")
    try:
        with tempfile.TemporaryDirectory(prefix="temp_endcard_", dir=body.parent) as name:
            output = Path(name) / "result.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "1",
                "-protocol_whitelist", "file,pipe", "-i", str(body), *inputs,
                "-filter_complex", ";".join(filters), "-map", f"[{picture}]", "-map", f"[{sound}]",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", *video_encode_args(QUALITY_FAST),
                *METADATA_SCRUB, "-movflags", "+faststart", str(output),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600 + 20 * total)
            os.replace(output, target)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = (getattr(exc, "stderr", None) or b"").decode(errors="replace").strip()[-300:]
        print(f"   ⚠️ Campaign render failed: {detail or type(exc).__name__}")
        raise CampaignError("The campaign export could not be rendered.") from exc
    return target


# --------------------------------------------------------------------------
# Caption
# --------------------------------------------------------------------------

def _has(text, item):
    """Whole-item match: "#ad" is not inside "#adventure"."""
    return bool(re.search(rf"(?<![\w#@.]){re.escape(item)}(?![\w])", text, re.IGNORECASE))


def caption(text, settings, *, keep_lines=False):
    """``text`` with everything the campaign requires, each thing once.
    ``keep_lines``: the user's own line breaks stay (a post they wrote)."""
    text = str(text or "").strip() if keep_lines else " ".join(str(text or "").split())
    extra = [item for item in (*settings["required_text"], settings["disclosure"], *settings["hashtags"])
             if item and not _has(text, item)]
    return (text + ("\n\n" if text and extra else "") + " ".join(extra)).strip()


def for_posting(spec, platforms, text):
    """The caption a campaign clip is posted with, or a CampaignError saying
    why it cannot be posted: an export made with test files or in a test run
    is never posted, nor to a platform the campaign does not list. What the
    campaign requires in the caption is put back if the text left it out."""
    spec = parse(spec)
    if spec is None:
        return text
    settings = spec["settings"]
    tests = [kind for kind, record in spec["files"].items() if record.get("test")]
    if settings.get("test_run") or tests:
        raise CampaignError("This clip was made with test files for the campaign: it is not for posting. "
                            "Upload the sponsor's files and generate it again.")
    others = [name for name in platforms or () if name not in settings["platforms"]]
    if others:
        raise CampaignError("This campaign is not for " + ", ".join(sorted(others)) + ". It allows "
                            + ", ".join(settings["platforms"]) + ".")
    return caption(text, settings, keep_lines=True)


_NAMES_GTA6 = re.compile(r"gta\s*(6|vi)\b|grand\s+theft\s+auto\s+(6|vi)\b", re.IGNORECASE)


def caption_checks(text, settings):
    return [{"id": f"caption:{item}", "label": f"The caption includes {item}",
             "status": "pass" if _has(text, item) else "fail", "detail": ""}
            for item in dict.fromkeys((*settings["required_text"], settings["disclosure"], *settings["hashtags"])) if item]


# --------------------------------------------------------------------------
# Verify the rendered file
# --------------------------------------------------------------------------

def _frames(path, rate, vf, size, *, start=0.0, length=None):
    """(n, h, w, 3) uint8 frames of [start, start + length] at ``rate`` fps."""
    import numpy as np
    w, h = size
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.4f}",
               *(["-t", f"{length:.4f}"] if length else []), "-i", str(path), "-an",
               "-vf", ",".join(part for part in (f"fps={rate}:round=down" if rate else "", vf) if part),
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=300)
    n = len(run.stdout) // (w * h * 3)
    return np.frombuffer(run.stdout[:n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3).astype("float32")


def _sound(path, start=0.0, length=None):
    import numpy as np
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.4f}",
                          *(["-t", f"{length:.4f}"] if length else []), "-i", str(path), "-vn", "-ac", "1",
                          "-ar", "8000", "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
    return np.frombuffer(run.stdout[:len(run.stdout) // 2 * 2], dtype="<i2").astype("float32")


def _same_sound(ours, theirs):
    """0..1: how much two recordings are one, up to a 50 ms shift. The wave
    itself, not its loudness: a replaced sound can be just as loud."""
    import numpy as np
    a, b = ours - ours.mean(), theirs - theirs.mean()
    power = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    if not power:
        return 0.0
    size = 2 ** (2 * len(a) - 1).bit_length()
    product = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    reach = 400
    return float(max(product[:reach].max(), product[-reach:].max())) / power


def _check(ident, label, good, detail="", *, otherwise="fail"):
    return {"id": ident, "label": label, "status": "pass" if good else otherwise, "detail": detail}


def _watermark_check(export, body, spec, width, height, seconds):
    import numpy as np
    from PIL import Image

    settings = spec["settings"]["watermark"]
    path = _file(Path(body).parent, spec["files"]["watermark"])
    with Image.open(path) as image:
        x, y, w, h = mark_box(width, height, *image.size, settings)
        mark = np.asarray(image.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)).astype("float32")
    alpha = mark[..., 3:] / 255.0 * settings["opacity"]
    region = f"crop={w}:{h}:{x}:{y}"
    plain = _frames(body, 1, region, (w, h))
    shown = _frames(export, 1, region, (w, h), length=seconds)
    n = min(len(plain), len(shown))
    if not n:
        return _check("watermark", "The watermark is visible for the whole clip", False, "The export could not be read.")
    # How much of the change the mark should make is really there: 1 = all of it.
    present, faint = 0, 0
    for before, after in zip(plain[:n], shown[:n]):
        change = alpha * (mark[..., :3] - before)
        power = float((change ** 2).sum())
        share = float(((after - before) * change).sum()) / power if power > 1e-3 else 0.0
        present += 0.75 <= share <= 1.25
        faint += math.sqrt(power / max(1.0, float(alpha.sum()) * 3)) < 18
    detail = f"Present in {present} of {n} frames checked, one per second."
    if present == n and faint > n * 0.25:
        return _check("watermark", "The watermark is visible for the whole clip", False,
                      detail + f" In {faint} of them it blends into the picture: look at it before posting.", otherwise="warn")
    return _check("watermark", "The watermark is visible for the whole clip", present == n, detail)


def _ending_checks(export, body, spec, width, height, seconds, export_seconds):
    import numpy as np

    record = spec["files"]["ending"]
    path = _file(Path(body).parent, record)
    length = _probe(path)[2]
    checks = [_check("ending_original", "The ending is the file that was uploaded", digest(path) == record["sha256"],
                     record["name"])]
    small = (90, max(2, round(90 * height / width / 2) * 2))
    fit = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
           f"scale={small[0]}:{small[1]}:flags=area")
    original = _frames(path, 4, fit, small)
    exported = _frames(export, 4, f"scale={small[0]}:{small[1]}:flags=area", small, start=seconds)
    n = min(len(original), len(exported))
    # Each original frame against the export at the same instant, one sample
    # of slack: at a cut the two frame rates round to different sides.
    matched = 0
    for i in range(len(original)):
        near = [float(np.abs(original[i] - exported[j]).mean()) for j in (i - 1, i, i + 1) if 0 <= j < len(exported)]
        matched += bool(near) and min(near) <= 10
    whole = n > 0 and abs(len(original) - len(exported)) <= 1 and abs(export_seconds - seconds - length) <= 0.12
    checks.append(_check("ending_complete", "The ending is complete and in order",
                         whole and matched >= len(original) * 0.97,
                         f"{matched} of {len(original)} frames match. {export_seconds - seconds:.2f}s of {length:.2f}s."))
    last = _frames(body, None, f"scale={small[0]}:{small[1]}:flags=area", small, start=max(0, seconds - 0.12))
    before = _frames(export, None, f"scale={small[0]}:{small[1]}:flags=area", small, start=max(0, seconds - 0.12), length=0.06)
    joined = (n > 0 and len(last) and len(before) and float(np.abs(original[0] - exported[0]).mean()) <= 10
              and float(np.median(np.abs(last[0] - before[0]))) <= 14)
    checks.append(_check("ending_position", "The ending starts right after the clip", bool(joined)))
    ours, theirs = _sound(export, seconds), _sound(path)
    if len(theirs) and float(np.abs(theirs).max()) > 30:
        m = min(len(ours), len(theirs))
        alike = _same_sound(ours[:m], theirs[:m])
        checks.append(_check("ending_audio", "The ending keeps its original sound",
                             alike >= 0.9 and m >= len(theirs) * 0.98))
    return checks


def verify(export, body, spec, text, *, rights=None):
    """Every requirement of the campaign as a row: pass, warn, fail, or
    ``manual`` for what only a person can establish."""
    spec = parse(spec)
    settings = spec["settings"]
    width, height, seconds, *_rest = _probe(body)
    export_seconds = _probe(export)[2]
    checks = []
    for part in (lambda: [_watermark_check(export, body, spec, width, height, seconds)] if "watermark" in spec["files"] else [],
                 lambda: (_ending_checks(export, body, spec, width, height, seconds, export_seconds)
                          if "ending" in spec["files"] else [])):
        try:
            checks += part()
        except (OSError, ValueError, subprocess.SubprocessError, EndCardError) as exc:
            checks.append(_check("campaign", "The campaign's files were checked in the export", False, type(exc).__name__))
    low, high = settings["min_seconds"], settings["max_seconds"]
    if low or high:
        checks.append(_check("campaign_length", "The footage has the length the campaign asks for",
                             (not low or seconds >= low - 0.1) and (not high or seconds <= high + 0.1),
                             f"{seconds:.1f}s before the ending"))
    tests = [kind for kind, record in spec["files"].items() if record.get("test")]
    if settings.get("test_run") or tests:
        checks.insert(0, _check("test_assets", "Made with the sponsor's own files, ready to post", False,
                                ("A test run" if settings.get("test_run") else "Test files") +
                                (f" ({', '.join(tests)})" if tests else "") + ": not for posting."))
    checks += caption_checks(text, settings)
    if settings["footage_rule"]:
        detail = "Software cannot prove where footage comes from. Check the source."
        if _NAMES_GTA6.search(text or ""):
            detail += (" This caption says GTA 6: posting GTA V, GTA Online or modded footage with it "
                       "misrepresents the game.")
        checks.append({"id": "footage", "label": settings["footage_rule"], "status": "manual", "detail": detail})
    if rights in (None, "", "unknown"):
        checks.append({"id": "rights", "label": "You have the right to use this footage commercially", "status": "manual",
                       "detail": "A public link is not permission. No rights were stated for this source."})
    checks += [{"id": f"manual:{i}", "label": line, "status": "manual", "detail": ""}
               for i, line in enumerate(settings["manual_checks"])]
    return checks
