"""Original, offline media for the clip editor and opening bumpers."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Lock
import uuid
import wave

from ffmpeg_utils import METADATA_SCRUB, QUALITY_FAST, video_encode_args


LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
SOURCE_URL = "https://github.com/mutonby/openshorts"
ATTRIBUTION = {"provider": "OpenShorts", "creator": "OpenShorts contributors", "source_url": SOURCE_URL,
               "license": "CC0-1.0", "license_url": LICENSE_URL}
_FONT = Path(__file__).with_name("fonts") / "Montserrat-ExtraBold.ttf"
_INTRO = re.compile(r"intro_[a-f0-9]{8}_(.+\.mp4)")
_RATE = 48000
_FPS = 24
_SIZE = (360, 640)
_CACHE_VERSION = "1"
_generation_lock = Lock()


class MediaLibraryError(ValueError):
    pass


@dataclass(frozen=True)
class Asset:
    name: str
    description: str
    duration: float


ASSETS = {
    "music": {
        "night-transit": Asset("Night Transit", "Mellow synth chords and quiet percussion", 20),
        "morning-glass": Asset("Morning Glass", "Light plucked keys and a warm bass line", 24),
        "drive-lines": Asset("Drive Lines", "A brighter rhythmic synth bed", 16),
    },
    "loop": {
        "glass-orbits": Asset("Glass Orbits", "Soft rings drift through a teal field", 6),
        "grid-current": Asset("Grid Current", "An indigo grid with moving markers", 6),
        "copper-ribbons": Asset("Copper Ribbons", "Warm ribbons roll across the frame", 6),
    },
    "intro": {
        "wait-what": Asset("Wait, What?", "A double-take with animated eyes", 1.5),
        "roll-that": Asset("Roll That", "A bright motion card for a replay", 2),
        "one-second": Asset("One Second", "A short countdown reaction", 2.5),
    },
}


def item(kind, ident):
    asset = ASSETS.get(kind, {}).get(ident) if isinstance(ident, str) else None
    if asset is None:
        raise MediaLibraryError("This library item is unavailable.")
    return asset


def catalog():
    return [
        {"id": ident, "kind": kind, "name": entry.name, "description": entry.description,
         "duration": entry.duration, "preview_url": f"/api/media-library/{kind}/{ident}/preview",
         "attribution": dict(ATTRIBUTION)}
        for kind, assets in ASSETS.items() for ident, entry in assets.items()
    ]


def intro_duration(ident):
    return 0 if ident is None else item("intro", ident).duration


def intro_body_name(filename):
    match = _INTRO.fullmatch(filename)
    return match.group(1) if match else filename


# Four original chords, a short arpeggio and restrained drums for each bed.
_SCORES = {
    "night-transit": ([(57, 60, 64, 67), (53, 57, 60, 64), (52, 55, 59, 62), (55, 59, 62, 65)], 2, 0.18),
    "morning-glass": ([(60, 64, 67, 71), (57, 60, 64, 67), (53, 57, 60, 64), (55, 59, 62, 64)], 3, 0.08),
    "drive-lines": ([(50, 53, 57, 60), (46, 50, 53, 57), (53, 57, 60, 64), (48, 52, 55, 58)], 4, 0.28),
}


def _make_music(ident, duration, target):
    import numpy as np

    chords, arpeggio, drum = _SCORES[ident]
    beat = duration / 32
    signal = np.zeros((round(duration * _RATE), 2), dtype="float32")
    rng = np.random.default_rng(17)

    def mix(when, seconds, gain, pan, *, note=None, mode="key"):
        offset = round(when * _RATE)
        count = min(len(signal) - offset, round(seconds * _RATE))
        if count <= 0:
            return
        time = np.arange(count, dtype="float32") / _RATE
        attack = np.minimum(time / 0.008, 1)
        release = np.minimum((seconds - time) / 0.035, 1)
        if mode == "kick":
            wave_data = np.sin(math.tau * (44 * time + 2.8 * (1 - np.exp(-38 * time)))) * np.exp(-23 * time)
        elif mode == "hat":
            white = rng.normal(0, 0.4, count)
            wave_data = np.diff(white, prepend=0) * np.exp(-42 * time)
        else:
            phase = math.tau * 440 * 2 ** ((note - 69) / 12) * time
            wave_data = (np.sin(phase) + 0.21 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase))
            if mode == "key":
                wave_data *= np.exp(-3.5 * time)
        wave_data *= gain * attack * release
        signal[offset:offset + count] += wave_data[:, None] * (1 - pan, pan)

    for bar in range(8):
        chord = chords[bar % len(chords)]
        start = bar * 4 * beat
        for index, note in enumerate(chord):
            mix(start, 3.8 * beat, 0.09, 0.25 + index * 0.16, note=note, mode="pad")
        for step in range(8):
            when = start + step * beat / 2
            if step in (0, 4):
                mix(when, 1.4 * beat, 0.26, 0.5, note=chord[0] - 12)
                mix(when, 0.20, drum, 0.5, mode="kick")
            if step % 2:
                mix(when, 0.09, drum * 0.24, 0.65, mode="hat")
            if (step + bar) % arpeggio:
                mix(when, 0.66 * beat, 0.13, 0.35 + (step % 3) * 0.15,
                    note=chord[(step + bar) % len(chord)] + 12)

    edge = np.linspace(0, 1, round(0.035 * _RATE), dtype="float32")[:, None]
    signal[:len(edge)] *= edge
    signal[-len(edge):] *= edge[::-1]
    pcm = (signal * (23000 / max(float(np.abs(signal).max()), 0.001))).astype("<i2")
    with wave.open(str(target), "wb") as handle:
        handle.setparams((2, 2, _RATE, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.tobytes())


def _loop_image(draw, ident, phase, width, height):
    if ident == "glass-orbits":
        for index in range(12):
            orbit = phase + index * math.tau / 12
            x = width * (0.5 + 0.32 * math.cos(orbit))
            y = height * (0.5 + 0.29 * math.sin(2 * orbit))
            radius = 26 + index * 3
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         outline=(54 + index * 7, 113 + index * 9, 110 + index * 9), width=3)
    elif ident == "grid-current":
        for line in range(0, max(width, height), 28):
            draw.line((line, 0, line, height), fill="#364777", width=1)
            draw.line((0, line, width, line), fill="#364777", width=1)
        for index in range(44):
            x = index * 53 % width
            y = (height * phase / math.tau + index * 47) % height
            draw.rounded_rectangle((x, y - 11, x + 9, y + 11), 4,
                                   fill="#9db9fe" if index % 4 == 0 else "#576fc0")
    else:
        for index in range(14):
            points = [(x, height * (0.18 + index * 0.047)
                       + 50 * math.sin(phase + index * 0.22 + x / 77)) for x in range(0, width + 11, 8)]
            draw.line(points, fill=(151 + index * 7, 53 + index * 8, 65 + index * 5), width=8)


_BACKGROUNDS = {"glass-orbits": "#0c272a", "grid-current": "#171c3c", "copper-ribbons": "#2c1720",
                "wait-what": "#302354", "roll-that": "#163936", "one-second": "#46252b"}


def _intro_image(draw, ident, progress, width, height, font):
    bounce = math.sin(min(1.0, progress * 4) * math.pi) * 18
    y = height * 0.41 - bounce
    ink = "#fff5e1"
    if ident == "wait-what":
        for x in (width * 0.39, width * 0.61):
            draw.ellipse((x - 33, y - 39, x + 33, y + 39), fill=ink)
            look = x + math.sin(progress * math.tau) * 15
            draw.ellipse((look - 12, y - 15, look + 12, y + 15), fill="#3a285a")
    elif ident == "roll-that":
        for index in range(3):
            x = width * 0.31 + index * 46 + 8 * math.sin(progress * math.tau + index)
            draw.polygon([(x, y - 31), (x, y + 31), (x + 39, y)],
                         fill=("#b2ead5", "#62caac", "#f4e690")[index])
    else:
        x = width / 2
        box = (x - 47, y - 47, x + 47, y + 47)
        draw.ellipse(box, outline="#81545b", width=9)
        draw.arc(box, -90, -90 + 360 * max(0.01, progress), fill="#ffbea0", width=9)
        draw.text((x, y), str(max(1, 3 - int(progress * 3))), font=font, fill=ink, anchor="mm")
    draw.text((width / 2, height * 0.61), ASSETS["intro"][ident].name.upper(),
              font=font, fill=ink, anchor="mm")


def _make_video(kind, ident, duration, target, frame_dir):
    from PIL import Image, ImageDraw, ImageFont

    width, height = _SIZE
    font = ImageFont.truetype(str(_FONT), 34) if kind == "intro" else None
    count = round(duration * _FPS)
    for frame in range(count):
        progress = frame / count
        image = Image.new("RGB", _SIZE, _BACKGROUNDS[ident])
        draw = ImageDraw.Draw(image)
        if kind == "intro":
            _intro_image(draw, ident, progress, width, height, font)
        else:
            _loop_image(draw, ident, math.tau * progress, width, height)
        image.save(frame_dir / f"{frame:04}.png")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", str(_FPS), "-i", str(frame_dir / "%04d.png"),
        "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        *METADATA_SCRUB, "-movflags", "+faststart", str(target),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=90)


def asset_path(kind, ident):
    """Generate only known assets and publish each cache file atomically."""
    asset = item(kind, ident)
    directory = Path(os.environ.get("OPENSHORTS_MEDIA_LIBRARY_DIR") or Path(os.environ.get("OUTPUT_DIR", "output"), ".media-library"))
    extension = "wav" if kind == "music" else "mp4"
    destination = directory / f"{_CACHE_VERSION}-{kind}-{ident}.{extension}"
    with _generation_lock:
        if destination.is_file() and destination.stat().st_size > 0:
            return destination
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".generating-", dir=directory) as folder:
                workdir = Path(folder)
                target = workdir / destination.name
                if kind == "music":
                    _make_music(ident, asset.duration, target)
                else:
                    _make_video(kind, ident, asset.duration, target, workdir)
                target.replace(destination)
        except (OSError, subprocess.SubprocessError) as exc:
            raise MediaLibraryError("The original media asset could not be prepared.") from exc
    return destination


def prepend_intro(body, ident):
    """Prepend one silent animated intro while keeping the body and its audio aligned."""
    from endcard import EndCardError, _probe

    body = Path(body)
    if ident is None:
        return body
    duration = intro_duration(ident)
    if intro_body_name(body.name) != body.name:
        raise MediaLibraryError("Choose the clip body before adding an intro.")
    try:
        width, height, seconds, fps, has_audio, audio_overlap, start = _probe(body)
    except EndCardError as exc:
        raise MediaLibraryError("The clip body could not be read for the intro.") from exc
    intro = asset_path("intro", ident)
    target = body.with_name(f"intro_{uuid.uuid4().hex[:8]}_{body.name}")
    fill = _BACKGROUNDS[ident].replace("#", "0x")
    filters = [
        "[0:v:0]setpts=PTS-STARTPTS,setsar=1,format=yuv420p[body]",
        f"[1:v:0]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={fill},setsar=1,format=yuv420p,fps={fps},"
        f"tpad=stop_mode=clone:stop_duration=1,trim=duration={duration},setpts=PTS-STARTPTS[intro]",
        "[intro][body]concat=n=2:v=1:a=0[video]",
    ]
    audio = []
    if has_audio:
        voice = (f"[0:a:0]atrim=start={start:.6f}:end={start + seconds:.6f},"
                 f"asetpts=PTS-({start:.6f})/TB,aresample=async=1:first_pts=0,"
                 f"aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=duration={seconds:.6f}"
                 if audio_overlap else f"anullsrc=r=48000:cl=stereo:d={seconds:.6f}")
        filters.extend((f"anullsrc=r=48000:cl=stereo:d={duration}[silence]", f"{voice}[voice]",
                        "[silence][voice]concat=n=2:v=0:a=1[audio]"))
        audio = ["-map", "[audio]", "-c:a", "aac", "-b:a", "192k"]
    try:
        with tempfile.TemporaryDirectory(prefix="temp_intro_", dir=body.parent) as folder:
            work = Path(folder) / "intro.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "1", "-copyts",
                "-protocol_whitelist", "file,pipe", "-i", str(body), "-i", str(intro),
                "-filter_complex", ";".join(filters), "-map", "[video]", *audio,
                *video_encode_args(QUALITY_FAST), *METADATA_SCRUB, "-movflags", "+faststart", str(work),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
            work.replace(target)
    except (OSError, subprocess.SubprocessError) as exc:
        raise MediaLibraryError("The clip intro could not be rendered.") from exc
    return target
