"""A clip as an editor's project: Premiere XML, FCPXML, EDL and captions.

The rendered short is final pixels. An editor who wants to keep working on it
(tighter cuts, their own titles, a colour grade) needs the edit, not the MP4:
which stretches of the source make the clip, in what order, on what canvas.
This builds that from what the job already knows (the clip's source segments,
``recipe.segments`` after a recut, or its flat start..end) and writes it in
the three interchange formats every NLE reads:

* ``<name>.xml``: FCP7 xmeml v4, imported by Premiere Pro (File > Import).
  Each segment is scaled to fill the clip's canvas, centred.
* ``<name>.fcpxml``: FCPXML 1.10, imported by Final Cut Pro and DaVinci
  Resolve; each segment is conformed to ``fill`` the canvas.
* ``<name>.edl``: a CMX 3600 cut list (any NLE, Avid included). Cuts only.
* ``<name>.srt``: the clip's captions on the same timeline, for the editor's
  own caption tools.

Frame-exact: every source in/out point is rounded to a frame once and the
record side accumulates whole frames, so segments never overlap or leave a
one-frame gap. NTSC rates (23.976/29.97/59.94) get their 1001-based timebase.

Not in the project, by design: the hook overlay, burned captions, B-roll,
music, intro/end card and the per-scene reframing of the rendered clip (the
cut is centred: reposition it in the editor). The README in the archive says
so and how to relink the source, which the project names but does not carry.

Standard library only; ``build_archive`` is the one entry point the API uses.
"""
import io
import math
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from typing import List, Optional, Sequence
from xml.dom import minidom

FORMATS = ("premiere", "fcpxml", "edl", "srt")
MAX_SEGMENTS = 200


class NleExportError(ValueError):
    pass


@dataclass(frozen=True)
class Rate:
    """A frame rate as NLEs write it: nominal timebase, NTSC flag, and the
    exact frame duration num/den seconds."""
    timebase: int
    ntsc: bool
    num: int
    den: int

    @property
    def fps(self) -> float:
        return self.den / self.num


_STANDARD = (
    (23.976, Rate(24, True, 1001, 24000)), (24.0, Rate(24, False, 100, 2400)),
    (25.0, Rate(25, False, 100, 2500)), (29.97, Rate(30, True, 1001, 30000)),
    (30.0, Rate(30, False, 100, 3000)), (50.0, Rate(50, False, 100, 5000)),
    (59.94, Rate(60, True, 1001, 60000)), (60.0, Rate(60, False, 100, 6000)),
)


def rate_for(fps) -> Rate:
    """The broadcast rate nearest a probed fps (30 when unknown)."""
    try:
        value = float(fps)
    except (TypeError, ValueError):
        value = 30.0
    if not math.isfinite(value) or value <= 1:
        value = 30.0
    nearest, rate = min(_STANDARD, key=lambda item: abs(item[0] - value))
    if abs(nearest - value) <= 0.05:
        return rate
    whole = max(10, min(120, int(round(value))))
    return Rate(whole, False, 100, whole * 100)


@dataclass(frozen=True)
class Source:
    name: str             # the file name the project points at
    duration: float       # seconds
    width: int
    height: int
    fps: Optional[float] = None
    has_audio: bool = True


@dataclass(frozen=True)
class Cut:
    """One segment in frames: source in/out and record (timeline) in/out."""
    index: int
    src_in: int
    src_out: int
    rec_in: int
    rec_out: int

    @property
    def frames(self) -> int:
        return self.src_out - self.src_in


def plan_cuts(segments: Sequence[dict], rate: Rate, source_frames: Optional[int] = None) -> List[Cut]:
    """Source-second segments as frame-exact cuts laid end to end."""
    if not segments:
        raise NleExportError("This clip has no segments to export.")
    if len(segments) > MAX_SEGMENTS:
        raise NleExportError("This clip has too many segments to export.")
    cuts, record = [], 0
    for index, segment in enumerate(segments):
        try:
            start, end = float(segment["start"]), float(segment["end"])
        except (KeyError, TypeError, ValueError):
            raise NleExportError("A segment of this clip has no valid times.") from None
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start or start < 0:
            raise NleExportError("A segment of this clip has no valid times.")
        src_in = int(round(start * rate.fps))
        src_out = max(src_in + 1, int(round(end * rate.fps)))
        if source_frames:
            src_out = min(src_out, source_frames)
            src_in = min(src_in, src_out - 1)
        if src_in < 0 or src_out <= src_in:
            raise NleExportError("A segment of this clip lies outside its source.")
        cuts.append(Cut(index, src_in, src_out, record, record + (src_out - src_in)))
        record += src_out - src_in
    return cuts


def fill_scale(source: Source, canvas_w: int, canvas_h: int) -> float:
    """Uniform scale (1.0 = native pixels) that fills the canvas, centred."""
    if source.width <= 0 or source.height <= 0:
        return 1.0
    return max(canvas_w / source.width, canvas_h / source.height)


def safe_name(title: str, fallback: str = "openshorts-clip") -> str:
    cleaned = re.sub(r"[^\w .-]+", "_", str(title or ""), flags=re.UNICODE).strip(" ._")
    cleaned = re.sub(r"\.{2,}", ".", re.sub(r"\s+", " ", cleaned)).strip(" ._")
    return (cleaned or fallback)[:60]


def _file_url(name: str) -> str:
    # The project names the source; it does not know where the editor keeps
    # it. A bare name makes Premiere/FCP/Resolve offer to relink by name.
    return "file://localhost/" + urllib.parse.quote(name)


def _timecode(frames: int, timebase: int) -> str:
    frames = max(0, int(frames))
    ff = frames % timebase
    total = frames // timebase
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}:{ff:02d}"


def _pretty(root: ET.Element, doctype: str) -> str:
    raw = ET.tostring(root, encoding="unicode")
    body = minidom.parseString(raw).toprettyxml(indent="  ")
    body = body.split("\n", 1)[1] if body.startswith("<?xml") else body
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{doctype}\n{body}'


def _sub(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        node.text = str(text)
    return node


def _rate_node(parent, rate: Rate):
    node = _sub(parent, "rate")
    _sub(node, "timebase", rate.timebase)
    _sub(node, "ntsc", "TRUE" if rate.ntsc else "FALSE")
    return node


# --------------------------------------------------------------------------- #
# Premiere Pro: FCP7 xmeml v4
# --------------------------------------------------------------------------- #
def premiere_xml(title: str, source: Source, cuts: List[Cut], rate: Rate,
                 canvas_w: int, canvas_h: int, markers: Sequence[tuple] = ()) -> str:
    total = cuts[-1].rec_out
    source_frames = max(int(round(source.duration * rate.fps)), max(c.src_out for c in cuts))
    root = ET.Element("xmeml", version="4")
    seq = _sub(root, "sequence", id="sequence-1")
    _sub(seq, "name", title)
    _sub(seq, "duration", total)
    _rate_node(seq, rate)
    tc = _sub(seq, "timecode")
    _rate_node(tc, rate)
    _sub(tc, "string", "00:00:00:00")
    _sub(tc, "frame", 0)
    _sub(tc, "displayformat", "NDF")
    for at, name, comment in markers:
        marker = _sub(seq, "marker")
        _sub(marker, "name", name)
        _sub(marker, "comment", comment)
        _sub(marker, "in", at)
        _sub(marker, "out", -1)

    media = _sub(seq, "media")
    video = _sub(media, "video")
    chars = _sub(_sub(video, "format"), "samplecharacteristics")
    _rate_node(chars, rate)
    _sub(chars, "width", canvas_w)
    _sub(chars, "height", canvas_h)
    _sub(chars, "pixelaspectratio", "square")
    vtrack = _sub(video, "track")
    scale = fill_scale(source, canvas_w, canvas_h) * 100
    declared = [False]

    def file_node(parent):
        if declared[0]:
            _sub(parent, "file", id="file-1")
            return
        declared[0] = True
        node = _sub(parent, "file", id="file-1")
        _sub(node, "name", source.name)
        _sub(node, "pathurl", _file_url(source.name))
        _rate_node(node, rate)
        _sub(node, "duration", source_frames)
        fmedia = _sub(node, "media")
        fchars = _sub(_sub(fmedia, "video"), "samplecharacteristics")
        _sub(fchars, "width", source.width)
        _sub(fchars, "height", source.height)
        if source.has_audio:
            achars = _sub(_sub(fmedia, "audio"), "samplecharacteristics")
            _sub(achars, "depth", 16)
            _sub(achars, "samplerate", 48000)

    def item(track, kind, cut):
        node = _sub(track, "clipitem", id=f"clipitem-{kind}{cut.index + 1}")
        _sub(node, "name", f"{title} {cut.index + 1}")
        _sub(node, "enabled", "TRUE")
        _sub(node, "duration", source_frames)
        _rate_node(node, rate)
        _sub(node, "start", cut.rec_in)
        _sub(node, "end", cut.rec_out)
        _sub(node, "in", cut.src_in)
        _sub(node, "out", cut.src_out)
        file_node(node)
        return node

    for cut in cuts:
        node = item(vtrack, "v", cut)
        if abs(scale - 100) > 0.01:
            effect = _sub(_sub(node, "filter"), "effect")
            _sub(effect, "name", "Basic Motion")
            _sub(effect, "effectid", "basic")
            _sub(effect, "effectcategory", "motion")
            _sub(effect, "effecttype", "motion")
            _sub(effect, "mediatype", "video")
            param = _sub(effect, "parameter")
            _sub(param, "parameterid", "scale")
            _sub(param, "name", "Scale")
            _sub(param, "valuemin", 0)
            _sub(param, "valuemax", 1000)
            _sub(param, "value", f"{scale:.2f}")
        if source.has_audio:
            _links(node, cut)

    if source.has_audio:
        audio = _sub(media, "audio")
        achars = _sub(_sub(audio, "format"), "samplecharacteristics")
        _sub(achars, "depth", 16)
        _sub(achars, "samplerate", 48000)
        atrack = _sub(audio, "track")
        for cut in cuts:
            node = item(atrack, "a", cut)
            source_track = _sub(node, "sourcetrack")
            _sub(source_track, "mediatype", "audio")
            _sub(source_track, "trackindex", 1)
            _links(node, cut)
    return _pretty(root, "<!DOCTYPE xmeml>")


def _links(node, cut):
    for kind, media in (("v", "video"), ("a", "audio")):
        link = _sub(node, "link")
        _sub(link, "linkclipref", f"clipitem-{kind}{cut.index + 1}")
        _sub(link, "mediatype", media)
        _sub(link, "trackindex", 1)
        _sub(link, "clipindex", cut.index + 1)


# --------------------------------------------------------------------------- #
# Final Cut Pro / DaVinci Resolve: FCPXML 1.10
# --------------------------------------------------------------------------- #
def fcpxml(title: str, source: Source, cuts: List[Cut], rate: Rate,
           canvas_w: int, canvas_h: int, markers: Sequence[tuple] = ()) -> str:
    def t(frames: int) -> str:
        return "0s" if frames == 0 else f"{frames * rate.num}/{rate.den}s"

    source_frames = max(int(round(source.duration * rate.fps)), max(c.src_out for c in cuts))
    frame = f"{rate.num}/{rate.den}s"
    root = ET.Element("fcpxml", version="1.10")
    resources = _sub(root, "resources")
    _sub(resources, "format", id="r1", frameDuration=frame, width=canvas_w, height=canvas_h)
    _sub(resources, "format", id="r2", frameDuration=frame, width=source.width, height=source.height)
    asset_attrs = {"id": "r3", "name": source.name, "start": "0s", "duration": t(source_frames),
                   "hasVideo": "1", "format": "r2", "videoSources": "1"}
    if source.has_audio:
        asset_attrs.update(hasAudio="1", audioSources="1", audioChannels="2", audioRate="48000")
    asset = _sub(resources, "asset", **asset_attrs)
    _sub(asset, "media-rep", kind="original-media", src=_file_url(source.name))

    event = _sub(_sub(root, "library"), "event", name="OpenShorts")
    project = _sub(event, "project", name=title)
    sequence = _sub(project, "sequence", format="r1", duration=t(cuts[-1].rec_out),
                    tcStart="0s", tcFormat="NDF", audioLayout="stereo", audioRate="48k")
    spine = _sub(sequence, "spine")
    for cut in cuts:
        clip = _sub(spine, "asset-clip", ref="r3", name=f"{title} {cut.index + 1}",
                    offset=t(cut.rec_in), start=t(cut.src_in), duration=t(cut.frames),
                    format="r2", tcFormat="NDF")
        _sub(clip, "adjust-conform", type="fill")
        for at, name, comment in markers:
            if cut.rec_in <= at < cut.rec_out:
                _sub(clip, "marker", start=t(cut.src_in + at - cut.rec_in), duration=frame,
                     value=f"{name}: {comment}" if comment else name)
    return _pretty(root, "<!DOCTYPE fcpxml>")


# --------------------------------------------------------------------------- #
# CMX 3600 EDL
# --------------------------------------------------------------------------- #
def edl(title: str, source: Source, cuts: List[Cut], rate: Rate) -> str:
    ascii_title = title.encode("ascii", "replace").decode("ascii")[:60]
    mode = "AA/V" if source.has_audio else "V   "
    lines = [f"TITLE: {ascii_title}", "FCM: NON-DROP FRAME", ""]
    for cut in cuts:
        tb = rate.timebase
        lines.append(f"{cut.index + 1:03d}  AX       {mode}  C        "
                     f"{_timecode(cut.src_in, tb)} {_timecode(cut.src_out, tb)} "
                     f"{_timecode(cut.rec_in, tb)} {_timecode(cut.rec_out, tb)}")
        lines.append(f"* FROM CLIP NAME: {source.name}")
        lines.append("")
    return "\r\n".join(lines)


# --------------------------------------------------------------------------- #
# Archive
# --------------------------------------------------------------------------- #
def readme(title: str, source: Source, cuts: List[Cut], rate: Rate, canvas_w: int, canvas_h: int,
           name: str, probed: bool) -> str:
    seconds = cuts[-1].rec_out / rate.fps
    lines = [
        f"{title}",
        "",
        f"An editable version of this OpenShorts clip: {len(cuts)} segment(s) of the source,",
        f"{seconds:.2f} s on a {canvas_w}x{canvas_h} timeline at {rate.fps:.3f} fps.",
        "",
        f"Source file the project points at: {source.name}",
        "Put the source video next to the project (or anywhere) and relink it by name",
        "when your editor reports it missing. Use the original file, not the rendered clip.",
        "",
        f"  Premiere Pro       {name}.xml     File > Import",
        f"  Final Cut Pro      {name}.fcpxml  File > Import > XML",
        f"  DaVinci Resolve    {name}.fcpxml  File > Import > Timeline",
        f"  Any editor (cuts)  {name}.edl",
        f"  Captions           {name}.srt     import as a caption/subtitle track",
        "",
        "Each segment is scaled to fill the frame and centred: reposition it to follow the",
        "speaker. The hook overlay, burned captions, B-roll, music and intro/end card of the",
        "rendered clip are not in the project.",
    ]
    if not probed:
        lines += ["", "The source was not on the server when this was made: its size and frame rate",
                  "are taken from the rendered clip. Check the clip attributes after relinking."]
    return "\n".join(lines) + "\n"


def build_archive(title: str, segments: Sequence[dict], source: Source, canvas_w: int, canvas_h: int,
                  srt_text: Optional[str] = None, hook_text: Optional[str] = None,
                  probed: bool = True) -> tuple:
    """``(filename, zip bytes)`` holding the project in every format."""
    if canvas_w <= 0 or canvas_h <= 0:
        raise NleExportError("The clip's frame size is unknown.")
    if source.width <= 0 or source.height <= 0 or source.duration <= 0:
        raise NleExportError("The source video's size and length are unknown.")
    rate = rate_for(source.fps)
    cuts = plan_cuts(segments, rate, int(round(source.duration * rate.fps)) or None)
    display = " ".join(str(title or "").split())[:120] or "OpenShorts clip"
    name = safe_name(display)
    markers = []
    if hook_text and str(hook_text).strip():
        markers.append((0, "Hook", " ".join(str(hook_text).split())[:200]))
    markers += [(cut.rec_in, f"Segment {cut.index + 1}", "") for cut in cuts[1:]]

    files = {
        f"{name}.xml": premiere_xml(display, source, cuts, rate, canvas_w, canvas_h, markers),
        f"{name}.fcpxml": fcpxml(display, source, cuts, rate, canvas_w, canvas_h, markers),
        f"{name}.edl": edl(display, source, cuts, rate),
        "README.txt": readme(display, source, cuts, rate, canvas_w, canvas_h, name, probed),
    }
    if srt_text:
        files[f"{name}.srt"] = srt_text
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename, text in files.items():
            archive.writestr(f"{name}/{filename}", text)
    return f"{name}.zip", buffer.getvalue()
