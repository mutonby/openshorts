"""Hook, captions, campaign mark and ending in the clip's own render.

A watched gaming clip used to be encoded once per layer: the edit
(viral_edit), then the hook with the captions over that file, then the
campaign's mark and ending over that one. Each pass decoded the previous
encode, so the file a viewer got was three x264 generations away from the
source and the machine decoded the clip three times.

Here the layers ride the edit's ffmpeg: one decode of the source, one filter
graph, and every file the old chain left is written from it, each one
encode away from the source:

- the clean clip (``<clip>.mp4``), as before;
- ``hooked_<ts>_<clip>.mp4``: kept as a recipe when captions go on top
  (hooks.py, HOOK_LAZY), encoded otherwise;
- ``subtitled_<id>_<hooked or clip>.mp4``: hook and captions;
- ``endcard_<id>_<body>.mp4``: the campaign export, the sponsor's mark over
  the body and the sponsor's whole ending after it (campaigns.compose, the
  same filters campaigns.append runs).

Same names, same encoder settings per file, same layer order, so the editor,
the checks and the API see what the sequential chain made. What this pass
cannot do the old chain still does, untouched:

- a hook placed by reading frames (face-aware placement, hook grounding);
- the GPU burn (gpu_burn.py), whose pictures are kept byte-identical to the
  ffmpeg graph it replaces;
- the free-plan ``wm_`` copy, a colour look, an intro.

SINGLE_PASS_RENDER=0 turns it off. A failed single pass falls back to the
sequential chain (the caller renders the clip alone and layers it as before).
"""
import os
import threading
import time
import uuid
from fractions import Fraction


def enabled():
    return os.environ.get("SINGLE_PASS_RENDER", "1").strip().lower() not in ("0", "false", "no", "off")


def eligible(*, look="original", intro=None, free_mark=False, gpu_burn=False):
    """(True, "") when the job's layers can ride the render, else (False, why)."""
    if not enabled():
        return False, "turned off"
    if look not in (None, "original"):
        return False, "a colour look is graded on the clip first"
    if intro:
        return False, "an intro is joined before the clip"
    if free_mark:
        return False, "the free-plan copy is made by its own pass"
    if gpu_burn:
        return False, "the hook and captions burn on the card"
    room, needed = available_mb(), min_free_mb()
    if room is not None:
        # Clips render side by side (CLIP_WORKERS): a pass that has just
        # started has not grown yet, so the free memory does not show it.
        with _LOCK:
            room -= _running * needed
        if room < needed:
            return False, f"{max(room, 0)} MB of memory free, the pass wants {needed}"
    return True, ""


_LOCK = threading.Lock()
_running = 0   # passes between Plan() and finish()/discard(), in this process


def _hold(delta):
    global _running
    with _LOCK:
        _running = max(0, _running + delta)


def min_free_mb():
    """Memory the pass wants free before it starts (SINGLE_PASS_MIN_FREE_MB,
    default 4096). It holds several 1080x1920 encoders at once: on a CPU host
    its peak was about 3.7 GB against the chain's 1.5 GB."""
    try:
        return max(0, int(os.environ.get("SINGLE_PASS_MIN_FREE_MB", "4096")))
    except ValueError:
        return 4096


def available_mb(meminfo="/proc/meminfo"):
    """MemAvailable in MB, bounded by this cgroup's own limit; None when unknown."""
    try:
        with open(meminfo) as handle:
            line = next(row for row in handle if row.startswith("MemAvailable:"))
        free = int(line.split()[1]) // 1024
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    limited = _cgroup_free_mb()
    return free if limited is None else min(free, limited)


def _cgroup_free_mb(directory="/sys/fs/cgroup"):
    """Room left under this container's memory limit, or None without one.
    The file cache the kernel can drop (inactive_file) is not counted as
    used, as in ``docker stats``: reading a large source fills it."""
    try:
        with open(os.path.join(directory, "memory.max")) as handle:
            limit = handle.read().strip()
        if limit == "max":
            return None
        with open(os.path.join(directory, "memory.current")) as handle:
            used = int(handle.read().strip())
        reclaimable = 0
        try:
            with open(os.path.join(directory, "memory.stat")) as handle:
                for row in handle:
                    name, _, value = row.partition(" ")
                    if name == "inactive_file":
                        reclaimable = int(value)
                        break
        except (OSError, ValueError):
            pass
        return max(0, (int(limit) - max(0, used - reclaimable)) // 2 ** 20)
    except (OSError, ValueError):
        return None


def encoder_threads():
    """``-threads`` for each encoder of the pass (SINGLE_PASS_ENCODER_THREADS),
    or nothing (the encoder's own default)."""
    raw = os.environ.get("SINGLE_PASS_ENCODER_THREADS", "").strip()
    try:
        count = int(raw)
    except ValueError:
        return []
    return ["-threads", str(count)] if 1 <= count <= 64 else []


class Plan:
    """What one clip's single pass adds after the edit's picture and sound.

    Built by ``plan``; viral_edit.render calls ``graph`` (maybe twice, if its
    zoom falls back) and then ``finish`` or ``discard``."""

    def __init__(self, *, directory, canonical_name, width, height, fps, seconds, hook=None,
                 captions=None, campaign=None, lazy_hook=True):
        from ffmpeg_utils import METADATA_SCRUB, QUALITY, QUALITY_FAST, video_encode_args

        self.directory = directory
        self.width, self.height = width, height
        self.fps = Fraction(fps).limit_denominator(1001)
        self.seconds = float(seconds)
        self.hook = hook            # {"image", "x", "y", "duration", "config"}
        self.captions = captions    # {"vf", "generation_id", "ass"}
        self.campaign = campaign    # a campaigns.parse spec
        stamp = int(time.time())
        self.hooked_name = f"hooked_{stamp}_{canonical_name}" if hook else None
        body_under = self.hooked_name or canonical_name
        self.captioned_name = f"subtitled_{captions['generation_id']}_{body_under}" if captions else None
        # The body is the file the viewer gets without a campaign, and what
        # the campaign's export is made from (endcard.body_name walks back to it).
        self.body_name = self.captioned_name or self.hooked_name
        self.export_name = (f"endcard_{uuid.uuid4().hex[:8]}_{self.body_name or canonical_name}"
                            if campaign else None)
        self.encode_hooked = bool(hook) and (not captions or not lazy_hook)
        # The same tiers the separate passes used: the hook/caption burn at
        # QUALITY with the clip's sound (it was copied, it is encoded here
        # from the same samples), the campaign export at QUALITY_FAST.
        threads = encoder_threads()
        self._derived = ["-c:a", "aac", "-b:a", "192k", *video_encode_args(QUALITY), *threads, *METADATA_SCRUB,
                         "-movflags", "+faststart"]
        self._export = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", *video_encode_args(QUALITY_FAST),
                        *threads, *METADATA_SCRUB, "-movflags", "+faststart"]
        self.threads = threads
        self._held = True
        _hold(+1)

    def _path(self, name):
        return os.path.join(self.directory, name)

    def graph(self, first, video, audio):
        """(inputs, filter parts, outputs) after ``video`` / ``audio`` (labels of
        the clean clip's picture and sound, each used once here). Outputs are
        (video label, audio label or None, encode args, final path)."""
        import campaigns

        inputs, parts, outputs = [], [], []
        index = first
        picture = video
        hooked_picture = None
        if self.hook:
            h = self.hook
            inputs += ["-i", h["image"]]
            enable = f":enable='between(t,0,{float(h['duration'])})'" if h["duration"] else ""
            parts.append(f"{picture}[{index}:v]overlay={h['x']}:{h['y']}{enable}[sp_hook]")
            index += 1
            picture = hooked_picture = "[sp_hook]"
        if self.captions and hooked_picture and self.encode_hooked:
            parts.append(f"{hooked_picture}split=2[sp_hooked][sp_tocap]")
            hooked_picture, picture = "[sp_hooked]", "[sp_tocap]"
        if self.captions:
            parts.append(f"{picture}{self.captions['vf']}[sp_cap]")
            picture = "[sp_cap]"

        # Who takes the picture after the layers, and who takes the sound.
        body_file = self.body_name is not None
        takers = int(body_file) + int(bool(self.campaign))
        sound_takers = takers + int(bool(self.captions and self.encode_hooked))
        bodies = self._fan(parts, picture, takers, "sp_body") if takers else []
        sounds = self._fan(parts, audio, sound_takers, "sp_sound") if audio and sound_takers else []

        if self.captions and self.encode_hooked:
            outputs.append((hooked_picture, sounds.pop() if sounds else None, self._derived,
                            self._path(self.hooked_name)))
        if body_file:
            outputs.append((bodies.pop(0), sounds.pop(0) if sounds else None, self._derived,
                            self._path(self.body_name)))
        if self.campaign:
            body_video = bodies.pop(0)
            sound = (f"{sounds.pop(0)}asetpts=PTS-STARTPTS,{campaigns.AUDIO_FORMAT},apad,"
                     f"atrim=duration={self.seconds:.6f}" if sounds
                     else f"anullsrc=r=48000:cl=stereo:d={self.seconds:.6f}")
            extra, filters, picture_label, sound_label, _total = campaigns.compose(
                self.campaign, self.directory, width=self.width, height=self.height, seconds=self.seconds,
                fps=self.fps, body_video=body_video, body_sound=sound, index=index, prefix="sp_")
            inputs += extra
            parts += filters
            outputs.append((f"[{picture_label}]", f"[{sound_label}]", self._export, self._path(self.export_name)))
        return inputs, parts, outputs

    @staticmethod
    def _fan(parts, label, n, name):
        if n == 1:
            return [label]
        kind = "asplit" if name == "sp_sound" else "split"
        labels = [f"[{name}{i}]" for i in range(n)]
        parts.append(f"{label}{kind}={n}{''.join(labels)}")
        return labels

    def finish(self, canonical):
        """After the files are in place: the hook's recipe when its file was
        not encoded, and what the caller needs to fill in the clip."""
        import hooks

        hooked = self._path(self.hooked_name) if self.hook else None
        if self.hook and not self.encode_hooked:
            hooks._write_recipe(hooked, canonical, self.hook["image"], self.hook["x"], self.hook["y"],
                                self.hook["duration"])
        self.discard()
        return {"hooked": hooked, "hook_config": self.hook["config"] if self.hook else None,
                "captioned": self._path(self.captioned_name) if self.captions else None,
                "body": self._path(self.body_name) if self.body_name else canonical,
                "export": self._path(self.export_name) if self.campaign else None}

    def discard(self):
        """Remove the temporary hook image (a recipe keeps its own copy) and
        give back the memory this pass held. Safe to call twice."""
        image = (self.hook or {}).get("image")
        if image and os.path.exists(image):
            os.remove(image)
        if getattr(self, "_held", False):
            self._held = False
            _hold(-1)


def plan(ctx, *, directory, canonical_name, clip, plan_captions, hook_settings, hook_text=None,
         caption_words=None, caption_style=None, campaign=None, lazy_hook=None):
    """The Plan for one clip from viral_edit's ``ctx``, or None when there is
    nothing to add (the clip is rendered alone, exactly as before).

    ``caption_words``: the transcript on the EDITED timeline (recut.
    virtual_transcript), or None for no captions; ``hook_text``: the hook,
    or None; ``campaign``: the job's campaigns.parse spec, or None.
    ``plan_captions`` / ``hook_settings``: main.auto_caption_clip and
    main.hook_settings, passed in because main.py is the job's __main__."""
    import hooks
    import layout_ranges as _layouts

    if lazy_hook is None:
        lazy_hook = hooks.LAZY
    ranges = ctx["ranges"]
    captions = None
    if caption_words is not None:
        planned = plan_captions(os.path.join(directory, canonical_name), caption_words, 0.0, ctx["duration"],
                                    split_ranges=_layouts.split_ranges(ranges), plan_only=True,
                                    style=caption_style)
        if planned:
            vf, generation_id, ass = planned
            captions = {"vf": vf, "generation_id": generation_id, "ass": ass}
    hook = None
    if hook_text:
        clip_view = dict(clip, viral_hook_text=hook_text)
        text, style, seconds, config, place = hook_settings(clip_view, has_captions=bool(captions),
                                                            layout_ranges=ranges)
        if place.get("face_aware", True):
            # Face-aware placement reads the rendered frames: not here.
            return None
        image, x, y, placed = hooks.plan_overlay(
            text, ctx["width"], ctx["height"], position=place["position"],
            font_scale=place.get("font_scale", 1.0), style=style, font=place.get("font"),
            duration=seconds, layout_ranges=ranges, has_captions=bool(captions), design=place.get("design"))
        if placed and placed.get("y") is not None:
            config["y"] = placed["y"]
        hook = {"image": image, "x": x, "y": y, "duration": seconds, "config": config}
    if not (hook or captions or campaign):
        return None
    return Plan(directory=directory, canonical_name=canonical_name, width=ctx["width"], height=ctx["height"],
                fps=ctx["fps"], seconds=ctx["duration"], hook=hook, captions=captions, campaign=campaign,
                lazy_hook=lazy_hook)
