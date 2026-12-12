"""The single-pass render (single_pass.py): hook, captions and the campaign
layer ride the edit's ffmpeg. The graph is checked as a graph, and one render
of synthetic footage, encoded losslessly both ways, must give the same
pictures the pass-by-pass chain gives."""
import hashlib
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

import campaigns
import single_pass

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_off_when_asked_and_for_what_it_cannot_do(monkeypatch):
    monkeypatch.setattr(single_pass, "available_mb", lambda: 64000)
    assert single_pass.eligible() == (True, "")
    assert not single_pass.eligible(look="vivid")[0]
    assert not single_pass.eligible(intro="abc")[0]
    assert not single_pass.eligible(free_mark=True)[0]
    assert not single_pass.eligible(gpu_burn=True)[0]
    monkeypatch.setenv("SINGLE_PASS_RENDER", "0")
    assert single_pass.eligible() == (False, "turned off")


def test_it_waits_for_memory_it_does_not_have(monkeypatch, tmp_path):
    monkeypatch.setattr(single_pass, "available_mb", lambda: 2500)
    allowed, why = single_pass.eligible()
    assert not allowed and "2500 MB" in why
    monkeypatch.setenv("SINGLE_PASS_MIN_FREE_MB", "2000")
    assert single_pass.eligible() == (True, "")
    monkeypatch.setattr(single_pass, "available_mb", lambda: None)   # unknown: not a reason to refuse
    monkeypatch.setenv("SINGLE_PASS_MIN_FREE_MB", "999999")
    assert single_pass.eligible() == (True, "")
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       16000000 kB\nMemAvailable:    5242880 kB\n")
    monkeypatch.undo()
    assert 0 < single_pass.available_mb(str(info)) <= 5120
    assert single_pass.available_mb(str(tmp_path / "none")) is None


def test_a_pass_that_has_just_started_counts_against_the_next(monkeypatch, tmp_path):
    # Two clips render side by side; the second must not see the first's
    # memory as free just because the first has not grown yet.
    monkeypatch.setattr(single_pass, "available_mb", lambda: 6000)
    monkeypatch.setenv("SINGLE_PASS_MIN_FREE_MB", "4000")
    assert single_pass.eligible()[0]
    first = single_pass.Plan(directory=str(tmp_path), canonical_name="c.mp4", width=360, height=640, fps=30,
                             seconds=3.0, captions={"vf": "null", "generation_id": 1, "ass": "x.ass"})
    try:
        assert not single_pass.eligible()[0]
        first.discard()
        first.discard()   # twice gives back once
        assert single_pass.eligible()[0] and single_pass._running == 0
    finally:
        first.discard()


def _labels(parts):
    """(made, used) filter labels of a list of graph parts; ``[3:v]``-style
    input streams are not labels."""
    import re
    made, used = [], []
    for part in parts:
        for chain in part.split(";"):
            head = re.match(r"^((?:\[[^\]]+\])*)", chain).group(1)
            tail = re.search(r"((?:\[[^\]]+\])*)$", chain).group(1)
            used += [label for label in re.findall(r"\[([^\]]+)\]", head) if not re.match(r"^\d+:", label)]
            made += re.findall(r"\[([^\]]+)\]", tail)
    return made, used


@pytest.mark.parametrize("hook,captions,campaign,lazy", [
    (True, True, False, True), (True, True, False, False), (True, False, False, True),
    (False, True, False, True), (False, False, True, True), (True, True, True, True), (True, False, True, False)])
def test_every_label_is_made_once_and_used_once(tmp_path, monkeypatch, hook, captions, campaign, lazy):
    spec = None
    if campaign:
        spec = {"settings": campaigns.CampaignSettings(watermark=campaigns.Watermark(asset_id="a" * 32),
                                                       ending=campaigns.Ending(asset_id="b" * 32)).model_dump(),
                "files": {"watermark": {"file": "m.png"}, "ending": {"file": "e.mp4"}}}
        from PIL import Image
        Image.new("RGBA", (52, 14)).save(tmp_path / "m.png")
        (tmp_path / "e.mp4").write_bytes(b"x")
        monkeypatch.setattr(campaigns, "_probe", lambda path: (640, 360, 2.0, Fraction(30), True, True, 0.0))
    plan = single_pass.Plan(
        directory=str(tmp_path), canonical_name="c.mp4", width=360, height=640, fps=30, seconds=3.0,
        hook={"image": "h.png", "x": 10, "y": 20, "duration": 2.0, "config": {}} if hook else None,
        captions={"vf": "subtitles=x.ass", "generation_id": 7, "ass": "x.ass"} if captions else None,
        campaign=spec, lazy_hook=lazy)
    inputs, parts, outputs = plan.graph(3, "[lv]", "[la]")
    made, used = _labels(parts)
    used_outputs = [label.strip("[]") for v, a, _args, _path in outputs for label in (v, a) if label]
    assert sorted(used + used_outputs) == sorted(made + ["lv", "la"])     # nothing dangling, nothing twice
    names = [Path(path).name for *_rest, path in outputs]
    assert len(names) == len(set(names))
    if hook and captions and not lazy:
        assert any(name.startswith("hooked_") for name in names)
    if hook and captions and lazy:
        assert not any(name.startswith("hooked_") for name in names)
    if campaign:
        assert names[-1].startswith("endcard_") and names[-1].endswith(plan.body_name or "c.mp4")
    assert inputs.count("-i") == int(hook) + 2 * int(campaign)


# --------------------------------------------------------------------------
# The same pictures as the chain
# --------------------------------------------------------------------------

def _media(directory):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=4",
                    "-f", "lavfi", "-i", "sine=440:d=4:r=48000", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-c:a", "aac", "-shortest", str(directory / "source.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "smptebars=s=320x240:r=30:d=1.5",
                    "-f", "lavfi", "-i", "sine=880:d=1.5:r=48000", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                    "-c:a", "aac", "-shortest", str(directory / "ending.mp4")], check=True)
    from PIL import Image
    Image.new("RGBA", (120, 40), (230, 80, 40, 220)).save(directory / "mark.png")


def _frames(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True, text=True, check=True).stdout
    return [line.rsplit(",", 1)[-1].strip() for line in out.splitlines() if line and not line.startswith("#")]


@needs_ffmpeg
def test_the_single_pass_draws_what_the_chain_draws(tmp_path, monkeypatch):
    import main
    import ffmpeg_utils
    import layout_ranges
    import recut
    import viral_edit
    from subtitles import STREAM_CAPTION_STYLE

    for tier in list(ffmpeg_utils._X264_ARGS):
        monkeypatch.setitem(ffmpeg_utils._X264_ARGS, tier, ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0"])
    monkeypatch.setenv("CLIP_VIRAL_EDIT", "0")       # the layers, not the effects, are under test here
    monkeypatch.setenv("FFMPEG_ENCODER", "x264")
    media = tmp_path / "media"
    media.mkdir()
    _media(media)
    transcript = {"segments": [{"start": 0.3, "end": 3.5, "text": "no way that just happened", "words": [
        {"word": w, "start": 0.3 + 0.6 * i, "end": 0.8 + 0.6 * i} for i, w in enumerate("no way that just happened".split())]}]}

    def spec_in(directory):
        for name, ident, kind in (("mark.png", "a" * 32, "png"), ("ending.mp4", "b" * 32, "mp4")):
            shutil.copyfile(media / name, directory / f".campaign_{ident}.{kind}")
        settings = campaigns.CampaignSettings(watermark=campaigns.Watermark(asset_id="a" * 32),
                                              ending=campaigns.Ending(asset_id="b" * 32)).model_dump()
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        return campaigns.parse({"settings": settings, "files": {
            "watermark": {"id": "a" * 32, "sha256": digest(media / "mark.png")},
            "ending": {"id": "b" * 32, "sha256": digest(media / "ending.mp4"), "duration": 1.5}}})

    clip = {"start": 0.5, "end": 3.5, "viral_hook_text": "WAIT FOR IT", "framing_method": "gameplay",
            "assessment": {"ratings": {}}}
    args = dict(aspect=9 / 16, start=0.5, end=3.5, origin=0.0, transcript=transcript, peak_hint=None,
                layout="gameplay", settings=None, output_size=(360, 640))

    chain = tmp_path / "chain"
    chain.mkdir()
    spec = spec_in(chain)
    canonical = str(chain / "c.mp4")
    edited = viral_edit.render(str(media / "source.mp4"), canonical, workdir=str(chain), **args)
    clip_chain = {**clip, "layout_ranges": layout_ranges.read(canonical)}
    words = recut.virtual_transcript(transcript, edited["segments"])
    plan = main.auto_caption_clip(canonical, words, 0.0, edited["duration"], plan_only=True, style=STREAM_CAPTION_STYLE,
                                  split_ranges=layout_ranges.split_ranges(clip_chain["layout_ranges"]))
    hooked, config = main.auto_hook_clip(canonical, clip_chain, captions=plan)
    body = config.pop("_captioned")
    export = campaigns.append(Path(body), {"campaign": spec})

    single = tmp_path / "single"
    single.mkdir()
    spec = spec_in(single)

    def layers(ctx):
        return single_pass.plan(ctx, directory=str(single), canonical_name="c.mp4", clip=clip,
                                plan_captions=main.auto_caption_clip, hook_settings=main.hook_settings,
                                hook_text=clip["viral_hook_text"], caption_words=recut.virtual_transcript(transcript, ctx["segments"]),
                                caption_style=STREAM_CAPTION_STYLE, campaign=spec)
    done = viral_edit.render(str(media / "source.mp4"), str(single / "c.mp4"), workdir=str(single), layers=layers, **args)["layers"]

    assert config["y"] == done["hook_config"]["y"]            # the hook at the same place
    assert len(_frames(canonical)) == 90                      # 3 s at 30 fps
    assert _frames(canonical) == _frames(single / "c.mp4")
    assert _frames(body) == _frames(done["body"])             # hook + captions
    assert _frames(body) != _frames(canonical)                # ...which are there
    assert len(_frames(export)) == 90 + 45                    # the clip, then the 1.5 s ending
    assert _frames(export) == _frames(done["export"])         # + mark + the whole ending
    # The hooked file is a recipe in both, made the same way on demand.
    recipe = json.loads(Path(single, f".hookrecipe_{Path(done['hooked']).name}.json").read_text())
    assert recipe["source"] == "c.mp4" and (recipe["x"], recipe["y"]) == tuple(
        json.loads(Path(chain, f".hookrecipe_{Path(hooked).name}.json").read_text())[k] for k in ("x", "y"))
    # And the export's checks read it like any campaign export.
    rows = {row["id"]: row["status"] for row in campaigns.verify(done["export"], done["body"], spec, "#ad")}
    assert rows["watermark"] == "pass" and rows["ending_complete"] == "pass" and rows["ending_audio"] == "pass"


def test_a_container_limit_counts_only_memory_that_cannot_be_dropped(tmp_path):
    (tmp_path / "memory.max").write_text(str(10 * 2 ** 30))
    (tmp_path / "memory.current").write_text(str(9 * 2 ** 30))          # mostly file cache
    (tmp_path / "memory.stat").write_text(f"anon 1\ninactive_file {7 * 2 ** 30}\nactive_file 5\n")
    assert single_pass._cgroup_free_mb(str(tmp_path)) == 8 * 1024
    (tmp_path / "memory.max").write_text("max")
    assert single_pass._cgroup_free_mb(str(tmp_path)) is None
    assert single_pass._cgroup_free_mb(str(tmp_path / "missing")) is None
