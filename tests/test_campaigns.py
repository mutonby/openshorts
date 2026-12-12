"""Campaign exports, checked on real renders of generated pictures and tones."""
import json
import subprocess

from PIL import Image
import pytest

import campaigns
import clip_qa
import endcard

pytestmark = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0, reason="ffmpeg is needed")


def video(path, seconds, size="270x480", tone=440, source="testsrc2"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{source}=s={size}:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"sine={tone}:d={seconds}:r=48000", "-af", "tremolo=f=3:d=0.9", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


@pytest.fixture
def job(tmp_path):
    library, directory = tmp_path / "library", tmp_path / "job"
    library.mkdir()
    directory.mkdir()
    logo = tmp_path / "logo.png"
    image = Image.new("RGBA", (200, 80), (0, 0, 0, 0))
    image.paste((255, 255, 255, 255), (10, 10, 190, 70))
    image.paste((220, 0, 160, 255), (40, 25, 160, 55))
    image.save(logo)
    mark = campaigns.store_asset(logo, "logo.png", "watermark", library)
    # A different shape and sound from the clip.
    ending = campaigns.store_asset(video(tmp_path / "ending.mp4", 3.2, "480x270", 880, "smptebars"), "../end.mp4", "ending", library)
    settings = campaigns.CampaignSettings(
        min_seconds=5, max_seconds=10, watermark={"asset_id": mark["id"]}, ending={"asset_id": ending["id"]},
        required_text=["autofeed.ai"], hashtags=["gta6"], footage_rule="Genuine footage.").model_dump()
    spec = campaigns.parse(json.dumps(campaigns.snapshot(library, directory, settings, preset_id="x", name="Test")))
    body = video(directory / "gta_clip_1.mp4", 6)
    return library, directory, spec, body


def by_id(rows):
    return {row["id"]: row["status"] for row in rows}


CAPTION = "Crash! autofeed.ai #ad #gta6"


def test_the_export_carries_the_watermark_and_the_whole_ending(job):
    library, directory, spec, body = job
    export = endcard.append(body, campaigns.layer(spec))
    assert export.name.startswith("endcard_") and endcard.body_name(export.name) == body.name and body.exists()
    result = by_id(campaigns.verify(export, body, spec, CAPTION, rights="campaign"))
    assert {key: result[key] for key in ("watermark", "ending_original", "ending_complete", "ending_position", "ending_audio")} == {
        "watermark": "pass", "ending_original": "pass", "ending_complete": "pass", "ending_position": "pass", "ending_audio": "pass"}
    assert result["campaign_length"] == "pass" and result["footage"] == "manual" and "rights" not in result
    assert abs(campaigns._probe(export)[2] - 9.2) < 0.1
    report = clip_qa.check(export, output_format="vertical", body_seconds=6, limits=(5, 10), campaign=spec, body=body,
                           caption=CAPTION, rights="campaign")
    assert report["status"] == "pass", report


def test_a_missing_watermark_or_a_cut_ending_fails(job):
    _, directory, spec, body = job
    export = endcard.append(body, campaigns.layer(spec))
    bare = {**spec, "settings": {**spec["settings"], "watermark": None}, "files": {"ending": spec["files"]["ending"]}}
    unmarked = endcard.append(body, campaigns.layer(bare))
    assert by_id(campaigns.verify(unmarked, body, spec, CAPTION))["watermark"] == "fail"
    short = directory / "endcard_00000000_gta_clip_1.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(export), "-t", "8", "-c", "copy", str(short)], check=True)
    assert by_id(campaigns.verify(short, body, spec, CAPTION))["ending_complete"] == "fail"
    silent = directory / "endcard_00000001_gta_clip_1.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(export), "-af", "volume=0", "-c:v", "copy", str(silent)], check=True)
    assert by_id(campaigns.verify(silent, body, spec, CAPTION))["ending_audio"] == "fail"


def test_the_mark_is_found_only_where_it_should_be(job):
    _, _, spec, body = job
    moved = json.loads(json.dumps(spec))
    moved["settings"]["watermark"]["position"] = "bottom-left"
    export = endcard.append(body, campaigns.layer(moved))
    assert by_id(campaigns.verify(export, body, spec, CAPTION))["watermark"] == "fail"


def test_captions_gain_what_is_missing_once():
    rules = campaigns.CampaignSettings(required_text=["autofeed.ai"], hashtags=["gta6", "#GTA6"]).model_dump()
    text = campaigns.caption("No way he lived #adventure", rules)
    assert text == "No way he lived #adventure\n\nautofeed.ai #ad #gta6"
    assert campaigns.caption(text, rules).count("#ad ") == 1
    assert {row["status"] for row in campaigns.caption_checks(text, rules)} == {"pass"}
    failed = campaigns.caption_checks("myautofeed.ai #adventure", rules)
    assert {row["status"] for row in failed} == {"fail"}


def test_the_template_names_what_is_missing_and_never_runs_without_it(tmp_path):
    template = campaigns.TEMPLATES[0]["settings"]
    assert campaigns.missing_assets(template) == ["watermark", "ending"]
    with pytest.raises(campaigns.CampaignError, match="watermark and ending"):
        campaigns.snapshot(tmp_path, tmp_path, template, preset_id="t", name="t")


@pytest.mark.parametrize("change", [
    lambda s: s["files"]["ending"].update(id="../../etc/passwd"),
    lambda s: s["files"].pop("ending"),
    lambda s: s["files"]["ending"].update(duration=float("nan")),
    lambda s: s["settings"].update(extra="x"),
])
def test_a_tampered_spec_is_refused(job, change):
    spec = json.loads(json.dumps(job[2]))
    change(spec)
    with pytest.raises(campaigns.CampaignError):
        campaigns.parse(json.dumps(spec))


def test_files_that_are_not_media_are_refused(tmp_path):
    fake = tmp_path / "x.png"
    fake.write_text("<svg onload=alert(1)>")
    for kind in campaigns.KINDS:
        with pytest.raises(campaigns.CampaignError):
            campaigns.store_asset(fake, "x.png", kind, tmp_path)
    clear = tmp_path / "clear.png"
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(clear)
    with pytest.raises(campaigns.CampaignError, match="transparent"):
        campaigns.store_asset(clear, "clear.png", "watermark", tmp_path)


def test_a_campaign_clip_is_posted_with_its_caption_and_only_where_it_may_go(job):
    _library, _directory, spec, _body = job
    spec["settings"]["platforms"] = ["tiktok", "youtube"]
    assert campaigns.for_posting(spec, ["tiktok"], "Crash!") == "Crash!\n\nautofeed.ai #ad #gta6"
    assert campaigns.for_posting(spec, ["youtube"], CAPTION) == CAPTION
    with pytest.raises(campaigns.CampaignError, match="not for instagram"):
        campaigns.for_posting(spec, ["tiktok", "instagram"], CAPTION)


@pytest.mark.parametrize("change", ["test_run", "test_file"])
def test_a_test_export_is_never_posted(job, change):
    _library, _directory, spec, _body = job
    if change == "test_run":
        spec["settings"]["test_run"] = True
    else:
        spec["files"]["ending"]["test"] = True
    with pytest.raises(campaigns.CampaignError, match="not for posting"):
        campaigns.for_posting(spec, ["tiktok"], CAPTION)


@pytest.mark.parametrize("require,af,expected", [(True, "anull", "pass"), (True, "volume=0", "fail"), (False, "volume=0", None)])
def test_a_campaign_that_needs_sound_fails_a_silent_clip(tmp_path, monkeypatch, require, af, expected):
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=8", "-f", "lavfi",
                    "-i", "sine=440:d=8:r=48000", "-af", af, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(clip)], check=True)
    spec = {"settings": {"require_audio": require}}
    monkeypatch.setattr(campaigns, "parse", lambda value: value)
    monkeypatch.setattr(campaigns, "verify", lambda *a, **k: [])
    rows = {row["id"]: row["status"] for row in clip_qa.check(clip, output_format="vertical", body_seconds=8,
                                                               campaign=spec, body=clip)["checks"]}
    assert rows.get("campaign_audio") == expected


def test_a_post_keeps_the_users_line_breaks(job):
    _library, _directory, spec, _body = job
    assert campaigns.for_posting(spec, ["tiktok"], "Line one\nLine two") == "Line one\nLine two\n\nautofeed.ai #ad #gta6"
