"""A clip exported as an editor's project (Premiere XML, FCPXML, EDL, SRT)."""
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction

import pytest

import nle_export as nle

SOURCE = nle.Source(name="talk.mp4", duration=600.0, width=1920, height=1080, fps=30.0)


def _archive(segments, source=SOURCE, canvas=(1080, 1920), **kw):
    name, payload = nle.build_archive("My clip: the bit", segments, source, *canvas, **kw)
    files = zipfile.ZipFile(io.BytesIO(payload))
    return name, {n.split("/", 1)[1]: files.read(n).decode("utf-8") for n in files.namelist()}


# --------------------------------------------------------------------------- #
# Rates and frames
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("fps", "timebase", "ntsc"), [
    (29.97, 30, True), (29.970029, 30, True), (23.976, 24, True), (59.94, 60, True),
    (25, 25, False), (30, 30, False), (None, 30, False), ("x", 30, False), (48, 48, False)])
def test_rates_map_to_broadcast_timebases(fps, timebase, ntsc):
    rate = nle.rate_for(fps)
    assert (rate.timebase, rate.ntsc) == (timebase, ntsc)


def test_cuts_are_frame_exact_and_laid_end_to_end():
    rate = nle.rate_for(29.97)
    cuts = nle.plan_cuts([{"start": 10.01, "end": 20.02}, {"start": 5.5, "end": 7.25},
                          {"start": 100, "end": 100.01}], rate)
    assert cuts[0].rec_in == 0
    for before, after in zip(cuts, cuts[1:]):
        assert after.rec_in == before.rec_out
    assert all(c.frames >= 1 for c in cuts)
    assert cuts[0].src_in == round(10.01 * 30000 / 1001)


@pytest.mark.parametrize("bad", [[], [{"start": 5, "end": 4}], [{"start": "a", "end": 3}],
                                 [{"start": -1, "end": 3}], [{"end": 3}]])
def test_invalid_segments_are_refused(bad):
    with pytest.raises(nle.NleExportError):
        nle.plan_cuts(bad, nle.rate_for(30))


def test_cuts_stay_inside_the_source():
    cuts = nle.plan_cuts([{"start": 590, "end": 640}], nle.rate_for(30), source_frames=600 * 30)
    assert cuts[0].src_out == 18000


# --------------------------------------------------------------------------- #
# Formats
# --------------------------------------------------------------------------- #
def test_archive_holds_every_format_and_a_readme():
    name, files = _archive([{"start": 10, "end": 20}, {"start": 30, "end": 35}], srt_text="1\n00:00:00,000 --> 00:00:01,000\nHi\n\n")
    stem = name[:-4]
    assert set(files) == {f"{stem}.xml", f"{stem}.fcpxml", f"{stem}.edl", f"{stem}.srt", "README.txt"}
    assert "talk.mp4" in files["README.txt"] and "relink" in files["README.txt"]
    assert "/" not in stem and ":" not in stem


def test_premiere_xml_places_each_segment_and_fills_the_frame():
    _, files = _archive([{"start": 10, "end": 20}, {"start": 30, "end": 35}], hook_text="Wait for it")
    root = ET.fromstring(next(v for k, v in files.items() if k.endswith(".xml")))
    seq = root.find("sequence")
    assert seq.findtext("duration") == str(15 * 30)
    fmt = seq.find("media/video/format/samplecharacteristics")
    assert (fmt.findtext("width"), fmt.findtext("height")) == ("1080", "1920")
    items = seq.findall("media/video/track/clipitem")
    assert [(i.findtext("start"), i.findtext("end"), i.findtext("in"), i.findtext("out")) for i in items] == [
        ("0", "300", "300", "600"), ("300", "450", "900", "1050")]
    # One file definition, then references to it.
    assert len([f for f in root.iter("file") if f.find("pathurl") is not None]) == 1
    assert items[0].find("file/pathurl").text.endswith("/talk.mp4")
    scale = items[0].find("filter/effect/parameter/value").text
    assert float(scale) == pytest.approx(1920 / 1080 * 100, abs=0.01)
    assert len(seq.findall("media/audio/track/clipitem")) == 2
    assert seq.find("marker/comment").text == "Wait for it"


def test_fcpxml_times_are_whole_frames_on_the_sequence_rate():
    source = nle.Source(name="ntsc.mov", duration=120.0, width=1920, height=1080, fps=29.97)
    _, files = _archive([{"start": 1.0, "end": 4.0}, {"start": 50, "end": 52.5}], source=source)
    root = ET.fromstring(next(v for k, v in files.items() if k.endswith(".fcpxml")))
    assert root.get("version") == "1.10"
    frame = Fraction(1001, 30000)
    seq_format = root.find("resources/format[@id='r1']")
    assert (seq_format.get("width"), seq_format.get("height")) == ("1080", "1920")
    assert root.find("resources/asset").get("format") == "r2"
    clips = root.findall(".//spine/asset-clip")
    offset = Fraction(0)
    for clip in clips:
        for key in ("offset", "start", "duration"):
            value = Fraction(clip.get(key)[:-1])
            assert (value / frame).denominator == 1, (key, value)
        assert Fraction(clip.get("offset")[:-1]) == offset
        offset += Fraction(clip.get("duration")[:-1])
        assert clip.find("adjust-conform").get("type") == "fill"
    assert Fraction(root.find(".//sequence").get("duration")[:-1]) == offset


def test_edl_is_a_cmx3600_cut_list():
    _, files = _archive([{"start": 10, "end": 20}, {"start": 3661, "end": 3662}],
                        source=nle.Source(name="long.mp4", duration=4000, width=1280, height=720, fps=25))
    text = next(v for k, v in files.items() if k.endswith(".edl"))
    lines = text.split("\r\n")
    assert lines[0].startswith("TITLE: ") and lines[1] == "FCM: NON-DROP FRAME"
    events = [l for l in lines if l[:3].isdigit()]
    assert events[0].split()[-4:] == ["00:00:10:00", "00:00:20:00", "00:00:00:00", "00:00:10:00"]
    assert events[1].split()[-4:] == ["01:01:01:00", "01:01:02:00", "00:00:10:00", "00:00:11:00"]
    assert "* FROM CLIP NAME: long.mp4" in lines


def test_a_silent_source_has_no_audio_track():
    silent = nle.Source(name="gameplay.mp4", duration=60, width=1920, height=1080, fps=60, has_audio=False)
    _, files = _archive([{"start": 1, "end": 9}], source=silent)
    root = ET.fromstring(next(v for k, v in files.items() if k.endswith(".xml")))
    assert root.find("sequence/media/audio") is None
    assert " V     C " in next(v for k, v in files.items() if k.endswith(".edl"))


def test_titles_cannot_break_out_of_the_xml_or_the_archive():
    name, payload = nle.build_archive('<x>"&\' ../../evil', [{"start": 0, "end": 2}], SOURCE, 1080, 1920)
    assert ".." not in name and "/" not in name
    names = zipfile.ZipFile(io.BytesIO(payload)).namelist()
    assert all(".." not in n.split("/") for n in names)
    xml = zipfile.ZipFile(io.BytesIO(payload)).read(next(n for n in names if n.endswith(".xml")))
    assert ET.fromstring(xml).findtext("sequence/name") == '<x>"&\' ../../evil'


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #
app = None
JOB = "0f6c1a52-3b7e-4c1d-9a55-2d8e6f1b4c70"


@pytest.fixture
def saved_job(tmp_path, monkeypatch):
    global app
    app = pytest.importorskip("app")
    from starlette.testclient import TestClient

    job = tmp_path / JOB
    job.mkdir()
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "jobs", {JOB: {"status": "completed"}})
    monkeypatch.setattr(app, "_locate_source", lambda job_id: None)

    def write(clip, words=None):
        (job / "talk_metadata.json").write_text(json.dumps({
            "shorts": [clip], "output_format": "vertical",
            "transcript": {"language": "en", "segments": [{"words": words or []}]},
        }), encoding="utf-8")
        return TestClient(app.app), job

    return write


def test_endpoint_returns_the_project_zip_with_captions(saved_job):
    client, _ = saved_job({
        "start": 10, "end": 21, "video_title_for_youtube_short": "Big reveal",
        "recipe": {"segments": [{"start": 20, "end": 21}, {"start": 10, "end": 12}]},
    }, [{"word": " One", "start": 10.1, "end": 10.4}, {"word": " Two", "start": 20.1, "end": 20.4}])
    response = client.get(f"/api/clip/{JOB}/0/project-export")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    assert 'filename="Big reveal.zip"' in response.headers["content-disposition"]
    files = zipfile.ZipFile(io.BytesIO(response.content))
    names = {n.split("/", 1)[1]: n for n in files.namelist()}
    assert {"Big reveal.xml", "Big reveal.fcpxml", "Big reveal.edl", "Big reveal.srt", "README.txt"} == set(names)
    srt = files.read(names["Big reveal.srt"]).decode()
    assert srt.index("Two") < srt.index("One")  # the recut order, on the clip's clock
    edl = files.read(names["Big reveal.edl"]).decode()
    events = [l for l in edl.split("\r\n") if l[:3].isdigit()]
    assert events[0].split()[-4:-2] == ["00:00:20:00", "00:00:21:00"]
    assert "not on the server" in files.read(names["README.txt"]).decode()


def test_endpoint_unknown_clip_and_job(saved_job):
    client, _ = saved_job({"start": 1, "end": 5})
    assert client.get(f"/api/clip/{JOB}/3/project-export").status_code == 404
    assert client.get("/api/clip/nope/0/project-export").status_code == 404


def test_cloud_free_plan_gets_the_plans_wall(saved_job, monkeypatch):
    client, _ = saved_job({"start": 1, "end": 5})
    monkeypatch.setattr(app, "BILLING_ENABLED", True)

    async def free_user(request):
        return type("U", (), {"plan": "free", "entitled": True})()
    monkeypatch.setattr(app, "_user_from_request", free_user)
    response = client.get(f"/api/clip/{JOB}/0/project-export")
    assert response.status_code == 402
    assert response.json()["detail"]["error"] == app.PROJECT_EXPORT_WALL
