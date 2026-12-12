"""The viral edit (cold open, punch-in, dead air, emoji, sound effects) and the
streamer stack layout. Planning and graph building are pure; one real render
on synthetic footage checks the encode end to end."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

import facecam
import framing
import layout_ranges
import punch_in
import recut
import sfx
import subtitles
import viral_edit as ve

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _words(*spans):
    return [{"w": f"w{i}", "s": s, "e": e} for i, (s, e) in enumerate(spans)]


# --- planning ---------------------------------------------------------------

def test_cold_open_teases_the_peak_then_plays_the_setup():
    p = ve.plan(100.0, 140.0, peak=125.0)
    assert p["teaser"] and p["segments"][0] == (124.3, 126.4)
    assert p["segments"][1] == (100.0, 140.0)
    assert p["teaser_length"] == pytest.approx(2.1)
    # The peak plays twice: in the teaser, then again with its context.
    assert p["peak_out"] == [pytest.approx(0.7), pytest.approx(2.1 + 25.0)]
    assert p["duration"] == pytest.approx(42.1)


@pytest.mark.parametrize("peak", [None, 103.0, 139.5])
def test_no_cold_open_without_room_for_it(peak):
    p = ve.plan(100.0, 140.0, peak=peak)
    assert not p["teaser"] and p["segments"] == [(100.0, 140.0)]


def test_cold_open_can_be_switched_off():
    assert not ve.plan(100.0, 140.0, peak=125.0, cold_open=False)["teaser"]


def test_dead_air_tightens_long_gaps_but_never_near_the_peak():
    words = _words((100, 101), (101.2, 102), (106, 107),      # 4 s gap at 102-106
                   (119, 120), (127, 128), (128.2, 129))      # 7 s gap at 120-127 holds the peak
    cuts = ve.dead_air(words, 100.0, 140.0, peak=124.0)
    assert cuts == [(102.35, 105.65)]
    p = ve.plan(100.0, 140.0, peak=124.0, words=words, cold_open=False)
    assert p["segments"] == [(100.0, 102.35), (105.65, 140.0)]
    assert p["peak_out"] == [pytest.approx(124.0 - 100.0 - 3.3)]


def test_dead_air_needs_words_and_respects_its_budget():
    assert ve.dead_air([], 0, 60, None) == []
    words = _words((0, 1), (10, 11), (20, 21), (30, 31), (40, 41))   # four 9 s gaps
    cuts = ve.dead_air(words, 0, 60, None)
    assert sum(b - a for a, b in cuts) <= ve.DEAD_AIR_MAX_SHARE * 60 + 1e-6
    assert len(cuts) == 1


def test_dead_air_keeps_editor_sized_segments_at_both_clip_edges():
    words = _words((10, 10.08), (12.4, 12.7), (27.3, 27.6), (29.92, 30))
    plan = ve.plan(10, 30, peak=20, words=words)
    assert plan["cuts"] == [(10.5, 12.05), (27.95, 29.5)]
    assert plan["segments"] == [(19.3, 21.4), (10, 10.5), (12.05, 27.95), (29.5, 30)]
    segments = [{"start": start, "end": end} for start, end in plan["segments"]]
    assert recut.normalize_segments(segments) == segments


def test_find_peak_prefers_the_hype_engines_peak_inside_the_clip():
    assert ve.find_peak("x.mp4", 100, 140, hint=120) == 120.0


def test_emoji_for_reaction_words_spaced_and_limited():
    vwords = [{"word": " No", "start": 1.0}, {"word": " way!", "start": 1.3},
              {"word": " haha", "start": 2.0},                 # too close to the first
              {"word": " bro", "start": 6.0}, {"word": " let's", "start": 10.0},
              {"word": " go", "start": 10.2}, {"word": " what", "start": 14.0},
              {"word": " wait", "start": 18.0}]
    cues = ve.emoji_cues(vwords, duration=30)
    assert cues == [(1.0, "😱"), (6.0, "💀"), (10.0, "🔥"), (14.0, "😳")]


def test_a_laughing_streamer_gets_a_laugh_on_the_peak():
    assert ve.emoji_cues([], peak_out=[0.7, 26.6], laughing=True, duration=30) == [(0.7, "😂"), (26.6, "😂")]


@needs_ffmpeg
def test_fixed_canvas_zoom_reaches_the_beat_and_returns_to_full_frame():
    width, height = 160, 90
    effect = punch_in.fixed_zoom_filter(width, height, 30, [1.0], max_zoom=1.2)
    frames = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=30:d=4",
        "-vf", f"drawbox=x=26:y=40:w=10:h=10:color=white:t=fill,{effect}", "-pix_fmt", "gray",
        "-threads", "1", "-f", "rawvideo", "pipe:1",
    ], timeout=20)

    def edge(frame):
        offset = (frame * height + 45) * width
        return next(x for x, pixel in enumerate(frames[offset:offset + width]) if pixel > 180)

    assert len(frames) == width * height * 120
    assert edge(15) == edge(105) == 26
    assert 13 <= edge(45) <= 18


def test_options_follow_the_flags(monkeypatch):
    monkeypatch.delenv("CLIP_VIRAL_EDIT", raising=False)
    monkeypatch.setenv("CLIP_SFX", "0")
    opts = ve.options()
    assert opts["cold_open"] and opts["punch"] and not opts["sfx"]
    monkeypatch.setenv("CLIP_VIRAL_EDIT", "0")
    assert not any(ve.options().values())


# --- the filter graph ---------------------------------------------------------

def test_build_concatenates_segments_and_mixes_sound_effects(tmp_path):
    inputs, graph = ve.build(
        source="src.mkv", base=10.0, span=40.0, segments_rel=[(25.3, 27.4), (1.0, 31.0)],
        layout_graph="[0:v]scale=1080:1920[v]", zoom_filter=None,
        emoji_inputs=[(tmp_path / "e.png", 455, 576, 0.7, 1.8)],
        sfx_inputs=[(tmp_path / "boom.wav", 26.55, 0.8)], audio=True,
        output_fps=60000 / 1001)
    assert inputs[:12] == ["-ss", "34.3000", "-t", "3.6000", "-i", "src.mkv",
                           "-ss", "10.0000", "-t", "31.5000", "-i", "src.mkv"]
    assert "[0:v]trim=start=1.0000:end=3.1000" in graph
    assert "[1:a]atrim=start=1.0000:end=31.0000" in graph
    assert "[v0][a0][v1][a1]concat=n=2:v=1:a=1[joined][acat]" in graph
    assert "[joined]fps=60000/1001[cat]" in graph
    assert "[cat]scale=1080:1920[v]" in graph
    assert "[v][2:v]overlay=x=455:y=576:enable='between(t,0.700,1.800)'[e2]" in graph
    assert "[3:a]adelay=26550:all=1,volume=0.80[x0]" in graph
    assert "amix=inputs=2:normalize=0:duration=first" in graph and "loudnorm" in graph
    assert graph.endswith("aresample=48000,asetpts=N/SR/TB[aout]") and "[e2]format=yuv420p[vout]" in graph


def test_build_single_segment_without_audio():
    _, graph = ve.build(source="s.mp4", base=0.0, span=31.0, segments_rel=[(0.5, 30.5)],
                        layout_graph="[0:v]null[v]", zoom_filter=None, emoji_inputs=[], sfx_inputs=[], audio=False)
    assert "concat" not in graph and "atrim" not in graph and "[aout]" not in graph
    assert graph.startswith("[0:v]trim=start=0.5000:end=30.5000,setpts=PTS-STARTPTS[cat]")


# --- the streamer stack ---------------------------------------------------------

CAM = {"box": (0, 432, 390, 219), "face": (169, 522, 51, 71)}


def test_stack_layout_crops_inside_the_overlay_and_keeps_the_game_clear_of_it():
    g = facecam.stack_layout(1920, 1080, 1080, 1920, CAM)
    cw, ch, cx, cy = g["cam_crop"]
    assert g["cam_h"] + g["game_h"] == 1920
    assert 0 <= cx and cx + cw <= 390 and 432 <= cy and cy + ch <= 432 + 219 + 1
    shown = (g["card"]["w"], g["card"]["h"]) if g["card"] else (1080, g["cam_h"])
    assert abs(cw / ch - shown[0] / shown[1]) < 0.03              # no stretch
    assert g["cam_scale"] <= 2.5 * 1.12                           # never blown up past its pixels
    gw, gh, gx, gy = g["game_crop"]
    assert gx >= 390 and gx + gw <= 1920 and gh == 1080          # the webcam is not shown twice
    assert abs(gw / gh - 1080 / g["game_pic_h"]) < 0.01


def test_stack_layout_gives_up_when_the_game_crop_would_show_the_webcam():
    centre_cam = {"box": (700, 300, 520, 400), "face": (900, 380, 80, 100)}
    assert facecam.stack_layout(1920, 1080, 1080, 1920, centre_cam) is None


def test_stack_filtergraph_zooms_only_the_camera_band():
    g = facecam.stack_layout(1920, 1080, 1080, 1920, CAM)
    zoom = punch_in.fixed_zoom_filter(1080, g["cam_h"], 60, [1.0], max_zoom=1.22)
    graph = facecam.stack_filtergraph(g, 1080, 1920, cam_zoom_filter=zoom)
    assert graph.startswith("[0:v]split=") and graph.endswith("[v]")
    assert "vstack=inputs=2" in graph and graph.count("zoompan=") == 1
    assert f"s=1080x{g['cam_h']}:fps=60/1,setsar=1[cam]" in graph


def test_persistent_face_ignores_faces_that_move():
    webcam = (100.0, 500.0, 50.0, 70.0, 0.9)
    frames = [[webcam, (300.0 + 90 * i, 200.0 + 40 * i, 60.0, 80.0, 0.95)] for i in range(10)]
    assert facecam._persistent_faces(frames, 1280) == [webcam[:4]]
    assert facecam._persistent_faces([[f[1]] for f in frames], 1280) == []


def test_the_vendored_model_is_the_pinned_one():
    assert facecam.model_available()


def test_streamer_is_a_gameplay_framing(monkeypatch):
    assert framing.gameplay_like("streamer") and framing.gameplay_like("gameplay")
    assert not framing.gameplay_like("auto") and not framing.gameplay_like("legacy")
    assert "streamer" in framing.FRAMING_METHODS


def test_stack_captions_sit_on_the_seam():
    ranges = layout_ranges.normalise([(0, 30, "STACK", None, {"seam": 0.34, "caption_y": 0.34})])
    assert layout_ranges.split_ranges(ranges) == [(0.0, 30.0, 0.34)]


# --- captions that pop ------------------------------------------------------------

def test_emphasis_words_get_their_own_colour(tmp_path):
    transcript = {"segments": [{"start": 0, "end": 3, "text": "no way bro okay", "words": [
        {"word": " no", "start": 0.0, "end": 0.4}, {"word": " way", "start": 0.4, "end": 0.8},
        {"word": " bro", "start": 0.8, "end": 1.2}, {"word": " okay", "start": 1.2, "end": 1.6}]}]}
    path = tmp_path / "c.ass"
    style = subtitles.STREAM_CAPTION_STYLE
    assert subtitles.generate_ass(transcript, 0, 3, str(path), max_chars=style["max_chars"],
                                  effect="pop", uppercase=True, highlight_color="#FFE500",
                                  emphasis_color=style["emphasis_color"])
    text = path.read_text(encoding="utf-8-sig")
    emph = subtitles._hex_to_ass_inline_color("#FF4D4D")
    assert f"{{\\c{emph}}}NO" in text and f"{{\\c{emph}}}BRO" in text
    assert f"{{\\c{emph}}}OKAY" not in text
    plain = tmp_path / "p.ass"
    subtitles.generate_ass(transcript, 0, 3, str(plain), effect="pop")
    assert emph not in plain.read_text(encoding="utf-8-sig")


# --- sound effects -------------------------------------------------------------------

def test_sound_effects_are_synthesised_once(tmp_path, monkeypatch):
    monkeypatch.setenv("SFX_CACHE_DIR", str(tmp_path))
    for name in ("boom", "whoosh", "hit"):
        path = sfx.path(name)
        assert path and path.endswith(f"{name}-v{sfx.VERSION}.wav")
    first = open(sfx.path("boom"), "rb").read()
    assert open(sfx.path("boom"), "rb").read() == first
    assert sfx.path("airhorn") is None


def test_sound_effect_placements_follow_the_edit():
    teased = ve.plan(100.0, 140.0, peak=125.0)
    assert [(round(t, 2), name) for t, name, _ in sfx.placements(teased)] == [
        (0.0, "hit"), (1.8, "whoosh"), (27.05, "boom")]
    plain = ve.plan(100.0, 140.0, peak=125.0, cold_open=False)
    assert [name for _, name, _ in sfx.placements(plain)] == ["boom"]
    assert sfx.placements(ve.plan(100.0, 140.0)) == []


# --- a real render ----------------------------------------------------------------------

@pytest.mark.parametrize("steady_fails", [False, True])
def test_zoom_retry_preserves_the_edit_and_only_publishes_a_complete_file(tmp_path, monkeypatch, steady_fails):
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"prior")
    monkeypatch.setattr(ve, "_probe", lambda _path: (640, 360, 60, False))
    monkeypatch.setattr(ve, "choose_layout", lambda *_a, **_kw: {
        "kind": "gameplay", "geometry": None, "crop": None, "cam": None, "focus": "gameplay", "notes": [],
    })
    monkeypatch.setattr("ffmpeg_utils.cut_rate_filter", lambda _path: None)
    monkeypatch.setattr("ffmpeg_utils.video_encode_args", lambda _quality: ["-c:v", "libx264"])
    attempts = []

    def encode(argv, **_kwargs):
        assert output.read_bytes() == b"prior"
        graph = argv[argv.index("-filter_complex") + 1]
        attempts.append(graph)
        succeeded = len(attempts) == 2 and not steady_fails
        Path(argv[-1]).write_bytes(b"new" if succeeded else b"partial")
        return subprocess.CompletedProcess(argv, 0 if succeeded else -11, stderr=b"")

    monkeypatch.setattr(ve.subprocess, "run", encode)
    options = {"cold_open": True, "punch": True, "dead_air": False, "emoji": False, "sfx": False}
    if steady_fails:
        with pytest.raises(RuntimeError, match="exit -11"):
            ve.render("source.mp4", output, aspect=9 / 16, start=0, end=16, peak_hint=10, settings=options)
    else:
        result = ve.render("source.mp4", output, aspect=9 / 16, start=0, end=16, peak_hint=10, settings=options)
        assert result["segments"] == [{"start": 9.3, "end": 11.4}, {"start": 0, "end": 16}]
    assert "zoompan" in attempts[0] and "zoompan" not in attempts[1]
    assert all("concat=n=2" in graph for graph in attempts)
    assert output.read_bytes() == (b"prior" if steady_fails else b"new")
    assert not list(tmp_path.glob(".gameplay-render-*"))


@needs_ffmpeg
def test_render_end_to_end_on_synthetic_footage(tmp_path, monkeypatch):
    monkeypatch.setenv("SFX_CACHE_DIR", str(tmp_path / "sfx"))
    src = tmp_path / "game.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=40",
        "-f", "lavfi", "-i", "sine=frequency=700:sample_rate=16000:duration=40,volume=0.05",
        "-f", "lavfi", "-i", "sine=frequency=2200:sample_rate=16000:duration=2,volume=0.9,adelay=25000,apad=whole_dur=40",
        "-filter_complex", "[1][2]amix=inputs=2:normalize=0[a]", "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)], check=True)
    out = tmp_path / "edit.mp4"
    result = ve.render(str(src), str(out), aspect=9 / 16, start=5.0, end=37.0, layout="streamer",
                       workdir=str(tmp_path))
    assert result["teaser"] and 24.0 <= result["peak"] <= 28.0
    assert result["layout"] == "gameplay"                 # no webcam in a test pattern
    assert [s["sound"] for s in result["sfx"]] == ["hit", "whoosh", "boom"]
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                       str(out)], capture_output=True, check=True).stdout)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    audio = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert audio["sample_rate"] == "48000"
    assert abs(float(probe["format"]["duration"]) - result["duration"]) < 0.15
    assert layout_ranges.read(str(out))[0]["layout"] == "gameplay"
    assert not list(tmp_path.glob(".edit.*"))               # command files cleaned up


# --- a condensed moment (moment_bounds.condense) -----------------------------

def test_a_jump_is_left_out_whatever_the_settings():
    p = ve.plan(98.5, 137.0, peak=134.5, cold_open=False, dead_air_cuts=False, limits=(10, 15),
                jumps=[(103.733, 127.282)])
    assert p["segments"] == [(98.5, 103.733), (127.282, 137.0)]
    assert p["duration"] == pytest.approx(14.951, abs=0.01)
    assert p["peak_out"] == [pytest.approx(5.233 + 134.5 - 127.282, abs=0.01)]
    assert p["cuts"] == [(103.733, 127.282)]


def test_dead_air_never_cuts_into_a_jump_and_its_budget_counts_the_jump():
    words = _words((100.0, 100.5), (110.0, 110.5), (120.0, 120.5), (130.0, 130.4))
    p = ve.plan(98.0, 136.0, peak=133.0, words=words, cold_open=False, limits=(10, 30), jumps=[(104.0, 121.0)])
    for a, b in p["cuts"]:
        assert b <= 104.0 or a >= 121.0 or (a, b) == (104.0, 121.0)
    assert p["duration"] >= 10
