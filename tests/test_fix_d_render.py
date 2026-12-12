"""Regression tests for the area D audit findings (render, layouts, editor
filters): D-01 streamer twice, D-02 option-from-file filters, D-03 music read
back from metadata, D-04 hook fonts, D-05 pro mode cleanup, D-06 the 1px
facecam edge, D-08 crop overrides of inf/nan."""
import math
import os
import random
import shutil
import subprocess
import textwrap
import time

import pytest

import composition
import editor
import hooks
import music
import pro_mode
import reframe_v2

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


# --- D-01 / D-06: composition --------------------------------------------

def _random_cam(rng, w, h):
    bw = rng.randint(80, int(w * 0.6))
    bh = rng.randint(60, int(h * 0.6))
    bx = rng.choice([0, w - bw, rng.randint(0, w - bw)])
    by = rng.choice([0, h - bh, rng.randint(0, h - bh)])
    fw = rng.randint(max(8, bw // 8), max(9, bw // 2))
    fh = rng.randint(max(8, bh // 8), max(9, int(bh * 0.7)))
    fx = rng.randint(bx, bx + bw - fw)
    fy = rng.randint(by, by + bh - fh)
    return {"box": (bx, by, bw, bh), "face": (fx, fy, fw, fh), "avoid": (bx, by, bw, bh)}


def test_d01_a_small_interior_webcam_is_not_shown_in_the_game_band():
    # 200x150 webcam inside a 1382-wide crop was under "2% of the crop".
    box, face = (1500, 600, 200, 150), (1570, 630, 60, 70)
    g = composition.stack(1920, 1080, 1080, 1920, {"box": box, "face": face, "avoid": box},
                          focus="gameplay")
    assert g is not None, "a layout clear of the webcam exists and must be kept"
    gw, gh, gx, gy = g["game_crop"]
    assert composition._overlap((gx, gy, gw, gh), box) == 0


def test_d01_d06_random_stacks_never_show_the_webcam_twice():
    rng = random.Random(7)
    stacks = 0
    for _ in range(4000):
        w, h = rng.choice([(1920, 1080), (1280, 720), (2560, 1440), (854, 480), (3840, 2160),
                           (1921, 1081)])
        out_w, out_h = rng.choice([(1080, 1920), (720, 1280)])
        cam = _random_cam(rng, w, h)
        if rng.random() < 0.3:   # facecam.avoid_region returns floats
            cam["avoid"] = tuple(v + rng.random() * 0.9 for v in cam["avoid"])
        focus = rng.choice(["streamer", "balanced", "gameplay"])
        g = composition.stack(w, h, out_w, out_h, cam, focus=focus)
        if not g:
            continue
        stacks += 1
        gw, gh, gx, gy = g["game_crop"]
        assert composition._overlap((gx, gy, gw, gh), cam["avoid"]) == 0, (cam, g)
        assert gx >= 0 and gx + gw <= w and gw >= 2 and gw % 2 == 0 and gx % 2 == 0
        # The picture is not stretched by the snap off the webcam.
        assert abs((gw / gh) / (out_w / g["game_pic_h"]) - 1) < 0.02, (cam, g)
        # D-06: the facecam crop never takes a pixel from outside the overlay.
        cw, ch, cx, cy = g["cam_crop"]
        bx, by, bw, bh = cam["box"]
        assert cx >= bx and cy >= by and cx + cw <= bx + bw and cy + ch <= by + bh, (cam, g)
        assert g["cam_h"] + g["game_h"] == out_h
    assert stacks > 1000


def test_d01_no_layout_only_when_none_fits():
    # A webcam spanning the middle of the frame leaves no full-height crop.
    box = (500, 0, 900, 1080)
    cam = {"box": box, "face": (850, 300, 200, 260), "avoid": box}
    assert composition.stack(1920, 1080, 1080, 1920, cam, focus="balanced") is None


def test_d06_odd_overlay_edge_rounds_inside():
    cam = {"box": (612, 507, 668, 213), "face": (800, 540, 120, 140),
           "avoid": (612, 507, 668, 213)}
    part = composition.cam_band(1080, 1920, cam, composition.profile("balanced"))
    if part is None:
        pytest.skip("this overlay gives no band")
    cw, ch, cx, cy = part["cam_crop"]
    assert cx >= 612 and cy >= 507 and cx % 2 == 0 and cy % 2 == 0
    assert cx + cw <= 612 + 668 and cy + ch <= 507 + 213


# --- D-02: editor allowlist ----------------------------------------------

@pytest.mark.parametrize("s", [
    "eq=/contrast=/etc/hostname",
    "scale=/w=/etc/hostname",
    "eq=contrast=1:/brightness=/proc/self/environ",
    "eq=contrast=1: /brightness=/etc/hostname",
    "eq='/contrast'=/etc/hostname",
    "eq=contrast='/etc/hostname'",
    "hue=s=0,eq=/saturation=/tmp/x",
])
def test_d02_allowlist_refuses_option_from_file(s):
    assert editor.VideoEditor._touches_files(s)


def test_d02_built_filters_still_run():
    import edit_builder
    samples = [
        "eq=contrast=1.20:saturation=1.10:enable='between(t,1.00,2.00)'",
        "hue=s=0:enable='between(t,1.00,2.00)'",
        "vignette=angle=PI/4.5:enable='between(t,1.00,2.00)'",
        "zoompan=z='min(zoom+0.0015,1.5)':x='iw/2-(iw/zoom)/2':y='ih*0.4-(ih/zoom)/2'"
        ":d=1:fps=30:s=1080x1920",
        "scale=1080:1920,setsar=1,format=yuv420p",
    ]
    for kind in edit_builder.EFFECT_LIMITS:
        built, _ = edit_builder.build_filter_string(
            [{"type": kind, "start": 1.0, "end": 3.0, "strength": 0.6}], 10.0, 30, 1080, 1920)
        if built:
            samples.append(built)
    assert len(samples) > 5
    for s in samples:
        assert not editor.VideoEditor._touches_files(s), s


# --- D-03: music settings read back from metadata ------------------------

IDENT = "0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize("config", [
    None, "x", [],
    {"asset_id": "../x", "volume": 0.1, "offset": 0, "ducking": True},
    {"asset_id": IDENT, "volume": "0.15[qq];amovie=/etc/hostname[zz]", "offset": 0, "ducking": False},
    {"asset_id": IDENT, "volume": float("nan"), "offset": 0, "ducking": True},
    {"asset_id": IDENT, "volume": 3.0, "offset": 0, "ducking": True},
    {"asset_id": IDENT, "volume": 0.1, "offset": float("inf"), "ducking": True},
    {"asset_id": IDENT, "volume": 0.1, "offset": "1;x", "ducking": True},
    {"asset_id": IDENT, "volume": 0.1, "offset": -1, "ducking": True},
    {"asset_id": IDENT, "volume": True, "offset": 0, "ducking": True},
    {"asset_id": IDENT, "volume": 0.1, "offset": 0, "ducking": "no"},
])
def test_d03_music_settings_refuse_bad_values(config):
    with pytest.raises(ValueError):
        music.settings(config)


def test_d03_music_settings_keep_valid_values():
    got = music.settings({"asset_id": IDENT, "volume": 0.2, "offset": 12, "ducking": False})
    assert got == {"asset_id": IDENT, "volume": 0.2, "offset": 12.0, "ducking": False}
    assert music.settings({"asset_id": IDENT})["volume"] == 0.15


def test_d03_render_refuses_before_running_ffmpeg(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("ffmpeg must not run with an unchecked value")
    monkeypatch.setattr(music.subprocess, "run", boom)
    monkeypatch.setattr(music.export_quality, "inspect", boom)
    with pytest.raises(ValueError):
        music.render(str(tmp_path / "clip.mp4"),
                     {"asset_id": IDENT, "offset": 0, "ducking": False,
                      "volume": "0.15[qq];amovie=/etc/hostname[zz];[qq][zz]amix=inputs=2"})


# --- D-04: hook fonts -----------------------------------------------------

def test_d04_font_dir_is_next_to_the_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    here = os.path.dirname(os.path.abspath(hooks.__file__))
    assert hooks.FONT_DIR == os.path.join(here, "fonts")
    for path, _ in hooks.HOOK_FONTS.values():
        assert os.path.isabs(path) and os.path.isfile(path), path


def test_d04_bundled_font_matches_the_pinned_hash():
    import hashlib
    with open(hooks.FONT_PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == hooks.FONT_SHA256


def test_d04_no_download_when_the_font_ships(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("no download while the bundled font exists")
    monkeypatch.setattr(hooks.urllib.request, "urlopen", no_network)
    hooks.download_font_if_needed()


class _Response:
    def __init__(self, data):
        self.data = data

    def read(self, n=-1):
        return self.data if n < 0 else self.data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_d04_download_is_verified_and_has_a_timeout(tmp_path, monkeypatch, capsys):
    target = tmp_path / "fonts" / "NotoSerif-Bold.ttf"
    monkeypatch.setattr(hooks, "FONT_DIR", str(target.parent))
    monkeypatch.setattr(hooks, "FONT_PATH", str(target))
    seen = {}

    def fake(req, timeout=None):
        seen["timeout"] = timeout
        return _Response(b"not the font")
    monkeypatch.setattr(hooks.urllib.request, "urlopen", fake)
    hooks.download_font_if_needed()
    assert seen["timeout"] and seen["timeout"] > 0
    assert not target.exists() and not list(target.parent.iterdir())
    assert "does not match" in capsys.readouterr().out

    real = os.path.join(os.path.dirname(os.path.abspath(hooks.__file__)), "fonts", "NotoSerif-Bold.ttf")
    with open(real, "rb") as f:
        good = f.read()
    monkeypatch.setattr(hooks.urllib.request, "urlopen", lambda req, timeout=None: _Response(good))
    hooks.download_font_if_needed()
    assert target.read_bytes() == good


def test_d04_default_font_fallback_is_logged(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(hooks.HOOK_FONTS, "anton", (str(tmp_path / "missing.ttf"), 0.08))
    hooks.create_hook_image("Hello", 540, str(tmp_path / "hook.png"), font="anton")
    assert "PIL's default" in capsys.readouterr().out


# --- D-05: pro mode cleanup -----------------------------------------------

def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); read its state.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ", 1)[1][0] != "Z"
    except OSError:
        return False


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="POSIX process groups")
def test_d05_timeout_stops_the_encoder_and_removes_temp_files(tmp_path, monkeypatch):
    # A stand-in child: writes its temp WAV and partial output like render()
    # does, starts a long-lived "encoder", then hangs.
    script = tmp_path / "fake_pro.py"
    script.write_text(textwrap.dedent("""
        import os, subprocess, sys, time
        out = sys.argv[2]
        folder = os.path.dirname(out)
        open(os.path.join(folder, f"temp_pro_{os.getpid()}_1.wav"), "wb").write(b"x" * 10)
        open(out, "wb").write(b"partial")
        enc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        open(os.path.join(folder, "encoder.pid"), "w").write(str(enc.pid))
        time.sleep(120)
    """))
    monkeypatch.setattr(pro_mode, "__file__", str(script))
    monkeypatch.setattr(pro_mode, "RENDER_TIMEOUT_SECONDS", 3)
    monkeypatch.setenv("PRO_LOCK_DIR", str(tmp_path / "locks"))
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="timed out"):
        pro_mode.run(str(tmp_path / "clip.mp4"), str(out))
    enc_pid = int((tmp_path / "encoder.pid").read_text())
    for _ in range(50):
        if not _alive(enc_pid):
            break
        time.sleep(0.1)
    assert not _alive(enc_pid), "the encoder outlived the timed-out render"
    assert not out.exists()
    assert not [p for p in os.listdir(tmp_path) if p.startswith("temp_pro_")]


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_d05_failed_look_leaves_no_output_wav_or_encoder(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:r=30:d=3",
                    "-f", "lavfi", "-i", "sine=f=440:d=3:r=48000", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)], check=True)
    started = []
    real_popen = pro_mode.subprocess.Popen

    def tracking_popen(*a, **k):
        p = real_popen(*a, **k)
        started.append(p)
        return p

    class BrokenLook:
        def __init__(self, *a, **k):
            raise RuntimeError("no segmenter")

    monkeypatch.setattr(pro_mode, "face_track", lambda *a, **k: [])
    monkeypatch.setattr(pro_mode, "Look", BrokenLook)
    monkeypatch.setattr(pro_mode.subprocess, "Popen", tracking_popen)
    words = [{"w": "word", "s": i * 0.5, "e": i * 0.5 + 0.4} for i in range(6)]
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="no segmenter"):
        pro_mode.render(str(clip), str(out), words)
    assert started and all(p.poll() is not None for p in started)
    assert not out.exists()
    assert not [p for p in os.listdir(tmp_path) if p.startswith("temp_pro_")]


# --- D-08: crop overrides read back from metadata -------------------------

@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), "inf", "nan",
                                 True, "x", None, [0.5]])
def test_d08_malformed_single_override_is_skipped(bad):
    xs = [100] * 10
    strategies = ["GENERAL"]
    out_xs, out_s = reframe_v2.apply_crop_overrides(xs, strategies, [(0, 10)], {0: bad},
                                                    608, 1920, 1080)
    assert out_xs == [100] * 10 and out_s == ["GENERAL"]


@pytest.mark.parametrize("half", [float("inf"), {"x": float("nan")}, {"x": 0.5, "y": float("inf")}])
def test_d08_malformed_split_override_is_skipped(half):
    splits = {}
    xs, strategies = reframe_v2.apply_crop_overrides(
        [100] * 10, ["GENERAL"], [(0, 10)], {0: {"top": half, "bottom": 0.5}}, 608, 1920, 1080,
        splits=splits)
    assert splits == {} and strategies == ["GENERAL"] and xs == [100] * 10


def test_d08_valid_overrides_still_apply():
    xs, strategies = reframe_v2.apply_crop_overrides([100] * 10, ["GENERAL"], [(0, 10)], {0: 0.5},
                                                     608, 1920, 1080)
    assert xs == [656] * 10 and strategies == ["TRACK"]
    xs, strategies = reframe_v2.apply_crop_overrides([100] * 10, ["GENERAL"], [(0, 10)], {0: 7.0},
                                                     608, 1920, 1080)
    assert xs == [1920 - 608] * 10 and math.isfinite(xs[0])
