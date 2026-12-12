"""The streamer's camera as the whole picture (facecam.camera_crop): cropped to
the output's shape around the people instead of letterboxed between blur, and
never when the picture is gameplay, an overlay, or a crowd."""
import pytest

import composition_check
import facecam
import viral_edit

W, H = 1280, 720            # analysis size of a 16:9 source
CROP = 404                  # 720 * 1080 / 1920, even, rounded down


def face(x, w=200, y=200):
    return (x, y, w, w * 1.4, 0.93)


def samples(*xs, w=200):
    return [[face(x, w)] for x in xs]


def test_a_full_screen_camera_is_cropped_around_the_streamer():
    x, w = facecam.camera_crop(samples(280, 266, 276, 240, 240, 269, 270, 265), W, H, 1080, 1920)
    assert w == CROP and x <= 240 and x + w >= 266 + 200


def test_a_streamer_who_sways_is_framed_on_the_middle_of_where_they_go():
    """Measured on a stream: the face went from 309 to 517 px; centred on the
    median it was whole in 5 of 8 samples, on the middle of its range in all."""
    found = samples(452, 526, 323, 425, 309, 314, 459, 517, w=230)
    x, w = facecam.camera_crop(found, W, H, 1080, 1920)
    assert sum(min(x + w, a + 230) - max(x, a) >= 0.75 * 230 for a in (452, 526, 323, 425, 309, 314, 459, 517)) == 8


def test_a_streamer_leaning_out_for_a_moment_is_still_cropped():
    assert facecam.camera_crop(samples(280, 266, 276, 240, 240, 269, -5, 439), W, H, 1080, 1920)


def test_a_streamer_moving_around_the_room_keeps_the_full_picture():
    assert facecam.camera_crop(samples(50, 1000, 60, 990, 400, 1020, 40, 700), W, H, 1080, 1920) is None


def test_a_clip_that_cuts_to_the_game_keeps_the_full_picture():
    found = samples(280, 266, 276, 240, 240, 269, 270)
    assert facecam.camera_crop(found + [[]], W, H, 1080, 1920) is None
    assert facecam.camera_crop(found + [[face(1100, w=60)]], W, H, 1080, 1920) is None   # the webcam in the corner


@pytest.mark.parametrize("found", [
    samples(*([1110] * 8), w=110),        # an overlay in the corner the detector was unsure of
    samples(*([600] * 8), w=60),          # small faces: a character or a crowd, not a camera shot
    [[face(200), face(800)]] * 8,         # two people further apart than the crop
    [],
])
def test_what_is_not_one_camera_shot_is_not_cropped(found):
    assert facecam.camera_crop(found, W, H, 1080, 1920) is None


def test_a_square_or_landscape_output_needs_no_camera_crop():
    assert facecam.camera_crop(samples(*([600] * 8)), W, H, 1920, 1080) is None
    x, w = facecam.camera_crop(samples(*([500] * 8)), W, H, 1080, 1080)
    assert w == 720


def test_the_camera_crop_fills_the_frame_and_is_described_as_such():
    graph, fg_h = __import__("reframe_v2").gameplay_filtergraph(1920, 1080, 1080, 1920, (530, facecam._crop_width(1920, 1080, 1080, 1920)))
    assert fg_h == 1920 and "crop=w=606:h=1080:x=530" in graph
    chosen = {"kind": "gameplay", "crop": (530, 606), "focus": "camera",
              "cam": {"box": (0, 0, 900, 900), "face": (0, 0, 300, 300), "confident": False}, "notes": []}
    described = composition_check.describe(chosen, 1920, 1080, 1080, 1920)
    assert described["fill_share"] == 0.0 and described["flags"] == []


def test_choose_layout_uses_the_camera_shot_only_without_a_confident_overlay(monkeypatch):
    monkeypatch.delenv("CLIP_CONTENT_TYPE", raising=False)
    calls = []
    monkeypatch.setattr(facecam, "camera_shot", lambda *a, **k: calls.append(a) or (530, 606))
    monkeypatch.setattr(facecam, "detect", lambda *a, **k: None)
    chosen = viral_edit.choose_layout("s.mp4", start=10, end=30, origin=0, orig_w=1920, orig_h=1080,
                                      out_w=1080, out_h=1920, layout="streamer")
    assert chosen["crop"] == (530, 606) and chosen["focus"] == "camera" and calls

    confident = {"box": (1500, 700, 400, 300), "avoid": (1500, 700, 400, 300), "face": (1600, 750, 100, 120),
                 "people": (1600, 750, 100, 120), "source_size": (1920, 1080), "confident": True, "faces": 1}
    monkeypatch.setattr(facecam, "detect", lambda *a, **k: confident)
    calls.clear()
    chosen = viral_edit.choose_layout("s.mp4", start=10, end=30, origin=0, orig_w=1920, orig_h=1080,
                                      out_w=1080, out_h=1920, layout="gameplay")
    assert chosen["focus"] != "camera" and not calls

    # A game with no webcam: a cutscene close-up is a face too, and stays the game.
    monkeypatch.setattr(facecam, "detect", lambda *a, **k: None)
    monkeypatch.setenv("CLIP_CONTENT_TYPE", "gaming")
    chosen = viral_edit.choose_layout("s.mp4", start=10, end=30, origin=0, orig_w=1920, orig_h=1080,
                                      out_w=1080, out_h=1920, layout="gameplay")
    assert chosen["focus"] != "camera" and not calls
    monkeypatch.setenv("CLIP_CONTENT_TYPE", "streamer")
    chosen = viral_edit.choose_layout("s.mp4", start=10, end=30, origin=0, orig_w=1920, orig_h=1080,
                                      out_w=1080, out_h=1920, layout="gameplay")
    assert chosen["focus"] == "camera" and calls


def test_a_cinematic_moment_gets_no_punch_boom_or_sticker(monkeypatch):
    for name in ("CLIP_VIRAL_EDIT", "CLIP_PUNCH", "CLIP_SFX", "CLIP_EMOJI", "CLIP_COLD_OPEN", "CLIP_DEAD_AIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLIP_CONTENT_TYPE", "gamingfunny")
    assert viral_edit.options("funny") == viral_edit.options() == {
        "cold_open": False, "punch": True, "dead_air": False, "emoji": True, "sfx": True}
    assert not any(viral_edit.options("cinematic").values())
    monkeypatch.setenv("CLIP_PUNCH", "1")          # the job's own choice wins
    assert viral_edit.options("cinematic")["punch"] is True
