import shutil
import subprocess

import pytest
from pydantic import ValidationError

from portable_layout import BUILT_INS, PORTRAIT_GUIDE, Layout, filtergraph


@pytest.mark.parametrize("patch", [
    {"background": "red,subtitles=a"},
    {"bottom": {"x": 0.6, "y": 0.3, "width": 0.5, "height": 0.6}},
    {"gap": float("nan")},
    {"top_share": 0.90},
])
def test_portable_layout_rejects_invalid_geometry(patch):
    with pytest.raises(ValidationError):
        Layout.model_validate({**BUILT_INS[0]["layout"], **patch})


def render_test_picture(layout, source_w, source_h, output_w, output_h):
    graph, anchors = filtergraph(layout, (source_w, source_h), (output_w, output_h))
    media = f"color=c=red:s={source_w}x{source_h},drawbox=x=iw/2:y=0:w=iw/2:h=ih:color=blue:t=fill"
    picture = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1", "-f", "lavfi", "-i", media,
        "-filter_complex", graph, "-map", "[v]", "-frames:v", "1", "-c:v", "rawvideo", "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], timeout=15)
    assert len(picture) == output_w * output_h * 3
    return picture, anchors


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is optional in unit CI")
@pytest.mark.parametrize("source_w, source_h, output_w, output_h", [
    (640, 360, 192, 342),
    (384, 288, 160, 160),
])
def test_a_saved_layout_reuses_the_two_source_regions_at_new_sizes(source_w, source_h, output_w, output_h):
    layout = Layout.model_validate(BUILT_INS[1]["layout"])
    picture, anchors = render_test_picture(layout, source_w, source_h, output_w, output_h)

    def center(row):
        offset = (round(output_h * row) * output_w + output_w // 2) * 3
        return picture[offset:offset + 3]

    top, bottom = center(0.25), center(0.75)
    assert top[0] > 230 and max(top[1:]) < 20
    assert bottom[2] > 230 and max(bottom[:2]) < 20
    assert max(center(anchors["caption_y"])) < 40


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is optional in unit CI")
def test_safe_area_preserves_the_game_and_masks_the_repeated_camera():
    layout = Layout.model_validate({**BUILT_INS[1]["layout"], "safe_area": True, "mask_top_in_bottom": True,
                                    "bottom": {"x": 0, "y": 0, "width": 1, "height": 1}})
    width, height = 192, 342
    frame, anchors = render_test_picture(layout, 640, 360, width, height)
    visible = {"top": 0, "bottom": 0}
    for pixel, (r, _, b) in enumerate(zip(frame[::3], frame[1::3], frame[2::3])):
        if max(r, b) < 100:
            continue
        y, x = divmod(pixel, width)
        assert PORTRAIT_GUIDE["left"] <= x / width <= 1 - PORTRAIT_GUIDE["right"]
        assert PORTRAIT_GUIDE["top"] <= y / height <= 1 - PORTRAIT_GUIDE["bottom"]
        expected = "top" if r > b else "bottom"
        assert (y / height < anchors["seam"]) == (expected == "top")
        visible[expected] += 1
    assert min(visible.values()) > 1000
