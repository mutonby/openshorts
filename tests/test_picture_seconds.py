"""The length of a source is read by ffprobe, in a process of its own, and it is
the length OpenCV gave: frames over rate, or the container's where the frames
are not counted. A file that cannot be read has no length."""
import shutil
import subprocess

import pytest

import upload_media

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                reason="needs ffmpeg")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("src") / "it's a clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=30000/1001",
                    "-f", "lavfi", "-i", "sine", "-t", "4", "-c:v", "mpeg4", "-shortest", str(path)],
                   check=True)
    return path


def _opencv_seconds(path):
    cv2 = pytest.importorskip("cv2")
    cap = cv2.VideoCapture(str(path))
    try:
        return cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_a_source_is_as_long_as_its_picture(clip, tmp_path, ext):
    path = tmp_path / f"copy.{ext}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-c", "copy", str(path)], check=True)
    assert upload_media.picture_seconds(str(path)) == pytest.approx(_opencv_seconds(path), abs=0.04)


def test_what_is_not_a_video_has_no_length(clip, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(clip.read_bytes()[:500])
    assert upload_media.picture_seconds(str(broken)) is None
    assert upload_media.picture_seconds(str(tmp_path / "missing.mp4")) is None
