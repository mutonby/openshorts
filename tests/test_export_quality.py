import shutil
import subprocess

import pytest

from export_quality import oriented_size, resolution_size, validate, validate_metadata


def metadata(sar="1:1", width=1080, height=1920):
    return {"format": {"duration": 24}, "streams": [
        {"codec_type": "video", "width": width, "height": height, "sample_aspect_ratio": sar,
         "start_time": "0", "duration": "24"},
        {"codec_type": "audio", "start_time": "0", "duration": "24"},
    ]}


def test_distorted_sar_is_rejected_before_publication():
    issues, sample = validate_metadata(metadata(sar="64:5"), expected_duration=24, output_format="vertical",
                                       audio_expected=True)
    assert "non-square pixels" in " ".join(issues)
    assert sample["sample_aspect_ratio"] == "64:5"
    valid, _ = validate_metadata(metadata(), expected_duration=24, output_format="vertical", audio_expected=True)
    assert not valid


def test_checks_duration_and_audio_track():
    data = metadata()
    data["streams"].pop()
    issues, _sample = validate_metadata(data, expected_duration=20, output_format="vertical", audio_expected=True)
    assert "duration" in issues[0]
    assert "audio" in issues[1]


def test_approved_high_frame_rate_cannot_silently_drop_to_30():
    sample = metadata()
    track = sample["streams"][0]
    track["avg_frame_rate"] = "30000/1001"
    issues, report = validate_metadata(sample, expected_duration=24, output_format="vertical",
                                       audio_expected=True, expected_fps=60)
    assert issues == ["The export lost frame rate compared with the approved source."]
    assert report["fps"] == 29.97
    track["avg_frame_rate"] = "55/1"
    issues, _ = validate_metadata(sample, expected_duration=24, output_format="vertical",
                                  audio_expected=True, expected_fps=60)
    assert issues == ["The export lost frame rate compared with the approved source."]
    track["avg_frame_rate"] = "60000/1001"
    issues, _ = validate_metadata(sample, expected_duration=24, output_format="vertical",
                                  audio_expected=True, expected_fps=60)
    assert not issues


def test_export_presets_use_even_dimensions_and_source_short_edge():
    assert resolution_size(None, "vertical", (1920, 1080)) is None
    assert resolution_size("720p", "vertical") == (720, 1280)
    assert resolution_size("1080p", "horizontal") == (1920, 1080)
    assert resolution_size("1080p", "square") == (1080, 1080)
    assert resolution_size("1440p", "vertical") == (1440, 2560)
    assert resolution_size("2160p", "vertical") == (2160, 3840)
    assert resolution_size("2160p", "horizontal") == (3840, 2160)
    assert resolution_size("2160p", "square") == (2160, 2160)
    portrait = oriented_size({"width": 1920, "height": 1080, "side_data_list": [{"rotation": -90}]})
    assert portrait == (1080, 1920)
    assert resolution_size("source", "vertical", (854, 481)) == (480, 854)
    assert resolution_size("source", "horizontal", (1440, 2560)) == (1920, 1080)
    with pytest.raises(ValueError, match="source resolution"):
        resolution_size("source", "vertical", (0, 0))


def test_correct_aspect_at_the_wrong_resolution_is_rejected():
    issues, measured = validate_metadata(metadata(), expected_duration=24, output_format="vertical",
                                         audio_expected=True, expected_size=(720, 1280))
    assert issues == ["The export dimensions differ from the requested 720×1280 canvas."]
    assert (measured["width"], measured["height"]) == (1080, 1920)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is optional in unit CI")
def test_real_wrong_sar_and_blank_frames(tmp_path):
    def file(name, source, sar):
        path = tmp_path / name
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                        "-f", "lavfi", "-i", source, "-t", "2", "-vf", f"setsar={sar}",
                        "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", str(path)],
                       check=True, timeout=15)
        return path
    good = file("good.mp4", "testsrc2=s=144x256:r=15", "1")
    stretched = file("stretched.mp4", "testsrc2=s=144x256:r=15", "64/5")
    blank = file("blank.mp4", "color=black:s=144x256:r=15", "1")
    tests = {"expected_duration": 2, "output_format": "vertical", "audio_expected": False}
    assert validate(good, **tests)["valid"]
    assert not validate(stretched, **tests)["valid"]
    assert not validate(blank, **tests)["valid"]


def test_has_audio_is_false_when_the_source_cannot_be_probed(tmp_path):
    """Whether the source has audio only sets an expectation: a probe that
    fails must not fail (or 500) the clip that is being checked."""
    from export_quality import has_audio
    assert has_audio(tmp_path / "missing.mp4") is False
    (tmp_path / "junk.mp4").write_bytes(b"not a video")
    assert has_audio(tmp_path / "junk.mp4") is False


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_has_audio_reads_real_streams(tmp_path):
    from export_quality import has_audio
    silent, voiced = tmp_path / "silent.mp4", tmp_path / "voiced.mp4"
    base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
            "-i", "color=black:s=64x64:d=1"]
    subprocess.run([*base, str(silent)], check=True)
    subprocess.run([*base, "-f", "lavfi", "-i", "sine=d=1", "-shortest", str(voiced)], check=True)
    assert has_audio(silent) is False and has_audio(voiced) is True
