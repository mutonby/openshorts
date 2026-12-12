"""The finished-file checks, on real files with one fault each."""
import subprocess

import pytest

import clip_qa

pytestmark = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0, reason="ffmpeg is needed")


def render(path, *, seconds=8, size="270x480", vf="null", af="anull", audio=True):
    sound = ["-f", "lavfi", "-i", f"sine=440:d={seconds}:r=48000", "-af", af, "-c:a", "aac"] if audio else ["-an"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}", *sound,
                    "-vf", vf, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return path


def statuses(path, **options):
    given = {"output_format": "vertical", "body_seconds": 8, "limits": (5, 10), "expected_size": (270, 480), **options}
    report = clip_qa.check(path, **given)
    return report["status"], {row["id"]: row["status"] for row in report["checks"]}


def test_a_sound_file_passes_everything(tmp_path):
    status, rows = statuses(render(tmp_path / "clip.mp4"))
    assert status == "pass" and set(rows.values()) == {"pass"}
    assert {"integrity", "duration", "size", "aspect", "fps", "audio", "sync", "silence", "black", "frozen"} <= set(rows)


@pytest.mark.parametrize("fault,found", [
    ({"vf": "drawbox=c=black:t=fill:enable='between(t,3,5)'"}, {"black": "warn"}),
    ({"vf": "loop=loop=150:size=1:start=60,trim=duration=8"}, {"frozen": "warn"}),
    ({"af": "volume=0:enable='between(t,2,7)'"}, {"silence": "warn"}),
    ({"audio": False}, {"audio": "fail"}),
    ({"size": "480x270"}, {"aspect": "fail", "size": "fail"}),
])
def test_each_fault_is_named(tmp_path, fault, found):
    status, rows = statuses(render(tmp_path / "clip.mp4", **fault))
    assert {key: rows[key] for key in found} == found
    assert status == max(found.values(), key=lambda s: clip_qa.RANK[s])


def test_length_is_judged_without_the_ending(tmp_path):
    path = render(tmp_path / "clip.mp4")
    assert statuses(path, limits=(15, 30))[1]["duration"] == "fail"
    assert statuses(path, body_seconds=6, limits=(5, 7))[1]["duration"] == "pass"


def test_a_truncated_file_fails(tmp_path):
    path = render(tmp_path / "clip.mp4")
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])
    status, _ = statuses(path)
    assert status == "fail"
