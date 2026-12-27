"""bin/confined: programs that open media start without the server's credentials
and with no view of the API's processes."""
import os
import re
import shutil
import subprocess
import sys

import pytest

import confine

app_module = pytest.importorskip("app")

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
CONFINED = os.path.join(BIN, "confined")
LANDLOCK = ["setpriv", "--no-new-privs", "--landlock-access", "fs:refer",
            "--landlock-rule", "path-beneath:refer:/", "--"]


def _unset_names(path):
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"^\s*#.*$", "", f.read(), flags=re.M).replace("\\\n", " ")
    return {n for line in text.splitlines() if line.startswith("unset ") for n in line.split()[1:]}


def _env(**extra):
    names = set(app_module.CHILD_ENV_DENYLIST) | _unset_names(os.path.join(BIN, "media_env.sh"))
    return {**{n: "value" for n in names}, "PATH": os.environ.get("PATH", ""),
            "FFMPEG_THREADS": "2", "LD_LIBRARY_PATH": "/kept", **extra}


def _names(out):
    return {line.split("=", 1)[0] for line in out.splitlines() if "=" in line}


def test_the_wrapper_and_the_api_drop_the_same_names():
    assert _unset_names(CONFINED) == set(app_module.CHILD_ENV_DENYLIST)


def test_a_confined_program_keeps_what_a_job_needs():
    out = subprocess.run([CONFINED, "env"], env=_env(), capture_output=True, text=True, check=True)
    left = _names(out.stdout)
    assert not left & set(app_module.CHILD_ENV_DENYLIST)
    assert {"GEMINI_API_KEY", "YOUTUBE_COOKIES", "PROXY_URL", "LD_LIBRARY_PATH"} <= left


@pytest.mark.parametrize("name,real", [("ffmpeg", "FFMPEG_REAL_BIN"), ("ffprobe", "FFPROBE_REAL_BIN"),
                                       ("deno", "DENO_REAL_BIN"), ("node", "NODE_REAL_BIN")])
@pytest.mark.parametrize("threads", ["0", "2"])
def test_the_wrapped_programs_get_no_credential_at_all(tmp_path, name, real, threads):
    echo = tmp_path / "echo-env"
    echo.write_text("#!/bin/sh\nenv\nexit 3\n")
    echo.chmod(0o755)
    env = _env(**{real: str(echo), "FFMPEG_THREADS": threads})
    out = subprocess.run([os.path.join(BIN, name), "-i", "a b.mp4"], env=env,
                         capture_output=True, text=True)
    assert out.returncode == 3           # the program's own exit code
    left = _names(out.stdout)
    assert not left & (_unset_names(CONFINED) | _unset_names(os.path.join(BIN, "media_env.sh")))
    assert "LD_LIBRARY_PATH" in left


def test_ffprobe_arguments_arrive_as_they_were(tmp_path):
    echo = tmp_path / "echo-args"
    echo.write_text('#!/bin/sh\nfor a in "$@"; do printf \'%s\\n\' "$a"; done\n')
    echo.chmod(0o755)
    args = ["-v", "error", "-of", "csv=p=0", "file:/tmp/it's a $HOME.mp4"]
    out = subprocess.run([os.path.join(BIN, "ffprobe"), *args], text=True, capture_output=True,
                         env={"PATH": os.environ.get("PATH", ""), "FFPROBE_REAL_BIN": str(echo)})
    assert out.stdout.splitlines() == args


def test_outside_the_image_the_command_is_untouched(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert confine.confined(["python", "main.py"]) == ["python", "main.py"]
    monkeypatch.setenv("PATH", BIN)
    assert confine.confined(["python", "main.py"]) == [CONFINED, "python", "main.py"]


def _landlock():
    return bool(shutil.which("setpriv")) and subprocess.run(
        [*LANDLOCK, "true"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _landlock(), reason="needs setpriv and a kernel with Landlock")
def test_a_confined_program_cannot_read_another_process():
    other = subprocess.Popen(["sleep", "30"])
    try:
        read = ["sh", "-c", f"wc -c < /proc/{other.pid}/environ && wc -c < /proc/self/environ"]
        assert subprocess.run(read, capture_output=True).returncode == 0
        assert subprocess.run([CONFINED, *read], capture_output=True).returncode != 0
        off = {**os.environ, "MEDIA_CONFINE": "0"}
        assert subprocess.run([CONFINED, *read], env=off, capture_output=True).returncode == 0
    finally:
        other.kill()
        other.wait()


@pytest.mark.skipif(not _landlock(), reason="needs setpriv and a kernel with Landlock")
def test_a_jobs_ffmpeg_cannot_read_the_job_that_started_it():
    parent = "wc -c < /proc/$PPID/environ"
    env = {k: v for k, v in os.environ.items() if k != "MEDIA_CONFINE"}
    for starts, reads in ((["sh"], True), ([CONFINED, "sh"], False)):
        inner = " ".join(map(str, starts))
        job = [CONFINED, "sh", "-c", f"{inner} -c '{parent}'; exit $?"]
        assert (subprocess.run(job, env=env, capture_output=True).returncode == 0) is reads


def test_a_confined_program_links_and_moves_files_between_directories(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "x").write_text("x")
    code = ("import os; os.link('a/x', 'b/x'); os.replace('a/x', 'b/y'); "
            "assert os.stat('b/x').st_nlink == 2")
    env = {k: v for k, v in os.environ.items() if k != "MEDIA_CONFINE"}
    out = subprocess.run([CONFINED, sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
