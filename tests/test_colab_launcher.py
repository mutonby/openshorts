"""colab/launcher.py: the pure parts (what gets installed, the server's
environment, finding clips, what goes to Drive). The Colab-only steps (apt,
the proxy, Drive) are exercised on Colab itself."""
import json
import os
import re
from pathlib import Path

from colab import launcher

ROOT = Path(__file__).resolve().parent.parent
LOCK = (ROOT / "requirements-gpu.lock").read_text()


def _names(reqs):
    return {launcher._norm(r.split("==")[0]): r.split("==")[1] for r in reqs}


def test_requirements_come_from_the_gpu_lock_without_colabs_own_stack():
    reqs = launcher.colab_requirements(LOCK, gpu=True)
    names = _names(reqs)
    # Colab's CUDA torch must never be replaced, nor its CUDA libraries.
    for gone in ("torch", "torchvision", "triton", "jax", "jaxlib", "cuda-toolkit"):
        assert gone not in names
    assert not [n for n in names if n.startswith("nvidia-")]
    assert names["mediapipe"] == launcher.OVERRIDES["mediapipe"]
    assert names["av"] == launcher.OVERRIDES["av"]
    assert "onnxruntime-gpu" in names and "deno" in names
    # Everything else is the lock's own pin.
    lock = {launcher._norm(l.split("==")[0]): l.split("==")[1].strip()
            for l in LOCK.splitlines() if "==" in l and not l.startswith("#")}
    for name, version in names.items():
        if name not in launcher.OVERRIDES and name != "deno":
            assert lock[name] == version, name


def test_cpu_runtime_skips_the_cuda_onnxruntime():
    names = _names(launcher.colab_requirements(LOCK, gpu=False))
    assert "onnxruntime-gpu" not in names and "onnxruntime" in names


def test_names_are_normalised():
    reqs = launcher.colab_requirements("Torch==1\nNVIDIA_CUBLAS==2\nml_dtypes==3\nFoo_Bar==4  # x\n", gpu=True)
    assert reqs == ["Foo_Bar==4", *launcher.EXTRAS]


def test_ytdlp_floor_matches_the_dockerfile():
    docker = (ROOT / "Dockerfile").read_text()
    assert f'"yt-dlp[default]>={launcher.YTDLP_FLOOR}"' in docker


def test_bgutil_tag_matches_the_plugin_in_the_lock():
    assert f"bgutil-ytdlp-pot-provider=={launcher.BGUTIL_TAG}" in LOCK


def test_nvidia_library_dirs(tmp_path):
    for lib in ("cublas", "cudnn", "cu13", "empty"):
        (tmp_path / "nvidia" / lib / "lib").mkdir(parents=True)
    for lib, so in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9"), ("cu13", "libcublasLt.so.13")):
        (tmp_path / "nvidia" / lib / "lib" / so).write_bytes(b"")
    dirs = launcher.nvidia_library_dirs([tmp_path, tmp_path / "missing"])
    assert dirs == [str(tmp_path / "nvidia" / n / "lib") for n in ("cu13", "cublas", "cudnn")]


def test_server_env(tmp_path):
    base = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib/x"}
    env = launcher.server_env(
        base, {"GEMINI_API_KEY": " key ", "YOUTUBE_COOKIES": "", "_gpu": True},
        repo=tmp_path / "repo", venv=tmp_path / "venv", cache=tmp_path / "cache", port=9000,
        cuda_dirs=["/n/cublas/lib"], bgutil_script=tmp_path / "gen.js")
    # bin/ffmpeg (the thread cap) first, as in the image; then the venv's tools.
    assert env["PATH"].split(os.pathsep) == [str(tmp_path / "repo" / "bin"), str(tmp_path / "venv" / "bin"), "/usr/bin"]
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(["/n/cublas/lib", "/usr/lib/x"])
    assert env["DASHBOARD_DIR"] == str(tmp_path / "repo" / "dashboard" / "dist")
    assert env["BILLING_ENABLED"] == "0" and env["PORT"] == "9000"
    assert env["GEMINI_API_KEY"] == "key"
    assert "YOUTUBE_COOKIES" not in env and "_gpu" not in env
    assert env["BGUTIL_SCRIPT_PATH"] == str(tmp_path / "gen.js")
    assert base == {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib/x"}  # not mutated


def test_clip_results_in_order_with_titles(tmp_path):
    (tmp_path / "Talk_metadata.json").write_text(json.dumps({"shorts": [
        {"video_title_for_youtube_short": f"Title {i}"} for i in range(1, 12)]}))
    for i in (1, 2, 10, 11):
        (tmp_path / f"Talk_clip_{i}.mp4").write_bytes(b"")
    (tmp_path / "Talk.mp4").write_bytes(b"")  # the source, not a clip
    got = [(p.name, t) for p, t in launcher.clip_results(tmp_path)]
    assert got == [("Talk_clip_1.mp4", "Title 1"), ("Talk_clip_2.mp4", "Title 2"),
                   ("Talk_clip_10.mp4", "Title 10"), ("Talk_clip_11.mp4", "Title 11")]


def test_files_for_drive(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    (src / "job" / ".hidden").mkdir(parents=True)
    (src / "job" / "a_clip_1.mp4").write_bytes(b"x" * 10)
    (src / "job" / "same.json").write_bytes(b"{}")
    (src / "job" / "temp_effects_job.mp4").write_bytes(b"x")
    (src / "job" / ".owner").write_bytes(b"x")
    (src / "job" / ".hidden" / "f").write_bytes(b"x")
    (src / "job" / "source.mp4").write_bytes(b"x" * (2 * 1024 * 1024))
    (dest / "job").mkdir(parents=True)
    (dest / "job" / "same.json").write_bytes(b"{}")
    copy, big = launcher.files_for_drive(src, dest, max_mb=1)
    assert [(p.name, t) for p, t in copy] == [("a_clip_1.mp4", dest / "job" / "a_clip_1.mp4")]
    assert [p.name for p in big] == ["source.mp4"]


def test_notebook_uses_the_launcher():
    nb = json.loads((ROOT / "colab" / "OpenShorts.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for call in ("osc.setup(", "osc.configure(", "osc.start(", "osc.run(", "osc.save_to_drive("):
        assert call in code
    called = set(re.findall(r"osc\.(\w+)\(", code))
    assert called <= {n for n in dir(launcher) if not n.startswith("_")}, called
    assert nb["metadata"]["accelerator"] == "GPU"


def _code_cells():
    nb = json.loads((ROOT / "colab" / "OpenShorts.ipynb").read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_every_cell_after_the_first_imports_the_launcher_itself():
    # After a runtime restart any cell can run on its own (cell 1 left a .pth).
    first, *rest = _code_cells()
    assert "openshorts_colab.pth" in first and 'os.symlink(os.path.join(REPO_DIR, "colab"), link)' in first
    for cell in rest:
        assert "import openshorts_colab.launcher as osc" in cell, cell[:60]


def test_run_all_never_runs_a_placeholder_link():
    clip_cell = next(c for c in _code_cells() if "osc.run(" in c)
    assert 'SOURCE = ""' in clip_cell and "if source:" in clip_cell


def test_badges_point_at_the_notebook():
    url = "https://colab.research.google.com/github/PhatChungus/openshorts/blob/main/colab/OpenShorts.ipynb"
    badge = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"
    assert badge in (ROOT / "README.md").read_text()
    assert badge in (ROOT / "colab" / "OpenShorts.ipynb").read_text()
    assert url.endswith("/" + str((ROOT / "colab" / "OpenShorts.ipynb").relative_to(ROOT)))


def test_download_without_runs_says_so(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launcher, "RUNS", tmp_path / "none")
    assert launcher.download() is None
    assert "No clips yet" in capsys.readouterr().out


def test_a_server_from_before_a_restart_is_found(monkeypatch, tmp_path):
    import subprocess, sys
    monkeypatch.setattr(launcher, "_server", None)
    monkeypatch.setattr(launcher, "PID", tmp_path / "server.pid")
    assert launcher._running_pid() is None
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        launcher.PID.write_text(str(proc.pid))
        assert launcher._running_pid() == proc.pid
        launcher.stop(timeout=5)
        assert proc.wait(5) is not None and not launcher.PID.exists()
    finally:
        proc.kill()
    launcher.PID.write_text("999999999")          # stale pid file
    assert launcher._running_pid() is None
