"""colab/launcher.py: the pure parts (what gets installed, the server's
environment, finding clips, what goes to Drive). The Colab-only steps (apt,
the proxy, Drive) are exercised on Colab itself."""
import json
import os
import re
import subprocess
import sys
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
    assert env["UPLOAD_POST_OPTIONAL"] == "1"  # clips without an Upload-Post key
    assert env["GEMINI_API_KEY"] == "key"
    assert "YOUTUBE_COOKIES" not in env and "_gpu" not in env
    assert env["BGUTIL_SCRIPT_PATH"] == str(tmp_path / "gen.js")
    # Colab VM resource caps + GPU acceleration defaults.
    assert env["FFMPEG_THREADS"] == "2"
    assert env["MAX_CONCURRENT_JOBS"] == "1"
    assert env["ASR_HOST_SLOTS"] == "1"
    assert env["TRANSCRIBE_BACKEND"] == "parakeet"
    assert env["ASR_LANGUAGE_PROBE"] == "1"
    assert env["WHISPER_DEVICE"] == "cuda"
    assert env["WHISPER_COMPUTE"] == "float16"
    assert env["WHISPER_MODEL"] == "large-v3-turbo"
    assert env["FFMPEG_ENCODER"] == "auto"
    assert base == {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib/x"}  # not mutated


def test_server_env_cpu_and_explicit_overrides(tmp_path):
    cpu_env = launcher.server_env(
        {"PATH": "/usr/bin"}, {"_gpu": False},
        repo=tmp_path / "repo", venv=tmp_path / "venv", cache=tmp_path / "cache")
    assert cpu_env["FFMPEG_THREADS"] == "2"
    assert cpu_env["MAX_CONCURRENT_JOBS"] == "1"
    assert "WHISPER_DEVICE" not in cpu_env
    assert "TRANSCRIBE_BACKEND" not in cpu_env
    assert "FFMPEG_ENCODER" not in cpu_env

    # Explicit user overrides in base env are respected.
    custom = launcher.server_env(
        {"PATH": "/usr/bin", "WHISPER_MODEL": "small", "TRANSCRIBE_BACKEND": "whisper"},
        {"_gpu": True},
        repo=tmp_path / "repo", venv=tmp_path / "venv", cache=tmp_path / "cache")
    assert custom["WHISPER_MODEL"] == "small"
    assert custom["TRANSCRIBE_BACKEND"] == "whisper"
    assert custom["WHISPER_DEVICE"] == "cuda"


def test_load_colab_secrets_populates_unset_keys_silently(monkeypatch):
    monkeypatch.setattr(launcher, "_settings", {"GEMINI_API_KEY": "existing"})
    monkeypatch.setattr(launcher, "_secret", lambda name: {"GEMINI_API_KEY": "from-secret", "YOUTUBE_COOKIES": "cookies"}.get(name))
    launcher._load_colab_secrets()
    assert launcher._settings["GEMINI_API_KEY"] == "existing"
    assert launcher._settings["YOUTUBE_COOKIES"] == "cookies"


def test_run_prompts_for_gemini_key_in_colab_when_missing(monkeypatch, tmp_path):
    fake_py = tmp_path / "python"
    fake_py.write_text("")
    monkeypatch.setattr(launcher, "_venv_python", lambda: fake_py)
    monkeypatch.setattr(launcher, "_settings", {})
    monkeypatch.setattr(launcher, "_secret", lambda name: None)
    monkeypatch.setattr(launcher, "in_colab", lambda: True)
    import getpass
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": " AIzaTestKey ")
    try:
        launcher.run(str(tmp_path / "missing.mp4"))
    except FileNotFoundError:
        pass
    assert launcher._settings["GEMINI_API_KEY"] == "AIzaTestKey"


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
    for call in ("osc.setup(", "osc.start(", "osc.run(", "osc.save_to_drive("):
        assert call in code
    assert "osc.configure(" not in code  # secrets load automatically in start()/run()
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


def _fake_colab(monkeypatch):
    import sys, types
    calls = []
    output = types.ModuleType("google.colab.output")
    output.serve_kernel_port_as_iframe = lambda port, path="/", width="100%", height="400", cache_in_notebook=False: \
        calls.append(("iframe", port, path, height))
    output.eval_js = lambda js: calls.append(("eval_js", js)) or "https://proxied.example"
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    colab.output = output
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.output", output)
    ipython = types.ModuleType("IPython")
    ip_display = types.ModuleType("IPython.display")
    ip_display.HTML = lambda html: html
    ip_display.display = lambda obj: calls.append(("display", obj))
    ipython.display = ip_display
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", ip_display)
    monkeypatch.setattr(launcher, "_running_pid", lambda: 1234)
    monkeypatch.setattr(launcher, "_ready", lambda timeout=2: True)
    return calls


def test_dashboard_shows_inside_the_notebook_by_default(monkeypatch):
    # Colab deprecates proxied new tabs (storage partitioning breaks them):
    # the supported way is its iframe helper, at the app's own route.
    calls = _fake_colab(monkeypatch)
    assert launcher.start(height=1100) is None
    assert calls == [("iframe", launcher.PORT, "/#app", "1100")]


def test_new_tab_link_only_when_asked(monkeypatch):
    calls = _fake_colab(monkeypatch)
    assert launcher.start(view="tab") == "https://proxied.example/#app"
    assert calls[0][0] == "eval_js" and not [c for c in calls if c[0] == "iframe"]


def test_notebook_opens_the_dashboard_with_its_height_slider():
    dash = next(c for c in _code_cells() if "osc.start(" in c)
    assert "osc.start(height=HEIGHT)" in dash and '#@param {type:"slider"' in dash


def _fake_files(monkeypatch, tmp_path, names):
    import sys, types
    files = types.ModuleType("google.colab.files")

    def upload(target_dir=""):
        # As colabtools does: Colab writes each file into target_dir itself.
        out = {}
        for n in names:
            path = os.path.join(target_dir, n)
            os.makedirs(target_dir, exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"video")
            out[path] = b"video"
        return out
    files.upload = upload
    colab = types.ModuleType("google.colab")
    colab.files = files
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.files", files)
    monkeypatch.setattr(launcher, "UPLOADS", tmp_path / "uploads")


def test_upload_returns_the_file_colab_saved_without_a_second_copy(monkeypatch, tmp_path):
    _fake_files(monkeypatch, tmp_path, ["talk.mp4"])
    path = launcher.upload()
    assert path == str((tmp_path / "uploads" / "talk.mp4").resolve())
    assert sorted(p.name for p in (tmp_path / "uploads").iterdir()) == ["talk.mp4"]


def test_upload_with_nothing_picked_is_none(monkeypatch, tmp_path):
    # Cancelling the picker used to hand run() an empty list.
    _fake_files(monkeypatch, tmp_path, [])
    assert launcher.upload() is None


def test_upload_of_several_files_clips_the_first(monkeypatch, tmp_path):
    _fake_files(monkeypatch, tmp_path, ["a.mp4", "b.mp4"])
    assert launcher.upload().endswith("a.mp4")


def test_clip_cell_explains_the_upload_button():
    clip_cell = next(c for c in _code_cells() if "osc.run(" in c)
    assert "UPLOAD = False" in clip_cell and "Choose Files" in clip_cell
    assert "UPLOAD_INSTEAD" not in clip_cell


def test_package_dirs_keeps_only_existing_package_folders_in_order(tmp_path):
    a = tmp_path / "k" / "site-packages"; b = tmp_path / "usr" / "dist-packages"
    a.mkdir(parents=True); b.mkdir(parents=True)
    path = ["", str(tmp_path), str(b), str(a), str(b) + "/", str(tmp_path / "gone" / "site-packages")]
    assert launcher.package_dirs(path) == [str(b), str(a)]


def test_kernel_link_runs_each_folders_own_pth(tmp_path):
    # A bare path line would skip the kernel folders' own .pth files; the
    # link goes through site.addsitedir, which runs them.
    kdir = tmp_path / "site-packages"; kdir.mkdir()
    (kdir / "flag.pth").write_text("import os; os.environ['OPENSHORTS_PTH_RAN'] = '1'\n")
    venv_site = tmp_path / "venv-site"; venv_site.mkdir()
    (venv_site / "_openshorts_kernel.pth").write_text(launcher.kernel_link([str(kdir)]))
    out = subprocess.run([sys.executable, "-c", (
        "import os, site, sys; site.addsitedir(sys.argv[1]); "
        "print(sys.argv[2] in sys.path, os.environ.get('OPENSHORTS_PTH_RAN'))"),
        str(venv_site), str(kdir)], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["True", "1"]


def test_half_built_venv_is_rebuilt_and_the_package_marker_dropped(monkeypatch, tmp_path):
    # Colab's Python has no ensurepip: an earlier `venv` died after writing
    # bin/python, and the next run trusted it ("No module named pip").
    home = tmp_path / "home"; venv = home / "venv"
    (venv / "bin").mkdir(parents=True); (venv / "bin" / "python").write_text("")
    (venv / "stale").write_text("")
    (home / ".requirements-installed").write_text("old")
    site_dir = tmp_path / "venv-site"; site_dir.mkdir()
    ran = []

    def fake_run(cmd, **kw):
        ran.append([str(c) for c in cmd])
        if "venv" in ran[-1]:
            (venv / "bin").mkdir(parents=True, exist_ok=True)
            (venv / "bin" / "python").write_text("")
        return str(site_dir) + "\n"
    monkeypatch.setattr(launcher, "HOME", home)
    monkeypatch.setattr(launcher, "VENV", venv)
    monkeypatch.setattr(launcher, "VENV_OK", venv / ".openshorts-venv-ok")
    monkeypatch.setattr(launcher, "_run", fake_run)
    launcher._make_venv()
    assert not (venv / "stale").exists() and not (home / ".requirements-installed").exists()
    assert ran[0][1:] == ["-m", "venv", "--without-pip", str(venv)]
    assert ran[-1][-3:] == ["-m", "pip", "--version"]
    assert (site_dir / "_openshorts_kernel.pth").read_text().startswith("import site; ")
    assert (venv / ".openshorts-venv-ok").exists()
    ran.clear()
    launcher._make_venv()  # finished: left alone
    assert ran == []


def _git_repo(path):
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True)
    (path / "dashboard").mkdir(parents=True)
    (path / "dashboard" / "App.jsx").write_text("one")
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "one")
    return run


def test_dashboard_rebuilds_when_its_sources_change(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    run = _git_repo(repo)
    monkeypatch.setattr(launcher, "REPO", repo)
    monkeypatch.setattr(launcher, "HOME", tmp_path / "home")
    monkeypatch.setattr(launcher, "DASHBOARD_BUILT", tmp_path / "home" / "dashboard.built")
    builds = []

    def fake_run(cmd, **kw):
        if cmd[:2] == ["npm", "run"]:
            builds.append(1)
            (repo / "dashboard" / "dist").mkdir(exist_ok=True)
            (repo / "dashboard" / "dist" / "index.html").write_text("built")
    monkeypatch.setattr(launcher, "_run", fake_run)

    launcher._dashboard("/node")
    launcher._dashboard("/node")              # same sources: kept
    assert len(builds) == 1
    (repo / "dashboard" / "App.jsx").write_text("two")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "two")
    launcher._dashboard("/node")              # cell 1 pulled new code: rebuilt
    assert len(builds) == 2


def test_a_build_from_before_the_stamp_is_rebuilt_once(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    _git_repo(repo)
    (repo / "dashboard" / "dist").mkdir()
    (repo / "dashboard" / "dist" / "index.html").write_text("old")
    monkeypatch.setattr(launcher, "REPO", repo)
    monkeypatch.setattr(launcher, "HOME", tmp_path / "home")
    monkeypatch.setattr(launcher, "DASHBOARD_BUILT", tmp_path / "home" / "dashboard.built")
    builds = []
    monkeypatch.setattr(launcher, "_run", lambda cmd, **kw: builds.append(cmd) if cmd[:2] == ["npm", "run"] else None)
    launcher._dashboard("/node")
    launcher._dashboard("/node")
    assert len(builds) == 1


def test_without_git_an_existing_build_is_kept(monkeypatch, tmp_path):
    (tmp_path / "dashboard" / "dist").mkdir(parents=True)
    (tmp_path / "dashboard" / "dist" / "index.html").write_text("x")
    monkeypatch.setattr(launcher, "REPO", tmp_path)
    monkeypatch.setattr(launcher, "DASHBOARD_BUILT", tmp_path / "dashboard.built")
    monkeypatch.setattr(launcher, "code_id", lambda spec="HEAD": None)
    monkeypatch.setattr(launcher, "_run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    launcher._dashboard("/node")
