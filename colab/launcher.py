"""Run OpenShorts on Google Colab: set up, then the dashboard or a quick run.

Colab is not the Docker image: Python 3.13 instead of 3.11, its own CUDA build
of torch, no Docker, one proxied URL per port and a VM that is wiped when the
session ends. This module bridges the differences; colab/OpenShorts.ipynb
calls it cell by cell::

    from colab import launcher as osc
    osc.setup()                    # once per session (~5-10 min the first time)
    osc.configure()                # keys from Colab Secrets (or a prompt)
    osc.start()                    # the full dashboard, inside the notebook
    osc.run("https://youtu.be/…")  # or: clips straight into the notebook
    osc.save_to_drive()            # keep the results when the VM goes away

Python packages go into a venv that sees Colab's own packages (torch with
CUDA, numpy...) but shadows them with this repo's pins, so the notebook's
kernel is never touched (no "restart runtime"). The list is derived from
requirements-gpu.lock (``colab_requirements``): no second lock to drift.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("OPENSHORTS_COLAB_HOME", "/content/openshorts-runtime"))
VENV = HOME / "venv"
VENV_OK = VENV / ".openshorts-venv-ok"  # written last: a venv without it is unfinished
CACHE = HOME / "cache"
RUNS = Path(os.environ.get("OPENSHORTS_COLAB_RUNS", "/content/openshorts-clips"))
UPLOADS = Path("/content/uploads")
LOG = HOME / "server.log"
PID = HOME / "server.pid"
API_CODE = HOME / "server.code"        # the commit the running API started from
DASHBOARD_BUILT = HOME / "dashboard.built"  # the dashboard sources dist/ was built from
PORT = int(os.environ.get("OPENSHORTS_COLAB_PORT", "8000"))
DRIVE_ROOT = Path("/content/drive")

# Colab already has these (torch/torchvision with its CUDA, the CUDA libs) or
# the Colab build does not use them (jax: only mediapipe 0.10.14 wanted it).
EXCLUDED = {"torch", "torchvision", "triton", "cuda-bindings", "cuda-pathfinder",
            "cuda-toolkit", "jax", "jaxlib", "ml-dtypes", "opt-einsum"}
EXCLUDED_PREFIXES = ("nvidia-",)
# mediapipe: 0.10.14 has no Python 3.13 build (and is gone from PyPI); 0.10.35
# has only the Tasks API, which mediapipe_compat serves the callers from.
# av: 18.1.0 was yanked (double free decoding audio with custom channel
# layouts); 18.1.1 is the fix.
OVERRIDES = {"mediapipe": "0.10.35", "av": "18.1.1"}
# yt-dlp solves YouTube's JS challenges with Deno (the image copies a binary in).
EXTRAS = ["deno==2.9.8"]
# Same floor as the Dockerfile's nightly yt-dlp (a test keeps them equal).
YTDLP_FLOOR = "2026.11.23"
# bgutil's token provider at the tag matching the plugin in the lock.
BGUTIL_REPO = "https://github.com/Brainicism/bgutil-ytdlp-pot-provider"
BGUTIL_TAG = "2.0.2"
NODE_WHEEL = "nodejs-wheel==24.19.0"
BGUTIL_SCRIPT = HOME / "bgutil" / "server" / "build" / "generate_once.js"
APT_PACKAGES = ["ffmpeg", "fontconfig", "fonts-liberation", "fonts-noto-core",
                "fonts-noto-color-emoji", "libgles2", "libegl1"]
SECRET_NAMES = ("GEMINI_API_KEY", "YOUTUBE_COOKIES", "UPLOAD_POST_API_KEY",
                "ELEVENLABS_API_KEY", "FAL_KEY", "OPENROUTER_API_KEY")
# Files save_to_drive never copies: scratch and anything this big (the
# downloaded source, usually; clips are tens of MB).
DRIVE_MAX_MB = 500

_settings = {}
_server = None


# --- pure helpers (tested) --------------------------------------------------

def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def colab_requirements(lock_text, gpu):
    """The pins to install on Colab: requirements-gpu.lock minus what Colab
    ships and what the 3.13 build does not use, with OVERRIDES, plus EXTRAS.
    Without a GPU the CUDA build of onnxruntime is left out too."""
    out = []
    for line in lock_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "==" not in line:
            continue
        name, version = (part.strip() for part in line.split("==", 1))
        key = _norm(name)
        if key in EXCLUDED or key.startswith(EXCLUDED_PREFIXES):
            continue
        if key == "onnxruntime-gpu" and not gpu:
            continue
        out.append(f"{name}=={OVERRIDES.get(key, version)}")
    return out + list(EXTRAS)


def package_dirs(path):
    """The site-packages / dist-packages folders on a ``sys.path``, in order."""
    out = []
    for p in path:
        p = os.path.normpath(p) if p else p
        if p and os.path.basename(p) in ("site-packages", "dist-packages") \
                and os.path.isdir(p) and p not in out:
            out.append(p)
    return out


def kernel_link(dirs):
    """The .pth line that lets the venv load the notebook kernel's packages
    after its own. ``site.addsitedir`` also runs those folders' own .pth files
    (namespace packages, CUDA paths), which a bare path line would not."""
    return "import site; " + "; ".join(f"site.addsitedir({d!r})" for d in dirs) + "\n"


def nvidia_library_dirs(site_dirs):
    """Every ``nvidia/<lib>/lib`` (and ``nvidia/cu13/lib``) under the given
    site-packages: the CUDA libraries pip installs, which CTranslate2 (Whisper)
    and onnxruntime-gpu load by name and torch alone finds on its own."""
    found = []
    for site in site_dirs:
        root = Path(site) / "nvidia"
        if not root.is_dir():
            continue
        for lib in sorted(root.glob("*/lib")):
            if any(p.name.startswith("lib") and ".so" in p.name for p in lib.iterdir()):
                found.append(str(lib))
    return list(dict.fromkeys(found))


def server_env(base, settings, *, repo=REPO, venv=VENV, cache=CACHE, port=PORT,
               cuda_dirs=(), bgutil_script=None, gpu=None):
    """The environment the API and its job processes run with."""
    env = dict(base)
    path = [str(repo / "bin"), str(venv / "bin"), env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path if p)
    if cuda_dirs:
        ld = [*cuda_dirs, env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in ld if p)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "BILLING_ENABLED": "0",
        "PORT": str(port),
        "DASHBOARD_DIR": str(repo / "dashboard" / "dist"),
        "MEDIAPIPE_MODEL_DIR": str(cache / "mediapipe"),
        "YOLO_MODEL_PATH": str(cache / "yolov8n.pt"),
        "HF_HOME": str(cache / "huggingface"),
        "VIRTUAL_ENV": str(venv),
        # Clips need only Gemini here; the Upload-Post key is for posting.
        "UPLOAD_POST_OPTIONAL": "1",
    })
    # Bound CPU/RAM/VRAM on Colab's 2-vCPU / ~12 GB RAM / 15 GB T4 VM so a
    # heavy render cannot starve uvicorn or OOM-kill the API process.
    env.setdefault("FFMPEG_THREADS", "2")
    env.setdefault("MAX_CONCURRENT_JOBS", "1")
    env.setdefault("ASR_HOST_SLOTS", "1")
    use_gpu = bool(settings.get("_gpu")) if gpu is None else bool(gpu)
    if use_gpu:
        # Use the Colab GPU for transcription (Parakeet on CUDA + language
        # probe, with CUDA float16 Whisper fallback) and NVENC video encoding.
        env.setdefault("TRANSCRIBE_BACKEND", "parakeet")
        env.setdefault("ASR_LANGUAGE_PROBE", "1")
        env.setdefault("WHISPER_DEVICE", "cuda")
        env.setdefault("WHISPER_COMPUTE", "float16")
        env.setdefault("WHISPER_MODEL", "large-v3-turbo")
        env.setdefault("FFMPEG_ENCODER", "auto")
    if bgutil_script:
        env["BGUTIL_SCRIPT_PATH"] = str(bgutil_script)
    for name in SECRET_NAMES:
        value = (settings.get(name) or "").strip()
        if value:
            env[name] = value
    return env


def clip_results(out_dir):
    """[(clip path, title)] of a main.py run, in clip order."""
    out_dir = Path(out_dir)
    titles = {}
    for meta in out_dir.glob("*_metadata.json"):
        try:
            shorts = json.loads(meta.read_text()).get("shorts") or []
        except (OSError, ValueError):
            continue
        stem = meta.name[: -len("_metadata.json")]
        for i, s in enumerate(shorts):
            titles[f"{stem}_clip_{i + 1}.mp4"] = s.get("video_title_for_youtube_short") or ""

    def order(p):
        m = re.search(r"_clip_(\d+)\.mp4$", p.name)
        return (int(m.group(1)) if m else 10 ** 6, p.name)

    clips = sorted(out_dir.glob("*_clip_*.mp4"), key=order)
    return [(p, titles.get(p.name, "")) for p in clips]


def files_for_drive(src, dest, max_mb=DRIVE_MAX_MB):
    """(to copy, skipped as too big): files under ``src`` worth keeping that
    ``dest`` lacks or has with another size. Never hidden files, scratch
    (``temp_*``) or anything over ``max_mb``."""
    src, dest = Path(src), Path(dest)
    copy, big = [], []
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if not path.is_file() or any(part.startswith((".", "temp_")) for part in rel.parts):
            continue
        size = path.stat().st_size
        if size > max_mb * 1024 * 1024:
            big.append(path)
            continue
        target = dest / rel
        if not target.exists() or target.stat().st_size != size:
            copy.append((path, target))
    return copy, big


# --- environment ------------------------------------------------------------

def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def has_gpu():
    if not shutil.which("nvidia-smi"):
        return False
    return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def _say(msg):
    print(msg, flush=True)


def _run(cmd, **kw):
    """Run a setup command; its output only when it fails."""
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-4000:]
        raise RuntimeError(f"Failed: {' '.join(map(str, cmd))}\n{tail}")
    return proc.stdout


def _venv_python():
    return VENV / "bin" / "python"


def _site_dirs(python):
    """Every package folder ``python`` loads from: the venv's own and the
    kernel's it links to (where Colab's torch and CUDA wheels live)."""
    out = _run([python, "-c", "import json, sys; print(json.dumps(sys.path))"])
    return package_dirs(json.loads(out.strip().splitlines()[-1]))


def _node_bin():
    """A directory holding node + npm (>= 20): the system's, or a Node wheel
    installed into the venv."""
    node = shutil.which("node")
    if node and shutil.which("npm"):
        try:
            major = int(_run([node, "--version"]).strip().lstrip("v").split(".")[0])
        except (RuntimeError, ValueError):
            major = 0
        if major >= 20:
            return Path(node).parent
    # nodejs-wheel puts node/npm/npx console scripts in venv/bin (the
    # -binaries wheel alone has an npm that cannot find its own files).
    if not (VENV / "bin" / "npm").exists():
        _say("   Node.js: installing a Node 24 wheel into the venv")
        _run([_venv_python(), "-m", "pip", "install", "-q", NODE_WHEEL])
    return VENV / "bin"


# --- setup ------------------------------------------------------------------

def _apt():
    missing = [p for p in APT_PACKAGES
               if subprocess.run(["dpkg", "-s", p], capture_output=True).returncode != 0]
    if missing:
        _say(f"   apt: {' '.join(missing)}")
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", *missing],
             env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
    fonts = Path("/usr/local/share/fonts/openshorts")
    fonts.mkdir(parents=True, exist_ok=True)
    for ttf in (REPO / "fonts").glob("*.ttf"):
        shutil.copy2(ttf, fonts / ttf.name)
    shutil.copy2(REPO / "fonts" / "openshorts-fontmap.conf", "/etc/fonts/conf.d/60-openshorts.conf")
    _run(["fc-cache", "-f"])


def _make_venv():
    """The venv the server runs in, built once. Colab's Python has no
    ensurepip (python3.13-venv is not installed) and its kernel loads packages
    from folders a plain --system-site-packages venv does not see, so: a venv
    without pip, linked to exactly the kernel's package folders (torch, the
    CUDA wheels and pip come from there; the pinned packages shadow the rest).
    One a failed run left half-built is rebuilt, never trusted."""
    if VENV_OK.exists() and _venv_python().exists():
        return
    if VENV.exists():
        _say("   venv: rebuilding one an earlier run left unfinished")
        shutil.rmtree(VENV)
    (HOME / ".requirements-installed").unlink(missing_ok=True)
    _say(f"   venv: {VENV} (sees Colab's torch, shadows the rest)")
    HOME.mkdir(parents=True, exist_ok=True)
    _run([sys.executable, "-m", "venv", "--without-pip", VENV])
    own = _run([_venv_python(), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"])
    kernel = [d for d in package_dirs(sys.path) if not d.startswith(str(VENV))]
    (Path(own.strip().splitlines()[-1]) / "_openshorts_kernel.pth").write_text(kernel_link(kernel))
    try:
        _run([_venv_python(), "-m", "pip", "--version"])
    except RuntimeError as e:
        raise RuntimeError("This Python has no pip the venv can use: "
                           f"{sys.executable} -m pip must work.\n{e}") from None
    VENV_OK.write_text(sys.executable + "\n")


def _python_packages(gpu):
    _make_venv()
    pip = [_venv_python(), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    reqs = colab_requirements((REPO / "requirements-gpu.lock").read_text(), gpu)
    marker = HOME / ".requirements-installed"
    wanted = "\n".join(reqs)
    if marker.exists() and marker.read_text() == wanted:
        _say("   Python packages: already installed")
        return
    has_torch = subprocess.run([_venv_python(), "-c", "import torch, torchvision"],
                               capture_output=True).returncode == 0
    if not has_torch:
        # Outside Colab: the lock's torch, with its CUDA wheels (large).
        lock = (REPO / "requirements-gpu.lock").read_text()
        pins = [l for l in lock.splitlines() if l.startswith(("torch==", "torchvision=="))]
        _say(f"   torch: {' '.join(pins)} (not preinstalled here)")
        _run([*pip, *pins])
    req_file = HOME / "requirements-colab.txt"
    req_file.write_text(wanted + "\n")
    _say(f"   Python packages: {len(reqs)} pinned (requirements-gpu.lock, Colab variant)")
    _run([*pip, "--no-deps", "-r", req_file])
    if gpu:
        # onnxruntime and onnxruntime-gpu share one import package; whichever
        # is written last runs (see the Dockerfile): the GPU one goes last.
        ort = next(r for r in reqs if r.startswith("onnxruntime-gpu=="))
        _run([*pip, "--no-deps", "--force-reinstall", ort])
    _run([*pip, "--upgrade", "--pre", f"yt-dlp[default]>={YTDLP_FLOOR}"])
    marker.write_text(wanted)


def _models():
    CACHE.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MEDIAPIPE_MODEL_DIR": str(CACHE / "mediapipe"), "PYTHONPATH": str(REPO)}
    _run([_venv_python(), "-c", "import mediapipe_compat; mediapipe_compat.ensure_models()"], env=env)
    # YOLO downloads into the working directory; the job processes would race
    # to write the same file if the first ones fetched it themselves.
    if not (CACHE / "yolov8n.pt").exists():
        _run([_venv_python(), "-c", "from ultralytics import YOLO; YOLO('yolov8n.pt')"], cwd=CACHE)
    _say("   models: MediaPipe + YOLO cached")


def _bgutil(node_dir):
    script = BGUTIL_SCRIPT
    if script.exists():
        return script
    target = HOME / "bgutil"
    shutil.rmtree(target, ignore_errors=True)
    _run(["git", "clone", "-q", "--depth", "1", "--branch", BGUTIL_TAG, BGUTIL_REPO, target])
    env = {**os.environ, "PATH": f"{node_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    _run(["npm", "install", "--no-audit", "--no-fund", "--silent"], cwd=target / "server", env=env)
    _run(["npx", "tsc"], cwd=target / "server", env=env)
    _say(f"   YouTube token provider: bgutil {BGUTIL_TAG}")
    return script


def code_id(spec="HEAD"):
    """The git object ``spec`` names in the checkout (``HEAD`` for the code,
    ``HEAD:dashboard`` for the dashboard's sources), or None without git."""
    try:
        got = subprocess.run(["git", "-C", str(REPO), "rev-parse", spec],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if got.returncode != 0:
        return None
    return got.stdout.strip() or None


def _dashboard(node_dir, rebuild=False):
    """Build the dashboard, unless the build on disk is of the same sources:
    after cell 1 moves to newer code the old build would still be served."""
    dist = REPO / "dashboard" / "dist" / "index.html"
    source = code_id("HEAD:dashboard")
    built = DASHBOARD_BUILT.read_text().strip() if DASHBOARD_BUILT.exists() else None
    if dist.exists() and not rebuild and (source is None or source == built):
        _say("   dashboard: already built")
        return
    env = {**os.environ, "PATH": f"{node_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    _say("   dashboard: npm ci + build (~2 min)" if not dist.exists()
         else "   dashboard: the code changed, rebuilding (~2 min)")
    DASHBOARD_BUILT.unlink(missing_ok=True)
    _run(["npm", "ci", "--no-audit", "--no-fund", "--silent"], cwd=REPO / "dashboard", env=env)
    _run(["npm", "run", "build"], cwd=REPO / "dashboard", env=env)
    if source:
        HOME.mkdir(parents=True, exist_ok=True)
        DASHBOARD_BUILT.write_text(source)


def setup(dashboard=True, token_provider=True, rebuild_dashboard=False):
    """Install everything this session needs. Safe to run again: done steps
    are skipped. ``dashboard=False`` skips the web app (quick runs only)."""
    started = time.time()
    gpu = has_gpu()
    _say(f"OpenShorts setup ({'GPU' if gpu else 'CPU only: expect slow transcription'})")
    if not in_colab():
        _say("   (not on Colab: system packages need root and apt)")
    _apt()
    _python_packages(gpu)
    _models()
    node_dir = _node_bin() if (dashboard or token_provider) else None
    if token_provider:
        try:
            _settings["_bgutil"] = str(_bgutil(node_dir))
        except RuntimeError as e:
            _say(f"   ⚠️ token provider skipped ({str(e).splitlines()[0]}); downloads still work without it")
    if dashboard:
        _dashboard(node_dir, rebuild_dashboard)
    _settings["_gpu"] = gpu
    _say(f"✅ Setup done in {time.time() - started:.0f} s")


# --- keys -------------------------------------------------------------------

def _secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None


def configure(gemini_api_key=None, youtube_cookies_file=None, ask=True, **keys):
    """Keys for this session: arguments first, then Colab Secrets (the key
    icon in the left bar, notebook access on), then a prompt for Gemini.
    ``youtube_cookies_file``: a cookies.txt (Netscape format) for YouTube,
    which often asks datacenter IPs like Colab's to sign in."""
    for name in SECRET_NAMES:
        value = keys.get(name.lower()) or keys.get(name) or _secret(name)
        if value:
            _settings[name] = value
    if gemini_api_key:
        _settings["GEMINI_API_KEY"] = gemini_api_key
    if youtube_cookies_file:
        _settings["YOUTUBE_COOKIES"] = Path(youtube_cookies_file).read_text()
    if not _settings.get("GEMINI_API_KEY") and ask:
        from getpass import getpass
        _settings["GEMINI_API_KEY"] = getpass("Gemini API key (aistudio.google.com/app/apikey): ").strip()
    for name in SECRET_NAMES:
        _say(f"   {name}: {'set' if _settings.get(name) else '-'}")
    if _server and _server.poll() is None:
        _say("   The dashboard is running with the old keys: osc.stop() then osc.start().")


def _load_colab_secrets():
    """Silently pull any unset keys from Colab Secrets (no interactive prompt)."""
    for name in SECRET_NAMES:
        if not _settings.get(name):
            value = _secret(name)
            if value:
                _settings[name] = value


def _env():
    gpu = bool(_settings.get("_gpu", has_gpu()))
    cuda = nvidia_library_dirs(_site_dirs(_venv_python())) if gpu else []
    bgutil = _settings.get("_bgutil") or BGUTIL_SCRIPT
    return server_env(os.environ, _settings, cuda_dirs=cuda,
                      bgutil_script=bgutil if Path(bgutil).exists() else None,
                      gpu=gpu)


# --- the dashboard ----------------------------------------------------------

def _ready(timeout=2):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health/ready", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def proxy_url():
    """The URL Colab proxies to this VM's port, for this browser's user only."""
    from google.colab.output import eval_js
    url = eval_js(f"google.colab.kernel.proxyPort({PORT}, {{'cache': false}})")
    return url.rstrip("/") + "/"


def _running_pid():
    """The API this module started, even from before a runtime restart (the
    process outlives the kernel): its pid, or None."""
    if _server and _server.poll() is None:
        return _server.pid
    try:
        pid = int(PID.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def start(wait=180, view="notebook", height=900):
    """Start the API (it serves the dashboard too) in the background and show
    the dashboard. Jobs keep running while the Colab session lives. Run it
    again to show it again: a running API is reused, not started twice.

    ``view="notebook"`` (default) shows it inside the cell's output, through
    Colab's supported ``serve_kernel_port_as_iframe``. ``view="tab"`` prints a
    new-tab link instead, which Colab itself deprecates: browsers' storage
    partitioning breaks proxied tabs (Chrome above all). ``view=None``: no UI."""
    global _server
    if not _running_pid():
        if not _venv_python().exists():
            raise RuntimeError("Run the install cell (osc.setup()) first.")
        _load_colab_secrets()
        if not _settings.get("GEMINI_API_KEY"):
            _say("ℹ️ No GEMINI_API_KEY in Colab Secrets — paste your key in the dashboard.")
        HOME.mkdir(parents=True, exist_ok=True)
        env = _env()
        gpu_note = "GPU: Parakeet + CUDA Whisper + NVENC" if env.get("WHISPER_DEVICE") == "cuda" else "CPU mode"
        log = open(LOG, "ab")
        _server = subprocess.Popen([str(_venv_python()), "serve.py"], cwd=REPO, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        PID.write_text(str(_server.pid))
        API_CODE.write_text(code_id() or "")
        deadline = time.time() + wait
        while not _ready():
            if _server.poll() is not None:
                raise RuntimeError(f"The API exited (code {_server.returncode}):\n{logs(40, show=False)}")
            if time.time() > deadline:
                raise RuntimeError(f"The API did not answer in {wait} s:\n{logs(40, show=False)}")
            time.sleep(1)
        _say(f"✅ API up on port {PORT} ({gpu_note}; log: {LOG})")
    elif not _ready(timeout=10):
        raise RuntimeError(f"The API is running but not answering:\n{logs(40, show=False)}")
    else:
        _say(f"✅ API up on port {PORT} (log: {LOG})")
        ran = API_CODE.read_text().strip() if API_CODE.exists() else ""
        now = code_id() or ""
        if ran and now and ran != now:
            _say(f"⚠️ The running API is older code ({ran[:7]}; the checkout is {now[:7]}). "
                 "To load the new code: osc.stop(), then run this cell again.")
    if not in_colab():
        return f"http://127.0.0.1:{PORT}/#app"
    if view == "notebook":
        from google.colab import output
        output.serve_kernel_port_as_iframe(PORT, path="/#app", height=str(int(height)))
        return None
    if view == "tab":
        from IPython.display import HTML, display
        url = proxy_url() + "#app"
        display(HTML(f'<a href="{url}" target="_blank" style="font-size:1.2em">▶ Open OpenShorts in a new tab</a>'
                     ' &nbsp;(only you can open it; if it shows an error, use view="notebook")'))
        return url
    return None


def logs(lines=60, show=True):
    text = "\n".join(LOG.read_text(errors="replace").splitlines()[-lines:]) if LOG.exists() else ""
    if show:
        print(text or "(no log yet: the dashboard has not been started)")
    return text


def stop(timeout=60):
    """Stop the API. It lets running jobs drain first (up to ``timeout`` s)."""
    global _server
    pid = _running_pid()
    if not pid:
        _say("Not running.")
        return
    os.killpg(pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _server and _server.pid == pid:
            if _server.poll() is not None:
                break
        else:
            try:
                os.kill(pid, 0)
            except OSError:
                break
        time.sleep(0.5)
    else:
        os.killpg(pid, signal.SIGKILL)
    if _server and _server.pid == pid:
        _server.wait()
    _server = None
    PID.unlink(missing_ok=True)
    _say("Stopped.")


# --- quick runs -------------------------------------------------------------

def upload():
    """Pick a video on this computer and copy it into the VM; returns its path,
    or None when nothing was picked. Colab sends it through the browser in
    chunks: a big file is quicker from Drive or the dashboard's upload."""
    from google.colab import files
    # Colab writes the files into target_dir itself (renaming clashes to
    # "name (1).mp4") and returns {saved path: bytes}: only the paths are used.
    saved = [str(Path(p).resolve()) for p in files.upload(target_dir=str(UPLOADS))]
    if not saved:
        _say("No file picked: run the cell again and choose a video.")
        return None
    if len(saved) > 1:
        _say(f"{len(saved)} files picked: clipping {Path(saved[0]).name}. "
             "The others are in " + str(UPLOADS) + ": paste a path into SOURCE.")
    return saved[0]


def run(source, output_format="auto", show=3, out_dir=None):
    """Clip ``source`` (a link or a file in the VM / on Drive) with main.py,
    no dashboard needed, and show the first ``show`` clips here. Returns
    [(clip path, title)]."""
    if not _venv_python().exists():
        raise RuntimeError("Run the install cell (osc.setup()) first.")
    _load_colab_secrets()
    if not _settings.get("GEMINI_API_KEY") and in_colab():
        from getpass import getpass
        _settings["GEMINI_API_KEY"] = getpass("Gemini API key (aistudio.google.com/app/apikey): ").strip()
    if not _settings.get("GEMINI_API_KEY"):
        raise RuntimeError("No Gemini key: add GEMINI_API_KEY in Colab Secrets or call osc.configure().")
    is_link = str(source).startswith(("http://", "https://"))
    if not is_link and not Path(source).is_file():
        raise FileNotFoundError(source)
    out = Path(out_dir or RUNS / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(_venv_python()), "-u", "main.py", "-u" if is_link else "-i", str(source),
           "-o", str(out), "--format", output_format]
    proc = subprocess.Popen(cmd, cwd=REPO, env=_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"main.py failed (exit {proc.returncode}); see the output above.")
    clips = clip_results(out)
    _say(f"\n✅ {len(clips)} clips in {out}")
    if in_colab() and show:
        from IPython.display import HTML, Video, display
        for path, title in clips[:show]:
            display(HTML(f"<b>{title or path.name}</b>"))
            if path.stat().st_size <= 60 * 1024 * 1024:
                display(Video(str(path), embed=True, width=300))
    return clips


def download(clips_dir=None):
    """Zip a run's clips and download the zip to this computer."""
    if clips_dir:
        src = Path(clips_dir)
    else:
        runs = [p for p in RUNS.iterdir() if p.is_dir()] if RUNS.exists() else []
        if not runs:
            _say("No clips yet: run the 'Clip a video' cell first.")
            return None
        src = max(runs, key=lambda p: p.stat().st_mtime)
    archive = shutil.make_archive(str(src), "zip", src, ".")
    if in_colab():
        from google.colab import files
        files.download(archive)
    return archive


def save_to_drive(folder="OpenShorts", max_mb=DRIVE_MAX_MB):
    """Copy the dashboard's projects and the quick runs to My Drive/<folder>
    (only what is new or changed). The VM, and everything on it, is gone when
    the session ends."""
    if not (DRIVE_ROOT / "MyDrive").exists():
        from google.colab import drive
        drive.mount(str(DRIVE_ROOT))
    dest = DRIVE_ROOT / "MyDrive" / folder
    total = 0
    for src, sub in ((REPO / "output", "projects"), (RUNS, "clips")):
        if not src.exists():
            continue
        copy, big = files_for_drive(src, dest / sub, max_mb)
        for path, target in copy:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        total += len(copy)
        for path in big:
            _say(f"   skipped (over {max_mb} MB): {path.relative_to(src)}")
    _say(f"✅ {total} files copied to {dest}")
    return dest
