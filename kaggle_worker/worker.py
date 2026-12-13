#!/usr/bin/env python3
"""Headless Kaggle T4 x2 GPU batch worker for the 2-layer Twitch VTuber pipeline.

Pipeline:
1. Load secrets from Kaggle User Secrets (fallback: mounted private secrets dataset `.env`).
2. Read `/kaggle/input/clip-job-queue/job.json` (10 x 5-min Twitch chat hype windows).
3. Download each 5-minute slice via Linux x64 `TwitchDownloaderCLI videodownload`
   with `--trim-mode Safe -t 4` into `/kaggle/temp/slices/`.
4. Run FFmpeg `volumedetect` DMCA-mute check on EVERY slice before concatenation;
   skip and delete muted slices.
5. Stream-copy concatenate clean slices into one highlight VOD (`/kaggle/temp/highlight_vod.mp4`)
   and delete raw slices immediately.
6. Spawn OpenShorts `serve.py` (`127.0.0.1:8000`, `API_FRONT_WORKERS=0`) with
   T4 GPU acceleration (`parakeet`, CUDA `float16` Whisper, NVENC `auto`),
   `AUTO_LAYOUT=1`, and `GEMINI_MODEL=gemini-4-hydrogen`.
7. Submit the highlight VOD to `/api/process`, poll `/api/status/{job_id}`,
   rank all clips by `virality_score` descending, and take the top 10.
8. Enforce strict `< 59s` duration (FFmpeg trim if needed), upload each MP4 to
   Buffer (`tus` single-request upload + GraphQL `createPost` across all channels),
   and immediately delete temp files so `/kaggle/working` stays tiny.
9. Always stop `serve.py` in `finally` and write `/kaggle/working/run_summary.json`.
"""
from __future__ import annotations

import base64
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

OPENSHORTS_REPO_URL = os.environ.get("OPENSHORTS_REPO_URL", "https://github.com/PhatChungus/openshorts.git")
OPENSHORTS_BRANCH = os.environ.get("OPENSHORTS_BRANCH", "main")
TEMP_ROOT = Path(os.environ.get("OPENSHORTS_KAGGLE_TEMP", "/kaggle/temp"))
OPENSHORTS_DIR = TEMP_ROOT / "openshorts"
RUNTIME_HOME = TEMP_ROOT / "openshorts-runtime"
BIN_DIR = TEMP_ROOT / "bin"
DEFAULT_JOB_PATH = Path(os.environ.get("JOB_JSON_PATH", "/kaggle/input/clip-job-queue/job.json"))
DEFAULT_SUMMARY_PATH = Path(os.environ.get("RUN_SUMMARY_PATH", "/kaggle/working/run_summary.json"))

API_HOST = "127.0.0.1"
API_PORT = 8000
API_BASE = f"http://{API_HOST}:{API_PORT}"

BUFFER_TUS_URL = "https://uploads.buffer.com/uploads"
BUFFER_GRAPHQL_URL = "https://api.buffer.com"
BUFFER_MAX_SINGLE_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB

DMCA_MUTE_THRESHOLD_DB = -60.0
MAX_SHORT_DURATION_SECONDS = 58.9
TRIM_TARGET_SECONDS = 58.5
DEFAULT_TOP_CLIPS = 10
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

TWITCH_DOWNLOADER_API = "https://api.github.com/repos/lay295/TwitchDownloader/releases/latest"

BUFFER_CREATE_POST_MUTATION = """
mutation CreateShortPost($input: CreatePostInput!) {
  createPost(input: $input) {
    ... on PostActionSuccess {
      post {
        id
      }
    }
    ... on MutationError {
      message
    }
  }
}
"""


@dataclass(frozen=True)
class JobSpec:
    vod_id: str
    channel_login: str
    vod_url: str
    vod_title: str
    windows: list[tuple[int, int]]
    target_clips: int = DEFAULT_TOP_CLIPS
    gemini_model: str = DEFAULT_GEMINI_MODEL
    auto_hook: bool = False
    auto_hook_style: str = "pill"

    @classmethod
    def from_dict(cls, raw: dict) -> JobSpec:
        vod_id = str(raw.get("vod_id") or "").strip()
        if not vod_id:
            raise ValueError("job.json missing 'vod_id'")
        windows: list[tuple[int, int]] = []
        for w in raw.get("windows") or []:
            if isinstance(w, (list, tuple)) and len(w) == 2:
                s, e = int(w[0]), int(w[1])
                if e > s >= 0:
                    windows.append((s, e))
        if not windows:
            raise ValueError("job.json has no valid [start_sec, end_sec] windows")
        return cls(
            vod_id=vod_id,
            channel_login=str(raw.get("channel_login") or "unknown").strip(),
            vod_url=str(raw.get("vod_url") or f"https://www.twitch.tv/videos/{vod_id}").strip(),
            vod_title=str(raw.get("vod_title") or "").strip(),
            windows=windows,
            target_clips=max(1, min(15, int(raw.get("target_clips") or DEFAULT_TOP_CLIPS))),
            gemini_model=str(raw.get("gemini_model") or DEFAULT_GEMINI_MODEL).strip(),
            auto_hook=bool(raw.get("auto_hook", False)),
            auto_hook_style=str(raw.get("auto_hook_style") or "pill").strip(),
        )


@dataclass(frozen=True)
class WorkerSecrets:
    gemini_api_key: str
    buffer_api_key: str = ""
    buffer_org_id: str = ""
    buffer_channel_ids: list[str] = field(default_factory=list)

    @property
    def buffer_ready(self) -> bool:
        return bool(self.buffer_api_key and self.buffer_org_id and self.buffer_channel_ids)


@dataclass(frozen=True)
class RankedClip:
    rank: int
    title: str
    hook: str
    virality_score: float
    video_url: str
    local_path: str
    duration_seconds: float
    trimmed: bool = False


@dataclass
class RunSummary:
    vod_id: str
    channel_login: str
    vod_title: str
    gemini_model: str
    slices_requested: int
    slices_clean: int = 0
    skipped_muted_slices: list[dict] = field(default_factory=list)
    clips_ranked: list[dict] = field(default_factory=list)
    queued_posts: list[dict] = field(default_factory=list)
    saved_local_clips: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# --- pure helpers (unit-tested) ---------------------------------------------

def parse_volumedetect_mean_db(ffmpeg_stderr: str) -> float | None:
    """Extract mean_volume in dB from FFmpeg's volumedetect filter stderr."""
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", ffmpeg_stderr)
    return float(m.group(1)) if m else None


def is_dmca_muted(mean_db: float | None, threshold_db: float = DMCA_MUTE_THRESHOLD_DB) -> bool:
    """Return True if mean audio volume is missing or at/below the DMCA mute floor."""
    return mean_db is None or mean_db <= threshold_db


def rank_top_clips(clips: list[dict], top_k: int = DEFAULT_TOP_CLIPS) -> list[dict]:
    """Sort OpenShorts clip metadata by virality_score descending and take top_k."""
    def _score(c: dict) -> float:
        raw = c.get("virality_score")
        try:
            return float(raw) if raw is not None else -1.0
        except (TypeError, ValueError):
            return -1.0

    ranked = sorted(
        enumerate(clips),
        key=lambda pair: (-_score(pair[1]), pair[0]),
    )
    return [c for _, c in ranked[: max(1, top_k)]]


def build_tus_metadata_header(filename: str, organization_id: str) -> str:
    """Encode tus Upload-Metadata header with base64 filename and organizationId."""
    b64_name = base64.b64encode(filename.encode("utf-8")).decode("ascii")
    b64_org = base64.b64encode(organization_id.encode("utf-8")).decode("ascii")
    return f"filename {b64_name},organizationId {b64_org}"


def parse_dotenv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_worker_secrets(*, input_root: Path = Path("/kaggle/input")) -> WorkerSecrets:
    """Load secrets from Kaggle UserSecretsClient, falling back to mounted private dataset .env."""
    values: dict[str, str] = {}
    needed = ("GEMINI_API_KEY", "BUFFER_API_KEY", "BUFFER_ORG_ID", "BUFFER_CHANNEL_IDS")

    # 1. Kaggle User Secrets
    client = None
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        client = None
    if client is not None:
        for key in needed:
            try:
                val = client.get_secret(key)
                if val and str(val).strip():
                    values[key] = str(val).strip()
            except Exception:
                pass

    # 2. Fallback: mounted private secrets dataset (.env / secrets.env)
    if len(values) < len(needed) and input_root.is_dir():
        for pattern in ("*/.env", "*/secrets.env", "*/*.env"):
            for env_file in sorted(input_root.glob(pattern)):
                parsed = parse_dotenv_file(env_file)
                for key in needed:
                    if not values.get(key) and parsed.get(key):
                        values[key] = parsed[key]

    # 3. Fallback: process environment
    for key in needed:
        if not values.get(key) and os.environ.get(key):
            values[key] = os.environ[key].strip()

    channel_ids = [c.strip() for c in values.get("BUFFER_CHANNEL_IDS", "").split(",") if c.strip()]
    return WorkerSecrets(
        gemini_api_key=values.get("GEMINI_API_KEY", ""),
        buffer_api_key=values.get("BUFFER_API_KEY", ""),
        buffer_org_id=values.get("BUFFER_ORG_ID", ""),
        buffer_channel_ids=channel_ids,
    )


# --- external tools & OpenShorts lifecycle ----------------------------------

def _say(msg: str) -> None:
    print(msg, flush=True)


def ensure_twitch_downloader_cli(bin_dir: Path = BIN_DIR) -> Path:
    """Download Linux x64 TwitchDownloaderCLI from GitHub releases if not cached."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "TwitchDownloaderCLI"
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe

    _say("⬇️ Downloading Linux x64 TwitchDownloaderCLI...")
    req = urllib.request.Request(
        TWITCH_DOWNLOADER_API,
        headers={"User-Agent": "openshorts-kaggle-worker"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    asset_url = None
    for asset in release.get("assets") or []:
        name = str(asset.get("name") or "")
        if "Linux-x64" in name and name.endswith(".zip") and "CLI" in name:
            asset_url = asset.get("browser_download_url")
            break
    if not asset_url:
        raise RuntimeError("Could not find Linux-x64 CLI zip in TwitchDownloader latest release")

    zip_path = bin_dir / "TwitchDownloaderCLI.zip"
    urllib.request.urlretrieve(asset_url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("TwitchDownloaderCLI"):
                with zf.open(member) as src, open(exe, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                break
    zip_path.unlink(missing_ok=True)
    if not exe.is_file():
        raise RuntimeError("TwitchDownloaderCLI binary missing from downloaded zip")
    os.chmod(exe, 0o755)
    return exe


def ensure_openshorts_setup(repo_dir: Path = OPENSHORTS_DIR) -> Path:
    """Clone/update PhatChungus/openshorts and install GPU deps into /kaggle/temp."""
    if (repo_dir / ".git").is_dir():
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "-q", "--depth", "1", "origin", OPENSHORTS_BRANCH], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "-q", "-B", OPENSHORTS_BRANCH, "FETCH_HEAD"], check=True)
    else:
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--branch", OPENSHORTS_BRANCH, OPENSHORTS_REPO_URL, str(repo_dir)],
            check=True,
        )

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from colab import launcher as _colab

    gpu = _colab.has_gpu()
    _say(f"🛠️ Setting up OpenShorts ({'GPU' if gpu else 'CPU'}) in {RUNTIME_HOME}...")
    _colab._apt()
    _colab.HOME = RUNTIME_HOME
    _colab.VENV = RUNTIME_HOME / "venv"
    _colab.VENV_OK = _colab.VENV / ".openshorts-venv-ok"
    _colab.CACHE = RUNTIME_HOME / "cache"
    _colab._python_packages(gpu)
    _colab._models()
    return _colab.VENV / "bin" / "python"


def build_server_env(venv_python: Path, repo_dir: Path, secrets: WorkerSecrets, gemini_model: str) -> dict[str, str]:
    from colab import launcher as _colab

    gpu = _colab.has_gpu()
    cuda_dirs = _colab.nvidia_library_dirs(_colab._site_dirs(venv_python)) if gpu else []
    env = _colab.server_env(
        os.environ,
        {"GEMINI_API_KEY": secrets.gemini_api_key, "_gpu": gpu},
        repo=repo_dir,
        venv=RUNTIME_HOME / "venv",
        cache=RUNTIME_HOME / "cache",
        port=API_PORT,
        cuda_dirs=cuda_dirs,
        gpu=gpu,
    )
    env["API_FRONT_WORKERS"] = "0"
    env["GEMINI_MODEL"] = gemini_model
    env["AUTO_LAYOUT"] = "1"
    env["FFMPEG_THREADS"] = "4"
    return env


def start_openshorts_server(
    venv_python: Path,
    repo_dir: Path,
    env: dict[str, str],
    *,
    wait_seconds: int = 180,
) -> subprocess.Popen:
    log_path = RUNTIME_HOME / "server.log"
    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        [str(venv_python), "serve.py"],
        cwd=str(repo_dir),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"serve.py exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{API_BASE}/health/ready", timeout=2) as r:
                if r.status == 200:
                    _say(f"✅ OpenShorts API ready on {API_BASE}")
                    return proc
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"OpenShorts API did not become ready within {wait_seconds}s")


def stop_openshorts_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


# --- media slicing, DMCA check, concat, trim --------------------------------

def download_slice(cli: Path, vod_id: str, start_sec: int, end_sec: int, out_path: Path) -> None:
    cmd = [
        str(cli), "videodownload",
        "--id", str(vod_id),
        "-b", str(start_sec),
        "-e", str(end_sec),
        "--trim-mode", "Safe",
        "-t", "4",
        "-o", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"videodownload [{start_sec}-{end_sec}] failed: {proc.stderr[-400:]}")


def detect_mean_volume_db(media_path: Path) -> float | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(media_path), "-af", "volumedetect", "-vn", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return parse_volumedetect_mean_db(proc.stderr)


def concat_slices(slice_paths: list[Path], out_path: Path) -> Path:
    """Concatenate clean DMCA-verified slices into one highlight VOD via stream-copy."""
    if len(slice_paths) == 1:
        shutil.move(str(slice_paths[0]), str(out_path))
        return out_path
    list_file = out_path.parent / "concat_list.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in slice_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(list_file), "-c", "copy", str(out_path)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    list_file.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg concat failed: {proc.stderr[-500:]}")
    return out_path


def probe_duration_seconds(media_path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def enforce_under_59s(media_path: Path) -> tuple[float, bool]:
    """Ensure rendered Short is strictly under 59s; trim cleanly with FFmpeg if needed."""
    dur = probe_duration_seconds(media_path)
    if dur <= MAX_SHORT_DURATION_SECONDS:
        return dur, False
    trimmed_path = media_path.with_name(f"trimmed_{media_path.name}")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(media_path), "-t", str(TRIM_TARGET_SECONDS),
         "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", str(trimmed_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 0 and trimmed_path.is_file():
        os.replace(trimmed_path, media_path)
        return probe_duration_seconds(media_path), True
    trimmed_path.unlink(missing_ok=True)
    return dur, False


# --- OpenShorts HTTP submission & polling -----------------------------------

def submit_to_openshorts(video_path: Path, spec: JobSpec) -> str:
    """Submit highlight VOD to local OpenShorts /api/process via streaming curl multipart."""
    ask_clips = min(15, max(spec.target_clips, spec.target_clips + 2))
    cmd = [
        "curl", "-sS", "-f", "-X", "POST", f"{API_BASE}/api/process",
        "-F", f"file=@{video_path}",
        "-F", "acknowledged=true",
        "-F", "output_format=vertical",
        "-F", "layouts=auto",
        "-F", f"target_clips={ask_clips}",
        "-F", "clip_min_seconds=15",
        "-F", "clip_max_seconds=58",
        "-F", "captions=true",
    ]
    if spec.auto_hook:
        cmd.extend(["-F", "auto_hook=true", "-F", f"auto_hook_style={spec.auto_hook_style}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"POST /api/process failed: {proc.stderr[-400:]}")
    data = json.loads(proc.stdout)
    job_id = str(data.get("job_id") or "")
    if not job_id:
        raise RuntimeError(f"/api/process did not return job_id: {data}")
    return job_id


def wait_for_openshorts_job(job_id: str, *, poll_seconds: float = 5.0, max_seconds: int = 10800) -> dict:
    deadline = time.time() + max_seconds
    seen_logs = 0
    while time.time() < deadline:
        with urllib.request.urlopen(f"{API_BASE}/api/status/{job_id}", timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        logs = data.get("logs") or []
        for line in logs[seen_logs:]:
            _say(f"   {line}")
        seen_logs = len(logs)
        status = data.get("status")
        if status == "completed":
            return data
        if status == "failed":
            raise RuntimeError(f"OpenShorts job {job_id} failed: {logs[-5:]}")
        time.sleep(poll_seconds)
    raise TimeoutError(f"OpenShorts job {job_id} exceeded {max_seconds}s")


# --- Buffer tus upload + GraphQL createPost ---------------------------------

def upload_video_to_buffer_tus(video_path: Path, secrets: WorkerSecrets) -> str:
    """Upload MP4 (<100 MB) in a single tus POST to Buffer and return asset ID."""
    size = video_path.stat().st_size
    if size > BUFFER_MAX_SINGLE_UPLOAD_BYTES:
        raise ValueError(f"{video_path.name} is {size} bytes (>100 MB single-request limit)")

    metadata_hdr = build_tus_metadata_header(video_path.name, secrets.buffer_org_id)
    req = urllib.request.Request(
        BUFFER_TUS_URL,
        data=video_path.read_bytes(),
        headers={
            "Authorization": f"Bearer {secrets.buffer_api_key}",
            "Tus-Resumable": "1.0.0",
            "Upload-Length": str(size),
            "Upload-Offset": "0",
            "Upload-Metadata": metadata_hdr,
            "Content-Type": "application/offset+octet-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"Buffer tus upload returned HTTP {resp.status}")
            raw_body = resp.read().decode("utf-8", errors="replace").strip()
            location = resp.headers.get("Location") or ""
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Buffer tus HTTP {e.code}: {detail}") from e

    if raw_body:
        try:
            body = json.loads(raw_body)
            asset_id = body.get("id") or (body.get("data") or {}).get("id")
            if asset_id:
                return str(asset_id)
        except ValueError:
            pass
    if location:
        return location.rstrip("/").rsplit("/", 1)[-1]
    raise RuntimeError("Buffer tus 201 response did not include an asset id")


def create_buffer_post(
    asset_id: str,
    channel_id: str,
    text: str,
    secrets: WorkerSecrets,
) -> str:
    """Queue a video post on one Buffer channel via GraphQL createPost mutation."""
    payload = json.dumps({
        "query": BUFFER_CREATE_POST_MUTATION,
        "variables": {
            "input": {
                "channelId": channel_id,
                "text": text,
                "schedulingType": "automatic",
                "mode": "addToQueue",
                "assets": [{"video": {"id": asset_id}}],
            }
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        BUFFER_GRAPHQL_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {secrets.buffer_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Buffer GraphQL HTTP {e.code}: {detail}") from e

    if body.get("errors"):
        raise RuntimeError(f"Buffer createPost GraphQL errors: {body['errors']}")
    res = (body.get("data") or {}).get("createPost") or {}
    post_id = (res.get("post") or {}).get("id")
    if not post_id:
        raise RuntimeError(f"Buffer createPost failed: {res.get('message') or res}")
    return str(post_id)


# --- main worker entrypoint -------------------------------------------------

def run_worker(
    *,
    job_path: Path = DEFAULT_JOB_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    job_override: dict | None = None,
) -> RunSummary:
    raw_job = job_override if job_override is not None else json.loads(job_path.read_text(encoding="utf-8"))
    spec = JobSpec.from_dict(raw_job)
    summary = RunSummary(
        vod_id=spec.vod_id,
        channel_login=spec.channel_login,
        vod_title=spec.vod_title,
        gemini_model=spec.gemini_model,
        slices_requested=len(spec.windows),
    )
    server_proc: subprocess.Popen | None = None
    slices_dir = TEMP_ROOT / "slices"
    highlight_path = TEMP_ROOT / f"highlight_{spec.vod_id}.mp4"

    try:
        secrets = load_worker_secrets()
        if not secrets.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY missing from Kaggle Secrets and fallback .env")

        cli = ensure_twitch_downloader_cli()
        venv_python = ensure_openshorts_setup()

        # 1. Download each 5-min hype slice & run FFmpeg volumedetect DMCA check BEFORE concat.
        slices_dir.mkdir(parents=True, exist_ok=True)
        clean_slices: list[Path] = []
        for idx, (start_sec, end_sec) in enumerate(spec.windows, 1):
            slice_file = slices_dir / f"slice_{idx:02d}_{start_sec}_{end_sec}.mp4"
            try:
                _say(f"⬇️ [{idx}/{len(spec.windows)}] Downloading {start_sec}s–{end_sec}s...")
                download_slice(cli, spec.vod_id, start_sec, end_sec, slice_file)
                mean_db = detect_mean_volume_db(slice_file)
                if is_dmca_muted(mean_db):
                    _say(f"🔇 Skipping DMCA-muted slice {idx} ({start_sec}s–{end_sec}s, mean={mean_db} dB)")
                    summary.skipped_muted_slices.append({
                        "index": idx, "start_sec": start_sec, "end_sec": end_sec, "mean_db": mean_db
                    })
                    slice_file.unlink(missing_ok=True)
                    continue
                _say(f"🔊 Slice {idx} clean (mean={mean_db:.1f} dB)")
                clean_slices.append(slice_file)
            except Exception as e:
                summary.errors.append(f"slice {idx} ({start_sec}-{end_sec}): {e}")
                slice_file.unlink(missing_ok=True)

        summary.slices_clean = len(clean_slices)
        if not clean_slices:
            raise RuntimeError("No clean (unmuted) slices survived DMCA audio check")

        # 2. Concatenate clean slices into one highlight VOD and delete raw slices immediately.
        _say(f"🎞️ Concatenating {len(clean_slices)} clean slices into {highlight_path.name}...")
        concat_slices(clean_slices, highlight_path)
        shutil.rmtree(slices_dir, ignore_errors=True)

        # 3. Boot local OpenShorts serve.py (T4 GPU + gemini-4-hydrogen + AUTO_LAYOUT=1).
        env = build_server_env(venv_python, OPENSHORTS_DIR, secrets, spec.gemini_model)
        server_proc = start_openshorts_server(venv_python, OPENSHORTS_DIR, env)

        # 4. Submit highlight VOD & wait for clips.
        job_id = submit_to_openshorts(highlight_path, spec)
        _say(f"🚀 Submitted to OpenShorts (job_id={job_id}, model={spec.gemini_model})")
        highlight_path.unlink(missing_ok=True)
        result_payload = wait_for_openshorts_job(job_id)
        all_clips = ((result_payload.get("result") or {}).get("clips") or [])

        # 5. Rank clips by virality_score descending and take the top K (default 10).
        top_clips = rank_top_clips(all_clips, top_k=spec.target_clips)
        _say(f"🏆 Selected top {len(top_clips)}/{len(all_clips)} clips by virality_score")

        local_out_dir = summary_path.parent / "clips"
        for rank_idx, clip in enumerate(top_clips, 1):
            video_url = str(clip.get("video_url") or "")
            rel = video_url.lstrip("/")
            if rel.startswith("videos/"):
                rel = rel[len("videos/"):]
            mp4_path = OPENSHORTS_DIR / "output" / rel
            if not mp4_path.is_file():
                summary.errors.append(f"rank {rank_idx}: missing rendered file {mp4_path}")
                continue

            dur, trimmed = enforce_under_59s(mp4_path)
            title = str(clip.get("video_title_for_youtube_short") or f"{spec.channel_login} Short #{rank_idx}")
            hook = str(clip.get("viral_hook_text") or "")
            score = float(clip.get("virality_score") or 0.0)
            summary.clips_ranked.append({
                "rank": rank_idx,
                "title": title,
                "hook": hook,
                "virality_score": score,
                "duration_seconds": round(dur, 2),
                "trimmed": trimmed,
            })

            if secrets.buffer_ready:
                try:
                    asset_id = upload_video_to_buffer_tus(mp4_path, secrets)
                    for ch_id in secrets.buffer_channel_ids:
                        post_id = create_buffer_post(asset_id, ch_id, title, secrets)
                        summary.queued_posts.append({
                            "rank": rank_idx, "channel_id": ch_id, "asset_id": asset_id, "post_id": post_id, "title": title
                        })
                    _say(f"📤 Queued rank #{rank_idx} (score={score:.1f}) to {len(secrets.buffer_channel_ids)} channel(s)")
                except Exception as e:
                    summary.errors.append(f"Buffer upload rank #{rank_idx}: {e}")
                finally:
                    mp4_path.unlink(missing_ok=True)
            else:
                # Dry-run / no Buffer secrets: keep top ranked Shorts in /kaggle/working/clips/
                local_out_dir.mkdir(parents=True, exist_ok=True)
                dest = local_out_dir / f"rank_{rank_idx:02d}_score_{score:.1f}_{mp4_path.name}"
                shutil.move(str(mp4_path), str(dest))
                summary.saved_local_clips.append(str(dest))

        # Clean up OpenShorts job output directory to keep disk well below 20 GB.
        shutil.rmtree(OPENSHORTS_DIR / "output" / job_id, ignore_errors=True)
    except Exception as e:
        summary.errors.append(str(e))
        _say(f"❌ Worker error: {e}")
    finally:
        stop_openshorts_server(server_proc)
        highlight_path.unlink(missing_ok=True)
        shutil.rmtree(slices_dir, ignore_errors=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
        _say(f"📄 Wrote {summary_path}")

    return summary


if __name__ == "__main__":
    result = run_worker()
    raise SystemExit(0 if not result.errors or result.queued_posts or result.saved_local_clips else 1)
