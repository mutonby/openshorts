"""Headless OpenShorts runner for Kaggle GPU Notebooks (and Hermes Agent automation).

Kaggle has no interactive dashboard iframe proxy, so this module exposes all of
the dashboard's clip-generation and post-processing controls through a plain
JSON-serialisable ``config`` dict:

    from kaggle import runner as osk
    osk.setup()
    manifest = osk.run_job({
        "source": "https://www.twitch.tv/videos/2952188930",
        "format": "vertical",
        "target_clips": 5,
        "clip_min_seconds": 20,
        "clip_max_seconds": 60,
        "layouts": ["auto"],
        "captions": True,
        "caption_preset": "hormozi",
        "auto_hook": True,
        "auto_hook_style": "pill",
        "export_srt": True,
        "create_zip": True,
    })

Everything temporary (venv, model caches, source downloads) lives under
``/kaggle/temp`` so ``/kaggle/working`` (20 GB output cap) stays clean and only
holds finished clips, subtitles, and ``manifest.json``.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from colab import launcher as _colab

REPO = Path(__file__).resolve().parent.parent
TEMP_HOME = Path(os.environ.get("OPENSHORTS_KAGGLE_HOME", "/kaggle/temp/openshorts-runtime"))
VENV = TEMP_HOME / "venv"
VENV_OK = VENV / ".openshorts-venv-ok"
CACHE = TEMP_HOME / "cache"
WORK_DIR = Path(os.environ.get("OPENSHORTS_KAGGLE_OUTPUT", "/kaggle/working/openshorts-output"))

SECRET_NAMES = _colab.SECRET_NAMES

# Mirrors app.py's LAYOUT_ENV / LAYOUT_IMPLIES so Kaggle jobs behave identically
# to dashboard jobs.
LAYOUT_ENV = {
    "split": "SPLIT_LAYOUT",
    "screencast": "SCREENCAST_LAYOUT",
    "speaker_cut": "SPEAKER_CUT",
    "punch_in": "PUNCH_IN",
}
LAYOUT_IMPLIES = {
    "split": ["SPEAKER_SIGNAL"],
    "speaker_cut": ["SPEAKER_SIGNAL"],
}
VALID_FORMATS = ("auto", "vertical", "horizontal", "square")
VALID_HOOK_STYLES = ("pill", "classic", "dark", "yellow", "red", "outline", "outline_yellow")
VALID_CAPTION_PRESETS = ("default", "hormozi", "pill", "lime", "oneword", "cine", "clean")


# --- pure helpers (unit-tested) ---------------------------------------------

def layout_env(requested):
    """Map dashboard layout names (auto/none/split/screencast/speaker_cut/punch_in)
    to the subprocess env flags main.py reads."""
    env = {}
    for name in requested or []:
        key = str(name).strip().lower()
        if key == "auto":
            env["AUTO_LAYOUT"] = "1"
        elif key == "none":
            env["AUTO_LAYOUT"] = "0"
        elif key in LAYOUT_ENV:
            env[LAYOUT_ENV[key]] = "1"
            for extra in LAYOUT_IMPLIES.get(key, []):
                env[extra] = "1"
    return env


def validate_config(config):
    """Normalise and validate a headless job config dict; raises ValueError on bad input."""
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object / dict")
    cfg = dict(config)
    source = str(cfg.get("source") or "").strip()
    if not source:
        raise ValueError("config['source'] is required (URL or file path)")
    cfg["source"] = source

    fmt = str(cfg.get("format") or "auto").strip().lower()
    if fmt not in VALID_FORMATS:
        raise ValueError(f"format must be one of {VALID_FORMATS}, got {fmt!r}")
    cfg["format"] = fmt

    if cfg.get("target_clips") not in (None, ""):
        n = int(cfg["target_clips"])
        if not (1 <= n <= 15):
            raise ValueError("target_clips must be between 1 and 15")
        cfg["target_clips"] = n
    else:
        cfg["target_clips"] = None

    min_s = float(cfg["clip_min_seconds"]) if cfg.get("clip_min_seconds") not in (None, "") else None
    max_s = float(cfg["clip_max_seconds"]) if cfg.get("clip_max_seconds") not in (None, "") else None
    if min_s is not None and not (5 <= min_s <= 175):
        raise ValueError("clip_min_seconds must be between 5 and 175")
    if max_s is not None and not (10 <= max_s <= 180):
        raise ValueError("clip_max_seconds must be between 10 and 180")
    if min_s is not None and max_s is not None and max_s < min_s + 5:
        raise ValueError("clip_max_seconds must be at least 5s above clip_min_seconds")
    cfg["clip_min_seconds"] = min_s
    cfg["clip_max_seconds"] = max_s

    preset = cfg.get("caption_preset")
    if preset:
        preset = str(preset).strip().lower()
        if preset not in VALID_CAPTION_PRESETS:
            raise ValueError(f"caption_preset must be one of {VALID_CAPTION_PRESETS}, got {preset!r}")
    cfg["caption_preset"] = preset or None

    hook_style = str(cfg.get("auto_hook_style") or "pill").strip().lower()
    if hook_style not in VALID_HOOK_STYLES:
        raise ValueError(f"auto_hook_style must be one of {VALID_HOOK_STYLES}, got {hook_style!r}")
    cfg["auto_hook_style"] = hook_style

    if isinstance(cfg.get("layouts"), str):
        cfg["layouts"] = [x.strip() for x in cfg["layouts"].split(",") if x.strip()]

    return cfg


def job_env(base, config, secrets, *, repo=REPO, venv=VENV, cache=CACHE,
            cuda_dirs=(), gpu=True):
    """Build the subprocess environment for main.py on Kaggle."""
    cfg = validate_config(config)
    env = dict(base)
    path = [str(repo / "bin"), str(venv / "bin"), env.get("PATH", "")]
    env["PATH"] = os.pathsep.join(p for p in path if p)
    if cuda_dirs:
        ld = [*cuda_dirs, env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in ld if p)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "BILLING_ENABLED": "0",
        "MEDIAPIPE_MODEL_DIR": str(cache / "mediapipe"),
        "YOLO_MODEL_PATH": str(cache / "yolov8n.pt"),
        "HF_HOME": str(cache / "huggingface"),
        "VIRTUAL_ENV": str(venv),
    })
    # Kaggle GPU containers give 4 vCPUs / ~30 GB RAM / 15 GB T4 VRAM.
    env.setdefault("FFMPEG_THREADS", "4")
    env.setdefault("MAX_CONCURRENT_JOBS", "1")
    env.setdefault("ASR_HOST_SLOTS", "1")
    if gpu:
        env.setdefault("TRANSCRIBE_BACKEND", "parakeet")
        env.setdefault("ASR_LANGUAGE_PROBE", "1")
        env.setdefault("WHISPER_DEVICE", "cuda")
        env.setdefault("WHISPER_COMPUTE", "float16")
        env.setdefault("WHISPER_MODEL", "large-v3-turbo")
        env.setdefault("FFMPEG_ENCODER", "auto")

    # Dashboard generation controls
    if cfg["target_clips"] is not None:
        env["CLIP_TARGET_MIN"] = env["CLIP_TARGET_MAX"] = str(cfg["target_clips"])
    if cfg["clip_min_seconds"] is not None:
        env["CLIP_MIN_SECONDS"] = str(cfg["clip_min_seconds"])
    if cfg["clip_max_seconds"] is not None:
        env["CLIP_MAX_SECONDS"] = str(cfg["clip_max_seconds"])

    env.update(layout_env(cfg.get("layouts")))

    # Captions: if a non-default preset is requested, skip main.py's default
    # auto-caption pass and burn the chosen preset cleanly in post-processing.
    captions_on = cfg.get("captions", True)
    if not captions_on or (cfg["caption_preset"] and cfg["caption_preset"] != "default"):
        env["AUTO_CAPTIONS"] = "0"
    else:
        env["AUTO_CAPTIONS"] = "1"

    if cfg.get("auto_hook"):
        env["AUTO_HOOK"] = "1"
        env["AUTO_HOOK_STYLE"] = cfg["auto_hook_style"]
        if cfg.get("auto_hook_seconds") is not None:
            env["AUTO_HOOK_SECONDS"] = str(cfg["auto_hook_seconds"])

    if cfg.get("gemini_model"):
        env["GEMINI_MODEL"] = str(cfg["gemini_model"]).strip()

    for name in SECRET_NAMES:
        val = (secrets.get(name) or "").strip()
        if val:
            env[name] = val
    return env


def build_manifest(out_dir, config, *, published=None, zip_path=None):
    """Build a machine-readable manifest.json dict from main.py's output directory."""
    out_dir = Path(out_dir)
    meta_files = sorted(out_dir.glob("*_metadata.json"))
    meta = {}
    stem = ""
    if meta_files:
        try:
            meta = json.loads(meta_files[0].read_text())
            stem = meta_files[0].name[: -len("_metadata.json")]
        except (OSError, ValueError):
            meta = {}
    shorts = meta.get("shorts") or []

    def _clip_num(p):
        m = re.search(r"_clip_(\d+)\.mp4$", p.name)
        return (int(m.group(1)) if m else 10 ** 6, p.name)

    # Prefer final captioned/hooked/preset files when present; group by clip index.
    by_idx = {}
    for p in sorted(out_dir.glob("*.mp4"), key=_clip_num):
        m = re.search(r"_clip_(\d+)\.mp4$", p.name)
        if not m:
            continue
        idx = int(m.group(1)) - 1
        # Prefer preset_ > hooked_ > subtitled_ > raw clip
        rank = 0
        if p.name.startswith("preset_"):
            rank = 4
        elif p.name.startswith("hooked_"):
            rank = 3
        elif p.name.startswith("subtitled_"):
            rank = 2
        else:
            rank = 1
        if idx not in by_idx or rank > by_idx[idx][0]:
            by_idx[idx] = (rank, p)

    clips = []
    pub_map = published or {}
    for idx in sorted(by_idx):
        _, path = by_idx[idx]
        s = shorts[idx] if idx < len(shorts) else {}
        srt_candidate = out_dir / f"{stem}_clip_{idx + 1}.srt" if stem else path.with_suffix(".srt")
        clips.append({
            "index": idx,
            "filename": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size if path.exists() else 0,
            "title": s.get("video_title_for_youtube_short") or "",
            "hook": s.get("viral_hook_text") or "",
            "description": s.get("video_description_for_tiktok") or s.get("summary") or "",
            "start": s.get("start"),
            "end": s.get("end"),
            "score": s.get("virality_score"),
            "srt_file": srt_candidate.name if srt_candidate.exists() else None,
            "published": pub_map.get(idx),
        })

    return {
        "status": "completed",
        "source": config.get("source"),
        "output_dir": str(out_dir),
        "clip_count": len(clips),
        "zip_file": Path(zip_path).name if zip_path else None,
        "clips": clips,
        "cost_analysis": meta.get("cost_analysis"),
    }


# --- Kaggle environment & setup ---------------------------------------------

def in_kaggle():
    return Path("/kaggle").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _say(msg):
    print(msg, flush=True)


def _venv_python():
    return VENV / "bin" / "python"


def load_secrets(extra=None):
    """Load secrets from Kaggle Secrets (UserSecretsClient), falling back to os.environ."""
    out = {}
    client = None
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        client = None
    for name in SECRET_NAMES:
        val = None
        if extra and extra.get(name):
            val = extra[name]
        if not val and client is not None:
            try:
                val = client.get_secret(name)
            except Exception:
                val = None
        if not val:
            val = os.environ.get(name)
        if val and str(val).strip():
            out[name] = str(val).strip()
    return out


def setup():
    """Install apt dependencies, fonts, Python packages, and models into /kaggle/temp.
    Safe to re-run: completed steps are skipped."""
    started = time.time()
    gpu = _colab.has_gpu()
    _say(f"OpenShorts Kaggle setup ({'GPU' if gpu else 'CPU only'})")
    _colab._apt()

    # Point the shared Colab venv builder at /kaggle/temp so we don't eat into
    # /kaggle/working's 20 GB output quota.
    _colab.HOME = TEMP_HOME
    _colab.VENV = VENV
    _colab.VENV_OK = VENV_OK
    _colab.CACHE = CACHE
    _colab._python_packages(gpu)
    _colab._models()
    _say(f"✅ Kaggle setup done in {time.time() - started:.0f} s")
    return {"gpu": gpu, "venv": str(VENV), "cache": str(CACHE)}


def _apply_caption_preset(out_dir, preset_name, env):
    """Burn a named dashboard caption preset (hormozi/pill/lime/oneword/cine/clean)
    onto each generated clip using the saved transcript."""
    script = f"""
import glob, json, os, re
import subtitles as subs

out_dir = {str(out_dir)!r}
preset_name = {preset_name!r}
preset = subs.CAPTION_PRESETS[preset_name]
meta_files = sorted(glob.glob(os.path.join(out_dir, "*_metadata.json")))
transcript_files = sorted(glob.glob(os.path.join(out_dir, "*_transcript.json")))
if not meta_files or not transcript_files:
    raise SystemExit(0)
meta = json.loads(open(meta_files[0]).read())
transcript = json.loads(open(transcript_files[0]).read())
shorts = meta.get("shorts") or []
stem = os.path.basename(meta_files[0])[:-len("_metadata.json")]
for i, s in enumerate(shorts):
    clip = os.path.join(out_dir, f"{{stem}}_clip_{{i + 1}}.mp4")
    if not os.path.exists(clip):
        continue
    ass_path = os.path.join(out_dir, f"preset_{{i + 1}}.ass")
    out_clip = os.path.join(out_dir, f"preset_{{preset_name}}_{{stem}}_clip_{{i + 1}}.mp4")
    start, end = float(s.get("start") or 0), float(s.get("end") or 0)
    opts = {{k: v for k, v in preset.items() if k not in ("style", "max_chars", "max_duration")}}
    subs.generate_ass(
        transcript, start, end, ass_path,
        max_chars=preset.get("max_chars", 18),
        max_duration=preset.get("max_duration", 1.4),
        **opts,
    )
    subs.burn_subtitles(clip, ass_path, out_clip)
    try:
        os.remove(ass_path)
    except OSError:
        pass
    print(f"✨ Burned caption preset '{{preset_name}}' on clip {{i + 1}}", flush=True)
"""
    _colab._run([_venv_python(), "-c", script], cwd=REPO, env=env)


def _export_srts(out_dir, env):
    """Export per-clip .srt files alongside each generated clip."""
    script = f"""
import glob, json, os
import subtitles as subs

out_dir = {str(out_dir)!r}
meta_files = sorted(glob.glob(os.path.join(out_dir, "*_metadata.json")))
transcript_files = sorted(glob.glob(os.path.join(out_dir, "*_transcript.json")))
if not meta_files or not transcript_files:
    raise SystemExit(0)
meta = json.loads(open(meta_files[0]).read())
transcript = json.loads(open(transcript_files[0]).read())
shorts = meta.get("shorts") or []
stem = os.path.basename(meta_files[0])[:-len("_metadata.json")]
for i, s in enumerate(shorts):
    srt_path = os.path.join(out_dir, f"{{stem}}_clip_{{i + 1}}.srt")
    subs.generate_srt(transcript, float(s.get("start") or 0), float(s.get("end") or 0), srt_path)
    print(f"📝 Exported {{os.path.basename(srt_path)}}", flush=True)
"""
    _colab._run([_venv_python(), "-c", script], cwd=REPO, env=env)


def _publish_upload_post(manifest_clips, publish_cfg, api_key):
    """Optionally auto-publish selected clips via Upload-Post API."""
    if not api_key:
        _say("⚠️ publish requested but UPLOAD_POST_API_KEY is not set; skipping.")
        return {}
    user = str(publish_cfg.get("user") or "").strip()
    platforms = publish_cfg.get("platforms") or []
    if not user or not platforms:
        _say("⚠️ publish requires 'user' and 'platforms'; skipping.")
        return {}
    selected = publish_cfg.get("clips", "all")
    results = {}
    import urllib.error
    # Use curl (always present) for reliable multipart video upload without extra deps.
    for clip in manifest_clips:
        idx = clip["index"]
        if selected != "all" and idx not in selected:
            continue
        cmd = [
            "curl", "-sS", "-X", "POST", "https://api.upload-post.com/api/upload",
            "-H", f"Authorization: Apikey {api_key}",
            "-F", f"user={user}",
            "-F", f"title={clip['title'] or clip['filename']}",
            "-F", f"video=@{clip['path']}",
        ]
        for p in platforms:
            cmd.extend(["-F", f"platform[]={p}"])
        if publish_cfg.get("scheduled_date"):
            cmd.extend(["-F", f"scheduled_date={publish_cfg['scheduled_date']}"])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        try:
            body = json.loads(proc.stdout)
        except ValueError:
            body = {"raw": proc.stdout[-500:], "returncode": proc.returncode}
        results[idx] = body
        _say(f"🚀 Published clip {idx + 1} to {platforms}: {str(body)[:160]}")
    return results


def _post_webhook(url, manifest):
    try:
        data = json.dumps(manifest).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            _say(f"📡 Webhook delivered ({resp.status}) -> {url}")
    except Exception as e:
        _say(f"⚠️ Webhook failed ({e})")


def run_job(config, *, out_dir=None, secrets=None):
    """Run a full headless OpenShorts job on Kaggle and write manifest.json."""
    cfg = validate_config(config)
    if not _venv_python().exists():
        raise RuntimeError("Run setup() before run_job().")
    sec = load_secrets(secrets)
    if not sec.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Add it in Kaggle Secrets (or pass secrets=...).")

    gpu = _colab.has_gpu()
    cuda = _colab.nvidia_library_dirs(_colab._site_dirs(_venv_python())) if gpu else []
    env = job_env(os.environ, cfg, sec, repo=REPO, venv=VENV, cache=CACHE, cuda_dirs=cuda, gpu=gpu)

    out = Path(out_dir or WORK_DIR)
    out.mkdir(parents=True, exist_ok=True)
    is_link = cfg["source"].startswith(("http://", "https://"))
    if not is_link and not Path(cfg["source"]).is_file():
        raise FileNotFoundError(cfg["source"])

    cmd = [
        str(_venv_python()), "-u", "main.py",
        "-u" if is_link else "-i", cfg["source"],
        "-o", str(out),
        "--format", cfg["format"],
    ]
    if cfg.get("skip_analysis"):
        cmd.append("--skip-analysis")
    if cfg.get("keep_original"):
        cmd.append("--keep-original")

    _say(f"🎬 Running OpenShorts ({'GPU' if gpu else 'CPU'}): {cfg['source']}")
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"main.py failed with exit code {proc.returncode}")

    if cfg.get("captions", True) and cfg["caption_preset"] and cfg["caption_preset"] != "default":
        _apply_caption_preset(out, cfg["caption_preset"], env)

    if cfg.get("export_srt"):
        _export_srts(out, env)

    # First manifest pass so publisher sees final clip paths.
    manifest = build_manifest(out, cfg)
    published = {}
    if cfg.get("publish"):
        published = _publish_upload_post(manifest["clips"], cfg["publish"], sec.get("UPLOAD_POST_API_KEY"))

    zip_path = None
    if cfg.get("create_zip"):
        zip_base = out / "clips"
        zip_path = shutil.make_archive(str(zip_base), "zip", out, ".")
        _say(f"📦 Created {zip_path}")

    manifest = build_manifest(out, cfg, published=published, zip_path=zip_path)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _say(f"✅ Done: {manifest['clip_count']} clip(s) -> {manifest_path}")

    if cfg.get("webhook_url"):
        _post_webhook(cfg["webhook_url"], manifest)

    return manifest
