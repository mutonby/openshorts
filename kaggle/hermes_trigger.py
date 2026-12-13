#!/usr/bin/env python3
"""Trigger, monitor, and fetch headless OpenShorts jobs on Kaggle GPU via the Kaggle API.

Designed for Hermes Agent (or any CLI/cron automation): stdlib-only, supports
``--json`` output, and bundles all dashboard options into a self-contained
Kaggle script push.

Examples:
    # Submit a Twitch VOD, wait for completion, and download clips + manifest.json:
    python kaggle/hermes_trigger.py submit \\
        --kernel myuser/openshorts-worker \\
        --source "https://www.twitch.tv/videos/2952188930" \\
        --format vertical --target-clips 5 --layouts auto \\
        --auto-hook --caption-preset hormozi --export-srt \\
        --wait --output ./clips --json

    # Check status of a running Kaggle kernel:
    python kaggle/hermes_trigger.py status --kernel myuser/openshorts-worker --json

    # Download finished outputs:
    python kaggle/hermes_trigger.py fetch --kernel myuser/openshorts-worker --output ./clips --json
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/PhatChungus/openshorts"
DEFAULT_BRANCH = "main"


def build_kernel_metadata(kernel_id, *, title=None, gpu=True, internet=True, private=True):
    """Build a valid Kaggle kernel-metadata.json dict for a headless GPU script."""
    if "/" not in kernel_id:
        raise ValueError("kernel_id must be in 'username/kernel-slug' format")
    slug = kernel_id.split("/", 1)[1]
    return {
        "id": kernel_id,
        "title": title or slug.replace("-", " ").title(),
        "code_file": "run_openshorts.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": bool(private),
        "enable_gpu": bool(gpu),
        "enable_tpu": False,
        "enable_internet": bool(internet),
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def render_worker_script(job_config, *, repo_url=DEFAULT_REPO_URL, branch=DEFAULT_BRANCH):
    """Render the self-contained Python script Kaggle executes on its GPU container."""
    cfg_json = json.dumps(job_config, indent=2)
    return f'''"""Auto-generated Kaggle GPU worker for OpenShorts (pushed by hermes_trigger.py)."""
import json
import os
import subprocess
import sys

REPO_URL = {repo_url!r}
BRANCH = {branch!r}
REPO_DIR = "/kaggle/temp/openshorts"

JOB_CONFIG = json.loads({cfg_json!r})

if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "-q", "--depth", "1", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "-q", "-B", BRANCH, "FETCH_HEAD"], check=True)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO_DIR], check=True)

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from kaggle import runner as osk

osk.setup()
manifest = osk.run_job(JOB_CONFIG, out_dir="/kaggle/working")
print("OPENSHORTS_MANIFEST_START")
print(json.dumps(manifest))
print("OPENSHORTS_MANIFEST_END")
'''


def stage_kernel_dir(stage_dir, kernel_id, job_config, *,
                     repo_url=DEFAULT_REPO_URL, branch=DEFAULT_BRANCH,
                     gpu=True, private=True):
    """Write kernel-metadata.json and run_openshorts.py into stage_dir."""
    stage = Path(stage_dir)
    stage.mkdir(parents=True, exist_ok=True)
    meta = build_kernel_metadata(kernel_id, gpu=gpu, internet=True, private=private)
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (stage / "run_openshorts.py").write_text(
        render_worker_script(job_config, repo_url=repo_url, branch=branch)
    )
    return stage


def _run_kaggle(args):
    exe = shutil.which("kaggle")
    if not exe:
        raise RuntimeError(
            "kaggle CLI not found. Install it with `pip install kaggle` and configure "
            "~/.kaggle/kaggle.json (or KAGGLE_USERNAME + KAGGLE_KEY)."
        )
    proc = subprocess.run([exe, *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def get_status(kernel_id):
    out = _run_kaggle(["kernels", "status", kernel_id])
    low = out.lower()
    if "complete" in low:
        state = "complete"
    elif "error" in low or "cancel" in low:
        state = "error"
    elif "running" in low:
        state = "running"
    elif "queued" in low:
        state = "queued"
    else:
        state = "unknown"
    return {"kernel": kernel_id, "state": state, "raw": out}


def fetch_output(kernel_id, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = _run_kaggle(["kernels", "output", kernel_id, "-p", str(out)])
    manifest_path = out / "manifest.json"
    manifest = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except ValueError:
            manifest = None
    return {"kernel": kernel_id, "output_dir": str(out), "manifest": manifest, "raw": raw}


def _emit(payload, as_json):
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload.get("raw") or json.dumps(payload, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description="Hermes Agent -> Kaggle GPU OpenShorts automation")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_sub = sub.add_parser("submit", help="Push and run an OpenShorts job on Kaggle GPU")
    s_sub.add_argument("--kernel", required=True, help="Kaggle kernel id: username/slug")
    s_sub.add_argument("--source", required=True, help="Video URL (Twitch/YouTube/etc.)")
    s_sub.add_argument("--config-file", help="Optional JSON file with full job_config")
    s_sub.add_argument("--format", default="auto", choices=["auto", "vertical", "horizontal", "square"])
    s_sub.add_argument("--target-clips", type=int, default=None)
    s_sub.add_argument("--clip-min-seconds", type=float, default=None)
    s_sub.add_argument("--clip-max-seconds", type=float, default=None)
    s_sub.add_argument("--layouts", default="auto", help="Comma-separated: auto,none,split,screencast,speaker_cut,punch_in")
    s_sub.add_argument("--no-captions", action="store_true")
    s_sub.add_argument("--caption-preset", default=None, help="default/hormozi/pill/lime/oneword/cine/clean")
    s_sub.add_argument("--auto-hook", action="store_true")
    s_sub.add_argument("--auto-hook-style", default="pill")
    s_sub.add_argument("--export-srt", action="store_true")
    s_sub.add_argument("--create-zip", action="store_true")
    s_sub.add_argument("--webhook-url", default=None)
    s_sub.add_argument("--gemini-model", default=None)
    s_sub.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    s_sub.add_argument("--branch", default=DEFAULT_BRANCH)
    s_sub.add_argument("--wait", action="store_true", help="Poll until Kaggle finishes")
    s_sub.add_argument("--poll-seconds", type=int, default=30)
    s_sub.add_argument("--output", default=None, help="Download outputs here after --wait")
    s_sub.add_argument("--dry-run-dir", default=None, help="Write staged files here and exit without pushing")
    s_sub.add_argument("--json", action="store_true")

    s_stat = sub.add_parser("status", help="Check Kaggle kernel status")
    s_stat.add_argument("--kernel", required=True)
    s_stat.add_argument("--json", action="store_true")

    s_fetch = sub.add_parser("fetch", help="Download clips and manifest.json from Kaggle")
    s_fetch.add_argument("--kernel", required=True)
    s_fetch.add_argument("--output", required=True)
    s_fetch.add_argument("--json", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "status":
        _emit(get_status(args.kernel), args.json)
        return 0

    if args.cmd == "fetch":
        _emit(fetch_output(args.kernel, args.output), args.json)
        return 0

    # submit
    job_config = json.loads(Path(args.config_file).read_text()) if args.config_file else {}
    job_config.update({
        "source": args.source,
        "format": args.format,
        "captions": not args.no_captions,
        "auto_hook": args.auto_hook,
        "auto_hook_style": args.auto_hook_style,
        "export_srt": args.export_srt,
        "create_zip": args.create_zip,
    })
    if args.target_clips is not None:
        job_config["target_clips"] = args.target_clips
    if args.clip_min_seconds is not None:
        job_config["clip_min_seconds"] = args.clip_min_seconds
    if args.clip_max_seconds is not None:
        job_config["clip_max_seconds"] = args.clip_max_seconds
    if args.layouts:
        job_config["layouts"] = [x.strip() for x in args.layouts.split(",") if x.strip()]
    if args.caption_preset:
        job_config["caption_preset"] = args.caption_preset
    if args.webhook_url:
        job_config["webhook_url"] = args.webhook_url
    if args.gemini_model:
        job_config["gemini_model"] = args.gemini_model

    if args.dry_run_dir:
        staged = stage_kernel_dir(
            args.dry_run_dir, args.kernel, job_config,
            repo_url=args.repo_url, branch=args.branch,
        )
        _emit({"staged_dir": str(staged), "job_config": job_config}, args.json)
        return 0

    with tempfile.TemporaryDirectory(prefix="openshorts-kaggle-") as tmp:
        stage_kernel_dir(tmp, args.kernel, job_config, repo_url=args.repo_url, branch=args.branch)
        push_out = _run_kaggle(["kernels", "push", "-p", tmp])

    result = {"kernel": args.kernel, "pushed": True, "raw": push_out}
    if not args.wait:
        _emit(result, args.json)
        return 0

    while True:
        time.sleep(args.poll_seconds)
        st = get_status(args.kernel)
        if st["state"] == "complete":
            result["status"] = st
            break
        if st["state"] == "error":
            result["status"] = st
            _emit(result, args.json)
            return 1

    if args.output:
        result["fetched"] = fetch_output(args.kernel, args.output)
    _emit(result, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
