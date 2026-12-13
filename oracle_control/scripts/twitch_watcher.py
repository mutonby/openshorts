#!/usr/bin/env python3
"""15-minute zero-token Twitch VOD watcher & Kaggle GPU dispatcher (Oracle ARM64).

Designed to run as a Hermes `no_agent` cron job with delivery routed to Discord:
- Never downloads video files or runs FFmpeg on Oracle ARM64.
- Never passes Twitch credentials to Kaggle.
- Prints NOTHING to stdout on idle ticks so Discord stays completely silent.
- Prints a concise Discord summary only when a Kaggle GPU batch completes (or errors).

Two-layer hype selection:
1. Downloads only Twitch chat replay JSON via native LinuxArm64 `TwitchDownloaderCLI chatdownload`.
2. Bins chat message + emote velocity into 15-second buckets and picks up to 10
   non-overlapping 5-minute (300 s) hype windows (~50 min total highlight VOD)
   so Kaggle's GPU worker can DMCA-check each slice, concatenate clean slices,
   and run OpenShorts with `gemini-4-hydrogen` to rank and upload the top 10 Shorts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHANNELS_PATH = REPO_ROOT / "oracle_control" / "config" / "channels.json"
DEFAULT_STATE_PATH = REPO_ROOT / "oracle_control" / "state.json"
DEFAULT_PAYLOAD_DIR = REPO_ROOT / "job_payload"
DEFAULT_WORKER_DIR = REPO_ROOT / "kaggle_worker"
DEFAULT_ENV_PATH = Path.home() / ".hermes" / ".env"

TWITCH_TOKEN_URL = "https://id.twitch.tv/oauth2/token"
TWITCH_USERS_URL = "https://api.twitch.tv/helix/users"
TWITCH_VIDEOS_URL = "https://api.twitch.tv/helix/videos"

MAX_VOD_SECONDS = 12 * 3600  # skip >12h VODs to avoid long-VOD HLS seeking bugs
BUCKET_SECONDS = 15
DEFAULT_MAX_WINDOWS = 10
DEFAULT_WINDOW_SECONDS = 300  # 10 x 5 min = ~50 min highlight VOD
DEFAULT_MIN_GAP_SECONDS = 60  # minimum gap between non-overlapping 5-min windows
KAGGLE_INDEX_SLEEP_SECONDS = 15


@dataclass(frozen=True)
class TwitchVod:
    vod_id: str
    user_id: str
    channel_login: str
    url: str
    title: str
    duration_seconds: int
    created_at: str


@dataclass(frozen=True)
class HypeWindow:
    start_sec: int
    end_sec: int
    score: float


@dataclass
class ActiveJob:
    vod_id: str
    channel_login: str
    vod_title: str
    kernel_id: str
    started_at: float


@dataclass
class WatcherState:
    processed_vod_ids: list[str] = field(default_factory=list)
    active_job: ActiveJob | None = None
    twitch_token: str = ""
    twitch_token_expires_at: float = 0.0

    @classmethod
    def load(cls, path: Path) -> WatcherState:
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        aj = raw.get("active_job")
        active = ActiveJob(**aj) if isinstance(aj, dict) else None
        return cls(
            processed_vod_ids=[str(x) for x in raw.get("processed_vod_ids", [])],
            active_job=active,
            twitch_token=str(raw.get("twitch_token") or ""),
            twitch_token_expires_at=float(raw.get("twitch_token_expires_at") or 0.0),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "processed_vod_ids": self.processed_vod_ids[-500:],
            "active_job": asdict(self.active_job) if self.active_job else None,
            "twitch_token": self.twitch_token,
            "twitch_token_expires_at": self.twitch_token_expires_at,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def load_env_file(path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in env:
            env[k] = v
    return env


def parse_twitch_duration(duration: str) -> int:
    """Parse Twitch Helix duration strings like '2h15m30s', '45m12s', '58s' into seconds."""
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", duration.strip().lower())
    if not m or not any(m.groups()):
        return 0
    hours = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    secs = int(m.group(3) or 0)
    return hours * 3600 + mins * 60 + secs


def compute_hype_windows(
    comments: list[dict],
    vod_duration_seconds: int,
    *,
    bucket_seconds: int = BUCKET_SECONDS,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    max_windows: int = DEFAULT_MAX_WINDOWS,
    min_gap_seconds: int = DEFAULT_MIN_GAP_SECONDS,
) -> list[HypeWindow]:
    """Bin chat + emote velocity into 15s buckets and pick top non-overlapping hype windows.

    Emote-rich messages get a boost (each emote adds +0.5 weight) so bursty
    VTuber/Twitch reactions (KEKW, OMEGALUL, LULW, etc.) outrank slow text chat.
    Returns windows sorted chronologically so concatenation preserves VOD flow.
    """
    if not comments or vod_duration_seconds <= 0:
        return []

    num_buckets = max(1, (vod_duration_seconds // bucket_seconds) + 1)
    buckets = [0.0] * num_buckets
    for c in comments:
        offset = c.get("content_offset_seconds")
        if offset is None:
            continue
        try:
            t = float(offset)
        except (TypeError, ValueError):
            continue
        if t < 0 or t > vod_duration_seconds:
            continue
        idx = min(int(t // bucket_seconds), num_buckets - 1)
        msg = c.get("message") or {}
        emoticons = msg.get("emoticons") or []
        fragments = msg.get("fragments") or []
        emote_count = len(emoticons) or sum(1 for f in fragments if isinstance(f, dict) and f.get("emoticon"))
        buckets[idx] += 1.0 + 0.5 * emote_count

    span_buckets = max(1, window_seconds // bucket_seconds)
    if num_buckets <= span_buckets:
        return [HypeWindow(start_sec=0, end_sec=min(vod_duration_seconds, window_seconds), score=round(sum(buckets), 2))]

    # Sliding window sum over 15s buckets.
    running = sum(buckets[:span_buckets])
    scored: list[tuple[float, int]] = [(running, 0)]
    for i in range(1, num_buckets - span_buckets + 1):
        running += buckets[i + span_buckets - 1] - buckets[i - 1]
        scored.append((running, i))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))

    picked: list[HypeWindow] = []
    for score, start_bucket in scored:
        if score <= 0:
            break
        start_sec = start_bucket * bucket_seconds
        end_sec = min(vod_duration_seconds, start_sec + window_seconds)
        if end_sec - start_sec < min(60, vod_duration_seconds):
            continue
        # Enforce non-overlapping spacing with min_gap_seconds buffer.
        overlaps = any(
            not (end_sec + min_gap_seconds <= w.start_sec or start_sec >= w.end_sec + min_gap_seconds)
            for w in picked
        )
        if overlaps:
            continue
        picked.append(HypeWindow(start_sec=start_sec, end_sec=end_sec, score=round(score, 2)))
        if len(picked) >= max_windows:
            break

    picked.sort(key=lambda w: w.start_sec)
    return picked


def _twitch_get_json(url: str, client_id: str, token: str, *, timeout: int = 20) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Client-Id": client_id, "Authorization": f"Bearer {token}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_twitch_token(state: WatcherState, client_id: str, client_secret: str) -> str:
    now = time.time()
    if state.twitch_token and state.twitch_token_expires_at > now + 300:
        return state.twitch_token
    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials",
    }).encode("utf-8")
    req = urllib.request.Request(TWITCH_TOKEN_URL, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    token = str(body.get("access_token") or "")
    expires_in = int(body.get("expires_in") or 3600)
    if not token:
        raise RuntimeError("Twitch Client Credentials did not return access_token")
    state.twitch_token = token
    state.twitch_token_expires_at = now + expires_in
    return token


def fetch_user_ids(logins: list[str], client_id: str, token: str) -> dict[str, str]:
    if not logins:
        return {}
    query = urllib.parse.urlencode([("login", l.lower()) for l in logins])
    body = _twitch_get_json(f"{TWITCH_USERS_URL}?{query}", client_id, token)
    return {str(u["login"]).lower(): str(u["id"]) for u in (body.get("data") or []) if u.get("id")}


def fetch_recent_vods(user_id: str, channel_login: str, client_id: str, token: str) -> list[TwitchVod]:
    query = urllib.parse.urlencode({"user_id": user_id, "type": "archive", "first": 3})
    body = _twitch_get_json(f"{TWITCH_VIDEOS_URL}?{query}", client_id, token)
    out: list[TwitchVod] = []
    for v in body.get("data") or []:
        dur = parse_twitch_duration(str(v.get("duration") or ""))
        if dur <= 0 or dur > MAX_VOD_SECONDS:
            continue
        out.append(TwitchVod(
            vod_id=str(v["id"]),
            user_id=user_id,
            channel_login=channel_login,
            url=str(v.get("url") or f"https://www.twitch.tv/videos/{v['id']}"),
            title=str(v.get("title") or ""),
            duration_seconds=dur,
            created_at=str(v.get("created_at") or ""),
        ))
    return out


def download_chat_json(vod_id: str, cli_path: str, out_json: Path) -> list[dict]:
    """Download Twitch chat replay JSON only (never video) via TwitchDownloaderCLI."""
    cmd = [cli_path, "chatdownload", "--id", str(vod_id), "-o", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"TwitchDownloaderCLI chatdownload failed ({proc.returncode}): {proc.stderr[-500:]}")
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    return list(raw.get("comments") or [])


def _kaggle_env(env: dict[str, str]) -> dict[str, str]:
    """Build subprocess env for kaggle CLI without leaking Twitch credentials."""
    out = {k: v for k, v in env.items() if not k.startswith("TWITCH_")}
    if env.get("KAGGLE_API_TOKEN") and not out.get("KAGGLE_KEY"):
        out["KAGGLE_KEY"] = env["KAGGLE_API_TOKEN"]
    return out


def _run_kaggle(args: list[str], env: dict[str, str]) -> str:
    exe = shutil.which("kaggle")
    if not exe:
        raise RuntimeError("kaggle CLI not found in PATH")
    proc = subprocess.run([exe, *args], capture_output=True, text=True, env=_kaggle_env(env))
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def write_job_payload(
    payload_dir: Path,
    vod: TwitchVod,
    windows: list[HypeWindow],
    *,
    kaggle_username: str | None = None,
    target_clips: int = 10,
    gemini_model: str = "gemini-4-hydrogen",
) -> Path:
    payload_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "vod_id": vod.vod_id,
        "channel_login": vod.channel_login,
        "vod_url": vod.url,
        "vod_title": vod.title,
        "vod_duration_seconds": vod.duration_seconds,
        "target_clips": target_clips,
        "gemini_model": gemini_model,
        "windows": [[w.start_sec, w.end_sec] for w in windows],
    }
    job_path = payload_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    meta_path = payload_dir / "dataset-metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "title": "Clip Job Queue",
            "id": f"{kaggle_username or '<KAGGLE_USERNAME>'}/clip-job-queue",
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }
    if kaggle_username and "<KAGGLE_USERNAME>" in str(meta.get("id", "")):
        meta["id"] = f"{kaggle_username}/clip-job-queue"
    meta["isPrivate"] = True
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return job_path


def format_discord_summary(summary: dict) -> str:
    """Format a concise Discord-ready completion summary from Kaggle's run_summary.json."""
    channel = summary.get("channel_login") or "unknown"
    vod_id = summary.get("vod_id") or "?"
    queued = summary.get("queued_posts") or []
    ranked = summary.get("clips_ranked") or []
    muted = summary.get("skipped_muted_slices") or []
    errors = summary.get("errors") or []
    top_scores = [
        f"{c.get('virality_score'):.1f}"
        for c in ranked[:3]
        if isinstance(c.get("virality_score"), (int, float))
    ]
    lines = [
        f"**OpenShorts Kaggle Batch Done** — `{channel}` (VOD `{vod_id}`)",
        f"- Clips ranked: **{len(ranked)}** | Queued to Buffer: **{len(queued)}** | Skipped DMCA-muted slices: **{len(muted)}**",
    ]
    if top_scores:
        lines.append(f"- Top virality scores: {', '.join(top_scores)}")
    if errors:
        lines.append(f"- Errors ({len(errors)}): {'; '.join(str(e)[:120] for e in errors[:3])}")
    return "\n".join(lines)


def check_active_job(state: WatcherState, env: dict[str, str], state_path: Path) -> str | None:
    """Poll active Kaggle kernel; if finished, pull run_summary.json and return Discord message."""
    if not state.active_job:
        return None
    kernel_id = state.active_job.kernel_id
    status_out = _run_kaggle(["kernels", "status", kernel_id], env).lower()
    if "running" in status_out or "queued" in status_out:
        return None  # still running: stay silent

    summary: dict = {
        "channel_login": state.active_job.channel_login,
        "vod_id": state.active_job.vod_id,
        "queued_posts": [],
        "clips_ranked": [],
        "skipped_muted_slices": [],
        "errors": [],
    }
    if "complete" in status_out:
        with tempfile.TemporaryDirectory(prefix="kaggle-summary-") as tmp:
            try:
                _run_kaggle(["kernels", "output", kernel_id, "-p", tmp], env)
                sp = Path(tmp) / "run_summary.json"
                if sp.is_file():
                    summary = json.loads(sp.read_text(encoding="utf-8"))
            except Exception as e:
                summary["errors"].append(f"Failed to pull run_summary.json: {e}")
    else:
        summary["errors"].append(f"Kaggle kernel ended with status: {status_out.strip()}")

    if state.active_job.vod_id not in state.processed_vod_ids:
        state.processed_vod_ids.append(state.active_job.vod_id)
    state.active_job = None
    state.save(state_path)
    return format_discord_summary(summary)


def resolve_kernel_id(worker_dir: Path, env: dict[str, str]) -> str:
    meta_path = worker_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    kid = str(meta.get("id") or "")
    if "<KAGGLE_USERNAME>" in kid and env.get("KAGGLE_USERNAME"):
        kid = kid.replace("<KAGGLE_USERNAME>", env["KAGGLE_USERNAME"].strip())
    if not kid or "<KAGGLE_USERNAME>" in kid:
        raise RuntimeError("Set your Kaggle username in kaggle_worker/kernel-metadata.json or KAGGLE_USERNAME")
    return kid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="15-minute Twitch VOD watcher -> Kaggle GPU dispatcher.")
    parser.add_argument("--channels", type=Path, default=DEFAULT_CHANNELS_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--payload-dir", type=Path, default=DEFAULT_PAYLOAD_DIR)
    parser.add_argument("--worker-dir", type=Path, default=DEFAULT_WORKER_DIR)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--cli", default=os.environ.get("TWITCH_DOWNLOADER_CLI", "TwitchDownloaderCLI"))
    parser.add_argument("--max-windows", type=int, default=DEFAULT_MAX_WINDOWS)
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--min-gap-seconds", type=int, default=DEFAULT_MIN_GAP_SECONDS)
    parser.add_argument("--vod-id", default=None, help="Manual dry-run on one specific Twitch VOD ID")
    parser.add_argument("--dry-run", action="store_true", help="Write job_payload/job.json without pushing to Kaggle")
    args = parser.parse_args(argv)

    env = load_env_file(args.env_file)
    state = WatcherState.load(args.state)

    # 1. If a Kaggle run is already active, poll it and never overlap.
    if state.active_job and not args.dry_run:
        msg = check_active_job(state, env, args.state)
        if msg:
            print(msg)
        return 0

    client_id = env.get("TWITCH_CLIENT_ID", "").strip()
    client_secret = env.get("TWITCH_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        print("Error: TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET must be set in ~/.hermes/.env", file=sys.stderr)
        return 1

    token = ensure_twitch_token(state, client_id, client_secret)
    state.save(args.state)

    target_vod: TwitchVod | None = None
    if args.vod_id:
        body = _twitch_get_json(f"{TWITCH_VIDEOS_URL}?id={urllib.parse.quote(args.vod_id)}", client_id, token)
        items = body.get("data") or []
        if not items:
            print(f"Error: Twitch VOD {args.vod_id} not found", file=sys.stderr)
            return 1
        v = items[0]
        target_vod = TwitchVod(
            vod_id=str(v["id"]),
            user_id=str(v.get("user_id") or ""),
            channel_login=str(v.get("user_login") or v.get("user_name") or "unknown").lower(),
            url=str(v.get("url") or f"https://www.twitch.tv/videos/{v['id']}"),
            title=str(v.get("title") or ""),
            duration_seconds=parse_twitch_duration(str(v.get("duration") or "")),
            created_at=str(v.get("created_at") or ""),
        )
    else:
        channels_raw = json.loads(args.channels.read_text(encoding="utf-8"))
        rotation = [str(x).strip().lower() for x in channels_raw.get("active_rotation", []) if str(x).strip()]
        user_ids = fetch_user_ids(rotation, client_id, token)
        processed = set(state.processed_vod_ids)
        for login in rotation:
            uid = user_ids.get(login)
            if not uid:
                continue
            for vod in fetch_recent_vods(uid, login, client_id, token):
                if vod.vod_id not in processed:
                    target_vod = vod
                    break
            if target_vod:
                break

    if target_vod is None:
        # Idle tick: print NOTHING to stdout so Hermes stays silent in Discord.
        return 0

    with tempfile.TemporaryDirectory(prefix="twitch-chat-") as tmp:
        chat_path = Path(tmp) / f"chat_{target_vod.vod_id}.json"
        comments = download_chat_json(target_vod.vod_id, args.cli, chat_path)

    windows = compute_hype_windows(
        comments,
        target_vod.duration_seconds,
        window_seconds=args.window_seconds,
        max_windows=args.max_windows,
        min_gap_seconds=args.min_gap_seconds,
    )
    if not windows:
        # Mark empty/chatless VOD processed so we don't spin on it forever.
        state.processed_vod_ids.append(target_vod.vod_id)
        state.save(args.state)
        return 0

    write_job_payload(
        args.payload_dir,
        target_vod,
        windows,
        kaggle_username=env.get("KAGGLE_USERNAME"),
        target_clips=args.max_windows,
    )

    if args.dry_run:
        print(f"Dry-run wrote {args.payload_dir / 'job.json'} for {target_vod.channel_login} VOD {target_vod.vod_id} ({len(windows)} windows)")
        return 0

    _run_kaggle(["datasets", "version", "-p", str(args.payload_dir), "-m", f"vod_{target_vod.vod_id}"], env)
    time.sleep(KAGGLE_INDEX_SLEEP_SECONDS)
    _run_kaggle(["kernels", "push", "-p", str(args.worker_dir)], env)

    kernel_id = resolve_kernel_id(args.worker_dir, env)
    state.active_job = ActiveJob(
        vod_id=target_vod.vod_id,
        channel_login=target_vod.channel_login,
        vod_title=target_vod.title,
        kernel_id=kernel_id,
        started_at=time.time(),
    )
    state.save(args.state)
    # Stay silent on dispatch; Discord gets the completion summary once Kaggle finishes.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
