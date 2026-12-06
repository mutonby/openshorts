#!/usr/bin/env python3
"""Measure staged discovery and one approved clip using the normal OpenShorts worker."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Event, Timer
import time
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
EVENTS = {
    "metadata_ready_s": "Source inspected:",
    "audio_started_s": "Downloading audio for discovery.",
    "audio_cache_hit_s": "Audio reused from the staged discovery cache.",
    "audio_ready_s": "Audio downloaded for discovery.",
    "hype_scan_started_s": "Scanning stream audio",
    "transcription_started_s": "Transcribing selected moments",
    "source_captions_used_s": "Using the source captions",
    "preview_work_started_s": "Preparing candidate previews",
    "first_preview_s": "First candidate preview ready after ",
    "review_ready_s": "Candidate review ready.",
    "first_export_s": "CLIP_READY ",
}


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def run_phase(directory, name, command, env, timeout):
    events = {}
    export = None
    timed_out = Event()
    start = time.monotonic()
    path = directory / f"{name}.log"
    with path.open("x", buffering=1) as log, subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    ) as child:
        path.chmod(0o600)

        def stop():
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        def expire():
            timed_out.set()
            stop()

        timer = Timer(timeout, expire)
        timer.start()
        try:
            for line in child.stdout:
                line = line.strip()
                elapsed = round(time.monotonic() - start, 3)
                log.write(f"{elapsed:8.3f} {line}\n")
                if line.startswith("CLIP_READY ") and export is None:
                    export = line.split(" ", 2)[-1]
                for field, prefix in EVENTS.items():
                    if field not in events and line.startswith(prefix):
                        events[field] = elapsed
                        print(f"{directory.name} {field} {elapsed:.3f}s", flush=True)
        finally:
            if sys.exc_info()[0]:
                stop()
            timer.cancel()
        code = child.wait()
    result = {"exit_code": code, "timeout": timed_out.is_set(),
              "wall_s": round(time.monotonic() - start, 3), **events}
    if export and Path(export).name == export:
        result["export_file"] = export
    return result


def probe(path, offset=0):
    """Require the announced file to have a readable decoded video frame."""
    if not path.is_file():
        return None
    try:
        decoded = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset), "-i", str(path), "-map", "0:v:0",
            "-frames:v", "2", "-f", "framemd5", "-",
        ], check=True, capture_output=True, timeout=20)
        if not any(line and not line.startswith(b"#") for line in decoded.stdout.splitlines()):
            return None
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,size:stream=codec_type,width,height,avg_frame_rate", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=15)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def score_marks(marks, candidates, limit):
    return [{**mark, "candidate_ranks": [rank for rank, clip in enumerate(candidates[:limit], 1)
                                          if clip["start"] <= mark["seconds"] < clip["end"]]}
            for mark in marks]


def valid_case(case):
    if not isinstance(case, dict) or not isinstance(case.get("url"), str):
        return False
    try:
        source = urlsplit(case["url"])
    except ValueError:
        return False
    return (re.fullmatch(r"[a-z0-9-]{1,60}", str(case.get("name", "")))
            and source.scheme == "https" and source.hostname in {"www.youtube.com", "www.twitch.tv"})


def benchmark(case, directory, env, args):
    directory.mkdir(mode=0o700)
    base = [sys.executable, "-u", str(ROOT / "main.py"), "-u", case["url"], "-o", str(directory),
            "--format", "vertical", "--framing-method", case.get("framing", "gameplay")]
    review = run_phase(directory, "review", base + ["--review-candidates", "--audio-first", "--highlight-discovery"],
                       env, args.review_timeout)
    plan = read_json(directory / ".clip-review.json", {}) or {}
    metadata = plan.get("deferred") or read_json(directory / ".highlight" / "source.json", {}) or {}
    preview = read_json(directory / ".highlight" / "first-preview.json") or {}
    candidates = plan.get("shorts") or []
    report = {"name": case["name"], "url": case["url"], "title": metadata.get("title"),
              "source_seconds": plan.get("source_duration") or metadata.get("duration"),
              "review": review, "worker_stages": plan.get("performance") or {},
              "chat_status": (plan.get("signals") or {}).get("chat_status"),
              "storyboard": (plan.get("signals") or {}).get("storyboard"),
              "visual_markers": (plan.get("signals") or {}).get("visual", []),
              "gameplay_scan": (plan.get("signals") or {}).get("gameplay_scan"),
              "gameplay_scout": (plan.get("signals") or {}).get("gameplay_scout"),
              "gameplay_markers": (plan.get("signals") or {}).get("gameplay", []),
              "first_preview_mark": preview or None,
              "first_preview_media": probe(directory / ".highlight" / "first-preview.mp4", preview.get("offset", 0)),
              "candidates": [{key: clip.get(key) for key in ("start", "end", "assessment")} for clip in candidates],
              "marks": score_marks(case.get("marks", []), candidates, 5)}
    if not args.review_only and candidates and review["exit_code"] == 0:
        export = run_phase(directory, "export", base + ["--render-candidates", "1"], env, args.export_timeout)
        media = probe(directory / export["export_file"]) if export.get("export_file") else None
        result = next((read_json(path, {}) for path in directory.glob("*_metadata.json")), {})
        export["media"] = media
        if media and export.get("first_export_s") is not None:
            report["start_to_export_s"] = round(review["wall_s"] + export["first_export_s"], 3)
        report["export"] = export
        report["export_quality"] = ((result or {}).get("shorts") or [{}])[0].get("quality")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSON case list, each with name, public URL, and optional source-clock marks")
    parser.add_argument("--output", type=Path, required=True,
                        help="Results directory, empty apart from an optional retained audio cache")
    parser.add_argument("--review-timeout", type=int, default=900)
    parser.add_argument("--export-timeout", type=int, default=300)
    parser.add_argument("--review-only", action="store_true", help="Measure discovery without doing final exports")
    parser.add_argument("--targets", type=int, choices=range(1, 16), default=3)
    parser.add_argument("--judge", action="store_true", help="Use configured providers for additional candidate judging")
    parser.add_argument("--provider-chat", action="store_true", help="Include optional platform replay retrieval")
    args = parser.parse_args()
    cases = read_json(args.cases)
    if not isinstance(cases, list) or not cases or not all(map(valid_case, cases)):
        parser.error("Give named cases with public YouTube or Twitch recording URLs.")
    if len({case["name"] for case in cases}) != len(cases):
        parser.error("Use a unique name for each case, including repeats of the same URL.")
    if args.review_timeout < 1 or args.export_timeout < 1:
        parser.error("Timeouts must be positive seconds.")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "CLIP_TARGET_MIN": "0",
           "CLIP_TARGET_MAX": str(args.targets), "HYPE_ENGINE": "1", "SOURCE_CACHE_DIR": "",
           "HIGHLIGHT_FETCH_CHAT": str(int(args.provider_chat)), "AUTO_CAPTIONS": "1"}
    if not args.judge:
        env.update(GEMINI_API_KEY="", LLM_BASE_URL="")
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(path.name != ".staged-audio-cache" or not path.is_dir() for path in output.iterdir()):
        parser.error("The benchmark output directory already contains results or other files.")
    report = {"settings": {"targets": args.targets, "provider_judge": args.judge, "provider_chat": args.provider_chat,
                           "review_only": args.review_only,
                           "visual_storyboards": env.get("HIGHLIGHT_VISUAL_STORYBOARDS", "1") != "0",
                           "source_context": env.get("HIGHLIGHT_SOURCE_CONTEXT", "1") != "0",
                           "copy_previews": env.get("HIGHLIGHT_COPY_PREVIEWS", "1") != "0",
                           "gameplay_evidence": env.get("HIGHLIGHT_GAMEPLAY_EVIDENCE", "1") != "0",
                           "gameplay_scout": env.get("HIGHLIGHT_GAMEPLAY_SCOUT", "1") != "0",
                           "speech_model": Path(env.get("WHISPER_MODEL") or "default").name,
                           "speech_device": env.get("WHISPER_DEVICE") or "cpu",
                           "worker_clock": "excludes submission queue and human approval"}, "cases": []}
    report_path = output / "benchmark.json"
    for case in cases:
        report["cases"].append(benchmark(case, output / case["name"], env, args))
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
