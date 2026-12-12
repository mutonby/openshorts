"""Benchmark the clip render: the pass-by-pass chain against the single pass.

No model call, no download: a case names a local source, the moments (as a
finished job's metadata has them) and optionally the campaign files, and the
same pipeline functions a job calls render them.

    # one render, in the job image (the code under test is --code):
    python render_bench.py run --code DIR --mode sequential|single --case CASE --clip N --out DIR
    # every mode x clip x repeat, each in its own measured process:
    python render_bench.py suite --case CASE --out DIR --repeats 3 \
        --code sequential=OLD_TREE --code sequential-new=NEW_TREE --code single=NEW_TREE
    # quality of every render against a lossless one of the same picture:
    python render_bench.py quality --out DIR

A case (JSON):
    {"source": "/path/video.mp4", "transcript_from": "/path/metadata.json",
     "campaign": {"watermark": "/path/mark.png", "ending": "/path/ending.mp4"},
     "clips": [{"start": 30.05, "end": 45.0, "peak": 43.0, "hook": "TEXT", "captions": true,
                "layout": "gameplay"}]}

The measured process is the whole render of one clip: wall time, CPU time of
it and every ffmpeg it ran (wait4), and the peak of the summed resident memory
of its process tree (sampled every 20 ms).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LOSSLESS = ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p"]


# --------------------------------------------------------------------------
# One render (runs inside the job image, imports the code under test)
# --------------------------------------------------------------------------

def _campaign_spec(case, out):
    """A job spec for the case's campaign files, copied into ``out`` the way
    campaigns.snapshot copies them."""
    import hashlib
    import campaigns

    files_in = case.get("campaign") or {}
    if not files_in:
        return None
    settings = campaigns.CampaignSettings(
        watermark=campaigns.Watermark(asset_id="a" * 32) if "watermark" in files_in else None,
        ending=campaigns.Ending(asset_id="b" * 32) if "ending" in files_in else None,
        required_text=["autofeed.ai"], disclosure="#ad").model_dump()
    files = {}
    for kind, ident in (("watermark", "a" * 32), ("ending", "b" * 32)):
        if kind not in files_in:
            continue
        local = f".campaign_{ident}.{campaigns.KINDS[kind]}"
        shutil.copyfile(files_in[kind], Path(out, local))
        record = {"id": ident, "sha256": hashlib.sha256(Path(files_in[kind]).read_bytes()).hexdigest(),
                  "name": kind}
        if kind == "ending":
            record["duration"] = campaigns._probe(files_in[kind])[2]
        files[kind] = record
    return campaigns.parse({"id": "bench", "name": "bench", "settings": settings, "files": files})


def run_one(args):
    sys.path.insert(0, os.path.abspath(args.code))
    os.chdir(args.code)
    os.environ.setdefault("AUTO_HOOK", "1")
    os.environ.setdefault("CLIP_CONTENT_TYPE", "gaming")
    os.environ.setdefault("FFMPEG_ENCODER", "x264")
    case = json.loads(Path(args.case).read_text())
    clip_case = case["clips"][args.clip]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.lossless:
        import ffmpeg_utils
        for tier in list(ffmpeg_utils._X264_ARGS):
            ffmpeg_utils._X264_ARGS[tier] = LOSSLESS

    import main
    import viral_edit
    import layout_ranges
    import recut
    import campaigns
    from subtitles import STREAM_CAPTION_STYLE

    transcript = None
    if case.get("transcript_from"):
        transcript = json.loads(Path(case["transcript_from"]).read_text()).get("transcript")
    spec = _campaign_spec(case, out)
    start, end = clip_case["start"], clip_case["end"]
    name = f"bench_clip_{args.clip + 1}.mp4"
    canonical = str(out / name)
    clip = {"start": start, "end": end, "viral_hook_text": clip_case.get("hook") or "",
            "framing_method": clip_case.get("layout", "gameplay"),
            "assessment": {"ratings": clip_case.get("ratings") or {}}}
    render_args = dict(aspect=9 / 16, start=start, end=end, origin=0.0, transcript=transcript,
                       peak_hint=clip_case.get("peak"), layout=clip_case.get("layout", "gameplay"),
                       workdir=str(out), settings=None, signals=None, ratings=clip["assessment"]["ratings"],
                       output_size=(1080, 1920))
    wants_captions = bool(clip_case.get("captions")) and transcript is not None
    result = {"mode": args.mode, "clip": args.clip, "code": args.code}

    if args.mode == "single":
        import single_pass

        def layers(ctx):
            words = recut.virtual_transcript(transcript, ctx["segments"]) if wants_captions else None
            return single_pass.plan(ctx, directory=str(out), canonical_name=name, clip=clip,
                                    plan_captions=main.auto_caption_clip, hook_settings=main.hook_settings,
                                    hook_text=clip["viral_hook_text"] or None, caption_words=words,
                                    caption_style=STREAM_CAPTION_STYLE, campaign=spec)
        edited = viral_edit.render(clip_case.get("source") or case["source"], canonical,
                                   layers=layers, **render_args)
        layered = edited["layers"]
        result.update(canonical=canonical, served=layered["body"], export=layered["export"])
    else:
        edited = viral_edit.render(clip_case.get("source") or case["source"], canonical, **render_args)
        clip["layout_ranges"] = layout_ranges.read(canonical)
        words = recut.virtual_transcript(transcript, edited["segments"]) if wants_captions else None
        deliver, captioned = canonical, None
        if clip["viral_hook_text"]:
            plan = None
            if words:
                plan = main.auto_caption_clip(canonical, words, 0.0, edited["duration"],
                                              split_ranges=layout_ranges.split_ranges(clip["layout_ranges"]),
                                              plan_only=True, style=STREAM_CAPTION_STYLE)
            hooked = main.auto_hook_clip(canonical, clip, captions=plan)
            if hooked:
                deliver, config = hooked
                captioned = config.pop("_captioned", None)
        if not captioned and words:
            captioned = main.auto_caption_clip(deliver, words, 0.0, edited["duration"],
                                               split_ranges=layout_ranges.split_ranges(clip["layout_ranges"]),
                                               style=STREAM_CAPTION_STYLE)
        served = captioned or deliver
        export = str(campaigns.append(Path(served), {"campaign": spec})) if spec else None
        result.update(canonical=canonical, served=served, export=export)
    result["duration"] = edited["duration"]
    Path(out, "result.json").write_text(json.dumps(result))
    print(json.dumps(result))


# --------------------------------------------------------------------------
# Measuring (runs on the host, starts the job image per render)
# --------------------------------------------------------------------------

def _tree_rss(proc):
    import psutil
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def host_cpu():
    """(busy, total) jiffies of the whole host (/proc/stat is not namespaced
    in a container), or None."""
    try:
        fields = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    except (OSError, ValueError):
        return None
    idle = fields[3] + fields[4]
    return sum(fields) - idle, sum(fields)


def measure(command, env=None):
    """(wall s, cpu s, peak tree RSS bytes, exit code, output) of ``command``.
    ``measure.other_cores`` is then the average number of cores the rest of
    the host kept busy meanwhile: a render competing with other work is
    slower for reasons that are not its own."""
    import psutil
    before = host_cpu()
    began = time.monotonic()
    child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    proc = psutil.Process(child.pid)
    peak = 0
    output = []
    os.set_blocking(child.stdout.fileno(), False)
    while True:
        try:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
        except ChildProcessError:
            break
        if pid:
            break
        peak = max(peak, _tree_rss(proc))
        chunk = child.stdout.read()
        if chunk:
            output.append(chunk)
        time.sleep(0.02)
    rest = child.stdout.read()
    if rest:
        output.append(rest)
    wall = time.monotonic() - began
    cpu = usage.ru_utime + usage.ru_stime
    after = host_cpu()
    measure.other_cores = None
    if before and after and wall > 0:
        tick = os.sysconf("SC_CLK_TCK")
        busy = (after[0] - before[0]) / tick
        measure.other_cores = round(max(0.0, busy - cpu) / wall, 2)
    return wall, cpu, peak, os.waitstatus_to_exitcode(status), b"".join(output)


def suite(args):
    case = json.loads(Path(args.case).read_text())
    codes = dict(item.split("=", 1) for item in args.code)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    clips = range(len(case["clips"])) if args.clips is None else [int(c) for c in args.clips.split(",")]
    me = os.path.abspath(__file__)
    for repeat in range(args.repeats):
        order = list(codes.items())
        if repeat % 2:
            order.reverse()   # alternate who runs first: page cache, thermal
        for clip in clips:
            for label, code in order:
                mode = "single" if label.startswith("single") else "sequential"
                target = out / f"{label}_clip{clip + 1}_r{repeat}"
                if target.exists():
                    shutil.rmtree(target)
                target.mkdir(parents=True)
                command = [sys.executable, me, "run", "--code", code, "--mode", mode, "--case", args.case,
                           "--clip", str(clip), "--out", str(target)]
                if args.python:
                    command[0] = args.python
                wall, cpu, peak, code_exit, log = measure(command)
                (target / "log.txt").write_bytes(log)
                row = {"label": label, "clip": clip + 1, "repeat": repeat, "wall_s": round(wall, 2),
                       "cpu_s": round(cpu, 2), "peak_rss_mb": round(peak / 2 ** 20), "exit": code_exit,
                       "other_cores": measure.other_cores}
                if code_exit == 0:
                    result = json.loads((target / "result.json").read_text())
                    for key in ("canonical", "served", "export"):
                        if result.get(key) and os.path.exists(result[key]):
                            row[f"{key}_bytes"] = os.path.getsize(result[key])
                    row["files"] = result
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "files"}), flush=True)
                (out / "suite.json").write_text(json.dumps(rows, indent=1))
    if args.lossless_reference:
        for clip in clips:
            code = codes.get("single") or next(iter(codes.values()))
            target = out / f"reference_clip{clip + 1}"
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
            command = [args.python or sys.executable, me, "run", "--code", code, "--mode", "single",
                       "--case", args.case, "--clip", str(clip), "--out", str(target), "--lossless"]
            wall, cpu, peak, code_exit, log = measure(command)
            (target / "log.txt").write_bytes(log)
            print(json.dumps({"reference": clip + 1, "exit": code_exit}), flush=True)


# --------------------------------------------------------------------------
# Quality (host ffmpeg: ssim, psnr, xpsnr against the lossless reference)
# --------------------------------------------------------------------------

def compare(test, reference, ffmpeg="ffmpeg"):
    """{"ssim", "psnr", "xpsnr", "frames"} of ``test`` against ``reference``
    over the shorter of the two, frame by frame."""
    graph = ("[0:v]setpts=PTS-STARTPTS,format=yuv420p[a];[1:v]setpts=PTS-STARTPTS,format=yuv420p[b];"
             "[a]split=3[a1][a2][a3];[b]split=3[b1][b2][b3];[a1][b1]ssim[s];[a2][b2]psnr[p];[a3][b3]xpsnr[x]")
    run = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(test), "-i", str(reference),
                          "-filter_complex", graph, "-map", "[s]", "-f", "null", "-",
                          "-map", "[p]", "-f", "null", "-", "-map", "[x]", "-f", "null", "-"],
                         capture_output=True, text=True, timeout=1800)
    text = run.stderr
    import re
    out = {}
    m = re.search(r"SSIM .*?All:([0-9.]+)", text)
    out["ssim"] = float(m.group(1)) if m else None
    m = re.search(r"PSNR .*?average:([0-9.inf]+)", text)
    out["psnr"] = float(m.group(1)) if m else None
    m = re.search(r"XPSNR\s+y:\s*([0-9.inf]+)", text)
    out["xpsnr_y"] = float(m.group(1)) if m else None
    return out


def quality(args):
    out = Path(args.out)
    rows = json.loads((out / "suite.json").read_text())
    results = []
    seen = set()
    for row in rows:
        if row.get("exit") != 0 or row["repeat"] != 0:
            continue
        key = (row["label"], row["clip"])
        if key in seen:
            continue
        seen.add(key)
        ref = json.loads((out / f"reference_clip{row['clip']}" / "result.json").read_text())
        entry = {"label": row["label"], "clip": row["clip"]}
        for kind in ("served", "export"):
            test, reference = row["files"].get(kind), ref.get(kind)
            if test and reference:
                entry[kind] = compare(test, reference, args.ffmpeg)
        results.append(entry)
        print(json.dumps(entry), flush=True)
    (out / "quality.json").write_text(json.dumps(results, indent=1))


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--code", required=True)
    one.add_argument("--mode", choices=("sequential", "single"), required=True)
    one.add_argument("--case", required=True)
    one.add_argument("--clip", type=int, required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--lossless", action="store_true")
    many = sub.add_parser("suite")
    many.add_argument("--case", required=True)
    many.add_argument("--out", required=True)
    many.add_argument("--code", action="append", required=True, help="label=DIR; a label starting 'single' runs the single pass")
    many.add_argument("--repeats", type=int, default=3)
    many.add_argument("--clips")
    many.add_argument("--python")
    many.add_argument("--lossless-reference", action="store_true")
    q = sub.add_parser("quality")
    q.add_argument("--out", required=True)
    q.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    {"run": run_one, "suite": suite, "quality": quality}[args.command](args)


if __name__ == "__main__":
    main_cli()
