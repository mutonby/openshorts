"""A light copy of the source, and full quality only where the clips are.

A free job used to download its YouTube source whole at up to 1080p, a median
of hundreds of MB, to deliver a handful of clips of under a minute each. The
bytes go through the flat-rate static proxies, whose plan has a fair-usage
threshold per period, and free jobs are nearly all of that traffic.

With ``LIGHT_SOURCE=1`` (set by the API on eligible free jobs) main.py:

1. downloads a light copy instead: ``LIGHT_SOURCE_HEIGHT`` (360p) video plus
   the same audio track. Everything that reads the whole timeline works from
   it as it did from the full file (transcription, Gemini's pick, the vision
   pass, scene probabilities, the billed length, the editor's preview);
2. once the clips are picked, fetches only a window around each of them in
   full quality (``plan_windows``): byte ranges of the DASH video stream,
   located with the stream's own segment index (``parse_sidx``), through the
   same exit as the extraction; for a video with no DASH stream, the HLS
   segments that cover the window (``fetch_window_hls``). Measured on one 1080p60 video: the window of
   66 s came in 0.3 s, where ffmpeg seeking the same link took ~45 s;
3. muxes each window with its stretch of the light copy's audio
   (``mux_window``) and cuts each clip from its window
   (``Windows.locate``), at the same source-absolute times.

Anything that does not work (no index in the stream, a link that died, a
window that came back short) makes the caller fall back to today's whole
download, so a job never fails because of this.

The plan of what was fetched (``PLAN_FILE``, a dot file of the job directory)
is read back as numbers and plain file names only.
"""
import json
import math
import os
import struct
import subprocess

PLAN_FILE = ".light.json"
WINDOW_PREFIX = ".light-win-"
# A remote worker's job (docs/architecture/remote-worker.md): the API host
# keeps how to fetch the windows (HANDLE_FILE, never sent anywhere), the
# worker asks for spans (WANT_FILE, numbers), and the fetch's state lives in
# FETCH_FILE. FAILED_FILE tells main.py on the worker to stop waiting.
HANDLE_FILE = ".light-handle.json"
WANT_FILE = ".light-want.json"
FETCH_FILE = ".light-fetch.json"
FAILED_FILE = ".light-failed"
MAX_WINDOWS = 60
HEAD_BYTES = 64 * 1024
MAX_HEAD_BYTES = 2 * 1024 * 1024
CHUNK_BYTES = 10 * 1024 * 1024


def _float_env(name, default):
    try:
        return float(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return float(default)


def light_height():
    return int(max(144, min(720, _float_env("LIGHT_SOURCE_HEIGHT", 360))))


def window_pad():
    return max(0.0, min(60.0, _float_env("LIGHT_WINDOW_PAD", 8)))


def light_format(height=None):
    """The yt-dlp format spec of the light copy: small avc1 video and the
    same m4a audio a full download takes (same samples, same timestamps)."""
    h = int(height or light_height())
    return (f"bestvideo[vcodec^=avc1][height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/worst")


def window_format(max_height):
    """The yt-dlp spec of the full-quality video stream the windows come from:
    what a whole download takes (avc1, mp4), over plain HTTP so it can be
    fetched in byte ranges; else the HLS stream of that height (a video
    answered with no DASH stream at all: ``fetch_window_hls``)."""
    h = int(max_height)
    return (f"bestvideo[vcodec^=avc1][height<={h}][ext=mp4][protocol^=http]/"
            f"bestvideo[height<={h}][ext=mp4][protocol^=http]/"
            f"best[vcodec^=avc1][height<={h}][protocol^=m3u8]")


# --- Planning ----------------------------------------------------------------

def plan_windows(clips, duration, pad=None, merge_gap=20.0):
    """[(start, end)] seconds of source to fetch for these clips: each clip
    widened by ``pad`` on both sides, clamped to the source, and windows that
    overlap or nearly touch merged into one."""
    pad = window_pad() if pad is None else float(pad)
    try:
        duration = float(duration or 0)
    except (TypeError, ValueError):
        duration = 0.0
    spans = []
    for clip in clips or []:
        try:
            s, e = float(clip["start"]), float(clip["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        s, e = max(0.0, s - pad), e + pad
        if duration > 0:
            e = min(e, duration)
        if e > s:
            spans.append((s, e))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


# --- The stream's segment index ---------------------------------------------

def parse_sidx(head):
    """``(init_bytes, [(t0, t1, byte0, byte1)])`` from the start of a DASH
    fragmented MP4: the bytes before the index (ftyp + moov, the init segment)
    and one entry per media segment, or None when the head holds no index."""
    off = 0
    n = len(head)
    while off + 8 <= n:
        size, typ = struct.unpack(">I4s", head[off:off + 8])
        hdr = 8
        if size == 1:
            if off + 16 > n:
                return None
            size = struct.unpack(">Q", head[off + 8:off + 16])[0]
            hdr = 16
        if size < hdr:
            return None
        if typ == b"sidx":
            if off + size > n:
                return None
            return off, _sidx_entries(head[off:off + size], off + size, hdr)
        if typ in (b"moof", b"mdat"):
            return None
        off += size
    return None


def _sidx_entries(box, end_of_box, hdr=8):
    version = box[hdr]
    p = hdr + 4
    _ref_id, timescale = struct.unpack(">II", box[p:p + 8])
    p += 8
    if version == 0:
        ept, first = struct.unpack(">II", box[p:p + 8])
        p += 8
    else:
        ept, first = struct.unpack(">QQ", box[p:p + 16])
        p += 16
    p += 2
    count = struct.unpack(">H", box[p:p + 2])[0]
    p += 2
    if not timescale:
        return []
    pos = end_of_box + first
    t = ept
    out = []
    for _ in range(count):
        ref, dur, _sap = struct.unpack(">III", box[p:p + 12])
        p += 12
        if ref & 0x80000000:          # a reference to another index: not handled
            return []
        size = ref & 0x7FFFFFFF
        out.append((t / timescale, (t + dur) / timescale, pos, pos + size - 1))
        pos += size
        t += dur
    return out


def segments_for(segments, start, end):
    """The run of segments that covers [start, end], or []."""
    return [s for s in segments if s[1] > start and s[0] < end]


# --- Fetching ----------------------------------------------------------------

class WindowFetchError(RuntimeError):
    pass


def fetch_sidx_index(get):
    """Fetch and parse the DASH init segment + sidx segment table ONCE.

    Returns ``(init_bytes, segments, bytes_read)`` so multiple clip windows on
    the same stream can download their byte ranges in parallel without
    re-fetching the MP4 header per window.
    """
    head = get(0, HEAD_BYTES - 1)
    parsed = parse_sidx(head)
    want = HEAD_BYTES
    while parsed is None and len(head) >= want and want < MAX_HEAD_BYTES:
        want *= 4
        head = get(0, want - 1)
        parsed = parse_sidx(head)
    if not parsed:
        raise WindowFetchError("the stream has no segment index")
    init_len, segments = parsed
    if not segments:
        raise WindowFetchError("the segment index is empty or nested")
    return head[:init_len], segments, len(head)


def fetch_window_video(get, start, end, out_path, index=None):
    """Write the init segment and the media segments covering [start, end]
    to ``out_path``. ``get(first_byte, last_byte) -> bytes`` reads a byte range
    of the stream. Pass ``index=(init_bytes, segments)`` from
    ``fetch_sidx_index`` to avoid re-reading the MP4 header per window.
    Returns ``(seg_start, seg_end, bytes_read)``."""
    if index is not None:
        init_bytes, segments = index
        read = 0
    else:
        init_bytes, segments, read = fetch_sidx_index(get)
    sel = segments_for(segments, start, end)
    if not sel:
        raise WindowFetchError("no segment covers the window")
    first, last = sel[0][2], sel[-1][3]
    with open(out_path, "wb") as f:
        f.write(init_bytes)
        cur = first
        while cur <= last:
            stop = min(cur + CHUNK_BYTES - 1, last)
            data = get(cur, stop)
            if len(data) != stop - cur + 1:
                raise WindowFetchError(f"short read ({len(data)} of {stop - cur + 1} bytes)")
            f.write(data)
            read += len(data)
            cur = stop + 1
    return sel[0][0], sel[-1][1], read


# Some videos come with no DASH stream over plain HTTP at all, only the 360p
# progressive one and the HLS ladder (YouTube's SABR-only answers). Their windows are read from the HLS media
# playlist: the whole MPEG-TS segments that cover the window. The playlist's
# durations put each segment on the source timeline (they matched the DASH
# stream's index to 0.05 ms, and the frames were the same, pixel for pixel).
_HLS_NOT_READ = ("#EXT-X-KEY", "#EXT-X-BYTERANGE", "#EXT-X-MAP", "#EXT-X-DISCONTINUITY",
                 "#EXT-X-STREAM-INF", "#EXT-X-I-FRAMES-ONLY")
MAX_HLS_SEGMENT_SECONDS = 60.0


def parse_m3u8(text, playlist_url):
    """``[(t0, t1, segment_url)]`` of a finished HLS media playlist, in source
    seconds. Raises ``WindowFetchError`` for anything this does not read
    (encryption, byte ranges, an init map, discontinuities, a master or an
    unfinished playlist, a link that is not https)."""
    from urllib.parse import urljoin, urlparse
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines or lines[0] != "#EXTM3U":
        raise WindowFetchError("not an HLS playlist")
    if "#EXT-X-ENDLIST" not in lines:
        raise WindowFetchError("the HLS playlist is not finished")
    segments, t, dur = [], 0.0, None
    for ln in lines[1:]:
        if ln.startswith(_HLS_NOT_READ):
            raise WindowFetchError(f"HLS {ln.split(':')[0]} not handled")
        if ln.startswith("#EXTINF:"):
            try:
                dur = float(ln[8:].split(",")[0])
            except ValueError:
                raise WindowFetchError("bad HLS segment duration") from None
            if not (math.isfinite(dur) and 0 < dur <= MAX_HLS_SEGMENT_SECONDS):
                raise WindowFetchError("bad HLS segment duration")
        elif not ln.startswith("#"):
            if dur is None:
                raise WindowFetchError("HLS segment without a duration")
            link = urljoin(playlist_url, ln)
            if urlparse(link).scheme != "https":
                raise WindowFetchError("HLS segment link is not https")
            segments.append((t, t + dur, link))
            t += dur
            dur = None
    if not segments:
        raise WindowFetchError("the HLS playlist has no segments")
    return segments


def _video_facts(path):
    """``(seconds, frames, fps)`` of the first video stream, or None."""
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=duration,nb_read_packets,r_frame_rate",
                          "-of", "json", path], capture_output=True, text=True)
    try:
        st = (json.loads(res.stdout or "{}").get("streams") or [{}])[0]
        num, den = str(st.get("r_frame_rate") or "0/1").split("/")
        fps, secs, frames = float(num) / float(den), float(st["duration"]), int(st["nb_read_packets"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (math.isfinite(secs) and secs > 0 and math.isfinite(fps) and fps > 0):
        return None
    return secs, frames, fps


def _plain_ts(data):
    """Whole MPEG-TS packets (a cut-off read is not)."""
    return (len(data) >= 188 and len(data) % 188 == 0
            and all(data[i] == 0x47 for i in range(0, len(data), 188 * 64)))


def fetch_window_hls(get, segments, start, end, out_path):
    """Write the video of the HLS ``segments`` (``parse_m3u8``) covering
    [start, end] to ``out_path`` as video-only MPEG-TS, which ``mux_window``
    reads from its first frame. ``get(url) -> bytes`` reads one whole segment.
    Returns ``(seg_start, seg_end, bytes_read)``."""
    sel = segments_for(segments, start, end)
    if not sel:
        raise WindowFetchError("no segment covers the window")
    raw = out_path + ".in"
    read = 0
    try:
        with open(raw, "wb") as f:
            for _t0, _t1, link in sel:
                data = get(link)
                if not _plain_ts(data):
                    raise WindowFetchError("an HLS segment is not whole MPEG-TS")
                f.write(data)
                read += len(data)
        res = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", raw,
                              "-map", "0:v:0", "-c", "copy", "-f", "mpegts", out_path],
                             capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(out_path):
            raise WindowFetchError(f"HLS remux failed: {(res.stderr or '').strip()[:200]}")
    finally:
        try:
            os.remove(raw)
        except OSError:
            pass
    want = sel[-1][1] - sel[0][0]
    facts = _video_facts(out_path)
    # A segment that came back short or wrong leaves a hole or a shift.
    if (facts is None or abs(facts[0] - want) > 0.25 + 0.01 * want
            or abs(facts[1] - want * facts[2]) > max(2.0, 0.01 * want * facts[2])):
        raise WindowFetchError(f"HLS window came back as {facts} for {want:.2f} s")
    return sel[0][0], sel[0][0] + facts[0], read


def mux_window(video_part, light_copy, seg_start, seg_end, out_path):
    """The window as one playable file starting at 0: the full-quality video
    part and the same stretch of the light copy's audio, cut exactly (the
    audio is re-encoded so it starts on the video's first frame).

    ``seg_start`` below 0 (a partial job's light copy starts mid-segment):
    the light copy has no sound before its 0, so the window's first
    ``-seg_start`` seconds are silent and the rest stays in sync."""
    dur = max(0.1, float(seg_end) - float(seg_start))
    lead = max(0.0, -float(seg_start))
    if lead:
        light_in = ["-t", f"{max(0.1, dur - lead):.3f}", "-i", light_copy]
        audio = ["-af", f"adelay=delays={int(round(lead * 1000))}:all=1", "-t", f"{dur:.3f}"]
    else:
        light_in = ["-ss", f"{float(seg_start):.3f}", "-t", f"{dur:.3f}", "-i", light_copy]
        audio = []
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", video_part, *light_in,
           "-map", "0:v:0", "-map", "1:a:0?", *audio,
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", out_path]
    try:
        # Video is copied, only the window's audio is encoded: minutes at most.
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600 + 2 * dur)
    except subprocess.TimeoutExpired:
        # The usual fallback (the whole download) takes it from here.
        raise WindowFetchError("mux timed out")
    if res.returncode != 0 or not os.path.exists(out_path):
        raise WindowFetchError(f"mux failed: {(res.stderr or '').strip()[:200]}")
    return out_path


# --- The plan on disk ---------------------------------------------------------

class Windows:
    """The windows a job fetched: ``[{"file", "start", "end"}]`` in source
    seconds, files in the job directory."""

    def __init__(self, job_dir, windows):
        self.job_dir = job_dir
        self.windows = windows

    def locate(self, start, end):
        """``(path, offset)`` of the window holding [start, end] (offset = the
        window's source time at its 0), or None."""
        for w in self.windows:
            if w["start"] - 0.05 <= start and end <= w["end"] + 0.05:
                path = os.path.join(self.job_dir, w["file"])
                if os.path.isfile(path):
                    return path, w["start"]
        return None

    def covers(self, start, end):
        return self.locate(start, end) is not None


def write_plan(job_dir, light_copy, windows, extra=None):
    data = {"version": 1, "source": os.path.basename(light_copy),
            "windows": [{"file": os.path.basename(w["file"]), "start": float(w["start"]),
                         "end": float(w["end"]), "bytes": int(w.get("bytes") or 0)}
                        for w in windows]}
    if extra:
        data.update(extra)
    path = os.path.join(job_dir, PLAN_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def _plain_name(name):
    return (isinstance(name, str) and name and os.path.basename(name) == name
            and "/" not in name and "\\" not in name and name not in (".", ".."))


# How far before a light copy's 0 a window may start (one DASH segment is a
# few seconds; anything further back is not a window of this job).
MIN_WINDOW_START = -60.0


def read_plan(job_dir):
    """The job's windows as data (numbers and plain names), or None."""
    path = os.path.join(job_dir, PLAN_FILE)
    try:
        if os.path.islink(path) or os.path.getsize(path) > 256 * 1024:
            return None
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("windows"), list):
        return None
    out = []
    for w in data["windows"][:MAX_WINDOWS]:
        if not isinstance(w, dict) or not _plain_name(w.get("file")):
            return None
        if not w["file"].startswith(WINDOW_PREFIX):
            return None
        try:
            s, e = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            return None
        # A window may start a little before 0: a partial job's light copy
        # begins mid-segment (its first seconds are then silent).
        if (not (MIN_WINDOW_START <= s < e) or not math.isfinite(e)
                or isinstance(w.get("start"), bool) or isinstance(w.get("end"), bool)):
            return None
        out.append({"file": w["file"], "start": s, "end": e})
    if not out:
        return None
    source = data.get("source")
    return {"source": source if _plain_name(source) else None,
            "windows": Windows(job_dir, out)}


def valid_spans(spans, duration=None):
    """``spans`` as ``[(start, end)]`` floats if it is a sane list of windows
    (at most MAX_WINDOWS, ascending numbers inside the source), else None."""
    if not isinstance(spans, list) or not 0 < len(spans) <= MAX_WINDOWS:
        return None
    out = []
    for span in spans:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in span)):
            return None
        s, e = float(span[0]), float(span[1])
        if not (0 <= s < e) or e - s > 3600:
            return None
        if duration and e > float(duration) + 5:
            return None
        out.append((s, e))
    return out


def write_want(job_dir, spans):
    path = os.path.join(job_dir, WANT_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump([[s, e] for s, e in spans], f)
    os.replace(tmp, path)


def read_want(job_dir):
    try:
        with open(os.path.join(job_dir, WANT_FILE)) as f:
            return valid_spans(json.load(f))
    except (OSError, ValueError, RecursionError):
        return None


def window_files(job_dir):
    try:
        return [n for n in os.listdir(job_dir) if n.startswith(WINDOW_PREFIX)]
    except OSError:
        return []
