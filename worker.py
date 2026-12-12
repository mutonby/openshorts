"""Remote CPU worker: renders queued jobs of an OpenShorts API on another host.

    WORKER_API_URL=https://api.example.com WORKER_TOKEN=... python worker.py

It only makes outbound calls (see docs/architecture/remote-worker.md): claim a
job, fetch the source the API host already downloaded, run the same main.py
here, send every output file back, report the exit code. It holds no database,
storage, proxy or cookie credential, only its own model key (GEMINI_API_KEY in
its environment) and the worker token.

Run it from the image's /app, so the relative paths of a job (``output/<id>``,
``uploads/<file>``) are the ones the API host uses.
"""
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque

import requests

import light_source
import remote_worker
import yt_account

API = os.environ.get("WORKER_API_URL", "").rstrip("/")
TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
SLOTS = max(1, int(os.environ.get("WORKER_SLOTS", "2") or 2))
NAME = os.environ.get("WORKER_NAME") or socket.gethostname()
POLL_SECONDS = float(os.environ.get("WORKER_POLL_SECONDS", "5") or 5)
READY_POLL_SECONDS = float(os.environ.get("WORKER_READY_POLL_SECONDS", "3") or 3)
WINDOW_POLL_SECONDS = float(os.environ.get("WORKER_WINDOW_POLL_SECONDS", "2") or 2)
HEARTBEAT_SECONDS = float(os.environ.get("WORKER_HEARTBEAT_SECONDS", "3") or 3)
READY_TIMEOUT = float(os.environ.get("WORKER_READY_TIMEOUT", "1800") or 1800)
CHUNK = 32 * 1024 * 1024
NICE = max(0, min(19, int(os.environ.get("JOB_NICE", "10") or 10)))
MAX_SOURCE_BYTES = int(float(os.environ.get("WORKER_MAX_SOURCE_GB", "20") or 20) * 1024 ** 3)
# A worker with a GPU of its own asks the API host for the source alone: it
# transcribes and finds the scenes itself sooner than that host, busy with its
# own jobs, can prepare them for it.
SOURCE_ONLY = os.environ.get("WORKER_SOURCE_ONLY", "").strip() == "1"
# A worker whose operator gave it video-site accounts of its own
# (``YOUTUBE_COOKIES``.. in its environment) fetches a job's link itself: the
# API host then neither downloads the source nor sends it over. What it
# fetches goes back with the clips, for the editor on that host.
DOWNLOADS = os.environ.get("WORKER_DOWNLOADS", "").strip() == "1"
# How many of its jobs fetch a link at the same moment. A signed-in session
# that opens a download per slot from one address is refused the media, and
# every refused link is a job handed back late. Past this number the worker
# asks for the source the usual way, so its other slots never wait on its
# accounts.
DOWNLOAD_SLOTS = max(1, int(os.environ.get("WORKER_DOWNLOAD_SLOTS", "2") or 2))
# ...and it stops asking for links for a while once this many of its last
# fetches (twice as many are remembered) could not get the source.
DOWNLOAD_STRIKES = max(1, int(os.environ.get("WORKER_DOWNLOAD_STRIKES", "4") or 4))
DOWNLOAD_PAUSE = max(0.0, float(os.environ.get("WORKER_DOWNLOAD_PAUSE_SECONDS", "900") or 900))
# A job given as a link is ready at once. One still not ready after this long
# is being prepared on the API host (it had the source, or a copy in its
# cache) and holds none of the fetches while it waits.
LINK_GRACE = 15.0

_stop = threading.Event()


class Stopping(Exception):
    """This worker is being stopped: the job goes back, it did not fail."""


class Gone(Exception):
    """The API says the job is no longer ours: drop it."""


def log(msg):
    print(f"[worker] {msg}", flush=True)


def _headers(claim=None):
    h = {"Authorization": f"Bearer {TOKEN}"}
    if claim:
        h["X-Worker-Claim"] = claim
    return h


def _call(method, path, claim=None, tries=5, **kw):
    """One API call, retried on network errors and 5xx. 410 raises Gone."""
    last = None
    timeout = kw.pop("timeout", 60)
    for attempt in range(tries):
        try:
            # No redirects: the token and the claim go to the API and nowhere else.
            r = requests.request(method, f"{API}{path}", headers=_headers(claim),
                                 timeout=timeout, allow_redirects=False, **kw)
            if r.status_code == 410:
                raise Gone()
            if r.status_code < 500:
                return r
            last = f"HTTP {r.status_code}"
        except Gone:
            raise
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"{method} {path} failed: {last}")


def valid_job_id(job_id):
    """A job id is a canonical UUID: it becomes a directory name here."""
    try:
        return isinstance(job_id, str) and str(uuid.UUID(job_id)) == job_id
    except (ValueError, AttributeError, TypeError):
        return False


def safe_job_path(job_id, path):
    """``path`` if it is the job's source location as the API host names it:
    inside ``output/<job_id>/`` or ``uploads/``, no traversal. Else None."""
    if not isinstance(path, str) or not path or path.startswith("/") or "\x00" in path:
        return None
    parts = path.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    if parts[:2] == ["output", job_id] and len(parts) == 3:
        return os.path.join(*parts)
    if parts[0] == "uploads" and len(parts) == 2:
        return os.path.join(*parts)
    return None


_links_lock = threading.Lock()
_fetching = set()                # jobs claimed as a link whose source is not here yet
_links = {"recent": deque(maxlen=2 * DOWNLOAD_STRIKES), "until": 0.0}


def asks_for_a_link(now=None):
    """Whether the next claim offers to fetch the link itself: told to, with
    a fetch to spare, not after a run of links it could not fetch, and not
    while every account of its own rests."""
    if not DOWNLOADS:
        return False
    now = time.time() if now is None else now
    with _links_lock:
        if len(_fetching) >= DOWNLOAD_SLOTS or now < _links["until"]:
            return False
    try:
        return yt_account.all_resting() <= 0
    except Exception:
        return True


def link_claimed(job_id):
    """A job was claimed while offering to fetch: it holds one of the fetches
    until ``link_settled``."""
    with _links_lock:
        _fetching.add(job_id)


def link_settled(job_id, fetched=None, now=None):
    """``job_id`` no longer fetches. ``fetched``: True when its source is on
    disk, False when it could not be fetched, None when it was never a link
    (the API host sent the source) or the job ended some other way."""
    paused = False
    with _links_lock:
        _fetching.discard(job_id)
        if fetched is None:
            return
        recent = _links["recent"]
        recent.append(bool(fetched))
        if not fetched and DOWNLOAD_PAUSE and list(recent).count(False) >= DOWNLOAD_STRIKES:
            recent.clear()
            _links["until"] = (time.time() if now is None else now) + DOWNLOAD_PAUSE
            paused = True
    if paused:
        log(f"links keep failing here: none asked for during {DOWNLOAD_PAUSE:.0f}s")


def claim_body():
    """What this worker says of itself when it asks for a job. It always
    sends hook recipes (``Uploader.publish_recipes``), so the API may let it
    skip encoding the hooked-only picture (HOOK_LAZY), and it asks for a
    light job's windows (``fetch_windows``), so it may be sent a light copy."""
    body = {"worker": NAME, "hook_recipes": True, "light_windows": True}
    if SOURCE_ONLY:
        body["source_only"] = True
    if asks_for_a_link():
        body["downloads"] = True
    return body


def job_env(options, link=False):
    """This worker's environment plus the job's settings, from the same
    closed list of names the API sends (``remote_worker.allowed_option``):
    never a path, an endpoint or a credential. ``link``: this worker fetches
    the source, so the settings of the fetch are taken too."""
    env = dict(os.environ)
    for name, value in (options or {}).items():
        if remote_worker.allowed_option(name, value, link=link):
            env[name] = str(value)
    for name in ("WORKER_TOKEN", "WORKER_API_URL"):
        env.pop(name, None)       # main.py has no use for them
    return env


def fetch_source(job_id, claim, target, size):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    r = _call("GET", f"/internal/worker/jobs/{job_id}/source", claim, stream=True, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"source: HTTP {r.status_code}")
    limit = min(MAX_SOURCE_BYTES, int(size)) if size is not None else MAX_SOURCE_BYTES
    got = 0
    with open(target, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            if _stop.is_set():
                raise Stopping("worker stopping")    # a long transfer: hand the job back now
            got += len(chunk)
            if got > limit:
                raise RuntimeError("source: larger than announced")
            f.write(chunk)
    if size is not None and got != int(size):
        raise RuntimeError(f"source: {got} bytes, expected {size}")


WINDOWS_TIMEOUT = float(os.environ.get("WORKER_WINDOWS_TIMEOUT", "900") or 900)


def fetch_windows(job_id, claim, out_dir, spans):
    """A light job's main.py asked for full-quality windows (light_source.py):
    the API host fetches them with its own routes and this worker downloads
    them into ``out_dir``. The plan file goes last, it is what main.py waits
    for; anything that goes wrong leaves FAILED_FILE instead, and main.py
    hands the job back."""
    try:
        spans = light_source.valid_spans(spans)
        if spans is None:
            raise RuntimeError("windows refused")
        r = _call("POST", f"/internal/worker/jobs/{job_id}/windows", claim,
                  json={"spans": [[a, b] for a, b in spans]})
        if r.status_code != 200:
            raise RuntimeError(f"windows: HTTP {r.status_code}")
        deadline = time.time() + WINDOWS_TIMEOUT
        body = {}
        while True:
            if _stop.is_set():
                raise Stopping("worker stopping")
            r = _call("GET", f"/internal/worker/jobs/{job_id}/windows", claim)
            body = r.json() if r.status_code == 200 else {}
            if body.get("state") == "ready":
                break
            if body.get("state") != "running" or time.time() > deadline:
                raise RuntimeError(f"windows: {body.get('state') or r.status_code}")
            time.sleep(WINDOW_POLL_SECONDS)
        got = []
        for w in body.get("windows") or []:
            name = w.get("file") if isinstance(w, dict) else None
            if (not isinstance(name, str) or not name.startswith(light_source.WINDOW_PREFIX)
                    or os.path.basename(name) != name or "/" in name):
                raise RuntimeError("window name refused")
            size = int(w.get("size") or 0)
            if not 0 < size <= MAX_SOURCE_BYTES:
                raise RuntimeError("window size refused")
            target = os.path.join(out_dir, name)
            r = _call("GET", f"/internal/worker/jobs/{job_id}/windows/{name}", claim,
                      stream=True, timeout=120)
            if r.status_code != 200:
                raise RuntimeError(f"window: HTTP {r.status_code}")
            n = 0
            with open(target, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    n += len(chunk)
                    if n > size:
                        raise RuntimeError("window: larger than announced")
                    f.write(chunk)
            if n != size:
                raise RuntimeError(f"window: {n} bytes, expected {size}")
            got.append({"file": target, "start": float(w["start"]), "end": float(w["end"])})
        if not got:
            raise RuntimeError("no windows")
        light_source.write_plan(out_dir, body.get("source") or "source.mp4", got)
        log(f"{job_id}: {len(got)} full-quality window(s) in")
    except Exception as e:
        log(f"{job_id}: windows not fetched ({type(e).__name__}: {e})")
        try:
            open(os.path.join(out_dir, light_source.FAILED_FILE), "w").close()
        except OSError:
            pass


def fetch_transcript(job_id, claim, out_dir):
    """The transcript the API host prepared for this source, left where
    main.py looks for one (its checkpoint): no transcription on this CPU.
    Anything wrong with it and this worker transcribes, as it always did."""
    try:
        r = _call("GET", f"/internal/worker/jobs/{job_id}/transcript", claim,
                  tries=2, stream=True, timeout=120)
        if r.status_code != 200:
            return False
        body = b""
        for chunk in r.iter_content(256 * 1024):
            body += chunk
            if len(body) > remote_worker.MAX_TRANSCRIPT_BYTES:
                return False
        payload = json.loads(body)
        if not remote_worker.valid_transcript(payload):
            return False
        with open(os.path.join(out_dir, remote_worker.TRANSCRIPT_FILE), "w") as f:
            json.dump({"source": payload["source"], "transcript": payload["transcript"]}, f)
        return True
    except Gone:
        raise
    except Exception as e:
        log(f"{job_id}: transcript not fetched ({type(e).__name__})")
        return False


def fetch_scenes(job_id, claim, out_dir):
    """The scene probabilities the API host's card prepared for this source,
    left where main.py looks for them: no TransNetV2 on this CPU. Anything
    wrong with them and the clips run the network, as they always did."""
    try:
        r = _call("GET", f"/internal/worker/jobs/{job_id}/scenes", claim,
                  tries=2, stream=True, timeout=120)
        if r.status_code != 200:
            return False
        body = b""
        for chunk in r.iter_content(256 * 1024):
            body += chunk
            if len(body) > remote_worker.MAX_SCENES_BYTES:
                return False
        payload = json.loads(body)
        if not remote_worker.valid_scenes(payload):
            return False
        with open(os.path.join(out_dir, remote_worker.SCENES_FILE), "w") as f:
            json.dump({k: payload[k] for k in ("source", "fps", "frames", "probs")}, f)
        return True
    except Gone:
        raise
    except Exception as e:
        log(f"{job_id}: scenes not fetched ({type(e).__name__})")
        return False


def upload_file(job_id, claim, out_dir, rel):
    """Send one output file in chunks; a refused offset starts it over once."""
    path = os.path.join(out_dir, rel)
    size = os.path.getsize(path)
    for attempt in range(2):
        offset, ok = 0, True
        with open(path, "rb") as f:
            while True:
                data = f.read(CHUNK)
                last = offset + len(data) >= size
                params = {"name": rel.replace(os.sep, "/"), "offset": offset}
                if last:
                    params["size"] = size
                r = _call("PUT", f"/internal/worker/jobs/{job_id}/file", claim,
                          params=params, data=data, timeout=600)
                if r.status_code != 200:
                    ok = False
                    log(f"{job_id}: upload of {rel!r} refused (HTTP {r.status_code})")
                    break
                offset += len(data)
                if last:
                    break
        if ok:
            return True
        if r.status_code != 409:
            return False
    return False


class Uploader:
    """Sends each output file once per version (size + mtime)."""

    def __init__(self, job_id, claim, out_dir, skip):
        self.job_id, self.claim, self.out_dir = job_id, claim, out_dir
        self.skip = {os.path.normpath(p) for p in skip}
        self.sent = {}
        self.lock = threading.Lock()

    def _stamp(self, path):
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns

    def send(self, rel):
        path = os.path.join(self.out_dir, rel)
        if os.path.normpath(path) in self.skip or not os.path.isfile(path) or os.path.islink(path):
            return
        if remote_worker.safe_relpath(rel.replace(os.sep, "/")) is None:
            return        # dotfiles and scratch files stay here: the API refuses them
        with self.lock:
            try:
                stamp = self._stamp(path)
            except OSError:
                return
            if self.sent.get(rel) == stamp:
                return
            if upload_file(self.job_id, self.claim, self.out_dir, rel):
                self.sent[rel] = stamp

    def publish_recipes(self):
        """Send the hook recipes main.py finished (HOOK_LAZY=1): hooks.py
        keeps them as dotfiles, which the API never takes, so each goes under
        its plain name (remote_worker.recipe_upload_name). The image first:
        the JSON is written last and atomically, so a recipe whose JSON is
        there is whole."""
        for name in sorted(os.listdir(self.out_dir)):
            if not name.endswith(".json"):
                continue
            plain_json = remote_worker.recipe_upload_name(name)
            png = name[:-len(".json")] + ".png"
            plain_png = remote_worker.recipe_upload_name(png)
            if not plain_json or not plain_png:
                continue
            try:
                os.replace(os.path.join(self.out_dir, png), os.path.join(self.out_dir, plain_png))
                os.replace(os.path.join(self.out_dir, name), os.path.join(self.out_dir, plain_json))
            except OSError:
                continue
            self.send(plain_png)
            self.send(plain_json)

    def send_all(self):
        self.publish_recipes()
        for name in sorted(os.listdir(self.out_dir)):
            self.send(name)


def run_job(job_id, claim):
    if not valid_job_id(job_id):
        return
    out_dir = os.path.join("output", job_id)
    source = None
    proc = None
    try:
        claimed = time.time()
        deadline = claimed + READY_TIMEOUT
        while True:
            r = _call("GET", f"/internal/worker/jobs/{job_id}", claim)
            info = r.json() if r.status_code == 200 else {}
            if info.get("state") == "ready":
                break
            if time.time() - claimed >= LINK_GRACE:
                link_settled(job_id)     # the API host prepares it: no fetch here
            if _stop.is_set():
                raise Stopping("worker stopping")
            if time.time() > deadline:
                raise RuntimeError("the source never became ready")
            time.sleep(READY_POLL_SECONDS)

        args = remote_worker.safe_args(info.get("args"))
        if args is None:
            raise RuntimeError("arguments refused")
        link = None
        if not info.get("link"):
            link_settled(job_id)     # the API host had the source: no fetch here
        if info.get("link"):
            # Only a worker that asked to download is ever sent a link, and
            # only one of the closed list of sites.
            link = remote_worker.safe_link(info.get("link")) if DOWNLOADS else None
            if link is None:
                raise RuntimeError("link refused")
            link_claimed(job_id)     # it fetches, however late the link came
            os.makedirs(out_dir, exist_ok=True)
            # The source stays next to the clips and is sent back with them.
            cmd = [sys.executable, "-u", "main.py", "-u", link, "-o", out_dir,
                   "--keep-original"] + args
            log(f"{job_id}: fetching the source and rendering")
        else:
            source = safe_job_path(job_id, info.get("source"))
            if source is None:
                raise RuntimeError("source path refused")
            os.makedirs(out_dir, exist_ok=True)
            if int(info.get("source_size") or 0) > MAX_SOURCE_BYTES:
                raise RuntimeError("source too large for this worker")
            fetch_source(job_id, claim, source, info.get("source_size"))
            prepared = bool(info.get("transcript_size")) and fetch_transcript(job_id, claim, out_dir)
            scenes = bool(info.get("scenes_size")) and fetch_scenes(job_id, claim, out_dir)
            cmd = [sys.executable, "-u", "main.py", "-i", source, "-o", out_dir] + args
            log(f"{job_id}: rendering ({os.path.getsize(source) >> 20} MB source"
                f"{', transcript prepared' if prepared else ''}"
                f"{', scenes prepared' if scenes else ''})")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=job_env(info.get("env"), link=link is not None),
                                cwd=os.getcwd(), start_new_session=True,
                                preexec_fn=(lambda: os.nice(NICE)) if NICE else None)
        uploader = Uploader(job_id, claim, out_dir, skip=[source] if source else [])
        pending, lock = [], threading.Lock()
        fetched = threading.Event()      # main.py has the source on disk
        light_lost = threading.Event()   # its light windows could not be had

        # main.py's output is drained by its own thread, never held up: the
        # clip uploads below take minutes, and while they ran on the reading
        # thread nobody emptied the pipe, so main.py blocked on its next print
        # and the render stalled. The lines are handled in order, as before,
        # on a second thread (a CLIP_READY still goes up after its file).
        lines_in = queue.Queue()

        def drain():
            try:
                for raw in iter(proc.stdout.readline, b""):
                    lines_in.put(raw)
            finally:
                proc.stdout.close()
                lines_in.put(None)

        threading.Thread(target=drain, daemon=True).start()

        def reader():
            for raw in iter(lines_in.get, None):
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                if line.startswith("PROXY_ROUTE=") and not fetched.is_set():
                    fetched.set()        # printed once the download is over
                    if link:
                        link_settled(job_id, True)
                if line.startswith("LIGHT_WINDOWS_WANTED "):
                    try:
                        spans = json.loads(line.split(" ", 1)[1])
                    except ValueError:
                        spans = None
                    threading.Thread(target=fetch_windows,
                                     args=(job_id, claim, out_dir, spans), daemon=True).start()
                if line.startswith("LIGHT_WINDOWS_UNAVAILABLE"):
                    light_lost.set()
                if line.startswith("CLIP_READY "):
                    # The API serves a clip as soon as it hears this line: the
                    # file and the metadata that lists it go first.
                    try:
                        uploader.send(line.split(" ", 2)[2])
                        uploader.publish_recipes()
                        for name in os.listdir(out_dir):
                            if name.endswith("_metadata.json"):
                                uploader.send(name)
                    except Gone:
                        pass
                    except Exception as e:
                        log(f"{job_id}: early upload failed ({e})")
                with lock:
                    pending.append(line)

        t = threading.Thread(target=reader, daemon=True)
        t.start()

        def flush():
            with lock:
                lines, pending[:] = list(pending), []
            try:
                r = _call("POST", f"/internal/worker/jobs/{job_id}/log", claim,
                          json={"lines": lines})
            except Gone:
                raise
            except Exception:
                with lock:
                    pending[:0] = lines      # the next beat sends them
                return
            if r.status_code != 200:
                raise Gone()

        while proc.poll() is None:
            if _stop.is_set():
                raise Stopping("worker stopping")
            flush()                          # also the heartbeat
            try:
                proc.wait(timeout=HEARTBEAT_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        t.join(30)
        # A link this worker could not fetch (its accounts are limited, the
        # video needs another route) is no failure of the worker: the API
        # host is told so and runs the job with its own routes.
        no_source = bool(link) and proc.returncode != 0 and not fetched.is_set()
        # A light job whose windows could not be had goes back the same way:
        # the API host runs it with the whole source.
        no_source = no_source or (proc.returncode != 0 and light_lost.is_set())
        if no_source and link:
            link_settled(job_id, False)
        if not no_source:
            uploader.send_all()
        flush()
        _call("POST", f"/internal/worker/jobs/{job_id}/done", claim,
              json={"returncode": int(proc.returncode), "no_source": no_source})
        log(f"{job_id}: " + (("the light windows could not be had, handed back"
                              if light_lost.is_set() and not link else
                              "the source could not be fetched here, handed back")
                             if no_source else f"done (exit {proc.returncode})"))
    except Gone:
        log(f"{job_id}: no longer ours, dropped")
    except Exception as e:
        log(f"{job_id}: failed here ({type(e).__name__}: {e})")
        # Say nothing more: the API takes the job back once we go quiet, or
        # at once if we can still tell it.
        try:
            _call("POST", f"/internal/worker/jobs/{job_id}/log", claim, tries=1,
                  json={"lines": [f"Execution error: remote worker failed ({type(e).__name__}) (killed)."]})
            _call("POST", f"/internal/worker/jobs/{job_id}/done", claim, tries=1,
                  json={"returncode": -15,
                        "stopping": isinstance(e, Stopping) or _stop.is_set()})
        except Exception as report_error:
            # The API takes the job back when we go quiet; still say why here.
            log(f"{job_id}: could not report the failure to the API "
                f"({type(report_error).__name__}: {report_error})")
    finally:
        if proc is not None and proc.poll() is None:
            # The whole group: main.py's ffmpeg and downloads would otherwise
            # keep writing into the directory removed just below.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                pass
        link_settled(job_id)
        shutil.rmtree(out_dir, ignore_errors=True)
        if source and os.path.exists(source):
            try:
                os.remove(source)
            except OSError:
                pass


def main():
    if not API or not TOKEN:
        sys.exit("WORKER_API_URL and WORKER_TOKEN are required")
    if not API.startswith("https://") and os.environ.get("WORKER_ALLOW_HTTP") != "1":
        sys.exit("WORKER_API_URL must be https")
    signal.signal(signal.SIGTERM, lambda *_: _stop.set())
    signal.signal(signal.SIGINT, lambda *_: _stop.set())
    log(f"{NAME}: {SLOTS} slot(s){', source only' if SOURCE_ONLY else ''}"
        f"{f', fetches links itself ({DOWNLOAD_SLOTS} at a time)' if DOWNLOADS else ''}"
        f", API {API}")
    running = []
    while not _stop.is_set():
        running = [t for t in running if t.is_alive()]
        claimed = False
        if len(running) < SLOTS:
            try:
                asked = claim_body()
                r = _call("POST", "/internal/worker/claim", tries=1, json=asked)
                body = r.json() if r.status_code == 200 else {}
                if body.get("job_id") and not valid_job_id(body["job_id"]):
                    log("claim: job id refused")
                elif body.get("job_id") and body.get("claim"):
                    if asked.get("downloads"):
                        link_claimed(body["job_id"])
                    t = threading.Thread(target=run_job, args=(body["job_id"], body["claim"]),
                                         daemon=True)
                    t.start()
                    running.append(t)
                    claimed = True
                elif r.status_code != 200:
                    log(f"claim: HTTP {r.status_code}")
            except Exception as e:
                log(f"claim failed ({type(e).__name__})")
        if not claimed:
            _stop.wait(POLL_SECONDS)
    log("stopping: waiting for running jobs to notice")
    for t in running:
        t.join(20)


if __name__ == "__main__":
    main()
