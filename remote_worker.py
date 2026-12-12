"""Server side of the remote CPU worker (see docs/architecture/remote-worker.md).

A second machine without a GPU can render queued free jobs. It runs
``worker.py``, which only ever makes outbound HTTPS calls to this API: it
claims a job, fetches the source this host already downloaded, runs the same
``main.py`` on its CPU and sends the output files back into the job's
directory. From there the job is delivered exactly like a local one.

Everything the worker says lands as files in the job directory, not in the
memory of the instance that answered the request:

    .remote.json   the claim (id, worker, state, command, options, source)
    .remote.log    the output lines of the worker's main.py
    .remote.seen   touched on every call of the worker (its heartbeat)
    .remote.files  the names the worker has uploaded so far
    .remote.done   {"returncode": n} once its main.py exited

so during a deploy handover the worker can talk to either container while the
one that dispatched the job follows those files, as it follows a subprocess.

This module holds the parts with no FastAPI or queue in them: what crosses
the wire, which file names a worker may write, and the file protocol.
"""
import contextlib
import fcntl
import hmac
import json
import os
import re
import secrets
import time

from jsonfile import write_json_atomic
from framing import FRAMING_METHODS
from composition import FOCUSES as FRAMING_FOCUSES

CLAIM_FILE = ".remote.json"
LOG_FILE = ".remote.log"
SEEN_FILE = ".remote.seen"
DONE_FILE = ".remote.done"
FILES_FILE = ".remote.files"
LOCK_FILE = ".remote.lock"
# A token shorter than this is as good as none: the feature stays off.
MIN_TOKEN_LENGTH = 32
UPLOAD_PREFIX = ".remote.up."
RESERVED_PREFIX = ".remote."

PREPARING = "preparing"
READY = "ready"

# What the worker may send back: the files a render produces, by extension,
# and never a dotfile. The API trusts the dotfiles of a job directory (who
# owns it, its manifest, the free-plan mark, encode recipes), so those are
# written on this host only.
_MAX_NAME_BYTES = 255
_UPLOAD_EXTENSIONS = frozenset({
    ".mp4", ".json", ".ass", ".srt", ".vtt", ".png", ".jpg", ".jpeg", ".webp"})
# Everything but video is small, and some of it is parsed by the API (the
# metadata on every poll): a size no render reaches is refused outright.
_SMALL_FILE_BYTES = 8 * 1024 * 1024
_SMALL_EXTENSIONS = frozenset({".json", ".ass", ".srt", ".vtt"})
_IMAGE_FILE_BYTES = 32 * 1024 * 1024

# Job options travel to the worker by name, from a closed list; credentials
# never do. The worker has its own model key and needs no proxy, cookie or
# storage secret: this host downloads the source and delivers the result.
_OPTION_NAMES = frozenset({
    "WATERMARK", "MAX_SOURCE_MINUTES", "SOURCE_CAP_MINUTES", "HOOK_LAZY",
    "CUT_MAX_FPS", "FRAMING_METHOD", "FRAMING_FOCUS", "SPLIT_LAYOUT", "SCREENCAST_LAYOUT",
    "SPEAKER_CUT", "SPEAKER_SIGNAL", "PUNCH_IN",
    # The source sent is a light copy (light_source.py): the worker asks this
    # host for the clips' full-quality windows. Set by app.py per job.
    "LIGHT_SOURCE"})
_OPTION_PREFIXES = ("AUTO_", "CLIP_")
# Only for a worker that fetches the link itself: where the user's stretch
# starts. A worker that is sent the source gets it already cut, and cutting
# it a second time at the same offset would cut into the stretch.
_LINK_OPTION_NAMES = frozenset({"SOURCE_START_SECONDS"})
# The sites such a worker is ever told to fetch from.
_LINK_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
_OPTION_VALUE = re.compile(r"^[A-Za-z0-9 _.,:+-]{0,120}$")
_FORMATS = frozenset({"auto", "vertical", "horizontal", "square"})


def allowed_option(name, value="", link=False):
    """Whether ``name=value`` is a job setting that may cross between hosts.
    ``link``: the worker fetches the source itself (``_LINK_OPTION_NAMES``)."""
    if not isinstance(name, str) or not re.match(r"^[A-Z][A-Z0-9_]{0,63}$", name):
        return False
    if name == "FRAMING_METHOD":
        return value in FRAMING_METHODS
    if name == "FRAMING_FOCUS":
        return value in FRAMING_FOCUSES
    if name == "CLIP_COLOR_LOOK":
        from video_looks import LOOKS
        return isinstance(value, str) and value in LOOKS
    if name in ("CLIP_CAPTION_PRESET", "CLIP_CAPTION_ACCENT"):
        from creation_presets import caption_style
        if not isinstance(value, str):
            return False
        try:
            if name == "CLIP_CAPTION_PRESET":
                caption_style(value)
            else:
                caption_style("default", value)
        except ValueError:
            return False
        return True
    if name == "CLIP_CAPTION_VOCABULARY":
        from caption_vocabulary import parse_option
        try:
            parse_option(value)
        except ValueError:
            return False
        return True
    if name == "CLIP_INTRO_ID":
        from media_library import ASSETS
        return isinstance(value, str) and (value == "" or value in ASSETS["intro"])
    if name == "CLIP_ENDCARD_JSON":
        from endcard import generation_config, EndCardError
        try:
            generation_config(value)
            return isinstance(value, str)
        except EndCardError:
            return False
    if name == "AUTO_HOOK_DESIGN_JSON":
        from hook_design import generation_config
        try:
            generation_config(value)
            return isinstance(value, str)
        except ValueError:
            return False
    if name == "CLIP_MOMENT_BRIEF":
        from moment_search import normalize_query
        try:
            return isinstance(value, str) and normalize_query(value) == value
        except ValueError:
            return False
    if name == "CLIP_CONTENT_TYPE":
        from content_types import normalize as normalize_type
        try:
            return isinstance(value, str) and value != "" and normalize_type(value) == value
        except ValueError:
            return False
    if name in ("CLIP_VISUAL_DISCOVERY", "CLIP_EXPORT_DETAIL"):
        return value in ("0", "1")
    if name == "CLIP_EXPORT_RESOLUTION":
        from export_quality import RESOLUTION_PRESETS
        return value in RESOLUTION_PRESETS
    if (name not in _OPTION_NAMES and not name.startswith(_OPTION_PREFIXES)
            and not (link and name in _LINK_OPTION_NAMES)):
        return False
    return bool(_OPTION_VALUE.match(str(value)))


def job_options(job_env, base_env, link=False):
    """The per-job settings of ``job_env`` the worker needs: the allowed
    names whose value differs from this process's own environment."""
    out = {}
    for name, value in (job_env or {}).items():
        if not allowed_option(name, value, link=link):
            continue
        # The worker's own default can differ from the server's framing choice.
        if name != "FRAMING_METHOD" and (base_env or {}).get(name) == value:
            continue
        out[name] = str(value)
    return out


def worker_args(cmd):
    """``(source, rest)`` from a job's ``python -u main.py ...`` command: the
    ``-u``/``-i`` value and the arguments the worker repeats after its own
    ``-i <source> -o <dir>``. None when the command cannot run remotely."""
    cmd = [str(a) for a in (cmd or [])]
    start = next((i + 1 for i, a in enumerate(cmd) if a.endswith("main.py")), None)
    if start is None:
        return None
    source, rest, i = None, [], start
    while i < len(cmd):
        a = cmd[i]
        if a in ("-u", "--url", "-i", "--input"):
            if i + 1 >= len(cmd):
                return None
            source = cmd[i + 1]
            i += 2
        elif a in ("-o", "--output"):
            i += 2
        elif a == "--keep-original":
            i += 1
        elif a == "--source-audio-language" and i + 1 < len(cmd):
            from youtube_io import normalize_audio_language
            if not normalize_audio_language(cmd[i + 1]):
                return None
            i += 2  # The server's prepare-only run already selects the track.
        elif a == "--format" and i + 1 < len(cmd) and cmd[i + 1] in _FORMATS:
            rest += [a, cmd[i + 1]]
            i += 2
        else:
            # A precomputed transcript, a whole-video run, anything new: the
            # worker repeats only what is known to be safe to repeat.
            return None
    if not source:
        return None
    return source, rest


def safe_args(args):
    """The same closed list, checked on the worker's side."""
    args = [str(a) for a in (args or [])]
    if args == []:
        return []
    if len(args) == 2 and args[0] == "--format" and args[1] in _FORMATS:
        return args
    return None


def safe_link(url):
    """``url`` if it is a link a worker may fetch on its own: a plain https
    address of a video site on the closed list, else None. Checked by the
    host that hands it out and again by the worker that receives it."""
    if not isinstance(url, str) or not 0 < len(url) <= 2048:
        return None
    if any(c.isspace() or ord(c) < 0x21 or ord(c) == 0x7f for c in url):
        return None
    try:
        from urllib.parse import urlsplit
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if parts.scheme != "https" or parts.username or parts.password or parts.port:
        return None
    if not any(host == h or host.endswith("." + h) for h in _LINK_HOSTS):
        return None
    return url


def link_of(cmd):
    """The link of a URL job when a worker may fetch it itself, else None."""
    parsed = worker_args(cmd)
    if parsed is None or not source_is_url(cmd):
        return None
    return safe_link(parsed[0])


def source_url(cmd):
    """The ``-u`` value of a job's main.py command, or None."""
    cmd = [str(a) for a in (cmd or [])]
    start = next((i + 1 for i, a in enumerate(cmd) if a.endswith("main.py")), None)
    if start is None:
        return None
    for i in range(start, len(cmd) - 1):
        if cmd[i] in ("-u", "--url"):
            return cmd[i + 1]
    return None


def source_is_url(cmd):
    cmd = [str(a) for a in (cmd or [])]
    start = next((i + 1 for i, a in enumerate(cmd) if a.endswith("main.py")), 0)
    return any(a in ("-u", "--url") for a in cmd[start:])


def safe_relpath(name):
    """``name`` if it is a plain file name for a job directory, else None: one
    component (a render writes no subdirectory, and a directory left behind
    with a clip's name would break the next run), no dotfile, a known output
    extension."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name:
        return None
    if name in (".", "..") or name.startswith(".") or name != name.strip():
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return None
    if len(name.encode("utf-8", "replace")) > _MAX_NAME_BYTES:
        return None
    if os.path.splitext(name)[1].lower() not in _UPLOAD_EXTENSIONS:
        return None
    return name


def file_limit(rel, max_bytes):
    """The size limit of ``rel`` by what it is."""
    ext = os.path.splitext(rel)[1].lower()
    if ext in _SMALL_EXTENSIONS:
        return min(max_bytes, _SMALL_FILE_BYTES)
    if ext != ".mp4":
        return min(max_bytes, _IMAGE_FILE_BYTES)
    return max_bytes


@contextlib.contextmanager
def upload_lock(job_dir):
    """One upload request per job at a time, across both containers of a
    deploy: the budget is counted from the disk, so two requests writing at
    once would each be granted the same room (and could append to the same
    file). The worker sends its files one after another anyway. Raises
    UploadError(429) when another request holds it."""
    fd = os.open(os.path.join(job_dir, LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise UploadError(429, "another upload of this job is in progress")
        yield
    finally:
        os.close(fd)


def _inside(job_dir, rel):
    root = os.path.realpath(job_dir)
    path = os.path.realpath(os.path.join(root, rel))
    return path if path.startswith(root + os.sep) else None


# --- The claim --------------------------------------------------------------

def begin(job_dir, worker, source_only=False, downloads=False, hook_recipes=False,
          light_windows=False):
    """Claim the job for ``worker``: a fresh claim id, state ``preparing``.
    ``source_only``: the worker asked for the source alone (it has a card of
    its own), so this host prepares no transcript and no scenes for it.
    ``downloads``: the worker fetches a video link itself, with the accounts
    its operator gave it, when this host has no copy to send.
    ``hook_recipes``: the worker sends the hook's recipe instead of encoding
    the hooked-only picture (see ``adopt_recipe``).
    ``light_windows``: the worker renders a light copy by asking this host for
    the clips' full-quality windows (light_source.py). An older worker says
    nothing and would render the light copy itself, so it gets the whole
    source."""
    clear(job_dir)
    claim = secrets.token_hex(16)
    write_json_atomic(os.path.join(job_dir, CLAIM_FILE), {
        "claim": claim, "worker": str(worker or "")[:64], "state": PREPARING,
        "source_only": source_only is True, "downloads": downloads is True,
        "hook_recipes": hook_recipes is True, "light_windows": light_windows is True,
        "claimed_at": time.time()})
    touch_seen(job_dir)
    return claim


def downloads(job_dir):
    """Whether the worker that holds the job fetches links itself."""
    return (read(job_dir) or {}).get("downloads") is True


def light_windows(job_dir):
    """Whether the worker that holds the job asks for a light job's windows."""
    return (read(job_dir) or {}).get("light_windows") is True


def hook_recipes(job_dir):
    """Whether the worker that holds the job sends hook recipes (HOOK_LAZY)."""
    return (read(job_dir) or {}).get("hook_recipes") is True


# A worker writes only plain names, so the recipe hooks.py keeps next to a
# clip (``.hookrecipe_<hooked>.json`` + ``.png``) travels without its dot.
RECIPE_UPLOAD_PREFIX = "hookrecipe_"
_RECIPE_LIMIT = 20000
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def recipe_upload_name(name):
    """The plain name a worker sends the recipe file ``name`` under, or None."""
    if not name.startswith("." + RECIPE_UPLOAD_PREFIX):
        return None
    plain = name[1:]
    return plain if safe_relpath(plain) and plain.endswith((".json", ".png")) else None


def _recipe_number(value, low, high, integer):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if integer and value != int(value):
        return None
    if not low <= value <= high:
        return None
    return int(value) if integer else float(value)


def adopt_recipe(job_dir, rel, path):
    """Put a hook recipe the worker sent (``path``, uploaded as ``rel`` =
    ``hookrecipe_<hooked>.json|.png``) where hooks.materialize reads it.

    It is data from another machine: the JSON is read as numbers and a plain
    clip name and written again from them, the image must be a PNG, and the
    hooked file it is for must be a plain ``hooked_*.mp4`` name. A job whose
    worker did not say it sends recipes, or anything that does not check
    out, keeps nothing. True when the recipe file was adopted."""
    import hooks
    try:
        base, ext = os.path.splitext(rel)
        hooked = base[len(RECIPE_UPLOAD_PREFIX):]
        ok = (hook_recipes(job_dir) and rel.startswith(RECIPE_UPLOAD_PREFIX)
              and ext in (".json", ".png") and safe_relpath(hooked) == hooked
              and hooked.startswith("hooked_") and hooked.endswith(".mp4"))
        json_path, png_path = hooks.recipe_paths(job_dir, hooked) if ok else (None, None)
        if ok and ext == ".json":
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return False
            source = data.get("source")
            x = _recipe_number(data.get("x"), -_RECIPE_LIMIT, _RECIPE_LIMIT, True)
            y = _recipe_number(data.get("y"), -_RECIPE_LIMIT, _RECIPE_LIMIT, True)
            duration = data.get("duration")
            if duration is not None:
                duration = _recipe_number(duration, 0.001, 86400, False)
            ok = (isinstance(source, str) and safe_relpath(source) == source
                  and source.endswith(".mp4") and x is not None and y is not None
                  and (duration is not None or data.get("duration") is None))
            if ok:
                write_json_atomic(json_path, {"source": source, "x": x, "y": y,
                                              "duration": duration})
        elif ok:
            with open(path, "rb") as f:
                ok = f.read(len(_PNG_SIGNATURE)) == _PNG_SIGNATURE
            if ok:
                os.replace(path, png_path)
        return bool(ok)
    except (OSError, ValueError, TypeError):
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def source_only(job_dir):
    """Whether the worker that holds the job asked for the source alone."""
    return (read(job_dir) or {}).get("source_only") is True


def source_only_env(env):
    """The settings of this host's ``--prepare-only`` run for a worker that
    asked for the source alone: nothing is transcribed and no scene pass runs
    here, both would only keep this host's card and cores from its own jobs
    while the worker's sit idle. A transcript the download cache already holds
    for the source still travels: it costs this host nothing."""
    mode = str(env.get("PREPARE_TRANSCRIPT") or "").strip().lower()
    return {"PREPARE_TRANSCRIPT": "cache" if mode in ("1", "cache") else "",
            "PREPARE_SCENES": ""}


def read(job_dir):
    try:
        with open(os.path.join(job_dir, CLAIM_FILE)) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def is_remote(job_dir):
    return os.path.exists(os.path.join(job_dir, CLAIM_FILE))


def valid(job_dir, claim):
    """The live claim of ``job_dir`` if ``claim`` is it, else None."""
    data = read(job_dir)
    if not data or not isinstance(claim, str) or not claim:
        return None
    # Bytes: compare_digest raises TypeError on non-ASCII str (a 500).
    if not hmac.compare_digest(str(data.get("claim") or "").encode("utf-8", "replace"),
                               claim.encode("utf-8", "replace")):
        return None
    return data


def set_ready(job_dir, source, rest, options):
    """The source is on disk: publish what the worker runs."""
    data = read(job_dir)
    if data is None:
        return False
    try:
        size = os.path.getsize(source)
    except OSError:
        return False
    transcript = transcript_path(job_dir)
    scenes = scenes_path(job_dir)
    data.update(state=READY, source=source, source_size=size,
                transcript_size=os.path.getsize(transcript) if transcript else 0,
                scenes_size=os.path.getsize(scenes) if scenes else 0,
                args=list(rest), env=dict(options), ready_at=time.time())
    write_json_atomic(os.path.join(job_dir, CLAIM_FILE), data)
    return True


def set_ready_link(job_dir, link, rest, options):
    """Nothing was fetched here: publish the link the worker fetches."""
    data = read(job_dir)
    if data is None or safe_link(link) is None:
        return False
    data.update(state=READY, link=link, source="", source_size=0,
                transcript_size=0, scenes_size=0,
                args=list(rest), env=dict(options), ready_at=time.time())
    write_json_atomic(os.path.join(job_dir, CLAIM_FILE), data)
    return True


def uploaded(job_dir):
    """The relative names the worker has put in the job directory."""
    try:
        with open(os.path.join(job_dir, FILES_FILE)) as f:
            data = json.load(f)
        return [n for n in data if isinstance(n, str)] if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def clear(job_dir, purge=False):
    """Drop the claim and every protocol file: the worker's next call is told
    the job is gone, and nothing half-uploaded stays behind. ``purge``: the
    job did not end well, so what the worker uploaded goes too and the run
    that follows on this host starts from this host's own files."""
    if purge:
        for rel in uploaded(job_dir):
            target = _inside(job_dir, rel) if safe_relpath(rel) else None
            if target and os.path.isfile(target) and not os.path.islink(target):
                try:
                    os.remove(target)
                except OSError:
                    pass
    try:
        names = os.listdir(job_dir)
    except OSError:
        return
    for name in names:
        if name.startswith(RESERVED_PREFIX):
            try:
                os.remove(os.path.join(job_dir, name))
            except OSError:
                pass


# --- What the worker sends --------------------------------------------------

def touch_seen(job_dir):
    path = os.path.join(job_dir, SEEN_FILE)
    try:
        with open(path, "a"):
            pass
        os.utime(path, None)
    except OSError:
        pass


def last_seen(job_dir):
    try:
        return os.path.getmtime(os.path.join(job_dir, SEEN_FILE))
    except OSError:
        return 0.0


MAX_LOG_LINE = 500               # also bounds the secret scrub of each line
MAX_LOG_LINES = 500              # per call
MAX_LOG_BYTES = 2 * 1024 * 1024  # per job: a render prints a few hundred lines
READ_LOG_CHUNK = 256 * 1024


def append_log(job_dir, lines):
    """Append the worker's lines, up to the job's log budget; past it they are
    dropped (the call still counts as a heartbeat)."""
    path = os.path.join(job_dir, LOG_FILE)
    try:
        room = MAX_LOG_BYTES - os.path.getsize(path)
    except OSError:
        room = MAX_LOG_BYTES
    clean = []
    for line in list(lines or [])[:MAX_LOG_LINES]:
        text = "".join(c if ord(c) >= 32 else " " for c in str(line)).strip()[:MAX_LOG_LINE]
        cost = len(text.encode("utf-8")) + 1
        if not text:
            continue
        if cost > room:
            break
        room -= cost
        clean.append(text)
    if clean:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(clean) + "\n")
    touch_seen(job_dir)
    return len(clean)


def read_log(job_dir, offset):
    """``(complete lines after byte offset, new offset)``, a bounded chunk at
    a time."""
    try:
        with open(os.path.join(job_dir, LOG_FILE), "rb") as f:
            f.seek(offset)
            data = f.read(READ_LOG_CHUNK)
    except OSError:
        return [], offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    lines = data[:end].decode("utf-8", "replace").split("\n")
    return [line for line in lines if line], offset + end + 1


def mark_done(job_dir, returncode, stopping=False, no_source=False):
    """``stopping``: the worker ended the job because it is being stopped or
    restarted, not because the job failed. ``no_source``: it could not fetch
    the link it was given. Either way the job runs again on this host and
    does not count against the worker (``app._remote_outcome``)."""
    write_json_atomic(os.path.join(job_dir, DONE_FILE),
                      {"returncode": int(returncode), "stopping": bool(stopping),
                       "no_source": bool(no_source)})
    touch_seen(job_dir)


def read_stopping(job_dir) -> bool:
    """The job came back without saying anything about the worker."""
    try:
        with open(os.path.join(job_dir, DONE_FILE)) as f:
            data = json.load(f)
        return data.get("stopping") is True or data.get("no_source") is True
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def read_done(job_dir):
    try:
        with open(os.path.join(job_dir, DONE_FILE)) as f:
            return int(json.load(f)["returncode"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _upload_tmp(job_dir, rel):
    import hashlib
    return os.path.join(job_dir, UPLOAD_PREFIX + hashlib.sha256(rel.encode()).hexdigest()[:32])


class UploadError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


def upload_offset(job_dir, rel):
    """Bytes of ``rel`` already received in an unfinished upload."""
    try:
        return os.path.getsize(_upload_tmp(job_dir, rel))
    except OSError:
        return 0


MAX_OPEN_UPLOADS = 4
MAX_FILES = 400


def _usage(job_dir, names):
    """``(bytes the worker holds in the job dir, unfinished uploads)``."""
    total = pending = 0
    for rel in names:
        try:
            total += os.path.getsize(os.path.join(job_dir, rel))
        except OSError:
            pass
    try:
        entries = os.listdir(job_dir)
    except OSError:
        entries = []
    for name in entries:
        if name.startswith(UPLOAD_PREFIX):
            pending += 1
            try:
                total += os.path.getsize(os.path.join(job_dir, name))
            except OSError:
                pass
    return total, pending


def open_upload(job_dir, name, offset, max_bytes, max_job_bytes=None):
    """Validate one chunk of an upload; returns ``(rel, tmp path, room)``:
    where to append and how many more bytes this job may still send. The
    chunk must start where the last one ended (0 starts over). A file that
    was in the job directory before the worker came (the source) is never
    replaced."""
    rel = safe_relpath(name)
    if rel is None:
        raise UploadError(400, "file name not allowed")
    target = _inside(job_dir, rel)
    if target is None:
        raise UploadError(400, "file name not allowed")
    names = uploaded(job_dir)
    if rel not in names and os.path.lexists(target):
        raise UploadError(400, "file name not allowed")
    if os.path.isdir(target) or os.path.islink(target):
        raise UploadError(400, "file name not allowed")
    tmp = _upload_tmp(job_dir, rel)
    have = upload_offset(job_dir, rel)
    if offset == 0 and have:
        os.remove(tmp)
        have = 0
    if offset != have:
        raise UploadError(409, f"expected offset {have}")
    max_bytes = file_limit(rel, max_bytes)
    if offset >= max_bytes:
        raise UploadError(413, "file too large")
    used, pending = _usage(job_dir, names)
    if offset == 0 and rel not in names and len(names) >= MAX_FILES:
        raise UploadError(413, "too many files")
    if offset == 0 and pending >= MAX_OPEN_UPLOADS:
        raise UploadError(429, "too many unfinished uploads")
    room = max_bytes - offset
    if max_job_bytes is not None:
        # Replacing a file it already sent frees that file's bytes.
        try:
            old = os.path.getsize(target) if rel in names else 0
        except OSError:
            old = 0
        room = min(room, max_job_bytes - (used - old))
    if room <= 0:
        raise UploadError(413, "job upload budget spent")
    return rel, tmp, room


def discard_upload(job_dir, name):
    rel = safe_relpath(name)
    if rel is not None:
        try:
            os.remove(_upload_tmp(job_dir, rel))
        except OSError:
            pass


def finish_upload(job_dir, rel, size, claim, max_bytes=None, max_job_bytes=None):
    """Move a complete upload into place (atomic: a clip is never served half
    written). ``size`` is what the worker says the file measures. The claim
    and the budget are checked again here, on what is on disk: a request held
    open must not land a file after the job went back to this host, nor one
    larger than it was granted."""
    tmp = _upload_tmp(job_dir, rel)
    have = upload_offset(job_dir, rel) if os.path.exists(tmp) else -1
    if have != int(size):
        raise UploadError(409, f"expected offset {max(have, 0)}")
    target = _inside(job_dir, rel)
    if target is None:
        raise UploadError(400, "file name not allowed")
    if os.path.isdir(target) or os.path.islink(target):
        raise UploadError(400, "file name not allowed")
    names = uploaded(job_dir)
    over = max_bytes is not None and have > file_limit(rel, max_bytes)
    if not over and max_job_bytes is not None:
        try:
            old = os.path.getsize(target) if rel in names else 0
        except OSError:
            old = 0
        over = _usage(job_dir, names)[0] - old > max_job_bytes
    if over:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise UploadError(413, "file too large")
    if rel.endswith("_metadata.json"):
        clean_metadata(tmp)
    if valid(job_dir, claim) is None:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise UploadError(410, "This job is no longer yours.")
    if rel not in names:
        # Listed before the file exists: a crash in between leaves a name
        # with no file, never a file nobody will clean up.
        write_json_atomic(os.path.join(job_dir, FILES_FILE), names + [rel])
    os.replace(tmp, target)
    if rel.startswith(RECIPE_UPLOAD_PREFIX):
        adopt_recipe(job_dir, rel, target)
    touch_seen(job_dir)
    return target


# --- What the worker is given besides the source ------------------------------

# The transcript this host left for the job (main.py's own checkpoint file,
# written by ``--prepare-only``): the worker puts it at the same place in its
# job directory and its main.py reuses it like a resumed run does, instead of
# transcribing on a CPU what this host's GPU does in seconds. A dotfile, so
# the worker can read it and never write it back (``safe_relpath``).
TRANSCRIPT_FILE = ".transcript_checkpoint.json"
MAX_TRANSCRIPT_BYTES = _SMALL_FILE_BYTES
MAX_TRANSCRIPT_SEGMENTS = 100_000


def valid_transcript(payload) -> bool:
    """The checkpoint's shape, checked on both sides of the wire: the source
    it belongs to (a plain file name and a length) and a transcript with
    segments. Only shape: main.py ties it to the source it actually has."""
    if not isinstance(payload, dict):
        return False
    source, transcript = payload.get("source"), payload.get("transcript")
    if not isinstance(source, dict) or not isinstance(transcript, dict):
        return False
    name, duration = source.get("name"), source.get("duration")
    if (not isinstance(name, str) or not name or os.path.basename(name) != name
            or isinstance(duration, bool) or not isinstance(duration, (int, float))):
        return False
    segments = transcript.get("segments")
    return (isinstance(segments, list) and 0 < len(segments) <= MAX_TRANSCRIPT_SEGMENTS
            and all(isinstance(seg, dict) for seg in segments))


def transcript_path(job_dir):
    """The job's prepared transcript if there is a usable one, else None."""
    path = os.path.join(job_dir, TRANSCRIPT_FILE)
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            return None
        if not 0 < os.path.getsize(path) <= MAX_TRANSCRIPT_BYTES:
            return None
    except OSError:
        return None
    return path


def read_transcript(job_dir):
    """The prepared transcript re-serialised as data, or None."""
    path = transcript_path(job_dir)
    if path is None:
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    if not valid_transcript(payload):
        return None
    return json.dumps({"source": payload["source"], "transcript": payload["transcript"]})


def drop_transcript(job_dir):
    for name in (TRANSCRIPT_FILE, SCENES_FILE):
        try:
            os.remove(os.path.join(job_dir, name))
        except OSError:
            pass


# The per-frame scene probabilities this host's card computed for the whole
# source (main.prepare_scenes), served like the transcript: the worker maps
# them onto its clips instead of running TransNetV2 on its CPU
# (scene_detection.use_prepared, which checks them again on that side).
SCENES_FILE = ".scene_probs.json"
MAX_SCENES_FRAMES = 432_000
MAX_SCENES_BYTES = _SMALL_FILE_BYTES


def valid_scenes(payload) -> bool:
    """Shape only: a plain file name and a length for the source, a sane
    frame rate and frame count, base64 text of exactly that many float32s."""
    if not isinstance(payload, dict):
        return False
    source = payload.get("source")
    if not isinstance(source, dict):
        return False
    name, duration = source.get("name"), source.get("duration")
    fps, frames, probs = payload.get("fps"), payload.get("frames"), payload.get("probs")
    if not (isinstance(name, str) and name and os.path.basename(name) == name):
        return False
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return False
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 1 <= fps <= 240:
        return False
    if isinstance(frames, bool) or not isinstance(frames, int) or not 0 < frames <= MAX_SCENES_FRAMES:
        return False
    return (isinstance(probs, str) and len(probs) == 4 * ((4 * frames + 2) // 3)
            and re.fullmatch(r"[A-Za-z0-9+/]*={0,2}", probs) is not None)


def scenes_path(job_dir):
    """The job's prepared scene probabilities if there is a usable file."""
    path = os.path.join(job_dir, SCENES_FILE)
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            return None
        if not 0 < os.path.getsize(path) <= MAX_SCENES_BYTES:
            return None
    except OSError:
        return None
    return path


def read_scenes(job_dir):
    """The prepared scene probabilities re-serialised as data, or None."""
    path = scenes_path(job_dir)
    if path is None:
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    if not valid_scenes(payload):
        return None
    return json.dumps({k: payload[k] for k in ("source", "fps", "frames", "probs")})


MAX_CLIPS = 60
MAX_SEGMENTS = 200
MAX_TEXT = 5000


def clean_metadata(path):
    """Rewrite a worker's ``*_metadata.json`` as the data it is. The API fills
    in where each clip is served from, so a ``video_url`` that came from
    another machine is dropped (it could point at another job or another
    site); a source name is a plain file name; lists have a sane length and
    text fields are text. Anything that is not the expected shape makes the
    upload fail, like a file that never arrived."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        raise UploadError(400, "metadata is not valid JSON")
    if not isinstance(data, dict):
        raise UploadError(400, "metadata is not an object")
    shorts = data.get("shorts")
    if shorts is not None:
        if not isinstance(shorts, list) or len(shorts) > MAX_CLIPS:
            raise UploadError(400, "metadata has no usable clip list")
        clean = []
        for clip in shorts:
            if not isinstance(clip, dict):
                raise UploadError(400, "metadata has no usable clip list")
            clip.pop("video_url", None)
            for key, value in list(clip.items()):
                if isinstance(value, str) and len(value) > MAX_TEXT:
                    clip[key] = value[:MAX_TEXT]
                elif key in ("title", "video_title_for_youtube_short", "description",
                             "video_description_for_tiktok", "video_description_for_instagram",
                             "hook", "why") and value is not None and not isinstance(value, str):
                    clip[key] = str(value)[:MAX_TEXT]
            recipe = clip.get("recipe")
            if isinstance(recipe, dict):
                segments = recipe.get("segments")
                if segments is not None and (not isinstance(segments, list)
                                             or len(segments) > MAX_SEGMENTS):
                    recipe.pop("segments", None)
            elif recipe is not None:
                clip.pop("recipe", None)
            clean.append(clip)
        data["shorts"] = clean
    source = data.get("source_video")
    if source is not None:
        base = os.path.basename(str(source))
        if not base or base.startswith("."):
            data.pop("source_video", None)
    write_json_atomic(path, data)
