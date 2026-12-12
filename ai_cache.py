"""What was paid for or slow to make, kept across jobs.

A second job on the same footage used to pay Gemini again for every stretch
it watched and every moment it checked, and transcribe the whole file again
on the CPU. The answers are kept here, keyed by everything that decides them:

- the SOURCE by the hash of its bytes (``digest``), never its name or size;
- the model, the full prompt and the schema or settings sent with it;
- ``VERSION``, raised when the code that reads an answer changes meaning.

Any change to any of those is a different key, so nothing has to be
invalidated by hand. Entries are small JSON files under
``<output>/.ai/cache/<kind>/`` (a dot entry: no job sweep touches it), with
a size cap of its own (``AI_CACHE_MAX_MB``). ``AI_CACHE=0`` turns it off; the
Cloud edition (``BILLING_ENABLED``) has it off unless ``AI_CACHE=1``.

Data read back from here is JSON parsed as JSON: callers validate it with the
same schema as a fresh answer before using it.
"""
import hashlib
import json
import os
import tempfile
import threading
import time

VERSION = 1
_root = None
_pruned_at = -1e9
_lock = threading.Lock()
stats = {"hits": 0, "misses": 0, "saved_usd": 0.0}


def configure(output_root):
    """Use ``<output_root>/.ai/cache`` (a job process passes its output root)."""
    global _root
    _root = os.path.join(os.path.abspath(output_root), ".ai", "cache")


def root():
    configured = os.environ.get("AI_CACHE_DIR", "").strip()
    if configured:
        return os.path.abspath(configured)
    if _root:
        return _root
    return os.path.join(os.path.abspath(os.environ.get("OUTPUT_DIR", "output")), ".ai", "cache")


def _cloud():
    return os.environ.get("BILLING_ENABLED", "").strip().lower() in ("1", "true", "yes")


def enabled():
    """On for a self-hosted install; the Cloud edition (accounts, its own
    metering) keeps answers per job unless AI_CACHE=1 says otherwise."""
    configured = os.environ.get("AI_CACHE", "").strip()
    if configured:
        return configured != "0"
    return not _cloud()


def max_bytes():
    try:
        return max(1, int(float(os.environ.get("AI_CACHE_MAX_MB", "512")))) * 2 ** 20
    except ValueError:
        return 512 * 2 ** 20


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def key(kind, *parts):
    """The cache key of one answer: everything that decides it."""
    return _hash([VERSION, kind, list(parts)])


def digest(path):
    """sha256 of the file's bytes, remembered per (device, inode, size,
    mtime) so a multi-gigabyte source is read once, not once per call.
    None when the file cannot be read."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    marker = _hash(["stat", st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns])
    memo = os.path.join(root(), "digests", marker[:2], marker)
    try:
        with open(memo) as handle:
            known = handle.read().strip()
        if len(known) == 64:
            return known
    except OSError:
        pass
    sha = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(8 * 2 ** 20), b""):
                sha.update(block)
    except OSError:
        return None
    value = sha.hexdigest()
    _write(memo, value)
    return value


def _path(kind, ident):
    safe = "".join(ch for ch in str(kind) if ch.isalnum() or ch in "-_") or "misc"
    return os.path.join(root(), safe, ident[:2], f"{ident}.json")


def _write(path, text):
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(temp, path)
        return True
    except OSError:
        return False


def get(kind, ident):
    """The kept value, or None. A hit is counted in ``stats`` with the
    estimated cost it saved."""
    if not enabled() or not ident:
        return None
    path = _path(kind, ident)
    try:
        with open(path) as handle:
            entry = json.load(handle)
        value = entry["value"]
    except (OSError, ValueError, KeyError, TypeError):
        with _lock:
            stats["misses"] += 1
        return None
    try:
        os.utime(path)          # recently used: kept longest by the size cap
    except OSError:
        pass
    with _lock:
        stats["hits"] += 1
        stats["saved_usd"] += float(entry.get("cost_usd") or 0.0)
    try:
        import ai_usage
        ai_usage.record_cache_hit(kind, entry.get("model"), float(entry.get("cost_usd") or 0.0))
    except Exception:
        pass
    return value


def put(kind, ident, value, *, cost_usd=0.0, model=None):
    """Keep ``value`` (JSON-serialisable). ``cost_usd``: the estimated cost of
    making it, reported as saved on each later hit."""
    if not enabled() or not ident or value is None:
        return False
    try:
        text = json.dumps({"kind": kind, "created": time.time(), "model": model,
                           "cost_usd": round(float(cost_usd or 0.0), 6), "value": value})
    except (TypeError, ValueError):
        return False
    done = _write(_path(kind, ident), text)
    global _pruned_at
    if done and time.monotonic() - _pruned_at > 60:
        _pruned_at = time.monotonic()
        prune()
    return done


def prune(limit=None):
    """Delete the least recently used entries past the size cap. Only files
    of this cache: the directory holds nothing else."""
    limit = max_bytes() if limit is None else limit
    entries, total = [], 0
    for folder, _dirs, files in os.walk(root()):
        for name in files:
            path = os.path.join(folder, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, path))
            total += st.st_size
    if total <= limit:
        return 0
    removed = 0
    for _mtime, size, path in sorted(entries):
        if total <= limit * 0.9:
            break
        try:
            os.remove(path)
            total -= size
            removed += 1
        except OSError:
            pass
    return removed


def cost_of(cost):
    """The estimated USD of a cost_analysis dict, 0 when unknown."""
    try:
        return float((cost or {}).get("total_cost") or 0.0)
    except (TypeError, ValueError, AttributeError):
        return 0.0
