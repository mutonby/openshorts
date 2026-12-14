"""Sweep scratch entries a killed process left behind in a temp directory.

A job process cleans its own scratch in ``finally`` / ``atexit``, which never
runs when the process is killed (timeout, cancel, drain, crash). Where the temp
directory is a small RAM tmpfs (a worker container), those leftovers fill it
and every later job fails with "No space left on device". Each user of a
prefix sweeps its own stale entries before making a new one.
"""
import os
import shutil
import tempfile
import time

_last_sweep = {}


def sweep(prefix: str, max_age_seconds: float, dirs=None, every_seconds: float = 300.0) -> int:
    """Delete entries named ``prefix*`` untouched for ``max_age_seconds`` in
    ``dirs`` (default: the temp directory and /dev/shm). At most once per
    ``every_seconds`` per prefix in this process. Returns how many it removed;
    never raises."""
    now = time.time()
    if now - _last_sweep.get(prefix, 0.0) < every_seconds:
        return 0
    _last_sweep[prefix] = now
    removed = 0
    for d in dirs or (tempfile.gettempdir(), "/dev/shm"):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name in names:
            if not name.startswith(prefix):
                continue
            path = os.path.join(d, name)
            try:
                st = os.lstat(path)
                if now - st.st_mtime < max_age_seconds:
                    continue
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.unlink(path)
                removed += 1
            except OSError:
                continue
    return removed
