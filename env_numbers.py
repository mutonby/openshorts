"""Numeric settings read from the environment."""
import math
import os


def number(name, default, lo=None, hi=None):
    """``name`` as a float clamped to [lo, hi]; a typo, an empty value or a
    non-finite one is the default, never a crash after the audio and the
    transcript are already paid for."""
    try:
        value = float(os.environ.get(name, "").strip() or default)
    except ValueError:
        value = default
    if not math.isfinite(value):
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value
