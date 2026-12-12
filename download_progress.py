"""Bounded source-download messages shared by full and staged jobs."""
import math
import time


class DownloadProgress:
    def __init__(self, label="source", *, interval=15, clock=None):
        self.label = label
        self.interval = interval
        self.clock = clock or time.monotonic
        self.last_report = -math.inf
        self.last_line = None

    def __call__(self, data):
        if data.get("status") != "downloading":
            return
        now = self.clock()
        if now - self.last_report < self.interval:
            return
        received = _amount(data.get("downloaded_bytes"))
        if not received:
            return
        fragment = _amount(data.get("fragment_index"))
        count = _amount(data.get("fragment_count"))
        total = _amount(data.get("total_bytes") or data.get("total_bytes_estimate"))
        if count:
            percent = min(99, fragment * 100 // count)
            detail = f"{percent}% · {min(fragment, count):,} of {count:,} fragments · "
        elif total:
            detail = f"{min(99, received * 100 // total)}% · "
        else:
            detail = ""
        value, unit = next((divisor, unit) for divisor, unit in (
            (1024 ** 3, "GiB"), (1024 ** 2, "MiB"), (1024, "KiB"), (1, "B"))
            if received >= divisor)
        line = f"Downloading {self.label}… {detail}{received / value:.1f} {unit} received"
        if line != self.last_line:
            print(line, flush=True)
            self.last_report = now
            self.last_line = line


def _amount(value):
    return int(value) if type(value) in (int, float) and 0 < value < 2 ** 53 else 0


def twitch_hls_options():
    """Give a dropped fragment a bounded retry budget and preserve the timeline."""
    return {"socket_timeout": 15, "retries": 3, "fragment_retries": 3,
            "skip_unavailable_fragments": False, "continuedl": True,
            "concurrent_fragment_downloads": 4}
