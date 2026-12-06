from concurrent.futures import ThreadPoolExecutor

from download_progress import DownloadProgress, twitch_hls_options
from log_view import friendly_logs
import ssrf_guard


def test_live_progress_is_throttled_and_reports_resumed_fragments(capsys):
    now = [0]
    report = DownloadProgress(clock=lambda: now[0])
    sample = {"status": "downloading", "downloaded_bytes": 8 * 1024 ** 3,
              "fragment_index": 1032, "fragment_count": 1141}
    report(sample)
    now[0] = 2
    report({**sample, "fragment_index": 1033})
    now[0] = 15
    report({**sample, "fragment_index": 1060})
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Downloading source… 90% · 1,032 of 1,141 fragments · 8.0 GiB received",
        "Downloading source… 92% · 1,060 of 1,141 fragments · 8.0 GiB received",
    ]
    assert friendly_logs(lines) == ["📥 " + lines[-1]]


def test_parallel_downloader_guards_requests_outside_the_calling_thread():
    class Downloader:
        def __init__(self, options):
            self.options = options

        def urlopen(self):
            return ssrf_guard.active()

    options = twitch_hls_options()
    downloader = ssrf_guard.guarded_downloader(Downloader, options)
    assert options["concurrent_fragment_downloads"] > 1
    assert options["skip_unavailable_fragments"] is False
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(downloader.urlopen).result()
        assert not pool.submit(ssrf_guard.active).result()
