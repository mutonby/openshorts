"""A killed job leaves its scratch behind; the next one sweeps it."""
import os
import time

import stale_tmp


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_old_leftovers_go_and_fresh_ones_stay(tmp_path):
    old_dir = tmp_path / "osana_old"
    old_dir.mkdir()
    (old_dir / "tn2.rgb").write_bytes(b"x" * 10)
    _age(old_dir, 4 * 3600)
    live_dir = tmp_path / "osana_live"
    live_dir.mkdir()
    other = tmp_path / "keep_me"
    other.write_text("x")
    _age(other, 99 * 3600)
    stale_tmp._last_sweep.clear()

    assert stale_tmp.sweep("osana_", 3 * 3600, dirs=[str(tmp_path)]) == 1
    assert not old_dir.exists()
    assert live_dir.exists() and other.exists()


def test_files_are_swept_too(tmp_path):
    f = tmp_path / "yt_ck_abc.txt"
    f.write_text("cookies")
    _age(f, 7 * 3600)
    stale_tmp._last_sweep.clear()
    assert stale_tmp.sweep("yt_ck_", 6 * 3600, dirs=[str(tmp_path)]) == 1
    assert not f.exists()


def test_it_runs_at_most_once_per_interval(tmp_path):
    stale_tmp._last_sweep.clear()
    stale_tmp.sweep("osana_", 60, dirs=[str(tmp_path)])
    d = tmp_path / "osana_x"
    d.mkdir()
    _age(d, 3600)
    assert stale_tmp.sweep("osana_", 60, dirs=[str(tmp_path)]) == 0
    assert d.exists()


def test_a_missing_dir_is_not_an_error(tmp_path):
    stale_tmp._last_sweep.clear()
    assert stale_tmp.sweep("osana_", 60, dirs=[str(tmp_path / "nope")]) == 0
