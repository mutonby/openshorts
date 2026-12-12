import os
import sys
import types
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

import livestream
import source_cache


def _source(kind="youtube", language="en", duration=3690, availability="public"):
    return SimpleNamespace(kind=kind, duration=duration, info={"id": "fixture", "availability": availability},
                           audio={"format_id": "140", "ext": "m4a", "acodec": "aac", "language": language})


def test_audio_cache_is_shared_across_jobs_and_pins_recording_and_track(tmp_path):
    origin = tmp_path / "job-1"
    origin.mkdir()
    audio = origin / "audio.m4a"
    audio.write_bytes(b"retained audio")
    new_job = tmp_path / "job-2"
    new_job.mkdir()
    destination = new_job / "audio.m4a"
    source = _source()
    source_cache.keep_staged_audio(source, origin, audio)
    assert not source_cache.reuse_staged_audio(_source(language="fr"), new_job, destination)
    assert not source_cache.reuse_staged_audio(_source(duration=3800), new_job, destination)
    assert not source_cache.reuse_staged_audio(_source(kind="twitch"), new_job, destination)
    assert not source_cache.reuse_staged_audio(_source(availability="subscriber_only"), new_job, destination)
    assert source_cache.reuse_staged_audio(source, new_job, destination)
    assert destination.read_bytes() == b"retained audio"
    assert os.stat(audio).st_ino == os.stat(destination).st_ino


def test_corrupt_cache_entry_is_ignored_and_replaced(tmp_path):
    audio = tmp_path / "job-1" / "audio.m4a"
    audio.parent.mkdir()
    audio.write_bytes(b"original audio")
    source = _source(kind="twitch")
    source_cache.keep_staged_audio(source, audio.parent, audio)
    cache = source_cache._staged_audio_path(source, audio.parent)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"broken")
    replacement.replace(cache)
    destination = tmp_path / "staged.m4a"
    assert not source_cache.reuse_staged_audio(source, audio.parent, destination)
    source_cache.keep_staged_audio(source, audio.parent, audio)
    assert source_cache.reuse_staged_audio(source, audio.parent, destination)
    assert Path(destination).read_bytes() == b"original audio"


def test_unreadable_cached_audio_restarts_download(tmp_path, monkeypatch):
    audio = tmp_path / "job-1" / "audio.m4a"
    audio.parent.mkdir()
    audio.write_bytes(b"unreadable audio")
    source = _source()
    source_cache.keep_staged_audio(source, audio.parent, audio)
    target = tmp_path / "job-2"
    monkeypatch.setattr("transcribe_backends.media_seconds", lambda _: None)

    def check_download(_directory, _bytes):
        assert not (target / ".highlight" / "audio.m4a").exists()
        assert not source_cache._staged_audio_path(source, target).exists()
        raise livestream.DiscoveryUnavailable("download would start")

    monkeypatch.setattr(livestream, "check_space", check_download)
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        # CI's minimal install has no yt-dlp; the test stops before any
        # download, so an empty module stands in for the import.
        monkeypatch.setitem(sys.modules, "yt_dlp", types.ModuleType("yt_dlp"))
    with pytest.raises(livestream.DiscoveryUnavailable, match="download would start"):
        livestream.download_audio(source, target)


def test_audio_cache_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGED_AUDIO_CACHE_HOURS", "0")
    audio = tmp_path / "job" / "audio.m4a"
    audio.parent.mkdir()
    audio.write_bytes(b"audio")
    source_cache.keep_staged_audio(_source(), audio.parent, audio)
    assert not list(tmp_path.glob(".staged-audio-cache"))


def test_idle_sweep_removes_expired_cache_link_but_keeps_job_audio(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGED_AUDIO_CACHE_HOURS", "24")
    audio = tmp_path / "job-1" / "audio.m4a"
    audio.parent.mkdir()
    audio.write_bytes(b"recording")
    expired_source, fresh_source = _source(), _source(language="fr")
    for source in (expired_source, fresh_source):
        source_cache.keep_staged_audio(source, audio.parent, audio)
    expired = source_cache._staged_audio_path(expired_source, audio.parent)
    source_cache._write_json(expired.with_suffix(".json"), {"size": audio.stat().st_size,
                                                          "stored_at": time.time() - 25 * 3600})

    source_cache.prune_staged_audio(tmp_path)

    assert not expired.exists() and not expired.with_suffix(".json").exists()
    assert source_cache._staged_audio_path(fresh_source, audio.parent).is_file()
    assert audio.read_bytes() == b"recording"
