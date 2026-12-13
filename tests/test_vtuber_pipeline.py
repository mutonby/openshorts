"""Unit tests for the 2-layer Oracle ARM64 + Kaggle T4 VTuber clipping pipeline."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "oracle_control" / "scripts"))

import clip_selection
import twitch_watcher
import weekly_vtuber_sync
from kaggle_worker import worker


def test_gemini_4_hydrogen_pricing_is_registered():
    assert clip_selection.lookup_model_prices("gemini-4-hydrogen") == (1.50, 7.50)


def test_channels_config_defaults():
    cfg = weekly_vtuber_sync.ChannelsConfig.load(ROOT / "oracle_control" / "config" / "channels.json")
    for agency in ("Hololive", "Nijisanji", "Phase Connect", "VSPO!", "Idol Corp", "Brave Group"):
        assert agency in cfg.blacklist_agencies
    assert len(cfg.blacklist_talent_aliases) >= 20
    assert cfg.whitelist_indies == ["theburntpeanut", "ironmouse", "chibidoki", "vedal987"]
    assert 2 <= len(cfg.active_rotation) <= 4


def test_weekly_sync_strips_agencies_and_aliases_and_falls_back():
    cfg = weekly_vtuber_sync.ChannelsConfig.load(ROOT / "oracle_control" / "config" / "channels.json")
    candidates = [
        "Gawr Gura (Hololive)",
        "Pipkin Pippa",
        "Vox Akuma",
        "ironmouse",
        "vedal987",
        "chibidoki",
        "theburntpeanut",
        "extra_indie_five",
    ]
    rotation, fell_back = weekly_vtuber_sync.select_rotation(
        candidates, cfg, validator=lambda logins: [l for l in logins if l != "extra_indie_five"]
    )
    assert fell_back is False
    assert rotation == ["ironmouse", "vedal987", "chibidoki", "theburntpeanut"]

    # Fewer than 2 valid indies -> falls back to whitelist_indies.
    fallback_rot, fell_back2 = weekly_vtuber_sync.select_rotation(
        ["Gawr Gura", "only_one_indie"], cfg, validator=lambda logins: logins
    )
    assert fell_back2 is True
    assert fallback_rot == cfg.whitelist_indies[:4]


def test_twitch_duration_parser():
    assert twitch_watcher.parse_twitch_duration("2h15m30s") == 2 * 3600 + 15 * 60 + 30
    assert twitch_watcher.parse_twitch_duration("45m12s") == 45 * 60 + 12
    assert twitch_watcher.parse_twitch_duration("58s") == 58
    assert twitch_watcher.parse_twitch_duration("invalid") == 0


def test_compute_hype_windows_picks_non_overlapping_5min_spikes():
    # 2-hour VOD with 3 clear emote-heavy hype bursts at 600s, 2400s, 5400s.
    comments = []
    for burst_center, count in ((600, 40), (2400, 60), (5400, 50)):
        for i in range(count):
            comments.append({
                "content_offset_seconds": burst_center + (i % 60),
                "message": {"emoticons": [{"id": "1"}, {"id": "2"}]},
            })
    windows = twitch_watcher.compute_hype_windows(
        comments, vod_duration_seconds=7200, window_seconds=300, max_windows=10, min_gap_seconds=60
    )
    assert len(windows) == 3
    # Sorted chronologically and non-overlapping with >=60s gap.
    for a, b in zip(windows, windows[1:]):
        assert b.start_sec >= a.end_sec + 60
        assert a.end_sec - a.start_sec == 300


def test_kaggle_env_never_leaks_twitch_credentials():
    env = twitch_watcher._kaggle_env({
        "PATH": "/usr/bin",
        "TWITCH_CLIENT_ID": "secret-id",
        "TWITCH_CLIENT_SECRET": "secret-val",
        "KAGGLE_API_TOKEN": "k-tok",
    })
    assert "TWITCH_CLIENT_ID" not in env
    assert "TWITCH_CLIENT_SECRET" not in env
    assert env["KAGGLE_KEY"] == "k-tok"


def test_volumedetect_parsing_and_dmca_mute_check():
    stderr_clean = "[Parsed_volumedetect_0 @ 0x0] mean_volume: -18.4 dB\nmax_volume: -1.2 dB"
    stderr_muted = "[Parsed_volumedetect_0 @ 0x0] mean_volume: -91.0 dB\nmax_volume: -91.0 dB"
    assert worker.parse_volumedetect_mean_db(stderr_clean) == pytest.approx(-18.4)
    assert worker.is_dmca_muted(worker.parse_volumedetect_mean_db(stderr_clean)) is False
    assert worker.is_dmca_muted(worker.parse_volumedetect_mean_db(stderr_muted)) is True
    assert worker.is_dmca_muted(None) is True


def test_rank_top_clips_sorts_by_virality_score_descending():
    clips = [
        {"video_title_for_youtube_short": "low", "virality_score": 5.5},
        {"video_title_for_youtube_short": "top", "virality_score": 9.8},
        {"video_title_for_youtube_short": "mid", "virality_score": 8.1},
        {"video_title_for_youtube_short": "none", "virality_score": None},
    ]
    top2 = worker.rank_top_clips(clips, top_k=2)
    assert [c["video_title_for_youtube_short"] for c in top2] == ["top", "mid"]


def test_tus_metadata_header_base64_encoding():
    hdr = worker.build_tus_metadata_header("clip_1.mp4", "org_42")
    parts = dict(item.split(" ", 1) for item in hdr.split(","))
    assert base64.b64decode(parts["filename"]).decode() == "clip_1.mp4"
    assert base64.b64decode(parts["organizationId"]).decode() == "org_42"


def test_load_worker_secrets_falls_back_to_mounted_dataset_env(tmp_path, monkeypatch):
    for k in ("GEMINI_API_KEY", "BUFFER_API_KEY", "BUFFER_ORG_ID", "BUFFER_CHANNEL_IDS"):
        monkeypatch.delenv(k, raising=False)
    ds = tmp_path / "my-private-secrets"
    ds.mkdir()
    (ds / ".env").write_text(
        "GEMINI_API_KEY=g-key\nBUFFER_API_KEY=b-key\nBUFFER_ORG_ID=org-1\nBUFFER_CHANNEL_IDS=c1, c2\n"
    )
    sec = worker.load_worker_secrets(input_root=tmp_path)
    assert sec.gemini_api_key == "g-key"
    assert sec.buffer_api_key == "b-key"
    assert sec.buffer_org_id == "org-1"
    assert sec.buffer_channel_ids == ["c1", "c2"]
    assert sec.buffer_ready is True


def test_templates_and_metadata_files_are_valid():
    job = json.loads((ROOT / "job_payload" / "job.json").read_text())
    spec = worker.JobSpec.from_dict(job)
    assert len(spec.windows) == 10
    assert spec.gemini_model == "gemini-4-hydrogen"

    ds_meta = json.loads((ROOT / "job_payload" / "dataset-metadata.json").read_text())
    assert ds_meta["isPrivate"] is True

    k_meta = json.loads((ROOT / "kaggle_worker" / "kernel-metadata.json").read_text())
    assert k_meta["kernel_type"] == "script"
    assert k_meta["is_private"] is True
    assert k_meta["enable_gpu"] is True
    assert k_meta["enable_internet"] is True
    assert k_meta["machine_shape"] == "NvidiaTeslaT4"
    assert any("clip-job-queue" in d for d in k_meta["dataset_sources"])

    nb = json.loads((ROOT / "kaggle_worker" / "VTuber_Worker.ipynb").read_text())
    assert nb["metadata"]["kaggle"]["isGpuEnabled"] is True
