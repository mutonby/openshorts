"""The production image installs nothing unpinned after its lock (audit H-03).

The bgutil token provider runs on every YouTube download inside the
container that holds the keys: it is fetched at a commit, installed from its
lockfile, and its PyPI plugin pinned to the same version. The yt-dlp upgrade
that floats on purpose is followed by ``pip check``.
"""
import re
from pathlib import Path

DOCKERFILE = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text()


def test_no_git_clone_of_a_moving_branch():
    assert "git clone" not in DOCKERFILE, "fetch a pinned commit instead of cloning a branch"
    commit = re.search(r"ARG BGUTIL_COMMIT=([0-9a-f]{40})\b", DOCKERFILE)
    assert commit, "the provider commit must be a full 40-character SHA"
    assert 'test "$(git rev-parse HEAD)" = "$BGUTIL_COMMIT"' in DOCKERFILE


def test_provider_installs_from_its_lockfile():
    assert "npm ci" in DOCKERFILE
    assert "npm install" not in DOCKERFILE


def test_plugin_is_pinned_and_the_upgrade_is_checked():
    assert re.search(r"ARG BGUTIL_VERSION=\d+\.\d+\.\d+", DOCKERFILE)
    assert '"bgutil-ytdlp-pot-provider==${BGUTIL_VERSION}"' in DOCKERFILE
    upgrade = DOCKERFILE[DOCKERFILE.index('"yt-dlp[default]'):]
    assert "pip check" in upgrade.split("\n\n", 1)[0]
