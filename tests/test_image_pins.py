"""What the image takes from other projects is named exactly: a rebuild of the
same commit installs the same things (Dockerfile, requirements-ytdlp.lock)."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return re.sub(r"^\s*#.*$", "", f.read(), flags=re.M).replace("\\\n", " ")


DOCKERFILE = _read("Dockerfile")


def test_base_images_are_named_by_digest():
    stages = set(re.findall(r"^FROM \S+ AS (\S+)", DOCKERFILE, re.M))
    images = re.findall(r"^FROM (\S+)", DOCKERFILE, re.M)
    images += [i for i in re.findall(r"^COPY --from=(\S+)", DOCKERFILE, re.M) if i not in stages]
    assert len(images) >= 4
    assert [i for i in images if not re.search(r"@sha256:[0-9a-f]{64}$", i)] == []


def test_nothing_downloaded_runs_unchecked():
    assert not re.search(r"\|\s*(ba|da)?sh\b", DOCKERFILE)
    runs = re.findall(r"^RUN .*$", DOCKERFILE, re.M)
    downloads = [r for r in runs if re.search(r"\bcurl -\S+ .*https?://", r)]
    assert len(downloads) == 2                    # Node.js and the YOLO weights
    for run in downloads:
        assert "sha256sum -c" in run, run[:120]
    # Code from git by commit, npm packages from the project's own lock.
    assert re.search(r"^ARG BGUTIL_COMMIT=[0-9a-f]{40}$", DOCKERFILE, re.M)
    assert "git clone" not in DOCKERFILE and "npm install" not in DOCKERFILE


def test_yt_dlp_and_its_helpers_have_a_version_and_a_sum():
    assert "--no-deps --require-hashes -r /tmp/ytdlp.lock" in DOCKERFILE
    pins = [line for line in _read("requirements-ytdlp.lock").splitlines() if line.strip()]
    names = {re.match(r"[a-z0-9-]+", p).group(0) for p in pins}
    assert {"yt-dlp", "yt-dlp-ejs", "bgutil-ytdlp-pot-provider"} <= names
    for pin in pins:
        assert re.fullmatch(r"[a-z0-9-]+==\S+(\s+--hash=sha256:[0-9a-f]{64})+\s*", pin), pin
