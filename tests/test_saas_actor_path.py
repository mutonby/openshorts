"""``selected_actor_url`` names a local file that is copied into the caller's
own SaaSShorts job, where they can download it. Whatever it accepts, the
caller can read, so only an image in a ``saas_actors_<uuid>`` folder the
caller owns qualifies, judged on the resolved path.

The owner is judged on the resolved path, never on the raw string.
"""
import asyncio
import uuid

import pytest

app_module = pytest.importorskip("app")

ALICE, BOB = "alice-id", "bob-id"


@pytest.fixture()
def tree(tmp_path, monkeypatch):
    out = tmp_path / "output"
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(out))
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)

    def folder(name, owner=None):
        d = out / name
        d.mkdir(parents=True)
        if owner:
            (d / ".owner").write_text(owner)
        return d

    alice_job = str(uuid.uuid4())
    j = folder(alice_job, ALICE)
    (j / "source.mp4").write_bytes(b"alice source")
    (j / "src_metadata.json").write_text('{"transcript": "secret"}')
    (j / ".resume.json").write_text('{"webhook_secret": "s"}')

    bob_actors = f"saas_actors_{uuid.uuid4()}"
    b = folder(bob_actors, BOB)
    (b / "actor_1.png").write_bytes(b"png")
    (b / ".owner.png").write_bytes(b"x")
    (b / "notes.txt").write_text("x")

    bob_saas = f"saas_{uuid.uuid4()}"
    folder(bob_saas, BOB)
    folder("actor_uploads")
    return {"alice_job": alice_job, "bob_actors": bob_actors, "bob_saas": bob_saas, "out": out}


def _pick(url, caller):
    return asyncio.run(app_module._own_actor_image(url, caller))


def test_own_actor_image_is_accepted(tree):
    url = f"/videos/{tree['bob_actors']}/actor_1.png?exp=1&sig=x"
    assert _pick(url, BOB) == str((tree["out"] / tree["bob_actors"] / "actor_1.png").resolve())


@pytest.mark.parametrize("path", [
    "/videos/actor_uploads/../{alice_job}/src_metadata.json",
    "/videos/actor_uploads/../{alice_job}/.owner",
    "/videos/{bob_saas}/../{alice_job}/source.mp4",
    "/videos/{bob_actors}/../{alice_job}/source.mp4",
    "/videos/{bob_actors}/../{alice_job}/.resume.json",
    "{alice_job}/source.mp4",
    "/videos/{alice_job}/source.mp4",
])
def test_other_jobs_files_are_never_reachable(tree, path):
    assert _pick(path.format(**tree), BOB) is None


@pytest.mark.parametrize("name", ["notes.txt", ".owner.png", ".owner", "missing.png"])
def test_only_existing_visible_images(tree, name):
    assert _pick(f"/videos/{tree['bob_actors']}/{name}", BOB) is None


def test_someone_elses_actor_folder_is_refused(tree):
    assert _pick(f"/videos/{tree['bob_actors']}/actor_1.png", ALICE) is None
    assert _pick(f"/videos/{tree['bob_actors']}/actor_1.png", None) is None


def test_an_actor_folder_without_owner_is_refused_in_cloud(tree):
    (tree["out"] / tree["bob_actors"] / ".owner").unlink()
    assert _pick(f"/videos/{tree['bob_actors']}/actor_1.png", BOB) is None


def test_self_host_needs_no_owner_but_keeps_the_shape(tree, monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    assert _pick(f"/videos/{tree['bob_actors']}/actor_1.png", None)
    assert _pick(f"/videos/actor_uploads/../{tree['alice_job']}/source.mp4", None) is None
