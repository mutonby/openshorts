"""Fail-closed mutation checks plus a real nested-Any parser regression."""
import hashlib

import pytest

from scripts import patch_legacy_protobuf as backport


def test_backport_rejects_other_versions_and_unknown_sources(tmp_path):
    path = tmp_path / "json_format.py"
    original = b"# unexpected or already locally modified source\n"
    path.write_bytes(original)
    with pytest.raises(RuntimeError, match="exactly protobuf"):
        backport.patch_file(path, "5.29.6")
    with pytest.raises(RuntimeError, match="differs from the verified"):
        backport.patch_file(path, backport.VERSION)
    assert path.read_bytes() == original


def test_verified_patch_is_atomic_idempotent_and_preserves_permissions(tmp_path, monkeypatch):
    # Small parser-shaped fixture exercises integrity and mutation handling;
    # the separately executed runtime test uses the actual protobuf parser.
    original = b"class Parser:\n  def convert(self, value, sub_message, path):\n" + backport.OLD
    patched = original.replace(backport.OLD, backport.NEW)
    monkeypatch.setattr(backport, "SOURCE_SHA256", hashlib.sha256(original).hexdigest())
    monkeypatch.setattr(backport, "PATCHED_SHA256", hashlib.sha256(patched).hexdigest())
    path = tmp_path / "json_format.py"
    path.write_bytes(original)
    path.chmod(0o640)
    assert backport.patch_file(path, backport.VERSION)
    assert path.read_bytes() == patched
    assert path.stat().st_mode & 0o777 == 0o640
    assert not backport.patch_file(path, backport.VERSION)
    assert not list(tmp_path.glob(".protobuf-depth-*"))


def test_backport_rejects_symbolic_link(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("# unchanged\n")
    link = tmp_path / "json_format.py"
    link.symlink_to(target)
    with pytest.raises(RuntimeError, match="symbolic-link"):
        backport.patch_file(link, backport.VERSION)
    assert target.read_text() == "# unchanged\n"


def test_actual_protobuf_any_json_enforces_recursion_limit():
    pytest.importorskip("google.protobuf.json_format")
    backport.verify_runtime()
