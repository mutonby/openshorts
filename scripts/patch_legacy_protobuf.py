"""Backport the upstream Any JSON depth fix without breaking legacy MediaPipe.

MediaPipe 0.10.14 requires protobuf <5. The only accepted input here is the
unmodified protobuf 4.25.9 source, or this exact already-patched source.
The installed distribution/version and upstream license are left unchanged;
version-based advisory scanners will therefore still report CVE-2026-0994.

Upstream fix (BSD-3-Clause, as licensed by protobuf's unchanged source header):
https://github.com/protocolbuffers/protobuf/commit/5ebddcb1bcbe51d1fe323baa145e85f4f23128cf
"""
import ast
import hashlib
import os
from pathlib import Path
import stat
import tempfile

VERSION = "4.25.9"
SOURCE_SHA256 = "01795eef8361486af4a29f0df8eace5e82f42d0fc286c2e4c6249bc31405a339"
OLD = b"""      methodcaller(_WKTJSONMETHODS[full_name][1], value['value'], sub_message,
                   '{0}.value'.format(path))(
                       self)
"""
NEW = b"""      self.ConvertMessage(value['value'], sub_message,
                          '{0}.value'.format(path))
"""
# Filled from the verified official wheel source and this single replacement.
PATCHED_SHA256 = "dbc9da492de032575c62c8484dfc48d99808d0d5b921ddc2618c546249e10eb0"


def patch_file(path, package_version):
    if package_version != VERSION:
        raise RuntimeError("The legacy protobuf backport requires exactly protobuf " + VERSION)
    path = Path(path)
    if path.is_symlink():
        raise RuntimeError("Refusing a symbolic-link protobuf source file")
    original = path.read_bytes()
    actual = hashlib.sha256(original).hexdigest()
    if actual == PATCHED_SHA256:
        return False
    if actual != SOURCE_SHA256 or original.count(OLD) != 1:
        raise RuntimeError("The protobuf source differs from the verified upstream file; no patch applied")
    patched = original.replace(OLD, NEW, 1)
    if hashlib.sha256(patched).hexdigest() != PATCHED_SHA256:
        raise RuntimeError("The protobuf backport output failed its integrity check")
    ast.parse(patched, filename=str(path))
    mode = stat.S_IMODE(path.stat().st_mode)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".protobuf-depth-", delete=False) as output:
            temporary = Path(output.name)
            output.write(patched)
            output.flush()
            os.fsync(output.fileno())
        temporary.chmod(mode)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def main():
    from importlib.metadata import distribution
    installed = distribution("protobuf")
    target = installed.locate_file("google/protobuf/json_format.py")
    changed = patch_file(target, installed.version)
    verify_runtime()
    print("Applied verified protobuf Any depth backport." if changed else "Verified protobuf Any depth backport already applied.")


def verify_runtime():
    from google.protobuf import any_pb2, json_format, wrappers_pb2
    # Importing the wrapper registers its descriptor for Any resolution.
    assert wrappers_pb2.StringValue.DESCRIPTOR.full_name == "google.protobuf.StringValue"
    shallow = {"@type": "type.googleapis.com/google.protobuf.StringValue", "value": "bounded"}
    json_format.ParseDict(shallow, any_pb2.Any(), max_recursion_depth=3)
    nested = shallow
    for _ in range(6):
        nested = {"@type": "type.googleapis.com/google.protobuf.Any", "value": nested}
    try:
        json_format.ParseDict(nested, any_pb2.Any(), max_recursion_depth=3)
    except json_format.ParseError as error:
        if "Message too deep" in str(error):
            return
        raise RuntimeError("The protobuf runtime failed its depth-limit check") from error
    raise RuntimeError("The protobuf runtime still bypasses the Any depth limit")


if __name__ == "__main__":
    main()
