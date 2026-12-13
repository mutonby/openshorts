"""Every module the pipeline runs binds every name it reads, and nothing but
``mediapipe_compat`` touches ``mp.solutions``.

``main.py`` cannot be imported here (no scenedetect, cv2, mediapipe in CI), so
its import-time crashes are invisible to the rest of the suite. A merge once
brought back ``mp.solutions.face_detection`` without the ``mp`` it needs: the
module raised NameError on import and every job failed with a bare exit code.
This reads the source instead of importing it.
"""
import ast
import builtins
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULES = sorted(p for p in ROOT.glob("*.py"))


def _unbound(tree):
    bound = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return sorted(used - bound)


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_every_name_read_is_bound(path):
    assert _unbound(ast.parse(path.read_text(encoding="utf-8"))) == []


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_only_the_compat_layer_touches_mp_solutions(path):
    if path.name == "mediapipe_compat.py":
        return
    assert "mp.solutions" not in path.read_text(encoding="utf-8")
