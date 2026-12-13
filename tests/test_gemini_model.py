import importlib

import gemini_model


def test_default_is_hydrogen(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert gemini_model.name() == "gemini-4-hydrogen"


def test_env_overrides_and_blank_falls_back(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", " gemini-3.5-flash-lite ")
    assert gemini_model.name() == "gemini-3.5-flash-lite"
    monkeypatch.setenv("GEMINI_MODEL", "  ")
    assert gemini_model.name() == "gemini-4-hydrogen"


def test_hydrogen_has_a_price_so_spend_is_counted():
    clip_selection = importlib.import_module("clip_selection")
    assert gemini_model.DEFAULT in clip_selection.MODEL_PRICES


def test_no_pipeline_module_hardcodes_its_own_default():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    for name in ("burned_subtitles", "editor", "hook_grounding", "layout_picker",
                 "main", "pro_mode", "saasshorts", "screencast_layout"):
        src = (root / f"{name}.py").read_text()
        assert "gemini_model.name()" in src, name
        assert "'gemini-3.5-flash-lite'" not in src and '"gemini-3.5-flash-lite"' not in src, name
