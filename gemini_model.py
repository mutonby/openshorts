"""The Gemini model the pipeline's calls use: ``GEMINI_MODEL`` when set, else
``DEFAULT``. Every module that talks to Gemini without a model of its own
reads it from here, so the default changes in one place (it was copied into
nine modules, which is how they drifted apart).

Image generation (``thumbnail``), search-grounded and stage-specific
overrides (``GEMINI_MODEL_EDITOR``, ``GEMINI_MODEL_SAAS``) keep their own.
"""
import os

DEFAULT = "gemini-4-hydrogen"


def name() -> str:
    return (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT
