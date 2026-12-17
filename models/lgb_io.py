"""Save / load the Stage-2 LightGBM text model safely across platforms.

LightGBM's text model stores `tree_sizes=` (byte length of every tree) and seeks by
those offsets while loading. If the file's line endings change after saving (Windows
git checkout with core.autocrlf, an editor or an upload converting LF -> CRLF), every
offset is off and loading fails with

    [LightGBM] [Fatal] Model format error, expect a tree here.

which aborts the whole Python process (it cannot be caught with try/except).

So: always write the model with LF line endings, and on load normalise line endings
and check the text is a complete model before handing it to LightGBM.
"""
from __future__ import annotations

from pathlib import Path

HEADER = "tree"
FOOTER = "end of trees"


def save_booster(booster, path) -> Path:
    """Write a LightGBM Booster (or sklearn wrapper) as a text model with LF endings."""
    booster = getattr(booster, "booster_", booster)
    text = booster.model_to_string().replace("\r\n", "\n").replace("\r", "\n")
    path = Path(path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def read_model_text(path) -> str:
    """Model text with LF line endings; ValueError if it is not a complete LightGBM model."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if not text.lstrip().startswith(HEADER) or FOOTER not in text:
        head = text[:60].strip().splitlines()[0] if text.strip() else "(empty file)"
        raise ValueError(f"{path} is not a complete LightGBM text model (starts with {head!r}); "
                         "re-export it with `python -m models.serve_export`")
    return text


def load_booster(path):
    """Load a LightGBM text model, tolerant of CRLF line endings."""
    import lightgbm as lgb
    return lgb.Booster(model_str=read_model_text(path))
