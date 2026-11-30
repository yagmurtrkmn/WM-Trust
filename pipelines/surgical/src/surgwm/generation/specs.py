"""Inference spec files for Cosmos-H-Surgical's ``examples/inference.py``.

A spec is three files with one stem in one folder: ``<stem>.png`` (the conditioning frame),
``<stem>.txt`` (the prompt) and ``<stem>.json``::

    {
        "inference_type": "image2world",
        "name": "<stem>",
        "input_path": "<stem>.png",
        "prompt_path": "<stem>.txt"
    }

(json.dumps with indent 4 and a trailing newline). Paths inside are relative to the json.

Prompt files: every script writes the prompt with a trailing newline (``prompt + "\\n"``), except
tier A, which copies round 4's prompt file text as it is (it already ends in a newline). Pass
``newline=False`` for text that already carries it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

INFERENCE_TYPE = "image2world"


def spec_dict(stem: str, inference_type: str = INFERENCE_TYPE) -> dict:
    """The json content of a spec."""
    return {"inference_type": inference_type, "name": stem,
            "input_path": f"{stem}.png", "prompt_path": f"{stem}.txt"}  # fmt: skip


def spec_files(spec_dir: str | os.PathLike, stem: str) -> tuple[Path, Path, Path]:
    """(png, txt, json) paths of a spec."""
    d = Path(spec_dir)
    return d / f"{stem}.png", d / f"{stem}.txt", d / f"{stem}.json"


def write_spec_json(spec_dir: str | os.PathLike, stem: str, inference_type: str = INFERENCE_TYPE) -> Path:
    """Write ``<stem>.json`` only (for specs whose prompt file is copied, e.g. smoothing_gen)."""
    p = Path(spec_dir) / f"{stem}.json"
    p.write_text(json.dumps(spec_dict(stem, inference_type), indent=4) + "\n")
    return p


def write_prompt(spec_dir: str | os.PathLike, stem: str, prompt: str, newline: bool = True) -> Path:
    """Write ``<stem>.txt``: the prompt, plus a trailing newline unless ``newline=False``."""
    p = Path(spec_dir) / f"{stem}.txt"
    p.write_text(prompt + "\n" if newline else prompt)
    return p


def write_spec(
    spec_dir: str | os.PathLike,
    stem: str,
    prompt: str,
    newline: bool = True,
    inference_type: str = INFERENCE_TYPE,
) -> Path:
    """Write ``<stem>.txt`` and ``<stem>.json`` (the PNG is the caller's); returns the json path."""
    write_prompt(spec_dir, stem, prompt, newline)
    return write_spec_json(spec_dir, stem, inference_type)
