"""JSON files as every script of the project writes them: ``json.dumps(...) + "\\n"``."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any


def read_json(path: str | os.PathLike) -> Any:
    """Parse a JSON file."""
    return json.loads(Path(path).read_text())


def write_json(
    path: str | os.PathLike, obj: Any, indent: int | None = 2, default: Callable[[Any], Any] | None = None
) -> Path:
    """Write ``json.dumps(obj, indent=indent, default=default) + "\\n"``; returns the path.

    The old scripts differ only in ``indent`` (1, 2 or None) and ``default`` (None or ``float``);
    pass the one the original used to keep files byte-identical. The parent folder is created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=indent, default=default) + "\n")
    return path
