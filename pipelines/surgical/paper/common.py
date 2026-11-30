"""Where the paper builders read results and write what they build.

Result files are read from a root laid out as ``<root>/<run name>/<path inside the run folder>``, the
layout of both the repository's ``results/`` folder (the default) and ``$SURGWM_RUNS``, e.g.
``<root>/tierA/tierA_results_paper28.json`` or ``<root>/robustness/defence/defence_sweep.json``.
Built tables and figures go to ``$SURGWM_RUNS/paper/...`` unless ``--out`` says otherwise; nothing is
written into the repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from surgwm import paths

RESULTS = paths.repo_root() / "results"


def add_root(ap: argparse.ArgumentParser) -> None:
    """Add ``--root``: the folder the result files are read from."""
    ap.add_argument(
        "--root", type=Path, default=RESULTS,
        help="result files, laid out as <root>/<run>/<file> (default: the repository's results/; "
        "pass $SURGWM_RUNS to read the live run folders)",
    )  # fmt: skip


def add_out(ap: argparse.ArgumentParser, *parts: str) -> None:
    """Add ``--out``: where built files go (default ``$SURGWM_RUNS/paper/<parts>``)."""
    ap.add_argument(
        "--out", type=Path, default=None,
        help=f"output folder (default: $SURGWM_RUNS/{'/'.join(('paper',) + parts)})",
    )  # fmt: skip


def out_dir(out: Path | None, *parts: str) -> Path:
    """The output folder: ``out`` if given, else ``paths.runs("paper", *parts)``; created."""
    d = Path(out) if out is not None else paths.runs("paper", *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
