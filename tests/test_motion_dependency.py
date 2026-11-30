"""score_motion.py imports dynamic_degree from compute_vbench.py, copied verbatim from the surgical study. This pins
that function and the module's imports as the driving MR scorer used them, so any change to the copy shows here."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "pipelines" / "driving" / "evaluation" / "compute_vbench.py"
FROZEN_IMPORTS = ['from __future__ import annotations', 'import argparse', 'import json', 'from pathlib import Path', 'import numpy as np', 'import torch', 'from video_utils import read_video']
FROZEN = 'def dynamic_degree(v: np.ndarray) -> float:\n    """VBench uses RAFT; Farneback magnitude is the same quantity and is what the\n    rest of this project already uses, so results stay comparable across reports."""\n    import cv2\n    g = [cv2.cvtColor(cv2.resize(f, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2GRAY) for f in v]\n    mags = []\n    for a, b in zip(g[:-1], g[1:]):\n        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)\n        mags.append(float(np.linalg.norm(fl, axis=2).mean() / 0.5))\n    return float(np.mean(mags)) if mags else float("nan")'


def _logic(fn):
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant):
        fn.body = fn.body[1:]                      # the docstring may change, the computation may not
    return ast.dump(fn)


def test_dynamic_degree_is_the_one_motion_scoring_used():
    src = MODULE.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dynamic_degree")
    assert _logic(fn) == _logic(ast.parse(FROZEN).body[0])


def test_compute_vbench_imports_unchanged():
    src = MODULE.read_text(encoding="utf-8")
    got = [ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert got == FROZEN_IMPORTS
    assert (MODULE.parent / "video_utils.py").exists()
