"""Motion: Farneback optical flow, camera / object split, Motion Ratio, flicker, sharpness.

Flow is always ``cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)`` on greyscale
frames (``cv2.COLOR_RGB2GRAY``), magnitude = per-pixel L2 norm averaged over the frame. The old
scripts differ in three ways, each a parameter here:

  scale    None: full resolution (analyze_stage3, analyze_natural, analyze_stage5);
           0.5: ``cv2.resize(f, None, fx=0.5, fy=0.5)`` first (default INTER_LINEAR; all others)
  rescale  divide by ``scale`` to express px/frame at native resolution (compute_flow,
           compute_vbench, analyze_stage2, score_clean, score_tierA, score_errprop); False keeps
           half-resolution px (compile_paper_table)
  mean_dtype  the clip mean of the per-pair values in float64 (per-pair values were Python floats)
           or float32 (np.float32 values were averaged: compile_paper_table, analyze_natural,
           analyze_stage5); last-bit differences only

``flow_stats`` is score_clean's decomposition (half resolution, rescaled, the field divided by 0.5
before the norm, which is exact): camera = norm of the median flow vector, object = mean norm of
the flow minus that vector.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor

import cv2
import numpy as np

FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
FLOW_SCALE = 0.5


def grey(v: Sequence[np.ndarray], scale: float | None = FLOW_SCALE) -> list[np.ndarray]:
    """Greyscale frames, resized by ``scale`` first unless it is None."""
    if scale is None:
        return [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in v]
    return [cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale), cv2.COLOR_RGB2GRAY) for f in v]


def farneback(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dense flow (H, W, 2) float32 from grey frame ``a`` to ``b``."""
    return cv2.calcOpticalFlowFarneback(a, b, None, **FARNEBACK)


def flow_curve(
    v: Sequence[np.ndarray], scale: float | None = FLOW_SCALE, rescale: bool = True
) -> list[float]:
    """Mean flow magnitude of each consecutive frame pair (length T-1)."""
    g = grey(v, scale)
    div = scale if (rescale and scale is not None) else None
    out = []
    for a, b in zip(g[:-1], g[1:], strict=True):
        m = np.linalg.norm(farneback(a, b), axis=-1).mean()
        out.append(float(m / div) if div is not None else float(m))
    return out


def flow_mean(
    v: Sequence[np.ndarray], scale: float | None = FLOW_SCALE, rescale: bool = True, mean_dtype=np.float64
) -> float:
    """Clip mean of ``flow_curve``; NaN for fewer than two frames (compute_vbench.dynamic_degree,
    analyze_stage2/3/5.flow_mag, analyze_natural.flow_mag, compile_paper_table.flow_mag)."""
    c = flow_curve(v, scale, rescale)
    if not c:
        return float("nan")
    return float(np.asarray(c, dtype=mean_dtype).mean())


def _flow_pair(pair: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float]:
    a, b = pair
    f = farneback(a, b) / FLOW_SCALE
    cam = np.median(f.reshape(-1, 2), axis=0)
    return (float(np.linalg.norm(f, axis=-1).mean()), float(np.linalg.norm(cam)),
            float(np.linalg.norm(f - cam, axis=-1).mean()))  # fmt: skip


def flow_pairs(v: Sequence[np.ndarray], pool: Executor | None = None) -> np.ndarray:
    """(T-1, 3) per pair: total, camera and object flow, px/frame at native resolution."""
    g = grey(v, FLOW_SCALE)
    pairs = zip(g[:-1], g[1:], strict=True)
    rows = list(map(_flow_pair, pairs)) if pool is None else list(pool.map(_flow_pair, pairs, chunksize=4))
    return np.array(rows)


def flow_stats(v: Sequence[np.ndarray], pool: Executor | None = None) -> dict[str, float]:
    """Clip means of total, camera and object flow (score_clean / score_tierA / score_errprop)."""
    r = flow_pairs(v, pool)
    return dict(total=float(r[:, 0].mean()), camera=float(r[:, 1].mean()), object=float(r[:, 2].mean()))


def motion_ratio(gen_flow: Sequence[float], real_flow: Sequence[float]) -> float:
    """MR: total generated flow over total real flow, pooled over clips (sum / sum, not a mean of
    per-clip ratios)."""
    return float(np.sum(gen_flow) / np.sum(real_flow))


def motion_curve(v: np.ndarray) -> list[float]:
    """Mean absolute frame-to-frame change per pair on the [0, 1] scale (compute_fidelity), float32."""
    return list(np.abs(np.diff(v.astype(np.float32) / 255.0, axis=0)).mean(axis=(1, 2, 3)))


def flicker(v: np.ndarray) -> float:
    """VBench temporal flickering: mean absolute difference of consecutive frames, [0, 1] scale."""
    return float(np.abs(np.diff(v.astype(np.float32) / 255.0, axis=0)).mean())


def sharpness(v: Sequence[np.ndarray]) -> list[float]:
    """Laplacian variance of each greyscale frame (higher = more high-frequency detail)."""
    return [float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for f in v]
