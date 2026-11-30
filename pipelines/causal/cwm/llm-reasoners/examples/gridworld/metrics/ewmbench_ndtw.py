"""
EWMBench NDTW core, ported from the official implementation.

Source (verbatim math):
  AgibotTech/EWMBench  →  EWMBench/trajectory_consistency.py
  functions: ``dtw_distance``, ``NDTW``, ``farthest_distance``
  paper: Hu et al., "EWMBench: Evaluating Scene, Motion, and Semantic Quality
         in Embodied World Models", arXiv:2505.09694

Paper definition (Eq. 4 in EWMBench):
  NDTW_score = 1 / NDTW(G, P)

Official code realizes NDTW(G, P) as:
  fastdtw(G, P, dist=euclidean).distance / len(warping_path)

Setup-specific trajectory construction lives in ``trajectories.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import euclidean
from scipy.spatial import ConvexHull

try:
    from fastdtw import fastdtw
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "fastdtw is required for EWMBench-compatible nDTW. "
        "Install with: pip install fastdtw"
    ) from exc


# ---------------------------------------------------------------------------
# Verbatim ports from EWMBench/trajectory_consistency.py
# (whitespace / typing only; math unchanged)
# ---------------------------------------------------------------------------

def farthest_distance(points):
    """EWMBench ``farthest_distance`` (used to pick which entity trajectory to score)."""
    if len(points) < 2:
        return 0.0

    hull = ConvexHull(points)
    hull_points = points[hull.vertices]

    def rotating_calipers(vertices):
        n = len(vertices)
        max_dist = 0.0
        k = 1
        pts = np.vstack([vertices, vertices[0]])

        for i in range(n):
            j = (i + 1) % n

            while True:
                next_k = (k + 1) % n

                cross = (pts[j, 0] - pts[i, 0]) * (pts[next_k, 1] - pts[k, 1]) - \
                        (pts[j, 1] - pts[i, 1]) * (pts[next_k, 0] - pts[k, 0])
                if cross < 0:
                    k = next_k
                else:
                    break

            max_dist = max(max_dist,
                           np.linalg.norm(pts[i] - pts[k]),
                           np.linalg.norm(pts[i] - pts[next_k]))
        return max_dist

    return rotating_calipers(hull_points)


def dtw_distance(traj1, traj2):
    """EWMBench ``dtw_distance``: fastdtw + Euclidean local cost."""
    distance, dpath = fastdtw(np.array(traj1), np.array(traj2), dist=euclidean)
    return distance, dpath


def NDTW(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs, max_distance_index):
    """
    EWMBench ``NDTW``.

    traj_pred / traj_gt: arrays with shape (T, K, D) where D is usually 2.
    Returns the reciprocal score 1 / (DTW / len(path)). Higher is better.
    """
    if invaild_pred_trajs[max_distance_index]:
        ds = 0.0
    else:
        di, pi = dtw_distance(
            traj_pred[:, max_distance_index],
            traj_gt[:, max_distance_index],
        )
        di = di / len(pi)
        # EWMBench writes ``ds = 1/di`` with no guard. Perfect alignment
        # (di==0) is undefined there; we map it to +inf (equivalent to their
        # later clamp-to-1 after ndtw_max scaling on a huge score).
        ds = float('inf') if di == 0 else (1 / di)
    return ds


# EWMBench dataset-specific constants used only when
# ``apply_ewmbench_dataset_normalization=True`` (NOT recommended for GridWorld).
EWMBENCH_NDTW_MAX = 50.202


def apply_ewmbench_ndtw_normalization(ndtw_score: float) -> float:
    """
    EWMBench ``eval_traj`` post-processing for nDTW only.

    WARNING: ``ndtw_max = 50.202`` was fit on EWMBench robot trajectories.
    Applying it to GridWorld causal coordinates mixes unrelated scales.
    Default experiment path leaves this OFF and reports the raw reciprocal score.
    """
    ndtw_max = EWMBENCH_NDTW_MAX
    min_v = 0.0
    if ndtw_score > ndtw_max:
        return 1.0
    return (ndtw_score - min_v) / (ndtw_max - min_v)


# ---------------------------------------------------------------------------
# Thin wrappers that expose intermediate quantities without changing the math
# ---------------------------------------------------------------------------

def ndtw_core(traj_pred: np.ndarray, traj_gt: np.ndarray) -> dict:
    """
    Run the EWMBench NDTW formula on a single pair of trajectories.

    Parameters
    ----------
    traj_pred, traj_gt : (T, D) arrays
        Same entity, predicted vs ground truth. D may be 1 or 2.

    Returns
    -------
    dict with:
      ndtw_distance  – NDTW(G,P) = fastdtw_dist / len(path)   (lower better)
      ndtw_score     – 1 / NDTW(G,P)                          (higher better)
      path_length    – len(warping path)
      fastdtw_distance – unnormalized fastdtw cost
    """
    traj_pred = np.asarray(traj_pred, dtype=np.float64)
    traj_gt = np.asarray(traj_gt, dtype=np.float64)
    if traj_pred.ndim == 1:
        traj_pred = traj_pred.reshape(-1, 1)
    if traj_gt.ndim == 1:
        traj_gt = traj_gt.reshape(-1, 1)

    fastdtw_dist, path = dtw_distance(traj_pred, traj_gt)
    path_length = len(path)
    ndtw_distance = fastdtw_dist / path_length

    # EWMBench writes ``ds = 1/di`` with no epsilon. Perfect alignment → +inf;
    # their later clamp to [0,1] via ndtw_max turns that into 1.0.
    if ndtw_distance == 0.0:
        ndtw_score = float('inf')
    else:
        ndtw_score = 1.0 / ndtw_distance

    return {
        'ndtw_distance': float(ndtw_distance),
        'ndtw_score': float(ndtw_score),
        'path_length': int(path_length),
        'fastdtw_distance': float(fastdtw_dist),
    }


def trajectory_extent(points: np.ndarray) -> float:
    """
    Spatial extent used to pick which entity trajectory to score
    (EWMBench HAUSDORFF → max_distance_index).

    - 2D with a usable ConvexHull: identical to EWMBench ``farthest_distance``.
    - Degenerate 2D / 1D: peak-to-peak diameter fallback (documented adaptation).
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if len(points) < 2:
        return 0.0
    if points.shape[1] == 1:
        return float(np.ptp(points[:, 0]))

    # EWMBench path when ConvexHull is well-defined.
    try:
        if len(np.unique(points, axis=0)) >= 3:
            return float(farthest_distance(points))
    except Exception:
        pass

    # Fallback: maximum pairwise Euclidean distance (same quantity ConvexHull
    # diameter estimates, but defined for collinear / near-duplicate sets).
    max_dist = 0.0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            max_dist = max(max_dist, float(np.linalg.norm(points[i] - points[j])))
    return max_dist


def select_max_extent_index(traj_gt_list) -> int:
    """
    EWMBench entity selection: among K GT trajectories, pick the one with
    largest spatial extent (``max_distance_index`` in ``HAUSDORFF`` / ``NDTW``).
    """
    extents = [trajectory_extent(t) for t in traj_gt_list]
    return int(np.argmax(extents))


def ndtw_ewmbench_style(traj_pred_list, traj_gt_list, invalid_pred=None) -> dict:
    """
    Multi-entity wrapper matching EWMBench's selection + NDTW call pattern.

    traj_*_list: list of length K, each entry an array (T, D_k).
    Invalid flags default to all-valid (our causal rollouts have no detector holes).
    """
    k = len(traj_gt_list)
    assert len(traj_pred_list) == k
    if invalid_pred is None:
        invalid_pred = [False] * k

    max_idx = select_max_extent_index(traj_gt_list)
    if invalid_pred[max_idx]:
        return {
            'selected_entity_index': max_idx,
            'ndtw_distance': float('nan'),
            'ndtw_score': 0.0,
            'path_length': 0,
            'fastdtw_distance': float('nan'),
        }

    core = ndtw_core(traj_pred_list[max_idx], traj_gt_list[max_idx])
    core['selected_entity_index'] = max_idx
    return core
