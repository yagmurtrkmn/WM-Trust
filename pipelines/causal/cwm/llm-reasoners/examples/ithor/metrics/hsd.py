"""
EWMBench Symmetric Hausdorff Distance (HSD) for causal trajectories.

Source (distance math):
  AgibotTech/EWMBench → EWMBench/trajectory_consistency.py
  ``hausdorff_distance``, and the reciprocal score used in ``HAUSDORFF``
  paper: Hu et al., arXiv:2505.09694

EWMBench:
  hi = max( directed_hausdorff(P,G), directed_hausdorff(G,P) )
  score = 1 / hi
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.spatial.distance import directed_hausdorff

from .base import MetricResult, TrajectoryMetric
from .trajectories import (
    TRAJECTORY_COORD_SCALE,
    scale_trajectories_for_distance_metrics,
)


def hausdorff_distance(traj1, traj2):
    """Verbatim EWMBench ``hausdorff_distance`` (symmetric Hausdorff)."""
    traj1 = np.array(traj1)
    traj2 = np.array(traj2)
    d1 = directed_hausdorff(traj1, traj2)[0]
    d2 = directed_hausdorff(traj2, traj1)[0]
    return max(d1, d2)


def trajectory_extent(points: np.ndarray) -> float:
    """
    Spatial extent for EWMBench-style max-extent entity selection.

    - D >= 2 with enough unique points: max pairwise Euclidean distance
      (robust stand-in for ConvexHull diameter on short / near-collinear paths)
    - D == 1: peak-to-peak range
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if len(points) < 2:
        return 0.0
    if points.shape[1] == 1:
        return float(np.ptp(points[:, 0]))
    max_dist = 0.0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            max_dist = max(max_dist, float(np.linalg.norm(points[i] - points[j])))
    return max_dist


def select_max_extent_index(traj_gt_list: List[np.ndarray]) -> int:
    extents = [trajectory_extent(t) for t in traj_gt_list]
    return int(np.argmax(extents))


def hsd_core(traj_pred: np.ndarray, traj_gt: np.ndarray) -> dict:
    """
    Single-pair HSD.

    Returns
    -------
    hsd_distance : symmetric Hausdorff distance (lower better)
    hsd_score    : 1 / distance (higher better); +inf if distance == 0
    """
    traj_pred = np.asarray(traj_pred, dtype=np.float64)
    traj_gt = np.asarray(traj_gt, dtype=np.float64)
    if traj_pred.ndim == 1:
        traj_pred = traj_pred.reshape(-1, 1)
    if traj_gt.ndim == 1:
        traj_gt = traj_gt.reshape(-1, 1)

    hi = float(hausdorff_distance(traj_pred, traj_gt))
    if hi == 0.0:
        score = float('inf')
    else:
        score = 1.0 / hi
    return {'hsd_distance': hi, 'hsd_score': score}


class HausdorffMetric(TrajectoryMetric):
    name = 'hsd'

    def score(
        self,
        pred_trajs: List,
        gt_trajs: List,
        entity_names: List[str],
        group: str,
    ) -> MetricResult:
        pred_trajs, gt_trajs = scale_trajectories_for_distance_metrics(
            pred_trajs, gt_trajs, group
        )

        if not gt_trajs:
            return MetricResult(
                metric_name=self.name,
                group=group,
                distance=float('nan'),
                score=float('nan'),
                selected_entity=None,
                extras={'note': 'no_trajectories_in_group'},
            )

        idx = select_max_extent_index(gt_trajs)
        core = hsd_core(pred_trajs[idx], gt_trajs[idx])
        selected = entity_names[idx] if entity_names else str(idx)

        # Per-entity diagnostics (not part of EWMBench aggregate).
        per_entity = {}
        for name, p, g in zip(entity_names, pred_trajs, gt_trajs):
            per_entity[name] = hsd_core(p, g)

        extras = {'n_entities': len(gt_trajs)}
        if group == 'continuous':
            extras['coord_scale'] = TRAJECTORY_COORD_SCALE

        return MetricResult(
            metric_name=self.name,
            group=group,
            distance=core['hsd_distance'],
            score=core['hsd_score'],
            selected_entity=selected,
            extras=extras,
        )
