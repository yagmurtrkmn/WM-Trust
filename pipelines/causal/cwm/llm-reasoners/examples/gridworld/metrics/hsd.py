"""
EWMBench Symmetric Hausdorff Distance (HSD) for GridWorld causal trajectories.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.spatial.distance import directed_hausdorff

from .base import MetricResult, TrajectoryMetric
from .ewmbench_ndtw import select_max_extent_index
from .trajectories import (
    TRAJECTORY_COORD_SCALE,
    filter_obstacle_entities,
    scale_trajectories_for_distance_metrics,
)


def hausdorff_distance(traj1, traj2):
    """Verbatim EWMBench ``hausdorff_distance`` (symmetric Hausdorff)."""
    traj1 = np.array(traj1)
    traj2 = np.array(traj2)
    d1 = directed_hausdorff(traj1, traj2)[0]
    d2 = directed_hausdorff(traj2, traj1)[0]
    return max(d1, d2)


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
        # GridWorld: never select/score the obstacle (matches n-step ignore_obstacles).
        entity_names, pred_trajs, gt_trajs = filter_obstacle_entities(
            entity_names, pred_trajs, gt_trajs
        )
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
