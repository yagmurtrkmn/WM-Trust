"""
EWMBench nDTW metric wrapper for GridWorld causal trajectories.

Requires: ``pip install fastdtw``
"""

from __future__ import annotations

from typing import List

from .base import MetricResult, TrajectoryMetric
from .ewmbench_ndtw import ndtw_core, select_max_extent_index
from .trajectories import (
    TRAJECTORY_COORD_SCALE,
    filter_obstacle_entities,
    scale_trajectories_for_distance_metrics,
)


class NormalizedDTWMetric(TrajectoryMetric):
    name = 'ndtw'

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
        core = ndtw_core(pred_trajs[idx], gt_trajs[idx])
        selected = entity_names[idx] if entity_names else str(idx)

        extras = {
            'n_entities': len(gt_trajs),
            'path_length': core['path_length'],
            'fastdtw_distance': core['fastdtw_distance'],
        }
        if group == 'continuous':
            extras['coord_scale'] = TRAJECTORY_COORD_SCALE

        return MetricResult(
            metric_name=self.name,
            group=group,
            distance=core['ndtw_distance'],
            score=core['ndtw_score'],
            selected_entity=selected,
            extras=extras,
        )
