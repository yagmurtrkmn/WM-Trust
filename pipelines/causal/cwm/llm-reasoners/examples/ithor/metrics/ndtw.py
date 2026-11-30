"""
EWMBench nDTW metric for iTHOR causal trajectories.

Reuses the existing GridWorld port of EWMBench ``dtw_distance`` / NDTW math
(``examples/gridworld/metrics/ewmbench_ndtw.py``). Only the TrajectoryMetric wrapper and
continuous/categorical grouping are iTHOR-specific.

Requires: ``pip install fastdtw``
"""

from __future__ import annotations

import os
import sys
from typing import List

from .base import MetricResult, TrajectoryMetric
from .hsd import select_max_extent_index
from .trajectories import (
    TRAJECTORY_COORD_SCALE,
    scale_trajectories_for_distance_metrics,
)

# Import shared EWMBench nDTW core (do not reimplement).
_GW_METRICS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'gridworld', 'metrics')
)
if _GW_METRICS_DIR not in sys.path:
    sys.path.insert(0, _GW_METRICS_DIR)

from ewmbench_ndtw import ndtw_core  # noqa: E402


class NormalizedDTWMetric(TrajectoryMetric):
    name = 'ndtw'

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
