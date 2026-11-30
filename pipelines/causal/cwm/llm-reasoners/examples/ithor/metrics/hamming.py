"""
Categorical Hamming Metric for causal-variable trajectories in iTHOR.

Scores all categorical variables simultaneously across all timesteps:
- hamming_distance: fraction of mismatches across (K variables x T steps) in [0.0, 1.0] (lower is better, 0.0 is perfect)
- hamming_score: 1.0 - hamming_distance = exact match accuracy in [0.0, 1.0] (higher is better, 1.0 is perfect)

Unlike EWMBench HSD/nDTW which selects a single entity via max_extent,
this metric evaluates the entire categorical state vector (doors, switches, held states, cooked, broken)
simultaneously and preserves strict step-by-step temporal alignment.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import MetricResult, TrajectoryMetric


def categorical_hamming_core(
    pred_trajs: List[np.ndarray],
    gt_trajs: List[np.ndarray],
    entity_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute Normalized Hamming Distance and Categorical Match Accuracy (1 - Hamming Distance)
    across all K entities and all T timesteps simultaneously.

    Returns:
        hamming_distance: mismatches / total_elements in [0.0, 1.0] (lower better)
        hamming_score: 1.0 - hamming_distance = matches / total_elements in [0.0, 1.0] (higher better)
        matches: int
        mismatches: int
        total_elements: int (K * T)
        per_entity: dict mapping entity_name -> {'accuracy': float, 'matches': int, 'total': int}
    """
    if not gt_trajs or len(gt_trajs) == 0:
        return {
            'hamming_distance': float('nan'),
            'hamming_score': float('nan'),
            'matches': 0,
            'mismatches': 0,
            'total_elements': 0,
            'per_entity': {},
        }

    total_elements = 0
    matches = 0
    per_entity = {}

    names = entity_names if entity_names else [str(i) for i in range(len(gt_trajs))]

    for name, p_arr, g_arr in zip(names, pred_trajs, gt_trajs):
        p = np.asarray(p_arr, dtype=np.float64).reshape(-1)
        g = np.asarray(g_arr, dtype=np.float64).reshape(-1)

        # Match condition: round to nearest discrete integer category (handles 0/1 or float outputs)
        ent_matches = int(np.sum(np.round(p) == np.round(g)))
        ent_total = int(len(g))

        matches += ent_matches
        total_elements += ent_total

        per_entity[name] = {
            'accuracy': float(ent_matches / ent_total) if ent_total > 0 else float('nan'),
            'matches': ent_matches,
            'total': ent_total,
        }

    if total_elements == 0:
        return {
            'hamming_distance': float('nan'),
            'hamming_score': float('nan'),
            'matches': 0,
            'mismatches': 0,
            'total_elements': 0,
            'per_entity': per_entity,
        }

    mismatches = total_elements - matches
    distance = float(mismatches / total_elements)
    score = float(1.0 - distance)

    return {
        'hamming_distance': distance,
        'hamming_score': score,
        'matches': matches,
        'mismatches': mismatches,
        'total_elements': total_elements,
        'per_entity': per_entity,
    }


class CategoricalHammingMetric(TrajectoryMetric):
    name = 'hamming'

    def score(
        self,
        pred_trajs: List,
        gt_trajs: List,
        entity_names: List[str],
        group: str,
    ) -> MetricResult:
        if not gt_trajs:
            return MetricResult(
                metric_name=self.name,
                group=group,
                distance=float('nan'),
                score=float('nan'),
                selected_entity=None,
                extras={'note': 'no_trajectories_in_group'},
            )

        if group == 'continuous':
            # Hamming distance (discrete equality) does not apply to continuous coordinates.
            return MetricResult(
                metric_name=self.name,
                group=group,
                distance=float('nan'),
                score=float('nan'),
                selected_entity='all',
                extras={'note': 'hamming_only_defined_for_categorical'},
            )

        core = categorical_hamming_core(pred_trajs, gt_trajs, entity_names)

        return MetricResult(
            metric_name=self.name,
            group=group,
            distance=core['hamming_distance'],
            score=core['hamming_score'],  # 1 - hamming distance
            selected_entity='all',
            extras={
                'n_entities': len(gt_trajs),
                'total_elements': core['total_elements'],
                'matches': core['matches'],
                'mismatches': core['mismatches'],
                'accuracy': core['hamming_score'],
            },
        )

