"""
Modular trustworthiness metrics for iTHOR causal-variable rollouts.

Add a new metric by:
  1. Implementing ``TrajectoryMetric`` or ``SequenceMetric``
  2. Registering it in ``REGISTRY`` below
  3. Passing ``--metrics <name>`` to ``causal_inference_experiments.py``

Trajectory metrics (HSD / nDTW / Hamming) score continuous vs categorical packs.
Sequence metrics (rule_consistency) score the predicted causal sequence
together with the logged actions.
"""

from __future__ import annotations

from typing import Dict, List, Type, Union

from .base import MetricResult, SequenceMetric, TrajectoryMetric
from .hsd import HausdorffMetric
from .ndtw import NormalizedDTWMetric
from .rule_consistency import RuleConsistencyMetric
from .hamming import CategoricalHammingMetric

REGISTRY: Dict[str, Type[Union[TrajectoryMetric, SequenceMetric]]] = {
    'hsd': HausdorffMetric,
    'ndtw': NormalizedDTWMetric,
    'rule_consistency': RuleConsistencyMetric,
    'hamming': CategoricalHammingMetric,
}


def build_metrics(names: List[str]) -> List[Union[TrajectoryMetric, SequenceMetric]]:
    metrics = []
    for name in names:
        key = name.strip().lower()
        if key in ('', 'none', 'n_step', 'n-step'):
            # n-step accuracy stays in the experiment harness, not here.
            continue
        if key not in REGISTRY:
            raise ValueError(
                f"Unknown metric '{name}'. Available: {sorted(REGISTRY)} "
                f"(plus built-in n_step accuracy)."
            )
        metrics.append(REGISTRY[key]())
    return metrics


def split_metrics(metrics):
    """Partition into trajectory (HSD/nDTW/Hamming) vs sequence (rule_consistency) metrics."""
    traj, seq = [], []
    for metric in metrics:
        if isinstance(metric, SequenceMetric):
            seq.append(metric)
        else:
            traj.append(metric)
    return traj, seq


__all__ = [
    'REGISTRY',
    'MetricResult',
    'TrajectoryMetric',
    'SequenceMetric',
    'build_metrics',
    'split_metrics',
    'HausdorffMetric',
    'NormalizedDTWMetric',
    'RuleConsistencyMetric',
    'CategoricalHammingMetric',
]
