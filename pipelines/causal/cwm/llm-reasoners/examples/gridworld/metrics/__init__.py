"""
Modular trustworthiness metrics for GridWorld causal-variable rollouts.

Add a new metric by:
  1. Implementing ``TrajectoryMetric`` or ``SequenceMetric``
  2. Registering it in ``REGISTRY`` below
  3. Passing ``--metrics <name>`` to ``causal_inference_experiments.py``

Trajectory metrics (HSD / nDTW / Hamming) score continuous vs categorical packs.
Sequence metrics (rule_consistency) score the full predicted causal sequence.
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


def build_metrics(names: List[str], config: dict = None):
    metrics = []
    for name in names:
        key = name.strip().lower()
        if key in ('', 'none', 'n_step', 'n-step'):
            continue
        if key not in REGISTRY:
            raise ValueError(
                f"Unknown metric '{name}'. Available: {sorted(REGISTRY)} "
                f"(plus built-in n_step accuracy)."
            )
        cls = REGISTRY[key]
        if key == 'rule_consistency' and config is not None:
            metrics.append(cls(config=config))
        else:
            metrics.append(cls())
    return metrics


def split_metrics(metrics):
    """Partition into trajectory (HSD/nDTW/Hamming) vs sequence (rule_consistency) metrics."""
    traj, seq = [], []
    for m in metrics:
        if isinstance(m, SequenceMetric):
            seq.append(m)
        else:
            traj.append(m)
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
