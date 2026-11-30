"""Metric interfaces for GridWorld trustworthiness scores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class MetricResult:
    """Scores for one sample and one variable group (continuous or categorical)."""
    metric_name: str
    group: str  # 'continuous' | 'categorical'
    # Primary EWMBench-style quantities (higher score = better when reciprocal).
    distance: float
    score: float
    selected_entity: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    def as_flat_dict(self) -> Dict[str, Any]:
        prefix = f'{self.metric_name}_{self.group}'
        out = {
            f'{prefix}_distance': self.distance,
            f'{prefix}_score': self.score,
            f'{prefix}_selected_entity': self.selected_entity,
        }
        for k, v in self.extras.items():
            out[f'{prefix}_{k}'] = v
        return out


class TrajectoryMetric(ABC):
    """Score predicted vs GT entity trajectories within one variable group."""

    name: str

    @abstractmethod
    def score(
        self,
        pred_trajs: List,  # list[(T, D)]
        gt_trajs: List,
        entity_names: List[str],
        group: str,
    ) -> MetricResult:
        ...


class SequenceMetric(ABC):
    """
    Score a full predicted causal sequence (T, C) — used for rule consistency
    and similar metrics that are not EWMBench trajectory distances.
    """

    name: str

    @abstractmethod
    def score_causal_sequence(
        self,
        pred_causals,  # (T, C)
        keys: Sequence[str],
        **kwargs,
    ) -> Dict[str, Any]:
        """Return a flat dict of columns to merge into the per-sample CSV row."""
        ...
