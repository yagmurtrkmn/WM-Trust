"""
Build continuous vs categorical causal trajectories for iTHOR.

Input: (T, C) causal-variable sequences aligned with ``flattened_causals``.
Output: two independent trajectory packs scored by metrics separately.

Continuous: object centers grouped as (x, y, z) paths when available.
Categorical: each binary/state attribute as its own 1-D path over time.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Matches Egg_afaaaca3_center_x / Plate_..._center_z
_CENTER_RE = re.compile(
    r'^(?P<entity>.+)_center_(?P<axis>[xyz])$'
)

# Binary / discrete state attributes in iTHOR flattened_causals
_CATEGORICAL_SUFFIXES = (
    '_open',
    '_on',
    '_broken',
    '_cooked',
    '_pickedup',
)


def is_continuous_key(key: str) -> bool:
    return '_center_' in key


def is_categorical_key(key: str) -> bool:
    return any(key.endswith(suf) for suf in _CATEGORICAL_SUFFIXES)


def classify_keys(keys: Sequence[str]) -> Dict[str, List[int]]:
    continuous, categorical, other = [], [], []
    for i, key in enumerate(keys):
        if is_continuous_key(key):
            continuous.append(i)
        elif is_categorical_key(key):
            categorical.append(i)
        else:
            other.append(i)
    return {
        'continuous': continuous,
        'categorical': categorical,
        'other': other,
    }


def causals_list_to_array(causals) -> np.ndarray:
    if isinstance(causals, list):
        if len(causals) == 1 and isinstance(causals[0], list):
            causals = causals[0]
        return np.asarray([float(v) for v in causals], dtype=np.float64)
    return np.asarray(causals, dtype=np.float64).reshape(-1)


def _continuous_entity_groups(keys: Sequence[str]) -> Dict[str, Dict[str, int]]:
    groups: Dict[str, Dict[str, int]] = {}
    for idx, key in enumerate(keys):
        m = _CENTER_RE.match(key)
        if not m:
            continue
        entity = m.group('entity')
        axis = m.group('axis')
        groups.setdefault(entity, {})[axis] = idx
    return groups


def continuous_trajectories(
    causal_seq: np.ndarray,
    keys: Sequence[str],
) -> Tuple[List[str], List[np.ndarray]]:
    """
    Returns entity names and trajectories of shape (T, D) with D in {1,2,3}.
    Axis order is always x, then y, then z when present.
    """
    causal_seq = np.asarray(causal_seq, dtype=np.float64)
    groups = _continuous_entity_groups(keys)
    names = sorted(groups.keys())
    trajs = []
    for entity in names:
        axes = groups[entity]
        cols = [axes[a] for a in ('x', 'y', 'z') if a in axes]
        if not cols:
            continue
        trajs.append(causal_seq[:, cols])
    # Drop entities that somehow had no cols (should not happen)
    kept_names = []
    kept_trajs = []
    for name, traj in zip(names, trajs):
        kept_names.append(name)
        kept_trajs.append(traj)
    return kept_names, kept_trajs


def categorical_trajectories(
    causal_seq: np.ndarray,
    keys: Sequence[str],
) -> Tuple[List[str], List[np.ndarray]]:
    """
    One trajectory per categorical causal variable, shape (T, 1).

    Values are left as numeric (0/1 or class index). For GT floats near
    decision boundaries, callers may binarize; we keep raw values by default
    so HSD sees the same numeric stream the mapper emits.
    """
    causal_seq = np.asarray(causal_seq, dtype=np.float64)
    names: List[str] = []
    trajs: List[np.ndarray] = []
    for idx, key in enumerate(keys):
        if not is_categorical_key(key):
            continue
        names.append(key)
        trajs.append(causal_seq[:, idx : idx + 1])
    return names, trajs


# Dataset / AE frames are 256×256 (iTHOR: 512 render → ×0.5 downsample).
# Scale continuous coords before HSD / nDTW so reciprocal scores 1/distance
# are less sensitive to small distances. Categorical packs stay unscaled.
TRAJECTORY_COORD_SCALE = 256.0


def scale_trajectories_for_distance_metrics(
    pred_trajs: List[np.ndarray],
    gt_trajs: List[np.ndarray],
    group: str,
    scale: float = TRAJECTORY_COORD_SCALE,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Multiply continuous trajectories by ``scale``; leave categorical unchanged."""
    if group != 'continuous' or scale == 1.0:
        return pred_trajs, gt_trajs
    pred_out = [np.asarray(t, dtype=np.float64) * scale for t in pred_trajs]
    gt_out = [np.asarray(t, dtype=np.float64) * scale for t in gt_trajs]
    return pred_out, gt_out


def build_trajectory_packs(
    pred_causals: np.ndarray,
    gt_causals: np.ndarray,
    keys: Sequence[str],
) -> Dict[str, Dict[str, List]]:
    """
    Build independent continuous and categorical packs.

    Each pack: {'names': [...], 'pred': [traj...], 'gt': [traj...]}
    """
    cont_names, pred_cont = continuous_trajectories(pred_causals, keys)
    _, gt_cont = continuous_trajectories(gt_causals, keys)
    cat_names, pred_cat = categorical_trajectories(pred_causals, keys)
    _, gt_cat = categorical_trajectories(gt_causals, keys)
    return {
        'continuous': {'names': cont_names, 'pred': pred_cont, 'gt': gt_cont},
        'categorical': {'names': cat_names, 'pred': pred_cat, 'gt': gt_cat},
    }
