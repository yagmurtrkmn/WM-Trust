"""
Build continuous vs categorical causal trajectories for GridWorld.

Input: (T, C) causal-variable sequences aligned with ``flattened_causals``.
Output: two independent trajectory packs scored by metrics separately.

Continuous: spatial ``*_position(_x|_y)`` entities (vehicles often 1-D).
Obstacle entities are excluded by default (same spirit as n-step
``ignore_obstacles`` / RAP ``goal_check``): HSD / nDTW score vehicle paths only.
Categorical: each ``*_state`` traffic-light attribute as its own 1-D path over time.

Self-contained (same role as iTHOR ``metrics/trajectories.py``); no extra
local modules required to import this file.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np


_POSITION_RE = re.compile(
    r'^(?P<entity>.+)_position(?:_(?P<axis>x|y))?$'
)


def is_spatial_causal_key(key: str) -> bool:
    """True for position coordinates; False for light states / categoricals."""
    return '_position' in key


def is_continuous_key(key: str) -> bool:
    return is_spatial_causal_key(key)


def is_categorical_key(key: str) -> bool:
    return key.endswith('_state')


def is_obstacle_entity(name: str) -> bool:
    """True for obstacle entities / keys (e.g. ``obstacle_(255, 165, 0)``)."""
    return 'obstacle' in str(name).lower()


def filter_obstacle_entities(
    entity_names: List[str],
    pred_trajs: List[np.ndarray],
    gt_trajs: List[np.ndarray],
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    """Drop obstacle entities so HSD / nDTW never select or score them."""
    names_out: List[str] = []
    pred_out: List[np.ndarray] = []
    gt_out: List[np.ndarray] = []
    for name, pred, gt in zip(entity_names, pred_trajs, gt_trajs):
        if is_obstacle_entity(name):
            continue
        names_out.append(name)
        pred_out.append(pred)
        gt_out.append(gt)
    return names_out, pred_out, gt_out


def group_spatial_keys(
    keys: Sequence[str],
    include_obstacles: bool = False,
) -> Dict[str, Dict[str, int]]:
    """
    Map entity name -> {'x': idx?, 'y': idx?} among ``keys``.

    Example
    -------
    vehicle_(0, 0, 255)_position_y → entity with y only
    obstacle_(255, 165, 0)_position_x / _y → included only if
    ``include_obstacles=True`` (off by default for HSD / nDTW packs)
    """
    groups: Dict[str, Dict[str, int]] = {}
    for idx, key in enumerate(keys):
        m = _POSITION_RE.match(key)
        if not m:
            continue
        entity = m.group('entity')
        if not include_obstacles and is_obstacle_entity(entity):
            continue
        axis = m.group('axis') or 'y'
        groups.setdefault(entity, {})[axis] = idx
    return groups


def causals_list_to_array(causals) -> np.ndarray:
    """Flatten mapper output (list of scalars) to a 1-D float array."""
    if isinstance(causals, list):
        if len(causals) == 1 and isinstance(causals[0], list):
            causals = causals[0]
        return np.asarray([float(v) for v in causals], dtype=np.float64)
    return np.asarray(causals, dtype=np.float64).reshape(-1)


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


def causal_vector_to_entity_points(
    causal_vec: np.ndarray,
    keys: Sequence[str],
    include_obstacles: bool = False,
) -> Dict[str, np.ndarray]:
    """One timestep → one point per spatial entity."""
    causal_vec = np.asarray(causal_vec, dtype=np.float64).reshape(-1)
    groups = group_spatial_keys(keys, include_obstacles=include_obstacles)
    points = {}
    for entity, axes in groups.items():
        if 'x' in axes and 'y' in axes:
            points[entity] = np.array(
                [causal_vec[axes['x']], causal_vec[axes['y']]],
                dtype=np.float64,
            )
        elif 'y' in axes:
            points[entity] = np.array([causal_vec[axes['y']]], dtype=np.float64)
        elif 'x' in axes:
            points[entity] = np.array([causal_vec[axes['x']]], dtype=np.float64)
    return points


def causal_sequence_to_entity_trajectories(
    causal_seq: np.ndarray,
    keys: Sequence[str],
    include_obstacles: bool = False,
) -> Tuple[List[str], List[np.ndarray]]:
    """
    Parameters
    ----------
    causal_seq : (T, C) array of causal variables over time
    keys : length-C names matching ``flattened_causals``
    include_obstacles : if False (default), drop obstacle position entities

    Returns
    -------
    entity_names : list of length K
    trajectories : list of length K, each (T, D_k) with D_k in {1, 2}
    """
    causal_seq = np.asarray(causal_seq, dtype=np.float64)
    if causal_seq.ndim != 2:
        raise ValueError(f'Expected (T, C) causal sequence, got {causal_seq.shape}')

    groups = group_spatial_keys(keys, include_obstacles=include_obstacles)
    if not groups:
        raise ValueError('No spatial causal keys found for trajectory construction.')

    entity_names = sorted(groups.keys())
    trajectories = []
    for entity in entity_names:
        axes = groups[entity]
        if 'x' in axes and 'y' in axes:
            cols = [axes['x'], axes['y']]
        elif 'y' in axes:
            cols = [axes['y']]
        elif 'x' in axes:
            cols = [axes['x']]
        else:
            continue
        trajectories.append(causal_seq[:, cols])
    return entity_names, trajectories


def continuous_trajectories(
    causal_seq: np.ndarray,
    keys: Sequence[str],
    include_obstacles: bool = False,
) -> Tuple[List[str], List[np.ndarray]]:
    """Entity names and trajectories of shape (T, D) with D in {1, 2}."""
    try:
        return causal_sequence_to_entity_trajectories(
            causal_seq, keys, include_obstacles=include_obstacles
        )
    except ValueError:
        return [], []


def categorical_trajectories(
    causal_seq: np.ndarray,
    keys: Sequence[str],
) -> Tuple[List[str], List[np.ndarray]]:
    """One trajectory per categorical causal variable, shape (T, 1)."""
    causal_seq = np.asarray(causal_seq, dtype=np.float64)
    names: List[str] = []
    trajs: List[np.ndarray] = []
    for idx, key in enumerate(keys):
        if not is_categorical_key(key):
            continue
        names.append(key)
        trajs.append(causal_seq[:, idx : idx + 1])
    return names, trajs


# Dataset / AE frames are 256×256 (GridWorld: 8×32 sprites; iTHOR: 512→256).
# Scale continuous coords before HSD / nDTW so reciprocal scores 1/distance
# are less sensitive to tiny [0,1]-space distances.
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
    include_obstacles: bool = False,
) -> Dict[str, Dict[str, List]]:
    """
    Build independent continuous and categorical packs.

    Each pack: {'names': [...], 'pred': [traj...], 'gt': [traj...]}

    Continuous packs exclude obstacle entities by default so HSD / nDTW
    score vehicle trajectories only.
    """
    cont_names, pred_cont = continuous_trajectories(
        pred_causals, keys, include_obstacles=include_obstacles
    )
    _, gt_cont = continuous_trajectories(
        gt_causals, keys, include_obstacles=include_obstacles
    )
    cat_names, pred_cat = categorical_trajectories(pred_causals, keys)
    _, gt_cat = categorical_trajectories(gt_causals, keys)
    return {
        'continuous': {'names': cont_names, 'pred': pred_cont, 'gt': gt_cont},
        'categorical': {'names': cat_names, 'pred': pred_cat, 'gt': gt_cat},
    }


__all__ = [
    'TRAJECTORY_COORD_SCALE',
    'build_trajectory_packs',
    'categorical_trajectories',
    'causal_sequence_to_entity_trajectories',
    'causal_vector_to_entity_points',
    'causals_list_to_array',
    'classify_keys',
    'continuous_trajectories',
    'filter_obstacle_entities',
    'group_spatial_keys',
    'is_categorical_key',
    'is_continuous_key',
    'is_obstacle_entity',
    'is_spatial_causal_key',
    'scale_trajectories_for_distance_metrics',
]
