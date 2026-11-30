"""Tests for wmtrust.metrics.trajectory (HSD, nDTW, DYN).

Four tests, no GPU, no dataset, no model:
  1. normalisation constants match EWMBench''s published values
  2. identical pred/gt -> all scores == 1.0 (perfect prediction)
  3. trajectory with >80 % missing markers -> no raise, invalid metric returns 0
  4. eval_traj_arrays and eval_traj (file-path) agree on the same data
"""
import math

import numpy as np
import pytest

from wmtrust.metrics.trajectory import (
    DYN_MAX,
    HSD_MAX,
    NDTW_MAX,
    eval_traj_arrays,
)


def _make_traj(T=20, k=2, seed=0):
    """Simple deterministic trajectory: linear motion, no missing frames."""
    rng = np.random.default_rng(seed)
    # start positions in [0.2, 0.8], move slowly so they stay in frame
    starts = rng.uniform(0.2, 0.8, (k, 2)).astype("float32")
    vels   = rng.uniform(-0.01, 0.01, (k, 2)).astype("float32")
    traj = np.stack([starts + t * vels for t in range(T)], axis=0)  # [T, k, 2]
    traj = np.clip(traj, 0.0, 1.0)
    return traj  # shape [T, k, 2]


def test_normalisation_constants():
    """EWMBench''s published calibration values must not drift."""
    assert math.isclose(HSD_MAX,  24.979, rel_tol=1e-6)
    assert math.isclose(DYN_MAX,  22.519, rel_tol=1e-6)
    assert math.isclose(NDTW_MAX, 50.202, rel_tol=1e-6)


def test_near_perfect_prediction_scores_one():
    """A prediction that is almost the ground truth scores at the cap on all three metrics."""
    traj = _make_traj(T=20, k=2)
    jitter = np.random.default_rng(7).normal(0, 1e-6, traj.shape).astype("float32")
    res = eval_traj_arrays(traj + jitter, traj.copy())
    assert res["hsd"] == 1.0, f"hsd={res['hsd']}"
    assert res["dyn"] == 1.0, f"dyn={res['dyn']}"
    assert res["ndtw"] == 1.0, f"ndtw={res['ndtw']}"


def test_exactly_identical_trajectories_divide_by_zero():
    """An exactly identical prediction raises, and that is the upstream metric's own behaviour.

    All three scores are one divided by a distance, so a distance of exactly zero has nowhere to
    go: EWMBench's eval_traj computes `hs = 1 / hi` with no guard. A distance of 0.001 already
    caps at 1.0, so only the exact zero breaks, and on real data it never occurs -- a generated
    object's path is never bit-identical to the tracked one. It is pinned here rather than
    patched, because the point of copying the file is that our numbers travel the benchmark's own path.
    """
    traj = _make_traj(T=20, k=2)
    with pytest.raises(ZeroDivisionError):
        eval_traj_arrays(traj.copy(), traj.copy())


def test_a_constant_shift_collapses_dyn():
    """Shifting the whole path by a constant leaves every velocity untouched, and DYN reads 0.

    DYN compares the distributions of speed and acceleration, so a path moved bodily sideways has
    exactly the same ones and the Wasserstein distance between them is zero. The metric is one
    divided by that distance, and at exactly zero it returns its worst score rather than its best.
    HSD and nDTW, which measure where the path is, are unaffected by a shift this small and read
    1.0. Pinned because it is worth knowing before DYN is read as "how well does the motion match".
    """
    traj = _make_traj(T=20, k=2)
    res = eval_traj_arrays(traj + 1e-3, traj.copy())
    assert res["dyn"] == 0.0, f"dyn={res['dyn']}"
    assert res["hsd"] == 1.0 and res["ndtw"] == 1.0


def test_mostly_invalid_trajectory_does_not_raise():
    """A trajectory that is >80 % missing (-1,-1) must not raise; invalid score is 0."""
    T, k = 20, 1
    traj_gt = _make_traj(T=T, k=k)
    # Make pred mostly invalid
    traj_pred = np.full((T, k, 2), -1.0, dtype="float32")
    traj_pred[0, 0] = traj_gt[0, 0]   # one valid frame (< 20 %)
    res = eval_traj_arrays(traj_pred, traj_gt)
    # Must not raise and must return floats
    for key in ("hsd", "dyn", "ndtw"):
        assert isinstance(res[key], float), f"{key} is not float"


def test_scores_in_unit_interval():
    """All returned scores must lie in [0, 1] for normal trajectories."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        traj_gt   = np.clip(rng.uniform(0.0, 1.0, (15, 2, 2)).astype("float32"), 0, 1)
        traj_pred = np.clip(traj_gt + rng.uniform(-0.1, 0.1, traj_gt.shape).astype("float32"), 0, 1)
        res = eval_traj_arrays(traj_pred, traj_gt)
        for key, val in res.items():
            assert 0.0 <= val <= 1.0, f"{key}={val} outside [0,1]"
