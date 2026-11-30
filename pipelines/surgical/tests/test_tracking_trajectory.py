"""Known answers for the trajectory scores on synthetic paths (port of selftest_trajectory.py).

Object 0 slides 0.4 of the frame to the right with tracker-sized jitter; object 1 sits still, also
jittered (a perfectly straight synthetic path is collinear and EWMBench's convex hull cannot take it).
"""

import numpy as np
import pytest

from surgwm.tracking.trajectory import (
    centroids,
    path_extent,
    score_ewmbench,
    score_per_object,
    static_prediction,
)

T = 93


@pytest.fixture
def paths_gt_gen():
    rng = np.random.default_rng(0)
    gt = np.zeros((T, 2, 2), np.float32)
    gt[:, 0, 0] = np.linspace(0.2, 0.6, T)
    gt[:, 0, 1] = 0.5
    gt[:, 1] = [0.7, 0.3]
    gt += rng.normal(0, 0.002, gt.shape).astype(np.float32)
    gen = gt + rng.normal(0, 0.003, gt.shape).astype(np.float32)
    return gt, gen


def test_static_prediction_and_path_extent(paths_gt_gen):
    gt, _ = paths_gt_gen
    st = static_prediction(gt)
    assert st.shape == gt.shape and st.dtype == np.float32
    assert np.array_equal(st, np.repeat(gt[:1], T, axis=0))
    ext = path_extent(gt)
    assert abs(ext[0] - 0.4) < 0.015, ext[0]
    assert ext[1] < 0.02
    assert path_extent(st) == [0.0, 0.0]  # a static path has extent 0, no convex-hull error


def test_path_extent_invalid_path_is_nan():
    traj = np.full((10, 1, 2), -1.0, np.float32)  # never detected
    assert np.isnan(path_extent(traj)[0])


def test_ewmbench_picks_the_moving_object_and_static_scores(paths_gt_gen):
    pytest.importorskip("fastdtw")
    gt, gen = paths_gt_gen
    ew_static, ew_gen = score_ewmbench(static_prediction(gt), gt), score_ewmbench(gen, gt)
    assert ew_static["obj_index"] == 0
    # static vs object 0: d_H ~ 0.4  ->  HSD ~ min(1, (1 / 0.4) / 24.979) = 0.100
    assert abs(ew_static["hsd"] - 0.100) < 0.005, ew_static["hsd"]
    assert abs(ew_static["hausdorff_frac"] - 0.4) < 0.015, ew_static["hausdorff_frac"]
    # a near-copy of the real paths beats the static baseline
    assert ew_gen["hsd"] > ew_static["hsd"] and ew_gen["ndtw"] > ew_static["ndtw"]
    assert all(0.0 <= ew_gen[k] <= 1.0 for k in ("hsd", "ndtw", "dyn"))
    assert ew_gen["degenerate"] is False and ew_gen["n_obj_total"] == 2


def test_still_instrument_is_degenerate_not_a_crash(paths_gt_gen):
    pytest.importorskip("fastdtw")
    gt, gen = paths_gt_gen
    frozen = gt.copy()
    frozen[:, 1] = [0.7, 0.3]  # one repeated centroid: EWMBench's convex hull fails for the clip
    ew = score_ewmbench(gen, frozen)
    assert ew["degenerate"] is True and np.isnan(ew["hsd"])
    po = score_per_object(gen, frozen)
    assert po["mean"] and all(0.0 <= v <= 1.0 for v in po["mean"].values())


def test_per_object_scores_every_object(paths_gt_gen):
    pytest.importorskip("fastdtw")
    gt, gen = paths_gt_gen
    po = score_per_object(gen, gt)
    assert [r["obj"] for r in po["objects"]] == [0, 1]
    assert set(po["mean"]) == {"hsd", "ndtw", "dyn"}
    # a prediction that never finds object 1 scores 0 for it
    lost = gen.copy()
    lost[:, 1] = -1.0
    row = score_per_object(lost, gt)["objects"][1]
    assert row["pred_invalid"] and row["hsd"] == row["ndtw"] == row["dyn"] == 0.0


def test_centroids_normalised_and_missing():
    h, w = 4, 8
    m = np.zeros((h, w), bool)
    m[1:3, 2:4] = True  # centre (2.5, 1.5)
    empty = np.zeros((h, w), bool)
    per_frame = {1: {1: empty, 2: m}, 0: {1: m, 3: m}}  # object 3 was not seeded (n_obj=2): ignored
    traj, area = centroids(per_frame, 2)
    assert traj.dtype == np.float32 and traj.shape == (2, 2, 2)
    assert np.allclose(traj[0, 0], [2.5 / w, 1.5 / h]) and np.all(traj[0, 1] == -1)
    assert np.all(traj[1, 0] == -1) and np.allclose(traj[1, 1], [2.5 / w, 1.5 / h])
    assert area.tolist() == [[4, 0], [0, 4]]
