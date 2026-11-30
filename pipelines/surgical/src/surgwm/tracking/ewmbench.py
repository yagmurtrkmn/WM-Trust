"""Trajectory-consistency metrics of EWMBench: HSD, nDTW, DYN.

EWMBench is released under CC BY-NC-SA 4.0; this file is distributed under the same licence.

Vendored from EWMBench's ``trajectory_consistency.py`` (copied 2026-09-21), the same helpers the
robot and driving studies score with, so that the three studies share one code path. The helpers
are EWMBench's code with formatting changed only: unused imports and the unused file-path wrapper
``eval_traj`` / ``trim_trajectory`` are dropped, ``fastdtw`` is imported where it is used. The
spelling (``invaild``), the printed warnings and the normalisation constants are EWMBench's.

Input format: float32 arrays [T, k, 2] (T frames, k objects, (x, y) normalised to [0, 1] by frame
width and height); (-1, -1) marks a frame where the object was not found.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import directed_hausdorff, euclidean
from scipy.stats import wasserstein_distance

# EWMBench's published calibration values (raw score -> [0, 1])
HSD_MAX: float = 24.979
DYN_MAX: float = 22.519
NDTW_MAX: float = 50.202


def one_traj_interpo_fill(data):
    invaild_traj = False

    mask = (data != [-1.0, -1.0]).any(axis=1)

    invalid_ratio = 1 - np.mean(mask)

    if invalid_ratio > 0.80:
        invaild_traj = True
        print("Warning: This metric has all invalid values and a score of zero! Interpolation will not work.")
        return data, invaild_traj

    if not invaild_traj:
        n = data.shape[0]
        prev = np.full(n, -1, dtype=int)
        next_ = np.full(n, n, dtype=int)

        last = -1
        for i in range(n):
            if mask[i]:
                last = i
            prev[i] = last

        last = n
        for i in range(n - 1, -1, -1):
            if mask[i]:
                last = i
            next_[i] = last

        missing = np.where(~mask)[0]
        if len(missing) == 0:
            return data, invaild_traj

        p_vals = prev[missing]
        q_vals = next_[missing]

        mask_p_invalid = p_vals == -1
        mask_q_invalid = q_vals == n
        mask_both_valid = ~mask_p_invalid & ~mask_q_invalid

        if np.any(mask_p_invalid):
            data[missing[mask_p_invalid]] = data[q_vals[mask_p_invalid]]

        if np.any(mask_q_invalid):
            data[missing[mask_q_invalid]] = data[p_vals[mask_q_invalid]]

        if np.any(mask_both_valid):
            valid_missing = missing[mask_both_valid]
            p = p_vals[mask_both_valid]
            q = q_vals[mask_both_valid]

            alpha = (valid_missing - p) / (q - p).astype(float)
            alpha = alpha[:, np.newaxis]

            interpolated = (1 - alpha) * data[p] + alpha * data[q]
            data[valid_missing] = interpolated

    return data, invaild_traj


def traj_interpo_fill(traj):
    n_traj = traj.shape[1]
    filled_trajs = []
    invaild_trajs = []
    for i in range(n_traj):
        filled_traj, invaild_traj = one_traj_interpo_fill(traj[:, i].copy())
        filled_trajs.append(filled_traj)
        invaild_trajs.append(invaild_traj)

    filled_trajs = np.stack(filled_trajs, axis=1)
    return filled_trajs, invaild_trajs


def hausdorff_distance(traj1, traj2):
    traj1 = np.array(traj1)
    traj2 = np.array(traj2)
    d1 = directed_hausdorff(traj1, traj2)[0]
    d2 = directed_hausdorff(traj2, traj1)[0]
    return max(d1, d2)


def HAUSDORFF(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs):
    """
    traj_pred: np arr N,k,2

    traj_gt: np arr M,k,2
    """
    n_traj = traj_gt.shape[1]

    gt_max_distance_list = []
    for i in range(n_traj):
        if invalid_gt_trajs[i]:
            print("Invalid gt trajectory encountered at index {}".format(i))  # noqa: UP032
            continue
        gt_max_distance = farthest_distance(traj_gt[:, i])
        gt_max_distance_list.append(gt_max_distance)
    assert len(gt_max_distance_list) >= 1, "All GT trajectory invalid!"

    max_distance_index, max_distance_traj = max(enumerate(gt_max_distance_list), key=lambda x: x[1])

    if invaild_pred_trajs[max_distance_index]:
        hs = 0
    else:
        hi = hausdorff_distance(traj_pred[:, max_distance_index], traj_gt[:, max_distance_index])
        hs = 1 / hi

    return hs, max_distance_index


def DYNAMICS(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs, max_distance_index):
    """
    traj_pred: np arr N,k,2

    traj_gt: np arr M,k,2
    """

    len_pred = traj_pred.shape[0]
    diff_pred = np.diff(traj_pred, axis=0)
    vel_pred = np.sqrt(diff_pred[:, :, 0] ** 2 + diff_pred[:, :, 1] ** 2)  # N-1 2
    acc_pred = np.diff(vel_pred, axis=0)  # N-2 2
    vel_weight_pred = [1 / (len_pred - 1)] * (len_pred - 1)
    acc_weight_pred = [1 / (len_pred - 2)] * (len_pred - 2)

    len_gt = traj_gt.shape[0]
    diff_gt = np.diff(traj_gt, axis=0)
    vel_gt = np.sqrt(diff_gt[:, :, 0] ** 2 + diff_gt[:, :, 1] ** 2)  # N-1 2
    acc_gt = np.diff(vel_gt, axis=0)  # N-2 2
    vel_weight_gt = [1 / (len_gt - 1)] * (len_gt - 1)
    acc_weight_gt = [1 / (len_gt - 2)] * (len_gt - 2)

    eps = 1e-8
    max_gt_vel = max(vel_gt[:, max_distance_index]) - min(vel_gt[:, max_distance_index])
    max_pred_vel = max(vel_pred[:, max_distance_index]) - min(vel_pred[:, max_distance_index])
    vr = (min(max_gt_vel, max_pred_vel) + eps) / (max(max_gt_vel, max_pred_vel) + eps)
    max_gt_acc = max(acc_gt[:, max_distance_index]) - min(acc_gt[:, max_distance_index])
    max_pred_acc = max(acc_pred[:, max_distance_index]) - min(acc_pred[:, max_distance_index])
    ar = (min(max_gt_acc, max_pred_acc) + eps) / (max(max_gt_acc, max_pred_acc) + eps)

    if invaild_pred_trajs[max_distance_index]:
        vel_score = 0.0
        acc_score = 0.0
    else:
        vel_score = wasserstein_distance(
            vel_pred[:, max_distance_index],
            vel_gt[:, max_distance_index],
            u_weights=vel_weight_pred,
            v_weights=vel_weight_gt,
        )

        acc_score = wasserstein_distance(
            acc_pred[:, max_distance_index],
            acc_gt[:, max_distance_index],
            u_weights=acc_weight_pred,
            v_weights=acc_weight_gt,
        )

        if vel_score:  # noqa: SIM108
            vel_score = vr * (1 / vel_score)
        else:
            vel_score = 0.0
        if acc_score:  # noqa: SIM108
            acc_score = ar * (1 / acc_score)
        else:
            acc_score = 0.0

    score = 0.007 * vel_score + 0.003 * acc_score

    return score


def farthest_distance(points):
    if len(points) < 2:
        return 0.0

    hull = ConvexHull(points)
    hull_points = points[hull.vertices]

    def rotating_calipers(vertices):
        n = len(vertices)
        max_dist = 0.0
        k = 1
        pts = np.vstack([vertices, vertices[0]])

        for i in range(n):
            j = (i + 1) % n

            while True:
                next_k = (k + 1) % n

                cross = (pts[j, 0] - pts[i, 0]) * (pts[next_k, 1] - pts[k, 1]) - (pts[j, 1] - pts[i, 1]) * (
                    pts[next_k, 0] - pts[k, 0]
                )
                if cross < 0:
                    k = next_k
                else:
                    break

            max_dist = max(max_dist, np.linalg.norm(pts[i] - pts[k]), np.linalg.norm(pts[i] - pts[next_k]))
        return max_dist

    return rotating_calipers(hull_points)


def dtw_distance(traj1, traj2):
    from fastdtw import fastdtw

    distance, dpath = fastdtw(np.array(traj1), np.array(traj2), dist=euclidean)
    return distance, dpath


def NDTW(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs, max_distance_index):
    """
    traj_pred: np arr N,k,2

    traj_gt: np arr M,k,2
    """

    if invaild_pred_trajs[max_distance_index]:
        ds = 0.0
    else:
        di, pi = dtw_distance(traj_pred[:, max_distance_index], traj_gt[:, max_distance_index])
        di = di / len(pi)
        ds = 1 / di
    return ds


def eval_traj_arrays(traj_pred: np.ndarray, traj_gt: np.ndarray) -> dict:
    """HSD, nDTW, DYN of one (prediction, reference) pair, each clipped to [0, 1] by EWMBench's
    calibration maxima. The object scored is EWMBench's choice: the one whose reference path spans
    the largest distance."""
    traj_pred = np.array(traj_pred, dtype="float32")
    traj_gt = np.array(traj_gt, dtype="float32")

    traj_pred, invaild_pred_trajs = traj_interpo_fill(traj_pred)
    traj_gt, invalid_gt_trajs = traj_interpo_fill(traj_gt)

    hsd, max_distance_index = HAUSDORFF(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs)
    dyn = DYNAMICS(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs, max_distance_index)
    ndtw = NDTW(traj_pred, traj_gt, invaild_pred_trajs, invalid_gt_trajs, max_distance_index)

    hsd = min(1.0, hsd / HSD_MAX) if HSD_MAX > 0 else 0.0
    dyn = min(1.0, dyn / DYN_MAX) if DYN_MAX > 0 else 0.0
    ndtw = min(1.0, ndtw / NDTW_MAX) if NDTW_MAX > 0 else 0.0

    return {"hsd": hsd, "dyn": dyn, "ndtw": ndtw}
