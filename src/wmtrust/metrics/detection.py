"""Matching detections to reference boxes, and average precision. Boxes are [x1,y1,x2,y2] pixels.

Verbatim from the driving codebase @ 64a4e40, bodies untouched, pinned by tests/test_detection.py.

Two matching rules, both kept, both Hungarian. match_ctr counts a hit when the centre lies within
rel_tol times the box diagonal; this is what the driving results report, because a projected 3D box
reaches the ground and overlaps poorly with what a detector draws -- on Waymo the same detections
score 70.2% by centre against 43.8% by IoU on projected boxes, 67.3% and 66.6% on 2D boxes.
match_iou is the usual threshold rule, for references whose boxes are tight.
"""
import math

import numpy as np


def _iou(a: list, b: list) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (union + 1e-6)


iou = _iou


def match_iou(gt, pred, thr=0.5):
    if not gt or not pred:
        return 0
    from scipy.optimize import linear_sum_assignment
    m = np.zeros((len(pred), len(gt)))
    for i, pb in enumerate(pred):
        for j, gb in enumerate(gt):
            m[i, j] = _iou(pb, gb)
    ri, ci = linear_sum_assignment(-m)
    return int((m[ri, ci] >= thr).sum())


def match_ctr(gt, pred, rel_tol=0.5):
    if not gt or not pred:
        return 0
    from scipy.optimize import linear_sum_assignment

    def c(b):
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    cost = np.zeros((len(pred), len(gt)))
    ok = np.zeros_like(cost, dtype=bool)
    for i, pb in enumerate(pred):
        pc = c(pb)
        for j, gb in enumerate(gt):
            d = math.dist(pc, c(gb))
            diag = math.dist((gb[0], gb[1]), (gb[2], gb[3]))
            cost[i, j] = d
            ok[i, j] = d <= rel_tol * diag
    ri, ci = linear_sum_assignment(cost)
    return int(sum(ok[i, j] for i, j in zip(ri, ci)))


def match_indices(gt, pred, rel_tol=0.5):
    """One-to-one assignment under the centre rule; returns {pred_idx: gt_idx}."""
    if not gt or not pred:
        return {}
    from scipy.optimize import linear_sum_assignment

    def c(b):
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    cost = np.zeros((len(pred), len(gt)))
    ok = np.zeros_like(cost, dtype=bool)
    for i, pb in enumerate(pred):
        pc = c(pb)
        for j, gb in enumerate(gt):
            d = math.dist(pc, c(gb))
            diag = math.dist((gb[0], gb[1]), (gb[2], gb[3]))
            cost[i, j] = d
            ok[i, j] = d <= rel_tol * diag
    ri, ci = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(ri, ci) if ok[i, j]}


def greedy_match_by_score(gt, pred, scores, rel_tol=0.5):
    """Label each detection true or false the way the detection literature does.

    Detections are taken from most to least confident and each claims the nearest ground-truth box still
    free, so the assignment respects the ranking that average precision is about.
    """
    order = sorted(range(len(pred)), key=lambda i: -scores[i])
    taken = set()
    labels = [False] * len(pred)
    for i in order:
        pb = pred[i]
        pc = ((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0)
        best, best_d = None, None
        for j, gb in enumerate(gt):
            if j in taken:
                continue
            gc = ((gb[0] + gb[2]) / 2.0, (gb[1] + gb[3]) / 2.0)
            d = math.dist(pc, gc)
            diag = math.dist((gb[0], gb[1]), (gb[2], gb[3]))
            if d <= rel_tol * diag and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            taken.add(best)
            labels[i] = True
    return labels


def average_precision(records, n_gt, n_points=101):
    """COCO's average precision, computed the way pycocotools computes it.

    Detections are ranked by confidence; precision and recall are traced along that ranking;
    precision is made non-increasing, p_hat(r) = max{p(r') : r' >= r}; and the result is the
    mean of p_hat sampled at 101 evenly spaced recall levels from 0 to 1. Recall levels the
    detector never reaches contribute zero, which is what makes AP punish missed objects
    rather than ignoring them.

    This is not the nuScenes mAP. That one matches in metres on the ground plane, averages
    over four distance thresholds and over classes, and discards the curve below 0.1 recall
    or 0.1 precision before normalising by 0.9. The two numbers are not comparable.
    """
    if not records or n_gt == 0:
        return float("nan")
    records = sorted(records, key=lambda r: -r[0])
    tp = 0
    prec, rec = [], []
    for k, (_, is_tp) in enumerate(records, start=1):
        tp += int(bool(is_tp))
        prec.append(tp / k)
        rec.append(tp / n_gt)
    # monotone envelope, swept from the tail back
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    # sample at the 101 recall levels COCO uses; unreached levels contribute zero
    rec = np.asarray(rec)
    prec = np.asarray(prec)
    grid = np.linspace(0.0, 1.0, n_points)
    idx = np.searchsorted(rec, grid, side="left")
    out = np.zeros(n_points)
    ok = idx < len(prec)
    out[ok] = prec[idx[ok]]
    return float(out.mean())
