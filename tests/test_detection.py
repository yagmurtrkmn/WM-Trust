"""Matching and AP: against the originals on random boxes, and on boxes small enough to check by hand.

The functions in `wmtrust.metrics.detection` are copies of the driving code that produced the
reported object counts and AP. Two things are checked: that the text is still that copy, and that
the two agree on every input, not only on the inputs someone thought to write down.
"""
import inspect
import math
import random

import numpy as np
import pytest

from wmtrust.metrics import detection

# ---- the originals, frozen here verbatim (the original driving codebase) ----------------------
# _iou: metrics.py; match_iou, match_ctr: final_report.py; the rest: ap_and_horizon.py
# numpy is imported above because the frozen copies use it exactly as the originals do.


def _iou(a: list, b: list) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (union + 1e-6)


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


PAIRS = [("_iou", _iou), ("match_iou", match_iou), ("match_ctr", match_ctr),
         ("match_indices", match_indices), ("greedy_match_by_score", greedy_match_by_score),
         ("average_precision", average_precision)]


@pytest.mark.parametrize("name,original", PAIRS)
def test_source_is_the_original_verbatim(name, original):
    assert inspect.getsource(getattr(detection, name)) == inspect.getsource(original)


def random_case(rng):
    """Boxes that overlap, touch, miss, and repeat, with sizes from 2 to 200 px."""
    def boxes(n):
        out = []
        for _ in range(n):
            x, y = rng.uniform(0, 300), rng.uniform(0, 300)
            w, h = rng.uniform(2, 200), rng.uniform(2, 200)
            out.append([x, y, x + w, y + h])
        return out
    gt, pred = boxes(rng.randint(0, 6)), boxes(rng.randint(0, 6))
    scores = [round(rng.random(), 3) for _ in pred]      # ties included on purpose
    return gt, pred, scores


def test_agrees_with_the_originals_on_random_boxes():
    rng = random.Random(0)
    for _ in range(4000):
        gt, pred, scores = random_case(rng)
        for tol in (0.25, 0.5, 1.0):
            assert detection.match_ctr(gt, pred, tol) == match_ctr(gt, pred, tol)
            assert detection.match_indices(gt, pred, tol) == match_indices(gt, pred, tol)
            assert (detection.greedy_match_by_score(gt, pred, scores, tol)
                    == greedy_match_by_score(gt, pred, scores, tol))
        for thr in (0.3, 0.5, 0.75):
            assert detection.match_iou(gt, pred, thr) == match_iou(gt, pred, thr)
        for a in gt:
            for b in pred:
                assert detection.iou(a, b) == _iou(a, b)


def test_agrees_with_the_original_average_precision():
    rng = random.Random(1)
    for _ in range(2000):
        n = rng.randint(1, 40)
        records = [(round(rng.random(), 2), rng.random() < 0.4) for _ in range(n)]
        n_gt = rng.randint(1, 50)
        a = detection.average_precision(records, n_gt)
        b = average_precision(records, n_gt)
        assert a == b or (math.isnan(a) and math.isnan(b))


# ---- boxes small enough to check by hand -------------------------------------------------------

GT = [[0, 0, 10, 10], [20, 20, 40, 40]]


def test_iou_of_identical_and_disjoint_boxes():
    assert detection.iou([0, 0, 10, 10], [0, 0, 10, 10]) > 0.999
    assert detection.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_exact_detections_match_under_both_rules():
    assert detection.match_ctr(GT, GT) == 2
    assert detection.match_iou(GT, GT) == 2


def test_shifted_box_passes_centre_rule_but_not_iou():
    """Half a diagonal of tolerance on a 10x10 box is about 7 px; a 5 px shift keeps the centre
    inside it while overlap drops below 0.5. This is the projected-box case the centre rule is for."""
    shifted = [[5, 0, 15, 10]]
    assert detection.match_ctr(GT[:1], shifted) == 1
    assert detection.match_iou(GT[:1], shifted) == 0


def test_one_detection_finds_at_most_one_box():
    assert detection.match_ctr(GT, [[0, 0, 10, 10]]) == 1
    assert detection.match_indices(GT, [[0, 0, 10, 10]]) == {0: 0}


def test_empty_inputs():
    assert detection.match_ctr([], GT) == 0 and detection.match_ctr(GT, []) == 0
    assert detection.match_iou([], GT) == 0
    assert detection.match_indices(GT, []) == {}


def test_greedy_respects_confidence():
    """Two detections compete for one box; the more confident one takes it."""
    pred = [[1, 0, 11, 10], [0, 0, 10, 10]]
    assert detection.greedy_match_by_score(GT[:1], pred, [0.9, 0.2]) == [True, False]
    assert detection.greedy_match_by_score(GT[:1], pred, [0.2, 0.9]) == [False, True]


def test_average_precision_bounds():
    assert detection.average_precision([(0.9, True), (0.8, True)], n_gt=2) == 1.0
    assert detection.average_precision([(0.9, False)], n_gt=2) == 0.0
    assert math.isnan(detection.average_precision([], n_gt=2))
    half = detection.average_precision([(0.9, True)], n_gt=2)
    assert 0.49 < half < 0.52          # recall reaches 0.5 and never 1
