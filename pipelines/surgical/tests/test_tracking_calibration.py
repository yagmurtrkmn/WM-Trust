import numpy as np

from surgwm.data.sarrarp50 import H, W
from surgwm.tracking.calibration import admitted, aggregate, clip_record, passes_gate, score_checkpoints


def test_passes_gate_rule():
    assert not passes_gate([])
    assert passes_gate([0.75, 0.5, 0.625])  # mean 0.625, min 0.5: both bounds inclusive
    assert not passes_gate([0.875, 0.875, 0.25])  # mean 0.67 but one checkpoint below 0.50
    assert not passes_gate([0.5, 0.5, 0.625])  # min ok, mean 0.54 below 0.60
    assert passes_gate([0.6, 0.6])


def test_admitted_skips_nan_checkpoints_and_keeps_order():
    nan = float("nan")
    samples = {
        "b": {"mean_iou": 0.7, "checkpoints": [{"iou": 0.7}, {"iou": nan}]},
        "a": {"mean_iou": 0.9, "checkpoints": [{"iou": 0.9}, {"iou": 0.4}]},
        "c": {"mean_iou": None, "checkpoints": [{"iou": nan}]},
        "d": {"mean_iou": 0.65, "checkpoints": [{"iou": 0.6}, {"iou": 0.7}]},
    }
    assert admitted(samples) == ["b", "d"]


def _mask(rows: slice) -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[rows] = True
    return m


def test_score_checkpoints_union_iou():
    gt = _mask(slice(0, 100))
    per_frame = {
        5: {
            1: _mask(slice(0, 50)),
            2: _mask(slice(50, 150)),
            3: np.zeros((2, 2), bool),
        },  # wrong shape: ignored
        6: {1: np.zeros((H, W), bool)},
    }
    rows = score_checkpoints(
        per_frame, [(5, 10020, gt), (6, 10080, gt), (9, 10200, gt)]
    )  # frame 9 not tracked
    assert [r["clip_frame"] for r in rows] == [5, 6]
    assert rows[0]["iou"] == 100 / 150 and rows[0]["n_alive"] == 2
    assert rows[0]["pred_px"] == 150 * W and rows[0]["gt_px"] == 100 * W
    assert rows[1]["iou"] == 0.0 and rows[1]["n_alive"] == 0


def test_clip_record_and_aggregate_verdicts():
    alive, dead = np.ones((2, 2), bool), np.zeros((2, 2), bool)
    per_frame = {
        0: {1: alive, 2: alive},
        1: {1: alive, 2: dead},
        2: {1: dead, 2: dead},
        3: {1: alive, 2: dead},
    }
    rows = [{"iou": 0.8}, {"iou": float("nan")}, {"iou": 0.6}]
    r = clip_record(per_frame, rows, 2, mode="deploy", concept="instrument")
    assert list(r)[:2] == ["mode", "concept"]
    assert r["object_survival"] == {1: 0.75, 2: 0.25}
    assert r["empty_frames"] == 1 and r["empty_rate"] == 0.25
    assert r["mean_iou"] == np.mean([0.8, 0.6]) and r["min_iou"] == 0.6

    def clips(*pairs):
        return {str(i): {"mean_iou": m, "empty_rate": e} for i, (m, e) in enumerate(pairs)}

    assert aggregate(clips((0.8, 0.0), (0.7, 0.04)))["verdict"] == "PROCEED"
    assert aggregate(clips((0.8, 0.1), (0.7, 0.04)))["verdict"] == "PROCEED WITH CAVEATS"  # empty rate 7%
    agg = aggregate(clips((0.5438, 0.03), (None, 0.0)))
    assert agg["verdict"] == "PROCEED WITH CAVEATS" and agg["clips"] == 2 and agg["mean_empty_rate"] == 0.015
    assert aggregate(clips((0.4, 0.0)))["verdict"] == "STOP"
    assert "verdict" not in aggregate({})
