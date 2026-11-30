import numpy as np

from surgwm.data.sarrarp50 import H, W
from surgwm.tracking.detector import THRESHOLDS, Calibration, Instance, score_frame


def _frame_mask(rows: slice) -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[rows] = True
    return m


def test_score_frame_presence_and_iou():
    gt = _frame_mask(slice(0, 100))
    pred = [Instance(_frame_mask(slice(0, 50)), 0.82), Instance(_frame_mask(slice(50, 200)), 0.32)]
    rows = {round(r["t"], 2): r for r in score_frame(pred, gt, present=True)}
    assert len(rows) == 19 and min(rows) == 0.05 and max(rows) == 0.95
    assert rows[0.3]["tp"] == 1 and rows[0.3]["n_inst"] == 2 and rows[0.3]["iou"] == 100 / 200
    assert rows[0.5]["tp"] == 1 and rows[0.5]["n_inst"] == 1 and rows[0.5]["iou"] == 0.5
    assert rows[0.85]["fn"] == 1 and rows[0.85]["iou"] is None
    absent = score_frame(pred, gt, present=False)
    assert all(r["fp"] == 1 for r in absent if r["t"] <= 0.3) and all(r["iou"] is None for r in absent)
    assert all(r["tn"] == 1 for r in score_frame([], gt, present=False))


def _frames():
    """Three synthetic annotated frames: instrument (class 1) in all, needle (class 4) in one."""
    out = []
    for k in range(3):
        cmap = np.zeros((H, W), np.uint8)
        cmap[100 * k : 100 * k + 80, 200:400] = 1
        if k == 1:
            cmap[500:520, 600:640] = 4
        out.append((np.zeros((H, W, 3), np.uint8), cmap))
    return out


def test_perfect_mock_gives_precision_and_recall_one():
    cal = Calibration()
    det = cal.mock(0.0, 0.0)
    for img, cmap in _frames():
        cal.add(det, img, cmap)
    s = cal.summary("dev", "mock")
    assert s["frames"] == 3 and s["min_area_frac"] == 1e-4
    inst = s["concepts"]["robotic surgical instrument"]
    assert inst["best_f1"]["precision"] == inst["best_f1"]["recall"] == 1.0
    assert inst["iou_at_0.5"] == 1.0 and inst["usable_for_claims"] and inst["gt_positive_frames"] == 3
    needle = s["concepts"]["curved surgical needle"]
    assert needle["gt_positive_frames"] == 1 and needle["best_f1"]["tn"] == 2
    suction = s["concepts"]["suction irrigator"]
    assert suction["best_f1"] is None and suction["no_result_reason"] == "gt-absent"
    assert [c["threshold"] for c in inst["curve"]] == [float(t) for t in THRESHOLDS]


def test_blind_detector_is_reported_as_no_detections():
    class Blind:
        def detect(self, image, concept):
            return []

    cal = Calibration()
    for img, cmap in _frames():
        cal.add(Blind(), img, cmap)
    inst = cal.summary("dev", "blind")["concepts"]["robotic surgical instrument"]
    assert inst["best_f1"] is None and inst["no_result_reason"] == "NO DETECTIONS"
    assert inst["curve"][0]["recall"] == 0.0 and np.isnan(inst["curve"][0]["precision"])
    assert not inst["usable_for_claims"]


def test_mock_misses_lower_recall_deterministically():
    def run():
        cal = Calibration()
        det = cal.mock(miss_rate=0.5, fp_rate=0.0)
        for _ in range(10):
            for img, cmap in _frames():
                cal.add(det, img, cmap)
        return cal.summary("dev", "mock")["concepts"]["robotic surgical instrument"]["curve"][0]

    a, b = run(), run()
    assert a == b  # seeded
    assert 0.0 < a["recall"] < 1.0 and a["precision"] == 1.0
