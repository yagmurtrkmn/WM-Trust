from pathlib import Path

import numpy as np
import pytest

from surgwm.tracking import tracker

torch = pytest.importorskip("torch")


class FakePredictor:
    """Stands in for SAM 2's video predictor: object k's logits are +1 on row k, -1 elsewhere."""

    def __init__(self, n_frames=4, shape=(3, 5)):
        self.n_frames, self.shape = n_frames, shape
        self.calls = []

    def init_state(self, video_path, offload_video_to_cpu):
        self.calls.append(("init", video_path, offload_video_to_cpu))
        return {"objs": []}

    def add_new_mask(self, state, frame_idx, obj_id, mask):
        self.calls.append(("add", frame_idx, obj_id, int(mask.sum())))
        state["objs"].append(obj_id)

    def propagate_in_video(self, state, **kw):
        self.calls.append(("propagate", kw))
        start = kw.get("start_frame_idx", 0)
        for f in range(start, self.n_frames):
            logits = -torch.ones(len(state["objs"]), 1, *self.shape)
            for i in range(len(state["objs"])):
                logits[i, 0, i] = 1.0
            yield f, list(state["objs"]), logits


def test_track_frames_seeds_ids_and_thresholds(tmp_path):
    seeds = [np.ones((3, 5), bool), np.eye(3, 5, dtype=bool)]
    pred = FakePredictor()
    pf = tracker.track_frames(pred, tmp_path, seeds)
    assert pred.calls[0] == ("init", str(tmp_path), True)
    assert pred.calls[1:3] == [("add", 0, 1, 15), ("add", 0, 2, 3)]
    assert pred.calls[3] == ("propagate", {})  # start frame passed only when given
    assert sorted(pf) == [0, 1, 2, 3] and sorted(pf[0]) == [1, 2]
    assert pf[2][2].dtype == bool and pf[2][2].tolist() == [[False] * 5, [True] * 5, [False] * 5]

    pred = FakePredictor()
    pf = tracker.track_frames(pred, tmp_path, seeds, seed_frame=2, start_frame_idx=2)
    assert pred.calls[1] == ("add", 2, 1, 15) and pred.calls[3] == ("propagate", {"start_frame_idx": 2})
    assert sorted(pf) == [2, 3]


def test_extract_sequence_drops_repeated_first_frames(tmp_path, monkeypatch):
    def fake_extract(video, out_dir, quality=2):
        n = int(Path(video).stem[-1])  # "round3" has 3 frames
        for i in range(1, n + 1):
            (Path(out_dir) / f"{i:05d}.jpg").write_text(f"{Path(video).stem}:{i}")
        return n

    monkeypatch.setattr(tracker, "extract_jpegs", fake_extract)
    n = tracker.extract_sequence(tmp_path, ["a/round3.mp4", "b/round2.mp4", "c/round4.mp4"])
    files = sorted(tmp_path.iterdir())
    assert n == 3 + 1 + 3 and [f.name for f in files] == [f"{i:05d}.jpg" for i in range(7)]
    assert [f.read_text() for f in files] == [
        "round3:1", "round3:2", "round3:3", "round2:2", "round4:2", "round4:3", "round4:4",
    ]  # fmt: skip


def test_clip_checkpoints_maps_source_to_clip_frames(monkeypatch):
    seen = []

    def fake_gt(video, frame, classes):
        seen.append(frame)
        return None if frame == 10140 else np.zeros((2, 2), bool)

    monkeypatch.setattr(tracker, "gt_mask_at", fake_gt)
    cps = tracker.clip_checkpoints("video_46", 10003, (1, 2, 3, 7))
    # annotations every 60 source frames inside [anchor, anchor + 348]; 60 fps -> 16 fps index
    assert seen == [10020, 10080, 10140, 10200, 10260, 10320]
    assert [(i, s) for i, s, _ in cps] == [(5, 10020), (21, 10080), (53, 10200), (69, 10260), (85, 10320)]


def test_iou():
    a = np.array([[1, 1, 0, 0]], bool)
    b = np.array([[0, 1, 1, 0]], bool)
    assert tracker.iou(a, b) == 1 / 3
    assert np.isnan(tracker.iou(np.zeros(3, bool), np.zeros(3, bool)))
