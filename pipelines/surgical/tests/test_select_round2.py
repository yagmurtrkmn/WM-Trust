"""Round-2 pilot selection rules on synthetic segments."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script(rel):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r2 = load_script("experiments/clip_selection/select_round2.py")


def seg(cls, video, start, dur):
    return {"cls": cls, "video": video, "start": start, "end": start + dur, "dur": dur}


def test_select_one_per_video_and_knotting_suffixes():
    segs = [seg(5, "video_46", 100, 700), seg(5, "video_46", 2000, 900)]
    segs += [seg(1, f"video_{41 + i}", 1000 * i, 400 + i) for i in range(6)]
    segs += [seg(3, "video_41", 5000, 500), seg(3, "video_41", 6000, 900)] + [
        seg(3, f"video_{42 + i}", 7000, 400) for i in range(4)
    ]
    segs += [seg(4, f"video_{43 + i}", 8000, 450) for i in range(5)]
    picks = r2.select(segs)
    names = [p["name"] for p in picks]
    assert len(names) == len(set(names)) == 14
    assert [p["name"] for p in picks if p["cls"] == 5] == ["knotting_video_46_a", "knotting_video_46_b"]
    for c in (1, 3, 4):
        vids = [p["video"] for p in picks if p["cls"] == c]
        assert len(vids) == 4 == len(set(vids))
    # within video_41's two puncture segments the longer one wins
    p41 = [p for p in picks if p["cls"] == 3 and p["video"] == "video_41"]
    assert not p41 or p41[0]["dur"] == 900


def test_laterality_matches_stored_round2_names():
    assert len(r2.LATERALITY) == 14
    entry = r2.manifest_entry(
        {"name": "knotting_video_46_a", "cls": 5, "video": "video_46", "start": 9973, "end": 10733}
    )
    assert list(entry) == [
        "name",
        "action_class",
        "action",
        "video",
        "segment",
        "anchor_frame",
        "anchor_seconds",
        "actor_side",
        "laterality_confidence",
        "prompt",
        "gt_clip",
        "input_frame",
    ]
    assert entry["anchor_frame"] == 10003 and entry["anchor_seconds"] == 166.717
    assert entry["prompt"].startswith("real surgery scene: the left needle driver grasps the suture")
    json.dumps(entry)
