from surgwm.data import selection as sel


def cand(video, cls, dur, anchor):
    return {"video": video, "cls": cls, "start": anchor - 30, "end": anchor - 30 + dur, "dur": dur,
            "anchor": anchor}  # fmt: skip


def test_suffix():
    assert [sel.suffix(k) for k in (1, 2, 3)] == ["", "_b", "_c"]


def test_select_takes_scarce_classes_whole_and_balances():
    cands = [cand("video_41", 5, 400, 60)]  # one knotting segment: scarce
    cands += [cand(f"video_{41 + i % 3}", 3, 400 + i, 600 + 60 * i) for i in range(10)]
    cands += [cand(f"video_{44 + i % 2}", 4, 500 + i, 1200 + 60 * i) for i in range(10)]
    picks = sel.select(cands, target=9, per_video_cap=8)
    assert len(picks) == 9
    assert sum(p["cls"] == 5 for p in picks) == 1
    # 8 left for 2 classes: 4 each
    assert sum(p["cls"] == 3 for p in picks) == 4 and sum(p["cls"] == 4 for p in picks) == 4
    assert picks == sel.select(cands, target=9, per_video_cap=8)  # deterministic


def test_manifest_entry_keys():
    c = cand("video_41", 3, 400, 600)
    e = sel.manifest_entry(c, "needlePuncture_video_41", "left", "nearest-needle", 2)
    assert list(e) == ["name", "action_class", "action", "video", "segment", "anchor_frame", "anchor_seconds",
                       "anchor_is_annotated", "seed_offset", "actor_side", "laterality_method",
                       "n_instruments", "prompt", "gt_clip", "input_frame"]  # fmt: skip
    assert e["anchor_seconds"] == 10.0 and e["gt_clip"] == "gt/needlePuncture_video_41_gt.mp4"
