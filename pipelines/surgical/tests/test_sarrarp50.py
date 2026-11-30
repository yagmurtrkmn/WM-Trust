import numpy as np

from surgwm.data import sarrarp50 as sr


def test_constants():
    assert sr.SPAN == 348
    assert sr.CROP_TOP == 8
    assert sr.VF == "scale=1280:720,crop=1280:704"
    assert set(sr.ACTIONS) <= set(sr.ACTION_LABELS)
    assert sr.ACTION_LABELS[5] == "Tying a knot" and sr.ACTIONS[5] == "knotting"
    assert sr.CONCEPT_CLASSES["instrument"] == (1, 2, 3, 7)


def test_transform_shapes():
    img = np.zeros((sr.SRC_H, sr.SRC_W, 3), np.uint8)
    assert sr.transform(img).shape == (sr.H, sr.W, 3)
    m = np.zeros((sr.SRC_H, sr.SRC_W), np.uint8)
    m[:, : sr.SRC_W // 2] = 5
    t = sr.transform(m, nearest=True)
    assert t.shape == (sr.H, sr.W) and set(np.unique(t)) == {0, 5}


def two_instruments(needle_near="left"):
    cmap = np.zeros((sr.H, sr.W), np.uint8)
    cmap[300:400, 100:300] = 3  # left instrument shaft
    cmap[300:400, 900:1100] = 1  # right instrument clasper
    x = 320 if needle_near == "left" else 880
    cmap[340:360, x : x + 20] = sr.NEEDLE
    return cmap


def test_laterality_nearest_needle():
    assert sr.derive_laterality(two_instruments("left")) == ("left", "nearest-needle", 2)
    assert sr.derive_laterality(two_instruments("right")) == ("right", "nearest-needle", 2)


def test_laterality_fallbacks():
    cmap = np.zeros((sr.H, sr.W), np.uint8)
    assert sr.derive_laterality(cmap) == (None, "no-instrument", 0)
    cmap[300:400, 900:1100] = 7
    assert sr.derive_laterality(cmap) == ("right", "single-instrument-centroid", 1)
    cmap[200:500, 100:400] = 2  # larger, on the left, no needle or thread
    assert sr.derive_laterality(cmap) == ("left", "largest-instrument", 2)
    cmap[5:7, 5:7] = 1  # below the instance floor: ignored
    assert len(sr.instances(np.isin(cmap, sr.INSTRUMENT))) == 2


def test_prompts_and_indices():
    p = sr.prompt_for(5, "left")
    assert p.startswith(sr.PREFIX) and "the left needle driver grasps" in p and "left and right" in p
    assert sr.other_side("left") == "right" and sr.other_side("right") == "left"
    assert sr.source_to_gen_index(60, 0) == 16
    assert sr.source_to_gen_index(348, 0) == 93
    segs = [(0, 99, 0), (100, 500, 3)]
    assert sr.action_at(segs, 100) == (3, 100, 500)
    assert sr.action_at(segs, 501) == (None, None, None)
