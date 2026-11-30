import numpy as np

from surgwm.metrics.scene import scene_collapse


def test_scene_collapse_detects_shared_scene():
    rng = np.random.default_rng(0)
    vids = ["v1", "v1", "v2", "v2", "v3", "v3"]
    shared = rng.normal(size=8)
    clean = [np.repeat(rng.normal(size=(1, 8)), 12, 0) for _ in vids]
    attacked = [np.repeat((shared + 0.01 * rng.normal(size=8))[None], 12, 0) for _ in vids]
    out = scene_collapse(vids, {"clean": clean, "pgd8": attacked}, rows=("clean", "pgd8"), compared=("pgd8",),
                         n_boot=50)  # fmt: skip
    assert out["n"] == 6
    assert out["cross_procedure_similarity"]["pgd8"] > 0.99
    assert out["pgd8_minus_clean"] > 0.5
    assert out["pgd8_nearer_other_patients_than_own_clean"] == 6
    lo, hi = out["pgd8_minus_clean_ci"]
    assert lo <= out["pgd8_minus_clean"] <= hi
