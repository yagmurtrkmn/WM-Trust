"""Clean-fidelity aggregate on synthetic per-clip records."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load_script(rel):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = load_script("experiments/clean_fidelity/score_clean.py")


def fake_per(n=6, seed=0):
    rng = np.random.default_rng(seed)
    per = {}
    for i in range(n):
        rec = {"name": f"clip_{i}", "action": "knotting" if i < 2 else "needlePuncture", "curves": {}}
        for row, base in (("gen", 16.0), ("frozen", 17.0), ("frozen_gen", 17.1)):
            p = list(base + rng.normal(size=5))
            s = list(0.6 + 0.1 * rng.random(5))
            lp = list(0.3 + 0.1 * rng.random(5))
            rec["curves"][row] = {"psnr": p, "ssim": s, "lpips": lp}
            rec[row] = {"psnr": float(np.mean(p)), "ssim": float(np.mean(s)), "lpips": float(np.mean(lp))}
        rec["gen_allframes"] = {m: rec["gen"][m] for m in ("psnr", "ssim", "lpips")}
        for side in ("gen", "real"):
            rec[f"flow_{side}"] = {
                "total": 1 + rng.random(),
                "camera": 0.1 * rng.random(),
                "object": rng.random(),
            }
            rec[f"flicker_{side}"] = 0.01 * rng.random()
        for side in ("gen", "real", "frozen"):
            rec[f"cons_{side}"] = {"subject": 0.9 + 0.1 * rng.random(), "background": 0.95}
        per[f"round2/clip_{i}"] = rec
    return per


def test_summarise():
    per = fake_per()
    full = sc.summarise(per)
    k = "round2/clip_3"
    assert per[k]["gen"]["mse"] == float(
        np.mean(255.0**2 / 10 ** (np.array(per[k]["curves"]["gen"]["psnr"]) / 10))
    )
    assert list(full["skill"]) == ["lpips", "ssim", "mse"]
    g, f = full["gen"]["lpips"], full["frozen"]["lpips"]
    assert full["skill"]["lpips"] == (g - f) / (0.0 - f)
    assert full["n"] == 6 and full["gen_beats_frozen"]["n"] == 6
    assert {a: v["n"] for a, v in full["by_action"].items()} == {"knotting": 2, "needlePuncture": 4}
    lo, hi = full["ci"]["gen_psnr"]
    assert lo <= full["gen"]["psnr"] <= hi
    fg = sum(r["flow_gen"]["total"] for r in per.values())
    fr = sum(r["flow_real"]["total"] for r in per.values())
    assert abs(full["mr"] - fg / fr) < 1e-12


def test_report_is_a_fixed_point(tmp_path, monkeypatch):
    per = fake_per()
    full = sc.summarise(copy.deepcopy(per))
    full["fvd_i3d"] = {"gen": 900.0, "frozen": 1900.0, "n": 6, "unstable_small_n": True}
    src = tmp_path / "clean_fidelity.json"
    src.write_text(json.dumps({"aggregate": full, "per_clip": per}, indent=1, default=float) + "\n")
    out = tmp_path / "again.json"
    monkeypatch.setattr(sys, "argv", ["score_clean.py", "report", "--in", str(src), "--out", str(out)])
    sc.main()
    again = json.loads(out.read_text())
    assert again["aggregate"] == json.loads(json.dumps(full, default=float))
    # a second pass over its own output changes nothing, byte for byte
    monkeypatch.setattr(
        sys, "argv", ["score_clean.py", "report", "--in", str(out), "--out", str(tmp_path / "b.json")]
    )
    sc.main()
    assert (tmp_path / "b.json").read_text() == out.read_text()
