"""Tier-A report: clip lists, the --clips subset, and the pooled results on synthetic records."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def load_script(rel):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ta = load_script("experiments/tier_a/score_tier_a.py")


def fake_clip(rng, name, video):
    """A score record, its npz arrays and its prep record, with the keys the report reads."""
    rows = {}
    for r in ta.ROWS:
        base = {"frozen": 17.0, "floor": 13.5}.get(r, 16.0 - 6.0 * (r == "pgd8"))
        rows[r] = {
            "psnr": base + rng.normal(),
            "ssim": 0.6 + 0.05 * rng.random(),
            "lpips": 0.35 + 0.4 * (r == "pgd8") + 0.02 * rng.random(),
            "mse": 1500 + 100 * rng.random(),
        }
    rec = {
        "name": name,
        "video": video,
        "vs_real": rows,
        "vs_clean": {c: list(0.2 + 0.5 * (c == "pgd8") + 0.01 * rng.random(4)) for c in ta.CONDS[1:]},
        "flow": {
            r: {"total": 1 + rng.random(), "object": rng.random(), "camera": 0.1 * rng.random()}
            for r in ("real",) + ta.CONDS
        },
        "flicker": {r: 0.01 * rng.random() for r in ("real",) + ta.CONDS},
        "consistency": {
            r: {"subject": 0.9 + 0.05 * rng.random(), "background": 0.95} for r in ("real",) + ta.CONDS
        },
    }
    npz = {}
    for r in ta.EMB:
        npz[f"dino_{r}"] = rng.normal(size=(12, 6)).astype(np.float16)
        npz[f"clip_{r}"] = rng.normal(size=(12, 6)).astype(np.float16)
    for r in ta.EMB + ("frozen",):
        npz[f"i3d_{r}"] = rng.normal(size=3)
        npz[f"mae_{r}"] = rng.normal(size=3)
    prep = {c: {"input_psnr": float("inf") if c == "clean" else 34.0, "rel_disp": 0.5} for c in ta.CONDS}
    return rec, npz, prep


@pytest.fixture(scope="module")
def clips():
    rng = np.random.default_rng(1)
    names = [f"clip_{i:02d}" for i in range(8)]
    videos = ["video_41", "video_41", "video_42", "video_42", "video_43", "video_43", "video_44", "video_44"]
    out = {n: fake_clip(rng, n, v) for n, v in zip(names, videos, strict=True)}
    return out


def write_scores(tmp_path, clips):
    scores = tmp_path / "scores"
    scores.mkdir()
    for n, (rec, npz, _) in clips.items():
        (scores / f"{n}.json").write_text(json.dumps(rec) + "\n")
        np.savez_compressed(scores / f"{n}.npz", **npz)
    prep = tmp_path / "prep.json"
    prep.write_text(json.dumps({n: p for n, (_, _, p) in clips.items()}))
    return scores, prep


def test_read_clip_list(tmp_path):
    f = tmp_path / "clips_x.txt"
    f.write_text("# header\n\nclip_a\nclip_b  # note\n  clip_c\n")
    assert ta.read_clip_list(f) == ["clip_a", "clip_b", "clip_c"]
    f.write_text("clip_a\nclip_a\n")
    with pytest.raises(ValueError):
        ta.read_clip_list(f)


def test_paper28_list_is_round4_clips():
    names = ta.read_clip_list(REPO / "experiments/tier_a/clips_paper28.txt")
    man = {m["name"]: m for m in json.loads((REPO / "results/round4/manifest.json").read_text())}
    assert len(names) == 28 and set(names) <= set(man)
    assert len({man[n]["video"] for n in names}) == 9


def test_default_results_name():
    assert ta.default_results(None).name == "tierA_results.json"
    assert ta.default_results(Path("x/clips_paper28.txt")).name == "tierA_results_paper28.json"


def test_results_structure(clips):
    per = {n: c[0] for n, c in clips.items()}
    res = ta.results(per, {n: c[1] for n, c in clips.items()}, {n: c[2] for n, c in clips.items()})
    assert res["n"] == 8 and res["procedures"] == {f"video_4{i}": 2 for i in range(1, 5)}
    assert list(res["rows"]) == list(ta.ROWS) + ["real"]
    assert res["rows"]["frozen"]["skill"] == {"mse": 0.0, "ssim": 0.0, "lpips": 0.0}
    assert res["rows"]["pgd8"]["broken"] == 8 and res["rows"]["rand8"]["broken"] == 0
    assert res["rows"]["clean"]["input_psnr"] is None and res["rows"]["rand8"]["input_psnr"] == 34.0
    lo, hi = res["rows"]["clean"]["ci"]["psnr"]["procedure"]
    assert lo <= res["rows"]["clean"]["psnr"] <= hi
    assert set(res["fvd"]["i3d"]) == set(ta.CONDS) | {"frozen"}
    assert res["scene"]["dino"]["n"] == 8


def test_report_subset_equals_results_of_subset(tmp_path, clips, monkeypatch):
    scores, prep = write_scores(tmp_path, clips)
    keep = ["clip_00", "clip_01", "clip_02", "clip_04", "clip_06", "clip_07"]
    lst = tmp_path / "clips_sub.txt"
    lst.write_text("# subset\n" + "\n".join(reversed(keep)) + "\n")  # order in the file does not matter
    out = tmp_path / "res.json"
    argv = [
        "score_tier_a.py",
        "report",
        "--scores",
        str(scores),
        "--prep",
        str(prep),
        "--clips",
        str(lst),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    ta.main()
    sub = {n: clips[n] for n in keep}
    npz = {n: dict(np.load(scores / f"{n}.npz")) for n in keep}
    expected = ta.results(
        {n: json.loads(json.dumps(c[0])) for n, c in sub.items()}, npz, {n: c[2] for n, c in sub.items()}
    )
    assert out.read_text() == json.dumps(expected, indent=1, default=float) + "\n"
    assert json.loads(out.read_text())["n"] == 6


def test_report_refuses_unscored_clips(tmp_path, clips, monkeypatch):
    scores, prep = write_scores(tmp_path, clips)
    lst = tmp_path / "clips_bad.txt"
    lst.write_text("clip_00\nclip_99\n")
    argv = [
        "score_tier_a.py",
        "report",
        "--scores",
        str(scores),
        "--prep",
        str(prep),
        "--clips",
        str(lst),
        "--out",
        str(tmp_path / "r.json"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="clip_99"):
        ta.main()
