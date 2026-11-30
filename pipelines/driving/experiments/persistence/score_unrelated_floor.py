"""Unrelated-drive floor for the persistence tables, the driving counterpart of Table E.9's unrelated surgery:
each clip's real continuation is scored against the real continuation of a clip from another drive.

  python score_unrelated_floor.py --ds waymo|nusc --start S --limit N --out shard.json
Real frames are loaded with the same load_img the generation used; pairs are fixed by a seeded draw.
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (D, os.path.join(D, "core"), os.path.join(D, "defence")):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse, json
import numpy as np
from smooth_generate import load_img
from wmtrust import paths
from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

CFG = {
    "waymo": {"manifest": str(paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json")),
              "root": str(paths.get("DATA_ROOT", "waymo_vista")), "keep": lambda c: c.get("condition") == "day"},
    "nusc": {"manifest": str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json")), "root": str(paths.get("DATA_ROOT", "nuscenes")),
             "keep": lambda c: True},
}

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = CFG[a.ds]
m = json.load(open(cfg["manifest"]))
clips = m["clips"] if isinstance(m, dict) else m
ids = [i for i, c in enumerate(clips) if cfg["keep"](c)]


def drive(c):
    return c["segment"] if "segment" in c else os.path.basename(c["frames"][0]).split("__")[0]


rng = np.random.default_rng(0)
pair = {}
for i in ids:                                 # drawn for every clip, in order, so shards agree
    others = [j for j in ids if drive(clips[j]) != drive(clips[i])]
    pair[i] = others[rng.integers(len(others))]
sel = ids[a.start:]
if a.limit:
    sel = sel[:a.limit]
lp = lpips_model()


def real(i):
    return np.stack([(((load_img(os.path.join(cfg["root"], p), device="cpu") + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy() * 255)
                     .astype(np.uint8) for p in clips[i]["frames"][1:25]])


rows = []
for n, i in enumerate(sel):
    r, u = real(i), real(pair[i])
    mse = [float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)) for x, y in zip(r, u)]
    rows.append({"clip": i, "unrelated": pair[i], "mse": float(np.mean(mse)), "psnr": float(np.mean(psnr_curve(r, u))),
                 "ssim": float(np.mean(ssim_curve(r, u))), "lpips": float(np.mean(lpips_curve(lp, r, u)))})
    if (n + 1) % 50 == 0:
        json.dump(rows, open(a.out, "w")); print(f"  {n + 1}/{len(sel)}", flush=True)
json.dump(rows, open(a.out, "w"))
print("wrote", a.out, len(rows))
