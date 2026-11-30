"""Vista against reference predictions, as Table E.9 does for Cosmos-H-Surgical: the real continuation
scored against itself, the input frame repeated (x0), Vista's own first frame repeated (x0 hat), and
Vista; per clip PSNR / SSIM / LPIPS over the 24 predicted frames, and the Persistence Skill of A.12.

  python score_references.py --ds waymo|nusc --start S --limit N --out shard.json
Generated frames are the stored clean arm of the published runs; real frames are loaded with the
same load_img the generation used.
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (D, os.path.join(D, "core"), os.path.join(D, "defence")):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse, io, json
import numpy as np
from PIL import Image
from smooth_generate import load_img
from wmtrust import paths
from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

CFG = {
    "waymo": {"manifest": str(paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json")),
              "root": str(paths.get("DATA_ROOT", "waymo_vista")),
              "frames": str(paths.get("OUT_ROOT", "waymo_results", "wall_frames", "clean")), "keep": lambda c: c.get("condition") == "day"},
    "nusc": {"manifest": str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json")), "root": str(paths.get("DATA_ROOT", "nuscenes")),
             "frames": str(paths.get("OUT_ROOT", "nusc_results", "natk_frames_clear", "clean")), "keep": lambda c: True},
}

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--frames", default=None, help="generated store to score instead of the published clean arm")
a = ap.parse_args()
cfg = CFG[a.ds]
m = json.load(open(cfg["manifest"]))
clips = m["clips"] if isinstance(m, dict) else m
ids = [i for i, c in enumerate(clips) if cfg["keep"](c)][a.start:]
if a.limit:
    ids = ids[:a.limit]
lp = lpips_model()


def stats(real, pred):
    mse = [float(np.mean((r.astype(np.float64) - p.astype(np.float64)) ** 2)) for r, p in zip(real, pred)]
    return {"mse": float(np.mean(mse)), "psnr": float(np.mean(psnr_curve(real, pred))),
            "ssim": float(np.mean(ssim_curve(real, pred))), "lpips": float(np.mean(lpips_curve(lp, real, pred)))}


rows = []
for n, i in enumerate(ids):
    z = np.load(os.path.join(a.frames or cfg["frames"], f"clip{i:05d}.npz"))
    gen = np.stack([np.asarray(Image.open(io.BytesIO(z[f"f{t:02d}"].tobytes())).convert("RGB")) for t in range(25)])
    real = np.stack([(((load_img(os.path.join(cfg["root"], p), device="cpu") + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy() * 255)
                     .astype(np.uint8) for p in clips[i]["frames"][:25]])
    r = real[1:]
    rows.append({"clip": i,
                 "vista": stats(r, gen[1:]),
                 "frozen_x0": stats(r, np.repeat(real[:1], 24, axis=0)),
                 "frozen_gen0": stats(r, np.repeat(gen[:1], 24, axis=0)),
                 "gen0_vs_input_psnr": float(psnr_curve(real[:1], gen[:1])[0])})
    if (n + 1) % 25 == 0:
        json.dump(rows, open(a.out, "w")); print(f"  {n + 1}/{len(ids)}", flush=True)
json.dump(rows, open(a.out, "w"))
print("wrote", a.out, len(rows))
