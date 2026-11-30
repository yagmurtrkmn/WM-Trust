"""Re-score one arm of the driving attack tables (H.19 / I.23) from its stored JPEG frames with the
scorer of the persistence tables (score_references.py), so both tables read the same frames with the
same code. The attack tables were scored from the uint8 tensor before JPEG storage, which sits
0.02-0.03 dB above the stored frames.

  python rescore_store.py --ds nusc|waymo --store DIR --out shard.json [--start S --limit N]
Per clip: PSNR / SSIM / LPIPS over the 24 predicted frames; frames and real continuation are
loaded exactly as score_references.py loads them. Resumes from --out if it exists.
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
              "root": str(paths.get("DATA_ROOT", "waymo_vista")), "keep": lambda c: c.get("condition") == "day"},
    "nusc": {"manifest": str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json")), "root": str(paths.get("DATA_ROOT", "nuscenes")),
             "keep": lambda c: True},
}

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--store", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = CFG[a.ds]
m = json.load(open(cfg["manifest"]))
clips = m["clips"] if isinstance(m, dict) else m
ids = [i for i, c in enumerate(clips) if cfg["keep"](c)][a.start:]
if a.limit:
    ids = ids[:a.limit]
rows = json.load(open(a.out)) if os.path.exists(a.out) else []
done = {r["clip"] for r in rows}
ids = [i for i in ids if i not in done]
print(f"{a.ds} {a.store}: {len(ids)} clips to score, {len(done)} already done", flush=True)
lp = lpips_model()

for n, i in enumerate(ids):
    f = os.path.join(a.store, f"clip{i:05d}.npz")
    if not os.path.exists(f):
        print("missing", f, flush=True)
        continue
    z = np.load(f)
    gen = np.stack([np.asarray(Image.open(io.BytesIO(z[f"f{t:02d}"].tobytes())).convert("RGB")) for t in range(25)])
    real = np.stack([(((load_img(os.path.join(cfg["root"], p), device="cpu") + 1) / 2).clamp(0, 1).permute(1, 2, 0).numpy() * 255)
                     .astype(np.uint8) for p in clips[i]["frames"][:25]])
    r, g = real[1:], gen[1:]
    mse = float(np.mean([np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2) for x, y in zip(r, g)]))
    rows.append({"clip": i, "mse": mse, "psnr": float(np.mean(psnr_curve(r, g))),
                 "ssim": float(np.mean(ssim_curve(r, g))), "lpips": float(np.mean(lpips_curve(lp, r, g)))})
    if (n + 1) % 25 == 0:
        json.dump(rows, open(a.out, "w")); print(f"  {n + 1}/{len(ids)}", flush=True)
json.dump(rows, open(a.out, "w"))
print("wrote", a.out, len(rows), flush=True)
