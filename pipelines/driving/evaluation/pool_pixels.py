"""Pool the score_pixels.py outputs: mean PSNR / SSIM / LPIPS per arm of H.19 / I.23, written to
rescore/{ds}_summary.json for the local splice into the tex tables. The unsharded file
{ds}_{arm}.json and the shard files {ds}_{arm}_s*.json are merged and deduplicated by clip;
the printed n must equal the table's clip count (959 nuScenes, 1,261 Waymo) before splicing.

  python pool_pixels.py nusc|waymo
"""
import glob, json, os, sys

from wmtrust import paths
O = str(paths.get("OUT_ROOT", "rescore"))
ds = sys.argv[1]
arms = ["clean", "noise", "clip", "vae", "both", "clean_den", "noise_den", "clip_den", "vae_den", "both_den"]
out = {}
for a in arms:
    rows, seen = [], set()
    for f in [f"{O}/{ds}_{a}.json"] + sorted(glob.glob(f"{O}/{ds}_{a}_s*.json")):
        if not os.path.exists(f):
            continue
        for r in json.load(open(f)):
            if r["clip"] not in seen:
                seen.add(r["clip"]); rows.append(r)
    if not rows:
        print(a, "missing"); continue
    n = len(rows)
    out[a] = {"n": n, "psnr": sum(r["psnr"] for r in rows) / n, "ssim": sum(r["ssim"] for r in rows) / n,
              "lpips": sum(r["lpips"] for r in rows) / n, "clips": sorted(seen)}
    print(f"{a:10s} n={n:4d} psnr {out[a]['psnr']:.3f} ssim {out[a]['ssim']:.4f} lpips {out[a]['lpips']:.4f}")
json.dump(out, open(f"{O}/{ds}_summary.json", "w"))
print("wrote", f"{O}/{ds}_summary.json")
