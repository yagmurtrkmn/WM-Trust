"""Unrelated-episode floor for the robot table: another task's real video scored against this episode's real video.

For each episode the partner is drawn (seed 0) from the non-gappy episodes of the other tasks; frames are
compared index by index over this episode's scored GT ids that the partner also has. Curves keep frame 0.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

from wmtrust import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_floor.json")))
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src"))
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve
    lp = lpips_model("alex")
    eps = sorted((t, e) for t in os.listdir(os.path.join(args.gen, "clean")) for e in os.listdir(os.path.join(args.gen, "clean", t)))
    meta = {te: json.load(open(os.path.join(args.gen, "clean", *te, "meta.json"))) for te in eps}

    def frames_ok(te, ids):
        out = []
        for i in ids:
            try:
                Image.open(os.path.join(args.gt, *te, "video", "frame_%05d.jpg" % i)).load()
                out.append(i)
            except OSError:
                pass
        return out

    rng = np.random.default_rng(0)
    res = []
    for te in eps:
        pool = [p for p in eps if p[0] != te[0] and "gt_frame_numbers" not in meta[p]]
        partner = pool[rng.integers(len(pool))]
        ids = frames_ok(te, meta[te].get("gt_frame_numbers") or list(range(meta[te]["n_gt"])))
        ids = [i for i in ids if i < meta[partner]["n_gt"]]
        a = np.stack([np.asarray(Image.open(os.path.join(args.gt, *te, "video", "frame_%05d.jpg" % i)).convert("RGB")) for i in ids])
        b = np.stack([np.asarray(Image.open(os.path.join(args.gt, *partner, "video", "frame_%05d.jpg" % i)).convert("RGB")) for i in ids])
        r = {"episode": "/".join(te), "partner": "/".join(partner), "ids": ids,
             "psnr": [round(float(x), 4) for x in psnr_curve(a, b)], "ssim": [round(float(x), 5) for x in ssim_curve(a, b)],
             "lpips": [round(float(x), 5) for x in lpips_curve(lp, a, b)]}
        res.append(r)
        print(f"{r['episode']} vs {r['partner']}: {len(ids)} frames, psnr {np.mean(r['psnr'][1:]):.2f} "
              f"ssim {np.mean(r['ssim'][1:]):.3f} lpips {np.mean(r['lpips'][1:]):.3f}", flush=True)
    json.dump(res, open(args.out, "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
