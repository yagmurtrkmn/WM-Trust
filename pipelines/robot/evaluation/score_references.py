"""Persistence references for the robot table: the input frame, and Cosmos's own first frame, held still.

Frozen x0 = the clean conditioning frame (input.png) resized like the generated frames; frozen gen0 =
frame 0 of each clean sample. PSNR/SSIM/LPIPS curves against the same GT ids score_videos.py scores,
frame 0 kept in the curves so the table can drop it.
"""
import argparse
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

from wmtrust import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def to640(f):
    return cv2.resize(f, (640, 480), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_persist")))
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src"))
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve
    lp = lpips_model("alex")
    os.makedirs(args.out, exist_ok=True)
    eps = sorted((t, e) for t in os.listdir(os.path.join(args.gen, "clean")) for e in os.listdir(os.path.join(args.gen, "clean", t)))
    assert len(eps) == 21, len(eps)
    for t, e in eps:
        opath = os.path.join(args.out, f"{t}_{e}.json")
        if os.path.isfile(opath):
            continue
        meta = json.load(open(os.path.join(args.gen, "clean", t, e, "meta.json")))
        ids = meta.get("gt_frame_numbers") or list(range(meta["n_gt"]))
        gdir = os.path.join(args.gt, t, e, "video")
        ok = []
        for i in ids:   # same drop rule as score_videos.py (EWMBench's tar truncates 497/773496/frame_00256.jpg)
            try:
                Image.open(os.path.join(gdir, "frame_%05d.jpg" % i)).load()
                ok.append(i)
            except OSError:
                pass
        gt = np.stack([np.asarray(Image.open(os.path.join(gdir, "frame_%05d.jpg" % i)).convert("RGB")) for i in ok])

        def curves(frame):
            v = np.repeat(frame[None], len(ok), 0)
            return {"psnr": [round(float(x), 4) for x in psnr_curve(gt, v)], "ssim": [round(float(x), 5) for x in ssim_curve(gt, v)],
                    "lpips": [round(float(x), 5) for x in lpips_curve(lp, gt, v)]}

        res = {"task": t, "episode": e, "ids": ok, "dropped": [i for i in ids if i not in ok],
               "frozen_x0": curves(to640(np.asarray(Image.open(os.path.join(args.gen, "clean", t, e, "input.png")).convert("RGB"))))}
        for s in (1, 2, 3):
            z = np.load(os.path.join(args.gen, "clean", t, e, "s%d.npz" % s))
            f0 = np.asarray(Image.open(io.BytesIO(z["f00000"].tobytes())).convert("RGB"))
            z.close()
            res["frozen_gen0_s%d" % s] = curves(to640(f0))
        json.dump(res, open(opath, "w"))
        fx = res["frozen_x0"]
        print(f"{t}/{e}: {len(ok)} frames; frozen x0 (frames 1..) psnr {np.mean(fx['psnr'][1:]):.2f} ssim {np.mean(fx['ssim'][1:]):.3f} "
              f"lpips {np.mean(fx['lpips'][1:]):.3f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
