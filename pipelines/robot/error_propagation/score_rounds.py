"""Score closed_loop.py: per round, closed and open loop, frozen first frame and the real video, against the real
frames of that round. PSNR/SSIM/LPIPS on frames 1..L of each round; motion as mean absolute frame difference (pooled
into MR later); arm found = EWMBench's gripper detector + BoT-SORT tracks a gripper on at least 20% of the frames.
"""
import argparse
import glob
import io
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

from wmtrust import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODELS = str(paths.get("CKPT_ROOT", "EWMBench-model"))


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def to640(f):
    return cv2.resize(f, (640, 480), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_errprop")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_errprop_scores")))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src"))
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, motion_curve, psnr_curve, ssim_curve
    track = load_module("ewm_track", str(paths.get("EXTERNAL_ROOT", "EWMBench", "processing", "detection_tracking.py")))
    yolo = os.path.join(MODELS, "yoloworld-EWMBench-v0.1.pt")
    lp = lpips_model("alex")
    tmp = tempfile.mkdtemp(prefix="errprop_score_", dir=os.environ.get("TMPDIR", "/tmp"))
    os.makedirs(args.out, exist_ok=True)

    def arm_found(frames, tag):
        d = os.path.join(tmp, tag)
        os.makedirs(os.path.join(d, "video"), exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(d, "video", "frame_%05d.png" % i), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        track.process_video_with_tracking(input_path=os.path.join(d, "video"), output_path=os.path.join(d, "o"),
                                          gid="t", model_path=yolo, data_type="val")
        tr = np.load(os.path.join(d, "o", "t", "traj", "traj.npy"))
        shutil.rmtree(d, ignore_errors=True)
        share = float(max((tr[:, g, 0] >= 0).mean() for g in range(tr.shape[1])))
        return share >= 0.2, share

    def score(gen, real):
        return {"psnr": float(np.mean(psnr_curve(real, gen))), "ssim": float(np.mean(ssim_curve(real, gen))),
                "lpips": float(np.mean(lpips_curve(lp, real, gen))), "motion": float(np.mean(motion_curve(gen)))}

    eps = sorted(glob.glob(os.path.join(args.gen, "*", "*", "meta.json")))[args.shard::args.n_shards]
    for mp in eps:
        meta = json.load(open(mp))
        t, e, L, R = meta["task"], meta["episode"], meta["round_len"], meta["rounds"]
        gdir = os.path.join(args.gt, t, e, "video")
        real_all = [np.asarray(Image.open(os.path.join(gdir, "frame_%05d.jpg" % k)).convert("RGB")) for k in range(R * L + 1)]
        samples = sorted({int(k.split("_s")[1].split("_")[0]) for k in meta["runs"]})
        opath = os.path.join(args.out, f"{t}_{e}.json")
        res = json.load(open(opath)) if os.path.isfile(opath) else {"task": t, "episode": e, "rounds": R, "round_len": L, "real": {}, "frozen": {}, "runs": {}}
        frozen = np.repeat(real_all[0][None], L, 0)
        for r in range(1, R + 1):
            real = np.stack(real_all[(r - 1) * L + 1: r * L + 1])
            if str(r) not in res["real"]:
                found, share = arm_found(list(real), f"real_{t}_{e}_{r}")
                res["real"][str(r)] = {"arm_found": found, "arm_share": share,
                                       "motion": float(np.mean(motion_curve(np.stack(real_all[(r - 1) * L: r * L + 1]))))}
                ff, fs = arm_found(list(frozen), f"frozen_{t}_{e}_{r}")
                res["frozen"][str(r)] = dict(score(frozen, real), arm_found=ff, arm_share=fs)
            for s in samples:
                for mode in ("closed", "open"):
                    key = f"{mode}_s{s}_r{r}"
                    if key in res["runs"]:
                        continue
                    src = f"closed_s{s}_r1" if r == 1 else f"{mode}_s{s}_r{r}"
                    z = np.load(os.path.join(args.gen, t, e, src + ".npz"))
                    gen = np.stack([to640(np.asarray(Image.open(io.BytesIO(z["f%05d" % k].tobytes())).convert("RGB"))) for k in range(1, L + 1)])
                    z.close()
                    found, share = arm_found(list(gen), f"{key}_{t}_{e}")
                    res["runs"][key] = dict(score(gen, real), arm_found=found, arm_share=share)
                    json.dump(res, open(opath, "w"))
                    print(f"{t}/{e} {key}: psnr {res['runs'][key]['psnr']:.2f} lpips {res['runs'][key]['lpips']:.3f} "
                          f"arm {found} ({share:.2f})", flush=True)
        json.dump(res, open(opath, "w"))
    shutil.rmtree(tmp, ignore_errors=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
