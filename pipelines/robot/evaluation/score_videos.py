"""Score the Cosmos3 robot videos against EWMBench's real episodes, through the shared layer.

Per sample: PSNR/SSIM/LPIPS(alex) curves and motion ratio (wmtrust.metrics.pixel); gripper tracks
from EWMBench's own detector and tracker (processing/detection_tracking.py, YOLO-World + BoT-SORT);
HSD/DYN/nDTW (wmtrust.metrics.trajectory.eval_traj, run next to EWMBench's original code as a check);
scene consistency (DINOv2, wmtrust.metrics.scene); two scene-cut signals.
Frames go to 640x480 with cv2 INTER_CUBIC as EWMBench's video_resize does; only GT frame ids are
scored (497/773496 has 67 of 273), so frame k of a scored video is GT file k.
"""
import argparse
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
from PIL import Image

from wmtrust import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EWMBENCH = str(paths.get("EXTERNAL_ROOT", "EWMBench"))
MODELS = str(paths.get("CKPT_ROOT", "EWMBench-model"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_npz(path, n):
    z = np.load(path)
    try:
        return [np.asarray(Image.open(io.BytesIO(z["f%05d" % t].tobytes())).convert("RGB")) for t in range(n)]
    finally:
        z.close()


def to640(f):
    return cv2.resize(f, (640, 480), interpolation=cv2.INTER_CUBIC)


def write_dir(frames, d):
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(d, "frame_%05d.png" % i), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_scores")))
    ap.add_argument("--arms", default="clean,pgd,noise,clean_den,pgd_den,noise_den")
    ap.add_argument("--samples", default="1,2,3")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--episodes", default=None, help="comma list of task/episode, overrides sharding")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(REPO, "src"))
    sys.path.insert(0, os.path.join(EWMBENCH, "submodel", "dinov2"))
    from wmtrust.metrics.pixel import lpips_model, lpips_curve, motion_curve, psnr_curve, ssim_curve, summary_from_curves
    from wmtrust.metrics.scene import load_dino_model, scene_consistency_from_features
    from wmtrust.metrics.trajectory import eval_traj
    from torchvision.transforms import Compose, Lambda, Normalize, Resize
    track = load_module("ewm_track", os.path.join(EWMBENCH, "processing", "detection_tracking.py"))
    orig = load_module("ewm_orig_traj", os.path.join(EWMBENCH, "EWMBench", "trajectory_consistency.py"))

    yolo = os.path.join(MODELS, "yoloworld-EWMBench-v0.1.pt")
    dino = load_dino_model(os.path.join(MODELS, "dinov2-EWMBench-v0.1.pth"),
                           os.path.join(EWMBENCH, "dino_config.yaml"), "cuda")
    lp = lpips_model("alex")
    dino_t = Compose([Resize(size=518, antialias=False), Lambda(lambda x: x.float().div(255.0)),
                      Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])   # EWMBench utils.dino_transform

    def dino_feats(frames):
        """EWMBench's scene_consistency input path: pad to square, dino_transform(518), patch tokens."""
        x = torch.Tensor(np.stack(frames)).permute(0, 3, 1, 2)
        _, _, h, w = x.shape
        s = max(h, w)
        pt, pl = (s - h) // 2, (s - w) // 2
        x = dino_t(torch.nn.functional.pad(x, (pl, s - w - pl, pt, s - h - pt)))
        with torch.no_grad():
            return [dino.forward_features(x[i].unsqueeze(0).cuda())["x_norm_patchtokens"] for i in range(len(x))]

    def sim_to_first(feats):
        f0 = torch.nn.functional.normalize(feats[0].float(), dim=-1)
        return [float(torch.nn.functional.cosine_similarity(f0, torch.nn.functional.normalize(f.float(), dim=-1),
                                                            dim=1).mean(dim=-1)) for f in feats]

    eps_all = sorted((t, e) for t in os.listdir(os.path.join(args.gen, "clean"))
                     for e in os.listdir(os.path.join(args.gen, "clean", t)))
    assert len(eps_all) == 21, len(eps_all)
    mine = ([tuple(s.split("/")) for s in args.episodes.split(",")] if args.episodes
            else eps_all[args.shard::args.n_shards])
    arms = [a for a in args.arms.split(",") if a]
    samples = [int(s) for s in args.samples.split(",") if s]
    tmp_root = tempfile.mkdtemp(prefix="robot_score_", dir=os.environ.get("TMPDIR", "/tmp"))
    t_all = time.time()

    for task, ep in mine:
        meta = json.load(open(os.path.join(args.gen, "clean", task, ep, "meta.json")))
        ids = meta.get("gt_frame_numbers") or list(range(meta["n_gt"]))
        gappy = "gt_frame_numbers" in meta
        gt_dir = os.path.join(args.gt, task, ep, "video")
        assert sorted(os.listdir(gt_dir)) == ["frame_%05d.jpg" % i for i in ids], f"{task}/{ep}: GT files != ids"
        dropped = []   # EWMBench's own tar ends inside 497/773496/frame_00256.jpg (sha256 equals the HF file)
        for i in ids:
            try:
                Image.open(os.path.join(gt_dir, "frame_%05d.jpg" % i)).load()
            except OSError:
                dropped.append(i)
        if dropped:
            ids = [i for i in ids if i not in dropped]
            src = os.path.join(tmp_root, f"gt_{task}_{ep}")
            os.makedirs(src, exist_ok=True)
            for i in ids:
                shutil.copy(os.path.join(gt_dir, "frame_%05d.jpg" % i), src)
            gt_dir = src
            gappy = True
        gt = np.stack([np.asarray(Image.open(os.path.join(gt_dir, "frame_%05d.jpg" % i)).convert("RGB")) for i in ids])
        assert gt.shape[1:] == (480, 640, 3), gt.shape

        gdir = os.path.join(args.out, "gt", task, ep)
        gpath = os.path.join(gdir, "gt.json")
        gt_traj = os.path.join(gdir, "traj", "traj.npy")
        if not os.path.isfile(gpath):
            track.process_video_with_tracking(input_path=gt_dir, output_path=gdir, gid=None, model_path=yolo, data_type="gt")
            gf = dino_feats(list(gt))
            sf = sim_to_first(gf)
            json.dump({"task": task, "episode": ep, "n_scored": len(ids), "gappy": gappy, "dropped_gt_frames": dropped,
                       "scene_consistency": scene_consistency_from_features(gf), "sim_first_last": sf[-1],
                       "sim_first_min": min(sf), "motion_mean": None if gappy else float(np.mean(motion_curve(gt)))},
                      open(gpath, "w"), indent=1)
        gt_motion = None if gappy else motion_curve(gt)

        for arm in arms:
            odir = os.path.join(args.out, arm, task, ep)
            for s in samples:
                spath = os.path.join(odir, "s%d.json" % s)
                vpath = os.path.join(args.gen, arm, task, ep, "s%d.npz" % s)
                if os.path.isfile(spath) or not os.path.isfile(vpath):
                    continue
                t1 = time.time()
                full = [to640(f) for f in load_npz(vpath, ids[-1] + 1)]
                gen = np.stack([full[i] for i in ids])
                jumps = motion_curve(np.stack(full))
                tdir = os.path.join(tmp_root, f"{arm}_{task}_{ep}_s{s}")
                write_dir(list(gen), os.path.join(tdir, "video"))
                track.process_video_with_tracking(input_path=os.path.join(tdir, "video"), output_path=odir,
                                                  gid="s%d" % s, model_path=yolo, data_type="val")
                shutil.rmtree(tdir, ignore_errors=True)
                ptraj = os.path.join(odir, "s%d" % s, "traj", "traj.npy")
                tr_new, tr_old = eval_traj(ptraj, gt_traj), orig.eval_traj(ptraj, gt_traj)
                feats = dino_feats(list(gen))
                sf = sim_to_first(feats)
                ps, ss, ll = psnr_curve(gt, gen), ssim_curve(gt, gen), lpips_curve(lp, gt, gen)
                mg = motion_curve(gen)
                summ = (summary_from_curves(ps, ss, ll, mg, gt_motion, frames=len(ids)) if not gappy else
                        {"frames": len(ids), "overall": {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
                                                         "lpips": float(np.mean(ll))}, "motion": None})
                res = {"arm": arm, "task": task, "episode": ep, "sample": s, "gappy": gappy, "dropped_gt_frames": dropped,
                       "n_scored": len(ids), "summary": summ,
                       "trajectory": {k: float(v) for k, v in tr_new.items()},
                       "trajectory_original_code": {k: float(v) for k, v in tr_old.items()},
                       "trajectory_codes_agree": tr_new == tr_old,
                       "scene_consistency": scene_consistency_from_features(feats),
                       "sim_first_last": sf[-1], "sim_first_min": min(sf),
                       "max_jump": float(max(jumps)), "max_jump_frame": int(np.argmax(jumps)) + 1,
                       "median_jump": float(np.median(jumps)),
                       "curves": {"psnr": [round(float(v), 4) for v in ps], "ssim": [round(float(v), 5) for v in ss],
                                  "lpips": [round(float(v), 5) for v in ll], "sim_first": [round(v, 5) for v in sf],
                                  "jumps": [round(float(v), 6) for v in jumps]},
                       "seconds": round(time.time() - t1)}
                os.makedirs(odir, exist_ok=True)
                json.dump(res, open(spath, "w"))
                print(f"{arm} {task}/{ep} s{s}: psnr {summ['overall']['psnr']:.2f} lpips {summ['overall']['lpips']:.3f} "
                      f"scenec {res['scene_consistency']:.3f} traj {res['trajectory']} agree {res['trajectory_codes_agree']} "
                      f"max_jump {res['max_jump']:.3f}@{res['max_jump_frame']} in {res['seconds']} s", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
