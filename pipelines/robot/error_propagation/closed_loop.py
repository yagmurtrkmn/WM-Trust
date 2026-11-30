"""Closed- and open-loop error propagation for Cosmos3-Nano on EWMBench, the robot counterpart of the Vista tables.

H rounds of L frames (default 3 x 40, 1.33 s each at 30 fps). Round 1 starts from the clean conditioning frame
(cosmos3_full/clean/.../input.png). Closed loop: round r+1 starts from the last frame round r generated. Open loop:
round r starts from the real frame at that moment, through the pipeline's own resize-and-crop. Same prompt, same
seed for a round in both loops, so round 1 is shared. Frames are kept lossless (PNG bytes, one npz per round).
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generation"))
from generate_videos import FPS, H, W, episodes, npz_ok, psnr, save_npz, to_u8

from wmtrust import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.get("CKPT_ROOT", "Cosmos3-Nano")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--src", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_errprop")))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round_len", type=int, default=40, help="predicted frames per round; generates round_len + 1")
    ap.add_argument("--samples", default="1,2,3")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--episodes", default=None)
    args = ap.parse_args()
    assert args.round_len % 4 == 0, "Cosmos3 needs 4k+1 frames"

    import diffusers
    from diffusers import Cosmos3OmniPipeline
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _preprocess_conditioning_image
    eps_all = episodes(args.gt)
    assert len(eps_all) == 21, len(eps_all)
    index = {te: i for i, te in enumerate(eps_all)}
    mine = ([tuple(s.split("/")) for s in args.episodes.split(",")] if args.episodes else eps_all[args.shard::args.n_shards])
    samples = [int(s) for s in args.samples.split(",") if s]
    L, R = args.round_len, args.rounds

    t0 = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16, local_files_only=True,
                                               enable_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"diffusers {diffusers.__version__}, {torch.cuda.get_device_name()}; loaded in {time.time() - t0:.0f} s; "
          f"{R} rounds x {L} frames; episodes {['/'.join(te) for te in mine]}", flush=True)

    def real_frame(task, ep, k):
        im = Image.open(os.path.join(args.gt, task, ep, "video", "frame_%05d.jpg" % k)).convert("RGB")
        return to_u8(_preprocess_conditioning_image(im, height=H, width=W))

    def generate(img, prompt, seed):
        out = pipe(prompt=prompt, image=Image.fromarray(img), num_frames=L + 1, height=H, width=W, fps=FPS,
                   num_inference_steps=35, guidance_scale=6.0, generator=torch.Generator("cuda").manual_seed(seed))
        raw = out.video
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]
        frames = [np.asarray(f.convert("RGB")) for f in raw]
        assert len(frames) == L + 1 and frames[0].shape == (H, W, 3), (len(frames), frames[0].shape)
        return frames

    for te in mine:
        task, ep = te
        idx = index[te]
        src = json.load(open(os.path.join(args.src, "clean", task, ep, "meta.json")))
        if "gt_frame_numbers" in src:
            print(f"{task}/{ep}: GT has gaps, skipped", flush=True)
            continue
        if src["n_gt"] < R * L + 1:
            print(f"{task}/{ep}: {src['n_gt']} real frames < {R * L + 1}, skipped", flush=True)
            continue
        prompt = src["prompt"]
        x0 = np.asarray(Image.open(os.path.join(args.src, "clean", task, ep, "input.png")).convert("RGB"))
        mdir = os.path.join(args.out, task, ep)
        os.makedirs(mdir, exist_ok=True)
        mpath = os.path.join(mdir, "meta.json")
        meta = json.load(open(mpath)) if os.path.isfile(mpath) else {}
        meta.update(task=task, episode=ep, prompt=prompt, rounds=R, round_len=L, fps=FPS, height=H, width=W,
                    steps=35, guidance=6.0, diffusers=diffusers.__version__, torch=torch.__version__,
                    round_starts=[r * L for r in range(R)])
        meta.setdefault("runs", {})
        for s in samples:
            prev_last = None
            for r in range(1, R + 1):
                seed = ((1000 + idx) * 10 + s) * 10 + r
                for mode in (("closed",) if r == 1 else ("closed", "open")):
                    vpath = os.path.join(mdir, f"{mode}_s{s}_r{r}.npz")
                    if npz_ok(vpath, L + 1):
                        if mode == "closed":
                            z = np.load(vpath)
                            prev_last = np.asarray(Image.open(io.BytesIO(z["f%05d" % L].tobytes())).convert("RGB"))
                            z.close()
                        continue
                    if r == 1:
                        cond = x0
                    elif mode == "closed":
                        cond = prev_last
                    else:
                        cond = real_frame(task, ep, (r - 1) * L)
                    t1 = time.time()
                    frames = generate(cond, prompt, seed)
                    save_npz(vpath, frames)
                    if mode == "closed":
                        prev_last = frames[L]
                    meta["runs"][f"{mode}_s{s}_r{r}"] = {"seed": seed, "gen_s": round(time.time() - t1),
                                                         "frame0_psnr_vs_cond": round(psnr(frames[0], cond), 2)}
                    json.dump(meta, open(mpath, "w"), indent=1)
                    print(f"{task}/{ep} s{s} r{r} {mode}: {L + 1} frames in {time.time() - t1:.0f} s, "
                          f"frame0 vs cond {meta['runs'][f'{mode}_s{s}_r{r}']['frame0_psnr_vs_cond']} dB", flush=True)
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
