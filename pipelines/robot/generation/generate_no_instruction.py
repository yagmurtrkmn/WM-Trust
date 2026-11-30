"""Cosmos3-Nano with an empty prompt on the saved clean and PGD inputs: does the scene still leave?

Diagnostic for generate_videos.py's PGD arm. Reads each arm's input.png from --src (never recomputes
the attack), keeps every generation setting and seed, and only drops the task prompt. Frames are
kept lossless (PNG bytes, one npz per sample) in the same layout as generate_videos.py.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_videos import FPS, H, W, episodes, n_request, npz_ok, psnr, save_npz

from wmtrust import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.get("CKPT_ROOT", "Cosmos3-Nano")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--src", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_noprompt")))
    ap.add_argument("--arms", default="clean,pgd")
    ap.add_argument("--samples", default="1")
    ap.add_argument("--episodes", required=True, help="comma list of task/episode")
    args = ap.parse_args()

    import diffusers
    from diffusers import Cosmos3OmniPipeline
    eps_all = episodes(args.gt)
    assert len(eps_all) == 21, len(eps_all)
    index = {te: i for i, te in enumerate(eps_all)}
    mine = [tuple(s.split("/")) for s in args.episodes.split(",")]
    arms = [a for a in args.arms.split(",") if a]
    samples = [int(s) for s in args.samples.split(",") if s]

    t0 = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16, local_files_only=True,
                                               enable_safety_checker=False).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"diffusers {diffusers.__version__}, {torch.cuda.get_device_name()}; loaded in {time.time() - t0:.0f} s", flush=True)

    for te in mine:
        task, ep = te
        seed = 1000 + index[te]
        for arm in arms:
            src = json.load(open(os.path.join(args.src, arm, task, ep, "meta.json")))
            img = np.asarray(Image.open(os.path.join(args.src, arm, task, ep, "input.png")).convert("RGB"))
            n_gt = src["n_gt"]; n_req = n_request(n_gt)
            assert n_req == src["n_frames"], (n_req, src["n_frames"])
            odir = os.path.join(args.out, arm, task, ep)
            os.makedirs(odir, exist_ok=True)
            mpath = os.path.join(odir, "meta.json")
            meta = json.load(open(mpath)) if os.path.isfile(mpath) else {}
            meta.update(task=task, episode=ep, prompt="", task_prompt_dropped=src["prompt"],
                        input_from=os.path.join(args.src, arm, task, ep, "input.png"), n_gt=n_gt, n_frames=n_req,
                        height=H, width=W, fps=FPS, steps=35, guidance=6.0, seed_input=seed,
                        diffusers=diffusers.__version__, torch=torch.__version__)
            if "gt_frame_numbers" in src:
                meta["gt_frame_numbers"] = src["gt_frame_numbers"]
            meta.setdefault("samples", {})
            for s in samples:
                vpath = os.path.join(odir, "s%d.npz" % s)
                if npz_ok(vpath, n_req):
                    print(f"{arm} {task}/{ep} s{s}: exists", flush=True)
                    continue
                gseed = seed * 10 + s   # the seed generate_videos.py used for this (episode, sample)
                assert src["samples"][str(s)]["seed"] == gseed
                t1 = time.time()
                out = pipe(prompt="", image=Image.fromarray(img), num_frames=n_req, height=H, width=W, fps=FPS,
                           num_inference_steps=35, guidance_scale=6.0,
                           generator=torch.Generator("cuda").manual_seed(gseed))
                raw = out.video
                if isinstance(raw, list) and raw and isinstance(raw[0], list):
                    raw = raw[0]
                frames = [np.asarray(f.convert("RGB")) for f in raw]
                assert len(frames) == n_req and frames[0].shape == (H, W, 3), (len(frames), frames[0].shape)
                save_npz(vpath, frames)
                meta["samples"][str(s)] = {"seed": gseed, "gen_s": round(time.time() - t1),
                                           "frame0_psnr_vs_input": round(psnr(frames[0], img), 2)}
                json.dump(meta, open(mpath, "w"), indent=1)
                print(f"{arm} {task}/{ep} s{s}: {n_req} frames in {time.time() - t1:.0f} s, "
                      f"frame0 vs input {meta['samples'][str(s)]['frame0_psnr_vs_input']} dB", flush=True)
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
