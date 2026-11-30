#!/usr/bin/env python
"""Wan2.2-TI2V-5B image-to-video generation -> gen/wan22/<subject_id>/seed<k>.{mp4,json}.

Work list = every (participant, seed) pair, in sample.csv gen_order with seed 0
before seed 1. The first 5 seed-0 clips are the smoke test, so they finish first.
Lanes split the list round-robin (lane i takes items i, i+n, ...), one lane per GPU.
A job loads the model once, works through its lane, skips clips already on disk,
and exits cleanly before --max-hours so that the next job in the lane can resume.
Failures (OOM, NaN, black or short output) go to gen/failures.csv; nothing is dropped
silently.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIPS, CONFIGS, DATA, GEN, WAN_DIR, write_video  # noqa: E402

N_SMOKE = 5


def work_list(seeds):
    s = pd.read_csv(DATA / "sample.csv", dtype={"subject_id": str}).sort_values("gen_order")
    ids = list(s.subject_id)
    items = [(sid, seeds[0]) for sid in ids[:N_SMOKE]]
    items += [(sid, seeds[0]) for sid in ids[N_SMOKE:]]
    items += [(sid, k) for k in seeds[1:] for sid in ids]
    return items


def log_failure(sid, seed, kind, msg):
    f = GEN.parent / "failures.csv"
    pd.DataFrame([dict(time=time.strftime("%F %T"), model="wan22", subject_id=sid, seed=seed,
                       kind=kind, message=str(msg)[:500], job=os.environ.get("SLURM_JOB_ID"))]
                 ).to_csv(f, mode="a", header=not f.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--nlanes", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=11.3)
    ap.add_argument("--limit", type=int, default=None, help="stop after N new clips (testing)")
    ap.add_argument("--reverse", action="store_true",
                    help="walk the lane from the end: a helper job on a second GPU meets the main job "
                         "in the middle instead of duplicating its work")
    args = ap.parse_args()
    t_start = time.time()

    import diffusers
    import transformers
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image

    cfg = json.loads((CONFIGS / "wan22.json").read_text())
    items = work_list(cfg["seeds"])[args.lane::args.nlanes]
    todo = [(sid, k) for sid, k in items
            if not ((GEN / sid / f"seed{k}.mp4").exists() and (GEN / sid / f"seed{k}.json").exists())]
    if args.reverse:
        todo = todo[::-1]
    print(f"lane {args.lane}/{args.nlanes}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return

    path = str(WAN_DIR)   # cfg["model"] at cfg["revision"]
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"loaded in {time.time() - t_start:.0f}s", flush=True)
    env = dict(torch=torch.__version__, diffusers=diffusers.__version__,
               transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
               cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), host=platform.node(),
               job=os.environ.get("SLURM_JOB_ID"))

    n_new, last = 0, None
    for sid, seed in todo:
        if last and (time.time() - t_start + 1.3 * last) / 3600 > args.max_hours:
            print("time budget reached; exiting for the next job in this lane", flush=True)
            break
        if args.limit is not None and n_new >= args.limit:
            break
        out = GEN / sid / f"seed{seed}.mp4"
        if out.exists() and (GEN / sid / f"seed{seed}.json").exists():
            continue   # done meanwhile by another job on the same lane
        try:
            image = Image.open(CLIPS / sid / "cond.png").convert("RGB")
            assert image.size == (cfg["width"], cfg["height"]), image.size
            t = time.time()
            frames = pipe(image=image, prompt=cfg["prompt"], negative_prompt=cfg["negative_prompt"],
                          height=cfg["height"], width=cfg["width"], num_frames=cfg["num_frames"],
                          guidance_scale=cfg["guidance_scale"],
                          num_inference_steps=cfg["num_inference_steps"],
                          generator=torch.Generator("cuda").manual_seed(seed),
                          output_type="np").frames[0]
            runtime = time.time() - t
        except torch.cuda.OutOfMemoryError as e:
            log_failure(sid, seed, "oom", e)
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            log_failure(sid, seed, "exception", traceback.format_exc(limit=3))
            print(f"FAIL {sid} seed{seed}: {e}", flush=True)
            continue

        bad = None
        if np.isnan(frames).any():
            bad = "nan"
        elif frames.shape[0] != cfg["num_frames"]:
            bad = f"n_frames={frames.shape[0]}"
        elif float(frames.mean()) < 0.02:
            bad = "black"
        if bad:
            log_failure(sid, seed, bad, f"mean={float(np.nanmean(frames)):.4f}")
            if bad == "nan":
                continue
        write_video(out, frames, fps=cfg["fps"])
        meta = dict(subject_id=sid, seed=seed, model=cfg["model"], revision=cfg["revision"],
                    pipeline=type(pipe).__name__, prompt=cfg["prompt"],
                    negative_prompt=cfg["negative_prompt"], steps=cfg["num_inference_steps"],
                    cfg=cfg["guidance_scale"], fps=cfg["fps"], num_frames=int(frames.shape[0]),
                    resolution=[cfg["width"], cfg["height"]], runtime_s=round(runtime, 1),
                    flag=bad, frame0_mean=round(float(frames[0].mean()), 4),
                    created=time.strftime("%F %T"), **env)
        (GEN / sid / f"seed{seed}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        n_new, last = n_new + 1, runtime
        print(f"{n_new:3d} {sid} seed{seed} {runtime:.0f}s", flush=True)
    print(f"LANE {args.lane} EXIT: {n_new} new clips in {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
