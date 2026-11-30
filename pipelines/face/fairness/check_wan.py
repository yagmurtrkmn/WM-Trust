#!/usr/bin/env python
"""Environment check for the generation environment: load Wan2.2-TI2V-5B in I2V mode and run ONE
clip at the model-card defaults on the model repository's own example image (no study data).

Answers three questions before any real generation:
  1. Does the pinned checkpoint load with this diffusers build on Blackwell?
  2. Is it really image-conditioned? Frame 0 of the output must match the input
     (PSNR printed); a text-only fallback would ignore the image.
  3. What does one 121-frame, 50-step clip cost? -> seconds/clip for the budget.

Writes gen/_envcheck/{wan_check.mp4, wan_check.json}.
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import torch

import diffusers
import transformers
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from wmtrust import paths

REPO, REV = "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"
CKPT = paths.get("CKPT_ROOT", "Wan2.2-TI2V-5B-Diffusers")    # REPO at REV
OUT = paths.get("OUT_ROOT", "face_fairness", "gen", "_envcheck")
CARD = dict(height=704, width=1280, num_frames=121, guidance_scale=5.0, num_inference_steps=50, fps=24)
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
       "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
       "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = str(CKPT)
    img_path = str(CKPT / "examples" / "i2v_input.JPG")
    print(f"torch {torch.__version__} cuda {torch.version.cuda} | diffusers {diffusers.__version__} "
          f"| transformers {transformers.__version__} | {torch.cuda.get_device_name(0)}")

    t = time.time()
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    t_load = time.time() - t
    print(f"loaded {type(pipe).__name__} in {t_load:.0f}s  expand_timesteps="
          f"{pipe.config.get('expand_timesteps')}")

    image = load_image(img_path).convert("RGB").resize((CARD["width"], CARD["height"]))
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    frames = pipe(image=image, prompt="A cat sitting on a beach, static camera.",
                  negative_prompt=NEG, height=CARD["height"], width=CARD["width"],
                  num_frames=CARD["num_frames"], guidance_scale=CARD["guidance_scale"],
                  num_inference_steps=CARD["num_inference_steps"],
                  generator=torch.Generator("cuda").manual_seed(0), output_type="np").frames[0]
    t_gen = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2**30

    f0 = frames[0].astype(np.float64)
    ref = np.asarray(image, dtype=np.float64) / 255.0
    psnr0 = 10 * np.log10(1.0 / max(np.mean((f0 - ref) ** 2), 1e-12))
    motion = float(np.mean(np.abs(np.diff(frames.mean(-1), axis=0))))
    export_to_video(list(frames), str(OUT / "wan_check.mp4"), fps=CARD["fps"])

    rep = dict(model=REPO, revision=REV, pipeline=type(pipe).__name__, **CARD,
               n_frames_out=int(frames.shape[0]), out_hw=list(frames.shape[1:3]),
               load_s=round(t_load, 1), gen_s=round(t_gen, 1), peak_gib=round(peak, 1),
               frame0_psnr_vs_input=round(float(psnr0), 2), mean_abs_frame_diff=round(motion, 5),
               torch=torch.__version__, diffusers=diffusers.__version__,
               transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
               host=platform.node())
    (OUT / "wan_check.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
