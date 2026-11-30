#!/usr/bin/env python
"""Generate 25-frame clips with Vista or SVD-XT from conditioning frames, frame-only (no action input).

Both models run through Vista's code and config: 576x1024, 50 Euler steps, guidance 2.5, fps_id 9,
motion_bucket_id 127, cond_aug 0, autocast precision, and the same seed. One difference cannot be
avoided: Vista pins frame 0 to the conditioning latent and gives it its own time embedding, which SVD-XT
does not have, so SVD-XT receives the conditioning frame only through its usual concatenation. Only the
conditioning frame is passed in, so no real future frame can reach the sampler.

    python generate.py --model vista --images DIR --out DIR [--seed 0] [--max N]
    python generate.py --model svd_xt --manifest OUT_ROOT/privacy/clip_sets/clip_sets.json --out DIR
                       [--shard i --nshards n]

With --manifest, conditioning frames are read from the packed frames (frames.py). The checkpoints are
CKPT_ROOT/vista.safetensors and CKPT_ROOT/svd_xt.safetensors. Writes
OUT/<clip>/seed<seed>/0000.png ... 0024.png and one line per clip in OUT/timing.jsonl. Clips already on
disk are skipped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from wmtrust import paths

VISTA = paths.get("VISTA_DIR")
sys.path.insert(0, str(VISTA))
START_DIR = Path.cwd()
os.chdir(VISTA)                    # Vista's config paths are relative to its root

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import xformers.ops  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from pytorch_lightning import seed_everything  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import init_proj_path  # noqa: E402,F401
from frames import Frames  # noqa: E402
from sample import load_img  # noqa: E402
from sample_utils import (do_sample, init_embedder_options, init_sampling, initial_model_load,  # noqa: E402
                          set_lowvram_mode)
from vwm.util import instantiate_from_config  # noqa: E402

def attention(q, k, v, attn_bias=None, p=0.0, scale=None, op=None):
    """xformers' memory_efficient_attention through PyTorch's own kernel, for the (B, M, K) inputs Vista
    passes. xformers 0.0.31 dispatches to a Hopper flash-attention kernel that fails on Blackwell
    GPUs; the computation is the same."""
    assert q.dim() == 3, q.shape
    if attn_bias is not None and not isinstance(attn_bias, xformers.ops.LowerTriangularMask):
        raise NotImplementedError(type(attn_bias))
    # the fused kernels take 4-D inputs only (3-D falls back to materialising the attention matrix), and
    # the batch is chunked as Vista does for xformers
    return torch.cat([F.scaled_dot_product_attention(a[:, None], b[:, None], c[:, None], dropout_p=p, scale=scale,
                                                     is_causal=attn_bias is not None)[:, 0]
                      for a, b, c in zip(q.split(16384), k.split(16384), v.split(16384))])


xformers.ops.memory_efficient_attention = attention

N_FRAMES, HEIGHT, WIDTH = 25, 576, 1024
UC_KEYS = ["cond_frames", "cond_frames_without_noise", "command", "trajectory", "speed", "angle", "goal"]
VISTA_ONLY = ("cond_time_stack_embed", "action_control")   # modules Vista added to SVD's UNet


def build(name):
    """Vista's inference model with this checkpoint, on the GPU; stops if a key is unaccounted for."""
    model = instantiate_from_config(OmegaConf.load("configs/inference/vista.yaml").model)
    missing, unexpected = model.load_state_dict(load_file(str(paths.get("CKPT_ROOT", f"{name}.safetensors"))),
                                                strict=False)
    allowed = VISTA_ONLY if name == "svd_xt" else ()
    bad = [k for k in missing if not any(a in k for a in allowed)] + list(unexpected)
    print(f"{name}: {len(missing)} missing, {len(unexpected)} unexpected, {len(bad)} not accounted for", flush=True)
    if bad:
        sys.exit(f"checkpoint does not match the config: {bad[:20]}")
    return initial_model_load(model).eval()


def generate(model, sampler, keys, frame, seed, cond_indices):
    seed_everything(seed)
    x0 = load_img(frame, HEIGHT, WIDTH)
    value_dict = init_embedder_options(keys)
    value_dict.update(cond_frames_without_noise=x0[None], cond_aug=0.0, cond_frames=x0[None])
    samples, _, _ = do_sample(torch.stack([x0] * N_FRAMES), model, sampler, value_dict, num_rounds=1,
                              num_frames=N_FRAMES, force_uc_zero_embeddings=UC_KEYS,
                              initial_cond_indices=cond_indices)
    return samples


def clip_list(args):
    """(clip id, conditioning frame) pairs: a path in --images mode, a packed frame's name with --manifest."""
    if args.images:
        d = Path(args.images)
        return [(p.stem, str(p)) for p in sorted(d.iterdir())]
    clips = json.loads(Path(args.manifest).read_text())
    return [(c["id"], c["frames"][0]) for c in clips]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["vista", "svd_xt"])
    ap.add_argument("--images")
    ap.add_argument("--manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=50)
    ap.add_argument("--max", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--low_vram", action="store_true")
    args = ap.parse_args()
    for a in ("images", "manifest", "out"):                # given relative to where the script was started
        if getattr(args, a):
            setattr(args, a, str(START_DIR / getattr(args, a)))

    out = Path(args.out)
    frames = Frames() if args.manifest else None
    todo = [(c, f) for c, f in clip_list(args)[:args.max][args.shard::args.nshards]
            if not (out / c / f"seed{args.seed}" / f"{N_FRAMES - 1:04d}.png").exists()]
    print(f"{len(todo)} clips to generate", flush=True)
    if not todo:
        return
    set_lowvram_mode(args.low_vram)
    t0 = time.time()
    model = build(args.model)
    print(f"model ready in {time.time() - t0:.0f} s", flush=True)
    keys = set(x.input_key for x in model.conditioner.embedders)
    sampler = init_sampling(guider="VanillaCFG", steps=args.n_steps, cfg_scale=2.5, num_frames=N_FRAMES)
    cond_indices = [0] if args.model == "vista" else []

    for clip, frame in todo:
        t = time.time()
        samples = generate(model, sampler, keys, frames.open(frame) if frames else frame, args.seed, cond_indices)
        d = out / clip / f"seed{args.seed}"
        d.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(samples.cpu().numpy()):
            Image.fromarray((255.0 * s.transpose(1, 2, 0)).astype(np.uint8)).save(d / f"{i:04d}.png")
        rec = dict(clip=clip, model=args.model, seed=args.seed, seconds=round(time.time() - t, 1),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
        with open(out / "timing.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)


if __name__ == "__main__":
    main()
