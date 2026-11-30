#!/usr/bin/env python
"""Step 3 of the privacy plan: the white-box membership score, the go/no-go before generation.

For each clip, the denoising loss of Vista and of SVD-XT on the real clip at K = 10 (noise level, noise)
pairs shared by every clip and both models. The noise levels are the deciles of Vista's training
distribution (log sigma ~ N(1.0, 1.6^2)); the loss is its training loss without the offset noise and the
auxiliary terms (v-weighted L2), on frames 1-24. Both models are conditioned on the clip's first frame as
in generation: Vista with frame 0 pinned to its clean latent, SVD-XT through concatenation only. Per-clip
score s_loss = loss_Vista - loss_SVD (mean over K); lower means more likely a member.

    python loss_score.py [--sets OUT_ROOT/privacy/clip_sets] [--out OUT_ROOT/privacy/loss] [--models vista,svd_xt]
                         [--max N] [--shard i --nshards n]

Reads clip_sets.json and, when present, extra_members.json and extra_nonmembers.json (the dose-response
sets). Writes
OUT/<clip>.json: {"clip", "sigmas", "vista": [K losses], "svd_xt": [K losses]}; models already in a
clip's file are skipped.
"""
import argparse
import json
import math
import time
from statistics import NormalDist

from generate import HEIGHT, N_FRAMES, START_DIR, UC_KEYS, WIDTH, build  # also puts Vista on the path

import torch  # noqa: E402
from frames import Frames  # noqa: E402
from sample import load_img  # noqa: E402
from sample_utils import get_batch, init_embedder_options  # noqa: E402
from vwm.util import append_dims  # noqa: E402
from wmtrust import paths  # noqa: E402

K, P_MEAN, P_STD, SEED = 10, 1.0, 1.6, 0
LATENT = (N_FRAMES, 4, HEIGHT // 8, WIDTH // 8)


def noise_levels():
    return [math.exp(P_MEAN + P_STD * NormalDist().inv_cdf((k + 0.5) / K)) for k in range(K)]


def fixed_noise():
    return [torch.randn(LATENT, generator=torch.Generator().manual_seed(SEED + k)) for k in range(K)]


def conditioning(model, x0, keys):
    """The conditional half of what generation feeds the denoiser (no guidance here)."""
    value_dict = init_embedder_options(keys)
    value_dict.update(cond_frames_without_noise=x0[None], cond_aug=0.0, cond_frames=x0[None])
    batch, batch_uc = get_batch(keys, value_dict, [N_FRAMES])
    c, _ = model.conditioner.get_unconditional_conditioning(batch, batch_uc=batch_uc,
                                                            force_uc_zero_embeddings=UC_KEYS)
    for k in c:
        if isinstance(c[k], torch.Tensor):
            c[k] = c[k][:N_FRAMES].cuda()
            if c[k].shape[0] < N_FRAMES:
                c[k] = c[k][[0]]
    return c


@torch.no_grad()
def clip_losses(model, name, images, keys, sigmas, noises):
    out = []
    with torch.autocast("cuda"), model.ema_scope("loss"):
        c = conditioning(model, images[0], keys)
        z = model.encode_first_stage(images)
        cond_mask = torch.zeros(N_FRAMES, device=z.device)
        if name == "vista":
            cond_mask[0] = 1
        for s, eps in zip(sigmas, noises):
            sigma = torch.full((N_FRAMES,), s, device=z.device)
            noised = z + eps.to(z) * append_dims((1 - cond_mask) * sigma, z.ndim)
            pred = model.denoiser(model.model, noised, sigma, c, cond_mask)
            err = ((pred.float() - z.float()) ** 2).mean(dim=(1, 2, 3)) * (s ** 2 + 1) / s ** 2
            out.append(float(err[1:].mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=str(paths.get("OUT_ROOT", "privacy", "clip_sets")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "privacy", "loss")))
    ap.add_argument("--models", default="vista,svd_xt")
    ap.add_argument("--max", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    sets, out = START_DIR / args.sets, START_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)

    clips = json.loads((sets / "clip_sets.json").read_text())
    for extra in ("extra_members.json", "extra_nonmembers.json"):
        if (sets / extra).exists():
            clips += json.loads((sets / extra).read_text())
    clips = clips[:args.max][args.shard::args.nshards]
    frames, sigmas, noises = Frames(), noise_levels(), fixed_noise()
    print(f"{len(clips)} clips; noise levels {[round(s, 3) for s in sigmas]}", flush=True)

    def done(c, name):
        p = out / f"{c['id']}.json"
        return p.exists() and name in json.loads(p.read_text())

    for name in args.models.split(","):
        todo = [c for c in clips if not done(c, name)]
        print(f"{name}: {len(todo)} clips to score", flush=True)
        if not todo:
            continue
        model = build(name)
        keys = set(x.input_key for x in model.conditioner.embedders)
        for c in todo:
            t = time.time()
            images = torch.stack([load_img(frames.open(f), HEIGHT, WIDTH) for f in c["frames"]])
            losses = clip_losses(model, name, images, keys, sigmas, noises)
            p = out / f"{c['id']}.json"
            rec = json.loads(p.read_text()) if p.exists() else dict(clip=c["id"], sigmas=sigmas)
            rec[name] = losses
            p.write_text(json.dumps(rec))
            print(f"{c['id']} {name} mean {sum(losses) / K:.5f} in {time.time() - t:.1f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
