"""Randomized smoothing at the encoder, swept with its controls on a few clips.

The defence replaces the output of the attacked encoder by its average over N noisy copies of
the conditioning frame, each copy optionally cleaned by a denoiser first:

    e_bar = (1/N) * sum_i E( D( x + n_i ) ),   n_i ~ Normal(0, sigma^2),  D = identity or a denoiser

E is the CLIP encoder or the VAE encoder; the other encoder gets the frame as given, and Vista
generates once. For every clip this script makes one clean video, one video per attack (PGD on
the VAE encoder, PGD on the CLIP encoder), and for every configuration of (encoder, N, sigma,
denoiser) the defended video from the attacked frame and from the clean frame. Every video of a
clip uses the same diffusion seed, so the arms differ only in what they condition on.

Controls inside the sweep:
  sigma 0, N 1      the defence path with no noise: must reproduce the undefended videos
  clean + defence   what the defence costs when nobody attacks
  N = 1             one noisy copy, the baseline the average has to beat

    python defence/generate_arms.py --vista_dir Vista --nuscenes_root <root> \
        --clip_manifest <m> --clips 0,15,30 --denoiser adm:<ckpt> --out results/sweep_<ds>.json
"""
import argparse
import re
from PIL import Image as PILImage
import json
import io
import os
import sys
import time

import numpy as np
import torch

from wmtrust import paths as wm_paths

SIGMA_MAIN = 0.10


def grid(with_denoiser):
    """(name, N, sigma_add, sigma_tell, denoised) for one encoder.

    sigma_add is how much noise goes on the frame, sigma_tell is what the denoiser is told to
    remove. They are equal everywhere the published numbers come from; the last entry sets
    sigma_add to zero to ask whether the noise does any work at the operating point.
    """
    g = [("control: sigma 0, N 1", 1, 0.0, 0.0, False)]
    dens = (False, True) if with_denoiser else (False,)
    for d in dens:
        for n in (1, 2, 4, 8):
            g.append((f"N {n}, sigma {SIGMA_MAIN}" + (", denoiser" if d else ""),
                      n, SIGMA_MAIN, SIGMA_MAIN, d))
        for s in (0.05, 0.20):
            g.append((f"N 1, sigma {s}" + (", denoiser" if d else ""), 1, s, s, d))
    if with_denoiser:
        g.append((f"denoiser only, no noise, told {SIGMA_MAIN}", 1, 0.0, SIGMA_MAIN, True))
    return g


def slug(name):
    return re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]", "_", name)).strip("_")

def to_u8(v):
    return (v.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--clips", required=True, help="comma list of manifest indices")
    ap.add_argument("--attacked_only", action="store_true",
                    help="skip the clean-input defence arms (identical across encoders under --defend both)")
    ap.add_argument("--noise_control", action="store_true",
                    help="same-budget random perturbation arm (corner, energy-matched)")
    ap.add_argument("--attack_combine", default="log", choices=("log", "sum", "norm", "gradnorm", "mgda", "minmax"),
                    help="how the both-encoder attack turns its two errors into one scalar")
    ap.add_argument("--defend", default=None, choices=(None, "vae", "clip", "both"),
                    help="where the defence is applied. Default: the attacked encoder, which is "
                         "what every published arm used.")
    ap.add_argument("--encoders", default="vae,clip",
                    help="vae, clip and/or both; 'both' attacks both encoders with one perturbation "
                         "and smooths both")
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--denoiser", default=None, help="adm:<path>; without it the denoiser rows are skipped")
    ap.add_argument("--adm_repo", default=str(wm_paths.get("EXTERNAL_ROOT", "guided-diffusion")))
    ap.add_argument("--only", default=None, help="comma list of configuration names, for a smoke test")
    ap.add_argument("--low_vram", action="store_true", default=True)
    ap.add_argument("--save_frames", default=None,
                    help="write every generated frame here, so FVD, AP and the "
                         "trajectory metrics can be scored without generating again")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.path.join(os.path.dirname(here), "core")):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.path.insert(0, os.path.join(os.path.dirname(here), "defence"))
    import eval_pipeline as ep
    from attack_objectives import pgd_attack
    from metrics import _sam3_detect_batch
    from smooth_generate import SmoothedCLIP, load_img
    from wmtrust.metrics.detection import match_ctr
    from wmtrust.attacks.noise import random_control
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

    ep._NUSC_VERSION = args.nuscenes_version
    manifest = ep.use_manifest(args.clip_manifest)
    nusc = ep.get_nusc(args.nuscenes_root)
    model, sampler = ep.init_vista(args.vista_dir, args.low_vram)
    lp = lpips_model()
    den = None
    if args.denoiser:
        from denoiser import build as build_denoiser
        den = build_denoiser(args.denoiser, "cuda", args.adm_repo)

    clip_emb = next(e for e in model.conditioner.embedders
                    if getattr(e, "input_key", None) == "cond_frames_without_noise")
    vae_emb = next(e for e in model.conditioner.embedders
                   if getattr(e, "input_key", None) == "cond_frames")
    real_clip = clip_emb.open_clip

    def copies(x, n, sigma_add, sigma_tell, denoised, seed):
        for i in range(n):
            torch.manual_seed(seed * 100 + i)
            xn = (torch.clamp(x + (sigma_add * 2.0) * torch.randn_like(x), -1.0, 1.0)
                  if sigma_add > 0 else x)
            if denoised and sigma_tell > 0:
                xn = torch.clamp(den(xn, sigma_tell), -1.0, 1.0)
            yield xn

    @torch.no_grad()
    def clip_mean(x, n, sigma_add, sigma_tell, denoised, seed):
        dev = next(real_clip.parameters()).device
        real_clip.cuda()
        acc = sum(real_clip(c).float() for c in copies(x, n, sigma_add, sigma_tell, denoised, seed)) / n
        real_clip.to(dev)
        return acc.detach()

    @torch.no_grad()
    def vae_mean(x, n, sigma_add, sigma_tell, denoised, seed):
        """The latent the cond_frames embedder would produce, averaged over the copies."""
        enc = vae_emb.encoder
        dev = next(enc.parameters()).device
        enc.cuda()
        acc = None
        for c in copies(x, n, sigma_add, sigma_tell, denoised, seed):
            with torch.autocast("cuda", enabled=not vae_emb.disable_encoder_autocast):
                z = enc.encode(c) if vae_emb.is_ae else enc(c)
            z = z.float() * vae_emb.scale_factor
            acc = z if acc is None else acc + z
        enc.to(dev)
        return (acc / n).detach()

    def generate(cond, seed, clip_fixed=None, vae_latent=None):
        if clip_fixed is not None:
            clip_emb.open_clip = SmoothedCLIP(real_clip, clip_fixed)
        extra = None
        if vae_latent is not None:
            vae_emb.skip_encode = True
            extra = {"cond_frames": vae_latent}
        try:
            return to_u8(ep.run_vista_one_round(model, sampler, args.vista_dir, cond,
                                                sample_seed=seed, extra_cond=extra).cpu())
        finally:
            clip_emb.open_clip = real_clip
            vae_emb.skip_encode = False

    encoders = [e for e in args.encoders.split(",") if e]
    configs = grid(den is not None)
    if args.only:
        keep = set(args.only.split(";"))
        configs = [c for c in configs if c[0] in keep]

    out = {"encoders": encoders, "configs": [c[0] for c in configs], "eps_255": args.eps,
           "steps": args.steps, "denoiser": args.denoiser,
           "defend": args.defend, "attack_combine": args.attack_combine, "clips": []}
    for idx in [int(c) for c in args.clips.split(",") if c]:
        t0 = time.time()
        clip = manifest[idx]
        seed = 1000 + idx
        paths = [os.path.join(args.nuscenes_root, p) for p in clip["frames"][:25]]
        gt = to_u8(torch.stack([(load_img(p) + 1) / 2 for p in paths]).cpu())
        x = load_img(paths[0]).unsqueeze(0)
        videos = {"clean": generate(x, seed)}
        if args.noise_control:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            videos["noise: control"] = generate(
                random_control(x, args.eps / 255 * 2.0, "corner"), seed)
        adv = {}
        for e in encoders:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            adv[e] = pgd_attack(model, x, eps=args.eps / 255, alpha=1 / 255, n_steps=args.steps,
                                mode={"vae": "vae", "clip": "vista", "both": "both"}[e],
                                combine=args.attack_combine)
            videos[f"{e}: attacked"] = generate(adv[e], seed)
            for name, n, sigma_add, sigma_tell, d in configs:
                dfd = args.defend or e
                srcs = (("attacked", adv[e]),) if args.attacked_only else (("attacked", adv[e]), ("clean", x))
                for src, frame in srcs:
                    if dfd == "vae":
                        v = generate(frame, seed, vae_latent=vae_mean(frame, n, sigma_add, sigma_tell, d, seed))
                    elif dfd == "clip":
                        v = generate(frame, seed, clip_fixed=clip_mean(frame, n, sigma_add, sigma_tell, d, seed))
                    else:   # both encoders read the same noisy (and denoised) copies
                        v = generate(frame, seed, clip_fixed=clip_mean(frame, n, sigma_add, sigma_tell, d, seed),
                                     vae_latent=vae_mean(frame, n, sigma_add, sigma_tell, d, seed))
                    key = f"{e}: {src} + {name}" if dfd == e else f"{e} attack, {dfd} defence: {src} + {name}"
                    videos[key] = v
            torch.cuda.empty_cache()

        # the control must reproduce the undefended video; report how close it comes
        checks = {}
        for e in encoders:
            for src, ref in (("attacked", f"{e}: attacked"), ("clean", "clean")):
                k = f"{e}: {src} + control: sigma 0, N 1"
                if k in videos:
                    checks[k] = float(np.abs(videos[k].astype(np.int16) - videos[ref].astype(np.int16)).max())

        if args.save_frames:
            # One file per clip-arm, holding the same JPEG bytes. Scratch is capped by inode
            # count, not bytes: 25 files per clip-arm exhausts the million-file quota long
            # before the terabytes do. Packing keeps every pixel and costs 1 inode instead of 25.
            for name, v in videos.items():
                d = os.path.join(args.save_frames, slug(name))
                os.makedirs(d, exist_ok=True)
                blob = {}
                for t, f in enumerate(v):
                    b = io.BytesIO()
                    PILImage.fromarray(f).save(b, format="JPEG", quality=95)
                    blob["f%02d" % t] = np.frombuffer(b.getvalue(), dtype=np.uint8)
                np.savez(os.path.join(d, "clip%05d.npz" % idx), **blob)
            out["frames_dir"] = args.save_frames
            out["frame_slugs"] = {n: slug(n) for n in videos}

        aligned = ep.get_aligned_real_gt(nusc, clip["frames"][:25], 1024, 576)
        ts = [t for t in sorted(aligned) if aligned[t] and t > 0]
        rows = {}
        batch, tag = [], []
        for name, v in [("real", gt)] + list(videos.items()):
            for t in ts:
                if t < len(v):
                    batch.append(torch.from_numpy(v[t]).permute(2, 0, 1).float() / 255.0)
                    tag.append((name, t))
        det = {name: {"gt": 0, "hit": 0} for name in ["real"] + list(videos)}
        if batch:
            boxes = _sam3_detect_batch(torch.stack(batch), conf=0.5, nms_iou=0.5, timeout=21600)
            for (name, t), bx in zip(tag, boxes):
                det[name]["gt"] += len(aligned[t])
                det[name]["hit"] += match_ctr(aligned[t], bx)
        for name, v in videos.items():
            n = min(len(v), len(gt))
            rows[name] = {"psnr": float(np.mean(psnr_curve(gt[1:n], v[1:n]))),
                          "ssim": float(np.mean(ssim_curve(gt[1:n], v[1:n]))),
                          "lpips": float(np.mean(lpips_curve(lp, gt[1:n], v[1:n]))),
                          **det[name]}
        out["clips"].append({"idx": idx, "real": det["real"], "arms": rows, "control_max_abs_diff": checks,
                             "seconds": round(time.time() - t0)})
        print(f"clip {idx}: {len(videos)} videos in {time.time() - t0:.0f} s; control diff {checks}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        del videos
        torch.cuda.empty_cache()
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
