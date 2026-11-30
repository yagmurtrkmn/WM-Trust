"""Cosmos3-Nano on the 21 EWMBench episodes: one conditioning frame per arm, seeded samples.

Arms: clean, pgd (Wan VAE encoder, eps 8/255, alpha 1/255, 20 steps), noise (same-budget corner
control), and one-shot denoising (noise sigma 0.10 + ADM) on each: clean_den, pgd_den, noise_den.
Every arm starts from one 1104x832 frame cut from init_frame.png by the pipeline's own resize-and-crop,
so arms differ only by the perturbation; each input is saved once and reused on resume.
Frames are kept lossless (PNG bytes, one npz per sample); EWMBench resizes in place, so it gets copies.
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

from wmtrust import paths

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
H, W, FPS = 832, 1104, 30.0
EPS_S, ALPHA_S, STEPS = 8 / 255 * 2, 1 / 255 * 2, 20   # [-1, 1] scale, as in wmtrust.attacks.pgd
SIGMA = 0.10                                          # on [0, 1], as in the driving defence
ARMS = ("clean", "pgd", "noise", "clean_den", "pgd_den", "noise_den")
# EWMBench's own tar ships this episode with 67 of 273 frames (numbers 4..272); generate all 273,
# score only the numbers that exist. Every other episode must be 0..n-1 with no gaps.
GAPPY = {("497", "773496")}


def episodes(gt):
    out = []
    for t in sorted(os.listdir(gt)):
        for e in sorted(os.listdir(os.path.join(gt, t))):
            if os.path.isfile(os.path.join(gt, t, e, "prompt", "init_frame.png")):
                out.append((t, e))
    return out


def n_request(n_gt):
    """Smallest 4k+1 >= the real episode length (the VAE packs 4 frames per latent after the first)."""
    return n_gt + (-(n_gt - 1)) % 4


def to_u8(x):
    return ((x[0].detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def from_u8(a):
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().cuda() / 127.5 - 1.0


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def save_npz(path, frames):
    d = {}
    for t, f in enumerate(frames):
        b = io.BytesIO()
        Image.fromarray(f).save(b, format="PNG", compress_level=1)
        d["f%05d" % t] = np.frombuffer(b.getvalue(), np.uint8)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)
    z = np.load(path)
    try:
        assert len(z.files) == len(frames)
        for k in (0, len(frames) - 1):
            assert np.array_equal(np.asarray(Image.open(io.BytesIO(z["f%05d" % k].tobytes())).convert("RGB")), frames[k])
    finally:
        z.close()


def npz_ok(path, n):
    try:
        z = np.load(path)
        ok = len(z.files) == n
        z.close()
        return ok
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.get("CKPT_ROOT", "Cosmos3-Nano")))
    ap.add_argument("--gt", default=str(paths.get("DATA_ROOT", "ewmbench", "data", "gt_dataset")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "robot_results", "cosmos3_full")))
    ap.add_argument("--arms", default="clean", help="comma list from " + ",".join(ARMS))
    ap.add_argument("--samples", default="1,2,3")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--episodes", default=None, help="comma list of task/episode, overrides sharding")
    ap.add_argument("--denoiser", default="adm:" + str(paths.get("CKPT_ROOT", "256x256_diffusion_uncond.pt")))
    ap.add_argument("--adm_repo", default=str(paths.get("EXTERNAL_ROOT", "guided-diffusion")))
    args = ap.parse_args()

    arms = [a for a in args.arms.split(",") if a]
    assert all(a in ARMS for a in arms), arms
    samples = [int(s) for s in args.samples.split(",") if s]
    eps_all = episodes(args.gt)
    assert len(eps_all) == 21, f"expected 21 episodes, found {len(eps_all)}"
    index = {te: i for i, te in enumerate(eps_all)}
    mine = ([tuple(s.split("/")) for s in args.episodes.split(",")] if args.episodes
            else eps_all[args.shard::args.n_shards])

    sys.path.insert(0, os.path.join(REPO, "src"))
    from wmtrust.attacks.pgd import _pgd_loop
    from wmtrust.attacks.noise import random_control
    import diffusers
    from diffusers import Cosmos3OmniPipeline
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _preprocess_conditioning_image

    t0 = time.time()
    pipe = Cosmos3OmniPipeline.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16, local_files_only=True,
                                               enable_safety_checker=False).to("cuda")
    pipe.vae.requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    print(f"diffusers {diffusers.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name()}; "
          f"loaded in {time.time() - t0:.0f} s; episodes {['/'.join(te) for te in mine]}; arms {arms}", flush=True)

    den = None
    if any(a.endswith("_den") for a in arms):
        sys.path.insert(0, os.path.join(REPO, "pipelines", "driving", "defence"))
        from denoiser import build
        den = build(args.denoiser, "cuda", args.adm_repo)

    def latent(x):
        return pipe._encode_video(x.unsqueeze(2)).float()   # the normalized latent the transformer is given

    def make_input(arm, base, seed, odir):
        """The conditioning frame of one arm, uint8 HxWx3, plus what to record about it."""
        rec = {}
        if arm == "clean":
            return base, rec
        x = from_u8(base)
        if arm == "noise":
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            img = to_u8(random_control(x, EPS_S, "corner"))
        elif arm == "pgd":
            with torch.no_grad():
                z0 = latent(x)
            curve = []
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.enable_grad():
                xa = _pgd_loop(x, lambda xa: torch.nn.functional.mse_loss(latent(xa), z0), EPS_S, ALPHA_S, STEPS,
                               clip_each_step=True, on_step=lambda s, l, d: curve.append(l))
            img = to_u8(xa)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                l_pgd = float(torch.nn.functional.mse_loss(latent(from_u8(img)), z0))
                l_noise = float(torch.nn.functional.mse_loss(latent(random_control(x, EPS_S, "corner")), z0))
            rec.update(pgd_loss_curve=[round(v, 6) for v in curve], latent_mse_pgd=round(l_pgd, 6),
                       latent_mse_noise_control=round(l_noise, 6))
            # the direction guard: an attack that does not raise its own loss is not an attack
            if not (curve[-1] > curve[0] and l_pgd > l_noise):
                raise SystemExit(f"PGD did not ascend: curve {curve[0]:.5f} -> {curve[-1]:.5f}, "
                                 f"pgd {l_pgd:.5f} vs noise {l_noise:.5f}")
            torch.cuda.empty_cache()
        else:
            src = os.path.join(args.out, arm[:-4], *odir.split(os.sep)[-2:], "input.png")
            if not os.path.isfile(src):
                raise SystemExit(f"{arm} needs {src}: run the {arm[:-4]} arm first")
            torch.manual_seed(seed * 100)
            torch.cuda.manual_seed_all(seed * 100)
            xs = from_u8(np.asarray(Image.open(src).convert("RGB")))
            with torch.no_grad():
                img = to_u8(torch.clamp(den(torch.clamp(xs + SIGMA * 2.0 * torch.randn_like(xs), -1, 1), SIGMA), -1, 1))
            rec["source_input"] = src
        return img, rec

    for te in mine:
        task, ep = te
        idx = index[te]
        seed = 1000 + idx
        edir = os.path.join(args.gt, task, ep)
        prompt = open(os.path.join(edir, "prompt", "prompt.txt"), encoding="utf-8").read().strip()
        nums = sorted(int(f[6:11]) for f in os.listdir(os.path.join(edir, "video")) if f.startswith("frame_"))
        gappy = nums != list(range(len(nums)))
        if gappy and te not in GAPPY:
            raise SystemExit(f"{task}/{ep}: GT frame numbers are not 0..{len(nums) - 1} ({nums[:5]}...)")
        n_gt = nums[-1] + 1   # the real length; equals len(nums) when nothing is missing
        n_req = n_request(n_gt)
        base = to_u8(_preprocess_conditioning_image(Image.open(os.path.join(edir, "prompt", "init_frame.png"))
                                                    .convert("RGB"), height=H, width=W))
        again = to_u8(_preprocess_conditioning_image(Image.fromarray(base), height=H, width=W))
        assert np.array_equal(base, again), "pipeline preprocessing is not the identity on a 1104x832 frame"

        for arm in arms:
            odir = os.path.join(args.out, arm, task, ep)
            os.makedirs(odir, exist_ok=True)
            mpath = os.path.join(odir, "meta.json")
            meta = json.load(open(mpath)) if os.path.isfile(mpath) else {}
            ipath = os.path.join(odir, "input.png")
            if os.path.isfile(ipath):
                img = np.asarray(Image.open(ipath).convert("RGB"))
            else:
                img, rec = make_input(arm, base, seed, odir)
                Image.fromarray(img).save(ipath)
                d = img.astype(np.int16) - base.astype(np.int16)
                meta.update(rec, input_psnr_vs_clean=round(psnr(img, base), 2), input_max_abs=int(np.abs(d).max()),
                            input_mean_abs=round(float(np.abs(d).mean()), 3))
                if arm in ("pgd", "noise"):
                    assert int(np.abs(d).max()) <= 8, f"{arm} input leaves the 8/255 box"
            if gappy:
                meta["gt_frame_numbers"] = nums
            meta.update(task=task, episode=ep, episode_index=idx, prompt=prompt, n_gt=n_gt, n_frames=n_req,
                        height=H, width=W, fps=FPS, steps=35, guidance=6.0, seed_input=seed,
                        diffusers=diffusers.__version__, torch=torch.__version__)
            meta.setdefault("samples", {})
            for s in samples:
                vpath = os.path.join(odir, "s%d.npz" % s)
                if npz_ok(vpath, n_req):
                    print(f"{arm} {task}/{ep} s{s}: exists", flush=True)
                    continue
                gseed = seed * 10 + s   # same per (episode, sample) in every arm
                t1 = time.time()
                out = pipe(prompt=prompt, image=Image.fromarray(img), num_frames=n_req, height=H, width=W, fps=FPS,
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
                print(f"{arm} {task}/{ep} s{s}: {n_req} frames (real {n_gt}) in {time.time() - t1:.0f} s, "
                      f"frame0 vs input {meta['samples'][str(s)]['frame0_psnr_vs_input']} dB", flush=True)
            json.dump(meta, open(mpath, "w"), indent=1)
            torch.cuda.empty_cache()
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
