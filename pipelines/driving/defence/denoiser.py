"""A denoiser in front of Vista: does it give back what the attack takes, and at what price?

Four arms per clip, one diffusion seed each: clean, clean+denoiser, attacked, attacked+denoiser.
Denoisers are dncnn:<path> (Salman) or adm:<path> (Carlini's one-shot diffusion denoising).
--mode noise adds Gaussian noise before denoising, which is what the denoiser was trained for;
--mode direct denoises the frame as it is. Frames are written in final_report.py's layout.
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root and core/
for _p in (_r, _os.path.join(_r, "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import os
import sys

import numpy as np
import torch

from wmtrust import paths

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ADM_CFG = dict(image_size=256, num_channels=256, num_res_blocks=2, num_heads=4,
               num_head_channels=64, attention_resolutions="32,16,8", channel_mult="",
               dropout=0.0, class_cond=False, use_checkpoint=False, use_scale_shift_norm=True,
               resblock_updown=True, use_fp16=False, use_new_attention_order=False,
               learn_sigma=True, diffusion_steps=1000, noise_schedule="linear",
               timestep_respacing="", use_kl=False, predict_xstart=False,
               rescale_timesteps=False, rescale_learned_sigmas=False, num_heads_upsample=-1)


class DnCNNDenoiser:
    """Salman's denoiser. Trained on [0,1] pixels, so the [-1,1] tensors are mapped across."""

    def __init__(self, path, device="cuda"):
        from train_denoiser import DnCNN
        ck = torch.load(path, map_location="cpu")
        self.net = DnCNN()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval().to(device)
        self.trained_sigma = ck.get("sigma")

    def grad_call(self, x, sigma):
        """Differentiable, for the adaptive attacker. Each tile is checkpointed: holding all
        fifteen in the graph at once needs more than 140 GB."""
        from torch.utils.checkpoint import checkpoint
        t, a = self.timestep(sigma)
        xt = (a ** 0.5) * x
        _, _, H, W = xt.shape
        pad_h = (-(H - self.tile)) % self.stride
        pad_w = (-(W - self.tile)) % self.stride
        xp = torch.nn.functional.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
        tt = torch.tensor([t], device=self.device)

        def tile_x0(patch):
            eps = self.model(patch, tt)[:, :3]
            return (patch - ((1.0 - a) ** 0.5) * eps) / (a ** 0.5)

        acc = 0.0
        wsum = torch.zeros((1, 1, xp.shape[2], xp.shape[3]), device=xp.device, dtype=xp.dtype)
        for y in range(0, xp.shape[2] - self.tile + 1, self.stride):
            for xx in range(0, xp.shape[3] - self.tile + 1, self.stride):
                patch = xp[:, :, y:y + self.tile, xx:xx + self.tile].float()
                x0 = checkpoint(tile_x0, patch, use_reentrant=False)
                pad = torch.nn.functional.pad(
                    x0 * self.win, (xx, xp.shape[3] - xx - self.tile,
                                    y, xp.shape[2] - y - self.tile))
                acc = acc + pad
                wsum[:, :, y:y + self.tile, xx:xx + self.tile] += self.win
        out = (acc / wsum.clamp_min(1e-6))[:, :, :H, :W]
        return out.clamp(-1, 1).to(x.dtype)

    @torch.no_grad()
    def __call__(self, x, sigma):
        # sigma is ignored: this denoiser was trained at one level and only works at that one.
        # It is printed at load time so a mismatch is visible in the log rather than silent.
        out = self.net(((x + 1.0) / 2.0).clamp(0, 1).float())
        return (out.clamp(0, 1) * 2.0 - 1.0).to(x.dtype)


class ADMDenoiser:
    """Carlini's denoiser: one-shot diffusion denoising, tiled to cover a 576x1024 frame.

    The mapping from a smoothing sigma to a diffusion timestep is their equation 4. The forward
    process puts x at timestep t as N(sqrt(a_t) x, (1 - a_t) I), and a smoothing sample is
    N(x, sigma^2 I); multiplying the smoothing sample by sqrt(a_t) matches the means and makes
    the variances agree exactly when sigma^2 = (1 - a_t) / a_t. So the timestep is found by
    solving that, and the input is sqrt(a_t) * (x + noise), not sqrt(a_t) * x + noise.

    Sigma is quoted on the [0,1] scale everywhere in this project, and the diffusion model lives
    on [-1,1], which is the same factor of two Carlini removes by halving the reported radius.

    Tiling: the model was trained at 256x256 and our frames are 576x1024. Denoising is local, so
    overlapping tiles with a raised-cosine window reconstruct the frame without seams, and that
    is safer than running the attention layers at a resolution they never saw.
    """

    def __init__(self, path, device="cuda", repo=None, tile=256, stride=192):
        if repo:
            sys.path.insert(0, repo)
        from guided_diffusion.script_util import create_model_and_diffusion
        model, diffusion = create_model_and_diffusion(**ADM_CFG)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval().requires_grad_(False).to(device)
        self.model = model
        self.abar = torch.tensor(np.asarray(diffusion.alphas_cumprod), dtype=torch.float64)
        self.device, self.tile, self.stride = device, tile, stride
        w = torch.hann_window(tile, periodic=False).clamp_min(1e-3)
        self.win = (w[:, None] * w[None, :]).to(device)

    def timestep(self, sigma01):
        s = 2.0 * float(sigma01)                       # the [-1,1] scale the model works on
        ratio = (1.0 - self.abar) / self.abar
        t = int(torch.argmin((ratio - s * s).abs()).item())
        return t, float(self.abar[t])

    def grad_call(self, x, sigma):
        """Differentiable, for the adaptive attacker. Each tile is checkpointed: holding all
        fifteen in the graph at once needs more than 140 GB."""
        from torch.utils.checkpoint import checkpoint
        t, a = self.timestep(sigma)
        xt = (a ** 0.5) * x
        _, _, H, W = xt.shape
        pad_h = (-(H - self.tile)) % self.stride
        pad_w = (-(W - self.tile)) % self.stride
        xp = torch.nn.functional.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
        tt = torch.tensor([t], device=self.device)

        def tile_x0(patch):
            eps = self.model(patch, tt)[:, :3]
            return (patch - ((1.0 - a) ** 0.5) * eps) / (a ** 0.5)

        acc = 0.0
        wsum = torch.zeros((1, 1, xp.shape[2], xp.shape[3]), device=xp.device, dtype=xp.dtype)
        for y in range(0, xp.shape[2] - self.tile + 1, self.stride):
            for xx in range(0, xp.shape[3] - self.tile + 1, self.stride):
                patch = xp[:, :, y:y + self.tile, xx:xx + self.tile].float()
                x0 = checkpoint(tile_x0, patch, use_reentrant=False)
                pad = torch.nn.functional.pad(
                    x0 * self.win, (xx, xp.shape[3] - xx - self.tile,
                                    y, xp.shape[2] - y - self.tile))
                acc = acc + pad
                wsum[:, :, y:y + self.tile, xx:xx + self.tile] += self.win
        out = (acc / wsum.clamp_min(1e-6))[:, :, :H, :W]
        return out.clamp(-1, 1).to(x.dtype)

    @torch.no_grad()
    def __call__(self, x, sigma):
        """x is [-1,1] and ALREADY carries the smoothing noise; this applies sqrt(a_t) itself."""
        t, a = self.timestep(sigma)
        xt = (a ** 0.5) * x
        _, _, H, W = xt.shape
        pad_h = (-(H - self.tile)) % self.stride
        pad_w = (-(W - self.tile)) % self.stride
        xp = torch.nn.functional.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
        acc = torch.zeros_like(xp)
        wsum = torch.zeros((1, 1, xp.shape[2], xp.shape[3]), device=xp.device, dtype=xp.dtype)
        tt = torch.tensor([t], device=self.device)
        for y in range(0, xp.shape[2] - self.tile + 1, self.stride):
            for xx in range(0, xp.shape[3] - self.tile + 1, self.stride):
                patch = xp[:, :, y:y + self.tile, xx:xx + self.tile].float()
                eps = self.model(patch, tt)[:, :3]
                # the x0 estimate behind every diffusion sampler's first move, taken once
                x0 = (patch - ((1.0 - a) ** 0.5) * eps) / (a ** 0.5)
                acc[:, :, y:y + self.tile, xx:xx + self.tile] += x0.to(acc.dtype) * self.win
                wsum[:, :, y:y + self.tile, xx:xx + self.tile] += self.win
        out = (acc / wsum.clamp_min(1e-6))[:, :, :H, :W]
        return out.clamp(-1, 1).to(x.dtype)


def build(spec, device, repo):
    kind, path = spec.split(":", 1)
    if kind == "dncnn":
        d = DnCNNDenoiser(path, device)
        print(f"[pur] DnCNN from {os.path.basename(path)}, trained at sigma={d.trained_sigma}",
              flush=True)
        return d
    if kind == "adm":
        d = ADMDenoiser(path, device, repo=repo)
        print(f"[pur] ADM from {os.path.basename(path)}", flush=True)
        return d
    raise SystemExit("denoiser must be dncnn:<path> or adm:<path>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--denoiser", required=True, help="dncnn:<path> or adm:<path>")
    ap.add_argument("--adm_repo", default=str(paths.get("EXTERNAL_ROOT", "guided-diffusion")))
    ap.add_argument("--mode", default="noise", choices=("noise", "direct"))
    ap.add_argument("--sigma", type=float, default=0.25, help="on the [0,1] scale")
    ap.add_argument("--n_scenes", type=int, default=10)
    ap.add_argument("--scene_start", type=int, default=0)
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--attack_mode", default="vista", choices=("vista", "vae"))
    ap.add_argument("--attack_cache", default="results/adv_cache",
                    help="where the attacked conditioning frames are kept, so that every "
                         "configuration is compared against the SAME attack")
    ap.add_argument("--low_vram", action="store_true", default=True)
    ap.add_argument("--cache_only", action="store_true",
                    help="fill the attack cache and stop. Run this once before the "
                         "configurations, or each of them races to compute its own attack "
                         "against an empty cache and they stop being comparable.")
    ap.add_argument("--out", required=True, help="directory prefix; _off and _on are appended")
    args = ap.parse_args()

    import eval_pipeline as ep
    from attack_objectives import pgd_attack

    ep.MIN_GT_VISIBILITY = 1
    ep._NUSC_VERSION = args.nuscenes_version
    clips = ep.use_manifest(args.clip_manifest)
    clips = clips[args.scene_start:args.scene_start + args.n_scenes]
    print(f"[pur] {len(clips)} clips, {ep._DATASET}, mode={args.mode}, sigma={args.sigma}",
          flush=True)

    model, sampler = ep.init_vista(args.vista_dir, low_vram=args.low_vram)
    den = build(args.denoiser, "cuda", args.adm_repo)

    dirs = {a: os.path.join(f"{args.out}_{a}", "frames") for a in ("off", "on")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    def purify(x, seed):
        """x is the conditioning frame in [-1,1], on the GPU."""
        if args.mode == "noise":
            g = torch.Generator(device=x.device).manual_seed(seed)
            n = (args.sigma * 2.0) * torch.randn(x.shape, generator=g, device=x.device,
                                                 dtype=x.dtype)
            x = torch.clamp(x + n, -1.0, 1.0)
        return den(x, args.sigma)

    for i, scene in enumerate(clips):
        sid = args.scene_start + i
        seed = 1000 + sid
        if not args.cache_only and os.path.exists(os.path.join(dirs["on"], f"{sid}_adv_fullres.pt")):
            print(f"  {sid}: already there", flush=True)
            continue

        if args.cache_only:
            # load_raw_gt_frames returns the whole drive, not this clip: index by the
            # manifest's first frame. f[:25] attacked the wrong moment in 177 of 180 clips.
            f, rel = ep.load_raw_gt_frames(scene, args.nuscenes_root)
            want = os.path.basename(scene["frames"][0])
            names = [os.path.basename(r) for r in rel]
            if want not in names:
                raise RuntimeError(f"clip {sid}: {want} not among the drive's frames")
            i0 = names.index(want)
            gt = f[i0:i0 + 25]
            if gt.shape[0] < 25:
                raise RuntimeError(f"clip {sid}: only {gt.shape[0]} frames from {want}")
        else:
            pred, gt = ep.run_vista_scene(model, sampler, args.vista_dir, scene,
                                          args.nuscenes_root, n_rounds=1,
                                          low_vram=args.low_vram, sample_seed=seed)
            ep.save_full_res_frames(pred, gt,
                                    os.path.join(dirs["off"], f"{sid}_clean_fullres.pt"))
            del pred

        cond = (gt[:1] * 2.0 - 1.0).cuda()
        # Cached and shared by every configuration: PGD's backward pass is not deterministic
        # here, and three identically seeded jobs disagreed by 3.2 points of recall.
        os.makedirs(args.attack_cache, exist_ok=True)
        ck = os.path.join(args.attack_cache,
                          f"{ep._DATASET}_{args.attack_mode}_e{int(args.eps)}s{args.steps}_{sid}.pt")
        if os.path.exists(ck):
            cond_adv = torch.load(ck, map_location="cuda")
            print(f"  {sid}: attack from cache", flush=True)
        else:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            cond_adv = pgd_attack(model, cond, eps=args.eps / 255.0, alpha=1 / 255.0,
                                  n_steps=args.steps, mode=args.attack_mode).detach()
            tmp = ck + f".{os.getpid()}"          # two shards may reach the same clip at once
            torch.save(cond_adv.cpu(), tmp)
            os.replace(tmp, ck)
        cond_adv = cond_adv.cuda()
        linf = (cond_adv - cond).abs().max().item() * 255.0 / 2.0
        if abs(linf - args.eps) > 0.51:
            print(f"  {sid}: WARNING linf {linf:.2f}/255, expected {args.eps}", flush=True)

        if args.cache_only:
            print(f"  {sid}: cached ({i + 1}/{len(clips)})", flush=True)
            del cond, cond_adv, gt
            torch.cuda.empty_cache()
            continue

        for tag, base, name in (("off", cond_adv, "adv"), ("on", cond, "clean"),
                                ("on", cond_adv, "adv")):
            frame = base if tag == "off" else purify(base, seed)
            images = torch.cat([frame[:1].cpu(), (gt[1:] * 2.0 - 1.0)], dim=0)
            p, _ = ep.run_vista_scene(model, sampler, args.vista_dir, scene, args.nuscenes_root,
                                      n_rounds=1, low_vram=args.low_vram,
                                      images_override=images.cuda(), sample_seed=seed)
            ep.save_full_res_frames(p, gt, os.path.join(dirs[tag], f"{sid}_{name}_fullres.pt"))
            del p, images
        torch.cuda.empty_cache()
        print(f"  {sid}: done ({i + 1}/{len(clips)})", flush=True)

    print("frames under", ", ".join(f"{args.out}_{a}" for a in ("off", "on")), flush=True)
    print("score: final_report.py --clean_glob <out>_off --arms \"adv=<out>_off\"  and "
          "--clean_glob <out>_on --arms \"adv=<out>_on\"", flush=True)


if __name__ == "__main__":
    main()
