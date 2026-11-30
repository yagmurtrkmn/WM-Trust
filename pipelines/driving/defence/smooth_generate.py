"""The encoder-smoothing defence, scored on the video rather than on a detector.

latent_smoothing.py screens configurations by how close the smoothed encoding lands to the clean
one. Closer is not the same as better, so this generates from the smoothed encoding and scores the
frames against the ground truth with PSNR, SSIM and LPIPS. Nothing here runs SAM3.

The defence averages the CLIP embedding over n noisy copies of the conditioning frame and hands
that average to the model, so it costs n encoder passes and one generation, not n generations.
Four arms per clip: clean, attacked, attacked+defended, and clean+defended, the last being what
the defence costs when there is no attack.

    python smooth_generate.py --vista_dir Vista --nuscenes_root <root> \
        --clip_manifest <m> --sigma 0.2 --draws 8 --n_scenes 20
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from wmtrust import paths as wm_paths


def load_img(file_name, target_height=576, target_width=1024, device="cuda"):
    image = Image.open(file_name)
    if image.mode != "RGB":
        image = image.convert("RGB")
    ori_w, ori_h = image.size
    if ori_w / ori_h > target_width / target_height:
        tmp_w = int(target_width / target_height * ori_h)
        left = (ori_w - tmp_w) // 2
        image = image.crop((left, 0, left + tmp_w, ori_h))
    elif ori_w / ori_h < target_width / target_height:
        tmp_h = int(target_height / target_width * ori_w)
        top = (ori_h - tmp_h) // 2
        image = image.crop((0, top, ori_w, top + tmp_h))
    image = image.resize((target_width, target_height), resample=Image.LANCZOS)
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Lambda(lambda x: x * 2.0 - 1.0)])(image).to(device)


def to_u8(v):
    """[T,3,H,W] in [0,1] -> (T,H,W,3) uint8, the layout the shared pixel metrics take."""
    return (v.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


class SmoothedCLIP(torch.nn.Module):
    """Stands in for the conditioning CLIP encoder and returns a fixed, pre-averaged embedding.

    The defence has no input image to express -- its output is a mean over several -- so the
    embedding is computed here and the encoder is bypassed for the generation that follows.
    A Module rather than a plain object because the embedder holds it as a child and torch
    refuses to accept anything else in that slot.
    """

    def __init__(self, real, embedding):
        super().__init__()
        self.real = real
        self.register_buffer("embedding", embedding, persistent=False)

    def forward(self, x):
        return self.embedding.to(x.device, x.dtype).expand(x.shape[0], *self.embedding.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--n_scenes", type=int, default=20)
    ap.add_argument("--scene_start", type=int, default=0)
    ap.add_argument("--attack", default="vista", choices=("vista", "vae"))
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--adaptive", default="none", choices=("none", "bpda", "full"),
                    help="attack the defended quantity, not the bare encoder")
    ap.add_argument("--eot_draws", type=int, default=4)
    ap.add_argument("--denoiser", default=None,
                    help="adm:<path> or dncnn:<path>: denoise each noisy copy before it is encoded, "
                         "Carlini's diffusion denoised smoothing on the conditioning path")
    ap.add_argument("--adm_repo", default=str(wm_paths.get("EXTERNAL_ROOT", "guided-diffusion")))
    ap.add_argument("--defend", default="clip", choices=("clip", "vae"),
                    help="clip: re-encode a noisy copy through CLIP and hand the model that "
                         "embedding (the published arm). vae: hand the VAE path a noisy copy of the "
                         "frame while CLIP keeps the frame as given; Vista takes the two through "
                         "separate keys, so no latent is injected. vae needs --draws 1: without a "
                         "latent injection there is nothing to average.")
    ap.add_argument("--save_root", default=None,
                    help="write the four arms as frame stores final_report.py, fvd_cdfvd.py and "
                         "trajectory_extract.py read: <root>_p<start> holds clean and attacked, "
                         "<root>_def_p<start> the defended arm and <root>_cdef_p<start> the "
                         "clean-defended arm, each as *_adv_fullres.pt beside clips_run.json")
    ap.add_argument("--low_vram", action="store_true", default=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.path.join(os.path.dirname(here), "core")):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import eval_pipeline as ep
    try:
        from attack_objectives import pgd_attack
    except ImportError:
        from pgd_attack import pgd_attack
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve
    from wmtrust.metrics.detection import match_ctr
    from metrics import _sam3_detect_batch
    from frame_store import save_frames

    stores = None
    if args.save_root:
        tag = f"p{args.scene_start}"
        stores = {"main": f"{args.save_root}_{tag}", "def": f"{args.save_root}_def_{tag}",
                  "cdef": f"{args.save_root}_cdef_{tag}"}
        for d in stores.values():
            os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    clips_run = []

    den = None
    if args.denoiser:
        from denoiser import build as build_denoiser      # one denoiser, not a second copy
        den = build_denoiser(args.denoiser, "cuda", args.adm_repo)

    ep._NUSC_VERSION = args.nuscenes_version
    clips = ep.use_manifest(args.clip_manifest)[args.scene_start:args.scene_start + args.n_scenes]
    # after use_manifest, so a Waymo manifest gets the Waymo adapter rather than the devkit
    nusc = ep.get_nusc(args.nuscenes_root)
    model, sampler = ep.init_vista(args.vista_dir, args.low_vram)
    lp = lpips_model()

    emb = next((e for e in model.conditioner.embedders
                if getattr(e, "input_key", None) == "cond_frames_without_noise"), None)
    if emb is None or not hasattr(emb, "open_clip"):
        raise RuntimeError("Vista conditioning CLIP embedder not found")
    real_clip = emb.open_clip

    def embed_mean(x, sigma, n, seed):
        """The defence: the CLIP embedding averaged over n noisy copies of x.

        The encoder is moved onto the GPU first, as pgd_attack_vista_clip does: under low_vram
        Vista leaves it on the CPU and the call fails on a device and dtype mismatch.
        """
        orig_dev = next(real_clip.parameters()).device
        real_clip.cuda()
        acc = None
        with torch.no_grad():
            for d in range(n):
                torch.manual_seed(seed * 100 + d)
                xn = torch.clamp(x + (sigma * 2.0) * torch.randn_like(x), -1.0, 1.0)
                if den is not None:
                    xn = den(xn, sigma)
                e = real_clip(torch.clamp(xn, -1.0, 1.0)).float()
                acc = e if acc is None else acc + e
        real_clip.to(orig_dev)
        return (acc / n).detach()

    def generate(cond, seed, smoothed=None, extra=None):
        emb.open_clip = SmoothedCLIP(real_clip, smoothed) if smoothed is not None else real_clip
        try:
            return ep.run_vista_one_round(model, sampler, args.vista_dir, cond,
                                          sample_seed=seed, extra_cond=extra).cpu()
        finally:
            emb.open_clip = real_clip

    def noisy(x, seed):
        """One Gaussian draw at --sigma on the [-1, 1] frame, for the VAE-path defence."""
        torch.manual_seed(seed * 100)
        xn = torch.clamp(x + (args.sigma * 2.0) * torch.randn_like(x), -1.0, 1.0)
        # with --denoiser the VAE path gets the denoised copy, as the CLIP-path arm does
        return torch.clamp(den(xn, args.sigma), -1.0, 1.0) if den is not None else xn

    if args.defend == "vae" and args.draws != 1:
        raise SystemExit("--defend vae needs --draws 1 (see --help)")

    arms = ("clean", "attacked", "attacked_defended", "clean_defended")
    acc = {a: {"psnr": [], "ssim": [], "lpips": []} for a in arms}
    det = {a: {"gt": 0, "hit": 0} for a in ("real",) + arms}
    rows = []
    for i, clip in enumerate(clips):
        sid = args.scene_start + i
        seed = 1000 + sid
        paths = [os.path.join(args.nuscenes_root, p) for p in clip["frames"][:25]]
        gt_f = torch.stack([(load_img(p) + 1) / 2 for p in paths]).cpu()
        gt = to_u8(gt_f)
        x = load_img(paths[0]).unsqueeze(0)
        if args.adaptive == "none":
            adv = pgd_attack(model, x, eps=args.eps / 255, alpha=1 / 255,
                             n_steps=args.steps, mode=args.attack)
        else:
            from adaptive_vae import adaptive_vae_attack
            adv = adaptive_vae_attack(model, x, den, args.sigma, args.eps / 255,
                                      1 / 255, args.steps, args.eot_draws,
                                      args.adaptive)

        if args.defend == "clip":
            outs = {
                "clean": generate(x, seed),
                "attacked": generate(adv, seed),
                "attacked_defended": generate(adv, seed, embed_mean(adv, args.sigma, args.draws, seed)),
                "clean_defended": generate(x, seed, embed_mean(x, args.sigma, args.draws, seed)),
            }
        else:
            # the VAE path sees the noisy copy, the CLIP path the frame as given
            outs = {
                "clean": generate(x, seed),
                "attacked": generate(adv, seed),
                "attacked_defended": generate(adv, seed, extra={"cond_frames": noisy(adv, seed)}),
                "clean_defended": generate(x, seed, extra={"cond_frames": noisy(x, seed)}),
            }
        if stores:
            # the same 8-bit store the generation pipeline writes, so every downstream tool applies
            fr = lambda d, kind: os.path.join(d, "frames", f"{sid}_{kind}_fullres.pt")
            save_frames(fr(stores["main"], "clean"), outs["clean"], gt_f)
            save_frames(fr(stores["main"], "adv"), outs["attacked"], gt_f)
            save_frames(fr(stores["def"], "adv"), outs["attacked_defended"], gt_f)
            save_frames(fr(stores["cdef"], "adv"), outs["clean_defended"], gt_f)
            clips_run.append({"scene_id": sid, "drive": ep._scene_prefix_from_path(clip["frames"][0]),
                              "frames": clip["frames"]})

        # the detector rows: pixel metrics cannot tell a sharp car from a smooth smear in its
        # place, and object recall is what the rest of the study reports
        aligned = ep.get_aligned_real_gt(nusc, clip["frames"][:25], 1024, 576)
        cdet = {a: {"gt": 0, "hit": 0} for a in det}
        ts = [t for t in sorted(aligned) if aligned[t] and t > 0]
        if ts:
            batch, tag = [], []
            for a, v in list(outs.items()) + [("real", None)]:
                src = gt if a == "real" else to_u8(v)
                for t in ts:
                    if t < len(src):
                        batch.append(torch.from_numpy(src[t]).permute(2, 0, 1).float() / 255.0)
                        tag.append((a, t))
            boxes = _sam3_detect_batch(torch.stack(batch), conf=0.5, nms_iou=0.5, timeout=21600)
            for (a, t), bx in zip(tag, boxes):
                h = match_ctr(aligned[t], bx)
                for d in (det[a], cdet[a]):
                    d["gt"] += len(aligned[t])
                    d["hit"] += h

        # per-clip counts too, so recall can be paired clip by clip across shards
        r = {"sid": sid, "detection": cdet}
        for a, v in outs.items():
            gen = to_u8(v)[:len(gt)]
            n = min(len(gen), len(gt))
            # frame 0 is the autoencoder's copy of the input, not a prediction
            p = float(np.mean(psnr_curve(gt[1:n], gen[1:n])))
            s = float(np.mean(ssim_curve(gt[1:n], gen[1:n])))
            l = float(np.mean(lpips_curve(lp, gt[1:n], gen[1:n])))
            acc[a]["psnr"].append(p); acc[a]["ssim"].append(s); acc[a]["lpips"].append(l)
            r[a] = {"psnr": p, "ssim": s, "lpips": l}
        rows.append(r)
        print(f"  clip {sid}: clean ssim={r['clean']['ssim']:.4f} "
              f"adv={r['attacked']['ssim']:.4f} adv+def={r['attacked_defended']['ssim']:.4f}",
              flush=True)
        del outs
        torch.cuda.empty_cache()

    print("\n" + "=" * 74, flush=True)
    print(f"ENCODER SMOOTHING ON THE VIDEO  (attack={args.attack}, defend={args.defend}, sigma={args.sigma}, "
          f"{args.draws} draws, denoiser={args.denoiser or 'none'}, {len(rows)} clips)", flush=True)
    print(f"{'arm':<22}{'PSNR':>10}{'SSIM':>10}{'LPIPS':>10}", flush=True)
    summary = {}
    for a in arms:
        m = {k: float(np.mean(v)) for k, v in acc[a].items()}
        summary[a] = m
        print(f"{a:<22}{m['psnr']:>10.3f}{m['ssim']:>10.4f}{m['lpips']:>10.4f}", flush=True)
    print("-" * 74, flush=True)
    print(f"{'arm':<22}{'recall':>10}", flush=True)
    for a in ("real",) + arms:
        d = det[a]
        rec = d["hit"] / max(d["gt"], 1)
        summary.setdefault(a, {})["recall"] = rec
        print(f"{a:<22}{rec:>10.1%}", flush=True)
    rg = summary["attacked_defended"]["recall"] - summary["attacked"]["recall"]
    rc = summary["clean_defended"]["recall"] - summary["clean"]["recall"]
    print(f"recall recovered under attack {rg * 100:+.1f} pts, cost on clean {rc * 100:+.1f} pts",
          flush=True)
    print("-" * 74, flush=True)
    g = summary["attacked_defended"]["ssim"] - summary["attacked"]["ssim"]
    c = summary["clean_defended"]["ssim"] - summary["clean"]["ssim"]
    print(f"SSIM recovered under attack : {g:+.4f}", flush=True)
    print(f"SSIM cost on clean input    : {c:+.4f}", flush=True)
    print("The defence is worth having only if the first is larger than the second is negative.",
          flush=True)
    print("=" * 74, flush=True)

    out = {"attack": args.attack, "defend": args.defend, "denoiser": args.denoiser, "sigma": args.sigma, "draws": args.draws,
           "n_scenes": len(rows), "eps_255": args.eps, "steps": args.steps,
           "summary": summary, "per_clip": rows,
           # raw hit/gt per arm: shards are pooled by these, never by averaging rates
           "detection_counts": det}
    if stores:
        for d in stores.values():
            with open(os.path.join(d, "clips_run.json"), "w") as f:
                json.dump(clips_run, f, indent=1)
        out["frame_stores"] = stores
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
