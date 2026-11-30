"""The denoising defence on the same-budget random-noise input, the row the attack tables lack.

The noisy input is rebuilt exactly as generate_arms.py --noise_control built it (seed 1000 + clip, corner
noise at eps), then defended exactly as its published "both: ... + N 1, sigma 0.1, denoiser" arms were: one
noisy copy (sigma 0.10 on [0, 1]) cleaned by the ADM denoiser, read by both encoders. Scoring repeats the
sweep: SAM 3 on every annotated predicted frame, centre rule, PSNR/SSIM/LPIPS over frames 1..24.
--check also regenerates the undefended noise video and compares it with the stored one.
--no_score only generates and saves; --score_only reads the saved frames back and runs SAM 3 once per --batch_clips
clips (conf 0.05 with scores, recall at 0.5, so the same pass also gives precision and AP).

  python defence/generate_noise_denoised.py --vista_dir Vista --nuscenes_root WAYMO --clip_manifest MAN --clips 0,1 \
      --denoiser adm:CKPT --save_frames DIR --out out.json [--check DIR_OF_STORED_NOISE_VIDEOS] [--no_score | --score_only]
"""
import os as _os, sys as _sys
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here), _os.path.join(_os.path.dirname(_here), "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_here), "defence"))

import argparse, io, json, time
import numpy as np
import torch
from PIL import Image

from wmtrust import paths as wm_paths

SLUG = "noise_control_N_1_sigma_0_1_denoiser"


def to_u8(v):
    return (v.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--clips", required=True, help="comma list of manifest indices, or a:b for a range")
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--denoiser", default=None, help="adm:<path>")
    ap.add_argument("--no_score", action="store_true", help="generate and save only")
    ap.add_argument("--score_only", action="store_true", help="score the frames saved under --save_frames")
    ap.add_argument("--batch_clips", type=int, default=20, help="clips per SAM 3 call in --score_only")
    ap.add_argument("--adm_repo", default=str(wm_paths.get("EXTERNAL_ROOT", "guided-diffusion")))
    ap.add_argument("--check", default=None, help="stored noise_control videos to compare the undefended noise video with")
    ap.add_argument("--save_frames", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import eval_pipeline as ep
    from metrics import _sam3_detect_batch
    from denoiser import build as build_denoiser
    from smooth_generate import SmoothedCLIP, load_img
    from wmtrust.attacks.noise import random_control
    from wmtrust.metrics.detection import match_ctr
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

    ep._NUSC_VERSION = args.nuscenes_version
    manifest = ep.use_manifest(args.clip_manifest)
    nusc = ep.get_nusc(args.nuscenes_root)
    lp = lpips_model()
    idxs = (list(range(*map(int, args.clips.split(":")))) if ":" in args.clips
            else [int(c) for c in args.clips.split(",") if c])
    if args.score_only:
        return score(args, ep, nusc, manifest, lp, idxs, load_img, _sam3_detect_batch, match_ctr,
                     (psnr_curve, ssim_curve, lpips_curve))
    model, sampler = ep.init_vista(args.vista_dir, True)
    den = build_denoiser(args.denoiser, "cuda", args.adm_repo)
    clip_emb = next(e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames_without_noise")
    vae_emb = next(e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames")
    real_clip = clip_emb.open_clip

    def copy(x, seed):                         # smoothing_sweep.copies with N 1, sigma_add = sigma_tell, denoised
        torch.manual_seed(seed * 100)
        xn = torch.clamp(x + (args.sigma * 2.0) * torch.randn_like(x), -1.0, 1.0)
        return torch.clamp(den(xn, args.sigma), -1.0, 1.0)

    @torch.no_grad()
    def defended(x, seed):                     # generate_arms clip_mean + vae_mean on the same copy, then generate
        c = copy(x, seed)
        dev = next(real_clip.parameters()).device; real_clip.cuda()
        e = real_clip(c).float().detach(); real_clip.to(dev)
        c = copy(x, seed)
        enc = vae_emb.encoder; dev = next(enc.parameters()).device; enc.cuda()
        with torch.autocast("cuda", enabled=not vae_emb.disable_encoder_autocast):
            z = enc.encode(c) if vae_emb.is_ae else enc(c)
        z = (z.float() * vae_emb.scale_factor).detach(); enc.to(dev)
        clip_emb.open_clip = SmoothedCLIP(real_clip, e)
        vae_emb.skip_encode = True
        try:
            return to_u8(ep.run_vista_one_round(model, sampler, args.vista_dir, x, sample_seed=seed,
                                                extra_cond={"cond_frames": z}).cpu())
        finally:
            clip_emb.open_clip = real_clip
            vae_emb.skip_encode = False

    def save(name, idx, v):
        d = _os.path.join(args.save_frames, name); _os.makedirs(d, exist_ok=True)
        blob = {}
        for t, f in enumerate(v):
            b = io.BytesIO(); Image.fromarray(f).save(b, format="JPEG", quality=95)   # as every published row's store
            blob["f%02d" % t] = np.frombuffer(b.getvalue(), dtype=np.uint8)
        np.savez(_os.path.join(d, "clip%05d.npz" % idx), **blob)

    out = {"eps_255": args.eps, "sigma": args.sigma, "denoiser": args.denoiser, "arm": SLUG, "clips": []}
    for idx in idxs:
        t0 = time.time()
        seed = 1000 + idx
        paths = [_os.path.join(args.nuscenes_root, p) for p in manifest[idx]["frames"][:25]]
        gt = to_u8(torch.stack([(load_img(p) + 1) / 2 for p in paths]).cpu())
        x = load_img(paths[0]).unsqueeze(0)
        torch.manual_seed(seed)                # as generate_arms --noise_control
        torch.cuda.manual_seed_all(seed)
        xn = random_control(x, args.eps / 255 * 2.0, "corner")
        in_psnr = float(psnr_curve(to_u8(((x + 1) / 2).cpu()), to_u8(((xn + 1) / 2).cpu()))[0])
        v = defended(xn, seed)
        save(SLUG, idx, v)
        rec = {"idx": idx, "input_psnr": in_psnr}
        if args.check:
            vn = to_u8(ep.run_vista_one_round(model, sampler, args.vista_dir, xn, sample_seed=seed).cpu())
            z = np.load(_os.path.join(args.check, "clip%05d.npz" % idx))
            st = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)])
            rec["noise_repro_psnr"] = float(np.mean(psnr_curve(st[1:], vn[1:])))
        g = hit = 0
        if not args.no_score:
            aligned = ep.get_aligned_real_gt(nusc, manifest[idx]["frames"][:25], 1024, 576)
            ts = [t for t in sorted(aligned) if aligned[t] and t > 0]
            if ts:
                boxes = _sam3_detect_batch(torch.stack([torch.from_numpy(v[t]).permute(2, 0, 1).float() / 255.0 for t in ts]),
                                           conf=0.5, nms_iou=0.5, timeout=21600)
                for t, bx in zip(ts, boxes):
                    g += len(aligned[t]); hit += match_ctr(aligned[t], bx)
            n = min(len(v), len(gt))
            rec.update({"psnr": float(np.mean(psnr_curve(gt[1:n], v[1:n]))), "ssim": float(np.mean(ssim_curve(gt[1:n], v[1:n]))),
                        "lpips": float(np.mean(lpips_curve(lp, gt[1:n], v[1:n]))), "gt": g, "hit": hit})
        rec["seconds"] = round(time.time() - t0)
        out["clips"].append(rec)
        print(f"clip {idx}: recall {'-' if args.no_score else f'{100 * hit / max(g, 1):.1f}'}, input PSNR {in_psnr:.1f}, "
              f"repro {rec.get('noise_repro_psnr', float('nan')):.1f} dB, {rec['seconds']} s", flush=True)
        _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
        torch.cuda.empty_cache()
    print("wrote", args.out, flush=True)


def score(args, ep, nusc, manifest, lp, idxs, load_img, sam3, match_ctr, curves):
    """Score saved frames: pixel metrics per clip, SAM 3 over --batch_clips clips per call, records for pooled AP."""
    from wmtrust.metrics.detection import average_precision, greedy_match_by_score
    psnr_curve, ssim_curve, lpips_curve = curves
    out = {"eps_255": args.eps, "sigma": args.sigma, "arm": SLUG, "conf": 0.05, "report_conf": 0.5, "clips": []}
    for i in range(0, len(idxs), args.batch_clips):
        t0, part, frames, tags = time.time(), [], [], []
        for idx in idxs[i:i + args.batch_clips]:
            z = np.load(_os.path.join(args.save_frames, SLUG, "clip%05d.npz" % idx))
            v = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)])
            z.close()
            paths = [_os.path.join(args.nuscenes_root, p) for p in manifest[idx]["frames"][:25]]
            gt = to_u8(torch.stack([(load_img(p) + 1) / 2 for p in paths]).cpu())
            n = min(len(v), len(gt))
            rec = {"idx": idx, "psnr": float(np.mean(psnr_curve(gt[1:n], v[1:n]))), "ssim": float(np.mean(ssim_curve(gt[1:n], v[1:n]))),
                   "lpips": float(np.mean(lpips_curve(lp, gt[1:n], v[1:n]))), "gt": 0, "hit": 0, "records": []}
            part.append(rec)
            aligned = ep.get_aligned_real_gt(nusc, manifest[idx]["frames"][:25], 1024, 576)
            for t in [t for t in sorted(aligned) if aligned[t] and t > 0]:
                frames.append(torch.from_numpy(v[t]).permute(2, 0, 1).float() / 255.0); tags.append((rec, aligned[t]))
        got = sam3(torch.stack(frames), conf=0.05, nms_iou=0.5, timeout=21600, with_scores=True) if frames else ([], [])
        for (rec, g), boxes, scores in zip(tags, *got):       # with_scores returns (boxes per frame, scores per frame)
            rec["gt"] += len(g)
            rec["hit"] += match_ctr(g, [b for b, s in zip(boxes, scores) if s >= 0.5])
            rec["records"] += [[round(float(s), 4), int(l)] for s, l in zip(scores, greedy_match_by_score(g, boxes, scores))]
        out["clips"] += part
        _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"))
        print(f"  clips {part[0]['idx']}..{part[-1]['idx']}: {len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    r = sorted((x for c in out["clips"] for x in c["records"]), key=lambda x: -x[0])
    kept = [l for s, l in r if s >= 0.5]
    n_gt, hit = sum(c["gt"] for c in out["clips"]), sum(c["hit"] for c in out["clips"])
    print(f"{len(out['clips'])} clips: recall {100 * hit / max(n_gt, 1):.1f}, precision {100 * sum(kept) / max(len(kept), 1):.1f}, "
          f"AP {average_precision([tuple(x) for x in r], n_gt):.3f}", flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
