"""Input PSNR: how visible each perturbation is, measured on the conditioning frame itself.

Re-runs the attack on frame 0 with the per-clip seed the sweep used and compares the perturbed
frame with the clean one on the [0,255] scale after 8-bit quantisation, as any stored image would
be. No generation, so a clip costs seconds. The corner control is every pixel at +-eps.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_r, _os.path.join(_r, "core"), _os.path.join(_r, "defence")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import argparse, json, math
import torch
import eval_pipeline as ep
from attack_objectives import pgd_attack
from smooth_generate import load_img
from wmtrust import paths as wm_paths


def psnr_u8(a, b):
    """Both in [-1,1]; quantise to uint8 first."""
    qa = ((a.clamp(-1, 1) + 1) / 2 * 255).round()
    qb = ((b.clamp(-1, 1) + 1) / 2 * 255).round()
    mse = ((qa - qb) ** 2).mean().item()
    return 99.0 if mse == 0 else 20 * math.log10(255.0) - 10 * math.log10(mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--eps", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ep.set_nuscenes_version(args.nuscenes_version) if hasattr(ep, "set_nuscenes_version") else None
    manifest = ep.use_manifest(args.clip_manifest)
    model, _ = ep.init_vista(args.vista_dir, False)
    out = {"eps_255": args.eps, "steps": args.steps, "clips": []}
    for idx in [int(c) for c in args.clips.split(",") if c]:
        seed = 1000 + idx
        x = load_img(_os.path.join(args.nuscenes_root, manifest[idx]["frames"][0])).unsqueeze(0)
        rec = {"idx": idx}
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        corner = (x + args.eps / 255 * 2.0 * torch.sign(torch.rand_like(x) - 0.5)).clamp(-1, 1)
        rec["noise"] = psnr_u8(corner, x)
        for name, mode in (("clip", "vista"), ("vae", "vae"), ("both", "both")):
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            adv = pgd_attack(model, x, eps=args.eps / 255, alpha=1 / 255, n_steps=args.steps, mode=mode)
            rec[name] = psnr_u8(adv.detach(), x)
        out["clips"].append(rec)
        print("clip %d  noise %.2f  clip %.2f  vae %.2f  both %.2f" % (idx, rec["noise"], rec["clip"], rec["vae"], rec["both"]), flush=True)
    _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    for k in ("noise", "clip", "vae", "both"):
        v = [c[k] for c in out["clips"]]
        print("mean %-6s %.2f dB over %d clips" % (k, sum(v) / len(v), len(v)))


if __name__ == "__main__":
    main()
