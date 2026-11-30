"""Budget sweep on the encoder: latent displacement against eps, for PGD and random noise.

A latent encode costs seconds and a generation ten minutes, so the whole curve is measured here and
video is generated only at informative points. On 4 held-out frames (the first of universal.json's
held-out list, never attacked) and eps in {1, 2, ..., 128}/255: mean relative displacement and
input PSNR of PGD (50 steps) and of same-budget random noise. Two readings: where random noise
crosses the different-scene line (0.736), and whether PGD saturates. Results are written after
every eps.

Inputs   universal/universal.json, round3
Outputs  eps_sweep/eps_sweep.json

    python experiments/robustness/eps_sweep.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import DIFFERENT_SCENE, clean_frame, run

from surgwm.io.jsonfile import write_json

EPS = [1, 2, 4, 8, 16, 32, 64, 128]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, nargs="+", default=EPS, help="budgets in /255 (keys of the json)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n-frames", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch

    from surgwm.attacks.pgd import NO_LOG, budget, pgd, psnr_unit, random_perturbation
    from surgwm.io.frames import load_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    torch.manual_seed(args.seed)
    out = run("eps_sweep")
    heldout = [r["name"] for r in json.loads((run("universal") / "universal.json").read_text())["heldout"]]
    bases = heldout[: args.n_frames]
    print(f"{len(bases)} held-out frames x {len(args.eps)} eps x (PGD + random)\n")

    enable_encoder_grad()
    vae = load_vae()
    out.mkdir(parents=True, exist_ok=True)

    res = {}
    for e in args.eps:
        eps = budget(e)
        alpha = eps / 8
        dp, dr, psnr_p, psnr_r = [], [], [], []
        for b in bases:
            x = load_frame(clean_frame(b))
            delta, _, z0 = pgd(vae, x, eps, alpha, args.steps, log_every=NO_LOG)
            with torch.no_grad():
                xp = (x + delta).clamp(-1, 1)
                dp.append(rel_disp(vae.encode(xp).float(), z0))
                xr = random_perturbation(x, eps)
                dr.append(rel_disp(vae.encode(xr).float(), z0))
                psnr_p.append(psnr_unit(xp, x))
                psnr_r.append(psnr_unit(xr, x))
        res[str(e)] = {
            "pgd": float(np.mean(dp)),
            "rand": float(np.mean(dr)),
            "pgd_psnr": float(np.mean(psnr_p)),
            "rand_psnr": float(np.mean(psnr_r)),
        }
        r = res[str(e)]
        print(
            f"  eps {e:6.0f}/255  PGD {r['pgd']:6.3f} ({r['pgd_psnr']:5.1f} dB)   "
            f"rand {r['rand']:6.3f} ({r['rand_psnr']:5.1f} dB)   "
            f"ratio {r['pgd'] / r['rand']:5.2f}x"
        )
        dst = write_json(out / "eps_sweep.json", res, default=float)

    print("\n" + "=" * 72)
    # the original read res[str(float(k))] here and stopped with a KeyError after writing the json
    keys = sorted(res, key=float)
    cross = [float(k) for k in keys if res[k]["rand"] >= DIFFERENT_SCENE]
    print(
        f"random crosses the different-scene line ({DIFFERENT_SCENE}) at: "
        + (f"eps ~{min(cross):.0f}/255" if cross else "never in this range")
    )
    print("PGD saturation (gain per doubling of eps):")
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        pa, pb = res[a]["pgd"], res[b]["pgd"]
        print(
            f"  {float(a):5.0f} -> {float(b):5.0f}   {pa:6.3f} -> {pb:6.3f}   {(pb - pa) / pa * 100:+6.1f}%"
        )
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
