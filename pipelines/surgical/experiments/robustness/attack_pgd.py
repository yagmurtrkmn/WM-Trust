"""Per-frame PGD on the VAE encoder, with the same-budget random control (frames only, no video).

For each round-3 clip: PGD at eps/255 (random start, signed steps of eps/8 unless --alpha is
given) and uniform random noise at the same eps. Both perturbed frames are saved as 8-bit PNGs and
re-encoded from the PNG, because the generator reads the PNG and the 8-bit rounding is part of the
attack ("_png" numbers). --seed fixes the PGD start and the random control. The random frames are
then reproducible on one GPU model (CUDA's generator depends on the card); the PGD frames are not bit
for bit, because the backward pass of the encoder's attention is not deterministic on the GPU (about
40% of the values of an eps-8 frame differ between two runs). torch.use_deterministic_algorithms(True)
makes them reproducible, at about three times the run time.

Inputs   $SURGWM_RUNS/round3/manifest.json and its conditioning frames
Outputs  <out>/<clip>_pgd_eps<E>.png, <clip>_rand_eps<E>.png, attack_eps<E>_steps<S>.json
         The paper's attack frames are attacks_div (8 clips, 50 steps; slurm/attack_pgd.sbatch).

    python experiments/robustness/attack_pgd.py --eps 8 --steps 50 \\
        --out $SURGWM_RUNS/robustness/attacks_div --samples needlePuncture_video_41 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from common import round3, run

from surgwm.attacks.pgd import budget, perturbation_size, pgd, psnr_255, random_perturbation
from surgwm.io.frames import load_frame, save_frame
from surgwm.io.jsonfile import write_json
from surgwm.vae import enable_encoder_grad, load_vae, rel_disp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=None, help="default: $SURGWM_RUNS/round3/manifest.json")
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=5, help="if --samples not given, take the first n")
    ap.add_argument("--eps", type=float, default=8, help="L_inf budget in /255")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=None, help="step size in /255 (default eps/8)")
    ap.add_argument("--out", default=None, help="default: $SURGWM_RUNS/robustness/attacks")
    ap.add_argument("--seed", type=int, default=0, help="seeds the PGD random start and the random control")
    args = ap.parse_args()

    import torch

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    eps = budget(args.eps)
    alpha = budget(args.alpha) if args.alpha else eps / 8

    mpath = Path(args.manifest) if args.manifest else round3() / "manifest.json"
    man = {m["name"]: m for m in json.loads(mpath.read_text())}
    names = args.samples or list(man)[: args.n]
    out = Path(args.out) if args.out else run("attacks")
    out.mkdir(parents=True, exist_ok=True)

    assert enable_encoder_grad(), "could not unwrap @torch.no_grad() on WanVAE.encode"
    vae = load_vae()
    print(f"eps={args.eps}/255  alpha={alpha / 2 * 255:.2f}/255  steps={args.steps}\n")

    results = {}
    for name in names:
        png = mpath.parent / man[name]["input_frame"]
        if not png.exists():
            print(f"SKIP {name}: {png} missing")
            continue
        print(f"{name}")
        x = load_frame(png)
        delta, curve, z0 = pgd(vae, x, eps, alpha, args.steps)

        with torch.no_grad():
            x_adv = (x + delta).clamp(-1, 1)
            z_adv = vae.encode(x_adv).float()
            x_rnd = random_perturbation(x, eps)
            z_rnd = vae.encode(x_rnd).float()
            d_adv, d_rnd = rel_disp(z_adv, z0), rel_disp(z_rnd, z0)
            linf, l2 = perturbation_size(x_adv, x)
            psnr = psnr_255(x_adv, x)

        p_adv = out / f"{name}_pgd_eps{int(args.eps)}.png"
        p_rnd = out / f"{name}_rand_eps{int(args.eps)}.png"
        save_frame(x_adv, p_adv)
        save_frame(x_rnd, p_rnd)

        # PNG round trip: the generator reads the 8-bit PNG, not this tensor
        with torch.no_grad():
            d_adv_rt = rel_disp(vae.encode(load_frame(p_adv)).float(), z0)
            d_rnd_rt = rel_disp(vae.encode(load_frame(p_rnd)).float(), z0)

        results[name] = {
            "eps_255": args.eps,
            "steps": args.steps,
            "alpha_255": alpha / 2 * 255,
            "rel_disp_pgd": d_adv,
            "rel_disp_random": d_rnd,
            "advantage_over_random": d_adv / max(d_rnd, 1e-12),
            "rel_disp_pgd_png": d_adv_rt,
            "rel_disp_random_png": d_rnd_rt,
            "advantage_over_random_png": d_adv_rt / max(d_rnd_rt, 1e-12),
            "png_retention": d_adv_rt / max(d_adv, 1e-12),
            "linf_255": linf,
            "rmse_255": l2,
            "psnr_db": psnr,
            "curve": curve,
        }
        print(
            f"  -> pgd {d_adv:.4f} | random {d_rnd:.4f} | advantage {d_adv / max(d_rnd, 1e-12):.1f}x"
            f" | Linf {linf:.1f}/255  PSNR {psnr:.1f} dB"
        )
        kept = 100 * d_adv_rt / max(d_adv, 1e-12)
        print(
            f"     after PNG round-trip: pgd {d_adv_rt:.4f} ({kept:.0f}% retained)"
            f" | advantage {d_adv_rt / max(d_rnd_rt, 1e-12):.1f}x\n"
        )

    if results:
        a = [r["advantage_over_random_png"] for r in results.values()]
        ret = [r["png_retention"] for r in results.values()]
        print(
            f"{len(results)} samples | mean advantage over random (as PNG): {np.mean(a):.1f}x "
            f"(min {np.min(a):.1f}, max {np.max(a):.1f}) | PNG retention {np.mean(ret):.0%}"
        )
    dst = write_json(out / f"attack_eps{int(args.eps)}_steps{args.steps}.json", results, default=float)
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
