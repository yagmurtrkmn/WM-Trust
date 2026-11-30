"""Does randomized smoothing at the encoder remove the attack? Measured as defence_sweep.py measures.

The defended latent is the mean over N noisy copies of the frame, each optionally cleaned by the
one-step ADM denoiser (surgwm.defences.denoise):

    z_bar(x) = (1/N) sum_i E( D( x + sigma * xi_i ) ),   xi_i ~ N(0, I),   D = identity or ADM

    d_attack = ||z_bar(x + delta) - E(x)|| / ||E(x)||     what survives
    d_cost   = ||z_bar(x)         - E(x)|| / ||E(x)||     the defence's own damage

judged by surgwm.defences.verdict. sigma in {0.02, 0.05, 0.10, 0.25} on the [0, 1] scale (the
attack's own budget is 0.031), N = 1, 8, 32 nested (the first 1 and 8 of the same 32 draws). A
clip's clean and attacked frames get the same draws (seed 1000 + its index), so their difference is
the attack and not the draw.

Controls: sigma 0 and N 1 (must reproduce the undefended numbers); the denoiser told sigma but
given the frame without noise; N 1 (the baseline the average has to beat).

Attackers: the cached PGD frames (eps 8 and 2, against the undefended VAE) and same-budget random
noise; optionally (--eot-steps > 0) PGD at eps 8 against the defended latent itself
(surgwm.attacks.eot). The stored run used --eot-steps 0.

Per-frame results go to <out>/<clip>.json (resumable); ``--report`` pools them.

Inputs   round3, attacks_div, attacks_matched, ADM checkpoint
Outputs  defence/smoothing/{<clip>.json, smoothing_sweep.json, eot/*.png}

    python experiments/robustness/smoothing_sweep.py \\
        --denoiser $SURGWM_MODELS/adm/256x256_diffusion_uncond.pt --eot-steps 0
    python experiments/robustness/smoothing_sweep.py --report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from common import DIFFERENT_SCENE, UNDEFENDED, attack_frames, attacked_names, clean_frame, run

from surgwm.defences.verdict import verdict
from surgwm.io.jsonfile import write_json

SIGMAS = (0.02, 0.05, 0.10, 0.25)  # [0, 1] pixel scale
DRAWS = (1, 8, 32)


def configs(sigmas, with_denoiser: bool) -> list[tuple[str, float, bool, bool, int]]:
    """(name, sigma, denoised, denoise_only, n_max) of every defence row."""
    c = [("control: sigma 0, N 1", 0.0, False, False, 1)]
    for den in (False, True) if with_denoiser else (False,):
        for s in sigmas:
            c.append((f"sigma {s}" + (" + denoiser" if den else ""), s, den, False, max(DRAWS)))
    if with_denoiser:
        for s in sigmas:
            c.append((f"denoiser only, no noise, told {s}", s, True, True, 1))
    return c


def sweep(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.eot import eot_pgd
    from surgwm.defences.denoise import ADMDenoiser, smoothed_latents
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    torch.backends.cudnn.benchmark = False
    conds = attack_frames()
    bases = attacked_names()[: args.n_frames]
    picked = [bases[i] for i in args.frames] if args.frames else bases
    enable_encoder_grad()
    vae = load_vae()
    den = ADMDenoiser(args.denoiser, fp16=not args.den_fp32) if args.denoiser else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps, alpha = 8 / 255 * 2, 1 / 255 * 2

    for b in picked:
        k = bases.index(b)
        seed = 1000 + k  # the defence's draws; shared by every condition of the clip
        path = out / f"{b}.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        x0 = load_frame(clean_frame(b))
        with torch.no_grad():
            z0 = vae.encode(x0).float()
        frames = {c: load_frame(d / pat.format(b=b)) for c, (d, pat) in conds.items()}
        print(f"\n{b}", flush=True)

        for name, s, use_den, den_only, n_max in configs(args.sigmas, den is not None):
            if name in res and all(c in res[name] for c in conds):
                continue
            t0 = time.time()
            res[name] = {}
            zc = None
            for c, x in frames.items():
                zb = smoothed_latents(vae, den if use_den else None, x, s, seed, n_max, den_only)
                if c == "clean":
                    zc = zb
                res[name][c] = {
                    str(n): {
                        "vs_clean": rel_disp(z, z0),
                        "vs_defended_clean": rel_disp(z, zc[n]) if zc else 0.0,
                    }
                    for n, z in zb.items()
                }
            res[name]["seconds"] = time.time() - t0
            write_json(path, res)
            top = str(max(int(n) for n in res[name]["clean"]))
            print(
                f"  {name:38s} N={top:>2s} cost {res[name]['clean'][top]['vs_clean']:.3f}  "
                f"pgd8 {res[name]['pgd8'][top]['vs_clean']:.3f}  "
                f"pgd2 {res[name]['pgd2'][top]['vs_clean']:.3f}  ({res[name]['seconds']:.0f}s)",
                flush=True,
            )

        if args.eot_steps <= 0:
            continue
        for s in args.eot_sigmas:
            for use_den in (False, True) if den is not None else (False,):
                name = f"sigma {s}" + (" + denoiser" if use_den else "")
                if "eot8" in res.setdefault(name, {}):
                    continue
                t0 = time.time()
                adv = eot_pgd(
                    vae,
                    den if use_den else None,
                    x0,
                    z0,
                    s,
                    eps,
                    alpha,
                    args.eot_steps,
                    args.eot_draws,
                    seed=50_000 + k,
                )
                png = out / "eot" / f"{b}__eot8_s{s}{'_den' if use_den else ''}.png"
                save_frame(adv, png)
                adv = load_frame(png)
                zb = smoothed_latents(vae, den if use_den else None, adv, s, seed)
                zc = smoothed_latents(vae, den if use_den else None, x0, s, seed)
                with torch.no_grad():
                    undef = rel_disp(vae.encode(adv).float(), z0)
                res[name]["eot8"] = {
                    str(n): {"vs_clean": rel_disp(z, z0), "vs_defended_clean": rel_disp(z, zc[n])}
                    for n, z in zb.items()
                }
                res[name]["eot8_undefended"] = undef
                res[name]["eot8_seconds"] = time.time() - t0
                res[name]["eot8_setup"] = {
                    "eps_255": 8,
                    "alpha_255": 1,
                    "steps": args.eot_steps,
                    "draws_per_step": args.eot_draws,
                    "bpda": use_den,
                }
                write_json(path, res)
                print(
                    f"  EOT  {name:33s} defended {res[name]['eot8']['32']['vs_clean']:.3f}  "
                    f"undefended VAE {undef:.3f}  ({time.time() - t0:.0f}s)",
                    flush=True,
                )


def report(out: Path) -> None:
    files = sorted(out.glob("*.json"))
    per = {f.stem: json.loads(f.read_text()) for f in files if f.stem != "smoothing_sweep"}
    names = []
    for r in per.values():
        names += [n for n in r if n not in names]

    def mean(name, cond, n, key="vs_clean"):
        v = [
            r[name][cond][n][key]
            for r in per.values()
            if name in r and cond in r[name] and n in r[name][cond]
        ]
        return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)

    print(
        f"{len(per)} frames | undefended: pgd8 {UNDEFENDED['pgd8']}  pgd2 {UNDEFENDED['pgd2']}  "
        f"rand8 {UNDEFENDED['rand8']} | different scene {DIFFERENT_SCENE}"
    )
    print(
        f"{'defence':38s} {'N':>3s} {'cost':>7s} {'rand8':>7s} {'pgd8':>7s} {'pgd2':>7s} "
        f"{'EOT8':>7s}   verdict (cached pgd8) / verdict (EOT)"
    )
    print("-" * 120)
    table = {}
    for name in names:
        for n in map(str, DRAWS):
            cost, k = mean(name, "clean", n)
            if k == 0:
                continue
            row = {c: mean(name, c, n)[0] for c in UNDEFENDED}
            eot, ke = mean(name, "eot8", n)
            row.update(
                eot8=eot,
                n_frames=k,
                n_frames_eot=ke,
                verdict=verdict(cost, row["pgd8"], UNDEFENDED["pgd8"]),
                verdict_eot=verdict(cost, eot, UNDEFENDED["pgd8"]) if ke else None,
            )
            table[f"{name} | N {n}"] = row
            print(
                f"{name:38s} {n:>3s} {cost:7.3f} {row['rand8']:7.3f} {row['pgd8']:7.3f} "
                f"{row['pgd2']:7.3f} {eot if ke else float('nan'):7.3f}   "
                f"{row['verdict']} / {row['verdict_eot'] or '-'}"
            )
    dst = write_json(
        out / "smoothing_sweep.json",
        {
            "rows": table,
            "frames": sorted(per),
            "undefended": dict(UNDEFENDED),
            "different_scene_reference": DIFFERENT_SCENE,
        },
    )
    print(f"\n-> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="indices into the 8")
    ap.add_argument("--sigmas", type=float, nargs="*", default=list(SIGMAS))
    ap.add_argument("--denoiser", default=None, help="ADM checkpoint; without it no denoiser rows")
    ap.add_argument("--eot-sigmas", type=float, nargs="*", default=list(SIGMAS))
    ap.add_argument("--eot-steps", type=int, default=50, help="0 skips the adaptive attacker")
    ap.add_argument("--eot-draws", type=int, default=8)
    ap.add_argument("--den-fp32", action="store_true", help="denoiser in fp32 (default fp16)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument(
        "--out", default=None, help="per-frame results; default $SURGWM_RUNS/robustness/defence/smoothing"
    )
    args = ap.parse_args()
    out = Path(args.out) if args.out else run("defence") / "smoothing"
    if args.report:
        report(out)
    else:
        args.out = str(out)
        sweep(args)


if __name__ == "__main__":
    main()
