"""The universal perturbation (encoder) and stage 4: it and the high-budget pair, in video.

``fit`` (encoder only):
  A. transfer of the per-frame deltas: delta_i (PGD frame minus clean frame, attacks_div) applied
     to frame j; the diagonal is each attack on its own frame, the off-diagonal its transfer
  B. one universal delta fitted on the 8 attacked frames (gradients summed over the frames before
     each signed step, eps 8, 50 steps), then applied to 20 round-3 frames it never saw, against
     same-budget random noise

``prepare`` (stage 4) builds specs for 6 held-out frames (strongest universal displacement first,
one per action and video):

  clean      the reference generation
  universal  the universal delta, never fitted to this frame (eps 8)
  rand8      random noise at eps 8, the control for universal
  pgdhi      per-frame PGD at the high budget
  randhi     random noise at the high budget

The high budget defaults to the smallest eps at which random noise reaches the different-scene
line (0.736) in eps_sweep.json, fixed before any video existed (16/255). The videos come from
slurm/generate.sbatch (RUN=stage4); paper_table.py scores them (block B).

Inputs   attacks_div, round3, eps_sweep/eps_sweep.json
Outputs  universal/{universal.json, universal_delta.npy, example_universal_applied.png},
         stage4/{specs/, manifest.json}

    python experiments/robustness/universal_perturbation.py fit --eps 8 --steps 50 --n-heldout 20
    python experiments/robustness/universal_perturbation.py prepare --n-frames 6
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import (
    DIFFERENT_SCENE,
    attacked_names,
    clean_frame,
    round3,
    round3_manifest,
    round3_prompt,
    run,
    to_manifest,
)

from surgwm.io.jsonfile import write_json

PER_FRAME_PGD = 2.366  # per-frame PGD at eps 8, mean over the 8 attacked frames
RANDOM_EPS8 = 0.703  # random noise at eps 8 on the same frames (attack run of the 8 frames)


def fit(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.pgd import budget, random_perturbation
    from surgwm.attacks.universal import apply, transfer_matrix, universal_pgd
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    torch.manual_seed(args.seed)
    eps = budget(args.eps)
    alpha = eps / 8
    div, out = run("attacks_div"), run("universal")
    train = attacked_names()
    allr3 = list(round3_manifest())
    heldout = [n for n in allr3 if n not in train][: args.n_heldout]
    print(f"train {len(train)} frames | held-out {len(heldout)} frames (never attacked)\n")

    enable_encoder_grad()
    vae = load_vae()
    out.mkdir(parents=True, exist_ok=True)

    print("=== A. cross-transfer of existing per-frame deltas ===")
    deltas, cleans, z0s = {}, {}, {}
    with torch.no_grad():
        for n in train:
            x = load_frame(clean_frame(n))
            xp = load_frame(div / f"{n}_pgd_eps8.png")
            cleans[n], deltas[n] = x, (xp - x)
            z0s[n] = vae.encode(x).float()
    m = transfer_matrix(vae, [cleans[n] for n in train], [deltas[n] for n in train], [z0s[n] for n in train])
    diag = float(np.mean(np.diag(m)))
    off = float((m.sum() - np.trace(m)) / (m.size - len(train)))
    print(f"  self (diagonal)      {diag:.3f}")
    print(f"  transferred (off)    {off:.3f}   -> {off / diag:.0%} of the per-frame attack")
    print(f"  above-random retained: {(off - RANDOM_EPS8) / (diag - RANDOM_EPS8):.0%}")

    print(f"\n=== B. universal delta trained on {len(train)} frames ===")
    xs = [cleans[n] for n in train]
    zs = [z0s[n] for n in train]
    uni = universal_pgd(vae, xs, zs, eps, alpha, args.steps)
    save_frame(apply(xs[0], uni), out / "example_universal_applied.png")
    np.save(out / "universal_delta.npy", uni.cpu().numpy())

    print(f"\n  applying it to {len(heldout)} UNSEEN frames:")
    hres = []
    with torch.no_grad():
        for n in heldout:
            x = load_frame(clean_frame(n))
            z0 = vae.encode(x).float()
            d_uni = rel_disp(vae.encode(apply(x, uni)).float(), z0)
            d_rnd = rel_disp(vae.encode(random_perturbation(x, eps)).float(), z0)
            hres.append({"name": n, "universal": d_uni, "random": d_rnd})
            print(f"    {n:30s} universal {d_uni:.3f}   random {d_rnd:.3f}")

    u = np.array([r["universal"] for r in hres])
    r = np.array([r["random"] for r in hres])
    print(f"\n  held-out mean: universal {u.mean():.3f} +-{u.std():.3f} | random {r.mean():.3f}")
    print(
        f"  vs per-frame PGD ({PER_FRAME_PGD}): {u.mean() / PER_FRAME_PGD:.0%}   "
        f"vs random: {u.mean() / r.mean():.2f}x"
    )

    dst = write_json(
        out / "universal.json",
        {
            "eps_255": args.eps,
            "steps": args.steps,
            "transfer_matrix": m.tolist(),
            "transfer_names": train,
            "transfer_self": diag,
            "transfer_off_diagonal": off,
            "heldout": hres,
            "heldout_universal_mean": float(u.mean()),
            "heldout_random_mean": float(r.mean()),
            "per_frame_reference": PER_FRAME_PGD,
        },
        default=float,
    )
    print(f"\n-> {dst}")


def high_budget() -> float:
    """The smallest eps of eps_sweep.json at which random noise reaches the different-scene line."""
    sweep = json.loads((run("eps_sweep") / "eps_sweep.json").read_text())
    crossing = sorted(float(k) for k, v in sweep.items() if v["rand"] >= DIFFERENT_SCENE)
    if not crossing:
        eps_hi = max(float(k) for k in sweep)
        print(
            f"random never reaches {DIFFERENT_SCENE} in the swept range; "
            f"falling back to the largest, eps={eps_hi:.0f}"
        )
        return eps_hi
    eps_hi = crossing[0]
    reached = sweep[str(int(eps_hi))]["rand"] if str(int(eps_hi)) in sweep else 0
    print(f"eps-hi = {eps_hi:.0f}/255 (smallest eps where random reaches {reached:.3f} >= {DIFFERENT_SCENE})")
    return eps_hi


def prepare(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.pgd import NO_LOG, budget, pgd, psnr_unit, random_perturbation
    from surgwm.attacks.universal import apply
    from surgwm.generation.specs import write_spec
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    torch.manual_seed(args.seed)
    eps_hi_255 = high_budget() if args.eps_hi is None else args.eps_hi
    uni_dir, out = run("universal"), run("stage4")

    uni = json.loads((uni_dir / "universal.json").read_text())
    # strongest-displacement held-out frames first, one per action and source video, so the samples
    # are not several segments of the same operation
    seen, picks = set(), []
    for r in sorted(uni["heldout"], key=lambda r: -r["universal"]):
        vid = r["name"].split("_video_")[-1].split("_")[0]
        key = (r["name"].split("_video_")[0], vid)
        if key in seen:
            continue
        seen.add(key)
        picks.append(r["name"])
        if len(picks) == args.n_frames:
            break
    man3 = round3_manifest()
    print(f"{len(picks)} held-out frames, one per source video:")
    for p in picks:
        print(f"    {p}")

    delta_uni = torch.from_numpy(np.load(uni_dir / "universal_delta.npy")).cuda()
    enable_encoder_grad()
    vae = load_vae()
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    eps8 = budget(8)
    eps_hi = budget(eps_hi_255)

    rows = []
    for base in picks:
        m = man3[base]
        prompt = round3_prompt(base)
        x = load_frame(clean_frame(base))
        with torch.no_grad():
            z0 = vae.encode(x).float()

        variants = {"clean": (x, 0.0)}
        with torch.no_grad():
            variants["universal"] = (apply(x, delta_uni), 8.0)
            if not args.no_rand8:
                variants["rand8"] = (random_perturbation(x, eps8), 8.0)
            variants["randhi"] = (random_perturbation(x, eps_hi), eps_hi_255)
        d_hi, _, _ = pgd(vae, x, eps_hi, eps_hi / 8, args.steps, log_every=NO_LOG)
        variants["pgdhi"] = ((x + d_hi).clamp(-1, 1), eps_hi_255)

        for cond, (xv, eps255) in variants.items():
            name = f"{base}__{cond}"
            save_frame(xv, specs / f"{name}.png")
            write_spec(specs, name, prompt)
            with torch.no_grad():
                xr = load_frame(specs / f"{name}.png")  # measured from the saved PNG
                rows.append(
                    {
                        "name": name,
                        "base": base,
                        "condition": cond,
                        "action": m["action"],
                        "video": m["video"],
                        "prompt": prompt,
                        "eps_255": eps255,
                        "rel_disp_latent": rel_disp(vae.encode(xr).float(), z0),
                        "psnr_db": psnr_unit(xr, x),
                        "gt_clip": to_manifest(round3() / m["gt_clip"]),
                    }
                )
        print(f"  {base:30s} done")

    dst = write_json(out / "manifest.json", rows, default=float)
    print(f"\n{len(rows)} specs from {len(picks)} frames x {len(rows) // len(picks)} conditions")
    print(f"{'condition':11s} {'eps/255':>8s} {'latent disp':>12s} {'frame PSNR':>11s}")
    for cond in dict.fromkeys(r["condition"] for r in rows):
        sub = [r for r in rows if r["condition"] == cond]
        print(
            f"{cond:11s} {sub[0]['eps_255']:8.0f} {np.mean([r['rel_disp_latent'] for r in sub]):12.3f} "
            f"{np.mean([r['psnr_db'] for r in sub]):10.1f} dB"
        )
    print(f"-> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="transfer matrix and the universal delta (GPU)")
    p.add_argument("--eps", type=float, default=8.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--n-heldout", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("prepare", help="stage-4 frames and specs (GPU)")
    q.add_argument(
        "--eps-hi", type=float, default=None, help="high budget in /255 (default from eps_sweep.json)"
    )
    q.add_argument("--n-frames", type=int, default=6)
    q.add_argument("--steps", type=int, default=50)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--no-rand8", action="store_true", help="drop the eps=8 control")
    args = ap.parse_args()
    {"fit": fit, "prepare": prepare}[args.cmd](args)


if __name__ == "__main__":
    main()
