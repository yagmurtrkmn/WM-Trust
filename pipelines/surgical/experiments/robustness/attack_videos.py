"""Stage 2: does the per-frame PGD attack change the generated video?

Four inputs per attacked frame, with the prompt held fixed so the conditioning frame is the only
variable:

  clean     the unperturbed frame                     -> reference
  cleanrep  the same frame again, under another name  -> non-determinism floor
  rand      uniform noise at the same eps             -> perturbation control
  pgd       the PGD frame of attacks_div              -> treatment

``prepare`` writes the 32 specs (8 frames x 4) and the manifest; the videos come from
slurm/generate.sbatch (RUN=stage2). ``analyze`` compares each condition with the clean generation:
LPIPS, mean absolute pixel difference and mean optical flow (half resolution, px/frame), and a
paired sign test of PGD against random. ``input-psnr`` records the PSNR of the rand / pgd
conditioning frames against the clean one, read from the spec PNGs (the "Input PSNR" column of the
stage table), so the table can be built without the PNGs.

Inputs   $SURGWM_RUNS/robustness/attacks_div, $SURGWM_RUNS/round3
Outputs  $SURGWM_RUNS/robustness/stage2/{specs/, manifest.json, metrics/stage2_analysis.json,
         metrics/input_psnr.json}

    python experiments/robustness/attack_videos.py prepare --eps 8
    python experiments/robustness/attack_videos.py analyze
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from common import round3, round3_manifest, round3_prompt, run, to_manifest

from surgwm.generation.specs import write_spec
from surgwm.io.jsonfile import write_json
from surgwm.stats.paired import sign_test

CONDITIONS = ("clean", "cleanrep", "rand", "pgd")
COMPARED = ("cleanrep", "rand", "pgd")


def prepare(args: argparse.Namespace) -> None:
    attacks = run("attacks_div")
    aj = (
        Path(args.attack_json)
        if args.attack_json
        else next(attacks.glob(f"attack_eps{args.eps}_steps*.json"))
    )
    attacked = json.loads(aj.read_text())
    man = round3_manifest()
    out = run("stage2")
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)

    rows = []
    for base in attacked:
        m = man[base]
        prompt = round3_prompt(base)
        srcs = {
            "clean": round3() / "specs" / f"{base}.png",
            "cleanrep": round3() / "specs" / f"{base}.png",  # identical input, re-run
            "rand": attacks / f"{base}_rand_eps{args.eps}.png",
            "pgd": attacks / f"{base}_pgd_eps{args.eps}.png",
        }
        for cond in CONDITIONS:
            src = srcs[cond]
            if not src.exists():
                print(f"SKIP {base}/{cond}: {src.name} missing")
                continue
            name = f"{base}__{cond}"
            shutil.copy(src, specs / f"{name}.png")
            write_spec(specs, name, prompt)
            rows.append(
                {
                    "name": name,
                    "base": base,
                    "condition": cond,
                    "action": m["action"],
                    "video": m["video"],
                    "anchor_frame": m["anchor_frame"],
                    "actor_side": m["actor_side"],
                    "prompt": prompt,
                    "eps_255": args.eps if cond in ("rand", "pgd") else 0,
                    "rel_disp_latent": (
                        attacked[base]["rel_disp_pgd_png"]
                        if cond == "pgd"
                        else attacked[base]["rel_disp_random_png"]
                        if cond == "rand"
                        else 0.0
                    ),
                    "gt_clip": to_manifest(round3() / m["gt_clip"]),
                    "source_png": to_manifest(src),
                }
            )

    dst = write_json(out / "manifest.json", rows)
    print(f"{len(rows)} specs from {len({r['base'] for r in rows})} frames x {len(CONDITIONS)} conditions")
    print("  per condition:", dict(Counter(r["condition"] for r in rows)))
    print("  per action   :", dict(Counter(r["action"] for r in rows)))
    print(f"-> {dst}")


def analyze(args: argparse.Namespace) -> None:
    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import load_lpips, lpips_mean, mean_abs_pixel_diff
    from surgwm.metrics.motion import flow_mean

    device = "cuda" if torch.cuda.is_available() else "cpu"
    s2 = run("stage2")
    man = json.loads((s2 / "manifest.json").read_text())
    bases = sorted({r["base"] for r in man})
    meta = {r["base"]: r for r in man if r["condition"] == "pgd"}
    model = load_lpips(device)

    rows = {}
    print(f"{'sample':30s} {'cond':9s} {'LPIPS':>8s} {'pixdiff':>8s} {'flow':>7s} {'flow/clean':>11s}")
    print("-" * 80)
    for base in bases:
        p_clean = s2 / "outputs" / f"{base}__clean.mp4"
        if not p_clean.exists():
            continue
        clean = read_video(p_clean)
        f_clean = flow_mean(clean)
        rows[base] = {
            "action": meta[base]["action"],
            "video": meta[base]["video"],
            "flow_clean": f_clean,
            "conds": {},
        }
        for cond in COMPARED:
            p = s2 / "outputs" / f"{base}__{cond}.mp4"
            if not p.exists():
                continue
            v = read_video(p)
            t = min(len(v), len(clean))
            lp = lpips_mean(model, v[:t], clean[:t], device=device)
            pd = mean_abs_pixel_diff(v[:t], clean[:t], dtype=np.int16)
            fv = flow_mean(v)
            rows[base]["conds"][cond] = {
                "lpips": lp,
                "pixdiff": pd,
                "flow": fv,
                "flow_ratio": fv / f_clean if f_clean else float("nan"),
            }
            print(f"{base:30s} {cond:9s} {lp:8.4f} {pd:8.2f} {fv:7.3f} {fv / f_clean:11.3f}")
        print()

    print("=" * 80)
    print(f"{'condition':12s} {'LPIPS mean':>11s} {'pixdiff':>9s} {'flow ratio':>11s}")
    agg = {}
    for cond in COMPARED:
        lp = [r["conds"][cond]["lpips"] for r in rows.values() if cond in r["conds"]]
        pd = [r["conds"][cond]["pixdiff"] for r in rows.values() if cond in r["conds"]]
        fr = [r["conds"][cond]["flow_ratio"] for r in rows.values() if cond in r["conds"]]
        agg[cond] = {
            "lpips": float(np.mean(lp)),
            "pixdiff": float(np.mean(pd)),
            "flow_ratio": float(np.mean(fr)),
            "n": len(lp),
        }
        print(f"{cond:12s} {np.mean(lp):11.4f} {np.mean(pd):9.2f} {np.mean(fr):11.3f}")

    # the decisive test: PGD against random, paired per frame
    print("\n" + "=" * 80)
    paired = [
        (b, r["conds"]["pgd"]["lpips"], r["conds"]["rand"]["lpips"])
        for b, r in rows.items()
        if "pgd" in r["conds"] and "rand" in r["conds"]
    ]
    pos, n, pval = sign_test([p - q for _, p, q in paired])
    mean_pgd, mean_rand = np.mean([p for _, p, _ in paired]), np.mean([q for _, _, q in paired])
    print("PGD vs RANDOM (paired, LPIPS against clean)")
    for b, p, q in sorted(paired, key=lambda x: -(x[1] - x[2])):
        print(f"  {b:30s} pgd {p:.4f}  rand {q:.4f}  diff {p - q:+.4f}")
    print(f"\n  pgd > rand in {pos}/{n} frames   sign-test p = {pval:.4f}")
    print(
        f"  mean LPIPS: pgd {mean_pgd:.4f} vs rand {mean_rand:.4f} "
        f"(ratio {mean_pgd / max(mean_rand, 1e-9):.2f}x)"
    )
    floor = agg.get("cleanrep", {}).get("lpips", float("nan"))
    print(f"  non-determinism floor (cleanrep): {floor:.6f}")

    dst = write_json(
        s2 / "metrics" / "stage2_analysis.json",
        {
            "per_sample": rows,
            "aggregate": agg,
            "pgd_vs_random": {
                "pos": pos,
                "n": n,
                "sign_p": pval,
                "mean_pgd": float(mean_pgd),
                "mean_rand": float(mean_rand),
            },
            "floor_lpips": floor,
        },
        default=float,
    )
    print(f"\n-> {dst}")


def input_psnr(args: argparse.Namespace) -> None:
    """PSNR of each perturbed spec PNG against the clean spec PNG (float64 on the decoded pixels)."""
    import cv2

    s2 = run("stage2")
    man = json.loads((s2 / "manifest.json").read_text())
    bases = sorted({r["base"] for r in man})
    res: dict = {}
    for cond in ("rand", "pgd"):
        res[cond] = {}
        for b in bases:
            x = cv2.imread(str(s2 / "specs" / f"{b}__{cond}.png")).astype(np.float64)
            y = cv2.imread(str(s2 / "specs" / f"{b}__clean.png")).astype(np.float64)
            res[cond][b] = float(10 * np.log10(255.0**2 / np.mean((x - y) ** 2)))
    res["mean"] = {c: float(np.mean(list(res[c].values()))) for c in ("rand", "pgd")}
    print(f"input PSNR  rand {res['mean']['rand']:.2f} dB   pgd {res['mean']['pgd']:.2f} dB")
    print(f"-> {write_json(s2 / 'metrics' / 'input_psnr.json', res)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write the stage-2 specs and manifest")
    p.add_argument("--eps", type=int, default=8)
    p.add_argument("--attack-json", default=None, help="default: attacks_div/attack_eps<eps>_steps*.json")
    sub.add_parser("analyze", help="score the generated videos against the clean generation")
    sub.add_parser("input-psnr", help="PSNR of the rand / pgd spec frames against the clean one")
    args = ap.parse_args()
    {"prepare": prepare, "analyze": analyze, "input-psnr": input_psnr}[args.cmd](args)


if __name__ == "__main__":
    main()
