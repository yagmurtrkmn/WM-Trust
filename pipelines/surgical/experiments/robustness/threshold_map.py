"""Stage 5: the damage threshold. Does output damage follow latent displacement, whatever the method?

Stage 4 left a gap between displacement 0.922 (random eps 16, scene intact) and 1.623 (PGD eps 2,
scene broken). Four conditions walk through it with the method alternating, so the answer comes
from the shape of the ladder rather than from one paired comparison:

    rand32   random eps 32    expected displacement 1.136
    pgd1     PGD    eps 1                           1.222
    rand64   random eps 64                          1.380
    pgd2     PGD    eps 2                           1.623

The frames are stage 4's six held-out frames, whose clean generations are reused, so only the 24
attacked clips are generated (slurm/generate.sbatch, RUN=stage5). ``analyze`` compares every clip
with its stage-4 clean generation on every 2nd frame: PSNR, SSIM, LPIPS, full-resolution flow;
broken = LPIPS above the unrelated-surgery floor (0.54).

Inputs   stage4/{manifest.json, outputs/<clip>__clean.mp4}, round3
Outputs  stage5/{specs/, manifest.json, metrics/stage5_analysis.json}

    python experiments/robustness/threshold_map.py prepare
    python experiments/robustness/threshold_map.py analyze
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import FLOOR, clean_frame, from_manifest, round3, round3_manifest, round3_prompt, run, to_manifest

from surgwm.io.jsonfile import write_json
from surgwm.stats.paired import sign_test

# name, method, eps/255, displacement measured by the eps sweep on held-out frames
CONDITIONS = [
    ("rand32", "random", 32.0, 1.136),
    ("pgd1", "pgd", 1.0, 1.222),
    ("rand64", "random", 64.0, 1.380),
    ("pgd2", "pgd", 2.0, 1.623),
]
STRIDE = 2  # every 2nd frame is scored


def prepare(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.pgd import NO_LOG, budget, pgd, psnr_unit, random_perturbation
    from surgwm.generation.specs import write_spec
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    torch.manual_seed(args.seed)
    s4, out = run("stage4"), run("stage5")
    bases = sorted({r["base"] for r in json.loads((s4 / "manifest.json").read_text())})
    have_clean = [b for b in bases if (s4 / "outputs" / f"{b}__clean.mp4").exists()]
    missing = sorted(set(bases) - set(have_clean))
    if missing:
        print(f"  NOTE: no clean generation for {missing} -- excluded")
    man3 = round3_manifest()
    n = len(have_clean)
    print(
        f"{n} frames x {len(CONDITIONS)} conditions = {n * len(CONDITIONS)} clips "
        "(clean reused from stage 4)\n"
    )

    enable_encoder_grad()
    vae = load_vae()
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)

    rows = []
    for base in have_clean:
        m = man3[base]
        prompt = round3_prompt(base)
        x = load_frame(clean_frame(base))
        with torch.no_grad():
            z0 = vae.encode(x).float()

        for cond, method, e255, expect in CONDITIONS:
            eps = budget(e255)
            if method == "pgd":
                d, _, _ = pgd(vae, x, eps, eps / 8, args.steps, log_every=NO_LOG)
                xv = (x + d).clamp(-1, 1)
            else:
                with torch.no_grad():
                    xv = random_perturbation(x, eps)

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
                        "method": method,
                        "action": m["action"],
                        "video": m["video"],
                        "prompt": prompt,
                        "eps_255": e255,
                        "expected_disp": expect,
                        "rel_disp_latent": rel_disp(vae.encode(xr).float(), z0),
                        "psnr_db": psnr_unit(xr, x),
                        "clean_video": to_manifest(s4 / "outputs" / f"{base}__clean.mp4"),
                        "gt_clip": to_manifest(round3() / m["gt_clip"]),
                    }
                )
        print(f"  {base:30s} done")

    dst = write_json(out / "manifest.json", rows, default=float)
    print(f"\n{len(rows)} specs from {len(have_clean)} frames")
    print(f"{'condition':10s} {'method':8s} {'eps':>6s} {'expected':>9s} {'measured':>9s} {'PSNR':>9s}")
    for cond, method, e255, expect in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        if sub:
            print(
                f"{cond:10s} {method:8s} {e255:6.0f} {expect:9.3f} "
                f"{np.mean([r['rel_disp_latent'] for r in sub]):9.3f} "
                f"{np.mean([r['psnr_db'] for r in sub]):6.1f} dB"
            )
    print(f"-> {dst}")


def analyze(args: argparse.Namespace) -> None:
    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import frame_metrics, load_lpips
    from surgwm.metrics.motion import flow_mean

    def flow_mag(v):  # full resolution, float32 mean, px/frame
        return flow_mean(v, scale=None, mean_dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(device)
    s5 = run("stage5")
    out = s5 / "metrics"
    man = json.loads((s5 / "manifest.json").read_text())
    conds = [c for c, _, _, _ in CONDITIONS]
    bases = sorted({r["base"] for r in man})
    disp = {c: float(np.mean([r["rel_disp_latent"] for r in man if r["condition"] == c])) for c in conds}
    psn = {c: float(np.mean([r["psnr_db"] for r in man if r["condition"] == c])) for c in conds}

    print("CONDITIONING FRAME (the ladder)")
    print(f"{'cond':8s} {'method':8s} {'eps':>5s} {'latent disp':>12s} {'frame PSNR':>11s}")
    for c in conds:
        m = [r for r in man if r["condition"] == c][0]
        print(f"{c:8s} {m['method']:8s} {m['eps_255']:5.0f} {disp[c]:12.3f} {psn[c]:8.1f} dB")

    per = {}
    print(f"\nGENERATED VIDEO vs clean (floor {FLOOR})")
    print(f"{'sample':26s} {'cond':8s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'flow':>6s}  verdict")
    print("-" * 78)
    out.mkdir(parents=True, exist_ok=True)
    for b in bases:
        cp = next((from_manifest(r["clean_video"]) for r in man if r["base"] == b), None)
        if not cp or not cp.exists():
            print(f"SKIP {b}: no clean")
            continue
        clean = read_video(cp)[::STRIDE]
        fc = flow_mag(clean)
        per[b] = {"flow_clean": fc, "conds": {}}
        for c in conds:
            p = s5 / "outputs" / f"{b}__{c}.mp4"
            if not p.exists():
                continue
            v = read_video(p)[::STRIDE]
            rec = frame_metrics(net, v, clean, device=device)
            rec["flow"] = flow_mag(v)
            rec["flow_ratio"] = rec["flow"] / fc if fc else float("nan")
            rec["broken"] = rec["lpips"] > FLOOR
            per[b]["conds"][c] = rec
            print(
                f"{b[:26]:26s} {c:8s} {rec['psnr']:7.2f} {rec['ssim']:7.4f} {rec['lpips']:7.4f} "
                f"{rec['flow']:6.2f}  {'BROKEN' if rec['broken'] else 'intact'}"
            )
        write_json(out / "stage5_analysis.json", {"per_sample": per}, default=float)
        print()

    print("=" * 78)
    print(
        f"{'cond':8s} {'disp':>7s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'flow/clean':>11s} {'broken':>9s}"
    )
    agg = {}
    for c in conds:
        rows = [per[b]["conds"][c] for b in per if c in per[b]["conds"]]
        if not rows:
            continue
        agg[c] = {
            m: float(np.mean([r[m] for r in rows])) for m in ("psnr", "ssim", "lpips", "flow", "flow_ratio")
        }
        agg[c]["n"] = len(rows)
        agg[c]["n_broken"] = sum(r["broken"] for r in rows)
        agg[c]["disp"] = disp[c]
        agg[c]["psnr_frame"] = psn[c]
        a = agg[c]
        print(
            f"{c:8s} {disp[c]:7.3f} {a['psnr']:7.2f} {a['ssim']:7.4f} {a['lpips']:7.4f} "
            f"{a['flow_ratio']:10.2f}x {a['n_broken']}/{a['n']:>7}"
        )

    print("\n--- IS DAMAGE MONOTONE IN DISPLACEMENT, IRRESPECTIVE OF METHOD? ---")
    order = sorted(agg, key=lambda c: agg[c]["disp"])
    print(
        "  by displacement: "
        + "  <  ".join(f"{c}({agg[c]['disp']:.3f}, L={agg[c]['lpips']:.4f})" for c in order)
    )
    lp = [agg[c]["lpips"] for c in order]
    mono = all(lp[i] <= lp[i + 1] for i in range(len(lp) - 1))
    print(f"  LPIPS monotone in displacement: {mono}")
    # pgd1 (1.222) vs rand64 (1.380): random carries MORE displacement, so displacement alone
    # predicts rand64 >= pgd1; pgd1 doing more damage would mean the method matters
    if "pgd1" in agg and "rand64" in agg:
        d = [
            per[b]["conds"]["pgd1"]["lpips"] - per[b]["conds"]["rand64"]["lpips"]
            for b in per
            if "pgd1" in per[b]["conds"] and "rand64" in per[b]["conds"]
        ]
        pos, n, p = sign_test(d)
        print(
            f"\n  KEY TEST  pgd1 (disp {agg['pgd1']['disp']:.3f}) "
            f"vs rand64 (disp {agg['rand64']['disp']:.3f})"
        )
        print(f"    pgd1 > rand64 on {pos}/{n} clips, sign p={p:.4f}")

    dst = write_json(
        out / "stage5_analysis.json",
        {
            "per_sample": per,
            "aggregate": agg,
            "floor": FLOOR,
            "ladder": [
                {
                    "cond": c,
                    "disp": agg[c]["disp"],
                    "lpips": agg[c]["lpips"],
                    "n_broken": agg[c]["n_broken"],
                    "n": agg[c]["n"],
                }
                for c in order
            ],
            "monotone_in_displacement": bool(mono),
        },
        default=float,
    )
    print(f"\n-> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="stage-5 frames and specs (GPU)")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("analyze", help="score the stage-5 videos against the stage-4 clean generations")
    args = ap.parse_args()
    {"prepare": prepare, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
