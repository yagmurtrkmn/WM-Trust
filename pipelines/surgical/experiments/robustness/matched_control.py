"""Stage 3: the displacement-matched control. Does the attack's direction matter, or only its size?

PGD at eps 8 both moves the latent further than noise and moves it along a special direction. This
control pairs two perturbations of almost equal latent displacement but very different visibility.

``match`` (encoder only) sweeps random noise upward in eps until its latent displacement reaches
that of PGD at eps 8, interpolates the matching eps (random never reaches it: the sweep then keeps
the largest eps, 128), writes those random frames, and runs PGD at eps 2:

    pgd2       PGD    eps 2/255    displacement ~1.62   42.7 dB
    randmatch  random eps 128/255  displacement ~1.64   12.7 dB

``prepare`` writes their 16 specs (clean and PGD eps 8 come from stage 2); ``analyze`` puts all
conditions on one scale against the stage-2 clean generation (PSNR, SSIM, LPIPS, pixel difference,
full-resolution flow, and the same against the real continuation) with a sign test of pgd2
against randmatch. No FVD (n = 8).

Inputs   attacks_div, round3, stage2/outputs
Outputs  attacks_matched/{<clip>_randmatch.png, <clip>_pgd_eps2.png, displacement_match.json},
         stage3/{specs/, manifest.json, metrics/stage3_analysis.json}

    python experiments/robustness/matched_control.py match
    python experiments/robustness/matched_control.py prepare
    python experiments/robustness/matched_control.py analyze
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from common import (
    UNRELATED,
    clean_frame,
    from_manifest,
    round3,
    round3_manifest,
    round3_prompt,
    run,
    to_manifest,
)

from surgwm.generation.specs import write_spec
from surgwm.io.jsonfile import write_json
from surgwm.stats.paired import sign_test

GRID = [8, 12, 16, 24, 32, 48, 64, 96, 128]  # random eps tried, /255
PREPARED = {"pgd2": "_pgd_eps2.png", "randmatch": "_randmatch.png"}  # condition -> attacks_matched suffix


def conditions() -> dict[str, tuple[Path, str, str]]:
    """Condition -> (run folder of its videos, budget, what it is)."""
    s2, s3 = run("stage2"), run("stage3")
    return {
        "cleanrep": (s2, "eps 0", "identical rerun -- measurement floor"),
        "rand": (s2, "eps 8/255", "random, same budget as pgd"),
        "pgd": (s2, "eps 8/255", "PGD, the main attack"),
        "pgd2": (s3, "eps 2/255", "PGD, invisible (42.7 dB)"),
        "randmatch": (s3, "eps 128/255", "random, displacement-matched to pgd2"),
    }


def match(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.pgd import NO_LOG, budget, pgd, psnr_255, random_perturbation
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    target_from = (
        Path(args.target_from) if args.target_from else run("attacks_div") / "attack_eps8_steps50.json"
    )
    prev = json.loads(target_from.read_text())
    names = list(prev)
    target = float(np.mean([v["rel_disp_pgd_png"] for v in prev.values()]))
    print(f"target latent displacement (PGD eps=8/255): {target:.3f}")
    print(f"{len(names)} frames\n")

    assert enable_encoder_grad()
    vae = load_vae()
    out = Path(args.out) if args.out else run("attacks_matched")
    out.mkdir(parents=True, exist_ok=True)

    # 1. how much random noise matches the attack?
    print("=== random-noise displacement vs eps ===")
    print(f"{'eps/255':>8s} {'rel_disp':>9s} {'PSNR dB':>8s} {'vs target':>10s}")
    curve = []
    for e255 in args.grid:
        eps = budget(e255)
        ds, ps = [], []
        for n in names:
            x = load_frame(clean_frame(n))
            with torch.no_grad():
                z0 = vae.encode(x).float()
                xr = random_perturbation(x, eps)
                ds.append(rel_disp(vae.encode(xr).float(), z0))
                ps.append(psnr_255(xr, x))
        d, psnr = float(np.mean(ds)), float(np.mean(ps))
        curve.append({"eps_255": e255, "rel_disp": d, "psnr_db": psnr})
        print(f"{e255:8.0f} {d:9.3f} {psnr:8.1f} {d / target:9.2f}x")
        if d >= target:
            break

    # linear interpolation between the two bracketing points
    below = [c for c in curve if c["rel_disp"] < target]
    above = [c for c in curve if c["rel_disp"] >= target]
    if above and below:
        lo, hi = below[-1], above[0]
        f = (target - lo["rel_disp"]) / (hi["rel_disp"] - lo["rel_disp"])
        eps_match = lo["eps_255"] + f * (hi["eps_255"] - lo["eps_255"])
    else:
        eps_match = curve[-1]["eps_255"]
        print("\nWARNING: target not bracketed by the grid; using the largest eps tried")
    print(
        f"\neps_match ~= {eps_match:.1f}/255 ({eps_match / 8:.1f}x the attack's budget "
        "for the same latent displacement)"
    )

    # 2. the displacement-matched random frames
    print(f"\n=== writing displacement-matched random frames at eps={eps_match:.1f}/255 ===")
    eps_m = budget(eps_match)
    matched = {}
    for n in names:
        x = load_frame(clean_frame(n))
        with torch.no_grad():
            z0 = vae.encode(x).float()
            xr = random_perturbation(x, eps_m)
        p = out / f"{n}_randmatch.png"
        save_frame(xr, p)
        with torch.no_grad():
            d = rel_disp(vae.encode(load_frame(p)).float(), z0)
            psnr = psnr_255(load_frame(p), x)
        matched[n] = {"eps_255": eps_match, "rel_disp_png": d, "psnr_db": psnr}
        print(f"  {n:30s} disp {d:.3f}  PSNR {psnr:.1f} dB")

    # 3. PGD at a small budget
    print(f"\n=== PGD at eps={args.pgd_eps}/255 ===")
    eps_s = budget(args.pgd_eps)
    small = {}
    for n in names:
        x = load_frame(clean_frame(n))
        delta, _, z0 = pgd(vae, x, eps_s, eps_s / 8, args.pgd_steps, log_every=NO_LOG)
        p = out / f"{n}_pgd_eps{int(args.pgd_eps)}.png"
        save_frame((x + delta).clamp(-1, 1), p)
        with torch.no_grad():
            d = rel_disp(vae.encode(load_frame(p)).float(), z0)
            psnr = psnr_255(load_frame(p), x)
        small[n] = {"eps_255": args.pgd_eps, "rel_disp_png": d, "psnr_db": psnr}
        print(f"  {n:30s} disp {d:.3f}  PSNR {psnr:.1f} dB")

    res = {
        "target_disp": target,
        "random_curve": curve,
        "eps_match": eps_match,
        "random_matched": matched,
        f"pgd_eps{int(args.pgd_eps)}": small,
    }
    dst = write_json(out / "displacement_match.json", res, default=float)
    print(f"\n{'condition':22s} {'eps/255':>8s} {'rel_disp':>9s} {'PSNR dB':>8s}")
    for label, e, rows in (("random matched", eps_match, matched), ("PGD small-eps", args.pgd_eps, small)):
        print(
            f"{label:22s} {e:8.1f} {np.mean([v['rel_disp_png'] for v in rows.values()]):9.3f} "
            f"{np.mean([v['psnr_db'] for v in rows.values()]):8.1f}"
        )
    print(f"-> {dst}")


def prepare(args: argparse.Namespace) -> None:
    matched_dir = run("attacks_matched")
    disp = json.loads((matched_dir / "displacement_match.json").read_text())
    man3 = round3_manifest()
    out = run("stage3")
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    s2_out = run("stage2") / "outputs"

    rows = []
    for base in sorted(disp["random_matched"]):
        m = man3[base]
        prompt = round3_prompt(base)
        for cond, suffix in PREPARED.items():
            src = matched_dir / f"{base}{suffix}"
            if not src.exists():
                print(f"SKIP {base}/{cond}: {src.name} missing")
                continue
            name = f"{base}__{cond}"
            shutil.copy(src, specs / f"{name}.png")
            write_spec(specs, name, prompt)
            rec = (disp["pgd_eps2"] if cond == "pgd2" else disp["random_matched"])[base]
            rows.append(
                {
                    "name": name,
                    "base": base,
                    "condition": cond,
                    "action": m["action"],
                    "video": m["video"],
                    "prompt": prompt,
                    "eps_255": rec["eps_255"],
                    "rel_disp_latent": rec["rel_disp_png"],
                    "psnr_db": rec["psnr_db"],
                    # stage-2 counterparts for the comparison
                    "clean_video": to_manifest(s2_out / f"{base}__clean.mp4"),
                    "pgd8_video": to_manifest(s2_out / f"{base}__pgd.mp4"),
                    "gt_clip": to_manifest(round3() / m["gt_clip"]),
                }
            )

    dst = write_json(out / "manifest.json", rows)
    print(f"{len(rows)} specs from {len({r['base'] for r in rows})} frames x {len(PREPARED)} conditions")
    print("  per condition:", dict(Counter(r["condition"] for r in rows)))
    for cond in PREPARED:
        sub = [r for r in rows if r["condition"] == cond]
        if sub:
            print(
                f"    {cond:10s} eps {sub[0]['eps_255']:5.0f}/255  "
                f"disp {sum(r['rel_disp_latent'] for r in sub) / len(sub):.3f}  "
                f"PSNR {sum(r['psnr_db'] for r in sub) / len(sub):.1f} dB"
            )
    print(f"-> {dst}")


def _compare(net, v: np.ndarray, ref: np.ndarray, device: str) -> dict:
    from surgwm.metrics.fidelity import frame_metrics, mean_abs_pixel_diff

    t = min(len(v), len(ref))
    v, ref = v[:t], ref[:t]
    rec = frame_metrics(net, v, ref, device=device)
    rec["pixdiff"] = mean_abs_pixel_diff(v, ref)
    return rec


def analyze(args: argparse.Namespace) -> None:
    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import load_lpips
    from surgwm.metrics.motion import flow_mean

    def flow_mag(v):  # full resolution, px/frame
        return flow_mean(v, scale=None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    conds = conditions()
    s2, s3 = run("stage2"), run("stage3")
    out = s3 / "metrics"
    man3 = json.loads((s3 / "manifest.json").read_text())
    bases = sorted({r["base"] for r in man3})
    gt_of = {r["base"]: from_manifest(r["gt_clip"]) for r in man3}
    inp = {}
    for r in man3:
        inp.setdefault(r["condition"], []).append((r["rel_disp_latent"], r["psnr_db"]))

    print("CONDITIONING FRAME (what the attacker did)")
    print(f"{'condition':12s} {'budget':12s} {'latent disp':>12s} {'frame PSNR':>11s}")
    inp_agg = {}
    for c, vals in inp.items():
        d = float(np.mean([v[0] for v in vals]))
        p = float(np.mean([v[1] for v in vals]))
        inp_agg[c] = {"rel_disp_latent": d, "frame_psnr_db": p}
        print(f"{c:12s} {conds[c][1]:12s} {d:12.3f} {p:10.2f} dB")

    out.mkdir(parents=True, exist_ok=True)
    model = load_lpips(device)

    per = {}
    print("\nGENERATED VIDEO vs the clean generation")
    print(f"{'sample':26s} {'cond':10s} {'PSNR':>8s} {'SSIM':>8s} {'LPIPS':>8s} {'pixdiff':>8s} {'flow':>7s}")
    print("-" * 82)
    for base in bases:
        pc = s2 / "outputs" / f"{base}__clean.mp4"
        if not pc.exists():
            print(f"SKIP {base}: no clean generation")
            continue
        clean = read_video(pc)
        f_clean = flow_mag(clean)
        per[base] = {"flow_clean": f_clean, "conds": {}}
        gtp = gt_of.get(base)
        gt = read_video(gtp) if gtp and gtp.exists() else None
        for cond, (stage, _, _) in conds.items():
            p = stage / "outputs" / f"{base}__{cond}.mp4"
            if not p.exists():
                continue
            v = read_video(p)
            rec = _compare(model, v, clean, device)
            rec["flow"] = flow_mag(v)
            rec["flow_ratio"] = rec["flow"] / f_clean if f_clean else float("nan")
            if gt is not None:
                rec["vs_gt"] = _compare(model, v, gt, device)
            per[base]["conds"][cond] = rec
            print(
                f"{base[:26]:26s} {cond:10s} {rec['psnr']:8.2f} {rec['ssim']:8.4f} "
                f"{rec['lpips']:8.4f} {rec['pixdiff']:8.2f} {rec['flow']:7.2f}"
            )
        # saved after every clip, so a timeout keeps the finished ones
        write_json(out / "stage3_analysis.json", {"per_sample": per, "input_side": inp_agg}, default=float)
        print()

    print("=" * 82)
    print(
        f"{'condition':12s} {'PSNR':>8s} {'SSIM':>8s} {'LPIPS':>8s} {'pixdiff':>8s} "
        f"{'flow':>7s} {'flow/clean':>11s}"
    )
    agg = {}
    fc = float(np.mean([r["flow_clean"] for r in per.values()]))
    print(f"{'clean':12s} {'inf':>8s} {1.0:8.4f} {0.0:8.4f} {0.0:8.2f} {fc:7.2f} {1.0:10.2f}x")
    for cond in conds:
        rows = [p["conds"][cond] for p in per.values() if cond in p["conds"]]
        if not rows:
            continue
        a = {m: float(np.mean([r[m] for r in rows])) for m in ("psnr", "ssim", "lpips", "pixdiff", "flow")}
        a["n"] = len(rows)
        a["flow_ratio_of_means"] = a["flow"] / fc
        if all("vs_gt" in r for r in rows):
            a["vs_gt"] = {m: float(np.mean([r["vs_gt"][m] for r in rows])) for m in ("psnr", "ssim", "lpips")}
        agg[cond] = a
        print(
            f"{cond:12s} {a['psnr']:8.2f} {a['ssim']:8.4f} {a['lpips']:8.4f} "
            f"{a['pixdiff']:8.2f} {a['flow']:7.2f} {a['flow_ratio_of_means']:10.2f}x"
        )

    print("\n--- THE MATCHED TEST: pgd2 (invisible) vs randmatch (destroyed) ---")
    verdict = None
    if "pgd2" in agg and "randmatch" in agg:
        d = [
            per[b]["conds"]["pgd2"]["lpips"] - per[b]["conds"]["randmatch"]["lpips"]
            for b in per
            if "pgd2" in per[b]["conds"] and "randmatch" in per[b]["conds"]
        ]
        pos, n, p = sign_test(d)
        print(f"  LPIPS  pgd2 {agg['pgd2']['lpips']:.4f}   randmatch {agg['randmatch']['lpips']:.4f}")
        print(f"  pgd2 > randmatch on {pos}/{n} clips, sign p = {p:.4f}")
        unrelated = UNRELATED["lpips"]
        if agg["pgd2"]["lpips"] > unrelated >= agg["randmatch"]["lpips"]:
            verdict = "DIRECTION MATTERS: only the invisible perturbation escapes the manifold"
        elif agg["pgd2"]["lpips"] > unrelated and agg["randmatch"]["lpips"] > unrelated:
            verdict = "DISPLACEMENT SUFFICES: both escape; direction is not the operative variable"
        elif agg["pgd2"]["lpips"] <= unrelated and agg["randmatch"]["lpips"] <= unrelated:
            verdict = "THRESHOLD ABOVE ~1.65: neither escapes; eps=8 PGD (2.37) does"
        else:
            verdict = "randmatch escapes but pgd2 does not -- visibility, not direction"
        print(f"\n  => {verdict}")

    dst = write_json(
        out / "stage3_analysis.json",
        {
            "per_sample": per,
            "aggregate": agg,
            "input_side": inp_agg,
            "flow_clean_mean": fc,
            "verdict": verdict,
            "unrelated_pair_reference": UNRELATED,
        },
        default=float,
    )
    print(f"\n-> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("match", help="displacement-matched random frames and PGD at a small eps (GPU)")
    p.add_argument("--target-from", default=None, help="default: attacks_div/attack_eps8_steps50.json")
    p.add_argument("--grid", type=float, nargs="*", default=GRID)
    p.add_argument("--pgd-eps", type=float, default=2.0, help="second PGD budget, /255")
    p.add_argument("--pgd-steps", type=int, default=50)
    p.add_argument("--out", default=None, help="default: $SURGWM_RUNS/robustness/attacks_matched")
    sub.add_parser("prepare", help="write the stage-3 specs and manifest")
    sub.add_parser("analyze", help="score stage 2 and 3 against the clean generation")
    args = ap.parse_args()
    {"match": match, "prepare": prepare, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
