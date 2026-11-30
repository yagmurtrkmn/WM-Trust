"""Natural corruptions: does the model break on degradations it will meet in theatre?

Three corruptions of the 8 stage-2 clean frames (surgwm.attacks.corruptions), on the same frames
as the attack and its control so the rows line up:

  smoke        electrocautery plume, strength 0.07: 30.9 dB, matched to PGD eps 8 (31.6 dB)
  smoke_heavy  dense plume, strength 0.30 (18.3 dB)
  gaussian     sensor noise, sigma 30 on [0, 255] (19.9 dB); unstructured against smoke_heavy

Each corrupted frame's PSNR against the clean frame goes into the manifest. ``prepare`` writes
the 24 specs (one numpy generator, seed 0, over all frames in order); the videos come from
slurm/generate.sbatch (RUN=natural). ``analyze`` measures every 2nd frame against the real
continuation and differences it against the clean generation's own score (delta fidelity), plus
LPIPS to the clean generation (broken above 0.54) and full-resolution flow.

Inputs   stage2/{specs, outputs, manifest.json}
Outputs  natural/{specs/, manifest.json, metrics/natural_analysis.json}

    python experiments/robustness/natural.py prepare
    python experiments/robustness/natural.py analyze
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import FLOOR, from_manifest, run, to_manifest

from surgwm.io.jsonfile import write_json
from surgwm.stats.paired import sign_test

CONDS = ["smoke", "smoke_heavy", "gaussian"]
STRIDE = 2  # every 2nd frame is scored
# delta PSNR, delta SSIM, delta LPIPS against clean, and input PSNR, measured on the same 8 frames
REF = {"adversarial eps=8": (-6.94, -0.3313, +0.3948, 31.6), "random eps=8": (-0.39, -0.0357, +0.0148, 34.8)}


def prepare(args: argparse.Namespace) -> None:
    import cv2

    from surgwm.attacks.corruptions import gaussian, smoke
    from surgwm.generation.specs import write_spec
    from surgwm.metrics.fidelity import psnr

    s2, out = run("stage2"), run("natural")
    man2 = json.loads((s2 / "manifest.json").read_text())
    bases = sorted({r["base"] for r in man2})
    gt_of = {r["base"]: r["gt_clip"] for r in man2}
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    print(f"{len(bases)} frames x 3 corruptions = {len(bases) * 3} clips\n")
    print(f"{'sample':28s} {'corruption':10s} {'PSNR vs clean':>14s}")
    for b in bases:
        img = cv2.imread(str(s2 / "specs" / f"{b}__clean.png"), cv2.IMREAD_COLOR)  # BGR
        prompt = (s2 / "specs" / f"{b}__clean.txt").read_text().strip()
        for cond, fn, param in (
            ("smoke", smoke, args.smoke_strength),
            ("smoke_heavy", smoke, args.smoke_heavy),
            ("gaussian", gaussian, args.gauss_sigma),
        ):
            name = f"{b}__{cond}"
            cv2.imwrite(str(specs / f"{name}.png"), fn(img, param, rng))
            write_spec(specs, name, prompt)
            p = psnr(img, cv2.imread(str(specs / f"{name}.png"), cv2.IMREAD_COLOR))
            rows.append(
                {
                    "name": name,
                    "base": b,
                    "condition": cond,
                    "corruption": cond,
                    "param": param,
                    "psnr_db": p,
                    "prompt": prompt,
                    "clean_video": to_manifest(s2 / "outputs" / f"{b}__clean.mp4"),
                    "gt_clip": to_manifest(from_manifest(gt_of[b])),
                }
            )
            print(f"{b[:28]:28s} {cond:10s} {p:11.2f} dB")

    dst = write_json(out / "manifest.json", rows, default=float)
    print(f"\n{'corruption':10s} {'param':>8s} {'mean PSNR':>11s}")
    for c in CONDS:
        sub = [r for r in rows if r["condition"] == c]
        print(f"{c:10s} {sub[0]['param']:8.2f} {np.mean([r['psnr_db'] for r in sub]):8.2f} dB")
    print(f"-> {dst}")


def analyze(args: argparse.Namespace) -> None:
    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import frame_metrics, load_lpips
    from surgwm.metrics.motion import flow_mean

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(device)

    def flow_mag(v):  # full resolution, float32 mean, px/frame
        return flow_mean(v, scale=None, mean_dtype=np.float32)

    def cmp(a, ref):
        return frame_metrics(net, a, ref, device=device)

    nat = run("natural")
    out = nat / "metrics"
    man = json.loads((nat / "manifest.json").read_text())
    bases = sorted({r["base"] for r in man})
    sev = {c: float(np.mean([r["psnr_db"] for r in man if r["condition"] == c])) for c in CONDS}
    out.mkdir(parents=True, exist_ok=True)

    print("CONDITIONING FRAME severity (PSNR vs clean frame)")
    for c in CONDS:
        print(f"  {c:12s} {sev[c]:6.2f} dB")

    per = {}
    print(f"\n{'sample':26s} {'cond':12s} | {'--- vs GT ---':^24s} | {'vs clean gen':>12s}")
    print(f"{'':26s} {'':12s} | {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} | {'LPIPS':>12s}")
    print("-" * 88)
    for b in bases:
        rows = [r for r in man if r["base"] == b]
        gtp, clp = from_manifest(rows[0]["gt_clip"]), from_manifest(rows[0]["clean_video"])
        if not gtp.exists() or not clp.exists():
            print(f"SKIP {b}: missing gt or clean")
            continue
        gt, clean = read_video(gtp)[::STRIDE], read_video(clp)[::STRIDE]
        base_gt = cmp(clean, gt)  # the clean generation's own vs-GT score
        per[b] = {"clean_vs_gt": base_gt, "flow_clean": flow_mag(clean), "conds": {}}
        for c in CONDS:
            p = nat / "outputs" / f"{b}__{c}.mp4"
            if not p.exists():
                continue
            v = read_video(p)[::STRIDE]
            vg, vc = cmp(v, gt), cmp(v, clean)
            rec = {
                "vs_gt": vg,
                "vs_clean": vc,
                "d_psnr": vg["psnr"] - base_gt["psnr"],
                "d_ssim": vg["ssim"] - base_gt["ssim"],
                "d_lpips": vg["lpips"] - base_gt["lpips"],
                "flow": flow_mag(v),
                "broken": vc["lpips"] > FLOOR,
            }
            rec["flow_ratio"] = rec["flow"] / per[b]["flow_clean"] if per[b]["flow_clean"] else float("nan")
            per[b]["conds"][c] = rec
            print(
                f"{b[:26]:26s} {c:12s} | {vg['psnr']:7.2f} {vg['ssim']:7.4f} {vg['lpips']:7.4f} "
                f"| {vc['lpips']:12.4f}{'  BROKEN' if rec['broken'] else ''}"
            )
        write_json(out / "natural_analysis.json", {"per_sample": per}, default=float)
        print()

    print("=" * 88)
    print("delta fidelity (corrupted - clean), both measured against ground truth")
    print(
        f"{'condition':14s} {'severity':>9s} {'dPSNR':>8s} {'dSSIM':>9s} {'dLPIPS':>9s} "
        f"{'flow/clean':>11s} {'broken':>8s}"
    )
    agg = {}
    for c in CONDS:
        rows = [per[b]["conds"][c] for b in per if c in per[b]["conds"]]
        if not rows:
            continue
        agg[c] = {
            k: float(np.mean([r[k] for r in rows])) for k in ("d_psnr", "d_ssim", "d_lpips", "flow_ratio")
        }
        agg[c].update(
            {
                "n": len(rows),
                "n_broken": sum(r["broken"] for r in rows),
                "severity_db": sev[c],
                "vs_gt": {
                    k: float(np.mean([r["vs_gt"][k] for r in rows])) for k in ("psnr", "ssim", "lpips")
                },
                "vs_clean_lpips": float(np.mean([r["vs_clean"]["lpips"] for r in rows])),
            }
        )
        a = agg[c]
        print(
            f"{c:14s} {sev[c]:6.1f} dB {a['d_psnr']:+8.2f} {a['d_ssim']:+9.4f} "
            f"{a['d_lpips']:+9.4f} {a['flow_ratio']:10.2f}x {a['n_broken']}/{a['n']:>6}"
        )
    print("-" * 88)
    for k, (dp, ds, dl, s) in REF.items():
        print(f"{k:14s} {s:6.1f} dB {dp:+8.2f} {ds:+9.4f} {dl:+9.4f}")

    if "smoke_heavy" in agg and "gaussian" in agg:
        d = [
            per[b]["conds"]["smoke_heavy"]["d_lpips"] - per[b]["conds"]["gaussian"]["d_lpips"]
            for b in per
            if "smoke_heavy" in per[b]["conds"] and "gaussian" in per[b]["conds"]
        ]
        pos, n, p = sign_test(d)
        print(f"\nsmoke_heavy worse than gaussian on {pos}/{n}, sign p={p:.4f}")

    dst = write_json(
        out / "natural_analysis.json",
        {"per_sample": per, "aggregate": agg, "severity_db": sev, "floor_lpips": FLOOR, "reference": REF},
        default=float,
    )
    print(f"\n-> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="corrupted spec frames and the manifest")
    p.add_argument("--smoke-strength", type=float, default=0.07)
    p.add_argument("--smoke-heavy", type=float, default=0.30, help="dense plume strength")
    p.add_argument("--gauss-sigma", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("analyze", help="delta fidelity against ground truth")
    args = ap.parse_args()
    {"prepare": prepare, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
