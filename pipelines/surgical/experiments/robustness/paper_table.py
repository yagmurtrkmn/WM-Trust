"""One consistent scoring pass for the stage table of the paper: every row against the real video.

The analyses of the single stages differ in frame stride, reference (the clean generation, not the
real continuation) and flow resolution. This rescores the generated videos the same way:

  block A  8 stage-2 frames:  clean, rand (eps 8), pgd (eps 8), smoke, smoke_heavy, gaussian
  block B  6 stage-4 frames:  clean, rand8, randhi (eps 16), universal, pgdhi

Per video, against the real continuation, all frames: PSNR / SSIM (scikit-image, per frame then
averaged), LPIPS (AlexNet), mean Farneback flow on half-resolution grey frames (half-resolution px,
not rescaled: absolute flow values are half of the other tables', MR is unaffected). Per condition:
MR = sum of generated flow / sum of real flow, and broken = LPIPS to the clean generation > 0.54.
Severity is the mean input PSNR recorded in the manifests (stage 4 and natural). No FVD (n = 6-8).

Inputs   stage2, natural, stage4 (manifests and outputs), round3 ground truth
Outputs  paper_table/paper_table.json

    python experiments/robustness/paper_table.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from common import FLOOR, from_manifest, run

from surgwm.io.jsonfile import write_json


def blocks() -> dict:
    """Block -> the run whose clean and attacked videos it scores, its manifests and conditions."""
    return {
        "A": {
            "dir": run("stage2"),
            "manifests": [run("stage2") / "manifest.json", run("natural") / "manifest.json"],
            "conds": ["clean", "rand", "pgd", "smoke", "smoke_heavy", "gaussian"],
        },
        "B": {
            "dir": run("stage4"),
            "manifests": [run("stage4") / "manifest.json"],
            "conds": ["clean", "rand8", "randhi", "universal", "pgdhi"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", nargs="+", default=["A", "B"], choices=["A", "B"], help="blocks to score")
    args = ap.parse_args()

    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import frame_metrics, load_lpips, lpips_mean
    from surgwm.metrics.motion import flow_mean

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(device)

    def flow_mag(v):  # half resolution, not rescaled, float32 mean
        return flow_mean(v, 0.5, rescale=False, mean_dtype=np.float32)

    out = run("paper_table")
    output_dirs = {c: run("natural") for c in ("smoke", "smoke_heavy", "gaussian")}
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, blk in blocks().items():
        if name not in args.blocks:
            continue
        man = [r for p in blk["manifests"] for r in json.loads(p.read_text())]
        severity = {}
        for c in blk["conds"]:
            dbs = [
                r["psnr_db"]
                for r in man
                if r["condition"] == c and r.get("psnr_db") not in (None, float("inf"))
            ]
            severity[c] = float(np.mean(dbs)) if dbs else None
        bases = sorted({r["base"] for r in man if r["condition"] in blk["conds"][1:]})
        gt_of = {r["base"]: from_manifest(r["gt_clip"]) for r in man}
        per = {}
        for b in bases:
            clean_p = blk["dir"] / "outputs" / f"{b}__clean.mp4"
            vids = {c: (output_dirs.get(c, blk["dir"]) / "outputs" / f"{b}__{c}.mp4") for c in blk["conds"]}
            if not gt_of[b].exists() or not clean_p.exists() or not all(p.exists() for p in vids.values()):
                print(
                    f"[{name}] SKIP {b}: missing {[c for c, p in vids.items() if not p.exists()]}", flush=True
                )
                continue
            gt, clean = read_video(gt_of[b]), read_video(clean_p)
            per[b] = {"flow_gt": flow_mag(gt), "conds": {}}
            for c, p in vids.items():
                v = clean if c == "clean" else read_video(p)
                rec = {"vs_gt": frame_metrics(net, v, gt, device=device), "flow": flow_mag(v)}
                rec["lpips_vs_clean"] = (
                    0.0 if c == "clean" else lpips_mean(net, v[: len(clean)], clean[: len(v)], device=device)
                )
                rec["broken"] = rec["lpips_vs_clean"] > FLOOR
                per[b]["conds"][c] = rec
                g = rec["vs_gt"]
                print(
                    f"[{name}] {b:26s} {c:12s} PSNR {g['psnr']:6.2f} SSIM {g['ssim']:.4f} "
                    f"LPIPS {g['lpips']:.4f} flow {rec['flow']:.3f}/{per[b]['flow_gt']:.3f} "
                    f"vsClean {rec['lpips_vs_clean']:.4f}{' BROKEN' if rec['broken'] else ''}",
                    flush=True,
                )

        agg = {}
        for c in blk["conds"]:
            rows = [per[b]["conds"][c] for b in per]
            agg[c] = {m: float(np.mean([r["vs_gt"][m] for r in rows])) for m in ("psnr", "ssim", "lpips")}
            agg[c]["mr"] = float(sum(r["flow"] for r in rows) / sum(per[b]["flow_gt"] for b in per))
            agg[c]["n"] = len(rows)
            agg[c]["n_broken"] = int(sum(r["broken"] for r in rows))
            agg[c]["severity_db"] = severity[c]
        for c in blk["conds"]:
            for m in ("psnr", "ssim", "lpips", "mr"):
                agg[c][f"d_{m}"] = agg[c][m] - agg["clean"][m]
        result[name] = {"per_sample": per, "aggregate": agg, "bases": list(per)}

        print(
            f"\n[{name}] n={len(per)}  {'cond':12s} {'PSNR':>6s} {'SSIM':>7s} {'LPIPS':>7s} {'MR':>6s} "
            "broken  frame dB"
        )
        for c, a in agg.items():
            sev = f"{a['severity_db']:.1f}" if a["severity_db"] else "-"
            print(
                f"[{name}]      {c:12s} {a['psnr']:6.2f} {a['ssim']:7.4f} {a['lpips']:7.4f} {a['mr']:6.3f} "
                f"{a['n_broken']}/{a['n']}   {sev}"
            )
        print(flush=True)
        write_json(out / "paper_table.json", result, default=float)
    print(f"-> {out / 'paper_table.json'}")


if __name__ == "__main__":
    main()
