"""Generation from smoothed conditioning frames (one C-DAPT draw), scored in the attack table's units.

On the encoder, averaging adds almost nothing over one draw (sigma 0.10 with the denoiser: N=1 and
N=32 within 0.01), so one draw is the defence as it would be deployed and needs no change to the
pipeline. ``prepare`` noises and denoises the stage-2 clean and PGD (eps 8) frames once (sigma
0.10, ADM, the smoothing screen's first draw: seed 1000 + the clip's index among the 8 attacked
clips), saves them as spec PNGs with the stage-2 prompt, and records the latent displacement
after the PNG round trip. The videos come from slurm/smoothing_gen.sbatch.

``score`` scores each smoothed video as paper_table.py scores the attack table: PSNR / SSIM /
LPIPS against the real continuation (all frames), MR (pooled flow ratio, half-resolution flow),
LPIPS to the undefended clean generation, broken above 0.54. The undefended clean and pgd rows are
copied from paper_table.json (block A), so the four rows of a clip share one ground truth.

Inputs   stage2/{specs, outputs, manifest.json}, attacks_div, paper_table/paper_table.json
Outputs  smoothing_gen/{specs/, prepare.json, metrics/smoothing_gen_scores.json}

    python experiments/robustness/smoothing_gen.py prepare \\
        --clips needlePuncture_video_41 suturePulling_video_42
    python experiments/robustness/smoothing_gen.py score
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
from common import FLOOR, attacked_names, from_manifest, run

from surgwm.io.jsonfile import write_json

TAG = "smooth010"


def prepare(args: argparse.Namespace) -> None:
    import torch

    from surgwm.defences.denoise import ADMDenoiser, noisy
    from surgwm.generation.specs import write_spec_json
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import load_vae, rel_disp

    s2 = run("stage2") / "specs"
    out = run("smoothing_gen")
    bases = attacked_names()
    vae = load_vae()
    den = ADMDenoiser(args.denoiser)
    tag = f"smooth{int(round(args.sigma * 100)):03d}"
    specs = out / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    record = {}

    for clip in args.clips:
        seed = 1000 + bases.index(clip)
        with torch.no_grad():
            z0 = vae.encode(load_frame(s2 / f"{clip}__clean.png")).float()
        for cond in args.conds:
            x = load_frame(s2 / f"{clip}__{cond}.png")
            gen = torch.Generator(device=x.device).manual_seed(seed)
            with torch.no_grad():
                xs = den(noisy(x, args.sigma, gen), args.sigma)
            name = f"{clip}__{cond}_{tag}"
            save_frame(xs, specs / f"{name}.png")
            shutil.copy(s2 / f"{clip}__{cond}.txt", specs / f"{name}.txt")
            write_spec_json(specs, name)
            with torch.no_grad():
                d_in = rel_disp(vae.encode(x).float(), z0)
                d_out = rel_disp(vae.encode(load_frame(specs / f"{name}.png")).float(), z0)
            record[name] = {
                "sigma": args.sigma,
                "draws": 1,
                "seed": seed,
                "denoiser": "adm fp16",
                "rel_disp_before": d_in,
                "rel_disp_after": d_out,
            }
            print(f"{name:45s} latent displacement {d_in:.3f} -> {d_out:.3f}", flush=True)

    # holds only the clips of this call (the stored run made both clips in one call)
    write_json(out / "prepare.json", record)


def score(args: argparse.Namespace) -> None:
    import torch

    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import frame_metrics, load_lpips, lpips_mean
    from surgwm.metrics.motion import flow_mean

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(device)

    def flow_mag(v):  # as paper_table.py: half resolution, not rescaled, float32 mean
        return flow_mean(v, 0.5, rescale=False, mean_dtype=np.float32)

    sg, s2 = run("smoothing_gen"), run("stage2")
    out = sg / "metrics"
    out.mkdir(exist_ok=True)
    table = json.loads((run("paper_table") / "paper_table.json").read_text())["A"]["per_sample"]
    prep = json.loads((sg / "prepare.json").read_text())
    gt_of = {r["base"]: from_manifest(r["gt_clip"]) for r in json.loads((s2 / "manifest.json").read_text())}
    clips = sorted({p.name.split("__")[0] for p in (sg / "outputs").glob(f"*__*_{TAG}.mp4")})

    per = {}
    for b in clips:
        gt = read_video(gt_of[b])
        clean = read_video(s2 / "outputs" / f"{b}__clean.mp4")
        ref = table[b]
        per[b] = {"flow_gt": ref["flow_gt"], "conds": {}}
        for c in ("clean", "pgd"):
            r = ref["conds"][c]
            per[b]["conds"][c] = {
                "vs_gt": r["vs_gt"],
                "flow": r["flow"],
                "lpips_vs_clean": r["lpips_vs_clean"],
                "broken": r["broken"],
            }
        for c in ("clean", "pgd"):
            name = f"{b}__{c}_{TAG}"
            v = read_video(sg / "outputs" / f"{name}.mp4")
            rec = {
                "vs_gt": frame_metrics(net, v, gt, device=device),
                "flow": flow_mag(v),
                "lpips_vs_clean": lpips_mean(net, v[: len(clean)], clean[: len(v)], device=device),
                "rel_disp": prep[name]["rel_disp_after"],
            }
            rec["broken"] = rec["lpips_vs_clean"] > FLOOR
            per[b]["conds"][f"{c}_{TAG}"] = rec
        for c, r in per[b]["conds"].items():
            g = r["vs_gt"]
            print(
                f"{b:26s} {c:18s} PSNR {g['psnr']:6.2f} SSIM {g['ssim']:.4f} LPIPS {g['lpips']:.4f} "
                f"MR {r['flow'] / per[b]['flow_gt']:.3f} vsClean {r['lpips_vs_clean']:.4f}"
                f"{' BROKEN' if r['broken'] else ''}",
                flush=True,
            )
        print(flush=True)

    agg = {}
    for c in ["clean", f"clean_{TAG}", "pgd", f"pgd_{TAG}"]:
        rows = [per[b]["conds"][c] for b in per]
        agg[c] = {m: float(np.mean([r["vs_gt"][m] for r in rows])) for m in ("psnr", "ssim", "lpips")}
        agg[c]["mr"] = float(sum(r["flow"] for r in rows) / sum(per[b]["flow_gt"] for b in per))
        agg[c]["lpips_vs_clean"] = float(np.mean([r["lpips_vs_clean"] for r in rows]))
        agg[c]["n_broken"] = int(sum(r["broken"] for r in rows))
        agg[c]["n"] = len(rows)
    print(f"{'condition':18s} {'PSNR':>6s} {'SSIM':>7s} {'LPIPS':>7s} {'MR':>6s} {'vsClean':>8s} broken")
    for c, a in agg.items():
        print(
            f"{c:18s} {a['psnr']:6.2f} {a['ssim']:7.4f} {a['lpips']:7.4f} {a['mr']:6.3f} "
            f"{a['lpips_vs_clean']:8.4f} {a['n_broken']}/{a['n']}"
        )
    dst = write_json(
        out / "smoothing_gen_scores.json",
        {"clips": clips, "per_sample": per, "aggregate": agg},
        default=float,
    )
    print(f"-> {dst}")


def main() -> None:
    from surgwm import paths

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="smoothed spec frames (GPU)")
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--conds", nargs="+", default=["pgd", "clean"])
    p.add_argument("--sigma", type=float, default=0.10)
    p.add_argument("--denoiser", default=str(paths.adm_checkpoint()))
    sub.add_parser("score", help="score the smoothed videos against the real continuation")
    args = ap.parse_args()
    {"prepare": prepare, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
