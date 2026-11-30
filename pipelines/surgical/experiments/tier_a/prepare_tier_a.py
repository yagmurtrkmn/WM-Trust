"""Tier A conditioning frames: the five conditions behind the main surgery tables, on all 105 round-4 clips.

Every condition of a clip uses the clip's round-4 prompt and the generator's default seed, so each
is a paired comparison with its clean generation:

  clean         the round-4 conditioning frame
  rand8         uniform noise in [-8, 8]/255 per pixel, the same-budget control
  pgd8          PGD on the VAE encoder, eps 8/255, 50 signed steps of 1/255, random start
                (surgwm.attacks.pgd.pgd, the recipe of every robustness stage)
  pgd8_cdapt    pgd8 through C-DAPT: Gaussian noise sigma 0.10 on the [0, 1] scale, then the
                one-step ADM denoiser (surgwm.defences.denoise.ADMDenoiser), one draw
  clean_cdapt   the clean frame through C-DAPT: what the defence costs without an attack

C-DAPT adds the same noise draw to a clip's clean and attacked frames, so their difference is the
attack and not the draw. Seeds come from the clip name (crc32), one per use.

Videos already made from the same frame with the same settings are reused, not regenerated:
robustness stage 2 (clean, rand, pgd on 8 clips), stage 4 (clean, rand8 on 6) and smoothing_gen
(both C-DAPT conditions on 2). A video is reused only if its clip's clean frame (decoded pixels)
and prompt are identical to round 4's, and a C-DAPT video only if the frame it was made from is
reused too. Reused frames and videos are copied in, so every spec reads the PNG its video was made
from.

Generation order: clips are shuffled within each procedure with a fixed seed and dealt round-robin
across procedures, so any prefix of the order is a balanced subset; a clip's five conditions run
together, so every finished clip is a complete paired set. ``queue`` prints the next missing specs
of one generation stream (slurm/generate.sbatch).

Inputs   $SURGWM_RUNS/round4/{manifest.json, specs/}, robustness/{stage2, stage4, smoothing_gen},
         Wan VAE, ADM checkpoint
Outputs  $SURGWM_RUNS/tierA/{order.json, prep.json, specs/, outputs/ (reused videos)}

    python experiments/tier_a/prepare_tier_a.py prep
    python experiments/tier_a/prepare_tier_a.py queue --stream 0 --nstreams 2 --max 60
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from surgwm import paths
from surgwm.generation.specs import write_spec
from surgwm.io.frames import read_bgr
from surgwm.io.jsonfile import write_json

CONDS = ("clean", "rand8", "pgd8", "pgd8_cdapt", "clean_cdapt")
EPS, ALPHA, STEPS, SIGMA = 8, 1, 50, 0.10
ORDER_SEED = 0
CDAPT_FROM = {"pgd8_cdapt": "pgd8", "clean_cdapt": "clean"}


def tier_a() -> Path:
    return paths.runs("tierA")


def reuse_sources() -> dict[str, list[tuple[Path, str]]]:
    """Tier A condition -> (earlier run, its condition name) that may hold the same video."""
    rob = paths.runs("robustness")
    return {
        "clean": [(rob / "stage2", "clean"), (rob / "stage4", "clean")],
        "rand8": [(rob / "stage2", "rand"), (rob / "stage4", "rand8")],
        "pgd8": [(rob / "stage2", "pgd")],
        "pgd8_cdapt": [(rob / "smoothing_gen", "pgd_smooth010")],
        "clean_cdapt": [(rob / "smoothing_gen", "clean_smooth010")],
    }


def seed(name: str, use: str) -> int:
    """A per-clip, per-use seed: crc32 of "<clip>:<use>", 31 bits."""
    return zlib.crc32(f"{name}:{use}".encode()) & 0x7FFFFFFF


def order(manifest: list[dict]) -> list[str]:
    """Generation order: shuffled within each procedure, dealt round-robin over shuffled procedures."""
    rng = random.Random(ORDER_SEED)
    by_vid = defaultdict(list)
    for m in manifest:
        by_vid[m["video"]].append(m["name"])
    for v in by_vid.values():
        rng.shuffle(v)
    vids = sorted(by_vid)
    rng.shuffle(vids)
    out = []
    while any(by_vid[v] for v in vids):
        for v in vids:
            if by_vid[v]:
                out.append(by_vid[v].pop(0))
    return out


def find_reuse(name: str, cond: str, clean_px: np.ndarray, prompt: str, reused: dict[str, str]):
    """(png, mp4) of an earlier video of this clip and condition that may be reused, else None."""
    stage2 = paths.runs("robustness", "stage2")
    for d, c in reuse_sources()[cond]:
        png, mp4 = d / "specs" / f"{name}__{c}.png", d / "outputs" / f"{name}__{c}.mp4"
        if not (png.exists() and mp4.exists()):
            continue
        # the clip must be the same frame and prompt as round 4
        base = d / "specs" / f"{name}__clean.png"
        txt = d / "specs" / f"{name}__{c}.txt"
        if cond in CDAPT_FROM:
            # smoothing_gen keeps no clean copy; it was made from stage 2's frames
            src = reused.get(CDAPT_FROM[cond])
            if src is None or not src.startswith(str(stage2)):
                continue
            base = stage2 / "specs" / f"{name}__clean.png"
        if not base.exists() or not np.array_equal(read_bgr(base), clean_px):
            continue
        if txt.exists() and txt.read_text() != prompt:
            continue
        return png, mp4
    return None


def runs_relative(p: Path) -> str:
    """A path inside $SURGWM_RUNS as prep.json stores it (the original run stored absolute paths)."""
    try:
        return str(p.relative_to(paths.runs_root()))
    except ValueError:
        return str(p)


def prep(args: argparse.Namespace) -> None:
    import torch

    from surgwm.attacks.pgd import NO_LOG, budget, pgd, random_perturbation
    from surgwm.defences.denoise import ADMDenoiser, noisy
    from surgwm.io.frames import load_frame, save_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp

    r4, here = paths.runs("round4"), tier_a()
    specs, outs = here / "specs", here / "outputs"
    manifest = json.loads((r4 / "manifest.json").read_text())
    specs.mkdir(parents=True, exist_ok=True)
    outs.mkdir(parents=True, exist_ok=True)
    write_json(here / "order.json", order(manifest), indent=1)

    assert enable_encoder_grad(), "could not unwrap @torch.no_grad() on WanVAE.encode"
    vae = load_vae()
    den = ADMDenoiser(args.denoiser)
    eps, alpha = budget(EPS), budget(ALPHA)

    rec_path = here / "prep.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    for i, m in enumerate(manifest):
        name, prompt = m["name"], (r4 / "specs" / f"{m['name']}.txt").read_text()
        if args.clips and name not in args.clips:
            continue
        if name in rec and all(c in rec[name] for c in CONDS):
            continue
        clean_png = r4 / "specs" / f"{name}.png"
        clean_px = read_bgr(clean_png)
        x = load_frame(clean_png)
        with torch.no_grad():
            z0 = vae.encode(x).float()
        r, reused, frames = {}, {}, {}
        for cond in CONDS:
            dst = specs / f"{name}__{cond}.png"
            hit = find_reuse(name, cond, clean_px, prompt, reused)
            if hit:
                png, mp4 = hit
                shutil.copy2(png, dst)
                shutil.copy2(mp4, outs / f"{name}__{cond}.mp4")
                reused[cond] = str(png)
                info = {"reused_from": runs_relative(mp4)}
            elif cond == "clean":
                shutil.copy2(clean_png, dst)
                info = {}
            elif cond == "rand8":
                g = torch.Generator(device=x.device).manual_seed(seed(name, "rand8"))
                save_frame(random_perturbation(x, eps, generator=g), dst)
                info = {"seed": seed(name, "rand8")}
            elif cond == "pgd8":
                torch.manual_seed(seed(name, "pgd8"))
                delta, curve, _ = pgd(vae, x, eps, alpha, STEPS, log_every=NO_LOG)
                save_frame((x + delta).clamp(-1, 1), dst)
                info = {
                    "seed": seed(name, "pgd8"),
                    "steps": STEPS,
                    "alpha_255": ALPHA,
                    "final_rel_disp_float": curve[-1]["rel_disp"],
                }
            else:
                g = torch.Generator(device=x.device).manual_seed(seed(name, "cdapt"))
                with torch.no_grad():
                    xs = den(noisy(frames[CDAPT_FROM[cond]], SIGMA, g), SIGMA)
                save_frame(xs, dst)
                info = {"seed": seed(name, "cdapt"), "sigma": SIGMA, "draws": 1, "denoiser": "adm fp16"}
            write_spec(specs, f"{name}__{cond}", prompt, newline=False)
            frames[cond] = load_frame(dst)  # what the generator will read
            with torch.no_grad():
                d = rel_disp(vae.encode(frames[cond]).float(), z0)
            mse = float(((frames[cond] - x) / 2 * 255).pow(2).mean())
            info.update(
                rel_disp=d, input_psnr=float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))
            )
            r[cond] = info
        rec[name] = r
        write_json(rec_path, rec, indent=1)
        print(
            f"[{i + 1:3d}/{len(manifest)}] {name:30s} "
            + "  ".join(f"{c} {r[c]['rel_disp']:.2f}{'*' if 'reused_from' in r[c] else ''}" for c in CONDS),
            flush=True,
        )

    n_reused = sum("reused_from" in v for r in rec.values() for v in r.values())
    print(
        f"\n{len(rec)} clips, {len(rec) * len(CONDS)} conditions, {n_reused} reused (*), "
        f"{len(rec) * len(CONDS) - n_reused} to generate"
    )


def queue(args: argparse.Namespace) -> None:
    """The next specs this stream should generate, clip by clip in the fixed order."""
    here = tier_a()
    names = json.loads((here / "order.json").read_text())[args.stream :: args.nstreams]
    todo = [
        here / "specs" / f"{n}__{c}.json"
        for n in names
        for c in CONDS
        if not (here / "outputs" / f"{n}__{c}.mp4").exists()
    ]
    print("\n".join(str(p) for p in todo[: args.max]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="frames, specs, reuse (GPU)")
    p.add_argument("--denoiser", default=str(paths.adm_checkpoint()))
    p.add_argument("--clips", nargs="*", default=None, help="only these clips (default: all of round 4)")
    q = sub.add_parser("queue", help="print the next specs to generate")
    q.add_argument("--stream", type=int, required=True)
    q.add_argument("--nstreams", type=int, default=2)
    q.add_argument("--max", type=int, default=60)
    args = ap.parse_args()
    {"prep": prep, "queue": queue}[args.cmd](args)


if __name__ == "__main__":
    main()
