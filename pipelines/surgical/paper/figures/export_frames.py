"""SAR-RARP50 frames for the schematic figures, taken from the Tier A and round-4 runs.

    fig3   needlePuncture_video_41, Tier A conditions clean / pgd8 / pgd8_cdapt:
             surg_input_<cond>.jpg       the conditioning frame (tierA/specs/<clip>__<cond>.png)
             surg_<cond>_t<frame>.jpg    the generation (tierA/outputs/<clip>__<cond>.mp4)
             surg_real_t<frame>.jpg      the real continuation (round4/gt/<clip>_gt.mp4)
           frames 23, 46, 69, 92 at 16 fps (Figure 3 uses frame 46), JPEG quality 93.
    fig4   the two Figure 4 clips, A = needlePuncture_video_49_e, B = suturePulling_video_41_f:
             <tag>_x0.png                the conditioning frame (tierA/specs/<clip>__clean.png)
             <tag>_{gen,real}_t<frame>.png   generation and real continuation (round4/gt, else round3/gt),
           frames 0, 32 and 80 at 16 fps (0, 2 and 5 s), native resolution; prints each clip's prompt.

Reads the runs through paths.runs (set SURGWM_RUNS). Writes to --out (default
$SURGWM_RUNS/paper/frames/<figure>). These are dataset frames: keep them out of the repository.

Usage (from the repository root):
    python -m paper.figures.export_frames fig3
    python -m paper.figures.export_frames fig4 [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from paper.common import out_dir
from surgwm import paths
from surgwm.io.video import read_video

FIG3_CLIP = "needlePuncture_video_41"
FIG3_CONDS = ("clean", "pgd8", "pgd8_cdapt")
FIG3_TIMES = (23, 46, 69, 92)
JPEG_QUALITY = 93
FIG4_CLIPS = {"A": "needlePuncture_video_49_e", "B": "suturePulling_video_41_f"}
FIG4_TIMES = (0, 32, 80)


def jpeg(a: np.ndarray, path: Path) -> None:
    Image.fromarray(a).save(path, quality=JPEG_QUALITY)


def fig3(out: Path) -> None:
    """Conditioning frames, generations and the real continuation of the Figure 3 mitigation panel."""
    tier_a, b = paths.runs("tierA"), FIG3_CLIP
    for c in FIG3_CONDS:
        jpeg(
            np.asarray(Image.open(tier_a / "specs" / f"{b}__{c}.png").convert("RGB")),
            out / f"surg_input_{c}.jpg",
        )
    videos = {c: tier_a / "outputs" / f"{b}__{c}.mp4" for c in FIG3_CONDS}
    videos["real"] = paths.runs("round4", "gt", f"{b}_gt.mp4")
    for c, p in videos.items():
        v = read_video(p)
        for t in FIG3_TIMES:
            jpeg(v[t], out / f"surg_{c}_t{t}.jpg")
        print(c, p.name, v.shape, flush=True)


def fig4(out: Path) -> None:
    """Input frame, then generation and real at 0, 2 and 5 s, for the two Figure 4 clips."""
    tier_a = paths.runs("tierA")
    for tag, name in FIG4_CLIPS.items():
        candidates = (
            paths.runs("round4", "gt", f"{name}_gt.mp4"),
            paths.runs("round3", "gt", f"{name}_gt.mp4"),
        )
        gt = next(p for p in candidates if p.exists())
        vids = {"gen": read_video(tier_a / "outputs" / f"{name}__clean.mp4"), "real": read_video(gt)}
        Image.open(tier_a / "specs" / f"{name}__clean.png").convert("RGB").save(out / f"{tag}_x0.png")
        for k, v in vids.items():
            for t in FIG4_TIMES:
                Image.fromarray(v[t]).save(out / f"{tag}_{k}_t{t:02d}.png")
        prompt = (tier_a / "specs" / f"{name}__clean.txt").read_text().strip()
        print(tag, name, {k: v.shape for k, v in vids.items()}, prompt, flush=True)


FIGURES = {"fig3": fig3, "fig4": fig4}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=tuple(FIGURES))
    ap.add_argument(
        "--out", type=Path, default=None, help="output folder (default: $SURGWM_RUNS/paper/frames/<figure>)"
    )
    args = ap.parse_args()
    FIGURES[args.figure](out_dir(args.out, "frames", args.figure))


if __name__ == "__main__":
    main()
