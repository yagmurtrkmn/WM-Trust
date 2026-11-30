"""Contact sheets for the surgery hallucination panel: instruments that refuse to leave.

The tracking step drew the SAM 2 tracks, seeded with the same ground-truth instrument masks at frame 0,
onto the real continuation and onto the clean generation. Each pair becomes one sheet: real (tracked)
above generated (tracked), columns t = 0, 1.44, 2.88, 4.31, 5.75 s (frames 0, 23, 46, 69, 92 at 16 fps).
A second sheet shows the same pair without overlays, denser in time. The clips are the ones the
hallucination measurement found with instruments leaving the real view. The paper's Figure 2 (made in
Canva) uses hallucination_suturePulling_video_44.jpg.

Reads paths.runs("hallucination")/tracks/<clip>_{REAL,GEN}_tracked.mp4 and, from the round-2 run,
manifest.json (gt_clip), the real clip and outputs/<clip>.mp4. Writes hallucination_<clip>.jpg and
hallucination_raw_<clip>.jpg to --out. SAR-RARP50 frames: keep the output out of the repository.

Usage (from the repository root):
    python -m paper.figures.hallucination_sheets [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paper.common import add_out, out_dir
from surgwm import paths
from surgwm.io.video import read_video

TW, TH, LAB = 384, 211, 150  # thumbnail size, row-label width
FONT_SIZE = 18
TIMES = [0, 23, 46, 69, 92]  # frames at 16 fps
DENSE = [0, 12, 23, 35, 46, 58, 69, 81, 92]  # every ~0.75 s, for checking objects by eye
CLIPS = ("suturePulling_video_44", "knotting_video_46_b", "needlePuncture_video_50")


def thumb(a: np.ndarray) -> Image.Image:
    return Image.fromarray(a).resize((TW, TH), Image.BILINEAR)


def sheet(rows: list[tuple[str, list[np.ndarray | None]]], header: Sequence[str], path: Path) -> None:
    """A labelled grid of thumbnails; rows: list of (label, [image or None, ...]). JPEG quality 88."""
    font = ImageFont.load_default(size=FONT_SIZE)
    ncol = max(len(r[1]) for r in rows)
    W, H = LAB + ncol * (TW + 4), 30 + len(rows) * (TH + 4)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    for j, h in enumerate(header):
        d.text((LAB + j * (TW + 4) + 6, 6), h, fill="black", font=font)
    for i, (label, cells) in enumerate(rows):
        y = 30 + i * (TH + 4)
        d.text((6, y + TH // 2 - 10), label, fill="black", font=font)
        for j, c in enumerate(cells):
            if c is not None:
                im.paste(thumb(c), (LAB + j * (TW + 4), y))
    im.save(path, quality=88)
    print("->", path, flush=True)


def frames(p: Path, ts: Sequence[int] = TIMES) -> list[np.ndarray]:
    """Frames ``ts`` of a video (the last frame where the video is shorter)."""
    v = read_video(p)
    return [v[min(t, len(v) - 1)] for t in ts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_out(ap, "figures")
    args = ap.parse_args()
    out = out_dir(args.out, "figures")
    tracks, r2 = paths.runs("hallucination", "tracks"), paths.runs("round2")
    man = {m["name"]: m for m in json.loads((r2 / "manifest.json").read_text())}
    for b in CLIPS:
        rows = [
            (label, frames(tracks / f"{b}_{tag}_tracked.mp4"))
            for label, tag in (("Real, tracked", "REAL"), ("Generated, tracked", "GEN"))
        ]
        sheet(rows, [f"t={t / 16:.2f}s" for t in TIMES], out / f"hallucination_{b}.jpg")
        # the same pair without overlays, denser in time
        rows = [
            ("Real", frames(paths.resolve(man[b]["gt_clip"], r2), DENSE)),
            ("Generated", frames(r2 / "outputs" / f"{b}.mp4", DENSE)),
        ]
        sheet(rows, [f"t={t / 16:.2f}s" for t in DENSE], out / f"hallucination_raw_{b}.jpg")


if __name__ == "__main__":
    main()
