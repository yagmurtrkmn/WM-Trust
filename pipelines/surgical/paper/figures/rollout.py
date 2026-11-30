"""Error-propagation rollout figure (surg_rollout): real, open-loop and closed-loop frames at the end of each
round, for the clip whose closed-loop PSNR loss is closest to the median of the 20 clips. The number on a
frame is its PSNR to the real frame beside it.

Reads the videos of the error-propagation run, paths.runs("errprop"): gt/<clip>_r{1,2,3}.mp4 and
outputs/<clip>__r1.mp4, outputs/<clip>__r{2,3}_{open,closed}.mp4. Writes surg_rollout.pdf (300 dpi
images) and surg_rollout.png (250 dpi) to --out. SAR-RARP50 frames: keep the output out of the repository.

Usage (from the repository root):
    python -m paper.figures.rollout [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from paper.common import add_out, out_dir  # noqa: E402
from surgwm import paths  # noqa: E402
from surgwm.io.video import read_video  # noqa: E402

FONTS = {"font.family": ["Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"], "pdf.fonttype": 42}
NAME = "needlePuncture_video_50_b"
LAST = 92  # 16 fps, 5.75 s per round
FW, FH = 1.46, 1.46 * 704 / 1280  # frame size, inches
LABW, GAP, HEAD, PAD = 0.60, 0.03, 0.18, 0.10


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB of two uint8 frames (float64, no guard for identical frames)."""
    return 10 * np.log10(255.0**2 / np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def draw(run: Path, out: Path, name: str = NAME) -> None:
    """Build the rollout figure of clip ``name`` from the errprop run folder ``run``."""

    def gen(h, loop):
        return run / "outputs" / (f"{name}__r1.mp4" if h == 1 else f"{name}__r{h}_{loop}.mp4")

    plt.rcParams.update(FONTS)
    first = read_video(run / "gt" / f"{name}_r1.mp4")
    x0 = first[0]
    real = [first[LAST]] + [read_video(run / "gt" / f"{name}_r{h}.mp4")[LAST] for h in (2, 3)]
    rows = [("Real", None), ("Open loop", "open"), ("Closed loop", "closed")]
    W = FW + PAD + LABW + 3 * FW + 2 * GAP
    H = HEAD + 3 * FH + 2 * GAP
    fig = plt.figure(figsize=(W, H))

    def ax_at(x, y, w, h):  # inches from top-left
        a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        a.set_axis_off()
        return a

    fx = FW + PAD + LABW
    fig.text(
        (FW / 2) / W,
        1 - (HEAD / 2) / H,
        "Initial state",
        ha="center",
        va="center",
        fontsize=7,
        fontweight="bold",
    )
    for j, t in enumerate((5.75, 11.5, 17.25)):
        fig.text(
            (fx + j * (FW + GAP) + FW / 2) / W, 1 - (HEAD / 2) / H, f"t = {t:g} s (end of round {j + 1})",
            ha="center", va="center", fontsize=7, fontweight="bold",
        )  # fmt: skip
    ax_at(0, HEAD + FH + GAP, FW, FH).imshow(x0, aspect="auto", interpolation="lanczos")

    for i, (lab, loop) in enumerate(rows):
        y = HEAD + i * (FH + GAP)
        fig.text(
            (fx - 0.05) / W, 1 - (y + FH / 2) / H, lab, ha="right", va="center", fontsize=7, fontweight="bold"
        )
        for j in range(3):
            f = real[j] if loop is None else read_video(gen(j + 1, loop))[LAST]
            a = ax_at(fx + j * (FW + GAP), y, FW, FH)
            a.imshow(f, aspect="auto", interpolation="lanczos")
            if loop:
                a.text(
                    0.98, 0.05, f"{psnr(f, real[j]):.1f} dB", transform=a.transAxes, ha="right", va="bottom",
                    fontsize=6, color="white", bbox=dict(facecolor="black", alpha=0.6, pad=1.2, linewidth=0),
                )  # fmt: skip
                print(lab, j + 1, f"{psnr(f, real[j]):.2f} dB", f.shape)

    fig.savefig(out / "surg_rollout.pdf", dpi=300)
    fig.savefig(out / "surg_rollout.png", dpi=250)
    print("->", out / "surg_rollout.pdf", f"{W:.2f} x {H:.2f} in")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_out(ap, "figures")
    args = ap.parse_args()
    draw(paths.runs("errprop"), out_dir(args.out, "figures"))


if __name__ == "__main__":
    main()
