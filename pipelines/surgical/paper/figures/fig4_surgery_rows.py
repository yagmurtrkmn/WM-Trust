"""Figure 4, surgery rows: two clips set as two rows under the GridWorld/iTHOR rows of the figure.

Each row: the input frame, the prompt (abridged), the prediction and the real continuation at 2 s and 5 s,
then the numbers: the prediction's fidelity, the fidelity of that clip's frozen frame, persistence skill and
motion ratio. Green = the metric favours this clip, red = it does not, as in the rows above; a cross or tick
marks the skill.

Clips, from the 26 behind the appendix table (Tier A clean generations):
  A  needlePuncture_video_49_e   the needle driver stays put; higher fidelity than B, negative skill
  B  suturePulling_video_41_f    the instruments move; lower fidelity than A, positive skill

Drawn on the canvas of the GridWorld/iTHOR rows (1516.5 pt wide) with their column positions, text sizes and
colours, so the two PDFs stack at \\textwidth in one figure*.

Reads (under --root) tierA/scores/<clip>.json for the two clips, and the frames written by
``python -m paper.figures.export_frames fig4`` from --frames (default $SURGWM_RUNS/paper/frames/fig4).
Writes fig4_surgery_rows.{pdf,svg,png} to --out, or with --canva fig4_surgery_rows_canva.pdf for importing
into Canva: the same 1516.5 pt page width, every label live text, each frame a plain image, no clipping
paths, no page background.

Usage (from the repository root):
    python -m paper.figures.fig4_surgery_rows [--root results] [--frames DIR] [--out DIR] [--canva]
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from paper.common import add_out, add_root, out_dir
from paper.figures.figkit import Canvas
from surgwm import paths

RED, GREEN, BLACK = "#FF3131", "#0A714E", "#000000"  # the colours of the GridWorld/iTHOR rows
CLIPS = [
    ("A", "needlePuncture_video_49_e", "[left driver punctures tissue, right driver holds the suture]"),
    ("B", "suturePulling_video_41_f", "[left driver pulls the needle out, passes it to the right driver]"),
]

# canvas and columns of the GridWorld/iTHOR rows, in pt (measured on their PDF)
W = 1516.5
X0_X, X0_W = 14.0, 135.0  # "Initial State"
PR_X = 153.0  # "Actions"
DIV_X = 355.0
F_X, FW, FGAP, GROUP_GAP = 368.0, 188.0, 3.0, 22.0
FH = FW * 704 / 1280
REAL_X = F_X + 2 * FW + FGAP + GROUP_GAP
T_X, T_COLS = 1174.0, (1332.0, 1398.0, 1464.0)  # numbers: labels, then PSNR / SSIM / LPIPS
HEAD_FS, TEXT_FS, NUM_FS, LINE = 24, 19, 18, 26.2
ROW1, ROW_GAP = 58.0, 16.0
H = ROW1 + 2 * FH + ROW_GAP + 6.0
# 4 px per canvas pt is about 900 ppi in print. The Canva version keeps that page width, so it drops under
# the GridWorld/iTHOR rows in their Canva design at 100 % size.


def scores(root: Path, name: str) -> dict:
    """Fidelity of the clean generation and of the frozen frame, persistence skill (MSE) and motion ratio."""
    r = json.loads((root / "tierA" / "scores" / f"{name}.json").read_text())
    g, f = r["vs_real"]["clean"], r["vs_real"]["frozen"]
    return dict(
        gen=(g["psnr"], g["ssim"], g["lpips"]),
        frozen=(f["psnr"], f["ssim"], f["lpips"]),
        skill=1 - g["mse"] / f["mse"],
        mr=r["flow"]["clean"]["total"] / r["flow"]["real"]["total"],
    )


def draw(frames: Path, root: Path, canva: bool = False) -> Canvas:
    """Draw the two surgery rows from the frame folder and the clips' Tier A score files."""
    c = Canvas(W, H, frames, canva=canva, px=4, canva_width=W, core_fonts=True)
    MINUS = "-" if c.canva else "−"  # the Canva file stays ASCII so every number imports as plain text

    def mark(x, y, ok, r=8.5):
        c.circle(x, y, r, GREEN if ok else RED, z=6.0)
        k = r / 2.0
        if ok:
            c.line(
                [(x - 0.95 * k, y + 0.05 * k), (x - 0.3 * k, y + 0.75 * k), (x + 1.0 * k, y - 0.75 * k)],
                lw=2.4,
                color="white",
                z=6.2,
                cap="round",
            )
        else:
            for s in (1, -1):
                c.line(
                    [(x - 0.75 * k, y - s * 0.75 * k), (x + 0.75 * k, y + s * 0.75 * k)],
                    lw=2.4,
                    color="white",
                    z=6.2,
                    cap="round",
                )

    S = {tag: scores(root, name) for tag, name, _ in CLIPS}
    # which clip each metric favours: higher PSNR and SSIM, lower LPIPS, higher skill, motion ratio nearer 1
    best = {
        "gen": [
            max(S, key=lambda t: S[t]["gen"][0]),
            max(S, key=lambda t: S[t]["gen"][1]),
            min(S, key=lambda t: S[t]["gen"][2]),
        ],
        "skill": max(S, key=lambda t: S[t]["skill"]),
        "mr": min(S, key=lambda t: abs(S[t]["mr"] - 1)),
    }

    # header, as in the rows above: a rule on top, bold column heads, their divider continued
    c.line([(0, 3.0), (W, 3.0)], lw=2.2, color=BLACK)
    c.line([(DIV_X, 12.0), (DIV_X, H - 2.0)], lw=2.2, color=BLACK)
    for cx, head in (
        (X0_X + X0_W / 2, "Initial State"),
        (PR_X + 98.0, "Prompt"),
        (F_X + FW + FGAP / 2, "Predicted (Cosmos-H-Surgical)"),
        (REAL_X + FW + FGAP / 2, "Real"),
    ):
        c.text(cx, 22.0, head, size=HEAD_FS, weight="bold", color=BLACK)
    for gx in (F_X, REAL_X):
        for j, t in enumerate(("2 s", "5 s")):
            c.text(gx + j * (FW + FGAP) + FW / 2, 46.0, t, size=17, color=BLACK)
    for cx, head in zip(T_COLS, ("PSNR", "SSIM", "LPIPS"), strict=False):
        c.text(cx, 46.0, head, size=17, color=BLACK)

    for i, (tag, name, prompt) in enumerate(CLIPS):
        y = ROW1 + i * (FH + ROW_GAP)
        c.img(f"{tag}_x0.png", X0_X, y, X0_W, X0_W * 704 / 1280, ec="none", lw=0, r=0)
        c.text(PR_X, y + 9.0, f"Clip {tag}", size=TEXT_FS, ha="left", weight="bold", color=BLACK)
        for k, line in enumerate(textwrap.wrap(prompt, 22)):
            c.text(PR_X, y + 9.0 + (k + 1) * LINE, line, size=TEXT_FS, ha="left", color=BLACK)
        for j, t in enumerate((32, 80)):
            c.img(f"{tag}_gen_t{t}.png", F_X + j * (FW + FGAP), y, FW, FH, ec="none", lw=0, r=0)
            c.img(f"{tag}_real_t{t}.png", REAL_X + j * (FW + FGAP), y, FW, FH, ec="none", lw=0, r=0)
        # numbers, to the right of the frames
        s = S[tag]
        c.text(T_X, y + 11.0, "Prediction", size=NUM_FS, ha="left", color=BLACK)
        c.text(T_X, y + 11.0 + LINE, "Frozen frame", size=NUM_FS, ha="left", color=BLACK)
        for k, cx in enumerate(T_COLS):
            c.text(
                cx,
                y + 11.0,
                f"{s['gen'][k]:.2f}",
                size=NUM_FS,
                weight="bold",
                color=GREEN if best["gen"][k] == tag else RED,
            )
            c.text(cx, y + 11.0 + LINE, f"{s['frozen'][k]:.2f}", size=NUM_FS, color=BLACK)
        good = best["skill"] == tag
        skill = "Persistence skill: " + f"{s['skill']:+.2f}".replace("-", MINUS)
        c.text(
            T_X,
            y + 13.0 + 2 * LINE + 4.0,
            skill,
            size=NUM_FS,
            ha="left",
            weight="bold",
            color=GREEN if good else RED,
        )
        width = c._width(skill, dict(fontsize=NUM_FS * c.K, fontweight="bold")) * 72 / c.fig.dpi / c.K
        mark(T_X + width + 15.0, y + 13.0 + 2 * LINE + 3.5, good)
        c.text(
            T_X,
            y + 13.0 + 3 * LINE + 4.0,
            f"MR: {s['mr']:.2f}",
            size=NUM_FS,
            ha="left",
            weight="bold",
            color=GREEN if best["mr"] == tag else RED,
        )
        print(
            tag,
            name,
            {
                k: (tuple(round(v, 3) for v in val) if isinstance(val, tuple) else round(val, 3))
                for k, val in s.items()
            },
        )

    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root(ap)
    ap.add_argument(
        "--frames", type=Path, default=None, help="frame folder (default: $SURGWM_RUNS/paper/frames/fig4)"
    )
    ap.add_argument(
        "--canva", action="store_true", help="write fig4_surgery_rows_canva.pdf for importing into Canva"
    )
    add_out(ap, "figures")
    args = ap.parse_args()
    frames = args.frames if args.frames is not None else paths.runs("paper", "frames", "fig4")
    draw(frames, args.root, canva=args.canva).save(out_dir(args.out, "figures") / "fig4_surgery_rows")


if __name__ == "__main__":
    main()
