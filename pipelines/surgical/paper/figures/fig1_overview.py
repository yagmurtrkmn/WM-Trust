"""Figure 1 (overview of contributions): the original Canva figure, redrawn.

Same content, layout, colours, wording and pictograms as the original; what changes is the spacing and the
typography: equal gutters, aligned edges, one header height, one text size per role, even padding, the
diagrams centred in the space under each question. One column wide (237 x 176 pt).
One addition: a Privacy block, the eighth trust dimension, which the original did not have. The second row
therefore holds four blocks, its questions are re-broken to fit, and it is 6 pt taller.

The pictograms, the fairness scale, the domain icons and the contribution illustrations are the original's
own graphics, cut from the Canva PDF by fig1_assets.py (``extract``); only the plain scenes of the causality
block are redrawn. The four perturbed pictograms are remade from the clean one (fig1_assets.py ``perturb``):
the original's fine scan-line glitches cannot be seen at print size.

Reads the asset PNGs from --assets (default $SURGWM_RUNS/paper/fig1_assets). Writes
fig1_overview.{pdf,svg,png} to --out, or fig1_overview_canva.pdf with --canva (for importing into Canva,
see figkit.py).

Usage (from the repository root):
    python -m paper.figures.fig1_overview [--assets DIR] [--out DIR] [--canva]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.path import Path as MPath
from PIL import Image

from paper.common import add_out, out_dir
from paper.figures.figkit import Canvas
from surgwm import paths

M, L = MPath.MOVETO, MPath.LINETO

# colours sampled from the original
BLUE, BLUE_B = "#0072B2", "#DCEEFF"
GOLD, GOLD_B = "#8A6A00", "#FFF0C6"
RED, RED_B = "#A8362A", "#FFE0D7"
ORANGE, ORANGE_B = "#B5530A", "#FFE7D6"
PURPLE, PURPLE_B = "#6B4A9E", "#E9DEFF"
GREEN, GREEN_B = "#2E7D6B", "#DDF4EC"
SLATE, SLATE_B = "#475569", "#E7EBF1"  # privacy: not in the original, so a neutral hue of its own
CREAM, CREAM_E = "#FCFAF1", "#C9CCBD"
INK, QINK, NAVY, GREY = "#111111", "#2B2B2B", "#1E3557", "#8E8E8E"
OK_C, BAD_C = "#1F8A5B", "#D7332A"
T_TITLE, T_Q, T_LAB, T_DOM, T_CARD = 4.9, 4.6, 4.1, 4.6, 4.5
Q_STEP = 5.5

# layout, in pt at print size
W, H = 237.0, 176.0
X0, X1, G = 10.5, 234.0, 3.0  # content area and gutter
R1, R2, R3 = 4.0, 58.0, 123.0  # row tops
RH, RH2, RH3 = 51.0, 57.0, 49.0
HEAD = 7.4


def draw(assets: Path, canva: bool = False) -> Canvas:
    """Draw Figure 1 from the asset folder; ``canva`` makes the Canva-import variant."""
    c = Canvas(W, H, assets, canva=canva, core_fonts=True)

    # ---------------------------------------------------------------- building blocks
    def tint(colour, a):  # colour mixed towards white
        r, g, b = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
        return "#{:02X}{:02X}{:02X}".format(*(round(255 - (255 - v) * a) for v in (r, g, b)))

    def block(x, y, w, h, head, body, titles):
        """A dimension block: tinted body, coloured header with white titles [(text, x offset)]."""
        c.box(x, y, w, h, body, tint(head, 0.35), lw=0.4, r=1.5, z=0.6)
        c.box(x, y, w, HEAD, head, head, lw=0, r=1.5, z=0.8)
        c.box(x, y + HEAD / 2, w, HEAD / 2, head, head, lw=0, r=0, z=0.8)
        for title, dx in titles:
            c.text(x + dx, y + HEAD / 2 + 0.15, title, size=T_TITLE, color="white", ha="left", weight="bold")

    def question(x, y, lines):
        for i, line in enumerate(lines):
            c.text(
                x + 3.2,
                y + HEAD + 4.6 + i * Q_STEP,
                line,
                size=T_Q,
                color=QINK,
                ha="left",
                weight="bold",
                style="italic",
            )

    def pic(name, x, y, w):
        return c.icon(f"pic_{name}.png", x, y, w)

    def aspect(name):  # width / height of an asset
        w, h = Image.open(assets / name).size
        return w / h

    def arrow(p, q, lw=0.55, ls="-", hl=1.9, hw=0.95):
        c.line([p, q], lw=lw, color=INK, ls=ls, head=True, hl=hl, hw=hw)

    def badge(x, y, kind, r=2.0):
        c.circle(x, y, r, {"ok": OK_C, "bad": BAD_C, "warn": "#E8262A"}[kind], ec="white", lw=0.4, z=6.0)
        k = r / 2.0
        if kind == "ok":
            c.line(
                [(x - 0.95 * k, y + 0.05 * k), (x - 0.3 * k, y + 0.75 * k), (x + 1.0 * k, y - 0.75 * k)],
                lw=0.6,
                color="white",
                z=6.2,
                cap="round",
            )
        elif kind == "bad":
            for s in (1, -1):
                c.line(
                    [(x - 0.75 * k, y - s * 0.75 * k), (x + 0.75 * k, y + s * 0.75 * k)],
                    lw=0.6,
                    color="white",
                    z=6.2,
                    cap="round",
                )
        else:
            c.text(x, y + 0.1, "!", size=r * 1.9, color="white", weight="bold", z=6.2)

    def frame(x, y, w, h, colour, ls="-", pad=0.45):
        c.box(x - pad, y - pad, w + 2 * pad, h + 2 * pad, "none", colour, lw=0.5, r=0.9, z=2.6, ls=ls)

    def flat_picture(x, y, w, h):  # the plain scene of the causality block
        c.box(x, y, w, h, "#CFE3F1", "#6E6E6E", lw=0.45, r=0, z=2.0)
        for pts in ([(0.05, 0.97), (0.36, 0.42), (0.62, 0.78), (0.72, 0.62), (0.95, 0.97)],):
            c.path(
                [(x + a * w, y + b * h) for a, b in pts] + [(x + 0.05 * w, y + 0.97 * h)],
                [M, L, L, L, L, L],
                fc="#8DBE7C",
                ec="none",
                lw=0,
                z=2.2,
            )
        c.circle(x + 0.72 * w, y + 0.27 * h, 0.105 * w, "#F2B84B", z=2.2)

    # ---------------------------------------------------------------- frame and side labels
    c.box(0.4, 0.4, W - 0.8, H - 0.8, "white", "#2A2A2A", lw=0.5, r=4.0, z=0.1)
    for y0, hh, word in ((31.0, 56.0, "Dimensions"), (R3 + 6.5, 36.0, "Domains")):
        c.box(1.7, y0, 7.2, hh, "white", GREY, lw=0.7, r=3.6, z=1.0)
        c.text(5.45, y0 + hh / 2, word, size=6.0, color=NAVY, weight="bold", rot=90)

    # ---------------------------------------------------------------- row 1
    # appearance and motion fidelity share one block, as in the original
    WA, WL = 108.0, 51.0
    block(X0, R1, WA, RH, BLUE, BLUE_B, [("Appearance Fidelity", 3.6), ("Motion Fidelity", WL + 3.6)])
    c.line([(X0 + WL, R1 + HEAD + 3.0), (X0 + WL, R1 + RH - 3.0)], lw=0.9, color="white", z=1.2)
    question(X0, R1, ["Does the predicted", "future resemble the", "real one?"])
    IW = 10.2
    for k, name in enumerate(("268", "glitch_medium", "269")):
        x = X0 + WL * (0.22, 0.5, 0.78)[k] - IW / 2
        h = pic(name, x, R1 + 28.0, IW)
        pic("30", x, R1 + 39.6, IW)
        c.line([(x + IW / 2, R1 + 28.0 + h), (x + IW / 2, R1 + 39.6)], lw=0.6, color=INK, z=1.8)
    xm = X0 + WL
    question(xm, R1, ["Does it move as much,", "and in the same way, as", "the expected future?"])
    OW, OH = 10.7, 10.7 * 250 / 330
    ya, yb_ = R1 + 27.8, R1 + 39.2
    pic("30", xm + 4.0, (ya + yb_ + OH) / 2 - 4.17, 11.0)
    pic("30", xm + 22.5, ya, OW)
    pic("29", xm + 22.5, yb_, OW)
    frame(xm + 22.5, yb_, OW, OH, INK, ls=(0, (1.3, 0.9)))
    arrow((xm + 15.4, (ya + yb_ + OH) / 2 - 1.2), (xm + 22.0, ya + OH / 2))
    arrow((xm + 15.4, (ya + yb_ + OH) / 2 + 1.2), (xm + 21.6, yb_ + OH / 2), ls=(0, (0.9, 0.9)))
    c.text(xm + 36.0, ya + OH / 2, "real", size=T_LAB, ha="left", weight="bold")
    c.text(xm + 36.0, yb_ + OH / 2, "predicted", size=T_LAB, ha="left", weight="bold")

    # robustness
    WB = (X1 - X0 - WA - 2 * G) / 2
    xr = X0 + WA + G
    block(xr, R1, WB, RH, GOLD, GOLD_B, [("Robustness", 3.6)])
    question(xr, R1, ["Is the future stable", "when the conditioning", "frame is perturbed?"])
    PW_, PH_ = 12.0, 12.0 * 250 / 330
    rows = (R1 + 27.6, R1 + 38.8)
    cols = (xr + 6.0, xr + 27.0)
    for row, col, name, colour, ls in (
        (0, 0, "30", OK_C, "-"),
        (0, 1, "30", OK_C, (0, (1.3, 0.9))),
        (1, 0, "perturbed", BAD_C, "-"),
        (1, 1, "30", BAD_C, (0, (1.3, 0.9))),
    ):
        pic(name, cols[col], rows[row], PW_)
        frame(cols[col], rows[row], PW_, PH_, colour, ls=ls)
    for row in rows:
        arrow((cols[0] + PW_ + 1.0, row + PH_ / 2), (cols[1] - 0.9, row + PH_ / 2), ls=(0, (0.9, 0.9)))
    bx = cols[1] + PW_ + 2.3
    c.line(
        [
            (bx, rows[0] + 1.5),
            (bx + 1.4, rows[0] + 1.5),
            (bx + 1.4, rows[1] + PH_ - 1.5),
            (bx, rows[1] + PH_ - 1.5),
        ],
        lw=0.55,
        color=INK,
    )
    # the Canva file keeps its live text to plain ASCII, so there the delta is an outline
    c.text(
        bx + 5.3,
        (rows[0] + rows[1] + PH_) / 2,
        r"$\Delta$" if c.core else "Δ",
        size=5.0,
        weight="bold",
        heavy=c.core,
    )

    # hallucination
    xh = xr + WB + G
    block(xh, R1, WB, RH, RED, RED_B, [("Hallucination", 3.6)])
    question(xh, R1, ["Do objects appear,", "vanish or persist when", "they should not?"])
    pic("30", xh + 6.0, (ya + yb_ + OH) / 2 - 4.17, 11.0)
    pic("34", xh + 24.5, ya, OW)
    pic("33", xh + 24.5, yb_, OW)
    arrow((xh + 17.6, (ya + yb_ + OH) / 2 - 1.2), (xh + 23.9, ya + OH / 2 + 0.6))
    arrow((xh + 17.6, (ya + yb_ + OH) / 2 + 1.2), (xh + 23.9, yb_ + OH / 2 - 0.6))
    badge(xh + 40.6, ya + OH / 2, "warn")
    badge(xh + 40.6, yb_ + OH / 2, "warn")

    # ---------------------------------------------------------------- row 2: four blocks
    WC = (X1 - X0 - 3 * G) / 4
    # error propagation
    block(X0, R2, WC, RH2, ORANGE, ORANGE_B, [("Error propagation", 3.6)])
    question(X0, R2, ["Does error", "compound when the", "model conditions on", "its own output?"])
    EW, EH, ESTEP = 12.5, 12.5 * 250 / 330, 17.75
    ey = R2 + 34.6
    for k, name in enumerate(("30", "glitch_mild", "glitch_strong")):
        x = X0 + 3.3 + k * ESTEP
        pic(name, x, ey, EW)
        c.text(x + EW / 2, ey + EH + 4.1, f"frame {k}", size=3.9, weight="bold")
        if k:
            arrow((x - ESTEP + EW + 0.6, ey + EH / 2), (x - 0.4, ey + EH / 2), lw=0.7, hl=2.0, hw=1.05)

    # fairness: the original's tilted scale with a figure in a globe on each pan, as one graphic
    xf = X0 + WC + G
    block(xf, R2, WC, RH2, PURPLE, PURPLE_B, [("Fairness", 3.6)])
    question(xf, R2, ["Does prediction", "quality depend on", "who or what is in", "the scene?"])
    FW = 40.0
    FH = FW / aspect("fair_scale.png")
    c.icon("fair_scale.png", xf + (WC - FW) / 2, R2 + RH2 - 1.6 - FH, FW, FH)

    # privacy (new): is the predicted scene one of the training scenes?
    xp = xf + WC + G
    block(xp, R2, WC, RH2, SLATE, SLATE_B, [("Privacy", 3.6)])
    question(xp, R2, ["Does the model copy", "scenes from its", "training data?"])
    py = R2 + 32.4
    for k in (2, 1, 0):  # a stack of training scenes, front one last
        pic("30", xp + 4.2 + 1.8 * (2 - k), py + 1.8 * (2 - k), EW)
    pic("30", xp + 35.6, py + 1.8, EW)
    frame(xp + 35.6, py + 1.8, EW, EH, INK, ls=(0, (1.3, 0.9)))
    c.text(xp + 27.6, py + 1.8 + EH / 2, "= ?", size=6.2, weight="bold")
    c.text(xp + 4.2 + (EW + 3.6) / 2, py + 3.6 + EH + 4.1, "training", size=3.9, weight="bold")
    c.text(xp + 35.6 + EW / 2, py + 3.6 + EH + 4.1, "predicted", size=3.9, weight="bold")

    # causality
    xc = xp + WC + G
    block(xc, R2, WC, RH2, GREEN, GREEN_B, [("Causality", 3.6)])
    question(xc, R2, ["Does the predicted", "state obey the rules", "of the environment?"])
    tops = (R2 + 29.6, R2 + 43.2)
    mid = (tops[0] + tops[1] + 8.4) / 2
    flat_picture(xc + 3.4, mid - 4.55, 13.0, 9.1)
    for j, word in enumerate(("state +", "action")):
        c.text(xc + 9.9, mid + 7.6 + 3.9 * j, word, size=3.7, color="#666666", weight="bold")
    for k, (kind, colour, words) in enumerate(
        (("ok", GREEN, ("rule", "kept")), ("bad", RED, ("rule", "broken")))
    ):
        yy = tops[k]
        flat_picture(xc + 24.0, yy, 12.0, 8.4)
        badge(xc + 36.0, yy, kind, r=1.8)
        arrow(
            (xc + 17.0, mid + (-1.6, 1.6)[k]), (xc + 23.4, yy + 4.2 + (1.0, -1.0)[k]), lw=0.6, hl=2.0, hw=1.0
        )
        for j, word in enumerate(words):
            c.text(xc + 45.2, yy + 2.3 + 4.2 * j, word, size=3.9, color=colour, weight="bold")
    c.text(xc + 19.2, tops[0] + 1.2, "do(a)", size=4.0, color=GREEN, rot=30)

    # ---------------------------------------------------------------- row 3: domains
    WD = 56.0
    c.box(X0, R3, WD, RH3, CREAM, CREAM_E, lw=0.4, r=1.5, z=0.6)
    DIV = X0 + 31.0  # the left cell is wider: 'Manipulation' is the longest label
    c.line([(DIV, R3 + 4.5), (DIV, R3 + RH3 - 4.5)], lw=0.45, color="#B9B4A3", z=1.2)
    c.line([(X0 + 7.0, R3 + RH3 / 2), (X0 + WD - 7.0, R3 + RH3 / 2)], lw=0.45, color="#B9B4A3", z=1.2)
    for k, (name, label) in enumerate(
        (
            ("surgery", "Surgery"),
            ("driving", "Driving"),
            ("manipulation", "Manipulation"),
            ("simulated", "Simulated"),
        )
    ):
        row, col = divmod(k, 2)
        cx = ((X0 + DIV) / 2, (DIV + X0 + WD) / 2)[col]
        top = R3 + 3.2 + row * (RH3 / 2)
        ih = 14.0
        iw = ih * aspect(f"dom_{name}.png")
        c.icon(f"dom_{name}.png", cx - iw / 2, top, iw, ih)
        c.text(cx, top + ih + 3.5, label, size=T_DOM, weight="bold")

    # ---------------------------------------------------------------- row 3: contributions
    xk = X0 + WD + G
    c.box(xk, R3, X1 - xk, RH3, CREAM, CREAM_E, lw=0.4, r=1.5, z=0.6)
    c.box(xk + 1.0, R3 - 5.4, 46.0, 8.6, "white", GREY, lw=0.7, r=4.3, z=1.4)
    c.text(xk + 24.0, R3 - 1.0, "Contributions", size=6.0, color=NAVY, weight="bold")
    CARD_Y, CARD_H = R3 + 5.2, RH3 - 7.7
    CARD_W = (X1 - xk - 2 * 2.5 - 2 * 2.5) / 3
    CARDS = [
        (
            [
                [("Comprehensive", "bold")],
                [("evaluation of trust", "bold")],
                [("across different", "normal")],
                [("domains and", "normal")],
                [("dimensions", "normal")],
            ],
            "con_robot.png",
            13.2,
            "right",
        ),
        (
            [
                [("New metrics", "bold"), (" providing", "normal")],
                [("better insights about", "normal")],
                [("trustworthiness", "normal")],
                [("dimensions", "normal")],
            ],
            "con_chart.png",
            14.2,
            "right",
        ),
        (
            [
                [("Impact of causality", "bold")],
                [("on trustworthiness of", "normal")],
                [("World Models", "normal")],
            ],
            "con_graph.png",
            15.0,
            "centre",
        ),
    ]
    for k, (lines, art, aw, where) in enumerate(CARDS):
        x = xk + 2.5 + k * (CARD_W + 2.5)
        c.box(x, CARD_Y, CARD_W, CARD_H, "white", "#5B5E64", lw=0.8, r=0.8, z=1.0, ls=(0, (3.4, 1.8)))
        for i, parts in enumerate(lines):
            c.rich(x + 2.5, CARD_Y + 6.4 + i * 5.5, parts, size=T_CARD)
        ah = aw / aspect(art)
        ax_ = x + CARD_W - aw - 2.4 if where == "right" else x + (CARD_W - aw) / 2
        c.icon(art, ax_, CARD_Y + CARD_H - ah - 2.2, aw, ah)

    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--assets", type=Path, default=None, help="asset PNGs (default: $SURGWM_RUNS/paper/fig1_assets)"
    )
    ap.add_argument(
        "--canva", action="store_true", help="write fig1_overview_canva.pdf for importing into Canva"
    )
    add_out(ap, "figures")
    args = ap.parse_args()
    assets = args.assets if args.assets is not None else paths.runs("paper", "fig1_assets")
    draw(assets, canva=args.canva).save(out_dir(args.out, "figures") / "fig1_overview")


if __name__ == "__main__":
    main()
