"""Figure 3 (evaluation procedure), rebuilt from the Canva version so that it reads at column width.

Drawn at print size: 237 pt wide (one column), smallest text 5.5 pt. One panel per part of Sec. 3:
  (a) Evaluation pipeline (3.1) and persistence skill (3.3). Three futures of one frame, aligned in time:
      the model's prediction, the recorded continuation, and the frame repeated (persistence baseline).
      Vista on a held-out nuScenes clip (n0171), frames at 1.2 s and 2.4 s.
  (b) Rule violation (3.3). iTHOR, action "open cabinet": the non-causal model leaves it shut.
      Frames taken from the Canva figure.
  (c) Mitigation (3.2). An attacked input derails Cosmos-H-Surgical, denoising the input restores it; the
      model stays frozen. needlePuncture_video_41, Tier A conditions clean / pgd8 / pgd8_cdapt, frame 46.
Notation follows Sec. 3 of the paper (bold x, C, c, z, V, delta; calligraphic M_RV as in Eq. 7).

Colour carries meaning only (Okabe-Ito, colour-blind safe, the same hues as the fairness plot):
blue = the model and what it generates, orange = our two metrics, vermillion = attack / failure,
green = defence / success. Everything else is neutral.

Frames are read from --frames (default $SURGWM_RUNS/paper/frames/fig3):
  surg_input_{clean,pgd8,pgd8_cdapt}.jpg, surg_{clean,pgd8,pgd8_cdapt,real}_t46.jpg
      written by ``python -m paper.figures.export_frames fig3`` from the Tier A and round-4 runs;
  drive_real_t{00,12,24}.jpg, drive_vista_t{12,24}.jpg (nuScenes clip n0171 and Vista's video of it, seed 0,
      frames 0, 12, 24 at 10 Hz) and ithor_{z0,ncwm,cwm}.png (iTHOR state, non-causal and causal prediction)
      come from the driving and iTHOR studies, outside this repository: copy them into the same folder.
Writes fig3_pipeline.{pdf,svg,png} to --out, or with --canva fig3_pipeline_canva.pdf for importing into
Canva: scaled to the old Canva page width (1069.5 pt), words as live text in the PDF's built-in Helvetica
(plain one-byte strings), maths as outlines (Canva has no Computer Modern), frames as plain images with
the round corners baked in, no clipping paths, no page background.

Usage (from the repository root):
    python -m paper.figures.fig3_pipeline [--frames DIR] [--out DIR] [--canva]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from paper.common import add_out, out_dir  # noqa: E402
from surgwm import paths  # noqa: E402

# colours
# colours
INK, INK2 = "#111827", "#667085"
PANEL_F, PANEL_E = "#F5F6F8", "#D5D9E0"
BOX_F, BOX_E = "#FFFFFF", "#5B6472"  # neutral operators (scores)
GREY_F, GREY_E = "#E9ECF1", "#98A2B3"  # persistence baseline
BLUE, BLUE_F = "#0072B2", "#DCEAF4"  # the model and what it generates
OURS, OURS_F = "#E69F00", "#FBE7B5"  # the two proposed metrics
GOOD, GOOD_F = "#009E73", "#D5EFE7"  # defence / success
BAD, BAD_F = "#D55E00", "#F9E0CF"  # attack / failure
T_TITLE, T_LAB, T_SMALL, T_MATH = 7.0, 5.7, 5.5, 6.3

# layout, in pt at print size, from the top-left corner
W, G = 237.0, 3.0
HA, HB = 92.0, 76.0
H = HA + G + HB
WR = 98.0  # (b) rule violation
WM = W - WR - G  # (c) mitigation


def draw(frames: Path, out: Path, canva: bool = False) -> None:
    """Draw Figure 3 from the frames in ``frames`` and save it to ``out``."""
    CANVA = canva
    FR = Path(frames)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
        }
    )
    if CANVA:
        plt.rcParams.update({"pdf.use14corefonts": True, "font.sans-serif": ["Helvetica", "Arial"]})
    MEASURE = (
        dict(fontfamily="Arial") if CANVA else {}
    )  # same widths as Helvetica, and its bold face is found
    K = 1069.5 / W if CANVA else 1.0  # page scale: text sizes and line widths are multiplied by K
    PX = 14 if CANVA else 10  # image pixels per print pt

    fig = plt.figure(figsize=(W * K / 72, H * K / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_autoscale_on(False)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    REND = fig.canvas.get_renderer()

    def box(x, y, w, h, fc, ec, lw=0.5, r=2.0, z=1.0, ls="-"):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw * K,
            ls=ls,
            zorder=z,
            joinstyle="round",
        )
        ax.add_patch(p)
        return p

    def _width(s, kw):
        t = ax.text(0, 0, s, **{**kw, **MEASURE})
        w = t.get_window_extent(REND).width
        t.remove()
        return w

    def text(
        x,
        y,
        s,
        size=T_LAB,
        color=INK,
        ha="center",
        va="center",
        weight="normal",
        style="normal",
        z=6.0,
        heavy=False,
    ):
        """heavy: thicken the glyphs, for bold Greek (this mathtext has no \\boldsymbol).
        For Canva, maths is drawn as outlines and the words around it stay live text, on one baseline."""
        kw = dict(fontsize=size * K, color=color, fontweight=weight, fontstyle=style, zorder=z)
        outline = [pe.withStroke(linewidth=0.45 * K, foreground=color)] if heavy else [pe.Normal()]
        parts = [p for p in re.split(r"(\$[^$]*\$)", s) if p]
        if not CANVA or len(parts) == 1:
            t = ax.text(x, y, s, ha=ha, va=va, **kw)
            if heavy or (CANVA and "$" in s):
                t.set_path_effects(outline)
            return t
        whole = ax.text(
            x, y, s, ha=ha, va=va, **{**kw, **MEASURE}
        )  # where matplotlib would put the whole string
        bb = whole.get_window_extent(REND)
        xd, yd = bb.x0, bb.y0 + whole._get_layout(REND)[2]  # left end of the baseline, display px
        whole.remove()
        space = _width("a a", kw) - _width("aa", kw)
        inv = ax.transData.inverted()
        for p in parts:
            math = p.startswith("$")
            body = p if math else p.strip(" ")
            lead = 0 if math else len(p) - len(p.lstrip(" "))
            trail = 0 if math else len(p) - len(p.rstrip(" "))
            xd += lead * space
            if body:
                t = ax.text(*inv.transform((xd, yd)), body, ha="left", va="baseline", **kw)
                if math:
                    t.set_path_effects(outline)
                xd += _width(body, kw)
            xd += trail * space

    def arrow(pts, lw=0.7, color=INK, ls="-", head=True, z=3.0, hl=3.0, hw=1.35):
        """Polyline through pts with a filled head at the end."""
        pts = np.array(pts, float)
        if head:
            d = pts[-1] - pts[-2]
            d /= np.linalg.norm(d)
            n = np.array([-d[1], d[0]])
            base = pts[-1] - d * hl
            ax.add_patch(
                Polygon(
                    [pts[-1], base + n * hw, base - n * hw], closed=True, fc=color, ec="none", zorder=z + 0.1
                )
            )
            pts = pts.copy()
            pts[-1] = base + d * 0.4
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=color,
            lw=lw * K,
            ls=ls,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            dash_capstyle="butt" if CANVA else "round",
            zorder=z,
        )

    DOTS = (0, (1.0, 1.3)) if CANVA else (0, (0.01, 2.0))  # zero-length round dots may not survive an import
    DASH = (0, (2.2, 1.3))
    GEN = dict(ls=DASH, ec=BLUE, lw=0.8)  # border of a generated frame

    def img(name, x, y, w, h, ls="-", ec=INK, lw=0.6, r=1.2, z=2.0):
        """Frame centre-cropped to w:h. The round corners are in the image's alpha, so there is no clipping
        path."""
        im = Image.open(FR / name).convert("RGB")
        iw, ih = im.size
        if iw / ih > w / h:
            nw = round(ih * w / h)
            im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = round(iw * h / w)
            im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        im = im.resize((round(w * PX), round(h * PX)), Image.LANCZOS)
        mask = Image.new("L", (im.width * 4, im.height * 4), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, mask.width - 1, mask.height - 1), radius=r * PX * 4, fill=255
        )
        im.putalpha(mask.resize(im.size, Image.LANCZOS))
        ax.imshow(np.asarray(im), extent=(x, x + w, y + h, y), aspect="auto", interpolation="none", zorder=z)
        box(x, y, w, h, "none", ec, lw=lw, r=r, z=z + 0.2, ls=ls)

    def badge(cx, cy, ok, r=3.0, z=7.0):
        ax.add_patch(Circle((cx, cy), r, fc=GOOD if ok else BAD, ec="white", lw=0.6 * K, zorder=z))
        k = r / 3.0
        if ok:
            ax.plot(
                [cx - 1.5 * k, cx - 0.45 * k, cx + 1.5 * k],
                [cy + 0.1 * k, cy + 1.15 * k, cy - 1.15 * k],
                color="white",
                lw=0.9 * K,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=z + 0.1,
            )
        else:
            for s in (1, -1):
                ax.plot(
                    [cx - 1.15 * k, cx + 1.15 * k],
                    [cy - s * 1.15 * k, cy + s * 1.15 * k],
                    color="white",
                    lw=0.9 * K,
                    solid_capstyle="round",
                    zorder=z + 0.1,
                )

    def chip(cx, cy, s, fc, ec, w, h=8.0, size=T_MATH, color=INK, z=4.0):
        box(cx - w / 2, cy - h / 2, w, h, fc, ec, lw=0.7, r=2.0, z=z)
        if s:
            text(cx, cy + 0.2, s, size=size, color=color, z=z + 0.5)

    def panel(x, y, w, h, letter, title):
        box(x, y, w, h, PANEL_F, PANEL_E, lw=0.6, r=3.0, z=0.5)
        box(x + 3.5, y + 1.7, 7.2, 7.2, INK, INK, lw=0, r=1.6, z=1.0)
        text(x + 7.1, y + 5.2, letter, size=5.8, color="white", weight="bold")
        text(x + 13.0, y + 5.3, title, size=T_TITLE, ha="left", weight="bold")

    # ------------------------------------------------------------------ (a) evaluation pipeline
    panel(0, 0, W, HA, "a", "Evaluation pipeline")
    PAD = 4.0
    FW = 37.0
    FH = FW * 9 / 16
    OP_X, OP_W = PAD + FW + 5.0, 37.0  # operator column
    ST_X, FG = OP_X + OP_W + 5.0, 1.5  # strips
    ST_R = ST_X + 2 * FW + FG
    BX_X, BX_W = 192.0, W - PAD - 192.0  # score boxes
    LAB_X = (ST_R + BX_X) / 2
    Y_P, RG = 12.5, 4.4
    Y_R, Y_B = Y_P + FH + RG, Y_P + 2 * (FH + RG)
    cP, cR, cB = Y_P + FH / 2, Y_R + FH / 2, Y_B + FH / 2
    JX = PAD + FW + 2.5

    # input frame and the three ways forward
    img("drive_real_t00.jpg", PAD, Y_R, FW, FH)
    text(PAD + FW / 2, Y_R + FH + 4.2, r"initial frame $\mathbf{x}_0$")
    LEGEND = [
        ("white", BLUE, DASH, 0.8, "generated"),
        ("white", INK, "-", 0.6, "real"),
        (OURS_F, OURS, "-", 0.8, "our metric"),
    ]
    for k, (fc_, ec_, ls_, lw_, word) in enumerate(LEGEND):  # used in all three panels
        ly_ = Y_B + 7.6 + 6.3 * k
        box(PAD + 0.5, ly_ - 2.2, 8.0, 4.4, fc_, ec_, lw=lw_, r=0.9, z=2.0, ls=ls_)
        text(PAD + 11.0, ly_ + 0.1, word, size=T_SMALL, color=INK2, ha="left")
    arrow([(PAD + FW, cR), (JX, cR), (JX, cP), (OP_X, cP)])
    arrow([(JX, cR), (JX, cB), (OP_X, cB)])
    arrow([(JX, cR), (ST_X, cR)], ls=DASH)
    text(OP_X + OP_W / 2, cR - 3.6, "recorded", size=T_SMALL, color=INK2, style="italic")

    CO = 0.9  # stacked cards: several world models
    for k in (2, 1):
        box(
            OP_X + CO * k,
            Y_P + CO * k,
            OP_W - 2 * CO,
            FH - 2 * CO,
            BLUE_F,
            BLUE,
            lw=0.6,
            r=2.0,
            z=1.0 + 0.1 * (2 - k),
        )
    box(OP_X, Y_P, OP_W - 2 * CO, FH - 2 * CO, BLUE_F, BLUE, lw=0.7, r=2.0, z=1.3)
    mcx, mcy = OP_X + (OP_W - 2 * CO) / 2, Y_P + (FH - 2 * CO) / 2
    text(mcx, mcy - 4.2, "World model", size=5.4, weight="bold")
    text(mcx, mcy + 3.7, r"$f^{\,v}_{\theta}(\mathbf{x}_0, \mathbf{C})$", size=T_MATH)
    arrow([(OP_X + OP_W, cP), (ST_X, cP)])
    box(OP_X, cB - 6.0, OP_W, 12.0, GREY_F, GREY_E, lw=0.6, r=2.0, z=1.3)
    text(OP_X + OP_W / 2, cB + 0.2, r"repeat $\mathbf{x}_0$")
    arrow([(OP_X + OP_W, cB), (ST_X, cB)])

    # three futures, aligned in time
    ROWS = [
        (Y_P, ["drive_vista_t12.jpg", "drive_vista_t24.jpg"], GEN, r"$\hat{\mathbf{V}}$", "prediction"),
        (Y_R, ["drive_real_t12.jpg", "drive_real_t24.jpg"], dict(), r"$\mathbf{V}$", "reference"),
        (
            Y_B,
            ["drive_real_t00.jpg", "drive_real_t00.jpg"],
            dict(ec=GREY_E, lw=0.8),
            r"$\bar{\mathbf{V}}$",
            "baseline",
        ),
    ]
    for y, files, border, sym, word in ROWS:
        for j, f in enumerate(files):
            img(f, ST_X + j * (FW + FG), y, FW, FH, **border)
        text(LAB_X, y + FH / 2 - 4.9, sym, size=7.0)
        text(LAB_X, y + FH / 2 + 4.5, word, size=T_SMALL, color=INK2)
    for j, s in enumerate(["1.2 s", "2.4 s"]):
        text(ST_X + j * (FW + FG) + FW / 2, Y_B + FH + 4.1, s, size=T_SMALL, color=INK2)

    # closed loop: the last predicted frame becomes the next input
    LX = ST_X + FW + FG + FW / 2
    arrow([(LX, Y_P), (LX, 9.0), (PAD + FW / 2, 9.0), (PAD + FW / 2, Y_R)], ls=DOTS, lw=0.9)
    text(
        LX + 4.0,
        5.2,
        r"closed loop  $\hat{\mathbf{x}}_T \rightarrow \mathbf{x}_0$",
        size=T_SMALL,
        color=INK2,
        ha="right",
    )

    # scores and persistence skill
    BH = 12.0
    SK_X = BX_X + 8.0
    box(BX_X, cP - BH / 2, BX_W, BH, BOX_F, BOX_E, lw=0.6, r=2.0, z=1.3)
    text(BX_X + BX_W / 2, cP + 0.2, r"$m(\hat{\mathbf{V}},\mathbf{V})$", size=T_MATH)
    text(BX_X + BX_W / 2, cP - BH / 2 - 4.0, "measure", size=T_SMALL, color=INK2)
    box(BX_X, cB - BH / 2, BX_W, BH, BOX_F, BOX_E, lw=0.6, r=2.0, z=1.3)
    text(BX_X + BX_W / 2, cB + 0.2, r"$m(\bar{\mathbf{V}},\mathbf{V})$", size=T_MATH)
    box(SK_X, cR - 8.5, W - PAD - SK_X, 17.0, OURS_F, OURS, lw=0.9, r=2.0, z=1.3)
    skx = (SK_X + W - PAD) / 2
    text(skx, cR - 3.9, "persistence", size=T_SMALL)
    text(skx, cR + 3.5, r"skill $S_m$", size=T_LAB + 0.3, weight="bold")
    arrow([(ST_R, cP), (BX_X, cP)])
    arrow([(ST_R, cB), (BX_X, cB)])
    BUS = BX_X + 4.0
    arrow([(ST_R, cR), (BUS, cR), (BUS, cP + BH / 2)])
    arrow([(BUS, cR), (BUS, cB - BH / 2)])
    arrow([(skx, cP + BH / 2), (skx, cR - 8.5)])
    arrow([(skx, cB - BH / 2), (skx, cR + 8.5)])
    text(
        W - PAD,
        Y_B + FH + 4.1,
        r"$S_m<0$: worse than a still frame",
        size=T_SMALL,
        color=INK2,
        ha="right",
        style="italic",
    )

    # ------------------------------------------------------------------ (b) rule violation
    YB = HA + G
    XR = 0.0
    panel(XR, YB, WR, HB, "b", "Rule violation")
    SQ = 26.0
    zx, nx = XR + PAD, XR + PAD + SQ + 9.0
    cx = nx + SQ + 3.5
    sy = YB + 12.0
    img("ithor_z0.png", zx, sy, SQ, SQ)
    img("ithor_ncwm.png", nx, sy, SQ, SQ, **GEN)
    img("ithor_cwm.png", cx, sy, SQ, SQ, **GEN)
    arrow([(zx + SQ, sy + SQ / 2), (nx, sy + SQ / 2)])
    text(zx + SQ + 4.0, sy + SQ / 2 - 4.4, r"$\mathbf{c}_t$", size=T_MATH)
    for x0_, col in ((nx, BAD), (cx, GOOD)):  # the cabinet door, with a white halo to stand off the wood
        for ec_, lw_ in (("white", 1.7), (col, 1.0)):
            ax.add_patch(
                Rectangle(
                    (x0_ + 1.2, sy + 1.2), SQ * 0.42, SQ * 0.42, fc="none", ec=ec_, lw=lw_ * K, zorder=3
                )
            )
    badge(nx + SQ - 2.4, sy + 2.4, False, r=2.8)
    badge(cx + SQ - 2.4, sy + 2.4, True, r=2.8)
    text(zx + SQ / 2, sy + SQ + 4.0, r"state $\mathbf{z}_t$")
    text(nx + SQ / 2, sy + SQ + 4.0, "non-causal")
    text(cx + SQ / 2, sy + SQ + 4.0, "causal")
    ly = sy + SQ + 12.0
    text(zx, ly, r"action $\mathbf{c}_t$: open the cabinet", size=T_SMALL, ha="left")
    text(zx, ly + 6.8, r"rule $r$: the cabinet must be open", size=T_SMALL, ha="left")
    box(zx, ly + 12.6, 18.5, 8.8, OURS_F, OURS, lw=0.9, r=2.0, z=1.3)
    text(zx + 9.25, ly + 17.1, r"$\mathcal{M}_{RV}$", size=T_MATH)
    text(zx + 20.5, ly + 17.1, "= violated / applicable rules", size=T_SMALL, ha="left")

    # ------------------------------------------------------------------ (c) mitigation
    XM = WR + G
    panel(XM, YB, WM, HB, "c", "Mitigation")
    text(XM + WM - 4.0, YB + 5.4, "model stays frozen", size=T_SMALL, color=INK2, ha="right", style="italic")
    SW = 31.0
    SH = SW * 704 / 1280
    r1, RGB_ = YB + 12.0, 3.4
    rows = [r1, r1 + SH + RGB_, r1 + 2 * (SH + RGB_)]
    c1, c2, c3 = [r + SH / 2 for r in rows]
    PX_ = XM + 72.5  # predictions
    IX, IW = XM + PAD, 25.0  # input frame, about the size of the real one
    IH = IW * 704 / 1280
    CW = 11.5  # chips
    J1 = IX + IW + 1.8  # the clean branch leaves here
    DX = J1 + 1.5 + CW / 2  # + delta
    J2 = DX + CW / 2 + 2.0  # the attacked input goes on to the model and to D_phi
    DPX = J2 + 2.5 + CW / 2  # D_phi
    LBX = (J2 + PX_) / 2  # the branch labels
    img("surg_input_clean.jpg", IX, c2 - IH / 2, IW, IH)
    text(IX + IW / 2, c2 + IH / 2 + 4.2, r"input $\mathbf{x}_0$")
    arrow([(IX + IW, c2), (J1, c2), (J1, c1), (PX_, c1)])
    arrow([(J1, c2), (PX_, c2)])
    arrow([(J2, c2), (J2, c3), (PX_, c3)])
    text(LBX, c1 - 3.6, "clean", size=T_SMALL, color=INK2, style="italic")
    text(LBX, c2 - 3.6, "attacked", size=T_SMALL, color=INK2, style="italic")
    text(DPX, c3 + 8.0, "denoising", size=T_SMALL, color=INK2, style="italic")
    chip(DX, c2, "", BAD_F, BAD, CW)  # + and a bold delta, as in the paper
    text(DX - 2.3, c2 + 0.2, r"$+$", size=T_MATH, z=4.5)
    text(DX + 2.6, c2 + 0.2, r"$\delta$", size=T_MATH, z=4.5, heavy=True)
    text(J2 + 6.0, c2 + 5.0, r"$\tilde{\mathbf{x}}_0$", size=T_MATH)
    chip(DPX, c3, r"$D_\phi$", GOOD_F, GOOD, CW)
    img("surg_clean_t46.jpg", PX_, rows[0], SW, SH, **GEN)
    img("surg_pgd8_t46.jpg", PX_, rows[1], SW, SH, ls=DASH, ec=BAD, lw=1.0)
    img("surg_pgd8_cdapt_t46.jpg", PX_, rows[2], SW, SH, ls=DASH, ec=GOOD, lw=1.0)
    badge(PX_ + SW - 1.6, rows[1] + 0.4, False)
    badge(PX_ + SW - 1.6, rows[2] + 0.4, True)
    VW = 23.0
    VH = VW * 704 / 1280
    VX = XM + WM - PAD - VW
    CXL = PX_ + SW + (VX - PX_ - SW) / 2
    ax.plot([CXL, CXL], [c1, c3], color=INK, lw=0.7 * K, zorder=3)
    for c in (c1, c2, c3):
        ax.plot([PX_ + SW, CXL], [c, c], color=INK, lw=0.7 * K, zorder=3)
    ax.plot([CXL, VX], [c2, c2], color=INK, lw=0.7 * K, zorder=3)
    img("surg_real_t46.jpg", VX, c2 - VH / 2, VW, VH)
    text(VX + VW / 2, c2 - VH / 2 - 4.2, r"score $m$", size=T_SMALL, color=INK2)
    text(VX + VW / 2, c2 + VH / 2 + 4.2, r"real $\mathbf{V}$")

    for a in ax.get_children():  # nothing is clipped, so the PDF has no clipping paths
        a.set_clip_on(False)
    if CANVA:
        fig.savefig(out / "fig3_pipeline_canva.pdf", transparent=True)
        print("->", out / "fig3_pipeline_canva.pdf", f"{W * K:.1f} x {H * K:.1f} pt")
    else:
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / f"fig3_pipeline.{ext}", dpi=72 * PX)
        print("->", out / "fig3_pipeline.pdf", f"{W:.0f} x {H:.0f} pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--frames", type=Path, default=None, help="frame folder (default: $SURGWM_RUNS/paper/frames/fig3)"
    )
    ap.add_argument(
        "--canva", action="store_true", help="write fig3_pipeline_canva.pdf for importing into Canva"
    )
    add_out(ap, "figures")
    args = ap.parse_args()
    frames = args.frames if args.frames is not None else paths.runs("paper", "frames", "fig3")
    draw(frames, out_dir(args.out, "figures"), canva=args.canva)


if __name__ == "__main__":
    main()
