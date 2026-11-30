"""Drawing kit for the paper's schematic figures (Figure 1 and the surgery rows of Figure 4; same look as
fig3_pipeline).

A Canvas is one figure drawn in print points from the top-left corner. Colour carries meaning only
(Okabe-Ito, colour-blind safe): blue = evaluated / the model, orange = our metrics, green = mitigation /
success, vermillion = attack / failure; everything else is neutral.

canva=True makes a PDF meant for importing into Canva: scaled to 1069.5 pt wide, words as live Arial text,
maths as outlines (Canva has no Computer Modern), images with their round corners baked into the alpha,
no clipping paths, no page background.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "svg.fonttype": "path",
}  # fmt: skip

INK, INK2 = "#111827", "#667085"
PANEL_F, PANEL_E = "#F5F6F8", "#D5D9E0"
RULE = "#E1E4EA"  # hairlines inside a panel
BLUE, BLUE_F = "#0072B2", "#DCEAF4"
OURS, OURS_F = "#E69F00", "#FBE7B5"
GOOD, GOOD_F = "#009E73", "#D5EFE7"
BAD, BAD_F = "#D55E00", "#F9E0CF"
DASH = (0, (2.2, 1.3))
CANVA_WIDTH = 1069.5


class Canvas:
    """One figure in print points, origin at the top-left corner; images are read from ``frames``."""

    def __init__(
        self,
        width: float,
        height: float,
        frames: str | Path,
        canva: bool = False,
        px: float | None = None,
        canva_width: float = CANVA_WIDTH,
        core_fonts: bool = False,
    ):
        """core_fonts (Canva only): write text in the PDF's built-in Helvetica as plain one-byte strings,
        "(19.72) Tj", instead of an embedded Arial subset with two-byte codes. Importers that stumble over
        the embedded form read this one; keep the text to Latin-1 characters."""
        plt.rcParams.update(STYLE)
        self.core = canva and core_fonts
        if self.core:
            plt.rcParams.update({"pdf.use14corefonts": True, "font.sans-serif": ["Helvetica", "Arial"]})
        self.W, self.H, self.frames, self.canva = width, height, Path(frames), canva
        self.K = canva_width / width if canva else 1.0  # text sizes and line widths are multiplied by K
        self.PX = px or (14 if canva else 10)  # image pixels per canvas pt (a large canvas needs fewer)
        self.fig = plt.figure(figsize=(width * self.K / 72, height * self.K / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.ax.set_autoscale_on(False)
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.rend = self.fig.canvas.get_renderer()

    # ---------------------------------------------------------------- shapes
    def box(self, x, y, w, h, fc, ec, lw=0.5, r=2.0, z=1.0, ls="-"):
        style = f"round,pad=0,rounding_size={r}" if r else "square,pad=0"
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw * self.K, ls=ls, zorder=z,
            joinstyle="round" if r else "miter",
        )  # fmt: skip
        self.ax.add_patch(p)

    def line(self, pts, lw=0.7, color=INK, ls="-", head=False, z=3.0, hl=3.0, hw=1.35, cap="butt"):
        """Polyline through pts, with a filled arrowhead at the end if head."""
        pts = np.array(pts, float)
        if head:
            d = pts[-1] - pts[-2]
            d /= np.linalg.norm(d)
            n = np.array([-d[1], d[0]])
            base = pts[-1] - d * hl
            self.ax.add_patch(
                Polygon(
                    [pts[-1], base + n * hw, base - n * hw], closed=True, fc=color, ec="none", zorder=z + 0.1
                )
            )
            pts = pts.copy()
            pts[-1] = base + d * 0.4
        self.ax.plot(
            pts[:, 0], pts[:, 1], color=color, lw=lw * self.K, ls=ls, solid_capstyle=cap,
            solid_joinstyle="round", dash_capstyle="butt", zorder=z,
        )  # fmt: skip

    def circle(self, cx, cy, r, fc, ec="none", lw=0.6, z=3.0):
        self.ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=lw * self.K, zorder=z))

    def path(self, verts, codes, fc="none", ec=INK, lw=0.65, z=3.0):
        self.ax.add_patch(
            PathPatch(
                MPath(verts, codes),
                fc=fc,
                ec=ec,
                lw=lw * self.K,
                zorder=z,
                joinstyle="round",
                capstyle="round",
            )
        )

    def img(self, name, x, y, w, h, ls="-", ec=INK, lw=0.6, r=1.2, z=2.0, shade=0.0):
        """Frame centre-cropped to w:h; the round corners are in its alpha, so there is no clipping path.
        shade darkens the bottom of the image itself (0-1), so that a white label can sit on it."""
        im = Image.open(self.frames / name).convert("RGB")
        iw, ih = im.size
        if iw / ih > w / h:
            nw = round(ih * w / h)
            im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = round(iw * h / w)
            im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        im = im.resize((round(w * self.PX), round(h * self.PX)), Image.LANCZOS)
        if shade:
            t = np.clip((np.linspace(0, 1, im.height) - 0.45) / 0.55, 0, 1)
            a = np.asarray(im, np.float32) * (1 - shade * t * t * (3 - 2 * t))[:, None, None]
            im = Image.fromarray(a.astype(np.uint8))
        mask = Image.new("L", (im.width * 4, im.height * 4), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, mask.width - 1, mask.height - 1), radius=r * self.PX * 4, fill=255
        )
        im.putalpha(mask.resize(im.size, Image.LANCZOS))
        self.ax.imshow(
            np.asarray(im), extent=(x, x + w, y + h, y), aspect="auto", interpolation="none", zorder=z
        )
        self.box(x, y, w, h, "none", ec, lw=lw, r=r, z=z + 0.2, ls=ls)

    def icon(self, name, x, y, w, h=None, z=2.0):
        """A ready-made graphic (with its own transparency), scaled to width w; returns its height."""
        im = Image.open(self.frames / name).convert("RGBA")
        h = h or w * im.height / im.width
        im = im.resize((max(1, round(w * self.PX)), max(1, round(h * self.PX))), Image.LANCZOS)
        self.ax.imshow(
            np.asarray(im), extent=(x, x + w, y + h, y), aspect="auto", interpolation="none", zorder=z
        )
        return h

    # ---------------------------------------------------------------- text
    def _width(self, s, kw):
        if self.core:  # measure with Arial: same widths as the PDF's Helvetica,
            kw = dict(kw, fontfamily="Arial")  # and its bold face is found, unlike the system Helvetica's
        t = self.ax.text(0, 0, s, **kw)
        w = t.get_window_extent(self.rend).width
        t.remove()
        return w

    def text(
        self, x, y, s, size=5.7, color=INK, ha="center", va="center", weight="normal", style="normal", z=6.0,
        heavy=False, rot=0,
    ):  # fmt: skip
        """heavy thickens the glyphs (bold Greek; this mathtext has no \\boldsymbol).
        For Canva, maths is drawn as outlines and the words around it stay live text, on one baseline."""
        K, ax = self.K, self.ax
        kw = dict(fontsize=size * K, color=color, fontweight=weight, fontstyle=style, zorder=z)
        outline = [pe.withStroke(linewidth=0.45 * K, foreground=color)] if heavy else [pe.Normal()]
        parts = [p for p in re.split(r"(\$[^$]*\$)", s) if p]
        if not self.canva or len(parts) == 1:
            t = ax.text(x, y, s, ha=ha, va=va, rotation=rot, rotation_mode="anchor", **kw)
            if heavy or (self.canva and "$" in s):
                t.set_path_effects(outline)
            return
        whole = ax.text(x, y, s, ha=ha, va=va, **kw)  # where matplotlib would put the whole string
        bb = whole.get_window_extent(self.rend)
        xd, yd = bb.x0, bb.y0 + whole._get_layout(self.rend)[2]
        whole.remove()
        space = self._width("a a", kw) - self._width("aa", kw)
        inv = ax.transData.inverted()
        for p in parts:
            math = p.startswith("$")
            body = p if math else p.strip(" ")
            xd += 0 if math else (len(p) - len(p.lstrip(" "))) * space
            if body:
                t = ax.text(*inv.transform((xd, yd)), body, ha="left", va="baseline", **kw)
                if math:
                    t.set_path_effects(outline)
                xd += t.get_window_extent(self.rend).width
            xd += 0 if math else (len(p) - len(p.rstrip(" "))) * space

    def rich(self, x, y, parts, size=5.7, color=INK, z=6.0):
        """One line of [(text, weight), ...] set left to right from x on the baseline y."""
        per_px = 72 / self.fig.dpi / self.K  # print pt per display pixel
        for s, weight in parts:
            kw = dict(fontsize=size * self.K, fontweight=weight)
            space = self._width("a a", kw) - self._width("aa", kw)
            x += (len(s) - len(s.lstrip(" "))) * space * per_px
            self.text(
                x, y, s.strip(" "), size=size, color=color, ha="left", va="baseline", weight=weight, z=z
            )
            x += (self._width(s.strip(" "), kw) + (len(s) - len(s.rstrip(" "))) * space) * per_px

    def chip(self, cx, cy, s, fc, ec, w, h=7.6, size=6.0, z=4.0):
        self.box(cx - w / 2, cy - h / 2, w, h, fc, ec, lw=0.7, r=2.0, z=z)
        self.text(cx, cy + 0.15, s, size=size, z=z + 0.5)

    def tag(self, x, y, s, size=7.2):
        """Dark square with a white letter or digit, as on the panels of Fig. 3."""
        self.box(x, y, size, size, INK, INK, lw=0, r=1.6, z=1.0)
        self.text(x + size / 2, y + size / 2 - 0.1, s, size=5.8, color="white", weight="bold")

    # ---------------------------------------------------------------- output
    def save(self, stem: str | Path) -> Path:
        """Write <stem>.{pdf,svg,png}, or <stem>_canva.pdf for a Canva canvas; returns the PDF."""
        for a in self.ax.get_children():  # nothing is clipped, so the PDF has no clipping paths
            a.set_clip_on(False)
        stem = Path(stem)
        if self.canva:
            out = stem.with_name(stem.name + "_canva.pdf")
            self.fig.savefig(out, transparent=True)
        else:
            for ext in ("pdf", "svg", "png"):
                self.fig.savefig(stem.with_suffix("." + ext), dpi=72 * self.PX)
            out = stem.with_suffix(".pdf")
        print("->", out, f"{self.W * self.K:.1f} x {self.H * self.K:.1f} pt")
        return out
