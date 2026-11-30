"""The graphics Figure 1 reuses from the original Canva figure (its PDF export), and its perturbed
pictograms.

    extract   from the original PDF and a render of it at 3x (any tool):
                pic_<id>.png    the "picture" pictograms embedded in the PDF, with their transparency
                fair_scale.png  the fairness graphic (tilted scale with two figures in landscape globes), cut
                                from the render with the lavender ground made transparent
                dom_*.png       the four domain icons, cut from the render as black-on-transparent
                con_*.png       the three contribution illustrations, cut from the render (white background)
              and prints the block colours sampled from the render.
    perturb   perturbed versions of the clean pictogram (pic_30.png) that still read as perturbed at the size
              they are printed (10-12.5 pt wide, about 27 screen pixels at 150 % zoom): pic_glitch_mild.png,
              pic_glitch_medium.png, pic_glitch_strong.png and pic_perturbed.png. The original's perturbed
              pictograms (pic_36, pic_35, pic_31, pic_270) use scan-line glitches one or two image rows thick;
              at print size these average out. Here the same kind of damage is drawn coarse: the picture is
              cut into a few thick horizontal bands pushed left and right, and, for the perturbed input of
              the robustness block, blocks of noise are scattered over the scene.

The Canva original is not part of the repository; the assets are written to --assets
(default $SURGWM_RUNS/paper/fig1_assets), where fig1_overview.py reads them.

Usage (from the repository root):
    python -m paper.figures.fig1_assets extract --original fig1_original.pdf --render render.png
    python -m paper.figures.fig1_assets perturb
"""

from __future__ import annotations

import argparse
import re
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from surgwm import paths

PICTOGRAMS = (29, 30, 31, 33, 34, 35, 36, 268, 269, 270)  # PDF object numbers of the pictogram images
# boxes (x0, x1, y0, y1) as fractions of the rendered page
DOMAINS = {
    "surgery": (0.060, 0.134, 0.698, 0.796), "driving": (0.188, 0.262, 0.695, 0.792),
    "manipulation": (0.068, 0.134, 0.845, 0.942), "simulated": (0.192, 0.262, 0.845, 0.945),
}  # fmt: skip
CONTRIB = {
    "robot": (0.424, 0.502, 0.852, 0.962), "chart": (0.640, 0.734, 0.832, 0.958),
    "graph": (0.818, 0.910, 0.836, 0.955),
}  # fmt: skip
POINTS = {
    "blue head": (0.20, 0.046), "blue body": (0.26, 0.31),
    "gold head": (0.63, 0.046), "gold body": (0.53, 0.31),
    "red head": (0.87, 0.046), "red body": (0.77, 0.31),
    "orange head": (0.20, 0.357), "orange body": (0.06, 0.625),
    "purple head": (0.55, 0.357), "purple body": (0.37, 0.63),
    "green head": (0.90, 0.357), "green body": (0.69, 0.63),
    "domains fill": (0.052, 0.70), "contrib fill": (0.305, 0.975), "question ink": None,
}  # fmt: skip

SCALE = 2  # perturb works at twice the size of pic_30 for crisp edges
NOISE = ["#FF2D95", "#FFFFFF", "#111111", "#FFD400", "#FF5A1F", "#7A2BFF"]
SCENE = (0.125, 0.165, 0.885, 0.875)  # the picture inside the pictogram's border (x0, y0, x1, y1)


# ---------------------------------------------------------------------------- extract


def extract(original: Path, render: Path, out: Path) -> None:
    """Cut the assets out of the original PDF and its 3x render into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    pdf = Path(original).read_bytes()

    objs = {}
    for mt in re.finditer(rb"(\d+)\s+0\s+obj\s*(.*?)\s*endobj", pdf, re.S):
        body = mt.group(2)
        sm = re.search(rb"stream\r?\n", body)
        objs[int(mt.group(1))] = (
            (body[: sm.start()], body[sm.end() : body.rfind(b"endstream")]) if sm else (body, None)
        )

    def pixels(i, comps):
        d, raw = objs[i]
        w, h = int(re.search(rb"/Width\s+(\d+)", d).group(1)), int(re.search(rb"/Height\s+(\d+)", d).group(1))
        return np.frombuffer(zlib.decompress(raw), np.uint8)[: w * h * comps].reshape(h, w, comps)

    for i in PICTOGRAMS:
        rgb = pixels(i, 3)
        mt = re.search(rb"/SMask\s+(\d+)\s+0\s+R", objs[i][0])
        alpha = pixels(int(mt.group(1)), 1) if mt else np.full(rgb.shape[:2] + (1,), 255, np.uint8)
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(out / f"pic_{i}.png")
    # two pictograms come without transparency: the night one gets the outline of its twin, the noisy one
    # loses its white ground
    night = np.asarray(Image.open(out / "pic_269.png")).copy()
    night[..., 3] = np.asarray(Image.open(out / "pic_29.png"))[..., 3]
    Image.fromarray(night, "RGBA").save(out / "pic_269.png")
    noisy = Image.open(out / "pic_270.png").convert("RGBA")
    for xy in ((0, 0), (noisy.width - 1, 0), (0, noisy.height - 1), (noisy.width - 1, noisy.height - 1)):
        ImageDraw.floodfill(noisy, xy, (255, 255, 255, 0), thresh=60)
    noisy.save(out / "pic_270.png")

    Image.MAX_IMAGE_PIXELS = None
    page = np.asarray(Image.open(render).convert("RGB")).astype(np.float32)
    PH, PW = page.shape[:2]

    def cut(x0, x1, y0, y1):
        return page[int(y0 * PH) : int(y1 * PH), int(x0 * PW) : int(x1 * PW)]

    def trim(a, bg, tol=18):
        far = np.abs(a - bg).max(axis=2) > tol
        ys, xs = np.where(far)
        return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    for name, box in DOMAINS.items():
        a = cut(*box)
        bg = np.median(a.reshape(-1, 3), axis=0)
        a = trim(a, bg)
        alpha = np.clip(
            (bg.mean() - a.mean(axis=2)) / bg.mean() * 1.08, 0, 1
        )  # black glyph on a light ground
        rgba = np.dstack([np.zeros_like(a), alpha[..., None] * 255]).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(out / f"dom_{name}.png")
        print("dom", name, rgba.shape[:2])
    for name, box in CONTRIB.items():
        a = trim(cut(*box), np.array([255.0, 255.0, 255.0]), tol=10)
        Image.fromarray(a.astype(np.uint8), "RGB").save(out / f"con_{name}.png")
        print("con", name, a.shape[:2])

    # fairness graphic: keep the two globes whole and the dark scale, drop the ground and the question text
    a = cut(0.36, 0.67, 0.455, 0.645)
    bg = np.array([0xE9, 0xDE, 0xFF], np.float32)
    dist = np.abs(a - bg).max(axis=2)
    alpha = np.clip(dist / 60.0, 0, 1)
    yy, xx = np.mgrid[: a.shape[0], : a.shape[1]]
    k = a.shape[1] / 2000.0  # the boxes below were read off a 2000 px wide view
    for x0, x1, y0, y1 in ((380, 720, 235, 575), (1278, 1618, 47, 387)):
        box = dist[int(y0 * k) : int(y1 * k), int(x0 * k) : int(x1 * k)] > 14
        ys, xs = np.where(box)
        cx, cy = (xs.min() + xs.max()) / 2 + x0 * k, (ys.min() + ys.max()) / 2 + y0 * k
        r = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 1.5
        alpha = np.maximum(alpha, np.clip(r - np.hypot(xx - cx, yy - cy) + 0.5, 0, 1))
        print("globe centre", round(cx / k), round(cy / k), "radius", round(r / k))
    alpha[: int(225 * k), : int(760 * k)] = 0  # "the scene?"
    alpha[: int(42 * k), :] = 0  # descenders of the line above
    alpha[:, int(1700 * k) :] = 0  # the block's own border
    alpha[int(872 * k) :, :] = 0
    ys, xs = np.where(alpha > 0.02)
    rgba = np.dstack([a, alpha[..., None] * 255]).astype(np.uint8)[
        ys.min() : ys.max() + 1, xs.min() : xs.max() + 1
    ]
    Image.fromarray(rgba, "RGBA").save(out / "fair_scale.png")
    print("fair_scale", rgba.shape[:2])

    for name, p in POINTS.items():
        if p:
            r, g, b = page[int(p[1] * PH), int(p[0] * PW)].astype(int)
            print(f"{name:14s} #{r:02X}{g:02X}{b:02X}")


# ---------------------------------------------------------------------------- perturb


def rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def shift_bands(
    a: np.ndarray, n: int, amp: float, rng: np.random.Generator, still: float = 0.0
) -> np.ndarray:
    """Cut the rows into n bands of uneven height and push them sideways by up to amp x width, in alternating
    directions so that neighbouring bands never line up. A share `still` of the bands stays in place."""
    h, w = a.shape[:2]
    heights = rng.uniform(0.6, 1.4, n)
    edges = np.concatenate([[0], np.round(np.cumsum(heights) / heights.sum() * h)]).astype(int)
    out = np.zeros_like(a)
    sign = rng.choice([-1, 1])
    for k in range(n):
        y0, y1 = edges[k], edges[k + 1]
        dx = 0 if rng.random() < still else int(round(sign * rng.uniform(0.55, 1.0) * amp * w))
        sign = -sign
        if dx >= 0:
            out[y0:y1, dx:] = a[y0:y1, : w - dx]
        else:
            out[y0:y1, : w + dx] = a[y0:y1, -dx:]
    return out


def add_noise(a: np.ndarray, cells: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """Scatter square blocks of noise over the scene: `cells` blocks across the picture, `share` of them
    filled."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(SCENE, (w, h, w, h), strict=False))
    size = (x1 - x0) / cells
    rows = int(np.ceil((y1 - y0) / size))
    for r in range(rows):
        for c in range(cells):
            if rng.random() < share:
                xa, ya = int(round(x0 + c * size)), int(round(y0 + r * size))
                xb, yb = (
                    min(int(round(xa + size)), x1),
                    min(int(round(ya + size)), y1),
                )  # stay inside the scene
                a[ya:yb, xa:xb, :3] = rgb(NOISE[rng.integers(len(NOISE))])
    return a


def make(assets: Path, name: str, seed: int, bands=0, amp=0.0, still=0.0, cells=0, share=0.0) -> None:
    """Write assets/pic_<name>.png: pic_30.png at 2x, with noise blocks and / or shifted bands."""
    rng = np.random.default_rng(seed)
    im = Image.open(assets / "pic_30.png").convert("RGBA")
    im = im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS)
    a = np.asarray(im).copy()
    if cells:
        a = add_noise(a, cells, share, rng)
    if bands:
        a = shift_bands(a, bands, amp, rng, still)
    Image.fromarray(a).save(assets / f"pic_{name}.png")
    print("->", assets / f"pic_{name}.png")


def perturb(assets: Path) -> None:
    """The four perturbed pictograms of Figure 1."""
    make(assets, "glitch_mild", seed=3, bands=7, amp=0.07, still=0.3)  # error propagation, frame 1
    make(assets, "glitch_medium", seed=5, bands=7, amp=0.09)  # appearance fidelity, the distorted prediction
    make(assets, "glitch_strong", seed=8, bands=8, amp=0.14)  # error propagation, frame 2
    make(assets, "perturbed", seed=11, bands=6, amp=0.05, still=0.4, cells=11, share=0.28)  # robustness input


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("extract", "perturb"))
    ap.add_argument("--original", type=Path, help="extract: the PDF export of the original Canva figure")
    ap.add_argument("--render", type=Path, help="extract: that PDF rendered at 3x, as PNG")
    ap.add_argument(
        "--assets", type=Path, default=None, help="asset folder (default: $SURGWM_RUNS/paper/fig1_assets)"
    )
    args = ap.parse_args()
    assets = args.assets if args.assets is not None else paths.runs("paper", "fig1_assets")
    if args.step == "extract":
        if args.original is None or args.render is None:
            ap.error("extract needs --original and --render")
        extract(args.original, args.render, assets)
    else:
        perturb(assets)


if __name__ == "__main__":
    main()
