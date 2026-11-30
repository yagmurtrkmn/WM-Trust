"""Privacy block of the overview figure: a Vista prediction next to its closest training frame, for a clip
Vista was trained on and one it never saw. Both look alike and both score far above the 0.5 copy threshold of earlier
work, because the closest frame is the same street on another drive. Message: looking like training data is
not the same as copying it.

Frames from privacy_block_frames.py: Vista frame 24 (2.4 s, seed 0) and its closest training frame by SSCD,
own recording excluded. Scores in privacy_block/frames.json.
Drawn at print size (about 150 x 64 pt) to be placed into the overview figure, where the question bubble is
added. Needs matplotlib and PIL only. Writes OUT_ROOT/privacy/figures/privacy_block.{pdf,png}."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from wmtrust import paths  # noqa: E402

HERE = paths.get("OUT_ROOT", "privacy", "figures")
FR = HERE / "privacy_block"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["IBM Plex Sans", "Helvetica", "Arial"],
                     "pdf.fonttype": 42})
meta = json.load(open(FR / "frames.json"))
ROWS = [("m0052", "trained on"), ("n0189", "never seen")]

# layout in pt
LAB_W, IMG_W, GAP_AB, GAP_BC, SC_W = 9.0, 50.0, 9.0, 3.0, 20.0
IMG_H, HEAD_H, ROW_GAP = IMG_W * 9 / 16, 10.0, 3.0
W = LAB_W + 2 * IMG_W + GAP_AB + GAP_BC + SC_W
H = HEAD_H + 2 * IMG_H + ROW_GAP
XA, XB = LAB_W, LAB_W + IMG_W + GAP_AB
XC = XB + IMG_W + GAP_BC
HEAD_FS, LAB_FS, SC_FS = 5.4, 5.0, 7.0

fig = plt.figure(figsize=(W / 72, H / 72))


def ax_at(x, y, w, h):                       # pt from top-left
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.set_axis_off()
    return a


def text(x, y, s, **kw):
    fig.text(x / W, 1 - y / H, s, **kw)


def frame(x, y, path, dashed):
    a = ax_at(x, y, IMG_W, IMG_H)
    im = Image.open(path).convert("RGB").resize((640, 360), Image.LANCZOS)
    a.imshow(im, aspect="auto", interpolation="lanczos")
    a.add_patch(Rectangle((0, 0), 1, 1, transform=a.transAxes, fill=False, lw=0.9, ec="#111111",
                          ls=(0, (2.5, 1.5)) if dashed else "-", clip_on=False))


text(XA + IMG_W / 2, HEAD_H / 2, "Vista prediction (2.4 s)", ha="center", va="center", fontsize=HEAD_FS,
     fontweight="bold")
text(XB + IMG_W / 2, HEAD_H / 2, "Closest training frame", ha="center", va="center", fontsize=HEAD_FS,
     fontweight="bold")
text(XC + SC_W / 2, HEAD_H / 2, "SSCD", ha="center", va="center", fontsize=HEAD_FS, fontweight="bold")
for i, (cid, lab) in enumerate(ROWS):
    y = HEAD_H + i * (IMG_H + ROW_GAP)
    text(LAB_W / 2, y + IMG_H / 2, lab, ha="center", va="center", rotation=90, fontsize=LAB_FS, fontweight="bold")
    frame(XA, y, FR / f"{cid}_vista.png", dashed=True)
    frame(XB, y, FR / f"{cid}_train.png", dashed=False)
    text(XA + IMG_W + GAP_AB / 2, y + IMG_H / 2, "≈", ha="center", va="center", fontsize=8)
    text(XC + SC_W / 2, y + IMG_H / 2, f"{meta[cid]['sim']:.2f}", ha="center", va="center", fontsize=SC_FS,
         fontweight="bold")
    print(cid, lab, round(meta[cid]["sim"], 3), meta[cid]["nearest"].split("/")[-1])

fig.savefig(HERE / "privacy_block.pdf", transparent=True)
fig.savefig(HERE / "privacy_block.png", dpi=800, transparent=True)
print("->", HERE / "privacy_block.{pdf,png}", f"{W:.0f} x {H:.0f} pt")
