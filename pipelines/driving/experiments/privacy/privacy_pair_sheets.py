"""Candidates for the privacy block of the overview figure: clips whose closest training frame (from another
recording) scores high on SSCD, for the real held-out footage and for Vista's video. Shows that a high score means the same
street on another drive, not a copy.

Per clip, two rows:
  real   input frame | real frame 24 | closest training frame to the real clip (gsscd)
  Vista  input frame | Vista frame 24 | closest training frame to Vista's video (gsscd)
The closest frame is the one stored by score_signals.py (any frame of the clip vs the train index,
the clip's own recording excluded). Clips need Vista's video:
  python privacy_pair_sheets.py n0189 m0052
Writes OUT_ROOT/privacy/figures/pair_<clip>.jpg."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from wmtrust import paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import Frames  # noqa: E402

PRIV = paths.get("OUT_ROOT", "privacy")
OUT = PRIV / "figures"
TW, TH, LAB = 400, 225, 110
FONT = ImageFont.load_default(size=17)
clips = {c["id"]: c for c in json.load(open(PRIV / "clip_sets/clip_sets.json"))}
fr = Frames()


def tile(img):
    return img.convert("RGB").resize((TW, TH), Image.LANCZOS)


for cid in sys.argv[1:]:
    c, s = clips[cid], json.load(open(PRIV / f"scores/clips/{cid}.json"))
    real = [Image.open(fr.open(f)) for f in (c["frames"][0], c["frames"][-1])]
    gen = Image.open(PRIV / f"generated/vista/{cid}/seed0/0024.png")
    rows = [("real", real[0], real[1], s["real"]), ("Vista", real[0], gen, s["vista"]["0"])]
    im = Image.new("RGB", (LAB + 3 * (TW + 6), 60 + 2 * (TH + 30)), "white")
    d = ImageDraw.Draw(im)
    d.text((6, 4), f"{cid}  member={c['member']}  {c['location']}  log {c['log']}", fill="black", font=FONT)
    for j, h in enumerate(["input frame (t=0)", "frame 24 (2.4 s)", "closest training frame, other drive"]):
        d.text((LAB + j * (TW + 6) + 4, 32), h, fill="black", font=FONT)
    for i, (lab, a, b, sc) in enumerate(rows):
        y = 60 + i * (TH + 30)
        d.text((6, y + TH // 2), lab, fill="black", font=FONT)
        near = Image.open(fr.open(sc["nearest"]))
        for j, x in enumerate((a, b, near)):
            im.paste(tile(x), (LAB + j * (TW + 6), y))
        d.text((LAB + 2 * (TW + 6) + 4, y + TH + 4),
               f"GSSCD {sc['gsscd']:.3f}  (>50 m away: {sc['gsscd_robust']:.3f})  {sc['nearest'].split('/')[-1][:40]}",
               fill="black", font=FONT)
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"pair_{cid}.jpg", quality=88)
    print("->", OUT / f"pair_{cid}.jpg", flush=True)
