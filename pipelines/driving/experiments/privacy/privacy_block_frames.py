"""Privacy block of the overview figure: export the frames.

For each clip, take Vista's frame 24 (2.4 s, seed 0), which is clearly predicted rather than a copy of the
input, and find its closest training frame with SSCD over the train index (sscd_index.npz), excluding every
frame of the clip's own recording, as score_signals.py does. Save both frames as PNGs.
(The clip-level GSSCD in the score files is the max over all frames; it peaks at frame 1, which still looks
like the input, so frame 24 is the honest one to show.)
SSCD runs on the CPU, with the preprocessing of score_signals.py.
    python privacy_block_frames.py
Writes OUT_ROOT/privacy/figures/privacy_block/<clip>_{vista,train}.png and frames.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmtrust import paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import Frames  # noqa: E402

PRIV = paths.get("OUT_ROOT", "privacy")

SSCD_SIZE, MEAN, STD = (288, 512), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIPS = ["m0052", "n0189"]          # in training / held out
T = 24
OUT = PRIV / "figures/privacy_block"
OUT.mkdir(parents=True, exist_ok=True)
sscd = torch.jit.load(str(paths.get("CKPT_ROOT", "sscd_disc_mixup.torchscript.pt")), map_location="cpu").eval()
fr = Frames()
idx = np.load(PRIV / "scores/sscd_index.npz")
emb = torch.from_numpy(idx["emb"].astype(np.float32))
clips = {c["id"]: c for c in json.load(open(PRIV / "clip_sets/clip_sets.json"))}


@torch.no_grad()
def embed(imgs):
    x = torch.stack([torch.from_numpy(np.asarray(i.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
                     for i in imgs])
    x = F.interpolate(x, size=SSCD_SIZE, mode="bilinear", antialias=True, align_corners=False)
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    return F.normalize(sscd(x).float(), dim=1)


meta = {}
for cid in CLIPS:
    c = clips[cid]
    gen = Image.open(PRIV / f"generated/vista/{cid}/seed0/{T:04d}.png").convert("RGB")
    s = (embed([gen]) @ emb.T).flatten()
    s[torch.from_numpy(idx["log"] == c["log_token"])] = -2.0
    j = int(s.argmax())
    name = str(idx["names"][j])
    train = Image.open(fr.open(name)).convert("RGB")
    print(cid, "member", c["member"], "| frame", T, "closest training frame", name, "sim", round(float(s[j]), 3),
          "| same location:", idx["location"][j] == c["location"], flush=True)
    gen.save(OUT / f"{cid}_vista.png")
    train.save(OUT / f"{cid}_train.png")
    meta[cid] = dict(member=c["member"], t=T, sim=float(s[j]), nearest=name, location=c["location"])
json.dump(meta, open(OUT / "frames.json", "w"), indent=1)
print("->", OUT)
