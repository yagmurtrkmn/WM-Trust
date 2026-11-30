"""Saved full-resolution frames, stored as 8-bit.

Nothing downstream needs float precision. SAM3 is handed each frame as a PNG made by
(x * 255).astype(uint8), so storing exactly that uint8 loses nothing it sees.

Round trip: q = (x * 255).astype(uint8), the same float32 operation metrics._sam3_detect_batch uses;
reading back gives (q + 0.5) / 255, and (that * 255).astype(uint8) is q again for every pixel, so SAM3
receives bit-identical PNGs. Float metrics (PSNR, LPIPS, FVD) move by at most half a grey level.

load_frames reads both formats, so old float32 files keep working next to converted ones.
"""
import numpy as np
import torch

FORMAT = "uint8_trunc"


def quantize(x):
    """The exact uint8 the SAM3 PNG path would produce from a float frame tensor."""
    return torch.from_numpy((x.detach().cpu().float().numpy() * 255).astype(np.uint8))


def dequantize(q):
    return (q.float() + 0.5) / 255.0


def save_frames(path, pred, gt):
    torch.save({"format": FORMAT, "pred": quantize(pred), "gt": quantize(gt)}, path)


def load_frames(path, map_location="cpu"):
    """{"pred", "gt"} as float tensors in [0, 1], whichever format the file was written in."""
    d = torch.load(path, map_location=map_location)
    if isinstance(d, dict) and d.get("format") == FORMAT:
        return {"pred": dequantize(d["pred"]), "gt": dequantize(d["gt"])}
    return d
