"""Dynamic degree and motion for every arm of a smoothing_sweep run, from the saved JPEGs.

Uses the surgical study's Farneback dynamic degree and the shared motion curve. Ground truth is read
through the pipeline loader. CPU only.
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_P = _os.path.dirname(_r)
for _p in (_r, _os.path.join(_r, "core"), _os.path.join(_r, "defence"),
           _os.path.join(_P, "driving", "evaluation")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import io
import json
import numpy as np
import torch
from PIL import Image

from smooth_generate import load_img
from compute_vbench import dynamic_degree
from wmtrust.metrics.pixel import motion_curve


def gt_video(clip, root):
    paths = [_os.path.join(root, p) for p in clip["frames"][:25]]
    v = torch.stack([(load_img(p) + 1) / 2 for p in paths]).clamp(0, 1).cpu()
    return (v.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def _frames_from(d):
    """Either a directory of fNN.jpg, or the same bytes packed into <d>.npz.

    The pack exists because scratch is capped by inode count: 25 files per clip-arm exhausts
    the million-file quota. Same JPEG bytes either way, so the pixels do not change.
    """
    if _os.path.isdir(d):
        fs = sorted(f for f in _os.listdir(d) if f.endswith(".jpg"))
        return [Image.open(_os.path.join(d, f)).convert("RGB") for f in fs]
    z = np.load(d + ".npz")
    try:
        return [Image.open(io.BytesIO(z[k].tobytes())).convert("RGB") for k in sorted(z.files)]
    finally:
        z.close()


def arm_video(d):
    return np.stack([np.asarray(im) for im in _frames_from(d)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clips", required=True, help="comma list of manifest indices")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    man = json.load(open(args.clip_manifest))
    man = man if isinstance(man, list) else man.get("clips", man)
    arms = sorted(_os.listdir(args.frames_dir))
    out = {"frames_dir": args.frames_dir, "arms": arms, "clips": []}

    for idx in [int(c) for c in args.clips.split(",") if c]:
        row = {"idx": idx, "condition": man[idx].get("condition", "all"), "v": {}}
        vids = [("real", gt_video(man[idx], args.nuscenes_root))]
        vids += [(a, arm_video(_os.path.join(args.frames_dir, a, "clip%05d" % idx))) for a in arms]
        for name, v in vids:
            row["v"][name] = {"dynamic_degree": dynamic_degree(v),
                              "motion": float(np.mean(motion_curve(v)))}
        out["clips"].append(row)
        print("clip %d: %s" % (idx, {k: round(x["dynamic_degree"], 2) for k, x in row["v"].items()}),
              flush=True)
        _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f)
    print("wrote " + args.out, flush=True)


if __name__ == "__main__":
    main()
