"""FVD for one arm of a smoothing_sweep run, read from the JPEGs that run saved.

The metric is the shared one, cd-fvd on I3D; only the reader differs from
fvd_from_frame_store.py, which expects the tensor frame store. Ground truth goes through
the pipeline loader, so both sides see the same 1024x576 preprocessing.
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_r, _os.path.join(_r, "core"), _os.path.join(_r, "defence")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import io
import json
import numpy as np
import torch
from PIL import Image

from smooth_generate import load_img
from wmtrust.metrics.video import CDFVD_MODELS, cdfvd_scores_batched, fvd_batch


def gt_video(clip, root, n):
    paths = [_os.path.join(root, p) for p in clip["frames"][:25]]
    v = torch.stack([(load_img(p) + 1) / 2 for p in paths]).clamp(0, 1).cpu()
    v = (v.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    return v[-n:] if n < len(v) else v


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


def arm_video(d, n):
    v = np.stack([np.asarray(im) for im in _frames_from(d)])
    return v[-n:] if n < len(v) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--arm", required=True, help="one slug under frames_dir")
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--condition", default="",
                    help="keep only clips the manifest marks with this condition")
    ap.add_argument("--drop_frame0", action="store_true",
                    help="score frames 1..24, matching the pixel metrics; off by default so the "
                         "number stays comparable with the published 25-frame FVD")
    ap.add_argument("--models", default="i3d")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = tuple(m for m in CDFVD_MODELS if m[0] in args.models.split(","))
    man = json.load(open(args.clip_manifest))
    man = man if isinstance(man, list) else man.get("clips", man)
    root = _os.path.join(args.frames_dir, args.arm)
    # a clip is either a directory of jpgs or a single packed clipNNNNN.npz
    sids = sorted({int(d[4:9]) for d in _os.listdir(root) if d.startswith("clip")})
    if args.condition:
        sids = [i for i in sids if man[i].get("condition") == args.condition]
    if args.limit:
        sids = sids[:args.limit]
    n_fr = 24 if args.drop_frame0 else 25
    print("[fvd] arm %s, %d clips, %d frames each, %s" % (args.arm, len(sids), n_fr, args.device),
          flush=True)

    def side(fn, label):
        def factory():
            done = 0
            for s in range(0, len(sids), args.batch_size):
                chunk = sids[s:s + args.batch_size]
                vids = [fn(i) for i in chunk]
                done += len(chunk)
                print("    [%s] %d/%d" % (label, done, len(sids)), flush=True)
                yield fvd_batch(vids)
        return factory

    real = side(lambda i: gt_video(man[i], args.nuscenes_root, n_fr), "gt")
    fake = side(lambda i: arm_video(_os.path.join(root, "clip%05d" % i), n_fr), args.arm)
    scores = cdfvd_scores_batched(real, fake, n_real=len(sids), n_fake=len(sids),
                                  device=args.device, models=models)

    out = {"arm": args.arm, "condition": args.condition or "all", "n_clips": len(sids), "frames_per_clip": n_fr,
           "manifest": args.clip_manifest, "backbones": [m[0] for m in models], "fvd": scores}
    _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("%s: %s" % (args.arm, "  ".join("%s=%.2f" % (k, scores[k]) for _, k in models)), flush=True)
    print("wrote " + args.out, flush=True)


if __name__ == "__main__":
    main()
