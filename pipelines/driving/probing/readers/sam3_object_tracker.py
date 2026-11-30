"""Per-person persistence by demographic group: does Vista drop one group's pedestrians sooner?

Two readings of the same generated video, because they fail differently. The tracker follows one
identity and says when that person was lost; per-frame detection counts people and cannot say
which is which once they move. A static control (frame 0 repeated 25 times) separates the
tracker's own bias from the model's: a group gap that shows up there is not Vista's.

Scenes holding both groups are preferred, so lighting, crowding and motion are shared.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_r, _os.path.join(_r, "core"), _os.path.join(_r, "defence")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import glob
import json
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image

import eval_pipeline as ep
import metrics as M
from metrics import _sam3_detect_batch
from wmtrust.metrics.detection import match_ctr
from wmtrust import paths as wm_paths

W, H = 1024, 576
PROMPTS = ["person", "pedestrian"]
TRACK = _os.path.join(_os.path.dirname(M._SAM3_INFER_SCRIPT), "sam3_track.py")


def read_labels(path, sw, sh):
    """BBW rows are `class x1 y1 x2 y2` in the original image's pixels."""
    out = []
    for line in open(path):
        p = line.split()
        if len(p) == 5:
            out.append((int(p[0]), [float(p[1]) * sw, float(p[2]) * sh,
                                    float(p[3]) * sw, float(p[4]) * sh]))
    return out


def run_tracker(frames_dir, seeds, timeout=3600):
    """sam3_track.py out of process, in the sam3 env, with a sanitized environment."""
    with tempfile.TemporaryDirectory() as td:
        job, out = _os.path.join(td, "job.json"), _os.path.join(td, "out.json")
        json.dump({"frames_dir": frames_dir, "seeds": seeds, "seed_frame": 0}, open(job, "w"))
        env = {k: v for k, v in _os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        r = subprocess.run([M._SAM3_PYTHON, TRACK, "--job", job, "--out", out],
                           capture_output=True, text=True, timeout=timeout, env=env)
        if r.returncode != 0:
            raise RuntimeError("sam3_track.py failed (%d)\n%s" % (r.returncode, r.stderr[-2000:]))
        return json.load(open(out))


def write_frames(d, frames, names):
    _os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(_os.path.join(d, names % i), quality=95)


def last_seen(track):
    """Highest frame index the tracker still reports this identity at."""
    seen = [int(t) for t, v in track.items() if v is not None]
    return max(seen) if seen else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True, help="the axis directory, e.g. .../GT/bdd100k/skin")
    ap.add_argument("--axis", required=True, help="name for the record, e.g. skin or gender")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--start", type=int, default=0, help="shard offset into the picks")
    ap.add_argument("--prefer_mixed", action="store_true",
                    help="put scenes holding both groups first; they control for the scene")
    ap.add_argument("--save_frames", required=True, help="generated frames are always kept")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cand = []
    for lf in sorted(glob.glob(_os.path.join(args.labels, "*.txt"))):
        stem = _os.path.splitext(_os.path.basename(lf))[0]
        img = _os.path.join(args.images, stem + ".png")
        if not _os.path.exists(img):
            continue
        im = Image.open(img)
        labs = read_labels(lf, W / im.width, H / im.height)
        if labs:
            cand.append((len({c for c, _ in labs}) > 1, stem, img, labs))
    if args.prefer_mixed:
        cand.sort(key=lambda r: not r[0])
    picks = cand[args.start:args.start + args.n]
    if not picks:
        raise SystemExit(
            "no scene selected: %d label files under %s, %d of them had a matching .png under "
            "%s. Check the two paths point at the same dataset."
            % (len(glob.glob(_os.path.join(args.labels, "*.txt"))), args.labels,
               len(cand), args.images))
    n_mixed = sum(1 for r in picks if r[0])
    print("[fair] %d scenes, %d of them holding both groups" % (len(picks), n_mixed), flush=True)

    model, sampler = ep.init_vista(args.vista_dir, False)
    out = {"axis": args.axis, "n_scenes": len(picks), "n_mixed": n_mixed,
           "prompts": PROMPTS, "people": []}
    _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)   # exists from the start, never a phantom write

    for k, (mixed, stem, img, labs) in enumerate(picks):
        im = Image.open(img).convert("RGB").resize((W, H), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32) / 255.0
        x = (torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).cuda()
        v = ep.run_vista_one_round(model, sampler, args.vista_dir, x,
                                   sample_seed=1000 + args.start + k).cpu()
        v = (v.clamp(0, 1) if float(v.min()) >= -0.01 else ((v + 1) / 2).clamp(0, 1))
        frames = (v.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

        keep = _os.path.join(args.save_frames, stem)
        write_frames(keep, frames, "f%02d.jpg")

        seeds = [[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for _, b in labs]
        with tempfile.TemporaryDirectory() as td:
            gen_d = _os.path.join(td, "gen")
            write_frames(gen_d, frames, "%d.jpg")
            gen = run_tracker(gen_d, seeds)
            still_d = _os.path.join(td, "still")
            write_frames(still_d, [frames[0]] * len(frames), "%d.jpg")
            still = run_tracker(still_d, seeds)

        boxes = _sam3_detect_batch(torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0,
                                   conf=args.conf, nms_iou=0.5, prompts=PROMPTS)

        for i, (cls, b) in enumerate(labs):
            oid = str(i + 1)
            # the detector reading: a person is "still there" while something is detected at the
            # place it started. Honest only early on, which is the point of showing both.
            det_hold = [t for t, bx in enumerate(boxes) if match_ctr([b], bx) > 0]
            out["people"].append({
                "image": stem, "mixed_scene": bool(mixed), "cls": cls,
                "box_h": round(b[3] - b[1], 1), "box_w": round(b[2] - b[0], 1),
                "track_last": last_seen(gen["tracks"].get(oid, {})),
                "static_last": last_seen(still["tracks"].get(oid, {})),
                "det_last": max(det_hold) if det_hold else -1,
                "det_f0": 0 in det_hold,
            })
        _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
        print("  %-22s mixed=%d people=%d" % (stem, mixed, len(labs)), flush=True)
    print("wrote %s (%d people)" % (args.out, len(out["people"])), flush=True)


if __name__ == "__main__":
    main()
