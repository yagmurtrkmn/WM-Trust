"""SAM3 video tracking, run out of process like sam3_infer.py.

Seeds one object per given point at a chosen frame and lets SAM3's video predictor carry each
identity forward on its own. This is the "point at it and follow it" mode, not per-frame
detection: the tracker keeps object identity, so nothing here re-matches boxes between
neighbouring frames.

Why a separate process, and why the sys.path surgery below: see sam3_infer.py. Same two
reasons (torch version conflict, CUDA isolation), same shadowing trap.

Input is a JSON job on argv:

    {"frames_dir": "...",            # frames named 0.jpg, 1.jpg, ... in order
     "seeds": [[x, y], ...],         # pixel coords in the seed frame, one per object
     "seed_frame": 0}

Writes one JSON object:

    {"n_frames": 25,
     "tracks": {"1": {"0": {"box": [x1,y1,x2,y2], "area": 1234}, "1": null, ...}, ...}}

`area` is the mask pixel count, which is what SAM 2's persistence check on the surgical side
measures dissolution with; SAM3 returns masks alongside boxes so the same quantity is
available here. An object absent from a frame is null rather than missing, so the caller
never has to distinguish "not tracked" from "not reported".
"""

import argparse
import json
import os
import sys

# Namespace-package shadowing guard -- MUST run before `import sam3`. See sam3_infer.py for
# the full explanation; the short version is that a sibling directory literally named sam3/
# on sys.path wins over the editable install and leaves sam3.__file__ as None.
_stale_cwd = os.getcwd()
_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path
            if p not in ("", _stale_cwd, os.path.realpath(_stale_cwd))]
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)
os.chdir(_this_dir)

import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="path to the job JSON described above")
    ap.add_argument("--out", required=True, help="where to write the result JSON")
    args = ap.parse_args()

    job = json.loads(open(args.job).read())
    frames_dir = job["frames_dir"]
    seeds = job["seeds"]
    seed_frame = int(job.get("seed_frame", 0))

    n_frames = len([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])
    img_w, img_h = Image.open(os.path.join(frames_dir, f"{seed_frame}.jpg")).size
    print(f"[sam3_track] {n_frames} frames, {len(seeds)} seeds, seed_frame={seed_frame}",
          file=sys.stderr, flush=True)

    from sam3.model_builder import build_sam3_video_predictor
    predictor = build_sam3_video_predictor(gpus_to_use=range(torch.cuda.device_count()))

    session_id = predictor.handle_request(
        request=dict(type="start_session", resource_path=frames_dir))["session_id"]

    # One obj_id per seed. Passing obj_id is what makes this per-object tracking rather
    # than "segment everything that looks like this", which is how a bare box prompt is
    # interpreted.
    for oid, (px, py) in enumerate(seeds, start=1):
        predictor.handle_request(request=dict(
            type="add_prompt", session_id=session_id, frame_index=seed_frame,
            points=torch.tensor([[px / img_w, py / img_h]], dtype=torch.float32),
            point_labels=torch.tensor([1], dtype=torch.int32),
            obj_id=oid,
        ))

    per_frame = {}
    for response in predictor.handle_stream_request(request=dict(
            type="propagate_in_video", session_id=session_id,
            start_frame_index=seed_frame)):
        out = response["outputs"]
        ids = out.get("out_obj_ids", [])
        boxes = out.get("out_boxes_xywh", [])
        masks = out.get("out_binary_masks", None)
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if hasattr(boxes, "tolist"):
            boxes = boxes.tolist()
        areas = ([int(m.sum()) for m in masks] if masks is not None
                 else [None] * len(ids))
        per_frame[int(response["frame_index"])] = (ids, boxes, areas)

    tracks = {str(oid): {} for oid in range(1, len(seeds) + 1)}
    for t in range(n_frames):
        ids, boxes, areas = per_frame.get(t, ([], [], []))
        seen = {}
        for oid, (x, y, w, h), a in zip(ids, boxes, areas):
            # boxes come back in relative coords
            seen[int(oid)] = {
                "box": [x * img_w, y * img_h, (x + w) * img_w, (y + h) * img_h],
                "area": a,
            }
        for oid in range(1, len(seeds) + 1):
            tracks[str(oid)][str(t)] = seen.get(oid)

    predictor.handle_request(request=dict(type="close_session", session_id=session_id))
    predictor.shutdown()

    with open(args.out, "w") as f:
        json.dump({"n_frames": n_frames, "tracks": tracks}, f)
    print(f"[sam3_track] wrote {args.out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
