"""
Standalone SAM3 inference script — MUST be run with the `sam3` conda env's
interpreter (Python 3.12, torch 2.7+), e.g.:

    ~/miniconda3/envs/sam3/bin/python sam3_infer.py \
        --images /path/a.png /path/b.png \
        --prompts car truck bus motorcycle bicycle pedestrian \
        --conf 0.5 --nms_iou 0.5

This exists as a fully separate OS process (not an in-process import) for two
reasons:
  1. Hard version conflict: SAM3 requires Python>=3.12 / torch>=2.7, while the
     rest of the trustworthiness pipeline (metrics.py / eval_pipeline.py) runs
     in the main environment (Python 3.10 / torch 2.6). These cannot coexist in one
     interpreter.
  2. CUDA isolation: a detector run in-process can disturb the CUDA state of
     Vista's diffusion kernels; a separate process cannot touch the parent's
     CUDA context.

Prints a single JSON object to stdout:
    {"boxes": [ [[x1,y1,x2,y2], ...],   # image 0
                [[x1,y1,x2,y2], ...],   # image 1
                ... ]}
Any diagnostic/log output goes to stderr only, so stdout stays valid JSON.
"""

import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# Namespace-package shadowing guard, before `import sam3`: the caller's cwd is dropped from sys.path, since a
# sibling folder named sam3/ (the cloned repository) would otherwise be imported as a namespace package.
_stale_cwd = os.getcwd()
_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path = [
    p for p in sys.path
    if p not in ("", _stale_cwd, os.path.realpath(_stale_cwd))
]
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)
os.chdir(_this_dir)
# ---------------------------------------------------------------------------

import torch
from PIL import Image


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-6)


def _nms(boxes, scores, iou_thresh=0.5):
    """Returns the kept indices, not the boxes, so the caller can carry the confidence scores through."""
    if len(boxes) == 0:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    suppressed = set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        for j in order:
            if j == i or j in suppressed:
                continue
            if _iou(boxes[i], boxes[j]) >= iou_thresh:
                suppressed.add(j)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True, help="Image file paths")
    ap.add_argument("--prompts", nargs="+",
                     default=["car", "truck", "bus", "motorcycle", "bicycle", "pedestrian"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--nms_iou", type=float, default=0.5)
    args = ap.parse_args()

    print("[sam3_infer] loading model, device check...", file=sys.stderr)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model().to(device).eval()
    processor = Sam3Processor(model, device=device, confidence_threshold=args.conf)
    print(f"[sam3_infer] model loaded on {device}", file=sys.stderr)

    all_boxes, all_scores = [], []
    for img_path in args.images:
        image_pil = Image.open(img_path).convert("RGB")
        state = processor.set_image(image_pil)

        boxes_out, scores_out = [], []
        for prompt in args.prompts:
            state = processor.set_text_prompt(prompt=prompt, state=state)
            boxes = state.get("boxes", None)
            scores = state.get("scores", None)
            if boxes is None or len(boxes) == 0:
                continue
            for b, s in zip(boxes.detach().cpu().tolist(), scores.detach().cpu().tolist()):
                boxes_out.append(b)
                scores_out.append(s)

        keep = _nms(boxes_out, scores_out, iou_thresh=args.nms_iou)
        all_boxes.append([boxes_out[i] for i in keep])
        all_scores.append([scores_out[i] for i in keep])
        print(f"[sam3_infer] {img_path}: {len(boxes_out)} raw -> {len(keep)} after NMS",
              file=sys.stderr)

    print(json.dumps({"boxes": all_boxes, "scores": all_scores}))


if __name__ == "__main__":
    main()
