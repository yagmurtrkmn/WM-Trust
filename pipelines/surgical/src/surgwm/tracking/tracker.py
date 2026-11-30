"""SAM 2.1 instrument tracking, seeded with ground-truth masks.

The tracker is SAM 2.1 Hiera-L. A clip is decoded to a folder of JPEGs (``ffmpeg -q:v 2``), the
layout SAM 2's video predictor reads. Every seed mask becomes its own object (ids 1..n), added with
``add_new_mask`` at the seed frame, and the video is propagated forward under
``torch.inference_mode`` and bfloat16 autocast. An object's mask in a frame is ``logits > 0``.

Seeds are the instances (8-connected components, ``surgwm.data.sarrarp50.instances``) of the
annotated instrument mask, so each robot arm is tracked, and counted, on its own. The real and the
generated video of a clip are always seeded with the same masks.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from surgwm.data.sarrarp50 import (
    ANNOTATION_STEP,
    N_FRAMES,
    SPAN,
    annotated_frames,
    gt_mask_at,
    instances,
    source_to_gen_index,
)
from surgwm.io.video import extract_jpegs

MODEL_REPO = "facebook/sam2.1-hiera-large"
MODEL_CKPT = "sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

# {frame index: {object id: bool mask (H, W)}}
PerFrame = dict[int, dict[int, np.ndarray]]


def load_predictor(device: str = "cuda"):
    """The SAM 2.1 Hiera-L video predictor (checkpoint from the Hugging Face cache)."""
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(MODEL_CFG, hf_hub_download(MODEL_REPO, MODEL_CKPT), device=device)


def track_frames(
    predictor,
    frame_dir: str | os.PathLike,
    seeds: Sequence[np.ndarray],
    seed_frame: int = 0,
    start_frame_idx: int | None = None,
) -> PerFrame:
    """Seed every mask at ``seed_frame`` and propagate through a JPEG folder.

    ``start_frame_idx`` is passed to ``propagate_in_video`` only when given (calibrate_sam2 passes
    the seed frame; SAM 2's default is the first prompted frame, the same thing).
    """
    import torch

    kw = {} if start_frame_idx is None else {"start_frame_idx": start_frame_idx}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(frame_dir), offload_video_to_cpu=True)
        for oid, mask in enumerate(seeds, start=1):
            predictor.add_new_mask(state, frame_idx=seed_frame, obj_id=oid, mask=mask)
        per_frame = {}
        for f_idx, obj_ids, logits in predictor.propagate_in_video(state, **kw):
            per_frame[f_idx] = {int(o): (logits[i, 0] > 0).cpu().numpy() for i, o in enumerate(obj_ids)}
    return per_frame


def track_clip(
    predictor,
    clip: str | os.PathLike,
    seeds: Sequence[np.ndarray],
    seed_frame: int = 0,
    start_frame_idx: int | None = None,
) -> PerFrame:
    """Track ``seeds`` through one video file (decoded to a temporary JPEG folder)."""
    with tempfile.TemporaryDirectory() as td:
        extract_jpegs(clip, td)
        return track_frames(predictor, td, seeds, seed_frame, start_frame_idx)


def extract_sequence(out_dir: str | os.PathLike, videos: Sequence[str | os.PathLike]) -> int:
    """Decode consecutive rounds into one JPEG sequence ``00000.jpg ...``; returns the frame count.

    A later round's frame 0 repeats the last frame of the round before, so it is dropped.
    """
    out_dir = Path(out_dir)
    n = 0
    for h, p in enumerate(videos):
        sub = out_dir / f"_{h}"
        sub.mkdir()
        extract_jpegs(p, sub)
        for f in sorted(sub.glob("*.jpg"))[1 if h else 0 :]:
            f.rename(out_dir / f"{n:05d}.jpg")
            n += 1
        shutil.rmtree(sub)
    return n


def track_sequence(predictor, videos: Sequence[str | os.PathLike], seeds: Sequence[np.ndarray]) -> PerFrame:
    """Track ``seeds`` (added at frame 0) through consecutive rounds as one sequence."""
    with tempfile.TemporaryDirectory() as td:
        extract_sequence(td, videos)
        return track_frames(predictor, td, seeds)


# ----------------------------------------------------------------------------------- seeding


def nearest_annotation(video: str, frame: int) -> int:
    """The annotated source frame nearest ``frame`` (the earlier one on a tie)."""
    return min(annotated_frames(video), key=lambda x: abs(x - frame))


def seed_masks(video: str, frame: int, classes) -> list[np.ndarray]:
    """Instance masks of ``classes`` at an annotated frame; empty if the frame has no mask."""
    mask = gt_mask_at(video, frame, classes)
    return instances(mask) if mask is not None else []


def clip_checkpoints(video: str, anchor: int, classes) -> list[tuple[int, int, np.ndarray]]:
    """Annotated source frames inside a clip window: ``(clip index, source frame, gt mask)``."""
    out = []
    for src in range(anchor, anchor + SPAN + 1):
        if src % ANNOTATION_STEP:
            continue
        gt = gt_mask_at(video, src, classes)
        if gt is None:
            continue
        idx = source_to_gen_index(src, anchor)
        if 0 <= idx < N_FRAMES:
            out.append((idx, src, gt))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks, NaN if both are empty."""
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")
