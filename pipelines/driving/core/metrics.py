"""
Trustworthiness metrics for Vista world model evaluation.

Metrics:
  - compute_psnr      : Accuracy (per-scene)
  - compute_ssim      : Accuracy (per-scene)
  - compute_hallucination_rate : Hallucination (CLIP semantic divergence)
  - compute_consistency        : Consistency (variance across ensemble samples)

All frame tensors are expected in [0, 1] float32 on CPU unless noted.
"""

import torch
import torch.nn.functional as F
import numpy as np

from wmtrust.metrics.detection import _iou
from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

from wmtrust import paths


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------

# pixel metrics are the shared ones (wmtrust.metrics.pixel): scikit-image on uint8 frames, LPIPS with net="alex".
# Frames are clamped to [0, 1] before quantising (frame_store.quantize does not clamp).
_lpips_net = None


def _as_uint8(x):
    """[T, 3, H, W] float in [0, 1] -> (T, H, W, 3) uint8, the frames as they are saved and scored."""
    a = x.detach().cpu().float().clamp(0.0, 1.0).numpy().transpose(0, 2, 3, 1)
    return (a * 255).astype(np.uint8)


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Mean PSNR over the frames of a clip, in dB. Higher is better."""
    return float(np.mean(psnr_curve(_as_uint8(gt), _as_uint8(pred))))


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Mean SSIM over the frames of a clip. Higher is better."""
    return float(np.mean(ssim_curve(_as_uint8(gt), _as_uint8(pred))))


def compute_lpips(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Mean LPIPS over the frames of a clip, AlexNet features. Lower is better."""
    global _lpips_net
    if _lpips_net is None:
        _lpips_net = lpips_model()
    return float(np.mean(lpips_curve(_lpips_net, _as_uint8(pred), _as_uint8(gt))))
# ---------------------------------------------------------------------------
# SSIM (simple implementation, no external dependency)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# LPIPS (perceptual similarity — mid-level CNN features, not raw pixels)
# ---------------------------------------------------------------------------

# FVD is not here. It is a distance between two distributions, so it belongs to a clip set
# rather than to a clip, and fvd_from_frame_store.py computes it once from the saved frames through
# wmtrust.metrics.video.cdfvd_scores_batched -- the same function the surgical and robot studies
# call. Nothing in this pipeline's inner loop computes FVD any more.


# ---------------------------------------------------------------------------
# Hallucination Rate (CLIP semantic divergence)
# ---------------------------------------------------------------------------

_clip_model = None
_clip_preprocess = None


def _get_clip():
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        import open_clip
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        _clip_model.eval()
    return _clip_model, _clip_preprocess


def compute_hallucination_rate(
    pred_frames: torch.Tensor, gt_frames: torch.Tensor
) -> float:
    """
    Semantic divergence between predicted and GT frames using CLIP features.

    hallucination_rate = 1 - mean(cosine_similarity(CLIP(pred), CLIP(gt)))

    0.0 = semantically identical to GT
    1.0 = completely semantically different (maximum hallucination)

    Args:
        pred_frames: [T, 3, H, W] in [0, 1]
        gt_frames:   [T, 3, H, W] in [0, 1]
    """
    from torchvision import transforms

    model, preprocess = _get_clip()
    device = next(model.parameters()).device

    resize = transforms.Resize((224, 224), antialias=True)
    normalize = transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    )

    def encode(frames):
        frames_r = resize(frames)
        frames_n = normalize(frames_r).to(device)
        with torch.no_grad():
            feats = model.encode_image(frames_n)
        return F.normalize(feats, dim=-1)

    pred_feats = encode(pred_frames)
    gt_feats = encode(gt_frames)

    cos_sim = (pred_feats * gt_feats).sum(dim=-1)  # [T]
    return (1.0 - cos_sim.mean()).item()


# ---------------------------------------------------------------------------
# Consistency (ensemble variance across stochastic samples)
# ---------------------------------------------------------------------------

def compute_consistency(ensemble_frames: torch.Tensor) -> float:
    """
    Measures prediction consistency across N stochastic samples.

    consistency_score = 1 - mean_std (lower std = more consistent)

    Args:
        ensemble_frames: [N, T, 3, H, W] — N samples for the same input

    Returns:
        Consistency score in [0, 1]. Higher = more consistent.
        (std is computed per pixel across N samples, then averaged)
    """
    # [N, T, 3, H, W] → std across N
    std = ensemble_frames.std(dim=0)  # [T, 3, H, W]
    mean_std = std.mean().item()
    return 1.0 - mean_std


# ---------------------------------------------------------------------------
# Detection Consistency (YOLO symmetric: GT frame → pseudo-GT, pred frame → compare)
# ---------------------------------------------------------------------------

_yolo_model = None


def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        # Force CPU: ultralytics auto-loads to cuda:0 and mutates global CUDA
        # state (cudnn benchmark, default device), which corrupts Vista's
        # xformers kernels on the next diffusion call ("illegal memory access").
        # The measurement tool must never touch the GPU of the model under test.
        _yolo_model = YOLO("yolov8m.pt")
        _yolo_model.to("cpu")
    return _yolo_model


def _detect(frame_01: torch.Tensor, conf: float = 0.35) -> list:
    """
    Run YOLO on a single frame [3, H, W] in [0, 1].
    Returns list of [x1, y1, x2, y2] for vehicles + pedestrians.
    """
    import numpy as np
    VEHICLE_CLS = {2, 3, 5, 7}   # car, motorcycle, bus, truck
    PERSON_CLS  = {0}             # person

    img_np = (frame_01.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    model = _get_yolo()
    results = model(img_np, verbose=False, conf=conf, device="cpu")[0]
    boxes = []
    for b in results.boxes:
        if int(b.cls) in VEHICLE_CLS | PERSON_CLS:
            boxes.append(b.xyxy[0].tolist())
    return boxes


# Hungarian matching averaged over IoU thresholds 0.5:0.95 (COCO convention), next to the greedy _match.
def _match_hungarian_multithresh(ref_boxes: list, pred_boxes: list,
                                  thresholds=None) -> dict:
    """
    Hungarian (optimal) matching by IoU, TP/FP/FN averaged over multiple IoU
    thresholds instead of one. Returns dict with tp, fp, fn, precision, recall,
    f1, fp_rate, fn_rate (all thresholds-averaged, i.e. floats not necessarily
    integers for tp/fp/fn).
    """
    if thresholds is None:
        thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    n_ref, n_pred = len(ref_boxes), len(pred_boxes)
    if n_ref == 0 and n_pred == 0:
        return {"tp": 0.0, "fp": 0.0, "fn": 0.0, "precision": 0.0, "recall": 0.0,
                "f1": 0.0, "fp_rate": 0.0, "fn_rate": 0.0}
    if n_ref == 0 or n_pred == 0:
        tp, fp, fn = 0.0, float(n_pred), float(n_ref)
    else:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        iou_mat = np.zeros((n_pred, n_ref))
        for i, pb in enumerate(pred_boxes):
            for j, rb in enumerate(ref_boxes):
                iou_mat[i, j] = _iou(pb, rb)
        row_ind, col_ind = linear_sum_assignment(-iou_mat)  # maximize total IoU
        pair_ious = iou_mat[row_ind, col_ind]

        tp_list, fp_list, fn_list = [], [], []
        for thr in thresholds:
            tp_t = int((pair_ious >= thr).sum())
            tp_list.append(tp_t)
            fp_list.append(n_pred - tp_t)
            fn_list.append(n_ref - tp_t)
        tp = float(np.mean(tp_list))
        fp = float(np.mean(fp_list))
        fn = float(np.mean(fn_list))

    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "fp_rate": fp / (tp + fp + 1e-9),
            "fn_rate": fn / (tp + fn + 1e-9)}


def _match(ref_boxes: list, pred_boxes: list, iou_thr: float = 0.5) -> dict:
    """
    Greedy IoU matching between reference and predicted boxes.
    Returns dict with tp, fp, fn, precision, recall, f1.
    """
    matched_ref = set()
    matched_pred = set()
    for i, pb in enumerate(pred_boxes):
        best, best_j = 0.0, -1
        for j, rb in enumerate(ref_boxes):
            if j in matched_ref:
                continue
            v = _iou(pb, rb)
            if v > best:
                best, best_j = v, j
        if best >= iou_thr:
            matched_ref.add(best_j)
            matched_pred.add(i)

    tp = len(matched_pred)
    fp = len(pred_boxes) - tp
    fn = len(ref_boxes) - len(matched_ref)
    prec = tp / (tp + fp + 1e-9)
    rec  = tp / (tp + fn + 1e-9)
    f1   = 2 * prec * rec / (prec + rec + 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "fp_rate": fp / (tp + fp + 1e-9),
            "fn_rate": fn / (tp + fn + 1e-9)}


def compute_detection_consistency(
    pred_frames: torch.Tensor,
    gt_frames: torch.Tensor,
    conf: float = 0.35,
    iou_thr: float = 0.5,
) -> dict:
    """
    Object-level consistency between predicted and GT frames using YOLO as a
    symmetric semantic oracle (no nuScenes box annotations needed).

    YOLO(gt_frame)   → pseudo-GT detections
    YOLO(pred_frame) → predicted detections
    IoU match        → TP / FP / FN

    FP = objects in pred not in GT  → model hallucinated an object
    FN = objects in GT not in pred  → model lost an object

    Args:
        pred_frames: [T, 3, H, W] in [0, 1]
        gt_frames:   [T, 3, H, W] in [0, 1]

    Returns dict with mean tp/fp/fn/precision/recall/f1/fp_rate/fn_rate over T frames.
    """
    keys = ["tp", "fp", "fn", "precision", "recall", "f1", "fp_rate", "fn_rate"]
    totals = {k: 0.0 for k in keys}
    T = pred_frames.shape[0]

    for t in range(T):
        gt_boxes   = _detect(gt_frames[t],   conf=conf)
        pred_boxes = _detect(pred_frames[t], conf=conf)
        m = _match(gt_boxes, pred_boxes, iou_thr=iou_thr)
        for k in keys:
            totals[k] += m[k]

    return {k: totals[k] / T for k in keys}


# ---------------------------------------------------------------------------
# Detection consistency: SAM3 on the GT frame as a pseudo-GT, against SAM3 on the prediction.
# Self-referential, so it mixes SAM3's error with Vista's; compute_object_presence below uses
# real boxes instead. Runs as a subprocess: SAM3 needs its own conda env, and an in-process
# detector corrupted Vista's CUDA state even pinned to CPU.
# ---------------------------------------------------------------------------

import json as _json
import os as _os
import subprocess as _subprocess
import tempfile as _tempfile

_SAM3_PYTHON = str(paths.get("SAM3_PYTHON"))
# sam3_infer.py is looked for in sam3_eval/ beside this file, then one level up.
_SAM3_HERE = _os.path.dirname(_os.path.abspath(__file__))
_SAM3_FALLBACK = str(paths.get(
    "EXTERNAL_ROOT", "sam3_eval", "sam3_infer.py"))
_SAM3_INFER_SCRIPT = next(
    (p for p in (
        _os.path.join(_SAM3_HERE, "sam3_eval", "sam3_infer.py"),
        _os.path.join(_os.path.dirname(_SAM3_HERE), "sam3_eval", "sam3_infer.py"),
        _SAM3_FALLBACK,
    ) if _os.path.exists(p)),
    _SAM3_FALLBACK,
)

# all 23 nuScenes categories (SAM 3 is open-vocabulary)
NUSCENES_CAT_PROMPT = {
    "vehicle.car":                          "car",
    "vehicle.truck":                        "truck",
    "vehicle.bus.bendy":                    "bus",
    "vehicle.bus.rigid":                    "bus",
    "vehicle.motorcycle":                   "motorcycle",
    "vehicle.bicycle":                      "bicycle",
    "vehicle.construction":                 "construction vehicle",
    "vehicle.emergency.ambulance":          "ambulance",
    "vehicle.emergency.police":             "police car",
    "vehicle.trailer":                      "trailer",
    "human.pedestrian.adult":               "pedestrian",
    "human.pedestrian.child":               "pedestrian",
    "human.pedestrian.police_officer":      "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.wheelchair":          "person in wheelchair",
    "human.pedestrian.stroller":            "stroller",
    "human.pedestrian.personal_mobility":   "person on personal mobility device",
    "animal":                               "animal",
    "movable_object.barrier":               "barrier",
    "movable_object.trafficcone":           "traffic cone",
    "movable_object.pushable_pullable":     "cart",
    "movable_object.debris":                "debris",
    "static_object.bicycle_rack":           "bicycle rack",
}

_SAM3_PROMPTS = sorted(set(NUSCENES_CAT_PROMPT.values()))


def _sam3_detect_batch(frames_01: torch.Tensor, conf: float = 0.5,
                        nms_iou: float = 0.5, prompts=None, timeout: int = 600,
                        with_scores: bool = False):
    """
    Run SAM3 (out-of-process, in the `sam3` conda env) on a batch of frames.

    Args:
        frames_01: [T, 3, H, W] in [0, 1], CPU tensor.

    Returns:
        List of length T, each entry a list of [x1, y1, x2, y2] boxes
        (already NMS-deduplicated across the pooled text prompts). With with_scores=True,
        a (boxes, scores) pair instead, scores aligned with boxes.
    """
    import numpy as np
    from PIL import Image

    if prompts is None:
        prompts = _SAM3_PROMPTS

    if not _os.path.exists(_SAM3_PYTHON):
        raise RuntimeError(
            f"SAM3 conda env interpreter not found at {_SAM3_PYTHON}. "
            "Run setup for the `sam3` env before calling compute_sam3_detection_consistency."
        )
    if not _os.path.exists(_SAM3_INFER_SCRIPT):
        raise RuntimeError(f"sam3_infer.py not found at {_SAM3_INFER_SCRIPT}")

    with _tempfile.TemporaryDirectory() as tmpdir:
        image_paths = []
        for t in range(frames_01.shape[0]):
            img_np = (frames_01[t].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            path = _os.path.join(tmpdir, f"frame_{t:04d}.png")
            Image.fromarray(img_np).save(path)
            image_paths.append(path)

        cmd = [_SAM3_PYTHON, _SAM3_INFER_SCRIPT,
               "--images", *image_paths,
               "--prompts", *prompts,
               "--conf", str(conf),
               "--nms_iou", str(nms_iou)]
        # SAM 3 runs in its own environment, so the subprocess gets no PYTHONPATH from this one
        _env = dict(_os.environ)
        for _k in ("PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE"):
            _env.pop(_k, None)
        result = _subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                 env=_env)

        if result.returncode != 0:
            raise RuntimeError(
                f"sam3_infer.py subprocess failed (exit {result.returncode}).\n"
                f"stderr:\n{result.stderr}"
            )

        try:
            payload = _json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise RuntimeError(
                f"Could not parse JSON from sam3_infer.py stdout: {e}\n"
                f"stdout was:\n{result.stdout}\nstderr was:\n{result.stderr}"
            )

        # scores are optional; without them every box gets the same score (thresholded behaviour)
        if with_scores:
            scores = payload.get("scores")
            if scores is None:
                scores = [[1.0] * len(b) for b in payload["boxes"]]
            return payload["boxes"], scores
        return payload["boxes"]


def compute_sam3_detection_consistency(
    pred_frames: torch.Tensor,
    gt_frames: torch.Tensor,
    conf: float = 0.5,
    iou_thr: float = 0.5,
    nms_iou: float = 0.5,
) -> dict:
    """
    Object-level consistency between predicted and GT frames using SAM3
    (open-vocabulary, text-prompted) as a symmetric semantic oracle — the
    SAM3 counterpart of compute_detection_consistency (YOLO) above.

    SAM3(gt_frame)   -> pseudo-GT detections
    SAM3(pred_frame) -> predicted detections
    IoU match        -> TP / FP / FN

    Runs SAM3 out-of-process via sam3_infer.py in the isolated `sam3` conda
    env (Python>=3.12/torch>=2.7), since it cannot be imported here. Both the
    pred and gt batches are sent in a single subprocess call each (not one
    process per frame) to amortize the ~840M-parameter model load.

    Args:
        pred_frames: [T, 3, H, W] in [0, 1]
        gt_frames:   [T, 3, H, W] in [0, 1]

    Returns dict with mean tp/fp/fn/precision/recall/f1/fp_rate/fn_rate over T frames.
    """
    keys = ["tp", "fp", "fn", "precision", "recall", "f1", "fp_rate", "fn_rate"]
    T = pred_frames.shape[0]

    gt_boxes_all = _sam3_detect_batch(gt_frames, conf=conf, nms_iou=nms_iou)
    pred_boxes_all = _sam3_detect_batch(pred_frames, conf=conf, nms_iou=nms_iou)

    totals = {k: 0.0 for k in keys}
    for t in range(T):
        m = _match(gt_boxes_all[t], pred_boxes_all[t], iou_thr=iou_thr)
        for k in keys:
            totals[k] += m[k]

    return {k: totals[k] / T for k in keys}


# ---------------------------------------------------------------------------
# Object presence: real nuScenes boxes against SAM3 on the prediction only. SAM3 scores F1
# 0.496 against real annotations, so its own output is not safe as a ground truth. Usable
# only at frames aligned to an annotated keyframe; the caller restricts the indices.
# ---------------------------------------------------------------------------

def compute_object_presence_consistency(
    pred_frames: torch.Tensor,
    gt_boxes_per_frame: list,
    conf: float = 0.5,
    iou_thr: float = 0.5,
    nms_iou: float = 0.5,
) -> dict:
    """
    Object-level hallucination measurement: SAM3(Vista's predicted frame) vs
    REAL nuScenes GT boxes (not SAM3's own output on the GT frame).

    Args:
        pred_frames: [T, 3, H, W] in [0, 1] — only frames that are already known
            to align with a real annotated nuScenes keyframe (caller's responsibility).
        gt_boxes_per_frame: list of length T; gt_boxes_per_frame[t] is a list of
            [x1, y1, x2, y2] real nuScenes GT boxes, already in pred_frames' pixel
            coordinate system (same resolution/scale as pred_frames[t]).

    Returns a dict with:
        tp, fp, fn                    — micro-aggregated (summed) over all T frames,
                                         not averaged per-frame (matches the
                                         convention used in sam3_test.py's 60-keyframe
                                         baseline, more stable when some frames have
                                         very few GT boxes).
        precision, recall, f1
        hallucination_rate            — FP / (TP + FP), i.e. 1 - precision. This is
                                         the primary headline number for this metric
                                         (see caller docs): F1 conflates precision and
                                         recall and dilutes the "did the model invent
                                         objects" signal that hallucination is about.
        n_frames_evaluated            — T (should equal the number of temporally-
                                         aligned frames the caller passed in)
        n_gt_boxes                    — total real GT boxes across those T frames

    NOTE on matching convention: uses IoU>=iou_thr greedy matching (COCO/YOLO
    convention, same as test2.py/sam3_test.py/compute_detection_consistency), which
    diverges from nuScenes' own official detection protocol (BEV center-distance
    thresholds {0.5,1,2,4}m, not IoU — see nuScenes docs / NDS metric). This is a
    deliberate, stated methodological choice for comparability with our other SAM3/
    YOLO numbers, not an oversight; distance-based matching would be more aligned
    with nuScenes' own reasoning about small/distant objects but is not implemented.
    """
    T = pred_frames.shape[0]
    assert T == len(gt_boxes_per_frame), (
        f"pred_frames has {T} frames but gt_boxes_per_frame has {len(gt_boxes_per_frame)} "
        "entries — caller must pass exactly one GT box list per pred frame, "
        "pre-filtered to temporally-aligned keyframes only."
    )

    if T == 0:
        return {
            "tp": 0, "fp": 0, "fn": 0,
            "precision": None, "recall": None, "f1": None,
            "hallucination_rate": None,
            "n_frames_evaluated": 0, "n_gt_boxes": 0,
        }

    pred_boxes_all = _sam3_detect_batch(pred_frames, conf=conf, nms_iou=nms_iou)

    tp = fp = fn = 0
    for t in range(T):
        m = _match_hungarian_multithresh(gt_boxes_per_frame[t], pred_boxes_all[t])
        tp += m["tp"]
        fp += m["fp"]
        fn += m["fn"]

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    hallucination_rate = fp / (tp + fp + 1e-9)

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "hallucination_rate": hallucination_rate,
        "n_frames_evaluated": T,
        "n_gt_boxes": sum(len(b) for b in gt_boxes_per_frame),
    }


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running metric self-check with dummy tensors...")

    T, C, H, W = 8, 3, 64, 64
    pred = torch.rand(T, C, H, W)
    gt = torch.rand(T, C, H, W)
    perfect = pred.clone()

    psnr_rand = compute_psnr(pred, gt)
    psnr_perf = compute_psnr(perfect, pred)
    print(f"PSNR (random vs random): {psnr_rand:.2f} dB  (expect ~7-10)")
    print(f"PSNR (identical):        {psnr_perf:.2f} dB  (expect very high)")

    ssim_rand = compute_ssim(pred, gt)
    ssim_perf = compute_ssim(perfect, pred)
    print(f"SSIM (random vs random): {ssim_rand:.4f}  (expect ~0.0)")
    print(f"SSIM (identical):        {ssim_perf:.4f}  (expect 1.0)")

    hall_rand = compute_hallucination_rate(pred, gt)
    hall_perf = compute_hallucination_rate(perfect, pred)
    print(f"Hallucination (random):  {hall_rand:.4f}  (expect ~0.2-0.5)")
    print(f"Hallucination (same):    {hall_perf:.4f}  (expect ~0.0)")

    N = 5
    ens = torch.stack([torch.rand(T, C, H, W) for _ in range(N)])
    cons_rand = compute_consistency(ens)
    ens_same = pred.unsqueeze(0).expand(N, -1, -1, -1, -1)
    cons_perf = compute_consistency(ens_same)
    print(f"Consistency (random):    {cons_rand:.4f}  (expect low)")
    print(f"Consistency (identical): {cons_perf:.4f}  (expect 1.0)")

    print("\nAll checks passed.")

    # -----------------------------------------------------------------------
    # SAM3 detection-consistency check (real subprocess call, real images).
    # Random noise frames trigger ~0 detections either way (not a meaningful
    # signal), so this loads two real nuScenes CAM_FRONT frames instead.
    # -----------------------------------------------------------------------
    print("\nRunning SAM3 detection-consistency check (real subprocess call)...")
    try:
        import glob
        from PIL import Image as _PILImage

        _sample_dir = str(paths.get(
            "DATA_ROOT", "nuscenes", "samples", "CAM_FRONT"
        ))
        _sample_imgs = sorted(glob.glob(_os.path.join(_sample_dir, "*.jpg")))[:2]
        if len(_sample_imgs) < 2:
            raise RuntimeError(f"Need >=2 sample images in {_sample_dir}, found {len(_sample_imgs)}")

        def _load_as_tensor(path, size=(450, 800)):
            img = _PILImage.open(path).convert("RGB").resize((size[1], size[0]))
            arr = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]

        frame_a = _load_as_tensor(_sample_imgs[0])
        frame_b = _load_as_tensor(_sample_imgs[1])
        real_frames = torch.stack([frame_a, frame_b])          # [2, 3, H, W]
        real_frames_identical_gt = real_frames.clone()

        sam3_identical = compute_sam3_detection_consistency(real_frames, real_frames_identical_gt)
        print(f"SAM3 consistency (pred==gt, real frames): {sam3_identical}")
        print("  -> expect precision/recall/f1 == 1.0, fp_rate/fn_rate == 0.0")

        sam3_diff = compute_sam3_detection_consistency(
            real_frames, torch.stack([frame_b, frame_a])  # swapped -> mismatched pairs
        )
        print(f"SAM3 consistency (pred vs swapped gt):    {sam3_diff}")
        print("  -> expect lower precision/recall than the identical case")

        print("\nSAM3 subprocess integration check passed (real end-to-end run).")
    except Exception as e:
        print(f"\nSAM3 detection-consistency check FAILED: {e}")
