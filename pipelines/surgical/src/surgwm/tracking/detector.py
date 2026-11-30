"""SAM 3 concept detection and its calibration against the SAR-RARP50 masks (Phase 0).

Before any detector is used on generated video it is scored on REAL annotated frames: a missed
detection cannot be told apart from "the object disappeared", nor a false one from "the model
invented an object". Per concept phrase: presence precision / recall over 19 confidence thresholds
(0.05 ... 0.95), mask IoU at threshold 0.5, the best-F1 operating point, and a verdict (usable for
claims only at precision and recall >= 0.7). SAM 3 failed this (see the hallucination README), so
the study tracks with SAM 2 instead.

Frames and masks go through the deployment transform (1280x720, crop 704 rows). Classes 1/2/3
(clasper, wrist, shaft) merge into one instrument concept. A class counts as present only above
0.01% of the frame. Videos 41-45 are the dev split, 46-50 the held-out split.

``MockDetector`` derives detections from the ground truth with set miss and false-positive rates;
with both at 0 the calibration must report precision = recall = 1.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from surgwm.data.sarrarp50 import ANNOTATION_STEP, H_SCALE, H, W, source_video, transform, video_dir
from surgwm.io.video import tool

DEV_VIDEOS = [f"video_{i}" for i in range(41, 46)]
TEST_VIDEOS = [f"video_{i}" for i in range(46, 51)]

# concept phrase -> ground-truth class ids (union). 1/2/3 are parts of one instrument; SAM 3 returns
# the whole tool for any of them.
CONCEPTS = {
    "robotic surgical instrument": (1, 2, 3),
    "curved surgical needle": (4,),
    "suture thread": (5,),
    "suction irrigator": (6,),
    "needle driver": (7,),
    "surgical clip": (8,),
    "catheter": (9,),
}

MIN_AREA_FRAC = 1e-4  # 0.01% of the frame (~90 px at 1280x704): smaller annotations are not targets
THRESHOLDS = np.linspace(0.05, 0.95, 19)
IOU_THRESHOLD = 0.5
USABLE_P = USABLE_R = 0.7  # pre-registered bar for "usable for claims"
OP_LEVEL = 0.95  # operating points: precision >= 0.95 (emergence, count), recall >= 0.95 (disappearance)


@dataclass
class Instance:
    mask: np.ndarray  # bool (H, W)
    score: float  # detector confidence in [0, 1]


class Detector(Protocol):
    def detect(self, image: np.ndarray, concept: str) -> list[Instance]:
        """image: uint8 RGB (H, W, 3). Returns all instances of ``concept``."""
        ...


class SAM3Detector:
    """Promptable concept segmentation with Meta's ``sam3`` package (image API).

    ``set_image`` runs the vision backbone once and caches it; ``set_text_prompt`` reuses it for
    every concept, so 7 concepts cost one backbone pass. Call ``set_image`` before ``detect`` when
    scoring several concepts on one frame; ``detect`` encodes the image itself otherwise.

    Import cv2 before this class loads sam3: in the SAM 2 / SAM 3 environment, importing sam3 first
    breaks cv2's libtiff.
    """

    def __init__(self, model_id: str = "facebook/sam3", device: str = "cuda", score_threshold: float = 0.0):
        self.model_id, self.device = model_id, device
        self.score_threshold = score_threshold  # keep 0.0; thresholds are swept at scoring time
        self._proc = None
        self._state = None
        self._state_key = None

    def _load(self):
        if self._proc is not None:
            return
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(device=self.device, load_from_HF=True)
        self._proc = Sam3Processor(model, device=self.device, confidence_threshold=self.score_threshold)

    @staticmethod
    def _as_pil(image: np.ndarray):
        """Sam3Processor reads an ndarray's size as ``shape[-2:]`` (channels first); an HWC array
        would silently become height=W, width=3. PIL takes the right path (``image.size``)."""
        from PIL import Image

        return Image.fromarray(np.ascontiguousarray(image))

    def set_image(self, image: np.ndarray, key=None):
        """Encode ``image`` once; later ``detect`` calls reuse the backbone."""
        self._load()
        self._state = self._proc.set_image(self._as_pil(image))
        self._state_key = key if key is not None else id(image)

    def detect(self, image: np.ndarray, concept: str) -> list[Instance]:
        self._load()
        key = id(image)
        if self._state is None or (self._state_key not in (key, None) and self._state_key != key):
            self.set_image(image, key=key)
        out = self._proc.set_text_prompt(concept, self._state)
        masks, scores = out.get("masks"), out.get("scores")
        if masks is None or scores is None or len(scores) == 0:
            return []
        h, w = image.shape[:2]
        arr = masks.detach().cpu().numpy()
        # SAM 3 returns (N, 1, H, W); accept (N, H, W) / (H, W) too
        if arr.size % (h * w) != 0:
            return []
        arr = arr.reshape(-1, h, w).astype(bool)
        s = scores.detach().cpu().numpy().reshape(-1)
        n = min(len(arr), len(s))
        return [Instance(mask=arr[i], score=float(s[i])) for i in range(n)]


class MockDetector:
    """Detections derived from the ground truth with controlled corruption, to test the scorer.

    ``gt_lookup(concept)`` returns the current frame's mask of the concept, or None if absent. A
    present object is detected with probability 1 - miss_rate (score uniform in [0.6, 0.99]); a
    40x40 false blob is added with probability fp_rate (score uniform in [0.3, 0.7]).
    """

    def __init__(self, gt_lookup, miss_rate=0.0, fp_rate=0.0, jitter_px=0, seed=0):
        self.gt_lookup = gt_lookup
        self.miss_rate, self.fp_rate = miss_rate, fp_rate
        self.jitter_px = jitter_px
        self.rng = np.random.default_rng(seed)

    def detect(self, image: np.ndarray, concept: str) -> list[Instance]:
        gt = self.gt_lookup(concept)
        out: list[Instance] = []
        if gt is not None and gt.any() and self.rng.random() >= self.miss_rate:
            m = gt.copy()
            if self.jitter_px:
                k = np.ones((self.jitter_px, self.jitter_px), np.uint8)
                m = cv2.dilate(m.astype(np.uint8), k).astype(bool)
            out.append(Instance(mask=m, score=float(self.rng.uniform(0.6, 0.99))))
        if self.rng.random() < self.fp_rate:
            h, w = image.shape[:2]
            m = np.zeros((h, w), bool)
            y, x = self.rng.integers(0, h - 40), self.rng.integers(0, w - 40)
            m[y : y + 40, x : x + 40] = True
            out.append(Instance(mask=m, score=float(self.rng.uniform(0.3, 0.7))))
        return out


# ----------------------------------------------------------------------------------- data


def load_masks(video: str) -> dict[int, np.ndarray]:
    """Annotated frame number -> class-id map after the deployment transform."""
    out = {}
    for p in sorted((video_dir(video) / "segmentation").glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        if m.ndim == 3:
            m = m[..., 0]
        out[int(p.stem)] = transform(m, nearest=True)
    return out


def load_annotated_frames(video: str, frame_ids: list[int]) -> dict[int, np.ndarray]:
    """Decode the annotated frames (every 60th) after the deployment transform, RGB.

    ffmpeg selects every 60th frame and the i-th decoded frame is paired with the i-th sorted id,
    which holds because the annotations start at frame 0 with no gaps (true for every test video).
    """
    step = ANNOTATION_STEP
    if any(f % step for f in frame_ids):  # irregular spacing: decode every frame
        step = None
    vf = (
        f"select='not(mod(n\\,{step}))',scale={W}:{H_SCALE},crop={W}:{H}"
        if step
        else f"scale={W}:{H_SCALE},crop={W}:{H}"
    )
    raw = subprocess.run(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(source_video(video)),
            "-vf",
            vf,
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    n = len(raw) // (H * W * 3)
    arr = np.frombuffer(raw[: n * H * W * 3], np.uint8).reshape(n, H, W, 3)
    ids = sorted(frame_ids)
    return {fid: arr[i] for i, fid in enumerate(ids) if i < n}


# ----------------------------------------------------------------------------------- scoring


def score_frame(
    pred: list[Instance], gt_mask: np.ndarray, present: bool, thresholds=THRESHOLDS
) -> list[dict]:
    """Per threshold: presence TP / FP / FN / TN of one frame and concept, and the IoU of the union
    of kept detections when the object is both detected and present."""
    rows = []
    for t in thresholds:
        keep = [p for p in pred if p.score >= t]
        detected = len(keep) > 0
        iou = np.nan
        if detected and present:
            union_pred = np.zeros_like(gt_mask, bool)
            for p in keep:
                if p.mask.shape != gt_mask.shape:  # skip malformed masks
                    continue
                union_pred |= p.mask
            inter = np.logical_and(union_pred, gt_mask).sum()
            uni = np.logical_or(union_pred, gt_mask).sum()
            iou = inter / uni if uni else np.nan
        rows.append(
            {
                "t": float(t),
                "tp": int(detected and present),
                "fp": int(detected and not present),
                "fn": int((not detected) and present),
                "tn": int((not detected) and not present),
                "n_inst": len(keep),
                "iou": float(iou) if not np.isnan(iou) else None,
            }
        )
    return rows


class Calibration:
    """Running presence counts per concept and threshold, and IoUs at threshold 0.5."""

    def __init__(self, concepts=CONCEPTS, thresholds=THRESHOLDS, min_area_frac=MIN_AREA_FRAC):
        self.concepts, self.thresholds = concepts, thresholds
        self.min_area = min_area_frac * W * H
        self.min_area_frac = min_area_frac
        self.acc = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}))
        self.ious = defaultdict(list)
        self.n_frames = 0
        self.current = {}  # concept -> gt mask of the frame being scored (MockDetector's lookup)

    def mock(self, miss_rate=0.0, fp_rate=0.0) -> MockDetector:
        """A MockDetector that reads this calibration's current ground truth."""
        return MockDetector(lambda c: self.current.get(c), miss_rate, fp_rate)

    def add(self, det, img: np.ndarray, cls_map: np.ndarray, key=None) -> None:
        """Score one annotated frame for every concept."""
        self.n_frames += 1
        if hasattr(det, "set_image"):  # encode the backbone once for all concepts
            det.set_image(img, key=key)
        for concept, class_ids in self.concepts.items():
            gt = np.isin(cls_map, class_ids)
            present = gt.sum() >= self.min_area
            self.current[concept] = gt if present else None
            for row in score_frame(det.detect(img, concept), gt, present, self.thresholds):
                a = self.acc[concept][row["t"]]
                for k in ("tp", "fp", "fn", "tn"):
                    a[k] += row[k]
                if row["iou"] is not None and abs(row["t"] - IOU_THRESHOLD) < 1e-9:
                    self.ious[concept].append(row["iou"])

    def summary(self, split: str, detector: str) -> dict:
        """The calibration file: PR curve, best-F1 point, IoU, operating points, verdict per concept."""
        out = {
            "split": split,
            "detector": detector,
            "frames": self.n_frames,
            "min_area_frac": self.min_area_frac,
            "concepts": {},
        }
        for concept in self.concepts:
            curve = []
            for t in sorted(self.acc[concept]):
                a = self.acc[concept][t]
                p = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else float("nan")
                r = a["tp"] / (a["tp"] + a["fn"]) if a["tp"] + a["fn"] else float("nan")
                f1 = 2 * p * r / (p + r) if p and r and not np.isnan(p * r) else float("nan")
                curve.append({"threshold": t, "precision": p, "recall": r, "f1": f1, **a})
            valid = [c for c in curve if not np.isnan(c["f1"])]
            best = max(valid, key=lambda c: c["f1"]) if valid else None
            # "the class never occurs" and "the detector returned nothing" both give NaN F1 but mean
            # opposite things
            gt_positives = curve[0]["tp"] + curve[0]["fn"] if curve else 0
            any_detection = any(c["tp"] + c["fp"] for c in curve)
            if best is None:
                reason = (
                    "gt-absent"
                    if gt_positives == 0
                    else "NO DETECTIONS"
                    if not any_detection
                    else "undefined"
                )
            else:
                reason = None
            iou = float(np.mean(self.ious[concept])) if self.ious[concept] else None
            hi_p = max(
                (c for c in valid if c["precision"] >= OP_LEVEL), key=lambda c: c["recall"], default=None
            )
            hi_r = max(
                (c for c in valid if c["recall"] >= OP_LEVEL), key=lambda c: c["precision"], default=None
            )
            usable = bool(best and best["recall"] >= USABLE_R and best["precision"] >= USABLE_P)
            out["concepts"][concept] = {
                "classes": self.concepts[concept],
                "curve": curve,
                "best_f1": best,
                "iou_at_0.5": iou,
                "op_high_precision": hi_p,
                "op_high_recall": hi_r,
                "usable_for_claims": usable,
                "no_result_reason": reason,
                "gt_positive_frames": gt_positives,
            }
        return out
