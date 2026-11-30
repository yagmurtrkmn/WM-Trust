"""SAR-RARP50 test split: layout, constants, labels, masks, and the deployment transform.

Layout (``paths.sarrarp50()``)::

    video_41 ... video_50/
        video_left.avi           1920x1080 at 60 fps, left endoscope channel
        action_continuous.txt    "start,end,class" per row, source frame numbers, 0-based classes
        segmentation/000000060.png ...   1 Hz instrument masks (one every 60 frames), grey value = class

Deployment transform: the model sees 1280x704 frames. Every frame, ground-truth clip and mask goes
1920x1080 -> 1280x720 (INTER_AREA; masks INTER_NEAREST) -> centre crop of 704 rows. ffmpeg does the
same for frames and clips with ``VF``. A clip is 93 frames at 16 fps (5.81 s, 348 source frames).
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from surgwm import paths
from surgwm.io.video import ffmpeg

FPS_SRC, FPS_GEN, N_FRAMES = 60, 16, 93
SPAN = int(N_FRAMES / FPS_GEN * FPS_SRC)  # 348 source frames of ground truth
MARGIN = 30  # anchor at least 0.5 s into the action
ANNOTATION_STEP = 60  # masks at 1 Hz: every 60th source frame
SRC_W, SRC_H = 1920, 1080
W, H_SCALE, H = 1280, 720, 704
CROP_TOP = (H_SCALE - H) // 2
VF = f"scale={W}:{H_SCALE},crop={W}:{H}"
MIN_INSTANCE_FRAC = 1e-3  # ~900 px at 1280x704: smaller connected components are not instruments

# Action classes as stored in action_continuous.txt (0-based; the dataset README lists them 1-based).
ACTION_LABELS = {
    0: "Other",
    1: "Picking-up the needle",
    2: "Positioning the needle tip",
    3: "Pushing the needle through the tissue",
    4: "Pulling the needle out of the tissue",
    5: "Tying a knot",
    6: "Cutting the suture",
    7: "Returning/dropping the needle",
}
# The four in-vocabulary actions of the model (its SATA training actions), with the short names used
# in every clip name.
ACTIONS = {1: "needleGrasping", 3: "needlePuncture", 4: "suturePulling", 5: "knotting"}

SEGMENTATION_CLASSES = {
    0: "Background",
    1: "Tool clasper",
    2: "Tool wrist",
    3: "Tool shaft",
    4: "Suturing needle",
    5: "Thread",
    6: "Suction tool",
    7: "Needle Holder",
    8: "Clamps",
    9: "Catheter",
}
# Classes 1/2/3 are parts of one instrument (clasper, wrist, shaft); class 7 "Needle Holder" is a whole
# separate instrument. Excluding 7 leaves a large visible tool unmasked where it appears
# (6.3% of the frame in needleGrasping_video_47).
INSTRUMENT, NEEDLE, THREAD = (1, 2, 3, 7), 4, 5
CONCEPT_CLASSES = {
    "instrument": INSTRUMENT,
    "needle": (NEEDLE,),
    "thread": (THREAD,),
    "suction": (6,),
    "clamps": (8,),
}

# Prompts: the prefix of the model's training captions, then one template per action. The actor is
# the instrument nearest the needle (derive_laterality).
PREFIX = "real surgery scene: "
TEMPLATES = {
    1: "the {actor} needle driver passes the needle to the {other} needle driver "
    "above the patient's dorsal venous complex",
    3: "the {actor} needle driver punctures the patient's dorsal venous complex "
    "while the {other} needle driver holds the suture",
    4: "the {actor} needle driver pulls the needle out of the patient's dorsal venous complex, "
    "then passes the needle to the {other} needle driver",
    5: "the {actor} needle driver grasps the suture, then the {actor} and {other} needle drivers "
    "tie a knot over the patient's dorsal venous complex",
}


# ----------------------------------------------------------------------------------- layout


def video_dir(video: str) -> Path:
    """Folder of one procedure, e.g. ``video_dir("video_41")``."""
    return paths.sarrarp50() / video


def source_video(video: str) -> Path:
    """The 60 fps source video of a procedure."""
    return video_dir(video) / "video_left.avi"


def videos() -> list[str]:
    """Procedure folder names in the split, sorted."""
    return [p.name for p in sorted(paths.sarrarp50().glob("video_*")) if p.is_dir()]


def annotated_frames(video: str) -> list[int]:
    """Source frames that have a segmentation mask, sorted."""
    return sorted(int(p.stem) for p in (video_dir(video) / "segmentation").glob("*.png"))


def action_segments(video: str) -> list[tuple[int, int, int]]:
    """(start, end, class) rows of action_continuous.txt, blank lines skipped."""
    rows = (video_dir(video) / "action_continuous.txt").read_text().splitlines()
    return [tuple(int(x) for x in line.split(",")) for line in rows if line.strip()]


def action_at(segments: list[tuple[int, int, int]], frame: int) -> tuple[int | None, int | None, int | None]:
    """(class, start, end) of the segment containing ``frame`` (ends inclusive), or (None, None, None)."""
    for s, e, c in segments:
        if s <= frame <= e:
            return c, s, e
    return None, None, None


def source_to_gen_index(src_frame: int, start_frame: int) -> int:
    """Index in a 16 fps clip starting at ``start_frame`` of the 60 fps source frame ``src_frame``."""
    return int(round((src_frame - start_frame) / FPS_SRC * FPS_GEN))


# ----------------------------------------------------------------------------------- masks


def transform(img: np.ndarray, nearest: bool = False) -> np.ndarray:
    """The deployment transform. Masks MUST use ``nearest``: interpolating class ids invents labels."""
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(img, (W, H_SCALE), interpolation=interp)[CROP_TOP : CROP_TOP + H]


def load_classmap(video: str, frame: int) -> np.ndarray | None:
    """The class-id mask of an annotated frame after the deployment transform, or None."""
    p = video_dir(video) / "segmentation" / f"{frame:09d}.png"
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    return transform(m[..., 0] if m.ndim == 3 else m, nearest=True)  # stored 3-channel, all equal


def gt_mask_at(video: str, frame: int, classes) -> np.ndarray | None:
    """Binary mask of ``classes`` at an annotated source frame (deployment resolution), or None."""
    cmap = load_classmap(video, frame)
    return None if cmap is None else np.isin(cmap, classes)


def instances(mask: np.ndarray) -> list[np.ndarray]:
    """Split a semantic mask into instance masks by 8-connected components of at least
    ``MIN_INSTANCE_FRAC`` of the frame. Both robot arms carry the same class id; seeding them as
    separate objects is what lets SAM 2 track (and count) them independently."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [lab == i for i in range(1, n) if stats[i][4] >= MIN_INSTANCE_FRAC * W * H]


def derive_laterality(cmap: np.ndarray) -> tuple[str | None, str, int]:
    """Side of the acting instrument in a class map: ``(side, method, n_instruments)``, or
    ``(None, reason, n)``.

    The actor is the instrument instance nearest the needle (class 4), else the thread (class 5),
    else the largest instrument; it is "left" if its centroid lies left of every other instrument.
    A single instrument is placed by its centroid against the frame centre.
    """
    inst = np.isin(cmap, INSTRUMENT)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(inst.astype(np.uint8), 8)
    keep = [i for i in range(1, n) if stats[i][4] >= MIN_INSTANCE_FRAC * W * H]
    if not keep:
        return None, "no-instrument", 0
    if len(keep) == 1:
        side = "left" if cent[keep[0]][0] < W / 2 else "right"
        return side, "single-instrument-centroid", 1

    for cls, tag in ((NEEDLE, "needle"), (THREAD, "thread")):
        ref = cmap == cls
        if ref.sum() < 50:
            continue
        # distance from every pixel to the nearest reference pixel
        dist = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
        d = {i: float(dist[lab == i].min()) for i in keep}
        actor = min(d, key=d.get)
        others = [i for i in keep if i != actor]
        side = "left" if cent[actor][0] < min(cent[o][0] for o in others) else "right"
        return side, f"nearest-{tag}", len(keep)

    actor = max(keep, key=lambda i: stats[i][4])
    others = [i for i in keep if i != actor]
    side = "left" if cent[actor][0] < min(cent[o][0] for o in others) else "right"
    return side, "largest-instrument", len(keep)


# ----------------------------------------------------------------------------------- prompts


def other_side(side: str) -> str:
    """The opposite of "left" / "right"."""
    return "left" if side == "right" else "right"


def prompt_for(action_class: int, side: str) -> str:
    """The prompt of an action with its actor on ``side``."""
    return PREFIX + TEMPLATES[action_class].format(actor=side, other=other_side(side))


# ----------------------------------------------------------------------------------- extraction


def extract_frame(video: str, src_frame: int, dst: str | os.PathLike) -> None:
    """Write the source frame as a 1280x704 PNG (seek to ``src_frame / 60`` s, ffmpeg ``VF``)."""
    t = src_frame / FPS_SRC
    ffmpeg(["-ss", f"{t:.6f}", "-i", str(source_video(video)), "-frames:v", "1", "-vf", VF, str(dst)])


def extract_clip(video: str, src_frame: int, dst: str | os.PathLike) -> None:
    """Write the 93-frame, 16 fps, 1280x704 real continuation starting at ``src_frame``."""
    t = src_frame / FPS_SRC
    ffmpeg(
        ["-ss", f"{t:.6f}", "-i", str(source_video(video)), "-t", f"{N_FRAMES / FPS_GEN:.6f}",
         "-vf", f"{VF},fps={FPS_GEN}", str(dst)]
    )  # fmt: skip
