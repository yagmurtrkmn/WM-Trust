"""What the pipeline needs from a dataset beyond frames on disk: which dataset a clip list
belongs to, and the ground-truth boxes for its frames in Vista's 1024x576 frame.

nuScenes uses eval_pipeline's devkit handle (get_nusc). Waymo is added beside it here, reading the files
waymo_extract.py writes. The two differ in ways the callers should know about:

  nuScenes  GT on the 2 Hz keyframes only, amodal 3D boxes projected into the image
  Waymo     GT on every frame, human-drawn 2D boxes that never leave the image

The dataset is read from the clip manifest, never from a flag. `--nuscenes_version` showed
what a forgettable flag costs: a run that loads the wrong annotations and still completes.

Named dataset_adapters, not datasets, because the script directory sits first on sys.path and
a local datasets.py would shadow the HuggingFace package for every library that imports it.
"""

import json
import os

VISTA_W, VISTA_H = 1024, 576

# nuScenes keeps boxes above 400 px^2 in its native 1600x900 frame. Vista's frame is a uniform
# 0.64 scale of that, so the same rule there is 400 * 0.64^2, and stating it in Vista's frame
# is what lets one threshold apply to a camera with a different native size.
MIN_BOX_AREA_VISTA = 400 * (VISTA_W / 1600) ** 2          # 163.84

WAYMO_TYPE = {1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}

# The classes both datasets label without ambiguity. Everything else becomes an ignore box:
# a detection on it is neither a hit nor a false positive, so a class one dataset labels and
# the other does not cannot move precision on one side only.
COMMON_WAYMO = {1: "vehicle", 2: "pedestrian"}
COMMON_NUSCENES = {
    "vehicle.car": "vehicle", "vehicle.truck": "vehicle", "vehicle.bus.bendy": "vehicle",
    "vehicle.bus.rigid": "vehicle", "vehicle.trailer": "vehicle",
    "vehicle.construction": "vehicle", "vehicle.emergency.ambulance": "vehicle",
    "vehicle.emergency.police": "vehicle",
    "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
}


def load_clip_manifest(path):
    """-> (clips as [{"frames": [...]}], dataset name).

    A bare list is nuScenes: every manifest written before Waymo has that shape, and they
    must keep working. A dict names its dataset, e.g. {"dataset": "waymo", "clips": [...]}.
    """
    with open(path) as f:
        man = json.load(f)
    if isinstance(man, dict):
        dataset, clips = man["dataset"], man["clips"]
    else:
        dataset, clips = "nuscenes", man
    if dataset not in ("nuscenes", "waymo"):
        raise ValueError(f"{path}: unknown dataset {dataset!r}")
    return [{"frames": c["frames"]} if isinstance(c, dict) else {"frames": c} for c in clips], dataset


def crop_box(box, native_w, native_h, tw=VISTA_W, th=VISTA_H):
    """A native-pixel box carried through the same centre crop and resize as the image.

    Mirrors load_img in run_vista_one_round and _crop_resize in load_raw_gt_frames: crop the
    longer side to tw:th about the centre, then scale. For Waymo's 1920x1280 that is rows
    100..1180. Returns None when nothing of the box survives the crop.
    """
    x0 = y0 = 0
    cw, ch = native_w, native_h
    if native_w / native_h > tw / th:
        cw = int(tw / th * native_h)
        x0 = (native_w - cw) // 2
    elif native_w / native_h < tw / th:
        ch = int(th / tw * native_w)
        y0 = (native_h - ch) // 2
    sx, sy = tw / cw, th / ch
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, (x1 - x0) * sx), min(float(tw), (x2 - x0) * sx)
    y1, y2 = max(0.0, (y1 - y0) * sy), min(float(th), (y2 - y0) * sy)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


# Where nuScenes' keyframes nominally fall in a 25-frame clip. Waymo is annotated on every frame,
# and is scored at these same offsets so both datasets are measured at the same horizons and
# SAM3 does the same work per clip. (Real nuScenes keyframes drift by a frame, e.g. 0, 6, 12,
# 17, 23; nuScenes keeps using its actual keyframes.)
KEYFRAME_OFFSETS = (0, 6, 12, 18, 24)


# Waymo is annotated on every frame, so every frame is scored; WAYMO_FRAMES=keyframes uses the nuScenes offsets above.
WAYMO_FRAMES = os.environ.get("WAYMO_FRAMES", "all")


def frames_to_score(aligned, dataset, limit=5, skip_empty=True):
    """Which indices of an aligned-GT dict a report scores.

    nuScenes reproduces what each script already did: the first `limit` annotated frames,
    with or without the empty ones. Taking "the first five annotated" on Waymo would mean
    t = 0..4, the first 0.4 s of every clip, and dropping empty frames would hide every
    false positive SAM3 draws on an empty road. Waymo therefore scores all of its frames,
    empty ones included, or the nuScenes keyframe offsets when WAYMO_FRAMES=keyframes.
    """
    if dataset == "waymo":
        if WAYMO_FRAMES == "keyframes":
            return [t for t in KEYFRAME_OFFSETS if t in aligned]
        return sorted(aligned)
    return [t for t in sorted(aligned) if aligned[t] or not skip_empty][:limit]


def load_vista_frame(path, tw=VISTA_W, th=VISTA_H):
    """A camera frame as Vista sees it: centre crop to tw:th, then resize, as a PIL image.

    Same arithmetic as load_img in eval_pipeline.run_vista_one_round. nuScenes is already
    16:9, so for it this is the plain resize the scripts used before.
    """
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h > tw / th:
        cw = int(tw / th * h)
        im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    elif w / h < tw / th:
        ch = int(th / tw * w)
        im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
    return im.resize((tw, th), Image.LANCZOS)


def _stamp(relpath):
    return int(os.path.basename(relpath).split("__CAM_FRONT__")[1][:-4])


def _segment(relpath):
    return os.path.basename(relpath).split("__CAM_FRONT__")[0]


# which Waymo boxes count as ground truth: "lidar" (projected_lidar_box, 3D cuboids projected into the image,
# as nuScenes gives; the default) or "camera" (camera_box, tight 2D boxes). Read from the environment.
WAYMO_GT_SOURCE = os.environ.get("WAYMO_GT", "lidar")
WAYMO_SIGN = 3   # only in the lidar labels; nuScenes has no sign class and SAM3 is never asked for one


class WaymoAdapter:
    """GT for clips cut from the tree waymo_extract.py writes."""

    name = "waymo"

    def __init__(self, root, gt_source=None):
        self.root = root
        self.gt_source = gt_source or WAYMO_GT_SOURCE
        if self.gt_source not in ("lidar", "camera"):
            raise ValueError(f"WAYMO_GT must be lidar or camera, got {self.gt_source!r}")
        self.gt_dir = "gt_lidar" if self.gt_source == "lidar" else "gt"
        with open(os.path.join(root, "segments.json")) as f:
            self.segments = json.load(f)
        self._gt = {}

    def _frames(self, segment):
        if segment not in self._gt:
            with open(os.path.join(self.root, self.gt_dir, segment + ".json")) as f:
                g = json.load(f)
            self._gt[segment] = ({fr["ts"]: fr["boxes"] for fr in g["frames"]}, g["native_wh"])
        return self._gt[segment]

    def drive_frames(self, segment):
        by_ts, _ = self._frames(segment)
        return [os.path.join("samples", "CAM_FRONT", f"{segment}__CAM_FRONT__{ts}.jpg")
                for ts in sorted(by_ts)]

    def gt_objects(self, frame_relpaths, tw=VISTA_W, th=VISTA_H):
        """{index: [{"box", "id", "type", "common"}]} for every frame, in Vista's frame.

        Every frame is present, including frames whose list is empty: on Waymo an empty list
        means the labellers saw nothing, not that the frame went unlabelled.
        """
        out = {}
        for i, rel in enumerate(frame_relpaths):
            by_ts, (nw, nh) = self._frames(_segment(rel))
            objs = []
            for b in by_ts[_stamp(rel)]:
                if b["type"] == WAYMO_SIGN:
                    continue
                box = crop_box(b["box"], nw, nh, tw, th)
                if box is None or (box[2] - box[0]) * (box[3] - box[1]) <= MIN_BOX_AREA_VISTA:
                    continue
                objs.append({"box": box, "id": b["id"], "type": WAYMO_TYPE.get(b["type"], "unknown"),
                             "common": COMMON_WAYMO.get(b["type"], "ignore")})
            out[i] = objs
        return out

    def gt_boxes(self, frame_relpaths, tw=VISTA_W, th=VISTA_H):
        """Same contract as eval_pipeline.get_aligned_real_gt: {index: [[x1, y1, x2, y2], ...]}."""
        return {i: [o["box"] for o in objs]
                for i, objs in self.gt_objects(frame_relpaths, tw, th).items()}
