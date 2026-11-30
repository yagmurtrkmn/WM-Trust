"""Waymo Open v2 parquet -> the nuScenes-shaped tree the rest of the pipeline already reads.

Everything downstream of the manifest was written against nuScenes: frames are JPEGs on disk,
named `<drive>__CAM_FRONT__<micros>.jpg`, and `load_raw_gt_frames` finds a drive's frames by
that prefix and orders them by the timestamp in the name. Writing Waymo in exactly that shape
means the frame loader, the path helpers and the SAM3 subprocess (which reads JPEGs from disk)
all run unchanged, and pyarrow is needed only here, once, on the machine that holds the data.
The camera name in the file name is borrowed on purpose; Waymo calls it FRONT.

Output, per segment:

  <out>/samples/CAM_FRONT/<segment>__CAM_FRONT__<micros>.jpg   original JPEG bytes, 1920x1280
  <out>/gt/<segment>.json      {"frames": [{"ts", "relpath", "boxes": [{"id", "type", "box"}]}]}
  <out>/segments.json          {segment: {"weather", "time_of_day", "location", "n_frames"}}

Boxes are Waymo's human-drawn camera boxes, stored as [x1, y1, x2, y2] in native pixels.
Type codes follow label.proto: 1 vehicle, 2 pedestrian, 3 sign, 4 cyclist.

Stops rather than writes a partial segment if the image, box and stats frame counts disagree.

  python waymo_extract.py --waymo_root DATA_ROOT/waymo/validation \
      --out DATA_ROOT/waymo_vista --segments seg1 seg2 ...
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root and core/
for _p in (_r, _os.path.join(_r, "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os
import sys

import pyarrow.parquet as pq

FRONT = 1
NAME_SEP = "__CAM_FRONT__"


def column(table_or_schema, suffix):
    """The one column whose name ends with `suffix`; v2 prefixes every field with its component."""
    names = getattr(table_or_schema, "schema", table_or_schema).names
    hits = [n for n in names if n.endswith(suffix)]
    if len(hits) != 1:
        sys.exit(f"expected one column ending in {suffix!r}, found {hits} among {names}")
    return hits[0]


def front_images(path):
    schema = pq.read_schema(path)
    cam, ts, img = (column(schema, "key.camera_name"), column(schema, "key.frame_timestamp_micros"),
                    column(schema, "].image"))
    t = pq.read_table(path, columns=[cam, ts, img], filters=[(cam, "=", FRONT)])
    return dict(zip(t.column(ts).to_pylist(), t.column(img).to_pylist()))


def front_boxes(path, id_suffix="key.camera_object_id"):
    """FRONT-camera boxes per timestamp. Works for camera_box and for projected_lidar_box, whose
    rows have the same box fields and differ only in the id column (laser_object_id)."""
    t = pq.read_table(path)
    cam = t.column(column(t, "key.camera_name")).to_pylist()
    ts = t.column(column(t, "key.frame_timestamp_micros")).to_pylist()
    oid = t.column(column(t, id_suffix)).to_pylist()
    cx = t.column(column(t, "box.center.x")).to_pylist()
    cy = t.column(column(t, "box.center.y")).to_pylist()
    sx = t.column(column(t, "box.size.x")).to_pylist()
    sy = t.column(column(t, "box.size.y")).to_pylist()
    typ = t.column(column(t, "].type")).to_pylist()
    out = {}
    for c, s, o, x, y, w, h, k in zip(cam, ts, oid, cx, cy, sx, sy, typ):
        if c != FRONT:
            continue
        out.setdefault(s, []).append(
            {"id": o, "type": int(k), "box": [x - w / 2, y - h / 2, x + w / 2, y + h / 2]})
    return out


def segment_stats(path):
    t = pq.read_table(path)
    first = lambda suffix: t.column(column(t, suffix))[0].as_py()
    return {"weather": first("].weather"), "time_of_day": first("].time_of_day"),
            "location": first("].location"), "n_frames": t.num_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waymo_root", required=True, help="split directory holding the component folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", nargs="+", required=True)
    # --gt_only lidar: write only gt_lidar/<segment>.json (projected_lidar_box, the nuScenes-style 3D boxes) for an
    # already extracted segment, no images.
    ap.add_argument("--gt_only", choices=["lidar"], default=None)
    args = ap.parse_args()

    if args.gt_only == "lidar":
        os.makedirs(os.path.join(args.out, "gt_lidar"), exist_ok=True)
        for seg in args.segments:
            with open(os.path.join(args.out, "gt", seg + ".json")) as f:
                cam = json.load(f)
            lid = front_boxes(os.path.join(args.waymo_root, "projected_lidar_box", seg + ".parquet"),
                              id_suffix="key.laser_object_id")
            stamps = [fr["ts"] for fr in cam["frames"]]
            if not set(lid) <= set(stamps):
                sys.exit(f"{seg}: {len(set(lid) - set(stamps))} lidar frames not among the images. Not writing.")
            frames = [{"ts": fr["ts"], "relpath": fr["relpath"], "boxes": lid.get(fr["ts"], [])}
                      for fr in cam["frames"]]
            with open(os.path.join(args.out, "gt_lidar", seg + ".json"), "w") as f:
                json.dump({"segment": seg, "native_wh": cam["native_wh"], "source": "projected_lidar_box",
                           "frames": frames}, f)
            n = sum(len(b) for b in lid.values())
            print(f"{seg}  lidar {n} boxes on {len(lid)}/{len(stamps)} frames "
                  f"(camera {sum(len(fr['boxes']) for fr in cam['frames'])})")
        return

    img_dir = os.path.join(args.out, "samples", "CAM_FRONT")
    gt_dir = os.path.join(args.out, "gt")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    seg_json = os.path.join(args.out, "segments.json")
    meta = json.load(open(seg_json)) if os.path.exists(seg_json) else {}

    for seg in args.segments:
        comp = lambda c: os.path.join(args.waymo_root, c, seg + ".parquet")
        images = front_images(comp("camera_image"))
        boxes = front_boxes(comp("camera_box"))
        stats = segment_stats(comp("stats"))

        # the three sources describe the same drive; if they disagree on how many frames it
        # has, something upstream is truncated and a partial segment would pass silently
        n_img, n_box, n_stat = len(images), len(boxes), stats["n_frames"]
        if not (n_img == n_stat and set(boxes) <= set(images)):
            sys.exit(f"{seg}: {n_img} front images, {n_box} frames with boxes, {n_stat} stats rows; "
                     f"boxes outside images: {len(set(boxes) - set(images))}. Not writing.")

        frames = []
        for ts in sorted(images):
            rel = os.path.join("samples", "CAM_FRONT", f"{seg}{NAME_SEP}{ts}.jpg")
            with open(os.path.join(args.out, rel), "wb") as f:
                f.write(images[ts])
            frames.append({"ts": ts, "relpath": rel, "boxes": boxes.get(ts, [])})

        with open(os.path.join(gt_dir, seg + ".json"), "w") as f:
            json.dump({"segment": seg, "native_wh": [1920, 1280], "frames": frames}, f)
        meta[seg] = stats

        span = (frames[-1]["ts"] - frames[0]["ts"]) / 1e6
        print(f"{seg}  {stats['time_of_day']:<9} {stats['location']:<14} {n_img} frames over "
              f"{span:.1f} s ({(n_img - 1) / span:.2f} Hz), {n_box} with boxes, "
              f"{sum(len(b) for b in boxes.values())} boxes")

    with open(seg_json, "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
