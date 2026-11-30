"""Back-to-back clip lists for the real weather conditions.

Vista's own annotation file is a training sample list: it slides the 2 s window forward in
0.5 s steps, so consecutive clips share three quarters of their frames and the same cars
appear in four of them. Fine for multiplying training samples, wrong for measurement, since
the sign test we report counts clips and assumes they are independent.

`--spread` in eval_pipeline.py avoids the overlap but picks an even stride over the whole
list, which leaves gaps: asking for 131 rain clips out of 864 gives a 3 s stride and skips a
third of the footage. This instead walks each drive in time order and keeps a clip only once
the previous kept clip has finished, so the windows sit exactly end to end and cover every
second of video the condition has.

Writes one manifest per condition in the same shape the rest of the pipeline reads
(eval_pipeline.py accepts it).

Waymo needs none of that filtering. Every Waymo frame is annotated, so a
clip need not start on a keyframe, and the segment's own frames can be tiled directly: 25 at
a time with a stride of 24. Neighbours share exactly one frame, the later clip's frame 0,
which is never scored, so nothing is counted twice and nothing is skipped. That argument does
not carry back to nuScenes, whose keyframes sit 5 or 6 frames apart rather than every 6th
frame (see make_manifests_tiled.py). A window holding a dropped camera frame spans more than
2.4 s of world time and is left out rather than kept. Waymo manifests name their dataset.

Usage:
  python make_manifests.py --vista_dir Vista --nuscenes_root .
  python make_manifests.py --dataset waymo --waymo_root /path/waymo_vista [--per_segment 2]
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root and core/
for _p in (_r, _os.path.join(_r, "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CONDITIONS = ("night", "rain", "clear")


def back_to_back(clips, ep):
    """Keep clips whose 2 s windows do not overlap, walking each drive in time order."""
    by_drive = collections.defaultdict(list)
    for c in clips:
        by_drive[ep._scene_prefix_from_path(c["frames"][0])].append(c)

    kept = []
    for drive in sorted(by_drive):
        cs = sorted(by_drive[drive], key=lambda c: ep._timestamp_from_path(c["frames"][0]))
        last_end = -1
        for c in cs:
            # >= on purpose: a clip may start on the previous clip's last frame, which is the later clip's frame 0 and
            # is never scored, so nothing is counted twice.
            if ep._timestamp_from_path(c["frames"][0]) >= last_end:
                kept.append(c)
                last_end = ep._timestamp_from_path(c["frames"][-1])
    return kept


CLIP_LEN, WAYMO_STRIDE = 25, 24
MAX_FRAME_GAP_S = 0.15        # Waymo runs at 10 Hz; a 0.2 s step is one dropped frame
# (weather, time_of_day) a manifest keeps; None keeps every segment, each clip labelled with its
# own condition so a report over the whole split can still be broken down afterwards
WAYMO_CONDITIONS = {"night": ("sunny", "Night"), "clear": ("sunny", "Day"), "all": None}


def waymo_condition(meta):
    if meta["weather"] == "rain":
        return "rain"
    return {"Day": "day", "Night": "night", "Dawn/Dusk": "dawn_dusk"}[meta["time_of_day"]]


def write_manifest(path, obj, overwrite):
    """Refuse to replace a manifest that runs and reports may already be reading."""
    if os.path.exists(path) and not overwrite:
        sys.exit(f"{path} exists; running jobs and reports may depend on it. Pass --overwrite "
                 f"to replace it, or --suffix to write beside it.")
    with open(path, "w") as f:
        json.dump(obj, f)


def tile_segment(frames, stamp):
    """25-frame windows at stride 24 over one segment, dropping any that hold a dropped frame."""
    kept, dropped = [], 0
    for i in range(0, len(frames) - CLIP_LEN + 1, WAYMO_STRIDE):
        win = frames[i:i + CLIP_LEN]
        if max((stamp(b) - stamp(a)) / 1e6 for a, b in zip(win, win[1:])) > MAX_FRAME_GAP_S:
            dropped += 1
            continue
        kept.append((i, win))
    return kept, dropped


def evenly(items, k):
    """k items spread across the list rather than its first k, so a short run still spans it."""
    if not k or k >= len(items):
        return items
    if k == 1:
        return [items[len(items) // 2]]
    return [items[round(j * (len(items) - 1) / (k - 1))] for j in range(k)]


def waymo_manifests(args):
    from dataset_adapters import WaymoAdapter, _stamp

    wa = WaymoAdapter(args.waymo_root)
    os.makedirs(args.out_dir, exist_ok=True)
    rain = sum(1 for m in wa.segments.values() if m["weather"] == "rain")
    print(f"{len(wa.segments)} extracted segments, {rain} rain (no rain arm is built)")

    for cond, keep in WAYMO_CONDITIONS.items():
        segs = sorted(s for s, m in wa.segments.items()
                      if keep is None or (m["weather"], m["time_of_day"]) == keep)
        clips, n_dropped, shared, scored, eligible, steps = [], 0, [], 0, 0, []
        for seg in segs:
            frames = wa.drive_frames(seg)
            steps += [(_stamp(b) - _stamp(a)) / 1e6 for a, b in zip(frames, frames[1:])]
            tiles, dropped = tile_segment(frames, _stamp)
            n_dropped += dropped
            # the two properties the stride is chosen for, measured on the full tiling
            for (_, a), (_, b) in zip(tiles, tiles[1:]):
                shared.append(len(set(a) & set(b)))
            scored_frames = {f for _, w in tiles for f in w[1:]}
            scored += len(scored_frames)
            eligible += len(frames) - 1
            for _, w in evenly(tiles, args.per_segment):
                clips.append({"frames": w, "segment": seg,
                              "condition": waymo_condition(wa.segments[seg])})

        fps = 1 / sorted(steps)[len(steps) // 2] if steps else 0.0
        out = os.path.join(args.out_dir, f"manifest_waymo_{cond}{args.suffix}.json")
        write_manifest(out, {"dataset": "waymo", "fps": round(fps, 2), "stride": WAYMO_STRIDE,
                             "clips": clips}, args.overwrite)
        print(f"{cond:<6} {len(segs)} segments -> {len(clips)} clips "
              f"({n_dropped} windows dropped for a missing frame) | full tiling: neighbours "
              f"share {collections.Counter(shared)} frames, {scored}/{eligible} scorable frames "
              f"covered, median {fps:.2f} Hz  ->  {out}")
        if keep is None:
            by = collections.Counter(c["condition"] for c in clips)
            segs_by = collections.Counter(waymo_condition(wa.segments[s]) for s in segs)
            print("       by condition: " + ", ".join(
                f"{k} {by[k]} clips / {segs_by[k]} segments" for k in sorted(by)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("nuscenes", "waymo"), default="nuscenes")
    ap.add_argument("--vista_dir")
    ap.add_argument("--nuscenes_root")
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--waymo_root")
    ap.add_argument("--per_segment", type=int, default=0,
                    help="Waymo: keep this many evenly spaced clips per segment (0 = all)")
    ap.add_argument("--suffix", default="", help="appended to the Waymo manifest names")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace manifests that already exist (the default refuses)")
    args = ap.parse_args()

    if args.dataset == "waymo":
        if not args.waymo_root:
            ap.error("--dataset waymo needs --waymo_root")
        return waymo_manifests(args)
    if not (args.vista_dir and args.nuscenes_root):
        ap.error("nuScenes needs --vista_dir and --nuscenes_root")

    import eval_pipeline as ep
    from nuscenes.utils.splits import val as VAL_SCENES

    ep._NUSC_VERSION = args.nuscenes_version
    cond = ep.drive_conditions(args.nuscenes_root, args.nuscenes_version)
    with open(os.path.join(args.vista_dir, "annos/nuScenes_val.json")) as f:
        all_clips = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    for weather in CONDITIONS:
        keep = {p for p, (name, desc) in cond.items()
                if name in VAL_SCENES and ep.classify_weather(desc) == weather}
        pool = [c for c in all_clips
                if ep._scene_prefix_from_path(c["frames"][0]) in keep
                and os.path.exists(os.path.join(args.nuscenes_root, c["frames"][0]))]
        kept = back_to_back(pool, ep)

        drives = sorted({ep._scene_prefix_from_path(c["frames"][0]) for c in kept})
        out = os.path.join(args.out_dir, f"manifest_{weather}_btb.json")
        write_manifest(out, [{"frames": c["frames"]} for c in kept], args.overwrite)

        # the gap report is the check that matters: anything under 2.00 s means two clips
        # share frames and the clip count overstates the sample
        gaps = []
        by_drive = collections.defaultdict(list)
        for c in kept:
            by_drive[ep._scene_prefix_from_path(c["frames"][0])].append(c)
        for d, cs in by_drive.items():
            ts = [ep._timestamp_from_path(c["frames"][0]) for c in cs]
            gaps += [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
        print(f"{weather:<7} {len(pool):>5} anno clips -> {len(kept):>4} back to back, "
              f"{len(drives)} drive(s), "
              f"min gap {min(gaps):.2f} s, "
              f"{sum(1 for g in gaps if g < 1.999)} overlapping  ->  {out}")


if __name__ == "__main__":
    main()
