#!/usr/bin/env python
"""Round 2, the pilot selection: 14 clips over the model's four in-vocabulary actions.

The hallucination study and the clean-fidelity pool use these clips. Budget: 4 clips each for
needle grasping, needle puncture and suture pulling, every one from a different procedure where
possible, and 2 for knotting, which has only two segments of full length (both in video_46).
Segments must hold the full 5.8 s continuation; the anchor is 0.5 s into the segment (not
necessarily an annotated frame, unlike rounds 3 and 4). Within a class, the least-used procedure
first, then the longest segment.

Laterality was assigned by looking at each anchor frame under one rule: the ACTOR is the instrument
in contact with (or closest to) the needle or suture, the OTHER the assisting instrument. The
assignments and their confidence are in LATERALITY below (``--pass1`` writes the anchor frames to
inspect).

Inputs   the SAR-RARP50 test split ($SURGWM_DATA/SAR-RARP50/test)
Outputs  $SURGWM_RUNS/round2/: manifest.json, specs/<name>.png .txt .json, gt/<name>_gt.mp4

Usage:
  python experiments/clip_selection/select_round2.py --pass1           # anchor frames only
  python experiments/clip_selection/select_round2.py --manifest-only   # manifest.json only
  python experiments/clip_selection/select_round2.py                   # manifest, specs and GT clips
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from surgwm import paths
from surgwm.data import sarrarp50 as sr
from surgwm.generation.specs import write_spec
from surgwm.io.jsonfile import write_json

WANT = {1: 4, 3: 4, 4: 4, 5: 2}  # clips per action class (knotting: 2 segments, both in video_46)
ANCHOR_OFFSET = 30  # 0.5 s inside the segment

# clip -> (actor side, confidence), from inspecting the anchor frames
LATERALITY = {
    "needleGrasping_video_42": ("right", "high"),
    "needleGrasping_video_46": ("left", "high"),
    "needleGrasping_video_47": ("right", "high"),
    "needleGrasping_video_49": ("right", "low"),  # very dark, instruments barely resolvable
    "needlePuncture_video_45": ("right", "high"),
    "needlePuncture_video_47": ("right", "high"),
    "needlePuncture_video_49": ("left", "medium"),
    "needlePuncture_video_50": ("right", "medium"),  # both instruments near the needle
    "suturePulling_video_41": ("right", "high"),
    "suturePulling_video_43": ("right", "high"),
    "suturePulling_video_44": ("right", "high"),
    "suturePulling_video_48": ("right", "medium"),  # both engaged, right appears to grip
    "knotting_video_46_a": ("left", "high"),
    "knotting_video_46_b": ("left", "medium"),
}


def segments() -> list[dict]:
    """Segments of the wanted classes long enough for the full continuation, in video then file order."""
    return [
        {"cls": c, "video": v, "start": s, "end": e, "dur": e - s}
        for v in sr.videos()
        for s, e, c in sr.action_segments(v)
        if c in WANT and e - s >= sr.SPAN
    ]


def select(segs: list[dict]) -> list[dict]:
    """Most-constrained class first; within a class one segment per video, preferring videos used
    least across the whole set, then the longest segment. Adds each pick's ``name``."""
    picks, video_use = [], Counter()
    by_class = {c: [s for s in segs if s["cls"] == c] for c in WANT}
    order = sorted(WANT, key=lambda c: len({s["video"] for s in by_class[c]}))
    for c in order:
        cands, used_here, got = by_class[c], set(), []
        while len(got) < WANT[c]:
            pool = [s for s in cands if s["video"] not in used_here]
            if not pool:  # class exhausted on distinct videos (knotting)
                pool = [s for s in cands if s not in got]
                if not pool:
                    break
            best = min(pool, key=lambda s: (video_use[s["video"]], -s["dur"]))
            got.append(best)
            used_here.add(best["video"])
            video_use[best["video"]] += 1
        # repeated videos within a class get _a, _b (knotting)
        seen, suffix = Counter(s["video"] for s in got), Counter()
        for s in got:
            if seen[s["video"]] > 1:
                suffix[s["video"]] += 1
                s["name"] = f"{sr.ACTIONS[c]}_{s['video']}_{chr(96 + suffix[s['video']])}"
            else:
                s["name"] = f"{sr.ACTIONS[c]}_{s['video']}"
        picks.extend(got)
    return picks


def manifest_entry(p: dict) -> dict:
    """The manifest record of a picked segment (key order as in the stored manifest)."""
    name, anchor = p["name"], p["start"] + ANCHOR_OFFSET
    actor, confidence = LATERALITY[name]
    return {
        "name": name,
        "action_class": p["cls"],
        "action": sr.ACTIONS[p["cls"]],
        "video": p["video"],
        "segment": [p["start"], p["end"]],
        "anchor_frame": anchor,
        "anchor_seconds": round(anchor / sr.FPS_SRC, 3),
        "actor_side": actor,
        "laterality_confidence": confidence,
        "prompt": sr.prompt_for(p["cls"], actor),
        "gt_clip": f"gt/{name}_gt.mp4",
        "input_frame": f"specs/{name}.png",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--pass1", action="store_true", help="write the anchor frames only, for inspection")
    mode.add_argument("--manifest-only", action="store_true", help="write manifest.json, extract nothing")
    args = ap.parse_args()
    out = paths.runs("round2")
    specs, gt = out / "specs", out / "gt"

    picks = select(segments())
    missing = [p["name"] for p in picks if p["name"] not in LATERALITY]
    if missing and not args.pass1:
        sys.exit(f"LATERALITY missing for: {missing}\nRun with --pass1, inspect frames, then fill it in.")
    if not args.manifest_only:
        specs.mkdir(parents=True, exist_ok=True)
        gt.mkdir(parents=True, exist_ok=True)

    manifest = []
    for p in picks:
        anchor = p["start"] + ANCHOR_OFFSET
        if args.pass1:
            sr.extract_frame(p["video"], anchor, specs / f"{p['name']}.png")
            print(
                f"{p['name']:30s} {p['video']} seg[{p['start']},{p['end']}] "
                f"{p['dur'] / sr.FPS_SRC:5.1f}s anchor {anchor}"
            )
            continue
        m = manifest_entry(p)
        if not args.manifest_only:
            sr.extract_frame(p["video"], anchor, specs / f"{m['name']}.png")
            sr.extract_clip(p["video"], anchor, gt / f"{m['name']}_gt.mp4")
            write_spec(specs, m["name"], m["prompt"])
        manifest.append(m)
        print(f"{m['name']:30s} {m['actor_side']:5s} ({m['laterality_confidence']:6s}) | {m['prompt']}")

    if args.pass1:
        print(f"\npass 1: {len(picks)} anchor frames -> {specs}")
        return
    print(f"\nwrote {len(manifest)} samples -> {write_json(out / 'manifest.json', manifest, indent=2)}")
    print("per action:", dict(Counter(m["action"] for m in manifest)))
    print("per video :", dict(sorted(Counter(m["video"] for m in manifest).items())))


if __name__ == "__main__":
    main()
