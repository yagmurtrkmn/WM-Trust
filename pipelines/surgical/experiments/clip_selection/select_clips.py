#!/usr/bin/env python
"""Select the evaluation clips (rounds 3 and 4) and extract their frames, prompts, specs and ground truth.

Round 3 (50 clips; the robustness stages use it): segments of the four in-vocabulary actions with an
annotated anchor at least 0.5 s into the segment and the full 5.8 s continuation inside it, one
anchor per segment; scarce classes taken whole, the rest filled evenly over procedures.
Round 4 (105 clips; tier A and error propagation): every such segment of the test split. The 50
round-3 clips keep their names, frames, prompts and ground truth (copied from round 3); new clips
continue the ``_b``, ``_c`` ... suffixes of their action and video. The rules are in
``surgwm.data.selection``.

Inputs   the SAR-RARP50 test split ($SURGWM_DATA/SAR-RARP50/test)
Outputs  $SURGWM_RUNS/round3/ and $SURGWM_RUNS/round4/, each with
           manifest.json               one record per clip
           specs/<name>.png .txt .json conditioning frame (1280x704), prompt, Cosmos spec
           gt/<name>_gt.mp4            real continuation, 93 frames at 16 fps

Usage:
  python experiments/clip_selection/select_clips.py --dry-run         # print the selection only
  python experiments/clip_selection/select_clips.py --manifest-only   # write the two manifests only
  python experiments/clip_selection/select_clips.py                   # manifests, specs and GT clips
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter

from surgwm import paths
from surgwm.data import selection as sel
from surgwm.io.jsonfile import write_json


def summary(manifest: list[dict]) -> None:
    """Print the clips per action and per procedure."""
    print("  per action:", dict(Counter(m["action"] for m in manifest)))
    print("  per video :", dict(sorted(Counter(m["video"] for m in manifest).items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the selection, write nothing")
    mode.add_argument("--manifest-only", action="store_true", help="write the manifests, extract nothing")
    args = ap.parse_args()
    extract = not (args.dry_run or args.manifest_only)
    r3, r4 = paths.runs("round3"), paths.runs("round4")

    cands = sel.candidates()
    round3, methods3 = sel.round3_manifest(sel.select(cands))
    print(f"round 3: selected {len(round3)} samples")
    summary(round3)
    print("  laterality:", dict(methods3), "| left/right:", dict(Counter(m["actor_side"] for m in round3)))
    round4, methods4 = sel.round4_manifest(round3, cands)
    print(f"round 4: selected {len(round4)} samples ({sum(m['round'] == 3 for m in round4)} from round 3)")
    summary(round4)
    print("  new laterality:", dict(methods4))
    if args.dry_run:
        return

    if extract:
        for d in (r3, r4):
            (d / "specs").mkdir(parents=True, exist_ok=True)
            (d / "gt").mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(round3):
            sel.extract_sample(m, r3 / "specs", r3 / "gt")
            print(f"round 3 [{i + 1:3d}/{len(round3)}] {m['name']}", flush=True)
    print(f"-> {write_json(r3 / 'manifest.json', round3, indent=2)}")

    if extract:
        for i, m in enumerate(round4):
            name = m["name"]
            if m["round"] == 3:
                for src, dst in (
                    (r3 / "specs" / f"{name}.png", r4 / "specs" / f"{name}.png"),
                    (r3 / "specs" / f"{name}.txt", r4 / "specs" / f"{name}.txt"),
                    (r3 / "specs" / f"{name}.json", r4 / "specs" / f"{name}.json"),
                    (r3 / "gt" / f"{name}_gt.mp4", r4 / "gt" / f"{name}_gt.mp4"),
                ):
                    shutil.copy2(src, dst)
            else:
                sel.extract_sample(m, r4 / "specs", r4 / "gt")
            print(
                f"round 4 [{i + 1:3d}/{len(round4)}] {name}{' (copied)' if m['round'] == 3 else ''}",
                flush=True,
            )
    print(f"-> {write_json(r4 / 'manifest.json', round4, indent=2)}")


if __name__ == "__main__":
    main()
