#!/usr/bin/env python
"""The clip lists in MANIFEST_DIR/privacy name nuScenes frames and nothing else. build_clip_sets.py and
make_pairs.py rebuild the full rows (scene and log tokens, location, ego motion, command, exposure weight)
from the nuScenes metadata and Vista's annotation files. `check` compares a rebuild with the lists and
exits with an error if any clip differs; `write` makes the lists from a rebuild.

    python clip_names.py check [--sets OUT_ROOT/privacy/clip_sets] [--names MANIFEST_DIR/privacy]
    python clip_names.py write [--sets OUT_ROOT/privacy/clip_sets] [--names MANIFEST_DIR/privacy]

A row of the lists keeps id, member, set, anno_index (the clip's position in Vista's annotation file of
that set), scene (the nuScenes scene name) and frames. pairs.json (clip ids) and matching.csv (clips per
cell) are copied as they are.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from wmtrust import paths

LISTS = ("clip_sets.json", "extra_members.json", "extra_nonmembers.json", "lane0.json", "lane1.json")
AS_IS = ("pairs.json", "matching.csv")
KEEP = ("id", "member", "set", "anno_index", "scene", "frames")


def names(rows):
    return [{k: r[k] for k in KEEP} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "write"])
    ap.add_argument("--sets", default=str(paths.get("OUT_ROOT", "privacy", "clip_sets")))
    ap.add_argument("--names", default=str(paths.get("MANIFEST_DIR", "privacy")))
    args = ap.parse_args()
    sets, lists = Path(args.sets), Path(args.names)
    if args.command == "write":
        lists.mkdir(parents=True, exist_ok=True)
        for f in LISTS:
            (lists / f).write_text(json.dumps(names(json.loads((sets / f).read_text())), indent=0) + "\n")
        for f in AS_IS:
            shutil.copyfile(sets / f, lists / f)
        print("->", lists)
        return
    bad = []
    for f in LISTS:
        rebuilt, listed = names(json.loads((sets / f).read_text())), json.loads((lists / f).read_text())
        same = rebuilt == listed
        print(f"{f}: {len(rebuilt)} clips rebuilt, {len(listed)} listed, {'same' if same else 'DIFFERENT'}")
        bad += [] if same else [f]
    same = json.loads((sets / "pairs.json").read_text()) == json.loads((lists / "pairs.json").read_text())
    print(f"pairs.json: {'same' if same else 'DIFFERENT'}")
    bad += [] if same else ["pairs.json"]
    same = (sets / "matching.csv").read_text().splitlines() == (lists / "matching.csv").read_text().splitlines()
    print(f"matching.csv: {'same' if same else 'DIFFERENT'}")
    bad += [] if same else ["matching.csv"]
    if bad:
        sys.exit(f"the rebuilt clip sets differ from {lists}: {bad}")
    print("CLIP SETS OK")


if __name__ == "__main__":
    main()
