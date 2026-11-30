#!/usr/bin/env python
"""After packing: check that every frame the study reads is in the packed front-camera file, the frames of
the clip sets (with the two extra sets of the dose-response) and the SSCD index frames of step 0. Exits with
an error when a frame is missing.

    python check_pack_coverage.py
"""
import csv
import gzip
import json

from wmtrust import paths

P = paths.get("OUT_ROOT", "privacy")
idx = json.load(gzip.open(f"{paths.get('DATA_ROOT', 'nuscenes', 'cam_front')}.idx.json.gz", "rt"))
clips = [c for name in ("clip_sets.json", "extra_members.json", "extra_nonmembers.json")
         for c in json.load(open(P / "clip_sets" / name))]
need = {f for c in clips for f in c["frames"]}
index = {r["filename"] for r in csv.DictReader(gzip.open(P / "step0" / "index_frames.csv.gz", "rt"))}
miss_c, miss_i = need - idx.keys(), index - idx.keys()
print(f"packed {len(idx)} frames; clip frames missing {len(miss_c)} of {len(need)}; index frames missing {len(miss_i)} of {len(index)}")
if miss_c or miss_i:
    print("examples:", sorted(miss_c)[:3], sorted(miss_i)[:3])
    raise SystemExit("COVERAGE FAILED")
print("COVERAGE OK")
