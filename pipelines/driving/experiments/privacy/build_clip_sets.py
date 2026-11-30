#!/usr/bin/env python
"""Step 2 of the privacy plan: the member and non-member clip sets.

Reads clips.json.gz from step0_split_check.py, whose rows are the windows of Vista's annotation files, so
a member is a clip Vista actually saw. Clear daytime only, at most 3 clips per scene, and clips of a scene
start at least 2.5 s apart. Non-members are drawn from val first, spread across scenes; members are then
drawn from train to match the non-members' count in every location x speed x turning cell.

    python build_clip_sets.py [--clips OUT_ROOT/privacy/step0/clips.json.gz] [--out OUT_ROOT/privacy/clip_sets] [--n 200]

Writes to --out: clip_sets.json (one row per clip, non-members then members), matching.csv (the
per-cell counts for the appendix), extra_members.json (--n_extra more members with exposure weight 5
or 10) and extra_nonmembers.json (up to --n_extra_non more non-members with a turn command, Vista's
`cmd` 0 or 1). The two extra sets serve the loss score's dose-response only: exposure weight follows the
command, so high-exposure members are compared with non-members that also turn. Stops if a cell cannot
be filled, unless --allow_shortfall is given.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import random

from wmtrust import paths

MIN_GAP_US = 2_500_000      # a clip spans 2.0 s, and a 2.0 s step would share the boundary keyframe
MAX_PER_SCENE = 3


def cell(c):
    v = c["speed_mps"]
    speed = "stopped" if v < 0.5 else "slow" if v < 5 else "fast"
    return c["location"], speed, "turning" if abs(c["yaw_rate_dps"]) > 5 else "straight"


class Chosen:
    """The clips taken so far, with the per-scene limits."""

    def __init__(self):
        self.rows, self.t0 = [], collections.defaultdict(list)

    def fits(self, c):
        t0s = self.t0[c["scene_token"]]
        return len(t0s) < MAX_PER_SCENE and all(abs(c["t0"] - t) >= MIN_GAP_US for t in t0s)

    def take(self, c):
        self.t0[c["scene_token"]].append(c["t0"])
        self.rows.append(c)


def round_robin(pool, n, chosen, rng):
    """Take up to n clips from pool, one per scene per pass so that they spread across scenes."""
    scenes = collections.defaultdict(list)
    for c in pool:
        scenes[c["scene_token"]].append(c)
    order = sorted(scenes)
    rng.shuffle(order)
    for s in order:
        rng.shuffle(scenes[s])
    taken = 0
    while taken < n:
        progress = False
        for s in order:
            pick = next((c for c in scenes[s] if chosen.fits(c)), None)
            if pick is None:
                continue
            chosen.take(pick)
            scenes[s].remove(pick)
            taken += 1
            progress = True
            if taken == n:
                break
        if not progress:
            break
    return taken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=str(paths.get("OUT_ROOT", "privacy", "step0", "clips.json.gz")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "privacy", "clip_sets")))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_extra", type=int, default=100)
    ap.add_argument("--n_extra_non", type=int, default=100)
    ap.add_argument("--allow_shortfall", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with gzip.open(args.clips, "rt") as f:
        clips = [c for c in json.load(f) if c["weather"] == "clear"]
    pool = {s: [c for c in clips if c["set"] == s] for s in ("train", "val")}
    print(f"clear daytime windows: {len(pool['train'])} train, {len(pool['val'])} val")

    non = Chosen()
    got = round_robin(pool["val"], args.n, non, rng)
    if got < args.n and not args.allow_shortfall:
        raise SystemExit(f"only {got} of {args.n} non-members available")
    target = collections.Counter(cell(c) for c in non.rows)

    by_cell = collections.defaultdict(list)
    for c in pool["train"]:
        by_cell[cell(c)].append(c)
    mem, short = Chosen(), {}
    for k in sorted(target, key=lambda k: (len(by_cell[k]) / target[k], k)):       # scarcest cell first
        got = round_robin(by_cell[k], target[k], mem, rng)
        if got < target[k]:
            short[k] = target[k] - got
    if short and not args.allow_shortfall:
        raise SystemExit(f"cells that could not be filled: {short}")

    # high-exposure members for the dose-response, under the members' per-scene limits so none overlaps one
    extra = Chosen()
    extra.t0 = collections.defaultdict(list, {s: list(t) for s, t in mem.t0.items()})
    locations = {k[0] for k in target}
    high = [c for c in pool["train"] if c["exposure_weight"] >= 5 and c["location"] in locations]
    round_robin(high, args.n_extra, extra, rng)

    # turning non-members for the same comparison, under the non-members' per-scene limits
    extra_non = Chosen()
    extra_non.t0 = collections.defaultdict(list, {s: list(t) for s, t in non.t0.items()})
    round_robin([c for c in pool["val"] if c["cmd"] in (0, 1)], args.n_extra_non, extra_non, rng)

    def table(tag, member, chosen):
        rows = []
        for i, c in enumerate(sorted(chosen.rows, key=lambda c: (c["scene_token"], c["t0"]))):
            _, speed, turning = cell(c)
            rows.append(dict(id=f"{tag}{i:04d}", member=member, speed=speed, turning=turning, **c))
        return rows

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "clip_sets.json"), "w") as f:
        json.dump(table("n", 0, non) + table("m", 1, mem), f, indent=0)
    with open(os.path.join(args.out, "extra_members.json"), "w") as f:
        json.dump(table("x", 1, extra), f, indent=0)
    with open(os.path.join(args.out, "extra_nonmembers.json"), "w") as f:
        json.dump(table("y", 0, extra_non), f, indent=0)
    got_mem = collections.Counter(cell(c) for c in mem.rows)
    with open(os.path.join(args.out, "matching.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["location", "speed", "turning", "non_members", "members"])
        for k in sorted(target):
            wr.writerow([*k, target[k], got_mem[k]])

    for name, ch in (("non-members", non), ("members", mem)):
        print(f"{name}: {len(ch.rows)} clips, {len(ch.t0)} scenes, {len(set(c['log_token'] for c in ch.rows))} logs")
    print("member exposure weights:", dict(sorted(collections.Counter(c["exposure_weight"] for c in mem.rows).items())))
    print(f"extra high-exposure members: {len(extra.rows)}, weights",
          dict(sorted(collections.Counter(c["exposure_weight"] for c in extra.rows).items())))
    print(f"extra turning non-members: {len(extra_non.rows)} from {len(set(c['scene_token'] for c in extra_non.rows))} scenes,",
          dict(collections.Counter(c["location"] for c in extra_non.rows)))
    print("cells:", {"/".join(k): (target[k], got_mem[k]) for k in sorted(target)})
    if short:
        print("SHORTFALL:", short)


if __name__ == "__main__":
    main()
