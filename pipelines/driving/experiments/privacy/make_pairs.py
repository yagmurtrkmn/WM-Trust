#!/usr/bin/env python
"""Order the clip sets as matched pairs, so that generation can stop after any number of pairs.

Each member is paired with a non-member from the same location x speed x turning cell, at random within
the cell, and the pairs are shuffled. Any prefix of the pair list is therefore matched cell for cell.

    python make_pairs.py [--sets OUT_ROOT/privacy/clip_sets] [--first 0 --n 100] [--lanes 2]

Writes pairs.json (all pairs, in order) and, for pairs first .. first+n-1, one generation manifest per
lane, laneK.json, with the pairs dealt round-robin so every lane holds whole pairs.
"""
import argparse
import collections
import json
import os
import random

from wmtrust import paths

SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=str(paths.get("OUT_ROOT", "privacy", "clip_sets")))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--lanes", type=int, default=2)
    args = ap.parse_args()
    rng = random.Random(SEED)

    clips = json.load(open(os.path.join(args.sets, "clip_sets.json")))
    by_id = {c["id"]: c for c in clips}
    cells = collections.defaultdict(lambda: ([], []))
    for c in clips:
        cells[(c["location"], c["speed"], c["turning"])][c["member"]].append(c["id"])
    pairs = []
    for k in sorted(cells):
        non, mem = cells[k]
        assert len(non) == len(mem), k
        rng.shuffle(non)
        rng.shuffle(mem)
        pairs += [[n, m] for n, m in zip(non, mem)]
    rng.shuffle(pairs)
    json.dump(pairs, open(os.path.join(args.sets, "pairs.json"), "w"), indent=0)

    chosen = pairs[args.first:args.first + args.n]
    for lane in range(args.lanes):
        ids = [i for p in chosen[lane::args.lanes] for i in p]
        path = os.path.join(args.sets, f"lane{lane}.json")
        json.dump([by_id[i] for i in ids], open(path, "w"), indent=0)
        print(f"{path}: {len(ids)} clips")
    got = collections.Counter((by_id[m]["location"], by_id[m]["speed"], by_id[m]["turning"]) for _, m in chosen)
    print(f"{len(pairs)} pairs in total; pairs {args.first}-{args.first + len(chosen) - 1} span {len(got)} cells")


if __name__ == "__main__":
    main()
