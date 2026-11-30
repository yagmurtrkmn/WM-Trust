#!/usr/bin/env python
"""Label-first candidate sampling + video download (before the face filter).

Downloading all 2,824 hosted videos (~85 GB) to keep ~150 would be wasteful, so:
  1. Within each skin_group x gender cell, shuffle eligible participants with a
     fixed seed (0). This order is FIXED and saved: it is also the fallback order
     the face filter walks when a candidate is unusable.
  2. Download the first --per-cell candidates of each cell (default 60, ~2.4x the
     25 we need, so up to ~58% of candidates can fail the filter).
Resumable: files already on disk are skipped. Every download is logged.

Usage:
  python sample_candidates.py                 # order + download 60/cell
  python sample_candidates.py --per-cell 80   # widen later; re-uses what is on disk
  python sample_candidates.py --dry-run
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from wmtrust import paths

REPO, REV = "mmfm-trust/V2T", "9ec89877deaa7fc7648c23ccb12e2875114e091c"
DATA = paths.get("DATA_ROOT", "casual_conversations")
VID_PREFIX = "fairness/vid/stereotype/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "participants.csv", dtype={"subject_id": str})
    el = df[df.eligible == 1].sort_values("subject_id")
    parts = []
    for (sg, g), cell in el.groupby(["skin_group", "gender"], sort=True):
        cell = cell.sample(frac=1, random_state=args.seed).reset_index(drop=True)
        cell["cell_rank"] = range(len(cell))
        parts.append(cell)
    order = pd.concat(parts, ignore_index=True)
    order.to_csv(DATA / "candidate_order.csv", index=False)

    todo = order[order.cell_rank < args.per_cell]
    print("candidates to fetch per cell:")
    print(pd.crosstab(todo.skin_group, todo.gender, margins=True))
    if args.dry_run:
        return

    log = DATA / "download_log.csv"
    done = set(pd.read_csv(log).video_file) if log.exists() else set()
    rows = [r for r in todo.itertuples()
            if not ((DATA / "videos" / VID_PREFIX / r.video_file).exists() and r.video_file in done)]
    lock, t0, n_new = threading.Lock(), time.time(), 0

    def fetch(r):
        # per-file throughput from the HF CDN is ~1.5 MB/s, so files go in parallel
        for attempt in range(5):
            try:
                return r, hf_hub_download(REPO, VID_PREFIX + r.video_file, repo_type="dataset",
                                          revision=REV, local_dir=DATA / "videos")
            except Exception as e:  # network hiccups on large LFS files
                print(f"retry {attempt + 1} {r.video_file}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        return r, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r, p in ex.map(fetch, rows):
            if p is None:
                print(f"FAILED {r.video_file}", flush=True)
                continue
            with lock:
                n_new += 1
                pd.DataFrame([dict(subject_id=r.subject_id, video_file=r.video_file,
                                   bytes=Path(p).stat().st_size)]).to_csv(
                    log, mode="a", header=not log.exists(), index=False)
                if n_new % 20 == 0:
                    print(f"{n_new}/{len(rows)} new  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"DOWNLOAD DONE: {n_new} new files in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
