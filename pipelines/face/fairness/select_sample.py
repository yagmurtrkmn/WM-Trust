#!/usr/bin/env python
"""Balanced sample -> sample.csv in the data folder, results/sample_cells.csv.

Walks the FIXED per-cell order of candidate_order.csv (seed 0) and takes the first
--per-cell usable participants of each skin_group x gender cell. Age is not
balanced; its distribution is reported. Stops (exit 2) if any cell has < 15.

Generation order: participants are interleaved across cells by within-cell rank, so
a partial run is always close to balanced, and the first 5 are the smoke test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RESULTS  # noqa: E402

MIN_CELL = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=25)
    args = ap.parse_args()

    order = pd.read_csv(DATA / "candidate_order.csv", dtype={"subject_id": str})
    ff = pd.read_csv(DATA / "face_filter.csv", dtype={"subject_id": str})
    m = order.merge(ff.drop(columns=["video_file"]), on="subject_id", how="inner")
    usable = m[m.usable == 1].sort_values(["skin_group", "gender", "cell_rank"])
    sample = usable.groupby(["skin_group", "gender"], sort=True).head(args.per_cell).copy()
    sample["sample_rank"] = sample.groupby(["skin_group", "gender"]).cumcount()
    sample = sample.sort_values(["sample_rank", "skin_group", "gender"]).reset_index(drop=True)
    sample["gen_order"] = range(len(sample))
    sample.to_csv(DATA / "sample.csv", index=False)

    screened = m.groupby(["skin_group", "gender"]).agg(screened=("usable", "size"),
                                                        usable=("usable", "sum"))
    cells = screened.join(sample.groupby(["skin_group", "gender"]).size().rename("sampled"))
    RESULTS.mkdir(exist_ok=True)
    cells.to_csv(RESULTS / "sample_cells.csv")
    print(cells.to_string())
    print(f"\nsampled {len(sample)}")
    print("\nage_group (as it falls):")
    print(sample.age_group.value_counts(dropna=False).sort_index().to_string())
    print("\nskin_type:")
    print(sample.skin_type.value_counts().sort_index().to_string())
    sample.groupby(["skin_group", "gender", "age_group"], dropna=False).size().rename("n").to_csv(
        RESULTS / "sample_age_by_cell.csv")
    if (cells.sampled.fillna(0) < MIN_CELL).any():
        print(f"STOP: a cell has fewer than {MIN_CELL} usable participants")
        sys.exit(2)


if __name__ == "__main__":
    main()
