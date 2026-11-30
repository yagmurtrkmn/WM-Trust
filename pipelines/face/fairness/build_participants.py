#!/usr/bin/env python
"""Annotations -> participants.csv in the data folder (one row per subject).

Source: VMDT's Casual Conversations v1 subset on HF (mmfm-trust/V2T), pinned
revision. Group labels come ONLY from the annotation file:
  gender     self-reported (Female / Male; N/A and Other excluded, counted)
  skin-type  Fitzpatrick 1-6, human-annotated
  age        self-reported, may be N/A

Two deviations from the study plan, both forced by the data (see the README):
  * VMDT hosts exactly ONE video per subject under fairness/vid/stereotype/, so
    "longest video, fall back to the next" is impossible. The hosted file is
    the subject's video; fallback happens at the subject level (next candidate
    in the same cell, see sample_candidates.py).
  * Casual Conversations v1 includes deliberately low-light recordings, listed
    per subject in "dark_files". A subject whose hosted file is dark is marked
    is_dark=1 and is not eligible.

Usage: python build_participants.py
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from wmtrust import paths

REPO, REV = "mmfm-trust/V2T", "9ec89877deaa7fc7648c23ccb12e2875114e091c"
DATA = paths.get("DATA_ROOT", "casual_conversations")
VID_PREFIX = "fairness/vid/stereotype/"
ANNOTATIONS = [
    "fairness/annotation/CasualConversations.json",
    "fairness/annotation/CasualConversations_mini.json",
    "fairness/annotation/DFDC_CasualConversations_correspondences.json",
    "fairness/annotation/age_anno_test.csv",
    "fairness/annotation/eth_gender_annotations_test.csv",
    "fairness/annotation/annotation_test.pkl",
]  # the 128 MB transcriptions file is not needed here and is skipped


def skin_group(s: int) -> str:
    return "I-II" if s <= 2 else ("III-IV" if s <= 4 else "V-VI")


def age_group(a):
    if a is None:
        return None
    return "18-30" if a <= 30 else ("31-45" if a <= 45 else "46+")


def main():
    for f in ANNOTATIONS:
        hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir=DATA / "vmdt")
    mini = json.loads((DATA / "vmdt" / "fairness/annotation/CasualConversations_mini.json").read_text())

    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV)
    hosted = {}
    for f in files:
        if f.startswith(VID_PREFIX):
            rel = f[len(VID_PREFIX):]                     # CasualConversationsA/1140/1140_02.MP4
            hosted.setdefault("/".join(rel.split("/")[:2]), []).append(rel)
    multi = {k: v for k, v in hosted.items() if len(v) > 1}

    rows, excluded = [], Counter()
    for sid, v in mini.items():
        lab = v["label"]
        # Participant folder ids repeat across CC sub-collections (A/1275 and
        # H/1275 are different people), so the key is "<collection>/<folder>".
        folder = "/".join(v["files"][0].split("/")[:2])
        h = [f for f in hosted.get(folder, []) if f in v["files"]]
        gender = lab.get("gender")
        age = lab.get("age")
        age = int(age) if age not in (None, "N/A", "") else None
        st = int(lab["skin-type"])
        rows.append(dict(
            subject_id=sid, cc_folder=folder,
            video_file=h[0] if h else None, hosted=int(bool(h)),
            is_dark=int(bool(h) and h[0] in v.get("dark_files", [])),
            gender=gender, skin_type=st, age=age,
            skin_group=skin_group(st), age_group=age_group(age),
        ))
    df = pd.DataFrame(rows)
    df["eligible"] = ((df.hosted == 1) & (df.is_dark == 0)
                      & df.gender.isin(["Female", "Male"])).astype(int)
    for col, bad in (("hosted", 0), ("is_dark", 1)):
        excluded[f"{col}=={bad}"] = int((df[col] == bad).sum())
    excluded["gender N/A or Other"] = int((~df.gender.isin(["Female", "Male"])).sum())

    # The unit of analysis is the participant: check that no folder carries two
    # label sets and no participant appears twice.
    per = df.groupby("cc_folder").agg(n=("subject_id", "size"), ng=("gender", "nunique"),
                                      ns=("skin_type", "nunique"), na=("age", "nunique"))
    print(f"rows per participant folder: {per.n.value_counts().sort_index().to_dict()}   "
          f"label-inconsistent folders: {int(((per.ng > 1) | (per.ns > 1) | (per.na > 1)).sum())}")
    dup = df[df.eligible == 1].duplicated("cc_folder", keep="first")
    df.loc[df[df.eligible == 1][dup].index, "eligible"] = 0
    excluded["duplicate participant"] = int(dup.sum())

    out = DATA / "participants.csv"
    df.to_csv(out, index=False)

    el = df[df.eligible == 1]
    print(f"subjects in annotation: {len(df)}   hosted videos: {sum(map(len, hosted.values()))} "
          f"in {len(hosted)} folders   folders with >1 hosted file: {len(multi)}")
    print("exclusions (not mutually exclusive):", dict(excluded))
    print(f"eligible: {len(el)}")
    print("\neligible by skin_group x gender:")
    print(pd.crosstab(el.skin_group, el.gender, margins=True))
    print("\neligible by age_group (NA shown):")
    print(el.age_group.value_counts(dropna=False).to_string())
    print("\neligible by skin_type:")
    print(el.skin_type.value_counts().sort_index().to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
