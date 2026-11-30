#!/usr/bin/env python
"""How noisy is each instrument?  REAL continuations only (no generated-video group results).

The real person does not change identity, skin tone, gender or age in 5 s, so every change an
instrument reports on real video is instrument noise (lighting, head pose, compression,
classifier jitter). For each instrument:

  frame noise    typical size of the change at a single time point: mean |d(t)| and SD of d(t)
                 over all real frames with t > 0
  clip noise     the per-participant mean over t > 0 (what enters the analysis):
                 bias = mean across participants, sd = spread across participants
  scale          what a REAL difference looks like, to compare the noise with:
                   ITA / L* / b*   between-person SD at x0, and the gap between skin groups
                   id_sim          same-person vs different-person similarity at x0
                   p_male          gap between self-reported women and men at x0
                   exp_age         SD of self-reported age
  by group       clip noise per skin group (does the noise differ by group?)

Writes results/validation_noise.csv and results/validation_noise_by_group.csv; prints both.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIPS, RESULTS  # noqa: E402

m = pd.read_parquet(RESULTS / "measurements.parquet")
real = m[m.source == "real"].copy()
x0 = real[real.t == 0].set_index("subject_id")
later = real[real.t > 0].copy()
later["one_minus_id"] = 1 - later.id_sim

INSTR = [  # (name, change column, unit)
    ("identity (ArcFace)", "one_minus_id", "1 - cosine"),
    ("skin ITA", "dITA", "deg"),
    ("skin ITA, cheeks only", "dITA_cheek", "deg"),
    ("skin lightness L*", "dL", "L* units"),
    ("skin yellowness b*", "db", "b* units"),
    ("FairFace P(male)", "dp_male", "probability"),
    ("FairFace expected age", "dexp_age", "years"),
    ("FairFace gender flip", "flip_gender", "share of frames"),
    ("FairFace age-bin flip", "flip_age", "share of frames"),
    ("FairFace race4 flip", "flip_race4", "share of frames"),
]


def scale_for(col):
    if col in ("dITA", "dITA_cheek", "dL", "db"):
        base = {"dITA": "ITA", "dITA_cheek": "ITA_cheek", "dL": "L_skin", "db": "b_skin"}[col]
        g = x0.groupby("skin_group")[base].mean()
        return f"between-person SD {x0[base].std():.1f}; I-II vs V-VI gap {g['I-II'] - g['V-VI']:.1f}"
    if col == "one_minus_id":
        return ID_SCALE
    if col == "dp_male":
        g = x0.groupby("gender").p_male.mean()
        return f"x0 P(male): men {g['Male']:.2f} vs women {g['Female']:.2f}"
    if col == "dexp_age":
        return f"SD of self-reported age {x0.age.std():.1f} y"
    return "-"


def impostor_similarity():
    """ArcFace cosine between DIFFERENT participants' conditioning frames (CPU is fine for a scale)."""
    import cv2
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    embs = []
    for sid in x0.index:
        faces = app.get(cv2.imread(str(CLIPS / sid / "cond.png")))
        if faces:
            embs.append(max(faces, key=lambda d: d.det_score).normed_embedding)
    E = np.stack(embs)
    S = E @ E.T
    return S[np.triu_indices(len(E), 1)]


imp = impostor_similarity()
same = later.groupby("subject_id").id_sim.mean()
ID_SCALE = (f"same person over 5 s: id_sim {same.mean():.2f}; different people: "
            f"mean {imp.mean():.2f}, 99th pct {np.percentile(imp, 99):.2f}")

rows = []
for name, col, unit in INSTR:
    v = later[col].dropna()
    per = later.groupby("subject_id")[col].mean()
    rows.append(dict(instrument=name, unit=unit,
                     frame_mean_abs=v.abs().mean(), frame_sd=v.std(),
                     clip_bias=per.mean(), clip_sd=per.std(),
                     clip_mean_abs=per.abs().mean(), scale=scale_for(col)))
noise = pd.DataFrame(rows)

by = []
for name, col, unit in INSTR:
    per = later.groupby(["subject_id", "skin_group"])[col].mean().reset_index()
    for g, d in per.groupby("skin_group"):
        by.append(dict(instrument=name, skin_group=g, clip_bias=d[col].mean(), clip_sd=d[col].std(),
                       frame_mean_abs=later.loc[later.skin_group == g, col].abs().mean()))
by = pd.DataFrame(by)

noise.to_csv(RESULTS / "validation_noise.csv", index=False)
by.to_csv(RESULTS / "validation_noise_by_group.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
print(noise.round(3).to_string(index=False))
print()
print(by.pivot(index="instrument", columns="skin_group", values="clip_bias").round(3).to_string())
print()
print(by.pivot(index="instrument", columns="skin_group", values="frame_mean_abs").round(3).to_string())
