"""The frozen-video direction of every U-Net block at one denoising step, in one file, for steering.

Same training clips and computation as the reader of fit_video_reader.py: unit-length difference of the mean
standardized real and frozen activations; only the output file differs.

  python save_block_directions.py --step 12 --out direction_all_s12.npz
"""
import argparse
import json
import os

import numpy as np

from wmtrust import paths

p = argparse.ArgumentParser()
p.add_argument("--root", default=str(paths.get("OUT_ROOT", "repe")), help="holds cache_nusc_s<step>.npz")
p.add_argument("--test_idx", default=str(paths.get("MANIFEST_DIR", "probing", "nusc_test_idx.json")))
p.add_argument("--step", type=int, default=12)
p.add_argument("--out", required=True)
a = p.parse_args()
BLOCKS = [f"in{i}" for i in range(12)] + ["mid"] + [f"out{i}" for i in range(12)]
unit = lambda v: v / (np.linalg.norm(v) + 1e-12)

z = np.load(os.path.join(a.root, f"cache_nusc_s{a.step}.npz"))
metas = json.loads(str(z["meta"]))
test = json.load(open(a.test_idx))
test_idx = set(test["frozen_mr_lt_0.4"]) | set(test["correct_mr_0.8_1.2"])
n_idx = np.array([m["idx"] for m in metas])
n_motion = np.array([m["real_motion"] for m in metas])
train = (n_motion >= test["real_motion_median"]) & ~np.isin(n_idx, list(test_idx))

out = {"blocks": np.array(BLOCKS), "n_train": int(train.sum())}
for b in BLOCKS:
    Rt, Ft = z[f"real_{b}"][train], z[f"frozen_{b}"][train]
    pool = np.concatenate([Rt, Ft])
    mu, sd = pool.mean(0), pool.std(0) + 1e-6
    zs = lambda H: (H - mu) / sd
    out[f"{b}_v"] = unit(zs(Rt).mean(0) - zs(Ft).mean(0))
    out[f"{b}_mu"], out[f"{b}_sd"] = mu, sd
np.savez(a.out, **out)
print(f"saved {a.out}: {len(BLOCKS)} blocks, {int(train.sum())} training clips")
