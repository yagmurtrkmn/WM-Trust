"""Collapse the per-clip RepE dumps of one noise step into one cache file per set, so the analysis
never re-reads 700 npz files. Clip vector = mean over the 25 frames; the odd/even frame-norm ratio
(frames 1..24) is kept as well.

  python cache_activations.py --set nusc  --step 18     -> dump_nusc/../cache_nusc_s18.npz
  python cache_activations.py --set waymo --step 18     -> cache_waymo_s18.npz
"""
import argparse, glob, json, os
import numpy as np

from wmtrust import paths

p = argparse.ArgumentParser()
p.add_argument("--set", choices=["nusc", "waymo"], required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--root", default=str(paths.get("OUT_ROOT", "repe")))
a = p.parse_args()
passes = ["real", "frozen"] if a.set == "nusc" else ["vista", "real"]
blocks = [f"in{i}" for i in range(12)] + ["mid"] + [f"out{i}" for i in range(12)]

files = sorted(glob.glob(os.path.join(a.root, f"dump_{a.set}", "clip*.npz")))
metas, vec, par = [], {}, {}
for f in files:
    z = np.load(f)
    metas.append(json.loads(str(z["meta"])))
    for b in blocks:
        for t in passes:
            x = z[f"s{a.step}_{t}_{b}"].astype(np.float32)
            vec.setdefault(f"{t}_{b}", []).append(x.mean(0))
            n = np.linalg.norm(x[1:], axis=1)
            par.setdefault(f"{t}_{b}_parity", []).append(n[0::2].mean() / n[1::2].mean())
    z.close()
out = {k: np.stack(v) for k, v in vec.items()}
out.update({k: np.array(v) for k, v in par.items()})
path = os.path.join(a.root, f"cache_{a.set}_s{a.step}.npz")
np.savez(path, meta=json.dumps(metas), **out)
print("saved", path, len(files), "clips")
