"""Rows file of the gated scene push (rule b, random gate, gated random direction)."""
import json, random
import numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
RW = json.load(open(f"{H}/nusc_rows.json")); clips = sorted(int(c) for c in RW["rows"]["single attempt"])
s9 = {c: RW["scores"][f"s0|{c}"]["s9"] for c in clips}
thr_b = float(np.quantile([s9[c] for c in clips], 0.21)); fb = {c for c in clips if s9[c] < thr_b}
perm = clips[:]; random.Random(7).shuffle(perm); fr = set(perm[:len(fb)])
rows = {"single attempt": {c: "s0" for c in clips},
        "flagged push, rule b": {c: "steer_a5" if c in fb else "s0" for c in clips},
        "random clips, same count, push": {c: "steer_a5" if c in fr else "s0" for c in clips},
        "flagged random direction, rule b": {c: "steer_rnd5" if c in fb else "s0" for c in clips}}
json.dump({"rows": {k: {str(c): s for c, s in v.items()} for k, v in rows.items()}, "info": {}}, open(f"{H}/steer17g_rows.json", "w"), indent=1)
print(f"thr_b {thr_b:.2f}, gated {len(fb)}, random gate {len(fr)}, 679 gated {679 in fb}")
