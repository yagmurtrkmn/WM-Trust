"""Ego speed of every clip of manifest_clear_btb.json: distance between the ego poses of the first and
last frame over the time between them.

  python ego_speed_nuscenes.py OUT.json
"""
import json, os, sys
import numpy as np

from wmtrust import paths

META = str(paths.get("DATA_ROOT", "nuscenes", "v1.0-trainval"))
MAN = str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))
m = json.load(open(MAN))
clips = m["clips"] if isinstance(m, dict) else m
need = {p for c in clips for p in (c["frames"][0], c["frames"][24])}
sd = {r["filename"]: (r["ego_pose_token"], r["timestamp"]) for r in json.load(open(os.path.join(META, "sample_data.json")))
      if r["filename"] in need}
tok = {v[0] for v in sd.values()}
ep = {r["token"]: r["translation"] for r in json.load(open(os.path.join(META, "ego_pose.json"))) if r["token"] in tok}
out = {}
for i, c in enumerate(clips):
    (p0, t0), (p1, t1) = sd[c["frames"][0]], sd[c["frames"][24]]
    d = float(np.linalg.norm(np.array(ep[p1][:2]) - np.array(ep[p0][:2])))
    out[i] = {"speed": round(d / ((t1 - t0) / 1e6), 3), "span_s": round((t1 - t0) / 1e6, 3)}
json.dump(out, open(sys.argv[1], "w"))
sp = np.array([v["speed"] for v in out.values()])
print("nusc clips", len(out), "stopped<0.5:", int((sp < 0.5).sum()), "0.5-5:", int(((sp >= 0.5) & (sp < 5)).sum()),
      ">=5:", int((sp >= 5).sum()), "median %.1f m/s" % np.median(sp))
