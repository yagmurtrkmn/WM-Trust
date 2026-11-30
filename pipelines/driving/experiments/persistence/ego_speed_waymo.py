"""Ego speed of every Waymo manifest clip, from the front camera's velocity in the raw parquet.

  python ego_speed_waymo.py OUT.json      (waymo_io env)
"""
import json, os, re, sys
import numpy as np
import pyarrow.parquet as pq

from wmtrust import paths

M = str(paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json"))
P = str(paths.get("DATA_ROOT", "waymo", "validation", "camera_image"))
COLS = ["key.frame_timestamp_micros", "key.camera_name"] + [f"[CameraImageComponent].velocity.linear_velocity.{a}" for a in "xyz"]

m = json.load(open(M))
clips = m["clips"] if isinstance(m, dict) else m
by_seg = {}
for i, c in enumerate(clips):
    by_seg.setdefault(c["segment"], []).append(i)
out = {}
for seg, idx in by_seg.items():
    f = os.path.join(P, seg + ".parquet")
    if not os.path.exists(f):
        continue
    t = pq.read_table(f, columns=COLS).to_pandas()
    t = t[t["key.camera_name"] == 1].sort_values("key.frame_timestamp_micros")
    ts = t["key.frame_timestamp_micros"].to_numpy()
    sp = np.linalg.norm(t[COLS[2:]].to_numpy(dtype=np.float64), axis=1)
    for i in idx:
        q = [int(re.search(r"__(\d{16})\.jpg", p).group(1)) for p in clips[i]["frames"][:25]]
        j = [int(np.argmin(np.abs(ts - x))) for x in q]
        out[i] = {"speed": round(float(sp[j].mean()), 3), "dt_err_ms": round(float(np.max(np.abs(ts[j] - q))) / 1000, 1),
                  "condition": clips[i].get("condition")}
json.dump(out, open(sys.argv[1], "w"))
print("waymo clips with speed:", len(out), "| max timestamp mismatch ms:", max(v["dt_err_ms"] for v in out.values()))
