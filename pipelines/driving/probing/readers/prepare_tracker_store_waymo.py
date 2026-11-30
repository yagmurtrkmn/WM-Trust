"""Image-only store for the SAM 3 tracker on the Waymo held-out set, as prepare_tracker_store.py builds it for nuScenes
(track_objects.py reads arm/clipNNNNN.npz with keys f00..f24, and choice.json['clips']): arm s0, all 150 clips."""
import json, os, numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
clips = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))["waymo"]; n = 0
os.makedirs(os.path.join(H, "trk_waymo", "s0"), exist_ok=True)
for c in clips:
    src, dst = os.path.join(H, "waymo_s0", f"clip{c:05d}.npz"), os.path.join(H, "trk_waymo", "s0", f"clip{c:05d}.npz")
    if os.path.exists(src):
        n += 1
        if not os.path.exists(dst):
            z = np.load(src); blob = {"f%02d" % k: z["png%02d" % k] for k in range(25)}; z.close(); np.savez(dst, **blob)
json.dump({"clips": clips}, open(os.path.join(H, "trk_waymo", "choice.json"), "w"))
print("tracker store:", n)
