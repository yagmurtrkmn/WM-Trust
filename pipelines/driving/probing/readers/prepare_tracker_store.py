"""Image-only store for the SAM 3 tracker on the nuScenes held-out set (track_objects.py reads arm/clipNNNNN.npz, keys f00..f24, skips
missing arms, and takes choice.json['clips']): arms s0 (all 150 clips), s2 and s3 (the clips that were restarted)."""
import json, os, numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
clips = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))["nusc"]; n = {}
for s in ("s0", "s2", "s3"):
    os.makedirs(os.path.join(H, "trk", s), exist_ok=True); n[s] = 0
    for c in clips:
        src, dst = os.path.join(H, f"nusc_{s}", f"clip{c:05d}.npz"), os.path.join(H, "trk", s, f"clip{c:05d}.npz")
        if os.path.exists(src):
            n[s] += 1
            if not os.path.exists(dst):
                z = np.load(src); blob = {"f%02d" % k: z["png%02d" % k] for k in range(25)}; z.close(); np.savez(dst, **blob)
json.dump({"clips": clips}, open(os.path.join(H, "trk", "choice.json"), "w"))
print("tracker store:", n)
