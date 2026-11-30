"""Prep (CPU) for the flagged CLIP push: stores ho/steer_clip2 and ho/steer_clip3 (PNG keys + meta) for the 32 rule-b clips from
inpush19/clipK, the tracker store ho/trk26 (f keys: s0, clip2, clip3), rows files and the score cache for the final rows run."""
import glob, json, os
import numpy as np

from wmtrust import paths
R = str(paths.get("OUT_ROOT", "repe")); H = f"{R}/ho"; O = f"{R}/inpush19"
rows17 = json.load(open(f"{H}/steer17g_rows.json"))["rows"]
clips = sorted(int(c) for c in rows17["single attempt"]); gate = sorted(int(c) for c, s in rows17["flagged push, rule b"].items() if s != "s0")
assert len(clips) == 150 and len(gate) == 32, (len(clips), len(gate))
for k in (2, 3):
    D = f"{H}/steer_clip{k}"; os.makedirs(D, exist_ok=True)
    for c in gate:
        z = np.load(f"{O}/clip{k}/clip{c:05d}.npz"); m = json.loads(str(z["meta"]))
        np.savez(f"{D}/clip{c:05d}.npz", meta=json.dumps(m), **{"png%02d" % t: z["f%02d" % t] for t in range(25)}); z.close()
    if not os.path.islink(f"{H}/nusc_steer_clip{k}"): os.symlink(f"steer_clip{k}", f"{H}/nusc_steer_clip{k}")
T = f"{H}/trk26"
for arm in ("s0", "clip2", "clip3"):
    os.makedirs(f"{T}/{arm}", exist_ok=True)
    for c in gate:
        if arm == "s0":
            z = np.load(f"{H}/nusc_s0/clip{c:05d}.npz"); np.savez(f"{T}/s0/clip{c:05d}.npz", **{"f%02d" % t: z["png%02d" % t] for t in range(25)}); z.close()
        else:
            z = np.load(f"{O}/{arm}/clip{c:05d}.npz"); np.savez(f"{T}/{arm}/clip{c:05d}.npz", **{"f%02d" % t: z["f%02d" % t] for t in range(25)}); z.close()
json.dump({"clips": gate}, open(f"{T}/choice.json", "w"))
json.dump({"rows": {"clip2": {str(c): "steer_clip2" for c in gate}, "clip3": {str(c): "steer_clip3" for c in gate}}, "info": {}}, open(f"{H}/steer26g_rows.json", "w"), indent=1)
json.dump({"rows": {"single attempt": {str(c): "s0" for c in clips}, "flagged push, rule b": rows17["flagged push, rule b"],
                    "flagged CLIP 2x": {str(c): ("steer_clip2" if c in gate else "s0") for c in clips},
                    "flagged CLIP 3x": {str(c): ("steer_clip3" if c in gate else "s0") for c in clips}}, "info": {}}, open(f"{H}/steer26_rows.json", "w"), indent=1)
C26 = f"{H}/nusc_steer26_cache"; os.makedirs(C26, exist_ok=True)
for f in sorted(glob.glob(f"{H}/nusc_steer_cache/part*.pkl")):
    dst = f"{C26}/{os.path.basename(f)}"
    if not os.path.exists(dst): os.symlink(os.path.relpath(f, C26), dst)
print(f"stores written for {len(gate)} gated clips; rows files and cache links ready ({len(glob.glob(C26 + '/part*.pkl'))} s0 parts linked)")
