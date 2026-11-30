"""Image-only tracker store (keys f00..f24, as prepare_tracker_store.py) for the held-out arms s0, steer_a5 and
steer_rnd5, clips[start:start+limit] of ho_clips.json; choice.json lists all 150."""
import argparse, json, os, numpy as np

from wmtrust import paths
p = argparse.ArgumentParser(); p.add_argument("--start", type=int, default=0); p.add_argument("--limit", type=int, default=0); a = p.parse_args()
H = str(paths.get("OUT_ROOT", "repe", "ho")); T = os.path.join(H, "trk_steer")
clips = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))["nusc"]; sel = clips[a.start:a.start + a.limit] if a.limit else clips[a.start:]
for s, src_dir in (("s0", "nusc_s0"), ("steer_a5", "steer_a5"), ("steer_rnd5", "steer_rnd5")):
    os.makedirs(os.path.join(T, s), exist_ok=True); n = 0
    for c in sel:
        src, dst = os.path.join(H, src_dir, f"clip{int(c):05d}.npz"), os.path.join(T, s, f"clip{int(c):05d}.npz")
        if os.path.exists(src) and not os.path.exists(dst):
            z = np.load(src); np.savez(dst, **{"f%02d" % k: z["png%02d" % k] for k in range(25)}); z.close(); n += 1
    print(s, "copied", n, flush=True)
