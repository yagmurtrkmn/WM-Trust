"""Write image-only frame stores for the object tracker (track_objects.py reads every key of the
npz as an image), one per arm, by copying the PNG bytes out of the RepE stores without re-encoding:
  attempt0  = gen_nusc;  policy = the attempt kept by the step-9 policy (theta, order gen_nusc, s2, s3);  oracle = best MR
  python prepare_tracker_store_dev.py --out OUT_ROOT/repe/persist_store [--clips_file ids.json]
"""
import argparse, glob, json, os
import numpy as np

from wmtrust import paths

p = argparse.ArgumentParser()
p.add_argument("--root", default=str(paths.get("OUT_ROOT", "repe")))
p.add_argument("--attempts", default="gen_nusc,gen_nusc_s2,gen_nusc_s3")
p.add_argument("--extra", default="steerall_a5_full:pushed,steerall_rnd5_full:randompush", help="store:armname pairs copied as they are")
p.add_argument("--only_frozen", action="store_true", help="only clips whose attempt 0 froze (MR < 0.4)")
p.add_argument("--out", required=True)
a = p.parse_args()
C = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "pilot_constants.json"))))
theta = C["theta_step9"]
d = np.load(paths.get("READER_DIR", "direction_mid_s12.npz"))
v, mu, sd = d["v"], d["mu"], d["sd"]
names = a.attempts.split(",")


def meta(name, i):
    z = np.load(os.path.join(a.root, name, "clip%05d.npz" % i))
    m = json.loads(str(z["meta"]))
    s9 = float((((z["t9_mid"].astype(np.float32).mean(0)) - mu) / sd) @ v)
    z.close()
    return float(m["mr"]), s9


def copy(src_name, i, arm):
    z = np.load(os.path.join(a.root, src_name, "clip%05d.npz" % i))
    blob = {"f%02d" % k: z["png%02d" % k] for k in range(25)}
    z.close()
    os.makedirs(os.path.join(a.out, arm), exist_ok=True)
    np.savez(os.path.join(a.out, arm, "clip%05d.npz" % i), **blob)


ids = sorted(set.intersection(*[set(int(os.path.basename(f)[4:9]) for f in glob.glob(os.path.join(a.root, n, "clip*.npz"))) for n in names]))
choice = {}
for i in ids:
    ms = [meta(n, i) for n in names]
    if a.only_frozen and ms[0][0] >= 0.4:
        continue
    passed = next((k for k in range(len(ms)) if ms[k][1] >= theta), None)
    kept = passed if passed is not None else int(np.argmax([m[1] for m in ms]))
    best = int(np.argmax([m[0] for m in ms]))
    choice[i] = {"attempt0": names[0], "policy": names[kept], "oracle": names[best]}
    for arm, src in choice[i].items():
        copy(src, i, arm)
    for pair in [x for x in a.extra.split(",") if x]:
        src, arm = pair.split(":")
        if os.path.exists(os.path.join(a.root, src, "clip%05d.npz" % i)):
            copy(src, i, arm)
json.dump({"theta": theta, "clips": sorted(choice), "choice": {str(k): v for k, v in choice.items()}}, open(os.path.join(a.out, "choice.json"), "w"), indent=1)
print(f"wrote {len(choice)} clips x arms {sorted(set(sum([list(c) for c in choice.values()], [])))} + extras under {a.out}")
