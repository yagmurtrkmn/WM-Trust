"""Symlink views and per-round manifests so the shared FVD and motion scripts can score the nuScenes errprop stores.

views/r{h}/{closed,open}/clip{slot}.npz point at frames/{closed,open}_r{h}/clip{slot*R+h-1}.npz (round 1: open is
closed); views/manifest_r{h}.json lists, per slot, the 25 real frames of that round from the run's own records.

  python nuscenes_round_views.py ERRPROP_DIR
"""
import glob, json, os, sys

d = sys.argv[1]
cl = sorted((c for f in glob.glob(os.path.join(d, "ep_s*.json")) for c in json.load(open(f))["clips"]), key=lambda c: c["slot"])
assert [c["slot"] for c in cl] == list(range(len(cl))), "slots must be 0..n-1"
R = len(cl[0]["rounds"])
for h in range(1, R + 1):
    for arm in ("closed", "open"):
        v = os.path.join(d, "views", f"r{h}", arm)
        os.makedirs(v, exist_ok=True)
        src_arm = "closed" if (arm == "open" and h == 1) else arm
        for c in cl:
            src = os.path.join(d, "frames", f"{src_arm}_r{h}", "clip%05d.npz" % (c["slot"] * R + h - 1))
            assert os.path.exists(src), src
            dst = os.path.join(v, "clip%05d.npz" % c["slot"])
            if not os.path.lexists(dst):
                os.symlink(src, dst)
    json.dump([{"frames": c["rounds"][h - 1]["frames"]} for c in cl], open(os.path.join(d, "views", f"manifest_r{h}.json"), "w"))
print(f"{len(cl)} scenes, {R} rounds: views and manifests written under {d}/views")
