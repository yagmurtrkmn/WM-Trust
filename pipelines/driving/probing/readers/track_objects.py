"""Object-level motion and persistence of the RepE arms, by tracking: the SAM 3 tracker is seeded on every real frame-0
GT box (nuScenes) and run over the 25 frames of the real continuation and of each
arm. Per object and frame it gives a box and a mask area, so three things come out of one pass, each generated clip read
against the real clip's own objects:
  displacement  path length of the track centre over its alive frames, relative to the same object in the real clip
  leave         the track ends or its box touches the border before frame 24 (real objects leave too: the floor)
  survival      alive at frame 24 with mask area >= 25% of its frame-0 area (dissolution = not surviving)
Stores: the image-only copies written by prepare_tracker_store_dev.py (arm/clipNNNNN.npz, keys f00..f24).
  python track_objects.py --store OUT_ROOT/repe/persist_store --arms attempt0,policy,oracle,pushed,randompush \
      --start 0 --limit 32 --out OUT_ROOT/repe/persist/part0.json
"""
import argparse, io, json, os, sys, tempfile, time
import numpy as np
from PIL import Image

from wmtrust import paths

p = argparse.ArgumentParser()
p.add_argument("--store", required=True)
p.add_argument("--arms", default="attempt0,policy,oracle,pushed,randompush")
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--nusc_root", default=str(paths.get("DATA_ROOT", "nuscenes")))
p.add_argument("--start", type=int, default=0)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--manifest", default=str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json")), help="relative to driving_dir or absolute (Waymo: manifest_waymo_all_full.json, with --nusc_root = Waymo root)")
p.add_argument("--max_objects", type=int, default=12, help="largest frame-0 boxes first")
p.add_argument("--out", required=True)
a = p.parse_args()
for d in (a.driving_dir, os.path.join(a.driving_dir, "core"), os.path.join(a.driving_dir, "analysis")):
    sys.path.insert(0, d)
import eval_pipeline as ep
from dataset_adapters import load_vista_frame
from sam3_object_tracker import run_tracker

ep._NUSC_VERSION = "v1.0-trainval"
manifest = ep.use_manifest(a.manifest if os.path.isabs(a.manifest) else os.path.join(a.driving_dir, a.manifest))
nusc = ep.get_nusc(a.nusc_root)
choice = json.load(open(os.path.join(a.store, "choice.json")))
ids = choice["clips"][a.start:]
if a.limit:
    ids = ids[:a.limit]
arms = a.arms.split(",")
W, H = 1024, 576


def store_frames(arm, idx):
    z = np.load(os.path.join(a.store, arm, "clip%05d.npz" % idx))
    fr = [np.asarray(Image.open(io.BytesIO(z["f%02d" % k].tobytes())).convert("RGB")) for k in range(25)]
    z.close()
    return fr


def real_frames(idx):
    return [np.asarray(load_vista_frame(os.path.join(a.nusc_root, f))) for f in manifest[idx]["frames"][:25]]


def track(frames, seeds):
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(td, "%d.jpg" % i), quality=95)
        return run_tracker(td, seeds)["tracks"]


def compact(tracks):
    """raw per-frame box + area per object, kept so labels can be re-derived (slow fades, tracker blips) without re-tracking."""
    return {oid: {t: ([round(x, 1) for x in v["box"]], int(v["area"])) if v else None for t, v in tr.items()} for oid, tr in tracks.items()}


def summarise(tracks):
    """Per object: alive frames, centre path length, left (border or death before 24), survived (alive at 24, area >= 25%)."""
    out = {}
    for oid, tr in tracks.items():
        alive = sorted(int(t) for t, v in tr.items() if v is not None)
        if not alive or 0 not in alive:
            out[oid] = {"alive": alive, "path": 0.0, "left": True, "survived": False}
            continue
        cs = {t: ((tr[str(t)]["box"][0] + tr[str(t)]["box"][2]) / 2, (tr[str(t)]["box"][1] + tr[str(t)]["box"][3]) / 2) for t in alive}
        path = float(sum(np.hypot(cs[t2][0] - cs[t1][0], cs[t2][1] - cs[t1][1]) for t1, t2 in zip(alive[:-1], alive[1:])))
        last = tr[str(alive[-1])]["box"]
        border = last[0] <= 2 or last[1] <= 2 or last[2] >= W - 2 or last[3] >= H - 2
        a0 = max(tr["0"]["area"], 1)
        survived = (24 in alive) and tr["24"]["area"] >= 0.25 * a0
        out[oid] = {"alive": alive, "path": path, "left": bool(alive[-1] < 24 or border), "survived": bool(survived), "area_ratio_24": (tr["24"]["area"] / a0) if 24 in alive else 0.0}
    return out


rows = []
t_all = time.time()
for n, idx in enumerate(ids):
    t0 = time.time()
    aligned = ep.get_aligned_real_gt(nusc, manifest[idx]["frames"][:25], W, H)
    gt0 = aligned.get(0, [])
    gt0 = sorted(gt0, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:a.max_objects]
    if not gt0:
        rows.append({"idx": idx, "n_objects": 0})
        continue
    seeds = [[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in gt0]
    rec = {"idx": idx, "n_objects": len(seeds), "seeds": gt0, "videos": {}}
    rec["raw"] = {}
    tr = track(real_frames(idx), seeds); rec["videos"]["real"] = summarise(tr); rec["raw"]["real"] = compact(tr)
    for arm in arms:
        if os.path.exists(os.path.join(a.store, arm, "clip%05d.npz" % idx)):
            tr = track(store_frames(arm, idx), seeds); rec["videos"][arm] = summarise(tr); rec["raw"][arm] = compact(tr)
    # per-clip object displacement ratio vs real, over objects the tracker holds >= 5 frames in the real clip
    real = rec["videos"]["real"]
    ok = [o for o, v in real.items() if len(v["alive"]) >= 5 and v["path"] > 1.0]
    for arm, vid in rec["videos"].items():
        oids = [o for o in vid if not o.startswith("_")]
        if ok:
            vid["_disp_ratio"] = float(np.mean([min(vid[o]["path"] / real[o]["path"], 3.0) for o in ok if o in vid]))
        vid["_leave_rate"] = float(np.mean([vid[o]["left"] for o in oids]))
        vid["_survival"] = float(np.mean([vid[o]["survived"] for o in oids]))
    rows.append(rec)
    print(f"[{n + 1}/{len(ids)}] clip {idx}: {len(seeds)} objects, " + ", ".join(f"{k} disp {v.get('_disp_ratio', float('nan')):.2f} leave {v['_leave_rate']:.2f} surv {v['_survival']:.2f}" for k, v in rec["videos"].items())
          + f" | {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rows, open(a.out, "w"))
print(f"done {len(rows)} clips in {time.time() - t_all:.0f} s; wrote {a.out}", flush=True)
