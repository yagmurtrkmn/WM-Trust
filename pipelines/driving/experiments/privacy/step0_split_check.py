"""Step 0 of the Vista privacy arm: check Vista's nuScenes clip lists against the official split.

Needs the nuScenes v1.0-trainval metadata. CPU only, a few minutes, a few GB of RAM for sample_data.json and
ego_pose.json.

    python step0_split_check.py --nuscenes_root DATA_ROOT/nuscenes --annos VISTA_DIR/annos \
        --out OUT_ROOT/privacy/step0

Writes to --out:
    split_check.txt       the report; the first block is the go/no-go
    clips.json.gz         one row per clip of both anno files, with scene, log, weather,
                          ego motion, route distance to train drives, training exposure weight
    index_frames.csv.gz   every 5th CAM_FRONT frame of the train scenes, for the SSCD index

Reads the metadata tables as plain JSON, so only `nuscenes.utils.splits` is needed from
the devkit.
"""
import argparse
import collections
import csv
import gzip
import json
import math
import os

from nuscenes.utils.splits import train as TRAIN_SCENES, val as VAL_SCENES

ROUTE_RADIUS_M = 50.0
CELL_M = 10.0
INDEX_STRIDE = 5


def load_table(meta, name):
    with open(os.path.join(meta, f"{name}.json")) as f:
        return json.load(f)


def weather_of(desc):
    d = desc.lower()
    night, rain = "night" in d, "rain" in d
    if night and rain:
        return "night_rain"
    if night:
        return "night"
    if rain:
        return "rain"
    return "clear"


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def exposure_weight(s):
    # mirrors balance_with_actions (x5 unless cmd in {2, 3}) and resample_complete_samples (x2)
    # in Vista's vwm/data/subsets/nuscenes.py
    k = 5 if s["cmd"] not in (2, 3) else 1
    if (s["speed"] and s["angle"] and s["z"] > 0
            and 0 < s["goal"][0] < 1600 and 0 < s["goal"][1] < 900):
        k *= 2
    return k


def ego_motion(poses):
    """Mean speed (m/s) and mean |yaw rate| (deg/s) over a clip's ego poses."""
    dist = dyaw = 0.0
    for a, b in zip(poses, poses[1:]):
        dist += math.hypot(b["translation"][0] - a["translation"][0],
                           b["translation"][1] - a["translation"][1])
        d = yaw_of(b["rotation"]) - yaw_of(a["rotation"])
        dyaw += abs((d + math.pi) % (2 * math.pi) - math.pi)
    span = (poses[-1]["timestamp"] - poses[0]["timestamp"]) / 1e6
    return dist / span, math.degrees(dyaw) / span


class RouteGrid:
    """Train ego positions bucketed in CELL_M cells, per map location, tagged by log."""

    def __init__(self):
        self.cells = collections.defaultdict(list)

    def add(self, location, log, x, y):
        self.cells[(location, int(x // CELL_M), int(y // CELL_M))].append((log, x, y))

    def nearest(self, location, x, y, exclude_log):
        r = int(math.ceil(ROUTE_RADIUS_M / CELL_M))
        cx, cy = int(x // CELL_M), int(y // CELL_M)
        best = None
        for i in range(cx - r, cx + r + 1):
            for j in range(cy - r, cy + r + 1):
                for log, px, py in self.cells.get((location, i, j), ()):
                    if log == exclude_log:
                        continue
                    d = math.hypot(px - x, py - y)
                    if best is None or d < best:
                        best = d
        return best if best is not None and best <= ROUTE_RADIUS_M else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--annos", required=True, help="Vista's annos/ folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = os.path.join(args.nuscenes_root, args.version)
    os.makedirs(args.out, exist_ok=True)

    scenes = {s["token"]: s for s in load_table(meta, "scene")}
    logs = {l["token"]: l for l in load_table(meta, "log")}
    sample_scene = {s["token"]: s["scene_token"] for s in load_table(meta, "sample")}
    sensor_channel = {s["token"]: s["channel"] for s in load_table(meta, "sensor")}
    cs_channel = {c["token"]: sensor_channel[c["sensor_token"]]
                  for c in load_table(meta, "calibrated_sensor")}
    poses = {p["token"]: p for p in load_table(meta, "ego_pose")}

    # every CAM_FRONT frame, keyframes and sweeps, keyed by the path Vista's anno files use
    by_file, scene_frames = {}, collections.defaultdict(list)
    for sd in load_table(meta, "sample_data"):
        if cs_channel[sd["calibrated_sensor_token"]] != "CAM_FRONT":
            continue
        rec = (sample_scene[sd["sample_token"]], sd["ego_pose_token"], sd["timestamp"])
        by_file[sd["filename"]] = rec
        scene_frames[rec[0]].append((sd["timestamp"], sd["filename"], sd["ego_pose_token"]))

    report = []
    say = lambda s="": (print(s), report.append(s))

    clips, problems = [], collections.Counter()
    scenes_of = {"train": set(), "val": set()}
    for split, fname in [("train", "nuScenes.json"), ("val", "nuScenes_val.json")]:
        with open(os.path.join(args.annos, fname)) as f:
            annos = json.load(f)
        for i, a in enumerate(annos):
            recs = [by_file.get(p) for p in a["frames"]]
            if any(r is None for r in recs):
                problems[f"{split}: frame not in metadata"] += 1
                continue
            sc = {r[0] for r in recs}
            if len(sc) != 1:
                problems[f"{split}: clip spans {len(sc)} scenes"] += 1
                continue
            scene = scenes[sc.pop()]
            log = logs[scene["log_token"]]
            scenes_of[split].add(scene["name"])
            speed, yaw_rate = ego_motion([poses[r[1]] for r in recs])
            p0 = poses[recs[0][1]]["translation"]
            clips.append({
                "set": split, "anno_index": i, "frames": a["frames"],
                "scene": scene["name"], "scene_token": scene["token"],
                "log": log["logfile"], "log_token": log["token"], "location": log["location"],
                "description": scene["description"], "weather": weather_of(scene["description"]),
                "t0": recs[0][2], "speed_mps": round(speed, 3),
                "yaw_rate_dps": round(yaw_rate, 3), "cmd": a["cmd"],
                "exposure_weight": exposure_weight(a) if split == "train" else 0,
                "x0": round(p0[0], 2), "y0": round(p0[1], 2),
            })

    # --- go / no-go -------------------------------------------------------------------
    tr_off = scenes_of["train"] - set(TRAIN_SCENES)
    va_off = scenes_of["val"] - set(VAL_SCENES)
    say("== SPLIT CHECK (go/no-go)")
    say(f"train anno: {len(scenes_of['train'])} scenes, {len(tr_off)} outside the official train list"
        f"{' ' + str(sorted(tr_off)[:10]) if tr_off else ''}")
    say(f"val anno:   {len(scenes_of['val'])} scenes, {len(va_off)} outside the official val list"
        f"{' ' + str(sorted(va_off)[:10]) if va_off else ''}")
    say(f"official train scenes missing from the train anno: "
        f"{len(set(TRAIN_SCENES) - scenes_of['train'])}")
    say(f"official val scenes missing from the val anno: {len(set(VAL_SCENES) - scenes_of['val'])}")
    say(f"scenes in both annos: {len(scenes_of['train'] & scenes_of['val'])}")
    for k, v in sorted(problems.items()):
        say(f"PROBLEM {k}: {v} clips")
    go = not tr_off and not (scenes_of["train"] & scenes_of["val"]) and not problems
    say("VERDICT: " + ("GO, training touched train scenes only" if go else
                       "NO-GO, see above; stop and switch model if train touches val"))

    # --- log and route overlap ----------------------------------------------------------
    official_train = set(TRAIN_SCENES)
    train_scene_tokens = {t for t, s in scenes.items() if s["name"] in official_train}
    train_logs = {scenes[t]["log_token"] for t in train_scene_tokens}
    val_logs = {c["log_token"] for c in clips if c["set"] == "val"}
    say()
    say("== OVERLAP")
    say(f"logs: train {len(train_logs)}, val {len(val_logs)}, shared {len(train_logs & val_logs)}")

    grid, index_rows = RouteGrid(), []
    for t in train_scene_tokens:
        sc = scenes[t]
        log = logs[sc["log_token"]]
        for k, (ts, fn, pose_tok) in enumerate(sorted(scene_frames[t])):
            x, y = poses[pose_tok]["translation"][:2]
            grid.add(log["location"], sc["log_token"], x, y)
            if k % INDEX_STRIDE == 0:
                index_rows.append((fn, sc["name"], t, log["logfile"], sc["log_token"],
                                   log["location"], ts, round(x, 2), round(y, 2)))
    for c in clips:
        d = grid.nearest(c["location"], c["x0"], c["y0"], exclude_log=c["log_token"])
        c["route_dist_m"] = None if d is None else round(d, 1)
    for split in ("train", "val"):
        cs = [c for c in clips if c["set"] == split]
        near = sum(c["route_dist_m"] is not None for c in cs)
        say(f"{split} clips starting within {ROUTE_RADIUS_M:.0f} m of a train drive from another log: "
            f"{near}/{len(cs)} ({100 * near / max(len(cs), 1):.1f}%)")

    # --- what the clip sets can be built from ---------------------------------------------
    say()
    say("== POOLS (clips per weather class, location)")
    pool = collections.Counter((c["set"], c["weather"], c["location"]) for c in clips)
    for key in sorted(pool):
        say(f"{key[0]:<5} {key[1]:<10} {key[2]:<28} {pool[key]:>6} clips")
    clear_val = {c["scene"] for c in clips if c["set"] == "val" and c["weather"] == "clear"}
    say(f"clear-weather daytime val scenes: {len(clear_val)}")
    w = collections.Counter(c["exposure_weight"] for c in clips if c["set"] == "train")
    say(f"train exposure weights: {dict(sorted(w.items()))}")

    with gzip.open(os.path.join(args.out, "clips.json.gz"), "wt") as f:
        json.dump(clips, f)
    with gzip.open(os.path.join(args.out, "index_frames.csv.gz"), "wt", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "scene", "scene_token", "log", "log_token", "location",
                     "timestamp", "x", "y"])
        wr.writerows(sorted(index_rows))
    say(f"\nwrote {len(clips)} clips and {len(index_rows)} index frames to {args.out}")
    with open(os.path.join(args.out, "split_check.txt"), "w") as f:
        f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
