"""Is weather confounded with city in the nuScenes clips we score? Counted, not assumed."""
import collections, json, os

from wmtrust import paths

NR = str(paths.get("DATA_ROOT", "nuscenes"))
MD = str(paths.get("MANIFEST_DIR"))
V = "v1.0-trainval"

scene = {s["token"]: s for s in json.load(open(os.path.join(NR, V, "scene.json")))}
log = {l["token"]: l for l in json.load(open(os.path.join(NR, V, "log.json")))}
sample = {s["token"]: s for s in json.load(open(os.path.join(NR, V, "sample.json")))}
sd = json.load(open(os.path.join(NR, V, "sample_data.json")))
by_file = {d["filename"]: d for d in sd if d["filename"].endswith(".jpg")}

for cond, n in (("clear", 959), ("rain", 212), ("night", 131)):
    man = json.load(open(os.path.join(MD, "manifest_%s_btb.json" % cond)))
    man = man if isinstance(man, list) else man.get("clips", man)
    cities, scenes, descs = collections.Counter(), set(), collections.Counter()
    for c in man[:n]:
        f = c["frames"][0]
        f = f if f.startswith(("samples", "sweeps")) else os.path.relpath(f, NR)
        d = by_file.get(f)
        if d is None:
            continue
        sc = scene[sample[d["sample_token"]]["scene_token"]]
        scenes.add(sc["token"])
        cities[log[sc["log_token"]]["location"]] += 1
        descs[sc["description"][:60]] += 1
    print("%-6s %4d clips, %3d scenes" % (cond, len(man[:n]), len(scenes)))
    for k, v in cities.most_common():
        print("        %-26s %4d clips  (%%%.0f)" % (k, v, 100.0 * v / max(sum(cities.values()), 1)))
