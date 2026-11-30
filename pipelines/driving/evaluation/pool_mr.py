"""Pooled MR (sum of generated motion / sum of real) per arm over the nmotion_ndcv shards."""
import glob, json, sys
fs = sorted(glob.glob(sys.argv[1]))
d = json.load(open(fs[0])); print("keys:", list(d)[:6] if isinstance(d, dict) else type(d))
clips = [c for f in fs for c in (json.load(open(f))["clips"])]
print("files", len(fs), "clips", len(clips), "unique", len({c["idx"] for c in clips}))
v = lambda c: c["v"] if "v" in c else c
arms = [k for k in v(clips[0]) if k != "real"]
real = sum(v(c)["real"]["motion"] if isinstance(v(c)["real"], dict) else v(c)["real"] for c in clips)
for a in arms:
    s = sum(v(c)[a]["motion"] if isinstance(v(c)[a], dict) else v(c)[a] for c in clips)
    print(f"{a:60s} MR {s / real:.3f}")
