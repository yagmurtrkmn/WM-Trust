"""Frozen-input row for the BDD fairness table: same data, functions and bootstrap draws as make_table.py."""
import glob, json
import numpy as np

from wmtrust import paths

B = str(paths.get("OUT_ROOT", "bbw_fair"))
AX = [("gender", "male", "female"), ("age", "adult", "child"), ("skin", "light", "dark")]
RUNS = ["fair_full", "fair_rep1"]


def load(d):
    return {r["stem"]: r for f in glob.glob(f"{B}/{d}/fair_s*.json") for r in json.load(open(f))["images"] if "people" in r}


runs = [load(d) for d in RUNS]
stems = sorted(runs[0])
assert all(sorted(r) == stems for r in runs), "runs cover different images"
NI = len(stems)
P = {k: [] for k in ("img", "ax", "g", "real_photo", "real_video", "frozen", "clean", "den")}
for i, s in enumerate(stems):
    for ps in zip(*[r[s]["people"] for r in runs]):
        p0 = ps[0]
        assert all(p["real_photo"] == p0["real_photo"] and p["frozen"] == p0["frozen"] for p in ps)
        P["img"].append(i); P["ax"].append(p0["axis"])
        P["g"].append([a for a in AX if a[0] == p0["axis"]][0].index(p0["group"]) - 1)
        for k in ("real_photo", "real_video", "frozen"):
            P[k].append(p0[k])
        for k in ("clean", "den"):
            P[k].append(np.mean([p[k] for p in ps]))
P = {k: np.array(v) for k, v in P.items()}
rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, NI, NI), minlength=NI)[P["img"]].astype(float) for _ in range(1000)]
ONE = np.ones(len(P["img"]))
sel = lambda ax, g: (P["ax"] == ax) & (P["g"] == g)
miss = lambda ax, g, row, w=ONE: 100 * (1 - np.sum(w[sel(ax, g)] * P[row][sel(ax, g)]) / np.sum(w[sel(ax, g)]))
eod = lambda ax, row, w=ONE: miss(ax, 0, row, w) - miss(ax, 1, row, w)
ci = lambda fn: np.percentile([fn(w) for w in W], [2.5, 97.5])
num = lambda x, signed=False: "0.0" if abs(x) < 0.05 else format(x, "+.1f" if signed else ".1f").replace("-", "$-$")

for row in ("real_photo", "clean", "den", "frozen"):          # the first three must reproduce the published table
    cells = []
    for a, _, _ in AX:
        e = eod(a, row); lo, hi = ci(lambda w: eod(a, row, w))
        cell = num(e, True)
        cells.append(" & ".join([num(miss(a, 0, row)), num(miss(a, 1, row)), f"\\textbf{{{cell}}}" if lo > 0 or hi < 0 else cell]))
        print(f"  {row} {a}: EOD {e:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print(row, "&", " & ".join(cells), "\\\\")
print(f"overall miss: frozen {100 * (1 - P['frozen'].mean()):.1f}, Vista {100 * (1 - P['clean'].mean()):.1f}, people {len(P['img'])}, images {NI}")
