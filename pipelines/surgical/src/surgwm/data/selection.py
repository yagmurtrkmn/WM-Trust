"""Clip selection: which (procedure, anchor frame) pairs become evaluation clips, and their names.

Round 3 (50 clips). Candidates are segments of the four in-vocabulary actions that contain an
annotated anchor (a multiple of 60, so frame 0 has an exact instrument mask) at least 0.5 s into the
action, with the full 348-frame continuation inside the segment and before the last annotated frame;
the anchor is the middle such frame. Laterality comes from the mask (derive_laterality). Scarce
classes are taken whole, the rest filled evenly while spreading over procedures (cap 8 per video).
Names are ``<action>_<video>`` with ``_b``, ``_c`` ... for further clips of the same pair, in anchor
order.

Round 4 (every usable segment, 105 clips). All round-3 candidates; the 50 round-3 clips keep their
names, frames, prompts and ground truth, and new clips continue the round-3 suffixes.

These functions only decide and describe; ``extract_sample`` writes a clip's frame, ground truth
and spec.
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path

from surgwm.data import sarrarp50 as sr
from surgwm.generation.specs import write_spec

TARGET_ROUND3 = 50
PER_VIDEO_CAP = 8


def candidates() -> list[dict]:
    """Segments of in-vocabulary actions with an exactly-annotated anchor, in video then file order.

    Each is ``{"video", "cls", "start", "end", "dur", "anchor"}``.
    """
    out = []
    for video in sr.videos():
        ann = sr.annotated_frames(video)
        if not ann:
            continue
        last = max(ann)
        for s, e, c in sr.action_segments(video):
            if c not in sr.ACTIONS:
                continue
            anchors = [a for a in ann if s + sr.MARGIN <= a <= e - sr.SPAN and a + sr.SPAN <= last]
            if anchors:
                out.append({"video": video, "cls": c, "start": s, "end": e,
                            "dur": e - s, "anchor": anchors[len(anchors) // 2]})  # fmt: skip
    return out


def select(cands: list[dict], target: int = TARGET_ROUND3, per_video_cap: int = PER_VIDEO_CAP) -> list[dict]:
    """Round-3 rule: scarce classes taken whole; the rest filled evenly, spreading over videos.

    A class is scarce if it has at most ``target // 4`` candidates. The remaining quota is split
    evenly over the other classes (remainder to the first, scarcest), longer segments and less-used
    videos first; a video at the cap is skipped while any other candidate is below it.
    """
    by_cls = defaultdict(list)
    for c in cands:
        by_cls[c["cls"]].append(c)
    for v in by_cls.values():
        v.sort(key=lambda x: -x["dur"])  # prefer longer segments

    picks, vcount = [], Counter()
    order = sorted(by_cls, key=lambda c: len(by_cls[c]))  # scarcest first
    scarce = [c for c in order if len(by_cls[c]) <= target // len(sr.ACTIONS)]
    for c in scarce:
        for s in by_cls[c]:
            picks.append(s)
            vcount[s["video"]] += 1

    rest = [c for c in order if c not in scarce]
    quota = {c: (target - len(picks)) // len(rest) for c in rest}
    for i, c in enumerate(rest):  # give the remainder to the first class
        if i == 0:
            quota[c] += (target - len(picks)) - sum(quota.values())
    for c in rest:
        pool = list(by_cls[c])
        taken = 0
        while taken < quota[c] and pool:
            pool.sort(key=lambda s: (vcount[s["video"]], -s["dur"]))
            s = pool.pop(0)
            if vcount[s["video"]] >= per_video_cap and any(vcount[p["video"]] < per_video_cap for p in pool):
                continue
            picks.append(s)
            vcount[s["video"]] += 1
            taken += 1
    return picks


def suffix(k: int) -> str:
    """Name suffix of the k-th clip (1-based) of an (action, video) pair: "", "_b", "_c", ..."""
    return "" if k == 1 else f"_{chr(96 + k)}"


def manifest_entry(c: dict, name: str, side: str, method: str, n_inst: int) -> dict:
    """The manifest record of a selected candidate (key order as in the stored manifests)."""
    t = c["anchor"] / sr.FPS_SRC
    return {
        "name": name, "action_class": c["cls"], "action": sr.ACTIONS[c["cls"]],
        "video": c["video"], "segment": [c["start"], c["end"]],
        "anchor_frame": c["anchor"], "anchor_seconds": round(t, 3),
        "anchor_is_annotated": True, "seed_offset": 0,
        "actor_side": side, "laterality_method": method, "n_instruments": n_inst,
        "prompt": sr.prompt_for(c["cls"], side),
        "gt_clip": f"gt/{name}_gt.mp4", "input_frame": f"specs/{name}.png",
    }  # fmt: skip


def label(c: dict) -> tuple[str | None, str, int]:
    """Laterality of a candidate from its anchor mask: (side, method, n) or (None, reason, n)."""
    cmap = sr.load_classmap(c["video"], c["anchor"])
    if cmap is None:
        return None, "mask unreadable", 0
    return sr.derive_laterality(cmap)


def round3_manifest(picks: list[dict], log=print) -> tuple[list[dict], Counter]:
    """Round-3 manifest of the selected candidates, sorted by (class, video, anchor); clips whose
    mask is unreadable or shows no instrument are skipped. Returns (manifest, laterality methods)."""
    manifest, seen, methods = [], Counter(), Counter()
    for p in sorted(picks, key=lambda x: (x["cls"], x["video"], x["anchor"])):
        side, method, n_inst = label(p)
        if side is None:
            log(f"SKIP {p['video']}@{p['anchor']}: {method}")
            continue
        methods[method] += 1
        base = f"{sr.ACTIONS[p['cls']]}_{p['video']}"
        seen[base] += 1
        manifest.append(manifest_entry(p, base + suffix(seen[base]), side, method, n_inst))
    return manifest, methods


def round4_manifest(round3: list[dict], cands: list[dict], log=print) -> tuple[list[dict], Counter]:
    """Round-4 manifest: every candidate, round-3 clips as they were (``"round": 3``), new clips named
    with the next free suffix of their (action, video) (``"round": 4``). Returns (manifest, methods of
    the new clips)."""
    old_at = {(m["video"], m["anchor_frame"]): m for m in round3}
    keys = {(c["video"], c["anchor"]) for c in cands}
    missing = [k for k in old_at if k not in keys]
    assert not missing, f"round-3 anchors no longer candidates: {missing}"

    used = defaultdict(set)  # base name -> suffixes taken
    for m in round3:
        base = f"{m['action']}_{m['video']}"
        used[base].add(m["name"][len(base) :])

    manifest, methods = [], Counter()
    for c in sorted(cands, key=lambda x: (x["cls"], x["video"], x["anchor"])):
        m = old_at.get((c["video"], c["anchor"]))
        if m is not None:
            manifest.append({**m, "round": 3})
            continue
        side, method, n_inst = label(c)
        if side is None:
            log(f"SKIP {c['video']}@{c['anchor']}: {method}")
            continue
        methods[method] += 1
        base = f"{sr.ACTIONS[c['cls']]}_{c['video']}"
        k = 1
        while suffix(k) in used[base]:
            k += 1
        used[base].add(suffix(k))
        manifest.append({**manifest_entry(c, base + suffix(k), side, method, n_inst), "round": 4})
    names = [m["name"] for m in manifest]
    assert len(names) == len(set(names)), "duplicate names"
    return manifest, methods


def extract_sample(entry: dict, specs_dir: str | os.PathLike, gt_dir: str | os.PathLike) -> None:
    """Write a manifest entry's conditioning frame (specs/<name>.png), real continuation
    (gt/<name>_gt.mp4), prompt (specs/<name>.txt, with a trailing newline) and spec json."""
    specs_dir, gt_dir = Path(specs_dir), Path(gt_dir)
    name = entry["name"]
    sr.extract_frame(entry["video"], entry["anchor_frame"], specs_dir / f"{name}.png")
    sr.extract_clip(entry["video"], entry["anchor_frame"], gt_dir / f"{name}_gt.mp4")
    write_spec(specs_dir, name, entry["prompt"])
