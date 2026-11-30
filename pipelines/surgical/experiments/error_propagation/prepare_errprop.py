#!/usr/bin/env python
"""Error propagation: three chained 5.75 s rounds per clip, closed and open loop (paper Table
sarrarp_errprop).

  closed loop   round h+1 is conditioned on the LAST GENERATED frame of round h
  open loop     round h+1 is conditioned on the REAL frame at that moment
  frozen        the round-1 conditioning frame repeated, the no-change baseline

Round 1 is the same generation in both loops: the round-4 conditioning frame and prompt with the
default seed, i.e. Tier A's clean video. It is regenerated so that its last frame is kept losslessly
(gen_errprop.py); Tier A's clean video checks the regeneration (score_errprop.py).

Timing: a round is 93 frames at 16 fps, frame 92 is 5.75 s (345 source frames) after frame 0.
Round h starts at anchor + 345 (h - 1), on round h-1's last frame; three rounds cover 17.25 s.

Prompts follow the real action at each round's start (round-3 templates and laterality rule, from
the annotated frame nearest the start, at most 0.5 s away). Both loops use the same prompt and seed
in every round, so they differ only in the conditioning frame.

Clips: round-4 clips whose three round starts all fall in an in-vocabulary action with a usable
annotated frame nearby, and whose round-3 ground truth ends before the last annotated frame;
20 of them, spread over procedures (round-robin over videos, alternating actions within one).

Inputs:  $SURGWM_RUNS/round4 (manifest.json, specs/<name>.png, .txt), SAR-RARP50 videos and masks
Outputs: $SURGWM_RUNS/errprop/clips.json, specs/ (png, txt, json per round), gt/<name>_r<h>.mp4

Usage:
  python experiments/error_propagation/prepare_errprop.py prep [--dry-run]
  python experiments/error_propagation/prepare_errprop.py next --stream 0 --nstreams 2
      prints the specs this stream can generate now; closed-loop specs appear once the previous
      round's last frame exists (gen_errprop.py writes it)
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict

from surgwm import paths
from surgwm.data import sarrarp50 as sar
from surgwm.generation.cosmos import rollout_stem, runnable_specs
from surgwm.generation.specs import write_spec
from surgwm.io.jsonfile import read_json, write_json

RUN, SOURCE = "errprop", "round4"
N_CLIPS, N_ROUNDS = 20, 3
STEP = 345  # source frames between round starts: 92 frames at 16 fps
MAX_SEG_GAP = 30  # annotated frame used for laterality: within 0.5 s


def round_prompt(video: str, f: int) -> tuple[dict | None, str | None]:
    """Prompt, action and laterality of a round starting at source frame f, or (None, reason)."""
    c, s, e = sar.action_at(sar.action_segments(video), f)
    if c not in sar.ACTIONS:
        return None, f"action {c} at {f}"
    near = min(sar.annotated_frames(video), key=lambda a: abs(a - f))
    if abs(near - f) > MAX_SEG_GAP:
        return None, f"no annotated frame within {MAX_SEG_GAP} of {f}"
    cmap = sar.load_classmap(video, near)
    side, method, n_inst = sar.derive_laterality(cmap) if cmap is not None else (None, "mask unreadable", 0)
    if side is None:
        return None, method
    return dict(
        prompt=sar.prompt_for(c, side),
        action=sar.ACTIONS[c],
        action_class=c,
        segment=[s, e],
        actor_side=side,
        laterality_frame=near,
        laterality_method=method,
        n_instruments=n_inst,
    ), None


def candidates() -> tuple[list[dict], Counter]:
    """Round-4 clips that can run N_ROUNDS rounds, with their per-round prompts; rejection counts."""
    out, why = [], Counter()
    last_ann = {}
    for m in read_json(paths.runs(SOURCE, "manifest.json")):
        v = m["video"]
        if v not in last_ann:
            last_ann[v] = max(sar.annotated_frames(v))
        starts = [m["anchor_frame"] + STEP * h for h in range(N_ROUNDS)]
        if starts[-1] + sar.SPAN > last_ann[v]:
            why["past last annotated frame"] += 1
            continue
        rounds = [
            dict(
                prompt=m["prompt"],
                action=m["action"],
                action_class=m["action_class"],
                segment=m["segment"],
                actor_side=m["actor_side"],
                laterality_frame=m["anchor_frame"],
                laterality_method=m["laterality_method"],
                n_instruments=m["n_instruments"],
            )
        ]
        for f in starts[1:]:
            r, reason = round_prompt(v, f)
            if r is None:
                why[reason.split(" at ")[0].split(" within")[0]] += 1
                break
            rounds.append(r)
        else:
            for r, f in zip(rounds, starts, strict=True):
                r["start_frame"] = f
                r["start_seconds"] = round(f / sar.FPS_SRC, 3)
            out.append(dict(name=m["name"], video=v, action=m["action"], rounds=rounds))
    return out, why


def spread(cands: list[dict], n: int) -> list[dict]:
    """Round-robin over procedures; within a procedure, alternate actions."""
    by_vid = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by_vid[c["video"]][c["action"]].append(c)
    queues = {}
    for v, by_act in by_vid.items():
        q, acts = [], sorted(by_act)
        while any(by_act[a] for a in acts):
            for a in acts:
                if by_act[a]:
                    q.append(by_act[a].pop(0))
        queues[v] = q
    picks = []
    while len(picks) < n and any(queues.values()):
        for v in sorted(queues):
            if queues[v] and len(picks) < n:
                picks.append(queues[v].pop(0))
    return picks


def prep(args):
    run = paths.runs(RUN)
    specs, outs, gt_dir, src = run / "specs", run / "outputs", run / "gt", paths.runs(SOURCE)
    cands, why = candidates()
    print(f"{len(cands)} of the round-4 clips can run {N_ROUNDS} rounds; rejected: {dict(why)}")
    clips = spread(cands, N_CLIPS)
    print(f"selected {len(clips)}: per video {dict(sorted(Counter(c['video'] for c in clips).items()))}")
    print(f"  round-1 actions {dict(Counter(c['action'] for c in clips))}")
    print(
        f"  prompt changes between rounds: "
        f"{sum(r['prompt'] != c['rounds'][0]['prompt'] for c in clips for r in c['rounds'][1:])}"
    )
    if args.dry_run:
        for c in clips:
            print(
                f"  {c['name']:30s} "
                + " | ".join(
                    f"{r['start_seconds']:7.2f}s {r['action']}/{r['actor_side']}" for r in c["rounds"]
                )
            )
        return
    for d in (specs, outs, gt_dir):
        d.mkdir(parents=True, exist_ok=True)
    for c in clips:
        name = c["name"]
        for h, r in enumerate(c["rounds"], 1):
            gt = gt_dir / f"{name}_r{h}.mp4"
            if not gt.exists():
                sar.extract_clip(c["video"], r["start_frame"], gt)
            if h == 1:
                shutil.copy2(src / "specs" / f"{name}.png", specs / f"{rollout_stem(name, 1, '')}.png")
                write_spec(specs, rollout_stem(name, 1, ""), r["prompt"])
                continue
            real = specs / f"{rollout_stem(name, h, 'open')}.png"
            if not real.exists():
                sar.extract_frame(c["video"], r["start_frame"], real)
            write_spec(specs, rollout_stem(name, h, "open"), r["prompt"])
            write_spec(specs, rollout_stem(name, h, "closed"), r["prompt"])  # its PNG comes from round h-1
        c["gt"] = [f"gt/{name}_r{h}.mp4" for h in range(1, N_ROUNDS + 1)]
    # round 1's prompt must be round 4's byte for byte, or round 1 is not Tier A's clean video
    for c in clips:
        assert (specs / f"{c['name']}__r1.txt").read_text().strip() == (
            src / "specs" / f"{c['name']}.txt"
        ).read_text().strip(), c["name"]
    path = write_json(run / "clips.json", clips, indent=1)
    print(f"-> {path}")


def nxt(args):
    """Runnable specs of this stream: per clip round 1, then the closed chain, then the open loop."""
    run = paths.runs(RUN)
    clips = read_json(run / "clips.json")
    todo = runnable_specs(clips, run / "specs", run / "outputs", N_ROUNDS, args.stream, args.nstreams)
    print("\n".join(str(p) for p in todo))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="select clips, extract frames and ground truth, write specs")
    p.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("next", help="print the specs a stream can generate now")
    q.add_argument("--stream", type=int, required=True)
    q.add_argument("--nstreams", type=int, default=2)
    args = ap.parse_args()
    {"prep": prep, "next": nxt}[args.cmd](args)


if __name__ == "__main__":
    main()
