#!/usr/bin/env python
"""Generate the error-propagation rounds of one stream, loading Cosmos-H-Surgical once.

Runs NVIDIA's examples/inference.py pipeline unchanged (setup defaults, image2world, seed 0, 35
steps, guidance 7; surgwm.generation.cosmos), but asks for the next runnable spec after every
video, so a closed-loop round starts as soon as the round before it has finished. Next to every
mp4 it writes <stem>_last.png, the last generated frame before compression; the next closed-loop
round is conditioned on that PNG.

Resumable: a rerun skips every video whose mp4 and _last.png both exist.

Inputs:  $SURGWM_RUNS/errprop/clips.json, specs/ (prepare_errprop.py prep)
Outputs: $SURGWM_RUNS/errprop/outputs/<stem>.mp4, <stem>_last.png

Usage (surgwm env, GPU with >= 45 GB free; see slurm/gen_errprop.sbatch):
  cd "$COSMOS_REPO/predict"
  python <repo>/experiments/error_propagation/gen_errprop.py --stream 0 --nstreams 2 [--max N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from surgwm import paths
from surgwm.generation.cosmos import CosmosGenerator, runnable_specs
from surgwm.io.jsonfile import read_json

RUN, N_ROUNDS = "errprop", 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", type=int, required=True)
    ap.add_argument("--nstreams", type=int, default=2)
    ap.add_argument("--max", type=int, default=10**9)
    a = ap.parse_args()

    run = paths.runs(RUN)
    specs, outs = run / "specs", run / "outputs"
    clips = read_json(run / "clips.json")

    def runnable() -> list[Path]:
        return runnable_specs(clips, specs, outs, N_ROUNDS, a.stream, a.nstreams)

    todo = runnable()
    print(f"=== stream {a.stream}: {len(todo)} runnable now", flush=True)
    if not todo:
        return

    gen = CosmosGenerator(todo[0], outs)
    done = 0
    while done < a.max:
        todo = runnable()
        if not todo:
            break
        spec = todo[0]
        out = gen.generate(spec)
        assert out and Path(out[0]).exists() and (outs / f"{spec.stem}_last.png").exists(), spec
        done += 1
        print(f"=== [{done}] {spec.stem} done, {len(todo) - 1} more runnable", flush=True)

    print(f"=== stream {a.stream}: {done} generated", flush=True)
    gen.close()


if __name__ == "__main__":
    main()
