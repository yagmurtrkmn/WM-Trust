# Error propagation: chained rollouts

Three chained rounds of 93 frames (17.25 s) on 20 clips from 7 procedures.

- closed loop: round h+1 starts from the last generated frame of round h (stored losslessly)
- open loop: round h+1 starts from the real frame at that moment
- frozen: the round-1 conditioning frame repeated, the no-change baseline

Both loops use the same seed and, in each round, a prompt for the real action at its start.
Round 1 is Tier A's clean video, regenerated so that its last frame is kept as a PNG.

Paper: Table `sarrarp_errprop` (`errprop_table.tex`) and the SAR-RARP50 sentence of the error
propagation results (closed loop 16.72 -> 13.92 dB, floor 14.12 dB in `errprop_results.json`).

## Steps

Run from the repository root; outputs go to `$SURGWM_RUNS/errprop/`.

```bash
python experiments/error_propagation/prepare_errprop.py prep            # clips.json, specs/, gt/ (CPU)
sbatch --export=ALL,STREAM=0 experiments/error_propagation/slurm/gen_errprop.sbatch   # a GPU node
sbatch --export=ALL,STREAM=1,WAIT=120 experiments/error_propagation/slurm/gen_errprop.sbatch
sbatch experiments/error_propagation/slurm/score_errprop.sbatch          # scores/, then the report
sbatch experiments/error_propagation/slurm/track_errprop.sbatch          # instruments.json (SAM 2 env)
python experiments/error_propagation/score_errprop.py report            # CPU, from scores/
```

| script | env | does |
|---|---|---|
| `prepare_errprop.py prep` | surgwm | selects the clips from round 4, extracts round GT clips and open-loop start frames, writes the specs |
| `prepare_errprop.py next` | surgwm | prints the specs a stream can generate now |
| `gen_errprop.py` | surgwm | generates in-process with the model loaded once (`surgwm.generation.cosmos`); writes `<stem>_last.png` next to each mp4 |
| `score_errprop.py score` | surgwm | PSNR, SSIM, MSE, LPIPS per round against the real frames for closed, open, frozen, frozen_start and floor; flow for MR; round 1 vs Tier A clean |
| `score_errprop.py report` | surgwm | `errprop_results.json` and `errprop_table.tex`: means, Persistence Skill, MR, 95% procedure-bootstrap intervals |
| `track_errprop.py` | sam3 | SAM 2 instrument persistence per round on the clips whose real 17.25 s pass the tracking gate (10 of 20) |

Inputs: `$SURGWM_RUNS/round4` (manifest and specs), `$SURGWM_RUNS/tierA/outputs` (clean videos,
for the round-1 check), the SAR-RARP50 videos and masks. Generation also needs the NVIDIA repo at
`$COSMOS_REPO` (scripts/setup_cosmos.sh).

The stored results are in `results/errprop/`: `clips.json`, `scores/`, `errprop_results.json`,
`errprop_table.tex`, `instruments.json`. `score_errprop.py report --run results/errprop --out <dir>`
rebuilds the json and the table from them.

## Not included

- `paper/rollout_fig.py` (the rollout figure) lives with the other paper figures.
- `paper/errprop_text.tex` and its render: draft text. Its paired intervals (closed vs frozen
  delta, closed vs floor, open vs frozen) were computed outside the scripts and are not produced
  here.
