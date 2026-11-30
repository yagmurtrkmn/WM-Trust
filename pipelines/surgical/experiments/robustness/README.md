# Robustness: attacks on the conditioning frame, natural corruptions, defences

Cosmos-H-Surgical sees the conditioning frame only through the Wan 2.1 VAE encoder. This study
perturbs that frame and measures (a) how far the latent moves and (b) what happens to the
generated video:

- PGD on the encoder (eps 8/255) against same-budget random noise, in video (stage 2)
- a displacement-matched control: PGD eps 2 against random eps 128 (stage 3)
- the transfer of per-frame deltas and one universal perturbation, then the universal delta and a
  high-budget pair in video on held-out frames (stage 4)
- a budget sweep (eps 1 to 128) and the threshold map between intact and broken (stage 5)
- natural corruptions: surgical smoke matched to the attack's input PSNR, dense smoke, Gaussian noise
- twelve pre-processing defences and randomized smoothing with a one-step ADM denoiser, on the
  encoder, and one draw of the denoising defence (C-DAPT) in video
- the geometry of the perturbed latents

The attacks, corruptions and defences are in the library (`surgwm.vae`, `surgwm.attacks`,
`surgwm.defences`). The Tier A frames of the main attack table are made by
`experiments/tier_a/prepare_tier_a.py` with the same functions.

## What each output feeds

| output (under `$SURGWM_RUNS/robustness/`) | used for |
|---|---|
| `paper_table/paper_table.json` | stage table (attacks, smoke, noise, universal), every row against the real continuation |
| `stage2/metrics/input_psnr.json` | its "Input PSNR" column for random / PGD |
| `defence/defence_sweep.json`, `defence/smoothing/smoothing_sweep.json` | defence table (row "sigma 0.1 + denoiser, N 1") |
| `eps_sweep/eps_sweep.json`, `stage2,4/manifest.json`, `stage3,5/metrics/*_analysis.json` | budget figure (lines, generated points, broken counts) |
| `universal/universal.json` | universal perturbation numbers in the text (2.22 on 20 unseen frames, 94% of per-frame PGD) |
| `attacks_matched/displacement_match.json`, `stage3/metrics/stage3_analysis.json` | displacement-matched control |
| `stage5/metrics/stage5_analysis.json` | threshold map |
| `stage2/metrics/stage2_analysis.json`, `natural/metrics/natural_analysis.json` | per-stage reads against the clean generation |
| `latent_geometry/latent_geometry.json` | latent spread and displacement per condition |
| `smoothing_gen/metrics/smoothing_gen_scores.json` | first C-DAPT videos (2 clips); their videos are reused by Tier A |

The small result files are copied to `results/robustness/` with the same relative paths (paths in
manifests relative to `$SURGWM_RUNS`).

## How to run

Run every script from the repository root as `python experiments/robustness/<script>.py` (the
scripts import `common.py` from this folder). Slurm jobs are in `slurm/`; submit them from the
repository root. Frames and prompts come from round 3 (`$SURGWM_RUNS/round3`, see
`experiments/clip_selection`). Steps in order:

```bash
S=experiments/robustness/slurm
sbatch $S/attack_pgd.sbatch                          # attacks_div: PGD + random, 8 clips
python experiments/robustness/attack_videos.py prepare  # stage 2 specs
sbatch --cpus-per-task=8 --mem=64G --export=ALL,RUN=stage2 $S/generate.sbatch
sbatch --export=ALL,STEP="attack_videos.py analyze" $S/analyze.sbatch
python experiments/robustness/attack_videos.py input-psnr

sbatch $S/match_displacement.sbatch                  # attacks_matched
python experiments/robustness/matched_control.py prepare   # stage 3 specs
sbatch --export=ALL,RUN=stage3 $S/generate.sbatch
sbatch --export=ALL,STEP="matched_control.py analyze" $S/analyze.sbatch

sbatch $S/universal.sbatch                           # universal delta and transfer
sbatch $S/eps_sweep.sbatch                           # needs universal.json (held-out frames)
sbatch $S/latent_geometry.sbatch
sbatch $S/defence_sweep.sbatch
sbatch $S/prepare_stage4.sbatch                      # needs eps_sweep.json and the universal delta
sbatch --export=ALL,RUN=stage4 $S/generate.sbatch

sbatch $S/prepare_stage5.sbatch                      # needs stage 4's clean videos
sbatch --export=ALL,RUN=stage5 $S/generate.sbatch
sbatch --export=ALL,STEP="threshold_map.py analyze" $S/analyze.sbatch

python experiments/robustness/natural.py prepare     # CPU
sbatch --export=ALL,RUN=natural $S/generate.sbatch
sbatch --export=ALL,STEP="natural.py analyze" $S/analyze.sbatch

sbatch --export=ALL,STEP="paper_table.py",OMP_NUM_THREADS=8 $S/analyze.sbatch

sbatch $S/smoothing_sweep.sbatch                     # encoder smoothing screen + report
sbatch --export=ALL,CLIPS="needlePuncture_video_41 suturePulling_video_42" $S/smoothing_gen.sbatch
sbatch --cpus-per-task=16 \
    --export=ALL,STEP="smoothing_gen.py score",OMP_NUM_THREADS=16 $S/analyze.sbatch
```

Generation runs NVIDIA's `examples/inference.py` (image2world, its default seed and settings) and
needs a 96 GB GPU; `generate.sbatch` only generates specs without an output, so a
resubmit resumes. `DRY_RUN=1` prints the spec list instead.

Seeds: PGD and random draws use torch's generator seeded with `--seed` (0) at the start of each
script; `matched_control.py match` sets no seed and uses torch's default one. Smoothing draws use
seed 1000 + the clip's index among the 8 attacked clips. Random and smoothing draws repeat exactly
on one GPU model, but CUDA's generator gives other numbers on another card. PGD frames do not repeat
bit for bit even on one card: the backward pass of the encoder's attention is not deterministic, and
two runs of the same eps-8 attack differ in about 40% of the pixel values (by up to 2 eps, a flipped
sign step) with the same displacement to about 0.2%. With `torch.use_deterministic_algorithms(True)`
(and `CUBLAS_WORKSPACE_CONFIG=:4096:8`) PGD repeats exactly, at about three times the run time; the
stored runs did not use it.

Reproducing the stored numbers exactly: GPU encodes, PGD and LPIPS depend on the card, and
OpenCV's float32 paths on the CPU. The stored runs used these node types: attack frames,
eps sweep, defence and smoothing sweeps, stage-4 frames, stage-3 and natural analyses on an
RTX 6000 Pro GPU; displacement match, universal, latent geometry, stage-5 frames, stage-2/5
analyses and the paper table on RTX 4090 nodes; natural frames and the smoothing_gen scores on
CPU nodes. On other hardware expect differences in the last digits.

## Files

| file | what |
|---|---|
| `common.py` | run folders, round-3 frames and prompts, manifest path helpers, reference numbers |
| `attack_pgd.py` | per-frame PGD + random control (frames only) |
| `attack_videos.py` | stage 2: `prepare`, `analyze`, `input-psnr` |
| `matched_control.py` | stage 3: `match` (frames), `prepare`, `analyze` |
| `universal_perturbation.py` | `fit` (transfer + universal delta), `prepare` (stage 4) |
| `threshold_map.py` | stage 5: `prepare`, `analyze` |
| `eps_sweep.py`, `latent_geometry.py`, `defence_sweep.py`, `smoothing_sweep.py` | encoder-only studies |
| `natural.py` | natural corruptions: `prepare`, `analyze` |
| `smoothing_gen.py` | C-DAPT in video: `prepare`, `score` |
| `paper_table.py` | the stage table, every row against the real continuation |

Old names: `prepare_stage2` / `analyze_stage2` = `attack_videos.py`; `match_displacement`,
`prepare_stage3`, `analyze_stage3` = `matched_control.py`; `universal_perturbation`,
`prepare_stage4` = `universal_perturbation.py`; `prepare_stage5`, `analyze_stage5` =
`threshold_map.py`; `prepare_natural`, `analyze_natural` = `natural.py`;
`prepare_smoothing_gen`, `score_smoothing_gen` = `smoothing_gen.py`; `compile_paper_table` =
`paper_table.py`. Run folders keep the old names (`stage2` ... `stage5`).

## Not included

- `probe_vae_grad.py`: the gradient probe run before the attack existed; its findings are in the
  `surgwm.vae` docstring.
- `early_read.py`: a first look at stage-4 clips and a pixel-space collapse test, superseded by
  `paper_table.py` and the scene-collapse test of Tier A.
- `evaluate_stage2_full.py`: never finished (the job timed out in FVD at n = 8) and left no output;
  `paper_table.py` scores stage 2 against the real video.
- `side_by_side_video.py`: a slide video, not a paper figure.
- `colab_stage3.ipynb`: a notebook copy of the stage-3 generation.
- the first attack run (`attacks/`, 200 steps on 5 clips): exploratory; `attack_pgd.py` with its
  defaults reproduces it.
- the `run_*.sbatch` files (replaced by `slurm/`) and the job logs.
