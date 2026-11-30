# surgwm

Evaluation of NVIDIA's Cosmos-H-Surgical-Predict (2B, image-to-world) on the SAR-RARP50 test split:
clean fidelity, adversarial robustness, hallucination (instrument tracking) and error propagation.
This is the surgery part of the WM-Trust study.

Each generation conditions on one frame and a text prompt and produces 93 frames at 16 fps
(5.8 s, 1280x704), with the released sampler settings: 35 steps, guidance 7, seed 0.

## Layout

```
src/surgwm/         the library: paths, video I/O, dataset and clip selection, Cosmos specs and
                    generation, metrics, bootstrap, VAE, attacks, defences, SAM 2 tracking
experiments/        one folder per study, each with a README, CLI scripts and slurm/ jobs
  clip_selection/     which clips are evaluated (rounds 2, 3, 4)
  tier_a/             the main surgery tables: clean, attack and C-DAPT on 105 clips
  clean_fidelity/     clean generation against reference predictions (earlier draft)
  robustness/         PGD, displacement control, universal perturbation, budget sweep,
                      natural corruptions, pre-processing defences, randomized smoothing
  hallucination/      SAM 3 / SAM 2 calibration and instrument persistence
  error_propagation/  three chained rounds, closed and open loop
paper/              builders for the paper's tables and figures, and RESULTS.txt
results/            the small result files the tables are built from
scripts/            setup: dataset download, NVIDIA repo, ADM weights
slurm/common.sh     shared job prologue (conda env, GPU choice, paths)
tests/              CPU tests, no data or GPU needed
```

## Setup

```bash
conda env create -f environment.yml
conda activate surgwm
bash scripts/setup_cosmos.sh          # NVIDIA Cosmos-H-Surgical at the pinned commit
pip install -e ".[fvd,dev]"
bash scripts/fetch_sarrarp50.sh       # SAR-RARP50 test split, MD5-checked (CC BY-NC-SA 4.0)
bash scripts/download_weights.sh      # ADM denoiser for the C-DAPT defence
```

Model weights from Hugging Face (Cosmos-H-Surgical, Cosmos-Predict2.5-2B, SAM 2.1, DINO, CLIP,
VideoMAE-v2) download on first use. SAM 2 tracking runs in its own environment: see
`experiments/hallucination/README.md`.

Locations come from environment variables (`src/surgwm/paths.py`):

| variable | default | holds |
|---|---|---|
| `SURGWM_DATA` | `data/` | datasets |
| `SURGWM_RUNS` | `runs/` | specs, frames, videos, scores, logs |
| `SURGWM_MODELS` | `~/models` | weights not on Hugging Face |
| `COSMOS_REPO` | `third_party/Cosmos-H-Surgical` | NVIDIA's repo |

Run folders keep the names of the original research tree (`round4`, `tierA`, `errprop`,
`robustness/stage2`, ...), so `SURGWM_RUNS` can point at an existing set of runs.

## Running

Each study's README lists its steps in order. The usual chain is:

1. `experiments/clip_selection`: write the manifest and extract the conditioning frames and real
   continuations.
2. Prepare the conditions of a study (frames and spec files), then generate on a GPU node.
3. Score on a GPU, then run the report on CPU.
4. `paper/`: build the tables and figures from `results/` (or from `--root "$SURGWM_RUNS"`).
   See `paper/README.md` for which builder makes which table or figure.

Slurm jobs are submitted from the repository root, for example
`sbatch experiments/tier_a/slurm/score.sbatch`.
The `.sbatch` files carry no partition or node lines; add your cluster's partition and GPU request before submitting.
Robustness scripts import a sibling `common.py`, so run them as `python experiments/robustness/<script>.py`.

```bash
ruff check . && ruff format --check .
pytest
```

## Reproducibility

- The paper's surgery tables report 28 clips from nine procedures (`experiments/tier_a/clips_paper28.txt`,
  `results/tierA/tierA_results_paper28.json`), the clips that were complete when the tables were made.
  `results/tierA/tierA_results.json` holds all 105.
- Generation is not bitwise deterministic across processes, even at a fixed seed.
- Re-extracted ground-truth clips decode to the same frames at about 40 dB but are not byte-identical
  to the stored ones (the libx264 encode depends on the thread count). Score against stored clips
  when comparing with the paper.
- Scores agree exactly when computed on the same GPU type; across GPU types LPIPS and embedding
  similarities can move in the last digits. Reports reproduce the stored files byte for byte with
  8 CPU threads.

## Not included

Exploration whose results are not in the paper (earlier selection rounds, probes, prompt sweeps,
one-off analyses) is left out. Each study's README lists what was left out and why.
