# Tier A

The numbers of the main surgery tables: clean fidelity against reference predictions
(`tab:surg_clean`), attacks and the C-DAPT defence (`tab:sarrarp_attacks`), and the surgical clips of
Figure 4. Five conditions per round-4 clip, each generated with the clip's round-4 prompt and the
generator's default seed, so each is a paired comparison with the clean generation:

| condition | conditioning frame |
|---|---|
| `clean` | the round-4 frame |
| `rand8` | uniform noise in [-8, 8]/255 per pixel, the same-budget control |
| `pgd8` | PGD on the VAE encoder, eps 8/255, 50 signed steps of 1/255, random start |
| `pgd8_cdapt` | pgd8 through C-DAPT: Gaussian noise sigma 0.10 on [0, 1], then the one-step ADM denoiser |
| `clean_cdapt` | the clean frame through C-DAPT (what the defence costs with no attack) |

C-DAPT adds the same noise draw to a clip's clean and attacked frames. Seeds come from the clip name.
Every clip is scored on frames 1..92 against the real continuation, with three references: the
conditioning frame repeated (`frozen`), the clean generation's first frame repeated (`frozen_gen`) and
the real continuation of a clip from another procedure (`floor`). Intervals: bootstrap over procedures
(and over clips). See the docstring of `score_tier_a.py` for every metric.

## Commands

From the repository root, after clip selection (`experiments/clip_selection`, round 4). The steps
write to `$SURGWM_RUNS/tierA/`.

1. Conditioning frames and specs (GPU, about 25 min for 105 clips):
   `sbatch experiments/tier_a/slurm/prepare.sbatch`, which runs `prepare_tier_a.py prep`.
   It writes `specs/<clip>__<condition>.png|txt|json`, `prep.json` (input PSNR and latent displacement
   of every frame) and `order.json` (generation order: clips shuffled within each procedure with a
   fixed seed and dealt round-robin over procedures, so any prefix is balanced). Videos already made
   from the same frame and prompt by robustness stage 2 (clean, rand, pgd), stage 4 (clean, rand8)
   and smoothing_gen (both C-DAPT conditions) are copied into `outputs/` instead of generated, if
   those runs exist.
2. Generation (Cosmos, a GPU node): `sbatch --export=ALL,STREAM=0 experiments/tier_a/slurm/generate.sbatch`
   and the same with `STREAM=1`. Each job generates the next `MAX` (default 60) missing videos of its
   stream (`prepare_tier_a.py queue --stream S --nstreams 2 --max 60`); a clip's five conditions run
   together. Resubmit until nothing is left.
3. Scoring (GPU, about 1.5 min per clip on a 4090): `sbatch experiments/tier_a/slurm/score.sbatch`.
   It scores every clip whose five videos exist and that has no record yet (`scores/<clip>.json` and
   `.npz`), then runs the report. It can run while generation continues.
4. Report (CPU, a few minutes):

   ```
   python experiments/tier_a/score_tier_a.py report
   python experiments/tier_a/score_tier_a.py report --clips experiments/tier_a/clips_paper28.txt
   ```

   The first pools all scored clips into `tierA_results.json`, the second only the clips in the list
   into `tierA_results_paper28.json`. Run with 8 CPUs, as the score job does, to reproduce the stored
   files byte for byte: the BLAS thread count moves FVD and the scene similarities in the 8th digit.

## Results

- `results/tierA/tierA_results.json`: all 105 clips.
- `results/tierA/tierA_results_paper28.json`: the 28 clips (9 procedures) the paper's tables report,
  the clips that were complete when the tables were made (`clips_paper28.txt`). Clean PSNR 16.79,
  SSIM 0.664, LPIPS 0.356, MR 0.41; frozen frame 17.34; floor 13.82; S_MSE -0.13 [-0.28, -0.01];
  pgd8 PSNR 9.45, FVD 3599; scene collapse (DINO) +0.112 [+0.089, +0.133], 28/28.

The paper's table builders read these files.

## Not included

- `run_score_tierA_4090.sbatch`: the same job as `run_score_tierA.sbatch` on a 4090 node; the one
  `slurm/score.sbatch` takes the node from `sbatch` flags.
