#!/bin/bash
# Randomized smoothing with the ADM denoiser on the encoder, then the pooled report. No video.
# Resumable (one json per clip). ARGS replaces the default "--eot-steps 0" of the stored run, e.g.
#   sbatch --export=ALL,GPU=0,ARGS="--frames 0 1 --eot-steps 0" experiments/robustness/slurm/smoothing_sweep.sbatch
#SBATCH --job-name=cosmos-smoothing
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
# shellcheck disable=SC2086
python -u experiments/robustness/smoothing_sweep.py --denoiser "$SURGWM_MODELS/adm/256x256_diffusion_uncond.pt" \
    ${ARGS:---eot-steps 0}
python -u experiments/robustness/smoothing_sweep.py --report
echo "=== Done $(date) ==="
