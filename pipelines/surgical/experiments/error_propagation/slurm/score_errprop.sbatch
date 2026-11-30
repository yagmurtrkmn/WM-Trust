#!/bin/bash
# Scores every error-propagation clip whose five videos exist and is not yet scored, then reports.
# surgwm env. The stored scores were computed on an RTX PRO 6000 GPU; an RTX 4090 gives the same numbers
# within float noise.
# Usage (from the repo root): sbatch experiments/error_propagation/slurm/score_errprop.sbatch
#   (MAX=1 scores one clip; GPU=n picks the GPU)
#SBATCH --job-name=errprop-score
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to errprop

python -u experiments/error_propagation/score_errprop.py score ${MAX:+--max $MAX}
python -u experiments/error_propagation/score_errprop.py report
echo "=== Done $(date)"
