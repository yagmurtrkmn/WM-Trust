#!/bin/bash
# Tier A conditioning frames: PGD, the random control and C-DAPT for every round-4 clip; reuses
# earlier robustness videos where valid. Resumable (prep.json). Writes $SURGWM_RUNS/tierA.
#   sbatch --export=ALL,GPU=0 experiments/tier_a/slurm/prepare.sbatch
#SBATCH --job-name=tierA-prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to tierA
python -u experiments/tier_a/prepare_tier_a.py prep
echo "=== Done $(date) ==="
