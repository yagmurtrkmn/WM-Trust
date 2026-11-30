#!/bin/bash
#SBATCH --job-name=clean-fidelity
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x_%j.out
# Scores the 26 clean generations of the clean-fidelity pool and writes clean_fidelity.json.
# Usage, from the repository root:
#   sbatch --export=ALL,GPU=1 experiments/clean_fidelity/slurm/score.sbatch
#   sbatch experiments/clean_fidelity/slurm/score.sbatch
# Log: $SURGWM_RUNS/fidelity/logs/
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to fidelity
python -u experiments/clean_fidelity/score_clean.py score
echo "=== done $(date)"
