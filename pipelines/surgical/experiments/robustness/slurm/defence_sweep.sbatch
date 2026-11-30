#!/bin/bash
# Twelve pre-processing defences on the encoder. Writes $SURGWM_RUNS/robustness/defence/defence_sweep.json.
#   sbatch experiments/robustness/slurm/defence_sweep.sbatch
#SBATCH --job-name=cosmos-defence
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/defence_sweep.py
echo "=== Done $(date) ==="
