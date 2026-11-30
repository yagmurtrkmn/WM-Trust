#!/bin/bash
# Budget sweep on the encoder: PGD and random noise at eps 1..128/255 on 4 held-out frames.
# Writes $SURGWM_RUNS/robustness/eps_sweep/eps_sweep.json.
#   sbatch experiments/robustness/slurm/eps_sweep.sbatch
#SBATCH --job-name=cosmos-epssweep
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/eps_sweep.py
echo "=== Done $(date) ==="
