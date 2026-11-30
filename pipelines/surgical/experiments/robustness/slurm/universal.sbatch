#!/bin/bash
# Transfer of the per-frame deltas and the universal perturbation (eps 8, 50 steps, 20 held-out
# frames). Encoder only. Writes $SURGWM_RUNS/robustness/universal.
#   sbatch experiments/robustness/slurm/universal.sbatch
#SBATCH --job-name=cosmos-uap
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/universal_perturbation.py fit --eps 8 --steps 50 --n-heldout 20
echo "=== Done $(date) ==="
