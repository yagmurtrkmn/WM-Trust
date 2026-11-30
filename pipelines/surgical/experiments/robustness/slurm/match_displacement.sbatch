#!/bin/bash
# Displacement-matched control (stage 3 frames): random noise swept up to PGD's displacement, and
# PGD at eps 2/255. Encoder only. Writes $SURGWM_RUNS/robustness/attacks_matched.
#   sbatch experiments/robustness/slurm/match_displacement.sbatch
#SBATCH --job-name=cosmos-pgd-match
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/matched_control.py match
echo "=== Done $(date) ==="
