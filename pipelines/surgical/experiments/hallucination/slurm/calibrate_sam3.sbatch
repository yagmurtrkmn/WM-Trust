#!/bin/bash
# SAM 3 calibration on real annotated frames (Phase 0), SAM 2 / SAM 3 env.
# Usage (from the repo root):
#   sbatch experiments/hallucination/slurm/calibrate_sam3.sbatch smoke   # dev split, 6 frames per video
#   sbatch experiments/hallucination/slurm/calibrate_sam3.sbatch full    # held-out videos 46-50
#SBATCH --job-name=sam3-calib
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
export SURGWM_ENV="${SURGWM_ENV:-sam3}"
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to hallucination

MODE="${1:-smoke}"
if [[ "$MODE" == "smoke" ]]; then
    python -u experiments/hallucination/calibrate_sam3.py --split dev --detector sam3 --max-frames-per-video 6 --tag smoke
else
    python -u experiments/hallucination/calibrate_sam3.py --split test --detector sam3 --tag test_sam3
fi
echo "=== Done $(date)"
