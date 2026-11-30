#!/bin/bash
# SAM 2 tracking calibration on the real round-2 clips (writes the gate file), SAM 2 env.
# Usage (from the repo root): sbatch experiments/hallucination/slurm/calibrate_sam2.sbatch [deploy|clean] [concept]
#SBATCH --job-name=sam2-calib
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
export SURGWM_ENV="${SURGWM_ENV:-sam3}"
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to hallucination

python -u experiments/hallucination/calibrate_sam2.py --mode "${1:-deploy}" --concept "${2:-instrument}"
echo "=== Done $(date)"
