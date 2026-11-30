#!/bin/bash
# HSD / nDTW / DYN on the SAM 2 instrument tracks of the gated clips, SAM 2 env (needs fastdtw).
# The original run used a single GPU node. Run the known-answer tests first, in an env with
# pytest and fastdtw: pytest tests/test_tracking_trajectory.py
# Usage (from the repo root): sbatch experiments/hallucination/slurm/measure_trajectory.sbatch [concept]
#SBATCH --job-name=sam2-traj
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
export SURGWM_ENV="${SURGWM_ENV:-sam3}"
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to hallucination

python -u experiments/hallucination/measure_trajectory.py --concept "${1:-instrument}"
echo "=== Done $(date)"
