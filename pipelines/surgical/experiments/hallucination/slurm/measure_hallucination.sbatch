#!/bin/bash
# Instrument persistence on the gated round-2 clips, generated vs real, SAM 2 env.
# Usage (from the repo root): sbatch experiments/hallucination/slurm/measure_hallucination.sbatch [concept]
#SBATCH --job-name=sam2-hallu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
export SURGWM_ENV="${SURGWM_ENV:-sam3}"
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to hallucination

python -u experiments/hallucination/measure_hallucination.py --concept "${1:-instrument}"
echo "=== Done $(date)"
