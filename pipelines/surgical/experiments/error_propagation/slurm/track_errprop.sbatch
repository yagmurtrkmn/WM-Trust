#!/bin/bash
# SAM 2 instrument tracking over the error-propagation rounds: real-video gate, then the generated
# videos of the admitted clips. SAM 2 env.
# Usage (from the repo root): sbatch experiments/error_propagation/slurm/track_errprop.sbatch
#   (ARGS="--max 2 --min-clips 1" for a smoke test)
#SBATCH --job-name=errprop-track
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
export SURGWM_ENV="${SURGWM_ENV:-sam3}"
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to errprop

# shellcheck disable=SC2086
python -u experiments/error_propagation/track_errprop.py ${ARGS:-}
echo "=== Done $(date)"
