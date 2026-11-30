#!/bin/bash
# Geometry of the conditioning latents under each perturbation. Encoder only.
# Writes $SURGWM_RUNS/robustness/latent_geometry.
#   sbatch experiments/robustness/slurm/latent_geometry.sbatch
#SBATCH --job-name=cosmos-latent-geom
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/latent_geometry.py
echo "=== Done $(date) ==="
