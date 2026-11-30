#!/bin/bash
# Stage-4 specs: 6 held-out frames x {clean, universal, rand8, pgdhi, randhi}; the high budget comes
# from eps_sweep.json (16/255). Writes $SURGWM_RUNS/robustness/stage4/{specs, manifest.json}.
#   sbatch experiments/robustness/slurm/prepare_stage4.sbatch
#SBATCH --job-name=cosmos-prep4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/universal_perturbation.py prepare --n-frames 6
