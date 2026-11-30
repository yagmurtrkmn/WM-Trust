#!/bin/bash
# Stage-5 specs: rand32 / pgd1 / rand64 / pgd2 on the 6 stage-4 frames. Needs a GPU node (the VAE
# import pulls in transformer_engine). Writes $SURGWM_RUNS/robustness/stage5/{specs, manifest.json}.
#   sbatch experiments/robustness/slurm/prepare_stage5.sbatch
#SBATCH --job-name=cosmos-prep5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/threshold_map.py prepare
