#!/bin/bash
#SBATCH --job-name=cosmos-round2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x_%j.out
# Generates the 14 round-2 clips with Cosmos-H-Surgical (image2world, the released defaults:
# 35 steps, guidance 7, seed 0) into $SURGWM_RUNS/round2/outputs. One GPU, about 21 min per clip:
# multi-GPU torchrun died at init on this node (NCCL illegal memory access, no P2P over PCIe).
# Usage, from the repository root, after select_round2.py:
#   sbatch experiments/clip_selection/slurm/generate_round2.sbatch
# Log: $SURGWM_RUNS/round2/logs/
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to round2
R2="$SURGWM_RUNS/round2"
cd "$COSMOS_REPO/predict"
python examples/inference.py -i "$R2"/specs/*.json -o "$R2"/outputs --inference-type=image2world
echo "=== done $(date): $(ls "$R2"/outputs/*.mp4 | wc -l) videos"
