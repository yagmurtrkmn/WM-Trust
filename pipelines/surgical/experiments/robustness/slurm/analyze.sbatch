#!/bin/bash
# One analysis step of experiments/robustness on a 4090 node (LPIPS on the GPU, the rest on CPU).
# STEP is the script and its arguments, e.g.
#   sbatch --export=ALL,STEP="attack_videos.py analyze" experiments/robustness/slurm/analyze.sbatch
#   sbatch --export=ALL,STEP="paper_table.py",OMP_NUM_THREADS=8 experiments/robustness/slurm/analyze.sbatch
#   sbatch --cpus-per-task=16 --export=ALL,STEP="smoothing_gen.py score" \
#       experiments/robustness/slurm/analyze.sbatch
# The README lists the step of each table and the node type the stored numbers came from.
#SBATCH --job-name=cosmos-rob-analyze
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
# shellcheck disable=SC2086
python -u experiments/robustness/${STEP:?set STEP}
echo "=== Done $(date) ==="
