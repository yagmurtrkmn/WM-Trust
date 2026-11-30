#!/bin/bash
#SBATCH --job-name=tierA-score
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x_%j.out
# Scores every Tier A clip whose five videos exist and that is not yet scored, then reports.
# Rerun as generation continues: scored clips are skipped.
# Usage, from the repository root:
#   sbatch experiments/tier_a/slurm/score.sbatch
#   sbatch --export=ALL,MAX=5 experiments/tier_a/slurm/score.sbatch          # at most 5 new clips
#   sbatch --export=ALL,GPU=1 experiments/tier_a/slurm/score.sbatch
# Log: $SURGWM_RUNS/tierA/logs/
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to tierA
python -u experiments/tier_a/score_tier_a.py score ${MAX:+--max "$MAX"}
python -u experiments/tier_a/score_tier_a.py report
echo "=== done $(date)"
