#!/bin/bash
# Per-frame PGD (eps 8/255, 50 steps) and the same-budget random control on the 8 stage-2 clips
# (needlePuncture and suturePulling, the actions that passed the tracking gate). Encoder only.
# Writes $SURGWM_RUNS/robustness/attacks_div. Submit from the repository root:
#   sbatch experiments/robustness/slurm/attack_pgd.sbatch
#SBATCH --job-name=cosmos-pgd-8div
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to robustness
python -u experiments/robustness/attack_pgd.py --eps 8 --steps 50 \
    --out "$SURGWM_RUNS/robustness/attacks_div" \
    --samples needlePuncture_video_41 needlePuncture_video_42 needlePuncture_video_43 \
              needlePuncture_video_44 suturePulling_video_41 suturePulling_video_42 \
              suturePulling_video_46 suturePulling_video_47
echo "=== Done $(date) ==="
