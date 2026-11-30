#!/bin/bash
# Smoothed conditioning frames (one C-DAPT draw, sigma 0.10) for CLIPS x CONDS, then their videos
# with the stage-2 command and defaults. DRY_RUN=1 prepares the frames and prints the spec list.
#   sbatch --export=ALL,CLIPS="needlePuncture_video_41 suturePulling_video_42",CONDS="pgd clean" \
#       experiments/robustness/slurm/smoothing_gen.sbatch
#SBATCH --job-name=cosmos-smooth-gen
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
[[ -n "${DRY_RUN:-}" ]] || surgwm_log_to robustness
D="$SURGWM_RUNS/robustness/smoothing_gen"
# shellcheck disable=SC2086
python -u experiments/robustness/smoothing_gen.py prepare --clips ${CLIPS:?set CLIPS} --conds ${CONDS:-pgd clean}
specs=()
for c in $CLIPS; do for k in ${CONDS:-pgd clean}; do specs+=("$D/specs/${c}__${k}_smooth010.json"); done; done
if [[ -n "${DRY_RUN:-}" ]]; then printf '%s\n' "${specs[@]}"; exit 0; fi
cd "$COSMOS_REPO/predict"
python -u examples/inference.py -i "${specs[@]}" -o "$D/outputs" --inference-type=image2world
echo "=== Done $(date) ==="
