#!/bin/bash
# Generate the missing videos of one robustness run with NVIDIA's examples/inference.py
# (image2world, its default seed and settings). RUN is the run folder under
# $SURGWM_RUNS/robustness: stage2, stage3, stage4, stage5 or natural.
#
# Resumable: the spec list is filtered to the specs without an output first and handed to a single
# inference call, so the weights load once and a timeout costs only the clip in flight.
# Run this on a GPU node with enough memory (inference peaks near 30 GB of VRAM). DRY_RUN=1 prints the list and stops.
#   sbatch --export=ALL,RUN=stage2 experiments/robustness/slurm/generate.sbatch
#   (stage 2 was run with --cpus-per-task=8 --mem=64G)
#SBATCH --job-name=cosmos-rob-gen
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
D="$SURGWM_RUNS/robustness/${RUN:?set RUN to stage2, stage3, stage4, stage5 or natural}"
[[ -n "${DRY_RUN:-}" ]] || surgwm_log_to robustness

ALL=("$D"/specs/*.json)
TODO=()
for s in "${ALL[@]}"; do
    n=$(basename "$s" .json)
    [[ -f "$D/outputs/$n.mp4" ]] || TODO+=("$s")
done
echo "${#TODO[@]} clips to generate (of ${#ALL[@]}; $((${#ALL[@]} - ${#TODO[@]})) already done)"
if [[ -n "${DRY_RUN:-}" ]]; then printf '%s\n' "${TODO[@]}"; exit 0; fi
if [[ ${#TODO[@]} -eq 0 ]]; then echo "nothing to do"; exit 0; fi

mkdir -p "$D/outputs"
cd "$COSMOS_REPO/predict"
python -u examples/inference.py -i "${TODO[@]}" -o "$D/outputs" --inference-type=image2world
echo "=== Done $(date) ==="
DONE=("$D"/outputs/*.mp4)
echo "clips now present: ${#DONE[@]} / ${#ALL[@]}"
