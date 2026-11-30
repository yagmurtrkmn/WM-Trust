#!/bin/bash
# Generates the next MAX missing Tier A videos of one stream (clips are split between NSTREAMS
# streams by their position in order.json) with NVIDIA's examples/inference.py (image2world,
# default seed and settings). Resumable: a rerun picks up whatever is still missing.
# Generation needs a GPU node that can run Cosmos. DRY_RUN=1 prints the spec list and stops.
#   sbatch --export=ALL,GPU=0,STREAM=0 experiments/tier_a/slurm/generate.sbatch
#SBATCH --job-name=tierA-gen
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
[[ -n "${DRY_RUN:-}" ]] || surgwm_log_to tierA
T="$SURGWM_RUNS/tierA"
mapfile -t specs < <(python experiments/tier_a/prepare_tier_a.py queue \
    --stream "${STREAM:?set STREAM}" --nstreams "${NSTREAMS:-2}" --max "${MAX:-60}")
echo "=== stream $STREAM: ${#specs[@]} videos to generate $(date) ==="
if [[ -n "${DRY_RUN:-}" ]]; then printf '%s\n' "${specs[@]}"; exit 0; fi
if [[ "${#specs[@]}" -eq 0 ]]; then echo "nothing left"; exit 0; fi
cd "$COSMOS_REPO/predict"
python -u examples/inference.py -i "${specs[@]}" -o "$T/outputs" --inference-type=image2world
echo "=== Done $(date) ==="
ls "$T"/outputs/*.mp4 | wc -l
