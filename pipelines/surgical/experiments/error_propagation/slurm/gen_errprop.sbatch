#!/bin/bash
# Generates one stream's error-propagation rounds (clips split by position in clips.json), the
# closed-loop chain of each clip in order. Resumable: a rerun picks up whatever is missing.
# Without GPU set, the job takes the GPU with the most free memory and stops if it has less than
# MIN_FREE_MB. WAIT delays that choice (for a second stream started right after the first, so the
# first one's memory shows). surgwm env, on a GPU node that can run Cosmos.
# Usage (from the repo root): sbatch --export=ALL,STREAM=0 experiments/error_propagation/slurm/gen_errprop.sbatch
#   (MAX=1 for a smoke test, NSTREAMS=2 by default)
#SBATCH --job-name=errprop-gen
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
sleep "${WAIT:-0}"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
if [[ -z "${GPU:-}" ]]; then
    read -r GPU FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | tr -d ' ' | tr ',' ' ' | sort -k2 -nr | head -1)
    echo "picked GPU $GPU with $FREE MiB free"
    if [[ "$FREE" -lt "${MIN_FREE_MB:-45000}" ]]; then echo "no GPU with enough free memory"; exit 1; fi
    export GPU
fi
source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
surgwm_log_to errprop

cd "$COSMOS_REPO/predict"
python -u "$SURGWM_REPO/experiments/error_propagation/gen_errprop.py" \
    --stream "${STREAM:?set STREAM}" --nstreams "${NSTREAMS:-2}" ${MAX:+--max $MAX}
echo "=== Done $(date)"
ls "$SURGWM_RUNS"/errprop/outputs/*.mp4 | wc -l
