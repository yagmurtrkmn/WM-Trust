# Shared prologue for every Slurm job of this repository. Source it from an sbatch script:
#
#   #!/bin/bash
#   #SBATCH --job-name=tierA-score ...
#   source "${SURGWM_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
#   surgwm_log_to tierA                 # optional: tee output to $SURGWM_RUNS/tierA/logs/
#   python -u -m ...
#
# Submit from the repository root (so $SLURM_SUBMIT_DIR is the repo) or export SURGWM_REPO.
# What it does:
#   * set -euo pipefail
#   * activates the conda env $SURGWM_ENV (default surgwm) from $CONDA_ROOT (default ~/miniconda3)
#   * GPU: $GPU if set, else an existing $CUDA_VISIBLE_DEVICES, else the GPU with the least memory in
#     use (Slurm does not track GPUs on this cluster, Gres is not configured: never pass --gres)
#   * exports SURGWM_REPO, SURGWM_DATA, SURGWM_RUNS, SURGWM_MODELS, COSMOS_REPO (repo-relative
#     defaults, as in surgwm.paths), puts src/ on PYTHONPATH, and gives matplotlib a private cache
#   * cd to the repository root
# shellcheck shell=bash

set -euo pipefail

SURGWM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SURGWM_REPO

# conda's activate scripts reference unset variables, so relax -u around them
set +u
# shellcheck disable=SC1091
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${SURGWM_ENV:-surgwm}"
set -u

surgwm_pick_gpu() {
    # index of the GPU with the least memory in use
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | sort -t, -k2 -n | head -1 | cut -d, -f1
}

if [[ -n "${GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi > /dev/null; then
    CUDA_VISIBLE_DEVICES="$(surgwm_pick_gpu)"
    export CUDA_VISIBLE_DEVICES
fi

export SURGWM_DATA="${SURGWM_DATA:-$SURGWM_REPO/data}"
export SURGWM_RUNS="${SURGWM_RUNS:-$SURGWM_REPO/runs}"
export SURGWM_MODELS="${SURGWM_MODELS:-$HOME/models}"
export COSMOS_REPO="${COSMOS_REPO:-$SURGWM_REPO/third_party/Cosmos-H-Surgical}"
export PYTHONPATH="$SURGWM_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
# private matplotlib cache: nodes differ in installed fonts, and a shared cache built on one
# node silently drops fonts on another
MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"
export MPLCONFIGDIR

cd "$SURGWM_REPO"

surgwm_info() {
    echo "=== ${SLURM_JOB_NAME:-job} ${SLURM_JOB_ID:-} on $(hostname) $(date)"
    echo "    env ${CONDA_DEFAULT_ENV:-?}  GPU ${CUDA_VISIBLE_DEVICES:-none}  runs $SURGWM_RUNS"
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
    fi
}

surgwm_log_to() {
    # surgwm_log_to <experiment>: from here on, also write the job's output to
    # $SURGWM_RUNS/<experiment>/logs/<job name>_<job id>.log
    local dir="$SURGWM_RUNS/$1/logs"
    local log="$dir/${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-$$}.log"
    mkdir -p "$dir"
    surgwm_info >> "$log"
    exec > >(tee -a "$log") 2>&1
}

surgwm_info
