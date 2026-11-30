#!/usr/bin/env bash
# Clone NVIDIA's Cosmos-H-Surgical repository at the commit the paper used and install its predict
# package into the active environment (conda env from environment.yml).
#
#   conda activate surgwm
#   bash scripts/setup_cosmos.sh               # into $COSMOS_REPO (default third_party/Cosmos-H-Surgical)
#
# Needs git-lfs (in environment.yml) and uv (https://docs.astral.sh/uv/). Model weights are
# downloaded from Hugging Face on first use: log in with `hf auth login` and accept the licences of
# nvidia/Cosmos-Predict2.5-2B and nvidia/Cosmos-Guardrail1 first (see the repo's predict/docs/setup.md).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${COSMOS_REPO:-$REPO/third_party/Cosmos-H-Surgical}"
URL="https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical"
COMMIT="91ebde2ec5082ffcdd3707470b11c42f089fb384"

if [[ ! -d "$DEST/.git" ]]; then
    mkdir -p "$(dirname "$DEST")"
    git clone "$URL" "$DEST"
fi
cd "$DEST"
git fetch --quiet origin
git checkout --quiet "$COMMIT"
git lfs install --local
git lfs pull
echo "Cosmos-H-Surgical at $(git rev-parse HEAD)"

# install predict (and its cosmos-oss / cosmos-cuda packages) into the active environment,
# CUDA 12.8 build, as NVIDIA's setup guide does for an existing conda env
cd predict
uv sync --extra=cu128 --active --inexact
python -c "import cosmos_predict2; print('cosmos_predict2 ok')"
