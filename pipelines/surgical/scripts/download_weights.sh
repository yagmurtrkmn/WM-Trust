#!/usr/bin/env bash
# Weights that are not on Hugging Face: the ADM denoiser of C-DAPT and its code.
#
#   bash scripts/download_weights.sh           # into $SURGWM_MODELS/adm (default ~/models/adm)
#
#   adm/256x256_diffusion_uncond.pt   unconditional 256x256 ImageNet ADM (Dhariwal & Nichol 2021),
#                                     the one-step denoiser of Carlini et al. 2023 (~2.1 GB)
#   adm/guided-diffusion/             openai/guided-diffusion at the commit used, imported by
#                                     surgwm.defences.denoise (it is not pip-installable)
#
# Everything else is fetched from Hugging Face on first use, into the HF cache: Cosmos-H-Surgical and
# Cosmos-Predict2.5-2B (the Wan 2.1 VAE), SAM 2.1 hiera-large (facebook/sam2.1-hiera-large),
# DINO ViT-B/16 (facebook/dino-vitb16), CLIP ViT-B/32 (openai/clip-vit-base-patch32); cd-fvd
# downloads its I3D and VideoMAE-v2 checkpoints itself.
set -euo pipefail

DEST="${SURGWM_MODELS:-$HOME/models}/adm"
ADM_URL="https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt"
GD_URL="https://github.com/openai/guided-diffusion.git"
GD_COMMIT="22e0df8183507e13a7813f8d38d51b072ca1e67c"

mkdir -p "$DEST"
if [[ ! -f "$DEST/256x256_diffusion_uncond.pt" ]]; then
    curl -L -C - -o "$DEST/256x256_diffusion_uncond.pt.part" "$ADM_URL"
    mv "$DEST/256x256_diffusion_uncond.pt.part" "$DEST/256x256_diffusion_uncond.pt"
fi
if [[ ! -d "$DEST/guided-diffusion/.git" ]]; then
    git clone "$GD_URL" "$DEST/guided-diffusion"
fi
git -C "$DEST/guided-diffusion" checkout --quiet "$GD_COMMIT"
ls -la "$DEST"
