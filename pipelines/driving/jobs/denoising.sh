#!/bin/bash
# One-shot diffusion denoising (noise sigma 0.1 + ADM) of the conditioning frame: clean, noisy and attacked inputs (H.19, I.23 + den rows).
source "$(dirname "$0")/_common.sh"
G="$PY $DRV/generation/generate_arms.py"; N="$PY $DRV/generation/generate_noise_denoised.py"
for cond in clear night rain; do
  [ -n "${SMOKE:-}" ] && [ $cond != clear ] && continue
  M=$MAN/manifest_${cond}_btb.json; NU="--nuscenes_root $NUSC --nuscenes_version v1.0-trainval --clip_manifest $M --clips $(clips $M nusc)"
  run $G --encoders both --defend both --denoiser $ADM --attacked_only --only "N 1, sigma 0.1;N 1, sigma 0.1, denoiser" $NU \
      --save_frames $OUT/nusc_results/ndf_frames_$cond --out $OUT/results/ndf_${cond}_s0.json
done
M=$MAN/manifest_clear_btb.json; NU="--nuscenes_root $NUSC --nuscenes_version v1.0-trainval --clip_manifest $M --clips $(clips $M nusc)"
run $G --encoders clip,vae --defend both --denoiser $ADM --only "N 1, sigma 0.1, denoiser" $NU \
    --save_frames $OUT/nusc_results/ndcv_frames_clear --out $OUT/nusc_results/ndcv_clear_s0.json
run $N $NU --denoiser $ADM --save_frames $OUT/nusc_results/nnzd_frames_clear --out $OUT/nusc_results/nnzd_clear_s0.json
W=$MAN/manifest_waymo_all_full.json; WY="--nuscenes_root $WAYMO --clip_manifest $W"
export WAYMO_GT=lidar
run $G --encoders both --denoiser $ADM --only "control: sigma 0, N 1;N 1, sigma 0.1;N 1, sigma 0.1, denoiser" $WY --clips $(clips $W waymo) \
    --save_frames $OUT/waymo_results/wall_frames --out $OUT/results/defboth_wall_s0.json
run $G --encoders clip,vae --defend both --denoiser $ADM --only "N 1, sigma 0.1;N 1, sigma 0.1, denoiser" --attacked_only $WY --clips $(clips $W waymo) \
    --save_frames $OUT/waymo_results/wall_defcv_frames --out $OUT/results/dcv_wall_s0.json
run $N $WY --clips $(day_clips $W) --denoiser $ADM --save_frames $OUT/waymo_results/noisedef_frames --out $OUT/waymo_results/noisedef_s0.json
