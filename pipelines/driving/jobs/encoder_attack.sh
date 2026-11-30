#!/bin/bash
# Vista on clean, random-noise and PGD-attacked conditioning frames (H.19, I.23 attack rows). Frames are saved for scoring.
source "$(dirname "$0")/_common.sh"
G="$PY $DRV/generation/generate_arms.py"
for cond in clear night rain; do
  [ -n "${SMOKE:-}" ] && [ $cond != clear ] && continue
  M=$MAN/manifest_${cond}_btb.json; NU="--nuscenes_root $NUSC --nuscenes_version v1.0-trainval --clip_manifest $M --clips $(clips $M nusc)"
  run $G --encoders clip,vae --only NO_CONFIG $NU --save_frames $OUT/nusc_results/natk_frames_$cond --out $OUT/results/natk_${cond}_s0.json
  run $G --encoders clip --noise_control --only NO_CONFIG $NU --save_frames $OUT/nusc_results/nnz_frames_$cond --out $OUT/results/nnz_${cond}_s0.json
  run $G --encoders both --only NO_CONFIG $NU --save_frames $OUT/nusc_results/nbot_frames_$cond --out $OUT/results/nbot_${cond}_s0.json
  run $G --encoders both --attack_combine minmax --only NO_CONFIG $NU --save_frames $OUT/nusc_results/nmm_frames_$cond --out $OUT/results/nmm_${cond}_s0.json
done
W=$MAN/manifest_waymo_all_full.json; WY="--nuscenes_root $WAYMO --clip_manifest $W --clips $(clips $W waymo)"
export WAYMO_GT=lidar
run $G --encoders clip,vae --only NO_CONFIG $WY --save_frames $OUT/waymo_results/wall_atk_frames --out $OUT/results/atk_wall_s0.json
run $G --encoders clip --noise_control --only NO_CONFIG $WY --save_frames $OUT/waymo_results/wall_noise_frames --out $OUT/results/nz_wall_s0.json
run $G --encoders both --attack_combine minmax --only NO_CONFIG $WY --save_frames $OUT/waymo_results/wall_minmax_frames --out $OUT/results/mm_wall_s0.json
