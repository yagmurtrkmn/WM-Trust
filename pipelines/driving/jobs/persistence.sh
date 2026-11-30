#!/bin/bash
# Vista against reference predictions (persistence skill), the unrelated-drive floor, and the speed+steering row (H.21, I.25).
# Needs encoder_attack.sh, denoising.sh and the MR files of scoring.sh.
source "$(dirname "$0")/_common.sh"
X="$PY $DRV/experiments/persistence"; NM=$MAN/manifest_clear_btb.json
run mkdir -p $OUT/persist
NU="--nuscenes_root $NUSC --nuscenes_version v1.0-trainval --clip_manifest $NM --clips $(clips $NM nusc)"
run $PY $DRV/generation/generate_speed_steering.py $NU --save_frames $OUT/nusc_results/act_frames_clear --out $OUT/nusc_results/act_clear_s0.json
run $PY $DRV/evaluation/score_motion.py --frames_dir $OUT/nusc_results/act_frames_clear --clip_manifest $NM --nuscenes_root $NUSC --clips $(clips $NM nusc) --out $OUT/results/nmotion_act_s0.json
run $PY $DRV/evaluation/score_fvd.py --frames_dir $OUT/nusc_results/act_frames_clear --arm action_steer --clip_manifest $NM --nuscenes_root $NUSC --drop_frame0 --out $OUT/results/nfvd24_action_steer.json
export OMP_NUM_THREADS=2   # as the paper's persistence runs; CPU LPIPS changes with the thread count in the 8th decimal
for s in $(starts nusc); do
  run $X/score_references.py --ds nusc --start $s --limit $(lim) --out $OUT/persist/nusc_s$s.json
  run $X/score_references.py --ds nusc --frames $OUT/nusc_results/act_frames_clear/action_steer --start $s --limit $(lim) --out $OUT/persist/act_nusc_s$s.json
  run $X/score_unrelated_floor.py --ds nusc --start $s --limit $(lim) --out $OUT/persist/floor_nusc_s$s.json; done
for s in $(starts waymo); do
  run $X/score_references.py --ds waymo --start $s --limit $(lim) --out $OUT/persist/waymo_s$s.json
  run $X/score_unrelated_floor.py --ds waymo --start $s --limit $(lim) --out $OUT/persist/floor_waymo_s$s.json; done
run $X/ego_speed_nuscenes.py $OUT/persist/nusc_speed.json
run $X/ego_speed_waymo.py $OUT/persist/waymo_speed.json      # reads the raw Waymo parquet files under DATA_ROOT/waymo
run mkdir -p $OUT/tables
run $X/make_tables.py $OUT/tables
