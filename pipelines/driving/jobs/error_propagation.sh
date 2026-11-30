#!/bin/bash
# Closed- and open-loop rollouts over five rounds, their FVD and MR (H.22, I.26).
source "$(dirname "$0")/_common.sh"
X="$PY $DRV/experiments/error_propagation"; E="$PY $DRV/evaluation"
EN=$OUT/errprop_nusc; EW=$OUT/errprop; WM=$MAN/manifest_waymo_all_full.json
# --start counts positions in the scripts' own lists (usable scenes / eligible drives); the smoke clips sit at these positions
if [ -n "${SMOKE:-}" ]; then SN="39 44 47 61 65"; SW="52 74 97 102 111"; L=1; else SN=0; SW=0; L=0; fi
for s in $SN; do run $X/closed_loop_nuscenes.py --rounds 5 --start $s --limit $L --save_frames $EN/frames --out $EN/ep_s$s.json; done
for s in $SW; do run $X/closed_loop_waymo.py --rounds 5 --start $s --limit $L --save_frames $EW/frames --out $EW/ep_s$s.json; done
[ -n "${SMOKE:-}" ] && { echo "smoke: rollouts only (the round views, FVD, MR and tables need every scene)"; exit 0; }
run $X/nuscenes_round_views.py $EN
for h in 1 2 3 4 5; do
  V=$EN/views/r$h; VM=$EN/views/manifest_r$h.json
  for arm in closed open; do run $E/score_fvd.py --frames_dir $V --arm $arm --clip_manifest $VM --nuscenes_root $NUSC --drop_frame0 --out $EN/fvd_r${h}_$arm.json; done
  CL=$( [ -n "${DRY:-}" ] && echo "<every clip of $VM>" || all_clips $VM )
  run $E/score_motion.py --frames_dir $V --clip_manifest $VM --nuscenes_root $NUSC --clips "$CL" --out $EN/motion_r$h.json
done
export WAYMO_GT=lidar
for arm in closed_r1 closed_r2 closed_r3 closed_r4 closed_r5 open_r2 open_r3 open_r4 open_r5; do
  run $E/score_fvd.py --frames_dir $EW/frames --arm $arm --clip_manifest $WM --nuscenes_root $WAYMO --condition day --drop_frame0 --out $EW/fvd24_$arm.json; done
# Waymo per-round MR was scored on a view folder (motion_view/r<h>) whose builder is not part of this package.
run mkdir -p $OUT/tables
run $X/make_tables.py $OUT/tables
