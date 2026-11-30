#!/bin/bash
# Activation dumps, the frozen-video reader, object readers and their AUCs (Fig. 6). The readers are not shipped;
# this job fits them under OUT_ROOT/repe, which READER_DIR must point at (the default when OUT_ROOT is outputs).
source "$(dirname "$0")/_common.sh"
A="$PY $DRV/probing/activations"; R="$PY $DRV/probing/readers"; I="$PY $DRV/probing/interventions"
NM=$MAN/manifest_clear_btb.json; WM=$MAN/manifest_waymo_all_full.json; HO=$MAN/probing/ho_clips.json; H=$OUT/repe/ho
run mkdir -p $H   # fit_object_readers.py writes readers.* here before the held-out generations create it
# 1. activations recorded during sampling (development clips), cached per denoising step
run $A/dump_activations.py --driving_dir $DRV --mode nusc --clip_manifest $NM --start 0 --end 959 --stride 3
run $A/dump_activations.py --driving_dir $DRV --mode waymo --part 0/1
for st in 12 16 18 20; do run $A/cache_activations.py --set nusc --step $st; run $A/cache_activations.py --set waymo --step $st; done
# 2. the frozen-video reader, and the per-block directions used for steering
run $R/fit_video_reader.py --steps 12,16,18,20 --save_dirs mid@12
run $R/save_block_directions.py --step 12 --out $OUT/repe/direction_all_s12.npz
# 3. object readers, fitted on the development clips tracked by SAM 3
run $A/generate_dev_clips.py --driving_dir $DRV --part 0/1
# two more attempts per development clip (seed = clip index + 2000 / 3000) for the tracker store
for off in 2000 3000; do run $I/generate_with_push.py --driving_dir $DRV --seed_offset $off --part 0/1 --out $OUT/repe/gen_nusc_s$((off / 1000)); done
run $A/dump_object_activations.py --part 0/1 --out $OUT/repe/objdump
run $R/prepare_tracker_store_dev.py --out $OUT/repe/persist_store
run $R/track_objects.py --store $OUT/repe/persist_store --arms attempt0,policy,oracle,pushed,randompush --out $OUT/repe/persist/rep0.json
run $R/fit_object_readers.py
run cp $OUT/repe/ho/readers.npz $OUT/repe/ho/readers.json $OUT/repe/   # OUT_ROOT/repe now holds the four refit reader files
# 4. held-out clips: three seeds per clip (offsets 0, 2000, 3000); regeneration picks among these stored videos
ONLY_N=$([ -n "${SMOKE:-}" ] && echo "--only $(smoke nusc)" || true); ONLY_W=$([ -n "${SMOKE:-}" ] && echo "--only $(smoke waymo)" || true)
for off in 0 2000 3000; do
  run $A/generate_heldout.py --manifest $NM --root $NUSC --clips $HO --set nusc --seed_offset $off $ONLY_N --out $H/nusc_s$((off / 1000))
  run $A/generate_heldout.py --manifest $WM --root $WAYMO --clips $HO --set waymo --seed_offset $off $ONLY_W --out $H/waymo_s$((off / 1000)); done
# 5. objects on the held-out clips, flags (rule a / b), scores and AUCs
run $R/prepare_tracker_store.py
run $R/track_objects.py --store $H/trk --arms s0,s2,s3 --out $H/trk_part0.json
run $R/prepare_tracker_store_waymo.py
run $R/track_objects.py --store $H/trk_waymo --manifest $WM --nusc_root $WAYMO --arms s0 --out $H/wtrk_part0.json
for set in nusc waymo; do
  run $R/flag_clips.py --set $set --stage flags
  run $R/flag_clips.py --set $set --stage rows
  run $R/score_heldout.py --set $set --manifest $([ $set = nusc ] && echo $NM || echo $WM) --root $([ $set = nusc ] && echo $NUSC || echo $WAYMO); done
run $R/object_reader_auc_nuscenes.py
run $R/object_reader_auc_waymo.py
