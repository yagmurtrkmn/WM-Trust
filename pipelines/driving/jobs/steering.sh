#!/bin/bash
# Pushing U-Net activations or the CLIP embedding along the reader directions, on every clip or only flagged ones (Table 4, I.27).
# Needs probing.sh (held-out generations, scores and tracker records); the regeneration rows come from probing.sh.
source "$(dirname "$0")/_common.sh"
I="$PY $DRV/probing/interventions"; R="$PY $DRV/probing/readers"
NM=$MAN/manifest_clear_btb.json; H=$OUT/repe/ho; IP=$OUT/repe/inpush19
CL=$([ -n "${SMOKE:-}" ] && smoke nusc || "$PY" -c "import json,sys; print(','.join(map(str,json.load(open(sys.argv[1]))['nusc'])))" $MAN/probing/ho_clips.json)
SC="--set nusc --manifest $NM --root $NUSC"
# 1. push every clip: reader direction at alpha 5, 1, 0.5, and a random direction of the alpha-5 size (steps 0-9, all blocks)
P="--driving_dir $DRV --clips $CL --steer_steps 0-9 --steer_half both --steer_blocks all"
run $I/generate_with_push.py $P --steer_alpha 5 --out $H/steer_a5
run $I/generate_with_push.py $P --steer_alpha 5 --steer_random --out $H/steer_rnd5
run $I/generate_with_push.py $P --steer_alpha 1 --out $H/steer_a1
run $I/generate_with_push.py $P --steer_alpha 0.5 --out $H/steer_a05
# score_pushed.py reads <set>_<store>, the tracker stores read the plain names (prepare_flagged_clip_push.py links the same way)
for s in steer_a5 steer_rnd5 steer_a1 steer_a05; do run ln -sfn $s $H/nusc_$s; done
run $I/prepare_tracker_store_push.py
run $R/track_objects.py --store $H/trk_steer --arms s0,steer_a5,steer_rnd5 --out $H/trk_steer/part0.json
run $I/prepare_tracker_store_push_low_alpha.py
run $R/track_objects.py --store $H/trk_steer --arms s0,steer_a1,steer_a05 --out $H/trk_steer/part21_0.json
run $I/score_pushed.py $SC --rows_file $MAN/probing/rows_push_every_clip.json --tag _steer
run $I/score_pushed.py $SC --rows_file $MAN/probing/rows_push_low_alpha.json --tag _steer21
run $I/table_push_every_clip.py
run $I/table_push_low_alpha.py
# 2. push only the clips flagged by rule b (and a random direction / random clips of the same count)
run $I/rows_flagged_push.py
run $I/score_pushed.py $SC --rows_file $H/steer17g_rows.json --tag _steer17g
run $I/tracker_columns_flagged.py
# 3. push the CLIP embedding of the conditioning frame (every development clip, a ladder of strengths, then flagged clips)
run $I/clip_vae_scene_features.py --out $OUT/repe/vaedir
run $I/push_clip_embedding.py --out $IP
run $I/push_clip_embedding_ladder.py --out $IP
run $R/track_objects.py --store $IP --arms none,clip1,clip2,clip3,clip5,cliprnd5,vae05,vae1,vaernd05 --out $IP/trk_part0.json
run $I/score_clip_push.py
run $I/score_clip_push_ladder.py
run $I/push_clip_embedding_extra_clips.py --out $IP
run $I/prepare_flagged_clip_push.py
run $R/track_objects.py --store $H/trk26 --arms s0,clip2,clip3 --out $H/trk26/part0.json
run $I/score_pushed.py $SC --rows_file $H/steer26_rows.json --tag _steer26
run $I/table_flagged_clip_push.py
