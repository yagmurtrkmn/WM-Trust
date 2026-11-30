#!/bin/bash
# Does Vista reproduce its nuScenes training clips (tab:privacy, figures privacy_sscd and privacy_block)? The split
# check, the member and non-member clip sets and their matched pairs, the denoising-loss membership score of Vista
# and SVD-XT, Vista's videos of the first 100 pairs, the SSCD index of training frames, the per-clip signals and
# replication scores, the statistics and the figures. tab:privacy is written by hand from stats.json.
# Runs in the generation environment (PY); step 0 needs nuscenes-devkit (NUSC_PY, default PY).
# The paper run stopped generation after Vista's videos of the first 100 pairs, as the rule fixed before any result
# requires when the loss score is null; SVD_VIDEOS=1 also generates SVD-XT's videos of the same pairs.
# --smoke: the first matched pair of manifests/privacy/pairs.json (one non-member, one member) through the loss
# score, generation and scoring, against the full SSCD index; no statistics or figures.
source "$(dirname "$0")/_common.sh"
E=$DRV/experiments/privacy; X="$PY $E"; P=$OUT/privacy; MP=$MAN/privacy
VISTA=$(p VISTA_DIR); CK=$(p CKPT_ROOT); NPY=${NUSC_PY:-$PY}

# weights: the three files against their sha256, then the VAE and CLIP that Vista and SVD-XT share (CPU)
echo "+ (cd $CK && sha256sum -c $E/ckpts.sha256)"; [ -n "${DRY:-}" ] || (cd "$CK" && sha256sum -c "$E/ckpts.sha256")
run $X/check_shared_weights.py --ckpts $CK

# step 0: Vista's clip lists against the official nuScenes split; every clip's scene, log, motion and
# exposure weight (clips.json.gz) and the SSCD index frames (index_frames.csv.gz)
run $NPY $E/step0_split_check.py --nuscenes_root $NUSC --annos $VISTA/annos --out $P/step0

# member and non-member clip sets and matched pairs, rebuilt from the metadata and checked against manifests/privacy
run $X/build_clip_sets.py --clips $P/step0/clips.json.gz --out $P/clip_sets
run $X/make_pairs.py --sets $P/clip_sets
run $X/clip_names.py check --sets $P/clip_sets --names $MP

# the CAM_FRONT keyframes and sweeps in one file read by offset (frames.py), and every frame the study reads is in it
if [ -f "$NUSC/cam_front.tar" ]; then echo "packed frames: $NUSC/cam_front.tar"
else run $X/pack_cam_front.py --src $NUSC --out $NUSC/cam_front; fi
run $X/check_pack_coverage.py

if [ -n "${SMOKE:-}" ]; then   # the rows of the first pair, non-member then member
  SETS=$P/smoke/sets; MANIFESTS=$SETS/clip_sets.json
  run "$PY" -c "import json,os,sys; c={r['id']: r for r in json.load(open(sys.argv[1]))}; os.makedirs(sys.argv[3], exist_ok=True); json.dump([c[i] for i in json.load(open(sys.argv[2]))[0]], open(os.path.join(sys.argv[3], 'clip_sets.json'), 'w'), indent=0)" $P/clip_sets/clip_sets.json $MP/pairs.json $SETS
else
  SETS=$P/clip_sets; MANIFESTS="$P/clip_sets/lane0.json $P/clip_sets/lane1.json"   # lanes: pairs 0-99
fi

# white-box membership score: denoising loss of Vista and SVD-XT at 10 fixed noise levels (and the two extra sets)
run $X/loss_score.py --sets $SETS --out $P/loss

# videos from the conditioning frame only, seed 0, 576x1024, 25 frames
for m in $MANIFESTS; do run $X/generate.py --model vista --seed 0 --manifest $m --out $P/generated/vista; done
if [ -n "${SVD_VIDEOS:-}" ]; then
  for m in $MANIFESTS; do run $X/generate.py --model svd_xt --seed 0 --manifest $m --out $P/generated/svd_xt; done
fi

# SSCD index of every 5th CAM_FRONT frame of the train scenes; per-clip signals and replication scores, real floors
run $X/score_signals.py index --index $P/scores/sscd_index.npz
run $X/score_signals.py clips --seeds 0 --sets $SETS --index $P/scores/sscd_index.npz --gen $P/generated --out $P/scores/clips
[ -n "${SMOKE:-}" ] && { echo "smoke: per-clip records in $P/loss and $P/scores/clips; compare with paper_outputs/privacy.json"; exit 0; }

# membership AUC, replication rates, dose-response, controls and the decision -> $P/stats.json
run $X/stats.py --seeds 0 --boot 2000

# figures: copies at each SSCD threshold; candidate sheets and the privacy block of the overview figure
run $X/privacy_fig.py
run $X/privacy_pair_sheets.py n0189 m0052
run $X/privacy_block_frames.py
run $X/privacy_block.py
