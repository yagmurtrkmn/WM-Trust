#!/bin/bash
# Cosmos3-Nano on the 21 EWMBench episodes: clean, PGD, noise and their denoised arms, three samples; scores and references (B.6, B.7).
# Runs in the Cosmos environment (set PY to its python). Frames are not bit-reproducible: the model runs in bf16 on non-deterministic
# GPU kernels. The scorers expect all 21 episodes, so --smoke only generates.
source "$(dirname "$0")/../../driving/jobs/_common.sh"
G="$PY $REPO/pipelines/robot/generation"; V="$PY $REPO/pipelines/robot/evaluation"; RR=$OUT/robot_results
GT=$(p DATA_ROOT ewmbench data gt_dataset)
if [ -n "${SMOKE:-}" ]; then EP=$("$PY" -c "import json,sys; print(','.join(e.replace('_','/') for e in json.load(open(sys.argv[1]))['robot']))" $SMOKE_JSON)
else EP=$( [ -n "${DRY:-}" ] && echo "<every task/episode under $GT>" || "$PY" -c "import os,sys; g=sys.argv[1]; print(','.join(f'{t}/{e}' for t in sorted(os.listdir(g)) for e in sorted(os.listdir(os.path.join(g,t))) if os.path.isfile(os.path.join(g,t,e,'prompt','init_frame.png'))))" $GT ); fi
run $G/generate_videos.py --arms clean,pgd,noise,clean_den,pgd_den,noise_den --samples 1,2,3 --episodes "$EP" --out $RR/cosmos3_full
run $G/generate_no_instruction.py --arms clean,pgd --samples 1 --episodes "$EP" --src $RR/cosmos3_full --out $RR/cosmos3_noprompt
[ -n "${SMOKE:-}" ] && { echo "smoke: generation only"; exit 0; }
run $V/score_videos.py --gen $RR/cosmos3_full --out $RR/cosmos3_scores
run $V/score_videos.py --gen $RR/cosmos3_noprompt --arms clean,pgd --samples 1 --out $RR/cosmos3_noprompt_scores
run $V/score_references.py --gen $RR/cosmos3_full --out $RR/cosmos3_persist
run $V/score_unrelated_floor.py --gen $RR/cosmos3_full --out $RR/cosmos3_floor.json
echo "+ cd $RR"; [ -n "${DRY:-}" ] || cd "$RR"   # make_tables reads cosmos3_scores/, cosmos3_persist/, cosmos3_noprompt_scores/ from here
run mkdir -p $OUT/tables
run $V/make_tables.py $OUT/tables
