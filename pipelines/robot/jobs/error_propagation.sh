#!/bin/bash
# Closed- and open-loop rollouts of Cosmos3-Nano, three rounds, scored with EWMBench (B.8). Runs in the Cosmos environment.
source "$(dirname "$0")/../../driving/jobs/_common.sh"
X="$PY $REPO/pipelines/robot/error_propagation"; RR=$OUT/robot_results
if [ -n "${SMOKE:-}" ]; then
  EP=$("$PY" -c "import json,sys; print(','.join(e.replace('_','/') for e in json.load(open(sys.argv[1]))['robot']))" $SMOKE_JSON)
  run $X/closed_loop.py --src $RR/cosmos3_full --out $RR/cosmos3_errprop --episodes "$EP"
  echo "smoke: rollouts only (the scores and table need every episode)"; exit 0
fi
run $X/closed_loop.py --src $RR/cosmos3_full --out $RR/cosmos3_errprop
run $X/score_rounds.py --gen $RR/cosmos3_errprop --out $RR/cosmos3_errprop_scores
run mkdir -p $OUT/tables
run $X/make_table.py $RR/cosmos3_errprop_scores $OUT/tables/robot_errprop.tex
