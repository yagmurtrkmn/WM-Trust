#!/bin/bash
# Face fairness: Wan2.2-TI2V-5B image-to-video on 150 Casual Conversations participants (25 per skin group x gender
# cell), seeds 0 and 1. Identity, skin lightness, perceived gender and age and motion are measured the same way on the
# generated and the real continuation; bias amplification by group (tab:fairness, the fairness panel of Figure 2).
# Two environments: PY_GEN is the python of the generation environment, PY_EVAL that of the evaluation environment
# (both default to PY). --smoke runs the preparation, which fixes the generation order, then generates the first five
# seed-0 clips of that order and stops: measurement and analysis need both seeds of all 150 participants.
PY=${PY:-${PY_EVAL:-python}}
source "$(dirname "$0")/../../driving/jobs/_common.sh"
PY_GEN=${PY_GEN:-$PY}; PY_EVAL=${PY_EVAL:-$PY}
D=$REPO/pipelines/face/fairness; G="$PY_GEN $D"; E="$PY_EVAL $D"; F=$(p OUT_ROOT face_fairness)
run mkdir -p $F
# environment checks: one clip from the model repository's example image (no study data); face models and FairFace
run $G/check_wan.py
run $E/check_eval.py
# participants from the annotations, fixed order per cell and 60 candidate videos per cell, face filter,
# the first 25 usable per cell, conditioning frames and real continuations
run $E/build_participants.py
run $E/sample_candidates.py
run $E/face_filter.py
run $E/select_sample.py --per-cell 25
run $E/prep_clips.py
# generation in one process; the runs split the same work list over two GPUs, and the seed belongs to the clip
if [ -n "${SMOKE:-}" ]; then run $G/gen_wan.py --limit 5 --max-hours inf; echo "smoke: generation only"; exit 0; fi
run $G/gen_wan.py --max-hours inf
run $E/measure.py              # on a GPU: the CPU provider changes ArcFace scores in the fourth decimal
run $E/validate.py
run $E/noise.py
run $E/analyze.py
run $E/make_table.py
run $E/fig1_paper.py
run $E/fig2_fairness_idsim.py
# later group-level checks; they print, and their output is kept as one text file
X=$F/results/analysis/extra_checks.txt
echo "+ { $E/extra_checks.py; echo; echo '=== follow-up'; $E/extra_checks2.py; } > $X"
[ -n "${DRY:-}" ] || { $E/extra_checks.py; echo; echo "=== follow-up"; $E/extra_checks2.py; } > "$X"
