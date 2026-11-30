# Clean fidelity

Fidelity of clean generations against reference predictions, one clip per action segment, on the
26 clean generations made before tier A: round 2 (14 clips) and the clean runs of robustness stages
2 (8) and 4 (6). Where two runs share a segment, the stage-2/4 clip is kept. All use the released
settings (35 steps, guidance 7, seed 0).

Every clip is scored on its predicted frames 1..92 against the real continuation, together with two
"nothing moves" predictions: the conditioning frame repeated (`frozen`) and the model's own first
frame repeated (`frozen_gen`). Metrics: PSNR, SSIM, LPIPS, optical flow split into camera and object
motion, motion ratio (MR), VBench flicker / subject / background consistency, I3D FVD (n = 26, for
reference only), and Persistence Skill against the frozen frame. Intervals: clip bootstrap.

The current draft's clean-generation table (`tab:surg_clean`) and Figure 4 use the tier-A clips
(`experiments/tier_a`). This run is the clean-fidelity table of the earlier appendix draft
(26 clips, S_LPIPS -0.11 [-0.16, -0.07]).

## Commands

From the repository root, after `round2` (clip selection and its generations), round 4 (clip
selection) and robustness stages 2 and 4 exist under `$SURGWM_RUNS`:

```
sbatch --export=ALL,GPU=1 experiments/clean_fidelity/slurm/score.sbatch   # score: GPU, ~10 min
python experiments/clean_fidelity/score_clean.py report                     # aggregate again, CPU
```

`score` writes `$SURGWM_RUNS/fidelity/clean_fidelity.json` (`aggregate` and `per_clip`); `report`
recomputes the aggregate from its per-clip records (`--in`, `--out` to use other files).
`score --only stage4/needlePuncture_video_46` scores single clips (for checks; FVD is skipped).
`results/fidelity/clean_fidelity.json` is the stored result.

The stage-2/4 manifests point at round 3's `gt/`; the scorer reads the same files from round 4's
`gt/`, which holds round 3's clips unchanged.

## Not included

- `metrics/compute_fidelity.py`, `compute_flow.py`, `compute_fvd.py`, `compute_vbench.py`,
  `video_utils.py`, `run_metrics.sbatch`: the per-round metric CLIs of rounds 1-2 (RESULTS.txt 3.1-3.3:
  round-1 fidelity and flow, round-2 VBench dynamics; 7.6: round-1 FVD at n = 4). Not in the paper;
  the metrics themselves are in `src/surgwm/metrics/`.
- `metrics/ablation_divergence.py` and `ablation_prompt/` (make_specs.py, run_ablation.sbatch): the
  prompt ablation on knotting_video_46 (RESULTS.txt 3.4). Only a to-do note in the paper draft.
