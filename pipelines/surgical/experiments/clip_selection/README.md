# Clip selection

Which clips of the SAR-RARP50 test split are evaluated. A clip is one conditioning frame (the anchor)
and the real 5.8 s that follow it (93 frames at 16 fps), both resized to 1280x720 and centre-cropped to
1280x704. Every table of the surgery appendix uses one of the three selections below.

| run | clips | rule | used by |
|---|---|---|---|
| `round2` | 14 | pilot: 4 per action (2 for knotting), anchor 0.5 s into the segment, laterality by eye | hallucination study, clean fidelity |
| `round3` | 50 | annotated anchors, laterality from the mask, classes balanced, at most 8 clips per procedure | robustness stages 2-5 |
| `round4` | 105 | every usable segment under the round-3 rules; round 3's clips keep their names and files | tier A, error propagation |

The round-3/4 rules are in `src/surgwm/data/selection.py`. A segment is usable if it is one of the
four actions the model knows (needle grasping, needle puncture, suture pulling, knotting), has an
annotated frame (masks exist every 60 source frames) at least 0.5 s into it, and holds the full
continuation before its end and before the last annotated frame. The anchor is the middle such frame.
The actor side of the prompt comes from the anchor mask: the instrument nearest the needle (else the
thread, else the larger instrument).

Each run folder (`$SURGWM_RUNS/<run>/`) holds `manifest.json`, `specs/<name>.png|txt|json` (the
Cosmos inference spec) and `gt/<name>_gt.mp4`.

## Commands

Run from the repository root, on any node with the conda env (ffmpeg comes with it). No GPU.

```
python experiments/clip_selection/select_clips.py      # round 3 and round 4
python experiments/clip_selection/select_round2.py     # round 2
sbatch experiments/clip_selection/slurm/generate_round2.sbatch   # round-2 generations (a GPU node)
```

`--dry-run` (select_clips) prints the selection, `--manifest-only` writes only the manifests.
`select_round2.py --pass1` writes the anchor frames for checking the hand-assigned laterality.
The round-3 and round-4 clean generations are made by the robustness and tier-A experiments.

`results/round4/manifest.json` is the manifest the paper's clips come from.

## Reproducibility

The manifests, conditioning frames, prompts and spec files are byte-identical to the original run.
The ground-truth MP4s are not: libx264's output depends on the machine's thread count. Re-extracted
clips have the same frames up to encoder noise (39-41 dB PSNR against the original files); score
against the original clips when exact numbers matter.

## Not included

- `round1/` (select_round1.py, 4 clips, REPORT.md): first pilot, superseded by round 2, which repeats
  its anchors with revised prompts; its fidelity, flow and FVD numbers are not in the paper.
- `round3/select_round3.py`, `round4/select_round4.py`: replaced by `select_clips.py` and the library.
- `round2/run_round2_shard.sbatch`: the multi-GPU attempt that failed; `generate_round2.sbatch` is the
  single-GPU job that made the videos.
- `round2/metrics/vbench.json` and the old per-round metric CLIs (`metrics/`): see the clean-fidelity
  README.
- `gi/prepare_gi_smoke.py`: Hyper-Kvasir smoke test; no clip was generated and nothing is reported.
