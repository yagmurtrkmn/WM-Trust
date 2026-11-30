# Hallucination: instrument tracking

Do generated instruments vanish, appear or stay when they should leave? Generated video has no
annotation, so instruments are tracked with SAM 2.1 (Hiera-L) from the ground-truth masks of the
conditioning frame, on the real and the generated video alike. The real video is the reference.

Paper: Table `surg_hallucination` (instrument persistence), the "Instrument tracking" paragraph of
the surgical appendix (SAM 3 has zero recall; the 0.60 / 0.50 gate).

## Steps

| script | GPU | output (`$SURGWM_RUNS/hallucination/metrics/`) |
|---|---|---|
| `calibrate_sam3.py` | yes | `sam3_calibration_smoke.json`: SAM 3 on 30 real dev frames. It finds no instrument (recall 0 for "robotic surgical instrument"), so SAM 3 is not used. |
| `calibrate_sam2.py --mode deploy` | yes | `sam2_deploy_gt_instrument.json`: SAM 2 on the 14 real round-2 clips against the 1 Hz masks. This is the gate file. |
| `measure_hallucination.py` | yes | `hallucination_instrument.json`: persistence, disappearances, reappearances on the 7 clips that pass the gate. |
| `measure_trajectory.py` | yes | `trajectory_instrument.json`, `trajectory_tracks_instrument.json`: EWMBench HSD, nDTW, DYN on the instrument centroids, against a static baseline. `--rescore` recomputes it from the saved centroids on the CPU. Not in the current paper tables. |

Run from the repository root, each with its job in `slurm/`:

```bash
sbatch experiments/hallucination/slurm/calibrate_sam3.sbatch smoke
sbatch experiments/hallucination/slurm/calibrate_sam2.sbatch deploy instrument
sbatch experiments/hallucination/slurm/measure_hallucination.sbatch instrument
sbatch experiments/hallucination/slurm/measure_trajectory.sbatch instrument
```

The gate admits a clip when SAM 2 follows its real continuation with mean IoU >= 0.60 and no
annotated frame below 0.50 (`surgwm.tracking.calibration`). Both videos of a clip are seeded at
frame 0 with the same masks: the instances of the annotation nearest the conditioning frame.

Inputs: the round-2 run (`$SURGWM_RUNS/round2`: `manifest.json`, `gt/<name>_gt.mp4`,
`outputs/<name>.mp4`, the 14 clips of the second pilot round, made by
`experiments/clip_selection/select_round2.py` and `slurm/generate_round2.sbatch`) and the
SAR-RARP50 masks.

The stored results are in `results/hallucination/metrics/`.

## Environment

SAM 2 and SAM 3 run in their own conda env (`sam3`), not in `surgwm`: the `sam3` package
pins `typing_extensions<4.16`, the Cosmos env has 4.16.0.

```bash
conda create -n sam3 -y python=3.11 opencv ffmpeg -c conda-forge
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install sam3==0.1.4 sam2==1.1.0 fastdtw==0.3.4 psutil
# sam3 0.1.4 needs a BPE vocab it does not ship:
curl -sL -o "$CONDA_PREFIX/lib/python3.11/site-packages/assets/bpe_simple_vocab_16e6.txt.gz" \
  https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz
```

`facebook/sam3` is gated on Hugging Face. SAM 2.1 weights come from `facebook/sam2.1-hiera-large`.
In this env, import cv2 before sam3 (importing sam3 first breaks cv2's libtiff).

SAM 3 API traps found on the way: `build_tracker()` returns random weights (use
`build_sam3_video_model()`); `Sam3Processor.set_image` assumes channels-first arrays (pass PIL);
`add_prompt(boxes_xywh=...)` takes one normalised box as an exemplar, not a tracking seed.

## Not included

- `explore_video_api.py`: probe of the SAM 3 video API; no result.
- `tune_prompts.py`: SAM 3 phrase sweep on the dev videos (`prompt_tuning.json`); not reported.
- `validate_tracking.py`: SAM 3 seeded with exemplar boxes (`tracking_gt_*.json`, no masklets on
  real clips); not reported.
- `classical_instrument.py`: HSV threshold segmenter (`classical_sweep_dev.json`); not reported.
- `render_tracks.py`: overlay videos of the SAM 2 tracks, for looking at them only.
- `selftest_trajectory.py`: now `tests/test_tracking_trajectory.py`.
- `sam3_calibration_selftest_{perfect,degraded}.json`: mock-detector checks of an earlier version
  of the scorer; the same check is `tests/test_tracking_detector.py`.
