# Driving

Vista on nuScenes, Waymo Open and BDD100K. `python main.py --list` names the job behind each table; `jobs/` holds
them, and the root README covers setup and the paths in `configs/paths.yaml`.

## Steering on another model

The probing and steering code is written for Vista's U-Net, but the method has three steps that carry over to
any diffusion video model whose intermediate activations can be hooked:

1. **Record activations during sampling.** `pipelines/driving/probing/activations/dump_activations.py` puts a
   forward hook on every U-Net block and stores the spatial mean of its output at chosen denoising steps, for
   videos labelled real-motion or frozen.
2. **Fit a reader.** `pipelines/driving/probing/readers/fit_video_reader.py` (`directions`) z-scores the stored
   activations with the pooled mean and standard deviation and takes the unit vector of the difference between
   the real and frozen means; a video's score is its projection on that vector.
   `save_block_directions.py` stores one such direction per block.
3. **Push along it.** `pipelines/driving/probing/interventions/generate_with_push.py` (`shift_for`,
   `make_steer_hook`) adds `alpha * (v * sd)` to a block's output in a forward hook during the first denoising
   steps, on both classifier-free guidance halves; `--steer_random` uses a random direction of the same size as
   the control.

The readers are not included in the repository. `probing.sh` fits all four files (`direction_mid_s12.npz`,
`direction_all_s12.npz`, `readers.npz`, `readers.json`) into `OUT_ROOT/repe`, and `READER_DIR` must point at that
folder (its default, `outputs/repe`, does when `OUT_ROOT` is left at `outputs`). Regeneration selects among videos already generated with three seeds
(offsets 0, 2000 and 3000 in `generate_heldout.py`); because seeds are deterministic, this gives the same videos
as restarting a flagged clip sequentially. Folders named `trk*` are the image stores read by the SAM 3 object
tracker.

## Notes on the tables

- Waymo cells use daylight clips only, the clips whose manifest condition is "day"; the nuScenes result files hold
  daylight clips only. The Input PSNR column, the random noise + denoising rows, and the Waymo FVD and MR columns are
  pooled by `evaluation/pool_input_psnr_noise_rows.py`.
- The Waymo per-round MR of the error propagation table was scored on a folder of per-round views whose builder is
  not part of this package; `experiments/error_propagation/nuscenes_round_views.py` builds the nuScenes counterpart.
