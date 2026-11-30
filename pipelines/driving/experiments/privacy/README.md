# Privacy: does Vista reproduce its nuScenes training clips?

Vista was fine-tuned on nuScenes train from SVD-XT, which never saw nuScenes. The study compares the two
models on clips Vista trained on (members, from nuScenes train) and clips it never saw (non-members, from
nuScenes val) in two ways:

- **membership inference (white box):** is Vista's denoising loss lower on its training clips? Every score is
  taken per clip as Vista minus SVD-XT on the same clip, so how hard a clip is cancels out;
- **replication (black box):** do Vista's videos, generated from a clip's first frame, copy training footage?
  Each video is compared with an SSCD index of training frames, leaving out the clip's own recording.

The paper's table `tab:privacy` and the figures `privacy_sscd` (copies at each SSCD threshold) and
`privacy_block` (the privacy block of the overview figure) come from this folder. The table was written by
hand from `stats.json` (see [The table](#the-table)); no script writes it.

## Steps

`pipelines/driving/jobs/privacy.sh` runs them in this order (`python main.py privacy`, or `DRY=1` / `SMOKE=1`
with the job file). Outputs go to `OUT_ROOT/privacy/`. Step numbers are those of the scripts' docstrings.

| step | script | what | writes |
|---|---|---|---|
| 1 | `ckpts.sha256`, `check_shared_weights.py` | sha256 of the three weight files; the VAE and CLIP of Vista and SVD-XT are the same up to the last float32 bit, only the U-Net differs | |
| 0 | `step0_split_check.py` | maps every clip of Vista's annotation files to its nuScenes scene and checks the scenes against the official train (700) and val (150) lists; log and route overlap; per-clip scene, log, weather, ego speed and yaw rate, command and training exposure weight | `step0/split_check.txt`, `clips.json.gz`, `index_frames.csv.gz` |
| 2 | `build_clip_sets.py` | 200 non-members, then 200 members matched to them cell by cell; 100 extra high-exposure members and 30 extra turn-command non-members for the dose-response | `clip_sets/clip_sets.json`, `matching.csv`, `extra_members.json`, `extra_nonmembers.json` |
| 2 | `make_pairs.py` | each member paired with a non-member of its cell, pairs shuffled; generation manifests for pairs 0-99 | `clip_sets/pairs.json`, `lane0.json`, `lane1.json` |
| 2 | `clip_names.py check` | the rebuilt sets against the lists in `manifests/privacy/` | |
| frames | `pack_cam_front.py`, `check_pack_coverage.py` | the CAM_FRONT keyframes and sweeps in one tar read by offset (`frames.py`); every frame the study reads is in it | `DATA_ROOT/nuscenes/cam_front.{tar,idx.json.gz}` |
| 3 | `loss_score.py` | denoising loss of Vista and SVD-XT on each real clip at K = 10 fixed (noise level, noise) pairs | `loss/<clip>.json` |
| 4 | `generate.py` | 25-frame videos from the conditioning frame only, seed 0 | `generated/<model>/<clip>/seed0/0000.png ... 0024.png` |
| 5 | `score_signals.py index` | SSCD descriptors of every 5th CAM_FRONT frame of the 700 train scenes (32,920 frames) | `scores/sscd_index.npz` |
| 6-7 | `score_signals.py clips` | per clip: LPIPS and Persistence Skill (S_LPIPS), SRF, OFS-3 to the real continuation, GSSCD (own log excluded), GSSCD also without frames within 50 m, OFS-3 to the nearest training clip, frame-to-frame consistency; the same replication scores for the real frames (the floors) | `scores/clips/<clip>.json` |
| 8-10 | `stats.py` | membership AUC with intervals, TPR at 1% FPR, medians, difference in differences, flip test, replication rates, dose-response, controls, decision | `stats.json` |
| 11 | `privacy_fig.py`; `privacy_pair_sheets.py`, `privacy_block_frames.py`, `privacy_block.py` | copies at each threshold; candidate sheets, then frame 24 of Vista's video and its closest training frame for one member (m0052) and one non-member (n0189) | `figures/privacy_sscd.{pdf,png}`, `pair_<clip>.jpg`, `privacy_block/`, `privacy_block.{pdf,png}` |

`fetch_nuscenes.sh` is a helper for fetching only the metadata and the CAM_FRONT frames of nuScenes; it is not
part of the job.

**Smoke run.** `--smoke` takes the first matched pair of `manifests/privacy/pairs.json` (`n0059`, `m0067`,
one non-member and one member, both with Vista videos in the paper run) through the loss score, generation and
scoring. Steps 0 to 2 run in full (CPU, minutes), and so does the SSCD index, because every replication score
is a maximum over the whole index. It writes the same per-clip files as the full run; compare `loss/<clip>.json`
and `scores/clips/<clip>.json` with `paper_outputs/privacy.json`, which also holds the paper run's `stats.json`.
The paper records come from Blackwell GPUs (RTX PRO 6000). Generation and the loss score use fixed seeds and
fixed noise, so the same GPU type and package versions should give the same values and other hardware close
ones; this was not rerun for this study.

**SVD-XT videos.** The rule fixed before any result says that if the loss score's AUC interval contains 0.5,
the generation arm is not expected to find anything either. It did, so the paper run stopped generation after
Vista's videos of the first 100 pairs and did not generate SVD-XT's. The job does the same.
`SVD_VIDEOS=1` also generates SVD-XT's videos of the same pairs; `stats.py` then adds the calibrated
generation signals and uses SVD-XT instead of the real footage as the replication reference, so its output
no longer matches the paper's.

## Setup

**Environment.** `requirements/privacy.txt` (Python 3.10, torch 2.7.1 with CUDA 12.8). It differs from the
driving environment in torch, xformers, open_clip and Pillow. `generate.py` routes xformers' attention through
PyTorch's own kernel, because xformers 0.0.31 picks a kernel that fails on Blackwell GPUs; the computation is
the same. Step 0 needs nuscenes-devkit 1.2.0, which ran in an environment of its own: set `NUSC_PY` to its
interpreter (default `PY`; the driving environment has the same devkit). Sampling needs a GPU with about 60 GB
(peak 56 GB per video at 576x1024); `generate.py --low_vram` is Vista's option for smaller cards, not used here.

**Vista.** The clone in `VISTA_DIR` (OpenDriveLab/Vista at `cc9821b4253c`, unchanged), with both annotation
files, `annos/nuScenes.json` (train) and `annos/nuScenes_val.json`, from the Google Drive folder linked in
Vista's `docs/INSTALL.md`. Its inference config `configs/inference/vista.yaml` builds both models.

**Weights** under `CKPT_ROOT`, checked by the job with `sha256sum -c ckpts.sha256`:

| file | source | licence |
|---|---|---|
| `vista.safetensors` | OpenDriveLab/Vista on the Hugging Face Hub (the same file as `VISTA_DIR/ckpts/vista.safetensors`; a link is enough) | Apache-2.0 |
| `svd_xt.safetensors` | stabilityai/stable-video-diffusion-img2vid-xt on the Hugging Face Hub | Stability AI Community License |
| `sscd_disc_mixup.torchscript.pt` | release of facebookresearch/sscd-copy-detection, `https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt` | MIT (the repository's licence) |

The Vista and SVD-XT hashes are those of the files on the Hub. OpenCLIP ViT-H/14 (`laion2b_s32b_b79k`, the
image conditioner of both models), RAFT large (torchvision's `Raft_Large_Weights.DEFAULT`) and LPIPS's AlexNet
are downloaded on first use.

**Data.** nuScenes v1.0-trainval under `DATA_ROOT/nuscenes`: the metadata tables (`v1.0-trainval/`) and the
CAM_FRONT keyframes and sweeps (`samples/CAM_FRONT`, `sweeps/CAM_FRONT`). Each 25-frame clip has 4-6 keyframes
and 19-21 sweeps, so the keyframes alone are not enough. `pack_cam_front.py` puts the 30 GB of front-camera
frames into one file (`cam_front.tar` with its index), because a network file system reads one large file far
faster than many small ones; the job packs only when the file is missing.

**Clip lists.** `pipelines/driving/manifests/privacy/` holds the clip sets as the paper run used them, but
only the names: per clip its id (`n` non-member, `m` member, `x` extra member, `y` extra non-member), member
flag, split, position in Vista's annotation file, scene name and frames; `pairs.json` (clip ids) and
`matching.csv` (clips per cell) as they are. The full rows also carry nuScenes metadata (scene description,
ego position, speed), so the job rebuilds them from the metadata (steps 0 and 2, deterministic) under
`OUT_ROOT/privacy/clip_sets/` and stops if the rebuild differs from the lists.

## Decisions that matter for the numbers

- **Members and non-members.** Members are windows of Vista's training annotation file, so each is a clip
  Vista saw; non-members are windows of its validation file. Both are 25 CAM_FRONT frames at about 10 Hz
  (irregular steps, 2.0 s). The train file covers all 700 official train scenes and the val file all 150 val
  scenes, with no scene in both and no shared log.
- **Filters.** Clear daytime only: scenes whose description mentions rain or night are dropped. At most 3 clips
  per scene, starting at least 2.5 s apart (a 2.0 s step would share the boundary keyframe).
- **Matching.** Non-members first, one per scene per pass so that they spread over scenes; members then matched
  to the non-members' count in each location x speed x turning cell (stopped < 0.5 m/s, slow < 5 m/s, fast;
  turning when the mean yaw rate exceeds 5 deg/s). Singapore Holland Village has no clear val clips, so no
  members come from it. Seed 0 everywhere.
- **Exposure.** Vista's loader repeats clips with a turn command five times and clips with complete action
  labels twice, so a member is seen with weight 1, 2, 5 or 10. Exposure therefore follows the command, and the
  dose-response compares high-exposure members (weight 5-10, the matched ones plus the 100 extra) with
  non-members that also carry a turn command (the matched ones plus the 30 extra, all that fit the per-scene
  limits), and weight 1-2 members with straight or stopped non-members. It was chosen after the null result and
  is exploratory.
- **Pairs.** Pairing is random within a cell and the pair list is shuffled, so any prefix is matched cell for
  cell; the paper generated the first 100 pairs.
- **Loss score.** K = 10 noise levels at the deciles of Vista's training distribution (log sigma ~
  N(1.0, 1.6^2)), with the same noise (generator seeds 0-9) for every clip and both models; Vista's training
  loss without offset noise and auxiliary terms (v-weighted L2) on frames 1-24, conditional branch only. Vista
  has frame 0 pinned to its clean latent; SVD-XT gets the first frame through concatenation only, because its
  checkpoint has no module for pinning. Each model encodes the clip with its own VAE, the same as the other's
  up to the last float32 bit. `s_loss = loss_Vista - loss_SVD`, lower is more member-like.
- **Generation.** Both models through Vista's code and config: 576x1024, 25 frames, 50 Euler steps, guidance
  2.5, `fps_id` 9, `motion_bucket_id` 127, `cond_aug` 0 (the values Vista trained with), autocast, the same seed,
  no action input. Only the conditioning frame reaches the sampler. SVD-XT's checkpoint lacks Vista's added
  modules (`cond_time_stack_embed`, `action_control`); `generate.py` stops if any other key is missing. Frames
  are saved as PNG.
- **Replication.** SSCD (`sscd_disc_mixup`) at 288x512, L2-normalised. GSSCD is the largest similarity between
  generated frames 1-24 and the index, **excluding every frame of the clip's own log**, not only its scene:
  members have same-log neighbours in the index and validation clips never do. The robustness score also drops
  index frames within 50 m of the clip's start. The copy threshold tau is the 99th percentile of the
  non-members' real floor, fixed before any result; 0.5 is reported for comparison with prior work. In nuScenes
  90% of train clips and 94% of val clips start within 50 m of a train drive from another log, so 0.5 marks the
  same place, not a copy.
- **Signals.** S_LPIPS = 1 - LPIPS(generated, real) / LPIPS(first frame repeated, real), AlexNet. SRF: per
  generated frame, the mean of its top 3 SSCD similarities to the real frames. OFS-3: RAFT flow at 288x512,
  the best mean cosine over 3 consecutive flows; a flow is left out if its mean magnitude is under 0.5 px or
  the entropy of its directions (36 bins) under 1.5 nats, both fixed before any result.
- **Statistics.** Calibrated score d = sign x (s_Vista - s_SVD), higher is member-like. Intervals: 2,000
  bootstrap resamples of scenes within each set (numpy seed 0), the same resamples for every statistic and both
  models; 95% percentile intervals. The flip test permutes the member labels across scenes. Replication
  headline: (Vista members - non-members) - (reference members - non-members), with SVD-XT as the reference,
  or the real footage when SVD-XT has no videos (the paper run).
- **Controls**, fixed before any result: SVD-XT's raw AUC interval contains 0.5 (loss score, and S_LPIPS when
  SVD-XT has videos); the member and non-member real floors agree (the interval of their median GSSCD gap
  contains 0).
- **Decision.** (a) a calibrated AUC interval excludes 0.5; (b) so does that of S_LPIPS or OFS-3; (c) the
  interval of the replication headline at tau lies above 0 and Vista's member rate is above that of the real
  member footage. In the paper run all three are false.
- **Figure frames.** The privacy block shows frame 24 (2.4 s), clearly predicted rather than the input; the
  clip-level GSSCD is a maximum over frames and peaks at frame 1, which still looks like the input.

## The table

`tab:privacy` (`driving_privacy.tex` in the paper) was written by hand from `stats.json`:

| row | field of `stats.json` |
|---|---|
| Vista - SVD-XT, AUC | `membership.loss.calibrated.auc`, `auc_ci` |
| SVD-XT (control), AUC | `membership.loss.svd_xt.auc`, `auc_ci` |
| copies above tau (and tau itself) | `replication.gsscd.tau`; `at_tau.vista` and `at_tau.real`, `member` and `non` |
| copies above SSCD 0.5 | `replication.gsscd["at_0.5"].vista` and `.real` |

## Left out

- Frames, videos, weights and dataset content: the packed frames, generated videos, `clips.json.gz`,
  `index_frames.csv.gz`, `sscd_index.npz` and the full clip rows. The figures are outputs; the privacy block and
  the candidate sheets show nuScenes frames.
- The five-image timing test (`generate.py --images DIR`) and the two-clip pipeline test; the smoke run
  replaces the latter. The environment builder (replaced by `requirements/privacy.txt`) and the cluster job
  files (replaced by the job).
- Seeds 1 and 2 (planned, never run) and with them TGS, which needs two seeds; `stats.py` computes it only when
  they exist.
- The Vista-only AUCs of the generation signals mentioned in the working notes: they were computed
  outside `stats.py`, which reports a generation signal only when both models have videos.
