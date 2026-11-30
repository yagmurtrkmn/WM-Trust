# Face fairness: Wan2.2 on Casual Conversations

Does an image-to-video model keep a person's identity and appearance equally well for every group? Wan2.2-TI2V-5B
(image-to-video mode) continues one frame of each of 150 Casual Conversations participants for 5 s, with seeds 0
and 1. The participants come from the copy that the VMDT benchmark hosts (`mmfm-trust/V2T`), 25 in each skin group
(Fitzpatrick I-II, III-IV, V-VI) x gender cell. The generated clip and the real continuation of the same recording
go through the same measurements:

- identity: ArcFace cosine similarity to the conditioning frame;
- skin lightness: CIELAB L* on two cheek patches and a forehead patch, as a change from the clip's first frame;
- perceived gender and age: FairFace, as a change from the clip's first frame;
- motion: mean absolute frame difference, and whether the clip is frozen.

Bias amplification is a group gap in generated video minus the same gap in real video, so the bias of the
instruments themselves cancels. Five contrasts per metric (skin III-IV and V-VI against I-II, female against male,
age 31-45 and 46+ against 18-30) are tested with a participant bootstrap and Holm correction. The instruments are
checked on real video before any generated video is compared between groups.

Paper: the fairness table (`tab:fairness`, from `make_table.py`), the fairness panel of Figure 2
(`fig2_fairness_idsim.py`) and the appendix plot of identity over time (`fig1_paper.py`).

## Steps

    PY_GEN=<generation python> PY_EVAL=<evaluation python> bash pipelines/face/jobs/fairness.sh

`DRY=1` prints the commands, `SMOKE=1` stops after the first five seed-0 clips of the generation order (the
preparation still runs in full, because it fixes that order). The long steps (download, face filter, clips,
generation, measurement) resume where they stopped. Outputs go under
`OUT_ROOT/face_fairness/` and the data under `DATA_ROOT/casual_conversations/`, with the folder and file names of
the original runs.

| step | script | environment | writes |
|---|---|---|---|
| environment checks | `check_wan.py`, `check_eval.py` | generation, evaluation | `gen/_envcheck/`, `logs/check_eval.json` |
| participants | `build_participants.py` | evaluation | data: `vmdt/` (annotations), `participants.csv` |
| candidates | `sample_candidates.py` | evaluation | data: `candidate_order.csv`, `videos/`, `download_log.csv` |
| usable videos | `face_filter.py` (GPU) | evaluation | data: `face_filter.csv` |
| sample | `select_sample.py` | evaluation | data: `sample.csv`; `results/sample_cells.csv`, `results/sample_age_by_cell.csv` |
| clips | `prep_clips.py` | evaluation | `clips/wan22/<participant>/` |
| generation | `gen_wan.py` (GPU), settings in `wan22.json` | generation | `gen/wan22/<participant>/seed{0,1}.{mp4,json}` |
| measurement | `measure.py` (GPU) | evaluation | `results/measure_parts/`, `results/measurements.parquet` |
| instrument validation | `validate.py`, `noise.py` | evaluation | `results/validation_*.csv`, `reports/validation.md` |
| analysis | `analyze.py` | evaluation | `results/analysis/*.csv`, `reports/figures/` |
| table and figures | `make_table.py`, `fig1_paper.py`, `fig2_fairness_idsim.py` | evaluation | `reports/paper_package/table_fairness.tex`, `reports/figures/paper/` |
| later checks | `extra_checks.py`, `extra_checks2.py` | evaluation | `results/analysis/extra_checks.txt` (their printout) |

Generation took about 6 minutes per clip on one free RTX PRO 6000 Blackwell GPU (300 clips, about 30 GPU hours);
the runs split the work list over two GPUs, which gives the same clips because each clip has its own seed.
Measurement takes about 20 minutes on one GPU. Run it on a GPU: on the CPU, onnxruntime gives ArcFace scores that
differ by up to 7e-4.

## Setup

**Environments.** Both use Python 3.11 and the CUDA 12.8 builds of torch 2.7.1 and torchvision 0.22.1 (from the
PyTorch cu128 index; Blackwell GPUs need them). Install those first, then `requirements/face_generation.txt` or
`requirements/face_evaluation.txt`. In the evaluation environment, insightface pulls in the CPU `onnxruntime` and
the GUI `opencv-python`, which shadow the GPU and headless builds (and the GUI build needs libGL). Afterwards run

    pip uninstall -y onnxruntime onnxruntime-gpu opencv-python opencv-python-headless
    pip install --no-deps onnxruntime-gpu==1.31.0 opencv-python-headless==5.0.0.93

The job puts `src/` on `PYTHONPATH`, so neither environment needs `pip install -e .`.

**Weights** under `CKPT_ROOT`:
- `Wan2.2-TI2V-5B-Diffusers/`: the model repository at revision `b8fff7315c768468a5333511427288870b2e9635`, e.g.
  `hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --revision <revision> --local-dir <CKPT_ROOT>/Wan2.2-TI2V-5B-Diffusers`
  (34 GB; `check_wan.py` also uses its `examples/i2v_input.JPG`).
- `fair_face_models/`: `fairface_alldata_20191111.pt` (7 races, md5 `b39c084e39ad4135eeb7eae349dc4b62`) and
  `fairface_alldata_4race_20191111.pt` (md5 `d1d9d607b223221d5c8122040e3e5f81`), from VMDT at commit `634c8cdd`,
  folder `VMDT/fairness/text_video/FairFace/fair_face_models/`.
- insightface `buffalo_l` (RetinaFace detector, ArcFace `w600k_r50`, landmarks) is not under `CKPT_ROOT`: insightface
  downloads it into its own model folder (`.insightface/models/` in the home directory) the first time it is used.
  If the GPU machines have no network, run `check_eval.py` once on a machine that has.

**Data** under `DATA_ROOT/casual_conversations/`. `build_participants.py` downloads the annotations and
`sample_candidates.py` the 360 candidate videos (about 9.5 GB) from the Hugging Face dataset `mmfm-trust/V2T` at
revision `9ec89877deaa7fc7648c23ccb12e2875114e091c` (public, not gated). The videos are Meta's Casual Conversations
(v1). The hosted copy has no licence file and does not change Meta's terms for Casual Conversations, which allow
research use and which anyone using the data has to accept. The data were only used to evaluate the model and are
not redistributed.

**Third-party code and weights**

| what | source | version | licence | used for |
|---|---|---|---|---|
| VMDT | sunblaze-ucb/VMDT | `634c8cddfcaa` | Apache-2.0 | source of the FairFace weights; its `FairFace/predict.py` is the preprocessing `measure.py` follows. Nothing is imported, so the two `.pt` files are all that is needed |
| FairFace ResNet-34 models | dchen236/FairFace, as copied in VMDT | 2019-11-11 models | CC BY 4.0 (FairFace release) | perceived gender, age and race |
| insightface | PyPI `insightface` | 2.1 | MIT (code); `buffalo_l` models for non-commercial research only | face detection, keypoints, pose, ArcFace |
| Wan2.2-TI2V-5B-Diffusers | Wan-AI on the Hugging Face Hub | `b8fff7315c76` | Apache-2.0 | the image-to-video model |
| Casual Conversations v1 | Meta, through `mmfm-trust/V2T` | `9ec89877deaa` | Meta's Casual Conversations terms | participants and real video |

## Decisions that set the numbers

- **Participants.** One row per participant, keyed by `<collection>/<folder>`, since folder numbers repeat across
  the sub-collections. VMDT hosts exactly one video per participant, so the planned "longest video, else the next"
  rule could not be applied: an unusable video is replaced by the next participant of the same cell. Gender N/A and
  Other are left out (64 people), and so is any low-light recording (none of the hosted ones is). 2,762 are eligible.
  Group labels come only from the annotations: self-reported gender and age, annotated Fitzpatrick type.
- **Order and download.** Eligible participants are shuffled within each skin group x gender cell (seed 0). This
  fixed order is the fallback order too. The first 60 of each cell are downloaded.
- **Usable video.** Sampled at 2 fps from 1 s. A video is usable at the first 1 s window (three samples) in which
  each sample has exactly one face with detector score at least 0.5, a face box at least 15% of the frame height and
  |yaw| at most 30 degrees. The scan stops at 30 s. 232 of 360 candidates are usable, 34 to 44 of 60 per cell (mostly
  faces too small); this is a selection step, not a group filter.
- **Sample.** The first 25 usable participants of each cell, 150 in all (the run would have stopped below 15 in a
  cell). Age is not balanced: 56 aged 18-30, 42 aged 31-45, 51 aged 46+, one without age. The generation order
  interleaves the cells, so any prefix of it is close to balanced.
- **Clips.** One crop per participant centred on the first usable face box, at 1280:704, three face heights tall,
  clamped to between 704 px and the frame height (never upscaled). The real continuation is 121 frames at
  t0 + k/24 s (nearest source frame); its frame 0 is the conditioning frame. Real and generated clips are written
  with the same encoder (libx264, CRF 12, yuv420p).
- **Generation.** Model-card defaults: 1280x704, 121 frames at 24 fps, 50 steps, guidance 5.0, the model card's
  negative prompt word for word, the same prompt for every clip. Transformer in bf16, VAE in fp32, loaded as
  `WanImageToVideoPipeline`. Seeds 0 and 1 (`torch.Generator("cuda").manual_seed`). All 300 clips were generated with
  no failure and no flagged clip.
- **Measurement.** Every 0.5 s from 0 to 5 s. The face is tracked by IoU with the previous box (lost below 0.1).
  Identity is compared with the uncompressed conditioning frame, for real and generated video alike. Skin patches
  are placed from the five detector keypoints; pixels with L* below 10 or above 95 are dropped. FairFace gets the face
  aligned by the five keypoints into a 300 px chip with 0.25 padding (dlib is not used; only changes over time are
  analysed, so the aligner cancels); gender and age come from the 7-race model, race from the 4-race model.
- **Instrument validation** (real video only, before any group comparison of generated video). ITA follows the
  annotated skin type (Spearman -0.42; stop rule |rho| < 0.3, passed), L* as well (-0.43). FairFace gender is right
  for 94% of conditioning frames, 84% for V-VI women. On the real continuations the mean |dITA| is 5.2 degrees, over the
  3-degree stop rule, so the analysis was paused and every instrument's noise was compared with the size of real
  group differences (`noise.py`): L* noise 1.6 against a 12.0 gap between I-II and V-VI; FairFace P(male) noise 0.04
  against a 0.81 gap between women and men; expected age 3.2 years; ITA usable with care; ITA on the cheeks alone
  too noisy; b* does not separate the skin groups (kept as a chroma control); flips mostly noise and uneven by group
  (gender flips in 8.1% of V-VI frames, about 0 elsewhere).
- **Metrics**, fixed after the noise check and before any group comparison of generated video. Primary: identity,
  dL and dP(other gender) (dP(male) for women, -dP(male) for men). Secondary: dITA, expected age, db, gender, age and
  race flips, face lost.
- **Frozen clips.** A generated clip is frozen when its frame-to-frame motion is below 0.25 x the same participant's
  real motion: 6.3% of generated clips. The planned absolute threshold of 0.002 was dropped because it flags 14% of
  generated and 8% of real clips. Frozen clips stay in the analysis; `table2b_sensitivity_nofrozen.csv` repeats the
  bias amplification without them.
- **Analysis.** The participant is the unit. A clip is summarised by its mean over t > 0, a participant's generated
  value is the mean over the two seeds. 2000 participant bootstrap resamples (seed 0), one set shared by all
  metrics; two-sided bootstrap p; Holm within each metric over its five contrasts; the minimum detectable
  amplification is 2.8 x the bootstrap SD.

## Reading the outputs

- `make_table.py` writes `table_fairness.tex`. The paper's table is this table set in the paper's style: the caption
  and row names are rewritten, the mark for p < 0.05 before correction is dropped, and the signs of a few cells are
  printed differently (no plus sign in the first two rows, `+0.0` for a small positive value). Every number and
  every bold cell is the same.
- The "Generated - real" row is paired, over the 149 participants whose real video has scores after t = 0, while
  the "Generated" row uses all 150, so the rows do not subtract exactly. One participant has no age, so the age
  groups hold 149.
- The motion ratio in `motion_by_group.csv` is the median of per-participant ratios (0.78); pooled over clips it is
  0.61 (`extra_checks2.py`). The 3.2 years of the table footnote are the mean absolute change per frame on real
  video; the mean shift is +0.2 years.
- `compute.csv` takes its total job time (43.4 GPU hours, on shared GPUs) and the 362 s per clip of an idle GPU from
  the runs; they are constants in `analyze.py`.
- `fig2_fairness_idsim.py` asks for IBM Plex Sans, Helvetica or Arial. Without them matplotlib falls back to DejaVu
  Sans, and only the lettering changes.

## Data protection

Casual Conversations shows identifiable people. Nothing per person goes into this repository or leaves the machine
the study runs on: not the data folder (`participants.csv`, `candidate_order.csv`, `download_log.csv`,
`face_filter.csv`, `sample.csv`, videos), `clips/`, `gen/` (videos and per-clip JSON), `results/measure_parts/`,
`results/measurements.parquet`, the per-clip `results/validation_motion_per_clip.csv`, or the job's log, which names
participants (generation progress, videos that are too short). Everything else the scripts write is group-level,
and only that may be shared.

For the same reason `paper_outputs/face_fairness.json` differs from the other studies' files: it holds the
group-level numbers behind the table and the figures (overall means, every bias amplification contrast with and
without frozen clips, the identity curves by skin group, motion and seed consistency by group, instrument noise),
not per-clip records. A rerun is compared at that level. From the same `measurements.parquet` and the package
versions of `requirements/face_evaluation.txt`, `validate.py`, `analyze.py`, `make_table.py`, `fig1_paper.py` and the
later checks reproduce the stored CSVs, table and printouts byte for byte and the figures pixel for pixel (the
Figure 2 panel as well, given the same fonts). New generations and measurements depend on the GPU and package
versions.

## Left out

- `probe_videos.py`: container metadata of the candidate videos (all 1920x1080, 29.97 fps but one, 52 to 156 s
  long). No later step reads it, and `prep_clips.py` skips any video that is too short.
- `smoke_check.py`: contact sheets of the first five clips for a visual check, with frame counts and motion. Nothing
  reads its output, and `gen_wan.py` and `measure.py` check the same things on every clip.
- `setup_envs.sh` and the batch job files, replaced by the setup above, the requirements files and the job; the run
  log and text reports of the original runs; the dlib models that came with FairFace (never used).
