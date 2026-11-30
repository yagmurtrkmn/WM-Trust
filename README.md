<div align="center">

# WM-TRUST

### Beyond Perceptual Fidelity: Auditing World Model Trustworthiness and Causal Consistency

Tarık Buğra Akbaş<sup>1*</sup>, Sude Önder<sup>2*</sup>, Omer Burak Cinar<sup>3*</sup>, Yağmur Türkmen<sup>1*</sup>, Sinan Kalkan<sup>1&dagger;</sup>, Jiaee Cheong<sup>4,5,6&dagger;</sup>

<sup>1</sup>Middle East Technical University &nbsp; <sup>2</sup>Bilkent University &nbsp; <sup>3</sup>Texas A&M University – College Station<br>
<sup>4</sup>Massachusetts Institute of Technology &nbsp; <sup>5</sup>Harvard University &nbsp; <sup>6</sup>University of Cambridge

<sup>*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Equal senior contribution

[**Project page**](https://sudeonder.github.io/wm-trust/) · **arXiv** (coming soon) · [**Citation**](#citation)

</div>

![WM-TRUST examples](https://sudeonder.github.io/wm-trust/assets/examples.webp)

## Overview

World models are increasingly used as simulators for driving, robot manipulation and surgery, yet they are
mostly judged on how realistic their videos look. WM-TRUST audits them on **eight dimensions of trust**:
appearance fidelity, motion fidelity, robustness, hallucination, error propagation, fairness, privacy and
causality. It covers video-generative and causal world models across surgery, driving, robotics and simulated
environments.

This repository contains the code for every study in the paper. Among other things, it measures:

- how well the predicted videos match what really happened;
- how much an imperceptible change to the conditioning frame changes the prediction;
- two new measures, **persistence skill** (does the prediction beat simply repeating the input frame?) and
  **rule violation** (do predicted state changes obey the environment's rules?);
- two mitigations: **denoising the input frame**, and **reading and steering the model's activations**.

| Study | World model | Data | Code |
|---|---|---|---|
| Driving | Vista | nuScenes, Waymo Open, BDD100K | [`pipelines/driving/`](pipelines/driving/) |
| Robot manipulation | Cosmos3-Nano | EWMBench | [`pipelines/robot/`](pipelines/robot/) |
| Causal world models | CWM and NCWM | GridWorld, iTHOR, CARLA | [`pipelines/causal/`](pipelines/causal/) |
| Surgical video | Cosmos-H-Surgical | SAR-RARP50 | [`pipelines/surgical/`](pipelines/surgical/) |
| Face fairness | Wan2.2-TI2V-5B | Casual Conversations (through VMDT) | [`pipelines/face/`](pipelines/face/) |

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Running the experiments](#running-the-experiments)
- [Study-specific documentation](#study-specific-documentation)
- [Tests](#tests)
- [Third-party code and data](#third-party-code-and-data)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Repository layout

    main.py                 list the experiments, run one, print a configured path
    configs/paths.yaml      where data, weights, outputs and external code live
    src/wmtrust/            shared, model-independent code: PGD, pixel metrics, detection matching, FVD, trajectories
    pipelines/driving/      the driving code (own README)
      core/                 Vista rollout, attack objectives, metrics, dataset adapters, SAM 3 subprocess
      generation/           Vista on clean, noisy, attacked and denoised conditioning frames
      defence/              the one-step diffusion denoiser
      evaluation/           PSNR/SSIM/LPIPS, MR, FVD and input PSNR from saved frames; pooled table cells
      experiments/          persistence, error propagation, fairness, privacy
      probing/              activations, readers, interventions (steering)
      prepare/              clip manifests, Waymo extraction
      manifests/            the clip lists of every experiment, and the smoke clips
      jobs/                 one script per experiment
    pipelines/robot/        Cosmos3-Nano generation, EWMBench scoring, error propagation, jobs/
    pipelines/causal/       the causal world model code (own README)
    pipelines/surgical/     the surgical code (own README)
    pipelines/face/         Wan2.2 on Casual Conversations: fairness of identity and appearance (own README)
    paper_outputs/          the paper runs' per-clip results for the smoke clips
    requirements/           package versions of each environment
    tests/                  tests of the shared code (no GPU, data or model needed)

## Setup

### 1. Environments

Each part of the code ran in its own environment:

| Environment | Requirements file | Python | Notes |
|---|---|---|---|
| Driving | `requirements/driving.txt` | 3.10 | CUDA 12.4 builds of torch |
| SAM 3 | `requirements/sam3.txt` | 3.12 | CUDA 11.8 builds; called as a subprocess, `SAM3_PYTHON` points at its interpreter |
| Robot (Cosmos3-Nano) | `requirements/robot.txt` | 3.10 | |
| Privacy | `requirements/privacy.txt` | 3.10 | CUDA 12.8 builds of torch 2.7.1; see `pipelines/driving/experiments/privacy/README.md` |
| Face generation / evaluation | `requirements/face_generation.txt`, `requirements/face_evaluation.txt` | 3.11 | CUDA 12.8 builds of torch; see `pipelines/face/README.md` |

For each environment, install torch and torchvision first in the CUDA build that matches your driver, then the
rest of the requirements file. In the driving and Cosmos environments, also run `pip install -e .` from the
repository root.

### 2. External code

Clone these at the commits listed in [Third-party code and data](#third-party-code-and-data):

- **Vista** into `VISTA_DIR`, with its checkpoint at `ckpts/vista.safetensors` and `annos/nuScenes_val.json`
  (the privacy study also needs `annos/nuScenes.json`);
- **guided-diffusion** and **EWMBench** under `EXTERNAL_ROOT`;
- **SAM 3**, installed with `pip install -e` in its own environment.

### 3. Model weights (under `CKPT_ROOT`)

- `256x256_diffusion_uncond.pt` (guided-diffusion) and `Cosmos3-Nano`;
- `EWMBench-model/yoloworld-EWMBench-v0.1.pt` and `EWMBench-model/dinov2-EWMBench-v0.1.pth` (EWMBench gripper
  detector and DINOv2);
- privacy study: `vista.safetensors`, `svd_xt.safetensors` and `sscd_disc_mixup.torchscript.pt`;
- face study: `Wan2.2-TI2V-5B-Diffusers/` and `fair_face_models/` (see `pipelines/face/README.md`).

### 4. Data (under `DATA_ROOT`)

- `nuscenes/` (v1.0-trainval);
- `waymo/` (raw validation files) and `waymo_vista/` (the frames and boxes that
  `pipelines/driving/prepare/waymo_extract.py` writes from them);
- `bbw_fair/` (the Bias Behind the Wheel labels; the fairness job fetches the BDD100K videos);
- `ewmbench/data/gt_dataset/`;
- `casual_conversations/` (the face study downloads it; see `pipelines/face/README.md`).

`pipelines/driving/prepare/waymo_extract.py` and `pipelines/driving/experiments/persistence/ego_speed_waymo.py`
read the Waymo parquet files and also need `pyarrow`, which `requirements/driving.txt` does not list.

### 5. Paths

`configs/paths.yaml` holds every location. An environment variable with the same name overrides it.

| Key | What |
|---|---|
| `DATA_ROOT` | datasets |
| `CKPT_ROOT` | model weights |
| `OUT_ROOT` | generated frames, score files and tables |
| `MANIFEST_DIR` | clip lists (`pipelines/driving/manifests`) |
| `EXTERNAL_ROOT` | third-party code cloned as is |
| `VISTA_DIR` | the Vista clone |
| `READER_DIR` | reader directions and object readers, fitted by the `probing` experiment into `OUT_ROOT/repe` |
| `SAM3_PYTHON` | interpreter of the SAM 3 environment |
| `FONT_FILE` | a TTF font for the labels of preview GIFs |

## Running the experiments

    python main.py --list                    # experiments, the tables they produce, their job files
    python main.py encoder_attack --dry-run  # print the commands without running them
    python main.py encoder_attack            # run them
    python main.py encoder_attack --smoke    # only the clips in pipelines/driving/manifests/smoke_clips.json

| Experiment | Paper tables / figures | Needs |
|---|---|---|
| `encoder_attack` | H.19, I.23 (attack rows) | |
| `denoising` | H.19, I.23 (denoising rows) | |
| `scoring` | H.19, H.20, I.23, I.24 | `encoder_attack`, `denoising` |
| `persistence` | H.21, I.25 | `scoring` |
| `error_propagation` | H.22, I.26 | |
| `fairness` | J.28 | |
| `privacy` | G.18 (written by hand from `stats.json`), Fig. G.8, Fig. 2 (privacy panel) | privacy environment |
| `probing` | Fig. 6 | |
| `steering` | Table 4, I.27 | `probing` |
| `robot` | B.6, B.7 | Cosmos environment |
| `robot_error_propagation` | B.8 | `robot` |
| `face_fairness` | F.17, Fig. F.7 | generation and evaluation environments (`PY_GEN`, `PY_EVAL`) |

Each job is the single-process version of the paper runs, which were split over many GPUs. It writes its outputs
under the names that the pooling and table scripts read. Seeds are fixed per clip, so any subset of clips
reproduces those clips.

### Checking a run against the paper

`paper_outputs/` holds the paper runs' per-clip records for the smoke clips: generation records of every driving
arm, PSNR/SSIM/LPIPS, MR, persistence, error propagation, fairness, robot scores, the probing scores, and the
privacy loss and score records with the paper run's `stats.json`. After `python main.py <experiment> --smoke`,
compare the new records with them field by field. What to expect:

- **Arms without PGD** (clean, random noise, denoising, speed and steering, error propagation, fairness,
  held-out generation, steering pushes) give the same numbers and frames on the same GPU type and package
  versions (checked on H100). Other hardware gives close, not identical, values.
- **PGD arms** vary between runs, because GPU reductions change the attack slightly. Compare them within that
  run-to-run spread, not exactly.
- **Robot samples** use fixed seeds, but the model runs in bf16 with non-deterministic GPU kernels, so a rerun
  does not reproduce the frames bit for bit. The paper run's score files are the reference.
- **FVD** over a few clips is not stable and is reported only on the full sets.
- **LPIPS** computed on the CPU changes in the eighth decimal with the number of threads.
- **Privacy:** the smoke run is the first matched pair (one non-member, one member).
  `paper_outputs/privacy.json` holds their loss and score records and the paper run's `stats.json`, which the
  smoke run does not recompute.
- **Face study:** `paper_outputs/face_fairness.json` holds group-level numbers, not per-clip records, because
  per-person records of Casual Conversations participants may not be shared. From the same measurements the
  analysis reproduces it exactly; `--smoke` only generates.

## Study-specific documentation

| Study | README |
|---|---|
| Driving (tables, porting the steering code to other models) | [`pipelines/driving/README.md`](pipelines/driving/README.md) |
| Driving privacy (Vista membership inference) | [`pipelines/driving/experiments/privacy/README.md`](pipelines/driving/experiments/privacy/README.md) |
| Causal world models (GridWorld and iTHOR in `cwm/`, CARLA in `carla/`) | [`pipelines/causal/README.md`](pipelines/causal/README.md) |
| Surgical video | [`pipelines/surgical/README.md`](pipelines/surgical/README.md) |
| Face fairness | [`pipelines/face/README.md`](pipelines/face/README.md) |

`pipelines/causal/LICENSE` covers both causal folders.

## Tests

    pip install -e ".[dev]" && python -m pytest

The tests need no GPU, dataset or model. They check the attack and the metrics on small synthetic inputs, the
copies of third-party functions against their originals, and that every import in the driving, robot and face
pipelines resolves. The causal and surgical code run in their own environments; the surgical code has its own
tests:

    cd pipelines/surgical && pip install -e ".[dev]" && python -m pytest

## Third-party code and data

None of the following is ours. Clone or install it as stated and point `EXTERNAL_ROOT`, `VISTA_DIR` and
`CKPT_ROOT` in `configs/paths.yaml` at it. The causal code builds on the LLMCWM and BISCUIT code
(`pipelines/causal/LICENSE`) and on llm-reasoners (`pipelines/causal/cwm/llm-reasoners/LICENSE`); the surgical
code fetches its own with the scripts in `pipelines/surgical/scripts/` (see its README). The `--corruption` mode of
`pipelines/driving/core/eval_pipeline.py` needs `core/corruptions.py` (adapted from RoboBEV), which is not
included; the paper does not use that mode.

### Code cloned at a fixed commit

| Code | Repository | Commit | License | Used for |
|---|---|---|---|---|
| Vista | OpenDriveLab/Vista | `cc9821b4253c` | Apache-2.0 | driving world model |
| SAM 3 | facebookresearch/sam3 | `46957e47805e` | SAM License | open-vocabulary detector for object recall |
| guided-diffusion | openai/guided-diffusion | `22e0df818350` | MIT | one-step diffusion denoiser |
| EWMBench | AgibotTech/EWMBench (clone with its submodules) | `3a5531c0e6b6` | CC BY-NC-SA 4.0 | robot study: gripper detector and tracker, trajectory (HSD, DYN, nDTW) and scene consistency |
| DINOv2 | facebookresearch/dinov2 (EWMBench's submodule) | `e1277af2ba94` | Apache-2.0 | backbone of EWMBench's scene consistency |
| VMDT | sunblaze-ucb/VMDT | `634c8cddfcaa` | Apache-2.0 | face study: source of the FairFace weights; its FairFace `predict.py` is the preprocessing the face measurement follows (nothing is imported) |

### Python packages that carry part of the method

| Package | Version used | License | Used for |
|---|---|---|---|
| diffusers | 0.41.0 | Apache-2.0 | Cosmos3-Nano pipeline; Wan2.2 image-to-video pipeline |
| ultralytics | 8.4.195 | AGPL-3.0 | YOLO-World and BoT-SORT inside EWMBench's gripper tracker |
| nuscenes-devkit | 1.2.0 | Apache-2.0 | nuScenes boxes and ego poses |
| cd-fvd | 0.1.1 | MIT | FVD (I3D features) |
| lpips | 0.1.4 | BSD-2-Clause | LPIPS (AlexNet) |
| open_clip_torch | 3.3.0 (2.24.0 in the privacy environment) | MIT-style (OpenCLIP license) | Vista's image encoder |
| fastdtw | 0.3.4 | MIT | DTW inside the trajectory metrics |
| insightface | 2.1 | MIT (code) | face detection, keypoints, pose and ArcFace embeddings (face study) |
| onnxruntime-gpu | 1.31.0 | MIT | runs the insightface models |
| statsmodels | 0.15.0 | BSD-3-Clause | Holm correction and regressions (face study) |

### Model weights

| Weights | Source | License |
|---|---|---|
| Vista checkpoint | OpenDriveLab/Vista on the Hugging Face Hub | Apache-2.0 |
| SVD-XT (`svd_xt.safetensors`, the model Vista was fine-tuned from; privacy study) | stabilityai/stable-video-diffusion-img2vid-xt on the Hugging Face Hub | Stability AI Community License |
| SSCD `sscd_disc_mixup.torchscript.pt` (copy detection; privacy study) | release of facebookresearch/sscd-copy-detection | MIT |
| RAFT large (`Raft_Large_Weights.DEFAULT`; privacy study) | downloaded by torchvision | BSD-3-Clause |
| OpenCLIP ViT-H/14 (Vista's image encoder, `laion2b_s32b_b79k`) | laion/CLIP-ViT-H-14-laion2B-s32B-b79K on the Hugging Face Hub | MIT |
| SAM 3 | facebook/sam3 on the Hugging Face Hub (access on request) | SAM License |
| `256x256_diffusion_uncond.pt` | release of openai/guided-diffusion | MIT |
| EWMBench gripper detector and DINOv2 | agibot-world/EWMBench-model on the Hugging Face Hub | CC BY-NC-SA 4.0 |
| Cosmos3-Nano | nvidia/Cosmos3-Nano on the Hugging Face Hub | OpenMDW 1.1 |
| I3D (for FVD) | downloaded by cd-fvd | as distributed with cd-fvd |
| Wan2.2-TI2V-5B-Diffusers (revision `b8fff7315c76`) | Wan-AI/Wan2.2-TI2V-5B-Diffusers on the Hugging Face Hub | Apache-2.0 |
| insightface `buffalo_l` (RetinaFace, ArcFace `w600k_r50`, landmarks) | downloaded by insightface | non-commercial research only |
| FairFace ResNet-34, 7-race and 4-race (2019-11-11) | dchen236/FairFace, as copied in VMDT at `634c8cdd` | CC BY 4.0 |

### Data

No data is redistributed here, except the Bias Behind the Wheel pedestrian labels (gender, age group, skin tone)
of the five smoke-test images, which `paper_outputs/fairness_bdd.json` keeps next to their scores. Each dataset is
obtained from its provider under its own terms of use:
nuScenes (v1.0-trainval), the Waymo Open Dataset (validation split), BDD100K with the pedestrian attribute labels
released with Bias Behind the Wheel, EWMBench (agibot-world/EWMBench on the Hugging Face Hub,
CC BY-NC-SA 4.0), and Casual Conversations v1 (Meta), through the subset that the VMDT benchmark hosts on the Hugging
Face Hub (mmfm-trust/V2T, revision 9ec89877deaa). The clip lists in `pipelines/driving/manifests/` name frames of these datasets and contain none
of their content.

BDD100K images and videos are subject to the BDD100K license published with the dataset, and anyone using them
here must accept that license. The fetcher in `pipelines/driving/experiments/fairness/` reads single videos from
a third-party copy of the official BDD100K video archive on the Hugging Face Hub; that copy is not ours and does
not change the terms of the BDD100K license.

Casual Conversations shows identifiable people and is subject to Meta's Casual Conversations terms, which anyone
using it here must accept; the hosted copy carries no licence file of its own. The face study keeps every
per-person file (participant tables, clips, generated videos, measurements, logs) on the machine it runs on;
the repository holds only group-level numbers.

### Files adapted from third-party code

| File | Adapted from | License |
|---|---|---|
| `src/wmtrust/metrics/trajectory.py` | EWMBench, `EWMBench/trajectory_consistency.py`, commit `3a5531c0` | CC BY-NC-SA 4.0 |
| `src/wmtrust/metrics/scene.py` | EWMBench, `EWMBench/scene_consistency.py`, commit `3a5531c0` | CC BY-NC-SA 4.0 |
| `pipelines/surgical/src/surgwm/tracking/ewmbench.py` | EWMBench, `EWMBench/trajectory_consistency.py` | CC BY-NC-SA 4.0 |

These files keep EWMBench's license; their headers state what was changed. The robot scorer also runs EWMBench's
own `eval_traj` next to the copy.

## Citation

If you find this work useful, please cite:

```bibtex
@article{akbas2026wmtrust,
  title   = {{WM-TRUST}: Beyond Perceptual Fidelity, Auditing World Model Trustworthiness and Causal Consistency},
  author  = {Akba{\c{s}}, Tar{\i}k Bu{\u{g}}ra and {\"O}nder, Sude and Cinar, Omer Burak and T{\"u}rkmen, Ya{\u{g}}mur and Kalkan, Sinan and Cheong, Jiaee},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

We thank METU-ROMER and METU ImageLab for their support. Part of the computation was performed at TUBITAK
ULAKBIM, High Performance and Grid Computing Center (TRUBA resources).
