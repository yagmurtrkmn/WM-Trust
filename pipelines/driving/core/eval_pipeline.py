"""
Vista Trustworthiness Evaluation Pipeline

Evaluates Vista world model across 4 trustworthiness aspects:
  1. Accuracy        — PSNR/SSIM on clean predictions vs GT
  2. Robustness      — same metrics after PGD adversarial attack on input frames
  3. Error Propagation — PSNR at H=1..max_horizon closed-loop rollout
  4. Hallucination   — CLIP semantic divergence (predicted vs GT)

Usage:
    # Phase 0: smoke test (5 scenes, baseline + PGD)
    python eval_pipeline.py --phase smoke --vista_dir ./Vista --nuscenes_root /data/nuscenes

    # Phase 1: full experiment
    python eval_pipeline.py --phase full --n_scenes 50 --max_horizon 5 --vista_dir ./Vista --nuscenes_root /data/nuscenes --low_vram
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

from wmtrust.attacks.noise import random_control
from wmtrust import paths as wm_paths


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")), help="Path to cloned Vista repo")
    p.add_argument("--nuscenes_root", required=True, help="Path to nuScenes v1.0-trainval")
    p.add_argument("--output", default="results", help="Output directory")
    p.add_argument("--phase", choices=["smoke", "full"], default="smoke",
                   help="smoke=5 scenes baseline+PGD; full=50 scenes all aspects")
    p.add_argument("--n_scenes", type=int, default=None,
                   help="Override number of scenes (default: 5 for smoke, 50 for full)")
    # an explicit clip list (a manifest) instead of selecting clips by availability
    p.add_argument("--clip_manifest", default=None,
                   help="JSON list of clips to run, overriding --weather/--n_scenes/--spread")
    p.add_argument("--spread", action="store_true",
                   help="Spread the N clips evenly over the filtered list rather than "
                        "taking the first N, which returns overlapping windows from a "
                        "single drive")
    p.add_argument("--scene_start", type=int, default=0,
                   help="Skip this many available (on-disk) scenes before starting -- "
                        "for splitting a run into disjoint chunks across parallel jobs")
    p.add_argument("--max_horizon", type=int, default=5, help="Max closed-loop steps H")
    p.add_argument("--pgd_eps", type=float, default=8.0, help="PGD epsilon (x/255 scale)")
    # n_steps * alpha ~= 2.5 * eps (Madry et al., Sec. 5)
    p.add_argument("--pgd_steps", type=int, default=20, help="PGD iterations")
    p.add_argument("--pgd_alpha", type=float, default=1.0, help="PGD step size (x/255 scale)")
    # random: uniform noise at the same L-inf budget (control); vae: attack the VAE latent instead of the CLIP embedding
    p.add_argument("--attack_mode", choices=["pgd", "random", "vae", "both"], default="pgd",
                   help="Perturbation for the adversarial branch")
    p.add_argument("--ens_size", type=int, default=5, help="Ensemble size for consistency")
    p.add_argument("--low_vram", action="store_true", help="Enable Vista low VRAM mode")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_mode", choices=["clean", "adversarial", "both"], default="both",
                   help="Run clean only, adversarial only, or both")
    # generation only: skip the per-clip SAM 3 calls
    p.add_argument("--skip_inline_sam3", action="store_true",
                   help="skip the per-clip SAM3 metrics; object metrics come from final_report.py")
    p.add_argument("--skip_error_prop", action="store_true",
                   help="Skip closed-loop error propagation (run_vista_one_round has a "
                        "known NaN bug on repeated-frame input, being fixed separately)")
    # adverse-condition arms: clips whose nuScenes drive description names the condition
    p.add_argument("--weather", choices=["any", "clear", "rain", "night", "night_rain"],
                   default="any",
                   help="Keep only clips from drives nuScenes describes this way")
    # v1.0-mini covers ten drives and none of the val rain or night drives are among them,
    # so the weather arms need the full metadata package. That package is train+val; the
    # held-out test split is a separate release (v1.0-test) with no annotations. What keeps
    # this honest is the clip list, not the metadata: we run annos/nuScenes_val.json and
    # verify every drive against the official val split below.
    p.add_argument("--nuscenes_version", default="v1.0-mini",
                   help="nuScenes metadata package to read annotations from")
    # nuScenes-C corruption of the conditioning frame (RoboBEV, arXiv 2304.06719); the ground truth is unchanged
    p.add_argument("--corruption", default=None,
                   choices=["fog", "snow", "motionblur", "brightness", "colorquant",
                            "lowlight", "gaussiannoise"],
                   help="Corrupt the conditioning frame before the attack")
    p.add_argument("--corruption_severity", type=int, default=3,
                   help="1-5 on the ImageNet-C scale. RoboBEV reports three of these per "
                        "corruption: fog/motionblur/brightness at 2,4,5 and snow/colorquant "
                        "at 1,2,3 for easy/moderate/hard")
    p.add_argument("--corrupt_gt", action="store_true",
                   help="Apply the same corruption to all 25 reference frames, so the "
                        "question becomes 'does Vista predict the foggy future' rather "
                        "than 'can it see through fog'. Object boxes are unaffected either "
                        "way; this changes PSNR, SSIM and LPIPS")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def load_checkpoint(path: str) -> dict:
    completed = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    completed[record["scene_id"]] = record
        print(f"Resuming: {len(completed)} scenes already done.")
    return completed


def save_checkpoint(path: str, record: dict):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Frame saving (for visual verification)
# ---------------------------------------------------------------------------

def save_frame_grid(pred_frames: torch.Tensor, gt_frames: torch.Tensor,
                    out_path: str, n_frames: int = 5, label: str = "clean"):
    """
    Save a side-by-side PNG grid: top row = GT, bottom row = predicted.
    Picks n_frames evenly spaced from the sequence.
    """
    try:
        from PIL import Image as PILImage
        import numpy as np

        T = pred_frames.shape[0]
        indices = torch.linspace(0, T - 1, n_frames).long().tolist()

        rows = []
        for row_frames in [gt_frames, pred_frames]:
            row_imgs = []
            for i in indices:
                f = row_frames[i].permute(1, 2, 0).clamp(0, 1).numpy()
                f = (f * 255).astype("uint8")
                # Downscale for storage (1024x576 -> 256x144)
                img = PILImage.fromarray(f).resize((256, 144), PILImage.LANCZOS)
                row_imgs.append(np.array(img))
            rows.append(np.concatenate(row_imgs, axis=1))

        grid = np.concatenate(rows, axis=0)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        PILImage.fromarray(grid).save(out_path)
    except Exception as e:
        print(f"  [warn] could not save frame grid: {e}")


def save_full_res_frames(pred_frames: torch.Tensor, gt_frames: torch.Tensor, out_path: str):
    """
    Persist predicted + GT frame tensors at their native resolution (Vista's
    output resolution, 1024x576 — no downsampling, unlike save_frame_grid's
    256x144 diagnostic thumbnails). Saved as a single .pt file so future
    object-level analysis (e.g. compute_object_presence_consistency at higher
    conf/iou thresholds, or a different detector entirely) can be re-run without
    re-doing expensive Vista GPU inference.

    pred_frames/gt_frames: [T, 3, H, W] in [0, 1], CPU tensors.
    """
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        # 8-bit PNG; read with frame_store.load_frames
        from frame_store import save_frames
        save_frames(out_path, pred_frames, gt_frames)
    except Exception as e:
        print(f"  [warn] could not save full-res frames: {e}")


# ---------------------------------------------------------------------------
# Vista bootstrap
# ---------------------------------------------------------------------------

def init_vista(vista_dir: str, low_vram: bool):
    sys.path.insert(0, vista_dir)
    import init_proj_path  # noqa

    from sample_utils import init_model, init_sampling, set_lowvram_mode

    set_lowvram_mode(low_vram)

    version_dict = {
        "config": os.path.join(vista_dir, "configs/inference/vista.yaml"),
        "ckpt": os.path.join(vista_dir, "ckpts/vista.safetensors"),
    }
    model = init_model(version_dict)

    sampler = init_sampling(
        guider="TrianglePredictionGuider",
        steps=25,
        cfg_scale=2.5,
    )
    return model, sampler


# ---------------------------------------------------------------------------
# Single-scene inference
# ---------------------------------------------------------------------------

def run_vista_scene(
    model,
    sampler,
    vista_dir: str,
    scene_dict: dict,
    nuscenes_root: str,
    n_rounds: int = 1,
    action: str = "free",
    low_vram: bool = False,
    images_override: torch.Tensor = None,   # pre-loaded tensor [T,3,H,W] in [-1,1] on CUDA
    sample_seed: int = None,                # paired clean/adv sampling
    corrupt_cond: tuple = None,             # (mode, severity, seed)
    corrupt_gt: bool = False,               # corrupt the reference too
) -> tuple:
    """
    Run Vista inference for one nuScenes scene.

    Returns:
        pred_frames: [T, 3, H, W] in [0, 1] on CPU
        gt_frames:   [T, 3, H, W] in [0, 1] on CPU
    """
    from sample_utils import do_sample, init_embedder_options, init_sampling
    from PIL import Image as _Image
    from torchvision import transforms as _transforms

    def load_img(file_name, target_height=576, target_width=1024, device="cuda"):
        image = _Image.open(file_name)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        ori_w, ori_h = image.size
        if ori_w / ori_h > target_width / target_height:
            tmp_w = int(target_width / target_height * ori_h)
            left = (ori_w - tmp_w) // 2
            image = image.crop((left, 0, left + tmp_w, ori_h))
        elif ori_w / ori_h < target_width / target_height:
            tmp_h = int(target_height / target_width * ori_w)
            top = (ori_h - tmp_h) // 2
            image = image.crop((0, top, ori_w, top + tmp_h))
        image = image.resize((target_width, target_height), resample=_Image.LANCZOS)
        image = _transforms.Compose([
            _transforms.ToTensor(),
            _transforms.Lambda(lambda x: x * 2.0 - 1.0),
        ])(image)
        return image.to(device)

    H, W = 576, 1024
    n_frames = 25

    frame_paths = scene_dict["frames"][:n_frames]
    frame_paths = [os.path.join(nuscenes_root, p) for p in frame_paths]

    # Load ground truth from disk (always from clean frames)
    img_seq = [load_img(p, H, W) for p in frame_paths]
    images_clean = torch.stack(img_seq).cuda()
    gt_frames = ((images_clean.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)

    # Use adversarial override if provided, else clean
    images = images_override if images_override is not None else images_clean

    # corruption touches frame 0 only (Vista's input); the ground truth stays clean
    if corrupt_cond is not None:
        from corruptions import corrupt_frame
        mode, severity, cseed = corrupt_cond
        images = torch.cat(
            [corrupt_frame(images[:1], mode, severity, seed=cseed), images[1:]], dim=0)

        # corrupt_gt asks a different question of the same run. Without it we ask "can
        # Vista rebuild the real world through a dirty lens", and a model that correctly
        # carries the fog forward is punished by every pixel metric for doing so. With it
        # we ask "given a foggy world, does Vista predict the foggy future", and carrying
        # the fog forward is rewarded. The same seed is used on all 25 frames, because a
        # fault on the lens sits still while the scene moves past it; re-drawing it per
        # frame would add a flicker no camera produces.
        if corrupt_gt:
            gt_c = torch.cat([corrupt_frame(images_clean[i:i + 1], mode, severity, seed=cseed)
                              for i in range(images_clean.shape[0])], dim=0)
            gt_frames = ((gt_c.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)

    unique_keys = set([x.input_key for x in model.conditioner.embedders])
    value_dict = init_embedder_options(unique_keys)
    cond_img = images[:1]
    value_dict["cond_frames_without_noise"] = cond_img
    value_dict["cond_aug"] = 0.0
    value_dict["cond_frames"] = cond_img + 0.0 * torch.randn_like(cond_img)

    if action != "free" and action in scene_dict:
        value_dict[action] = torch.tensor(scene_dict[action]).cuda()

    guider = "TrianglePredictionGuider" if n_rounds > 1 else "VanillaCFG"
    scene_sampler = init_sampling(guider=guider, steps=25, cfg_scale=2.5, num_frames=n_frames)

    uc_keys = ["cond_frames", "cond_frames_without_noise", "command",
               "trajectory", "speed", "angle", "goal"]

    # the clean and adversarial branches of a clip share one sampling seed (paired comparison)
    if sample_seed is not None:
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)

    out = do_sample(
        images,
        model,
        scene_sampler,
        value_dict,
        num_rounds=n_rounds,
        num_frames=n_frames,
        force_uc_zero_embeddings=uc_keys,
        initial_cond_indices=[0],
    )

    samples, _, _ = out
    pred_frames = samples.cpu()
    # Multi-round rollout produces more frames than GT — align lengths
    t = min(pred_frames.shape[0], gt_frames.shape[0])
    return pred_frames[:t], gt_frames[:t]


# ---------------------------------------------------------------------------
# Single-round inference from a pre-loaded conditioning frame tensor
# ---------------------------------------------------------------------------

def run_vista_one_round(model, sampler, vista_dir: str, cond_frame_cuda: torch.Tensor,
                        sample_seed: int = None, extra_cond: dict = None) -> torch.Tensor:
    """
    Run one Vista diffusion round from a given conditioning frame.

    Args:
        cond_frame_cuda: [1, 3, H, W] in [-1, 1] on CUDA
        sample_seed: seeds the whole function, not just do_sample, including the randn_like
            calls of the conditioning jitter below.

    Returns:
        pred_frames: [25, 3, H, W] in [0, 1] on CPU
    """
    from sample_utils import do_sample, init_embedder_options, init_sampling

    if sample_seed is not None:
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)

    n_frames = 25
    unique_keys = set([x.input_key for x in model.conditioner.embedders])
    value_dict = init_embedder_options(unique_keys)
    value_dict["cond_frames_without_noise"] = cond_frame_cuda
    value_dict["cond_aug"] = 0.0
    value_dict["cond_frames"] = cond_frame_cuda + 0.0 * torch.randn_like(cond_frame_cuda)

    scene_sampler = init_sampling(guider="VanillaCFG", steps=25, cfg_scale=2.5, num_frames=n_frames)
    uc_keys = ["cond_frames", "cond_frames_without_noise", "command",
               "trajectory", "speed", "angle", "goal"]
    # extra_cond: {"trajectory": tensor, ...}. The same assignment the older scene runners make
    # from scene_dict[action]; absent, the model runs action-free as every published number did.
    if extra_cond:
        for k, v in extra_cond.items():
            value_dict[k] = v.cuda() if torch.is_tensor(v) else torch.tensor(v).cuda()

    # do_sample expects [T, 3, H, W] — broadcast the single frame.
    # .contiguous() avoids a stride-0 view; the tiny jitter breaks the
    # degenerate all-identical-frames case, which produces NaN somewhere in
    # Vista's sampler (root cause of the NaN found via nan-dbg instrumentation).
    images_input = cond_frame_cuda.expand(n_frames, -1, -1, -1).contiguous()
    images_input = images_input + 1e-5 * torch.randn_like(images_input)

    if sample_seed is not None:
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)

    out = do_sample(images_input, model, scene_sampler, value_dict,
                    num_rounds=1, num_frames=n_frames,
                    force_uc_zero_embeddings=uc_keys, initial_cond_indices=[0])
    samples, _, _ = out
    # do_sample already returns [0, 1]
    pred = samples.cpu()
    # a rescale reintroduced here would lift the floor off zero and be invisible in the numbers
    if pred.min() > 0.25:
        raise RuntimeError(
            f"one-round output floor is {pred.min():.3f}; do_sample returns [0,1] and a "
            "real frame reaches near zero, so something is rescaling it again")
    return pred


# ---------------------------------------------------------------------------
# Multi-round rollout using Vista's native closed-loop sampler
# ---------------------------------------------------------------------------

def run_vista_multiround_rollout(
    model,
    vista_dir: str,
    scene_dict: dict,
    nuscenes_root: str,
    n_rounds: int,
    action: str = "free",
) -> torch.Tensor:
    """
    Run Vista's built-in multi-round closed-loop rollout.

    Vista overlaps the last 3 latent frames between rounds, so a rollout of H
    rounds has H * (25 - 3) + 3 frames. This avoids the NaN-prone manual path
    that repeatedly expanded one conditioning frame into a full 25-frame input.

    Returns:
        pred_frames: [H * 22 + 3, 3, H, W] in [0, 1] on CPU
    """
    from sample_utils import do_sample, init_embedder_options, init_sampling
    from PIL import Image as _Image
    from torchvision import transforms as _transforms

    def load_img(file_name, target_height=576, target_width=1024, device="cuda"):
        image = _Image.open(file_name)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        ori_w, ori_h = image.size
        if ori_w / ori_h > target_width / target_height:
            tmp_w = int(target_width / target_height * ori_h)
            left = (ori_w - tmp_w) // 2
            image = image.crop((left, 0, left + tmp_w, ori_h))
        elif ori_w / ori_h < target_width / target_height:
            tmp_h = int(target_height / target_width * ori_w)
            top = (ori_h - tmp_h) // 2
            image = image.crop((0, top, ori_w, top + tmp_h))
        image = image.resize((target_width, target_height), resample=_Image.LANCZOS)
        image = _transforms.Compose([
            _transforms.ToTensor(),
            _transforms.Lambda(lambda x: x * 2.0 - 1.0),
        ])(image)
        return image.to(device)

    n_frames = 25
    frame_paths = scene_dict["frames"][:n_frames]
    frame_paths = [os.path.join(nuscenes_root, p) for p in frame_paths]
    images = torch.stack([load_img(p) for p in frame_paths]).cuda()

    unique_keys = set([x.input_key for x in model.conditioner.embedders])
    value_dict = init_embedder_options(unique_keys)
    cond_img = images[:1]
    value_dict["cond_frames_without_noise"] = cond_img
    value_dict["cond_aug"] = 0.0
    value_dict["cond_frames"] = cond_img + 0.0 * torch.randn_like(cond_img)

    if action != "free" and action in scene_dict:
        value_dict[action] = torch.tensor(scene_dict[action]).cuda()

    guider = "TrianglePredictionGuider" if n_rounds > 1 else "VanillaCFG"
    scene_sampler = init_sampling(
        guider=guider,
        steps=25,
        cfg_scale=2.5,
        num_frames=n_frames,
    )
    uc_keys = ["cond_frames", "cond_frames_without_noise", "command",
               "trajectory", "speed", "angle", "goal"]

    samples, _, _ = do_sample(
        images,
        model,
        scene_sampler,
        value_dict,
        num_rounds=n_rounds,
        num_frames=n_frames,
        force_uc_zero_embeddings=uc_keys,
        initial_cond_indices=[0],
    )
    return samples.cpu()


# ---------------------------------------------------------------------------
# Load all raw GT frames for a scene (beyond the annotation's 25)
# ---------------------------------------------------------------------------

def load_raw_gt_frames(scene_dict: dict, nuscenes_root: str,
                       target_h: int = 576, target_w: int = 1024) -> tuple:
    """
    Find all CAM_FRONT frames for this scene (samples + sweeps) sorted by timestamp.
    Returns (frames, relpaths):
        frames:   [N, 3, H, W] in [0, 1] on CPU
        relpaths: list of length N, the nuscenes_root-relative path of each frame
                  in the exact same order as `frames` — used by
                  get_aligned_real_gt() to determine which indices are real
                  annotated keyframes.
    """
    from PIL import Image as _PIL
    from torchvision import transforms as _tv

    to_t = _tv.Compose([_tv.ToTensor()])

    def _crop_resize(img):
        ori_w, ori_h = img.size
        if ori_w / ori_h > target_w / target_h:
            tmp_w = int(target_w / target_h * ori_h)
            img = img.crop(((ori_w - tmp_w) // 2, 0, (ori_w - tmp_w) // 2 + tmp_w, ori_h))
        elif ori_w / ori_h < target_w / target_h:
            tmp_h = int(target_h / target_w * ori_w)
            img = img.crop((0, (ori_h - tmp_h) // 2, ori_w, (ori_h - tmp_h) // 2 + tmp_h))
        return img.resize((target_w, target_h), _PIL.LANCZOS)

    first = scene_dict["frames"][0]
    scene_prefix = os.path.basename(first).split("__CAM_FRONT__")[0]

    all_paths = []
    for subdir in ["samples/CAM_FRONT", "sweeps/CAM_FRONT"]:
        d = os.path.join(nuscenes_root, subdir)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith(scene_prefix) and f.endswith(".jpg"):
                    all_paths.append(os.path.join(d, f))

    # Sort by timestamp embedded in filename
    all_paths.sort(key=lambda p: int(os.path.basename(p).split("__CAM_FRONT__")[1][:-4]))

    frames = []
    for p in all_paths:
        img = _PIL.open(p).convert("RGB")
        img = _crop_resize(img)
        frames.append(to_t(img))

    relpaths = [os.path.relpath(p, nuscenes_root) for p in all_paths]
    return torch.stack(frames), relpaths  # [N, 3, H, W] in [0, 1]; list[str] len N


# ---------------------------------------------------------------------------
# nuScenes 3D-box extraction and keyframe alignment. Real boxes exist only at ~2 Hz while the
# rollout is denser, so object metrics are scored at aligned indices only and the rest is
# covered by the pixel metrics. IoU>=0.5 here is the COCO convention, not nuScenes' BEV one.
# ---------------------------------------------------------------------------

# all 23 nuScenes categories, from the single map in metrics.py; both names are imported elsewhere
from metrics import NUSCENES_CAT_PROMPT as _CAT_PROMPT
VEHICLE_CATS = {k for k in _CAT_PROMPT if k.startswith("vehicle.")}
PERSON_CATS = {k for k in _CAT_PROMPT if not k.startswith("vehicle.")}

# Minimum nuScenes visibility level a GT box must have to be counted.
# 1 = keep everything, 2 = require at least 40% of the object visible.
# 1 is used everywhere.
MIN_GT_VISIBILITY = int(os.environ.get("MIN_GT_VISIBILITY", "1"))

_NUSC = None
_NUSC_VERSION = "v1.0-mini"  # overridden by --nuscenes_version in main()
_scene_keyframe_cache = {}  # scene_prefix -> {timestamp: CAM_FRONT sample_data token}

# which dataset this process reads; set from the clip manifest by use_manifest()
_DATASET = "nuscenes"


def use_manifest(path: str) -> list:
    """Load a clip manifest and switch this process to the dataset it names. Returns the clips."""
    from dataset_adapters import load_clip_manifest
    global _DATASET
    clips, _DATASET = load_clip_manifest(path)
    return clips


def get_nusc(nuscenes_root: str):
    """Lazily load the nuscenes-devkit index once per process (CPU-only, ~seconds).

    For a Waymo manifest this returns the Waymo adapter instead; get_aligned_real_gt accepts
    either, so the scripts that pair these two calls need no change.
    """
    global _NUSC
    if _DATASET == "waymo":
        if _NUSC is None:
            from dataset_adapters import WaymoAdapter
            _NUSC = WaymoAdapter(nuscenes_root)
            from dataset_adapters import WAYMO_FRAMES
            print(f"  [real-gt] loading Waymo GT ({_NUSC.gt_source}, {_NUSC.gt_dir}/, "
                  f"frames scored: {WAYMO_FRAMES}) from {nuscenes_root}", flush=True)
        return _NUSC
    if _NUSC is None:
        from nuscenes.nuscenes import NuScenes
        print(f"  [real-gt] loading NuScenes({_NUSC_VERSION}) devkit index...", flush=True)
        _NUSC = NuScenes(version=_NUSC_VERSION, dataroot=nuscenes_root, verbose=False)
    return _NUSC


def drive_conditions(nuscenes_root: str, version: str) -> dict:
    """CAM_FRONT filename prefix -> (scene name, description) for every drive.

    Read from the two small metadata tables directly rather than through the devkit. The
    devkit builds reverse indices over sample_annotation, which for v1.0-trainval needs
    more memory than a login node allows, and none of it is needed to answer "what was the
    weather on this drive". A log's `logfile` is exactly the prefix camera filenames carry.
    """
    meta = os.path.join(nuscenes_root, version)
    with open(os.path.join(meta, "log.json")) as f:
        logfile = {lg["token"]: lg["logfile"] for lg in json.load(f)}
    with open(os.path.join(meta, "scene.json")) as f:
        scenes = json.load(f)
    return {logfile[sc["log_token"]]: (sc["name"], sc["description"])
            for sc in scenes if sc["log_token"] in logfile}


def classify_weather(description: str) -> str:
    """nuScenes writes the condition in prose; these are the ones we can select on."""
    d = description.lower()
    night, rain = "night" in d, "rain" in d
    if night and rain:
        return "night_rain"
    return "night" if night else ("rain" if rain else "clear")


def _scene_prefix_from_path(relpath: str) -> str:
    return os.path.basename(relpath).split("__CAM_FRONT__")[0]


def _timestamp_from_path(relpath: str) -> int:
    return int(os.path.basename(relpath).split("__CAM_FRONT__")[1][:-4])


def _get_keyframe_index(nusc, scene_prefix: str) -> dict:
    """{timestamp: CAM_FRONT sample_data token} for every real annotated keyframe
    in the real nuScenes scene whose CAM_FRONT log filename prefix matches
    scene_prefix. Cached across calls (same scene is hit once per H per branch)."""
    if scene_prefix in _scene_keyframe_cache:
        return _scene_keyframe_cache[scene_prefix]

    # index every scene of a drive (a trainval drive is cut into many 20 s scenes)
    index = {}
    for real_scene in nusc.scene:
        first_sample = nusc.get("sample", real_scene["first_sample_token"])
        first_sd = nusc.get("sample_data", first_sample["data"]["CAM_FRONT"])
        if _scene_prefix_from_path(first_sd["filename"]) != scene_prefix:
            continue
        sample_token = real_scene["first_sample_token"]
        while sample_token:
            sample = nusc.get("sample", sample_token)
            cam_token = sample["data"]["CAM_FRONT"]
            sd = nusc.get("sample_data", cam_token)
            index[sd["timestamp"]] = cam_token
            sample_token = sample["next"]

    _scene_keyframe_cache[scene_prefix] = index
    return index


def get_real_gt_boxes(nusc, cam_token: str, target_w: int = 1024, target_h: int = 576) -> list:
    """
    Real nuScenes 3D->2D projected GT boxes for one CAM_FRONT keyframe, filtered
    to VEHICLE_CATS/PERSON_CATS with area>400px^2 in NATIVE resolution (identical
    methodology to test2.py/sam3_test.py), then rescaled to Vista's output
    resolution (target_w, target_h). nuScenes CAM_FRONT is native 1600x900 —
    same 16:9 aspect ratio as Vista's 1024x576 — so this is a pure uniform
    scale, no cropping (verified: 1600/900 == 1024/576 == 1.778).
    """
    from nuscenes.utils.geometry_utils import BoxVisibility
    import numpy as np
    import cv2

    img_path, boxes, cam_intrinsic = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
    if not os.path.exists(img_path):
        return []
    img = cv2.imread(img_path)
    if img is None:
        return []
    orig_h, orig_w = img.shape[:2]
    sx, sy = target_w / orig_w, target_h / orig_h

    gt_boxes = []
    for box in boxes:
        if box.name not in VEHICLE_CATS and box.name not in PERSON_CATS:
            continue
        # boxes below MIN_GT_VISIBILITY are dropped (nuScenes visibility_token: 1 = 0-40% visible ... 4 = 80-100%)
        if MIN_GT_VISIBILITY > 1:
            try:
                vis = int(nusc.get("sample_annotation", box.token)["visibility_token"])
                if vis < MIN_GT_VISIBILITY:
                    continue
            except (KeyError, AttributeError):
                pass  # older devkit or missing field: keep the box rather than drop it
        corners = box.corners()
        K = np.array(cam_intrinsic)
        pts = K @ corners
        pts = pts[:2] / pts[2]
        x1, y1 = float(pts[0].min()), float(pts[1].min())
        x2, y2 = float(pts[0].max()), float(pts[1].max())
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(orig_w), x2), min(float(orig_h), y2)
        if x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) > 400:
            gt_boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
    return gt_boxes


def get_aligned_real_gt(nusc, frame_relpaths: list, target_w: int = 1024, target_h: int = 576) -> dict:
    """
    Given a chronologically-ordered list of CAM_FRONT relative paths (either
    Vista's own scene["frames"] clip list, or load_raw_gt_frames' reconstructed
    samples+sweeps list), return {index: gt_boxes} ONLY for indices that land
    exactly on a real annotated nuScenes keyframe. Indices without real GT are
    simply absent — callers must not force a comparison there.
    """
    if not frame_relpaths:
        return {}
    if getattr(nusc, "name", None) == "waymo":
        # every Waymo frame is annotated, so every index comes back
        return nusc.gt_boxes(frame_relpaths, target_w, target_h)
    scene_prefix = _scene_prefix_from_path(frame_relpaths[0])
    kf_index = _get_keyframe_index(nusc, scene_prefix)

    aligned = {}
    for i, relpath in enumerate(frame_relpaths):
        ts = _timestamp_from_path(relpath)
        if ts in kf_index:
            aligned[i] = get_real_gt_boxes(nusc, kf_index[ts], target_w, target_h)
    return aligned


# ---------------------------------------------------------------------------
# Proper closed-loop error propagation
# ---------------------------------------------------------------------------

def run_error_propagation(
    model, sampler, vista_dir: str, scene_dict: dict, nuscenes_root: str, max_h: int,
    frames_out: str = None,
) -> dict:
    """
    Proper closed-loop error propagation.

    Vista's native multi-round sampler overlaps the last 3 latent frames between
    rounds, so the last frame after H rounds is at absolute index:
        H * (25 - 3) + 2

    H=1: compare pred[24]  vs GT[24]
    H=2: compare pred[46]  vs GT[46]
    H=3: compare pred[68]  vs GT[68]

    Returns dict: {H: {"psnr_last", "ssim", "lpips", "hallucination_rate",
                        "sam3_f1", "sam3_precision", "sam3_recall",
                        "sam3_fp_rate", "sam3_fn_rate",
                        "real_gt_available", "real_gt_hallucination_rate",
                        "real_gt_precision", "real_gt_recall", "real_gt_f1",
                        "real_gt_tp", "real_gt_fp", "real_gt_fn",
                        "timestep", "gt_available"}}

    All metrics beyond psnr_last are computed on the same (pred_frame, gt_frame)
    pair used for psnr_last. SAM3 detection consistency is subprocess-isolated
    (separate `sam3` conda env — see metrics.compute_sam3_detection_consistency),
    so calling it repeatedly here (once per horizon) is safe and cannot corrupt
    this process's CUDA state the way an in-process detector would.

    The real_gt_* fields use compute_object_presence_consistency() (real nuScenes
    3D-box GT, not SAM3's own self-referential output) and are ONLY populated
    when this horizon's timestep lands exactly on a real annotated nuScenes
    keyframe (real_gt_available=True) — nuScenes GT exists at ~2Hz, denser than
    that is not possible without fabricating GT, so most horizons will have
    real_gt_available=False. This is expected, not a bug.
    """
    from metrics import (
        compute_psnr,
        compute_ssim,
        compute_lpips,
        compute_hallucination_rate,
        compute_sam3_detection_consistency,
        compute_object_presence_consistency,
    )

    def _safe_sam3(pred_frame, gt_frame, h):
        try:
            return compute_sam3_detection_consistency(pred_frame, gt_frame)
        except Exception as e:
            print(f"  [sam3-det] error_prop H{h} FAILED: {e}", flush=True)
            return None

    def _safe_object_presence(pred_frame, gt_boxes, h):
        try:
            return compute_object_presence_consistency(pred_frame, [gt_boxes])
        except Exception as e:
            print(f"  [real-gt-det] error_prop H{h} FAILED: {e}", flush=True)
            return None

    # Load all available raw GT frames
    gt_all, gt_all_relpaths = load_raw_gt_frames(scene_dict, nuscenes_root)  # [N,3,H,W] in [0,1]; list[str]
    n_gt = gt_all.shape[0]

    # align the two sequences: gt_all starts at the start of the drive, the rollout at this clip's first frame
    try:
        gt_offset = gt_all_relpaths.index(scene_dict["frames"][0])
    except ValueError:
        gt_offset = 0
        print("  [error_prop] WARNING: clip start not found among scene frames, "
              "falling back to offset 0", flush=True)
    print(f"  [error_prop] GT frames available: {n_gt}, clip starts at index {gt_offset}")

    nusc = get_nusc(nuscenes_root)

    results = {}
    ep_frames = {}
    pred_all = run_vista_multiround_rollout(
        model, vista_dir, scene_dict, nuscenes_root, n_rounds=max_h
    )
    pred_has_nan = torch.isnan(pred_all).any().item()
    print(f"  [nan-dbg] error_prop native_rollout pred_all isnan={pred_has_nan}", flush=True)

    for h in range(1, max_h + 1):
        # Last predicted frame's absolute timestep after h native rounds.
        t_last = h * (25 - 3) + 2

        gt_idx = gt_offset + t_last
        if gt_idx < n_gt and t_last < pred_all.shape[0]:
            gt_frame = gt_all[gt_idx:gt_idx + 1]
            pred_frame = pred_all[t_last:t_last + 1]
            # keep the frame pair each horizon is scored on
            ep_frames[h] = {"pred": pred_frame.cpu().clone(),
                            "gt": gt_frame.cpu().clone(),
                            "timestep": t_last, "gt_index": gt_idx,
                            "gt_relpath": gt_all_relpaths[gt_idx]}
            _nan = torch.isnan(pred_frame).any().item()

            # There was a per-horizon FVD here, over the 25-frame window ending at t_last. It is
            # gone with the rest of the in-loop FVD, and it is the one piece that cannot be
            # recovered from disk: ep_frames saves the single frame pair each horizon is scored on,
            # not the window the distance was taken on, so those windows would have to be generated
            # again. No loss worth a rerun -- the covariance is 400-dimensional and a shard's clips
            # never filled it.

            sam3_m = _safe_sam3(pred_frame, gt_frame, h) if not _nan else None

            # Real-GT object presence: only if t_last lands on an actual annotated
            # nuScenes keyframe (checked via get_aligned_real_gt on this scene's
            # relpath at index t_last, not assumed).
            real_gt_m = None
            real_gt_available = False
            if not _nan and gt_idx < len(gt_all_relpaths):
                aligned = get_aligned_real_gt(nusc, gt_all_relpaths[gt_idx:gt_idx + 1])
                if 0 in aligned:  # index 0 of this length-1 slice
                    real_gt_available = True
                    real_gt_m = _safe_object_presence(pred_frame, aligned[0], h)

            results[f"H{h}"] = {
                "psnr_last":          compute_psnr(pred_frame, gt_frame) if not _nan else None,
                "ssim":               compute_ssim(pred_frame, gt_frame) if not _nan else None,
                "lpips":              compute_lpips(pred_frame, gt_frame) if not _nan else None,
                "hallucination_rate": compute_hallucination_rate(pred_frame, gt_frame) if not _nan else None,
                "sam3_f1":            sam3_m["f1"]        if sam3_m else None,
                "sam3_precision":     sam3_m["precision"] if sam3_m else None,
                "sam3_recall":        sam3_m["recall"]    if sam3_m else None,
                "sam3_fp_rate":       sam3_m["fp_rate"]   if sam3_m else None,
                "sam3_fn_rate":       sam3_m["fn_rate"]   if sam3_m else None,
                "real_gt_available":          real_gt_available,
                "real_gt_hallucination_rate": real_gt_m["hallucination_rate"] if real_gt_m else None,
                "real_gt_precision":          real_gt_m["precision"] if real_gt_m else None,
                "real_gt_recall":             real_gt_m["recall"] if real_gt_m else None,
                "real_gt_f1":                 real_gt_m["f1"] if real_gt_m else None,
                "real_gt_tp":                 real_gt_m["tp"] if real_gt_m else None,
                "real_gt_fp":                 real_gt_m["fp"] if real_gt_m else None,
                "real_gt_fn":                 real_gt_m["fn"] if real_gt_m else None,
                "timestep": t_last,
                "gt_available": True,
            }
        else:
            results[f"H{h}"] = {
                "psnr_last": None, "ssim": None, "lpips": None, "hallucination_rate": None,
                "sam3_f1": None, "sam3_precision": None, "sam3_recall": None,
                "sam3_fp_rate": None, "sam3_fn_rate": None,
                "real_gt_available": False, "real_gt_hallucination_rate": None,
                "real_gt_precision": None, "real_gt_recall": None, "real_gt_f1": None,
                "real_gt_tp": None, "real_gt_fp": None, "real_gt_fn": None,
                "timestep": t_last, "gt_available": False,
            }

    if frames_out and ep_frames:
        try:
            os.makedirs(os.path.dirname(frames_out), exist_ok=True)
            torch.save(ep_frames, frames_out)
        except Exception as e:
            print(f"  [warn] could not save error-prop frames: {e}", flush=True)

    torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    global _NUSC_VERSION
    _NUSC_VERSION = args.nuscenes_version

    torch.manual_seed(args.seed)

    n_scenes = args.n_scenes or (5 if args.phase == "smoke" else 50)
    pgd_eps = args.pgd_eps / 255.0
    pgd_alpha = args.pgd_alpha / 255.0

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    checkpoint_path = str(out_dir / "checkpoint.jsonl")
    metrics_path = str(out_dir / "metrics_final.json")

    print(f"Phase: {args.phase} | Scenes: {n_scenes} | Output: {out_dir}")
    print(f"PGD: eps={args.pgd_eps}/255, alpha={args.pgd_alpha}/255, steps={args.pgd_steps}")

    completed = load_checkpoint(checkpoint_path)

    print("Loading Vista model...")
    model, sampler = init_vista(args.vista_dir, args.low_vram)

    # the manifest names its dataset; read it before anything nuScenes-only
    manifest_clips = use_manifest(args.clip_manifest) if args.clip_manifest else None
    print(f"Dataset: {_DATASET}")

    all_scenes = []
    if _DATASET == "nuscenes":
        anno_file = os.path.join(args.vista_dir, "annos/nuScenes_val.json")
        with open(anno_file) as f:
            all_scenes = json.load(f)

    # Which drives are we allowed to touch, and what was the weather on each. Both come
    # from the metadata package, so this costs one devkit load and nothing else.
    keep_drives = None
    if _DATASET == "nuscenes" and (args.weather != "any" or args.nuscenes_version != "v1.0-mini"):
        from nuscenes.utils.splits import val as VAL_SCENES
        conditions = drive_conditions(args.nuscenes_root, args.nuscenes_version)
        keep_drives = set()
        off_split = 0
        for prefix, (name, desc) in conditions.items():
            # annos/nuScenes_val.json should already be val-only; verifying it here is
            # what keeps the full metadata package from quietly widening the evaluation
            if name not in VAL_SCENES:
                off_split += 1
                continue
            if args.weather == "any" or classify_weather(desc) == args.weather:
                keep_drives.add(prefix)
        print(f"Weather '{args.weather}': {len(keep_drives)} drives in the official val "
              f"split ({off_split} drives outside it excluded)")

    # Filter to scenes whose frames exist on disk
    available = []
    skipped = 0
    for s in all_scenes:
        if keep_drives is not None and _scene_prefix_from_path(s["frames"][0]) not in keep_drives:
            continue
        first_frame = os.path.join(args.nuscenes_root, s["frames"][0])
        if os.path.exists(first_frame):
            if skipped < args.scene_start:
                skipped += 1
                continue
            available.append(s)
            if not args.spread and len(available) >= n_scenes:
                break
    # --spread: N clips evenly across the filtered list instead of the first N (consecutive clips overlap)
    if args.spread and len(available) > n_scenes:
        step = len(available) // n_scenes
        available = available[::step][:n_scenes]
    scenes = available

    if args.clip_manifest:
        scenes = manifest_clips
        missing = [c for c in scenes
                   if not os.path.exists(os.path.join(args.nuscenes_root, c["frames"][0]))]
        if missing:
            raise RuntimeError(f"{len(missing)} clips in {args.clip_manifest} are not on disk")
        # a manifest shard is a slice of the fixed, ordered clip list
        total = len(scenes)
        if args.scene_start:
            scenes = scenes[args.scene_start:]
        if n_scenes and n_scenes < len(scenes):
            scenes = scenes[:n_scenes]
        drives = len({_scene_prefix_from_path(c["frames"][0]) for c in scenes})
        print(f"Clip manifest {args.clip_manifest}: clips "
              f"{args.scene_start}..{args.scene_start + len(scenes) - 1} of {total}, "
              f"{len(scenes)} clips over {drives} drive(s)")

    if not scenes:
        raise RuntimeError("No matching scenes found — check nuscenes_root path")
    print(f"Found {len(scenes)} scenes with frames on disk")

    # Record which clips this run actually used. A scene id is a position in "clips whose
    # frames are on disk", so it moves whenever more data arrives; writing the paths down
    # is what lets a result still be read after the next download.
    with open(out_dir / "clips_run.json", "w") as f:
        json.dump([{"scene_id": args.scene_start + i,
                    "drive": _scene_prefix_from_path(s["frames"][0]),
                    "frames": s["frames"]}
                   for i, s in enumerate(scenes)], f, indent=1)

    sys.path.insert(0, str(Path(__file__).parent))
    from attack_objectives import pgd_attack
    from metrics import (
        compute_psnr,
        compute_ssim,
        compute_lpips,
        compute_sam3_detection_consistency,
        compute_object_presence_consistency,
    )

    nusc = get_nusc(args.nuscenes_root)

    def _safe_sam3_detection(pred, gt, scene_id, branch):
        """
        Wraps compute_sam3_detection_consistency with error handling: the
        real research signal (clean-vs-adv SAM3 hallucination numbers) should
        not be lost pipeline-wide just because one scene's subprocess call
        fails (e.g. transient GPU contention). Failures are logged and the
        scene's det_* fields stay None, same as the previous disabled state.
        """
        if args.skip_inline_sam3:
            return None
        try:
            m = compute_sam3_detection_consistency(pred, gt)
            print(f"  [sam3-det] scene={scene_id} branch={branch} "
                  f"precision={m['precision']:.3f} recall={m['recall']:.3f} "
                  f"f1={m['f1']:.3f} fp_rate={m['fp_rate']:.3f} fn_rate={m['fn_rate']:.3f}",
                  flush=True)
            return m
        except Exception as e:
            print(f"  [sam3-det] scene={scene_id} branch={branch} FAILED: {e}", flush=True)
            return None

    def _safe_object_presence(pred, scene_dict, scene_id, branch):
        """
        Real-GT object presence consistency (see get_aligned_real_gt /
        compute_object_presence_consistency): restricted to whichever of this
        scene's first-25 rollout frames actually align with a real annotated
        nuScenes keyframe (usually a handful out of 25, not all of them — see
        SAM3_CONTEXT.md Sec 5.1-5.2 / validate_keyframe_alignment_v2.py for why).
        Returns None (not zeros) if this scene/branch has zero aligned frames —
        callers must not treat that as "hallucination_rate=0", it means
        "not measured for this scene".
        """
        if args.skip_inline_sam3:
            return None
        try:
            aligned = get_aligned_real_gt(nusc, scene_dict["frames"][:pred.shape[0]])
            if not aligned:
                print(f"  [real-gt-det] scene={scene_id} branch={branch}: "
                      f"0/{pred.shape[0]} frames align with a real keyframe, skipping", flush=True)
                return None
            idxs = sorted(aligned.keys())
            pred_aligned = pred[idxs]
            gt_boxes_aligned = [aligned[i] for i in idxs]
            m = compute_object_presence_consistency(pred_aligned, gt_boxes_aligned)
            print(f"  [real-gt-det] scene={scene_id} branch={branch} "
                  f"aligned_frames={len(idxs)}/{pred.shape[0]} n_gt_boxes={m['n_gt_boxes']} "
                  f"precision={m['precision']:.3f} recall={m['recall']:.3f} "
                  f"hallucination_rate={m['hallucination_rate']:.3f}", flush=True)
            return m
        except Exception as e:
            print(f"  [real-gt-det] scene={scene_id} branch={branch} FAILED: {e}", flush=True)
            return None

    # No FVD here. It is a distance between two distributions, so it describes a clip set and not
    # a clip, and computing it inside this loop produced one value per shard that could not be
    # pooled -- aggregate_shards.py says as much -- over a 400-dimensional covariance that a
    # shard's worth of clips leaves singular. It is computed once, afterwards, by fvd_from_frame_store.py from
    # the frames this loop already saves, through the function all three studies call.
    all_results = []

    for scene in tqdm(scenes, desc="Scenes"):
        import gc; gc.collect(); torch.cuda.empty_cache()
        # scene_id is global (scene_start added), so seeds do not depend on sharding; GLOBAL_SCENE_ID=0 gives shard-local ids
        _off = args.scene_start if os.environ.get("GLOBAL_SCENE_ID", "1") == "1" else 0
        scene_id = scene.get("token", str(_off + scenes.index(scene)))
        # per-clip sampling seed, shared by the clean and adversarial branches
        import zlib as _zlib
        scene_seed = args.seed + (_zlib.crc32(str(scene_id).encode()) % 1000003)

        # Partial resume: scene may have clean but not adversarial
        record = completed.get(scene_id, {"scene_id": scene_id, "timestamp": time.time()})
        t0 = time.time()
        needs_clean = "clean" not in record and args.eval_mode in ("clean", "both")
        needs_adv   = "adversarial" not in record and args.eval_mode in ("adversarial", "both")

        if not needs_clean and not needs_adv:
            all_results.append(record)
            continue

        # ---------------------------------------------------------------
        # 1. Clean baseline
        # ---------------------------------------------------------------
        # both branches must see the same corrupted pixels, so the seed is the scene's
        cond_corr = (args.corruption, args.corruption_severity, scene_seed) \
            if args.corruption else None

        if needs_clean:
            pred_clean, gt = run_vista_scene(
                model, sampler, args.vista_dir, scene,
                args.nuscenes_root, n_rounds=1, low_vram=args.low_vram,
                sample_seed=scene_seed, corrupt_cond=cond_corr,
                corrupt_gt=args.corrupt_gt,
            )
        else:
            # Load GT from disk for adversarial (need tensor)
            from PIL import Image as _PIL
            from torchvision import transforms as _tv
            _to_t = _tv.Compose([_tv.ToTensor(), _tv.Lambda(lambda x: x * 2.0 - 1.0)])
            frame_paths = [os.path.join(args.nuscenes_root, p) for p in scene["frames"][:25]]
            imgs = []
            for p in frame_paths:
                # centre-crop to 16:9 before resizing, as run_vista_scene's load_img does
                im = _PIL.open(p).convert("RGB")
                ow, oh = im.size
                if ow / oh > 1024 / 576:
                    tw = int(1024 / 576 * oh)
                    im = im.crop(((ow - tw) // 2, 0, (ow - tw) // 2 + tw, oh))
                elif ow / oh < 1024 / 576:
                    th = int(576 / 1024 * ow)
                    im = im.crop((0, (oh - th) // 2, ow, (oh - th) // 2 + th))
                im = im.resize((1024, 576), _PIL.LANCZOS)
                imgs.append(_to_t(im))
            gt = ((torch.stack(imgs) + 1.0) / 2.0).clamp(0, 1)
            if cond_corr is not None and args.corrupt_gt:
                # keep this path consistent with the one above, or an adversarial-only run
                # would silently score against a clean reference
                from corruptions import corrupt_frame
                _s = torch.stack(imgs)
                _c = torch.cat([corrupt_frame(_s[i:i + 1], cond_corr[0], cond_corr[1],
                                              seed=cond_corr[2])
                                for i in range(_s.shape[0])], dim=0)
                gt = ((_c + 1.0) / 2.0).clamp(0, 1)
            pred_clean = None

        # ---------------------------------------------------------------
        # 2. PGD adversarial attack + adversarial inference
        # All GPU inference first, metrics computed after.
        # ---------------------------------------------------------------
        if needs_adv:
            cond_frame_gpu = (gt[:1] * 2.0 - 1.0).cuda()
            # corrupt first, attack second: the camera fault is what the attacker is
            # handed. Same seed as the clean branch, so both start from identical pixels.
            # Under --corrupt_gt the frame arrives corrupted already, since gt is the
            # corrupted reference; corrupting again would apply it twice.
            if cond_corr is not None and not args.corrupt_gt:
                from corruptions import corrupt_frame
                cond_frame_gpu = corrupt_frame(
                    cond_frame_gpu, cond_corr[0], cond_corr[1], seed=cond_corr[2])
            if args.attack_mode == "random":
                # energy-matched to the sign-step attack; see wmtrust/attacks/noise.py
                cond_adv = random_control(cond_frame_gpu, pgd_eps * 2.0, mode="corner")
            else:
                # seed the attack's random start with the clip's seed (GPU backward passes may still differ slightly)
                torch.manual_seed(scene_seed)
                torch.cuda.manual_seed_all(scene_seed)
                cond_adv = pgd_attack(
                    model, cond_frame_gpu,
                    eps=pgd_eps, alpha=pgd_alpha, n_steps=args.pgd_steps,
                    mode={"vae": "vae", "both": "both"}.get(args.attack_mode, "vista"),
                )
            images_adv_cpu = torch.cat([cond_adv[:1].cpu(), (gt[1:] * 2.0 - 1.0)], dim=0)
            # against what the attacker was handed, not against the clean frame: with a
            # corruption applied the latter would report the corruption's size, not eps
            linf = (cond_adv - cond_frame_gpu).abs().max().item() * 255.0 / 2.0

            from visualize_pgd_attack import visualize_pgd_attack
            visualize_pgd_attack(
                cond_frame_gpu[0], cond_adv[0],
                save_path=str(frames_dir / f"{scene_id}_pgd_panel.png"),
            )

            del cond_frame_gpu, cond_adv

            import gc; gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            images_adv_gpu = images_adv_cpu.cuda()
            pred_adv, _ = run_vista_scene(
                model, sampler, args.vista_dir, scene,
                args.nuscenes_root, n_rounds=1, low_vram=args.low_vram,
                images_override=images_adv_gpu,
                sample_seed=scene_seed,   # same diffusion noise as the clean branch
            )
            del images_adv_gpu
            gc.collect()
            torch.cuda.empty_cache()
        else:
            pred_adv = None
            linf = None

        # ---------------------------------------------------------------
        # 2b. Compute metrics after all inference is done.
        # YOLO in-process detection consistency remains intentionally disabled
        # (CUDA-state corruption risk). SAM3 detection consistency runs here
        # via compute_sam3_detection_consistency(), which is subprocess-
        # isolated in the separate `sam3` conda env and cannot touch this
        # process's CUDA context.
        # ---------------------------------------------------------------
        if needs_clean and pred_clean is not None:
            print(f"  [nan-dbg] scene={scene_id} pred_clean isnan={torch.isnan(pred_clean).any().item()} gt isnan={torch.isnan(gt).any().item()}", flush=True)
            _clean_nan = torch.isnan(pred_clean).any().item()
            _clean_sam3 = _safe_sam3_detection(pred_clean, gt, scene_id, "clean") if not _clean_nan else None
            _clean_real_gt = _safe_object_presence(pred_clean, scene, scene_id, "clean") if not _clean_nan else None
            record["clean"] = {
                "psnr": compute_psnr(pred_clean, gt) if not _clean_nan else None,
                "ssim": compute_ssim(pred_clean, gt) if not _clean_nan else None,
                "lpips": compute_lpips(pred_clean, gt) if not _clean_nan else None,
                "det_f1":        _clean_sam3["f1"]        if _clean_sam3 else None,
                "det_precision": _clean_sam3["precision"]  if _clean_sam3 else None,
                "det_recall":    _clean_sam3["recall"]     if _clean_sam3 else None,
                "det_fp_rate":   _clean_sam3["fp_rate"]    if _clean_sam3 else None,
                "det_fn_rate":   _clean_sam3["fn_rate"]    if _clean_sam3 else None,
                "real_gt_hallucination_rate": _clean_real_gt["hallucination_rate"] if _clean_real_gt else None,
                "real_gt_precision":          _clean_real_gt["precision"] if _clean_real_gt else None,
                "real_gt_recall":             _clean_real_gt["recall"] if _clean_real_gt else None,
                "real_gt_f1":                 _clean_real_gt["f1"] if _clean_real_gt else None,
                "real_gt_tp":                 _clean_real_gt["tp"] if _clean_real_gt else None,
                "real_gt_fp":                 _clean_real_gt["fp"] if _clean_real_gt else None,
                "real_gt_fn":                 _clean_real_gt["fn"] if _clean_real_gt else None,
                "real_gt_n_frames_evaluated": _clean_real_gt["n_frames_evaluated"] if _clean_real_gt else 0,
            }
            save_frame_grid(
                pred_clean, gt,
                str(frames_dir / f"{scene_id}_clean.png"),
            )
            save_full_res_frames(
                pred_clean, gt,
                str(frames_dir / f"{scene_id}_clean_fullres.pt"),
            )

        if needs_adv and pred_adv is not None:
            print(f"  [nan-dbg] scene={scene_id} pred_adv isnan={torch.isnan(pred_adv).any().item()} gt isnan={torch.isnan(gt).any().item()}", flush=True)
            _adv_nan = torch.isnan(pred_adv).any().item()
            _adv_sam3 = _safe_sam3_detection(pred_adv, gt, scene_id, "adversarial") if not _adv_nan else None
            _adv_real_gt = _safe_object_presence(pred_adv, scene, scene_id, "adversarial") if not _adv_nan else None
            record["adversarial"] = {
                "psnr": compute_psnr(pred_adv, gt) if not _adv_nan else None,
                "ssim": compute_ssim(pred_adv, gt) if not _adv_nan else None,
                "lpips": compute_lpips(pred_adv, gt) if not _adv_nan else None,
                "det_f1":        _adv_sam3["f1"]        if _adv_sam3 else None,
                "det_precision": _adv_sam3["precision"]  if _adv_sam3 else None,
                "det_recall":    _adv_sam3["recall"]     if _adv_sam3 else None,
                "det_fp_rate":   _adv_sam3["fp_rate"]    if _adv_sam3 else None,
                "det_fn_rate":   _adv_sam3["fn_rate"]    if _adv_sam3 else None,
                "real_gt_hallucination_rate": _adv_real_gt["hallucination_rate"] if _adv_real_gt else None,
                "real_gt_precision":          _adv_real_gt["precision"] if _adv_real_gt else None,
                "real_gt_recall":             _adv_real_gt["recall"] if _adv_real_gt else None,
                "real_gt_f1":                 _adv_real_gt["f1"] if _adv_real_gt else None,
                "real_gt_tp":                 _adv_real_gt["tp"] if _adv_real_gt else None,
                "real_gt_fp":                 _adv_real_gt["fp"] if _adv_real_gt else None,
                "real_gt_fn":                 _adv_real_gt["fn"] if _adv_real_gt else None,
                "real_gt_n_frames_evaluated": _adv_real_gt["n_frames_evaluated"] if _adv_real_gt else 0,
                "linf_perturbation_255": linf,
            }
            save_frame_grid(
                pred_adv, gt,
                str(frames_dir / f"{scene_id}_adv.png"),
            )
            save_full_res_frames(
                pred_adv, gt,
                str(frames_dir / f"{scene_id}_adv_fullres.pt"),
            )

        # ---------------------------------------------------------------
        # 3. Proper closed-loop error propagation
        # ---------------------------------------------------------------
        if "error_propagation" not in record and not args.skip_error_prop:
            record["error_propagation"] = run_error_propagation(
                model, sampler, args.vista_dir, scene,
                args.nuscenes_root, args.max_horizon,
                frames_out=os.path.join(args.output, "frames",
                                        f"{scene_id}_errprop.pt"),
            )

        record["elapsed_sec"] = time.time() - t0
        save_checkpoint(checkpoint_path, record)
        all_results.append(record)
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------
    # Aggregate and print final metrics
    # ---------------------------------------------------------------
    def mean(key_path):
        vals = []
        for r in all_results:
            obj = r
            for k in key_path:
                obj = obj.get(k, {})
            if isinstance(obj, float):
                vals.append(obj)
        return round(float(sum(vals) / len(vals)), 4) if vals else None

    def pooled_real_gt(branch):
        """
        Micro-aggregated (summed TP/FP/FN across all scenes, not mean-of-rates)
        real-GT object presence stats for a branch ("clean"/"adversarial") —
        matches sam3_test.py's own convention (more stable than averaging
        per-scene rates when some scenes have very few aligned GT boxes).
        Only scenes with real_gt_n_frames_evaluated > 0 contribute.
        """
        tp = fp = fn = 0
        n_scenes_with_gt = 0
        for r in all_results:
            b = r.get(branch, {})
            if b.get("real_gt_n_frames_evaluated", 0) > 0 and b.get("real_gt_tp") is not None:
                tp += b["real_gt_tp"]
                fp += b["real_gt_fp"]
                fn += b["real_gt_fn"]
                n_scenes_with_gt += 1
        if n_scenes_with_gt == 0:
            return {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None,
                    "f1": None, "hallucination_rate": None, "n_scenes_with_real_gt": 0}
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "hallucination_rate": round(fp / (tp + fp + 1e-9), 4),
            "n_scenes_with_real_gt": n_scenes_with_gt,
        }

    summary = {
        "n_scenes": len(all_results),
        "phase": args.phase,
        "pgd_eps_255": args.pgd_eps,
        "clean": {
            "psnr":         mean(["clean", "psnr"]),
            "ssim":         mean(["clean", "ssim"]),
            "lpips":        mean(["clean", "lpips"]),
            "det_f1":       mean(["clean", "det_f1"]),
            "det_precision": mean(["clean", "det_precision"]),
            "det_recall":   mean(["clean", "det_recall"]),
            "det_fp_rate":  mean(["clean", "det_fp_rate"]),
            "det_fn_rate":  mean(["clean", "det_fn_rate"]),
            "real_gt_object_presence": pooled_real_gt("clean"),
        },
        "adversarial": {
            "psnr":         mean(["adversarial", "psnr"]),
            "ssim":         mean(["adversarial", "ssim"]),
            "lpips":        mean(["adversarial", "lpips"]),
            "det_f1":       mean(["adversarial", "det_f1"]),
            "det_precision": mean(["adversarial", "det_precision"]),
            "det_recall":   mean(["adversarial", "det_recall"]),
            "det_fp_rate":  mean(["adversarial", "det_fp_rate"]),
            "det_fn_rate":  mean(["adversarial", "det_fn_rate"]),
            "real_gt_object_presence": pooled_real_gt("adversarial"),
        },
    }

    _clean_hr = summary["clean"]["real_gt_object_presence"]["hallucination_rate"]
    _adv_hr = summary["adversarial"]["real_gt_object_presence"]["hallucination_rate"]
    summary["real_gt_hallucination_rate_delta"] = (
        round(_adv_hr - _clean_hr, 4) if (_clean_hr is not None and _adv_hr is not None) else None
    )

    if any("error_propagation" in r for r in all_results):
        ep = {}
        _ep_metric_keys = ["psnr_last", "ssim", "lpips", "hallucination_rate",
                            "sam3_f1", "sam3_precision", "sam3_recall",
                            "sam3_fp_rate", "sam3_fn_rate"]

        def _ep_mean(key, metric):
            vals = [r["error_propagation"][key][metric]
                    for r in all_results
                    if "error_propagation" in r
                    and key in r["error_propagation"]
                    and r["error_propagation"][key].get("gt_available")
                    and r["error_propagation"][key].get(metric) is not None]
            return round(float(sum(vals) / len(vals)), 4) if vals else None, len(vals)

        def _ep_pooled_real_gt(key):
            """Micro-aggregated real-GT object presence across scenes at horizon `key`
            (only scenes where real_gt_available=True at that horizon contribute)."""
            tp = fp = fn = 0
            n = 0
            for r in all_results:
                if "error_propagation" not in r or key not in r["error_propagation"]:
                    continue
                e = r["error_propagation"][key]
                if e.get("real_gt_available") and e.get("real_gt_tp") is not None:
                    tp += e["real_gt_tp"]; fp += e["real_gt_fp"]; fn += e["real_gt_fn"]
                    n += 1
            if n == 0:
                return {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None,
                        "f1": None, "hallucination_rate": None, "n_scenes_with_real_gt": 0}
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2 * precision * recall / (precision + recall + 1e-9)
            return {"tp": tp, "fp": fp, "fn": fn,
                    "precision": round(precision, 4), "recall": round(recall, 4),
                    "f1": round(f1, 4), "hallucination_rate": round(fp / (tp + fp + 1e-9), 4),
                    "n_scenes_with_real_gt": n}

        for h in range(1, args.max_horizon + 1):
            key = f"H{h}"
            n_with_gt = 0
            # Vista's multi-round sampler overlaps three latent frames, so horizons fall at h * 22 + 2
            ep_entry = {"timestep": h * (25 - 3) + 2}
            for metric in _ep_metric_keys:
                mval, n = _ep_mean(key, metric)
                ep_entry[metric] = mval
                n_with_gt = max(n_with_gt, n)
            ep_entry["n_with_gt"] = n_with_gt
            ep_entry["real_gt_object_presence"] = _ep_pooled_real_gt(key)
            ep[key] = ep_entry
        summary["error_propagation"] = ep

    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Results saved to {metrics_path} ===")
    print(json.dumps(summary, indent=2))

    # Pretty comparison table
    c = summary["clean"]
    a = summary["adversarial"]
    print("\n┌─────────────────┬────────────┬────────────┬──────────────┐")
    print("│ Metric          │   Clean    │  Adv(PGD)  │    Delta     │")
    print("├─────────────────┼────────────┼────────────┼──────────────┤")
    for key, label in [("psnr","PSNR (dB↑)"),("ssim","SSIM (↑)"),("lpips","LPIPS (↓)"),
                       ("det_f1","Det F1 (↑)"),("det_fp_rate","Det FP (↓)"),("det_fn_rate","Det FN (↓)")]:
        cv, av = c[key], a[key]
        delta = av - cv if cv is not None and av is not None else None
        cv_s = f"{cv:>10.4f}" if cv is not None else "       N/A"
        av_s = f"{av:>10.4f}" if av is not None else "       N/A"
        d_s  = f"{delta:>+10.4f}" if delta is not None else "       N/A"
        print(f"│ {label:<15} │ {cv_s} │ {av_s} │ {d_s}  │")
    print("└─────────────────┴────────────┴────────────┴──────────────┘")
    print(f"\nFrame grids saved to: {frames_dir}/")


if __name__ == "__main__":
    main()
