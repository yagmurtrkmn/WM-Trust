"""Driving table cells pooled from the per-clip files: the Input PSNR column, the random noise + denoising
rows, and the Waymo FVD and MR columns.

Waymo cells use daylight clips only: clips whose manifest condition is "day". The nuScenes files hold
daylight clips only.

  python pool_input_psnr_noise_rows.py
"""
import glob
import json

from wmtrust import paths

RES = paths.get("OUT_ROOT", "results")
NUSC = paths.get("OUT_ROOT", "nusc_results")
WAYMO = paths.get("OUT_ROOT", "waymo_results")
WAYMO_MANIFEST = paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json")

ATTACKS = ("noise", "clip", "vae", "both")
# Waymo rows: table label -> (FVD file, motion file pattern, arm in that motion file)
WAYMO_ROWS = [
    ("clean", "fvd24_clean", "motion_wall_frames_full.json", "clean"),
    ("random noise", "fvd24_noise", "motion_noise_full.json", "noise_control"),
    ("PGD CLIP", "fvd24_clip_attacked", "motion_wall_atk_frames_full.json", "clip_attacked"),
    ("PGD VAE", "fvd24_vae_attacked", "motion_wall_atk_frames_full.json", "vae_attacked"),
    ("PGD both", "fvd24_both_attacked", "motion_wall_frames_full.json", "both_attacked"),
    ("clean + den", "fvd24_both_clean_N_1_sigma_0_1_denoiser", "motion_wall_frames_full.json",
     "both_clean_N_1_sigma_0_1_denoiser"),
    ("random noise + den", "fvd24_noise_def_denoiser", "motion_noisedef_s*.json", "noise_control_N_1_sigma_0_1_denoiser"),
    ("PGD CLIP + den", "fvd24_clip_def_denoiser", "motion_dcv_s*.json",
     "clip_attack_both_defence_attacked_N_1_sigma_0_1_denoiser"),
    ("PGD VAE + den", "fvd24_vae_def_denoiser", "motion_dcv_s*.json",
     "vae_attack_both_defence_attacked_N_1_sigma_0_1_denoiser"),
    ("PGD both + den", "fvd24_both_attacked_N_1_sigma_0_1_denoiser", "motion_wall_frames_full.json",
     "both_attacked_N_1_sigma_0_1_denoiser"),
]


def clips(pattern):
    """Per-clip records of all shards matching `pattern`, each clip counted once."""
    seen = {}
    for f in sorted(glob.glob(str(pattern))):
        for c in json.load(open(f))["clips"]:
            seen.setdefault(c["idx"], c)
    return seen


def waymo_daylight(seen):
    m = json.load(open(WAYMO_MANIFEST))
    m = m if isinstance(m, list) else m["clips"]
    return {i: c for i, c in seen.items() if m[i].get("condition") == "day"}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main():
    print("== Input PSNR (dB), perturbed conditioning frame against the clean one")
    for ds, pick in (("nuscenes", lambda s: s), ("waymo", waymo_daylight)):
        ip = pick(clips(RES / f"ipsnr_{'nusc' if ds == 'nuscenes' else ds}_s*.json"))
        print(f"  {ds:9s} {len(ip):5d} clips  " + "  ".join(f"{a} {mean(c[a] for c in ip.values()):.3f}" for a in ATTACKS))

    print("== Random noise + denoising rows")
    for ds, files, pick in (("nuscenes", NUSC / "nnzd_clear_s*.json", lambda s: s),
                            ("waymo", WAYMO / "noisedef_s*.json", waymo_daylight)):
        z = pick(clips(files))
        recall = 100 * sum(c["hit"] for c in z.values()) / sum(c["gt"] for c in z.values())
        print(f"  {ds:9s} {len(z):5d} clips  recall {recall:.3f}  input PSNR {mean(c['input_psnr'] for c in z.values()):.3f}")

    print("== Waymo FVD (24 predicted frames, I3D) and MR (ratio of sums), daylight clips")
    for label, fvd_file, motion, arm in WAYMO_ROWS:
        r = json.load(open(RES / f"{fvd_file}.json"))
        v = [c["v"] for c in waymo_daylight(clips(RES / motion)).values()]
        mr = sum(x[arm]["motion"] for x in v) / sum(x["real"]["motion"] for x in v)
        print(f"  {label:20s} FVD {r['fvd']['fvd_i3d']:7.1f} (n {r['n_clips']}, {r.get('condition')})  MR {mr:.4f} (n {len(v)})")


if __name__ == "__main__":
    main()
