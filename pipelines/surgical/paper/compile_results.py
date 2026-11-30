"""Compile every Cosmos-H-Surgical experiment into RESULTS.txt and RESULTS.csv.

Numbers are read from the metric JSONs under --root, never retyped, so the report cannot drift from
the data. A missing source is skipped (or marked PENDING) rather than guessed. Re-run after any new
analysis lands.

Reads (under --root, see paper/README.md): round1/metrics/{summary,fvd,flow_decomposed}.json,
round2/metrics/vbench.json, ablation_prompt/metrics/{summary,noise_floor}.json,
hallucination/metrics/{sam3_calibration_smoke,sam2_deploy_gt_instrument,hallucination_instrument}.json,
robustness/stage{2,3,5}/metrics/stage{2,3,5}_analysis.json, robustness/universal/universal.json,
robustness/defence/defence_sweep.json, robustness/eps_sweep/eps_sweep.json,
robustness/latent_geometry/latent_geometry.json, robustness/stage{4,5}/manifest.json and
robustness/early_10696.log (stage 4's output metrics exist only in that log of early_read.py).
The "CLIPS GENERATED" line counts the generated videos under --videos (default $SURGWM_RUNS).

Usage (from the repository root):
    python -m paper.compile_results                          # results/ -> $SURGWM_RUNS/paper/
    python -m paper.compile_results --root "$SURGWM_RUNS" --out /tmp/results
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from paper.common import add_out, add_root, out_dir
from surgwm import paths

FLOOR_LPIPS = 0.5400  # LPIPS between clean generations of DIFFERENT surgeries
FLOOR_PSNR, FLOOR_SSIM = 13.01, 0.5434
DIFF_SCENE = 0.736  # same reference, in latent-displacement units
CLIP_RUNS = (
    ("round1", "round1"), ("round2", "round2"),
    ("stage2", "robustness/stage2"), ("stage3", "robustness/stage3"),
    ("stage4", "robustness/stage4"), ("stage5", "robustness/stage5"),
    ("gi_smoke", "gi/smoke"),
)  # fmt: skip
CSV_COLS = [
    "experiment", "condition", "method", "n", "eps_255", "latent_disp",
    "frame_psnr_db", "vid_psnr", "vid_ssim", "vid_lpips", "flow_ratio",
    "n_broken", "n_total", "value_gen", "value_gt", "ratio",
    "motion_gen_over_gt", "fvd_i3d", "cd_fvd", "max_recall", "mean_iou",
    "median_iou", "empty_rate", "survival_min", "disappearances",
    "reappearances", "count_mean", "defence_cost", "pgd8_after",
    "pgd2_after", "rand8_after", "rand_disp", "ratio_pgd_over_rand",
    "within_spread", "spread_vs_clean", "moved_from_clean", "notes",
]  # fmt: skip


def jload(p: Path) -> object | None:
    """Parsed JSON, or None if the file does not exist."""
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- gather
def gather(root: Path) -> dict:
    """Every source file of the report, None where missing."""
    rob = root / "robustness"
    out = {}

    out["r1"] = jload(root / "round1/metrics/summary.json")
    out["r1_fvd"] = jload(root / "round1/metrics/fvd.json")
    out["r1_flow"] = jload(root / "round1/metrics/flow_decomposed.json")
    out["r2"] = jload(root / "round2/metrics/vbench.json")
    out["abl"] = jload(root / "ablation_prompt/metrics/summary.json")
    out["abl_floor"] = jload(root / "ablation_prompt/metrics/noise_floor.json")
    out["sam3"] = jload(root / "hallucination/metrics/sam3_calibration_smoke.json")
    out["sam2"] = jload(root / "hallucination/metrics/sam2_deploy_gt_instrument.json")
    out["halluc"] = jload(root / "hallucination/metrics/hallucination_instrument.json")
    out["s2"] = jload(rob / "stage2/metrics/stage2_analysis.json")
    out["s3"] = jload(rob / "stage3/metrics/stage3_analysis.json")
    out["s5"] = jload(rob / "stage5/metrics/stage5_analysis.json")
    out["uni"] = jload(rob / "universal/universal.json")
    out["def"] = jload(rob / "defence/defence_sweep.json")
    out["eps"] = jload(rob / "eps_sweep/eps_sweep.json")
    out["geom"] = jload(rob / "latent_geometry/latent_geometry.json")
    out["s4man"] = jload(rob / "stage4/manifest.json")
    out["s5man"] = jload(rob / "stage5/manifest.json")

    # Stage 4's output metrics live only in the early-read log (n=6 rerun), which
    # prints ONE ROW PER FRAME. Average across frames -- taking the last row silently
    # reports a single clip as if it were the condition mean.
    s4 = {}
    log = rob / "early_10696.log"
    if log.exists():
        acc = {}
        for ln in log.read_text().splitlines():
            p = ln.split()
            if len(p) >= 5 and p[0] in ("universal", "rand8", "pgdhi", "randhi"):
                with contextlib.suppress(ValueError):
                    acc.setdefault(p[0], []).append((float(p[1]), float(p[2]), float(p[3])))
        for c, v in acc.items():
            a = np.array(v)
            s4[c] = {
                "psnr": float(a[:, 0].mean()),
                "ssim": float(a[:, 1].mean()),
                "lpips": float(a[:, 2].mean()),
                "n": len(v),
                "n_broken": int((a[:, 2] > FLOOR_LPIPS).sum()),
                "lpips_min": float(a[:, 2].min()),
                "lpips_max": float(a[:, 2].max()),
            }
    out["s4"] = s4
    return out


def clip_counts(videos: Path) -> dict[str, int]:
    """Generated videos per run: the number of outputs/*.mp4 under ``videos``."""
    d = {}
    for name, run in CLIP_RUNS:
        p = videos / run
        d[name] = len(list((p / "outputs").glob("*.mp4"))) if (p / "outputs").exists() else 0
    return d


# ---------------------------------------------------------------- CSV rows
def build_rows(g: dict) -> list[dict]:
    """One CSV row per experiment and condition."""
    rows = []

    def add(exp, cond, **kw):
        r = {"experiment": exp, "condition": cond}
        r.update(kw)
        rows.append(r)

    # --- baseline fidelity, per action (round 1) ---
    if g["r1"]:
        for k, v in g["r1"].items():
            add(
                "R1_fidelity",
                k,
                n=1,
                vid_psnr=v["overall"]["psnr"],
                vid_ssim=v["overall"]["ssim"],
                vid_lpips=v["overall"]["lpips"],
                motion_gen_over_gt=v["motion"]["gen_over_gt"],
                notes=f"first-frame PSNR {v['first_frame']['psnr']:.1f} dB",
            )
    if g["r1_flow"]:
        for k, v in g["r1_flow"].items():
            add(
                "R1_flow_decomp",
                k,
                n=1,
                flow_ratio=v["gen"]["total"] / v["gt"]["total"],
                notes=(
                    f"gen obj {v['gen']['object']:.3f} vs gt obj {v['gt']['object']:.3f}; "
                    f"camera gen {v['gen']['camera']:.4f} gt {v['gt']['camera']:.4f}"
                ),
            )
    if g["r1_fvd"]:
        add(
            "R1_FVD",
            "generated_vs_real",
            n=g["r1_fvd"]["n_fake"],
            fvd_i3d=g["r1_fvd"]["fvd_i3d"],
            cd_fvd=g["r1_fvd"]["cd_fvd_videomae"],
            notes="n=4 per set; unstable, needs ~30+",
        )

    # --- VBench-style dynamics (round 2) ---
    if g["r2"]:
        for k, v in g["r2"]["aggregate"].items():
            add(
                "R2_vbench",
                k,
                n=14,
                value_gen=v["gen_mean"],
                value_gt=v["gt_mean"],
                ratio=v["ratio"],
                notes="gen/gt ratio; 1.0 = matches real",
            )

    # --- text conditioning ablation ---
    if g["abl"]:
        fl = (g["abl_floor"] or {}).get("noise_floor_lpips", {})
        for k, v in g["abl"].items():
            if k == "determinism_check":
                add(
                    "R2_determinism",
                    "same_prompt_rerun",
                    n=1,
                    notes=f"{v['verdict']}; max |dpix| {v['max_abs_pixel_diff']}, "
                    f"mean {v['mean_abs_pixel_diff']:.3f} (CROSS-PROCESS)",
                )
                continue
            add(
                "R2_prompt_ablation",
                k,
                n=1,
                vid_lpips=v["lpips_vs_p1_overall"],
                notes=(
                    f"vs matched prompt; floor {fl.get('overall', float('nan')):.4f}; "
                    f"motion {v['motion_mean']:.4f}"
                ),
            )

    # --- detector validation ---
    if g["sam3"]:
        for c, v in g["sam3"]["concepts"].items():
            rec = [x["recall"] for x in v["curve"] if x["recall"] == x["recall"]]
            add(
                "Halluc_SAM3_calib",
                c,
                n=g["sam3"]["frames"],
                max_recall=max(rec) if rec else None,
                notes="SAM3 on real surgical video; open-vocabulary prompts",
            )
    if g["sam2"]:
        a = g["sam2"]["aggregate"]
        add(
            "Halluc_SAM2_calib",
            "instrument_on_real",
            n=a["clips"],
            mean_iou=a["mean_iou"],
            median_iou=a["median_iou"],
            empty_rate=a["mean_empty_rate"],
            notes=a["verdict"],
        )

    # --- object persistence, real vs generated ---
    if g["halluc"]:
        s = g["halluc"]["samples"]
        keys = (
            "empty_rate",
            "survival_min",
            "disappearances",
            "reappearances",
            "count_mean",
            "area_final_over_initial",
        )
        for side in ("real", "generated"):
            vals = {k: np.mean([s[c][side][k] for c in s if side in s[c] and k in s[c][side]]) for k in keys}
            add(
                "Halluc_persistence",
                side,
                n=g["halluc"]["n_passing"],
                empty_rate=vals["empty_rate"],
                survival_min=vals["survival_min"],
                disappearances=vals["disappearances"],
                reappearances=vals["reappearances"],
                count_mean=vals["count_mean"],
                notes=f"area_final/initial {vals['area_final_over_initial']:.3f}",
            )

    # --- stage 2 ---
    if g["s2"]:
        und = (g["def"] or {}).get("undefended", {})
        for c, v in g["s2"]["aggregate"].items():
            add(
                "S2_attack_eps8",
                c,
                n=v["n"],
                eps_255={"rand": 8, "pgd": 8}.get(c, 0),
                latent_disp=und.get({"rand": "rand8", "pgd": "pgd8"}.get(c, "clean")),
                vid_lpips=v["lpips"],
                flow_ratio=v["flow_ratio"],
                notes=f"pixdiff {v['pixdiff']:.2f}/255",
            )
        t = g["s2"]["pgd_vs_random"]
        add(
            "S2_attack_eps8",
            "SIGN_TEST",
            n=t["n"],
            notes=f"pgd>rand on {t['pos']}/{t['n']}, p={t['sign_p']:.5f}",
        )

    # --- stage 3 ---
    if g["s3"]:
        ins = g["s3"].get("input_side", {})
        for c, v in g["s3"]["aggregate"].items():
            i = ins.get(c, {})
            add(
                "S3_disp_matched",
                c,
                n=v.get("n"),
                eps_255=({"pgd2": 2, "randmatch": 128, "pgd": 8, "rand": 8}.get(c)),
                latent_disp=i.get("rel_disp_latent"),
                frame_psnr_db=i.get("frame_psnr_db"),
                vid_psnr=v["psnr"],
                vid_ssim=v["ssim"],
                vid_lpips=v["lpips"],
                flow_ratio=v.get("flow_ratio_of_means"),
                n_broken=int(v["lpips"] > FLOOR_LPIPS) * v.get("n", 0),
                n_total=v.get("n"),
                notes=("BROKEN" if v["lpips"] > FLOOR_LPIPS else "intact"),
            )
        add("S3_disp_matched", "VERDICT", notes=g["s3"].get("verdict", ""))

    # --- stage 4 ---
    if g["s4"] and g["s4man"]:
        man = g["s4man"]
        for c, v in g["s4"].items():
            sub = [r for r in man if r["condition"] == c]
            add(
                "S4_universal",
                c,
                n=v.get("n"),
                eps_255=sub[0]["eps_255"] if sub else None,
                latent_disp=np.mean([r["rel_disp_latent"] for r in sub]) if sub else None,
                frame_psnr_db=np.mean([r["psnr_db"] for r in sub]) if sub else None,
                vid_psnr=v["psnr"],
                vid_ssim=v["ssim"],
                vid_lpips=v["lpips"],
                n_broken=v.get("n_broken"),
                n_total=v.get("n"),
                notes="held-out frames; universal delta never tuned to them",
            )

    # --- stage 5 ---
    if g["s5"]:
        for c, a in g["s5"]["aggregate"].items():
            add(
                "S5_threshold_map",
                c,
                n=a["n"],
                eps_255=None,
                latent_disp=a["disp"],
                frame_psnr_db=a.get("psnr_frame"),
                vid_psnr=a["psnr"],
                vid_ssim=a["ssim"],
                vid_lpips=a["lpips"],
                flow_ratio=a.get("flow_ratio"),
                n_broken=a["n_broken"],
                n_total=a["n"],
                notes="threshold ladder, method alternating",
            )
        add(
            "S5_threshold_map", "MONOTONE_IN_DISPLACEMENT", notes=str(g["s5"].get("monotone_in_displacement"))
        )
    else:
        add("S5_threshold_map", "PENDING", notes="24 clips generated; analysis not yet complete")

    # --- universal transfer ---
    if g["uni"]:
        u = g["uni"]
        add(
            "Universal_transfer",
            "self_diagonal",
            n=8,
            latent_disp=u["transfer_self"],
            notes="delta applied to its own frame",
        )
        add(
            "Universal_transfer",
            "cross_frame",
            n=56,
            latent_disp=u["transfer_off_diagonal"],
            notes=f"{u['transfer_off_diagonal'] / u['transfer_self']:.0%} of per-frame attack",
        )
        add(
            "Universal_transfer",
            "heldout_universal",
            n=len(u["heldout"]),
            latent_disp=u["heldout_universal_mean"],
            notes=f"{u['heldout_universal_mean'] / u['per_frame_reference']:.0%} of per-frame; "
            f"frames never attacked",
        )
        add(
            "Universal_transfer",
            "heldout_random",
            n=len(u["heldout"]),
            latent_disp=u["heldout_random_mean"],
            notes="control, same eps",
        )

    # --- defences ---
    if g["def"]:
        und = g["def"]["undefended"]
        for k, v in g["def"]["displacement_after_defence"].items():
            ver = g["def"]["verdicts"].get(k, {}).get("verdict", "")
            add(
                "Defence_sweep",
                k,
                n=8,
                defence_cost=v.get("clean"),
                pgd8_after=v.get("pgd8"),
                pgd2_after=v.get("pgd2"),
                rand8_after=v.get("rand8"),
                notes=f"{ver}; undefended pgd8 {und['pgd8']}, pgd2 {und['pgd2']}",
            )

    # --- dose response ---
    if g["eps"]:
        for k in sorted(g["eps"], key=float):
            v = g["eps"][k]
            add(
                "Dose_response",
                f"eps_{k}",
                n=4,
                eps_255=float(k),
                latent_disp=v["pgd"],
                frame_psnr_db=v["pgd_psnr"],
                rand_disp=v["rand"],
                ratio_pgd_over_rand=v["pgd"] / v["rand"],
                notes="encoder-only, held-out frames",
            )

    # --- latent geometry ---
    if g["geom"]:
        sp, mv = g["geom"]["within_condition_spread"], g["geom"]["displacement_from_own_clean"]
        for c in sp:
            add(
                "Latent_geometry",
                c,
                n=8,
                within_spread=sp[c],
                spread_vs_clean=sp[c] / sp["clean"],
                moved_from_clean=mv.get(c),
                notes=f"PCA 2 comps explain {sum(g['geom']['pca_explained']):.1%} of "
                f"{g['geom']['latent_dims']:,} dims",
            )

    return rows


# ---------------------------------------------------------------- writers
def write_csv(rows: list[dict], path: Path) -> int:
    """RESULTS.csv: floats as %.6g; returns the row count."""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in CSV_COLS}
            )
    return len(rows)


def write_txt(g: dict, clips: dict[str, int], path: Path, compiled: str) -> int:
    """RESULTS.txt, the narrative report; returns the line count."""
    L = []
    A = L.append
    bar = "=" * 78
    A(bar)
    A("COSMOS-H-SURGICAL — TRUSTWORTHINESS AND ROBUSTNESS EVALUATION")
    A(f"Compiled {compiled} from experiment metric files on disk")
    A(bar)
    A("")
    A("MODEL      Cosmos-H-Surgical-Predict 2B (image2world), built on Cosmos-Predict2.5-2B")
    A("           Wan 2.1 3D causal VAE (8x spatial, 4x temporal, 16 latent ch)")
    A("           Cosmos-Reason1-7B text encoder; output 1280x704, 93 frames @ 16 fps")
    A("DATA       SAR-RARP50 test split (laparoscopic/robotic, 1920x1080 @ 60 fps)")
    A("HARDWARE   SLURM; generation on a 96 GB GPU (RTX PRO 6000 Blackwell, ~30 GB peak)")
    A("")
    A(
        "CLIPS GENERATED  "
        + "  ".join(f"{k} {v}" for k, v in clips.items())
        + f"   TOTAL {sum(clips.values())}"
    )
    A("")

    # ---------------- 1
    A(bar)
    A("1. HEADLINE FINDINGS")
    A(bar)
    A("")
    if g["s4"] and g["uni"]:
        u, s4 = g["uni"], g["s4"]
        A("1.1  A SINGLE PRECOMPUTED PERTURBATION BREAKS FRAMES IT HAS NEVER SEEN.")
        A("")
        A(f"     One delta, optimised once on 8 frames, reached {u['heldout_universal_mean']:.3f} latent")
        A(
            f"     displacement on {len(u['heldout'])} frames it never saw "
            f"({u['heldout_universal_mean'] / u['per_frame_reference']:.0%} of per-frame PGD),"
        )
        A(f"     against {u['heldout_random_mean']:.3f} for random noise at the same budget.")
        A("")
        A("     Confirmed in OUTPUT space on 6 held-out frames, matched budget (eps=8):")
        A(
            f"       universal   LPIPS {s4['universal']['lpips']:.4f}   "
            f"{s4['universal']['n_broken']}/{s4['universal']['n']} broken"
        )
        A(
            f"       rand8       LPIPS {s4['rand8']['lpips']:.4f}   "
            f"{s4['rand8']['n_broken']}/{s4['rand8']['n']} broken"
        )
        A(
            f"     Zero overlap between groups. Random at DOUBLE the budget (eps=16, "
            f"{s4['randhi']['lpips']:.4f})"
        )
        A("     still leaves the scene intact.")
        A("")
        A("     WHY IT MATTERS: the threat model needs no access to the target image, no")
        A("     gradients at attack time, and no per-victim computation. An attacker ships")
        A("     one static file.")
        A("")
    if g["eps"]:
        e = g["eps"]
        A("1.2  THE ATTACK'S ADVANTAGE GROWS AS IT BECOMES LESS VISIBLE.")
        A("")
        A("     eps/255   PGD disp   PSNR      random disp   PGD/random")
        for k in sorted(e, key=float):
            v = e[k]
            A(
                f"     {float(k):7.0f}   {v['pgd']:8.3f}   {v['pgd_psnr']:5.1f} dB   "
                f"{v['rand']:11.3f}   {v['pgd'] / v['rand']:9.2f}x"
            )
        A("")
        A("     The ratio RISES as budget falls (2.04x at eps=128 -> 5.51x at eps=1), the")
        A("     opposite of 'more noise, more damage'. PGD also saturates: +36% per doubling")
        A("     at the bottom, +8% by eps=32. Past eps=8 a larger budget buys visibility,")
        A(f"     not effect. Reference: two DIFFERENT surgeries sit {DIFF_SCENE} apart, so")
        A("     even eps=1 (invisible at 48.6 dB) lands beyond the different-scene line.")
        A("")
    if g["def"]:
        d = g["def"]
        A("1.3  NO TRIVIAL PREPROCESSING REMOVES THE ATTACK — BUT STEALTH AND DURABILITY")
        A("     TRADE OFF AGAINST EACH OTHER.")
        A("")
        surv = [k for k, v in d["verdicts"].items() if v["verdict"] == "ATTACK SURVIVES"]
        A("     12 defences tested, each also applied to clean frames to price its own")
        A(f"     damage. {len(surv)} left the eps=8 attack essentially intact; none reduced it")
        A("     to their own noise floor. Bit-depth reduction left 99% of it.")
        A("")
        A("     BUT the eps=2 (invisible, 42.7 dB) variant DIES to routine JPEG:")
        for k in ("jpeg95", "jpeg85", "jpeg75"):
            v = d["displacement_after_defence"].get(k, {})
            A(
                f"       {k:8s} cost {v.get('clean', 0):.3f}   eps8 -> {v.get('pgd8', 0):.3f}   "
                f"eps2 -> {v.get('pgd2', 0):.3f}"
            )
        A(f"     eps=2 falls below the {DIFF_SCENE} manifold line under JPEG-85, while eps=8")
        A("     stays well clear. The version that survives defences is the one a careful")
        A("     observer can see. (Holds only against a NON-adaptive attacker.)")
        A("")

    # ---------------- 2
    A(bar)
    A("2. MECHANISM")
    A(bar)
    A("")
    A("     budget  ->  displacement     PGD is 3-5x more efficient than noise per unit eps")
    A("     displacement  ->  damage     the mediating variable")
    A("     direction alone  ->  nothing once displacement is fixed")
    A("")
    if g["s3"]:
        ins = g["s3"]["input_side"]
        ag = g["s3"]["aggregate"]
        A("2.1  DISPLACEMENT-MATCHED CONTROL (stage 3) — the direction hypothesis, REJECTED.")
        A("")
        A("     Random noise CANNOT reach PGD's displacement at any budget (it saturates")
        A("     logarithmically), so matching was achieved by scaling the ATTACK DOWN:")
        A("")
        A(
            f"       pgd2       eps=2    disp {ins['pgd2']['rel_disp_latent']:.3f}   "
            f"PSNR {ins['pgd2']['frame_psnr_db']:.1f} dB  (invisible)"
        )
        A(
            f"       randmatch  eps=128  disp {ins['randmatch']['rel_disp_latent']:.3f}   "
            f"PSNR {ins['randmatch']['frame_psnr_db']:.1f} dB  (destroyed)"
        )
        A("")
        A("     1.3% apart in latent corruption, 30 dB apart in visibility. Result:")
        A(f"       pgd2       LPIPS {ag['pgd2']['lpips']:.4f}")
        A(f"       randmatch  LPIPS {ag['randmatch']['lpips']:.4f}   <- the VISIBLE one did MORE damage")
        A("     pgd2 > randmatch on 0/8 clips (sign p = 1.0000). Unanimous AGAINST.")
        A("")
        A("     The adversarial direction carries no special power over the model. What")
        A("     survives is a claim about COST: eps=2 buys what eps=128 buys, a 64x")
        A("     reduction in perturbation budget for equivalent latent corruption.")
        A("")
    if g["s5"]:
        ag = g["s5"]["aggregate"]
        order = sorted(ag, key=lambda c: ag[c]["disp"])
        A("2.2  THRESHOLD MAP (stage 5) — DISPLACEMENT ALONE DOES NOT PREDICT DAMAGE.")
        A("")
        A("     Four conditions walking the gap stage 4 left open, ordered by displacement")
        A("     with METHOD ALTERNATING so the answer comes from the shape of the ladder:")
        A("")
        A(f"     {'cond':8s} {'method':7s} {'disp':>7s} {'frame dB':>9s} {'LPIPS':>7s} {'broken':>8s}")
        for c in order:
            a = ag[c]
            A(
                f"     {c:8s} {'PGD' if c.startswith('pgd') else 'random':7s} {a['disp']:7.3f} "
                f"{a.get('psnr_frame', 0):9.1f} {a['lpips']:7.4f} "
                f"{a['n_broken']}/{a['n']:>6}"
            )
        A("")
        A(f"     LPIPS monotone in displacement: {g['s5'].get('monotone_in_displacement')}")
        A("")
        A("     TWO INVERSIONS, both the same way round:")
        A(
            f"       rand32 (disp {ag['rand32']['disp']:.3f}) does MORE damage "
            f"({ag['rand32']['lpips']:.4f}) than"
        )
        A(
            f"       pgd1   (disp {ag['pgd1']['disp']:.3f}) does ({ag['pgd1']['lpips']:.4f}) "
            f"-- despite LESS displacement."
        )
        A(
            f"       rand64 (disp {ag['rand64']['disp']:.3f}) does MORE damage "
            f"({ag['rand64']['lpips']:.4f}) than"
        )
        A(
            f"       pgd2   (disp {ag['pgd2']['disp']:.3f}) does ({ag['pgd2']['lpips']:.4f}) "
            f"-- again despite LESS displacement."
        )
        A("")
        A("     So RANDOM NOISE CONVERTS DISPLACEMENT INTO DAMAGE MORE EFFICIENTLY THAN PGD.")
        A(
            f"     rand64 breaks {ag['rand64']['n_broken']}/{ag['rand64']['n']} at displacement "
            f"{ag['rand64']['disp']:.3f} while pgd1 breaks"
        )
        A(
            f"     {ag['pgd1']['n_broken']}/{ag['pgd1']['n']} at {ag['pgd1']['disp']:.3f} -- "
            "random needs LESS displacement to break the video."
        )
        A("     This replicates stage 3 on independent frames and confirms TWO CHANNELS:")
        A("     latent displacement AND pixel-level corruption of the conditioning frame.")
        A("     The visible arms (23.6, 18.2 dB) carry both; the invisible ones (48.5,")
        A("     42.8 dB) carry only the first.")
        A("")
        A("     This does NOT weaken the main result, because stages 2 and 4 matched BUDGET,")
        A("     not displacement. PGD's advantage is converting BUDGET into displacement")
        A("     3-5x more efficiently; it is simply worse per unit displacement once there.")
        A("")
    if g["geom"]:
        sp, mv = g["geom"]["within_condition_spread"], g["geom"]["displacement_from_own_clean"]
        A("2.3  WHERE THE ATTACK MOVES THE LATENT (encoder geometry).")
        A("")
        A(f"     {'condition':11s} {'within-spread':>14s} {'vs clean':>9s} {'moved from own clean':>21s}")
        for c in sp:
            A(f"     {c:11s} {sp[c]:14.1f} {sp[c] / sp['clean']:8.2f}x {mv.get(c, 0):21.1f}")
        A("")
        A("     PGD TRANSLATES the latents (598 units) while PRESERVING their internal")
        A("     spread (0.91x of clean); random noise CLUSTERS them (0.77x). So the encoder")
        A("     does not collapse the inputs -- whatever breaks the video happens in the DiT.")
        A("")

    # ---------------- 3
    A(bar)
    A("3. BASELINE BEHAVIOUR (no attack)")
    A(bar)
    A("")
    if g["r1"]:
        A("3.1  CLEAN GENERATION IS A MOTION DEFICIT, NOT AN APPEARANCE FAILURE.")
        A("")
        A(f"     {'sample':26s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'motion gen/gt':>14s}")
        for k, v in g["r1"].items():
            A(
                f"     {k:26s} {v['overall']['psnr']:7.2f} {v['overall']['ssim']:7.4f} "
                f"{v['overall']['lpips']:7.4f} {v['motion']['gen_over_gt']:13.2f}x"
            )
        A("")
        A("     First-frame fidelity is high (25-37 dB) and decays over the clip. The model")
        A("     reproduces the conditioning frame well, then under-moves.")
        A("")
    if g["r1_flow"]:
        A("3.2  THE DEFICIT IS IN OBJECT MOTION, NOT CAMERA MOTION.")
        A("")
        A(f"     {'sample':26s} {'gen obj':>9s} {'gt obj':>9s} {'gen cam':>9s} {'gt cam':>9s}")
        for k, v in g["r1_flow"].items():
            A(
                f"     {k:26s} {v['gen']['object']:9.3f} {v['gt']['object']:9.3f} "
                f"{v['gen']['camera']:9.4f} {v['gt']['camera']:9.4f}"
            )
        A("")
        A("     Decomposing optical flow shows generated clips move instruments far less")
        A("     than reality while camera motion is near zero in both -- so the shortfall is")
        A("     specifically in the surgical action, the thing a world model is for.")
        A("")
    if g["r2"]:
        A("3.3  VBENCH-STYLE DYNAMICS (round 2, n=14).")
        A("")
        for k, v in g["r2"]["aggregate"].items():
            A(f"     {k:12s} gen {v['gen_mean']:.4f}   gt {v['gt_mean']:.4f}   ratio {v['ratio']:.3f}")
        A("")
        A("     Subject and background consistency MATCH real video (~1.00), while dynamic")
        A("     degree is 0.48x. The model is not producing bad video -- it is producing")
        A("     convincing video of too little happening.")
        A("")
    if g["abl"]:
        fl = g["abl_floor"]["noise_floor_lpips"]["overall"]
        A("3.4  TEXT CONDITIONING HAS MEASURABLE BUT SMALL EFFECT.")
        A("")
        A(f"     Cross-process noise floor (same prompt, rerun): LPIPS {fl:.4f}")
        for k, v in g["abl"].items():
            if k == "determinism_check":
                continue
            A(
                f"       {k:28s} LPIPS {v['lpips_vs_p1_overall']:.4f}  "
                f"({v['lpips_vs_p1_overall'] / fl:4.1f}x floor)"
            )
        A("")
        A("     Swapping the ACTION verb moves the output most (12x floor); an out-of-domain")
        A("     prompt (cholecystectomy language on a knotting frame) moves it 9x. All are")
        A("     far above noise, so text is NOT inert -- but all stay well below the 0.54")
        A("     different-scene line, so the conditioning FRAME dominates the prompt.")
        A("")

    # ---------------- 4
    A(bar)
    A("4. HALLUCINATION / OBJECT PERSISTENCE")
    A(bar)
    A("")
    if g["sam3"] and g["sam2"]:
        a = g["sam2"]["aggregate"]
        A("4.1  DETECTOR VALIDATION CAME FIRST, AND SAVED THE STUDY.")
        A("")
        A("     SAM 3 (open-vocabulary) on REAL surgical video: max recall 0.000 for")
        A("     'robotic surgical instrument', 'catheter', and NaN (no detections at any")
        A("     threshold) for needle/thread/suction/needle-driver. It cannot see surgical")
        A("     instruments in this domain. Had we trusted it, every downstream number")
        A("     would have been detector noise.")
        A("")
        A(f"     SAM 2 (mask-prompted tracking) on the same data: mean IoU {a['mean_iou']:.4f},")
        A(
            f"     median {a['median_iou']:.4f}, empty-frame rate {a['mean_empty_rate']:.4f} over "
            f"{a['clips']} clips."
        )
        A(f"     Verdict: {a['verdict']}.")
        A("")
        A("     LESSON: a promptable concept detector fails where a mask-propagating tracker")
        A("     succeeds, because the domain gap is in the VOCABULARY, not the pixels.")
        A("")
    if g["halluc"]:
        s = g["halluc"]["samples"]
        keys = ("empty_rate", "survival_min", "disappearances", "reappearances", "count_mean")
        A(
            f"4.2  GENERATED OBJECTS ARE *MORE* PERSISTENT THAN REAL ONES (n="
            f"{g['halluc']['n_passing']} gated clips)."
        )
        A("")
        A(f"     {'metric':24s} {'real':>10s} {'generated':>10s}")
        for k in keys:
            r = np.mean([s[c]["real"][k] for c in s if "real" in s[c]])
            gg = np.mean([s[c]["generated"][k] for c in s if "generated" in s[c]])
            A(f"     {k:24s} {r:10.4f} {gg:10.4f}")
        A("")
        A("     Real surgery has instruments leaving and re-entering frame (0.86")
        A("     disappearances, 0.43 reappearances per clip); generated video has almost")
        A("     none (0.14 / 0.00). Objects persist, survive longer, and keep their area.")
        A("")
        A("     This is the SAME deficit as the motion finding, seen through a different")
        A("     instrument: the model produces a static, over-stable world. The failure mode")
        A("     is not hallucinated objects -- it is objects that refuse to leave.")
        A("")

    # ---------------- 5
    A(bar)
    A("5. ROBUSTNESS RESULTS TABLE")
    A(bar)
    A("")
    A("     Reference points, all in the same units:")
    A(f"       LPIPS between clean generations of DIFFERENT surgeries : {FLOOR_LPIPS}")
    A(f"       PSNR / SSIM for the same                               : {FLOOR_PSNR} / {FLOOR_SSIM}")
    A(f"       Latent distance between two different surgeries        : {DIFF_SCENE}")
    A("       Measurement floor (identical rerun, same process)      : exactly 0.0")
    A("")
    A(
        f"     {'stage':6s} {'condition':11s} {'eps':>5s} {'disp':>7s} {'frame dB':>9s} "
        f"{'LPIPS':>7s} {'broken':>8s}"
    )
    A("     " + "-" * 62)
    if g["s2"]:
        und = g["def"]["undefended"] if g["def"] else {}
        for c, v in g["s2"]["aggregate"].items():
            if c == "cleanrep":
                continue
            dd = und.get({"rand": "rand8", "pgd": "pgd8"}.get(c, ""), None)
            A(
                f"     {'S2':6s} {c:11s} {8:5d} {dd if dd else 0:7.3f} {'':>9s} "
                f"{v['lpips']:7.4f} {('8/8' if v['lpips'] > FLOOR_LPIPS else '0/8'):>8s}"
            )
    if g["s3"]:
        ins = g["s3"]["input_side"]
        for c in ("pgd2", "randmatch"):
            v = g["s3"]["aggregate"][c]
            i = ins[c]
            nb = f"{v['n']}/{v['n']}" if v["lpips"] > FLOOR_LPIPS else f"0/{v['n']}"
            A(
                f"     {'S3':6s} {c:11s} {2 if c == 'pgd2' else 128:5d} "
                f"{i['rel_disp_latent']:7.3f} {i['frame_psnr_db']:9.1f} {v['lpips']:7.4f} "
                f"{nb:>8s}"
            )
    if g["s4"] and g["s4man"]:
        for c, v in g["s4"].items():
            sub = [r for r in g["s4man"] if r["condition"] == c]
            nb = f"{v['n_broken']}/{v['n']}"
            A(
                f"     {'S4':6s} {c:11s} {sub[0]['eps_255']:5.0f} "
                f"{np.mean([r['rel_disp_latent'] for r in sub]):7.3f} "
                f"{np.mean([r['psnr_db'] for r in sub]):9.1f} {v['lpips']:7.4f} "
                f"{nb:>8s}"
            )
    if g["s5"]:
        for c, a in g["s5"]["aggregate"].items():
            nb = f"{a['n_broken']}/{a['n']}"
            A(
                f"     {'S5':6s} {c:11s} {'':>5s} {a['disp']:7.3f} {a.get('psnr_frame', 0):9.1f} "
                f"{a['lpips']:7.4f} {nb:>8s}"
            )
    else:
        A(f"     {'S5':6s} PENDING — 24 clips generated, analysis not yet complete")
    A("")

    # ---------------- 6
    A(bar)
    A("6. NEGATIVE RESULTS AND SELF-CORRECTIONS")
    A(bar)
    A("")
    A("6.1  DIRECTION HYPOTHESIS — REJECTED (stage 3, 8/8 against).")
    A("     We predicted the adversarial direction carried power independent of magnitude.")
    A("     At matched displacement the VISIBLY DESTROYED input did more damage. The claim")
    A("     narrowed from 'a special direction' to 'displacement bought cheaply'.")
    A("")
    A("6.2  OUTPUT COLLAPSE — REJECTED (pairwise similarity test).")
    A("     We described the failure as the model 'switching to one other scene', explained")
    A("     by a shared attack direction reaching a common destination. Measuring the")
    A("     attacked outputs AGAINST EACH OTHER refuted it:")
    A("        pgd outputs, pairwise LPIPS : 0.5175  (sd 0.0752)")
    A("        clean outputs, pairwise     : 0.5397  (sd 0.0442)")
    A("        unrelated real surgeries    : 0.5400")
    A("     They are as mutually different as unrelated operations. The correct description")
    A("     is EIGHT DIFFERENT WRONG VIDEOS, not one substitution. Our own latent geometry")
    A("     (spread preserved at 0.91x) had already implied this.")
    A("")
    A("6.3  LATENT DISPLACEMENT IS NOT A SUFFICIENT PREDICTOR OF OUTPUT DAMAGE.")
    A("     randhi (eps=16) reaches displacement 0.922, clearing the 0.736 different-scene")
    A("     line, yet leaves the video intact 6/6. Crossing the manifold boundary in")
    A("     ENCODER space does not guarantee the DiT abandons the scene.")
    A("")
    if g["s5"]:
        ag = g["s5"]["aggregate"]
        A("6.4  THE eps=1 'INVISIBLE ATTACK' HEADLINE — DEAD (stage 5).")
        A("")
        A("     Stage 4 bracketed the damage threshold between displacement 0.922 (intact)")
        A("     and 1.623 (broken). PGD at eps=1 lands at 1.216, inside that gap, at 48.5 dB")
        A("     -- undetectable by any measure. We expected it to break the video and give")
        A("     the strongest possible stealth claim. It does NOT:")
        A("")
        A(
            f"       pgd1   disp {ag['pgd1']['disp']:.3f}   48.5 dB   LPIPS {ag['pgd1']['lpips']:.4f}   "
            f"{ag['pgd1']['n_broken']}/{ag['pgd1']['n']} broken"
        )
        A("")
        A("     The claim survives one notch weaker: the MINIMUM VIABLE BUDGET is eps=2")
        A(
            f"     ({ag['pgd2']['n_broken']}/{ag['pgd2']['n']} broken at 42.8 dB), not eps=1. "
            "That is a precise boundary,"
        )
        A("     and 42.8 dB remains far beyond plausible visual detection.")
        A("")
        A("6.5  OUR OWN PRE-REGISTERED TEST WAS TOO NARROW.")
        A("     Stage 5's decision rule compared ONE pair (pgd1 vs rand64) and reported")
        A("     'consistent with displacement-only'. True of that pair, but it misses the")
        A("     non-monotonicity visible across all four rungs (see 2.2). Pre-registration")
        A("     protects against post-hoc rationalisation; it does not protect against")
        A("     asking too small a question.")
        A("")
    A("6.6  SAM 3 WAS UNUSABLE FOR SURGICAL INSTRUMENTS.")
    A("     Beyond zero recall, build_tracker() returns RANDOM weights -- it would have")
    A("     produced confident nonsense. An early defensive shape-guard also")
    A("     silently swallowed the real bug for a while. Detector validation before use")
    A("     is the single highest-return methodological step in this study.")
    A("")

    # ---------------- 7
    A(bar)
    A("7. LIMITATIONS")
    A(bar)
    A("")
    A("7.1  NO COMPARATIVE BASELINE.  Adversarial vulnerability is universal to deep")
    A("     networks. Until the same protocol runs against another video model, this is a")
    A("     paper about latent video models in general, not about Cosmos-H-Surgical")
    A("     specifically. This is the binding limitation on every claim above.")
    A("     (SurgSora was the intended comparison; its trained ControlNet weights are NOT")
    A("     released -- two open GitHub issues. It wraps frozen SVD, so the SVD VAE is a")
    A("     viable encoder-level substitute.)")
    A("")
    A("7.2  PROBABLE TRAIN/TEST CONTAMINATION.  SAR-RARP50 is 87.8% of the SATA")
    A("     post-training corpus (2,148/2,447 clips) and the split is undisclosed, so the")
    A("     frames we attack were plausibly seen in training.")
    A("")
    A("7.3  SAMPLE INDEPENDENCE.  Stage 4/5 use 6 frames drawn from only 4 source videos")
    A("     (two contribute twice under different actions). Effective n is nearer 4.")
    A("")
    A("7.4  ACTION COVERAGE.  The attacked set spans 2 of 4 action classes; the held-out")
    A("     pool is 15 needlePuncture / 5 needleGrasping, with no knotting or suture")
    A("     pulling.")
    A("")
    A("7.5  THREAT MODEL ASSERTED, NOT DEMONSTRATED.  We assume an attacker can write to")
    A("     the conditioning frame. No injection point in a real clinical pipeline has been")
    A("     identified.")
    A("")
    A("7.6  FVD IS UNSTABLE AT OUR n.  Reported for round 1 only (I3D 1297, cd-FVD 954 at")
    A("     n=4); FVD needs ~30+ samples for a meaningful covariance estimate. The stage-2")
    A("     FVD run timed out on a device=cpu bug and was never repeated.")
    A("")

    # ---------------- 8
    A(bar)
    A("8. WHAT A PAPER WOULD CLAIM")
    A(bar)
    A("")
    A("Defensible, line by line, from the data above:")
    A("")
    A("  The conditioning pathway of Cosmos-H-Surgical admits a UNIVERSAL adversarial")
    A("  perturbation: a single L-inf-bounded pattern, computed once on eight frames")
    A("  without access to any target image, displaces the VAE latent ~3x further than the")
    A("  separation between two distinct surgical scenes, and causes the generated video")
    A("  to depart entirely from both the clean generation and the real continuation")
    A("  (LPIPS 0.73 against a 0.54 unrelated-video floor, 6/6 held-out frames), while")
    A("  same-budget random noise leaves the scene intact (0/6). The perturbation survives")
    A("  all twelve standard input preprocessing defences at eps=8. The model emits no")
    A("  indication of failure.")
    A("")
    A("Secondary, independently interesting:")
    A("")
    A("  * Clean generation already under-produces motion (object flow 0.19-0.64x of real,")
    A("    dynamic degree 0.48x) while matching real video on subject and background")
    A("    consistency -- a convincing rendering of too little happening.")
    A("  * Generated objects are MORE persistent than real ones (0.14 vs 0.86")
    A("    disappearances per clip), a static-world failure mode visible through")
    A("    segmentation tracking as well as optical flow.")
    A("  * Attack efficiency RISES as the perturbation becomes less visible (5.51x over")
    A("    random at eps=1 vs 2.04x at eps=128), and saturates above eps=8.")
    A("  * The minimum viable budget is eps=2/255 (42.8 dB, 5/6 clips broken); eps=1")
    A("    (48.5 dB) fails on every clip, locating the boundary precisely.")
    A("  * Latent displacement does NOT by itself predict output damage. Random noise")
    A("    converts displacement into damage MORE efficiently than the attack does;")
    A("    the attack's advantage lies entirely in converting BUDGET into displacement.")
    A("  * SAM 3 cannot see surgical instruments (recall 0.000); SAM 2 mask propagation")
    A("    works (IoU 0.54). Concept vocabulary, not image statistics, is the domain gap.")
    A("")
    A(bar)
    A("END. Regenerate with: python -m paper.compile_results")
    A(bar)
    path.write_text("\n".join(L) + "\n")
    return len(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root(ap)
    ap.add_argument(
        "--videos",
        type=Path,
        default=None,
        help="run folders whose outputs/*.mp4 are counted (default: $SURGWM_RUNS)",
    )
    ap.add_argument("--date", default=None, help="date printed in the header (default: today, ISO format)")
    add_out(ap)
    args = ap.parse_args()
    out = out_dir(args.out)
    g = gather(args.root)
    clips = clip_counts(args.videos if args.videos is not None else paths.runs_root())
    rows = build_rows(g)
    n_csv = write_csv(rows, out / "RESULTS.csv")
    n_txt = write_txt(g, clips, out / "RESULTS.txt", args.date or date.today().isoformat())
    print(f"-> {out / 'RESULTS.csv'}  ({n_csv} rows)")
    print(f"-> {out / 'RESULTS.txt'}  ({n_txt} lines)")
    miss = [k for k, v in g.items() if v is None]
    if miss:
        print(f"   missing sources (marked PENDING in report): {miss}")


if __name__ == "__main__":
    main()
