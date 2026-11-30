#!/usr/bin/env python
"""Tier A scoring: the clean-fidelity, attack and C-DAPT numbers of the surgery tables.

Two steps. ``score`` (GPU) decodes each clip whose five conditions are all on disk and caches one
record per clip, so it can be rerun while generation continues and only new clips are scored.
``report`` (CPU) pools the cached records into the tables.

  score    per clip, on the predicted frames 1..T-1 against the real continuation (frame 0 is the
           input; the frozen frame would score it perfectly):
             rows      clean, rand8, pgd8, pgd8_cdapt, clean_cdapt (the five conditions)
                       frozen      the clean conditioning frame x0 repeated
                       frozen_gen  the clean generation's own first frame repeated
                       floor       the real continuation of a clip from another procedure
                                   (the next clip in name order whose video differs)
             PSNR, SSIM, MSE, LPIPS (AlexNet) per frame
             flow      Farneback total / camera / object, flicker, VBench subject (DINO) and
                       background (CLIP) consistency
             vs clean  LPIPS of every condition against the clip's own clean generation, all
                       frames; broken = mean > 0.54
           and stores per video, for the report: DINO and CLIP frame embeddings (scene test), I3D
           logits on the 92 predicted frames at 224^2, and VideoMAE-v2 features on 16 predicted
           frames spaced evenly (its native clip length) for FVD.

  report   aggregates, paired differences against clean, broken counts, Persistence Skill, MR
           (pooled ratio of flow sums), the share of the attack's damage C-DAPT recovers
           (m_cdapt - m_pgd) / (m_clean - m_pgd), FVD from the stored features, and the
           scene-collapse test. 95% intervals: bootstrap over procedures (clips of one patient are
           not independent; 2000 resamples, seed 0), with the clip-level interval stored alongside.
           --clips FILE pools only the listed clips (clips_paper28.txt: the paper's numbers).

  scene collapse   Every PGD output seems to jump to the same bright suturing scene, but pairwise
           LPIPS finds the attacked outputs as different from each other as unrelated surgeries.
           LPIPS compares pixels; this tests the scene. Each video is the mean DINO (and CLIP)
           embedding of frames 8..T-1, after the jump; collapse means attacked videos of DIFFERENT
           procedures are more alike than clean ones are, and an attacked video sits nearer other
           procedures' attacked videos than its own clean generation.

Inputs   $SURGWM_RUNS/round4 (manifest.json, gt/), $SURGWM_RUNS/tierA (specs/, outputs/, prep.json
         from prepare_tier_a.py and generation)
Outputs  $SURGWM_RUNS/tierA/scores/<clip>.json and .npz (score), tierA/tierA_results.json (report;
         tierA_results_<list>.json with --clips clips_<list>.txt)

Usage:
  python experiments/tier_a/score_tier_a.py score        # GPU, see slurm/score.sbatch
  python experiments/tier_a/score_tier_a.py report
  python experiments/tier_a/score_tier_a.py report --clips experiments/tier_a/clips_paper28.txt
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from surgwm import paths
from surgwm.io.jsonfile import read_json, write_json
from surgwm.metrics.motion import motion_ratio
from surgwm.metrics.scene import SCENE_FROM, scene_collapse
from surgwm.metrics.skill import recovered, skills
from surgwm.stats.bootstrap import bootstrap_ci, clip_groups, group_indices
from surgwm.stats.frechet import frechet_distance

RUN = "tierA"
CONDS = ("clean", "rand8", "pgd8", "pgd8_cdapt", "clean_cdapt")  # as in prepare_tier_a.py
BROKEN = 0.54  # LPIPS between clean generations of different surgeries
ROWS = CONDS + ("frozen", "frozen_gen", "floor")
EMB = ("real",) + CONDS  # videos whose embeddings and FVD features are stored
METRICS = ("psnr", "ssim", "lpips", "mse")


def manifest() -> list[dict]:
    """The round-4 clips in name order."""
    return sorted(read_json(paths.runs("round4", "manifest.json")), key=lambda m: m["name"])


def partner(man: list[dict], i: int) -> dict | None:
    """The next clip in name order from another procedure: its real video is the floor."""
    for k in range(1, len(man)):
        p = man[(i + k) % len(man)]
        if p["video"] != man[i]["video"]:
            return p
    return None


def video_path(name: str, cond: str) -> Path:
    """The generated video of one condition of a clip."""
    return paths.runs(RUN, "outputs", f"{name}__{cond}.mp4")


def complete(name: str) -> bool:
    """True when all five videos of the clip exist."""
    return all(video_path(name, c).exists() for c in CONDS)


def read_clip_list(path: str | os.PathLike) -> list[str]:
    """Clip names from a text file: one per line; blank lines and ``#`` comments are ignored."""
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(line)
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate clip names")
    return names


# ---------------------------------------------------------------------------- score (GPU)


def score(args: argparse.Namespace) -> None:
    """Score the complete clips that have no record yet (one json + npz per clip)."""
    import torch

    from surgwm.io.frames import read_rgb
    from surgwm.io.video import read_video
    from surgwm.metrics.consistency import Consistency
    from surgwm.metrics.fidelity import load_lpips, lpips_curve, vs_real
    from surgwm.metrics.fvd import FeatureExtractor, resize_frames
    from surgwm.metrics.motion import flicker, flow_stats

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(dev)
    cons, feats = Consistency(dev), FeatureExtractor(dev)
    scores = args.scores
    scores.mkdir(parents=True, exist_ok=True)
    r4 = paths.runs("round4")
    man = manifest()
    todo = [
        i for i, m in enumerate(man) if complete(m["name"]) and not (scores / f"{m['name']}.json").exists()
    ]
    if args.clips:
        wanted = set(read_clip_list(args.clips))
        todo = [i for i in todo if man[i]["name"] in wanted]
    todo = todo[: args.max]
    print(
        f"{sum(complete(m['name']) for m in man)} of {len(man)} clips complete, {len(todo)} to score",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        for i in todo:
            m = man[i]
            name = m["name"]
            gt = read_video(r4 / m["gt_clip"])
            p = partner(man, i)
            vids = {c: read_video(video_path(name, c)) for c in CONDS}
            x0 = read_rgb(paths.runs(RUN, "specs", f"{name}__clean.png"))
            for c, v in vids.items():
                assert v.shape == gt.shape, (name, c, v.shape, gt.shape)
            assert x0.shape == gt.shape[1:], (name, x0.shape)
            rows = dict(
                vids,
                frozen=np.broadcast_to(x0, gt.shape),
                frozen_gen=np.broadcast_to(vids["clean"][0], gt.shape),
                floor=read_video(r4 / p["gt_clip"]),
            )
            rec = dict(
                name=name,
                video=m["video"],
                action=m["action"],
                round=m["round"],
                floor_from=p["name"],
                frames=len(gt),
            )
            rec["vs_real"] = {r: vs_real(net, v, gt, pool, device=dev) for r, v in rows.items()}
            rec["vs_clean"] = {c: lpips_curve(net, vids[c], vids["clean"], device=dev) for c in CONDS[1:]}
            rec["flow"] = {r: flow_stats(v, pool) for r, v in (("real", gt), *vids.items())}
            rec["flicker"] = {r: flicker(v) for r, v in (("real", gt), *vids.items())}
            emb, rec["consistency"] = {}, {}
            i3d, mae = {}, {}
            for r, v in (("real", gt), *vids.items()):
                emb[r], rec["consistency"][r] = cons.embeddings(v)
                i3d[r], mae[r] = feats(resize_frames(v[1:]))
            i3d["frozen"], mae["frozen"] = feats(resize_frames(rows["frozen"][1:]))
            np.savez_compressed(
                scores / f"{name}.npz",
                **{f"dino_{r}": emb[r]["dino"].numpy().astype(np.float16) for r in EMB},
                **{f"clip_{r}": emb[r]["clip"].numpy().astype(np.float16) for r in EMB},
                **{f"i3d_{r}": i3d[r] for r in i3d},
                **{f"mae_{r}": mae[r] for r in mae},
            )
            write_json(scores / f"{name}.json", rec, indent=None, default=float)  # last: marks done
            g = rec["vs_real"]
            print(
                f"[{i + 1:3d}] {name:30s} LPIPS vs real "
                + " ".join(f"{c} {g[c]['lpips']:.3f}" for c in CONDS)
                + " | vs clean "
                + " ".join(f"{c} {np.mean(rec['vs_clean'][c]):.3f}" for c in rec["vs_clean"]),
                flush=True,
            )


# ---------------------------------------------------------------------------- report (CPU)


def results(per: dict, npz: dict, prep: dict) -> dict:
    """The pooled tier-A results of the clips in ``per`` (score records), ``npz`` (their stored
    embeddings and features) and ``prep`` (prepare_tier_a.py's per-clip input records)."""
    names = list(per)
    n = len(names)
    vid = [per[k]["video"] for k in names]
    vid_arr = np.array(vid).astype(object)
    groups = {"procedure": group_indices(vid), "clip": clip_groups(n)}
    vals = {(row, m): np.array([per[k]["vs_real"][row][m] for k in names]) for row in ROWS for m in METRICS}
    flow = {r: np.array([per[k]["flow"][r]["total"] for k in names]) for r in ("real",) + CONDS}
    vs_clean = {c: np.array([np.mean(per[k]["vs_clean"][c]) for k in names]) for c in CONDS[1:]}
    every = np.arange(n)

    def mr(c, idx):
        return motion_ratio(flow[c][idx], flow["real"][idx])

    def sk(row, idx):
        f = {m: vals["frozen", m][idx].mean() for m in ("mse", "ssim", "lpips")}
        g = {m: vals[row, m][idx].mean() for m in ("mse", "ssim", "lpips")}
        return skills(g, f)

    def cis(stat):
        return {g: bootstrap_ci(stat, groups[g], nan_aware=True) for g in groups}

    res = {"n": n, "procedures": {v: int((vid_arr == v).sum()) for v in sorted(set(vid))}, "rows": {}}
    for row in ROWS:
        a = {m: float(vals[row, m].mean()) for m in METRICS}
        a["ci"] = {m: cis(lambda i, r=row, mm=m: vals[r, mm][i].mean()) for m in ("psnr", "ssim", "lpips")}
        if row != "floor":
            a["skill"] = sk(row, every)
            a["skill_ci"] = {m: cis(lambda i, r=row, mm=m: sk(r, i)[mm]) for m in ("mse", "ssim", "lpips")}
        res["rows"][row] = a
    for c in CONDS:
        a = res["rows"][c]
        a["mr"] = mr(c, every)
        a["mr_ci"] = cis(lambda i, cc=c: mr(cc, i))
        for comp in ("object", "camera"):
            a[f"flow_{comp}"] = float(np.mean([per[k]["flow"][c][comp] for k in names]))
        a["flicker"] = float(np.mean([per[k]["flicker"][c] for k in names]))
        for m in ("subject", "background"):
            a[m] = float(np.mean([per[k]["consistency"][c][m] for k in names]))
        a["input_psnr"] = (
            float(np.mean([min(prep[k][c]["input_psnr"], 99.0) for k in names])) if c != "clean" else None
        )
        a["rel_disp"] = float(np.mean([prep[k][c]["rel_disp"] for k in names]))
        if c != "clean":
            a["lpips_vs_clean"] = float(vs_clean[c].mean())
            a["broken"] = int((vs_clean[c] > BROKEN).sum())
            a["delta"] = {
                m: float(vals[c, m].mean() - vals["clean", m].mean()) for m in ("psnr", "ssim", "lpips")
            }
            a["delta"]["mr"] = a["mr"] - mr("clean", every)
            a["delta_ci"] = {
                m: cis(lambda i, cc=c, mm=m: vals[cc, mm][i].mean() - vals["clean", mm][i].mean())
                for m in ("psnr", "ssim", "lpips")
            }
            a["delta_ci"]["mr"] = cis(lambda i, cc=c: mr(cc, i) - mr("clean", i))
    real = res["rows"]["real"] = {"mr": 1.0}
    for comp in ("object", "camera"):
        real[f"flow_{comp}"] = float(np.mean([per[k]["flow"]["real"][comp] for k in names]))
    real["flicker"] = float(np.mean([per[k]["flicker"]["real"] for k in names]))
    for m in ("subject", "background"):
        real[m] = float(np.mean([per[k]["consistency"]["real"][m] for k in names]))

    # share of the attack's damage C-DAPT recovers, per metric (1 = back to clean input)
    def rec_share(m, idx):
        if m == "mr":
            return recovered(mr("pgd8_cdapt", idx), mr("pgd8", idx), mr("clean", idx))
        return recovered(*(vals[r, m][idx].mean() for r in ("pgd8_cdapt", "pgd8", "clean")))

    res["recovered"] = {m: rec_share(m, every) for m in ("psnr", "ssim", "lpips", "mr")}
    res["recovered_ci"] = {m: cis(lambda i, mm=m: rec_share(mm, i)) for m in ("psnr", "ssim", "lpips", "mr")}

    # FVD from the stored features (n is small for FVD; read across rows, not as absolute values)
    res["fvd"] = {}
    for f in ("i3d", "mae"):
        real_f = np.stack([npz[k][f"{f}_real"] for k in names]).astype(np.float64)
        res["fvd"][f] = {
            r: frechet_distance(real_f, np.stack([npz[k][f"{f}_{r}"] for k in names]).astype(np.float64))
            for r in CONDS + ("frozen",)
        }
    res["scene"] = {
        key: scene_collapse(
            vid, {r: [npz[k][f"{key}_{r}"] for k in names] for r in EMB}, rows=EMB, compared=CONDS[1:]
        )
        for key in ("dino", "clip")
    }
    return res


def default_results(clips: Path | None) -> Path:
    """tierA_results.json, or tierA_results_<list>.json for --clips clips_<list>.txt."""
    if clips is None:
        return paths.runs(RUN, "tierA_results.json")
    return paths.runs(RUN, f"tierA_results_{clips.stem.removeprefix('clips_')}.json")


def report(args: argparse.Namespace) -> None:
    """Pool the stored records (all, or the --clips list) and write the results json."""
    files = sorted(args.scores.glob("*.json"))
    if args.clips:
        wanted = read_clip_list(args.clips)
        have = {f.stem for f in files}
        missing = [c for c in wanted if c not in have]
        if missing:
            raise SystemExit(f"no score record for {len(missing)} listed clips: {missing}")
        files = [f for f in files if f.stem in set(wanted)]
    per = {f.stem: read_json(f) for f in files}
    npz = {k: dict(np.load(args.scores / f"{k}.npz")) for k in per}
    res = results(per, npz, read_json(args.prep))
    write_json(args.out, res, indent=1, default=float)
    print_report(res)
    print(f"-> {args.out}")


def print_report(res: dict) -> None:
    """The results as the text tables of the job log."""
    rows = res["rows"]
    nan = float("nan")
    print(f"n = {res['n']} clips from {len(res['procedures'])} procedures {res['procedures']}\n")
    print(
        f"{'row':12s} {'inPSNR':>6s} {'disp':>5s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} {'MR':>5s} "
        f"{'S_mse':>6s} {'S_ssim':>6s} {'S_lpips':>7s} {'FVD':>6s} {'CD-FVD':>6s} {'vsClean':>7s} broken"
    )
    for r in ("frozen", "frozen_gen", "floor") + CONDS:
        a = rows[r]
        s = a.get("skill", {})
        ip = a.get("input_psnr")
        print(
            f"{r:12s} {ip if ip is not None else nan:6.1f} {a.get('rel_disp', nan):5.2f} "
            f"{a['psnr']:6.2f} {a['ssim']:6.3f} {a['lpips']:6.3f} {a.get('mr', nan):5.2f} "
            f"{s.get('mse', nan):6.2f} {s.get('ssim', nan):6.2f} {s.get('lpips', nan):7.2f} "
            f"{res['fvd']['i3d'].get(r, nan):6.0f} {res['fvd']['mae'].get(r, nan):6.0f} "
            f"{a.get('lpips_vs_clean', nan):7.3f} {a.get('broken', '')}"
        )
    print("\npaired change from clean input, [95% procedure bootstrap]")
    for c in CONDS[1:]:
        d, ci = rows[c]["delta"], rows[c]["delta_ci"]
        print(
            f"  {c:12s} "
            + "  ".join(
                f"{m} {d[m]:+.3f} [{ci[m]['procedure'][0]:+.3f}, {ci[m]['procedure'][1]:+.3f}]"
                for m in ("psnr", "lpips", "mr")
            )
        )
    print(
        "\nC-DAPT recovers of the PGD damage: "
        + "  ".join(
            "{} {:.2f} [{:.2f}, {:.2f}]".format(m, v, *res["recovered_ci"][m]["procedure"])
            for m, v in res["recovered"].items()
        )
    )
    rl = rows["real"]
    print(
        f"\nmotion   real object {rl['flow_object']:.2f} camera {rl['flow_camera']:.3f} "
        f"subject {rl['subject']:.3f} background {rl['background']:.3f} flicker {rl['flicker']:.4f}"
    )
    for c in CONDS:
        a = rows[c]
        print(
            f"         {c:12s} object {a['flow_object']:.2f} camera {a['flow_camera']:.3f} "
            f"subject {a['subject']:.3f} background {a['background']:.3f} flicker {a['flicker']:.4f}"
        )
    for key, s in res["scene"].items():
        print(
            f"\nscene collapse ({key}, frames {SCENE_FROM}+): cross-procedure similarity "
            + "  ".join(f"{r} {v:.3f}" for r, v in s["cross_procedure_similarity"].items())
        )
        print(
            f"  pgd8 - clean {s['pgd8_minus_clean']:+.3f} [{s['pgd8_minus_clean_ci'][0]:+.3f}, "
            f"{s['pgd8_minus_clean_ci'][1]:+.3f}]"
        )
        for r in CONDS[1:]:
            print(
                f"  {r:11s} sim to own clean {s[f'{r}_sim_own_clean']:.3f}, to other patients' {r} "
                f"{s[f'{r}_sim_other_patients']:.3f}; nearer other patients than own clean: "
                f"{s[f'{r}_nearer_other_patients_than_own_clean']}/{s['n']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in (("score", "score the clips not yet scored (GPU)"), ("report", "pool the scores (CPU)")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument(
            "--scores", type=Path, default=None, help="per-clip records (default $SURGWM_RUNS/tierA/scores)"
        )
        p.add_argument("--clips", type=Path, default=None, help="only the clips listed in this file")
        if cmd == "score":
            p.add_argument("--max", type=int, default=None, help="score at most this many new clips")
        else:
            p.add_argument("--prep", type=Path, default=None, help="default $SURGWM_RUNS/tierA/prep.json")
            p.add_argument(
                "--out",
                type=Path,
                default=None,
                help="default $SURGWM_RUNS/tierA/tierA_results.json, or tierA_results_<list>.json "
                "for --clips clips_<list>.txt",
            )
    args = ap.parse_args()
    args.scores = args.scores or paths.runs(RUN, "scores")
    if args.cmd == "score":
        score(args)
    else:
        args.prep = args.prep or paths.runs(RUN, "prep.json")
        args.out = args.out or default_results(args.clips)
        report(args)


if __name__ == "__main__":
    main()
