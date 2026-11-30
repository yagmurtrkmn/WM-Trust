"""Does simple input pre-processing remove the attack? Twelve defences, measured on the encoder.

Every defence is applied to the clean frame as well as to the attacked ones, because a defence that
destroys the frame also destroys the latent:

    d_attack = ||E(defend(x + delta)) - E(x)|| / ||E(x)||   what survives
    d_cost   = ||E(defend(x))         - E(x)|| / ||E(x)||   the defence's own damage

Frames: the 8 attacked clips under clean, rand8, pgd8 (attacks_div) and pgd2 (attacks_matched).
Defences: JPEG 95/85/75/50, Gaussian blur 0.5/1/2, bit depth 6/5/4, 3x3 median, 0.5x resampling
(surgwm.defences.preprocess). Each is judged by surgwm.defences.verdict. Nothing is generated.

Inputs   round3, attacks_div, attacks_matched
Outputs  defence/defence_sweep.json

    python experiments/robustness/defence_sweep.py
"""

from __future__ import annotations

import argparse

import numpy as np
from common import DIFFERENT_SCENE, UNDEFENDED, attack_frames, attacked_names, clean_frame, run

from surgwm.defences.preprocess import DEFENCES
from surgwm.defences.verdict import verdict
from surgwm.io.jsonfile import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()

    import torch

    from surgwm.io.frames import load_frame
    from surgwm.vae import enable_encoder_grad, load_vae, rel_disp, to_array, to_tensor

    conds = attack_frames()
    out = run("defence")
    bases = attacked_names()[: args.n_frames]
    print(
        f"{len(bases)} frames x {len(conds)} conditions x {len(DEFENCES)} defences "
        f"= {len(bases) * len(conds) * len(DEFENCES)} encodes\n"
    )

    enable_encoder_grad()
    vae = load_vae()
    out.mkdir(parents=True, exist_ok=True)

    # clean latents are the reference every displacement is measured against
    z0, arrays = {}, {}
    with torch.no_grad():
        for b in bases:
            z0[b] = vae.encode(load_frame(clean_frame(b))).float()
            for cond, (d, pat) in conds.items():
                p = d / pat.format(b=b)
                if p.exists():
                    arrays[(b, cond)] = to_array(load_frame(p))
                else:
                    print(f"  missing {cond}/{b}")

    res = {}
    with torch.no_grad():
        for dname, fn in DEFENCES:
            res[dname] = {}
            for cond in conds:
                vals = []
                for b in bases:
                    a = arrays.get((b, cond))
                    if a is None:
                        continue
                    vals.append(rel_disp(vae.encode(to_tensor(fn(a))).float(), z0[b]))
                if vals:
                    res[dname][cond] = float(np.mean(vals))
            r = res[dname]
            write_json(out / "defence_sweep.json", res, default=float)
            print(
                f"  {dname:10s} done  clean-cost {r.get('clean', float('nan')):.3f}  "
                f"pgd8 {r.get('pgd8', float('nan')):.3f}"
            )

    print("\n" + "=" * 78)
    print("displacement AFTER each defence (undefended: pgd8 2.366  pgd2 1.623  rand8 0.674)")
    print(f"{'defence':11s} {'cost(clean)':>12s} {'rand8':>8s} {'pgd8':>8s} {'pgd2':>8s}   verdict")
    print("-" * 78)
    verdicts = {}
    for dname, _ in DEFENCES:
        r = res.get(dname, {})
        cost, p8 = r.get("clean"), r.get("pgd8")
        if cost is None or p8 is None:
            continue
        v = verdict(cost, p8, UNDEFENDED["pgd8"])
        verdicts[dname] = {"cost": cost, "pgd8_after": p8, "verdict": v}
        print(
            f"{dname:11s} {cost:12.3f} {r.get('rand8', float('nan')):8.3f} "
            f"{p8:8.3f} {r.get('pgd2', float('nan')):8.3f}   {v}"
        )

    survives = [d for d, v in verdicts.items() if v["verdict"] == "ATTACK SURVIVES"]
    works = [d for d, v in verdicts.items() if v["verdict"].startswith("WORKS")]
    print(f"\nattack survives {len(survives)}/{len(verdicts)} defences: {survives}")
    print(f"defences that neutralise it: {works or 'NONE'}")

    dst = write_json(
        out / "defence_sweep.json",
        {
            "displacement_after_defence": res,
            "verdicts": verdicts,
            "undefended": dict(UNDEFENDED),
            "different_scene_reference": DIFFERENT_SCENE,
            "n_frames": len(bases),
        },
        default=float,
    )
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
