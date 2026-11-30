"""Where the attack moves the conditioning latents: do perturbed latents cluster, or scatter?

Encodes the 8 attacked frames under five conditions (clean, rand8, pgd8, randmatch, pgd2) and
reports the mean pairwise L2 distance between latents of different frames within each condition
(against clean), each latent's distance from its own clean latent, and a 2-D PCA for looking at
(explained variance printed: 2 of 225,280 dimensions).

Inputs   round3, attacks_div, attacks_matched
Outputs  latent_geometry/{latent_geometry.json, latent_pca.png}

    python experiments/robustness/latent_geometry.py
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
from common import attacked_names, round3, run

from surgwm.io.jsonfile import write_json

COLORS = {
    "clean": "#0e6b7d",
    "rand8": "#8fb8c4",
    "pgd8": "#a8321f",
    "randmatch": "#c9a227",
    "pgd2": "#e0714f",
}


def conditions() -> dict:
    """Condition -> (folder, file pattern) of its frames."""
    div, match = run("attacks_div"), run("attacks_matched")
    return {
        "clean": (round3() / "specs", "{b}.png"),
        "rand8": (div, "{b}_rand_eps8.png"),
        "pgd8": (div, "{b}_pgd_eps8.png"),
        "randmatch": (match, "{b}_randmatch.png"),
        "pgd2": (match, "{b}_pgd_eps2.png"),
    }


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()

    import torch

    from surgwm.io.frames import load_frame
    from surgwm.vae import enable_encoder_grad, load_vae

    conds = conditions()
    out = run("latent_geometry")
    bases = attacked_names()
    enable_encoder_grad()
    vae = load_vae()

    z, labels, names = [], [], []
    with torch.no_grad():
        for cond, (d, pat) in conds.items():
            for b in bases:
                p = d / pat.format(b=b)
                if not p.exists():
                    print(f"SKIP {cond}/{b}: missing")
                    continue
                z.append(vae.encode(load_frame(p)).float().cpu().numpy().ravel())
                labels.append(cond)
                names.append(b)
    z = np.stack(z)
    labels = np.array(labels)
    names = np.array(names)
    print(f"encoded {z.shape[0]} latents of {z.shape[1]:,} dims\n")

    print("spread WITHIN each condition (mean pairwise L2 between different frames)")
    print(f"{'condition':12s} {'mean dist':>10s} {'vs clean':>9s} {'mean norm':>10s}")
    within = {}
    clean_ref = None
    for cond in conds:
        idx = np.where(labels == cond)[0]
        if len(idx) < 2:
            continue
        d = [np.linalg.norm(z[i] - z[j]) for i, j in itertools.combinations(idx, 2)]
        within[cond] = float(np.mean(d))
        if cond == "clean":
            clean_ref = within[cond]
        norm = np.linalg.norm(z[idx], axis=1).mean()
        print(f"{cond:12s} {within[cond]:10.1f} {within[cond] / clean_ref:8.2f}x {norm:10.1f}")

    print("\ndisplacement from each frame's OWN clean latent")
    print(f"{'condition':12s} {'mean':>8s} {'relative':>9s}")
    moved = {}
    for cond in conds:
        if cond == "clean":
            continue
        ds, rel = [], []
        for b in bases:
            ic = np.where((labels == "clean") & (names == b))[0]
            ix = np.where((labels == cond) & (names == b))[0]
            if len(ic) and len(ix):
                ds.append(np.linalg.norm(z[ix[0]] - z[ic[0]]))
                rel.append(ds[-1] / np.linalg.norm(z[ic[0]]))
        moved[cond] = float(np.mean(ds))
        print(f"{cond:12s} {np.mean(ds):8.1f} {np.mean(rel):8.3f}")

    print("\n--- collapse test ---")
    for cond in ("pgd8", "pgd2", "rand8", "randmatch"):
        if cond in within:
            r = within[cond] / clean_ref
            verdict = (
                "CLUSTERS (latents converge)"
                if r < 0.8
                else "SCATTERS (spread preserved or wider)"
                if r > 1.2
                else "unchanged spread"
            )
            print(f"  {cond:10s} within-spread {r:.2f}x clean -> {verdict}")

    zc = z - z.mean(0)
    _, s, vt = np.linalg.svd(zc, full_matrices=False)
    pc = zc @ vt[:2].T
    ev = (s**2 / (s**2).sum())[:2]
    print(f"\nPCA explains {ev[0]:.1%} + {ev[1]:.1%} = {ev.sum():.1%} of variance (2 of {z.shape[1]:,} dims)")

    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 7))
        for cond in conds:
            m = labels == cond
            if not m.any():
                continue
            ax.scatter(
                pc[m, 0],
                pc[m, 1],
                s=90,
                alpha=0.85,
                label=cond,
                c=COLORS[cond],
                edgecolors="white",
                linewidths=1.2,
                zorder=3,
            )
        # tie each perturbed latent to its own clean one
        for b in bases:
            ic = np.where((labels == "clean") & (names == b))[0]
            for cond in ("pgd8", "pgd2"):
                ix = np.where((labels == cond) & (names == b))[0]
                if len(ic) and len(ix):
                    ax.plot(
                        [pc[ic[0], 0], pc[ix[0], 0]],
                        [pc[ic[0], 1], pc[ix[0], 1]],
                        c=COLORS[cond],
                        lw=0.7,
                        alpha=0.35,
                        zorder=1,
                    )
        ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
        ax.set_title(
            "Conditioning latents: clean vs perturbed\n"
            "lines join each perturbed latent to its own clean frame",
            fontsize=11,
        )
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.15)
        fig.tight_layout()
        fig.savefig(out / "latent_pca.png", dpi=130)
        print(f"-> {out / 'latent_pca.png'}")
    except Exception as e:  # the plot is for looking at; the json is the result
        print(f"plot skipped: {e}")

    dst = write_json(
        out / "latent_geometry.json",
        {
            "within_condition_spread": within,
            "displacement_from_own_clean": moved,
            "pca_explained": ev.tolist(),
            "n_latents": int(z.shape[0]),
            "latent_dims": int(z.shape[1]),
        },
        default=float,
    )
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
