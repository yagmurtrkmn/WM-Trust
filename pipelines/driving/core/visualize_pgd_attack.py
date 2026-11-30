"""
Visualize PGD adversarial attack alongside Vista model outputs.

Produces a side-by-side panel:
  1. Clean frame        - original nuScenes input frame
  2. Noise (amplified)  - (adv - clean) * amp_factor, centered at gray
  3. Adversarial frame  - clean + noise, what the model actually sees
  4. Vista(clean)       - Vista's prediction from the clean input   [optional]
  5. Vista(adversarial) - Vista's prediction from the adversarial input [optional]
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from wmtrust import paths as wm_paths


def _prep_image(t: torch.Tensor) -> np.ndarray:
    img = t.detach().cpu().float()
    if img.min() < -1e-3:
        img = (img + 1.0) / 2.0
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def _prep_noise(noise: torch.Tensor, amp_factor: float) -> np.ndarray:
    n = (noise.detach().cpu().float() * amp_factor + 1.0) / 2.0
    return n.clamp(0, 1).permute(1, 2, 0).numpy()


def visualize_pgd_attack(
    clean_frame: torch.Tensor,
    adv_frame: torch.Tensor,
    vista_clean: torch.Tensor = None,
    vista_adv: torch.Tensor = None,
    amp_factor: float = 15.0,
    save_path: str = "pgd_attack_panel.png",
):
    noise = adv_frame - clean_frame
    panels = [
        (_prep_image(clean_frame), "Clean frame"),
        (_prep_noise(noise, amp_factor), f"Noise ×{amp_factor:.0f} (amplified)"),
        (_prep_image(adv_frame), "Adversarial frame"),
    ]
    if vista_clean is not None:
        panels.append((_prep_image(vista_clean), "Vista(clean)"))
    if vista_adv is not None:
        panels.append((_prep_image(vista_adv), "Vista(adversarial)"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    import argparse
    import json
    import os
    import sys

    p = argparse.ArgumentParser()
    p.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    p.add_argument("--nuscenes_root", required=True)
    p.add_argument("--pgd_eps", type=float, default=8.0)
    p.add_argument("--pgd_alpha", type=float, default=1.0)
    p.add_argument("--pgd_steps", type=int, default=10)
    p.add_argument("--out", default="pgd_attack_panel.png")
    args = p.parse_args()

    sys.path.insert(0, args.vista_dir)
    import init_proj_path  # noqa
    from sample_utils import init_model, set_lowvram_mode
    set_lowvram_mode(True)

    model = init_model({
        "config": os.path.join(args.vista_dir, "configs/inference/vista.yaml"),
        "ckpt": os.path.join(args.vista_dir, "ckpts/vista.safetensors"),
    })

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from attack_objectives import pgd_attack

    with open(os.path.join(args.vista_dir, "annos/nuScenes_val.json")) as f:
        all_scenes = json.load(f)
    scene = next(s for s in all_scenes
                 if os.path.exists(os.path.join(args.nuscenes_root, s["frames"][0])))

    from PIL import Image as PILImage
    from torchvision import transforms
    to_t = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x * 2.0 - 1.0)])
    img = PILImage.open(os.path.join(args.nuscenes_root, scene["frames"][0])).convert("RGB").resize((1024, 576), PILImage.LANCZOS)
    clean_frame = to_t(img).unsqueeze(0).cuda()

    adv_frame = pgd_attack(model, clean_frame,
                           eps=args.pgd_eps / 255.0, alpha=args.pgd_alpha / 255.0,
                           n_steps=args.pgd_steps)
    linf = (adv_frame - clean_frame).abs().max().item() * 255.0 / 2.0
    print(f"L-inf perturbation: {linf:.3f}/255")

    visualize_pgd_attack(clean_frame[0], adv_frame[0], save_path=args.out)
