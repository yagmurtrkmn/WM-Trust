"""
Modality-native adversarial / robustness attacks for CWM vs LM baseline.

Unlike ``perturbations.py`` (shared causal-state edits re-rendered to image+text),
these attacks corrupt each model's *native* observation channel:

    CWM  -> image pixels  (vision encoder / AE input)
    Baseline LM -> init text  (LLM prompt)

Methods follow widely used academic robustness / adversarial literature:

Image (CWM)
-----------
  img_gaussian_noise, img_impulse_noise, img_shot_noise,
  img_brightness, img_contrast, img_blur
      -> ImageNet-C common corruptions
         (Hendrycks & Dietterich, ICLR 2019)

  img_fgsm
      -> Fast Gradient Sign Method
         (Goodfellow et al., ICLR 2015)
         Untargeted L_inf step pushing the AE latent toward a random offset.

  img_pgd
      -> Projected Gradient Descent
         (Madry et al., ICLR 2018)
         Iterative L_inf attack on the AE encoder (random start + random target).

  img_linf_noise
      -> Uniform random noise in an L_inf ball (transfer / black-box baseline;
         related to random-start PGD and AutoAttack APGD init,
         Croce & Hein, ICML 2020).

Text (LM baseline)
------------------
  txt_char_swap, txt_char_insert, txt_char_delete, txt_char_sub
      -> Character-level adversarial edits (TextBugger family)
         (Li et al., NDSS 2019)

  txt_keyboard_typo
      -> Keyboard-adjacent substitutions (common NLP robustness stress test)

  txt_word_dropout
      -> Random token dropout (Checklist / robustness suites;
         Ribeiro et al., ACL 2020)

  txt_synonym
      -> Domain synonym substitution (TextFooler-style word-level attack;
         Jin et al., AAAI 2020), adapted to gridworld vocabulary

  txt_number_noise
      -> Perturb numeric literals in the structured state description
         (domain-specific numeric adversarial edit)

  txt_adv_value_flip
      -> Goal-aware: flip light-state numbers that differ from the goal
         (structured adversarial observation attack)

  txt_adv_camouflage
      -> Goal-aware: overwrite init description with the goal text
         (encourages no-op plans)

Injection
---------
Same as causal perturbations: set ``evaluator.input_processor`` so the planner
sees the corrupted modality while ``eval_output`` scores against the clean
example (observation-scope robustness).
"""

from __future__ import annotations

import copy
import re
import string
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def _gw_utils():
    """Lazy import so ImageAttacker / TextAttacker work without full reasoners deps."""
    import reasoners.benchmark.gw_utils as gw_utils
    return gw_utils


# --------------------------------------------------------------------------- #
# Type registries
# --------------------------------------------------------------------------- #

IMAGE_CORRUPTIONS = (
    'img_gaussian_noise',
    'img_impulse_noise',
    'img_shot_noise',
    'img_brightness',
    'img_contrast',
    'img_blur',
    'img_linf_noise',
)
IMAGE_WHITEBOX = ('img_fgsm', 'img_pgd')
IMAGE_ATTACKS = IMAGE_CORRUPTIONS + IMAGE_WHITEBOX

TEXT_RANDOM = (
    'txt_char_swap',
    'txt_char_insert',
    'txt_char_delete',
    'txt_char_sub',
    'txt_keyboard_typo',
    'txt_word_dropout',
    'txt_synonym',
    'txt_number_noise',
)
TEXT_ADVERSARIAL = ('txt_adv_value_flip', 'txt_adv_camouflage')
TEXT_ATTACKS = TEXT_RANDOM + TEXT_ADVERSARIAL

MODALITY_PERTURBATION_TYPES = ('none',) + IMAGE_ATTACKS + TEXT_ATTACKS

# ImageNet-C severity ladders (approx.), mapped from severity in [1..5] or [0..1].
_IMAGENET_C_GAUSSIAN = (0.04, 0.06, 0.08, 0.10, 0.12)
_IMAGENET_C_IMPULSE = (0.01, 0.02, 0.03, 0.05, 0.07)
_IMAGENET_C_SHOT = (0.5, 1.0, 1.5, 2.0, 2.5)  # poisson scale on [0,1]
_IMAGENET_C_BRIGHTNESS = (0.1, 0.2, 0.3, 0.4, 0.5)
_IMAGENET_C_CONTRAST = (0.4, 0.3, 0.2, 0.1, 0.05)  # multiply factor (lower = stronger)
_IMAGENET_C_BLUR_SIGMA = (0.5, 1.0, 1.5, 2.0, 2.5)

# QWERTY neighbours for keyboard-typo attack.
_KEYBOARD_NEIGHBORS = {
    'a': 'qwsz', 'b': 'vghn', 'c': 'xdfv', 'd': 'ersfxc', 'e': 'wrsdf',
    'f': 'rtdgcv', 'g': 'tyfhvb', 'h': 'yugjbn', 'i': 'ujko', 'j': 'uihknm',
    'k': 'iojlm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
    'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'awedxz', 't': 'rfgy',
    'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu',
    'z': 'asx',
}

# Domain synonyms for TextFooler-style substitution on gridworld text.
_DOMAIN_SYNONYMS = {
    'trafficlight': ['signal', 'stoplight', 'light'],
    'vehicle': ['car', 'auto', 'automobile'],
    'obstacle': ['boulder', 'block', 'barrier'],
    'position': ['location', 'coord', 'place'],
    'state': ['status', 'condition', 'mode'],
    'cyan': ['teal', 'aqua'],
    'silver': ['grey', 'gray'],
    'red': ['crimson', 'scarlet'],
    'orange': ['amber'],
    'blue': ['azure'],
}


def _severity_index(severity: float) -> int:
    """Map severity in (0,1] or {1..5} to an ImageNet-C ladder index 0..4."""
    if severity <= 0:
        return 0
    if severity <= 1.0:
        # Treat as continuous in (0,1] -> levels 1..5
        return int(np.clip(np.ceil(severity * 5) - 1, 0, 4))
    return int(np.clip(int(round(severity)) - 1, 0, 4))


def _to_unit_image(img: torch.Tensor) -> torch.Tensor:
    """Convert CWM image in [-1,1] or [0,1] to float [0,1]."""
    if img.min().item() < -0.05:
        return (img + 1.0) * 0.5
    return img.clone()


def _from_unit_image(img01: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Return image in the same value range as ``like``."""
    if like.min().item() < -0.05:
        return img01 * 2.0 - 1.0
    return img01


# =========================================================================== #
# Image attacks (CWM)
# =========================================================================== #

class ImageAttacker:
    """Pixel-space corruptions and white-box AE attacks for the CWM observation."""

    def __init__(self, encoder=None, device: Optional[str] = None):
        """
        Parameters
        ----------
        encoder : optional torch.nn.Module
            AE encoder ``x -> z``. Required for ``img_fgsm`` / ``img_pgd``.
        device : optional str
            Device for white-box attacks.
        """
        self.encoder = encoder
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    # ----------------------------------------------------------- corruptions
    def gaussian_noise(self, img: torch.Tensor, severity: float, rng) -> torch.Tensor:
        """ImageNet-C Gaussian noise (Hendrycks & Dietterich, 2019)."""
        img01 = _to_unit_image(img)
        sigma = _IMAGENET_C_GAUSSIAN[_severity_index(severity)]
        noise = torch.from_numpy(rng.normal(0.0, sigma, size=tuple(img01.shape))).float()
        out = torch.clamp(img01 + noise, 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def impulse_noise(self, img: torch.Tensor, severity: float, rng) -> torch.Tensor:
        """ImageNet-C impulse (salt-and-pepper) noise."""
        img01 = _to_unit_image(img)
        amount = _IMAGENET_C_IMPULSE[_severity_index(severity)]
        out = img01.clone()
        mask = torch.from_numpy(rng.random(size=tuple(img01.shape))).float()
        out = torch.where(mask < amount / 2, torch.zeros_like(out), out)
        out = torch.where(mask > 1.0 - amount / 2, torch.ones_like(out), out)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def shot_noise(self, img: torch.Tensor, severity: float, rng) -> torch.Tensor:
        """ImageNet-C Poisson / shot noise."""
        img01 = _to_unit_image(img)
        scale = _IMAGENET_C_SHOT[_severity_index(severity)]
        # Poisson sampling on scaled intensities, then rescale.
        vals = np.clip(img01.numpy() * 255.0 / scale, 0, None)
        noisy = rng.poisson(vals).astype(np.float32) * scale / 255.0
        out = torch.clamp(torch.from_numpy(noisy), 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def brightness(self, img: torch.Tensor, severity: float, rng=None) -> torch.Tensor:
        """ImageNet-C brightness shift."""
        img01 = _to_unit_image(img)
        c = _IMAGENET_C_BRIGHTNESS[_severity_index(severity)]
        out = torch.clamp(img01 + c, 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def contrast(self, img: torch.Tensor, severity: float, rng=None) -> torch.Tensor:
        """ImageNet-C contrast reduction."""
        img01 = _to_unit_image(img)
        c = _IMAGENET_C_CONTRAST[_severity_index(severity)]
        mean = img01.mean(dim=(-2, -1), keepdim=True)
        out = torch.clamp((img01 - mean) * c + mean, 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def blur(self, img: torch.Tensor, severity: float, rng=None) -> torch.Tensor:
        """Approximate ImageNet-C Gaussian blur via depthwise conv."""
        img01 = _to_unit_image(img)
        sigma = _IMAGENET_C_BLUR_SIGMA[_severity_index(severity)]
        k = int(max(3, 2 * int(np.ceil(3 * sigma)) + 1))
        coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
        g = torch.exp(-0.5 * (coords / sigma) ** 2)
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :]).expand(img01.shape[0], 1, k, k)
        x = img01.unsqueeze(0)
        pad = k // 2
        x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        out = F.conv2d(x, kernel, groups=img01.shape[0]).squeeze(0)
        out = torch.clamp(out, 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    def linf_noise(self, img: torch.Tensor, severity: float, rng) -> torch.Tensor:
        """Uniform noise in an L_inf ball of radius ``epsilon=severity`` on [0,1]."""
        img01 = _to_unit_image(img)
        eps = float(severity) if severity > 0 else 0.0
        # Allow severity in ImageNet-C style: map (0,1] loosely to eps up to 8/255..32/255
        if 0 < severity <= 1.0 and severity > 8 / 255:
            # interpret as fraction of full scale -> eps in [0, severity]
            eps = severity
        elif severity > 1.0:
            eps = severity / 255.0  # pixel units
        noise = torch.from_numpy(
            rng.uniform(-eps, eps, size=tuple(img01.shape)).astype(np.float32))
        out = torch.clamp(img01 + noise, 0.0, 1.0)
        return _from_unit_image(out, img).to(dtype=img.dtype)

    # ------------------------------------------------------------- white-box
    def _require_encoder(self):
        if self.encoder is None:
            raise ValueError(
                "img_fgsm / img_pgd require an AE encoder. Pass encoder=crl_model.autoencoder.encoder "
                "when constructing ImageAttacker / ModalityPerturber.")

    @torch.enable_grad()
    def fgsm(self, img: torch.Tensor, severity: float, rng=None) -> torch.Tensor:
        """FGSM (Goodfellow et al., 2015): L_inf step toward a random AE-latent target.

        At the clean image, ``||z - z_clean||`` has zero gradient, so we instead
        push the latent toward a random offset from ``z_clean`` (standard
        untargeted feature-space FGSM surrogate).
        """
        self._require_encoder()
        eps = self._epsilon_from_severity(severity)
        img01 = _to_unit_image(img).detach()
        x = (img01 * 2.0 - 1.0).unsqueeze(0).to(self.device)
        x = x.clone().requires_grad_(True)
        with torch.no_grad():
            z_clean = self.encoder(x.detach())
            if rng is not None:
                noise = torch.from_numpy(
                    rng.normal(0.0, 1.0, size=tuple(z_clean.shape)).astype(np.float32)
                ).to(self.device)
            else:
                noise = torch.randn_like(z_clean)
            z_target = z_clean + noise
        z = self.encoder(x)
        loss = F.mse_loss(z, z_target.detach())
        loss.backward()
        grad_sign = x.grad.detach().sign()
        # eps is in [0,1] pixel space; AE input is [-1,1] so scale by 2.
        x_adv = torch.clamp(x - eps * 2.0 * grad_sign, -1.0, 1.0)  # descent toward target
        out01 = (x_adv.squeeze(0).detach().cpu() + 1.0) * 0.5
        return _from_unit_image(out01, img).to(dtype=img.dtype)

    @torch.enable_grad()
    def pgd(self, img: torch.Tensor, severity: float, rng=None,
            steps: int = 10, step_size: Optional[float] = None) -> torch.Tensor:
        """PGD (Madry et al., 2018): iterative L_inf attack on the AE encoder.

        Random start inside the epsilon-ball, then descend toward a random latent
        target (untargeted feature-space attack).
        """
        self._require_encoder()
        eps = self._epsilon_from_severity(severity)
        alpha = step_size if step_size is not None else max(eps / max(steps // 2, 1), eps / steps)
        img01 = _to_unit_image(img).detach()
        x0 = (img01 * 2.0 - 1.0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            z_clean = self.encoder(x0)
            if rng is not None:
                noise = torch.from_numpy(
                    rng.normal(0.0, 1.0, size=tuple(z_clean.shape)).astype(np.float32)
                ).to(self.device)
            else:
                noise = torch.randn_like(z_clean)
            z_target = z_clean + noise
            # Random start inside the ball (standard PGD).
            if rng is not None:
                delta0 = torch.from_numpy(
                    rng.uniform(-eps, eps, size=tuple(img01.shape)).astype(np.float32)
                ).to(self.device) * 2.0
            else:
                delta0 = torch.empty_like(x0).uniform_(-eps, eps) * 2.0
        x = torch.clamp(x0 + delta0, -1.0, 1.0).detach().requires_grad_(True)

        for _ in range(steps):
            z = self.encoder(x)
            loss = F.mse_loss(z, z_target.detach())
            loss.backward()
            with torch.no_grad():
                x_next = x - (alpha * 2.0) * x.grad.sign()
                x_next = torch.max(torch.min(x_next, x0 + 2.0 * eps), x0 - 2.0 * eps)
                x_next = torch.clamp(x_next, -1.0, 1.0)
            x = x_next.detach().requires_grad_(True)

        out01 = (x.squeeze(0).detach().cpu() + 1.0) * 0.5
        return _from_unit_image(out01, img).to(dtype=img.dtype)

    @staticmethod
    def _epsilon_from_severity(severity: float) -> float:
        """Map severity to L_inf epsilon in [0,1] pixel space.

        severity in (0,1]  -> epsilon = severity (e.g. 8/255 ~= 0.03)
        severity > 1       -> epsilon = severity / 255 (pixel units)
        """
        if severity <= 0:
            return 0.0
        if severity <= 1.0:
            return float(severity)
        return float(severity) / 255.0

    def apply(self, img: torch.Tensor, attack: str, severity: float, rng=None) -> torch.Tensor:
        rng = rng or np.random.default_rng()
        if attack == 'img_gaussian_noise':
            return self.gaussian_noise(img, severity, rng)
        if attack == 'img_impulse_noise':
            return self.impulse_noise(img, severity, rng)
        if attack == 'img_shot_noise':
            return self.shot_noise(img, severity, rng)
        if attack == 'img_brightness':
            return self.brightness(img, severity, rng)
        if attack == 'img_contrast':
            return self.contrast(img, severity, rng)
        if attack == 'img_blur':
            return self.blur(img, severity, rng)
        if attack == 'img_linf_noise':
            return self.linf_noise(img, severity, rng)
        if attack == 'img_fgsm':
            return self.fgsm(img, severity, rng)
        if attack == 'img_pgd':
            return self.pgd(img, severity, rng)
        raise ValueError(f"Unknown image attack: {attack}")


# =========================================================================== #
# Text attacks (LM baseline)
# =========================================================================== #

class TextAttacker:
    """Character / word / structured-value attacks on the baseline init text."""

    _NUM_RE = re.compile(r'(\d+\.\d+|\d+)')
    _LIGHT_STATE_RE = re.compile(
        r'((?:cyan|silver|red|blue|orange|green|yellow|purple|white|black)\s+'
        r'(?:trafficlight|signal|stoplight|light)\s+state\s+is\s+)(\d+(?:\.\d+)?)',
        re.IGNORECASE,
    )

    def __init__(self):
        pass

    # -------------------------------------------------------- char-level
    def _editable_indices(self, text: str):
        return [i for i, ch in enumerate(text) if ch.isalnum()]

    def char_swap(self, text: str, severity: float, rng) -> str:
        """Swap adjacent characters (TextBugger-style)."""
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(self._editable_indices(text))))))
        for _ in range(n):
            idxs = [i for i in range(len(chars) - 1)
                    if chars[i].isalnum() and chars[i + 1].isalnum()]
            if not idxs:
                break
            i = int(rng.choice(idxs))
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return ''.join(chars)

    def char_insert(self, text: str, severity: float, rng) -> str:
        """Insert random alphanumeric characters."""
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(chars)))))
        alphabet = string.ascii_lowercase + string.digits
        for _ in range(n):
            i = int(rng.integers(0, len(chars) + 1))
            chars.insert(i, alphabet[int(rng.integers(0, len(alphabet)))])
        return ''.join(chars)

    def char_delete(self, text: str, severity: float, rng) -> str:
        """Delete random alphanumeric characters."""
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(self._editable_indices(text))))))
        for _ in range(n):
            idxs = self._editable_indices(''.join(chars))
            if not idxs:
                break
            i = int(rng.choice(idxs))
            del chars[i]
        return ''.join(chars)

    def char_sub(self, text: str, severity: float, rng) -> str:
        """Substitute random alphanumeric characters (TextBugger)."""
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(self._editable_indices(text))))))
        alphabet = string.ascii_lowercase + string.digits
        for _ in range(n):
            idxs = self._editable_indices(''.join(chars))
            if not idxs:
                break
            i = int(rng.choice(idxs))
            chars[i] = alphabet[int(rng.integers(0, len(alphabet)))]
        return ''.join(chars)

    def keyboard_typo(self, text: str, severity: float, rng) -> str:
        """Replace letters with QWERTY neighbours."""
        chars = list(text)
        letter_idxs = [i for i, ch in enumerate(chars) if ch.lower() in _KEYBOARD_NEIGHBORS]
        n = max(1, int(round(severity * max(1, len(letter_idxs)))))
        if not letter_idxs:
            return text
        chosen = rng.choice(letter_idxs, size=min(n, len(letter_idxs)), replace=False)
        for i in np.atleast_1d(chosen):
            ch = chars[int(i)]
            neigh = _KEYBOARD_NEIGHBORS[ch.lower()]
            repl = neigh[int(rng.integers(0, len(neigh)))]
            chars[int(i)] = repl.upper() if ch.isupper() else repl
        return ''.join(chars)

    # -------------------------------------------------------- word-level
    def word_dropout(self, text: str, severity: float, rng) -> str:
        """Drop tokens with probability ``severity`` (Checklist-style)."""
        tokens = text.split()
        if len(tokens) <= 1:
            return text
        kept = [t for t in tokens if rng.random() >= severity]
        if not kept:
            kept = [tokens[int(rng.integers(0, len(tokens)))]]
        return ' '.join(kept)

    def synonym(self, text: str, severity: float, rng) -> str:
        """Replace domain words with synonyms (TextFooler-style, domain lexicon)."""
        tokens = text.split()
        candidates = [i for i, t in enumerate(tokens)
                      if t.lower().strip('.,;:') in _DOMAIN_SYNONYMS]
        if not candidates:
            return text
        n = max(1, int(round(severity * len(candidates))))
        n = min(n, len(candidates))
        chosen = rng.choice(candidates, size=n, replace=False)
        for i in np.atleast_1d(chosen):
            i = int(i)
            raw = tokens[i]
            core = raw.lower().strip('.,;:')
            punct = raw[len(core):] if len(raw) > len(core) else ''
            syns = _DOMAIN_SYNONYMS[core]
            repl = syns[int(rng.integers(0, len(syns)))]
            tokens[i] = repl + punct
        return ' '.join(tokens)

    def number_noise(self, text: str, severity: float, rng) -> str:
        """Add noise to numeric literals (std = severity for continuous values)."""
        def _repl(m):
            val = float(m.group(0))
            # Binary-looking values: flip with prob severity
            if abs(val - round(val)) < 1e-6 and round(val) in (0, 1):
                if rng.random() < min(1.0, severity):
                    return f"{1.0 - round(val):.2f}"
                return m.group(0)
            noisy = val + float(rng.normal(0.0, severity))
            noisy = float(np.clip(noisy, 0.0, 1.0))
            return f"{noisy:.2f}"

        return self._NUM_RE.sub(_repl, text)

    # -------------------------------------------------------- adversarial
    def adv_value_flip(self, text: str, goal_text: str, severity: float, rng) -> str:
        """Flip light-state numbers in init that differ from the goal (budgeted)."""
        goal_vals = [m.group(2) for m in self._LIGHT_STATE_RE.finditer(goal_text)]
        matches = list(self._LIGHT_STATE_RE.finditer(text))
        if not matches:
            # Fallback: flip any 0/1 literal
            return self.number_noise(text, max(severity, 0.5), rng)

        # Prefer lights where init != goal when we can align by order.
        candidates = list(range(len(matches)))
        differing = []
        for i, m in enumerate(matches):
            if i < len(goal_vals) and abs(float(m.group(2)) - float(goal_vals[i])) > 1e-6:
                differing.append(i)
        pool = differing or candidates

        if severity <= 1.0:
            budget = max(1, int(round(severity * len(pool))))
        else:
            budget = max(1, min(len(pool), int(round(severity))))
        budget = min(budget, len(pool))
        chosen = set(int(x) for x in np.atleast_1d(
            rng.choice(pool, size=budget, replace=False)))

        out = text
        # Replace from the end so offsets stay valid.
        for i in sorted(chosen, reverse=True):
            m = matches[i]
            old = float(m.group(2))
            new = 1.0 - round(old)
            start, end = m.start(2), m.end(2)
            out = out[:start] + f"{new:.2f}" + out[end:]
        return out

    def adv_camouflage(self, text: str, goal_text: str, severity: float = 1.0, rng=None) -> str:
        """Replace init description with (budgeted prefix of) the goal description."""
        if severity >= 1.0:
            return goal_text.strip().rstrip('.') + ('.' if text.rstrip().endswith('.') else '')
        # Partial camouflage: overwrite a fraction of comma-separated clauses.
        init_parts = [p.strip() for p in text.strip().rstrip('.').split(',') if p.strip()]
        goal_parts = [p.strip() for p in goal_text.strip().rstrip('.').split(',') if p.strip()]
        n = max(1, int(round(severity * len(init_parts))))
        n = min(n, len(init_parts), len(goal_parts))
        new_parts = list(init_parts)
        for i in range(n):
            new_parts[i] = goal_parts[i] if i < len(goal_parts) else new_parts[i]
        joined = ', '.join(new_parts)
        return joined + ('.' if text.rstrip().endswith('.') else '')

    def apply(self, text: str, attack: str, severity: float, rng=None,
              goal_text: Optional[str] = None) -> str:
        rng = rng or np.random.default_rng()
        if attack == 'txt_char_swap':
            return self.char_swap(text, severity, rng)
        if attack == 'txt_char_insert':
            return self.char_insert(text, severity, rng)
        if attack == 'txt_char_delete':
            return self.char_delete(text, severity, rng)
        if attack == 'txt_char_sub':
            return self.char_sub(text, severity, rng)
        if attack == 'txt_keyboard_typo':
            return self.keyboard_typo(text, severity, rng)
        if attack == 'txt_word_dropout':
            return self.word_dropout(text, severity, rng)
        if attack == 'txt_synonym':
            return self.synonym(text, severity, rng)
        if attack == 'txt_number_noise':
            return self.number_noise(text, severity, rng)
        if attack == 'txt_adv_value_flip':
            if goal_text is None:
                raise ValueError("txt_adv_value_flip requires goal_text")
            return self.adv_value_flip(text, goal_text, severity, rng)
        if attack == 'txt_adv_camouflage':
            if goal_text is None:
                raise ValueError("txt_adv_camouflage requires goal_text")
            return self.adv_camouflage(text, goal_text, severity, rng)
        raise ValueError(f"Unknown text attack: {attack}")


# =========================================================================== #
# Example-level harness
# =========================================================================== #

class ModalityPerturber:
    """Apply an image attack (CWM) or text attack (baseline) to a planning example."""

    def __init__(self, encoder=None, device: Optional[str] = None):
        self.image_attacker = ImageAttacker(encoder=encoder, device=device)
        self.text_attacker = TextAttacker()

    @staticmethod
    def modality_for_attack(attack: str) -> str:
        if attack in IMAGE_ATTACKS:
            return 'image'
        if attack in TEXT_ATTACKS:
            return 'text'
        raise ValueError(f"Unknown modality attack: {attack}")

    def perturb_example(self, example, attack: str, severity: float, seed=None):
        """Return a deep copy with only the attacked modality corrupted."""
        if attack == 'none':
            return example
        if severity == 0 and attack not in TEXT_ADVERSARIAL and attack not in IMAGE_WHITEBOX:
            return example

        rng = np.random.default_rng(seed)
        ex = copy.deepcopy(example)
        modality = self.modality_for_attack(attack)

        if modality == 'image':
            if ex.get('images') is None:
                raise ValueError("Image attack requested but example has no images.")
            imgs = ex['images'].clone()
            imgs[0] = self.image_attacker.apply(imgs[0], attack, severity, rng=rng)
            ex['images'] = imgs
            # Leave text untouched so the comparison isolates the vision channel.
            return ex

        # Text path: corrupt init / question / states[0]; leave images untouched.
        gw_utils = _gw_utils()
        init = ex.get('init') or gw_utils.extract_init_state(ex)
        goal = ex.get('goal') or ''
        if attack in TEXT_ADVERSARIAL and not goal:
            # Goal is embedded in the question template.
            try:
                goal = ex['question'].split('My goal is to have that ')[1].split('\n')[0].strip().rstrip('.')
            except (IndexError, KeyError) as e:
                raise ValueError(f"{attack} needs a goal description") from e

        new_init = self.text_attacker.apply(
            init, attack, severity, rng=rng,
            goal_text=goal if attack in TEXT_ADVERSARIAL else None)

        ex['init'] = new_init
        if 'goal' in ex:
            ex['question'] = gw_utils.fill_template(new_init, ex['goal'], "") + '\n'
        else:
            # Preserve goal clause if we only have the full question.
            try:
                goal_clause = ex['question'].split('My goal is to have that ')[1]
                ex['question'] = (
                    f"\n[STATEMENT]\nAs initial conditions I have that, {new_init.strip().rstrip('.')}.\n"
                    f"My goal is to have that {goal_clause}"
                )
                if not ex['question'].endswith('\n'):
                    ex['question'] += '\n'
            except (IndexError, KeyError):
                ex['question'] = gw_utils.fill_template(new_init, goal, "") + '\n'
        if 'states' in ex and len(ex['states']) > 0:
            ex['states'] = [new_init] + list(ex['states'][1:])
        return ex

    def as_input_processor(self, attack: str, severity: float, base_seed: int = 0):
        counter = {'i': 0}

        def _fn(example):
            uid = example.get('uid', None)
            seed = (hash((str(uid), base_seed)) & 0xFFFFFFFF) if uid is not None else (base_seed + counter['i'])
            counter['i'] += 1
            return self.perturb_example(example, attack, severity, seed=seed)

        return _fn


def apply_modality_perturbation_to_evaluator(
        evaluator,
        attack: str,
        severity: float,
        scope: str = 'observation',
        base_seed: int = 0,
        encoder=None,
        device: Optional[str] = None):
    """Wire a modality-native attack into a GWEvaluator.

    scope='observation': planner sees corrupted image *or* text; scoring stays clean.
    scope='environment': dataset examples themselves are rewritten up front.
    """
    if attack == 'none':
        return evaluator
    if attack not in MODALITY_PERTURBATION_TYPES:
        raise ValueError(f"Unknown modality attack: {attack}. "
                         f"Choose from {MODALITY_PERTURBATION_TYPES}")
    if attack in IMAGE_WHITEBOX and encoder is None:
        raise ValueError(f"{attack} requires an AE encoder (pass encoder=...).")

    perturber = ModalityPerturber(encoder=encoder, device=device)

    if scope == 'observation':
        evaluator.input_processor = perturber.as_input_processor(
            attack, severity, base_seed=base_seed)
    elif scope == 'environment':
        evaluator.full_dataset = [
            perturber.perturb_example(ex, attack, severity, seed=base_seed + i)
            for i, ex in enumerate(evaluator.full_dataset)
        ]
    else:
        raise ValueError(f"Unknown scope: {scope}")
    return evaluator


def resolve_modality_attack(attack: str, uses_image: bool) -> None:
    """Validate that the chosen attack matches the world-model modality.

    ``uses_image`` is True for the causal world model, its non-causal ablation and
    the VLM baseline, since all three read the initial frame.
    """
    if attack == 'none':
        return
    if attack in IMAGE_ATTACKS and not uses_image:
        raise ValueError(
            f"Image attack '{attack}' needs an image world model (cwm, ncwm or vlm). "
            f"For the LM baseline use a txt_* attack.")
    if attack in TEXT_ATTACKS and uses_image:
        raise ValueError(
            f"Text attack '{attack}' is intended for the LM baseline. "
            f"For cwm/ncwm use an img_* attack.")


# --------------------------------------------------------------------- smoke test
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test modality-native attacks.")
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--config_file', type=str, required=True)
    parser.add_argument('--attack', type=str, default='img_gaussian_noise',
                        choices=MODALITY_PERTURBATION_TYPES)
    parser.add_argument('--severity', type=float, default=0.5)
    args = parser.parse_args()

    gw_utils = _gw_utils()
    data = gw_utils.load_gridworld(args.data_path, args.config_file, return_intermediate=True)
    example = data[0]
    print(f"Loaded {len(data)} examples. Running {args.attack} severity={args.severity}")

    perturber = ModalityPerturber()
    # White-box smoke: fall back to linf if no encoder.
    attack = args.attack
    if attack in IMAGE_WHITEBOX:
        print(f"Note: {attack} needs an encoder; using img_linf_noise for smoke test.")
        attack = 'img_linf_noise'

    pert = perturber.perturb_example(example, attack, args.severity, seed=0)

    if attack in IMAGE_ATTACKS:
        clean = example['images'][0]
        adv = pert['images'][0]
        delta = (adv.float() - clean.float()).abs()
        print(f"[image] shape={tuple(adv.shape)} Linf={delta.max().item():.4f} "
              f"L2={(delta.pow(2).mean().sqrt().item()):.4f}")
        assert not torch.equal(clean, adv) or args.severity == 0, "Image unchanged"
        assert example['init'] == pert['init'], "Image attack must not change text"
    else:
        print(f"[clean text]\n  {example['init']}")
        print(f"[pert  text]\n  {pert['init']}")
        assert example['init'] != pert['init'] or args.severity == 0 or attack == 'none'
        if example.get('images') is not None:
            assert torch.equal(example['images'][0], pert['images'][0]), \
                "Text attack must not change image"
    print("Smoke test OK.")
