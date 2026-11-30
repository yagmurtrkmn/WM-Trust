"""
Save before / after / difference images for CWM image attacks.

No Torch. No reasoners. No transformers.
Uses only NumPy + Pillow (+ optional gridworld sprites for demo scenes).

``.pth`` trajectories are loaded via a ZIP/pickle stub (Torch-free).

Examples
--------
python examples/gridworld/visualize_attacks.py \\
  --attack img_gaussian_noise --severity 0.6 --out_dir attack_previews

python examples/gridworld/visualize_attacks.py \\
  --data_path examples/gridworld/data/step_4.pth \\
  --attack img_gaussian_noise --severity 0.6 --example_index 0
"""

from __future__ import annotations

import argparse
import io
import os
import pickle
import sys
import zipfile
from typing import List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_GEN = os.path.abspath(os.path.join(_HERE, '../../../data_generation'))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_IMAGENET_C_GAUSSIAN = (0.04, 0.06, 0.08, 0.10, 0.12)
_IMAGENET_C_IMPULSE = (0.01, 0.02, 0.03, 0.05, 0.07)
_IMAGENET_C_SHOT = (0.5, 1.0, 1.5, 2.0, 2.5)
_IMAGENET_C_BRIGHTNESS = (0.1, 0.2, 0.3, 0.4, 0.5)
_IMAGENET_C_CONTRAST = (0.4, 0.3, 0.2, 0.1, 0.05)
_IMAGENET_C_BLUR_SIGMA = (0.5, 1.0, 1.5, 2.0, 2.5)

IMAGE_CORRUPTIONS = (
    'img_gaussian_noise',
    'img_impulse_noise',
    'img_shot_noise',
    'img_brightness',
    'img_contrast',
    'img_blur',
    'img_linf_noise',
)
IMAGE_ATTACKS = IMAGE_CORRUPTIONS  # white-box omitted on purpose (needs working Torch)


def _severity_index(severity: float) -> int:
    if severity <= 0:
        return 0
    if severity <= 1.0:
        return int(np.clip(np.ceil(severity * 5) - 1, 0, 4))
    return int(np.clip(int(round(severity)) - 1, 0, 4))


def to_unit01(img_chw: np.ndarray) -> np.ndarray:
    x = img_chw.astype(np.float32)
    if x.min() < -0.05:
        x = (x + 1.0) * 0.5
    return np.clip(x, 0.0, 1.0)


def from_unit01(img01: np.ndarray, like: np.ndarray) -> np.ndarray:
    if like.min() < -0.05:
        return img01 * 2.0 - 1.0
    return img01


def chw_to_uint8_hwc(img_chw: np.ndarray) -> np.ndarray:
    x = to_unit01(img_chw)
    return (np.transpose(x, (1, 2, 0)) * 255.0).round().clip(0, 255).astype(np.uint8)


def abs_diff_uint8(clean: np.ndarray, attacked: np.ndarray, amplify: float = 1.0) -> np.ndarray:
    c = chw_to_uint8_hwc(clean).astype(np.float32)
    a = chw_to_uint8_hwc(attacked).astype(np.float32)
    return np.clip(np.abs(a - c) * amplify, 0, 255).astype(np.uint8)


def save_image(arr_hwc: np.ndarray, path: str) -> str:
    from PIL import Image
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    Image.fromarray(arr_hwc).save(path)
    return path


def make_panel(images: Sequence[np.ndarray], labels: Sequence[str],
               pad: int = 8, label_h: int = 28) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    h = max(im.shape[0] for im in images)
    w = sum(im.shape[1] for im in images) + pad * (len(images) + 1)
    canvas = Image.new('RGB', (w, h + label_h + pad), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    x = pad
    for im, label in zip(images, labels):
        canvas.paste(Image.fromarray(im), (x, label_h))
        draw.text((x, 6), label, fill=(20, 20, 20), font=font)
        x += im.shape[1] + pad
    return np.asarray(canvas)


def _gaussian_blur_chw(img01: np.ndarray, sigma: float) -> np.ndarray:
    k = int(max(3, 2 * int(np.ceil(3 * sigma)) + 1))
    coords = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
    g = np.exp(-0.5 * (coords / sigma) ** 2)
    g /= g.sum()
    pad = k // 2
    out = np.empty_like(img01)
    for c in range(img01.shape[0]):
        plane = np.pad(img01[c], pad, mode='reflect')
        tmp = np.apply_along_axis(lambda m: np.convolve(m, g, mode='valid'), 1, plane)
        out[c] = np.apply_along_axis(lambda m: np.convolve(m, g, mode='valid'), 0, tmp)
    return np.clip(out, 0.0, 1.0)


def apply_corruption_numpy(img_chw: np.ndarray, attack: str, severity: float,
                           rng: np.random.Generator) -> np.ndarray:
    img01 = to_unit01(img_chw)
    idx = _severity_index(severity)
    if attack == 'img_gaussian_noise':
        out = np.clip(img01 + rng.normal(0.0, _IMAGENET_C_GAUSSIAN[idx], img01.shape).astype(np.float32), 0, 1)
    elif attack == 'img_impulse_noise':
        amount = _IMAGENET_C_IMPULSE[idx]
        mask = rng.random(size=img01.shape)
        out = img01.copy()
        out[mask < amount / 2] = 0.0
        out[mask > 1.0 - amount / 2] = 1.0
    elif attack == 'img_shot_noise':
        scale = _IMAGENET_C_SHOT[idx]
        vals = np.clip(img01 * 255.0 / scale, 0, None)
        out = np.clip(rng.poisson(vals).astype(np.float32) * scale / 255.0, 0, 1)
    elif attack == 'img_brightness':
        out = np.clip(img01 + _IMAGENET_C_BRIGHTNESS[idx], 0, 1)
    elif attack == 'img_contrast':
        c = _IMAGENET_C_CONTRAST[idx]
        mean = img01.mean(axis=(-2, -1), keepdims=True)
        out = np.clip((img01 - mean) * c + mean, 0, 1)
    elif attack == 'img_blur':
        out = _gaussian_blur_chw(img01, _IMAGENET_C_BLUR_SIGMA[idx])
    elif attack == 'img_linf_noise':
        eps = float(severity) if severity <= 1.0 else float(severity) / 255.0
        if severity <= 0:
            eps = 0.0
        out = np.clip(img01 + rng.uniform(-eps, eps, img01.shape).astype(np.float32), 0, 1)
    else:
        raise ValueError(f"Unknown attack '{attack}'. Choose from {IMAGE_ATTACKS}")
    return from_unit01(out, img_chw).astype(np.float32)


# --------------------------------------------------------------------------- #
# Torch-free .pth loader
# --------------------------------------------------------------------------- #

def _numpy_dtype_from_torch_storage_name(name: str):
    return {
        'FloatStorage': np.float32,
        'DoubleStorage': np.float64,
        'HalfStorage': np.float16,
        'LongStorage': np.int64,
        'IntStorage': np.int32,
        'ShortStorage': np.int16,
        'CharStorage': np.int8,
        'ByteStorage': np.uint8,
        'BoolStorage': np.bool_,
        'UntypedStorage': np.uint8,
    }.get(name, np.float32)


class _NumpyStorage:
    def __init__(self, array_1d: np.ndarray):
        self.array = np.asarray(array_1d)

    def __len__(self):
        return int(self.array.size)


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad,
                       backward_hooks, metadata=None):
    size = tuple(int(s) for s in size)
    stride = tuple(int(s) for s in stride)
    offset = int(storage_offset)
    flat = storage.array
    numel = int(np.prod(size)) if size else 1
    expected = []
    run = 1
    for s in reversed(size):
        expected.append(run)
        run *= s
    expected = tuple(reversed(expected))
    if stride == expected or (len(size) == 1 and stride and stride[0] == 1):
        return flat[offset:offset + numel].reshape(size).copy()
    out = np.empty(size, dtype=flat.dtype)
    for idx in np.ndindex(size):
        lin = offset + sum(i * st for i, st in zip(idx, stride))
        out[idx] = flat[lin]
    return out


def _rebuild_from_type_v2(func, new_type, args, state):
    return func(*args)


def _make_torch_stubs():
    class Tensor:
        @staticmethod
        def __new__(cls, *args, **kwargs):
            return np.array([])

    class FloatStorage:
        dtype = np.float32

    class DoubleStorage:
        dtype = np.float64

    class HalfStorage:
        dtype = np.float16

    class LongStorage:
        dtype = np.int64

    class IntStorage:
        dtype = np.int32

    class ShortStorage:
        dtype = np.int16

    class CharStorage:
        dtype = np.int8

    class ByteStorage:
        dtype = np.uint8

    class BoolStorage:
        dtype = np.bool_

    class UntypedStorage:
        dtype = np.uint8

    return {
        ('torch', 'Tensor'): Tensor,
        ('torch', 'FloatTensor'): Tensor,
        ('torch', 'FloatStorage'): FloatStorage,
        ('torch', 'DoubleStorage'): DoubleStorage,
        ('torch', 'HalfStorage'): HalfStorage,
        ('torch', 'LongStorage'): LongStorage,
        ('torch', 'IntStorage'): IntStorage,
        ('torch', 'ShortStorage'): ShortStorage,
        ('torch', 'CharStorage'): CharStorage,
        ('torch', 'ByteStorage'): ByteStorage,
        ('torch', 'BoolStorage'): BoolStorage,
        ('torch', 'UntypedStorage'): UntypedStorage,
        ('torch.storage', 'UntypedStorage'): UntypedStorage,
        ('torch.storage', 'TypedStorage'): FloatStorage,
        ('torch._storage', 'UntypedStorage'): UntypedStorage,
        ('torch.cuda', 'FloatStorage'): FloatStorage,
        ('torch.cuda', 'LongStorage'): LongStorage,
        ('torch.cuda', 'ByteStorage'): ByteStorage,
        ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor_v2,
        ('torch._tensor', '_rebuild_from_type_v2'): _rebuild_from_type_v2,
        ('torch._utils', '_rebuild_from_type_v2'): _rebuild_from_type_v2,
    }


def load_pth_torch_free(path: str):
    """Load torch.save archive as nested Python/NumPy objects (no import torch)."""
    stubs = _make_torch_stubs()
    storages = {}

    class StubUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            key = (module, name)
            if key in stubs:
                return stubs[key]
            if module.startswith('torch') and name.endswith('Storage'):
                class _Dyn:
                    dtype = _numpy_dtype_from_torch_storage_name(name)
                return _Dyn
            if module.startswith('torch'):
                return type(name, (), {})
            return super().find_class(module, name)

        def persistent_load(self, saved_id):
            if not isinstance(saved_id, tuple):
                raise pickle.UnpicklingError(repr(saved_id))
            tag = saved_id[0]
            if isinstance(tag, bytes):
                tag = tag.decode('utf-8')
            if tag != 'storage':
                raise pickle.UnpicklingError(f'Unknown tag {tag}')
            storage_type, key, location, numel = saved_id[1:5]
            key = str(key)
            if key in storages and not str(key).startswith('_raw_'):
                # already built
                if not isinstance(storages[key], bytes):
                    return storages[key]
            dtype = getattr(storage_type, 'dtype', np.float32)
            if not (isinstance(dtype, type) and issubclass(dtype, np.generic)):
                dtype = _numpy_dtype_from_torch_storage_name(
                    getattr(storage_type, '__name__', 'FloatStorage'))
            raw = storages.get(f'_raw_{key}')
            if raw is None:
                arr = np.zeros(int(numel), dtype=dtype)
            else:
                arr = np.frombuffer(raw, dtype=dtype, count=int(numel)).copy()
            storage = _NumpyStorage(arr)
            storages[key] = storage
            return storage

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, 'r') as zf:
            for name in zf.namelist():
                n = name.replace('\\', '/')
                if '/data/' in n:
                    key = n.split('/data/')[-1]
                    storages[f'_raw_{key}'] = zf.read(name)
            pkl_name = next((n for n in zf.namelist() if n.endswith('data.pkl')), None)
            if pkl_name is None:
                raise RuntimeError(f'No data.pkl in {path}')
            with zf.open(pkl_name, 'r') as f:
                return StubUnpickler(f).load()

    with open(path, 'rb') as f:
        data = f.read()
    try:
        return StubUnpickler(io.BytesIO(data)).load()
    except Exception:
        idx = data.find(b'\x80')
        if idx < 0:
            raise
        return StubUnpickler(io.BytesIO(data[idx:])).load()


def load_example_image(data_path: str, config_file: str = None, index: int = 0) -> np.ndarray:
    """Load images[0] from trajectory .pth without Torch / reasoners / transformers."""
    trajectories = load_pth_torch_free(data_path)
    if index < 0 or index >= len(trajectories):
        raise IndexError(f'example_index={index} out of range [0, {len(trajectories)})')
    images = trajectories[index][0]
    if isinstance(images, np.ndarray) and images.ndim == 4:
        img0 = images[0]
    elif isinstance(images, np.ndarray) and images.ndim == 3:
        img0 = images
    else:
        img0 = np.asarray(images[0], dtype=np.float32)
    img0 = np.asarray(img0, dtype=np.float32)
    if img0.ndim != 3:
        raise ValueError(f'Expected (C,H,W), got {img0.shape}')
    return img0


def render_demo_image(config_file: str, sprite_path: str, seed: int = 0) -> np.ndarray:
    """Render a synthetic gridworld frame as (3,H,W) float in [-1,1]."""
    import json
    if _DATA_GEN not in sys.path:
        sys.path.insert(0, _DATA_GEN)
    from gridworld import Gridworld, GridEntity, TrafficLight

    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    grid_x, grid_y = config['grid_x'], config['grid_y']
    sprite_size = config.get('sprite_size', 32)
    keys = config['flattened_causals']
    car_colors = [(0, 0, 255), (192, 192, 192), (255, 0, 0)]
    light_colors = [(0, 255, 255), (192, 192, 192), (100, 100, 0)]
    boulder_colors = [(255, 165, 0)]
    colors_dict = {'cars': car_colors, 'lights': light_colors, 'boulders': boulder_colors}
    sp = sprite_path if sprite_path.endswith(('/', '\\')) else sprite_path + os.sep
    GridEntity.preload_sprites(colors_dict, ['up', 'down', 'left', 'right'],
                               sprite_path=sp, sprite_size=sprite_size)
    gw = Gridworld(grid_x, grid_y)
    gw.sprite_size = sprite_size
    for (lx, ly, lo), lc in zip(
            [(0, 0, 'down'), (3, grid_y - 1, 'up'), (grid_x - 3, 0, 'down')], light_colors):
        gw.add_entity(TrafficLight(lx, ly, 'red', lc, lo, frequency=(100, 1)))
    rng = np.random.default_rng(seed)
    state = {}
    for k in keys:
        if k.endswith('_state'):
            state[k] = float(rng.integers(0, 2))
        else:
            grid = grid_x if k.endswith('_x') else grid_y
            state[k] = int(rng.integers(0, grid)) / max(grid - 1, 1)
    gw.initialize_from_causal_dict(
        dict(state),
        fixed_car_positions={
            'vehicle_(0, 0, 255)_position_x': 0.42857142857142855,
            'vehicle_(192, 192, 192)_position_x': 0.7142857142857143,
            'vehicle_(255, 0, 0)_position_x': 0.0,
        },
        fixed_car_orientations={
            'vehicle_(0, 0, 255)_orientation': 'down',
            'vehicle_(192, 192, 192)_orientation': 'up',
            'vehicle_(255, 0, 0)_orientation': 'up',
        },
    )
    arr = np.asarray(gw.render().convert('RGB'), dtype=np.float32)
    chw = np.transpose(arr, (2, 0, 1)) / 255.0
    return (chw * 2.0 - 1.0).astype(np.float32)


def visualize_one(clean: np.ndarray, attack: str, severity: float, out_dir: str,
                  stem: str, amplify_diff: float, fmt: str, seed: int) -> List[str]:
    rng = np.random.default_rng(seed)
    attacked = apply_corruption_numpy(clean, attack, severity, rng)
    clean_u8 = chw_to_uint8_hwc(clean)
    atk_u8 = chw_to_uint8_hwc(attacked)
    diff_u8 = abs_diff_uint8(clean, attacked, amplify=amplify_diff)
    panel = make_panel(
        [clean_u8, atk_u8, diff_u8],
        ['before (clean)', f'after ({attack})', f'|diff| x{amplify_diff:g}'],
    )
    paths = []
    for name, arr in (
        (f'{stem}_before.{fmt}', clean_u8),
        (f'{stem}_after.{fmt}', atk_u8),
        (f'{stem}_diff.{fmt}', diff_u8),
        (f'{stem}_panel.{fmt}', panel),
    ):
        path = os.path.join(out_dir, name)
        save_image(arr, path)
        paths.append(path)
    delta = np.abs(attacked - clean)
    print(f'[{attack}] Linf={delta.max():.4f}  L2={np.sqrt((delta ** 2).mean()):.4f}')
    for p in paths:
        print(f'  wrote {os.path.abspath(p)}')
    return paths


def parse_attacks(s: str) -> List[str]:
    parts = [p.strip() for p in s.split(',') if p.strip()]
    for p in parts:
        if p not in IMAGE_ATTACKS:
            raise ValueError(f"Unknown attack '{p}'. Choose from {IMAGE_ATTACKS}")
    return parts


def main():
    parser = argparse.ArgumentParser(
        description='Before/after attack PNGs (NumPy-only; no Torch/transformers).')
    parser.add_argument('--attack', type=str, default='img_gaussian_noise')
    parser.add_argument('--severity', type=float, default=0.5)
    parser.add_argument('--out_dir', type=str, default='attack_previews')
    parser.add_argument('--format', type=str, default='png', choices=('png', 'jpeg', 'jpg', 'webp'))
    parser.add_argument('--amplify_diff', type=float, default=4.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--example_index', type=int, default=0)
    parser.add_argument('--data_path', type=str, default=None,
                        help='Trajectory .pth (loaded without Torch).')
    parser.add_argument('--config_file', type=str,
                        default=os.path.join(_HERE, 'val_metadata.json'))
    parser.add_argument('--sprite_path', type=str,
                        default=os.path.join(_DATA_GEN, 'sprites') + os.sep)
    args = parser.parse_args()

    fmt = 'jpeg' if args.format == 'jpg' else args.format
    attacks = parse_attacks(args.attack)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.data_path:
        print(f'Loading {args.data_path} without Torch/reasoners...')
        clean = load_example_image(args.data_path, args.config_file, args.example_index)
        source = f'data[{args.example_index}]'
    else:
        print(f'No --data_path; rendering demo scene from {args.config_file}')
        clean = render_demo_image(args.config_file, args.sprite_path, seed=args.seed)
        source = 'demo'

    clean_path = os.path.join(args.out_dir, f'{source}_clean.{fmt}')
    save_image(chw_to_uint8_hwc(clean), clean_path)
    print(f'Clean reference: {os.path.abspath(clean_path)}')

    for attack in attacks:
        stem = f'{source}_{attack}_sev{args.severity:g}'
        visualize_one(clean, attack, args.severity, args.out_dir, stem,
                      amplify_diff=args.amplify_diff, fmt=fmt, seed=args.seed)
    print('Done.')


if __name__ == '__main__':
    main()
