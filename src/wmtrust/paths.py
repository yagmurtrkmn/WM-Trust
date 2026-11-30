"""Where datasets, model weights and outputs live.

Each name is read from the environment first, then from configs/paths.yaml (another file can be given
with WMTRUST_CONFIG). Relative paths in the file are taken from the repository root.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _config():
    import yaml
    path = Path(os.environ.get("WMTRUST_CONFIG", ROOT / "configs" / "paths.yaml"))
    with open(path) as f:
        return yaml.safe_load(f) or {}, path


def get(name, *parts):
    """The path stored under `name`, with `parts` appended."""
    value = os.environ.get(name)
    if not value:
        cfg, path = _config()
        if cfg.get(name) is None:
            raise KeyError(f"{name} is set neither in the environment nor in {path}")
        value = str(cfg[name])
    p = Path(os.path.expanduser(value))
    if not p.is_absolute():
        p = ROOT / p
    return p.joinpath(*parts)
