"""
Fixed GridWorld layout priors for rule-consistency checks.

Vehicle x and car↔light pairing are not in ``flattened_causals``; they are
recoverable from the standard data-generation layout
(``data_generation_toy.py`` + ``Gridworld.randomly_initialize`` with
``shuffle_cars=False``):

  fixed_light_positions = [(0, 0, 'down'), (3, H-1, 'up'), (W-3, 0, 'down')]
  car_colors  = [red, blue, silver]
  light_colors = [cyan, silver, olive]

Paired in zip order. Documented in ADAPTATIONS_RULE_CONSISTENCY.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class VehicleLightPair:
    vehicle_key: str          # e.g. vehicle_(255, 0, 0)
    light_key: str            # e.g. trafficlight_(0, 255, 255)
    vehicle_x: int            # fixed lane x (grid cells)
    light_x: int
    light_y: int
    axis: str = 'y'           # motion axis observed in causals


def default_gridworld_layout(grid_x: int = 8, grid_y: int = 8) -> Dict:
    """Return layout dict for the standard 3-car / 3-light toy setup."""
    H, W = int(grid_y), int(grid_x)
    pairs = [
        VehicleLightPair(
            vehicle_key='vehicle_(255, 0, 0)',
            light_key='trafficlight_(0, 255, 255)',
            vehicle_x=0,
            light_x=0,
            light_y=0,
        ),
        VehicleLightPair(
            vehicle_key='vehicle_(0, 0, 255)',
            light_key='trafficlight_(192, 192, 192)',
            vehicle_x=3,
            light_x=3,
            light_y=H - 1,
        ),
        VehicleLightPair(
            vehicle_key='vehicle_(192, 192, 192)',
            light_key='trafficlight_(100, 100, 0)',
            vehicle_x=W - 3,
            light_x=W - 3,
            light_y=0,
        ),
    ]
    return {
        'grid_x': W,
        'grid_y': H,
        'pairs': pairs,
        # Dataset encoding: red=1, green=0 (see describe_latent / sample causals).
        'red_threshold': 0.5,
        'obstacle_key_prefix': 'obstacle_(255, 165, 0)',
    }


def layout_from_config(config: dict) -> Dict:
    return default_gridworld_layout(
        grid_x=int(config.get('grid_x', 8)),
        grid_y=int(config.get('grid_y', 8)),
    )
