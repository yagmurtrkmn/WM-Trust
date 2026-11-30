"""
GridWorld rule-consistency metric .

Evaluated on **predicted** causal-variable sequences (mapper outputs), not
images / raw latents.

Reports the Rule Violation metric M_RV (lower = better)/

where R_t is the set of rules applicable at transition t, phi_r = 1 when
rule r is violated and 0 otherwise, and |R_t| is the number of applicable
rule checks at step t.  This normalises by total applicable checks rather
than by number of transitions.

Also reports a full list of **exact** violation events (rule, step, vehicle,
observed vs expected).

Rules and their applicability conditions
-----------------------------------------
max_one_step   : |Δcell| ≤ 1 along the observed axis
                    *Applicable*: always (global dynamics rule).
toward_light   : if moving, must move toward the paired traffic light
                    *Applicable*: when the vehicle moves (dy ≠ 0).
red_stop       : facing red ⇒ must stay
                    *Applicable*: when the paired light is red.
blocked_stay   : next cell blocked (obstacle / light / OOB) ⇒ must stay
                    *Applicable*: when the light is green and the next cell
                    is blocked.
green_go       : green + clear path ⇒ must move toward the light
                    *Applicable*: when the light is green, the path is clear,
                    and there is a valid forward direction.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import SequenceMetric
from .layout import VehicleLightPair, default_gridworld_layout, layout_from_config


RULE_NAMES = (
    'max_one_step',
    'toward_light',
    'red_stop',
    'blocked_stay',
    'green_go',
)

RULE_DEFINITIONS = {
    'max_one_step': (
        'Rule 10: a vehicle may move at most one grid cell along its lane axis '
        'in a single timestep (|Δy| ≤ 1 cell).'
    ),
    'toward_light': (
        'Rule 11: if a vehicle moves, it must move toward its paired traffic light '
        '(sign(Δy) must match sign(y_light − y_car)); moving away is illegal.'
    ),
    'red_stop': (
        'Rule 6: if the paired traffic light is red, the vehicle must stay '
        '(Δy = 0).'
    ),
    'blocked_stay': (
        'Rule 8: if the next cell toward the light is blocked (obstacle, traffic '
        'light, or out of bounds), the vehicle must stay (Δy = 0).'
    ),
    'green_go': (
        'Rule 7: if the paired light is green and the next cell is clear, the '
        'vehicle must move toward the light. Any number of cells in that '
        'direction counts; staying or moving away is a violation. How far it '
        'moves is Rule 10 (max one step), not this rule.'
    ),
}


def _norm_to_cell(v: float, n_cells: int) -> int:
    """
    Map normalized [0,1] coordinate to integer grid index.

    Matches ``Gridworld.initialize_from_causal_dict`` /
    ``get_causal_vector``: cell = round(v * (n_cells - 1)).
    """
    if v is None or np.isnan(v) or np.isinf(v):
        return -1
    return int(np.clip(np.round(float(v) * (n_cells - 1)), 0, n_cells - 1))


def _key_index(keys: Sequence[str], key: str) -> Optional[int]:
    try:
        return list(keys).index(key)
    except ValueError:
        return None


def _is_red(state_val: float, red_threshold: float) -> bool:
    if state_val is None or np.isnan(state_val) or np.isinf(state_val):
        return False
    return float(state_val) > red_threshold


def _parse_state(
    causals: np.ndarray,
    keys: Sequence[str],
    layout: Dict,
) -> Dict[str, Any]:
    """Extract vehicle y cells, light states, obstacle cell from one causal vector."""
    H = layout['grid_y']
    W = layout['grid_x']
    vehicles = {}
    for pair in layout['pairs']:
        y_key = f"{pair.vehicle_key}_position_y"
        yi = _key_index(keys, y_key)
        if yi is None:
            continue
        y_norm = float(causals[yi])
        vehicles[pair.vehicle_key] = {
            'x': pair.vehicle_x,
            'y': _norm_to_cell(y_norm, H),
            'y_norm': y_norm,
            'pair': pair,
        }

    lights = {}
    for pair in layout['pairs']:
        li = _key_index(keys, f'{pair.light_key}_state')
        if li is None:
            continue
        lights[pair.light_key] = {
            'x': pair.light_x,
            'y': pair.light_y,
            'state': float(causals[li]),
            'is_red': _is_red(causals[li], layout['red_threshold']),
        }

    ox = _key_index(keys, f"{layout['obstacle_key_prefix']}_position_x")
    oy = _key_index(keys, f"{layout['obstacle_key_prefix']}_position_y")
    obstacle = None
    if ox is not None and oy is not None:
        cell_ox = _norm_to_cell(causals[ox], W)
        cell_oy = _norm_to_cell(causals[oy], H)
        if cell_ox >= 0 and cell_oy >= 0:
            obstacle = (cell_ox, cell_oy)
    return {'vehicles': vehicles, 'lights': lights, 'obstacle': obstacle}


def _toward_delta_y(car_y: int, light_y: int) -> int:
    """Signed one-cell step toward the light along y (+1, -1, or 0 if aligned)."""
    if light_y < car_y:
        return -1
    if light_y > car_y:
        return +1
    return 0


def _next_cell(car_x: int, car_y: int, light_x: int, light_y: int) -> Optional[Tuple[int, int]]:
    dy = _toward_delta_y(car_y, light_y)
    if dy == 0:
        return None
    return car_x, car_y + dy


def _cell_blocked(
    nx: int,
    ny: int,
    W: int,
    H: int,
    obstacle: Optional[Tuple[int, int]],
    light_cells: set,
) -> Tuple[bool, str]:
    """Return (blocked, reason)."""
    if not (0 <= nx < W and 0 <= ny < H):
        return True, 'out_of_bounds'
    if obstacle is not None and (nx, ny) == obstacle:
        return True, 'obstacle'
    if (nx, ny) in light_cells:
        return True, 'traffic_light'
    return False, 'clear'


def _violation(
    rule: str,
    step: int,
    vehicle: str,
    light: str,
    message: str,
    **details,
) -> Dict[str, Any]:
    return {
        'rule': rule,
        'rule_definition': RULE_DEFINITIONS[rule],
        'step': step,
        'vehicle': vehicle,
        'light': light,
        'message': message,
        **details,
    }


def _count_applicable_rules(
    state_t: Dict[str, Any],
    state_tp1: Dict[str, Any],
    layout: Dict,
) -> int:
    """
    Count the number of applicable rule checks |R_t| for the transition t → t+1.

    Rules are applicable per-vehicle as follows:
      max_one_step  (Rule 10): always applicable — global dynamics rule.
      toward_light  (Rule 11): applicable only when the vehicle moves (dy != 0).
      red_stop      (Rule  6): applicable when the paired light is red.
      blocked_stay  (Rule  8): applicable when the light is green and the next
                               cell is blocked.
      green_go      (Rule  7): applicable when the light is green, the next cell
                               is clear, and there is a forward direction (toward != 0).
    """
    H, W = layout['grid_y'], layout['grid_x']
    light_cells = {(L['x'], L['y']) for L in state_t['lights'].values()}
    n_applicable = 0

    for vkey, v_t in state_t['vehicles'].items():
        if vkey not in state_tp1['vehicles']:
            continue
        v_tp1 = state_tp1['vehicles'][vkey]
        pair: VehicleLightPair = v_t['pair']
        light = state_t['lights'].get(pair.light_key)
        if light is None:
            continue

        y0, y1 = v_t['y'], v_tp1['y']
        dy_cells = int(y1 - y0)
        toward = _toward_delta_y(y0, light['y'])
        nxt = _next_cell(v_t['x'], y0, light['x'], light['y'])
        blocked = True
        if nxt is not None:
            blocked, _ = _cell_blocked(
                nxt[0], nxt[1], W, H, state_t['obstacle'], light_cells
            )

        # Rule 10: always applicable
        n_applicable += 1
        # Rule 11: applicable only when moving
        if dy_cells != 0:
            n_applicable += 1
        # Rule 6: applicable when red
        if light['is_red']:
            n_applicable += 1
        # Rule 8: applicable when green and blocked
        if (not light['is_red']) and blocked:
            n_applicable += 1
        # Rule 7: applicable when green, clear, and forward direction exists
        if (not light['is_red']) and (not blocked) and toward != 0 and nxt is not None:
            n_applicable += 1

    return n_applicable


def evaluate_transition(
    state_t: Dict[str, Any],
    state_tp1: Dict[str, Any],
    layout: Dict,
    step: int = 1,
) -> Tuple[Dict[str, int], List[Dict[str, Any]], int]:
    """
    Count violations on one predicted step t → t+1 and list each exact event.

    Motion is the difference of independently rounded grid cells from the
    predicted causal ``y`` values (same encoding as the simulator).

    Returns
    -------
    counts : dict[rule → int]
    events : list of violation dicts
    n_applicable : int — |R_t|, the number of applicable rule checks this step
    """
    counts = {r: 0 for r in RULE_NAMES}
    events: List[Dict[str, Any]] = []
    H, W = layout['grid_y'], layout['grid_x']
    light_cells = {(L['x'], L['y']) for L in state_t['lights'].values()}
    n_applicable = 0

    for vkey, v_t in state_t['vehicles'].items():
        if vkey not in state_tp1['vehicles']:
            continue
        v_tp1 = state_tp1['vehicles'][vkey]
        pair: VehicleLightPair = v_t['pair']
        light = state_t['lights'].get(pair.light_key)
        if light is None:
            continue

        y0, y1 = v_t['y'], v_tp1['y']
        dy_cells = int(y1 - y0)
        toward = _toward_delta_y(y0, light['y'])
        nxt = _next_cell(v_t['x'], y0, light['x'], light['y'])
        blocked, block_reason = True, 'no_forward_cell'
        if nxt is not None:
            blocked, block_reason = _cell_blocked(
                nxt[0], nxt[1], W, H, state_t['obstacle'], light_cells
            )

        light_color = 'red' if light['is_red'] else 'green'
        base = dict(
            vehicle_xy_t=(v_t['x'], y0),
            vehicle_xy_tp1=(v_tp1['x'], y1),
            y_norm_t=float(v_t['y_norm']),
            y_norm_tp1=float(v_tp1['y_norm']),
            dy_cells=dy_cells,
            light_xy=(light['x'], light['y']),
            light_state=light_color,
            toward_delta_y=toward,
            next_cell=nxt,
            path_status=block_reason,
            obstacle_xy=state_t['obstacle'],
        )

        # --- max one step (always applicable) ---
        n_applicable += 1
        if abs(dy_cells) > 1:
            counts['max_one_step'] += 1
            events.append(_violation(
                'max_one_step', step, vkey, pair.light_key,
                f'Vehicle moved {dy_cells} cells (allowed at most ±1).',
                observed_dy=dy_cells,
                expected='|dy| <= 1',
                **base,
            ))

        # --- toward light (applicable only when moving) ---
        if dy_cells != 0:
            n_applicable += 1
            if toward == 0 or np.sign(dy_cells) != np.sign(toward):
                counts['toward_light'] += 1
                events.append(_violation(
                    'toward_light', step, vkey, pair.light_key,
                    f'Vehicle moved dy={dy_cells} but must move toward light '
                    f'(toward_delta_y={toward}).',
                    observed_dy=dy_cells,
                    expected_toward_delta_y=toward,
                    **base,
                ))

        # --- red stop (applicable when light is red) ---
        if light['is_red']:
            n_applicable += 1
            if dy_cells != 0:
                counts['red_stop'] += 1
                events.append(_violation(
                    'red_stop', step, vkey, pair.light_key,
                    f'Light is red but vehicle moved dy={dy_cells} (must stay).',
                    observed_dy=dy_cells,
                    expected_dy=0,
                    **base,
                ))

        # --- blocked stay (applicable when green and blocked) ---
        if (not light['is_red']) and blocked:
            n_applicable += 1
            if dy_cells != 0:
                counts['blocked_stay'] += 1
                events.append(_violation(
                    'blocked_stay', step, vkey, pair.light_key,
                    f'Next cell blocked ({block_reason}) but vehicle moved '
                    f'dy={dy_cells} (must stay).',
                    observed_dy=dy_cells,
                    expected_dy=0,
                    **base,
                ))

        # --- green go (applicable when green, clear, forward direction exists) ---
        # Direction only. |Δy| > 1 toward the light is legal here;
        # (max_one_step) owns the one-cell limit.
        if (not light['is_red']) and (not blocked) and toward != 0 and nxt is not None:
            n_applicable += 1
            if int(np.sign(dy_cells)) != int(np.sign(toward)):
                counts['green_go'] += 1
                events.append(_violation(
                    'green_go', step, vkey, pair.light_key,
                    f'Light is green and path clear; vehicle must move toward '
                    f'the light (toward_delta_y={toward}), observed dy={dy_cells}.',
                    observed_dy=dy_cells,
                    expected='sign(dy) == sign(toward) and dy != 0',
                    expected_toward_delta_y=toward,
                    **base,
                ))

    return counts, events, n_applicable


def evaluate_sequence(
    pred_causals: np.ndarray,
    keys: Sequence[str],
    layout: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Evaluate all transitions in a predicted causal sequence.

    Computes the Rule Violation metric M_RV as defined in the paper:

        M_RV = sum_{t} sum_{r in R_t} phi_r(z_t, c_t, z_{t+1})
               / sum_{t} |R_t|

    where R_t is the set of rules applicable at transition t, and phi_r = 1
    when rule r is violated and 0 otherwise.  The denominator normalises by
    the total number of applicable rule checks (not merely the number of
    transitions), so sequences with many conditional rules evaluated produce
    a properly normalised rate.

    Returns totals, per-step counts, the M_RV metric, and the full list of
    exact violation events.
    """
    pred_causals = np.asarray(pred_causals, dtype=np.float64)
    if layout is None:
        layout = default_gridworld_layout()

    T = pred_causals.shape[0]
    per_step: List[Dict[str, Any]] = []
    totals = {r: 0 for r in RULE_NAMES}
    all_events: List[Dict[str, Any]] = []
    total_applicable = 0  # sum_t |R_t|

    for t in range(T - 1):
        s0 = _parse_state(pred_causals[t], keys, layout)
        s1 = _parse_state(pred_causals[t + 1], keys, layout)
        counts, events, n_applicable_t = evaluate_transition(s0, s1, layout, step=t + 1)
        step_rec = {
            'step': t + 1,
            **counts,
            'total': int(sum(counts.values())),
            'n_applicable': n_applicable_t,
            'events': events,
        }
        per_step.append(step_rec)
        all_events.extend(events)
        for r in RULE_NAMES:
            totals[r] += counts[r]
        total_applicable += n_applicable_t

    grand = int(sum(totals.values()))
    n_trans = max(T - 1, 1)
    denom = total_applicable if total_applicable > 0 else n_trans
    m_rv = float(grand) / float(denom)
    return {
        'rule_definitions': dict(RULE_DEFINITIONS),
        'per_step': per_step,
        'violations': all_events,
        'totals': totals,
        'violations_total': grand,
        'total_applicable_rules': total_applicable,
        'M_RV': m_rv,
        # Keep legacy key for backward compatibility.
        'violations_per_step_mean': m_rv,
        'n_transitions': T - 1,
    }


def write_violations_report(path: str, payload: Dict[str, Any]) -> None:
    """Write exact violation events (+ definitions / totals) to a JSON file."""
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)


class RuleConsistencyMetric(SequenceMetric):
    name = 'rule_consistency'

    def __init__(self, layout: Optional[Dict] = None, config: Optional[dict] = None):
        if layout is not None:
            self.layout = layout
        elif config is not None:
            self.layout = layout_from_config(config)
        else:
            self.layout = default_gridworld_layout()
        self.last_result: Optional[Dict[str, Any]] = None

    def score_causal_sequence(
        self,
        pred_causals,
        keys: Sequence[str],
        **kwargs,
    ) -> Dict[str, Any]:
        layout = kwargs.get('layout', self.layout)
        result = evaluate_sequence(pred_causals, keys, layout=layout)
        self.last_result = result
        flat = {
            f'{self.name}_violations_total': result['violations_total'],
            f'{self.name}_total_applicable_rules': result['total_applicable_rules'],
            # M_RV: violations / total applicable rule checks (the paper metric).
            f'{self.name}_M_RV': result['M_RV'],
            # Legacy alias kept for backward compatibility.
            f'{self.name}_violations_per_step_mean': result['M_RV'],
            f'{self.name}_n_transitions': result['n_transitions'],
            f'{self.name}_per_step_counts_json': json.dumps([
                {k: s[k] for k in ('step', *RULE_NAMES, 'total', 'n_applicable')}
                for s in result['per_step']
            ]),
            f'{self.name}_violations_json': json.dumps(result['violations']),
        }
        for r in RULE_NAMES:
            flat[f'{self.name}_{r}_total'] = result['totals'][r]
            flat[f'{self.name}_{r}_per_step_json'] = json.dumps(
                [s[r] for s in result['per_step']]
            )
        return flat
