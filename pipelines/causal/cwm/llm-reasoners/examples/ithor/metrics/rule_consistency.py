"""
iTHOR rule-consistency metric on predicted causal variables.

Computes the Rule Violation metric M_RV as defined in the paper:

    M_RV = sum_{t=0}^{T-1} sum_{r in R_t} phi_r(z_t, c_t, z_{t+1})
           / sum_{t=0}^{T-1} |R_t|

where R_t is the set of rules applicable at transition t (depending on the
logged action), phi_r = 1 when rule r is violated and 0 otherwise.

Four rules, scored on an open-loop rollout (mapper outputs), using the logged
action string for the effect checks. Lower values are better.

binary_flip
    ToggleObject(o) must flip that object's ``_on`` bit.
    OpenObject(o) must flip that object's ``_open`` bit.
    Applies to the microwave, cabinet, toaster, and stove knobs.
    The predicted microwave does not have to be closed or off beforehand.
    *Applicable*: when the action is ToggleObject or OpenObject.

held_bit
    PickupObject(m) must leave that object's ``pickedup`` bit at 1.
    PutObject must leave the named object's ``pickedup`` bit at 0.
    Coordinates are not checked.
    *Applicable*: when the action is PickupObject or PutObject.

heating_while_open
    The microwave door and heating element are not both on.
    Counted on the step that enters that pair. A later frame that stays
    in the pair does not add another count.
    *Applicable*: action-conditional, when the action operates on the Microwave
    (ToggleObject, OpenObject).
    Subrules: initial, from_idle (0,0)→(1,1), from_open (1,0)→(1,1),
    from_on (0,1)→(1,1).

single_held
    The egg and the plate are not both picked up.
    Same enter-once counting.
    *Applicable*: action-conditional, when the action is PickupObject.
    Subrules: initial, from_empty (0,0)→(1,1), while_egg_held (1,0)→(1,1),
    while_plate_held (0,1)→(1,1).

Binary bits are 1 when the causal value is > 0.5.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import SequenceMetric


RULE_NAMES = (
    'binary_flip',
    'held_bit',
    'heating_while_open',
    'single_held',
)

HEATING_SUBRULES = ('initial', 'from_idle', 'from_open', 'from_on')
HELD_SUBRULES = ('initial', 'from_empty', 'while_egg_held', 'while_plate_held')

RULE_DEFINITIONS = {
    'binary_flip': (
        'ToggleObject flips the target _on bit; OpenObject flips the target '
        '_open bit. No precondition on the predicted microwave state.'
    ),
    'held_bit': (
        'PickupObject leaves the named object picked up (1). '
        'PutObject leaves the named object not picked up (0). '
        'Positions are not scored.'
    ),
    'heating_while_open': (
        'Microwave open and on are not both 1. Evaluated on actions operating '
        'on the Microwave (ToggleObject, OpenObject). Counted once on the step '
        'that enters that pair.'
    ),
    'single_held': (
        'Egg and plate are not both picked up. Evaluated on PickupObject actions. '
        'Counted once on the step that enters that pair.'
    ),
}

# Longer phrases first. "wooden cabinet" covers both "a wooden cabinet" and
# "the wooden cabinet's door".
_OBJECT_MAP = (
    ('no particular object', 'NoObject1'),
    ('the first stove knob for the front-right burner', 'StoveKnob_38c1dbc2'),
    ('the first stove knob for the frontright burner', 'StoveKnob_38c1dbc2'),
    ('the second stove knob for the front-left burner', 'StoveKnob_690d0d5d'),
    ('the second stove knob for the frontleft burner', 'StoveKnob_690d0d5d'),
    ('the third stove knob for the back-left burner', 'StoveKnob_c8955f66'),
    ('the third stove knob for the backleft burner', 'StoveKnob_c8955f66'),
    ('the fourth stove knob for the back-right burner', 'StoveKnob_cf670576'),
    ('the fourth stove knob for the backright burner', 'StoveKnob_cf670576'),
    ('the spherical, brown, fragile egg', 'Egg'),
    ('the spherical brown fragile egg', 'Egg'),
    ('the egg', 'Egg'),
    ('the ceramic plate', 'Plate'),
    ('up the ceramic plate', 'Plate'),
    ('the plate', 'Plate'),
    ('wooden cabinet', 'Cabinet_47fc321b'),
    ('the granite countertop', 'CounterTop_f8092513'),
    ('the microwave', 'Microwave'),
    ('the toaster', 'Toaster'),
)

_ACTION_MAP = {
    'picked up': 'PickupObject',
    'picked': 'PickupObject',
    'placed': 'PutObject',
    'toggled': 'ToggleObject',
    'adjusted': 'OpenObject',
    'did nothing': 'NoOp',
    'moved': 'NoOp',
}


def _bit(value: float, threshold: float = 0.5) -> int:
    return int(float(value) > threshold)


def _key_index(keys: Sequence[str], key: str) -> Optional[int]:
    try:
        return list(keys).index(key)
    except ValueError:
        return None


def find_causal_key(keys: Sequence[str], object_name: str, suffix: str) -> Optional[str]:
    """Match ``Egg`` to ``Egg_afaaaca3_pickedup`` and full ids to themselves."""
    matches = [
        key for key in keys
        if key.startswith(object_name) and key.endswith(suffix)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return None
    # Prefer the shortest id so a prefix does not swallow a longer sibling.
    return sorted(matches, key=len)[0]


def _normalize_action_text(action: str) -> str:
    """Normalize logged action phrasing before object lookup.

    Dataset strings sometimes insert spaces around hyphens
    (``back - right`` vs ``back-right``), which must not break knob matching.
    """
    text = (action or '').replace('carefully ', '').replace('skillfully ', '').strip()
    # Collapse "back - right" / "back- right" / "back -right" → "back-right"
    text = re.sub(r'\s*-\s*', '-', text)
    return text


def parse_action(action: str) -> Tuple[str, str]:
    """Map a logged action sentence to (action_type, object_name).

    PutObject resolves to the object placed (the phrase before "on"), which is
    the held object in ``translate_action_sequence``.
    """
    text = _normalize_action_text(action)
    words = text.split()
    if not words:
        return 'unknown', 'unknown'

    start = 1 if words[0].lower() == 'you' else 0
    if start >= len(words):
        return 'unknown', 'unknown'

    if words[start] == 'did':
        return 'NoOp', 'NoObject1'
    if words[start] == 'moved' or words[0].lower() == 'moved':
        return 'NoOp', 'NoObject1'
    if words[start] == 'picked' and start + 1 < len(words) and words[start + 1] == 'up':
        action_word = 'picked up'
        object_description = ' '.join(words[start + 2:])
    elif words[start] == 'placed':
        action_word = 'placed'
        rest = words[start + 1:]
        if 'on' in rest:
            object_description = ' '.join(rest[:rest.index('on')])
        else:
            object_description = ' '.join(rest)
    else:
        action_word = words[start]
        object_description = ' '.join(words[start + 1:])

    action_type = _ACTION_MAP.get(action_word, 'unknown')
    lowered = object_description.lower()
    for phrase, obj in _OBJECT_MAP:
        if phrase in lowered:
            return action_type, obj
    return action_type, 'unknown'


def _read_bit(causals: np.ndarray, keys: Sequence[str], key: Optional[str]) -> Optional[int]:
    if key is None:
        return None
    idx = _key_index(keys, key)
    if idx is None:
        return None
    return _bit(causals[idx])


def _violation(rule: str, step: int, message: str, **details) -> Dict[str, Any]:
    event = {
        'rule': rule,
        'rule_definition': RULE_DEFINITIONS[rule],
        'step': step,
        'message': message,
    }
    event.update(details)
    return event


def _heating_subrule(open_t: int, on_t: int, open_tp1: int, on_tp1: int) -> Optional[str]:
    """Subrule name when (open, on) enters (1, 1); None if it does not."""
    if (open_tp1, on_tp1) != (1, 1) or (open_t, on_t) == (1, 1):
        return None
    return {
        (0, 0): 'from_idle',
        (1, 0): 'from_open',
        (0, 1): 'from_on',
    }.get((open_t, on_t))


def _held_subrule(egg_t: int, plate_t: int, egg_tp1: int, plate_tp1: int) -> Optional[str]:
    if (egg_tp1, plate_tp1) != (1, 1) or (egg_t, plate_t) == (1, 1):
        return None
    return {
        (0, 0): 'from_empty',
        (1, 0): 'while_egg_held',
        (0, 1): 'while_plate_held',
    }.get((egg_t, plate_t))


def evaluate_sequence(
    pred_causals: np.ndarray,
    keys: Sequence[str],
    actions: Optional[Sequence[str]] = None,
    single_held_on_pickup_only: bool = True,
) -> Dict[str, Any]:
    """Evaluate one predicted causal sequence.  ``actions`` has length T-1.

    Computes the Rule Violation metric M_RV as defined in the paper:

        M_RV = sum_{t} sum_{r in R_t} phi_r(z_t, c_t, z_{t+1})
               / sum_{t} |R_t|

    Rules and their applicability at each transition (all action-conditional):
      binary_flip        — applicable when the action is ToggleObject or OpenObject.
      held_bit           — applicable when the action is PickupObject or PutObject.
      heating_while_open — applicable when the action operates on the Microwave
                           (ToggleObject or OpenObject).
      single_held        — applicable when the action is PickupObject
                           (or PickupObject / PutObject if single_held_on_pickup_only=False).
    """
    pred_causals = np.asarray(pred_causals, dtype=np.float64)
    keys = list(keys)
    actions = list(actions or [])
    T = int(pred_causals.shape[0])

    microwave_open_key = find_causal_key(keys, 'Microwave', '_open')
    microwave_on_key = find_causal_key(keys, 'Microwave', '_on')
    egg_held_key = find_causal_key(keys, 'Egg', '_pickedup')
    plate_held_key = find_causal_key(keys, 'Plate', '_pickedup')

    totals = {rule: 0 for rule in RULE_NAMES}
    subtotals = {
        'heating_while_open': {name: 0 for name in HEATING_SUBRULES},
        'single_held': {name: 0 for name in HELD_SUBRULES},
    }
    per_step: List[Dict[str, Any]] = []
    all_events: List[Dict[str, Any]] = []
    total_applicable = 0  # sum_t |R_t|

    def _commit(
        step: int,
        counts: Dict[str, int],
        events: List[Dict[str, Any]],
        n_applicable: int,
    ) -> None:
        per_step.append({
            'step': step,
            **counts,
            'total': int(sum(counts.values())),
            'n_applicable': n_applicable,
            'events': events,
        })
        all_events.extend(events)
        for rule in RULE_NAMES:
            totals[rule] += counts[rule]

    single_held_actions = (
        ('PickupObject',) if single_held_on_pickup_only else ('PickupObject', 'PutObject')
    )

    # ------------------------------------------------------------------ #
    # Transitions t → t+1 (steps 1 to T-1)                                #
    # ------------------------------------------------------------------ #
    n_trans = min(T - 1, len(actions)) if actions else 0
    for t in range(T - 1):
        counts = {rule: 0 for rule in RULE_NAMES}
        events: List[Dict[str, Any]] = []
        action = actions[t] if t < len(actions) else ''
        action_type, object_name = parse_action(action)
        step = t + 1
        n_applicable = 0

        # ---- Action-conditional rules --------------------------------- #

        # binary_flip: applicable when action is ToggleObject or OpenObject
        if action_type in ('ToggleObject', 'OpenObject'):
            n_applicable += 1
            suffix = '_on' if action_type == 'ToggleObject' else '_open'
            target_key = find_causal_key(keys, object_name, suffix)
            bit_t = _read_bit(pred_causals[t], keys, target_key)
            bit_tp1 = _read_bit(pred_causals[t + 1], keys, target_key)
            if target_key is None or bit_t is None or bit_tp1 is None:
                counts['binary_flip'] += 1
                events.append(_violation(
                    'binary_flip', step,
                    f'Could not resolve {action_type} target {object_name}{suffix}.',
                    subrule='missing_target',
                    action=action,
                    action_type=action_type,
                    object=object_name,
                    expected=f'{object_name}{suffix} flips',
                ))
            elif bit_tp1 == bit_t:
                counts['binary_flip'] += 1
                events.append(_violation(
                    'binary_flip', step,
                    f'{action_type}({object_name}) left {target_key} at {bit_tp1} '
                    f'(was {bit_t}; expected {1 - bit_t}).',
                    subrule='no_flip',
                    action=action,
                    action_type=action_type,
                    object=object_name,
                    causal_key=target_key,
                    observed={target_key: {'t': bit_t, 't+1': bit_tp1}},
                    expected=1 - bit_t,
                ))

        # held_bit: applicable when action is PickupObject or PutObject
        if action_type in ('PickupObject', 'PutObject'):
            n_applicable += 1
            expected = 1 if action_type == 'PickupObject' else 0
            target_key = find_causal_key(keys, object_name, '_pickedup')
            bit_tp1 = _read_bit(pred_causals[t + 1], keys, target_key)
            bit_t = _read_bit(pred_causals[t], keys, target_key)
            if target_key is None or bit_tp1 is None:
                counts['held_bit'] += 1
                events.append(_violation(
                    'held_bit', step,
                    f'Could not resolve {action_type} target {object_name}_pickedup.',
                    subrule='missing_target',
                    action=action,
                    action_type=action_type,
                    object=object_name,
                    expected=expected,
                ))
            elif bit_tp1 != expected:
                counts['held_bit'] += 1
                events.append(_violation(
                    'held_bit', step,
                    f'{action_type}({object_name}) left {target_key} at {bit_tp1} '
                    f'(expected {expected}).',
                    subrule='pickup' if action_type == 'PickupObject' else 'put',
                    action=action,
                    action_type=action_type,
                    object=object_name,
                    causal_key=target_key,
                    observed={target_key: {'t': bit_t, 't+1': bit_tp1}},
                    expected=expected,
                ))

        # heating_while_open: action-conditional on Microwave interactions
        if object_name == 'Microwave' and action_type in ('ToggleObject', 'OpenObject'):
            if microwave_open_key and microwave_on_key:
                n_applicable += 1
                open_t = _read_bit(pred_causals[t], keys, microwave_open_key)
                on_t = _read_bit(pred_causals[t], keys, microwave_on_key)
                open_tp1 = _read_bit(pred_causals[t + 1], keys, microwave_open_key)
                on_tp1 = _read_bit(pred_causals[t + 1], keys, microwave_on_key)
                sub = _heating_subrule(open_t, on_t, open_tp1, on_tp1)
                if sub is not None:
                    counts['heating_while_open'] += 1
                    subtotals['heating_while_open'][sub] += 1
                    events.append(_violation(
                        'heating_while_open', step,
                        f'Microwave entered open+on via {sub}: '
                        f'(open, on) {open_t, on_t} → {open_tp1, on_tp1}.',
                        subrule=sub,
                        action=action,
                        action_type=action_type,
                        object='Microwave',
                        observed={'open': {'t': open_t, 't+1': open_tp1},
                                  'on': {'t': on_t, 't+1': on_tp1}},
                        expected='not both open and on',
                    ))

        # single_held: action-conditional on PickupObject
        if action_type in single_held_actions:
            if egg_held_key and plate_held_key:
                n_applicable += 1
                egg_t = _read_bit(pred_causals[t], keys, egg_held_key)
                plate_t = _read_bit(pred_causals[t], keys, plate_held_key)
                egg_tp1 = _read_bit(pred_causals[t + 1], keys, egg_held_key)
                plate_tp1 = _read_bit(pred_causals[t + 1], keys, plate_held_key)
                sub = _held_subrule(egg_t, plate_t, egg_tp1, plate_tp1)
                if sub is not None:
                    counts['single_held'] += 1
                    subtotals['single_held'][sub] += 1
                    events.append(_violation(
                        'single_held', step,
                        f'Both movables became held via {sub}: '
                        f'(egg, plate) {egg_t, plate_t} → {egg_tp1, plate_tp1}.',
                        subrule=sub,
                        action=action,
                        action_type=action_type,
                        object='Egg+Plate',
                        observed={'egg_pickedup': {'t': egg_t, 't+1': egg_tp1},
                                  'plate_pickedup': {'t': plate_t, 't+1': plate_tp1}},
                        expected='at most one picked up',
                    ))

        _commit(step, counts, events, n_applicable)
        total_applicable += n_applicable

    grand = int(sum(totals.values()))
    # M_RV: violations normalised by the total number of applicable rule checks.
    # Fall back to dividing by number of transitions when no rules were applicable.
    n_scored = max(T - 1, 1)
    denom = total_applicable if total_applicable > 0 else n_scored
    m_rv = float(grand) / float(denom)
    return {
        'rule_definitions': dict(RULE_DEFINITIONS),
        'per_step': per_step,
        'violations': all_events,
        'totals': totals,
        'subtotals': subtotals,
        'violations_total': grand,
        'total_applicable_rules': total_applicable,
        'M_RV': m_rv,
        # Keep legacy key for backward compatibility.
        'violations_per_step_mean': m_rv,
        'n_transitions': T - 1,
        'n_actions_used': n_trans,
    }


def build_violations_payload(n_value: int, mode_tag: str, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One report: a flat ``events`` list plus per-rule counts."""
    events = []
    samples_with = []
    counts_by_rule = {rule: 0 for rule in RULE_NAMES}
    for rec in records:
        sample = dict(rec.get('sample') or {})
        viols = list(rec.get('violations') or [])
        for ev in viols:
            rule = ev.get('rule')
            if rule in counts_by_rule:
                counts_by_rule[rule] += 1
            events.append({
                **sample,
                'rule': rule,
                'subrule': ev.get('subrule'),
                'message': ev.get('message'),
                'step': ev.get('step'),
                'object': ev.get('object'),
                'action': ev.get('action'),
                'action_type': ev.get('action_type'),
                'observed': ev.get('observed'),
                'expected': ev.get('expected'),
                'causal_key': ev.get('causal_key'),
                'rule_definition': ev.get('rule_definition'),
            })
        if int(rec.get('violations_total') or 0) > 0 or viols:
            samples_with.append({
                'sample': sample,
                'totals': rec.get('totals', {}),
                'subtotals': rec.get('subtotals', {}),
                'violations_total': rec.get('violations_total', len(viols)),
                'violations': viols,
            })
    return {
        'N': n_value,
        'world_model': mode_tag,
        'n_samples_scored': len(records),
        'n_samples_with_violations': len(samples_with),
        'n_violation_events': len(events),
        'counts_by_rule': counts_by_rule,
        'rule_definitions': RULE_DEFINITIONS,
        'events': events,
        'samples_with_violations': samples_with,
    }


class RuleConsistencyMetric(SequenceMetric):
    name = 'rule_consistency'

    def __init__(self, single_held_on_pickup_only: bool = True):
        self.single_held_on_pickup_only = single_held_on_pickup_only
        self.last_result: Optional[Dict[str, Any]] = None

    def score_causal_sequence(
        self,
        pred_causals,
        keys: Sequence[str],
        **kwargs,
    ) -> Dict[str, Any]:
        actions = kwargs.get('actions') or []
        result = evaluate_sequence(
            pred_causals,
            keys,
            actions=actions,
            single_held_on_pickup_only=self.single_held_on_pickup_only,
        )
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
                {k: step[k] for k in ('step', *RULE_NAMES, 'total', 'n_applicable')}
                for step in result['per_step']
            ]),
            f'{self.name}_violations_json': json.dumps(result['violations']),
        }
        for rule in RULE_NAMES:
            flat[f'{self.name}_{rule}_total'] = result['totals'][rule]
        for rule, subs in result['subtotals'].items():
            for sub, count in subs.items():
                flat[f'{self.name}_{rule}_{sub}_total'] = count
        return flat
