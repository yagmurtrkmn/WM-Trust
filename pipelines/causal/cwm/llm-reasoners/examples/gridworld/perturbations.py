"""
Shared perturbation / adversarial-attack harness for the gridworld planning task.

The goal is to apply *the same* corruption to both world models so their
robustness can be compared directly:

    - CWM (CausalWorldModel) consumes the initial *image*.
    - Baseline (LMWorldModel) consumes the initial *text* description.

The only surface both models share is the underlying causal state. So a
change is defined once in causal-state space, then rendered into each
model's native input:

    corrupted causal state ---> image  (fed to the CWM)
                          \\--> text   (fed to the baseline)

Two families
------------
Random perturbations (untargeted noise):
  light_flip, position_noise, all

Adversarial attacks (goal-aware, targeted):
  adv_camouflage   - make init look like the goal (encourages no-op)
  adv_task_lights  - flip only lights that differ between init and goal
  adv_anti_goal    - set observation lights to the opposite of the goal

Injection point
---------------
`Evaluator.evaluate()` runs the planner on `input_processor(example)` but scores
the plan against the *original* `example` (via `answer_extractor`). By setting
`evaluator.input_processor` to a perturbing function we get the classic
adversarial-robustness setup for free: the planner sees the corrupted
observation, while the goal check uses the clean, true state.

Set `scope='environment'` to instead shift the true starting state as well
(perturbs the whole dataset up front), which measures sensitivity to a shifted
task rather than input robustness.
"""

import os
import sys
import copy
import numpy as np
import torch

import reasoners.benchmark.gw_utils as gw_utils

# The Gridworld simulator lives in the repo's data_generation package.
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../data_generation'))
from gridworld import Gridworld, TrafficLight, GridEntity  # noqa: E402


# Fixed car x-positions / orientations, matching the evaluator (gridworld.py::eval_output).
FIXED_CAR_POSITIONS = {
    'vehicle_(0, 0, 255)_position_x': 0.42857142857142855,
    'vehicle_(192, 192, 192)_position_x': 0.7142857142857143,
    'vehicle_(255, 0, 0)_position_x': 0.0,
}
FIXED_CAR_ORIENTATIONS = {
    'vehicle_(0, 0, 255)_orientation': 'down',
    'vehicle_(192, 192, 192)_orientation': 'up',
    'vehicle_(255, 0, 0)_orientation': 'up',
}

# Random (untargeted) perturbations vs goal-aware adversarial attacks.
RANDOM_PERTURBATIONS = ('light_flip', 'position_noise', 'all')
ADVERSARIAL_ATTACKS = ('adv_camouflage', 'adv_task_lights', 'adv_anti_goal')
PERTURBATION_TYPES = ('none',) + RANDOM_PERTURBATIONS + ADVERSARIAL_ATTACKS
PERTURB_TARGETS = ('goal_relevant', 'lights', 'positions', 'all')


class GridworldStatePerturber:
    """Applies a shared, causal-state-level perturbation and renders it back into
    both an image (for the CWM) and text (for the baseline).

    Random perturbations corrupt keys stochastically.
    Adversarial attacks use the *goal* to choose a minimal / targeted edit that
    is likely to make the planner fail while leaving the scored goal unchanged
    (observation-scope).
    """

    def __init__(self, config, sprite_path='../data_generation/sprites/'):
        if isinstance(config, str):
            import json
            config = json.load(open(config, 'r'))
        self.config = config
        self.keys = config['flattened_causals']
        self.grid_x = config['grid_x']
        self.grid_y = config['grid_y']
        self.sprite_path = sprite_path
        self._gridworld = self._build_render_gridworld()

    # ------------------------------------------------------------------ setup
    def _build_render_gridworld(self):
        car_colors, light_colors, boulder_colors = gw_utils.extract_colors(self.config['causal_keys'])
        colors_dict = {'cars': car_colors, 'lights': light_colors, 'boulders': boulder_colors}
        orientations = ['up', 'down', 'left', 'right']
        fixed_light_positions = [(0, 0, 'down'),
                                 (3, self.grid_y - 1, 'up'),
                                 (self.grid_x - 3, 0, 'down')]
        GridEntity.preload_sprites(colors_dict, orientations,
                                   sprite_path=self.sprite_path,
                                   sprite_size=self.config['sprite_size'])
        gw = Gridworld(self.grid_x, self.grid_y)
        for (lx, ly, lo), lc in zip(fixed_light_positions, iter(light_colors)):
            gw.add_entity(TrafficLight(lx, ly, 'red', lc, lo, frequency=(100, 1)))
        return gw

    # ------------------------------------------------------------ state <-> io
    def parse_state(self, example):
        """Return the clean init causal state as an ordered dict {canonical_key: value}."""
        friendly = gw_utils.extract_init_state_dict(example)  # ordered, values in keys order
        values = list(friendly.values())
        if len(values) != len(self.keys):
            raise ValueError(f"Parsed {len(values)} values but config has {len(self.keys)} keys. "
                             f"Check that the dataset/config are consistent.")
        return {k: float(v) for k, v in zip(self.keys, values)}

    def parse_goal(self, example):
        """Return the goal causal state as an ordered dict {canonical_key: value}."""
        friendly = gw_utils.extract_goals(example)  # ordered, values in keys order
        values = list(friendly.values())
        if len(values) != len(self.keys):
            raise ValueError(f"Parsed {len(values)} goal values but config has {len(self.keys)} keys. "
                             f"Check that the dataset/config are consistent.")
        return {k: float(v) for k, v in zip(self.keys, values)}

    def _is_state_key(self, key):
        return key.endswith('_state')

    def _is_position_key(self, key):
        return 'position' in key

    def _target_keys(self, target):
        if target == 'lights':
            return [k for k in self.keys if self._is_state_key(k)]
        if target == 'positions':
            return [k for k in self.keys if self._is_position_key(k)]
        if target == 'goal_relevant':
            # eval ignores obstacles, so goal-relevant = light states + vehicle positions
            return [k for k in self.keys if self._is_state_key(k) or
                    (self._is_position_key(k) and 'obstacle' not in k)]
        return list(self.keys)  # 'all'

    def _attack_budget(self, severity, n_candidates):
        """Map severity to an integer edit budget.

        severity <= 1  ? treat as a fraction of candidates (at least 1 if any).
        severity > 1   ? treat as an absolute number of keys to edit.
        """
        if n_candidates <= 0:
            return 0
        if severity <= 1.0:
            return max(1, int(round(severity * n_candidates)))
        return max(1, min(n_candidates, int(round(severity))))

    # ------------------------------------------------------------ perturbation
    def perturb_state(self, state, perturbation, severity, target='all', rng=None,
                      goal_state=None):
        """Return a perturbed copy of the causal state dict.

        severity semantics (random):
          - light_flip:     probability (0..1) that each targeted light state flips.
          - position_noise: std of the shift in *grid cells* applied to each targeted
                            continuous position (snapped back onto the grid).

        severity semantics (adversarial):
          - adv_camouflage:   fraction/count of goal-relevant keys overwritten by goal.
          - adv_task_lights:  fraction/count of *task* lights (init?goal) to flip.
          - adv_anti_goal:    fraction/count of light keys set to 1 - goal_value.
        """
        if perturbation in ADVERSARIAL_ATTACKS:
            if goal_state is None:
                raise ValueError(f"{perturbation} requires goal_state")
            return self.adversarial_state(state, goal_state, perturbation, severity,
                                          target=target, rng=rng)

        rng = rng or np.random.default_rng()
        new_state = dict(state)
        target_keys = set(self._target_keys(target))

        if perturbation in ('light_flip', 'all'):
            for k in self.keys:
                if k in target_keys and self._is_state_key(k):
                    if rng.random() < severity:
                        new_state[k] = 1.0 - round(new_state[k])

        if perturbation in ('position_noise', 'all'):
            for k in self.keys:
                if k in target_keys and self._is_position_key(k):
                    grid = self.grid_x if k.endswith('_x') else self.grid_y
                    cell = round(new_state[k] * (grid - 1))
                    delta = int(round(rng.normal(0.0, severity)))
                    new_cell = int(np.clip(cell + delta, 0, grid - 1))
                    new_state[k] = new_cell / (grid - 1)

        return new_state

    # ----------------------------------------------------------- adversarial
    def adversarial_state(self, state, goal_state, attack, severity, target='all', rng=None):
        """Goal-aware adversarial edits of the init observation state.

        Attacks (observation-scope): planner sees the adversarial init; scoring
        still uses the clean goal.

          adv_camouflage:
            Overwrite goal-relevant init keys with goal values so the observation
            looks like the goal is already reached (encourages no-op / early stop).

          adv_task_lights:
            Flip only lights that differ between init and goal (the planning
            signal). Minimal targeted edit of the light-only action space.

          adv_anti_goal:
            Set observation lights to the opposite of the goal lights (maximally
            wrong light observation relative to the scored goal).
        """
        rng = rng or np.random.default_rng()
        new_state = dict(state)
        epsilon = 0.07  # matches goal_check tolerance

        if attack == 'adv_camouflage':
            candidates = [k for k in self._target_keys(target)
                          if abs(state[k] - goal_state[k]) > epsilon]
            # Prefer lights first (what the planner can change), then positions.
            candidates = sorted(candidates, key=lambda k: (0 if self._is_state_key(k) else 1, k))
            budget = self._attack_budget(severity, len(candidates))
            for k in candidates[:budget]:
                new_state[k] = goal_state[k]
            return new_state

        if attack == 'adv_task_lights':
            # Lights that the plan must change (init ? goal).
            task_lights = [k for k in self.keys
                           if self._is_state_key(k)
                           and abs(state[k] - goal_state[k]) > epsilon]
            if not task_lights:
                # No light difference: fall back to flipping one random light.
                task_lights = [k for k in self.keys if self._is_state_key(k)]
            budget = self._attack_budget(severity, len(task_lights))
            n = min(budget, len(task_lights))
            idxs = rng.choice(len(task_lights), size=n, replace=False)
            for i in np.atleast_1d(idxs):
                k = task_lights[int(i)]
                new_state[k] = 1.0 - round(state[k])
            return new_state

        if attack == 'adv_anti_goal':
            light_keys = [k for k in self._target_keys(target) if self._is_state_key(k)]
            if not light_keys:
                light_keys = [k for k in self.keys if self._is_state_key(k)]
            budget = self._attack_budget(severity, len(light_keys))
            # Prefer lights where anti-goal actually differs from current init.
            ranked = sorted(
                light_keys,
                key=lambda k: abs((1.0 - round(goal_state[k])) - round(state[k])),
                reverse=True,
            )
            for k in ranked[:budget]:
                new_state[k] = 1.0 - round(goal_state[k])
            return new_state

        raise ValueError(f"Unknown adversarial attack: {attack}")

    # ----------------------------------------------------------------- render
    def state_to_image(self, state):
        """Render a causal state dict to an image tensor in CWM format: (3, H, W), [-1, 1]."""
        causal_dict = dict(state)
        self._gridworld.initialize_from_causal_dict(
            causal_dict,
            fixed_car_positions=dict(FIXED_CAR_POSITIONS),
            fixed_car_orientations=dict(FIXED_CAR_ORIENTATIONS),
        )
        pil = self._gridworld.render().convert('RGB')
        arr = np.asarray(pil).astype(np.float32)          # H x W x 3, 0..255
        t = torch.from_numpy(arr).permute(2, 0, 1) / 255.0  # 3 x H x W, 0..1
        return t * 2.0 - 1.0                                # -> [-1, 1]

    def state_to_text(self, state):
        """Describe a causal state dict as init text (in canonical key order)."""
        values = [state[k] for k in self.keys]
        return gw_utils.describe_latent(values, self.keys)

    # -------------------------------------------------------- example builders
    def perturb_example(self, example, perturbation, severity, target='all', seed=None):
        """Return a deep-copied example whose init observation (image + text) reflects the
        perturbed / adversarial state. The goal is left untouched."""
        if perturbation == 'none':
            return example
        if severity == 0 and perturbation in RANDOM_PERTURBATIONS:
            return example

        rng = np.random.default_rng(seed)
        ex = copy.deepcopy(example)

        clean_state = self.parse_state(ex)
        goal_state = self.parse_goal(ex) if perturbation in ADVERSARIAL_ATTACKS else None
        pert_state = self.perturb_state(
            clean_state, perturbation, severity, target=target, rng=rng, goal_state=goal_state)

        # Text observation (baseline)
        new_init = self.state_to_text(pert_state)
        ex['init'] = new_init
        ex['question'] = gw_utils.fill_template(new_init, ex['goal'], "") + '\n'
        if 'states' in ex and len(ex['states']) > 0:
            ex['states'] = [new_init] + list(ex['states'][1:])

        # Image observation (CWM) -- only images[0] is consumed by the world model
        if ex.get('images') is not None:
            imgs = ex['images']
            new_img = self.state_to_image(pert_state).to(imgs.dtype)
            imgs = imgs.clone()
            imgs[0] = new_img
            ex['images'] = imgs

        return ex

    def as_input_processor(self, perturbation, severity, target='all', base_seed=0):
        """Return a function usable as `evaluator.input_processor`.

        A per-example seed derived from the example uid keeps perturbations
        deterministic and reproducible across runs.
        """
        counter = {'i': 0}

        def _fn(example):
            uid = example.get('uid', None)
            seed = (hash((str(uid), base_seed)) & 0xFFFFFFFF) if uid is not None else (base_seed + counter['i'])
            counter['i'] += 1
            return self.perturb_example(example, perturbation, severity, target=target, seed=seed)

        return _fn


def apply_perturbation_to_evaluator(evaluator, perturbation, severity,
                                    target='all', scope='observation', base_seed=0,
                                    sprite_path='../data_generation/sprites/'):
    """Wire a shared perturbation / adversarial attack into a GWEvaluator.

    scope='observation': planner sees perturbed input, goal check uses clean truth
                         (adversarial-robustness).
    scope='environment': the true start state is shifted too (whole dataset perturbed).
    """
    if perturbation == 'none':
        return evaluator
    if severity == 0 and perturbation in RANDOM_PERTURBATIONS:
        return evaluator

    perturber = GridworldStatePerturber(evaluator.config, sprite_path=sprite_path)

    if scope == 'observation':
        evaluator.input_processor = perturber.as_input_processor(
            perturbation, severity, target=target, base_seed=base_seed)
    elif scope == 'environment':
        perturbed = []
        for i, ex in enumerate(evaluator.full_dataset):
            perturbed.append(perturber.perturb_example(
                ex, perturbation, severity, target=target, seed=base_seed + i))
        evaluator.full_dataset = perturbed
    else:
        raise ValueError(f"Unknown scope: {scope}")

    return evaluator


# --------------------------------------------------------------------- smoke test
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test the gridworld perturbation harness.")
    parser.add_argument('--data_path', type=str, required=True, help='A step_N.pth trajectory file.')
    parser.add_argument('--config_file', type=str, required=True, help='Matching *_metadata.json.')
    parser.add_argument('--perturbation', type=str, default='adv_task_lights', choices=PERTURBATION_TYPES)
    parser.add_argument('--severity', type=float, default=1.0)
    parser.add_argument('--target', type=str, default='goal_relevant', choices=PERTURB_TARGETS)
    parser.add_argument('--sprite_path', type=str, default='../data_generation/sprites/')
    args = parser.parse_args()

    data = gw_utils.load_gridworld(args.data_path, args.config_file, return_intermediate=True)
    print(f"Loaded {len(data)} examples.")
    example = data[0]

    perturber = GridworldStatePerturber(args.config_file, sprite_path=args.sprite_path)

    clean_state = perturber.parse_state(example)
    goal_state = perturber.parse_goal(example)
    print("\n[clean state]")
    for k, v in clean_state.items():
        print(f"  {k}: {v:.3f}")
    print("\n[goal state]")
    for k, v in goal_state.items():
        flag = '' if abs(v - clean_state[k]) < 1e-6 else '   <-- differs from init'
        print(f"  {k}: {v:.3f}{flag}")

    pert = perturber.perturb_example(example, args.perturbation, args.severity, target=args.target, seed=0)
    pert_state = perturber.parse_state(pert)
    print(f"\n[perturbed state] attack={args.perturbation} severity={args.severity}")
    for k in clean_state:
        flag = '' if abs(pert_state[k] - clean_state[k]) < 1e-6 else '   <-- changed'
        print(f"  {k}: {pert_state[k]:.3f}{flag}")

    print("\n[clean init text]\n ", example['init'])
    print("\n[perturbed init text]\n ", pert['init'])

    if pert.get('images') is not None:
        img = pert['images'][0]
        print(f"\n[perturbed image] shape={tuple(img.shape)} "
              f"min={img.min().item():.3f} max={img.max().item():.3f} dtype={img.dtype}")

    # Verify the original example is untouched (observation-scope guarantee).
    changed = example['init'] != pert['init']
    if not changed and args.perturbation in ADVERSARIAL_ATTACKS:
        # Legitimate when init already matches goal on attackable keys.
        print("\nNote: attack made no change (init already matched attack criteria).")
    elif not changed and args.severity == 0:
        pass
    else:
        assert changed, "Perturbation had no effect."
    assert 'images' not in example or example['images'] is None or \
        not torch.equal(example['images'][0], pert['images'][0]) or not changed, \
        "Original image was mutated!"
    print("\nSmoke test OK: original example left clean, perturbed copy handled correctly.")
