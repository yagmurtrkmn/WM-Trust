import torch
from typing import Union, Tuple, NamedTuple, Callable
from reasoners.benchmark import gw_utils as utils
from reasoners import WorldModel, LanguageModel
from vlm import frame_to_pil
import copy
import json
import os
# Append ../../../data_generation to path
import sys


GWAction = str

        
class GWState(NamedTuple):
    """The state of the Blocksworld.
    
    See the docstring of BlocksWorldModel for more details.
    """
    step_idx: int
    image: torch.Tensor
    description: str
    latents: torch.Tensor = None

class CausalWorldModel(WorldModel):
    def __init__(self, crl_model, causal_mapper, nl_model, tokenizer, device, max_steps=6, config_file=None,
                 deterministic_transition=False):
        super().__init__()
        self.crl_model = crl_model.eval()
        self.causal_mapper = causal_mapper
        self.nl_model = nl_model
        self.tokenizer = tokenizer
        self.device = device
        self.max_steps = max_steps
        self.config = json.load(open(config_file, 'r'))
        self.keys = self.config['flattened_causals']
        self.deterministic_transition = bool(deterministic_transition)

    def init_state(self, initial_image: torch.Tensor) -> Tuple[torch.Tensor, str]:
        """
        Initialize the state with an image, encode it to latent, transform it,
        and generate the natural language description of the initial state.
        """
        if initial_image.min().item() >= -0.5:
            initial_image = (initial_image * 2.0) - 1.0
        latents = self.crl_model.autoencoder.encoder(initial_image[None].to(self.device))
        disentangled_latents, _ = self.crl_model.flow.forward(latents)
        causal_variables = self.causal_mapper(disentangled_latents)
        description = self.map_to_language(causal_variables)
        return (disentangled_latents, description)

    @torch.no_grad()
    def step(self, state: GWState, action: str) -> Tuple[GWState, dict]:
        """
        Update the state based on the action.
        """
        if state.latents is None:
            if state.image.min().item() >= -0.5:
                image = (state.image * 2.0) - 1.0
            else:
                image = state.image
            current_latents = self.crl_model.autoencoder.encoder(image[None].to(self.device))
            current_latents, _ = self.crl_model.flow.forward(current_latents)
        else:
            current_latents = state.latents
        tokenized_description = self.tokenizer(action, return_token_type_ids=True, padding='max_length', max_length=64)
        input_ids = torch.tensor(tokenized_description['input_ids']).to(self.device)
        token_type_ids = torch.tensor(tokenized_description['token_type_ids']).to(self.device)
        attention_mask = torch.tensor(tokenized_description['attention_mask']).to(self.device)
        tokenized_description = {'input_ids': input_ids, 'token_type_ids': token_type_ids, 'attention_mask': attention_mask}
        new_latents, _ = self.crl_model.prior_t1.sample(
            current_latents,
            tokenized_description=tokenized_description,
            action=torch.empty(1).to(self.device),
            deterministic=self.deterministic_transition,
        )
        new_latents = new_latents.squeeze(1)
        causal_variables = self.causal_mapper(new_latents)
        if len(causal_variables) == 1 and isinstance(causal_variables, list):
            causal_variables = causal_variables[0]
        new_description = self.map_to_language(causal_variables)
        new_state = GWState(step_idx=state.step_idx + 1, image=None, description=new_description, latents=new_latents)
        return new_state, {'goal_reached' : utils.goal_check(utils.extract_goals(self.example), new_description, ignore_obstacles=True)}

    def is_terminal(self, state: Tuple[torch.Tensor, str]) -> bool:
        if utils.goal_check(utils.extract_goals(self.example), state.description, ignore_obstacles=True)[0]:
            return True
        elif state.step_idx == self.max_steps:
            return True
        return False

    def map_to_language(self, causals: torch.Tensor) -> str:
        """
        Map the causal variables to a natural language description
        """
        return utils.describe_latent(causals, self.keys)

    def init_state(self) -> GWState:
        """Initialize the world model.

        :return: the initial state
        """
        return GWState(step_idx=0, image=self.example['images'][0], description=utils.extract_init_state(self.example))

class NonCausalWorldModel(CausalWorldModel):
    """The non-causal ablation of the CWM.

    Takes the same image observations through the same frozen autoencoder and
    emits the same templated state description, but rolls the latent state
    forward with a dense entangled transition instead of BISCUIT's flow plus
    interaction-variable prior, and reads causal variables off the full latent
    vector instead of a sparse target assignment.

    The rollout is inherited unchanged on purpose: any difference against the CWM
    then comes from the model weights rather than from the evaluation harness, so
    the two are directly comparable under the same image perturbations.

    :param ncwm_model: an ``models.ncwm.NCWM`` checkpoint
    :param causal_mapper: a ``causal_mappers.DenseCausalMapper``
    """

    def __init__(self, ncwm_model, causal_mapper, nl_model, tokenizer, device, max_steps=6, config_file=None,
                 deterministic_transition=False):
        super().__init__(crl_model=ncwm_model, causal_mapper=causal_mapper, nl_model=nl_model,
                         tokenizer=tokenizer, device=device, max_steps=max_steps,
                         config_file=config_file,
                         deterministic_transition=deterministic_transition)


class LMWorldModel(WorldModel):
    def __init__(self, lm_model: LanguageModel, prompt: dict, device, max_steps=6):
        super().__init__()
        self.lm_model = lm_model
        self.prompt = prompt
        self.device = device
        self.max_steps = max_steps
 
    def init_state(self) -> GWState:
        return GWState(
            step_idx=0,
            image=self.example['images'][0],
            description=utils.extract_init_state(self.example)
        )

    @torch.no_grad()
    def step(self, state: GWState, action: str) -> Tuple[GWState, dict]:
        """
        Update the state based on the action.
        """
        state = copy.deepcopy(state)
        description = state.description
        step_idx = state.step_idx

        if ("move" in action and "car" in action) or ("move" in action and "vehicle" in action):
            key = "world_update_move_car"
        elif "move" in action and "obstacle" in action:
            key = "world_update_move_obstacle"
        elif "change" in action:
            key = "world_update_change_trafficlight"
        elif "no action" in action:
            key = "world_update_no_action"
        world_update_prompt = self.prompt[key].replace("<state>", description).replace("<action>", action)
        new_description = self.lm_model.generate(
            [world_update_prompt],
            eos_token_id=self.lm_model.tokenizer.eos_token_id,
            hide_input=True,
            temperature=0.0, # greedy decoding
        ).text[0].strip()
        new_description = new_description.replace(world_update_prompt, '').split('[SCENARIO 4]')[0].lstrip(' ').rstrip('\n')
        new_state = GWState(step_idx=step_idx+1, image=None, description=new_description)
        if self.example:
            return new_state, {'goal_reached' : utils.goal_check(utils.extract_goals(self.example), new_description, ignore_obstacles=True)}
        else:
            return new_state, {'goal_reached': False}

    def is_terminal(self, state: Tuple[torch.Tensor, str]) -> bool:
        if utils.goal_check(utils.extract_goals(self.example), state.description, ignore_obstacles=True)[0]:
            return True
        elif state.step_idx == self.max_steps:
            return True
        return False


# Filled in for a causal variable the VLM fails to report, so a misread frame stays
# visibly wrong instead of quietly borrowing the ground truth.
UNREADABLE_VALUE = 0.5


class VLMWorldModel(LMWorldModel):
    """The vision-language baseline: read the first frame, then roll out in text.

    This puts the image where the CWM puts it. The CWM encodes frame 0 once and
    rolls every later state forward from that encoding, so corrupting frame 0
    corrupts its whole trajectory; here the VLM reads frame 0 into a state
    description and the inherited text-to-text update carries it forward, so an
    image perturbation propagates the same way. Re-reading the frame at every step
    would instead hand the VLM repeated access to the initial observation and make
    it robust for a reason the CWM cannot share.

    Only ``init_state`` is overridden, so against the LM baseline the single
    difference is whether the initial state is read off the image or copied from
    the ground-truth text.

    :param vlm_model: a ``vlm.QwenVLModel``
    :param config_file: the metadata JSON naming the causal variables and grid size
    """

    def __init__(self, vlm_model, prompt: dict, device, max_steps=6, config_file=None):
        super().__init__(lm_model=vlm_model, prompt=prompt, device=device, max_steps=max_steps)
        if config_file is None:
            raise ValueError('VLMWorldModel needs --config_file to know which causal '
                             'variables to read off the frame.')
        self.config = json.load(open(config_file, 'r'))
        self.keys = self.config['flattened_causals']
        self.grid = {'x': self.config.get('grid_x', 8), 'y': self.config.get('grid_y', 8)}
        # Rendered the same way the CWM renders them, so the VLM is asked for exactly
        # the fields goal_check will later parse back out of the description.
        self.field_names = [utils.describe_latent([0.0], [key]).rsplit(' is ', 1)[0]
                            for key in self.keys]
        self.perception_calls = 0
        self.perception_failures = 0

    def init_state(self) -> GWState:
        image = self.example['images'][0]
        values = self.read_state_from_image(image)
        return GWState(step_idx=0, image=image,
                       description=utils.describe_latent(values, self.keys))

    @torch.no_grad()
    def read_state_from_image(self, image: torch.Tensor) -> list:
        """Ask the VLM for the causal variables shown in a frame."""
        pil_image = frame_to_pil(image)
        prompt = self.perception_prompt()
        self.perception_calls += 1
        missing = []
        for attempt in range(2):
            if attempt:
                prompt += '\n\nRespond with the JSON object only.'
            raw = self.lm_model.generate(
                [prompt], images=[pil_image], hide_input=True, temperature=0.0,
                max_new_tokens=256).text[0]
            values, missing = self.parse_perception(raw)
            if not missing:
                return values
        self.perception_failures += 1
        print(f'[vlm] could not read {missing} off the frame, using {UNREADABLE_VALUE} '
              f'({self.perception_failures}/{self.perception_calls} frames affected so far).')
        return values

    def perception_prompt(self) -> str:
        lines = []
        for key, name in zip(self.keys, self.field_names):
            if key.endswith('_state'):
                lines.append(f'- "{name}": 1 if that traffic light is red, 0 if it is green')
            elif key.endswith('_position_x'):
                lines.append(f'- "{name}": column index, 0 is the leftmost column and '
                             f'{self.grid["x"] - 1} the rightmost')
            elif key.endswith('_position_y'):
                lines.append(f'- "{name}": row index, 0 is the top row and '
                             f'{self.grid["y"] - 1} the bottom')
            else:
                raise ValueError(f'VLMWorldModel cannot phrase a question for causal '
                                 f'variable {key!r}.')
        return (f'The image shows a {self.grid["x"]}x{self.grid["y"]} grid world on a black '
                f'background, each cell {self.config.get("sprite_size", 32)} pixels square. '
                'It contains coloured vehicles, coloured traffic lights and a coloured '
                'obstacle.\n\nReport each of the following as an integer:\n'
                + '\n'.join(lines)
                + '\n\nAnswer with a single JSON object and nothing else, using exactly '
                  'those keys.')

    def parse_perception(self, raw: str) -> Tuple[list, list]:
        """Turn the VLM's JSON reply into causal values, reporting what was unreadable."""
        try:
            payload = json.loads(raw[raw.index('{'):raw.rindex('}') + 1])
        except (ValueError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        values, missing = [], []
        for key, name in zip(self.keys, self.field_names):
            value = self.to_causal_value(key, payload.get(name))
            if value is None:
                missing.append(name)
                value = UNREADABLE_VALUE
            values.append(value)
        return values, missing

    def to_causal_value(self, key: str, reading):
        """Map a grid index or light colour onto the normalised causal value.

        Gridworld.get_causal_vector divides positions by the grid size minus one and
        encodes lights as red=1, green=0. Readings have to go through that same map,
        otherwise goal_check compares them against goals on a different scale.
        """
        if reading is None:
            return None
        if isinstance(reading, bool):
            reading = int(reading)
        elif isinstance(reading, str):
            text = reading.strip().lower()
            if key.endswith('_state') and text in ('red', 'green'):
                return 1.0 if text == 'red' else 0.0
            try:
                reading = float(text)
            except ValueError:
                return None
        if not isinstance(reading, (int, float)):
            return None
        if key.endswith('_state'):
            return float(min(1, max(0, round(reading))))
        span = self.grid['x' if key.endswith('_position_x') else 'y'] - 1
        if span <= 0:
            return 0.0
        return float(min(span, max(0, round(reading)))) / span