from typing import Type, Callable, Optional, Literal

import numpy as np

from reasoners.benchmark import GWEvaluator

from reasoners import LanguageModel, Reasoner, SearchAlgorithm
from reasoners.algorithm import MCTS, MCTSNode, MCTSAggregation

from world_model import CausalWorldModel, LMWorldModel, NonCausalWorldModel, VLMWorldModel, GWState, GWAction
from search_config import GWConfig
import utils
from causal_mappers import MLP
import wandb
from typing import List, Tuple
import pickle
import os


def node_visualizer(x: MCTSNode):
#     if not x.state:
#         return {}
#     return {"question": x.state[-1].sub_question, "answer": x.state[-1].sub_answer}
    pass

def check_goal_satisfied(node: MCTSNode, goal_value: float = 100.0) -> bool:
    """
    Recursively check if any node in the MCTS tree has a goal satisfied value equal to the specified goal_value.
    
    :param node: The current node to check.
    :param goal_value: The goal value to check against.
    :return: True if any node satisfies the goal, otherwise False.
    """
    if hasattr(node, 'reward_details') and node.reward_details['goal_reached'][1] == goal_value:
        return True
    if node.children:
        for child in node.children:
            if check_goal_satisfied(child, goal_value):
                return True
    return False

def eval_outputs(directory: str, goal_value: float = 100.0) -> Tuple[float, List[bool], List[str]]:
    """
    Evaluate all output files in the given directory to check if any node has a goal satisfied value of 100.0.
    
    :param directory: The directory containing the output files.
    :param goal_value: The goal value to check against.
    :return: A tuple containing the accuracy, a list of booleans indicating if each file satisfied the goal,
             and a list of filenames of files that failed to satisfy the goal.
    """
    total_files = 0
    correct_files = 0
    result_list = []
    failed_filenames = []

    for filename in os.listdir(directory):
        if filename.endswith('.pkl'):
            total_files += 1
            file_path = os.path.join(directory, filename)
            with open(file_path, 'rb') as file:
                result = pickle.load(file)
                goal_satisfied = check_goal_satisfied(result.tree_state, goal_value)
                result_list.append(goal_satisfied)
                if goal_satisfied:
                    correct_files += 1
                else:
                    failed_filenames.append(filename)

    accuracy = correct_files / total_files if total_files > 0 else 0.0
    return accuracy, result_list, failed_filenames

def eval_accuracy(log_dir):
    return eval_outputs(log_dir)[0]

def rap_biscuit(base_model: LanguageModel,
              prompt: dict,
              search_algo: Type[SearchAlgorithm] = MCTS,
              resume: int = 0,
              depth_limit: int = 4,
              force_terminating_on_depth_limit: bool = True,
              batch_size: int = 2,
              temperature: float = 0.8,
              early_stop_base: int = 2,
              early_stop_threshold: float = 0.5,
              reward_alpha: float = 0.5,
              goal_reached_reward = 100000,
              goal_reward_default = 0,
              reward_confidence_default: float = 0.8,
              cum_reward: Callable[[list[float]], float] = np.mean,
              calc_q: Callable[[list[float]], float] = max,
              log_dir: Optional[str] = None,
              disable_log: bool = False,
              disable_tqdm: bool = False,
              output_trace_in_each_iter: bool = True,
              aggregate: bool = True,
              crl_model_path: str = None,
              causal_mapper_path: str = None,
              nl_model_path: Optional[str] = None,
              tokenizer_path: str = None,
              autoencoder_path: str = None,
              device='cuda',
              config_file: str = "examples/gridworld/val_metadata.json",
              data_path : str = "examples/gridworld/data/step_2.pth",
              n_iters: int = 30,
              use_causal_wm: bool = True,
              # 'cwm'  : BISCUIT causal world model (image input)
              # 'ncwm' : non-causal ablation, same image input and frozen AE
              # 'vlm'  : vision-language baseline, reads the same image, rolls out in text
              # 'lm'   : LLM text world model baseline
              # Defaults to the legacy --use_causal_wm boolean when left unset.
              world_model_type: str = None,
              ncwm_model_path: str = None,
              dense_mapper_path: str = None,
              # 'auto' reads the second stage off the checkpoint; 'ncwm' is the flow
              # variant, 'ncwm_vae' the VAE one.
              ncwm_model_type: str = 'auto',
              # Default is LLaVA-1.5, which works on transformers 4.43.x + torch 2.2.
              # Qwen2-VL needs >=4.45; Qwen2.5-VL needs >=4.49 and torch>=2.4.
              # Pin revision a272c74: the Hub tip's tokenizer.json needs tokenizers>=0.20.
              vlm_path: str = 'llava-hf/llava-1.5-7b-hf',
              vlm_revision: Optional[str] = 'a272c74',
              vlm_quantized: Optional[str] = None,
              perturbation: str = 'none',
              perturbation_severity: float = 0.0,
              perturbation_target: str = 'all',
              perturbation_scope: str = 'observation',
              perturbation_seed: int = 0,
              sprite_path: str = '../data_generation/sprites/',
              # Modality-native attacks (image for CWM, text for LM baseline).
              # Prefer these over causal-state ``perturbation`` when comparing
              # robustness of each model's native observation channel.
              modality_perturbation: str = 'none',
              modality_perturbation_severity: float = 0.0,
              **search_algo_params):

    run = wandb.init(project='gridworld_mcts', name=f'{search_algo.__name__}_depth_{depth_limit}_data_{data_path.split("/")[-1]}-w_exp_{search_algo_params["w_exp"]}')
    run.mark_preempting()
    search_algo_params |= {'cum_reward': cum_reward, 'calc_q': calc_q, 'disable_tqdm': disable_tqdm, 'depth_limit': depth_limit, 'n_iters': 20, "parallel_actions": False}
    if world_model_type is None:
        world_model_type = 'cwm' if use_causal_wm else 'lm'
    if world_model_type not in ('cwm', 'ncwm', 'vlm', 'lm'):
        raise ValueError(f"Unknown world_model_type: {world_model_type}. Choose from cwm, ncwm, vlm, lm.")
    # cwm, ncwm and vlm all read the initial frame, so image attacks apply to all three.
    uses_image = world_model_type in ('cwm', 'ncwm', 'vlm')

    crl_model = None
    if world_model_type == 'cwm':
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(crl_model_path, autoencoder_path, causal_mapper_path, tokenizer_path, nl_model_path, device=device)
        world_model = CausalWorldModel(crl_model=crl_model, causal_mapper=causal_mapper, nl_model=nl_model, tokenizer=tokenizer, device=device, max_steps=depth_limit, config_file=config_file)
    elif world_model_type == 'ncwm':
        if ncwm_model_path is None or dense_mapper_path is None:
            raise ValueError('world_model_type="ncwm" needs --ncwm_model_path and --dense_mapper_path.')
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_ncwm_models(ncwm_model_path, autoencoder_path, dense_mapper_path, tokenizer_path, nl_model_path, device=device, ncwm_model_type=ncwm_model_type)
        world_model = NonCausalWorldModel(ncwm_model=crl_model, causal_mapper=causal_mapper, nl_model=nl_model, tokenizer=tokenizer, device=device, max_steps=depth_limit, config_file=config_file)
    elif world_model_type == 'vlm':
        from vlm import HFVLModel
        # The VLM is the world model only. The planner keeps proposing and scoring
        # actions with base_model, exactly as it does for cwm and ncwm, so the search
        # is held fixed and only the world model changes across the comparison.
        vlm_model = HFVLModel(vlm_path, device=device, quantized=vlm_quantized,
                              revision=vlm_revision)
        world_model = VLMWorldModel(vlm_model=vlm_model, prompt=prompt, device=device,
                                    max_steps=depth_limit, config_file=config_file)
    else:
        world_model = LMWorldModel(lm_model=base_model, prompt=prompt, device=device, max_steps=depth_limit)
    config = GWConfig(base_model=base_model, prompt=prompt, batch_size=batch_size,
                      reward_alpha=reward_alpha, goal_reached_reward=goal_reached_reward,
                      goal_reward_default=goal_reward_default, config_file=config_file, world_model=world_model, reward_selfeval_scale=15.0)
    search_algo = search_algo(**search_algo_params)
    reasoner = Reasoner(world_model=world_model, search_config=config, search_algo=search_algo)

    evaluator = GWEvaluator(config_file=config_file, data_path=data_path, init_prompt=prompt)

    # Apply a shared causal-state corruption (random perturbation or goal-aware
    # adversarial attack) identically to CWM (image) and LM baseline (text).
    if perturbation != 'none':
        from perturbations import ADVERSARIAL_ATTACKS, RANDOM_PERTURBATIONS, apply_perturbation_to_evaluator
        if perturbation in RANDOM_PERTURBATIONS and perturbation_severity <= 0:
            print(f"[perturbation] skipped: random type={perturbation} with severity={perturbation_severity}")
        else:
            # Adversarial attacks use severity as an edit budget (default 1.0 = one key).
            severity = perturbation_severity if perturbation_severity > 0 else 1.0
            apply_perturbation_to_evaluator(
                evaluator, perturbation, severity,
                target=perturbation_target, scope=perturbation_scope,
                base_seed=perturbation_seed, sprite_path=sprite_path)
            kind = 'adversarial' if perturbation in ADVERSARIAL_ATTACKS else 'random'
            print(f"[{kind}] type={perturbation} severity={severity} "
                  f"target={perturbation_target} scope={perturbation_scope}")

    # Modality-native attacks: img_* corrupts pixels for CWM; txt_* corrupts
    # init text for the LM baseline (see modality_perturbations.py).
    if modality_perturbation != 'none':
        from modality_perturbations import (
            IMAGE_ATTACKS, IMAGE_WHITEBOX, TEXT_ADVERSARIAL, TEXT_ATTACKS,
            apply_modality_perturbation_to_evaluator, resolve_modality_attack,
        )
        resolve_modality_attack(modality_perturbation, uses_image=uses_image)
        mod_sev = modality_perturbation_severity
        if mod_sev <= 0 and modality_perturbation in TEXT_ADVERSARIAL:
            mod_sev = 1.0
        if mod_sev <= 0 and modality_perturbation in IMAGE_WHITEBOX:
            mod_sev = 8 / 255  # classic FGSM/PGD epsilon
        if mod_sev <= 0:
            print(f"[modality] skipped: type={modality_perturbation} with severity={modality_perturbation_severity}")
        else:
            encoder = None
            if modality_perturbation in IMAGE_WHITEBOX:
                if world_model_type == 'vlm':
                    raise ValueError(
                        f"{modality_perturbation} is computed through the autoencoder encoder, "
                        "which the VLM baseline does not share. Feeding it those images would "
                        "make the attack white-box for cwm/ncwm but only a transfer attack for "
                        "vlm, so the numbers would not be comparable. Use a fixed image "
                        "corruption instead.")
                if crl_model is None:
                    raise ValueError(f"{modality_perturbation} requires an image world model "
                                     f"(world_model_type='cwm' or 'ncwm') with a loaded AE.")
                encoder = crl_model.autoencoder.encoder
            apply_modality_perturbation_to_evaluator(
                evaluator, modality_perturbation, mod_sev,
                scope=perturbation_scope, base_seed=perturbation_seed,
                encoder=encoder, device=device)
            channel = 'image' if modality_perturbation in IMAGE_ATTACKS else 'text'
            print(f"[modality-{channel}] type={modality_perturbation} severity={mod_sev} "
                  f"scope={perturbation_scope}")

    accuracy = evaluator.evaluate(reasoner, num_shot=2, resume=resume, log_dir=log_dir)
    acc_wandb = eval_accuracy(evaluator.log_dir + '/algo_output')
    wandb.log({"accuracy": acc_wandb})

if __name__ == '__main__':
    import os
    import sys
    import json
    import warnings
    import fire
    import random
    import torch
    
    # seed everything
    seed = 2
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # torch.backends.cudnn.deterministic = True
    
    llama_ckpts = os.environ.get("LLAMA_CKPTS", None)
    llama_2_ckpts = os.environ.get("LLAMA_2_CKPTS", None)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank != 0:
        sys.stdout = open(os.devnull, 'w')
        warnings.filterwarnings('ignore')


    def main(base_lm: Literal['llama', 'llama.cpp', 'llama-2', 'hf', 'exllama', 'exllamav2'] = 'llama-2',
             llama_ckpts: str = llama_ckpts,
             llama_2_ckpts: str = llama_2_ckpts,
             llama_size: str = '13B',
             llama_cpp_path: str = None,
             llama_cpp_n_batch: int = 768,
             hf_path: str = 'meta-llama/Llama-2-13b-hf',
             hf_peft_path: Optional[str] = None,
             hf_quantized: Optional[Literal['awq', 'int8', 'fp4', 'nf4']] = None,
             hf_load_awq_path: Optional[str] = None,
             exllama_model_dir: str = 'WizardMath-13B-V1.0-GPTQ',
             exllama_lora_dir: Optional[str] = None,
             exllama_mem_map: Optional[str] = None,
             exllamav2_model_dir: str = 'WizardMath-13B-V1.0-GPTQ',
             exllamav2_lora_dir: Optional[str] = None,
             exllamav2_mem_map: Optional[str] = None,
             batch_size: int = 1,
             prompt: str = 'examples/gridworld/prompts/prompt_2step.json',
             disable_log: bool = False,
             disable_tqdm: bool = False,
             **kwargs):
        
        with open(prompt) as f:
            prompt = json.load(f)
        if base_lm in ['llama', 'llama2']:
            import torch
            import torch.backends.cudnn
            np.random.seed(0)
            random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed(0)
            torch.backends.cudnn.deterministic = True

        if base_lm == 'llama':
            from reasoners.lm import LlamaModel
            base_model = LlamaModel(llama_ckpts, llama_size, max_batch_size=batch_size)
        elif base_lm == 'llama.cpp':
            from reasoners.lm import LlamaCppModel
            base_model = LlamaCppModel(llama_cpp_path, n_batch=llama_cpp_n_batch, n_ctx=8192)
        elif base_lm == 'llama-2':
            from reasoners.lm import Llama2Model
            base_model = Llama2Model(llama_2_ckpts, llama_size, max_batch_size=batch_size)
        elif base_lm == 'hf':
            from reasoners.lm import HFModel
            base_model = HFModel(hf_path, hf_path, max_batch_size=batch_size, max_new_tokens=512,
                                 peft_pth=hf_peft_path, quantized=hf_quantized, load_awq_pth=hf_load_awq_path)
        elif base_lm == 'exllama':
            from reasoners.lm import ExLlamaModel
            base_model = ExLlamaModel(exllama_model_dir, exllama_lora_dir, mem_map=exllama_mem_map,
                                      max_batch_size=batch_size, max_new_tokens=200, max_seq_length=3072)
        elif base_lm == 'exllamav2':
            from reasoners.lm import ExLlamaV2Model
            base_model = ExLlamaV2Model(exllamav2_model_dir, exllamav2_lora_dir, mem_map=exllamav2_mem_map,
                                      max_batch_size=batch_size, max_new_tokens=200, max_seq_length=3072)
        else:
            assert False, f'cannot resolve {base_lm=}'
        rap_biscuit(base_model=base_model,
                  prompt=prompt,
                  batch_size=batch_size,
                  disable_log=disable_log or local_rank != 0,
                  disable_tqdm=disable_tqdm or local_rank != 0,
                  **kwargs)


    fire.Fire(main)
