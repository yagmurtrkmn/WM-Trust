import datasets
import json
from tqdm import tqdm
import torch
import os, pickle
from datetime import datetime
import sys
import random
from reasoners import Evaluator
import copy

sys.path.append(os.path.join(os.path.dirname(__file__), '../../../data_generation'))
# from gridworld import Gridworld, TrafficLight, GridEntity
import numpy as np
import reasoners.benchmark.ithor_utils as ithor_utils


def rap_bw_extractor(algo_output):
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    # to make sure the plan is saved before evaluation in multi-process setting
    try:
        if algo_output.trace is None:
            print("No plan found")
            return ""
        else:
            return "\n".join(algo_output.trace[1])
    except Exception as e:
        print("Error in output extraction,", e)
        return ""


def get_icl(init_prompt, examples):
    icl = init_prompt["intro"] + \
          "\n".join([
              "[STATEMENT]\nAs initial conditions I have that, " + \
              example["init"] + \
              ".\nMy goal is to have that " + \
              example["goal"] + \
              ".\n\nMy plan is as follows:\n\n[PLAN]" + \
              example["plan"]
              for example in examples
          ])
    icl += "\n[STATEMENT]\nAs initial conditions I have that, <init_state>\nMy goal is to <goals>\n\nMy plan is as follows:\n\n[PLAN]<action>"
    return icl


class ITHOREvaluator(Evaluator):
    def __init__(self,
                 config_file,
                 data_path,
                 init_prompt,
                 disable_log=False,
                 disable_tqdm=False,
                 output_extractor=rap_bw_extractor,
                 answer_extractor=lambda x: x,
                 sample_prompt_type="rap",
                 output_dir='examples/ithor/output/') -> None:

        self.init_prompt = init_prompt
        self.output_extractor = output_extractor
        self.answer_extractor = answer_extractor
        self.input_processor = lambda x: x
        self.full_dataset = ithor_utils.load_ithor_data(data_path, config_file,
                                                        return_intermediate=True)  # [{"goal": str, "init": str}]
        self._dataset_name = 'ithor'
        self.disable_log = disable_log
        self.disable_tqdm = disable_tqdm
        self.sample_prompt_type = sample_prompt_type
        self.output_dir = output_dir

        # self.lm_plan_file = "tmp_plan.txt"
        self.config_file = config_file
        self.config = json.load(open(config_file, 'r'))
        self._init_ithor()

    def sample_prompt(self,
                      shuffle_prompt=True,
                      num_shot=4):

        sample_prompt_type = self.sample_prompt_type
        if sample_prompt_type == "rap":
            if shuffle_prompt:
                examples = random.sample(self.init_prompt["example_pool"], num_shot)
            else:
                examples = self.init_prompt["example_pool"][:num_shot]

            icl = get_icl(self.init_prompt, examples)

            prompt = copy.deepcopy(self.init_prompt)
            prompt["icl"] = icl
            prompt["icl_list"] = [icl]
            examples = copy.deepcopy(examples)
            for i in range(5):
                new_examples = []
                for example in examples:
                    if len(example["states"]) > 1:
                        new_examples.append({
                            "init": example["states"][0],
                            "goal": example["goal"],
                            "plan": "\n" + "\n".join(example["plan"].split("\n")[3:]),
                            "states": example["states"][1:]
                        })
                    else:
                        new_examples.append(example)
                examples = copy.deepcopy(new_examples)
                icl = get_icl(self.init_prompt, examples)
                prompt["icl_list"].append(icl)
        else:
            raise NotImplementedError
        # print("prompt:",  prompt)
        return prompt

    def eval_output(self, answer, output, cm_satisfied: bool):
        # Save the plan, then score with the MCTS/world-model goal flag already
        # computed by Evaluator.evaluate (check_goal_satisfied on the search tree).
        # The AI2-THOR simulation path below was left incomplete; final paper accuracy
        # still comes from ithor_simulation_eval.eval_accuracy on action_plans/.
        action_plan = output or ""
        uid = answer['uid']
        if not os.path.exists(f'{self.log_dir}/action_plans/'):
            os.makedirs(f'{self.log_dir}/action_plans/')
        print(f"Saving action plan to {self.log_dir}/action_plans/{uid}.txt")
        with open(f"{self.log_dir}/action_plans/{uid}.txt", 'w') as f:
            f.write(action_plan)
        return bool(cm_satisfied)

    def _init_ithor(self):
        pass
