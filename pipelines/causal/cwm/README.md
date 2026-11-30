# NCWM vs CWM

The Causal World Model (CWM) is BISCUIT-NF. The Non-Causal World Model (NCWM) is the controlled ablation of that model: same data, same frozen autoencoder, same frozen text encoder, and the same rollout code. They differ only in the dynamics and in how causal variables are read out.


|              | CWM (`BISCUITNF`)                                                                                                       | NCWM                                                                                                                                                                         |
| ------------ | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Second stage | Autoregressive normalizing flow that disentangles the autoencoder latents                                               | Identity map by default. `--use_flow` inserts the same flow as a change of coordinates only                                                                                  |
| Transition   | `InteractionTransitionPrior`: an interaction variable per latent, and a factorized next-state `p(z_i^{t+1} \| z^t, I_i)` | `EntangledTransition`: one dense network over the full latent and the action, emitting a joint Gaussian. No interaction variables, no factorization, no intervention targets |
| Readout      | Sparse mapper. Each causal variable is predicted from a small latent subset (`causal_mappers_all.py`)                   | Dense mapper. One `MultiHeadMLP` sees the whole latent and predicts every causal variable (`ncwm_mappers.py`)                                                                |


`--use_flow` does not make the NCWM causal. The flow has no interaction variables and no factorized prior.

## Setup

Download the pretrained autoencoder with `fetch_models.sh` from the repository root. Do not train a new one. Both the CWM and the NCWM load `pretrained_models/AE_gridworld/AE_40l_64hid.ckpt`.

```bash
bash fetch_models.sh
```

The commands below assume the processed GridWorld data is at `processed_data/gridworld_dataset/`, generated with the scripts in `data_generation/`.

## Training the transition

Run from `experiments/`. The CWM and the NCWM share the autoencoder checkpoint, the text-only action flags, and the data directory.

**CWM** (`train_nf.py`):

```bash
cd experiments
python train_nf.py \
  --data_dir ../processed_data/gridworld_dataset/ \
  --autoencoder_checkpoint ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --num_latents 40 \
  --c_hid 192 \
  --num_flows 6 \
  --lr 0.003 \
  --text --text_only \
  --num_samples 2 \
  --batch_size 384 \
  --warmup 100 \
  --seed 42 \
  --max_epochs 300 \
  --text_encoder sentence_transformer \
  --noise_level 0.02 \
  --stop_grad \
  --subsample_percentage 1.
```

**NCWM** (`train_ncwm.py`). Keep `--use_flow --num_flows 6` for the flow variant. Drop `--use_flow` for the identity variant.

```bash
cd experiments
python train_ncwm.py \
  --data_dir ../processed_data/gridworld_dataset/ \
  --autoencoder_checkpoint ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --text --text_only --text_encoder sentence_transformer \
  --c_hid 192 \
  --hidden_dim 512 \
  --num_layers 3 --num_latents 40 \
  --lr 0.003 --lr_text 1e-4 \
  --batch_size 384 --warmup 100 \
  --num_samples 2 --noise_level 0.02 --stop_grad \
  --max_epochs 300 \
  --subsample_percentage 1.0 \
  --use_flow --num_flows 6
```

Checkpoints are written under `experiments/checkpoints/NCWM/`.

## Mapper

Run from the repository root. The CWM uses the sparse mapper. The NCWM uses the dense mapper, and the autoencoder path is the same downloaded checkpoint.

**CWM:**

```bash
python causal_mappers_all.py \
  --environment gridworld \
  --data_folder processed_data/gridworld_dataset/ \
  --model_path <cwm_checkpoint> \
  --autoencoder_path pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --subsample_percentage 1.0
```

**NCWM** (`ncwm_mappers.py`). Point `--model_path` at the identity or flow checkpoint from the step above. Flow and identity runs must not share an output folder, because the encoded-latent cache is reused otherwise. Pass `--output_folder` (for example `ncwm_mappers_outputs_gridworld_flow/` or `ncwm_mappers_outputs_gridworld_identity/`).

```bash
python ncwm_mappers.py \
  --environment gridworld \
  --data_folder processed_data/gridworld_dataset/ \
  --model_path <ncwm_checkpoint> \
  --autoencoder_path pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --epochs 70 \
  --subsample_percentage 1.0
```

This saves `dense_mapper_gridworld.pt` in the output folder.

## Generate planning datasets

Run from `pipelines/causal/cwm/`. Set `TRAJECTORY_LENGTH` and `NUM_TRAJECTORIES` to the desired number of steps per trajectory and the number of GridWorld validation trajectories to sample.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python llm-reasoners/examples/generate_plan_datasets.py \
  --dataset gridworld \
  --N "$TRAJECTORY_LENGTH" \
  --M "$NUM_TRAJECTORIES" \
  --output_dir "llm-reasoners/examples/gridworld/data_s${TRAJECTORY_LENGTH}_${NUM_TRAJECTORIES}" \
  --data_folder processed_data/gridworld_dataset/ \
  --config_path llm-reasoners/examples/gridworld/val_metadata.json
```

The script writes `step_<N>_ws.pth` and `prompt_<N>step.json` to the output directory, where `<N>` is the trajectory length. If your validation data and metadata are stored elsewhere, update `--data_folder` and `--config_path` to point to them.

## Planning

Planning uses the same script as the CWM, `examples/gridworld/rap_biscuit_inference.py`, run from `llm-reasoners/`. The NCWM run sets `--world_model_type ncwm` and passes the NCWM checkpoint plus the dense mapper instead of `--crl_model_path` and `--causal_mapper_path`.

**CWM:**

```bash
cd llm-reasoners
python examples/gridworld/rap_biscuit_inference.py \
  --base_lm hf \
  --hf_path meta-llama/Meta-Llama-3-8B-Instruct \
  --hf_quantized nf4 \
  --crl_model_path ../pretrained_models/gridworld_biscuit.ckpt \
  --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --causal_mapper_path ../causal_mappers_outputs_gridworld/causal_encoders_gridworld.pt \
  --tokenizer_path sentence-transformers/all-MiniLM-L6-v2 \
  --batch_size 4 \
  --depth_limit 8 \
  --w_exp 146.50120927222557 \
  --prompt examples/gridworld/prompts/prompt_6step.json \
  --data_path examples/gridworld/data_s7_100/step_7.pth
```

**NCWM:**

```bash
cd llm-reasoners
python examples/gridworld/rap_biscuit_inference.py \
  --base_lm hf \
  --hf_path meta-llama/Meta-Llama-3-8B-Instruct \
  --hf_quantized nf4 \
  --world_model_type ncwm \
  --ncwm_model_path <ncwm_checkpoint> \
  --dense_mapper_path <dense_mapper_gridworld.pt> \
  --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --tokenizer_path sentence-transformers/all-MiniLM-L6-v2 \
  --batch_size 4 \
  --depth_limit 8 \
  --w_exp 146.50120927222557 \
  --prompt examples/gridworld/prompts/prompt_6step.json \
  --data_path examples/gridworld/data_s7_100/step_7.pth
```



## Causal inference

Causal inference uses the same script as the CWM, `examples/gridworld/causal_inference_experiments.py`, run from `llm-reasoners/`. Switch models with `--use_cwm` or `--use_ncwm`. For the NCWM, `--ncwm_model_type` is `identity` or `flow`, matching how the checkpoint was trained.

**CWM:**

```bash
cd llm-reasoners
python examples/gridworld/causal_inference_experiments.py \
  --use_cwm \
  --crl_model_path <cwm_checkpoint> \
  --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --causal_mapper_path ../causal_mappers_outputs_gridworld/causal_encoders_gridworld.pt \
  --config_path ../data/gridworld_dataset/val_metadata.json \
  --output_dir examples/gridworld/inference_results_cwm \
  --N_values 2 3 5 7 9
```

**NCWM:**

```bash
cd llm-reasoners
python examples/gridworld/causal_inference_experiments.py \
  --use_ncwm --ncwm_model_type flow \
  --ncwm_model_path <ncwm_checkpoint> \
  --dense_mapper_path <dense_mapper_gridworld.pt> \
  --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \
  --config_path ../data/gridworld_dataset/val_metadata.json \
  --output_dir examples/gridworld/inference_results_ncwm_flow \
  --N_values 2 3 5 7 9
```

Use `--ncwm_model_type identity` and the identity checkpoint and mapper for the identity run. The autoencoder path stays `../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt`.

# Acknowledgment
This implementation is built upon the Language Agents Meet Causality -- Bridging LLMs and Causal World Models paper and its implementation.
