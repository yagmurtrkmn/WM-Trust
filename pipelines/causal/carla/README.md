# Causal vs non-causal world models on CARLA

Code for the CARLA experiments:
- **Observation:** the RAFT optical flow of the camera, pooled to a 10x10 grid of (u, v).
- **Models:** the causal world model (CWM, BISCUIT-NF with interaction variables and gated action values) and two non-causal world models (NCWM Identity and NCWM Flow).
- **Read-out:** mappers from the latents to the causal variables, ego speed and yaw rate.
- **Evaluation:** rule-consistency rollouts and the horizon experiment.

No data, checkpoints or outputs are included.

## Layout

```
causality/
  core/
    models/          BISCUIT-NF, NCWM, FlowPoolAE, transition prior, flows
    experiments/     CarlaDataset (memmap, held 0.5 s pairs, balanced draws), training utilities,
                     train_cwm.py (CWM) and train_ncwm.py (NCWM)
  prepare/           dataset_prep.py: carla_garage routes -> dataset; held_pairs.py: held 0.5 s windows
  generation/        the flow observation: obs_variants.py (RAFT), obs_datadir.py, raft_flowpool.py
  mappers/           causal_mappers_all.py: the mappers
  evaluation/        rollout_eval.py: rules (rule-consistency rollouts) and horizon
```

Every command below runs from `causality/` with
```
export PYTHONPATH=$PWD/core:$PWD/core/experiments:$PWD/mappers
```
Runs write to `causality/data`, `causality/outputs`, `causality/BISCUIT`, `causality/wandb` and `causality/logs`, which are not tracked.

**Time steps.** carla_garage saves a frame every 0.25 s. The models step 0.5 s, two saved frames:
- the yaw-rate label is `wrap(theta_t - theta_{t-2}) / 0.5 s`;
- the flow observation pairs frame t with frame t-2;
- a transition is a held window (t, t+2) whose action is the mean of the two 0.25 s actions.

`dataset_prep.py` records the 2-frame windows in the metadata (`yaw_rate_frames`, `flow_frames`). Data built before this (`flow_frames` missing) is read with the 1-frame flow it was made with.

## 1. Data (`prepare/`)
```
python prepare/dataset_prep.py --out_dir data/carla_v3                     # also writes memmap/norm_stats.json
python prepare/held_pairs.py --data_dir data/carla_v3 --out_dir data/carla_v3_held05
```
`dataset_prep.py` reads the raw carla_garage routes (`--data_root`) and writes:
- the 128x256 camera frames;
- ego speed, the yaw rate and its validity flag;
- the actions `[steer, throttle, brake]`;
- the route index and the 80/10/10 split by route within each scenario.

`held_pairs.py` writes the applied brake and the held 0.5 s windows: both 0.25 s actions in the same category, with no compass glitch.

## 2. Flow observation (`generation/`)
```
python generation/obs_variants.py --memmap data/carla_v3/memmap --raw_root <carla_garage/data> --out_dir <obs> \
    --split train --tasks raft256 [--start S --end E]     # per split (train, val, test_indep); shards are merged with --merge
python generation/obs_datadir.py --src_data data/carla_v3 --out data/carla_v3_flow --flow '<obs>/{split}_flowpool_r256.npy'
python generation/raft_flowpool.py --memmap data/carla_v3_flow/memmap --stats_only --out_ckpt outputs/ae/flowpool_pool10x10.ckpt
```
- **`obs_variants.py`:** runs RAFT-large (torchvision weights, 12 updates) on frames t-2 and t, resized to 256x512. The flow is converted to pixels at 128x256 and average-pooled to 10x10 (u, v), 200 dims. A route's first two frames get zero flow.
- **`raft_flowpool.py --stats_only`:** writes the FlowPoolAE, the per-dimension standardisation of the pooled flow (clipped to ±6).

## 3. Training (`core/experiments/`)
The flags shared by every model:
```
DATA="--data_dir data/carla_v3_flow --obs flowpool --num_latents 200 --chan_norm std --causal_subset ego_speed ego_yaw_rate \
  --split_steer --intv_mode clean --tau_long 0.95 --tau_steer 0.02 --v_min_yaw 0.5 --norm_quantile 0.001 \
  --held_dir data/carla_v3_held05 --balance strength"
RUN="--autoencoder_checkpoint outputs/ae/flowpool_pool10x10.ckpt --num_samples 2 --lr 1e-5 --batch_size 16 \
  --accumulate_grad_batches 24 --warmup 100 --max_epochs 300 --noise_level 0.04 --stop_grad --num_workers 8 --seed 42"
```
CWM:
```
python core/experiments/train_cwm.py $DATA $RUN --c_hid 192 --num_flows 6 --hidden_per_var 2 --flow_init_std_factor 0.2 \
  --action_values gated --min_logstd -6 --max_logstd 2 --logit_reg_factor 0.004 --temp_fix \
  --prior_lr 1e-4 --weight_decay 1e-4 --check_val_every_n_epoch 5 --logger_name cwm
```
Ablations A1–A4 use the CWM command with `--hidden_per_var 4`, plus one change each:

| Run | Change |
|---|---|
| A1 | `--prior_residual`: prior mean z_t + out |
| A2 | `--prior_action_add_prev_state --switch_state_detach`: interaction variables from (z_t, a_t) |
| A3 | `--action_values direct`: raw action values to every mechanism, ungated |
| A4 | `--c_hid 384` |

NCWMs: the dense transition is matched to the CWM prior's parameter count; `--crl_model_path <cwm ckpt>` prints the match.
```
python core/experiments/train_ncwm.py $DATA $RUN --c_hid 192 --hidden_dim 3760 --num_layers 3 --check_val_every_n_epoch 1 \
  --transition_lr 3e-5 --weight_decay 1e-3 --logger_name ncwm_identity                                    # NCWM Identity
python core/experiments/train_ncwm.py $DATA $RUN --c_hid 192 --hidden_dim 3760 --num_layers 3 --check_val_every_n_epoch 1 \
  --use_flow --num_flows 6 --hidden_per_var 2 --flow_init_std_factor 0.2 \
  --transition_lr 1e-4 --weight_decay 1e-4 --logger_name ncwm_flow                                         # NCWM Flow
```
Checkpoints are written to the W&B run folder (best validation loss and last). Evaluation uses the best one. `--snap_epochs 50` also keeps the weights after epoch 50.

## 4. Mappers (`mappers/`)
One fit gives both read-outs:
- **Dense:** `baseline_model_carla.pt`, the NCWM read-out.
- **Assigned latents:** target assignment plus masked per-variable MLPs, `causal_encoders_carla_thr<T>.pt`. The CWM read-out uses thr 0.1.
```
python mappers/causal_mappers_all.py --environment carla --data_folder data/carla_v3_flow --model_path <ckpt> \
  --output_folder outputs/mappers/<name> --device cuda --fit_split train --mapper_split route \
  --subsample_percentage 1.0 --test_subsample 1.0 --encoder_epochs 100 --mapper_epochs 50 \
  --threshold_sweep 0.04,0.06,0.08,0.1,0.15
```

## 5. Evaluation (`evaluation/rollout_eval.py`)
Both experiments use every test start with logged actions; add `--masked_thr 0.1` for a CWM (assigned-latents read-out).
```
COMMON="--model_ckpt <ckpt> --mapper_dir outputs/mappers/<name> --data_dir data/carla_v3_flow --step_frames 2 \
  --held_dir data/carla_v3_held05"
python evaluation/rollout_eval.py rules $COMMON --split test --horizon 8 --num_samples 1 --batch_size 128 \
  --premise_speed real --held_premise --thr_min 0.6 --tol_speed_up=-1e-6 --tol_slow_down=-1e-6 \
  --max_starts -1 --cf_max_starts 4000 --output_dir outputs/rules/<name>
python evaluation/rollout_eval.py horizon $COMMON --mapper_labels own --held_subsets --save_per_start --horizon 20 \
  --n_traj 8 --max_starts -1 --chunk 256 --seed 42 --output_dir outputs/horizon/<name>
```
- **`rules`:** speed and yaw-rate MAE of H-step open-loop rollouts, and the rule-violation rate M_RV (violated / applicable checks, on held steps), plus counterfactual policies.
- **`horizon`:** rollout against persistence at every step.
- **`rules --start_z <npz>`:** rolls out from given start latents (for example from attacked frames) instead of the encoded ones.
