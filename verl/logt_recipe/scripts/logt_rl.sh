#!/bin/bash

set -euo pipefail
set -x

ulimit -n 65535

train_bsz=256
train_mini_bsz=32
n_rollout=8

val_before_train=True
n_val_rollout=1
val_freq=5

use_fused_kernels=True

ppo_sp_size=1
log_prob_sp_size=1
fsdp_size=-1
reshard_after_forward=False
all_offload=False

max_prompt_length=8192
max_response_length=16384

clip_ratio_low=0.2
clip_ratio_high=0.315

use_dynamic_bsz=False
total_token_length=$((max_prompt_length + max_response_length))
ppo_max_token_len_per_gpu=$((total_token_length * 2))
log_prob_max_token_len_per_gpu=$((total_token_length * 4))

ppo_micro_batch_size_per_gpu=1
log_prob_micro_batch_size_per_gpu=1

gpu_memory_utilization=0.75

sys_prompt=${sys_prompt:-"tool"}
freeze_vision=${freeze_vision:-False}

PROJECT_NAME=verl_rl
EXPERIMENT_NAME="logt_clip_ratio_${clip_ratio_low}_${clip_ratio_high}_freeze_vision_${freeze_vision}_bsz_${train_bsz}_mini_bsz_${train_mini_bsz}_n_${n_rollout}"

PROJECT_DIR="$(pwd)"
CONFIG_PATH="${PROJECT_DIR}/logt_recipe/config"

# Paths (override through the environment). Use absolute paths: with `ray job submit` the job runs in a copy of
# this directory, so relative paths would point into that copy.
#   HF_MODEL_PATH  LogT SFT checkpoint to start RL from (required)
#   DATA_ROOT      folder holding the preprocessed datasets (layout in the LogT README)
#   CKPT_ROOT      where checkpoints, rollout and validation dumps are written
HF_MODEL_PATH=${HF_MODEL_PATH:?"set HF_MODEL_PATH to the LogT SFT checkpoint"}
DATA_ROOT=${DATA_ROOT:-"${PROJECT_DIR}/data"}
CKPT_ROOT=${CKPT_ROOT:-"${PROJECT_DIR}/checkpoints"}
DEFAULT_LOCAL_DIR="${CKPT_ROOT}/${PROJECT_NAME}/${EXPERIMENT_NAME}"

TRAIN_PATH_1="${DATA_ROOT}/VisualProbe_train/verl_train_sys_${sys_prompt}.parquet"
TRAIN_PATH_2="${DATA_ROOT}/DeepEyes_train_4K/verl_train_sys_${sys_prompt}.parquet"

TEST_PATH_1="${DATA_ROOT}/vstar_bench/verl_test_sys_${sys_prompt}.parquet"
TEST_PATH_2="${DATA_ROOT}/VisualProbe_Easy/verl_test_sys_${sys_prompt}.parquet"
TEST_PATH_3="${DATA_ROOT}/VisualProbe_Medium/verl_test_sys_${sys_prompt}.parquet"
TEST_PATH_4="${DATA_ROOT}/VisualProbe_Hard/verl_test_sys_${sys_prompt}.parquet"
TEST_PATH_5="${DATA_ROOT}/hrbench/hrbench_4k/verl_test_sys_${sys_prompt}.parquet"
TEST_PATH_6="${DATA_ROOT}/hrbench/hrbench_8k/verl_test_sys_${sys_prompt}.parquet"

mkdir -p "${PROJECT_DIR}/logs/${PROJECT_NAME}"

LOG_PATH="${PROJECT_DIR}/logs/${PROJECT_NAME}/${EXPERIMENT_NAME}.log"

# Clear the log file
> "$LOG_PATH"
exec > >(tee -a "$LOG_PATH") 2>&1

backend="ray"
if [[ ${1:-} == "local" ]]; then
  backend="local"
fi

common_args=(
  --config-path="$CONFIG_PATH"
  --config-name='logt_grpo'
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  data.train_files="['$TRAIN_PATH_1','$TRAIN_PATH_2']"
  data.val_files="['$TEST_PATH_1','$TEST_PATH_2','$TEST_PATH_3','$TEST_PATH_4','$TEST_PATH_5','$TEST_PATH_6']"
  data.train_batch_size=${train_bsz}
  data.max_prompt_length=${max_prompt_length}
  data.max_response_length=${max_response_length}
  data.filter_overlong_prompts=False
  data.truncation='error'
  data.image_key=images
  data.return_raw_chat=True
  actor_rollout_ref.model.path="$HF_MODEL_PATH"
  actor_rollout_ref.model.use_fused_kernels=${use_fused_kernels}
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.freeze_vision_tower=${freeze_vision}
  actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.ppo_mini_batch_size=${train_mini_bsz}
  actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low}
  actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high}
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.kl_loss_type=none
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=${ppo_sp_size}
  actor_rollout_ref.actor.fsdp_config.fsdp_size=${fsdp_size}
  actor_rollout_ref.actor.fsdp_config.param_offload=${all_offload}
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${all_offload}
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=${reshard_after_forward}
  actor_rollout_ref.actor.fsdp_config.use_orig_params=True
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu}
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.max_num_batched_tokens=${total_token_length}
  actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization}
  actor_rollout_ref.rollout.enable_chunked_prefill=True
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.free_cache_engine=True
  actor_rollout_ref.rollout.n=${n_rollout}
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$PROJECT_DIR/logt_recipe/tool_config/zoom_in_tool_config.yaml"
  actor_rollout_ref.rollout.agent.num_workers=8
  +actor_rollout_ref.rollout.log_tool_calls=True
  +actor_rollout_ref.rollout.broadcast_pyobj_force_cpu_device=False
  +actor_rollout_ref.rollout.limit_images=12
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm-processor-cache-gb=0
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu}
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
  actor_rollout_ref.ref.ulysses_sequence_parallel_size=${log_prob_sp_size}
  actor_rollout_ref.ref.fsdp_config.param_offload=${all_offload}
  actor_rollout_ref.ref.fsdp_config.reshard_after_forward=${reshard_after_forward}
  trainer.critic_warmup=0
  trainer.logger=['console','wandb']
  trainer.project_name="$PROJECT_NAME"
  trainer.experiment_name="$EXPERIMENT_NAME"
  trainer.default_local_dir="$DEFAULT_LOCAL_DIR"
  trainer.nnodes=${n_nodes:-1}
  trainer.n_gpus_per_node=8
  trainer.val_before_train=${val_before_train}
  trainer.save_freq=10
  trainer.save_after_epochs=-1
  trainer.save_best_val_metric="val-core/all/acc/mean@${n_val_rollout}"
  trainer.test_freq=${val_freq}
  trainer.total_training_steps=100
  trainer.rollout_data_dir="${DEFAULT_LOCAL_DIR}/rollout_data"
  trainer.validation_data_dir="${DEFAULT_LOCAL_DIR}/validation_data"
)

if [[ "$backend" == "ray" ]]; then
  echo "[launcher] Using Ray Jobs backend"
  runtime_env_json='{"working_dir":"./","excludes":["/.git/","/data/","/checkpoints/"],"env_vars":{"HF_HUB_OFFLINE": "1", "VLLM_USE_V1":"1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_ALLREDUCE_USE_SYMM_MEM":"0", "CUDA_DEVICE_MAX_CONNECTIONS":"1", "TORCH_NCCL_AVOID_RECORD_STREAMS":"1"'

  for v in WANDB_START_METHOD WANDB_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR; do
    if [[ -n "${!v:-}" ]]; then
      runtime_env_json+=',"'"$v"'":"'"${!v}"'"'
    fi
  done

  if [[ -n "${LLM_JUDGE_BASE:-}" ]]; then
    runtime_env_json+=',"LLM_JUDGE_BASE":"'"${LLM_JUDGE_BASE}"'"'
    echo "[launcher] Injecting LLM_JUDGE_BASE into Ray runtime env: ${LLM_JUDGE_BASE}"
  else
    echo "[launcher] LLM_JUDGE_BASE empty; not injecting."
  fi

  runtime_env_json+='}}'

  ray job submit --address="http://localhost:8265" \
      --runtime-env-json "$runtime_env_json" \
      -- \
      python3 -m verl.trainer.main_ppo "${common_args[@]}"
else
  echo "[launcher] Running locally (no Ray)"
  python3 -m verl.trainer.main_ppo "${common_args[@]}"
fi
