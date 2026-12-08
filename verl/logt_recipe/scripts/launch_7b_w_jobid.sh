#!/bin/bash
#SBATCH --job-name=train
#SBATCH --time=30:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/slurm/slurm-%j.out

set -euo pipefail
set -x

PROJECT_DIR="$(pwd)"

WANDB_BASE_DIR="${WANDB_BASE_DIR:-$PROJECT_DIR/.wandb}"

export WANDB_DIR="$WANDB_BASE_DIR"
export WANDB_CACHE_DIR="${WANDB_BASE_DIR}/cache"
export WANDB_CONFIG_DIR="${WANDB_BASE_DIR}/config"
export WANDB_START_METHOD="thread"

ulimit -n 65535

jobid=$1

entrypoint=$2
chmod +x "$entrypoint"

sys_prompt=${3:-"tool"}
export sys_prompt

freeze_vision=${4:-True}
export freeze_vision

_enable_arg=${5:-"on"}
ENABLE_JUDGE="${ENABLE_JUDGE:-${_enable_arg}}"
ENABLE_JUDGE=$(echo "$ENABLE_JUDGE" | tr '[:upper:]' '[:lower:]')

JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-openai/gpt-oss-120b}"
JUDGE_PORT="${JUDGE_PORT:-18901}"
JUDGE_TP_SIZE="${JUDGE_TP_SIZE:-4}"
JUDGE_CONTEXT_LEN="${JUDGE_CONTEXT_LEN:-16384}"
# Long readiness window (can take several minutes)
JUDGE_READY_TIMEOUT_SEC="${JUDGE_READY_TIMEOUT_SEC:-1200}"    # 15 min
JUDGE_READY_INTERVAL_SEC="${JUDGE_READY_INTERVAL_SEC:-60}"   # poll interval
JUDGE_STRICT="${JUDGE_STRICT:-on}"                           # on => fail job if judge not ready; off => continue w/o judge

judge_ready() {
  # Returns 0 if reachable, non-zero otherwise
  curl -fsS "${LLM_JUDGE_BASE}/models" >/dev/null 2>&1
}

launch_judge() {
  local node="$1"
  local log_file="$2"

  echo "[judge] Launching vLLM on ${node}"
  srun --overlap --jobid="$jobid" --nodes=1 --ntasks=1 -w "$node" \
    --output="$log_file" --error="$log_file" --open-mode=append \
    bash -lc "export PYTHONUNBUFFERED=1; cd '$PROJECT_DIR';
      python -m vllm.entrypoints.openai.api_server \
        --model '${JUDGE_MODEL_PATH}' \
        --served-model-name '${JUDGE_MODEL_PATH}' \
        --port ${JUDGE_PORT} \
        --host 0.0.0.0 \
        --tensor-parallel-size ${JUDGE_TP_SIZE} \
        --max-model-len ${JUDGE_CONTEXT_LEN} \
        --trust-remote-code" &
}

# Define cleanup function
cleanup() {
    echo "[cleanup] stopping Ray instances..."
    echo "[cleanup] stopping judge and Ray..."
    # Do not kill judge to avoid restarting judge
    # if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]] && [[ -n "${judge_node:-}" ]]; then
    #     srun --overlap --jobid="$jobid" --nodes=1 --ntasks=1 -w "$judge_node" \
    #     bash -lc 'pkill -f "vllm.entrypoints.openai.api_server" || true'
    # fi
    for node in ${nodes_array[@]}; do
        srun --overlap --jobid=$jobid --nodes=1 --ntasks=1 -w "$node" ray stop || true
    done
}

# Set trap to run cleanup on script exit/interruption
trap cleanup EXIT INT TERM

nodes=$(scontrol show hostnames "$(squeue -j $jobid -h -o "%N")")
nodes_array=($nodes)
# first_two_nodes=("${nodes_array[@]:0:2}")
alloc_nodes=${#nodes_array[@]}
# alloc_nodes=${#first_two_nodes[@]}

# Getting the node names
head_node=${nodes_array[0]}

port=6379
ip_head=$head_node:$port
echo "[ray] Head address: $ip_head"

if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]] && (( alloc_nodes < 2 )); then
  echo "[warn] Judge requested but only ${alloc_nodes} node(s). Disabling judge."
  ENABLE_JUDGE="off"
fi

if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]]; then
  judge_node=${nodes_array[$((alloc_nodes-1))]}  # reserve last for judge
  echo "[nodes] head=$head_node  judge=$judge_node  total=$alloc_nodes"
else
  echo "[nodes] head=$head_node  total=$alloc_nodes (no judge)"
fi

echo "Starting HEAD at $head_node"
srun --overlap --jobid=$jobid --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_node" --port=$port --block &
# optional, though may be useful in certain versions of Ray < 1.0.
sleep 5

# number of nodes other than the head node
worker_num=$(( alloc_nodes - 1 ))
if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]]; then
    worker_num=$(( alloc_nodes - 2 ))
fi

for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "[ray] Starting worker $i at $node_i"
    srun --overlap --jobid=$jobid --nodes=1 --ntasks=1 -w "$node_i" \
        ray start --address=$ip_head --block &
    sleep 5
done

if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]] && (( alloc_nodes >= 2 )); then
  judge_node=${nodes_array[$((alloc_nodes-1))]}
  export LLM_JUDGE_BASE="http://${judge_node}:${JUDGE_PORT}/v1"
  echo "[nodes] head=$head_node  judge=$judge_node  total=$alloc_nodes"

  echo "[judge] Probing ${LLM_JUDGE_BASE}/models ..."
  if judge_ready; then
    echo "[judge] Judge already running at $LLM_JUDGE_BASE; skipping launch."
    use_judge="yes"
  else
    if ! python -c "import vllm" >/dev/null 2>&1; then
      echo "[judge] vLLM is not installed; it is needed to serve the judge."
      exit 1
    fi

    JUDGE_LOG_DIR="${JUDGE_LOG_DIR:-$PROJECT_DIR/logs/judge}"
    mkdir -p "$JUDGE_LOG_DIR"
    JUDGE_LOG_FILE="$JUDGE_LOG_DIR/judge-${SLURM_JOB_ID:-$jobid}-${judge_node}.log"

    echo "[judge] No judge detected; launching on $judge_node ..."
    launch_judge "$judge_node" "$JUDGE_LOG_FILE"

    echo "[judge] Waiting (up to ${JUDGE_READY_TIMEOUT_SEC}s) for ${LLM_JUDGE_BASE}/models ..."
    start_ts=$(date +%s)
    while true; do
      if judge_ready; then
        echo "[judge] Ready."
        use_judge="yes"
        break
      fi
      now_ts=$(date +%s)
      elapsed=$(( now_ts - start_ts ))
      if (( elapsed >= JUDGE_READY_TIMEOUT_SEC )); then
        echo "[judge] Timeout after ${elapsed}s waiting for Judge."
        if [[ "${JUDGE_STRICT}" =~ ^(on|true|yes)$ ]]; then
          echo "[judge] JUDGE_STRICT is on; failing job."
          exit 3
        else
          echo "[judge] Proceeding WITHOUT judge."
          export LLM_JUDGE_BASE=""
          use_judge="no"
        fi
        break
      fi
      sleep "$JUDGE_READY_INTERVAL_SEC"
    done
  fi
else
  # No judge started here: use the one at $LLM_JUDGE_BASE if it is set
  export LLM_JUDGE_BASE="${LLM_JUDGE_BASE:-}"
  if [[ -n "$LLM_JUDGE_BASE" ]]; then
    echo "[judge] Not starting a judge; using LLM_JUDGE_BASE=${LLM_JUDGE_BASE}"
  else
    echo "[judge] WARNING: no judge and LLM_JUDGE_BASE is empty; every answer will be scored as wrong."
  fi
  echo "[nodes] head=$head_node  total=$alloc_nodes (no judge)"
fi

if [[ "${ENABLE_JUDGE}" =~ ^(on|true|yes)$ ]]; then
  effective_n_nodes=$(( alloc_nodes - 1 ))
else
  effective_n_nodes=$alloc_nodes
fi
export n_nodes="$effective_n_nodes"

echo "[launcher] Running entrypoint on $head_node"
srun --export ALL --overlap --jobid=$jobid --nodes=1 --ntasks=1 -w "$head_node" \
    "$entrypoint"

sleep 30
echo "[wrapper] Finished cleanly."