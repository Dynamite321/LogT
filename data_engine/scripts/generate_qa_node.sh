#!/bin/bash
# Stage 1 on one 8-GPU node: serve the QA generator (Qwen2.5-VL-72B-Instruct, GPUs 0-3) and the QA judge
# (GLM-4.5V, GPUs 4-7) with vLLM, wait until both answer, run generate_qa.py, then stop the servers.
#
#   IMAGE_DIR=data/sa1b OUTPUT=data/logt/qa_raw.json bash scripts/generate_qa_node.sh [generate_qa.py args]
#
# Environment (defaults in brackets):
#   IMAGE_DIR, OUTPUT          required; passed to generate_qa.py
#   SHARD_IDX, NUM_SHARDS      shard of the images to process [0, 1]
#   NUM_WORKERS                images processed in parallel [8]
#   QA_GENERATOR_MODEL         [Qwen/Qwen2.5-VL-72B-Instruct]
#   QA_JUDGE_MODEL             [zai-org/GLM-4.5V]
#   GENERATOR_PORT, JUDGE_PORT [18902, 18901]
#   LOG_DIR                    vLLM logs [logs/generate_qa]
set -euo pipefail

: "${IMAGE_DIR:?set IMAGE_DIR to the SA-1B image folder}"
: "${OUTPUT:?set OUTPUT to the output JSON}"

DATA_ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QA_GENERATOR_MODEL="${QA_GENERATOR_MODEL:-Qwen/Qwen2.5-VL-72B-Instruct}"
QA_JUDGE_MODEL="${QA_JUDGE_MODEL:-zai-org/GLM-4.5V}"
GENERATOR_PORT="${GENERATOR_PORT:-18902}"
JUDGE_PORT="${JUDGE_PORT:-18901}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
LOG_DIR="${LOG_DIR:-logs/generate_qa}"
SHARD_IDX="${SHARD_IDX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
NUM_WORKERS="${NUM_WORKERS:-8}"
mkdir -p "$LOG_DIR"

PIDS=()
cleanup() {
    echo "[cleanup] stopping the model servers"
    for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# serve <gpus> <model> <port> <log name> [extra vLLM args]
serve() {
    local gpus="$1" model="$2" port="$3" name="$4"
    shift 4
    local tp
    tp=$(awk -F, '{print NF}' <<< "$gpus")
    echo "[serve] $model on GPUs $gpus (TP=$tp), port $port, log $LOG_DIR/$name.log"
    CUDA_VISIBLE_DEVICES="$gpus" python -m vllm.entrypoints.openai.api_server \
        --model "$model" --served-model-name "$model" --host 0.0.0.0 --port "$port" \
        --tensor-parallel-size "$tp" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --trust-remote-code --limit-mm-per-prompt "image=10" "$@" \
        > "$LOG_DIR/$name.log" 2>&1 &
    PIDS+=($!)
}

wait_for() {
    local name="$1" url="$2" start
    start=$(date +%s)
    until curl -fsS "$url" > /dev/null 2>&1; do
        if (( $(date +%s) - start >= READY_TIMEOUT )); then
            echo "[serve] $name did not start within ${READY_TIMEOUT}s; see $LOG_DIR"
            exit 1
        fi
        sleep 30
    done
    echo "[serve] $name is ready"
}

serve 0,1,2,3 "$QA_GENERATOR_MODEL" "$GENERATOR_PORT" qa_generator
serve 4,5,6,7 "$QA_JUDGE_MODEL" "$JUDGE_PORT" qa_judge --reasoning-parser glm45
wait_for "QA generator" "http://localhost:$GENERATOR_PORT/v1/models"
wait_for "QA judge" "http://localhost:$JUDGE_PORT/v1/models"

export QA_GENERATOR_BASE="http://localhost:$GENERATOR_PORT/v1"
export VLM_BASE="http://localhost:$JUDGE_PORT/v1"
python "$DATA_ENGINE_DIR/generate_qa.py" --image_dir "$IMAGE_DIR" --output "$OUTPUT" \
    --shard_idx "$SHARD_IDX" --num_shards "$NUM_SHARDS" --num_workers "$NUM_WORKERS" "$@"
echo "[done] $(date)"
