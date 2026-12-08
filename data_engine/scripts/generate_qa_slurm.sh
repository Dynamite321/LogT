#!/bin/bash
# Stage 1 on all nodes of a running SLURM job: node i runs generate_qa_node.sh on shard i of the images and
# writes <OUTPUT_DIR>/qa_raw.shard<i>.json. Merge the shards with collect_qa.py.
#
#   salloc --nodes=4 --gres=gpu:8 --time=24:00:00
#   IMAGE_DIR=$PWD/data/sa1b OUTPUT_DIR=$PWD/data/logt bash scripts/generate_qa_slurm.sh $SLURM_JOB_ID [generate_qa.py args]
#
# IMAGE_DIR and OUTPUT_DIR must be absolute paths that every node can read. The other variables of
# generate_qa_node.sh are passed on.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: IMAGE_DIR=... OUTPUT_DIR=... $0 <SLURM_JOB_ID> [generate_qa.py args]"
    exit 1
fi
JOB_ID="$1"
shift
: "${IMAGE_DIR:?set IMAGE_DIR to the SA-1B image folder}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to the output folder}"

NODE_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/generate_qa_node.sh"
LOG_BASE="$(realpath -m "${LOG_BASE:-logs/generate_qa}")"
mkdir -p "$OUTPUT_DIR" "$LOG_BASE"

mapfile -t NODES < <(scontrol show hostnames "$(squeue -j "$JOB_ID" -o '%N' -h)")
NUM_NODES=${#NODES[@]}
if (( NUM_NODES == 0 )); then
    echo "No nodes found for job $JOB_ID. Is it running?"
    exit 1
fi
echo "Job $JOB_ID: $NUM_NODES nodes (${NODES[*]})"

PIDS=()
for IDX in "${!NODES[@]}"; do
    NODE_LOG_DIR="$LOG_BASE/node_$IDX"
    mkdir -p "$NODE_LOG_DIR"
    echo "[launch] ${NODES[$IDX]}: shard $IDX/$NUM_NODES, logs in $NODE_LOG_DIR"
    srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --gres=gpu:8 -w "${NODES[$IDX]}" \
        --export=ALL,SHARD_IDX="$IDX",NUM_SHARDS="$NUM_NODES",LOG_DIR="$NODE_LOG_DIR",OUTPUT="$OUTPUT_DIR/qa_raw.shard$IDX.json" \
        bash "$NODE_SCRIPT" "$@" > "$NODE_LOG_DIR/srun.log" 2>&1 &
    PIDS+=($!)
done

FAILED=0
for IDX in "${!PIDS[@]}"; do
    if wait "${PIDS[$IDX]}"; then
        echo "[done] ${NODES[$IDX]} (shard $IDX) finished"
    else
        echo "[done] ${NODES[$IDX]} (shard $IDX) FAILED, see $LOG_BASE/node_$IDX"
        FAILED=$((FAILED + 1))
    fi
done
(( FAILED == 0 )) || { echo "$FAILED of $NUM_NODES nodes failed"; exit 1; }
echo "All $NUM_NODES nodes finished. Merge the shards with:"
echo "  python collect_qa.py --input $OUTPUT_DIR/qa_raw.shard*.json --output $OUTPUT_DIR/qa.json"
