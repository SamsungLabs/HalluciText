#!/bin/bash
# Multi-GPU evaluation: one val.py shard per GPU, then aggregate the shard metrics.
#
# Usage:
#   bash scripts/run_val.sh <config.yaml> <num_gpus> [--log-dir DIR] [extra val.py args]
#
# Examples:
#   bash scripts/run_val.sh configs/hallucitext_realtext.yaml 8 --skip-existing
#   bash scripts/run_val.sh configs/unit_realtext.yaml 1 --limit 2
#
# Aggregate only (after a finished run):
#   python val.py --config configs/hallucitext_realtext.yaml --aggregate-only --num-shards 8

set -e

CONFIG_PATH="$1"
NUM_GPUS="$2"
shift 2

if [ -z "$CONFIG_PATH" ] || [ -z "$NUM_GPUS" ]; then
    echo "Usage: bash scripts/run_val.sh <config.yaml> <num_gpus> [--log-dir DIR] [extra val.py args]"
    exit 1
fi

LOG_DIR="logs"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --log-dir)
            LOG_DIR="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

mkdir -p "${LOG_DIR}"
JOB_ID="${SLURM_JOB_ID:-local}"
echo "Config: ${CONFIG_PATH}  shards: ${NUM_GPUS}  log dir: ${LOG_DIR}  extra args: ${EXTRA_ARGS[*]}"

PIDS=()
for SHARD_ID in $(seq 0 $((NUM_GPUS - 1))); do
    LOG_FILE="${LOG_DIR}/val_shard_${SHARD_ID}_${JOB_ID}.log"
    echo "[Launch] shard ${SHARD_ID}/${NUM_GPUS} on GPU ${SHARD_ID} -> ${LOG_FILE}"
    CUDA_VISIBLE_DEVICES=${SHARD_ID} \
    python val.py \
        --config "${CONFIG_PATH}" \
        --shard-index ${SHARD_ID} \
        --num-shards ${NUM_GPUS} \
        "${EXTRA_ARGS[@]}" \
        >& "${LOG_FILE}" &
    PIDS+=($!)
done

FAILURES=0
for i in "${!PIDS[@]}"; do
    wait ${PIDS[$i]} || {
        echo "[ERROR] shard ${i} failed, see ${LOG_DIR}/val_shard_${i}_${JOB_ID}.log"
        FAILURES=$((FAILURES + 1))
    }
done

echo "All shards finished (${FAILURES} failures). Aggregating..."
python val.py --config "${CONFIG_PATH}" --aggregate-only --num-shards ${NUM_GPUS}
