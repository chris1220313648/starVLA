#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
WORKSPACE="$(cd -- "$REPO_ROOT/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-$WORKSPACE/envs/starvla/bin/python}"
BATCH_SIZE="${BATCH_SIZE:-24}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DATASET_ROOT="${DATASET_ROOT:-/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/LIBERO_LeRobot_v3}"
DATA_ROOT="${DATA_ROOT:-/share/project/robot-rfm/robot-processed-data/libero_groundingpi_history5_stride40_v1}"
OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_libero_four_h32_history5_stride40_nocot_rgb_aug_causal_flash2_e10_b${BATCH_SIZE}_$(date -u +%Y%m%d_%H%M%S)}"
cd "$REPO_ROOT"
test ! -e "$OUTPUT_PATH"
IFS=',' read -r -a GPU_IDS <<< "$GPUS"
export CUDA_VISIBLE_DEVICES="$GPUS"
exec "$STARVLA_PYTHON" "$HERE/groundingpi_libero.py" train \
  --framework pi05 --gpus "${#GPU_IDS[@]}" --epochs 10 --batch-size "$BATCH_SIZE" \
  --workers 8 --train-port "${TRAIN_PORT:-29665}" --save-interval 5000 --num-warmup-steps 500 \
  --config-yaml "$HERE/groundingpipi05_history5_stride40_causal.yaml" \
  --raw-data "$DATASET_ROOT" --data-root "$DATA_ROOT" --mix four --output "$OUTPUT_PATH"
