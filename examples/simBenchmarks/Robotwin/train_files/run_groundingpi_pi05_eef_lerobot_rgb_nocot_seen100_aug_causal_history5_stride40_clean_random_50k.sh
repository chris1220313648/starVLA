#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
WORKSPACE="$(cd -- "$REPO_ROOT/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-$WORKSPACE/envs/starvla/bin/python}"
BATCH_SIZE="${BATCH_SIZE:-32}"
OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_eef20_h32_history5_stride40_nocot_seen100_rgb_aug_causal_flash2_clean_random_50k_b${BATCH_SIZE}_$(date -u +%Y%m%d_%H%M%S)}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DATASET_ROOT=/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3
DATA_ROOT=/share/project/robot-rfm/robot-processed-data/robotwin_eef20_rgb_lerobot_nocot_canvas_seen100_clean_random_v1
cd "$REPO_ROOT"
test ! -e "$OUTPUT_PATH"
exec "$STARVLA_PYTHON" "$HERE/run_groundingpi_pi05_pipeline.py" \
  --eef --include-random --steps 50000 --batch-size "$BATCH_SIZE" --strict-batch --gpus "$GPUS" \
  --workers 8 --train-port "${TRAIN_PORT:-29659}" --save-interval 5000 \
  --config-yaml "${CONFIG_YAML:-$HERE/groundingpipi05_eef_lerobot_history5_stride40_causal_clean_random.yaml}" --smoke-steps 30 \
  --dataset-root "$DATASET_ROOT" --data-root "$DATA_ROOT" \
  --image-input-mode composite --color-jitter 0.2 --filter-static-segments \
  --instruction-source seen --train-only --output "$OUTPUT_PATH"
