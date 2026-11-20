#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
WORKSPACE="$(cd -- "$REPO_ROOT/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-$WORKSPACE/envs/starvla/bin/python}"
BATCH_SIZE="${BATCH_SIZE:-24}"
OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_eef20_h32_history5_stride40_nocot_seen100_rgb_aug_causal_flash2_e10_b${BATCH_SIZE}_$(date -u +%Y%m%d_%H%M%S)}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DATASET_ROOT=/share/project/robot-rfm/robot-processed-data/lerobot_v3_data/robotwin2.0_EEF20_RGB_Lerobotv3
DATA_ROOT=/share/project/robot-rfm/robot-processed-data/robotwin_eef20_rgb_lerobot_nocot_canvas_seen100_v1
cd "$REPO_ROOT"
test ! -e "$OUTPUT_PATH"
STEPS="$("$STARVLA_PYTHON" - "$DATASET_ROOT" "$DATA_ROOT" "$GPUS" "$BATCH_SIZE" <<'PY'
import json
import sys
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler, SequentialSampler
from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import prepare

dataset, cache, gpus, batch = sys.argv[1:]
batch = int(batch)
assert batch > 0
index = prepare(dataset, cache, instruction_source='seen')
assert index['cot_root'] is None and index['instruction_source'] == 'seen'
# Match Accelerate's padded distributed loader, including the final batch.
sampler = BatchSamplerShard(
    BatchSampler(SequentialSampler(range(index['total_samples'])), batch, drop_last=False),
    num_processes=len(gpus.split(',')))
steps = 10 * len(sampler)
print(json.dumps(dict(epochs=10, per_device_batch_size=batch, samples=index['total_samples'],
                     steps_per_epoch=len(sampler), max_train_steps=steps)), file=sys.stderr)
print(steps)
PY
)"
exec "$STARVLA_PYTHON" "$HERE/run_groundingpi_pi05_pipeline.py" \
  --eef --steps "$STEPS" --batch-size "$BATCH_SIZE" --strict-batch --gpus "$GPUS" \
  --workers 8 --train-port "${TRAIN_PORT:-29645}" --save-interval 5000 \
  --config-yaml "${CONFIG_YAML:-$HERE/groundingpipi05_eef_history5_stride40_causal.yaml}" --smoke-steps 30 \
  --dataset-root "$DATASET_ROOT" --data-root "$DATA_ROOT" \
  --image-input-mode composite --color-jitter 0.2 --filter-static-segments \
  --instruction-source seen --train-only --output "$OUTPUT_PATH"
