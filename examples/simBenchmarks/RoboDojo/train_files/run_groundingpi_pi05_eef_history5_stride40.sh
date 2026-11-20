#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
WORKSPACE="$(cd -- "$REPO_ROOT/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-$WORKSPACE/envs/starvla/bin/python}"
BATCH_SIZE="${BATCH_SIZE:-24}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DATASET_ROOT="${DATASET_ROOT:-$REPO_ROOT/playground/lerobot_v3_data/RoboDojo_ee_lerobot_v30_video}"
DATA_ROOT="${DATA_ROOT:-/share/project/robot-rfm/robot-processed-data/robodojo_eef20_nocot_canvas_v1}"
OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_robodojo_eef20_h32_history5_stride40_nocot_aug_causal_flash2_e10_b${BATCH_SIZE}_$(date -u +%Y%m%d_%H%M%S)}"
cd "$REPO_ROOT"
test ! -e "$OUTPUT_PATH"
STEPS="$("$STARVLA_PYTHON" - "$DATASET_ROOT" "$DATA_ROOT" "$GPUS" "$BATCH_SIZE" <<'PY'
from contextlib import redirect_stdout
import json
import sys
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler, SequentialSampler
from examples.simBenchmarks.RoboDojo.train_files.robodojo_eef_lerobot_dataset import prepare

dataset, cache, gpus, batch = sys.argv[1:]
batch = int(batch)
assert batch > 0
with redirect_stdout(sys.stderr):
    index = prepare(dataset, cache)
sampler = BatchSamplerShard(
    BatchSampler(SequentialSampler(range(index['total_samples'])), batch, drop_last=False),
    num_processes=len(gpus.split(',')))
steps = 10 * len(sampler)
print(json.dumps(dict(epochs=10, per_device_batch_size=batch, samples=index['total_samples'],
                     steps_per_epoch=len(sampler), max_train_steps=steps)), file=sys.stderr)
print(steps)
PY
)"
exec "$STARVLA_PYTHON" "$HERE/../../Robotwin/train_files/run_groundingpi_pi05_pipeline.py" \
  --eef --dataset-kind robodojo --steps "$STEPS" --batch-size "$BATCH_SIZE" --strict-batch --gpus "$GPUS" \
  --workers 8 --train-port "${TRAIN_PORT:-29655}" --save-interval 5000 \
  --config-yaml "$HERE/groundingpipi05_eef_history5_stride40_causal.yaml" --smoke-steps 30 \
  --dataset-root "$DATASET_ROOT" --data-root "$DATA_ROOT" \
  --image-input-mode composite --color-jitter 0.2 --filter-static-segments \
  --instruction-source default --train-only --output "$OUTPUT_PATH"
