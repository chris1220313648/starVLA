#!/usr/bin/env bash
# Single-node post-training. Override GPUS (comma-separated), BATCH_SIZE (per GPU), STEPS or TRAIN_PORT.
# --print-config prints the resolved recipe without preparing data or starting training.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python=${STARVLA_PYTHON:-"$PWD/.venv/bin/python"}
export PATH="$(dirname "$python"):$PATH"
if [[ -x /usr/local/cuda-12.6/bin/nvcc ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
fi
export WANDB_MODE="${WANDB_MODE:-disabled}"
if (( $# > 1 )) || { (( $# )) && [[ $1 != --print-config ]]; }; then
    echo "Usage: $0 [--print-config]" >&2
    exit 2
fi
gpus=${GPUS:-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}
IFS=, read -ra devices <<< "$gpus"
if [[ ${1:-} != --print-config && ${#devices[@]} -eq 0 ]]; then
    echo "Set GPUS to the GPU IDs for training" >&2
    exit 2
fi
output="playground/Checkpoints/pim_0_0_robotwin_clean_$(date -u +%Y%m%d_%H%M%S)_$$"
config="$here/pim_0_0_robotwin_clean.yaml"
"$python" - "$config" "$output" "${1:-}" <<'PY'
import os
import sys
from pathlib import Path
from omegaconf import OmegaConf

config, output, mode = sys.argv[1:]
cfg = OmegaConf.load(config)
output = Path(output).resolve()
cfg.run_root_dir, cfg.run_id = str(output.parent), output.name
data = cfg.datasets.vla_data
data.per_device_batch_size = int(os.environ.get('BATCH_SIZE', data.per_device_batch_size))
cfg.trainer.max_train_steps = int(os.environ.get('STEPS', cfg.trainer.max_train_steps))
if min(data.per_device_batch_size, cfg.trainer.max_train_steps) < 1:
    raise ValueError('BATCH_SIZE and STEPS must be positive')
cfg.framework.qwenvl.base_vlm = str(Path(cfg.framework.qwenvl.base_vlm).resolve())
cfg.trainer.pretrained_checkpoint = str(Path(cfg.trainer.pretrained_checkpoint).resolve())
data.data_root_dir = str(Path(data.data_root_dir).resolve())
if mode == '--print-config':
    print(OmegaConf.to_yaml(cfg, resolve=True), end='')
    sys.exit(0)
for path in (Path(cfg.trainer.pretrained_checkpoint), Path(cfg.framework.qwenvl.base_vlm) / 'config.json'):
    if not path.is_file():
        raise FileNotFoundError(path)

from examples.simBenchmarks.Robotwin.train_files.robotwin_eef_lerobot_dataset import prepare
prepare(data.dataset_root, data.data_root_dir, image_input_mode=data.image_input_mode,
        action_representation=data.action_representation, include_random=data.include_random,
        instruction_source=data.instruction_source)
output.mkdir(parents=True, exist_ok=False)
OmegaConf.save(cfg, output / 'launch.yaml')
PY
if [[ ${1:-} == --print-config ]]; then exit 0; fi
export CUDA_VISIBLE_DEVICES="$gpus"
unset STARVLA_DISABLE_DEEPSPEED
echo "Training output: $output"
"$python" -m accelerate.commands.launch --use_deepspeed \
    --deepspeed_config_file "$PWD/examples/Pretrain/pim_0.0/ds_zero2_fp32_bucket5e8.json" \
    --zero3_init_flag false --mixed_precision no --dynamo_backend no \
    --num_machines 1 --num_processes "${#devices[@]}" --main_process_port "${TRAIN_PORT:-29671}" \
    starVLA/training/train_starvla.py --config_yaml "$output/launch.yaml" 2>&1 | tee "$output/train.log"
