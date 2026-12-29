#!/bin/bash
set -euo pipefail
recipe=$(cd "$(dirname "$0")" && pwd)
cd "$recipe/../../../.."
run=${1:?Specify run directory}
checkpoint=${2:?Specify PIM 0.3 checkpoint}
export PIM_RUN_NAME=pim03-robotwin WANDB_MODE=disabled
source examples/Pretrain/pim_0.3_cot_noagibot/stage_runtime.sh
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
shift 2
if [[ " $* " == *" --smoke "* ]]; then
    export STARVLA_DISABLE_DEEPSPEED=1
    "$python" "$recipe/prepare.py" "$run" "$checkpoint" "$@"
    exec "$python" starVLA/training/train_starvla.py --config_yaml "$run/smoke/launch.yaml"
fi
unset STARVLA_DISABLE_DEEPSPEED
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
"$python" "$recipe/prepare.py" "$run" "$checkpoint" "$@"
"$python" -m accelerate.commands.launch --use_deepspeed \
    --deepspeed_config_file examples/Pretrain/pim_0.3_cot_noagibot/ds_zero2_fp32_bucket5e8.json \
    --zero3_init_flag false --mixed_precision no --dynamo_backend no \
    --num_machines 1 --num_processes 8 --main_process_port 29671 \
    starVLA/training/train_starvla.py --config_yaml "$run/train/launch.yaml" 2>&1 | tee "$run/train/train.log"
report_args=()
if [[ -n ${PIM_ROBOTWIN_BASELINE:-} ]]; then
    report_args=(--baseline "$PIM_ROBOTWIN_BASELINE/train")
fi
"$python" "$recipe/report.py" "$run/train" "${report_args[@]}"
