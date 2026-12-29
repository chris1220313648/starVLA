#!/usr/bin/env bash
# One CloudML node, one staging pass, independent ZeRO-2 training processes per variant.
set -Eeuo pipefail
script=$(realpath "$0")
here=$(dirname "$script")
export PIM_VERSION=${here##*/} PIM_VERSION_DIR="$here"
export PIM_RUN_NAME=${PIM_RUN_NAME:-${PIM_VERSION}_infra_8g_v1}
[[ $PIM_RUN_NAME =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ && "$PIM_RUN_NAME" != "$PIM_VERSION" ]] || exit 2
export PIM_DATA_VERSION=$PIM_VERSION
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE PET_NNODES PET_NODE_RANK PET_NPROC_PER_NODE
unset MASTER_ADDR MASTER_PORT STARVLA_DISABLE_DEEPSPEED
source "$here/stage_runtime.sh"
cd "$repo"
output="$repo/playground/Checkpoints/$PIM_RUN_NAME"
data="$repo/playground/Datasets/lowdim/$PIM_DATA_VERSION"
cache="/dev/shm/lowdim/$PIM_DATA_VERSION"
config="$here/groundingpipi05_eef20_full.yaml"
zero="$here/ds_zero2_fp32_bucket5e8.json"
worker="$here/benchmark_infra_8g.py"

mkdir -p "$(dirname "$output")"
mkdir "$output" || { echo "Choose a new PIM_RUN_NAME. Output exists at $output" >&2; exit 1; }
trap 'touch "$output/.failed"' ERR
cp "$script" "$worker" "$config" "$zero" "$here/cloudml_infra_8g.yaml" "$here/report_infra_8g.py" "$output/"
echo "PIM CoT 8-GPU benchmark output $output"
"$python" -c 'import torch; assert torch.cuda.device_count()==8, "Requires 8 visible GPUs"'
exec 8<"$data/.prepare.lock"
flock -n -s 8
"$python" "$here/compute_norm_stats.py" --world-size 8 --check -- --datasets.vla_data.global_batch_size 520
"$python" "$here/stage_lowdim.py" "$data" "$cache"
cp "$data/prepared.json" "$output/"
exec 8<&-

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_HCA=${NCCL_IB_HCA:-^=mlx5_201}
export NCCL_ALGO=${NCCL_ALGO:-allreduce:tree} NCCL_PROTO=${NCCL_PROTO:-Simple}
export NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}
export PYTHONHASHSEED=42
for variant in A B C; do
    mkdir "$output/$variant"
    echo "Starting variant $variant at $(date -Is)"
    "$python" "$worker" monitor "$output/$variant/gpu.csv" \
        "$python" -m accelerate.commands.launch \
        --use_deepspeed --deepspeed_config_file "$zero" --deepspeed_multinode_launcher standard \
        --zero3_init_flag false --mixed_precision no --dynamo_backend no --same_network \
        --num_machines 1 --num_processes 8 --machine_rank 0 \
        --main_process_ip 127.0.0.1 --main_process_port 29681 \
        "$worker" train "$variant" "$output" "$cache" 2>&1 | tee "$output/$variant/train.log"
done
"$python" "$here/report_infra_8g.py" "$output"
touch "$output/.complete"
