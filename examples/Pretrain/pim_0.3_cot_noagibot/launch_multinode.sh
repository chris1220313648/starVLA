#!/usr/bin/env bash
# Run once per node, after compute_norm_stats.py has published the shared cache.
# CloudML: PIM_NNODES=4 PIM_GPUS_PER_NODE=8 PIM_RUN_NAME=<run> bash launch_multinode.sh
# Local: CUDA_VISIBLE_DEVICES=0 PIM_DATA_VERSION=<cache> PIM_RUN_NAME=<run> \
#   bash launch_multinode.sh --datasets.vla_data.global_batch_size 1 --trainer.max_train_steps 2
set -Eeuo pipefail

fail() { echo "[pim] $*" >&2; exit 1; }
script=$(realpath "$0")
here=$(dirname "$script")
export PIM_VERSION=${here##*/} PIM_VERSION_DIR="$here"
export PIM_DATA_VERSION=${PIM_DATA_VERSION:-$PIM_VERSION}
export PIM_RUN_NAME=${PIM_RUN_NAME:-$PIM_VERSION}
for name in "$PIM_DATA_VERSION" "$PIM_RUN_NAME"; do
    [[ $name =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]] || fail "Invalid version or run name: $name"
done

# In a worker container, WORLD_SIZE and RANK describe nodes until Accelerate
# starts one process per GPU. Prefer the scheduler's PID 1 values to stale
# shell settings from /etc/environment. A local smoke uses its own port.
if [[ ${PIM_NNODES:-} != 1 && -r /proc/1/environ ]]; then
    while IFS= read -r -d '' item; do
        case "$item" in
            PET_NNODES=*|PET_NODE_RANK=*|WORLD_SIZE=*|RANK=*|MASTER_ADDR=*|MASTER_PORT=*)
                key=${item%%=*}
                [[ -z ${item#*=} ]] || printf -v "$key" '%s' "${item#*=}" ;;
        esac
    done < /proc/1/environ
fi
nodes=${PIM_NNODES:-${PET_NNODES:-${NNODES:-${WORLD_SIZE:-1}}}}
rank=${PIM_NODE_RANK:-${PET_NODE_RANK:-${NODE_RANK:-${RANK:-}}}}
[[ $nodes =~ ^[1-9][0-9]*$ ]] || fail "Bad node count: $nodes"
if (( nodes == 1 )); then
    rank=${rank:-0}
    master=127.0.0.1
    port=${MASTER_PORT:-29500}
else
    master=${MASTER_ADDR:?Missing MASTER_ADDR}
    port=${MASTER_PORT:?Missing MASTER_PORT}
fi
[[ $rank =~ ^(0|[1-9][0-9]*)$ ]] && (( rank < nodes )) || fail "Invalid node rank '$rank' for $nodes nodes"
[[ $port =~ ^[1-9][0-9]*$ ]] && (( port <= 65535 )) || fail "Bad master port: $port"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE PET_NNODES PET_NODE_RANK PET_NPROC_PER_NODE
unset STARVLA_DISABLE_DEEPSPEED

source "$here/stage_runtime.sh"
cd "$repo"
data="$repo/playground/Datasets/lowdim/$PIM_DATA_VERSION"
cache="/dev/shm/lowdim/$PIM_DATA_VERSION"
run_root="$repo/playground/Checkpoints"
output="$run_root/$PIM_RUN_NAME"
config="$here/groundingpipi05_eef20_full.yaml"
zero="$here/ds_zero2_fp32_bucket5e8.json"
[[ -f $data/prepared.json && -f $data/.prepare.lock ]] || fail "Prepare $data with $here/compute_norm_stats.py first"
gpus=$("$python" -c 'import torch; print(torch.cuda.device_count())')
(( gpus > 0 )) || fail "No CUDA devices visible"
[[ ${PIM_GPUS_PER_NODE:-$gpus} == "$gpus" ]] || fail "Expected $PIM_GPUS_PER_NODE GPUs, found $gpus"
world=$((nodes * gpus))
echo "[pim] Node $rank/$nodes, $gpus GPUs, master $master:$port, data=$data, run=$output"

# Keep the prepared version stable until every node has verified its own copy.
exec 8<"$data/.prepare.lock"
flock -n -s 8 || fail "Preparation in progress at $data"
if (( rank == 0 )); then
    mkdir -p "$run_root"
    mkdir "$output" || fail "Choose an unused PIM_RUN_NAME"
fi
trap '[[ ! -d $output ]] || touch "$output/.failed_node$rank"' ERR
wait_for_marker() {
    until [[ -f $1 ]]; do
        if compgen -G "$output/.failed_node*" >/dev/null; then
            fail "Another node failed during setup in $output"
        fi
        (( SECONDS < 43200 )) || fail "Timed out waiting for $1"
        sleep 3
    done
}
if (( rank == 0 )); then
    cp "$script" "$config" "$zero" "$data/prepared.json" "$output/"
    touch "$output/.data_ready"
else
    wait_for_marker "$output/.data_ready"
    cmp "$output/prepared.json" "$data/prepared.json"
fi
log="$output/train_node$rank.log"
(set -C; : > "$log")
"$python" "$here/compute_norm_stats.py" --world-size "$world" --check -- "$@" 2>&1 | tee -a "$log"
"$python" "$here/stage_lowdim.py" "$data" "$cache" 2>&1 | tee -a "$log"
touch "$output/.staged_node$rank"
for ((i=0; i<nodes; i++)); do
    wait_for_marker "$output/.staged_node$i"
done
exec 8<&-

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_HCA=${NCCL_IB_HCA:-^=mlx5_201}
export NCCL_ALGO=${NCCL_ALGO:-allreduce:tree} NCCL_PROTO=${NCCL_PROTO:-Simple}
export NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}
if [[ ${PIM_PREFETCH_BENCH:-0} == 1 ]]; then
    export PYTHONHASHSEED=42
    for variant in pf2 pf4; do
        mkdir -p "$output/$variant"
        echo "Starting $variant on node $rank" | tee -a "$log"
        "$python" -m accelerate.commands.launch \
            --use_deepspeed --deepspeed_config_file "$zero" --deepspeed_multinode_launcher standard \
            --zero3_init_flag false --mixed_precision no --dynamo_backend no --same_network \
            --num_machines "$nodes" --num_processes "$world" --machine_rank "$rank" \
            --main_process_ip "$master" --main_process_port "$port" \
        "$here/benchmark_infra_8g.py" train "$variant" "$output" "$cache" 2>&1 | tee -a "$log"
        touch "$output/$variant/.done_node$rank"
        for ((i=0; i<nodes; i++)); do
            wait_for_marker "$output/$variant/.done_node$i"
        done
    done
    if (( rank == 0 )); then
        "$python" "$here/report_prefetch.py" "$output" "$world" | tee -a "$log"
    fi
    exit 0
fi
"$python" -m accelerate.commands.launch \
    --use_deepspeed --deepspeed_config_file "$zero" --deepspeed_multinode_launcher standard \
    --zero3_init_flag false --mixed_precision no --dynamo_backend no --same_network \
    --num_machines "$nodes" --num_processes "$world" --machine_rank "$rank" \
    --main_process_ip "$master" --main_process_port "$port" \
    "$repo/starVLA/training/train_starvla.py" --config_yaml "$config" \
    --datasets.vla_data.data_root_dir "$cache" --run_root_dir "$run_root" --run_id "$PIM_RUN_NAME" \
    "$@" 2>&1 | tee -a "$log"
