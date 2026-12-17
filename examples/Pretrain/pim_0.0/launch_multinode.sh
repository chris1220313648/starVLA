#!/usr/bin/env bash
# One click, run once on every node: bash examples/Pretrain/<VERSION>/launch_multinode.sh [--key value ...]
# New version: copy this folder, set VERSION below and edit the YAML next to this script.
# Extra --key value arguments override the YAML for one run (e.g. --trainer.max_train_steps 20).

# ============================ Settings to edit ============================
VERSION=pim_0.0           # Must equal this folder's name (checked). Names the data directory
                          # playground/Datasets/lowdim/<VERSION> and the checkpoint directory.
RUN_NAME=                 # Checkpoint directory under playground/Checkpoints. Empty = <VERSION>
# Nodes, node rank, master address and GPUs per node are detected automatically, also when this
# script is started by hand over ssh: they are read from the job's own startup environment
# (/proc/1/environ: PET_NNODES / PET_NODE_RANK / MASTER_ADDR / MASTER_PORT) and from nvidia-smi.
# Training hyperparameters (steps, batch size, learning rate, ...) are in groundingpipi05_eef20_full.yaml.
# ===========================================================================

set -Eeuo pipefail
if (( $# )) && [[ $1 != --* ]]; then
    echo "Usage: bash $0 [--key value ...]" >&2
    exit 2
fi
script=$(realpath "$0")
folder=$(basename "$(dirname "$script")")
[[ $VERSION == "$folder" ]] || { echo "VERSION=$VERSION but this script is in examples/Pretrain/$folder; set VERSION=$folder" >&2; exit 2; }

shared_repo=$(realpath "$(dirname "$script")/../../..")
# Node-local copy of env, model and code under root's private home (not world-writable /tmp),
# re-synced on every launch so only changed files are copied.
export PIM_RUNTIME_ROOT=$HOME/.cache/starvla_runtime
bash "$shared_repo/examples/Pretrain/$VERSION/stage_runtime.sh"
source "$PIM_RUNTIME_ROOT/activate.sh"
repo=$PIM_RUNTIME_ROOT/starVLA
here=$repo/examples/Pretrain/$VERSION
cd "$repo"
if ! ldconfig -p | grep -F 'libibverbs.so.1' >/dev/null; then
    rdma=$PWD/../envs/rdma-core-39/root
    lib=$rdma/usr/lib/x86_64-linux-gnu
    export LD_LIBRARY_PATH="$lib:$rdma/lib/x86_64-linux-gnu:$lib/libibverbs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export RDMAV_DRIVERS=${RDMAV_DRIVERS:-${IBV_DRIVERS:-mlx5}}
fi

# The platform sets these for the job's first process (PID 1). They are read from there rather than
# from this shell, whose copy comes from an /etc/environment that keeps lines of earlier jobs.
job_env() {
    local value
    value=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p" | tail -n 1)
    [[ -n $value ]] || { echo "$1 is not in this job's environment (/proc/1/environ); start this on a platform training job" >&2; exit 2; }
    echo "$value"
}
master=$(job_env MASTER_ADDR)
port=$(job_env MASTER_PORT)
nodes=$(job_env PET_NNODES)
rank=$(job_env PET_NODE_RANK)
gpus=$(nvidia-smi -L | wc -l)
python="$PWD/../envs/starvla/bin/python"
config=$here/groundingpipi05_eef20_full.yaml
# Read by the YAML (${oc.env:PIM_VERSION_DIR}) so version files are never taken from another folder.
export PIM_VERSION_DIR=$here
# One data directory per version, on shared storage and in each node's RAM disk.
data=$shared_repo/playground/Datasets/lowdim/$VERSION
cache=/dev/shm/lowdim/$VERSION

export NCCL_IB_HCA=${NCCL_IB_HCA:-^=mlx5_201} NCCL_ALGO=${NCCL_ALGO:-allreduce:tree}
export NCCL_PROTO=${NCCL_PROTO:-Simple} NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_HOME=/usr/local/cuda-12.6
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
# Keep the local Projector / RoPE compiler pools bounded across all GPU ranks.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/triton}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
unset RANK WORLD_SIZE LOCAL_RANK

run_id=${RUN_NAME:-$VERSION}
run_root=$shared_repo/playground/Checkpoints
output=$run_root/$run_id

echo "node $rank/$nodes, $gpus GPUs, master $master:$port, version $VERSION, run $output"
# A run directory that was already used would let nodes act on the old run's markers.
if [[ -e $output/train_node$rank.log ]] || { (( rank == 0 )) && [[ -e $output ]]; }; then
    echo "Run directory already used: $output (delete it or set RUN_NAME)" >&2
    exit 2
fi
# Nodes coordinate through marker files in the run directory. A failing node leaves .failed_node<rank>
# so the others stop instead of waiting; the 12 h timeout only covers a node that was killed outright.
trap '[[ -d $output ]] && touch "$output/.failed_node$rank"' ERR
wait_for() {
    SECONDS=0
    local file
    for file; do
        until [[ -e $file ]]; do
            if compgen -G "$output/.failed_node*" >/dev/null; then
                echo "Another node failed during setup: $(cd "$output" && ls .failed_node*)" >&2
                exit 1
            fi
            (( SECONDS < 43200 )) || { echo "Timed out waiting for $file" >&2; exit 1; }
            sleep 5
        done
    done
}
work=$output/data_build
data_step() { "$python" -m starVLA.dataloader.v00_eef_lerobot "$@" --config-yaml "$config" --data-root-dir "$data" --work-dir "$work"; }

# The data version is regenerated from the sources on every launch (sources can change in place),
# split over all nodes and all CPUs of each node. Files whose content is unchanged are not rewritten,
# so each node then copies only what actually changed into its RAM disk.
if (( rank == 0 )); then
    mkdir -p "$run_root"
    mkdir "$output"
    cp "$script" "$output/"
    data_step plan "$@"
else
    wait_for "$work/plan.json"
fi
data_step build --shard "$rank" --num-shards "$nodes"
if (( rank == 0 )); then
    wait_for $(for ((r = 0; r < nodes; r++)); do echo "$work/node$r.pkl"; done)
    data_step finalize --num-shards "$nodes"
    rm -rf "$work"
    touch "$output/.data_ready"
else
    wait_for "$output/.data_ready"
fi
python3 "$here/stage_lowdim.py" "$data" "$cache"

log=$output/train_node$rank.log
(set -C; : > "$log")
# DeepSpeed settings come only from this version's JSON (no accelerate config file is read).
"$python" -m accelerate.commands.launch \
    --use_deepspeed --deepspeed_config_file "$here/ds_zero2_fp32_bucket5e8.json" \
    --deepspeed_multinode_launcher standard --zero3_init_flag false --mixed_precision no --dynamo_backend no \
    --num_machines "$nodes" --num_processes "$((nodes * gpus))" --machine_rank "$rank" \
    --main_process_ip "$master" --main_process_port "$port" \
    starVLA/training/train_starvla.py --config_yaml "$config" \
    --datasets.vla_data.data_root_dir "$cache" --run_root_dir "$run_root" --run_id "$run_id" \
    "$@" 2>&1 | tee -a "$log"
