#!/usr/bin/env bash
# Run once per node: bash examples/Pretrain/<VERSION>/launch_multinode.sh [--key value ...]
# New version: copy this folder, set VERSION below and edit the YAML next to this script.
# Extra --key value arguments override the YAML for one run (e.g. --trainer.max_train_steps 20).

# ============================ Settings to edit ============================
VERSION=pim_0.3           # Must equal this folder's name (checked). Names the data directory
                          # playground/Datasets/lowdim/<VERSION> and the checkpoint directory.
RUN_NAME=${PIM_RUN_NAME:-} # Checkpoint directory under playground/Checkpoints. Empty = <VERSION>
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
shared_here=$(dirname "$script")
folder=${shared_here##*/}
[[ $VERSION == "$folder" ]] || { echo "VERSION=$VERSION but this script is in examples/Pretrain/$folder; set VERSION=$folder" >&2; exit 2; }

shared_repo=$(realpath "$shared_here/../../..")
data=$shared_repo/playground/Datasets/lowdim/$VERSION
cache=/dev/shm/lowdim/$VERSION
export PIM_VERSION=$VERSION PIM_VERSION_DIR=$shared_here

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
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=, read -ra visible <<< "$CUDA_VISIBLE_DEVICES"
    gpus=${#visible[@]}
    if [[ $CUDA_VISIBLE_DEVICES == -1 ]]; then gpus=0; fi
fi
(( gpus > 0 )) || { echo "No visible GPU devices" >&2; exit 2; }
# Reachability only. A 404 at the API root still means that TLS and HTTP worked.
# No credentials are sent by this probe. Only the global main process reads the key.
if (( rank == 0 )); then
    export SWANLAB_API_KEY_FILE=${SWANLAB_API_KEY_FILE:-$shared_repo/../.secrets/swanlab_api_key}
    if [[ ${SWANLAB_MODE:-online} == online ]]; then
        if ! curl -q -sS -I --connect-timeout 3 --max-time 5 -o /dev/null https://api.swanlab.cn/; then
            export SWANLAB_MODE=offline
            echo "[swanlab] API unreachable. Continuing with offline logs." >&2
        fi
    fi
fi

# Reject a reused run before spending time on preparation.
run_id=${RUN_NAME:-$VERSION}
run_root=$shared_repo/playground/Checkpoints
output=$run_root/$run_id
if [[ -e $output/train_node$rank.log ]] || { (( rank == 0 )) && [[ -e $output ]]; }; then
    echo "Run directory already used: $output (set RUN_NAME)" >&2
    exit 2
fi

norm_stats=("$shared_repo/../envs/starvla/bin/python" -Bu "$shared_here/compute_norm_stats.py"
            --world-size "$((nodes * gpus))")
# Never replace a published but incompatible cache as a side effect of a launch.
if [[ ! -e $data/prepared.json ]]; then
    echo "[data] Preparing missing normalization statistics on $nodes node(s)"
    "${norm_stats[@]}" --multinode -- "$@"
fi

# Keep a shared lock through staging so a new preparation cannot change files underneath us.
[[ -f $data/.prepare.lock ]] || { echo "Missing preparation lock. Run python3 $shared_here/compute_norm_stats.py" >&2; exit 1; }
exec 8<"$data/.prepare.lock"
flock -n -s 8 || { echo "Preparation in progress at $data" >&2; exit 1; }
"${norm_stats[@]}" --check -- "$@"

export PIM_RUNTIME_ROOT=$HOME/.cache/starvla_runtime
bash "$shared_here/stage_runtime.sh"
source "$PIM_RUNTIME_ROOT/activate.sh"
repo=$PIM_RUNTIME_ROOT/starVLA
here=$repo/examples/Pretrain/$VERSION
cd "$repo"
python="$PWD/../envs/starvla/bin/python"
config=$here/groundingpipi05_eef20_full.yaml
# Read by the YAML (${oc.env:PIM_VERSION_DIR}) so version files are never taken from another folder.
export PIM_VERSION_DIR=$here

export NCCL_IB_HCA=${NCCL_IB_HCA:-^=mlx5_201} NCCL_ALGO=${NCCL_ALGO:-allreduce:tree}
export NCCL_PROTO=${NCCL_PROTO:-Simple} NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_HOME=/usr/local/cuda-12.6
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
# Keep the local Projector / RoPE compiler pools bounded across all GPU ranks.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/triton}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
unset RANK WORLD_SIZE LOCAL_RANK

echo "node $rank/$nodes, $gpus GPUs, master $master:$port, version $VERSION, run $output"
# Nodes coordinate through marker files in the run directory. A failing node leaves .failed_node<rank>
# so the others stop instead of waiting; the 12 h timeout only covers a node that was killed outright.
trap '[[ -d $output ]] && touch "$output/.failed_node$rank"' ERR
if (( rank == 0 )); then
    mkdir -p "$run_root"
    mkdir "$output"
    cp "$script" "$data/prepared.json" "$output/"
    touch "$output/.data_ready"
else
    SECONDS=0
    until [[ -e $output/.data_ready ]]; do
        if compgen -G "$output/.failed_node*" >/dev/null; then
            echo "Another node failed during setup: $(cd "$output" && ls .failed_node*)" >&2
            exit 1
        fi
        (( SECONDS < 43200 )) || { echo "Timed out waiting for $output/.data_ready" >&2; exit 1; }
        sleep 5
    done
    cmp "$output/prepared.json" "$data/prepared.json"
fi
"$python" "$here/stage_lowdim.py" "$data" "$cache"
exec 8<&-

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
