#!/usr/bin/env bash
# Run once per node: bash examples/Pretrain/<VERSION>/launch_multinode.sh [--key value ...]
# Resume the current RUN_NAME on every node with --trainer.is_resume true.
# New version: copy this folder, set VERSION below and edit the YAML next to this script.
# Extra --key value arguments override the YAML for one run (e.g. --trainer.max_train_steps 20).

# ============================ Settings to edit ============================
VERSION=pim_0.7           # Must match the experiment folder.
RUN_NAME=                 # Empty uses the version's *_RUN_NAME environment variable, then VERSION.
export PIM_CONFIG_YAML=qwen3vlpi05_eef14_full.yaml
DS_CONFIG=ds_zero2_fp32_bucket5e8.json
RUNTIME_DIR=$HOME/.cache
LOWDIM_DIR=/dev/shm/lowdim

# Cluster and CPU defaults
export NCCL_IB_HCA=${NCCL_IB_HCA:-^=mlx5_201} NCCL_ALGO=${NCCL_ALGO:-allreduce:tree}
export NCCL_PROTO=${NCCL_PROTO:-Simple} NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-8}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_HOME=/usr/local/cuda-12.6
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

# Nodes, node rank, master address and GPUs per node are detected automatically, also when this
# script is started by hand over ssh: they are read from the job's own startup environment
# (/proc/1/environ: PET_NNODES / PET_NODE_RANK / MASTER_ADDR / MASTER_PORT) and from nvidia-smi.
# Training hyperparameters (steps, batch size, learning rate, ...) are in the selected YAML.
# ===========================================================================

set -Eeuo pipefail
if (( $# )) && [[ $1 != --* ]]; then
    echo "Usage: bash $0 [--key value ...]" >&2
    exit 2
fi
# The launcher owns the output path. Never let a CLI override bypass its run lock.
resume=false
args=("$@")
for i in "${!args[@]}"; do
    case "${args[i]}" in
        --trainer.is_resume) resume=${args[i+1]:-} ;;
        --trainer.is_resume=*) resume=${args[i]#*=} ;;
        --run_id|--run_id=*|--run_root_dir|--run_root_dir=*|--config_yaml|--config_yaml=*)
            echo "Set RUN_NAME in this script to select a run directory" >&2; exit 2 ;;
    esac
done
[[ $resume == true || $resume == false ]] || { echo "Expected --trainer.is_resume true or false" >&2; exit 2; }

script=$(realpath "$0")
shared_here=$(dirname "$script")
folder=${shared_here##*/}
[[ $VERSION == "$folder" ]] || { echo "VERSION=$VERSION but this script is in examples/Pretrain/$folder; set VERSION=$folder" >&2; exit 2; }

shared_repo=$(realpath "$shared_here/../../..")
data=$shared_repo/playground/Datasets/lowdim/$VERSION
cache=$LOWDIM_DIR/$VERSION
short=${VERSION//[_.]/}
[[ $short =~ ^[[:alpha:]][[:alnum:]]*$ ]] || { echo "Invalid VERSION: $VERSION" >&2; exit 2; }
run_name_var=${short^^}_RUN_NAME
export PIM_RUNTIME_ROOT="$RUNTIME_DIR/starvla_runtime_$short"
export PIM_VERSION=$VERSION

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
run_id=${RUN_NAME:-${!run_name_var:-$VERSION}}
[[ $run_id =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo "Invalid run name: $run_id" >&2; exit 2; }
run_root=$shared_repo/playground/Checkpoints
output=$run_root/$run_id
if [[ $resume == true ]]; then
    [[ -f $output/checkpoints/latest.json ]] || { echo "No published training state in $output" >&2; exit 2; }
    [[ -f $data/prepared.json ]] || { echo "Missing prepared data for resume: $data" >&2; exit 2; }
elif [[ -e $output/train_node$rank.log ]] || { (( rank == 0 )) && [[ -e $output ]]; }; then
    echo "Run directory already used: $output (set RUN_NAME)" >&2
    exit 2
fi

# Keep each node lock open until its training subprocess exits, including during staging.
mkdir -p "$run_root"
exec 7>>"$run_root/.$run_id.node$rank.lock"
flock -n 7 || { echo "Run $run_id is already active on node rank $rank" >&2; exit 2; }

norm_stats=("$shared_repo/../envs/starvla/bin/python" -Bu "$shared_here/compute_norm_stats.py"
            --world-size "$((nodes * gpus))")
# Never replace a published but incompatible cache as a side effect of a launch.
if [[ $resume == false && ! -e $data/prepared.json ]]; then
    echo "[data] Preparing missing normalization statistics on $nodes node(s)"
    "${norm_stats[@]}" --multinode -- "$@"
fi

# Keep a shared lock through staging so a new preparation cannot change files underneath us.
[[ -f $data/.prepare.lock ]] || { echo "Missing preparation lock. Run python3 $shared_here/compute_norm_stats.py" >&2; exit 1; }
exec 8<"$data/.prepare.lock"
flock -n -s 8 || { echo "Preparation in progress at $data" >&2; exit 1; }
if [[ $resume == true ]]; then
    cmp "$output/prepared.json" "$data/prepared.json" || { echo "Prepared data changed since the original run" >&2; exit 2; }
fi
"${norm_stats[@]}" --check -- "$@"

# Agree on a fresh attempt and release MASTER_PORT before staging or torchrun.
PIM_ATTEMPT_ID=$("${norm_stats[0]}" -B - "$shared_here" "$output" "$resume" "$gpus" "$@" <<'PY_ATTEMPT'
import hashlib
import sys
import uuid
sys.path.insert(0, sys.argv[1])
from compute_norm_stats import job_topology

rank, nodes, store = job_topology()
attempt = uuid.uuid4().hex
if store is not None:
    from torch.distributed.elastic.utils.store import synchronize
    attempt = store.compare_set("attempt", "", attempt).decode()
    key = hashlib.sha256("\0".join(sys.argv[2:]).encode()).digest()
    if len(set(synchronize(store, key, rank, nodes, "launch", timeout=600))) != 1:
        raise SystemExit("Launch arguments differ across nodes")
print(attempt)
PY_ATTEMPT
)
[[ $PIM_ATTEMPT_ID =~ ^[0-9a-f]{32}$ ]] || { echo "Invalid launch attempt ID" >&2; exit 2; }
export PIM_ATTEMPT_ID
if [[ $resume == true ]]; then
    output=$output/attempts/$PIM_ATTEMPT_ID
fi

trap '[[ -d $output ]] && touch "$output/.failed_node$rank"' ERR
wait_for_marker() {
    until [[ -f $output/$1 ]]; do
        if compgen -G "$output/.failed_node*" >/dev/null; then
            echo "Another node failed during setup: $(cd "$output" && ls .failed_node*)" >&2
            exit 1
        fi
        (( SECONDS < $2 )) || { echo "Timed out waiting for $output/$1" >&2; exit 1; }
        sleep 1
    done
}
if (( rank == 0 )); then
    mkdir -p "$(dirname "$output")"
    mkdir "$output"
    cp "$script" "$data/prepared.json" "$output/"
    touch "$output/.data_ready"
else
    SECONDS=0
    wait_for_marker .data_ready 600
    cmp "$output/prepared.json" "$data/prepared.json"
fi

bash "$shared_here/stage_runtime.sh" "$@"
source "$PIM_RUNTIME_ROOT/activate.sh"
repo=$PIM_RUNTIME_ROOT/starVLA
here=$repo/examples/Pretrain/$VERSION
cd "$repo"
python="$PWD/../envs/starvla/bin/python"
config=$here/$PIM_CONFIG_YAML

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PIM_RUNTIME_ROOT/cache/triton}
unset RANK WORLD_SIZE LOCAL_RANK PET_RDZV_ENDPOINT
# torchrun also reads PET_* defaults for single-node launches over SSH.
export PET_NNODES=$nodes PET_NODE_RANK=$rank PET_MASTER_ADDR=$master PET_MASTER_PORT=$port
export MASTER_ADDR=$master MASTER_PORT=$port

echo "node $rank/$nodes, $gpus GPUs, master $master:$port, version $VERSION, run $output"
"$python" "$here/stage_lowdim.py" "$data" "$cache"
exec 8<&-
# All nodes must finish staging before any node enters torchrun.
touch "$output/.staged_node$rank"
SECONDS=0
for ((peer=0; peer<nodes; peer++)); do
    wait_for_marker ".staged_node$peer" 3600
done

log=$output/train_node$rank.log
(set -C; : > "$log")
# Keep tqdm on the console. Metrics can follow a progress bar on the same line.
exec 3>&1

# DeepSpeed settings come only from this version's JSON (no accelerate config file is read).
"$python" -m accelerate.commands.launch \
    --use_deepspeed --deepspeed_config_file "$here/$DS_CONFIG" \
    --deepspeed_multinode_launcher standard --zero3_init_flag false --mixed_precision no --dynamo_backend no \
    --num_machines "$nodes" --num_processes "$((nodes * gpus))" --machine_rank "$rank" \
    --main_process_ip "$master" --main_process_port "$port" \
    starVLA/training/train_starvla.py "$@" --config_yaml "$config" \
    --datasets.vla_data.data_root_dir "$cache" --run_root_dir "$run_root" --run_id "$run_id" \
    --trainer.is_resume "$resume" 2>&1 \
    | tee -a /dev/fd/3 \
    | LC_ALL=C sed -uE 's@\r(Loading weights:)? *[0-9]+%\|[^|\r]*\| *[0-9]+/[0-9]+ \[[^]\r]*\]@@g' >> "$log"
