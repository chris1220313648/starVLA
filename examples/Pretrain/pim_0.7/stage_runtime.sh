#!/usr/bin/env bash
# Mirror env, model and code to node-local storage; the launcher runs this on every launch and
# rsync transfers only what changed.
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
version=$(basename "$here")
repo=$(cd "$here/../../.." && pwd)
root=${PIM_RUNTIME_ROOT:?Set PIM_RUNTIME_ROOT to an absolute node-local directory}
[[ $root = /* && $root != / ]] || { echo "PIM_RUNTIME_ROOT requires an absolute local runtime directory" >&2; exit 2; }
mkdir -p "$root"
case "$(findmnt -n -T "$root" -o FSTYPE)" in
    parastor|nfs*|lustre|ceph|fuse.*) echo "PIM_RUNTIME_ROOT must be on node-local storage: $root" >&2; exit 2 ;;
esac
exec 9>"$root/.stage.lock"
flock 9
root=$(realpath "$root")
repo_local=$root/starVLA
if [[ $repo_local == "$repo" ]]; then
    echo "Run staging from the shared source checkout, not the runtime copy: $repo" >&2
    exit 2
fi
mkdir -p "$root/envs" "$repo_local/playground/Pretrained_models" "$root/cache/hf/modules"
# Stage the same backbone that the selected training configuration will load.
model=$(cd "$here" && "$repo/../envs/starvla/bin/python" -B - "$@" <<'PY_MODEL'
import sys
from compute_norm_stats import load_config
print(load_config(sys.argv[1:]).framework.qwenvl.base_vlm)
PY_MODEL
)
[[ $model =~ ^playground/Pretrained_models/[[:alnum:]_][[:alnum:]_.-]*$ ]] || {
    echo "Expected a model directory under playground/Pretrained_models, got $model" >&2; exit 2;
}
copy_tree() {
    # Re-synced on every launch: rsync copies only changed files, so updates to the shared
    # environment or model reach the node and an interrupted copy finishes on the next run.
    local src=$1 dest=$2
    if [[ ! -e $dest ]]; then
        local source_kib free_kib
        source_kib=$(du --apparent-size --count-links --exclude=__pycache__ -sk "$src" | cut -f1)
        free_kib=$(df -Pk "$root" | awk 'END {print $4}')
        if (( source_kib > free_kib )); then
            echo "Insufficient node-local space to stage $src under $root" >&2
            return 1
        fi
    fi
    echo "[$(date -Is)] Syncing $src"
    rsync -a --delete --exclude=__pycache__ "$src/" "$dest/"
}
copy_tree "$repo/../envs/starvla" "$root/envs/starvla"
# The optional SDK overlay has its own protobuf. Keep the shared training env intact.
if [[ -d $repo/../envs/starvla_swanlab ]]; then
    copy_tree "$repo/../envs/starvla_swanlab" "$root/envs/starvla_swanlab" ||
        echo "Warning: SwanLab overlay sync failed. Local metrics remain enabled." >&2
fi
copy_tree "$repo/../envs/rdma-core-39" "$root/envs/rdma-core-39"
copy_tree "$repo/$model" "$repo_local/$model"
# --delete: a module removed from the shared checkout must not stay importable here.
for path in starVLA deployment "examples/Pretrain/$version"; do
    mkdir -p "$repo_local/$path"
    rsync -a --delete --exclude=__pycache__ --exclude='.ps__*' "$repo/$path/" "$repo_local/$path/"
done
rsync -a "$repo/pyproject.toml" "$repo_local/"
if [[ -d $repo/starVLA.egg-info ]]; then
    rsync -a "$repo/starVLA.egg-info" "$repo_local/"
fi
for path in Datasets Checkpoints; do
    if [[ ! -e $repo_local/playground/$path && ! -L $repo_local/playground/$path ]]; then
        ln -s "$repo/playground/$path" "$repo_local/playground/$path"
    fi
done
# Conda's console scripts refer to the original absolute interpreter. Accelerate
# or third-party subprocesses may invoke torchrun/deepspeed via PATH.
python3 - "$repo/../envs/starvla" "$root/envs/starvla" <<'PY_RELOCATE'
from pathlib import Path
import sys

source, destination = (Path(path).resolve() for path in sys.argv[1:3])
old = f"#!{source}/bin/".encode()
new = f"#!{destination}/bin/".encode()
for script in (destination / "bin").iterdir():
    if script.is_symlink() or not script.is_file():
        continue
    with script.open("rb") as stream:
        if stream.read(len(old)) != old:
            continue
        contents = stream.read()
    script.write_bytes(new + contents)

for settings in (destination / "lib/python3.10").glob("_sysconfigdata*.py"):
    content = settings.read_text()
    updated = content.replace(str(source), str(destination))
    if updated != content:
        staged = settings.with_suffix(".py.partial")
        staged.write_text(updated)
        staged.chmod(settings.stat().st_mode)
        staged.replace(settings)
PY_RELOCATE
# A pip editable install generated a .pth finder with the shared checkout hard-coded.
# Expose the node's own checkout in child interpreters, including spawned loader processes.
site_dir=$root/envs/starvla/lib/python3.10/site-packages
printf '%s\n' "$repo_local" > "$site_dir/__editable__.starvla-1.0.1.pth"
cat > "$root/activate.sh.partial" <<'ACTIVATE'
export PIM_RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$PIM_RUNTIME_ROOT/envs/starvla/bin:$PATH"
# The production launcher sets PYTHONPATH to the shared checkout. Use the local checkout in all children.
export PYTHONPATH="$PIM_RUNTIME_ROOT/starVLA"
if [[ -d $PIM_RUNTIME_ROOT/envs/starvla_swanlab/swanlab ]]; then
    export PYTHONPATH="$PYTHONPATH:$PIM_RUNTIME_ROOT/envs/starvla_swanlab"
fi
rdma_root="$PIM_RUNTIME_ROOT/envs/rdma-core-39/root"
rdma_lib="$rdma_root/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$rdma_lib:$rdma_root/lib/x86_64-linux-gnu:$rdma_lib/libibverbs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RDMAV_DRIVERS=${RDMAV_DRIVERS:-${IBV_DRIVERS:-mlx5}}
export HF_MODULES_CACHE="$PIM_RUNTIME_ROOT/cache/hf/modules"
unset rdma_root rdma_lib
ACTIVATE
mv -f "$root/activate.sh.partial" "$root/activate.sh"
# Qwen3-VL is implemented in the pinned Transformers version itself, so this
# checkpoint carries no remote code to mirror into the HF modules cache.
printf '[%s] Runtime ready at %s on %s\n' "$(date -Is)" "$root" "$(hostname)"
