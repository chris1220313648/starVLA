#!/usr/bin/env bash
# Source before importing Transformers. The checkout, Conda prefix and weights
# remain on their original mounts. Only the dynamic model modules are copied.
set -euo pipefail

here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
repo=$(realpath "$here/../../..")
export CONDA_PREFIX=/robot/robot-research-exp-0/user/cjy/miniforge3/envs/pim03-cot
python=$CONDA_PREFIX/bin/python
model=/robot/robot-research-exp-0/user/swx/xr_zh/checkpoints/GroundingPI-nano-base-stage3
[[ -x $python ]] || { echo "Missing environment at $CONDA_PREFIX" >&2; exit 1; }
[[ -r $model/model.safetensors.index.json ]] || { echo "Missing weights at $model" >&2; exit 1; }

unset PYTHONHOME VIRTUAL_ENV
export PATH="$CONDA_PREFIX/bin:$PATH" PYTHONPATH="$repo" PYTHON_EXEC="$python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PIM_RUNTIME_ROOT=${PIM_RUNTIME_ROOT:-/tmp/starvla-$UID/${PIM_RUN_NAME:-${here##*/}}}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PIM_RUNTIME_ROOT/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PIM_RUNTIME_ROOT/triton}
export HF_HOME="$PIM_RUNTIME_ROOT/hf" HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$HF_HOME/modules"

# Transformers loads direct imports only. Seed the full local module package
# before workers start, including transitive imports such as media_utils.py.
package=${model##*/}
modules="$HF_MODULES_CACHE/transformers_modules/${package//-/_hyphen_}"
mkdir -p "$modules"
touch "$HF_MODULES_CACHE/__init__.py" "$HF_MODULES_CACHE/transformers_modules/__init__.py" "$modules/__init__.py"
cp "$model/"*.py "$modules/"
