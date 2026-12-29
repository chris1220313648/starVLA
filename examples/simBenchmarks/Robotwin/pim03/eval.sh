#!/bin/bash
set -euo pipefail
recipe=$(cd "$(dirname "$0")" && pwd)
cd "$recipe/../../../.."
run=${1:?Specify run directory}
export PIM_RUN_NAME=pim03-robotwin-eval
source examples/Pretrain/pim_0.3_cot_noagibot/stage_runtime.sh
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics DISPLAY=''
runtime=/robot/robot-research-exp-0/user/cjy/xicheng/.runtime/robotwin-jade-eval
export ROBOSCOPE_KIT_ROOT="$runtime/RoboScope-Kit" ROBOTWIN_ROOT="$runtime/robotwin/RoboTwin"
export STARVLA_PYTHON="$python" GROUNDINGPI_UNNORM_KEY=robotwin_eef
export STARVLA_SNAPSHOT_REVISION="$(cat "$run/revision.txt")"
runner="$recipe/../eval_files/evaluate_groundingpi_cached.py"
sdk="$runtime/sdk/bin/python"
options=(--pim --cache-source "$runtime/scene-cache-v2-local20")
"$sdk" "$runner" "${options[@]}" --check-cache
source_run=train
export_args=()
stages=(--formal-only --concurrency 16 --gpus 0,1,2,3,4,5,6,7)
output="$run/eval"
if [[ ${2:-} == --smoke ]]; then
    source_run=smoke
    export_args=(--smoke)
    stages=(--smoke-only --concurrency 1 --gpus 0 --suites demo_clean)
    output="$run/eval-smoke"
fi
policy=$(mktemp -d /dev/shm/pim03-policy.XXXXXXXX)
workers=$(mktemp -d /tmp/pim03-workers.XXXXXXXX)
trap 'rm -rf -- "$policy" "$workers"' EXIT
# Concurrent NVRTC processes can delete each other's Warp precompiled headers.
export ROBOTWIN_PYTHON="$workers/robotwin-python"
cat > "$ROBOTWIN_PYTHON" <<'SH'
#!/bin/bash
export WARP_CACHE_PATH="${0%/*}/warp-$$"
exec /robot/robot-research-exp-0/user/cjy/miniforge3/envs/robotwin/bin/python "$@"
SH
chmod 700 "$ROBOTWIN_PYTHON"
# SAPIEN's fallback assumes GLX, but headless driver mounts can expose Vulkan only via EGL.
if [[ -z ${VK_ICD_FILENAMES:-} && -z ${VK_DRIVER_FILES:-} && ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    "$sdk" - "$policy/egl_icd.json" <<'PY'
import ctypes
import json
from pathlib import Path
import sys

def available(lib):
    try:
        lookup = ctypes.CDLL(lib).vk_icdGetInstanceProcAddr
    except (OSError, AttributeError):
        return False
    lookup.restype = ctypes.c_void_p
    lookup.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    return bool(lookup(None, b'vkCreateInstance'))

if not available('libGLX_nvidia.so.0') and available('libEGL_nvidia.so.0'):
    Path(sys.argv[1]).write_text(json.dumps({
        'file_format_version': '1.0.0',
        'ICD': {'library_path': 'libEGL_nvidia.so.0', 'api_version': '1.2.140'},
    }))
PY
    if [[ -s $policy/egl_icd.json ]]; then export VK_ICD_FILENAMES="$policy/egl_icd.json"; fi
fi
"$python" "$recipe/report.py" "$run/$source_run" --export "$policy" "${export_args[@]}"
"$sdk" "$runner" "${options[@]}" "${stages[@]}" --output "$output" \
    --checkpoint "$policy/final_model/pytorch_model.pt"
if [[ $source_run == train && -n ${PIM_ROBOTWIN_BASELINE:-} ]]; then
    "$python" "$recipe/replay.py" "$PIM_ROBOTWIN_BASELINE" "$run" "$policy" "$sdk"
    references=()
    if [[ -n ${PIM_ROBOTWIN_EXTENDED:-} ]]; then
        references=(--extended "$PIM_ROBOTWIN_EXTENDED")
    fi
    "$python" "$recipe/compare.py" "$PIM_ROBOTWIN_BASELINE" "$run" "${references[@]}"
fi
