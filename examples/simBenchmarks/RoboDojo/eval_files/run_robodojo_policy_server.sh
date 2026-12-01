#!/usr/bin/env bash
set -euo pipefail

# Start the StarVLA GroundingPIPI05 RoboDojo EEF20 policy server on one H100.
# The server binds 0.0.0.0 and is intended to be reached by the remote 4090
# XPolicyLab/RoboDojo client.
#
# Usage:
#   bash run_robodojo_policy_server.sh
# Optional environment overrides:
#   CKPT=/path/to/train_b24/checkpoints/steps_95000_pytorch_model.pt
#   GPU=0 PORT=29655 SEED=42 USE_BF16=0 IDLE_TIMEOUT=-1
#   STARVLA_PYTHON=/path/to/python
#   BASE_VLM_DIR=/path/to/GroundingPI

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Allow this script to run from a deployment bundle outside the StarVLA checkout.
REPO_ROOT="${STARVLA_ROOT:-$(cd -- "${HERE}/../../../.." && pwd)}"

default_run_root="${REPO_ROOT}/playground/Checkpoints/groundingpipi05_robodojo_eef20_h32_history5_stride40_nocot_aug_causal_flash2_e10_b24_20261120_132017/train_b24"
if [[ -n "${CKPT_RUN_DIR:-}" ]]; then
    run_root="${CKPT_RUN_DIR}"
else
    run_root="${default_run_root}"
fi

if [[ -z "${CKPT:-}" ]]; then
    checkpoint_dir="${run_root}/checkpoints"
    if [[ ! -d "${checkpoint_dir}" ]]; then
        echo "[starVLA server][ERROR] Checkpoint directory not found: ${checkpoint_dir}" >&2
        echo "[starVLA server][ERROR] Set CKPT or CKPT_RUN_DIR." >&2
        exit 1
    fi
    CKPT="$(find "${checkpoint_dir}" -maxdepth 1 -type f -name '*_pytorch_model.pt' | sort -V | tail -n 1)"
fi

if [[ ! -f "${CKPT}" ]]; then
    echo "[starVLA server][ERROR] Checkpoint not found: ${CKPT}" >&2
    exit 1
fi

if [[ -z "${STARVLA_PYTHON:-}" ]]; then
    for candidate in \
        "${REPO_ROOT}/../../envs/starvla-conda/bin/python" \
        "${REPO_ROOT}/../envs/starvla-conda/bin/python" \
        "${REPO_ROOT}/../../envs/starvla/bin/python" \
        "${REPO_ROOT}/../envs/starvla/bin/python"; do
        if [[ -x "${candidate}" ]]; then
            STARVLA_PYTHON="${candidate}"
            break
        fi
    done
fi
if [[ -z "${STARVLA_PYTHON:-}" ]]; then
    STARVLA_PYTHON="python"
fi

GPU="${GPU:-0}"
PORT="${PORT:-29655}"
SEED="${SEED:-42}"
USE_BF16="${USE_BF16:-0}"
IDLE_TIMEOUT="${IDLE_TIMEOUT:--1}"
BASE_VLM_DIR="${BASE_VLM_DIR:-${REPO_ROOT}/playground/Pretrained_models/GroundingPI}"

if [[ ! -d "${BASE_VLM_DIR}" ]]; then
    echo "[starVLA server][ERROR] base VLM directory not found: ${BASE_VLM_DIR}" >&2
    echo "[starVLA server][ERROR] GroundingPIPI05 constructs the model and processor from framework.qwenvl.base_vlm." >&2
    echo "[starVLA server][ERROR] Transfer <STARVLA_ROOT>/playground/Pretrained_models/GroundingPI or set BASE_VLM_DIR." >&2
    exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[starVLA server][ERROR] nvidia-smi is unavailable." >&2
    exit 1
fi
if ! nvidia-smi -L | grep -q "GPU ${GPU}"; then
    echo "[starVLA server][ERROR] GPU ${GPU} is not visible." >&2
    nvidia-smi -L >&2
    exit 1
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

cmd=(
    env CUDA_VISIBLE_DEVICES="${GPU}"
    "${STARVLA_PYTHON}" "deployment/model_server/server_policy.py"
    --ckpt_path "${CKPT}"
    --port "${PORT}"
    --seed "${SEED}"
    --idle_timeout "${IDLE_TIMEOUT}"
)
if [[ "${USE_BF16}" == "1" ]]; then
    cmd+=(--use_bf16)
fi

cmd+=(--config_override "framework.qwenvl.base_vlm=${BASE_VLM_DIR}")

echo "[starVLA server] checkpoint: ${CKPT}"
echo "[starVLA server] base VLM: ${BASE_VLM_DIR}"
echo "[starVLA server] GPU: ${GPU}; port: ${PORT}; seed: ${SEED}; bf16: ${USE_BF16}"
echo "[starVLA server] binding 0.0.0.0:${PORT}; connect the remote 4090 client to a reachable IP"
exec "${cmd[@]}"
