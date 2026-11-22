#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export CONFIG_YAML="$HERE/groundingpipi05_eef_history5_stride40_causal_vit_checkpoint_only.yaml"
export OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_eef20_h32_history5_stride40_nocot_seen100_rgb_aug_causal_flash2_vitckpt_e10_b${BATCH_SIZE}_$(date -u +%Y%m%d_%H%M%S)}"
exec bash "$HERE/run_groundingpi_pi05_eef_lerobot_rgb_nocot_seen100_aug_causal_history5_stride40.sh"
