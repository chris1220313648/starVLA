#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
export BATCH_SIZE="${BATCH_SIZE:-24}"
export OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_eef20_h32_history5_stride40_language_action_cot01_seen100_rgb_aug_causal_flash2_$(date -u +%Y%m%d_%H%M%S)}"
exec bash "$HERE/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug.sh" \
  --config-yaml "$HERE/groundingpipi05_eef_history5_stride40_causal.yaml" --cot-profile language_action \
  --data-root "$REPO_ROOT/playground/Datasets/robotwin_eef20_rgb_lerobot_language_action_seen100_v1" \
  --strict-batch --smoke-steps 30 "$@"
