#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
export OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/playground/Checkpoints/groundingpipi05_eef20_h32_history5_stride40_cot01_seen100_rgb_aug_causal_flash2_ki_$(date -u +%Y%m%d_%H%M%S)}"
# CoT (0.1) trains the VLM; detached prefix K/V keep FM gradients in the expert.
exec bash "$HERE/run_groundingpi_pi05_eef_lerobot_rgb_cot01_seen100_aug_causal_history5_stride40.sh" \
  --detach-action-prefix "$@"
