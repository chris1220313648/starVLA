#!/usr/bin/env bash
# Opt-in PIM CoT validation. Preparation and training must use the same episode split.
set -euo pipefail
recipe=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
version=${recipe##*/}
export PIM_DATA_VERSION=${PIM_DATA_VERSION:-${version}_val01}
export PIM_RUN_NAME=${PIM_RUN_NAME:-${version}_val01}
if [[ $PIM_DATA_VERSION == "$version" || $PIM_RUN_NAME == "$version" ]]; then
    echo 'Use a separate PIM_DATA_VERSION and PIM_RUN_NAME for held-out validation.' >&2
    exit 1
fi
options=(
    --datasets.vla_data.validation_fraction 0.01
    --datasets.vla_data.seed 42
    --trainer.eval_interval 5000
    --trainer.eval_num_samples 4096
    --trainer.eval_cot_generate true
    --trainer.eval_cot_max_new_tokens 512
    --trainer.eval_cot_geometry_per_type 128
    --trainer.eval_cot_examples_per_type 8
)
case "${1:-}" in
    prepare|check)
        check=()
        if [[ $1 == check ]]; then check=(--check); fi
        shift
        exec python3 "$recipe/compute_norm_stats.py" --world-size 32 "${check[@]}" -- "${options[@]}" "$@"
        ;;
    train)
        shift
        exec bash "$recipe/launch_multinode.sh" "${options[@]}" "$@"
        ;;
    *)
        echo "Usage: bash $0 {prepare|check|train} [training overrides ...]" >&2
        exit 2
        ;;
esac
