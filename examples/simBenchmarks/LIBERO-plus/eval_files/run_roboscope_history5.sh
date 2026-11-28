#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../../../../../.." && pwd)
exec "$root/envs/roboscope-kit/bin/python" "$here/../../LIBERO/eval_files/roboscope_history5_eval.py" libero_plus "$@"
