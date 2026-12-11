#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${STARVLA_PYTHON:-$PWD/.venv/bin/python}" "$here/pim_robotwin_ode.py" expert "$@"
