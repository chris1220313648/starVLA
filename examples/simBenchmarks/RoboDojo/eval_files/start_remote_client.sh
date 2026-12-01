#!/usr/bin/env bash
set -euo pipefail

# Start the XPolicyLab policy WebSocket server on the remote 4090 RoboDojo
# client.  This adapter server connects onward to the StarVLA policy server on
# the H100 machine.
#
# Usage:
#   STARVLA_SERVER_HOST=<H100-reachable-IP> bash start_remote_client.sh
# Optional:
#   XPL_ROOT=/path/to/RoboDojo/XPolicyLab
#   STARVLA_SERVER_PORT=29655
#   XPOLICY_PORT=6000
#   POLICY_PYTHON=/path/to/python
#   TASK_NAME=stack_bowls ENV_CFG_TYPE=arx_x5 SEED=0

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${STARVLA_SERVER_HOST:-}" ]]; then
    echo "[starVLA_eef][ERROR] Set STARVLA_SERVER_HOST to the H100 host reachable from this 4090 client." >&2
    exit 2
fi

if [[ -n "${XPL_ROOT:-}" ]]; then
    xpl_root="${XPL_ROOT}"
elif [[ -f "${HERE}/../XPolicyLab/client_server/ws/model_server.py" ]]; then
    xpl_root="${HERE}/../XPolicyLab"
else
    xpl_root="$(cd -- "${HERE}" && pwd)"
fi

if [[ ! -f "${xpl_root}/client_server/ws/model_server.py" ]]; then
    echo "[starVLA_eef][ERROR] XPolicyLab model server not found under: ${xpl_root}" >&2
    echo "[starVLA_eef][ERROR] Set XPL_ROOT=/path/to/RoboDojo/XPolicyLab." >&2
    exit 1
fi

XPL_ROOT="${xpl_root}" bash "${HERE}/install_into_xpolicylab.sh"
policy_dir="${xpl_root}/policy/starVLA_eef"
starvla_port="${STARVLA_SERVER_PORT:-29655}"
xpolicy_port="${XPOLICY_PORT:-6000}"
task_name="${TASK_NAME:-null}"
env_cfg_type="${ENV_CFG_TYPE:-arx_x5}"
seed="${SEED:-0}"
policy_python="${POLICY_PYTHON:-python}"

runtime_config="$(mktemp --suffix=.yaml)"
"${policy_python}" - "${policy_dir}/deploy.yml" "${runtime_config}" \
    "${STARVLA_SERVER_HOST}" "${starvla_port}" "${xpolicy_port}" \
    "${task_name}" "${env_cfg_type}" "${seed}" <<'PY'
import sys
from pathlib import Path
import yaml

source, target, host, port, xport, task, env_cfg, seed = sys.argv[1:]
with open(source, "r", encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
config["starvla_server_host"] = host
config["starvla_server_port"] = int(port)
config["host"] = "0.0.0.0"
config["port"] = int(xport)
config["task_name"] = None if task == "null" else task
config["env_cfg_type"] = env_cfg
config["seed"] = int(seed)
Path(target).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

cd "${xpl_root}"
export PYTHONPATH="${xpl_root}${PYTHONPATH:+:${PYTHONPATH}}"
echo "[starVLA_eef] XPolicyLab server: 0.0.0.0:${xpolicy_port}"
echo "[starVLA_eef] StarVLA server: ${STARVLA_SERVER_HOST}:${starvla_port}"
echo "[starVLA_eef] Runtime config: ${runtime_config}"
exec "${policy_python}" "client_server/ws/model_server.py" \
    --config-path "${runtime_config}" \
    --protocol ws \
    --host "0.0.0.0" \
    --port "${xpolicy_port}"