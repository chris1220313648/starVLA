#!/usr/bin/env bash
set -euo pipefail

# Install the StarVLA RoboDojo EEF20 adapter as an XPolicyLab policy package.
# Run this on the remote 4090 RoboDojo client.
#
# Usage:
#   XPL_ROOT=/path/to/RoboDojo/XPolicyLab bash install_into_xpolicylab.sh
#
# If XPL_ROOT is omitted, the script searches the current directory and its
# parents for RoboDojo/XPolicyLab, then XPolicyLab.

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${XPL_ROOT:-}" ]]; then
    xpl_root="${XPL_ROOT}"
else
    candidate="$HERE"
    xpl_root=""
    while [[ "$candidate" != "/" ]]; do
        if [[ -f "$candidate/XPolicyLab/policy/starVLA/model.py" ]]; then
            xpl_root="$candidate/XPolicyLab"
            break
        fi
        if [[ -f "$candidate/policy/starVLA/model.py" ]]; then
            xpl_root="$candidate"
            break
        fi
        candidate="$(dirname -- "$candidate")"
    done
fi

if [[ -z "${xpl_root}" || ! -f "${xpl_root}/client_server/ws/model_server.py" ]]; then
    echo "[starVLA_eef][ERROR] XPolicyLab root not found." >&2
    echo "[starVLA_eef][ERROR] Set XPL_ROOT=/path/to/RoboDojo/XPolicyLab." >&2
    exit 1
fi

policy_dir="${xpl_root}/policy/starVLA_eef"
mkdir -p "${policy_dir}"
cp "${HERE}/model2robodojo_eef_interface.py" "${policy_dir}/model.py"
cp "${HERE}/starvla_ws_client.py" "${policy_dir}/starvla_ws_client.py"
cp "${HERE}/deploy_xpolicylab.py" "${policy_dir}/deploy.py"
cp "${HERE}/deploy_robodojo_eef.yml" "${policy_dir}/deploy.yml"
if [[ ! -f "${policy_dir}/__init__.py" ]]; then
    : > "${policy_dir}/__init__.py"
fi

echo "[starVLA_eef] Installed adapter into ${policy_dir}"
echo "[starVLA_eef] Edit ${policy_dir}/deploy.yml or use start_remote_client.sh."