#!/usr/bin/env bash
# Copy this file to env_server_h100.sh and edit the paths on the target machine.
# Usage:
#   source ./env_server_h100.sh
#   bash run_robodojo_policy_server.sh

export STARVLA_ROOT=/absolute/path/to/starVLA
export STARVLA_PYTHON=/absolute/path/to/starvla/bin/python
export CKPT=/absolute/path/to/train_b24/checkpoints/steps_95000_pytorch_model.pt
export BASE_VLM_DIR=/absolute/path/to/GroundingPI

export GPU=0
export PORT=29655
export SEED=42
export USE_BF16=0
export IDLE_TIMEOUT=-1
