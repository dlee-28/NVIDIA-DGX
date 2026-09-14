#!/usr/bin/env bash
# Launch distributed training across all GPUs on a single DGX node.
#
# Usage:
#   scripts/train_ddp.sh [config_path]
#
# For multi-node training, set MASTER_ADDR/NODE_RANK/NNODES and use the
# torchrun invocation documented in the README instead.
set -euo pipefail

CONFIG_PATH="${1:-configs/config.yaml}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

echo "Launching DDP training with ${NPROC_PER_NODE} processes using config: ${CONFIG_PATH}"

torchrun \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  -m src.train \
  --config "${CONFIG_PATH}"
