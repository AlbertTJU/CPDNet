#!/usr/bin/env bash
# Predict BSDS500 test edges with sliding-window and multi-scale fusion.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
CHECKPOINT="${1:-${REPO_ROOT}/runs/cpdnet_bsds500_c64/latest.pt}"

cd "${REPO_ROOT}"
"${PYTHON}" test.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset bsds500 \
  --data-path "${DATA_ROOT}/BSDS500" \
  --multi-scale \
  --sliding-window \
  --crop-size 320 \
  --stride 240 \
  --save-dir "${SAVE_DIR:-${REPO_ROOT}/runs/eval_bsds500}"
