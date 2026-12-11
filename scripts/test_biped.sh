#!/usr/bin/env bash
# Predict BIPED test edges with sliding-window inference.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
CHECKPOINT="${1:-${REPO_ROOT}/runs/cpdnet_biped/latest.pt}"

cd "${REPO_ROOT}"
"${PYTHON}" test.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset biped \
  --data-path "${DATA_ROOT}/BIPED" \
  --sliding-window \
  --crop-size 320 \
  --stride 240 \
  --save-dir "${SAVE_DIR:-${REPO_ROOT}/runs/eval_biped}"
