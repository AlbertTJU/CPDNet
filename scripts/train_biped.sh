#!/usr/bin/env bash
# Train CPD-Net on BIPED.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"

cd "${REPO_ROOT}"
"${PYTHON}" train.py \
  --dataset biped \
  --data-path "${DATA_ROOT}/BIPED" \
  --epochs 25 \
  --batch-size 8 \
  --lr 1e-4 \
  --lr-stepsize 5 \
  --lr-gamma 0.1 \
  --weight-decay 5e-4 \
  --crop-size 320 \
  --max-samples 30000 \
  --workers 8 \
  --save-dir "${SAVE_DIR:-${REPO_ROOT}/runs/cpdnet_biped}"
