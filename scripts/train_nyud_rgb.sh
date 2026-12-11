#!/usr/bin/env bash
# Train CPD-Net on NYUD-v2 RGB images.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"

cd "${REPO_ROOT}"
"${PYTHON}" train.py \
  --dataset nyud \
  --modality rgb \
  --data-path "${DATA_ROOT}/NYUD" \
  --epochs 25 \
  --batch-size 8 \
  --lr 1e-4 \
  --lr-stepsize 5 \
  --lr-gamma 0.1 \
  --weight-decay 5e-4 \
  --crop-size 320 \
  --max-samples 30000 \
  --workers 8 \
  --save-dir "${SAVE_DIR:-${REPO_ROOT}/runs/cpdnet_nyud_rgb}"
