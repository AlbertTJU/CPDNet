#!/usr/bin/env bash
# NYUD-v2 RGB + HHA inference (predictions are averaged).
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
RGB_CHECKPOINT="${1:-${REPO_ROOT}/runs/cpdnet_nyud_rgb/latest.pt}"
HHA_CHECKPOINT="${2:-${REPO_ROOT}/runs/cpdnet_nyud_hha/latest.pt}"

cd "${REPO_ROOT}"
"${PYTHON}" tools/test_nyud_rgb_hha.py \
  --data-path "${DATA_ROOT}/NYUD" \
  --rgb-checkpoint "${RGB_CHECKPOINT}" \
  --hha-checkpoint "${HHA_CHECKPOINT}" \
  --save-components \
  --output "${SAVE_DIR:-${REPO_ROOT}/runs/eval_nyud}"
