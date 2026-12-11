#!/usr/bin/env bash
# Run CPD-Net on the grayscale CID benchmark.
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
CHECKPOINT="${1:-${REPO_ROOT}/checkpoints/voc_c64_epoch12.pt}"

cd "${REPO_ROOT}"
"${PYTHON}" tools/test_cid.py \
  --images "${DATA_ROOT}/CID/images" \
  --checkpoint "${CHECKPOINT}" \
  --output "${SAVE_DIR:-${REPO_ROOT}/runs/eval_cid}"
