#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p runs
"${PYTHON_BIN:-python3}" -u -m zhtone.social_recall_train "$@" 2>&1 | tee runs/social-recall-train.log
