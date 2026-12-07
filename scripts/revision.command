#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs
"${PYTHON_BIN:-python3}" -u -m zhtone.revision_train "$@" 2>&1 | tee runs/revision-train.log
