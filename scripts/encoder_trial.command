#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
"${PYTHON_BIN:-python3}" -u -m zhtone.encoder_trial "$@" 2>&1 | tee "runs/encoder-trial-$(date +%Y%m%d-%H%M%S).log"
