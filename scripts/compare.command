#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
PY=${PYTHON_BIN:-$PY}
mkdir -p runs
"$PY" -u -m zhtone.train --base data/base --topic-training --out artifacts/zh-tone 2>&1 | tee runs/enhanced.log
"$PY" -u -m zhtone.train --base data/base --augment-repeats 0 --out runs/control 2>&1 | tee runs/control.log
