#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
PY=${PYTHON_BIN:-$PY}
mkdir -p runs
"$PY" -u -m zhtone.train --base data/base --topic-training "$@" 2>&1 | tee runs/console.log
