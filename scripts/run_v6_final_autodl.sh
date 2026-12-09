#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Checking Python packages ==="
python3 -c "import torch, transformers, safetensors, scipy" 2>/dev/null || \
  pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple transformers safetensors scipy huggingface_hub

echo "=== 2. Checking MacBERT-base backbone ==="
if [[ ! -f "data/macbert-base/config.json" ]]; then
  echo "Downloading hfl/chinese-macbert-base via hf-mirror.com..."
  HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('hfl/chinese-macbert-base', local_dir='data/macbert-base', ignore_patterns=['*.msgpack', '*.h5', 'flax_model*', 'tf_model*'])
"
fi

echo "=== 3. Checking data bundle ==="
for p in data/raw/tox-train.json data/nlpcc data/ccac-social data/comments data/pinyin.txt; do
  if [[ ! -e "$p" ]]; then
    echo "ERROR: Missing $p! Please extract yanwai_autodl_data.tar.gz inside $ROOT first:" >&2
    echo "  tar -xzf yanwai_autodl_data.tar.gz -C $ROOT" >&2
    exit 1
  fi
done

echo "=== 4. Running Zero-Leakage Pre-Flight Audit ==="
python3 scripts/audit_v6_leakage.py --social-boost

OUT="artifacts/yanwai-v6-final"
echo "=== 5. Training yanwai-v6-final (feature_version=6, max_len=224, CUDA bf16+TF32) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out "$OUT" \
  --feature-version 6 \
  --max-len 224 \
  --synth-v6 --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --contrastive-repeats 10 --event-repeats 16 \
  --bce-smooth 0.02 --epochs 3 --batch-size 64 --lr 3e-5 --seed 42

LOG="$OUT/eval_summary.log"
echo "=== 6. Running Full Evaluation Suite (saving to $LOG) ==="
{
  echo "### A. EXTERNAL BENCHMARKS (SCCD + ToxiCloakCN) ###"
  if [[ -d "data/external_eval/SCCD" ]]; then
    python3 scripts/eval_external_benchmarks.py --model "$OUT" --out reports/external_benchmarks_v6_final.json --batch-size 256
    python3 scripts/diagnose_v6_social_thread.py "$OUT"
  fi
  echo "### B. CORE 7 NATURAL TEST SPLITS & SUITES A-G ###"
  python3 scripts/eval_gemini_v1.py "$OUT"
  echo "### C. EXTENDED SUITES H, I, J & RED-TEAM PROBES ###"
  python3 scripts/eval_v5_extended.py "$OUT"
  python3 scripts/eval_suite_h_events.py "$OUT" event
  python3 scripts/eval_suite_i_covert.py "$OUT"
  echo "### D. REAL-TIME IM STREAM DEMO ###"
  python3 scripts/demo_im_stream.py --model "$OUT" --no-bleed-guard
} 2>&1 | tee "$LOG"

echo "=== 7. Packaging trained checkpoint + reports for download ==="
tar -czf yanwai-v6-final-output.tar.gz "$OUT" reports/external_benchmarks_v6_final.json
ls -lh yanwai-v6-final-output.tar.gz
echo "DONE! Download yanwai-v6-final-output.tar.gz back to your Mac."
