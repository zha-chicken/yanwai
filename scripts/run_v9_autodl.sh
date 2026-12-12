#!/usr/bin/env bash
# End-to-end AutoDL GPU training & ONNX INT8 export pipeline for the Yanwai v9 5-tier family (feature_version=10).
# Requires pretrained HFL backbones in data/{roberta-large,macbert-large,macbert-base,rbt4,minirbt-h256}.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artifacts/v9 logs/v9 onnx_v9

COMMON_FLAGS=(
  --feature-version 10
  --synth-v9
  --social-boost
  --with-event
  --cldr-emoji
  --ctx-invariance
  --homophone-aug
  --max-len 224
  --bce-smooth 0.02
  --ema 0.998
  --eval-half-epoch
  --batch-size 64
  --seed 42
)

echo "=== [0/7] Zero-Leakage Audit (--synth-v9) ==="
python3 scripts/audit_v6_leakage.py --synth-v9

echo "=== [1/7] Teacher 1: yanwai-v9-roberta-large (24L RoBERTa-WWM-Ext-Large, fv=10) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v9/yanwai-v9-roberta-large \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.25 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v9/1_roberta_large.log

echo "=== [2/7] Teacher 2: yanwai-v9-macbert-large (24L MacBERT-Large, fv=10) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-large \
  --out artifacts/v9/yanwai-v9-macbert-large \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.25 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v9/2_macbert_large.log

TEACHERS=(artifacts/v9/yanwai-v9-roberta-large artifacts/v9/yanwai-v9-macbert-large)

echo "=== [3/7] FLAGSHIP DEFAULT: yanwai-v9-lite (12L MacBERT-Base, Dual-Teacher KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/v9/yanwai-v9-lite \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs 4 \
  2>&1 | tee logs/v9/3_v9_lite.log

echo "=== [4/7] ON-DEVICE SMARTWATCH: yanwai-v9-tiny (4L MiniRBT-h256, Dual-Teacher KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/minirbt-h256 \
  --out artifacts/v9/yanwai-v9-tiny \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.50 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 192 --dropout 0.15 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.0e-5 --head-lr-mult 4.0 --epochs 5 \
  2>&1 | tee logs/v9/4_v9_tiny.log

echo "=== [5/7] MOBILE FAST CPU: yanwai-v9-mini (4L RBT4, Dual-Teacher KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/rbt4 \
  --out artifacts/v9/yanwai-v9-mini \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr 5.5e-5 --head-lr-mult 4.0 --epochs 5 \
  2>&1 | tee logs/v9/5_v9_mini.log

echo "=== [6/7] 24L CLOUD GPU: yanwai-v9 (Born-Again RoBERTa-Large Dual-Teacher KD 0.50/0.50) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v9/yanwai-v9 \
  "${COMMON_FLAGS[@]}" \
  --py-aux-weight 0.25 \
  --teachers "${TEACHERS[@]}" --teacher-weights 0.50 0.50 \
  --kd-alpha 0.35 --kd-temp 2.0 --kd-unlabeled-weight 0.20 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v9/6_v9_flagship_24l.log

echo "=== [7/7] Export Dynamic INT8 ONNX (tiny / mini / lite) ==="
python3 scripts/export_onnx_int8.py --model artifacts/v9/yanwai-v9-tiny --out onnx_v9/yanwai-v9-tiny
python3 scripts/export_onnx_int8.py --model artifacts/v9/yanwai-v9-mini --out onnx_v9/yanwai-v9-mini
python3 scripts/export_onnx_int8.py --model artifacts/v9/yanwai-v9-lite --out onnx_v9/yanwai-v9-lite

echo "=== ALL YANWAI V9 MODELS TRAINED & EXPORTED ==="
