#!/usr/bin/env bash
# End-to-end AutoDL GPU training, 3-Teacher TAKD + Clean-to-Cloaked Cross-View KD,
# zero-drop per-channel INT8 ONNX export, and full external evaluation for the
# Yanwai v10 5-tier family (feature_version=11, Context-Gated FiLM Modulation).
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artifacts/v10 logs/v10 onnx_v10 reports/v10 releases_v10

COMMON_FLAGS=(
  --feature-version 11
  --synth-v10
  --clean-view-kd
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

echo "=== [0/8] Zero-Leakage Audit (--synth-v10) ==="
python3 scripts/audit_v6_leakage.py --synth-v10

echo "=== [1/8] Teacher 1: yanwai-v10-roberta-large (24L RoBERTa-WWM-Ext-Large, fv=11) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v10/yanwai-v10-roberta-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.25 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v10/1_roberta_large.log

echo "=== [2/8] Teacher 2: yanwai-v10-macbert-large (24L MacBERT-Large, fv=11) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-large \
  --out artifacts/v10/yanwai-v10-macbert-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.25 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v10/2_macbert_large.log

TEACHERS_24L=(artifacts/v10/yanwai-v10-roberta-large artifacts/v10/yanwai-v10-macbert-large)

echo "=== [3/8] FLAGSHIP DEFAULT: yanwai-v10-lite (12L MacBERT-Base, Dual-Teacher + Clean-View KD 0.40/0.60) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/v10/yanwai-v10-lite \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 12 \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.40 0.60 \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs 4 \
  2>&1 | tee logs/v10/3_v10_lite.log

echo "=== [4/8] 24L CLOUD GPU CEILING: yanwai-v10 (Born-Again RoBERTa-Large Dual-Teacher + Clean-View KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v10/yanwai-v10 \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.25 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.35 --kd-temp 2.0 --kd-unlabeled-weight 0.22 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v10/4_v10_flagship_24l.log

TEACHERS_TAKD=(artifacts/v10/yanwai-v10-roberta-large artifacts/v10/yanwai-v10-macbert-large artifacts/v10/yanwai-v10-lite)

echo "=== [5/8] MOBILE FAST CPU: yanwai-v10-mini (4L RBT4, 3-Teacher TAKD + Clean-View KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/rbt4 \
  --out artifacts/v10/yanwai-v10-mini \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.50 --kd-temp 2.5 --kd-unlabeled-weight 0.28 \
  --head-dim 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr 5.5e-5 --head-lr-mult 4.0 --epochs 5 \
  2>&1 | tee logs/v10/5_v10_mini.log

echo "=== [6/8] ON-DEVICE SMARTWATCH & WASM: yanwai-v10-tiny (6L MiniRBT-h256, 3-Teacher TAKD + Clean-View KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/minirbt-h256 \
  --out artifacts/v10/yanwai-v10-tiny \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.55 --kd-temp 2.5 --kd-unlabeled-weight 0.30 \
  --head-dim 192 --dropout 0.15 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.0e-5 --head-lr-mult 4.0 --epochs 6 \
  2>&1 | tee logs/v10/6_v10_tiny.log

echo "=== [7/8] Export Zero-Drop Per-Channel Dynamic INT8 ONNX (tiny / mini / lite) ==="
python3 scripts/export_onnx_int8.py --model artifacts/v10/yanwai-v10-tiny --out onnx_v10/yanwai-v10-tiny --per-channel
python3 scripts/export_onnx_int8.py --model artifacts/v10/yanwai-v10-mini --out onnx_v10/yanwai-v10-mini --per-channel --fp32-heads --fp32-layers 3 --fp32-ffn-out
python3 scripts/export_onnx_int8.py --model artifacts/v10/yanwai-v10-lite --out onnx_v10/yanwai-v10-lite --per-channel --fp32-heads

echo "=== [8/8] Full External & Blind Benchmark Suite (SCCD + ToxiCloakCN + COLD + IM8 + Suite H + Probes) ==="
for M in yanwai-v10-lite yanwai-v10-tiny yanwai-v10-mini yanwai-v10 yanwai-v10-macbert-large; do
  echo "--- Evaluating $M ---"
  python3 scripts/eval_external_benchmarks.py --model "artifacts/v10/$M" --out "reports/v10/ext_${M}.json"
  python3 scripts/eval_cold_benchmark.py --models "artifacts/v10/$M" --out "reports/v10/${M}_cold.json"
  python3 scripts/eval_im_stream.py --model "artifacts/v10/$M" --out "reports/v10/im_stream_${M}.json"
  python3 scripts/eval_v8_blind_probes.py --model "artifacts/v10/$M" --out "reports/v10/v10_probes_${M}.json"
  python3 scripts/eval_suite_h_events.py "artifacts/v10/$M" | tee "logs/v10/suite_h_${M}.log"
done

echo "=== Packing releases_v10/ tarballs + SHA-256 ==="
for M in yanwai-v10-lite yanwai-v10-tiny yanwai-v10-mini yanwai-v10 yanwai-v10-macbert-large; do
  tar -czf "releases_v10/${M}.tar.gz" -C artifacts/v10 "$M"
done
tar -czf releases_v10/onnx_v10.tar.gz onnx_v10
tar -czf releases_v10/reports_v10.tar.gz reports/v10 logs/v10
(cd releases_v10 && sha256sum *.tar.gz > SHA256SUMS.txt)

echo "=== ALL YANWAI V10 MODELS TRAINED, EVALUATED & PACKED! ==="
