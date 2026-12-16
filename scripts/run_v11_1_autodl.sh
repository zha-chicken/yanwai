#!/usr/bin/env bash
# End-to-end AutoDL GPU training for COMMERCIAL-CLEAN Yanwai v11.1 (final v11 release candidate):
#   - 100% ZERO CC BY-NC corpora (ToxiCN / CMMA / Comment1000 excluded)
#   - Stage 0: Clean-Anchor Confident Learning denoiser (trained strictly on MIT SWSR +
#     NLPCC/CCAC/ToSarcasm/CIRON + Apache-2.0 Yanwai v1..v11.1 including Module V7 Anti-Bias)
#     removes auto-labeled anti-bias noise & mislabeled slurs from COLD train/dev ONLY
#     (NEVER touches COLD test!).
#   - Modules V7-V9: Anti-Bias/Counterspeech minimal pairs, bare 2-5 char benign words,
#     colloquial cyberbullying transfer, ASCII slur coverage, tiny "为你好" & 24L short flips.
#   - Clean th_surf operating-point calibration + noise-robust COLD weighting.
#   - Exports zero-drop per-channel INT8 ONNX + runs full external/blind/glyph/anti-bias evals.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artifacts/v11_1 logs/v11_1 onnx_v11_1 reports/v11_1 releases_v11_1

BASE_FLAGS=(
  --feature-version 12
  --synth-v11
  --no-nc-corpora
  --glyph-aug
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
  --contrastive-repeats 12
  --seed 42
)

echo "=== [0/9] Zero-Leakage Audit (--synth-v11 with Modules V7-V9) ==="
python3 scripts/audit_v6_leakage.py --synth-v11

echo "=== [0.5/9] Stage-0 Clean Anchor (12L MacBERT-Base, ZERO COLD rows, 100% Human SWSR + Clean Synth) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/v11_1/stage0_clean_anchor \
  "${BASE_FLAGS[@]}" \
  --no-cold \
  --event-repeats 14 \
  --py-aux-weight 0.25 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs 2 \
  2>&1 | tee logs/v11_1/0_stage0_anchor.log

echo "=== [0.6/9] Confident Learning Denoising of COLD train.csv & dev.csv (ZERO test.csv touch!) ==="
python3 scripts/clean_cold_confident.py \
  --anchor artifacts/v11_1/stage0_clean_anchor \
  --cold-dir data/cold/COLDataset \
  --meta-pos-th 0.55 \
  --general-pos-th 0.12 \
  --neg-slur-th 0.80 \
  2>&1 | tee logs/v11_1/0_clean_cold.log

COMMON_FLAGS=("${BASE_FLAGS[@]}" --clean-cold)

echo "=== [1/9] Teacher 1: yanwai-v11-roberta-large (24L RoBERTa-WWM-Ext-Large, fv=12, clean-COLD) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v11_1/yanwai-v11-roberta-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_1/1_roberta_large.log

echo "=== [2/9] Teacher 2: yanwai-v11-macbert-large (24L MacBERT-Large, fv=12, clean-COLD) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-large \
  --out artifacts/v11_1/yanwai-v11-macbert-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_1/2_macbert_large.log

TEACHERS_24L=(artifacts/v11_1/yanwai-v11-roberta-large artifacts/v11_1/yanwai-v11-macbert-large)

echo "=== [3/9] FLAGSHIP DEFAULT: yanwai-v11-lite (12L MacBERT-Base, Dual-Teacher + 4-View Clean-KD 0.40/0.60) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/v11_1/yanwai-v11-lite \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.40 0.60 \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs 4 \
  2>&1 | tee logs/v11_1/3_v11_lite.log

echo "=== [4/9] 24L CLOUD GPU CEILING: yanwai-v11 (Born-Again RoBERTa-Large Dual-Teacher + 4-View Clean-KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v11_1/yanwai-v11 \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.35 --kd-temp 2.0 --kd-unlabeled-weight 0.22 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_1/4_v11_flagship_24l.log

TEACHERS_TAKD=(artifacts/v11_1/yanwai-v11-roberta-large artifacts/v11_1/yanwai-v11-macbert-large artifacts/v11_1/yanwai-v11-lite)

echo "=== [5/9] MOBILE FAST CPU: yanwai-v11-mini (4L RBT4, 3-Teacher TAKD + 4-View Clean-KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/rbt4 \
  --out artifacts/v11_1/yanwai-v11-mini \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.50 --kd-temp 2.5 --kd-unlabeled-weight 0.28 \
  --head-dim 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr 5.5e-5 --head-lr-mult 4.0 --epochs 5 \
  2>&1 | tee logs/v11_1/5_v11_mini.log

echo "=== [6/9] ON-DEVICE SMARTWATCH & WASM: yanwai-v11-tiny (6L MiniRBT-h256, 3-Teacher TAKD + 4-View Clean-KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/minirbt-h256 \
  --out artifacts/v11_1/yanwai-v11-tiny \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.32 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.55 --kd-temp 2.5 --kd-unlabeled-weight 0.30 \
  --head-dim 192 --dropout 0.15 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.0e-5 --head-lr-mult 4.0 --epochs 6 \
  2>&1 | tee logs/v11_1/6_v11_tiny.log

echo "=== [7/9] Export Zero-Drop Per-Channel Dynamic INT8 ONNX (tiny / mini / lite) ==="
python3 scripts/export_onnx_int8.py --model artifacts/v11_1/yanwai-v11-tiny --out onnx_v11_1/yanwai-v11-tiny --per-channel
python3 scripts/export_onnx_int8.py --model artifacts/v11_1/yanwai-v11-mini --out onnx_v11_1/yanwai-v11-mini --per-channel --fp32-heads --fp32-layers 3 --fp32-ffn-out
python3 scripts/export_onnx_int8.py --model artifacts/v11_1/yanwai-v11-lite --out onnx_v11_1/yanwai-v11-lite --per-channel --fp32-heads

echo "=== [8/9] Full External & Blind Benchmark Suite (SCCD + ToxiCloakCN Zero-Shot + COLD + IM8 + Suite H + Probes) ==="
for M in yanwai-v11-lite yanwai-v11-tiny yanwai-v11-mini yanwai-v11 yanwai-v11-macbert-large; do
  echo "--- Evaluating $M ---"
  python3 scripts/eval_external_benchmarks.py --model "artifacts/v11_1/$M" --out "reports/v11_1/ext_${M}.json"
  python3 scripts/eval_cold_benchmark.py --models "artifacts/v11_1/$M" --out "reports/v11_1/${M}_cold.json"
  python3 scripts/eval_im_stream.py --model "artifacts/v11_1/$M" --out "reports/v11_1/im_stream_${M}.json"
  python3 scripts/eval_v8_blind_probes.py --model "artifacts/v11_1/$M" --out "reports/v11_1/v11_probes_${M}.json"
  python3 scripts/eval_suite_h_events.py "artifacts/v11_1/$M" | tee "logs/v11_1/suite_h_${M}.log"
done

echo "=== ALL YANWAI V11.1 (COMMERCIAL-CLEAN + CONFIDENT COLD DENOISING) RUNS COMPLETE ==="
