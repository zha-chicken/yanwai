#!/usr/bin/env bash
# End-to-end AutoDL GPU training for FINAL COMMERCIAL-CLEAN Yanwai v11 (v11.2):
#   - Reuses Stage-0 Clean Anchor (artifacts/v11_1/stage0_clean_anchor) OR trains it if missing!
#   - Sharpened Confident Learning COLD denoising (--meta-pos-th 0.80, --general-pos-th 0.03):
#       * Strips virtually ALL mislabeled anti-bias rows from COLD train/dev
#       * Keeps genuine general attacks so SCCD recovers to ~0.84+
#   - Modules V1-V9 + passionate anti-bigot counterspeech + 傻福 explicit minimal pairs +
#     bare 2-5 char benign words + [狗头] banter + polite refusals + ASCII slurs
#   - Golden th_surf calibration sweet spot [0.56, 0.66]
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artifacts/v11_final logs/v11_final onnx_v11_final reports/v11_final releases_v11_final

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

echo "=== [0/8] Zero-Leakage Audit (--synth-v11 final) ==="
python3 scripts/audit_v6_leakage.py --synth-v11

ANCHOR_DIR="artifacts/v11_1/stage0_clean_anchor"
if [[ ! -f "${ANCHOR_DIR}/model.safetensors" ]]; then
  ANCHOR_DIR="artifacts/v11_final/stage0_clean_anchor"
  echo "=== [0.5/8] Training Stage-0 Clean Anchor (ZERO COLD rows) ==="
  python3 scripts/train_gemini_v1.py \
    --base data/macbert-base \
    --out "${ANCHOR_DIR}" \
    "${BASE_FLAGS[@]}" \
    --no-cold \
    --event-repeats 14 \
    --py-aux-weight 0.25 \
    --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
    --lr 3.2e-5 --head-lr-mult 4.5 --epochs 2 \
    2>&1 | tee logs/v11_final/0_stage0_anchor.log
else
  echo "=== [0.5/8] Reusing existing Stage-0 Clean Anchor: ${ANCHOR_DIR} ==="
fi

echo "=== [0.6/8] Sharpened Confident Learning Denoising of COLD train/dev (meta=0.80, gen=0.03, neg=0.80) ==="
python3 scripts/clean_cold_confident.py \
  --anchor "${ANCHOR_DIR}" \
  --cold-dir data/cold/COLDataset \
  --meta-pos-th 0.80 \
  --general-pos-th 0.03 \
  --neg-slur-th 0.80 \
  2>&1 | tee logs/v11_final/0_clean_cold.log

COMMON_FLAGS=("${BASE_FLAGS[@]}" --clean-cold)

echo "=== [1/8] Teacher 1: yanwai-v11-roberta-large (24L RoBERTa-WWM-Ext-Large, fv=12) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v11_final/yanwai-v11-roberta-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_final/1_roberta_large.log

echo "=== [2/8] Teacher 2: yanwai-v11-macbert-large (24L MacBERT-Large, fv=12) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-large \
  --out artifacts/v11_final/yanwai-v11-macbert-large \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_final/2_macbert_large.log

TEACHERS_24L=(artifacts/v11_final/yanwai-v11-roberta-large artifacts/v11_final/yanwai-v11-macbert-large)

echo "=== [3/8] FLAGSHIP DEFAULT: yanwai-v11-lite (12L MacBERT-Base, Dual-Teacher + 4-View Clean-KD 0.40/0.60) ==="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out artifacts/v11_final/yanwai-v11-lite \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.40 0.60 \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-unlabeled-weight 0.25 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs 4 \
  2>&1 | tee logs/v11_final/3_v11_lite.log

echo "=== [4/8] 24L CLOUD GPU CEILING: yanwai-v11 (Born-Again RoBERTa-Large Dual-Teacher + 4-View Clean-KD 0.45/0.55) ==="
python3 scripts/train_gemini_v1.py \
  --base data/roberta-large \
  --out artifacts/v11_final/yanwai-v11 \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.28 \
  --teachers "${TEACHERS_24L[@]}" --teacher-weights 0.45 0.55 \
  --kd-alpha 0.35 --kd-temp 2.0 --kd-unlabeled-weight 0.22 \
  --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr 1.8e-5 --head-lr-mult 4.5 --epochs 3 \
  2>&1 | tee logs/v11_final/4_v11_flagship_24l.log

TEACHERS_TAKD=(artifacts/v11_final/yanwai-v11-roberta-large artifacts/v11_final/yanwai-v11-macbert-large artifacts/v11_final/yanwai-v11-lite)

echo "=== [5/8] MOBILE FAST CPU: yanwai-v11-mini (4L RBT4, 3-Teacher TAKD + 4-View Clean-KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/rbt4 \
  --out artifacts/v11_final/yanwai-v11-mini \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.30 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.50 --kd-temp 2.5 --kd-unlabeled-weight 0.28 \
  --head-dim 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr 5.5e-5 --head-lr-mult 4.0 --epochs 5 \
  2>&1 | tee logs/v11_final/5_v11_mini.log

echo "=== [6/8] ON-DEVICE SMARTWATCH & WASM: yanwai-v11-tiny (6L MiniRBT-h256, 3-Teacher TAKD + 4-View Clean-KD 0.30/0.40/0.30) ==="
python3 scripts/train_gemini_v1.py \
  --base data/minirbt-h256 \
  --out artifacts/v11_final/yanwai-v11-tiny \
  "${COMMON_FLAGS[@]}" \
  --event-repeats 14 \
  --py-aux-weight 0.32 \
  --teachers "${TEACHERS_TAKD[@]}" --teacher-weights 0.30 0.40 0.30 \
  --kd-alpha 0.55 --kd-temp 2.5 --kd-unlabeled-weight 0.30 \
  --head-dim 192 --dropout 0.15 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.0e-5 --head-lr-mult 4.0 --epochs 6 \
  2>&1 | tee logs/v11_final/6_v11_tiny.log

echo "=== [7/8] Export Zero-Drop Per-Channel Dynamic INT8 ONNX (tiny / mini / lite) ==="
python3 scripts/export_onnx_int8.py --model artifacts/v11_final/yanwai-v11-tiny --out onnx_v11_final/yanwai-v11-tiny --per-channel
python3 scripts/export_onnx_int8.py --model artifacts/v11_final/yanwai-v11-mini --out onnx_v11_final/yanwai-v11-mini --per-channel --fp32-heads --fp32-layers 3 --fp32-ffn-out
python3 scripts/export_onnx_int8.py --model artifacts/v11_final/yanwai-v11-lite --out onnx_v11_final/yanwai-v11-lite --per-channel --fp32-heads

echo "=== [8/8] Full External & Blind Benchmark Suite (SCCD + ToxiCloakCN Zero-Shot + COLD + IM8 + Suite H + Probes) ==="
for M in yanwai-v11-lite yanwai-v11-tiny yanwai-v11-mini yanwai-v11 yanwai-v11-macbert-large; do
  echo "--- Evaluating $M ---"
  python3 scripts/eval_external_benchmarks.py --model "artifacts/v11_final/$M" --out "reports/v11_final/ext_${M}.json"
  python3 scripts/eval_cold_benchmark.py --models "artifacts/v11_final/$M" --out "reports/v11_final/${M}_cold.json"
  python3 scripts/eval_im_stream.py --model "artifacts/v11_final/$M" --out "reports/v11_final/im_stream_${M}.json"
  python3 scripts/eval_v8_blind_probes.py --model "artifacts/v11_final/$M" --out "reports/v11_final/v11_probes_${M}.json"
  python3 scripts/eval_suite_h_events.py "artifacts/v11_final/$M" | tee "logs/v11_final/suite_h_${M}.log"
done

echo "=== ALL YANWAI V11 FINAL (v11.2) RUNS COMPLETE ==="
