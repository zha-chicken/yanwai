#!/usr/bin/env bash
# Final ~16-min A100 sprint: single-teacher TAKD from champion yanwai-v12-lite-c2 (COLD 0.9101)
# Trains yanwai-v12-mini (6L rbt6, 2ep bs=256) + yanwai-v12-tiny-h288 (6L minirbt-h288, 3ep or 2ep bs=256, <=18MB ONNX)
# Auto-stops A100 (--keep OFF) strictly before 22:08 UTC+8 hard stop.
set -euo pipefail

cd "$(dirname "$0")/../.."
DRY_RUN="${DRY_RUN:-0}"
ATTACH_ENDPOINT="${ATTACH_ENDPOINT:-}"
ATTACH_GPU="${ATTACH_GPU:-A100}"
SESSION="v12-final-mini-tiny"
CFG="/tmp/colab_${SESSION}.json"
LOG="reports/v12_exp/wave3_final_mini_tiny.log"

BASE_FLAGS="--feature-version 13 --use-v13-hint --no-nc-corpora --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight 0.25 --surf-inv-weight 0.20 \
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.998 --eval-half-epoch \
  --contrastive-repeats 12 --event-repeats 14 --kd-cache-dir /tmp/kd_cache_v12 \
  --teachers teachers_in/yanwai-v12-lite-c2 --teacher-weights 1.0 --kd-temp 2.5 --kd-temp-bin 1.5 --hint-kd-weight 0.28"

REMOTE_CMD="set -o pipefail; \
echo '=== [Final Sprint 1/2] yanwai-v12-mini (6L rbt6, bs=256, 2ep, lite-c2 TAKD + SmoothQuant topk=3) ===' && \
python3 scripts/train_gemini_v1.py --base data/rbt6 --out checkpoints_v12_exp/yanwai-v12-mini ${BASE_FLAGS} \
  --homo-consist 0.20 --batch-size 256 --grad-accum 1 \
  --kd-alpha 0.52 --kd-unlabeled-weight 0.28 \
  --py-aux-weight 0.32 --head-dim 256 --py-d-model 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr 9.0e-5 --head-lr-mult 4.5 --epochs 2 --seed 42 && \
python3 scripts/export_onnx_int8.py --model checkpoints_v12_exp/yanwai-v12-mini --out onnx_v12_exp/yanwai-v12-mini --per-channel --smoothquant --auto-fp32-topk 3 --drop-fp32 && \
python3 scripts/colab_v12/eval_v12_suite.py --model checkpoints_v12_exp/yanwai-v12-mini --name yanwai-v12-mini --baseline mini --onnx-dir onnx_v12_exp/yanwai-v12-mini --batch-size 128 && \
TINY_EP=\$(python3 -c \"import datetime; now=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8); hhmmss=now.hour*10000+now.minute*100+now.second; ep=3 if hhmmss <= 215930 else 2; print(ep)\") && \
echo \"=== [Final Sprint 2/2] yanwai-v12-tiny-h288 (6L minirbt-h288, bs=256, \${TINY_EP}ep, 0.15s KD HIT + <=18MB ONNX) ===\" && \
python3 scripts/train_gemini_v1.py --base data/minirbt-h288 --out checkpoints_v12_exp/yanwai-v12-tiny-h288 ${BASE_FLAGS} \
  --homo-consist 0.25 --batch-size 256 --grad-accum 1 \
  --kd-alpha 0.58 --kd-unlabeled-weight 0.32 \
  --py-aux-weight 0.34 --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr 1.6e-4 --head-lr-mult 4.5 --epochs \${TINY_EP} --seed 42 && \
python3 scripts/export_onnx_int8.py --model checkpoints_v12_exp/yanwai-v12-tiny-h288 --out onnx_v12_exp/yanwai-v12-tiny-h288 --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32 && \
python3 -c \"import os, sys; mb=os.path.getsize('onnx_v12_exp/yanwai-v12-tiny-h288/model.int8.onnx')/(1024*1024); print('[SIZE GUARD] yanwai-v12-tiny-h288/model.int8.onnx: %.2f MB (<= 18.00 MB)' % mb); sys.exit(0 if mb <= 18.0 else 1)\" && \
python3 scripts/colab_v12/eval_v12_suite.py --model checkpoints_v12_exp/yanwai-v12-tiny-h288 --name yanwai-v12-tiny-h288 --baseline tiny --onnx-dir onnx_v12_exp/yanwai-v12-tiny-h288 --batch-size 128"

ARGS=(
  python3 scripts/colab_v12/runner.py
  --data-profile full
  -s "${SESSION}"
  --config "${CFG}"
  --no-default-pull
  --log-file "${LOG}"
  --upload-workers 4
  --bf16-upload-safetensors
  --hf-backbone rbt6
  --hf-backbone minirbt-h288
  --upload-path "reports/v12_exp/cl_v2_data:cl_v2_in"
  --upload-path "checkpoints_v12_exp/yanwai-v12-lite-c2:teachers_in/yanwai-v12-lite-c2"
  --pull "reports/v12_exp"
  --pull "checkpoints_v12_exp/yanwai-v12-mini"
  --pull "onnx_v12_exp/yanwai-v12-mini"
  --pull "checkpoints_v12_exp/yanwai-v12-tiny-h288"
  --pull "onnx_v12_exp/yanwai-v12-tiny-h288"
)
if [[ -n "${ATTACH_ENDPOINT}" ]]; then
  ARGS+=(--attach-endpoint "${ATTACH_ENDPOINT}")
else
  ARGS+=(--attach-gpu "${ATTACH_GPU}")
fi
ARGS+=(--cmd "${REMOTE_CMD}")

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== DRY RUN: ${SESSION} ==="
  printf '%q ' "${ARGS[@]}"
  echo ""
  exit 0
fi

exec "${ARGS[@]}"
