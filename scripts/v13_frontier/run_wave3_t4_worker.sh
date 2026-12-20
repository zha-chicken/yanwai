#!/usr/bin/env bash
# Wave 3 Staggered 2x Parallel T4 High-RAM Cross-Family 4B-LLM -> Edge Super-Distillation
#
# Worker modes (each uses isolated session/config/pull paths -> ZERO collisions!):
#   WORKER=edge : yanwai-v13-tiny-h288 (5ep bs=64, <=18.0 MB) -> yanwai-v13-mini (3ep bs=64, 06:32 cutoff)
#   WORKER=lite : yanwai-v13-lite (12L lert-base, 3ep bs=32x2, auto 2ep if past 06:00, SmoothQuant topk=3)
#
# Both workers distill from:
#   0.65 Qwen3-Embedding-4B-Causal (Track 1B Champion, scored in native T4 FP16 Tensor Cores!)
# + 0.35 yanwai-v12-lite-c2 (12L BERT fv=13 + 7321-IDS, distilled from all 3x 24L v12 teachers)
# + 20,000 stratified 0/0-leakage MIT thu-coai/lccc dialogues (Qwen3-Emb-4B soft-labeled)
# + 4,732 verified 98.3%-precision Apache-2.0 counterfactual rows (--v13-extra-repeats 2)
# with --hint-kd-weight 0.0, --kd-agree-gate, --upload-workers 1 --chunk-mb 4, KEEP_VM=0 auto-stop!
set -euo pipefail

cd "$(dirname "$0")/../.."

WORKER="${1:-edge}"
DRY_RUN=0
if [[ "${2:-}" == "--dry-run" ]] || [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  if [[ "${1:-}" == "--dry-run" ]]; then WORKER="edge"; fi
fi

if [[ "${WORKER}" != "edge" && "${WORKER}" != "lite" ]]; then
  echo "Usage: $0 [edge|lite] [--dry-run]" >&2
  exit 2
fi

SESSION="v13-l4-${WORKER}"
EXTRA_JSONLS="reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl"
EXTRA_REPEATS="${EXTRA_REPEATS:-2}"
LCCC_MAX_N="${LCCC_MAX_N:-20000}"
MINI_CUTOFF_HHMM="${MINI_CUTOFF_HHMM:-0640}"
LITE_3EP_CUTOFF_HHMM="${LITE_3EP_CUTOFF_HHMM:-0545}"

mkdir -p reports/v13_exp

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

if [[ "${WORKER}" == "edge" ]]; then
  HF_ARGS=(--hf-backbone qwen3-emb-4b --hf-backbone minirbt-h288 --hf-backbone rbt6)
  PULL_ARGS=(
    --pull checkpoints_v13_exp/yanwai-v13-tiny-h288
    --pull onnx_v13_exp/yanwai-v13-tiny-h288
    --pull checkpoints_v13_exp/yanwai-v13-mini
    --pull onnx_v13_exp/yanwai-v13-mini
    --pull reports/v13_exp/t4_edge
  )
  REPORT_SUBDIR="reports/v13_exp/t4_edge"
else
  HF_ARGS=(--hf-backbone qwen3-emb-4b --hf-backbone lert-base)
  PULL_ARGS=(
    --pull checkpoints_v13_exp/yanwai-v13-lite
    --pull onnx_v13_exp/yanwai-v13-lite
    --pull reports/v13_exp/t4_lite
  )
  REPORT_SUBDIR="reports/v13_exp/t4_lite"
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp ${REPORT_SUBDIR} /tmp/kd_cache_v13

echo "=== [T4-${WORKER} STEP 1] Native FP16 Qwen3-Emb-4B Cache (120K Train + ${LCCC_MAX_N} MIT LCCC) ==="
python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
  --single-emb-only \
  --cold-clean-v2 cl_v2_in \
  --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
  --lccc-max-n ${LCCC_MAX_N} \
  --lccc-out-jsonl /tmp/kd_cache_v13/semisup_lccc_sub.jsonl \
  --emb-ckpt checkpoints_v13_exp/v13_qwen3_emb_4b_causal \
  --emb-base data/qwen3-emb-4b \
  --cache-dir /tmp/kd_cache_v13 \
  --lccc-fused-out /tmp/kd_cache_v13/lccc_emb_sub.npz \
  --batch-size 32

EMB_TRAIN_NPZ=\$(ls /tmp/kd_cache_v13/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1)
LCCC_JSONL="/tmp/kd_cache_v13/semisup_lccc_sub.jsonl"
LCCC_NPZ="/tmp/kd_cache_v13/lccc_emb_sub.npz"
test -f "\${EMB_TRAIN_NPZ}" || { echo "FATAL: Missing EMB_TRAIN_NPZ"; exit 1; }
test -f "\${LCCC_JSONL}"    || { echo "FATAL: Missing \${LCCC_JSONL}"; exit 1; }
test -f "\${LCCC_NPZ}"      || { echo "FATAL: Missing \${LCCC_NPZ}"; exit 1; }

COMMON_FLAGS=(
  --feature-version 13
  --no-nc-corpora --synth-v12 --glyph-aug-v12 --clean-view-kd
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug
  --unstarved-noisy-or --focal-gamma 0.5
  --surf-route-weight 0.14 --covert-route-weight 0.22
  --rdrop-weight 0.30 --ctx-flip-margin-weight 0.25 --surf-inv-weight 0.20
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.998 --eval-half-epoch
  --contrastive-repeats 12 --event-repeats 14
  --kd-cache-dir /tmp/kd_cache_v13
  --teachers v12_teachers_in/yanwai-v12-lite-c2
  --teacher-weights 0.35
  --v13-external-kd-npz "\${EMB_TRAIN_NPZ}"
  --v13-external-kd-weights 0.65
  --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0
  --v13-unlabeled-kd-jsonl "\${LCCC_JSONL}"
  --v13-unlabeled-kd-npz "\${LCCC_NPZ}"
  --v13-unlabeled-every 2
  --v13-extra-jsonl ${EXTRA_JSONLS}
  --v13-extra-repeats ${EXTRA_REPEATS}
  --seed 42
)

if [[ "${WORKER}" == "edge" ]]; then
  echo "================================================================================"
  echo "=== [L4-edge PRIORITY #1] yanwai-v13-tiny-h288 (6L minirbt-h288, 6ep bs=64, <=18MB) ==="
  echo "================================================================================"
  python3 -u scripts/train_gemini_v1.py \
    --base data/minirbt-h288 \
    --out checkpoints_v13_exp/yanwai-v13-tiny-h288 \
    "\${COMMON_FLAGS[@]}" \
    --batch-size 64 --grad-accum 1 \
    --kd-alpha 0.58 --kd-unlabeled-weight 0.32 --v13-unlabeled-kd-weight 0.35 \
    --homo-consist 0.25 --py-aux-weight 0.34 \
    --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
    --lr 8.5e-5 --head-lr-mult 4.5 --epochs 6

  python3 -u scripts/export_onnx_int8.py \
    --model checkpoints_v13_exp/yanwai-v13-tiny-h288 \
    --out onnx_v13_exp/yanwai-v13-tiny-h288 \
    --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
  python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13-tiny-h288/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MB (budget <= 18.00 MB)'); sys.exit(0 if mb <= 18.0 else 1)"
  cp onnx_v13_exp/yanwai-v13-tiny-h288/onnx_benchmark.json ${REPORT_SUBDIR}/yanwai-v13-tiny-h288_onnx.json

  python3 -u scripts/v13_frontier/eval_v13_suite.py \
    --model checkpoints_v13_exp/yanwai-v13-tiny-h288 \
    --name yanwai-v13-tiny-h288 \
    --baseline tiny --batch-size 128
  cp reports/v13_exp/yanwai-v13-tiny-h288_* ${REPORT_SUBDIR}/

  if python3 -c "import datetime, sys; now=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8); hhmm=now.hour*100+now.minute; dl=int('${MINI_CUTOFF_HHMM}'); print(f'[CLOCK GUARD mini] CST={hhmm:04d} cutoff={dl:04d}'); sys.exit(0 if hhmm < dl else 1)"; then
    echo "================================================================================"
    echo "=== [L4-edge PRIORITY #2] yanwai-v13-mini (6L rbt6, 4ep bs=64, 0.65 LLM + 0.35 BERT) ==="
    echo "================================================================================"
    python3 -u scripts/train_gemini_v1.py \
      --base data/rbt6 \
      --out checkpoints_v13_exp/yanwai-v13-mini \
      "\${COMMON_FLAGS[@]}" \
      --batch-size 64 --grad-accum 1 \
      --kd-alpha 0.52 --kd-unlabeled-weight 0.28 --v13-unlabeled-kd-weight 0.32 \
      --homo-consist 0.22 --py-aux-weight 0.32 \
      --head-dim 256 --py-d-model 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
      --lr 5.0e-5 --head-lr-mult 4.5 --epochs 4

    python3 -u scripts/export_onnx_int8.py \
      --model checkpoints_v13_exp/yanwai-v13-mini \
      --out onnx_v13_exp/yanwai-v13-mini \
      --per-channel --smoothquant --auto-fp32-topk 3 --drop-fp32
    cp onnx_v13_exp/yanwai-v13-mini/onnx_benchmark.json ${REPORT_SUBDIR}/yanwai-v13-mini_onnx.json

    python3 -u scripts/v13_frontier/eval_v13_suite.py \
      --model checkpoints_v13_exp/yanwai-v13-mini \
      --name yanwai-v13-mini \
      --baseline mini --batch-size 128
    cp reports/v13_exp/yanwai-v13-mini_* ${REPORT_SUBDIR}/
  else
    echo "[CLOCK GUARD] Past ${MINI_CUTOFF_HHMM} UTC+8; skipping mini to pull tiny-h288 + stop cleanly before 07:35!"
  fi
else
  LITE_EP=\$(python3 -c "import datetime; now=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8); hhmm=now.hour*100+now.minute; ep=4 if hhmm < int('${LITE_3EP_CUTOFF_HHMM}') else 3; print(ep)")
  echo "================================================================================"
  echo "=== [L4-lite] yanwai-v13-lite (12L lert-base, \${LITE_EP}ep bs=32x2, 0.65 LLM + 0.35 BERT) ==="
  echo "================================================================================"
  python3 -u scripts/train_gemini_v1.py \
    --base data/lert-base \
    --out checkpoints_v13_exp/yanwai-v13-lite \
    "\${COMMON_FLAGS[@]}" \
    --batch-size 32 --grad-accum 2 \
    --kd-alpha 0.48 --kd-unlabeled-weight 0.25 --v13-unlabeled-kd-weight 0.30 \
    --homo-consist 0.30 --py-aux-weight 0.30 \
    --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
    --lr 3.2e-5 --head-lr-mult 4.5 --epochs "\${LITE_EP}"

  python3 -u scripts/export_onnx_int8.py \
    --model checkpoints_v13_exp/yanwai-v13-lite \
    --out onnx_v13_exp/yanwai-v13-lite \
    --per-channel --smoothquant --auto-fp32-topk 3 --drop-fp32
  cp onnx_v13_exp/yanwai-v13-lite/onnx_benchmark.json ${REPORT_SUBDIR}/yanwai-v13-lite_onnx.json

  python3 -u scripts/v13_frontier/eval_v13_suite.py \
    --model checkpoints_v13_exp/yanwai-v13-lite \
    --name yanwai-v13-lite \
    --baseline lite --batch-size 96
  cp reports/v13_exp/yanwai-v13-lite_* ${REPORT_SUBDIR}/
fi

echo "=== T4-${WORKER} COMPLETE ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --gpu L4 --v13 --data-profile full \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  ${HF_ARGS[@]+"${HF_ARGS[@]}"} \
  --upload-path "reports/v12_exp/cl_v2_data:cl_v2_in" \
  --upload-path "checkpoints_v13_exp/v13_qwen3_emb_4b_causal:checkpoints_v13_exp/v13_qwen3_emb_4b_causal" \
  --upload-path "checkpoints_v12_exp/yanwai-v12-lite-c2:v12_teachers_in/yanwai-v12-lite-c2" \
  --upload-path "reports/v13_exp/semisup_lccc_40k_mined.jsonl:reports/v13_exp/semisup_lccc_40k_mined.jsonl" \
  --upload-path "reports/v13_exp/synth_cf_antibias_clean.jsonl:reports/v13_exp/synth_cf_antibias_clean.jsonl" \
  --upload-path "reports/v13_exp/synth_cf_v2_verified.jsonl:reports/v13_exp/synth_cf_v2_verified.jsonl" \
  --bf16-upload-safetensors \
  --upload-workers 1 --chunk-mb 4 \
  --download-workers 1 --pull-chunk-mb 4 \
  --no-default-pull --pull-all \
  ${PULL_ARGS[@]+"${PULL_ARGS[@]}"} \
  --session "${SESSION}" \
  --config "/tmp/colab_${SESSION}.json" \
  --wall-timeout 8400 \
  --log-file "reports/v13_exp/wave3_l4_${WORKER}.log" \
  --cmd "${REMOTE_CMD}"
