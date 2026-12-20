#!/usr/bin/env bash
# Wave 3 Crown Jewel — Cross-Family 3-Teacher Hybrid Super-Distillation + 40K MIT LCCC Semi-Sup KD
# Distills:
#   0.45 Qwen3-Embedding-4B-Causal (Track 1B Champion)
# + 0.25 Qwen3-4B-Bi (Track 1A Complementary Champion)
# + 0.30 yanwai-v12-lite-c2 (12L BERT fv=13 + 7321-IDS, distilled from all 3x 24L v12 teachers)
# + 40K MIT thu-coai/lccc (dual-4B-LLM 0.60/0.40 soft-labeled) + 4,732 certified Apache-2.0 CF rows
# -> GeminiToneNet fv=13 Edge Family (FULL bs=64):
#    1. yanwai-v13-lite      (12L lert-base,     3 ep bs=64, SmoothQuant topk=3 ~139.8 MB)
#    2. yanwai-v13-tiny-h288 (6L  minirbt-h288,  6 ep bs=64, SmoothQuant topk=0 <=18.0 MB)
#    3. yanwai-v13-mini      (6L  rbt6,          3 ep bs=64, SmoothQuant topk=3 ~93.9 MB)
#
# CRITICAL SAFETY GUARANTEES:
#   - --upload-workers 1 --chunk-mb 4 (eliminates euw4 proxy write timeouts!)
#   - --hint-kd-weight 0.0 (excludes untrained random hint_proj on LLM teachers per #192)
#   - KEEP_VM=0 default -> runner.py AUTOMATICALLY stops A100 on exit (0.00 CU/hr!)
#   - Built-in 06:45 UTC+8 clock guard before Tier 3 so ~1.08 GB pull + stop finishes strictly < 07:35 UTC+8
#   - --v13 strict guard: ZERO writes to checkpoints/yanwai-v11*, checkpoints_v12_exp/, onnx_v12_exp/
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-}"
SESSION="${SESSION:-v13-wave3-super-kd-r2}"
KEEP_VM="${KEEP_VM:-0}"
EXTRA_JSONLS="${EXTRA_JSONLS:-reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl}"
EXTRA_REPEATS="${EXTRA_REPEATS:-2}"
LITE_EPOCHS="${LITE_EPOCHS:-3}"
TINY_EPOCHS="${TINY_EPOCHS:-6}"
MINI_EPOCHS="${MINI_EPOCHS:-3}"
CLOCK_CUTOFF_HHMM="${CLOCK_CUTOFF_HHMM:-0645}"

mkdir -p reports/v13_exp

ATTACH_ARGS=(--gpu A100 --high-mem --data-profile full)
HF_ARGS=(
  --hf-backbone qwen3-emb-4b
  --hf-backbone qwen3-4b
  --hf-backbone lert-base
  --hf-backbone minirbt-h288
  --hf-backbone rbt6
)
UPLOAD_ARGS=(
  --upload-path "reports/v12_exp/cl_v2_data:cl_v2_in"
  --upload-path "checkpoints_v13_exp/v13_qwen3_emb_4b_causal:checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
  --upload-path "checkpoints_v13_exp/v13_qwen3_4b_bi:checkpoints_v13_exp/v13_qwen3_4b_bi"
  --upload-path "checkpoints_v12_exp/yanwai-v12-lite-c2:v12_teachers_in/yanwai-v12-lite-c2"
  --upload-path "reports/v13_exp/semisup_lccc_40k_mined.jsonl:reports/v13_exp/semisup_lccc_40k_mined.jsonl"
  --bf16-upload-safetensors
)
if [[ -n "${ENDPOINT}" ]]; then
  ATTACH_ARGS=(--attach-endpoint "${ENDPOINT}" --data-profile none --skip-pip)
  HF_ARGS=(--hf-backbone rbt6 --hf-backbone minirbt-h288)
fi
for jf in ${EXTRA_JSONLS}; do
  if [[ -f "${jf}" ]]; then
    UPLOAD_ARGS+=(--upload-path "${jf}:${jf}")
  fi
done

KEEP_ARGS=()
if [[ "${KEEP_VM}" == "1" ]]; then
  KEEP_ARGS=(--keep)
fi

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp /tmp/kd_cache_v13

echo "=== [WAVE 3 STEP 0/4] Rebuilding/Verifying Dual-4B LLM Train (120K) + MIT LCCC (40K) KD Caches ==="
python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
  --cold-clean-v2 cl_v2_in \
  --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
  --emb-ckpt checkpoints_v13_exp/v13_qwen3_emb_4b_causal \
  --emb-base data/qwen3-emb-4b \
  --bi-ckpt checkpoints_v13_exp/v13_qwen3_4b_bi \
  --bi-base data/qwen3-4b \
  --cache-dir /tmp/kd_cache_v13 \
  --lccc-fused-out /tmp/kd_cache_v13/lccc_40k_llm_fused.npz \
  --batch-size 128

EMB_TRAIN_NPZ=\$(ls /tmp/kd_cache_v13/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1)
BI_TRAIN_NPZ=\$(ls /tmp/kd_cache_v13/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1)
LCCC_JSONL="reports/v13_exp/semisup_lccc_40k_mined.jsonl"
LCCC_NPZ="/tmp/kd_cache_v13/lccc_40k_llm_fused.npz"

test -f "\${EMB_TRAIN_NPZ}" || { echo "FATAL: Missing EMB_TRAIN_NPZ"; exit 1; }
test -f "\${BI_TRAIN_NPZ}"  || { echo "FATAL: Missing BI_TRAIN_NPZ"; exit 1; }
test -f "\${LCCC_JSONL}"    || { echo "FATAL: Missing \${LCCC_JSONL}"; exit 1; }
test -f "\${LCCC_NPZ}"      || { echo "FATAL: Missing \${LCCC_NPZ}"; exit 1; }
test -d "v12_teachers_in/yanwai-v12-lite-c2" || { echo "FATAL: Missing v12_teachers_in/yanwai-v12-lite-c2"; exit 1; }
for jf in ${EXTRA_JSONLS}; do
  test -f "\${jf}" || { echo "FATAL: Missing extra JSONL \${jf}"; exit 1; }
done
echo "  EMB_TRAIN_NPZ=\${EMB_TRAIN_NPZ}"
echo "  BI_TRAIN_NPZ=\${BI_TRAIN_NPZ}"
echo "  LCCC_NPZ=\${LCCC_NPZ}"
echo "  EXTRA_JSONLS=${EXTRA_JSONLS} (repeats=${EXTRA_REPEATS})"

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
  --teacher-weights 0.30
  --v13-external-kd-npz "\${EMB_TRAIN_NPZ}" "\${BI_TRAIN_NPZ}"
  --v13-external-kd-weights 0.45 0.25
  --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0
  --v13-unlabeled-kd-jsonl "\${LCCC_JSONL}"
  --v13-unlabeled-kd-npz "\${LCCC_NPZ}"
  --v13-unlabeled-every 2
  --v13-extra-jsonl ${EXTRA_JSONLS}
  --v13-extra-repeats ${EXTRA_REPEATS}
  --batch-size 64 --grad-accum 1 --seed 42
)

echo "================================================================================"
echo "=== [WAVE 3 TIER 1/3] yanwai-v13-lite (12L lert-base, ${LITE_EPOCHS}ep bs=64, 3T+LCCC) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base data/lert-base \
  --out checkpoints_v13_exp/yanwai-v13-lite \
  "\${COMMON_FLAGS[@]}" \
  --kd-alpha 0.48 --kd-unlabeled-weight 0.25 --v13-unlabeled-kd-weight 0.30 \
  --homo-consist 0.30 --py-aux-weight 0.30 \
  --head-dim 384 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 4.5 --epochs ${LITE_EPOCHS}

python3 -u scripts/export_onnx_int8.py \
  --model checkpoints_v13_exp/yanwai-v13-lite \
  --out onnx_v13_exp/yanwai-v13-lite \
  --per-channel --smoothquant --auto-fp32-topk 3 --drop-fp32
cp onnx_v13_exp/yanwai-v13-lite/onnx_benchmark.json reports/v13_exp/yanwai-v13-lite_onnx.json

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model checkpoints_v13_exp/yanwai-v13-lite \
  --name yanwai-v13-lite \
  --baseline lite --batch-size 128

echo "================================================================================"
echo "=== [WAVE 3 TIER 2/3] yanwai-v13-tiny-h288 (6L minirbt-h288, ${TINY_EPOCHS}ep bs=64, <=18MB) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base data/minirbt-h288 \
  --out checkpoints_v13_exp/yanwai-v13-tiny-h288 \
  "\${COMMON_FLAGS[@]}" \
  --kd-alpha 0.58 --kd-unlabeled-weight 0.32 --v13-unlabeled-kd-weight 0.35 \
  --homo-consist 0.25 --py-aux-weight 0.34 \
  --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.5e-5 --head-lr-mult 4.5 --epochs ${TINY_EPOCHS}

python3 -u scripts/export_onnx_int8.py \
  --model checkpoints_v13_exp/yanwai-v13-tiny-h288 \
  --out onnx_v13_exp/yanwai-v13-tiny-h288 \
  --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13-tiny-h288/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MB (budget <= 18.00 MB)'); sys.exit(0 if mb <= 18.0 else 1)"
cp onnx_v13_exp/yanwai-v13-tiny-h288/onnx_benchmark.json reports/v13_exp/yanwai-v13-tiny-h288_onnx.json

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model checkpoints_v13_exp/yanwai-v13-tiny-h288 \
  --name yanwai-v13-tiny-h288 \
  --baseline tiny --batch-size 128

if python3 -c "import datetime, sys; now=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8); hhmm=now.hour*100+now.minute; dl=int('${CLOCK_CUTOFF_HHMM}'); print(f'[CLOCK GUARD] CST={hhmm:04d} cutoff={dl:04d}'); sys.exit(0 if hhmm < dl else 1)"; then
  echo "================================================================================"
  echo "=== [WAVE 3 TIER 3/3] yanwai-v13-mini (6L rbt6, ${MINI_EPOCHS}ep bs=64, 3T+LCCC) ==="
  echo "================================================================================"
  python3 -u scripts/train_gemini_v1.py \
    --base data/rbt6 \
    --out checkpoints_v13_exp/yanwai-v13-mini \
    "\${COMMON_FLAGS[@]}" \
    --kd-alpha 0.52 --kd-unlabeled-weight 0.28 --v13-unlabeled-kd-weight 0.32 \
    --homo-consist 0.22 --py-aux-weight 0.32 \
    --head-dim 256 --py-d-model 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
    --lr 5.0e-5 --head-lr-mult 4.5 --epochs ${MINI_EPOCHS}

  python3 -u scripts/export_onnx_int8.py \
    --model checkpoints_v13_exp/yanwai-v13-mini \
    --out onnx_v13_exp/yanwai-v13-mini \
    --per-channel --smoothquant --auto-fp32-topk 3 --drop-fp32
  cp onnx_v13_exp/yanwai-v13-mini/onnx_benchmark.json reports/v13_exp/yanwai-v13-mini_onnx.json

  python3 -u scripts/v13_frontier/eval_v13_suite.py \
    --model checkpoints_v13_exp/yanwai-v13-mini \
    --name yanwai-v13-mini \
    --baseline mini --batch-size 128
else
  echo "[CLOCK GUARD] Past ${CLOCK_CUTOFF_HHMM} UTC+8; skipping Tier 3 mini to guarantee pull + colab stop before 07:35!"
fi

ls -lh onnx_v13_exp/yanwai-v13-*/model.int8.onnx reports/v13_exp/yanwai-v13-*_audit.txt 2>/dev/null || true
echo "=== WAVE 3 SUPER-KD COMPLETE ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  ${ATTACH_ARGS[@]+"${ATTACH_ARGS[@]}"} \
  ${KEEP_ARGS[@]+"${KEEP_ARGS[@]}"} \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --v13 \
  ${HF_ARGS[@]+"${HF_ARGS[@]}"} \
  ${UPLOAD_ARGS[@]+"${UPLOAD_ARGS[@]}"} \
  --upload-workers 1 --chunk-mb 4 \
  --download-workers 1 --pull-chunk-mb 4 \
  --no-default-pull --pull-all \
  --pull checkpoints_v13_exp/yanwai-v13-lite \
  --pull onnx_v13_exp/yanwai-v13-lite \
  --pull checkpoints_v13_exp/yanwai-v13-tiny-h288 \
  --pull onnx_v13_exp/yanwai-v13-tiny-h288 \
  --pull checkpoints_v13_exp/yanwai-v13-mini \
  --pull onnx_v13_exp/yanwai-v13-mini \
  --pull reports/v13_exp \
  --session "${SESSION}" \
  --wall-timeout 10800 \
  --log-file reports/v13_exp/wave3_super_kd_r2.log \
  --cmd "${REMOTE_CMD}"
