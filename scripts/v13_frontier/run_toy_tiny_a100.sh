#!/usr/bin/env bash
# Focused A100 Sprint — Bilibili Toy God-Tier <= 18.00 MiB Model (`yanwai-v13-toy-tiny`)
#
# 3-Family Orthogonal God-Ensemble (`--hint-kd-weight 0.0`, `--kd-agree-gate`):
#   0.40 v13_qwen3_emb_4b_causal  (Apache-2.0 4B LLM: COLD 0.9131, SCCD TPR@5% 44.5%, ToxiCloak unseen 0.8195)
# + 0.35 yanwai-v10-lite          (NC ToxiCN/CMMA: ToxiCloak 0.935, SCCD 0.870, Suite H 22/22, anti_bias 5.39%)
# + 0.25 yanwai-v12-lite-c2       (12L LERT fv=13 + 7321-IDS: COLD 0.9101 + zero-shot visual cloaking)
#
# Data: --toy-hybrid-nc (FULL v12/v13 COLD CL-v2 + SWSR CL-v2 + synth_v12 + 7321-IDS Cloak Aug
#       PLUS NC ToxiCN + CMMA + Comment1000 strictly 0/0 filtered against COLD test / SCCD / ToxiCloakCN / tox-test!)
#       + --event-repeats 18 --contrastive-repeats 16
#       + 4,732 verified 98.3%-precision Apache-2.0 CF (--v13-extra-repeats 2)
#       + 20,000 stratified 0/0-leakage MIT thu-coai/lccc dialogues scored by Qwen3-Emb-4B (--v13-unlabeled-kd-weight 0.30)
#
# Output: ONLY checkpoints_v13_exp/yanwai-v13-toy-tiny, onnx_v13_exp/yanwai-v13-toy-tiny (<= 18.00 MiB!),
#         reports/v13_exp/yanwai-v13-toy-tiny*
# Auto-Stop: KEEP_VM=0 (runner.py automatically executes `colab stop` after pull -> Active assignments: 0!)
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-s-usc1f0-1qur7ozu7tkbj}"
SESSION="${SESSION:-v13-toy-tiny-a100}"
LCCC_MAX_N="${LCCC_MAX_N:-20000}"

mkdir -p reports/v13_exp

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp reports/v13_exp/toy_tiny /tmp/kd_cache_v13

echo "=== [TOY-TINY STEP 1/4] A100 BF16 Qwen3-Emb-4B Cache (Hybrid-NC Train + ${LCCC_MAX_N} MIT LCCC) ==="
python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
  --single-emb-only --toy-hybrid-nc \
  --cold-clean-v2 cl_v2_in \
  --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
  --lccc-max-n ${LCCC_MAX_N} \
  --lccc-out-jsonl /tmp/kd_cache_v13/semisup_lccc_sub.jsonl \
  --emb-ckpt checkpoints_v13_exp/v13_qwen3_emb_4b_causal \
  --emb-base data/qwen3-emb-4b \
  --cache-dir /tmp/kd_cache_v13 \
  --lccc-fused-out /tmp/kd_cache_v13/lccc_emb_sub.npz \
  --batch-size 64

EMB_TRAIN_NPZ=\$(ls /tmp/kd_cache_v13/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1)
LCCC_JSONL="/tmp/kd_cache_v13/semisup_lccc_sub.jsonl"
LCCC_NPZ="/tmp/kd_cache_v13/lccc_emb_sub.npz"
test -f "\${EMB_TRAIN_NPZ}" || { echo "FATAL: Missing EMB_TRAIN_NPZ"; exit 1; }
test -f "\${LCCC_JSONL}"    || { echo "FATAL: Missing \${LCCC_JSONL}"; exit 1; }
test -f "\${LCCC_NPZ}"      || { echo "FATAL: Missing \${LCCC_NPZ}"; exit 1; }

echo "=== [TOY-TINY STEP 2/4] Training yanwai-v13-toy-tiny (6L minirbt-h288, fv=13, 6ep bs=64, 3-Family God-Ensemble) ==="
python3 -u scripts/train_gemini_v1.py \
  --base data/minirbt-h288 \
  --out checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --feature-version 13 \
  --toy-hybrid-nc \
  --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 \
  --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight 0.25 --surf-inv-weight 0.20 \
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.998 --eval-half-epoch \
  --contrastive-repeats 16 --event-repeats 18 \
  --kd-cache-dir /tmp/kd_cache_v13 \
  --teachers v12_teachers_in/yanwai-v10-lite v12_teachers_in/yanwai-v12-lite-c2 \
  --teacher-weights 0.35 0.25 \
  --v13-external-kd-npz "\${EMB_TRAIN_NPZ}" \
  --v13-external-kd-weights 0.40 \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --v13-unlabeled-kd-jsonl "\${LCCC_JSONL}" \
  --v13-unlabeled-kd-npz "\${LCCC_NPZ}" \
  --v13-unlabeled-kd-weight 0.30 --v13-unlabeled-every 2 \
  --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl \
  --v13-extra-repeats 2 \
  --homo-consist 0.25 --py-aux-weight 0.34 \
  --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr 8.5e-5 --head-lr-mult 4.5 \
  --batch-size 64 --grad-accum 1 --epochs 6 --seed 42

echo "=== [TOY-TINY STEP 3/4] SmoothQuant INT8 ONNX Export + Strict <= 18.00 MiB Guard ==="
python3 -u scripts/export_onnx_int8.py \
  --model checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --out onnx_v13_exp/yanwai-v13-toy-tiny \
  --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13-toy-tiny/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= 18.00 MiB)'); sys.exit(0 if mb <= 18.0 else 1)"
cp onnx_v13_exp/yanwai-v13-toy-tiny/onnx_benchmark.json reports/v13_exp/toy_tiny/yanwai-v13-toy-tiny_onnx.json

echo "=== [TOY-TINY STEP 4/4] Full 7-Suite Audit ==="
python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --name yanwai-v13-toy-tiny \
  --baseline tiny --batch-size 128
cp reports/v13_exp/yanwai-v13-toy-tiny_* reports/v13_exp/toy_tiny/

echo "=== TOY-TINY GOD-EDITION COMPLETE ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --v13 --data-profile full \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --hf-backbone qwen3-emb-4b --hf-backbone minirbt-h288 \
  --upload-path "reports/v12_exp/cl_v2_data:cl_v2_in" \
  --upload-path "checkpoints_v13_exp/v13_qwen3_emb_4b_causal:checkpoints_v13_exp/v13_qwen3_emb_4b_causal" \
  --upload-path "checkpoints/yanwai-v10-lite:v12_teachers_in/yanwai-v10-lite" \
  --upload-path "checkpoints_v12_exp/yanwai-v12-lite-c2:v12_teachers_in/yanwai-v12-lite-c2" \
  --upload-path "reports/v13_exp/semisup_lccc_40k_mined.jsonl:reports/v13_exp/semisup_lccc_40k_mined.jsonl" \
  --upload-path "reports/v13_exp/synth_cf_antibias_clean.jsonl:reports/v13_exp/synth_cf_antibias_clean.jsonl" \
  --upload-path "reports/v13_exp/synth_cf_v2_verified.jsonl:reports/v13_exp/synth_cf_v2_verified.jsonl" \
  --bf16-upload-safetensors \
  --upload-workers 1 --chunk-mb 4 \
  --download-workers 1 --pull-chunk-mb 4 \
  --no-default-pull --pull-all \
  --pull checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --pull onnx_v13_exp/yanwai-v13-toy-tiny \
  --pull reports/v13_exp/toy_tiny \
  --session "${SESSION}" \
  --config "/tmp/colab_${SESSION}.json" \
  --wall-timeout 5400 \
  --log-file "reports/v13_exp/toy_tiny_a100.log" \
  --cmd "${REMOTE_CMD}"
