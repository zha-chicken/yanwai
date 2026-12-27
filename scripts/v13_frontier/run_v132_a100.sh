#!/usr/bin/env bash
# Yanwai v13.2-tiny-h288 — 100% Zero-NC Commercial-Clean Red-Team Cure v2 + Safe CJK Separator Norm
#
# Runs end-to-end on pre-warmed live A100 (`gpu-a100-hm-euw4a0-3m3rqklvvpszc`) with `--keep` ALWAYS ON (`保活A100`!):
#   0. Verify Quote #2 3-way PT/HF/ONNX normalization parity + staged teachers/packs
#   1. Cache Dual-4B Zero-NC teachers on base_n=120,415 (`/tmp/kd_cache_v132_0nc`, bs=96)
#   2. Mine 50,000 Fixed MIT LCCC v2 + 3-Teacher Zero-NC fusion (0.35 lite-c2 + 0.35 Emb-4B + 0.30 4B-Bi)
#   3. Train `yanwai-v13.2-tiny-h288` (100% Apache-2.0/MIT, ZERO NC data/teachers, ZERO DeepSeek outputs!)
#      - bs=128, 6ep (~11.5K steps), lr=1.1e-4, ema=0.996, contrastive_repeats=18, event_repeats=20
#      - --cal-cold-dev-fpr 0.046 + aligned event surface floor (>= 0.62)
#      - 4 certified 0/0 commercial packs:
#          synth_cf_antibias_clean.jsonl + synth_cf_v2_verified.jsonl + zero_nc_parity_pack.jsonl
#          + redteam_invariance_pack_v2.jsonl (1:1 symmetric 🙂/🐶, short_cloaked_pos, 40% event, benign slashes, idioms)
#   4. Export SmoothQuant INT8 ONNX (<= 18.00 MiB strict guard!)
#   5. Full 7-Suite Audit + 20-Probe Playtest + 28,972 Fuzzing + Locked 143-Case DeepSeek Red-Team (+17 Live Probes)
#   6. Pull ONLY checkpoints_v13_exp/yanwai-v13.2-tiny-h288, onnx_v13_exp/yanwai-v13.2-tiny-h288, reports/v13_exp/v132_audit
#      and KEEP A100 ALIVE (`--keep`)!
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-euw4a0-3m3rqklvvpszc}"
SESSION="${SESSION:-v132-zero-nc-cure}"
LCCC_MAX_SCAN="${LCCC_MAX_SCAN:-450000}"
LCCC_TARGET_K="${LCCC_TARGET_K:-50000}"
CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR:-0.046}"

mkdir -p reports/v13_exp/v132_audit

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp/v132_audit reports/v13_exp/redteam_audit \
         /tmp/kd_cache_v132_0nc /tmp/kd_cache_v132_lccc50k

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)
OUT_REP="reports/v13_exp/v132_audit"

echo "=== [PREFLIGHT] Verifying Quote #2 normalization parity & staged files on A100 ==="
for p in "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "checkpoints_v13_exp/yanwai-v13-toy-tiny" \
         "data/minirbt-h288" "data/qwen3-emb-4b" "data/qwen3-4b" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "reports/v13_exp/redteam_invariance_pack_v2.jsonl" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done
python3 -u scripts/v13_frontier/test_normalize_parity.py
echo "  ALL preflight checks PASSED! LITE_C2_DIR=\${LITE_C2_DIR}"

echo "================================================================================"
echo "=== [STEP 1/5] Caching Dual-4B Zero-NC Teachers on base_n=120,415 ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
if [[ -z "\${EMB_0NC_NPZ}" || -z "\${BI_0NC_NPZ}" ]]; then
  python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
    --cold-clean-v2 cl_v2_in \
    --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
    --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
    --lccc-max-n 100 \
    --emb-ckpt "\${EMB_DIR}" \
    --emb-base data/qwen3-emb-4b \
    --bi-ckpt "\${BI_DIR}" \
    --bi-base data/qwen3-4b \
    --cache-dir /tmp/kd_cache_v132_0nc \
    --lccc-fused-out /tmp/kd_cache_v132_0nc/_dummy_lccc100.npz \
    --batch-size 96
  EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_emb_4b_causal_train_*.npz | head -n 1)
  BI_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_4b_bi_train_*.npz | head -n 1)
else
  echo "  [CACHE HIT] Reusing existing Dual-4B 0-NC train caches!"
fi
echo "  EMB_0NC_NPZ=\${EMB_0NC_NPZ}"
echo "  BI_0NC_NPZ=\${BI_0NC_NPZ}"

echo "================================================================================"
echo "=== [STEP 2/5] Mining Fixed MIT LCCC v2 (${LCCC_TARGET_K}) + 3T Zero-NC Fusion ==="
echo "================================================================================"
LCCC_V2_JSONL="/tmp/kd_cache_v132_lccc50k/semisup_v13_mined.jsonl"
LCCC_V2_FUSED="/tmp/kd_cache_v132_lccc50k/lccc_v2_50k_3t_fused.npz"
if [[ ! -f "\${LCCC_V2_FUSED}" || ! -f "\${LCCC_V2_JSONL}" ]]; then
  python3 -u scripts/v13_frontier/kd_semisup_mine.py \
    --sources lccc swsr_weibo \
    --max-scan-lccc ${LCCC_MAX_SCAN} --sample-prob 0.45 \
    --hot-thresh 0.35 --uncert-low 0.12 --target-k ${LCCC_TARGET_K} \
    --coarse-model "\${LITE_C2_DIR}" \
    --teachers "\${LITE_C2_DIR}" "\${EMB_DIR}" "\${BI_DIR}" \
    --batch-size 256 \
    --out-dir /tmp/kd_cache_v132_lccc50k

  LCCC_LITE_NPZ=\$(ls /tmp/kd_cache_v132_lccc50k/teacher_npz/yanwai-v12-lite-c2_*.npz | head -n 1)
  LCCC_EMB_NPZ=\$(ls /tmp/kd_cache_v132_lccc50k/teacher_npz/v13_qwen3_emb_4b_causal_*.npz | head -n 1)
  LCCC_BI_NPZ=\$(ls /tmp/kd_cache_v132_lccc50k/teacher_npz/v13_qwen3_4b_bi_*.npz | head -n 1)
  python3 -u scripts/v13_frontier/kd_fuse_cache.py \
    --inputs "\${LCCC_LITE_NPZ}" "\${LCCC_EMB_NPZ}" "\${LCCC_BI_NPZ}" \
    --weights 0.35 0.35 0.30 \
    --mode logit_zscore \
    --out "\${LCCC_V2_FUSED}" | tee "\${OUT_REP}/lccc_v2_50k_fusion.txt"
else
  echo "  [CACHE HIT] Reusing existing Fixed LCCC v2 50K 3T fused cache!"
fi
cp /tmp/kd_cache_v132_lccc50k/semisup_v13_audit.json "\${OUT_REP}/lccc_v2_50k_audit.json"

echo "================================================================================"
echo "=== [STEP 3/5] Training yanwai-v13.2-tiny-h288 (100% Zero-NC, bs=128, 6ep) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base data/minirbt-h288 \
  --feature-version 13 \
  --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 \
  --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight 0.25 --surf-inv-weight 0.20 \
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.996 --eval-half-epoch \
  --contrastive-repeats 18 --event-repeats 20 \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --homo-consist 0.25 --py-aux-weight 0.34 \
  --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr 1.1e-4 --head-lr-mult 4.5 \
  --batch-size 128 --grad-accum 1 --epochs 6 --seed 42 \
  --out checkpoints_v13_exp/yanwai-v13.2-tiny-h288 \
  --no-nc-corpora \
  --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} \
  --kd-cache-dir /tmp/kd_cache_v132_0nc \
  --teachers "\${LITE_C2_DIR}" --teacher-weights 0.35 \
  --v13-external-kd-npz "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}" \
  --v13-external-kd-weights 0.35 0.30 \
  --v13-extra-jsonl \
      reports/v13_exp/synth_cf_antibias_clean.jsonl \
      reports/v13_exp/synth_cf_v2_verified.jsonl \
      reports/v13_exp/zero_nc_parity_pack.jsonl \
      reports/v13_exp/redteam_invariance_pack_v2.jsonl \
  --v13-extra-repeats 1 \
  --v13-unlabeled-kd-jsonl "\${LCCC_V2_JSONL}" \
  --v13-unlabeled-kd-npz "\${LCCC_V2_FUSED}" \
  --v13-unlabeled-kd-weight 0.22 --v13-unlabeled-every 2

echo "================================================================================"
echo "=== [STEP 4/5] SmoothQuant INT8 ONNX Export (<= 18.00 MiB) + 7-Suite Audit ==="
echo "================================================================================"
CKPT="checkpoints_v13_exp/yanwai-v13.2-tiny-h288"
cp "\${CKPT}/metadata.json" "\${OUT_REP}/yanwai-v13.2-tiny-h288_metadata.json"

python3 -u scripts/export_onnx_int8.py \
  --model "\${CKPT}" \
  --out onnx_v13_exp/yanwai-v13.2-tiny-h288 \
  --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13.2-tiny-h288/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= 18.00 MiB)'); sys.exit(0 if mb <= 18.0 else 1)"
cp onnx_v13_exp/yanwai-v13.2-tiny-h288/onnx_benchmark.json "\${OUT_REP}/yanwai-v13.2-tiny-h288_onnx.json"

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model "\${CKPT}" \
  --name yanwai-v13.2-tiny-h288 \
  --baseline tiny --batch-size 256
cp reports/v13_exp/yanwai-v13.2-tiny-h288_metrics.json "\${OUT_REP}/"
cp reports/v13_exp/yanwai-v13.2-tiny-h288_audit.txt "\${OUT_REP}/"

python3 -u scripts/v13_frontier/run_playtest_probes.py \
  --model "\${CKPT}" \
  --out-json "\${OUT_REP}/yanwai-v13.2-tiny-h288_playtest.json"

echo "================================================================================"
echo "=== [STEP 5/5] Full Fuzzing (28,972) & Locked 143-Case DeepSeek Red-Team ==="
echo "================================================================================"
python3 -u scripts/v13_frontier/fuzz_blindspots.py \
  --commercial-ckpt "\${CKPT}" \
  --toy-ckpt checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --skip-oracle --batch-size 512 \
  --out-dir reports/v13_exp/v132_audit/fuzz_after

python3 -u scripts/v13_frontier/eval_redteam_bank.py \
  --model "\${CKPT}" \
  --name yanwai-v13.2-tiny-h288 \
  --bank reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --out-md "\${OUT_REP}/v132_redteam_compare.md" \
  --out-json "\${OUT_REP}/v132_redteam_compare.json"

ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [ALL DONE] yanwai-v13.2-tiny-h288 finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --upload-path reports/v13_exp/redteam_invariance_pack_v2.jsonl:reports/v13_exp/redteam_invariance_pack_v2.jsonl \
  --pull checkpoints_v13_exp/yanwai-v13.2-tiny-h288 \
  --pull onnx_v13_exp/yanwai-v13.2-tiny-h288 \
  --pull reports/v13_exp/v132_audit \
  --wall-timeout 7200 \
  --log-file reports/v13_exp/v132_audit/a100_v132_run.log \
  --cmd "${REMOTE_CMD}"
