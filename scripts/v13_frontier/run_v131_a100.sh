#!/usr/bin/env bash
# Yanwai v13.1-tiny-h288 — 100% Zero-NC Commercial-Clean Red-Team Cure & Full Parity Run
#
# Runs end-to-end on already-warm A100 (`gpu-a100-s-usc1c0-34ix828mgi4wb`) and AUTO-STOPS VM on exit (`KEEP_VM=0`):
#   1. Prefetch missing bases (`qwen3-4b`, `minirbt-h288`) & stage full data + `v13_qwen3_4b_bi` + `v12-lite-c2` + packs
#   2. Cache Dual-4B Zero-NC teachers on base_n=120,415 (`/tmp/kd_cache_v131_0nc`)
#   3. Mine 50,000 Fixed MIT LCCC v2 (2.5x last night's 20K!) + 3-Teacher Zero-NC fusion (0.35 Emb + 0.30 Bi + 0.35 lite-c2)
#   4. Train `yanwai-v13.1-tiny-h288` (bs=128, 6ep ~11K steps, lr=1.1e-4, ema=0.996, --cal-cold-dev-fpr 0.042, 0% NC!)
#      with ALL 4 certified 0/0 commercial packs:
#        - synth_cf_antibias_clean.jsonl (1,016)
#        - synth_cf_v2_verified.jsonl (3,716)
#        - zero_nc_parity_pack.jsonl (13,689)
#        - redteam_invariance_pack.jsonl (9,039 — laugh/polite/tilde/sep/🙂/🐶/👍/🙏/。)
#   5. Export SmoothQuant INT8 ONNX (<= 18.00 MiB guard)
#   6. Run Full 7-Suite Audit + Playtest Probes + Re-run 28,972 Fuzzing + Locked 143-case DeepSeek Red-Team Comparison
#   7. Pull all artifacts cleanly & AUTO-STOP A100 (Active assignments: 0)!
set -euo pipefail

cd "$(dirname "$0")/../.."

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-s-usc1c0-34ix828mgi4wb}"
SESSION="${SESSION:-v131-zero-nc-cure}"
LCCC_MAX_SCAN="${LCCC_MAX_SCAN:-450000}"
LCCC_TARGET_K="${LCCC_TARGET_K:-50000}"
CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR:-0.042}"

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp/v131_audit reports/v13_exp/redteam_audit \
         /tmp/kd_cache_v131_0nc /tmp/kd_cache_v131_lccc50k

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR="v12_teachers_in/yanwai-v12-lite-c2"
OUT_REP="reports/v13_exp/v131_audit"

echo "=== [PREFLIGHT] Checking staged files on A100 ==="
for p in "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "data/minirbt-h288" "data/qwen3-emb-4b" "data/qwen3-4b" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "reports/v13_exp/redteam_invariance_pack.jsonl" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done
echo "  ALL preflight checks PASSED!"

echo "================================================================================"
echo "=== [STEP 1/5] Caching Dual-4B Zero-NC Teachers on base_n=120,415 ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v131_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v131_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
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
    --cache-dir /tmp/kd_cache_v131_0nc \
    --lccc-fused-out /tmp/kd_cache_v131_0nc/_dummy_lccc100.npz \
    --batch-size 64
  EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v131_0nc/v13_qwen3_emb_4b_causal_train_*.npz | head -n 1)
  BI_0NC_NPZ=\$(ls /tmp/kd_cache_v131_0nc/v13_qwen3_4b_bi_train_*.npz | head -n 1)
fi
echo "  EMB_0NC_NPZ=\${EMB_0NC_NPZ}"
echo "  BI_0NC_NPZ=\${BI_0NC_NPZ}"

echo "================================================================================"
echo "=== [STEP 2/5] Mining Fixed MIT LCCC v2 (${LCCC_TARGET_K}) + 3T Zero-NC Fusion ==="
echo "================================================================================"
LCCC_V2_JSONL="/tmp/kd_cache_v131_lccc50k/semisup_v13_mined.jsonl"
LCCC_V2_FUSED="/tmp/kd_cache_v131_lccc50k/lccc_v2_50k_3t_fused.npz"
if [[ ! -f "\${LCCC_V2_FUSED}" || ! -f "\${LCCC_V2_JSONL}" ]]; then
  python3 -u scripts/v13_frontier/kd_semisup_mine.py \
    --sources lccc swsr_weibo \
    --max-scan-lccc ${LCCC_MAX_SCAN} --sample-prob 0.45 \
    --hot-thresh 0.35 --uncert-low 0.12 --target-k ${LCCC_TARGET_K} \
    --coarse-model "\${LITE_C2_DIR}" \
    --teachers "\${LITE_C2_DIR}" "\${EMB_DIR}" "\${BI_DIR}" \
    --batch-size 64 \
    --out-dir /tmp/kd_cache_v131_lccc50k

  LCCC_LITE_NPZ=\$(ls /tmp/kd_cache_v131_lccc50k/teacher_npz/yanwai-v12-lite-c2_*.npz | head -n 1)
  LCCC_EMB_NPZ=\$(ls /tmp/kd_cache_v131_lccc50k/teacher_npz/v13_qwen3_emb_4b_causal_*.npz | head -n 1)
  LCCC_BI_NPZ=\$(ls /tmp/kd_cache_v131_lccc50k/teacher_npz/v13_qwen3_4b_bi_*.npz | head -n 1)
  python3 -u scripts/v13_frontier/kd_fuse_cache.py \
    --inputs "\${LCCC_LITE_NPZ}" "\${LCCC_EMB_NPZ}" "\${LCCC_BI_NPZ}" \
    --weights 0.35 0.35 0.30 \
    --mode logit_zscore \
    --out "\${LCCC_V2_FUSED}" | tee "\${OUT_REP}/lccc_v2_50k_fusion.txt"
fi
cp /tmp/kd_cache_v131_lccc50k/semisup_v13_audit.json "\${OUT_REP}/lccc_v2_50k_audit.json"

echo "================================================================================"
echo "=== [STEP 3/5] Training yanwai-v13.1-tiny-h288 (100% Zero-NC, bs=128, 6ep) ==="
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
  --contrastive-repeats 16 --event-repeats 18 \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --homo-consist 0.25 --py-aux-weight 0.34 \
  --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr 1.1e-4 --head-lr-mult 4.5 \
  --batch-size 128 --grad-accum 1 --epochs 6 --seed 42 \
  --out checkpoints_v13_exp/yanwai-v13.1-tiny-h288 \
  --no-nc-corpora \
  --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} \
  --kd-cache-dir /tmp/kd_cache_v131_0nc \
  --teachers "\${LITE_C2_DIR}" --teacher-weights 0.35 \
  --v13-external-kd-npz "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}" \
  --v13-external-kd-weights 0.35 0.30 \
  --v13-extra-jsonl \
      reports/v13_exp/synth_cf_antibias_clean.jsonl \
      reports/v13_exp/synth_cf_v2_verified.jsonl \
      reports/v13_exp/zero_nc_parity_pack.jsonl \
      reports/v13_exp/redteam_invariance_pack.jsonl \
  --v13-extra-repeats 1 \
  --v13-unlabeled-kd-jsonl "\${LCCC_V2_JSONL}" \
  --v13-unlabeled-kd-npz "\${LCCC_V2_FUSED}" \
  --v13-unlabeled-kd-weight 0.22 --v13-unlabeled-every 2

echo "================================================================================"
echo "=== [STEP 4/5] SmoothQuant INT8 ONNX Export (<= 18.00 MiB) + 7-Suite Audit ==="
echo "================================================================================"
CKPT="checkpoints_v13_exp/yanwai-v13.1-tiny-h288"
cp "\${CKPT}/metadata.json" "\${OUT_REP}/yanwai-v13.1-tiny-h288_metadata.json"

python3 -u scripts/export_onnx_int8.py \
  --model "\${CKPT}" \
  --out onnx_v13_exp/yanwai-v13.1-tiny-h288 \
  --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13.1-tiny-h288/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= 18.00 MiB)'); sys.exit(0 if mb <= 18.0 else 1)"
cp onnx_v13_exp/yanwai-v13.1-tiny-h288/onnx_benchmark.json "\${OUT_REP}/yanwai-v13.1-tiny-h288_onnx.json"

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model "\${CKPT}" \
  --name yanwai-v13.1-tiny-h288 \
  --baseline tiny --batch-size 256
cp reports/v13_exp/yanwai-v13.1-tiny-h288_metrics.json "\${OUT_REP}/"
cp reports/v13_exp/yanwai-v13.1-tiny-h288_audit.txt "\${OUT_REP}/"

python3 -u scripts/v13_frontier/run_playtest_probes.py \
  --model "\${CKPT}" \
  --out-json "\${OUT_REP}/yanwai-v13.1-tiny-h288_playtest.json"

echo "================================================================================"
echo "=== [STEP 5/5] Before -> After Fuzzing (28,972) & Locked 143-Case Red-Team ==="
echo "================================================================================"
python3 -u scripts/v13_frontier/fuzz_blindspots.py \
  --commercial-ckpt "\${CKPT}" \
  --toy-ckpt checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --skip-oracle --batch-size 512 \
  --out-dir reports/v13_exp/v131_audit/fuzz_after

python3 -u scripts/v13_frontier/eval_redteam_bank.py \
  --model "\${CKPT}" \
  --name yanwai-v13.1-tiny-h288 \
  --bank reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --out-md "\${OUT_REP}/v131_redteam_compare.md" \
  --out-json "\${OUT_REP}/v131_redteam_compare.json"

ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [ALL DONE] yanwai-v13.1-tiny-h288 finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --data-profile full --skip-pip \
  --bf16-upload-safetensors --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --hf-backbone qwen3-4b \
  --hf-backbone minirbt-h288 \
  --upload-path reports/v12_exp/cl_v2_data:cl_v2_in \
  --upload-path checkpoints_v13_exp/v13_qwen3_4b_bi:checkpoints_v13_exp/v13_qwen3_4b_bi \
  --upload-path checkpoints_v12_exp/yanwai-v12-lite-c2:v12_teachers_in/yanwai-v12-lite-c2 \
  --upload-path reports/v13_exp/synth_cf_antibias_clean.jsonl:reports/v13_exp/synth_cf_antibias_clean.jsonl \
  --upload-path reports/v13_exp/synth_cf_v2_verified.jsonl:reports/v13_exp/synth_cf_v2_verified.jsonl \
  --upload-path reports/v13_exp/zero_nc_parity_pack.jsonl:reports/v13_exp/zero_nc_parity_pack.jsonl \
  --upload-path reports/v13_exp/redteam_invariance_pack.jsonl:reports/v13_exp/redteam_invariance_pack.jsonl \
  --upload-path reports/v13_exp/semisup_lccc_40k_mined.jsonl:reports/v13_exp/semisup_lccc_40k_mined.jsonl \
  --upload-path reports/v13_exp/redteam_audit/deepseek_redteam_results.json:reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --pull checkpoints_v13_exp/yanwai-v13.1-tiny-h288:checkpoints_v13_exp/yanwai-v13.1-tiny-h288 \
  --pull onnx_v13_exp/yanwai-v13.1-tiny-h288:onnx_v13_exp/yanwai-v13.1-tiny-h288 \
  --pull reports/v13_exp/v131_audit:reports/v13_exp/v131_audit \
  --wall-timeout 7200 \
  --log-file reports/v13_exp/a100_v131_run.log \
  --cmd "${REMOTE_CMD}"
