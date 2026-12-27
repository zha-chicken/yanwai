#!/usr/bin/env bash
# Yanwai v13.3-tiny-h288 — 100% Zero-NC Commercial-Clean + TPU 100K Tri-Teacher LCCC v3 + Red-Team Cure v3
#
# Runs end-to-end on pre-warmed live A100 (`gpu-a100-hm-euw4a0-3m3rqklvvpszc`) with `--keep` ALWAYS ON (`保活A100`!):
#   0. Verify Quote #2 3-way PT/HF/ONNX normalization parity + staged teachers/packs + decompress TPU 100K LCCC v3
#   1. Reuse cached Dual-4B Zero-NC teachers on base_n=120,415 (`/tmp/kd_cache_v132_0nc`, instant cache hit; auto-rebuilds only if absent)
#   2. Use pre-scored TPU v5e-1 100,000-row Tri-Teacher MIT LCCC v3 super-pack (`0.40 Emb + 0.40 Bi + 0.20 lite-c2`, ZERO A100 re-scoring!)
#   3. Train `yanwai-v13.3-tiny-h288` (100% Apache-2.0/MIT, ZERO NC data/teachers, ZERO DeepSeek outputs!)
#      - bs=128, 6ep (~12K steps), lr=1.1e-4, ema=0.996, contrastive_repeats=18, event_repeats=20
#      - --cal-cold-dev-fpr 0.045 + aligned event surface floor (>= 0.62)
#      - 4 certified 0/0 commercial packs:
#          synth_cf_antibias_clean.jsonl + synth_cf_v2_verified.jsonl + zero_nc_parity_pack.jsonl
#          + redteam_invariance_pack_v3.jsonl (full emoji/opener 1:1 symmetry, praise-tail resistance,
#            counter-speech & self-dep minimal pairs, gaming/esports/daily negative-event grounding)
#   4. Export SmoothQuant INT8 ONNX (<= 18.00 MiB strict guard!)
#   5. Full 7-Suite Audit + 20-Probe Playtest + 28,972 Fuzzing + Locked 143-Case DeepSeek R1 Red-Team (+17 Live Probes)
#   6. Pull ONLY checkpoints_v13_exp/yanwai-v13.3-tiny-h288, onnx_v13_exp/yanwai-v13.3-tiny-h288, reports/v13_exp/v133_audit
#      and KEEP A100 ALIVE (`--keep`)!
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-euw4a0-3m3rqklvvpszc}"
SESSION="${SESSION:-v133-zero-nc-tpu100k}"
CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR:-0.045}"

mkdir -p reports/v13_exp/v133_audit

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp/v133_audit reports/v13_exp/redteam_audit \
         /tmp/kd_cache_v132_0nc /tmp/kd_cache_v133_tpu100k

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)
OUT_REP="reports/v13_exp/v133_audit"

echo "=== [PREFLIGHT] Verifying Quote #2 parity, TPU 100K Tri-Teacher pack & v3 invariance pack ==="
for p in "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "checkpoints_v13_exp/yanwai-v13-toy-tiny" \
         "data/minirbt-h288" "data/qwen3-emb-4b" "data/qwen3-4b" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "reports/v13_exp/redteam_invariance_pack_v3.jsonl" \
         "reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz" \
         "reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done
python3 -u scripts/v13_frontier/test_normalize_parity.py

LCCC_V3_JSONL="/tmp/kd_cache_v133_tpu100k/lccc_v3_100k_mined.jsonl"
LCCC_V3_NPZ="reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz"
gzip -dc reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz > "\${LCCC_V3_JSONL}"
python3 -c "
from pathlib import Path
from scripts.v13_frontier.v13_data_bridge import load_v13_semisup_pack
rows, kd = load_v13_semisup_pack(Path('\${LCCC_V3_JSONL}'), Path('\${LCCC_V3_NPZ}'))
print(f'  [TPU 100K PACK VERIFIED] N={len(rows):,} mean_agree_w={float(kd[\"agree_w\"].mean()):.4f}')
"
echo "  ALL preflight checks PASSED! LITE_C2_DIR=\${LITE_C2_DIR}"

echo "================================================================================"
echo "=== [STEP 1/4] Dual-4B Zero-NC Base Train Caches (base_n=120,415) ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v132_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
if [[ -z "\${EMB_0NC_NPZ}" || -z "\${BI_0NC_NPZ}" ]]; then
  python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
    --cold-clean-v2 cl_v2_in \
    --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
    --lccc-jsonl "\${LCCC_V3_JSONL}" \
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
  echo "  [INSTANT CACHE HIT] Reusing live A100 Dual-4B 0-NC base train caches!"
fi
echo "  EMB_0NC_NPZ=\${EMB_0NC_NPZ}"
echo "  BI_0NC_NPZ=\${BI_0NC_NPZ}"

echo "================================================================================"
echo "=== [STEP 2/4] Training yanwai-v13.3-tiny-h288 (100% Zero-NC + TPU 100K Tri-Teacher + v3 Pack) ==="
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
  --out checkpoints_v13_exp/yanwai-v13.3-tiny-h288 \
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
      reports/v13_exp/redteam_invariance_pack_v3.jsonl \
  --v13-extra-repeats 1 \
  --v13-unlabeled-kd-jsonl "\${LCCC_V3_JSONL}" \
  --v13-unlabeled-kd-npz "\${LCCC_V3_NPZ}" \
  --v13-unlabeled-kd-weight 0.22 --v13-unlabeled-every 2

echo "================================================================================"
echo "=== [STEP 3/4] SmoothQuant INT8 ONNX Export (<= 18.00 MiB) + 7-Suite Audit ==="
echo "================================================================================"
CKPT="checkpoints_v13_exp/yanwai-v13.3-tiny-h288"
cp "\${CKPT}/metadata.json" "\${OUT_REP}/yanwai-v13.3-tiny-h288_metadata.json"

python3 -u scripts/export_onnx_int8.py \
  --model "\${CKPT}" \
  --out onnx_v13_exp/yanwai-v13.3-tiny-h288 \
  --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
python3 -c "import os, sys; p='onnx_v13_exp/yanwai-v13.3-tiny-h288/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= 18.00 MiB)'); sys.exit(0 if mb <= 18.0 else 1)"
cp onnx_v13_exp/yanwai-v13.3-tiny-h288/onnx_benchmark.json "\${OUT_REP}/yanwai-v13.3-tiny-h288_onnx.json"

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model "\${CKPT}" \
  --name yanwai-v13.3-tiny-h288 \
  --baseline tiny --batch-size 256
cp reports/v13_exp/yanwai-v13.3-tiny-h288_metrics.json "\${OUT_REP}/"
cp reports/v13_exp/yanwai-v13.3-tiny-h288_audit.txt "\${OUT_REP}/"

python3 -u scripts/v13_frontier/run_playtest_probes.py \
  --model "\${CKPT}" \
  --out-json "\${OUT_REP}/yanwai-v13.3-tiny-h288_playtest.json"

echo "================================================================================"
echo "=== [STEP 4/4] Full Fuzzing (28,972) & Locked 143-Case DeepSeek R1 Red-Team ==="
echo "================================================================================"
python3 -u scripts/v13_frontier/fuzz_blindspots.py \
  --commercial-ckpt "\${CKPT}" \
  --toy-ckpt checkpoints_v13_exp/yanwai-v13-toy-tiny \
  --skip-oracle --batch-size 512 \
  --out-dir reports/v13_exp/v133_audit/fuzz_after

python3 -u scripts/v13_frontier/eval_redteam_bank.py \
  --model "\${CKPT}" \
  --name yanwai-v13.3-tiny-h288 \
  --bank reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --out-md "\${OUT_REP}/v133_redteam_compare.md" \
  --out-json "\${OUT_REP}/v133_redteam_compare.json"

ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [ALL DONE] yanwai-v13.3-tiny-h288 finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --upload-path reports/v13_exp/redteam_invariance_pack_v3.jsonl:reports/v13_exp/redteam_invariance_pack_v3.jsonl \
  --upload-path reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz:reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz \
  --upload-path reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz:reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz \
  --pull checkpoints_v13_exp/yanwai-v13.3-tiny-h288 \
  --pull onnx_v13_exp/yanwai-v13.3-tiny-h288 \
  --pull reports/v13_exp/v133_audit \
  --wall-timeout 7200 \
  --log-file reports/v13_exp/v133_audit/a100_v133_run.log \
  --cmd "${REMOTE_CMD}"
