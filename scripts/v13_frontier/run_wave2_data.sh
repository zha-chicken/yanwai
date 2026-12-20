#!/usr/bin/env bash
# Wave 2 — Track 3A (Prompt-v2 Role-Pure Counterfactuals) + Track 3B (40K MIT LCCC Semi-Sup KD)
# Runs on hot pre-warmed A100-80GB in ~18-20 min, keeping fused 40K LCCC KD cache hot in
# /tmp/kd_cache_v13/lccc_40k_llm_fused.npz and pulling compact certified JSONLs + audit reports locally.
set -euo pipefail

cd "$(dirname "$0")/../.."

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-euw4a0-2jyj0x62dr1oh}"
SESSION="${SESSION:-v13-wave2-data}"
TARGET_CF="${TARGET_CF:-4500}"
WALL_CF_MIN="${WALL_CF_MIN:-7.5}"
MAX_SCAN_LCCC="${MAX_SCAN_LCCC:-200000}"
TARGET_LCCC="${TARGET_LCCC:-40000}"

mkdir -p reports/v13_exp

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p reports/v13_exp /tmp/v13_cf_v2_work /tmp/kd_cache_v13/semisup_lccc_40k /tmp/kd_cache_v13/cf_v2_scores

echo "=== [WAVE 2 STEP 1/4] Prompt-v2 Qwen3-8B Role-Pure Counterfactual Synthesis (~7m) ==="
rm -rf /tmp/v13_cf_v2_work/*
python3 -u scripts/v13_frontier/synth_llm_counterfactuals.py \
  --model data/qwen3-8b \
  --target-rows ${TARGET_CF} \
  --batch-size 64 \
  --max-new-tokens 850 \
  --wall-minutes ${WALL_CF_MIN} \
  --out-dir /tmp/v13_cf_v2_work
cp /tmp/v13_cf_v2_work/synth_v13_clean.jsonl reports/v13_exp/synth_cf_v2_qwen3_8b.jsonl
python3 -u scripts/v13_frontier/verify_v13_data.py \
  --input reports/v13_exp/synth_cf_v2_qwen3_8b.jsonl \
  --report-out reports/v13_exp/synth_cf_v2_qwen3_8b_audit.json

echo "=== [WAVE 2 STEP 2/4] Track 3B MIT thu-coai/lccc 40K Active Stratified Mining (~2.5m) ==="
python3 -u scripts/v13_frontier/kd_semisup_mine.py \
  --sources lccc swsr_weibo \
  --max-scan-lccc ${MAX_SCAN_LCCC} \
  --target-k ${TARGET_LCCC} \
  --hot-thresh 0.22 \
  --coarse-model checkpoints_v12_exp/yanwai-v12-lite-c2 \
  --batch-size 512 \
  --out-dir /tmp/kd_cache_v13/semisup_lccc_40k
cp /tmp/kd_cache_v13/semisup_lccc_40k/semisup_v13_mined.jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl
cp /tmp/kd_cache_v13/semisup_lccc_40k/semisup_v13_audit.json reports/v13_exp/semisup_lccc_40k_audit.json
python3 -u scripts/v13_frontier/verify_v13_data.py \
  --input reports/v13_exp/semisup_lccc_40k_mined.jsonl

echo "=== [WAVE 2 STEP 3/4] Dual 4B-LLM Super-Teacher Soft-Labeling of 40K MIT LCCC (~8-10m) ==="
python3 -u scripts/v13_frontier/kd_semisup_mine.py \
  --score-only /tmp/kd_cache_v13/semisup_lccc_40k/semisup_v13_mined.jsonl \
  --teachers checkpoints_v13_exp/v13_qwen3_emb_4b_causal checkpoints_v13_exp/v13_qwen3_4b_bi \
  --batch-size 128 \
  --out-dir /tmp/kd_cache_v13/semisup_lccc_40k

EMB_NPZ=\$(ls /tmp/kd_cache_v13/semisup_lccc_40k/teacher_npz/v13_qwen3_emb_4b_causal_*.npz | head -n 1)
BI_NPZ=\$(ls /tmp/kd_cache_v13/semisup_lccc_40k/teacher_npz/v13_qwen3_4b_bi_*.npz | head -n 1)
python3 -u scripts/v13_frontier/kd_fuse_cache.py \
  --inputs "\$EMB_NPZ" "\$BI_NPZ" \
  --weights 0.60 0.40 \
  --mode logit_zscore \
  --out /tmp/kd_cache_v13/lccc_40k_llm_fused.npz \
  --report-out reports/v13_exp/lccc_40k_fusion_report.json

echo "=== [WAVE 2 STEP 4/4] Cross-Family Verification of Prompt-v2 Counterfactuals (~1.5m) ==="
python3 -u scripts/v13_frontier/kd_semisup_mine.py \
  --score-only reports/v13_exp/synth_cf_v2_qwen3_8b.jsonl \
  --teachers checkpoints_v13_exp/v13_qwen3_emb_4b_causal checkpoints_v12_exp/yanwai-v12-lite-c2 \
  --batch-size 64 \
  --out-dir /tmp/kd_cache_v13/cf_v2_scores
CF_LLM_NPZ=\$(ls /tmp/kd_cache_v13/cf_v2_scores/teacher_npz/v13_qwen3_emb_4b_causal_*.npz | head -n 1)
CF_BERT_NPZ=\$(ls /tmp/kd_cache_v13/cf_v2_scores/teacher_npz/yanwai-v12-lite-c2_*.npz | head -n 1)
python3 -u scripts/v13_frontier/kd_fuse_cache.py \
  --filter-cf-jsonl reports/v13_exp/synth_cf_v2_qwen3_8b.jsonl \
  --primary-llm-npz "\$CF_LLM_NPZ" \
  --bert-ref-npz "\$CF_BERT_NPZ" \
  --cf-out-jsonl reports/v13_exp/synth_cf_v2_verified.jsonl \
  --report-out reports/v13_exp/synth_cf_v2_verify_report.json
python3 -u scripts/v13_frontier/verify_v13_data.py \
  --input reports/v13_exp/synth_cf_v2_verified.jsonl

ls -lh /tmp/kd_cache_v13/lccc_40k_llm_fused.npz reports/v13_exp/synth_cf_v2_*.jsonl reports/v13_exp/semisup_lccc_40k_*.jsonl
echo "=== WAVE 2 COMPLETE ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep --v13 --data-profile none --skip-pip \
  --no-default-pull --pull reports/v13_exp \
  --download-workers 1 --pull-chunk-mb 4 \
  --upload-path checkpoints_v12_exp/yanwai-v12-lite-c2 --bf16-upload-safetensors \
  --session "${SESSION}" \
  --wall-timeout 2400 \
  --log-file reports/v13_exp/wave2_data_engine.log \
  --cmd "${REMOTE_CMD}"
