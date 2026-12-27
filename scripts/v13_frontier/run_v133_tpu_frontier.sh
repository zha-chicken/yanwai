#!/usr/bin/env bash
# Parallel TPU v5e-1 (`--keep` ALWAYS ON!) — 40K Disjoint Organic Frontier MIT LCCC Miner + Full Tri-Teacher Scorer
#
# Runs 100% in parallel with A100 `yanwai-v13.3-tiny-h288` (ZERO file/checkpoint collision!):
#   - Endpoint: tpu-v5e1-s-r-usw4a0-2k9uczmg25042 (all 3 teachers + 12M MIT LCCC already hot on VM!)
#   - Uploads `deepseek_adaptive_duel_v132.jsonl` (327 R2 turns) for QUADRUPLE 0/0 leakage gating
#   - Mines 40,000 100% DISJOINT organic dialogues (gaming/esports, 1st-person self-dep, counter-speech,
#     polite/praise covert sarcasm, hard-hot/uncert) & scores ALL 3 teachers in 2-bucket static BF16
#   - Pulls `reports/v13_exp/v133_tpu_frontier40k/` and KEEPS TPU v5e-1 ALIVE (`--keep`)!
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${TPU_ENDPOINT:-tpu-v5e1-s-r-usw4a0-2k9uczmg25042}"
SESSION="${SESSION:-v133-tpu-frontier40k}"

mkdir -p reports/v13_exp/v133_tpu_frontier40k

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

REMOTE_CMD=$(cat <<'EOF'
set -euo pipefail
python3 -c "import torch_tpu, torch; print('[TPU CHECK] torch=', torch.__version__, 'accel=', torch.accelerator.current_accelerator())"
python3 -c "import pypinyin" 2>/dev/null || uv pip install --system -q pypinyin || pip install -q pypinyin

python3 -u scripts/v13_frontier/tpu_v5e_mine_frontier_v134.py \
  --device tpu \
  --max-scan-lccc 2200000 \
  --sample-prob 0.80 \
  --target-k 40000 \
  --prior-gz reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz \
  --r1-json reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --r2-jsonl reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl \
  --lite-ckpt v12_teachers_in/yanwai-v12-lite-c2 \
  --emb-ckpt checkpoints_v13_exp/v13_qwen3_emb_4b_causal \
  --emb-base data/qwen3-emb-4b \
  --bi-ckpt checkpoints_v13_exp/v13_qwen3_4b_bi \
  --bi-base data/qwen3-4b \
  --bert-bs 256 --bert-len 128 \
  --llm-bs 32 --llm-len 160 \
  --out-dir reports/v13_exp/v133_tpu_frontier40k
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  --no-t4-fp16-shim \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --pull-all --data-profile none --skip-pip \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --upload-path reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl:reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl \
  --pull reports/v13_exp/v133_tpu_frontier40k \
  --wall-timeout 3600 \
  --log-file reports/v13_exp/v133_tpu_frontier40k/tpu_frontier40k.log \
  --cmd "${REMOTE_CMD}"
