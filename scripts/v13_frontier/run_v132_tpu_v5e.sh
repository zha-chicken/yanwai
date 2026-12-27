#!/usr/bin/env bash
# Parallel TPU v5e-1 (`torch_tpu==0.2.0`, 3.43 CU/hr) — Static-Shape BF16 600K->100K Zero-NC Metaphor-Sarcasm Miner
#
# Runs 100% in parallel with A100 `yanwai-v13.2-tiny-h288` (ZERO file/checkpoint collision!):
#   - Endpoint: tpu-v5e1-s-r-usw4a0-2k9uczmg25042 (data/ already staged!)
#   - Uploads compact FP16 teachers (`v12-lite-c2` + `v13_qwen3_emb_4b_causal`) + `deepseek_redteam_results.json`
#   - Prefetches `qwen3-emb-4b` onto TPU VM, installs `pypinyin` (~2s)
#   - Streams 600K MIT LCCC -> Triple 0/0 Leakage Gate -> Static BF16 12L Scan -> 100K 4-Bucket Frontier Pack
#     (incl. 20K #271 2nd-person metaphor-sarcasm bucket!) -> Static BF16 4B-Emb Scoring & Fusion
#   - Built-in honesty throughput guard: aborts cleanly if TPU steady rps falls below threshold!
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${TPU_ENDPOINT:-tpu-v5e1-s-r-usw4a0-2k9uczmg25042}"
SESSION="${SESSION:-v132-tpu-lccc100k}"
KEEP_TPU="${KEEP_TPU:-1}"

mkdir -p reports/v13_exp/v132_tpu_lccc100k

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

KEEP_ARGS=()
if [[ "${KEEP_TPU}" == "1" ]]; then
  KEEP_ARGS=(--keep)
fi

REMOTE_CMD=$(cat <<'EOF'
set -euo pipefail
python3 -c "import torch_tpu, torch; print('[TPU CHECK] torch=', torch.__version__, 'accel_avail=', torch.accelerator.is_available(), 'accel=', torch.accelerator.current_accelerator())"
python3 -c "import pypinyin" 2>/dev/null || uv pip install --system -q pypinyin || pip install -q pypinyin

python3 -u scripts/v13_frontier/tpu_v5e_mine_score.py \
  --device tpu \
  --max-scan-lccc 600000 \
  --sample-prob 0.45 \
  --target-k 100000 \
  --coarse-model v12_teachers_in/yanwai-v12-lite-c2 \
  --llm-ckpt checkpoints_v13_exp/v13_qwen3_emb_4b_causal \
  --llm-base data/qwen3-emb-4b \
  --redteam-json reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --bert-bs 256 --bert-len 128 \
  --llm-bs 32 --llm-len 160 \
  --min-bert-rps 400 --min-llm-rps 35 \
  --out-dir reports/v13_exp/v132_tpu_lccc100k
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  ${KEEP_ARGS[@]+"${KEEP_ARGS[@]}"} \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --no-t4-fp16-shim \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --pull-all --data-profile none --skip-pip \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --pull reports/v13_exp/v132_tpu_lccc100k \
  --wall-timeout 3600 \
  --log-file reports/v13_exp/v132_tpu_lccc100k/tpu_v5e_run.log \
  --cmd "${REMOTE_CMD}"
