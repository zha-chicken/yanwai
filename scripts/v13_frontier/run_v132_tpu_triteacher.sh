#!/usr/bin/env bash
# Parallel TPU v5e-1 (`--keep` MANDATORY!) — Upgrade lccc_v3_100k to Full Tri-Teacher
# (0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 yanwai-v12-lite-c2, 100% Apache-2.0/MIT)
set -euo pipefail

cd "$(dirname "$0")/../.."

ENDPOINT="${TPU_ENDPOINT:-tpu-v5e1-s-r-usw4a0-2k9uczmg25042}"
SESSION="${SESSION:-v132-tpu-triteacher}"

REMOTE_CMD=$(cat <<'EOF'
set -euo pipefail
python3 -u scripts/v13_frontier/tpu_v5e_add_bi_triteacher.py \
  --device tpu \
  --out-dir reports/v13_exp/v132_tpu_lccc100k \
  --lite-ckpt v12_teachers_in/yanwai-v12-lite-c2 \
  --bi-ckpt checkpoints_v13_exp/v13_qwen3_4b_bi \
  --bi-base data/qwen3-4b \
  --bert-bs 256 --bert-len 128 \
  --llm-bs 32 --llm-len 160 \
  --min-llm-rps 30
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  --no-t4-fp16-shim \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v13 --no-default-pull --pull-all --data-profile none --skip-pip \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  --pull reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz \
  --pull reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher_report.json \
  --wall-timeout 3600 \
  --log-file reports/v13_exp/v132_tpu_lccc100k/tpu_v5e_triteacher.log \
  --cmd "${REMOTE_CMD}"
