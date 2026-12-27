#!/usr/bin/env bash
# Yanwai NextGen (`yanwai-nextgen-*`, v15) — Unified 80GB A100 QAT-INT4 + CalGuard + LLaMA-Pro Runner
#
# Strict Isolation: outputs ONLY to checkpoints_v15_exp/, onnx_v15_exp/, reports/v15_nextgen/
# via runner.py --v15 --keep (100% Apache-2.0/MIT, ZERO NC, ZERO DeepSeek training text,
# ZERO modifications to v11..v14 checkpoints or reports!).
#
# Tiers:
#   --tier watch-10m           : 12L H256 lert-small (Apache-2.0, fv=14), QAT-INT4 (10.38 MiB) + Pure-INT8 (17.39 MiB)
#   --tier watch-10m-v15       : 12L H256 lert-small (Apache-2.0, fv=15 Prop 1A warm-start from watch-10m), QAT-INT4 (~10.49 MiB) + Pure-INT8 (~17.57 MiB)
#   --tier edge-bge-v15        : 4L H512 bge-small (MIT, fv=15 Prop 1A Loop Readout), QAT-INT4 (~15.93 MiB) + CalGuard
#   --tier edge-bge5-v15       : 5L H512 bge-small +1L LLaMA-Pro (MIT, fv=15 Prop 1A), QAT-INT4 (~17.74 MiB) + CalGuard
#   --tier edge-bge-uploop-v15 : 4L->6L-equiv bge-small (MIT, fv=15 Prop 1A + Prop 2 UpLoop [L1->L2]x2 warm-start), QAT-INT4 (~15.97 MiB)
#   --tier lite-v15            : 12L H768 lert-base (Apache-2.0, fv=15 Prop 1A), SmoothQuant INT8 (~134.2 MiB) + CalGuard
#   (legacy fv=14 tiers also preserved: edge-bge-qat | edge-lert18-qat | edge-bge5-qat | lite)
set -euo pipefail

cd "$(dirname "$0")/../.."

TIER="watch-10m"
DRY_RUN=0
ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-euw4a0-5xgzhai2kvxq}"
PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
YOUTH_TRAIN_PACK="reports/v15_nextgen/youth_campus_train_pack.jsonl"
LCCC_JSONL="reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz"
LCCC_NPZ="reports/v14_exp/v14_lccc_balanced_mix.npz"
CUSTOM_BASE=""
CAL_COLD_DEV_FPR_OVERRIDE=""
EXPORT_ONNX=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --endpoint) ENDPOINT="$2"; shift 2 ;;
    --pragmatics-pack) PRAGMATICS_PACK="$2"; shift 2 ;;
    --youth-pack) YOUTH_TRAIN_PACK="$2"; shift 2 ;;
    --base) CUSTOM_BASE="$2"; shift 2 ;;
    --cal-cold-dev-fpr) CAL_COLD_DEV_FPR_OVERRIDE="$2"; shift 2 ;;
    --no-onnx) EXPORT_ONNX=0; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

QAT_START_EPOCH=6
QAT_BLOCK_SIZE=64
QAT_ACT_A8_FLAG="--qat-act-a8"
FEATURE_VERSION=14
V15_FLAGS=""
INIT_FROM_DIR=""
LLAMA_PRO_LAYERS=0
INIT_NUM_LAYERS=0
CTX_FLIP_MARGIN_WEIGHT="0.38"
CTX_FLIP_EVERY=2
CTX_FLIP_K=12
CONTRASTIVE_REPEATS=18
EVENT_REPEATS=24
V13_CTX_FLIP_REPEATS=2
PY_AUX_WEIGHT="0.40"
HOMO_CONSIST="0.30"
CAL_COLD_DEV_FPR="0.042"
AUTO_FP32_TOPK=0
EVAL_BASELINE="tiny"
EDGE_BUDGET_VARIANT=""
EDGE_BUDGET_MIB="18.00"
INT4_VARIANTS=""
PRUNE_VOCAB_FLAG="--prune-vocab 10000"

case "${TIER}" in
  watch-10m)
    MODEL_NAME="yanwai-nextgen-watch-10m"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.38"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4 int8_sq"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="11.00"
    ;;
  watch-10m-v15)
    MODEL_NAME="yanwai-nextgen-watch-10m-v15"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    INIT_FROM_DIR="checkpoints_v15_exp/yanwai-nextgen-watch-10m"
    FEATURE_VERSION=15
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=3
    LR="2.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.32"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=2; QAT_ACT_A8_FLAG="--qat-act-a8"
    V15_FLAGS="--v15-r1-sarc-weight 0.20"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4 int8_sq"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="11.00"
    ;;
  edge-bge-qat)
    MODEL_NAME="yanwai-nextgen-edge-bge-qat"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.36"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge-lert18-qat)
    MODEL_NAME="yanwai-nextgen-edge-lert18-qat"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.94"; GRAD_CKPT_FLAG=""
    LLAMA_PRO_LAYERS=18
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.38"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge-bge5-qat)
    MODEL_NAME="yanwai-nextgen-edge-bge5-qat"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.94"; GRAD_CKPT_FLAG=""
    LLAMA_PRO_LAYERS=5
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.38"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  lite)
    MODEL_NAME="yanwai-nextgen-lite"
    BASE_DIR="${CUSTOM_BASE:-data/lert-base}"
    BASE_HF_REPO="hfl/chinese-lert-base"
    HEAD_DIM=384; PY_D_MODEL=256; BS=128; GRAD_ACCUM=1; EPOCHS=5
    LR="3.2e-5"; HEAD_LR_MULT="5.5"; DROPOUT="0.18"; LLRD="0.90"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.36"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.34"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=0; QAT_ACT_A8_FLAG=""
    AUTO_FP32_TOPK=2; EVAL_BASELINE="lite"; INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    EDGE_BUDGET_VARIANT=""; EDGE_BUDGET_MIB="250.0"
    ;;
  edge-bge-v15)
    MODEL_NAME="yanwai-nextgen-edge-bge-v15"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    FEATURE_VERSION=15
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.36"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    V15_FLAGS="--v15-r1-sarc-weight 0.20"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge-bge5-v15)
    MODEL_NAME="yanwai-nextgen-edge-bge5-v15"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    FEATURE_VERSION=15
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.94"; GRAD_CKPT_FLAG=""
    LLAMA_PRO_LAYERS=5
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.38"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    V15_FLAGS="--v15-r1-sarc-weight 0.20"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge-bge-uploop-v15)
    MODEL_NAME="yanwai-nextgen-edge-bge-uploop-v15"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    INIT_FROM_DIR="checkpoints_v15_exp/yanwai-nextgen-edge-bge-v15"
    FEATURE_VERSION=15
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=3
    LR="2.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.36"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.042"
    QAT_START_EPOCH=2; QAT_ACT_A8_FLAG="--qat-act-a8"
    V15_FLAGS="--use-v15-uploop --v15-uploop-steps 2 --uploop-warm-lr-mult 0.25 --v15-r1-sarc-weight 0.20 --v15-r1-uploop-weight 0.20"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  lite-v15)
    MODEL_NAME="yanwai-nextgen-lite-v15"
    BASE_DIR="${CUSTOM_BASE:-data/lert-base}"
    BASE_HF_REPO="hfl/chinese-lert-base"
    FEATURE_VERSION=15
    HEAD_DIM=384; PY_D_MODEL=256; BS=128; GRAD_ACCUM=1; EPOCHS=5
    LR="3.2e-5"; HEAD_LR_MULT="5.5"; DROPOUT="0.18"; LLRD="0.90"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.36"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.34"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=0; QAT_ACT_A8_FLAG=""
    V15_FLAGS="--v15-r1-sarc-weight 0.20"
    AUTO_FP32_TOPK=2; EVAL_BASELINE="lite"; INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    EDGE_BUDGET_VARIANT=""; EDGE_BUDGET_MIB="250.0"
    ;;
  *)
    echo "Unsupported --tier '${TIER}' (choose: watch-10m | watch-10m-v15 | edge-bge-qat | edge-bge-v15 | edge-lert18-qat | edge-bge5-qat | edge-bge5-v15 | edge-bge-uploop-v15 | lite | lite-v15)" >&2
    exit 2
    ;;
esac

[[ -n "${CAL_COLD_DEV_FPR_OVERRIDE}" ]] && CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR_OVERRIDE}"

SESSION="nextgen-${TIER}"
OUT_CKPT="checkpoints_v15_exp/${MODEL_NAME}"
OUT_ONNX="onnx_v15_exp/${MODEL_NAME}"
OUT_AUDIT="reports/v15_nextgen/${MODEL_NAME}_audit"
mkdir -p "${OUT_AUDIT}"

UPLOAD_ARGS=()
[[ -f "hf/configuration_yanwai.py" ]] && UPLOAD_ARGS+=(--upload-path "hf/configuration_yanwai.py:hf/configuration_yanwai.py")
[[ -f "hf/modeling_yanwai.py" ]] && UPLOAD_ARGS+=(--upload-path "hf/modeling_yanwai.py:hf/modeling_yanwai.py")
[[ -f "${PRAGMATICS_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${PRAGMATICS_PACK}:${PRAGMATICS_PACK}")
[[ -f "${YOUTH_TRAIN_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${YOUTH_TRAIN_PACK}:${YOUTH_TRAIN_PACK}")
[[ -f "${LCCC_JSONL}" ]] && UPLOAD_ARGS+=(--upload-path "${LCCC_JSONL}:${LCCC_JSONL}")
[[ -f "${LCCC_NPZ}" ]] && UPLOAD_ARGS+=(--upload-path "${LCCC_NPZ}:${LCCC_NPZ}")
[[ -f "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json:reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json")
[[ -f "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json:reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json")

DRY_ARGS=()
[[ "${DRY_RUN}" == "1" ]] && DRY_ARGS=(--dry-run-bundle)

PULL_ARGS=(--pull "${OUT_CKPT}" --pull "${OUT_AUDIT}")
[[ "${EXPORT_ONNX}" == "1" ]] && PULL_ARGS+=(--pull "${OUT_ONNX}")

QAT_FLAGS=""
if [[ "${QAT_START_EPOCH}" -gt 0 ]]; then
  QAT_FLAGS="--qat-int4-start-epoch ${QAT_START_EPOCH} --qat-block-size ${QAT_BLOCK_SIZE} ${QAT_ACT_A8_FLAG}"
fi
INIT_FROM_FLAG=""
if [[ -n "${INIT_FROM_DIR}" ]]; then
  INIT_FROM_FLAG="--init-from ${INIT_FROM_DIR}"
fi
EXPAND_FLAGS=""
[[ "${LLAMA_PRO_LAYERS}" -gt 0 ]] && EXPAND_FLAGS="--llama-pro-expand-layers ${LLAMA_PRO_LAYERS}"
[[ "${INIT_NUM_LAYERS}" -gt 0 ]] && EXPAND_FLAGS="${EXPAND_FLAGS} --init-num-layers ${INIT_NUM_LAYERS}"

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v15_exp onnx_v15_exp "${OUT_AUDIT}" /tmp/kd_cache_v14_0nc /tmp/kd_cache_v14_lccc

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)

echo "=== [PREFLIGHT] Yanwai NextGen (v15) ${MODEL_NAME} (${BASE_DIR}, fv=${FEATURE_VERSION}, QAT=${QAT_START_EPOCH}, LLaMA-Pro=${LLAMA_PRO_LAYERS}, init_from=${INIT_FROM_DIR:-none}) ==="
if [[ ! -d "${BASE_DIR}" ]]; then
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_HF_REPO}', local_dir='${BASE_DIR}')"
fi
if [[ -n "${INIT_FROM_DIR}" ]]; then
  test -f "${INIT_FROM_DIR}/model.safetensors" || { echo "FATAL: Missing warm-start checkpoint ${INIT_FROM_DIR}/model.safetensors"; exit 1; }
fi

SANTA8B_NPZ="/tmp/kd_cache_v14/yanwai-santa-teacher-8b_train.npz"
SANTA14B_NPZ="/tmp/kd_cache_v14/yanwai-santa-teacher-14b_train.npz"
LCCC_NPZ_EFF="/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz"
[[ ! -f "\${LCCC_NPZ_EFF}" ]] && LCCC_NPZ_EFF="/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz"

for p in "${BASE_DIR}" "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "\${SANTA8B_NPZ}" "\${SANTA14B_NPZ}" "\${LCCC_NPZ_EFF}" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "${PRAGMATICS_PACK}" "${YOUTH_TRAIN_PACK}" "${LCCC_JSONL}" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done

python3 -u scripts/v13_frontier/test_normalize_parity.py
python3 -u scripts/v15_nextgen/test_qat_int4.py

LCCC_PLAIN="/tmp/kd_cache_v14_lccc/lccc_mix.jsonl"
gzip -dc "${LCCC_JSONL}" > "\${LCCC_PLAIN}"
python3 -c "
from pathlib import Path
from scripts.v13_frontier.v13_data_bridge import load_v13_semisup_pack
rows, kd = load_v13_semisup_pack(Path('\${LCCC_PLAIN}'), Path('\${LCCC_NPZ_EFF}'))
print(f'  [LCCC 14B MEGA-FUSED VERIFIED] N={len(rows):,} mean_agree_w={float(kd[\"agree_w\"].mean()):.4f}')
"

echo "================================================================================"
echo "=== [STEP 1/4] Base Zero-NC Teacher Caches (base_n=120,415) ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
if [[ -z "\${EMB_0NC_NPZ}" || -z "\${BI_0NC_NPZ}" ]]; then
  if [[ ! -d data/qwen3-emb-4b ]]; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-4B', local_dir='data/qwen3-emb-4b')"
  fi
  if [[ ! -d data/qwen3-4b ]]; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B', local_dir='data/qwen3-4b')"
  fi
  python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
    --cold-clean-v2 cl_v2_in \
    --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
    --lccc-jsonl "\${LCCC_PLAIN}" \
    --lccc-max-n 100 \
    --emb-ckpt "\${EMB_DIR}" \
    --emb-base data/qwen3-emb-4b \
    --bi-ckpt "\${BI_DIR}" \
    --bi-base data/qwen3-4b \
    --cache-dir /tmp/kd_cache_v14_0nc \
    --lccc-fused-out /tmp/kd_cache_v14_0nc/_dummy_lccc100.npz \
    --batch-size 128
  EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_emb_4b_causal_train_*.npz | head -n 1)
  BI_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_4b_bi_train_*.npz | head -n 1)
else
  echo "  [INSTANT CACHE HIT] Reusing live A100 Dual-4B 0-NC base train caches!"
fi

echo "  [5-TEACHER 14B MEGA-ENSEMBLE ACTIVE] 0.35 Santa-14B + 0.30 Santa-8B + 0.15 Emb4B + 0.10 Bi4B + 0.10 lite-c2!"
EXT_NPZS=("\${SANTA14B_NPZ}" "\${SANTA8B_NPZ}" "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}")
EXT_WEIGHTS=(0.35 0.30 0.15 0.10)
TEACHER_W="0.10"

echo "================================================================================"
echo "=== [STEP 2/4] Training ${MODEL_NAME} (fv=${FEATURE_VERSION} + NextGen QAT-INT4 + CalGuard) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base "${BASE_DIR}" ${INIT_FROM_FLAG} \
  --feature-version ${FEATURE_VERSION} ${V15_FLAGS} \
  --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 \
  --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight ${CTX_FLIP_MARGIN_WEIGHT} --ctx-flip-every ${CTX_FLIP_EVERY} --ctx-flip-k ${CTX_FLIP_K} --surf-inv-weight 0.20 \
  --honest-cal --cal-stability-guard --max-len 224 --bce-smooth 0.02 --ema 0.996 --eval-half-epoch \
  --contrastive-repeats ${CONTRASTIVE_REPEATS} --event-repeats ${EVENT_REPEATS} \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --homo-consist ${HOMO_CONSIST} --py-aux-weight ${PY_AUX_WEIGHT} \
  --head-dim ${HEAD_DIM} --py-d-model ${PY_D_MODEL} --dropout ${DROPOUT} --weight-decay 0.015 --llrd ${LLRD} \
  --lr ${LR} --head-lr-mult ${HEAD_LR_MULT} \
  --batch-size ${BS} --grad-accum ${GRAD_ACCUM} ${GRAD_CKPT_FLAG} --epochs ${EPOCHS} --seed 42 \
  ${QAT_FLAGS} ${EXPAND_FLAGS} \
  --out "${OUT_CKPT}" \
  --no-nc-corpora \
  --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} \
  --kd-cache-dir /tmp/kd_cache_v14_0nc \
  --teachers "\${LITE_C2_DIR}" --teacher-weights "\${TEACHER_W}" \
  --v13-external-kd-npz "\${EXT_NPZS[@]}" \
  --v13-external-kd-weights "\${EXT_WEIGHTS[@]}" \
  --v13-extra-jsonl \
      reports/v13_exp/synth_cf_antibias_clean.jsonl \
      reports/v13_exp/synth_cf_v2_verified.jsonl \
      reports/v13_exp/zero_nc_parity_pack.jsonl \
      "${PRAGMATICS_PACK}" \
      "${YOUTH_TRAIN_PACK}" \
  --v13-extra-repeats 1 --v13-ctx-flip-repeats ${V13_CTX_FLIP_REPEATS} \
  --v13-unlabeled-kd-jsonl "\${LCCC_PLAIN}" \
  --v13-unlabeled-kd-npz "\${LCCC_NPZ_EFF}" \
  --v13-unlabeled-kd-weight 0.22 --v13-unlabeled-every 2

echo "================================================================================"
echo "=== [STEP 3/4] SmoothQuant INT8 + QAT-Aligned INT4 Export + 7-Suite Audit ==="
echo "================================================================================"
cp "${OUT_CKPT}/metadata.json" "${OUT_AUDIT}/${MODEL_NAME}_metadata.json"

if [[ "${EXPORT_ONNX}" == "1" ]]; then
  python3 -u scripts/export_onnx_int8.py \
    --model "${OUT_CKPT}" \
    --out "${OUT_ONNX}" \
    --per-channel --smoothquant --auto-fp32-topk ${AUTO_FP32_TOPK} --drop-fp32
  cp "${OUT_ONNX}/onnx_benchmark.json" "${OUT_AUDIT}/${MODEL_NAME}_onnx.json"

  if [[ -n "${INT4_VARIANTS}" && -f scripts/v14_frontier/edge_quant_lab.py ]]; then
    python3 -c "import onnx_ir" 2>/dev/null || uv pip install --system -q onnx-ir || pip install -q onnx-ir
    python3 -u scripts/v14_frontier/edge_quant_lab.py \
      --model "${OUT_CKPT}" \
      --out "${OUT_ONNX}" \
      --variants ${INT4_VARIANTS} ${PRUNE_VOCAB_FLAG} \
      --skip-wasm --bench-iters 15
    rm -f "${OUT_ONNX}"/model.fp32*.onnx "${OUT_ONNX}"/model.sq.fp32*.onnx
    for v_name in ${INT4_VARIANTS}; do
      if [[ -f "${OUT_ONNX}/model.\${v_name}.onnx" ]]; then
        python3 -u scripts/v14_frontier/recalibrate_int4_onnx.py \
          --model "${OUT_CKPT}" \
          --onnx "${OUT_ONNX}/model.\${v_name}.onnx" \
          --out-meta "${OUT_ONNX}/metadata.\${v_name}.json"
      fi
    done
    if [[ -n "${EDGE_BUDGET_VARIANT}" && -n "${EDGE_BUDGET_MIB}" ]]; then
      python3 -c "import os, sys; p='${OUT_ONNX}/model.${EDGE_BUDGET_VARIANT}.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[NEXTGEN EDGE SIZE GUARD] {p}: {mb:.2f} MiB (budget <= ${EDGE_BUDGET_MIB} MiB)'); sys.exit(0 if mb <= float('${EDGE_BUDGET_MIB}') else 1)"
    fi
    ls -lh "${OUT_ONNX}"/*.onnx
  fi
fi

python3 -u scripts/v13_frontier/eval_v13_suite.py \
  --model "${OUT_CKPT}" \
  --name "${MODEL_NAME}" \
  --baseline "${EVAL_BASELINE}" --batch-size 128
cp "reports/v13_exp/${MODEL_NAME}_metrics.json" "${OUT_AUDIT}/"
cp "reports/v13_exp/${MODEL_NAME}_audit.txt" "${OUT_AUDIT}/"

python3 -u scripts/v13_frontier/run_playtest_probes.py \
  --model "${OUT_CKPT}" \
  --out-json "${OUT_AUDIT}/${MODEL_NAME}_playtest.json"

echo "================================================================================"
echo "=== [STEP 4/4] On-A100 Locked 143 R1 + 19K Full Benchmarks + 119-Break Replay ==="
echo "================================================================================"
python3 -u scripts/v13_frontier/eval_redteam_bank.py \
  --model "${OUT_CKPT}" \
  --name "${MODEL_NAME}" \
  --bank reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --out-md "${OUT_AUDIT}/${MODEL_NAME}_redteam_compare.md" \
  --out-json "${OUT_AUDIT}/${MODEL_NAME}_redteam_compare.json"

PRUNED_VOCAB_FLAG=""
[[ -f "${OUT_ONNX}/vocab.pruned_10000.txt" ]] && PRUNED_VOCAB_FLAG="--vocab ${OUT_ONNX}/vocab.pruned_10000.txt"

if [[ -f "${OUT_ONNX}/model.int8.onnx" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int8.onnx" \
    --backend onnx --name "${MODEL_NAME}-int8" \
    --max-onnx-mib 250.0 --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int8.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int8.md" || true
fi
if [[ -f "${OUT_ONNX}/model.int8_sq.onnx" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  INT8_META_FLAG=""
  [[ -f "${OUT_ONNX}/metadata.int8_sq.json" ]] && INT8_META_FLAG="--meta ${OUT_ONNX}/metadata.int8_sq.json"
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int8_sq.onnx" \
    \${INT8_META_FLAG} \${PRUNED_VOCAB_FLAG} \
    --backend onnx --name "${MODEL_NAME}-int8-v10k" \
    --max-onnx-mib 18.00 --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int8_v10k.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int8_v10k.md" || true
fi
if [[ -f "${OUT_ONNX}/model.int4_full_sq_b64_sym_a8w4.onnx" && -f "${OUT_ONNX}/metadata.int4_full_sq_b64_sym_a8w4.json" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int4_full_sq_b64_sym_a8w4.onnx" \
    --meta "${OUT_ONNX}/metadata.int4_full_sq_b64_sym_a8w4.json" \
    \${PRUNED_VOCAB_FLAG} \
    --backend onnx --name "${MODEL_NAME}-int4-qat" \
    --max-onnx-mib "${EDGE_BUDGET_MIB}" --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int4.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int4.md" || true
fi

ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [ALL DONE] ${MODEL_NAME} (NextGen v15) finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v15 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 1 --chunk-mb 4 --pull-chunk-mb 4 \
  ${UPLOAD_ARGS[@]+"${UPLOAD_ARGS[@]}"} \
  "${PULL_ARGS[@]}" \
  --wall-timeout 18000 \
  --log-file "${OUT_AUDIT}/a100_${MODEL_NAME}_run.log" \
  --cmd "${REMOTE_CMD}"
