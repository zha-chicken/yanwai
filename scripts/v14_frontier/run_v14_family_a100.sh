#!/usr/bin/env bash
# Yanwai Santa (`yanwai-santa-*`, feature_version=14) — Unified A100-40GB Family Training & Audit Runner
#
# Supports all Direction B tiers (100% Apache-2.0/MIT, ZERO NC, ZERO DeepSeek text, --keep ALWAYS ON!):
#   --tier tiny       : data/minirbt-h288  (6L H288,  17.18M, fv=14, SmoothQuant INT8 <= 18.00 MiB + INT4 ~11 MiB)
#   --tier edge2x     : data/lert-small    (12L H256, 19.50M, fv=14, Apache-2.0; INT4 12.0 MiB / Mixed 15.1 MiB <= 18 MiB!)
#   --tier edge2x-bge : data/bge-small-zh  (4L H512,  ~29M,   fv=14, MIT; INT4 <= 18 MiB challenger)
#   --tier mini       : data/rbt6          (6L H768,  ~60M,   fv=14, SmoothQuant INT8 + SQ-A8W4-b64-sym ~42 MiB)
#   --tier lite       : data/lert-base     (12L H768, ~105M,  fv=14, SmoothQuant INT8)
#   --tier large      : data/lert-large    (24L H1024,~330M,  fv=14, BF16 + grad_ckpt on A100-40GB)
#
# Usage:
#   bash scripts/v14_frontier/run_v14_family_a100.sh --tier tiny \
#     --santa-teacher-npz reports/v14_exp/teacher_audit/v14_santa_teacher_train.npz \
#     --lccc-jsonl reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz \
#     --lccc-npz reports/v14_exp/v14_lccc_balanced_mix.npz
set -euo pipefail

cd "$(dirname "$0")/../.."

TIER="tiny"
DRY_RUN=0
ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-ass1c0-wajdlms6nqcz}"
SANTA_TEACHER_NPZ=""
SANTA_TEACHER_WEIGHT="0.45"
EMB4B_WEIGHT="0.20"
BI4B_WEIGHT="0.20"
LITE_WEIGHT="0.15"
PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack.jsonl"
PRAGMATICS_PACK_OVERRIDE=""
LCCC_JSONL="reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz"
LCCC_NPZ="reports/v14_exp/v14_lccc_balanced_mix.npz"
CUSTOM_BASE=""
CAL_COLD_DEV_FPR="0.0455"
CAL_COLD_DEV_FPR_OVERRIDE=""
EXPORT_ONNX=1
SIZE_BUDGET_MB=""
CTX_FLIP_MARGIN_WEIGHT="0.25"
CTX_FLIP_EVERY=4
CTX_FLIP_K=6
CONTRASTIVE_REPEATS=18
EVENT_REPEATS=20
V13_CTX_FLIP_REPEATS=1
PY_AUX_WEIGHT="0.34"
HOMO_CONSIST="0.25"
EDGE_BUDGET_VARIANT=""
EDGE_BUDGET_MIB=""
USE_SANTA_14B=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --endpoint) ENDPOINT="$2"; shift 2 ;;
    --santa-teacher-npz) SANTA_TEACHER_NPZ="$2"; shift 2 ;;
    --santa-teacher-weight) SANTA_TEACHER_WEIGHT="$2"; shift 2 ;;
    --pragmatics-pack) PRAGMATICS_PACK_OVERRIDE="$2"; shift 2 ;;
    --lccc-jsonl) LCCC_JSONL="$2"; shift 2 ;;
    --lccc-npz) LCCC_NPZ="$2"; shift 2 ;;
    --base) CUSTOM_BASE="$2"; shift 2 ;;
    --cal-cold-dev-fpr) CAL_COLD_DEV_FPR_OVERRIDE="$2"; shift 2 ;;
    --no-onnx) EXPORT_ONNX=0; shift ;;
    --size-budget-mb) SIZE_BUDGET_MB="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "${TIER}" in
  tiny)
    MODEL_NAME="yanwai-santa-tiny"
    BASE_DIR="${CUSTOM_BASE:-data/minirbt-h288}"
    BASE_HF_REPO="hfl/minirbt-h288"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=6
    LR="1.1e-4"; HEAD_LR_MULT="4.5"; DROPOUT="0.14"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-18.00}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG=""
    ;;
  edge2x|edge2x-lert)
    MODEL_NAME="yanwai-santa-edge2x-lert"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=6
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4 int4_sq_b32_asym_emb8_a8w4"; PRUNE_VOCAB_FLAG=""
    ;;
  edge2x-bge)
    MODEL_NAME="yanwai-santa-edge2x-bge"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=6
    LR="6.0e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4 int4_full_sq_b32_a8w4"; PRUNE_VOCAB_FLAG="--prune-vocab 10000"
    ;;
  edge2x-bge-v2)
    MODEL_NAME="yanwai-santa-edge2x-bge-v2"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=256; PY_D_MODEL=256; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="7.0e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.95"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.45"; HOMO_CONSIST="0.35"
    CTX_FLIP_MARGIN_WEIGHT="0.50"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12
    CONTRASTIVE_REPEATS=20; EVENT_REPEATS=26; V13_CTX_FLIP_REPEATS=3
    CAL_COLD_DEV_FPR="0.040"
    PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG="--prune-vocab 10000"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge2x-lert-v2)
    MODEL_NAME="yanwai-santa-edge2x-lert-v2"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.45"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12
    CONTRASTIVE_REPEATS=20; EVENT_REPEATS=26; V13_CTX_FLIP_REPEATS=3
    CAL_COLD_DEV_FPR="0.042"
    PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int8_sq int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG="--prune-vocab 10000"
    EDGE_BUDGET_VARIANT="int8_sq"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge2x-lert-v3)
    MODEL_NAME="yanwai-santa-edge2x-lert-v3"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.32"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10
    CONTRASTIVE_REPEATS=18; EVENT_REPEATS=22; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.042"
    PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    USE_SANTA_14B=1
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int8_sq int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG="--prune-vocab 10000"
    EDGE_BUDGET_VARIANT="int8_sq"; EDGE_BUDGET_MIB="18.00"
    ;;
  edge2x-bge-v3)
    MODEL_NAME="yanwai-santa-edge2x-bge-v3"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.40"; HOMO_CONSIST="0.30"
    CTX_FLIP_MARGIN_WEIGHT="0.32"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10
    CONTRASTIVE_REPEATS=18; EVENT_REPEATS=22; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.042"
    PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    USE_SANTA_14B=1
    AUTO_FP32_TOPK=0; EVAL_BASELINE="tiny"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG="--prune-vocab 10000"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="18.00"
    ;;
  mini)
    MODEL_NAME="yanwai-santa-mini"
    BASE_DIR="${CUSTOM_BASE:-data/rbt6}"
    BASE_HF_REPO="hfl/rbt6"
    HEAD_DIM=320; PY_D_MODEL=256; BS=64; GRAD_ACCUM=2; EPOCHS=5
    LR="4.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.16"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    AUTO_FP32_TOPK=0; EVAL_BASELINE="mini"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"; PRUNE_VOCAB_FLAG=""
    ;;
  lite)
    MODEL_NAME="yanwai-santa-lite"
    BASE_DIR="${CUSTOM_BASE:-data/lert-base}"
    BASE_HF_REPO="hfl/chinese-lert-base"
    HEAD_DIM=384; PY_D_MODEL=256; BS=64; GRAD_ACCUM=2; EPOCHS=5
    LR="3.2e-5"; HEAD_LR_MULT="5.5"; DROPOUT="0.18"; LLRD="0.90"; GRAD_CKPT_FLAG=""
    AUTO_FP32_TOPK=2; EVAL_BASELINE="lite"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    ;;
  lite-v2)
    MODEL_NAME="yanwai-santa-lite-v2"
    BASE_DIR="${CUSTOM_BASE:-data/lert-base}"
    BASE_HF_REPO="hfl/chinese-lert-base"
    HEAD_DIM=384; PY_D_MODEL=256; BS=128; GRAD_ACCUM=1; EPOCHS=5
    LR="3.2e-5"; HEAD_LR_MULT="5.5"; DROPOUT="0.18"; LLRD="0.90"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.36"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.32"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10
    CONTRASTIVE_REPEATS=18; EVENT_REPEATS=22; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.0455"
    PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    USE_SANTA_14B=1
    AUTO_FP32_TOPK=2; EVAL_BASELINE="lite"; SIZE_BUDGET_MB="${SIZE_BUDGET_MB:-}"
    INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    ;;
  large)
    MODEL_NAME="yanwai-santa-large"
    BASE_DIR="${CUSTOM_BASE:-data/lert-large}"
    BASE_HF_REPO="hfl/chinese-lert-large"
    HEAD_DIM=384; PY_D_MODEL=256; BS=32; GRAD_ACCUM=4; EPOCHS=4
    LR="2.0e-5"; HEAD_LR_MULT="6.0"; DROPOUT="0.20"; LLRD="0.90"; GRAD_CKPT_FLAG="--grad-ckpt"
    AUTO_FP32_TOPK=2; EVAL_BASELINE="24l"; EXPORT_ONNX=0; SIZE_BUDGET_MB=""
    INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    ;;
  *)
    echo "Unsupported --tier '${TIER}' (choose: tiny | edge2x | edge2x-bge | edge2x-bge-v2 | edge2x-lert-v2 | edge2x-lert-v3 | edge2x-bge-v3 | mini | lite | lite-v2 | large)" >&2
    exit 2
    ;;
esac

[[ -n "${PRAGMATICS_PACK_OVERRIDE}" ]] && PRAGMATICS_PACK="${PRAGMATICS_PACK_OVERRIDE}"
[[ -n "${CAL_COLD_DEV_FPR_OVERRIDE}" ]] && CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR_OVERRIDE}"

SESSION="santa-${TIER}"
OUT_CKPT="checkpoints_v14_exp/${MODEL_NAME}"
OUT_ONNX="onnx_v14_exp/${MODEL_NAME}"
OUT_AUDIT="reports/v14_exp/${MODEL_NAME}_audit"
mkdir -p "${OUT_AUDIT}"

UPLOAD_ARGS=()
[[ -f "${PRAGMATICS_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${PRAGMATICS_PACK}:${PRAGMATICS_PACK}")
[[ -f "${LCCC_JSONL}" ]] && UPLOAD_ARGS+=(--upload-path "${LCCC_JSONL}:${LCCC_JSONL}")
[[ -f "${LCCC_NPZ}" ]] && UPLOAD_ARGS+=(--upload-path "${LCCC_NPZ}:${LCCC_NPZ}")
[[ -f "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json:reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json")
[[ -f "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json:reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json")
if [[ -n "${SANTA_TEACHER_NPZ}" && -f "${SANTA_TEACHER_NPZ}" ]]; then
  UPLOAD_ARGS+=(--upload-path "${SANTA_TEACHER_NPZ}:${SANTA_TEACHER_NPZ}")
fi

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

PULL_ARGS=(--pull "${OUT_CKPT}" --pull "${OUT_AUDIT}")
if [[ "${EXPORT_ONNX}" == "1" ]]; then
  PULL_ARGS+=(--pull "${OUT_ONNX}")
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v14_exp onnx_v14_exp "${OUT_AUDIT}" /tmp/kd_cache_v14_0nc /tmp/kd_cache_v14_lccc

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)

echo "=== [PREFLIGHT] Verifying fv=14 parity & staged assets for ${MODEL_NAME} (${BASE_DIR}) ==="
if [[ ! -d "${BASE_DIR}" ]]; then
  echo "  [HF FETCH] Downloading ${BASE_HF_REPO} -> ${BASE_DIR} ..."
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_HF_REPO}', local_dir='${BASE_DIR}')"
fi
# Auto-discover hot Santa-8B / Santa-14B caches left on A100 by @teacher-lab / @colab-infra!
SANTA_NPZ_EFF="${SANTA_TEACHER_NPZ}"
if [[ -z "\${SANTA_NPZ_EFF}" && -f /tmp/kd_cache_v14/yanwai-santa-teacher-8b_train.npz ]]; then
  SANTA_NPZ_EFF="/tmp/kd_cache_v14/yanwai-santa-teacher-8b_train.npz"
  echo "  [HOT A100 CACHE] Found \${SANTA_NPZ_EFF}!"
fi
SANTA14B_NPZ_EFF=""
if [[ "${USE_SANTA_14B}" == "1" && -f /tmp/kd_cache_v14/yanwai-santa-teacher-14b_train.npz ]]; then
  SANTA14B_NPZ_EFF="/tmp/kd_cache_v14/yanwai-santa-teacher-14b_train.npz"
  echo "  [HOT A100 CACHE] Found 14B Super-Teacher \${SANTA14B_NPZ_EFF}!"
fi
LCCC_NPZ_EFF="${LCCC_NPZ}"
if [[ "${USE_SANTA_14B}" == "1" && -f /tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz ]]; then
  LCCC_NPZ_EFF="/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz"
  echo "  [HOT A100 CACHE] Upgrading LCCC KD to 14B Mega-Fused \${LCCC_NPZ_EFF}!"
elif [[ "${LCCC_NPZ}" == "reports/v14_exp/v14_lccc_balanced_mix.npz" && -f /tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz ]]; then
  LCCC_NPZ_EFF="/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz"
  echo "  [HOT A100 CACHE] Upgrading LCCC KD to Santa-8B Super-Fused \${LCCC_NPZ_EFF}!"
fi
for p in "${BASE_DIR}" "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "${PRAGMATICS_PACK}" "${LCCC_JSONL}" "\${LCCC_NPZ_EFF}" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done
python3 -u scripts/v13_frontier/test_normalize_parity.py

# Decompress LCCC mix if gzipped
if [[ "${LCCC_JSONL}" == *.gz ]]; then
  LCCC_PLAIN="/tmp/kd_cache_v14_lccc/lccc_mix.jsonl"
  gzip -dc "${LCCC_JSONL}" > "\${LCCC_PLAIN}"
else
  LCCC_PLAIN="${LCCC_JSONL}"
fi
python3 -c "
from pathlib import Path
from scripts.v13_frontier.v13_data_bridge import load_v13_semisup_pack
rows, kd = load_v13_semisup_pack(Path('\${LCCC_PLAIN}'), Path('\${LCCC_NPZ_EFF}'))
print(f'  [LCCC MIX VERIFIED] N={len(rows):,} mean_agree_w={float(kd[\"agree_w\"].mean()):.4f}')
"

echo "================================================================================"
echo "=== [STEP 1/4] Base Zero-NC Teacher Caches (base_n=120,415) ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v14_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
if [[ -z "\${EMB_0NC_NPZ}" || -z "\${BI_0NC_NPZ}" ]]; then
  if [[ ! -d data/qwen3-emb-4b ]]; then
    echo "  [HF FETCH] Downloading Qwen/Qwen3-Embedding-4B -> data/qwen3-emb-4b ..."
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-4B', local_dir='data/qwen3-emb-4b')"
  fi
  if [[ ! -d data/qwen3-4b ]]; then
    echo "  [HF FETCH] Downloading Qwen/Qwen3-4B -> data/qwen3-4b ..."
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

EXT_NPZS=("\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}")
EXT_WEIGHTS=(0.35 0.30)
TEACHER_W="0.35"
if [[ -n "\${SANTA14B_NPZ_EFF}" && -f "\${SANTA14B_NPZ_EFF}" && -n "\${SANTA_NPZ_EFF}" && -f "\${SANTA_NPZ_EFF}" ]]; then
  echo "  [5-TEACHER MEGA-ENSEMBLE ACTIVE] Fusing Santa-14B (0.35) + Santa-8B (0.30) + Emb4B (0.15) + Bi4B (0.10) + lite-c2 (0.10)!"
  EXT_NPZS=("\${SANTA14B_NPZ_EFF}" "\${SANTA_NPZ_EFF}" "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}")
  EXT_WEIGHTS=(0.35 0.30 0.15 0.10)
  TEACHER_W="0.10"
elif [[ -n "\${SANTA_NPZ_EFF}" && -f "\${SANTA_NPZ_EFF}" ]]; then
  echo "  [SANTA SUPER-TEACHER ACTIVE] Fusing \${SANTA_NPZ_EFF} (w=${SANTA_TEACHER_WEIGHT}) + Emb4B (${EMB4B_WEIGHT}) + Bi4B (${BI4B_WEIGHT}) + lite-c2 (${LITE_WEIGHT})!"
  EXT_NPZS=("\${SANTA_NPZ_EFF}" "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}")
  EXT_WEIGHTS=(${SANTA_TEACHER_WEIGHT} ${EMB4B_WEIGHT} ${BI4B_WEIGHT})
  TEACHER_W="${LITE_WEIGHT}"
fi

echo "================================================================================"
echo "=== [STEP 2/4] Training ${MODEL_NAME} (fv=14, 100% Zero-NC, bs=${BS}x${GRAD_ACCUM}, ${EPOCHS}ep) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base "${BASE_DIR}" \
  --feature-version 14 \
  --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 \
  --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight ${CTX_FLIP_MARGIN_WEIGHT} --ctx-flip-every ${CTX_FLIP_EVERY} --ctx-flip-k ${CTX_FLIP_K} --surf-inv-weight 0.20 \
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.996 --eval-half-epoch \
  --contrastive-repeats ${CONTRASTIVE_REPEATS} --event-repeats ${EVENT_REPEATS} \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --homo-consist ${HOMO_CONSIST} --py-aux-weight ${PY_AUX_WEIGHT} \
  --head-dim ${HEAD_DIM} --py-d-model ${PY_D_MODEL} --dropout ${DROPOUT} --weight-decay 0.015 --llrd ${LLRD} \
  --lr ${LR} --head-lr-mult ${HEAD_LR_MULT} \
  --batch-size ${BS} --grad-accum ${GRAD_ACCUM} ${GRAD_CKPT_FLAG} --epochs ${EPOCHS} --seed 42 \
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
  --v13-extra-repeats 1 --v13-ctx-flip-repeats ${V13_CTX_FLIP_REPEATS} \
  --v13-unlabeled-kd-jsonl "\${LCCC_PLAIN}" \
  --v13-unlabeled-kd-npz "\${LCCC_NPZ_EFF}" \
  --v13-unlabeled-kd-weight 0.22 --v13-unlabeled-every 2

echo "================================================================================"
echo "=== [STEP 3/4] SmoothQuant INT8 ONNX Export + 7-Suite Audit ==="
echo "================================================================================"
cp "${OUT_CKPT}/metadata.json" "${OUT_AUDIT}/${MODEL_NAME}_metadata.json"

if [[ "${EXPORT_ONNX}" == "1" ]]; then
  python3 -u scripts/export_onnx_int8.py \
    --model "${OUT_CKPT}" \
    --out "${OUT_ONNX}" \
    --per-channel --smoothquant --auto-fp32-topk ${AUTO_FP32_TOPK} --drop-fp32
  cp "${OUT_ONNX}/onnx_benchmark.json" "${OUT_AUDIT}/${MODEL_NAME}_onnx.json"
  if [[ -n "${SIZE_BUDGET_MB}" ]]; then
    python3 -c "import os, sys; p='${OUT_ONNX}/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= ${SIZE_BUDGET_MB} MiB)'); sys.exit(0 if mb <= float('${SIZE_BUDGET_MB}') else 1)"
  fi
  if [[ -n "${INT4_VARIANTS}" && -f scripts/v14_frontier/edge_quant_lab.py ]]; then
    echo "=== [STEP 3b] Exporting @edge-lab INT4 variants (${INT4_VARIANTS} ${PRUNE_VOCAB_FLAG}) + Dev Platt Recalibration ==="
    python3 -c "import onnx_ir" 2>/dev/null || uv pip install --system -q onnx-ir || pip install -q onnx-ir
    python3 -u scripts/v14_frontier/edge_quant_lab.py \
      --model "${OUT_CKPT}" \
      --out "${OUT_ONNX}" \
      --variants ${INT4_VARIANTS} ${PRUNE_VOCAB_FLAG} \
      --skip-wasm --bench-iters 15
    rm -f "${OUT_ONNX}"/model.fp32*.onnx "${OUT_ONNX}"/model.sq.fp32*.onnx
    for v_name in ${INT4_VARIANTS}; do
      if [[ "\${v_name}" == int4* && -f "${OUT_ONNX}/model.\${v_name}.onnx" ]]; then
        python3 -u scripts/v14_frontier/recalibrate_int4_onnx.py \
          --model "${OUT_CKPT}" \
          --onnx "${OUT_ONNX}/model.\${v_name}.onnx" \
          --out-meta "${OUT_ONNX}/metadata.\${v_name}.json"
      fi
    done
    if [[ -n "${EDGE_BUDGET_VARIANT}" && -n "${EDGE_BUDGET_MIB}" ]]; then
      python3 -c "import os, sys; p='${OUT_ONNX}/model.${EDGE_BUDGET_VARIANT}.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[EDGE SIZE GUARD] {p}: {mb:.2f} MiB (budget <= ${EDGE_BUDGET_MIB} MiB)'); sys.exit(0 if mb <= float('${EDGE_BUDGET_MIB}') else 1)"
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
echo "=== [STEP 4/4] Fuzzing (28,972) + Locked 143 DeepSeek R1 + 119-Break Gate ==="
echo "================================================================================"
if [[ -d checkpoints_v13_exp/yanwai-v13-toy-tiny ]]; then
  python3 -u scripts/v13_frontier/fuzz_blindspots.py \
    --commercial-ckpt "${OUT_CKPT}" \
    --toy-ckpt checkpoints_v13_exp/yanwai-v13-toy-tiny \
    --skip-oracle --batch-size 256 \
    --out-dir "${OUT_AUDIT}/fuzz_after"
fi

python3 -u scripts/v13_frontier/eval_redteam_bank.py \
  --model "${OUT_CKPT}" \
  --name "${MODEL_NAME}" \
  --bank reports/v13_exp/redteam_audit/deepseek_redteam_results.json \
  --out-md "${OUT_AUDIT}/${MODEL_NAME}_redteam_compare.md" \
  --out-json "${OUT_AUDIT}/${MODEL_NAME}_redteam_compare.json"

echo "=== [STEP 4b] On-A100 Zero-PyTorch ONNX Gate + 19K Full Benchmarks + 119-Break Replay (zero Mac CPU load!) ==="
MAX_ONNX_GATE="${SIZE_BUDGET_MB:-250.0}"
if [[ -f "${OUT_ONNX}/model.int8.onnx" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int8.onnx" \
    --backend onnx --name "${MODEL_NAME}-int8" \
    --max-onnx-mib "\${MAX_ONNX_GATE}" --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int8.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int8.md" || true
fi
PRUNED_VOCAB_FLAG=""
if [[ -f "${OUT_ONNX}/vocab.pruned_10000.txt" ]]; then
  PRUNED_VOCAB_FLAG="--vocab ${OUT_ONNX}/vocab.pruned_10000.txt"
fi
if [[ -f "${OUT_ONNX}/model.int8_sq.onnx" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  EDGE_MIB_GATE="${EDGE_BUDGET_MIB:-250.0}"
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int8_sq.onnx" \
    \${PRUNED_VOCAB_FLAG} \
    --backend onnx --name "${MODEL_NAME}-int8-v10k" \
    --max-onnx-mib "\${EDGE_MIB_GATE}" --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int8_v10k.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int8_v10k.md" || true
fi
if [[ -f "${OUT_ONNX}/model.int4_full_sq_b64_sym_a8w4.onnx" && -f "${OUT_ONNX}/metadata.int4_full_sq_b64_sym_a8w4.json" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  EDGE_MIB_GATE="${EDGE_BUDGET_MIB:-250.0}"
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" \
    --onnx "${OUT_ONNX}/model.int4_full_sq_b64_sym_a8w4.onnx" \
    --meta "${OUT_ONNX}/metadata.int4_full_sq_b64_sym_a8w4.json" \
    \${PRUNED_VOCAB_FLAG} \
    --backend onnx --name "${MODEL_NAME}-int4-recal" \
    --max-onnx-mib "\${EDGE_MIB_GATE}" --num-threads 8 --full-benchmarks \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_int4.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_int4.md" || true
fi
if [[ "${EXPORT_ONNX}" == "0" && -f scripts/v14_frontier/eval_v14_gate.py ]]; then
  python3 -u scripts/v14_frontier/eval_v14_gate.py \
    --model "${OUT_CKPT}" --backend pytorch --name "${MODEL_NAME}-pt" \
    --out-json "${OUT_AUDIT}/${MODEL_NAME}_gate_pt.json" \
    --out-md "${OUT_AUDIT}/${MODEL_NAME}_gate_pt.md" || true
fi

ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [ALL DONE] ${MODEL_NAME} (fv=14) finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v14 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 2 --chunk-mb 4 --pull-chunk-mb 4 \
  ${UPLOAD_ARGS[@]+"${UPLOAD_ARGS[@]}"} \
  "${PULL_ARGS[@]}" \
  --wall-timeout 18000 \
  --log-file "${OUT_AUDIT}/a100_${MODEL_NAME}_run.log" \
  --cmd "${REMOTE_CMD}"
