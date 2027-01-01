#!/usr/bin/env bash
# Yanwai v18 (feature_version=18) — Stacked Frontier Campaign on High-RAM A100 (--v18 isolated).
#
# Supports `--slot {teacher,watch10m,edge_bge,edge_bge_uploop,lite}`:
#   - teacher         : Run Santa-14B + Santa-8B + yanwai-v17-lite (0.45/0.25/0.30) gold-guarded soft-labeling on v18_frontier_pack.jsonl
#   - watch10m        : Slot #1 yanwai-v18-watch-10m (12L×256 lert-small, Apache-2.0, fv=18, 7ep, QAT-I4 ~10.6M + Pure-I8 ~17.7M)
#   - edge_bge        : Slot #2 yanwai-v18-edge-bge (4L×512 bge-small-zh-v1.5, MIT, fv=18, 7ep Stage A, QAT-I4 ~16.08M)
#   - edge_bge_uploop : Slot #3 yanwai-v18-edge-bge-uploop (3ep Staged UpLoop [L1->L2]x2 from Slot #2, QAT-I4 ~16.11M)
#   - lite            : Slot #4 yanwai-v18-lite (12L×768 lert-base, Apache-2.0, fv=18, 5ep, SQ-INT8 ~134.8M)
#
# Strict protections:
#   - 100% Apache-2.0 / MIT / CC-BY-4.0 Zero-NC commercial-clean ONLY; NEVER uploads data/external_eval_v16/ or external_tierA_v18/!
#   - Writes strictly to checkpoints_v18_exp/, onnx_v18_exp/, reports/v18_frontier/ (--v18 isolated).
#   - Preserves all v11..v17 checkpoints, ONNX, dist/, hf_bundles*/, bilibili_toy*/, web/bilibili_toy_v2/ untouched.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT}"

SLOT=""
ENDPOINT=""
DRY_RUN=0
EXPORT_ONNX=1
CUSTOM_BASE=""
V17_PACK="reports/v17_frontier/v17_blindspot_tierA_pack.jsonl"
V17_TEACHER_SOFT="reports/v17_frontier/v17_pack_teacher_soft.jsonl"
V17_PACK_REPEATS=2
V17_TEACHER_SOFT_WEIGHT="0.35"
V17_CLEAN_ANCHOR_WEIGHT="0.25"
V18_PACK="reports/v18_frontier/v18_frontier_pack.jsonl"
V18_TEACHER_SOFT="reports/v18_frontier/v18_pack_teacher_soft.jsonl"
V18_TEACHER_AUDIT="reports/v18_frontier/v18_teacher_audit.json"
V18_PACK_REPEATS=2
V18_TEACHER_SOFT_WEIGHT="0.35"
V18_CLEAN_ANCHOR_HIDDEN_WEIGHT="0.15"
V18_CALGUARD_MODE="fixed_fpr"
V18_CAL_MAX_FPR_SA="0.055"
V18_CAL_MAX_FPR_SO="0.055"
V18_CAL_MAX_FPR_EV="0.050"
V18_CAL_MAX_FPR_CHAT="0.010"
V18_MIN_CHAT_FRAC="0.12"
V18_MIN_EVENT_FRAC="0.06"
BS_OVERRIDE=""
GA_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slot|--tier) SLOT="$2"; shift 2 ;;
    --endpoint) ENDPOINT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-onnx) EXPORT_ONNX=0; shift ;;
    --base) CUSTOM_BASE="$2"; shift 2 ;;
    --v17-pack) V17_PACK="$2"; shift 2 ;;
    --v17-teacher-soft) V17_TEACHER_SOFT="$2"; shift 2 ;;
    --v17-pack-repeats) V17_PACK_REPEATS="$2"; shift 2 ;;
    --v17-teacher-soft-weight) V17_TEACHER_SOFT_WEIGHT="$2"; shift 2 ;;
    --v17-clean-anchor-weight) V17_CLEAN_ANCHOR_WEIGHT="$2"; shift 2 ;;
    --v18-pack) V18_PACK="$2"; shift 2 ;;
    --v18-teacher-soft) V18_TEACHER_SOFT="$2"; shift 2 ;;
    --v18-pack-repeats) V18_PACK_REPEATS="$2"; shift 2 ;;
    --v18-teacher-soft-weight) V18_TEACHER_SOFT_WEIGHT="$2"; shift 2 ;;
    --v18-clean-anchor-hidden-weight) V18_CLEAN_ANCHOR_HIDDEN_WEIGHT="$2"; shift 2 ;;
    --v18-calguard-mode) V18_CALGUARD_MODE="$2"; shift 2 ;;
    --v18-min-chat-frac) V18_MIN_CHAT_FRAC="$2"; shift 2 ;;
    --v18-min-event-frac) V18_MIN_EVENT_FRAC="$2"; shift 2 ;;
    --bs) BS_OVERRIDE="$2"; shift 2 ;;
    --grad-accum) GA_OVERRIDE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${SLOT}" || -z "${ENDPOINT}" ]]; then
  echo "Usage: $0 --slot {teacher|watch10m|edge_bge|edge_bge_uploop|lite} --endpoint <colab-a100-endpoint> [--dry-run]" >&2
  exit 2
fi

# Canonicalize aliases
case "${SLOT}" in
  teacher) SLOT="teacher" ;;
  watch10m|watch-10m|watch-10m-v18) SLOT="watch10m" ;;
  edge_bge|edge-bge|edge-bge-v18) SLOT="edge_bge" ;;
  edge_bge_uploop|edge-bge-uploop|edge-bge-uploop-v18) SLOT="edge_bge_uploop" ;;
  lite|lite-v18) SLOT="lite" ;;
  *) echo "Unsupported --slot '${SLOT}' (choose: teacher | watch10m | edge_bge | edge_bge_uploop | lite)" >&2; exit 2 ;;
esac

DRY_ARGS=()
[[ "${DRY_RUN}" == "1" ]] && DRY_ARGS=(--dry-run-bundle)

# ==============================================================================
# Special Slot: Gold-Guarded 14B/8B/v17-lite Teacher Soft-Labeling (`--slot teacher`)
# ==============================================================================
if [[ "${SLOT}" == "teacher" ]]; then
  mkdir -p reports/v18_frontier
  SESSION="v18-teacher"
  if [[ "${DRY_RUN}" != "1" && ! -f "${V18_PACK}" ]]; then
    echo "FATAL: Missing ${V18_PACK} locally before launching teacher slot!" >&2
    exit 1
  fi
  UPLOAD_ARGS=(
    --upload-path "scripts/v18_frontier/score_v18_teacher.py:scripts/v18_frontier/score_v18_teacher.py"
  )
  [[ -f "${V18_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${V18_PACK}:${V18_PACK}")

  REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
mkdir -p reports/v18_frontier
test -f "${V18_PACK}" || { echo "FATAL: Missing ${V18_PACK}"; exit 1; }
test -d "checkpoints_v17_exp/yanwai-v17-lite" || { echo "FATAL: Missing staged checkpoints_v17_exp/yanwai-v17-lite"; exit 1; }
python3 -u scripts/v18_frontier/score_v18_teacher.py \
  --input "${V18_PACK}" \
  --out-soft "${V18_TEACHER_SOFT}" \
  --out-audit "${V18_TEACHER_AUDIT}" \
  --teachers santa14b,santa8b,v17_lite
ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [TEACHER DONE] v18 gold-guarded soft-labeling finished in \${ELAP}s ==="
EOF
)
  python3 scripts/colab_v12/runner.py \
    --attach-endpoint "${ENDPOINT}" \
    --keep \
    -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
    --v18 --stage-v17-lite-teacher --upload-safetensors-dtype fp16 \
    --no-default-pull --pull-all --data-profile none --skip-pip \
    ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
    --upload-workers 2 --download-workers 1 --chunk-mb 4 --pull-chunk-mb 4 \
    "${UPLOAD_ARGS[@]}" \
    --pull "${V18_TEACHER_SOFT}" --pull "${V18_TEACHER_AUDIT}" \
    --wall-timeout 3600 \
    --log-file "reports/v18_frontier/a100_v18_teacher.log" \
    --cmd "${REMOTE_CMD}"
  exit 0
fi

# ==============================================================================
# 4-Slot Yanwai v18 Student Training, Export & Audit Pipeline
# ==============================================================================
PRAGMATICS_PACK="reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
YOUTH_TRAIN_PACK="reports/v15_nextgen/youth_campus_train_pack.jsonl"
CHAT_TRAIN_PACK="reports/v16_chat/multiturn_chat_train_pack.jsonl"
LCCC_JSONL="reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz"

FEATURE_VERSION=18
MAX_LEN=192
CONTRASTIVE_REPEATS=8
EVENT_REPEATS=12
AUTO_FP32_TOPK=0
EVAL_BASELINE="tiny"
QAT_START_EPOCH=0
QAT_BLOCK_SIZE=64
QAT_ACT_A8_FLAG=""
INIT_FROM_DIR=""
V18_EXTRA_FLAGS=""
INT4_VARIANTS=""
EDGE_BUDGET_VARIANT=""
EDGE_BUDGET_MIB=""
CHECK_UPLOOP_REUSE=0
PRUNE_VOCAB_FLAG="--prune-vocab 10000"

case "${SLOT}" in
  watch10m)
    MODEL_NAME="yanwai-v18-watch-10m"
    BASE_DIR="${CUSTOM_BASE:-data/lert-small}"
    BASE_HF_REPO="hfl/chinese-lert-small"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.92"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.38"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.38"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    V18_EXTRA_FLAGS="--v15-r1-sarc-weight 0.20 --cal-chat-frac 0.05 --v16-chat-repeats 2"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4 int8_sq"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="11.20"
    ;;
  edge_bge)
    MODEL_NAME="yanwai-v18-edge-bge"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=7
    LR="6.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.36"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=6; QAT_ACT_A8_FLAG="--qat-act-a8"
    V18_EXTRA_FLAGS="--v15-r1-sarc-weight 0.20 --cal-chat-frac 0.05 --v16-chat-repeats 2"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="16.25"
    ;;
  edge_bge_uploop)
    MODEL_NAME="yanwai-v18-edge-bge-uploop"
    BASE_DIR="${CUSTOM_BASE:-data/bge-small-zh}"
    BASE_HF_REPO="BAAI/bge-small-zh-v1.5"
    INIT_FROM_DIR="checkpoints_v18_exp/yanwai-v18-edge-bge"
    HEAD_DIM=192; PY_D_MODEL=192; BS=128; GRAD_ACCUM=1; EPOCHS=3
    LR="2.5e-5"; HEAD_LR_MULT="5.0"; DROPOUT="0.15"; LLRD="0.93"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.42"; HOMO_CONSIST="0.32"
    CTX_FLIP_MARGIN_WEIGHT="0.36"; CTX_FLIP_EVERY=2; CTX_FLIP_K=12; V13_CTX_FLIP_REPEATS=2
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=2; QAT_ACT_A8_FLAG="--qat-act-a8"
    V18_EXTRA_FLAGS="--use-v15-uploop --v15-uploop-steps 2 --uploop-warm-lr-mult 0.25 --v15-r1-sarc-weight 0.20 --v15-r1-uploop-weight 0.20 --cal-chat-frac 0.05 --v16-chat-repeats 2"
    INT4_VARIANTS="int4_full_sq_b64_sym_a8w4"
    EDGE_BUDGET_VARIANT="int4_full_sq_b64_sym_a8w4"; EDGE_BUDGET_MIB="16.30"
    CHECK_UPLOOP_REUSE=1
    ;;
  lite)
    MODEL_NAME="yanwai-v18-lite"
    BASE_DIR="${CUSTOM_BASE:-data/lert-base}"
    BASE_HF_REPO="hfl/chinese-lert-base"
    HEAD_DIM=384; PY_D_MODEL=256; BS=128; GRAD_ACCUM=1; EPOCHS=5
    LR="3.2e-5"; HEAD_LR_MULT="5.5"; DROPOUT="0.18"; LLRD="0.90"; GRAD_CKPT_FLAG=""
    PY_AUX_WEIGHT="0.36"; HOMO_CONSIST="0.28"
    CTX_FLIP_MARGIN_WEIGHT="0.34"; CTX_FLIP_EVERY=2; CTX_FLIP_K=10; V13_CTX_FLIP_REPEATS=1
    CAL_COLD_DEV_FPR="0.045"
    QAT_START_EPOCH=0; QAT_ACT_A8_FLAG=""
    V18_EXTRA_FLAGS="--v15-r1-sarc-weight 0.20 --cal-chat-frac 0.05 --v16-chat-repeats 2"
    AUTO_FP32_TOPK=2; EVAL_BASELINE="lite"; INT4_VARIANTS=""; PRUNE_VOCAB_FLAG=""
    EDGE_BUDGET_VARIANT=""; EDGE_BUDGET_MIB="250.0"
    ;;
esac

[[ -n "${BS_OVERRIDE}" ]] && BS="${BS_OVERRIDE}"
[[ -n "${GA_OVERRIDE}" ]] && GRAD_ACCUM="${GA_OVERRIDE}"

SESSION="v18-${SLOT}"
OUT_CKPT="checkpoints_v18_exp/${MODEL_NAME}"
OUT_ONNX="onnx_v18_exp/${MODEL_NAME}"
OUT_AUDIT="reports/v18_frontier/${MODEL_NAME}_audit"
mkdir -p "${OUT_AUDIT}"

UPLOAD_ARGS=()
[[ -f "${PRAGMATICS_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${PRAGMATICS_PACK}:${PRAGMATICS_PACK}")
[[ -f "${YOUTH_TRAIN_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${YOUTH_TRAIN_PACK}:${YOUTH_TRAIN_PACK}")
[[ -f "${CHAT_TRAIN_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${CHAT_TRAIN_PACK}:${CHAT_TRAIN_PACK}")
[[ -f "${V17_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${V17_PACK}:${V17_PACK}")
[[ -f "${V17_TEACHER_SOFT}" ]] && UPLOAD_ARGS+=(--upload-path "${V17_TEACHER_SOFT}:${V17_TEACHER_SOFT}")
[[ -f "${V18_PACK}" ]] && UPLOAD_ARGS+=(--upload-path "${V18_PACK}:${V18_PACK}")
[[ -f "${V18_TEACHER_SOFT}" ]] && UPLOAD_ARGS+=(--upload-path "${V18_TEACHER_SOFT}:${V18_TEACHER_SOFT}")
[[ -f "${LCCC_JSONL}" ]] && UPLOAD_ARGS+=(--upload-path "${LCCC_JSONL}:${LCCC_JSONL}")
[[ -f "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json:reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json")
[[ -f "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json" ]] && UPLOAD_ARGS+=(--upload-path "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json:reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json")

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

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

mkdir -p checkpoints_v18_exp onnx_v18_exp "${OUT_AUDIT}" /tmp/kd_cache_v14_0nc /tmp/kd_cache_v14_lccc

EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)

echo "=== [PREFLIGHT] Yanwai v18 ${MODEL_NAME} (${BASE_DIR}, fv=${FEATURE_VERSION}, max_len=${MAX_LEN}, QAT=${QAT_START_EPOCH}, calguard=${V18_CALGUARD_MODE}, init_from=${INIT_FROM_DIR:-none}) ==="
if [[ ! -d "${BASE_DIR}" ]]; then
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_HF_REPO}', local_dir='${BASE_DIR}')"
fi
if [[ -n "${INIT_FROM_DIR}" ]]; then
  test -f "${INIT_FROM_DIR}/model.safetensors" || { echo "FATAL: Missing warm-start checkpoint ${INIT_FROM_DIR}/model.safetensors"; exit 1; }
fi

# Resolve precomputed 14B/8B/LCCC KD caches from /tmp/kd_cache_v14 or reports/v14_exp/teacher_audit
SANTA8B_NPZ=""
for c in /tmp/kd_cache_v14/yanwai-santa-teacher-8b_train.npz reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_train.npz; do
  [[ -f "\${c}" ]] && { SANTA8B_NPZ="\${c}"; break; }
done
SANTA14B_NPZ=""
for c in /tmp/kd_cache_v14/yanwai-santa-teacher-14b_train.npz reports/v14_exp/teacher_audit/yanwai-santa-teacher-14b_train.npz; do
  [[ -f "\${c}" ]] && { SANTA14B_NPZ="\${c}"; break; }
done
LCCC_NPZ_EFF=""
for c in /tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz reports/v14_exp/teacher_audit/v14_lccc_balanced_mix_santa14b_fused.npz /tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz; do
  [[ -f "\${c}" ]] && { LCCC_NPZ_EFF="\${c}"; break; }
done

for p in "${BASE_DIR}" "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" \
         "\${SANTA8B_NPZ}" "\${SANTA14B_NPZ}" "\${LCCC_NPZ_EFF}" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl" \
         "${PRAGMATICS_PACK}" "${YOUTH_TRAIN_PACK}" "${CHAT_TRAIN_PACK}" \
         "${V17_PACK}" "${V18_PACK}" "${LCCC_JSONL}" \
         "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -n "\${p}" && test -e "\${p}" || { echo "FATAL: Missing \${p}"; exit 1; }
done

python3 -u scripts/v13_frontier/test_normalize_parity.py
python3 -u scripts/v15_nextgen/test_qat_int4.py
python3 -u scripts/v16_chat/test_v16_chat.py
python3 -u scripts/v17_frontier/test_v17.py
python3 -u scripts/v18_frontier/test_v18.py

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

V17_SOFT_ARGS=""
if [[ -f "${V17_TEACHER_SOFT}" ]]; then
  echo "  [V17 TEACHER SOFT ACTIVE] ${V17_TEACHER_SOFT} (w=${V17_TEACHER_SOFT_WEIGHT})"
  V17_SOFT_ARGS="--v17-teacher-soft-jsonl ${V17_TEACHER_SOFT} --v17-teacher-soft-weight ${V17_TEACHER_SOFT_WEIGHT}"
else
  echo "  [V17 TEACHER SOFT] Not present; v17 rows use pure verified gold + clean-anchor KD."
fi

V18_SOFT_ARGS=""
if [[ -f "${V18_TEACHER_SOFT}" ]]; then
  echo "  [V18 TEACHER SOFT ACTIVE] ${V18_TEACHER_SOFT} (w=${V18_TEACHER_SOFT_WEIGHT})"
  V18_SOFT_ARGS="--v18-teacher-soft-jsonl ${V18_TEACHER_SOFT} --v18-teacher-soft-weight ${V18_TEACHER_SOFT_WEIGHT}"
else
  echo "  [V18 TEACHER SOFT] Not present; v18 rows use pure verified gold + clean-anchor KD."
fi

echo "  [5-TEACHER 14B MEGA-ENSEMBLE ACTIVE] 0.35 Santa-14B + 0.30 Santa-8B + 0.15 Emb4B + 0.10 Bi4B + 0.10 lite-c2!"
EXT_NPZS=("\${SANTA14B_NPZ}" "\${SANTA8B_NPZ}" "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}")
EXT_WEIGHTS=(0.35 0.30 0.15 0.10)
TEACHER_W="0.10"

echo "================================================================================"
echo "=== [STEP 2/4] Training ${MODEL_NAME} (fv=${FEATURE_VERSION} Quote-PySuppress + k5 + FuzzyHomo + Stacked v17+v18 + Fixed-FPR CalGuard) ==="
echo "================================================================================"
python3 -u scripts/train_gemini_v1.py \
  --base "${BASE_DIR}" ${INIT_FROM_FLAG} \
  --feature-version ${FEATURE_VERSION} ${V18_EXTRA_FLAGS} \
  --synth-v12 --glyph-aug-v12 --clean-view-kd \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug \
  --unstarved-noisy-or --focal-gamma 0.5 \
  --surf-route-weight 0.14 --covert-route-weight 0.22 \
  --rdrop-weight 0.30 --ctx-flip-margin-weight ${CTX_FLIP_MARGIN_WEIGHT} --ctx-flip-every ${CTX_FLIP_EVERY} --ctx-flip-k ${CTX_FLIP_K} --surf-inv-weight 0.20 \
  --honest-cal --cal-stability-guard --max-len ${MAX_LEN} --bce-smooth 0.02 --ema 0.996 --eval-half-epoch \
  --contrastive-repeats ${CONTRASTIVE_REPEATS} --event-repeats ${EVENT_REPEATS} \
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30 \
  --homo-consist ${HOMO_CONSIST} --py-aux-weight ${PY_AUX_WEIGHT} \
  --head-dim ${HEAD_DIM} --py-d-model ${PY_D_MODEL} --dropout ${DROPOUT} --weight-decay 0.015 --llrd ${LLRD} \
  --lr ${LR} --head-lr-mult ${HEAD_LR_MULT} \
  --batch-size ${BS} --grad-accum ${GRAD_ACCUM} ${GRAD_CKPT_FLAG} --epochs ${EPOCHS} --seed 42 \
  ${QAT_FLAGS} \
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
      "${CHAT_TRAIN_PACK}" \
  --v13-extra-repeats 1 --v13-ctx-flip-repeats ${V13_CTX_FLIP_REPEATS} \
  --v17-pack-jsonl "${V17_PACK}" --v17-pack-repeats ${V17_PACK_REPEATS} \
  --v17-clean-anchor-weight ${V17_CLEAN_ANCHOR_WEIGHT} \
  \${V17_SOFT_ARGS} \
  --v18-pack-jsonl "${V18_PACK}" --v18-pack-repeats ${V18_PACK_REPEATS} \
  --v18-clean-anchor-hidden-weight ${V18_CLEAN_ANCHOR_HIDDEN_WEIGHT} \
  --v18-fuzzy-homo \
  --v18-mode-balance --v18-min-chat-frac ${V18_MIN_CHAT_FRAC} --v18-min-event-frac ${V18_MIN_EVENT_FRAC} \
  --v18-calguard-mode ${V18_CALGUARD_MODE} \
  --v18-cal-max-fpr-sa ${V18_CAL_MAX_FPR_SA} \
  --v18-cal-max-fpr-so ${V18_CAL_MAX_FPR_SO} \
  --v18-cal-max-fpr-ev ${V18_CAL_MAX_FPR_EV} \
  --v18-cal-max-fpr-chat ${V18_CAL_MAX_FPR_CHAT} \
  \${V18_SOFT_ARGS} \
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
      python3 -c "import os, sys; p='${OUT_ONNX}/model.${EDGE_BUDGET_VARIANT}.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[V18 EDGE SIZE GUARD] {p}: {mb:.2f} MiB (budget <= ${EDGE_BUDGET_MIB} MiB)'); sys.exit(0 if mb <= float('${EDGE_BUDGET_MIB}') else 1)"
    fi
    if [[ "${CHECK_UPLOOP_REUSE}" == "1" ]]; then
      python3 -c "import json, onnx, sys; s=json.loads(open('${OUT_ONNX}/quant_lab_summary.json').read())['variants']['${EDGE_BUDGET_VARIANT}']['stats']; uq, tn = int(s.get('unique_q4_weights', -1)), int(s.get('total_matmul_nbits', -1)); m=onnx.load('${OUT_ONNX}/model.${EDGE_BUDGET_VARIANT}.onnx', load_external_data=False); names=[i.name for i in m.graph.initializer]; dup=len(names)-len(set(names)); reuse=tn-uq; print(f'[V18 UPLOOP DEDUP GUARD] unique_Q4={uq}, total_MatMulNBits={tn}, shared_reuse={reuse} (expected 13), dup_inits={dup}'); sys.exit(0 if (82 <= uq <= 86 and reuse == 13 and dup == 0) else 1)"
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
echo "=== [ALL DONE] ${MODEL_NAME} (Yanwai v18) finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v18 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 1 --chunk-mb 4 --pull-chunk-mb 4 \
  ${UPLOAD_ARGS[@]+"${UPLOAD_ARGS[@]}"} \
  "${PULL_ARGS[@]}" \
  --wall-timeout 18000 \
  --log-file "${OUT_AUDIT}/a100_${MODEL_NAME}_run.log" \
  --cmd "${REMOTE_CMD}"
