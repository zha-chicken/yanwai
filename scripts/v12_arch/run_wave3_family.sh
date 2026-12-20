#!/usr/bin/env bash
# ==============================================================================
# Yanwai v12 — Multi-A100 Wave 3 Championship Training, TAKD & SmoothQuant ONNX
#
# Multi-A100 Concurrent Safe (#74):
#   - Every invocation gets isolated `-s <session>`, `--config /tmp/colab_<session>.json`,
#     and `reports/v12_exp/wave3_<stage>[_<suffix>].log` via `SESSION_SUFFIX` / `OUT_NAME`.
#   - 24L models auto-select `bs=32 ga=2 --grad-ckpt` on A100/H100 (16x4 on T4/L4);
#     12L auto-selects `bs=64 ga=1` on A100/H100 (32x2 on T4/L4); always eff bs=64.
#   - Multi-Teacher Agreement-Gated Multi-Head TAKD + 256-d Intermediate Hint KD
#     (`--kd-agree-gate --kd-temp-bin 1.5 --hint-kd-weight ... --use-v13-hint`).
#   - SmoothQuant + Med+Short Auto-Top-K FP32 INT8 ONNX export (`--drop-fp32`) +
#     strict `<= 18.0 MB` INT8 ONNX size assertion on all `tiny` variants.
#   - Configurable UTC+8 `DEADLINE_HHMM` clock guard (default `2120` = 21:20 UTC+8;
#     disable with `SKIP_CLOCK_GUARD=1`).
#   - 100% Apache-2.0 / MIT commercial-clean; ZERO CC BY-NC; ZERO external pushes;
#     NEVER modifies checkpoints/yanwai-v11*, hf_bundles/, or bilibili_toy/.
#
# Stage Targets ($1):
#   t_roberta       : Teacher 1 — 24L hfl/chinese-roberta-wwm-ext-large (fv=13 + hint)
#   t_macbert       : Teacher 2 — 24L hfl/chinese-macbert-large         (fv=13 + hint)
#   t_lert          : Teacher 3 — 24L hfl/chinese-lert-large            (fv=13 + hint)
#   teachers        : Chain teachers per TEACHER_PAIR (roberta_lert|all3|roberta_macbert)
#   flagship24      : Born-Again 24L on roberta-large (default out: yanwai-v12-24l-rob)
#   flagship24_lert : Born-Again 24L on lert-large    (default out: yanwai-v12-24l-lert)
#   lite            : 12L student (default LITE_BACKBONE=lert-base, out: yanwai-v12-lite)
#   mini            : 6L  student (default MINI_BACKBONE=rbt6,      out: yanwai-v12-mini)
#   tiny_h288       : 6L  tiny A  (minirbt-h288, py_d=192, <=18 MB INT8 ONNX)
#   tiny_h256       : 6L  tiny B  (minirbt-h256, py_d=192, <=18 MB INT8 ONNX)
#   lite_mini       : Chain lite -> mini on one A100 (lite feeds mini via TAKD)
#   tiny_pair       : Chain tiny_h288 -> clock-guarded tiny_h256 on one A100
#   students        : Chain lite -> mini -> tiny_h288 -> clock-guarded tiny_h256
#   onnx_all        : Export & verify SmoothQuant INT8 ONNX + HF bundles for local students
#
# Key Env Overrides:
#   ATTACH_ENDPOINT / ATTACH_GPU / KEEP_VM=0|1 / SKIP_BUNDLE_IF_FRESH=0|1 / EXTRA_RUNNER_ARGS
#   OUT_NAME=<ckpt-and-eval-name> / SESSION_SUFFIX=<tag> / EXTRA_TRAIN_ARGS="..."
#   TEACHER_PAIR=roberta_lert|all3|roberta_macbert / USE_VM_TEACHERS=0|1 / LITE_TA_CKPT=<path>
#   TW_24L_OVERRIDE="..." / TW_LITE_OVERRIDE="..." / TW_TAKD_OVERRIDE="..."
#   EPOCHS_24L / EPOCHS_LITE / EPOCHS_MINI / EPOCHS_TINY / SEED / LR_OVERRIDE
#   SURF_ROUTE_W / COVERT_ROUTE_W / KD_ALPHA_24L / KD_ALPHA_LITE / KD_ALPHA_MINI / KD_ALPHA_TINY
#   HINT_KD_24L / HINT_KD_STU / KD_TEMP_BIN
#   ONNX_TOPK_LITE / ONNX_TOPK_MINI / ONNX_TOPK_TINY288 / ONNX_TOPK_TINY256
#   DEADLINE_HHMM=2120 / SKIP_CLOCK_GUARD=0|1 / DRY_RUN=0|1
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

STAGE="${1:-}"
if [[ -z "${STAGE}" ]]; then
  echo "Usage: $0 <t_roberta|t_macbert|t_lert|teachers|flagship24|flagship24_lert|lite|lite_c1|lite_c2|lite_bakeoff|mini|tiny_h288|tiny_h256|lite_mini|tiny_pair|students|onnx_all>" >&2
  exit 2
fi

DRY_RUN="${DRY_RUN:-0}"
GPU="${GPU:-A100}"
FALLBACK_GPU="${FALLBACK_GPU:-H100 L4 T4}"
ALLOC_TIMEOUT="${ALLOC_TIMEOUT:-35}"
HIGH_MEM="${HIGH_MEM:-1}"
ATTACH_GPU="${ATTACH_GPU:-}"
ATTACH_ENDPOINT="${ATTACH_ENDPOINT:-}"
KEEP_VM="${KEEP_VM:-0}"
SKIP_BUNDLE_IF_FRESH="${SKIP_BUNDLE_IF_FRESH:-0}"
FAST_TEACHER_UPLOAD="${FAST_TEACHER_UPLOAD:-1}"
EXTRA_RUNNER_ARGS="${EXTRA_RUNNER_ARGS:-}"
CL_V2_DIR="${CL_V2_DIR:-reports/v12_exp/cl_v2_data}"

# Per-run naming & multi-A100 isolation overrides
OUT_NAME="${OUT_NAME:-}"
SESSION_SUFFIX="${SESSION_SUFFIX:-}"
EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS:-}"
DEADLINE_HHMM="${DEADLINE_HHMM:-2120}"
SKIP_CLOCK_GUARD="${SKIP_CLOCK_GUARD:-0}"

# Auto-derive unique session suffix from OUT_NAME if caller omitted SESSION_SUFFIX
if [[ -z "${SESSION_SUFFIX}" && -n "${OUT_NAME}" ]]; then
  SESSION_SUFFIX="$(echo "${OUT_NAME}" | tr '[:upper:]_' '[:lower:]-' | sed 's/[^a-z0-9-]//g' | cut -c1-18)"
fi

# Backbone, teacher ensemble & hyperparameter defaults (all cleanly overridable)
LITE_BACKBONE="${LITE_BACKBONE:-lert-base}"
MINI_BACKBONE="${MINI_BACKBONE:-rbt6}"
TEACHER_PAIR="${TEACHER_PAIR:-roberta_lert}"   # roberta_lert | all3 | roberta_macbert
USE_VM_TEACHERS="${USE_VM_TEACHERS:-0}"
TEACHERS_IN_REUSE="${TEACHERS_IN_REUSE:-0}"
VM_EXISTING_TEACHERS="${VM_EXISTING_TEACHERS:-}"
LITE_TA_CKPT="${LITE_TA_CKPT:-}"

EPOCHS_24L="${EPOCHS_24L:-3}"
EPOCHS_LITE="${EPOCHS_LITE:-4}"
EPOCHS_MINI="${EPOCHS_MINI:-5}"
EPOCHS_TINY="${EPOCHS_TINY:-6}"
SEED="${SEED:-42}"
LR_OVERRIDE="${LR_OVERRIDE:-}"
HEAD_LR_MULT_OVERRIDE="${HEAD_LR_MULT_OVERRIDE:-}"

SURF_ROUTE_W="${SURF_ROUTE_W:-0.16}"
COVERT_ROUTE_W="${COVERT_ROUTE_W:-0.20}"
HOMO_CONSIST="${HOMO_CONSIST:-0.30}"
HOMO_CONSIST_TINY="${HOMO_CONSIST_TINY:-}"
KD_CACHE_DIR="${KD_CACHE_DIR:-/tmp/kd_cache_v12}"
KD_ALPHA_24L="${KD_ALPHA_24L:-0.38}"
KD_ALPHA_LITE="${KD_ALPHA_LITE:-0.45}"
KD_ALPHA_MINI="${KD_ALPHA_MINI:-0.52}"
KD_ALPHA_TINY="${KD_ALPHA_TINY:-0.58}"
KD_TEMP_LITE="${KD_TEMP_LITE:-2.5}"
HINT_KD_24L="${HINT_KD_24L:-0.22}"
HINT_KD_LITE="${HINT_KD_LITE:-0.25}"
HINT_KD_STU="${HINT_KD_STU:-0.28}"
KD_TEMP_BIN="${KD_TEMP_BIN:-1.5}"
KD_UNLABELED_LITE="${KD_UNLABELED_LITE:-0.25}"
PY_AUX_LITE="${PY_AUX_LITE:-0.32}"

TW_24L_OVERRIDE="${TW_24L_OVERRIDE:-}"
TW_LITE_OVERRIDE="${TW_LITE_OVERRIDE:-}"
TW_TAKD_OVERRIDE="${TW_TAKD_OVERRIDE:-}"

ONNX_TOPK_LITE="${ONNX_TOPK_LITE:-3}"
ONNX_TOPK_MINI="${ONNX_TOPK_MINI:-3}"
ONNX_TOPK_TINY288="${ONNX_TOPK_TINY288:-0}"
ONNX_TOPK_TINY256="${ONNX_TOPK_TINY256:-1}"

# Remote VRAM-aware auto-batch snippet (always eff bs=64):
#   >=70GB (A100-80GB/H100): 24L 32x2 NO grad-ckpt (~28GB peak even on triple-fwd rdrop+homo_consist, full TC speed!)
#   35-69GB (A100-40GB):     24L 32x2 --grad-ckpt, 12L 64x1
#   <35GB (L4-24GB/T4-15GB): 24L 16x4 --grad-ckpt, 12L 32x2
AUTO_BS_WAVE3='VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory//(1024**3)) if torch.cuda.is_available() else 0)"); if [ "$VRAM_GB" -ge 70 ]; then BS24=32; GA24=2; GCKPT24=""; BS12=64; GA12=1; elif [ "$VRAM_GB" -ge 35 ]; then BS24=32; GA24=2; GCKPT24="--grad-ckpt"; BS12=64; GA12=1; else BS24=16; GA24=4; GCKPT24="--grad-ckpt"; BS12=32; GA12=2; fi; BSSTU=64; GASTU=1; echo "[Wave 3 auto-batch] VRAM=${VRAM_GB}GB -> 24L(${BS24}x${GA24} ${GCKPT24:-no-ckpt}) 12L(${BS12}x${GA12}) stu(${BSSTU}x${GASTU})"'

# Canonical v12 checkpoint directories (strictly under checkpoints_v12_exp/)
NAME_T_ROB="v12_teacher_roberta_large"
NAME_T_MAC="v12_teacher_macbert_large"
NAME_T_LRT="v12_teacher_lert_large"
NAME_24L_ROB="yanwai-v12-24l-rob"
NAME_24L_LRT="yanwai-v12-24l-lert"
NAME_LITE="yanwai-v12-lite"
NAME_MINI="yanwai-v12-mini"
NAME_T288="yanwai-v12-tiny-h288"
NAME_T256="yanwai-v12-tiny-h256"

# Allow OUT_NAME to override target checkpoint & eval name on single-model stages
if [[ -n "${OUT_NAME}" ]]; then
  case "${STAGE}" in
    t_roberta)       NAME_T_ROB="${OUT_NAME}" ;;
    t_macbert)       NAME_T_MAC="${OUT_NAME}" ;;
    t_lert)          NAME_T_LRT="${OUT_NAME}" ;;
    flagship24)      NAME_24L_ROB="${OUT_NAME}" ;;
    flagship24_lert) NAME_24L_LRT="${OUT_NAME}" ;;
    lite|lite_mini)  NAME_LITE="${OUT_NAME}" ;;
    mini)            NAME_MINI="${OUT_NAME}" ;;
    tiny_h288)       NAME_T288="${OUT_NAME}" ;;
    tiny_h256)       NAME_T256="${OUT_NAME}" ;;
  esac
fi

CKPT_T_ROB="checkpoints_v12_exp/${NAME_T_ROB}"
CKPT_T_MAC="checkpoints_v12_exp/${NAME_T_MAC}"
CKPT_T_LRT="checkpoints_v12_exp/${NAME_T_LRT}"
CKPT_24L_ROB="checkpoints_v12_exp/${NAME_24L_ROB}"
CKPT_24L_LRT="checkpoints_v12_exp/${NAME_24L_LRT}"
CKPT_LITE="checkpoints_v12_exp/${NAME_LITE}"
CKPT_MINI="checkpoints_v12_exp/${NAME_MINI}"
CKPT_T288="checkpoints_v12_exp/${NAME_T288}"
CKPT_T256="checkpoints_v12_exp/${NAME_T256}"

# Upstream Lite TA path used when training standalone mini/tiny (default CKPT_LITE, overridable via LITE_TA_CKPT)
LITE_TA_LOCAL="${LITE_TA_CKPT:-${CKPT_LITE}}"
LITE_TA_BASE="$(basename "${LITE_TA_LOCAL}")"

# Validate local CL-v2 data before launching training stages
if [[ "${DRY_RUN}" != "1" && "${STAGE}" != "onnx_all" ]]; then
  for req in "${CL_V2_DIR}/train_clean_v2.csv" "${CL_V2_DIR}/dev_clean_v2.csv" "${CL_V2_DIR}/SexComment_clean_v2.csv"; do
    if [[ ! -f "${req}" ]]; then
      echo "ERROR: Missing CL-v2 file: ${req}" >&2
      exit 1
    fi
  done
fi

SESSION="v12-wave3-${STAGE//_/-}${SESSION_SUFFIX:+-${SESSION_SUFFIX}}"
CFG_PATH="/tmp/colab_${SESSION}.json"
LOG_PATH="reports/v12_exp/wave3_${STAGE}${SESSION_SUFFIX:+_${SESSION_SUFFIX}}.log"

# Shared commercial-clean v12 fv=13 base flags
COMMON_V12=(
  --feature-version 13
  --use-v13-hint
  --no-nc-corpora
  --synth-v12
  --glyph-aug-v12
  --clean-view-kd
  --cold-clean-v2 cl_v2_in
  --swsr-clean cl_v2_in/SexComment_clean_v2.csv
  --social-boost
  --with-event
  --cldr-emoji
  --ctx-invariance
  --homophone-aug
  --unstarved-noisy-or
  --focal-gamma 0.5
  --surf-route-weight "${SURF_ROUTE_W}"
  --covert-route-weight "${COVERT_ROUTE_W}"
  --homo-consist "${HOMO_CONSIST}"
  --rdrop-weight 0.30
  --ctx-flip-margin-weight 0.25
  --surf-inv-weight 0.20
  --honest-cal
  --max-len 224
  --bce-smooth 0.02
  --ema 0.998
  --eval-half-epoch
  --contrastive-repeats 12
  --event-repeats 14
)
if [[ -n "${KD_CACHE_DIR}" ]]; then
  COMMON_V12+=(--kd-cache-dir "${KD_CACHE_DIR}")
fi
COMMON_STR="${COMMON_V12[*]}"
TINY_HOMO_STR="${HOMO_CONSIST_TINY:+ --homo-consist ${HOMO_CONSIST_TINY}}"
EXTRA_TR_STR="${EXTRA_TRAIN_ARGS:+ ${EXTRA_TRAIN_ARGS}}"

# Resolve teacher lists (local path for upload vs remote path on VM) & weights cleanly
if [[ "${TEACHER_PAIR}" == "all3" ]]; then
  TEACHERS_24L_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "checkpoints_v12_exp/v12_teacher_lert_large")
  if [[ "${USE_VM_TEACHERS}" == "1" ]]; then
    TEACHERS_24L_REMOTE=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "checkpoints_v12_exp/v12_teacher_lert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${LITE_TA_LOCAL}")
    TEACHERS_TAKD_REMOTE_CHAINED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${CKPT_LITE}")
  else
    TEACHERS_24L_REMOTE=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large" "teachers_in/v12_teacher_lert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large" "teachers_in/v12_teacher_lert_large" "teachers_in/${LITE_TA_BASE}")
    TEACHERS_TAKD_REMOTE_CHAINED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large" "teachers_in/v12_teacher_lert_large" "${CKPT_LITE}")
  fi
  TW_LITE="${TW_LITE_OVERRIDE:-0.35 0.30 0.35}"
  TW_24L="${TW_24L_OVERRIDE:-0.35 0.30 0.35}"
  TEACHERS_TAKD_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${LITE_TA_LOCAL}")
  TW_TAKD="${TW_TAKD_OVERRIDE:-0.22 0.22 0.26 0.30}"
elif [[ "${TEACHER_PAIR}" == "roberta_lert" ]]; then
  TEACHERS_24L_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_lert_large")
  if [[ "${USE_VM_TEACHERS}" == "1" ]]; then
    TEACHERS_24L_REMOTE=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_lert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${LITE_TA_LOCAL}")
    TEACHERS_TAKD_REMOTE_CHAINED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${CKPT_LITE}")
  else
    TEACHERS_24L_REMOTE=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_lert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_lert_large" "teachers_in/${LITE_TA_BASE}")
    TEACHERS_TAKD_REMOTE_CHAINED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_lert_large" "${CKPT_LITE}")
  fi
  TW_LITE="${TW_LITE_OVERRIDE:-0.55 0.45}"
  TW_24L="${TW_24L_OVERRIDE:-0.55 0.45}"
  TEACHERS_TAKD_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_lert_large" "${LITE_TA_LOCAL}")
  TW_TAKD="${TW_TAKD_OVERRIDE:-0.35 0.30 0.35}"
else
  TEACHERS_24L_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large")
  if [[ "${USE_VM_TEACHERS}" == "1" ]]; then
    TEACHERS_24L_REMOTE=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "${LITE_TA_LOCAL}")
    TEACHERS_TAKD_REMOTE_CHAINED=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "${CKPT_LITE}")
  else
    TEACHERS_24L_REMOTE=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large")
    TEACHERS_TAKD_REMOTE_UPLOADED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large" "teachers_in/${LITE_TA_BASE}")
    TEACHERS_TAKD_REMOTE_CHAINED=("teachers_in/v12_teacher_roberta_large" "teachers_in/v12_teacher_macbert_large" "${CKPT_LITE}")
  fi
  TW_LITE="${TW_LITE_OVERRIDE:-0.45 0.55}"
  TW_24L="${TW_24L_OVERRIDE:-0.45 0.55}"
  TEACHERS_TAKD_LOCAL=("checkpoints_v12_exp/v12_teacher_roberta_large" "checkpoints_v12_exp/v12_teacher_macbert_large" "${LITE_TA_LOCAL}")
  TW_TAKD="${TW_TAKD_OVERRIDE:-0.30 0.40 0.30}"
fi
TEACHERS_TAKD_REMOTE=("${TEACHERS_TAKD_REMOTE_UPLOADED[@]}")

# Strict tiny <= 18.0 MB ONNX budget guard snippet (runs on remote VM after export)
check_tiny_mb_cmd() {
  local onnx_path="$1"
  echo "python3 -c \"import os, sys; mb=os.path.getsize('${onnx_path}')/(1024*1024); print('[SIZE GUARD] ${onnx_path}: %.2f MB (budget <= 18.00 MB)' % mb); sys.exit(0 if mb <= 18.0 else 1)\""
}

# Configurable UTC+8 clock guard (exits 0 to skip trailing step if past DEADLINE_HHMM & h288 OK)
clock_guard_skip_expr() {
  local h288_onnx="$1"
  if [[ "${SKIP_CLOCK_GUARD}" == "1" ]]; then
    echo "false"
  else
    echo "python3 -c \"import datetime, os, sys; now=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=8); hhmm=now.hour*100+now.minute; dl=int('${DEADLINE_HHMM}'); p='${h288_onnx}'; ok=os.path.isfile(p) and os.path.getsize(p)<=18*1024*1024; print('[CLOCK GUARD] CST=%04d deadline=%04d h288_ok=%s' % (hhmm, dl, ok)); sys.exit(0 if (hhmm >= dl and ok) else 1)\""
  fi
}

BACKBONES=()
UPLOADS=("${CL_V2_DIR}:cl_v2_in")
PULLS=(reports/v12_exp)
SYMLINK_VM_TEACHERS=()
CMDS=()

require_local_ckpts() {
  if [[ "${USE_VM_TEACHERS}" == "1" || "${TEACHERS_IN_REUSE}" == "1" ]]; then
    return 0
  fi
  local ck base matched
  for ck in "$@"; do
    base="$(basename "${ck}")"
    matched=0
    if [[ -n "${VM_EXISTING_TEACHERS}" ]]; then
      for existing in ${VM_EXISTING_TEACHERS//,/ }; do
        if [[ "${existing}" == "${base}" || "${existing}" == "${ck}" ]]; then
          matched=1
          break
        fi
      done
    fi
    if [[ "${matched}" == "1" ]]; then
      SYMLINK_VM_TEACHERS+=("${ck}:teachers_in/${base}")
      continue
    fi
    UPLOADS+=("${ck}:teachers_in/${base}")
    if [[ "${DRY_RUN}" != "1" && ! -f "${ck}/model.safetensors" ]]; then
      echo "ERROR: Required upstream checkpoint not found locally: ${ck}/model.safetensors" >&2
      exit 1
    fi
  done
}

cmd_t_roberta() {
  local lr="${LR_OVERRIDE:-1.8e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-6.0}"
  BACKBONES+=(roberta-large)
  PULLS+=("${CKPT_T_ROB}")
  CMDS+=(
    "echo '=== [Wave 3 / Teacher 1] 24L RoBERTa-WWM-Ext-Large (${NAME_T_ROB}) ===' && \
python3 scripts/train_gemini_v1.py --base data/roberta-large --out ${CKPT_T_ROB} ${COMMON_STR} \
  --batch-size \${BS24} --grad-accum \${GA24} \${GCKPT24} \
  --py-aux-weight 0.30 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_24L} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T_ROB} --name ${NAME_T_ROB} --baseline 24l --batch-size 64"
  )
}

cmd_t_macbert() {
  local lr="${LR_OVERRIDE:-1.8e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-6.0}"
  local seed_mac="${SEED}"
  [[ "${STAGE}" == "teachers" ]] && seed_mac=43
  BACKBONES+=(macbert-large)
  PULLS+=("${CKPT_T_MAC}")
  CMDS+=(
    "echo '=== [Wave 3 / Teacher 2] 24L MacBERT-Large (${NAME_T_MAC}) ===' && \
python3 scripts/train_gemini_v1.py --base data/macbert-large --out ${CKPT_T_MAC} ${COMMON_STR} \
  --batch-size \${BS24} --grad-accum \${GA24} \${GCKPT24} \
  --py-aux-weight 0.30 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_24L} --seed ${seed_mac}${EXTRA_TR_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T_MAC} --name ${NAME_T_MAC} --baseline macl --batch-size 64"
  )
}

cmd_t_lert() {
  local lr="${LR_OVERRIDE:-1.8e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-6.0}"
  local seed_lrt="${SEED}"
  [[ "${STAGE}" == "teachers" ]] && seed_lrt=44
  BACKBONES+=(lert-large)
  PULLS+=("${CKPT_T_LRT}")
  CMDS+=(
    "echo '=== [Wave 3 / Teacher 3] 24L LERT-Large (${NAME_T_LRT}) ===' && \
python3 scripts/train_gemini_v1.py --base data/lert-large --out ${CKPT_T_LRT} ${COMMON_STR} \
  --batch-size \${BS24} --grad-accum \${GA24} \${GCKPT24} \
  --py-aux-weight 0.30 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_24L} --seed ${seed_lrt}${EXTRA_TR_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T_LRT} --name ${NAME_T_LRT} --baseline 24l --batch-size 64"
  )
}

cmd_flagship24() {
  local lr="${LR_OVERRIDE:-1.8e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-6.0}"
  BACKBONES+=(roberta-large)
  PULLS+=("${CKPT_24L_ROB}")
  CMDS+=(
    "echo '=== [Wave 3 / Flagship 24L RoBERTa] Born-Again ${NAME_24L_ROB} (Agreement-Gated Multi-Head KD + Hint KD) ===' && \
python3 scripts/train_gemini_v1.py --base data/roberta-large --out ${CKPT_24L_ROB} ${COMMON_STR} \
  --batch-size \${BS24} --grad-accum \${GA24} \${GCKPT24} \
  --teachers ${TEACHERS_24L_REMOTE[*]} --teacher-weights ${TW_24L} \
  --kd-alpha ${KD_ALPHA_24L} --kd-temp 2.0 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_24L} --kd-unlabeled-weight 0.24 \
  --py-aux-weight 0.30 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_24L} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_24L_ROB} --name ${NAME_24L_ROB} --baseline 24l --batch-size 64"
  )
}

cmd_flagship24_lert() {
  local lr="${LR_OVERRIDE:-1.8e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-6.0}"
  BACKBONES+=(lert-large)
  PULLS+=("${CKPT_24L_LRT}")
  CMDS+=(
    "echo '=== [Wave 3 / Flagship 24L LERT] Born-Again ${NAME_24L_LRT} (Agreement-Gated Multi-Head KD + Hint KD) ===' && \
python3 scripts/train_gemini_v1.py --base data/lert-large --out ${CKPT_24L_LRT} ${COMMON_STR} \
  --batch-size \${BS24} --grad-accum \${GA24} \${GCKPT24} \
  --teachers ${TEACHERS_24L_REMOTE[*]} --teacher-weights ${TW_24L} \
  --kd-alpha ${KD_ALPHA_24L} --kd-temp 2.0 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_24L} --kd-unlabeled-weight 0.24 \
  --py-aux-weight 0.30 --head-dim 384 --dropout 0.24 --weight-decay 0.035 --llrd 0.93 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_24L} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_24L_LRT} --name ${NAME_24L_LRT} --baseline 24l --batch-size 64"
  )
}

cmd_lite() {
  local lr="${LR_OVERRIDE:-3.2e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-5.0}"
  BACKBONES+=("${LITE_BACKBONE}")
  PULLS+=("${CKPT_LITE}" "onnx_v12_exp/${NAME_LITE}")
  CMDS+=(
    "echo '=== [Wave 3 / Lite 12L] ${NAME_LITE} (${LITE_BACKBONE}, Multi-Teacher KD + Hint KD + SmoothQuant Top-${ONNX_TOPK_LITE} ONNX) ===' && \
python3 scripts/train_gemini_v1.py --base data/${LITE_BACKBONE} --out ${CKPT_LITE} ${COMMON_STR} \
  --batch-size \${BS12} --grad-accum \${GA12} \
  --teachers ${TEACHERS_24L_REMOTE[*]} --teacher-weights ${TW_LITE} \
  --kd-alpha ${KD_ALPHA_LITE} --kd-temp ${KD_TEMP_LITE} --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_LITE} --kd-unlabeled-weight ${KD_UNLABELED_LITE} \
  --py-aux-weight ${PY_AUX_LITE} --head-dim 384 --py-d-model 256 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_LITE} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_LITE} --out onnx_v12_exp/${NAME_LITE} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_LITE} --drop-fp32 && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_LITE} --name ${NAME_LITE} --baseline lite --onnx-dir onnx_v12_exp/${NAME_LITE}"
  )
}

cmd_lite_c1() {
  local saved_name="${NAME_LITE}" saved_ckpt="${CKPT_LITE}"
  NAME_LITE="${OUT_NAME:-yanwai-v12-lite-c1}"
  CKPT_LITE="checkpoints_v12_exp/${NAME_LITE}"
  BACKBONES+=("${LITE_BACKBONE}")
  PULLS+=("${CKPT_LITE}" "onnx_v12_exp/${NAME_LITE}")
  CMDS+=(
    "echo '=== [Wave A / Lite Cand 1: Balanced] ${NAME_LITE} (${LITE_BACKBONE}, surf=0.16 cov=0.20, kd=0.45, homo=0.30) ===' && \
python3 scripts/train_gemini_v1.py --base data/${LITE_BACKBONE} --out ${CKPT_LITE} ${COMMON_STR} \
  --surf-route-weight 0.16 --covert-route-weight 0.20 --homo-consist 0.30 \
  --batch-size \${BS12} --grad-accum \${GA12} \
  --teachers ${TEACHERS_24L_REMOTE[*]} --teacher-weights ${TW_LITE} \
  --kd-alpha 0.45 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.25 --kd-unlabeled-weight 0.25 \
  --py-aux-weight 0.32 --head-dim 384 --py-d-model 256 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.2e-5 --head-lr-mult 5.0 --epochs ${EPOCHS_LITE} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_LITE} --out onnx_v12_exp/${NAME_LITE} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_LITE} --drop-fp32 && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_LITE} --name ${NAME_LITE} --baseline lite --onnx-dir onnx_v12_exp/${NAME_LITE}"
  )
  NAME_LITE="${saved_name}"
  CKPT_LITE="${saved_ckpt}"
}

cmd_lite_c2() {
  local saved_name="${NAME_LITE}" saved_ckpt="${CKPT_LITE}"
  NAME_LITE="${OUT_NAME:-yanwai-v12-lite-c2}"
  CKPT_LITE="checkpoints_v12_exp/${NAME_LITE}"
  BACKBONES+=("${LITE_BACKBONE}")
  PULLS+=("${CKPT_LITE}" "onnx_v12_exp/${NAME_LITE}")
  CMDS+=(
    "echo '=== [Wave A / Lite Cand 2: Imp-Boost] ${NAME_LITE} (${LITE_BACKBONE}, surf=0.10 cov=0.24, kd=0.50, homo=0.35) ===' && \
python3 scripts/train_gemini_v1.py --base data/${LITE_BACKBONE} --out ${CKPT_LITE} ${COMMON_STR} \
  --surf-route-weight 0.10 --covert-route-weight 0.24 --homo-consist 0.35 \
  --batch-size \${BS12} --grad-accum \${GA12} \
  --teachers ${TEACHERS_24L_REMOTE[*]} --teacher-weights ${TW_LITE} \
  --kd-alpha 0.50 --kd-temp 2.2 --kd-temp-bin 1.4 --kd-agree-gate --hint-kd-weight 0.30 --kd-unlabeled-weight 0.28 \
  --py-aux-weight 0.34 --head-dim 384 --py-d-model 256 --dropout 0.20 --weight-decay 0.025 --llrd 0.92 \
  --lr 3.0e-5 --head-lr-mult 5.5 --epochs ${EPOCHS_LITE} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_LITE} --out onnx_v12_exp/${NAME_LITE} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_LITE} --drop-fp32 && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_LITE} --name ${NAME_LITE} --baseline lite --onnx-dir onnx_v12_exp/${NAME_LITE}"
  )
  NAME_LITE="${saved_name}"
  CKPT_LITE="${saved_ckpt}"
}

cmd_mini() {
  local mini_lr="${LR_OVERRIDE:-4.5e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-4.5}"
  [[ -z "${LR_OVERRIDE}" && "${MINI_BACKBONE}" == "rbt4" ]] && mini_lr="5.5e-5"
  BACKBONES+=("${MINI_BACKBONE}")
  PULLS+=("${CKPT_MINI}" "onnx_v12_exp/${NAME_MINI}")
  CMDS+=(
    "echo '=== [Wave 3 / Mini 6L] ${NAME_MINI} (${MINI_BACKBONE}, TAKD + Hint KD + SmoothQuant Top-${ONNX_TOPK_MINI} ONNX) ===' && \
python3 scripts/train_gemini_v1.py --base data/${MINI_BACKBONE} --out ${CKPT_MINI} ${COMMON_STR} \
  --batch-size \${BSSTU} --grad-accum \${GASTU} \
  --teachers ${TEACHERS_TAKD_REMOTE[*]} --teacher-weights ${TW_TAKD} \
  --kd-alpha ${KD_ALPHA_MINI} --kd-temp 2.5 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_STU} --kd-unlabeled-weight 0.28 \
  --py-aux-weight 0.32 --head-dim 256 --py-d-model 256 --dropout 0.16 --weight-decay 0.02 --llrd 0.92 \
  --lr ${mini_lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_MINI} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_MINI} --out onnx_v12_exp/${NAME_MINI} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_MINI} --drop-fp32 && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_MINI} --name ${NAME_MINI} --baseline mini --onnx-dir onnx_v12_exp/${NAME_MINI}"
  )
}

cmd_tiny_h288() {
  local lr="${LR_OVERRIDE:-8.0e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-4.5}"
  BACKBONES+=(minirbt-h288)
  PULLS+=("${CKPT_T288}" "onnx_v12_exp/${NAME_T288}")
  CMDS+=(
    "echo '=== [Wave 3 / Tiny A] ${NAME_T288} (6L minirbt-h288, TAKD + Hint KD + <=18MB INT8 ONNX topk=${ONNX_TOPK_TINY288}) ===' && \
python3 scripts/train_gemini_v1.py --base data/minirbt-h288 --out ${CKPT_T288} ${COMMON_STR}${TINY_HOMO_STR} \
  --batch-size \${BSSTU} --grad-accum \${GASTU} \
  --teachers ${TEACHERS_TAKD_REMOTE[*]} --teacher-weights ${TW_TAKD} \
  --kd-alpha ${KD_ALPHA_TINY} --kd-temp 2.5 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_STU} --kd-unlabeled-weight 0.32 \
  --py-aux-weight 0.34 --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_TINY} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_T288} --out onnx_v12_exp/${NAME_T288} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_TINY288} --drop-fp32 && \
$(check_tiny_mb_cmd "onnx_v12_exp/${NAME_T288}/model.int8.onnx") && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T288} --name ${NAME_T288} --baseline tiny --onnx-dir onnx_v12_exp/${NAME_T288}"
  )
}

cmd_tiny_h256() {
  local lr="${LR_OVERRIDE:-8.0e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-4.5}"
  BACKBONES+=(minirbt-h256)
  PULLS+=("${CKPT_T256}" "onnx_v12_exp/${NAME_T256}")
  CMDS+=(
    "echo '=== [Wave 3 / Tiny B] ${NAME_T256} (6L minirbt-h256, TAKD + Hint KD + <=18MB INT8 ONNX topk=${ONNX_TOPK_TINY256}) ===' && \
python3 scripts/train_gemini_v1.py --base data/minirbt-h256 --out ${CKPT_T256} ${COMMON_STR}${TINY_HOMO_STR} \
  --batch-size \${BSSTU} --grad-accum \${GASTU} \
  --teachers ${TEACHERS_TAKD_REMOTE[*]} --teacher-weights ${TW_TAKD} \
  --kd-alpha ${KD_ALPHA_TINY} --kd-temp 2.5 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_STU} --kd-unlabeled-weight 0.32 \
  --py-aux-weight 0.34 --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
  --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_TINY} --seed ${SEED}${EXTRA_TR_STR} && \
python3 scripts/export_onnx_int8.py --model ${CKPT_T256} --out onnx_v12_exp/${NAME_T256} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_TINY256} --drop-fp32 && \
$(check_tiny_mb_cmd "onnx_v12_exp/${NAME_T256}/model.int8.onnx") && \
python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T256} --name ${NAME_T256} --baseline tiny --onnx-dir onnx_v12_exp/${NAME_T256}"
  )
}

cmd_tiny_h256_guarded() {
  local lr="${LR_OVERRIDE:-8.0e-5}"
  local hlm="${HEAD_LR_MULT_OVERRIDE:-4.5}"
  local guard_expr
  guard_expr="$(clock_guard_skip_expr "onnx_v12_exp/${NAME_T288}/model.int8.onnx")"
  BACKBONES+=(minirbt-h256)
  PULLS+=("${CKPT_T256}" "onnx_v12_exp/${NAME_T256}")
  CMDS+=(
    "if ${guard_expr}; then \
  echo '[CLOCK GUARD] Past ${DEADLINE_HHMM} UTC+8 and ${NAME_T288} <= 18.0 MB passed; skipping ${NAME_T256} to honor hard stop!'; \
else \
  echo '=== [Wave 3 / Tiny B] ${NAME_T256} (6L minirbt-h256, TAKD + Hint KD + <=18MB INT8 ONNX topk=${ONNX_TOPK_TINY256}) ===' && \
  python3 scripts/train_gemini_v1.py --base data/minirbt-h256 --out ${CKPT_T256} ${COMMON_STR}${TINY_HOMO_STR} \
    --batch-size \${BSSTU} --grad-accum \${GASTU} \
    --teachers ${TEACHERS_TAKD_REMOTE[*]} --teacher-weights ${TW_TAKD} \
    --kd-alpha ${KD_ALPHA_TINY} --kd-temp 2.5 --kd-temp-bin ${KD_TEMP_BIN} --kd-agree-gate --hint-kd-weight ${HINT_KD_STU} --kd-unlabeled-weight 0.32 \
    --py-aux-weight 0.34 --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92 \
    --lr ${lr} --head-lr-mult ${hlm} --epochs ${EPOCHS_TINY} --seed ${SEED}${EXTRA_TR_STR} && \
  python3 scripts/export_onnx_int8.py --model ${CKPT_T256} --out onnx_v12_exp/${NAME_T256} --per-channel --smoothquant --auto-fp32-topk ${ONNX_TOPK_TINY256} --drop-fp32 && \
  $(check_tiny_mb_cmd "onnx_v12_exp/${NAME_T256}/model.int8.onnx") && \
  python3 scripts/colab_v12/eval_v12_suite.py --model ${CKPT_T256} --name ${NAME_T256} --baseline tiny --onnx-dir onnx_v12_exp/${NAME_T256}; \
fi"
  )
}

cmd_onnx_all() {
  UPLOADS=()
  PULLS+=(onnx_v12_exp)
  local found=0
  for spec in \
    "${CKPT_LITE}:${NAME_LITE}:lite:--auto-fp32-topk ${ONNX_TOPK_LITE} --drop-fp32:0" \
    "${CKPT_MINI}:${NAME_MINI}:mini:--auto-fp32-topk ${ONNX_TOPK_MINI} --drop-fp32:0" \
    "${CKPT_T288}:${NAME_T288}:tiny:--auto-fp32-topk ${ONNX_TOPK_TINY288} --drop-fp32:1" \
    "${CKPT_T256}:${NAME_T256}:tiny:--auto-fp32-topk ${ONNX_TOPK_TINY256} --drop-fp32:1"
  do
    IFS=':' read -r ck nm base_lbl sq_k is_tiny <<< "${spec}"
    if [[ "${DRY_RUN}" == "1" || -f "${ck}/model.safetensors" ]]; then
      UPLOADS+=("${ck}:onnx_src/${nm}")
      found=1
      local guard=""
      [[ "${is_tiny}" == "1" ]] && guard=" && $(check_tiny_mb_cmd "onnx_v12_exp/${nm}/model.int8.onnx")"
      CMDS+=(
        "echo '=== [ONNX + HF Export] ${nm} ===' && \
python3 scripts/export_onnx_int8.py --model onnx_src/${nm} --out onnx_v12_exp/${nm} --per-channel --smoothquant ${sq_k}${guard} && \
python3 scripts/export_hf_bundle.py --src onnx_src/${nm} --out /tmp/hf_check_${nm} && rm -rf /tmp/hf_check_${nm} && \
python3 scripts/colab_v12/eval_v12_suite.py --model onnx_src/${nm} --name ${nm}_onnx --baseline ${base_lbl} --quick --onnx-dir onnx_v12_exp/${nm}"
      )
    fi
  done
  if [[ "${found}" == "0" ]]; then
    echo "ERROR: No checkpoints found under checkpoints_v12_exp/ for onnx_all." >&2
    exit 1
  fi
}

case "${STAGE}" in
  t_roberta)
    cmd_t_roberta
    ;;
  t_macbert)
    cmd_t_macbert
    ;;
  t_lert)
    cmd_t_lert
    ;;
  teachers)
    cmd_t_roberta
    if [[ "${TEACHER_PAIR}" == "roberta_lert" ]]; then
      cmd_t_lert
    elif [[ "${TEACHER_PAIR}" == "all3" ]]; then
      cmd_t_macbert
      cmd_t_lert
    else
      cmd_t_macbert
    fi
    ;;
  flagship24)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_flagship24
    ;;
  flagship24_lert)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_flagship24_lert
    ;;
  lite)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_lite
    ;;
  lite_c1)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_lite_c1
    ;;
  lite_c2)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_lite_c2
    ;;
  lite_bakeoff)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    cmd_lite_c1
    cmd_lite_c2
    ;;
  mini)
    require_local_ckpts "${TEACHERS_TAKD_LOCAL[@]}"
    cmd_mini
    ;;
  tiny_h288)
    require_local_ckpts "${TEACHERS_TAKD_LOCAL[@]}"
    cmd_tiny_h288
    ;;
  tiny_h256)
    require_local_ckpts "${TEACHERS_TAKD_LOCAL[@]}"
    cmd_tiny_h256
    ;;
  lite_mini)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    TEACHERS_TAKD_REMOTE=("${TEACHERS_TAKD_REMOTE_CHAINED[@]}")
    cmd_lite
    cmd_mini
    ;;
  tiny_pair)
    require_local_ckpts "${TEACHERS_TAKD_LOCAL[@]}"
    cmd_tiny_h288
    cmd_tiny_h256_guarded
    ;;
  students)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    TEACHERS_TAKD_REMOTE=("${TEACHERS_TAKD_REMOTE_CHAINED[@]}")
    cmd_lite
    cmd_mini
    cmd_tiny_h288
    cmd_tiny_h256_guarded
    ;;
  mini_tiny_3t)
    require_local_ckpts "${TEACHERS_24L_LOCAL[@]}"
    TEACHERS_TAKD_REMOTE=("${TEACHERS_24L_REMOTE[@]}")
    TW_TAKD="${TW_LITE}"
    cmd_mini
    cmd_tiny_h288
    cmd_tiny_h256_guarded
    ;;
  onnx_all)
    cmd_onnx_all
    ;;
  *)
    echo "ERROR: Unknown stage '${STAGE}'." >&2
    exit 2
    ;;
esac

# macOS bash 3.2 safe deduplication (no `local -n`)
UNIQUE_BB=()
for item in "${BACKBONES[@]:-}"; do
  [[ -z "${item}" ]] && continue
  seen=0
  for u in "${UNIQUE_BB[@]:-}"; do [[ "${u}" == "${item}" ]] && seen=1 && break; done
  [[ "${seen}" == "0" ]] && UNIQUE_BB+=("${item}")
done

UNIQUE_UP=()
for item in "${UPLOADS[@]:-}"; do
  [[ -z "${item}" ]] && continue
  seen=0
  for u in "${UNIQUE_UP[@]:-}"; do [[ "${u}" == "${item}" ]] && seen=1 && break; done
  [[ "${seen}" == "0" ]] && UNIQUE_UP+=("${item}")
done

UNIQUE_PULL=()
for item in "${PULLS[@]:-}"; do
  [[ -z "${item}" ]] && continue
  seen=0
  for u in "${UNIQUE_PULL[@]:-}"; do [[ "${u}" == "${item}" ]] && seen=1 && break; done
  [[ "${seen}" == "0" ]] && UNIQUE_PULL+=("${item}")
done

REMOTE_CMD="${AUTO_BS_WAVE3}"
for sl in "${SYMLINK_VM_TEACHERS[@]:-}"; do
  [[ -z "${sl}" ]] && continue
  sl_src="${sl%%:*}"
  sl_dst="${sl#*:}"
  REMOTE_CMD="${REMOTE_CMD} && mkdir -p teachers_in && ln -sfn \"\$(pwd)/${sl_src}\" \"${sl_dst}\""
done
REMOTE_CMD="${REMOTE_CMD} && python3 scripts/v12_data/audit_v12_leakage.py"
for c in "${CMDS[@]}"; do
  REMOTE_CMD="${REMOTE_CMD} && ${c}"
done

RUNNER_ARGS=(
  python3 scripts/colab_v12/runner.py
  --data-profile full
  -s "${SESSION}"
  --config "${CFG_PATH}"
  --no-default-pull
  --log-file "${LOG_PATH}"
)
if [[ -n "${ATTACH_ENDPOINT}" ]]; then
  RUNNER_ARGS+=(--attach-endpoint "${ATTACH_ENDPOINT}")
elif [[ -n "${ATTACH_GPU}" ]]; then
  RUNNER_ARGS+=(--attach-gpu "${ATTACH_GPU}")
else
  RUNNER_ARGS+=(--gpu "${GPU}" --alloc-timeout "${ALLOC_TIMEOUT}")
  if [[ "${HIGH_MEM}" == "1" ]]; then
    RUNNER_ARGS+=(--high-mem)
  fi
  if [[ -n "${FALLBACK_GPU}" ]]; then
    # shellcheck disable=SC2206
    FB_ARR=(${FALLBACK_GPU})
    RUNNER_ARGS+=(--fallback-gpu "${FB_ARR[@]}")
  fi
fi
if [[ "${KEEP_VM}" == "1" ]]; then
  RUNNER_ARGS+=(--keep)
fi
if [[ "${SKIP_BUNDLE_IF_FRESH}" == "1" ]]; then
  RUNNER_ARGS+=(--skip-bundle-if-fresh)
fi
if [[ "${FAST_TEACHER_UPLOAD}" == "1" && "${#UNIQUE_UP[@]}" -gt 1 ]]; then
  RUNNER_ARGS+=(--upload-workers 4 --bf16-upload-safetensors)
fi
for bb in "${UNIQUE_BB[@]:-}"; do
  [[ -n "${bb}" ]] && RUNNER_ARGS+=(--hf-backbone "${bb}")
done
for up in "${UNIQUE_UP[@]:-}"; do
  [[ -n "${up}" ]] && RUNNER_ARGS+=(--upload-path "${up}")
done
for pl in "${UNIQUE_PULL[@]:-}"; do
  [[ -n "${pl}" ]] && RUNNER_ARGS+=(--pull "${pl}")
done
if [[ -n "${EXTRA_RUNNER_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EX_ARR=(${EXTRA_RUNNER_ARGS})
  RUNNER_ARGS+=("${EX_ARR[@]}")
fi
RUNNER_ARGS+=(--cmd "${REMOTE_CMD}")

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== DRY RUN (Wave 3 stage=${STAGE}, session=${SESSION}, cfg=${CFG_PATH}, log=${LOG_PATH}) ==="
  printf '%q ' "${RUNNER_ARGS[@]}"
  echo ""
  exit 0
fi

exec "${RUNNER_ARGS[@]}"
