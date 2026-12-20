#!/usr/bin/env bash
# ==============================================================================
# Yanwai v12 — Colab GPU Wave 2 Controlled 12L Ablations (A0 vs A1 vs A2)
#
# Strict 1-GPU Concurrency Protocol (#30):
#   - Chains selected ablations sequentially on ONE Colab T4 --high-mem VM
#     (zero re-upload / pip-install waste, guaranteed `colab stop` via runner.py).
#   - 100% Apache-2.0 / MIT commercial-clean; ZERO CC BY-NC; ZERO test leakage.
#   - NEVER touches checkpoints/yanwai-v11*, hf_bundles/, or bilibili_toy/.
#
# Controlled Ablation Matrix (identical CL-v2 + SWSR-clean data, losses & cal):
#   A0 (v12_a0_fv12_mac)  : macbert-base, fv=12 (isolates CL-v2 + v12 data/loss/cal lift vs v11-lite)
#   A1 (v12_a1_fv13_mac)  : macbert-base, fv=13 (isolates pure fv=13 arch lift vs A0)
#   A2 (v12_a2_fv13_lert) : lert-base,    fv=13 (isolates Apache-2.0 LERT-base backbone lift vs A1)
#
# Usage:
#   bash scripts/v12_arch/run_wave2_ablations.sh all        # Run A0 -> A1 -> A2 chained on 1 VM
#   bash scripts/v12_arch/run_wave2_ablations.sh a1         # Run single ablation (a0|a1|a2|a1_a2)
#   DRY_RUN=1 bash scripts/v12_arch/run_wave2_ablations.sh all   # Print exact command without launching
#   GPU=A100 FALLBACK_GPU="L4 T4" bash scripts/v12_arch/run_wave2_ablations.sh all
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

TARGET="${1:-all}"
DRY_RUN="${DRY_RUN:-0}"
GPU="${GPU:-A100}"
FALLBACK_GPU="${FALLBACK_GPU:-H100 L4 T4}"
ALLOC_TIMEOUT="${ALLOC_TIMEOUT:-35}"
HIGH_MEM="${HIGH_MEM:-1}"
ATTACH_GPU="${ATTACH_GPU:-}"
ATTACH_ENDPOINT="${ATTACH_ENDPOINT:-}"
KEEP_VM="${KEEP_VM:-0}"
SKIP_BUNDLE_IF_FRESH="${SKIP_BUNDLE_IF_FRESH:-0}"
EXTRA_RUNNER_ARGS="${EXTRA_RUNNER_ARGS:-}"
CL_V2_DIR="${CL_V2_DIR:-reports/v12_exp/cl_v2_data}"
RUN_ONNX="${RUN_ONNX:-1}"
EPOCHS="${EPOCHS:-4}"
SEED="${SEED:-42}"

case "${TARGET}" in
  a0|a1|a2|a1_a2|all) ;;
  *)
    echo "ERROR: Unknown target '${TARGET}'. Expected one of: a0, a1, a2, a1_a2, all" >&2
    exit 2
    ;;
esac

if [[ "${DRY_RUN}" != "1" ]]; then
  for req in "${CL_V2_DIR}/train_clean_v2.csv" "${CL_V2_DIR}/dev_clean_v2.csv" "${CL_V2_DIR}/SexComment_clean_v2.csv"; do
    if [[ ! -f "${req}" ]]; then
      echo "ERROR: Missing Wave 1 CL-v2 artifact: ${req}" >&2
      echo "Wait for Wave 1 CL-v2 to finish and pull into ${CL_V2_DIR}/ first." >&2
      exit 1
    fi
  done
fi

SESSION="v12-wave2-${TARGET//_/-}"
CFG_PATH="/tmp/colab_${SESSION}.json"
LOG_PATH="reports/v12_exp/wave2_${TARGET}.log"

# Shared v12 apples-to-apples data + loss + calibration + optimization flags
# Note: CL-v2 data is uploaded to remote `cl_v2_in/` so DEFAULT_PULL_SPECS never re-downloads it.
SHARED_V12_FLAGS=(
  --no-nc-corpora
  --synth-v12
  --glyph-aug-v12
  --cold-clean-v2 cl_v2_in
  --swsr-clean cl_v2_in/SexComment_clean_v2.csv
  --social-boost
  --with-event
  --cldr-emoji
  --ctx-invariance
  --homophone-aug
  --unstarved-noisy-or
  --focal-gamma 0.5
  --covert-route-weight 0.25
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
  --py-aux-weight 0.30
  --head-dim 384
  --dropout 0.20
  --weight-decay 0.025
  --llrd 0.92
  --lr 3.2e-5
  --head-lr-mult 4.5
  --epochs "${EPOCHS}"
  --seed "${SEED}"
)
SHARED_STR="${SHARED_V12_FLAGS[*]}"

# Remote auto-tuning snippet: bs=64/ga=1 on A100/H100 (>=35GB VRAM), bs=32/ga=2 on L4/T4 (always eff bs=64!)
AUTO_BS_12L='VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory//(1024**3)) if torch.cuda.is_available() else 0)"); if [ "$VRAM_GB" -ge 35 ]; then BS12=64; GA12=1; else BS12=32; GA12=2; fi; echo "[Wave 2 auto-batch] VRAM=${VRAM_GB}GB -> --batch-size ${BS12} --grad-accum ${GA12}"'

# Build remote chained command, minimal required HF backbones & targeted pull specs
BACKBONES=()
CMDS=()
TARGET_PULLS=(reports/v12_exp)

add_a0() {
  BACKBONES+=(macbert-base)
  TARGET_PULLS+=(checkpoints_v12_exp/v12_a0_fv12_mac)
  CMDS+=(
    "echo '=== [Wave 2 / A0] macbert-base fv=12 (CL-v2 + v12 data/loss/cal control) ===' && \
python3 scripts/train_gemini_v1.py --base data/macbert-base --out checkpoints_v12_exp/v12_a0_fv12_mac --feature-version 12 --batch-size \${BS12} --grad-accum \${GA12} ${SHARED_STR} && \
python3 scripts/colab_v12/eval_v12_suite.py --model checkpoints_v12_exp/v12_a0_fv12_mac --name v12_a0_fv12_mac --baseline lite"
  )
}

add_a1() {
  BACKBONES+=(macbert-base)
  TARGET_PULLS+=(checkpoints_v12_exp/v12_a1_fv13_mac)
  local onnx_step=""
  if [[ "${RUN_ONNX}" == "1" ]]; then
    TARGET_PULLS+=(onnx_v12_exp/v12_a1_fv13_mac)
    onnx_step=" && python3 scripts/export_onnx_int8.py --model checkpoints_v12_exp/v12_a1_fv13_mac --out onnx_v12_exp/v12_a1_fv13_mac --per-channel --smoothquant --auto-fp32-topk 2"
  fi
  CMDS+=(
    "echo '=== [Wave 2 / A1] macbert-base fv=13 (full v13 arch + hint) ===' && \
python3 scripts/train_gemini_v1.py --base data/macbert-base --out checkpoints_v12_exp/v12_a1_fv13_mac --feature-version 13 --use-v13-hint --batch-size \${BS12} --grad-accum \${GA12} ${SHARED_STR}${onnx_step} && \
python3 scripts/colab_v12/eval_v12_suite.py --model checkpoints_v12_exp/v12_a1_fv13_mac --name v12_a1_fv13_mac --baseline lite$( [[ "${RUN_ONNX}" == "1" ]] && echo ' --onnx-dir onnx_v12_exp/v12_a1_fv13_mac' || true )"
  )
}

add_a2() {
  BACKBONES+=(lert-base)
  TARGET_PULLS+=(checkpoints_v12_exp/v12_a2_fv13_lert)
  local onnx_step=""
  if [[ "${RUN_ONNX}" == "1" ]]; then
    TARGET_PULLS+=(onnx_v12_exp/v12_a2_fv13_lert)
    onnx_step=" && python3 scripts/export_onnx_int8.py --model checkpoints_v12_exp/v12_a2_fv13_lert --out onnx_v12_exp/v12_a2_fv13_lert --per-channel --smoothquant --auto-fp32-topk 2"
  fi
  CMDS+=(
    "echo '=== [Wave 2 / A2] lert-base fv=13 (Apache-2.0 LERT-base + full v13 arch) ===' && \
python3 scripts/train_gemini_v1.py --base data/lert-base --out checkpoints_v12_exp/v12_a2_fv13_lert --feature-version 13 --use-v13-hint --batch-size \${BS12} --grad-accum \${GA12} ${SHARED_STR}${onnx_step} && \
python3 scripts/colab_v12/eval_v12_suite.py --model checkpoints_v12_exp/v12_a2_fv13_lert --name v12_a2_fv13_lert --baseline lite$( [[ "${RUN_ONNX}" == "1" ]] && echo ' --onnx-dir onnx_v12_exp/v12_a2_fv13_lert' || true )"
  )
}

case "${TARGET}" in
  a0)    add_a0 ;;
  a1)    add_a1 ;;
  a2)    add_a2 ;;
  a1_a2) add_a1; add_a2 ;;
  all)   add_a0; add_a1; add_a2 ;;
esac

# Deduplicate backbone list cleanly
UNIQUE_BB=()
for bb in "${BACKBONES[@]}"; do
  seen=0
  for u in "${UNIQUE_BB[@]:-}"; do
    [[ "${u}" == "${bb}" ]] && seen=1 && break
  done
  [[ "${seen}" == "0" ]] && UNIQUE_BB+=("${bb}")
done

REMOTE_CMD="${AUTO_BS_12L} && python3 scripts/v12_data/audit_v12_leakage.py"
for c in "${CMDS[@]}"; do
  REMOTE_CMD="${REMOTE_CMD} && ${c}"
done

RUNNER_ARGS=(
  python3 scripts/colab_v12/runner.py
  --data-profile full
  -s "${SESSION}"
  --config "${CFG_PATH}"
  --upload-path "${CL_V2_DIR}:cl_v2_in"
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
for bb in "${UNIQUE_BB[@]}"; do
  RUNNER_ARGS+=(--hf-backbone "${bb}")
done
for tp in "${TARGET_PULLS[@]}"; do
  RUNNER_ARGS+=(--pull "${tp}")
done
if [[ -n "${EXTRA_RUNNER_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EX_ARR=(${EXTRA_RUNNER_ARGS})
  RUNNER_ARGS+=("${EX_ARR[@]}")
fi
RUNNER_ARGS+=(--cmd "${REMOTE_CMD}")

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== DRY RUN (Wave 2 target=${TARGET}, session=${SESSION}, cfg=${CFG_PATH}) ==="
  printf '%q ' "${RUNNER_ARGS[@]}"
  echo ""
  exit 0
fi

exec "${RUNNER_ARGS[@]}"
