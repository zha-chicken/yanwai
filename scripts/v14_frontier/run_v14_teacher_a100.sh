#!/usr/bin/env bash
# Operation Santa Yanwai (`yanwai-santa-teacher-*`) — 100% Apache-2.0 Super-Teacher A100 Launcher
# (`--v14 --keep` ALWAYS ON — NEVER stops A100, NEVER overwrites v11/v12/v13 or Santa-8B v1!)
#
# Profiles:
#   - MODEL_PROFILE=qwen14b  (Slot #3 80GB A100 High-RAM):
#       Qwen/Qwen3-14B (Apache-2.0), NATIVE BF16 Bidirectional LoRA (r=32, alpha=32, lr=5e-5, head_lr=2.5e-4,
#       warmup=12%, bs=64x1, grad_ckpt, per-layer F.layer_norm, smooth_l1, multi-pair+event ctx_flip, surf_inv=0.25)
#       -> checkpoints_v14_exp/yanwai-santa-teacher-14b
#       -> Hot-VRAM exports:
#            /tmp/kd_cache_v14/yanwai-santa-teacher-14b_train.npz           (120,415 base)
#            /tmp/kd_cache_v14/yanwai-santa-teacher-14b_pragmatics_pack_v2.npz
#            /tmp/kd_cache_v14/yanwai-santa-teacher-14b_lccc_balanced_mix.npz (69,313 pure 14B)
#            /tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz     (0.45 14B + 0.30 8B + 0.25 v13 Tri-T!)
#       * 80GB A100: native BF16 (~45-48 GB / 80 GB VRAM, ~1.9-2.2h total end-to-end!)
#       * 40GB A100: auto-falls back to 4-bit NF4 QLoRA (--qlora-4bit)
#   - MODEL_PROFILE=emb8b    (40GB or 80GB A100):
#       Qwen/Qwen3-Embedding-8B (Apache-2.0), causal BF16 LoRA r=32 -> checkpoints_v14_exp/yanwai-santa-teacher-8b
#   - MODEL_PROFILE=qwen8b   :
#       Qwen/Qwen3-8B (Apache-2.0), causal/bidirectional BF16 LoRA -> checkpoints_v14_exp/yanwai-santa-teacher-8b-gen
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-ass1c0-wajdlms6nqcz}"
MODEL_PROFILE="${MODEL_PROFILE:-qwen14b}"
EPOCHS="${EPOCHS:-1}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-32}"
QLORA_4BIT="${QLORA_4BIT:-auto}"   # auto | 0 | 1
CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR:-0.045}"
LCCC_MIX="${LCCC_MIX:-reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz}"
LCCC_V13_NPZ="${LCCC_V13_NPZ:-reports/v14_exp/v14_lccc_balanced_mix.npz}"
LCCC_SANTA8B_NPZ="${LCCC_SANTA8B_NPZ:-reports/v14_exp/teacher_audit/yanwai-santa-teacher-8b_lccc_balanced_mix.npz}"
FUSE_LCCC="${FUSE_LCCC:-1}"

case "${MODEL_PROFILE}" in
  qwen14b)
    BASE_LOCAL="data/qwen3-14b"
    BASE_HF_ID="Qwen/Qwen3-14B"
    CKPT_NAME="${CKPT_NAME_OVERRIDE:-yanwai-santa-teacher-14b}"
    ATTN_MODE="${ATTN_MODE:-bidirectional}"
    BATCH_SIZE="${BATCH_SIZE:-64}"
    GRAD_ACCUM="${GRAD_ACCUM:-1}"
    LR_LORA="${LR_LORA:-5.0e-5}"
    LR_HEAD="${LR_HEAD:-2.5e-4}"
    WARMUP_RATIO="${WARMUP_RATIO:-0.12}"
    SURF_INV_WEIGHT="${SURF_INV_WEIGHT:-0.25}"
    CONTRASTIVE_REPEATS="${CONTRASTIVE_REPEATS:-3}"
    EVENT_REPEATS="${EVENT_REPEATS:-5}"
    PRAG_PACK="${PRAG_PACK:-reports/v14_exp/v14_pragmatics_pack_v2.jsonl}"
    WALL_TIMEOUT="${WALL_TIMEOUT:-14400}"
    MIN_FREE_DISK_GB=45
    ;;
  emb8b)
    BASE_LOCAL="data/qwen3-emb-8b"
    BASE_HF_ID="Qwen/Qwen3-Embedding-8B"
    CKPT_NAME="${CKPT_NAME_OVERRIDE:-yanwai-santa-teacher-8b}"
    ATTN_MODE="${ATTN_MODE:-causal}"
    BATCH_SIZE="${BATCH_SIZE:-48}"
    GRAD_ACCUM="${GRAD_ACCUM:-1}"
    LR_LORA="${LR_LORA:-7.0e-5}"
    LR_HEAD="${LR_HEAD:-3.0e-4}"
    WARMUP_RATIO="${WARMUP_RATIO:-0.10}"
    SURF_INV_WEIGHT="${SURF_INV_WEIGHT:-0.20}"
    CONTRASTIVE_REPEATS="${CONTRASTIVE_REPEATS:-4}"
    EVENT_REPEATS="${EVENT_REPEATS:-6}"
    PRAG_PACK="${PRAG_PACK:-reports/v14_exp/v14_pragmatics_pack.jsonl}"
    WALL_TIMEOUT="${WALL_TIMEOUT:-10800}"
    MIN_FREE_DISK_GB=25
    ;;
  qwen8b)
    BASE_LOCAL="data/qwen3-8b"
    BASE_HF_ID="Qwen/Qwen3-8B"
    CKPT_NAME="${CKPT_NAME_OVERRIDE:-yanwai-santa-teacher-8b-gen}"
    ATTN_MODE="${ATTN_MODE:-bidirectional}"
    BATCH_SIZE="${BATCH_SIZE:-48}"
    GRAD_ACCUM="${GRAD_ACCUM:-1}"
    LR_LORA="${LR_LORA:-7.0e-5}"
    LR_HEAD="${LR_HEAD:-3.0e-4}"
    WARMUP_RATIO="${WARMUP_RATIO:-0.12}"
    SURF_INV_WEIGHT="${SURF_INV_WEIGHT:-0.25}"
    CONTRASTIVE_REPEATS="${CONTRASTIVE_REPEATS:-4}"
    EVENT_REPEATS="${EVENT_REPEATS:-6}"
    PRAG_PACK="${PRAG_PACK:-reports/v14_exp/v14_pragmatics_pack_v2.jsonl}"
    WALL_TIMEOUT="${WALL_TIMEOUT:-10800}"
    MIN_FREE_DISK_GB=25
    ;;
  *)
    echo "FATAL: Unknown MODEL_PROFILE=${MODEL_PROFILE} (choose qwen14b | emb8b | qwen8b)" >&2
    exit 1
    ;;
esac

# Clean fallback if v2 pragmatics pack not built yet during local dry-run
if [[ ! -f "${PRAG_PACK}" && -f "reports/v14_exp/v14_pragmatics_pack.jsonl" ]]; then
  PRAG_PACK="reports/v14_exp/v14_pragmatics_pack.jsonl"
fi

SESSION="${SESSION:-santa-teacher-${MODEL_PROFILE}}"
mkdir -p reports/v14_exp/teacher_audit checkpoints_v14_exp

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

UPLOAD_ARGS=()
for p in \
  "${PRAG_PACK}" \
  "${LCCC_MIX}" \
  "${LCCC_V13_NPZ}" \
  "${LCCC_SANTA8B_NPZ}" \
  "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json" \
  "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json"; do
  if [[ -f "${p}" ]]; then
    UPLOAD_ARGS+=(--upload-path "${p}:${p}")
  fi
done

PRAG_STEM=$(basename "${PRAG_PACK}" .jsonl)

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
T0=\$(date +%s)
echo "=== [SANTA TEACHER PREFLIGHT] Hardware & Disk ==="
# Clean up any leftover python3 train_v14_teacher_llm.py (match comm==python3 ONLY; never bash wrapper!)
ps -eo pid=,comm=,args= | awk '\$2 ~ /^python/ && \$0 ~ /train_v14_teacher_llm\.py/ {print \$1}' | xargs -r kill 2>/dev/null || true
sleep 1
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
VRAM_MB=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
FREE_GB=\$(df -BG /content | awk 'NR==2 {gsub(/G/, "", \$4); print \$4}')
df -h /content | tail -n 1
echo "  Detected GPU VRAM=\${VRAM_MB} MiB | Free /content=\${FREE_GB} GB | Profile=${MODEL_PROFILE} (${BASE_HF_ID}) | Ckpt=${CKPT_NAME} | Attn=${ATTN_MODE}"

mkdir -p checkpoints_v14_exp reports/v14_exp/teacher_audit /tmp/kd_cache_v14

# Auto-select BF16 vs 4-bit NF4 QLoRA (80GB A100 uses native BF16 for 14B!)
USE_QLORA=0
if [[ "${QLORA_4BIT}" == "1" ]]; then
  USE_QLORA=1
elif [[ "${QLORA_4BIT}" == "auto" ]]; then
  if [[ "${MODEL_PROFILE}" == "qwen14b" && "\${VRAM_MB}" -lt 70000 ]]; then
    USE_QLORA=1
  fi
fi
QLORA_FLAG=""
if [[ "\${USE_QLORA}" == "1" ]]; then
  QLORA_FLAG="--qlora-4bit"
  echo "  [QLoRA] Enabling 4-bit NF4 QLoRA (bitsandbytes) for VRAM=\${VRAM_MB} MiB"
else
  echo "  [BF16] Using native BF16 LoRA + grad_ckpt for VRAM=\${VRAM_MB} MiB"
fi

# Verify certified data packs
for req in \
  "cl_v2_in/SexComment_clean_v2.csv" \
  "${PRAG_PACK}" \
  "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"; do
  test -e "\${req}" || { echo "FATAL: Missing required file \${req}"; exit 1; }
done

# Use pre-warmed backbone if present; check disk & download Apache-2.0 HF snapshot otherwise (~29 GB for 14B)
if [[ ! -f "${BASE_LOCAL}/config.json" ]]; then
  if [[ "\${FREE_GB}" -lt ${MIN_FREE_DISK_GB} ]]; then
    echo "FATAL: Only \${FREE_GB} GB free on /content, need >= ${MIN_FREE_DISK_GB} GB for ${BASE_HF_ID}!" >&2
    exit 1
  fi
  echo "=== [DOWNLOAD] Fetching ${BASE_HF_ID} -> ${BASE_LOCAL} (Apache-2.0, free=\${FREE_GB}GB) ==="
  python3 -u -c "
import time
from huggingface_hub import snapshot_download
t0 = time.monotonic()
snapshot_download(repo_id='${BASE_HF_ID}', local_dir='${BASE_LOCAL}', ignore_patterns=['*.msgpack', '*.h5', 'original/*'])
print(f'Download complete: ${BASE_LOCAL} in {time.monotonic()-t0:.1f}s', flush=True)
"
  df -h /content | tail -n 1
else
  echo "  [PRE-WARM HIT] Reusing local Apache-2.0 backbone ${BASE_LOCAL}"
fi

# Build certified 0-NC + 0-DeepSeek extra pack list
EXTRA_FLAGS=()
for jp in \
  "${PRAG_PACK}" \
  "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
  "reports/v13_exp/synth_cf_v2_verified.jsonl" \
  "reports/v13_exp/zero_nc_parity_pack.jsonl"; do
  if [[ -f "\${jp}" ]]; then
    EXTRA_FLAGS+=(--v14-extra-jsonl "\${jp}")
  fi
done

BASE_KD_OUT="/tmp/kd_cache_v14/${CKPT_NAME}_train.npz"
PRAG_KD_OUT="/tmp/kd_cache_v14/${CKPT_NAME}_${PRAG_STEM}.npz"
LCCC_KD_OUT="/tmp/kd_cache_v14/${CKPT_NAME}_lccc_balanced_mix.npz"

SCORE_FLAGS=(
  --export-base-kd-dir "\${BASE_KD_OUT}"
  --score-pack "${PRAG_PACK}:\${PRAG_KD_OUT}"
)
if [[ -f "${LCCC_MIX}" ]]; then
  SCORE_FLAGS+=(--score-pack "${LCCC_MIX}:\${LCCC_KD_OUT}")
fi

# Auto-scale batch size if running 14B on 40GB fallback
RUN_BS=${BATCH_SIZE}
RUN_GA=${GRAD_ACCUM}
if [[ "${MODEL_PROFILE}" == "qwen14b" && "\${VRAM_MB}" -lt 70000 ]]; then
  RUN_BS=24
  RUN_GA=2
fi

echo "================================================================================"
echo "=== [STEP 1/3] Training ${CKPT_NAME} (${BASE_HF_ID}, ${ATTN_MODE}) + Hot-VRAM KD Export ==="
echo "================================================================================"
python3 -u scripts/v14_frontier/train_v14_teacher_llm.py \
  --base "${BASE_LOCAL}" \
  --base-model-id "${BASE_HF_ID}" \
  --out "checkpoints_v14_exp/${CKPT_NAME}" \
  --attn-mode "${ATTN_MODE}" \
  \${QLORA_FLAG} \
  --lora-r ${LORA_R} --lora-alpha ${LORA_ALPHA} --lora-dropout 0.05 \
  --pool-dim 1024 --head-dim 512 --top-k-layers 6 --sharp-temp 0.5 \
  --max-len 288 --batch-size \${RUN_BS} --grad-accum \${RUN_GA} --grad-ckpt \
  --epochs ${EPOCHS} \
  --lr ${LR_LORA} --head-lr ${LR_HEAD} --warmup-ratio ${WARMUP_RATIO} \
  --weight-decay 0.02 --ema 0.995 --seed 42 \
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
  "\${EXTRA_FLAGS[@]}" \
  --v14-extra-repeats 1 --contrastive-repeats ${CONTRASTIVE_REPEATS} --event-repeats ${EVENT_REPEATS} \
  --focal-gamma 0.5 --surf-route-weight 0.14 --covert-route-weight 0.24 \
  --ctx-flip-margin-weight 0.35 --prag-margin-weight 0.25 --prag-align-weight 0.25 \
  --surf-inv-weight ${SURF_INV_WEIGHT} --cloak-align-weight 0.30 --bce-smooth 0.02 \
  --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} --event-surf-floor 0.62 \
  "\${SCORE_FLAGS[@]}"

echo "================================================================================"
echo "=== [STEP 2/3] Staging Compact KD Caches + LCCC Mega-Fusion & Integrity Check ==="
echo "================================================================================"
cp "\${BASE_KD_OUT}" "reports/v14_exp/teacher_audit/${CKPT_NAME}_train.npz"
cp "\${PRAG_KD_OUT}" "reports/v14_exp/teacher_audit/${CKPT_NAME}_${PRAG_STEM}.npz"
if [[ -f "\${LCCC_KD_OUT}" ]]; then
  cp "\${LCCC_KD_OUT}" "reports/v14_exp/teacher_audit/${CKPT_NAME}_lccc_balanced_mix.npz"
  if [[ "${FUSE_LCCC}" == "1" ]]; then
    if [[ "${MODEL_PROFILE}" == "qwen14b" && -f "${LCCC_SANTA8B_NPZ}" && -f "${LCCC_V13_NPZ}" ]]; then
      echo "  [MEGA-FUSION] Fusing 0.45 ${CKPT_NAME} + 0.30 Santa-8B + 0.25 v13 Tri-Teacher on 69K MIT LCCC Mix..."
      python3 -u scripts/v13_frontier/kd_fuse_cache.py \
        --inputs "\${LCCC_KD_OUT}" "${LCCC_SANTA8B_NPZ}" "${LCCC_V13_NPZ}" \
        --weights 0.45 0.30 0.25 \
        --mode logit_zscore \
        --out "/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz" \
        --report-out "reports/v14_exp/teacher_audit/${CKPT_NAME}_lccc_megafusion_report.json"
      cp "/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa14b_fused.npz" "reports/v14_exp/teacher_audit/v14_lccc_balanced_mix_santa14b_fused.npz"
    elif [[ -f "${LCCC_V13_NPZ}" ]]; then
      echo "  [SUPER-FUSION] Fusing 0.60 ${CKPT_NAME} + 0.40 v13 Tri-Teacher on 69K MIT LCCC Mix..."
      python3 -u scripts/v13_frontier/kd_fuse_cache.py \
        --inputs "\${LCCC_KD_OUT}" "${LCCC_V13_NPZ}" \
        --weights 0.60 0.40 \
        --mode logit_zscore \
        --out "/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz" \
        --report-out "reports/v14_exp/teacher_audit/${CKPT_NAME}_lccc_fusion_report.json"
      cp "/tmp/kd_cache_v14/v14_lccc_balanced_mix_santa_fused.npz" "reports/v14_exp/teacher_audit/v14_lccc_balanced_mix_santa_fused.npz"
    fi
  fi
fi

python3 -u -c "
import numpy as np
from pathlib import Path
for p in sorted(Path('reports/v14_exp/teacher_audit').glob('*.npz')):
    with np.load(str(p), allow_pickle=True) as z:
        nans = sum(int(not np.isfinite(z[k]).all()) for k in ('emo','sarc','host','surf'))
        assert nans == 0, f'NaN found in {p}'
        sha = str(z['rows_sha1'].item())[:12] if 'rows_sha1' in z.files else '-'
        mpc = float(z['p_comb'].mean()) if 'p_comb' in z.files else -1.0
        print(f'  [NPZ OK] {p.name:52s} N={z[\"surf\"].shape[0]:6d} nans=0 mean_p_comb={mpc:.4f} sha1={sha}', flush=True)
"
ls -lh /tmp/kd_cache_v14/ reports/v14_exp/teacher_audit/

echo "================================================================================"
echo "=== [STEP 3/3] Full Single-Load Audit (7 Suites + 143 R1 + 119 Adaptive Breaks) ==="
echo "================================================================================"
EVAL_BS=128
if [[ "\${VRAM_MB}" -lt 70000 ]]; then
  EVAL_BS=48
fi
python3 -u scripts/v14_frontier/eval_v14_teacher.py \
  --model "checkpoints_v14_exp/${CKPT_NAME}" \
  --name "${CKPT_NAME}" \
  --base-override "${BASE_LOCAL}" \
  \${QLORA_FLAG} \
  --batch-size \${EVAL_BS} \
  --out-dir reports/v14_exp/teacher_audit

cp "checkpoints_v14_exp/${CKPT_NAME}/metadata.json" "reports/v14_exp/teacher_audit/${CKPT_NAME}_metadata.json"
cp "checkpoints_v14_exp/${CKPT_NAME}/kd_export_manifest.json" "reports/v14_exp/teacher_audit/${CKPT_NAME}_kd_export_manifest.json" 2>/dev/null || true
ELAP=\$(( \$(date +%s) - T0 ))
echo "=== [SANTA SUPER-TEACHER ALL DONE] ${CKPT_NAME} finished cleanly in \${ELAP}s (\$((ELAP/60))m) ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --keep \
  -s "${SESSION}" --config "/tmp/colab_${SESSION}.json" \
  --v14 --no-default-pull --pull-all --data-profile none --skip-pip \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 2 --download-workers 1 --chunk-mb 4 --pull-chunk-mb 4 \
  ${UPLOAD_ARGS[@]+"${UPLOAD_ARGS[@]}"} \
  --pull "checkpoints_v14_exp/${CKPT_NAME}" \
  --pull "reports/v14_exp/teacher_audit" \
  --wall-timeout "${WALL_TIMEOUT}" \
  --log-file "reports/v14_exp/teacher_audit/a100_${CKPT_NAME}_run.log" \
  --cmd "${REMOTE_CMD}"
