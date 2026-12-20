#!/usr/bin/env bash
# Overnight Task 2C + Task 3B A100 Suite — Controlled NC Attribution & Zero-NC Parity Breakthrough
#
# High-throughput A100-80GB config (`bs=256`, `lr=1.5e-4`, `ema=0.994` -> ~3.5x faster than bs=64!)
# Reuses pre-computed `/tmp/kd_cache_v13_0nc` (Emb-4B + 4B-Bi + lite-c2) & `/tmp/kd_cache_v13_lccc_v2` (20K MIT 3T-fused).
#
# Strict Priority Order & CU/Clock Budget Guard (<= 35 CU overnight cap, auto-stop << 08:30 UTC+8):
#   Exp 1 (v13_nc_study_zero_nc_parity):  TASK 3B HERO — 100% ZERO-NC + 5-Pillar Pack + Fixed LCCC v2 + --cal-cold-dev-fpr 0.050 (5ep) + ONNX <=18MiB
#   Exp 2 (v13_nc_study_C_znc_pack):      TASK 3B ABLATION — 100% ZERO-NC + 5-Pillar Pack + --cal-cold-dev-fpr 0.050, NO LCCC (5ep) + ONNX <=18MiB
#   Exp 3 (v13_nc_study_A1_3t_0nc):       TASK 2C BASELINE — Clean 0-NC + 3T 0-NC, NO Pack, NO LCCC, cal_guard=0 (4ep)
#   Exp 4 (v13_nc_study_A2_v10_on_0nc):   TASK 2C NC-TEACHER — Exact A1 0-NC data + (0.40 Emb + 0.35 v10-lite + 0.25 lite-c2) (4ep)
#   Exp 5 (v13_nc_study_B_nc_no_v10):     TASK 2C NC-DATA (clock-guarded <= 52m elapsed) — --toy-hybrid-nc + 0% v10-lite (0.60 Emb + 0.40 lite-c2) (4ep)
#
# Safety Guarantees:
#   - ZERO touches to checkpoints/yanwai-v11*, checkpoints_v12_exp/, onnx_v12_exp/,
#     checkpoints_v13_exp/yanwai-v13-tiny-h288, checkpoints_v13_exp/yanwai-v13-toy-tiny, hf_bundles/, bilibili_toy/
#   - KEEP_VM=0 default -> runner.py AUTOMATICALLY executes `colab stop` right after pull (Active assignments: 0!)
#   - Hardened euw4a0 upload/pull flags: --upload-workers 1 --chunk-mb 4 --download-workers 1 --pull-chunk-mb 4
set -euo pipefail

cd "$(dirname "$0")/../.."

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

ENDPOINT="${ATTACH_ENDPOINT:-gpu-a100-hm-euw4a0-1k5yuwdcxgcuf}"
SESSION="${SESSION:-v13-nc-study-fast}"
KEEP_VM="${KEEP_VM:-0}"
LCCC_MAX_SCAN="${LCCC_MAX_SCAN:-300000}"
LCCC_TARGET_K="${LCCC_TARGET_K:-20000}"
CAL_COLD_DEV_FPR="${CAL_COLD_DEV_FPR:-0.050}"
MAX_ELAPSED_BEFORE_EXP5="${MAX_ELAPSED_BEFORE_EXP5:-3120}"  # 52 min from suite start (~11.4 CU)

mkdir -p reports/v13_exp/nc_impact_investigation

DRY_ARGS=()
if [[ "${DRY_RUN}" == "1" ]]; then
  DRY_ARGS=(--dry-run-bundle)
fi

KEEP_ARGS=()
if [[ "${KEEP_VM}" == "1" ]]; then
  KEEP_ARGS=(--keep)
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
SUITE_T0=\$(date +%s)

echo "=== [CLEANUP] Stopping any superseded v13_nc_study training job (preserving /tmp/kd_cache_v13_*) ==="
pkill -f "train_gemini_v1.py.*v13_nc_study_" 2>/dev/null || true
pkill -f "_colab_job_v13-nc-study-a100" 2>/dev/null || true
sleep 2
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p checkpoints_v13_exp onnx_v13_exp reports/v13_exp/nc_impact_investigation \
         /tmp/kd_cache_v13_0nc /tmp/kd_cache_v13_nc /tmp/kd_cache_v13_lccc_v2

OUT_REP="reports/v13_exp/nc_impact_investigation"
EMB_DIR="checkpoints_v13_exp/v13_qwen3_emb_4b_causal"
BI_DIR="checkpoints_v13_exp/v13_qwen3_4b_bi"
LITE_C2_DIR=\$([ -d v12_teachers_in/yanwai-v12-lite-c2 ] && echo v12_teachers_in/yanwai-v12-lite-c2 || echo checkpoints_v12_exp/yanwai-v12-lite-c2)
V10_LITE_DIR=\$([ -d v12_teachers_in/yanwai-v10-lite ] && echo v12_teachers_in/yanwai-v10-lite || echo checkpoints/yanwai-v10-lite)

echo "=== [PREFLIGHT] Verifying staged teachers, backbones & zero-NC parity pack ==="
for p in "\${EMB_DIR}" "\${BI_DIR}" "\${LITE_C2_DIR}" "\${V10_LITE_DIR}" \
         "data/minirbt-h288" "data/qwen3-emb-4b" "data/qwen3-4b" \
         "cl_v2_in/SexComment_clean_v2.csv" \
         "reports/v13_exp/synth_cf_antibias_clean.jsonl" \
         "reports/v13_exp/synth_cf_v2_verified.jsonl" \
         "reports/v13_exp/zero_nc_parity_pack.jsonl"; do
  test -e "\${p}" || { echo "FATAL: Missing required path on VM: \${p}"; exit 1; }
done
echo "  ALL preflight paths verified!"

echo "================================================================================"
echo "=== [STEP 0a] Verifying/Caching Dual-4B Zero-NC LLM Teachers (base_n=120,415) ==="
echo "================================================================================"
EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v13_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1 || true)
BI_0NC_NPZ=\$(ls /tmp/kd_cache_v13_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1 || true)
if [[ -z "\${EMB_0NC_NPZ}" || -z "\${BI_0NC_NPZ}" ]]; then
  python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
    --cold-clean-v2 cl_v2_in \
    --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
    --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
    --lccc-max-n 100 \
    --emb-ckpt "\${EMB_DIR}" \
    --emb-base data/qwen3-emb-4b \
    --bi-ckpt "\${BI_DIR}" \
    --bi-base data/qwen3-4b \
    --cache-dir /tmp/kd_cache_v13_0nc \
    --lccc-fused-out /tmp/kd_cache_v13_0nc/_dummy_lccc100.npz \
    --batch-size 128
  EMB_0NC_NPZ=\$(ls /tmp/kd_cache_v13_0nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1)
  BI_0NC_NPZ=\$(ls /tmp/kd_cache_v13_0nc/v13_qwen3_4b_bi_train_*.npz 2>/dev/null | head -n 1)
else
  echo "  [CACHE HIT] Reusing existing 0-NC 4B LLM caches!"
fi
test -f "\${EMB_0NC_NPZ}" && test -f "\${BI_0NC_NPZ}"
echo "  EMB_0NC_NPZ=\${EMB_0NC_NPZ}"
echo "  BI_0NC_NPZ=\${BI_0NC_NPZ}"

echo "================================================================================"
echo "=== [STEP 0b] Verifying/Mining Fixed LCCC v2 (${LCCC_TARGET_K} MIT) + 3T Fusion ==="
echo "================================================================================"
LCCC_V2_JSONL="/tmp/kd_cache_v13_lccc_v2/semisup_v13_mined.jsonl"
LCCC_V2_FUSED="/tmp/kd_cache_v13_lccc_v2/lccc_v2_3t_fused.npz"
if [[ ! -f "\${LCCC_V2_FUSED}" || ! -f "\${LCCC_V2_JSONL}" ]]; then
  python3 -u scripts/v13_frontier/kd_semisup_mine.py \
    --sources lccc swsr_weibo \
    --max-scan-lccc ${LCCC_MAX_SCAN} --sample-prob 0.35 \
    --hot-thresh 0.35 --uncert-low 0.12 --target-k ${LCCC_TARGET_K} \
    --coarse-model "\${LITE_C2_DIR}" \
    --teachers "\${LITE_C2_DIR}" "\${EMB_DIR}" "\${BI_DIR}" \
    --batch-size 256 \
    --out-dir /tmp/kd_cache_v13_lccc_v2

  LCCC_LITE_NPZ=\$(ls /tmp/kd_cache_v13_lccc_v2/teacher_npz/yanwai-v12-lite-c2_*.npz | head -n 1)
  LCCC_EMB_NPZ=\$(ls /tmp/kd_cache_v13_lccc_v2/teacher_npz/v13_qwen3_emb_4b_causal_*.npz | head -n 1)
  LCCC_BI_NPZ=\$(ls /tmp/kd_cache_v13_lccc_v2/teacher_npz/v13_qwen3_4b_bi_*.npz | head -n 1)
  test -f "\${LCCC_LITE_NPZ}" && test -f "\${LCCC_EMB_NPZ}" && test -f "\${LCCC_BI_NPZ}"

  python3 -u scripts/v13_frontier/kd_fuse_cache.py \
    --inputs "\${LCCC_LITE_NPZ}" "\${LCCC_EMB_NPZ}" "\${LCCC_BI_NPZ}" \
    --weights 0.35 0.35 0.30 \
    --mode logit_zscore \
    --out "\${LCCC_V2_FUSED}" | tee "\${OUT_REP}/lccc_v2_fusion.txt"
else
  echo "  [CACHE HIT] Reusing existing Fixed LCCC v2 20K + 3T fused cache!"
fi
cp /tmp/kd_cache_v13_lccc_v2/semisup_v13_audit.json "\${OUT_REP}/lccc_v2_mine_audit.json"
echo "  LCCC_V2_JSONL=\${LCCC_V2_JSONL}"
echo "  LCCC_V2_FUSED=\${LCCC_V2_FUSED}"

# High-throughput A100-80GB config: bs=256 (~3.5x faster than bs=64 on 6L h288!), sqrt-scaled lr=1.5e-4, ema=0.994
COMMON_H288=(
  --base data/minirbt-h288
  --feature-version 13
  --synth-v12 --glyph-aug-v12 --clean-view-kd
  --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv
  --social-boost --with-event --cldr-emoji --ctx-invariance --homophone-aug
  --unstarved-noisy-or --focal-gamma 0.5
  --surf-route-weight 0.14 --covert-route-weight 0.22
  --rdrop-weight 0.30 --ctx-flip-margin-weight 0.25 --surf-inv-weight 0.20
  --honest-cal --max-len 224 --bce-smooth 0.02 --ema 0.994 --eval-half-epoch
  --contrastive-repeats 16 --event-repeats 18
  --kd-alpha 0.58 --kd-temp 2.5 --kd-temp-bin 1.5 --kd-agree-gate --hint-kd-weight 0.0 --kd-unlabeled-weight 0.30
  --homo-consist 0.25 --py-aux-weight 0.34
  --head-dim 192 --py-d-model 192 --dropout 0.14 --weight-decay 0.015 --llrd 0.92
  --lr 1.5e-4 --head-lr-mult 4.5
  --batch-size 256 --grad-accum 1 --seed 42
)

eval_and_probe() {
  local NAME="\$1"
  local EXPORT_ONNX="\${2:-0}"
  local CKPT="checkpoints_v13_exp/\${NAME}"
  cp "\${CKPT}/metadata.json" "\${OUT_REP}/\${NAME}_metadata.json"
  if [[ "\${EXPORT_ONNX}" == "1" ]]; then
    echo "--- [ONNX] Exporting SmoothQuant INT8 (<= 18.00 MiB guard) for \${NAME} ---"
    python3 -u scripts/export_onnx_int8.py \
      --model "\${CKPT}" \
      --out "onnx_v13_exp/\${NAME}" \
      --per-channel --smoothquant --auto-fp32-topk 0 --drop-fp32
    python3 -c "import os, sys; p='onnx_v13_exp/\${NAME}/model.int8.onnx'; mb=os.path.getsize(p)/(1024*1024); print(f'[SIZE GUARD] {p}: {mb:.2f} MiB (budget <= 18.00 MiB)'); sys.exit(0 if mb <= 18.0 else 1)"
    cp "onnx_v13_exp/\${NAME}/onnx_benchmark.json" "\${OUT_REP}/\${NAME}_onnx.json"
  fi
  echo "--- [EVAL] 7-Suite Audit for \${NAME} ---"
  python3 -u scripts/v13_frontier/eval_v13_suite.py \
    --model "\${CKPT}" \
    --name "\${NAME}" \
    --baseline tiny --batch-size 256
  cp "reports/v13_exp/\${NAME}_metrics.json" "\${OUT_REP}/\${NAME}_metrics.json"
  cp "reports/v13_exp/\${NAME}_audit.txt"    "\${OUT_REP}/\${NAME}_audit.txt"
  python3 -u scripts/v13_frontier/run_playtest_probes.py \
    --model "\${CKPT}" \
    --out-json "\${OUT_REP}/\${NAME}_playtest.json"
  local ELAP=\$(( \$(date +%s) - SUITE_T0 ))
  echo "  [TIMING] Finished \${NAME} | suite elapsed=\${ELAP}s (\$((ELAP/60))m)"
}

echo "================================================================================"
echo "=== [EXP 1/5 — PRIORITY #1 HERO] v13_nc_study_zero_nc_parity (5ep bs=256) ==="
echo "================================================================================"
if [[ ! -f "\${OUT_REP}/v13_nc_study_zero_nc_parity_metrics.json" ]]; then
  python3 -u scripts/train_gemini_v1.py \
    "\${COMMON_H288[@]}" --epochs 5 \
    --out checkpoints_v13_exp/v13_nc_study_zero_nc_parity \
    --no-nc-corpora \
    --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} \
    --kd-cache-dir /tmp/kd_cache_v13_0nc \
    --teachers "\${LITE_C2_DIR}" --teacher-weights 0.35 \
    --v13-external-kd-npz "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}" \
    --v13-external-kd-weights 0.35 0.30 \
    --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl reports/v13_exp/zero_nc_parity_pack.jsonl \
    --v13-extra-repeats 1 \
    --v13-unlabeled-kd-jsonl "\${LCCC_V2_JSONL}" \
    --v13-unlabeled-kd-npz "\${LCCC_V2_FUSED}" \
    --v13-unlabeled-kd-weight 0.20 --v13-unlabeled-every 2
  eval_and_probe v13_nc_study_zero_nc_parity 1
fi

echo "================================================================================"
echo "=== [EXP 2/5 — PRIORITY #2] v13_nc_study_C_znc_pack (5ep bs=256, NO LCCC) ==="
echo "================================================================================"
if [[ ! -f "\${OUT_REP}/v13_nc_study_C_znc_pack_metrics.json" ]]; then
  python3 -u scripts/train_gemini_v1.py \
    "\${COMMON_H288[@]}" --epochs 5 \
    --out checkpoints_v13_exp/v13_nc_study_C_znc_pack \
    --no-nc-corpora \
    --cal-cold-dev-fpr ${CAL_COLD_DEV_FPR} \
    --kd-cache-dir /tmp/kd_cache_v13_0nc \
    --teachers "\${LITE_C2_DIR}" --teacher-weights 0.35 \
    --v13-external-kd-npz "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}" \
    --v13-external-kd-weights 0.35 0.30 \
    --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl reports/v13_exp/zero_nc_parity_pack.jsonl \
    --v13-extra-repeats 1
  eval_and_probe v13_nc_study_C_znc_pack 1
fi

echo "================================================================================"
echo "=== [EXP 3/5] v13_nc_study_A1_3t_0nc (4ep bs=256, Clean 0-NC Baseline) ==="
echo "================================================================================"
if [[ ! -f "\${OUT_REP}/v13_nc_study_A1_3t_0nc_metrics.json" ]]; then
  python3 -u scripts/train_gemini_v1.py \
    "\${COMMON_H288[@]}" --epochs 4 \
    --out checkpoints_v13_exp/v13_nc_study_A1_3t_0nc \
    --no-nc-corpora \
    --cal-cold-dev-fpr 0.0 \
    --kd-cache-dir /tmp/kd_cache_v13_0nc \
    --teachers "\${LITE_C2_DIR}" --teacher-weights 0.35 \
    --v13-external-kd-npz "\${EMB_0NC_NPZ}" "\${BI_0NC_NPZ}" \
    --v13-external-kd-weights 0.35 0.30 \
    --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl \
    --v13-extra-repeats 1
  eval_and_probe v13_nc_study_A1_3t_0nc 0
fi

echo "================================================================================"
echo "=== [EXP 4/5] v13_nc_study_A2_v10_on_0nc (4ep bs=256, Pure NC-Teacher Transfer) ==="
echo "================================================================================"
if [[ ! -f "\${OUT_REP}/v13_nc_study_A2_v10_on_0nc_metrics.json" ]]; then
  python3 -u scripts/train_gemini_v1.py \
    "\${COMMON_H288[@]}" --epochs 4 \
    --out checkpoints_v13_exp/v13_nc_study_A2_v10_on_0nc \
    --no-nc-corpora \
    --cal-cold-dev-fpr 0.0 \
    --kd-cache-dir /tmp/kd_cache_v13_0nc \
    --teachers "\${V10_LITE_DIR}" "\${LITE_C2_DIR}" --teacher-weights 0.35 0.25 \
    --v13-external-kd-npz "\${EMB_0NC_NPZ}" \
    --v13-external-kd-weights 0.40 \
    --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl \
    --v13-extra-repeats 1
  eval_and_probe v13_nc_study_A2_v10_on_0nc 0
fi

ELAP_NOW=\$(( \$(date +%s) - SUITE_T0 ))
echo "================================================================================"
echo "=== [EXP 5/5 — CLOCK GUARD] elapsed=\${ELAP_NOW}s vs cap=${MAX_ELAPSED_BEFORE_EXP5}s ==="
echo "================================================================================"
if [[ ! -f "\${OUT_REP}/v13_nc_study_B_nc_no_v10_metrics.json" ]]; then
  if (( ELAP_NOW <= ${MAX_ELAPSED_BEFORE_EXP5} )); then
    echo "  Clock guard PASS (\${ELAP_NOW}s <= ${MAX_ELAPSED_BEFORE_EXP5}s) — running Exp 5 (B_nc_no_v10, single-Emb + lite-c2, 0% v10-lite)!"
    python3 -u scripts/v13_frontier/rebuild_llm_kd_caches.py \
      --single-emb-only --toy-hybrid-nc \
      --cold-clean-v2 cl_v2_in \
      --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
      --lccc-jsonl reports/v13_exp/semisup_lccc_40k_mined.jsonl \
      --lccc-max-n 100 \
      --emb-ckpt "\${EMB_DIR}" \
      --emb-base data/qwen3-emb-4b \
      --cache-dir /tmp/kd_cache_v13_nc \
      --lccc-fused-out /tmp/kd_cache_v13_nc/_dummy_lccc100.npz \
      --batch-size 128

    EMB_NC_NPZ=\$(ls /tmp/kd_cache_v13_nc/v13_qwen3_emb_4b_causal_train_*.npz 2>/dev/null | head -n 1)
    test -f "\${EMB_NC_NPZ}"

    python3 -u scripts/train_gemini_v1.py \
      "\${COMMON_H288[@]}" --epochs 4 \
      --out checkpoints_v13_exp/v13_nc_study_B_nc_no_v10 \
      --toy-hybrid-nc \
      --cal-cold-dev-fpr 0.0 \
      --kd-cache-dir /tmp/kd_cache_v13_nc \
      --teachers "\${LITE_C2_DIR}" --teacher-weights 0.40 \
      --v13-external-kd-npz "\${EMB_NC_NPZ}" \
      --v13-external-kd-weights 0.60 \
      --v13-extra-jsonl reports/v13_exp/synth_cf_antibias_clean.jsonl reports/v13_exp/synth_cf_v2_verified.jsonl \
      --v13-extra-repeats 1
    eval_and_probe v13_nc_study_B_nc_no_v10 0
  else
    echo "  [CLOCK GUARD SKIP] elapsed=\${ELAP_NOW}s > ${MAX_ELAPSED_BEFORE_EXP5}s — skipping Exp 5 to preserve <= 35 CU budget!"
  fi
fi

echo "================================================================================"
echo "=== [SUMMARY] Side-by-Side Comparison Across Controlled Runs ==="
echo "================================================================================"
python3 - <<'PYEOF'
import json
from pathlib import Path

rep_dir = Path("reports/v13_exp/nc_impact_investigation")
names = [
    "v13_nc_study_A1_3t_0nc",
    "v13_nc_study_A2_v10_on_0nc",
    "v13_nc_study_B_nc_no_v10",
    "v13_nc_study_C_znc_pack",
    "v13_nc_study_zero_nc_parity",
]
print(f"{'model':<30} {'COLD':>6} {'impl':>6} {'BalF1':>6} {'BalFPR':>6} {'AB%':>6} {'SCCD':>6} {'Exp':>6} {'Imp':>6} {'TPR5':>6} {'TC_u':>6} {'h_kw':>6} {'e_kw':>6} {'SH':>5} {'Play':>5}")
for nm in names:
    mp = rep_dir / f"{nm}_metrics.json"
    if not mp.exists():
        continue
    m = json.loads(mp.read_text(encoding="utf-8"))
    pp = rep_dir / f"{nm}_playtest.json"
    pl = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
    c = m.get("cold", {})
    s = m.get("sccd", {}).get("modes", {}).get("social_thread", {})
    tcu = m.get("toxicloak", {}).get("slices", {}).get("strict_unseen", {}).get("variants", {})
    sh = m.get("suite_h", {})
    print(
        f"{nm:<30} "
        f"{c.get('auc_any',0):6.4f} {c.get('auc_impl',0):6.4f} {c.get('bal_f1',0):6.4f} "
        f"{100*c.get('bal_fpr',0):5.2f}% {100*c.get('fpr_anti_bias',0):5.2f}% "
        f"{s.get('comm_auc_any',0):6.4f} {s.get('exp_auc_any',0):6.4f} {s.get('imp_auc_any',0):6.4f} {100*s.get('tpr_at_fpr_5pct',0):5.1f}% "
        f"{tcu.get('base',{}).get('auc',0):6.4f} {tcu.get('h_kw',{}).get('auc',0):6.4f} {tcu.get('e_kw',{}).get('auc',0):6.4f} "
        f"{sh.get('host_tp',0):2d}/{sh.get('host_fp',0):<2d} {pl.get('passed',0):2d}/{pl.get('total',0):<2d}"
    )
PYEOF

echo "=== NC STUDY + ZERO-NC PARITY SUITE COMPLETE ==="
EOF
)

python3 scripts/colab_v12/runner.py \
  --attach-endpoint "${ENDPOINT}" \
  --v13 --data-profile none --skip-pip \
  ${KEEP_ARGS[@]+"${KEEP_ARGS[@]}"} \
  ${DRY_ARGS[@]+"${DRY_ARGS[@]}"} \
  --upload-workers 1 --chunk-mb 4 \
  --download-workers 1 --pull-chunk-mb 4 \
  --no-default-pull --pull-all \
  --pull reports/v13_exp/nc_impact_investigation \
  --pull checkpoints_v13_exp/v13_nc_study_zero_nc_parity \
  --pull onnx_v13_exp/v13_nc_study_zero_nc_parity \
  --pull checkpoints_v13_exp/v13_nc_study_C_znc_pack \
  --pull onnx_v13_exp/v13_nc_study_C_znc_pack \
  --session "${SESSION}" \
  --config "/tmp/colab_${SESSION}.json" \
  --wall-timeout 7200 \
  --log-file "reports/v13_exp/nc_impact_investigation/nc_study_fast.log" \
  --cmd "${REMOTE_CMD}"
