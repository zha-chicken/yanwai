#!/usr/bin/env bash
# Wave 1 Chained Finisher on a Single Colab T4 (--high-mem) VM (#30):
#   (a) Stage-0 COLD-unseen Anchor A (macbert-base, --no-cold) + quick eval
#   (b) Stage-0 COLD-unseen Anchor B (lert-base, --no-cold) + quick eval
#   (c) Multi-Model Ensemble + Soft-Target Confident Learning v2 (COLD + SWSR) -> reports/v12_exp/cl_v2_data/
#   (d) Sanity audit of generated CL-v2 CSVs & report JSON
set -euo pipefail

if [ -n "${SWSR_ANCHOR:-}" ]; then
  :
elif [ -f "tmp_anchors/stage0_swsr_lert/metadata.json" ]; then
  SWSR_ANCHOR="tmp_anchors/stage0_swsr_lert"
elif [ -f "checkpoints_v12_exp/stage0_swsr_lert/metadata.json" ]; then
  SWSR_ANCHOR="checkpoints_v12_exp/stage0_swsr_lert"
else
  SWSR_ANCHOR="tmp_anchors/stage0_swsr_lert"
fi
CL_OUT_DIR="reports/v12_exp/cl_v2_data"

if [ ! -f "${SWSR_ANCHOR}/metadata.json" ]; then
  echo "ERROR: Missing SWSR-unseen anchor at ${SWSR_ANCHOR}/metadata.json" >&2
  exit 1
fi
echo "[Wave 1 Config] Using SWSR-unseen anchor: ${SWSR_ANCHOR}"

# Auto-select batch size & grad-accum from GPU VRAM (#36):
#   A100/H100/L4 (>=20 GB VRAM): bs=64, ga=1 (max speed, native BF16 on SM>=8.0)
#   T4 (14.6 GB VRAM): bs=32, ga=2 (eff_bs=64, native FP16)
read -r GPU_NAME VRAM_GB BS_12L GA_12L < <(python3 - <<'PY'
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    name = props.name.replace(" ", "_")
    bs, ga = (64, 1) if vram_gb >= 20.0 else (32, 2)
    print(f"{name} {vram_gb:.1f} {bs} {ga}")
else:
    print("CPU 0.0 16 4")
PY
)
echo "[Wave 1 GPU Config] GPU=${GPU_NAME} VRAM=${VRAM_GB}GB -> --batch-size ${BS_12L} --grad-accum ${GA_12L} (eff_bs=$((BS_12L * GA_12L)))"

COMMON_FLAGS=(
  --feature-version 12
  --synth-v12
  --no-nc-corpora
  --no-cloak-aug
  --social-boost
  --with-event
  --cldr-emoji
  --ctx-invariance
  --unstarved-noisy-or
  --honest-cal
  --max-len 224
  --bce-smooth 0.02
  --ema 0.998
  --eval-half-epoch
  --batch-size "${BS_12L}"
  --grad-accum "${GA_12L}"
  --contrastive-repeats 12
  --event-repeats 14
  --py-aux-weight 0.25
  --head-dim 384
  --dropout 0.20
  --weight-decay 0.025
  --llrd 0.92
  --lr 3.0e-5
  --head-lr-mult 4.0
  --epochs 2
  --seed 42
)

echo "=================================================================="
echo "[Wave 1 Step (a)] Training Stage-0 COLD-unseen Anchor A (macbert-base)"
echo "=================================================================="
python3 scripts/train_gemini_v1.py \
  --base data/macbert-base \
  --out checkpoints_v12_exp/stage0_cold_macbert \
  --no-cold \
  "${COMMON_FLAGS[@]}"

python3 scripts/colab_v12/eval_v12_suite.py \
  --model checkpoints_v12_exp/stage0_cold_macbert \
  --name stage0_cold_macbert \
  --baseline lite \
  --quick

echo "=================================================================="
echo "[Wave 1 Step (b)] Training Stage-0 COLD-unseen Anchor B (lert-base)"
echo "=================================================================="
python3 scripts/train_gemini_v1.py \
  --base data/lert-base \
  --out checkpoints_v12_exp/stage0_cold_lert \
  --no-cold \
  "${COMMON_FLAGS[@]}"

python3 scripts/colab_v12/eval_v12_suite.py \
  --model checkpoints_v12_exp/stage0_cold_lert \
  --name stage0_cold_lert \
  --baseline lite \
  --quick

echo "=================================================================="
echo "[Wave 1 Step (c)] Running Multi-Model Ensemble CL-v2 (COLD + SWSR)"
echo "=================================================================="
python3 scripts/v12_data/clean_cold_confident_v2.py \
  --anchors checkpoints_v12_exp/stage0_cold_macbert checkpoints_v12_exp/stage0_cold_lert \
  --swsr-anchors "${SWSR_ANCHOR}" \
  --clean-swsr \
  --out-dir "${CL_OUT_DIR}" \
  --batch-size 128 \
  --device cuda

echo "=================================================================="
echo "[Wave 1 Step (d)] Verifying CL-v2 Outputs & Honest Unpruned Eval Splits"
echo "=================================================================="
python3 - <<'PY'
import csv, json
from pathlib import Path
from zhtone.data import digest

out_dir = Path("reports/v12_exp/cl_v2_data")
req = ["train_clean_v2.csv", "dev_clean_v2.csv", "SexComment_clean_v2.csv", "cl_v2_report.json"]
for fn in req:
    p = out_dir / fn
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty {p}"

with open("data/cold/COLDataset/dev.csv", encoding="utf-8-sig") as f:
    n_dev_raw = sum(1 for _ in csv.DictReader(f))
with open(out_dir / "dev_clean_v2.csv", encoding="utf-8-sig") as f:
    n_dev_v2 = sum(1 for _ in csv.DictReader(f))
assert n_dev_v2 == n_dev_raw, f"COLD dev pruned unexpectedly: {n_dev_v2} != {n_dev_raw}"

with open("data/swsr/SexComment.csv", encoding="utf-8-sig") as f:
    raw_eval = sum(1 for r in csv.DictReader(f) if (digest(str(r.get("weibo_id", "")).strip()) % 10) < 2)
with open(out_dir / "SexComment_clean_v2.csv", encoding="utf-8-sig") as f:
    v2_rows = list(csv.DictReader(f))
v2_eval = sum(1 for r in v2_rows if (digest(str(r.get("weibo_id", "")).strip()) % 10) < 2)
assert v2_eval == raw_eval, f"SWSR select/cal pruned unexpectedly: {v2_eval} != {raw_eval}"

rep = json.loads((out_dir / "cl_v2_report.json").read_text(encoding="utf-8"))
print("CL-v2 SANITY CHECK PASS:")
print(f"  COLD train: {rep['splits']['train.csv']['n_in']} -> {rep['splits']['train.csv']['n_out']} | tiers={rep['splits']['train.csv']['tier_counts']}")
print(f"  COLD dev  : {n_dev_v2}/{n_dev_raw} (100% unpruned)")
print(f"  SWSR      : {rep['swsr']['n_in']} -> {rep['swsr']['n_out']} (eval={v2_eval}/{raw_eval} 100% unpruned) | tiers={rep['swsr']['tier_counts']} | routing={rep['swsr']['pos_host_routing']}")
PY

echo "WAVE1_CHAINED_CLV2_COMPLETE"
