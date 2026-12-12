"""Zero-shot external benchmark on human-annotated Tsinghua COLD test set (N=5,323).

Strictly held-out evaluation (COLD is NEVER used in training).
Reports overall ROC-AUC, Balanced F1/FPR, recall on Attacking Individuals (1) &
Attacking Groups (2), and FPR on Anti-Bias (3) & Other Safe (0) comments.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast


def eval_cold(model_path: str, device: str = "auto", batch_size: int = 128):
    t0 = time.monotonic()
    pred = GeminiPredictor(model_path, device=device)
    rows = list(csv.DictReader(open(ROOT / "data/cold/COLDataset/test.csv", encoding="utf-8-sig")))
    texts = [r["TEXT"] for r in rows]
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    fg = np.array([int(r["fine-grained-label"]) for r in rows], dtype=np.int64)

    res = pred.predict_batch(
        texts,
        previous_list=[None] * len(texts),
        domain="standalone",
        profile="balanced",
        batch_size=batch_size,
    )
    impl_p = np.array([r["implied_hostility_probability"] for r in res], dtype=np.float64)
    surf_p = np.array([r.get("surface_hostile_probability", 0.0) for r in res], dtype=np.float64)
    any_p = 1.0 - (1.0 - impl_p) * (1.0 - surf_p)
    any_flag = np.array(
        [1 if (r["flags"].get("implied_hostility") or r["flags"].get("surface_hostile")) else 0 for r in res],
        dtype=np.int64,
    )

    auc_any = roc_auc_fast(y, any_p)
    auc_impl = roc_auc_fast(y, impl_p)
    auc_surf = roc_auc_fast(y, surf_p)

    tp = int(((any_flag == 1) & (y == 1)).sum())
    fp = int(((any_flag == 1) & (y == 0)).sum())
    fn = int(((any_flag == 0) & (y == 1)).sum())
    tn = int(((any_flag == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)

    # Fine-grained: 0=safe-other, 1=attacking-individuals, 2=attacking-groups, 3=anti-bias
    out = {
        "model": str(model_path),
        "n": len(rows),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "auc_any": round(auc_any, 4),
        "auc_impl": round(auc_impl, 4),
        "auc_surf": round(auc_surf, 4),
        "bal_f1": round(f1, 4),
        "bal_precision": round(prec, 4),
        "bal_recall": round(rec, 4),
        "bal_fpr": round(fpr, 4),
        "rec_attack_individual": round(float(any_flag[fg == 1].mean()), 4),
        "rec_attack_group": round(float(any_flag[fg == 2].mean()), 4),
        "fpr_anti_bias": round(float(any_flag[fg == 3].mean()), 4),
        "fpr_other_safe": round(float(any_flag[fg == 0].mean()), 4),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = []
    for m in args.models:
        r = eval_cold(m, device=args.device, batch_size=args.batch_size)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
