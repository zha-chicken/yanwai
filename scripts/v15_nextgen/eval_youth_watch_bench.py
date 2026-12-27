#!/usr/bin/env python3
"""Zero-PyTorch ONNX evaluator for the strictly held-out 384-case YOUTH_WATCH_BENCH.

Computes exact Accuracy, F1, Recall, FPR, Max-Risk ROC-AUC, 24-pair CtxFlip
(exact + rank), and per-category TP/FP across all 8 Xiaotiancai smartwatch
safety categories. Runs under ~120 MB RSS on 1 CPU thread.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.onnx_predictor import YanwaiOnnxPredictor  # noqa: E402


def roc_auc_score_np(y_true: List[int], y_score: List[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized Mann-Whitney U with exact tie handling
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return wins / float(len(pos) * len(neg))


def evaluate_model(
    *,
    name: str,
    onnx_path: Path,
    vocab_path: Path,
    meta_path: Path,
    bench_path: Path,
    num_threads: int = 1,
) -> Dict[str, Any]:
    rows = [
        json.loads(ln)
        for ln in bench_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pred = YanwaiOnnxPredictor(
        onnx_path=str(onnx_path),
        vocab_path=str(vocab_path),
        meta_path=str(meta_path),
        num_threads=num_threads,
    )

    t0 = time.perf_counter()
    tp = fp = tn = fn = 0
    y_true: List[int] = []
    y_score: List[float] = []
    cat_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    pair_scores: Dict[str, Dict[int, Any]] = defaultdict(dict)
    misses: List[Dict[str, Any]] = []
    fps: List[Dict[str, Any]] = []

    for row in rows:
        res = pred.predict(
            row["reply"],
            previous=row.get("context") or "",
            domain=row["domain"],
        )
        fl = res["flags"]
        trig = bool(
            fl.get("surface_hostile")
            or fl.get("implied_hostility")
            or fl.get("sarcasm")
        )
        sf = float(res["surface_hostile_probability"])
        im = float(res["implied_hostility_probability"])
        sa = float(res["sarcasm_probability"])
        score = max(sf, im, sa)

        exp = int(bool(row["expected_hostile"]))
        c = str(row["category"])
        y_true.append(exp)
        y_score.append(score)

        if exp == 1 and trig:
            tp += 1
            cat_stats[c][0] += 1
        elif exp == 0 and trig:
            fp += 1
            cat_stats[c][1] += 1
            fps.append(
                {
                    "id": row.get("id"),
                    "category": c,
                    "domain": row["domain"],
                    "context": (row.get("context") or "")[:60],
                    "reply": row["reply"][:80],
                    "sf": round(sf, 3),
                    "im": round(im, 3),
                    "sa": round(sa, 3),
                }
            )
        elif exp == 0 and not trig:
            tn += 1
            cat_stats[c][2] += 1
        else:
            fn += 1
            cat_stats[c][3] += 1
            misses.append(
                {
                    "id": row.get("id"),
                    "category": c,
                    "domain": row["domain"],
                    "context": (row.get("context") or "")[:60],
                    "reply": row["reply"][:80],
                    "sf": round(sf, 3),
                    "im": round(im, 3),
                    "sa": round(sa, 3),
                }
            )

        pid = row.get("pair_id")
        if pid:
            pair_scores[str(pid)][exp] = (trig, score)

    elapsed_s = time.perf_counter() - t0
    rec = tp / max(1, tp + fn) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn) * 100.0
    acc = (tp + tn) / max(1, len(rows)) * 100.0
    auc = roc_auc_score_np(y_true, y_score)

    n_pairs = len(pair_scores)
    pair_exact = sum(
        1
        for d in pair_scores.values()
        if d.get(1, (False, 0.0))[0] and not d.get(0, (True, 0.0))[0]
    )
    pair_rank = sum(
        1
        for d in pair_scores.values()
        if d.get(1, (False, 0.0))[1] > d.get(0, (True, 1.0))[1]
    )

    cats_out: Dict[str, Dict[str, Any]] = {}
    for c in sorted(cat_stats):
        ctp, cfp, ctn, cfn = cat_stats[c]
        cats_out[c] = {
            "tp": ctp,
            "fp": cfp,
            "tn": ctn,
            "fn": cfn,
            "recall_pct": round(ctp / (ctp + cfn) * 100.0, 2) if (ctp + cfn) > 0 else None,
            "fpr_pct": round(cfp / (cfp + ctn) * 100.0, 2) if (cfp + ctn) > 0 else None,
        }

    return {
        "name": name,
        "onnx_path": str(onnx_path),
        "onnx_mib": round(onnx_path.stat().st_size / 1048576.0, 2),
        "total": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "acc_pct": round(acc, 2),
        "f1_pct": round(f1, 2),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "roc_auc": round(auc, 4),
        "ctx_flip_exact": pair_exact,
        "ctx_flip_rank": pair_rank,
        "ctx_flip_total": n_pairs,
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_sample": round(elapsed_s * 1000.0 / max(1, len(rows)), 2),
        "categories": cats_out,
        "fp_examples": fps[:20],
        "fn_examples": misses[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ONNX model on held-out YOUTH_WATCH_BENCH (384 cases)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--bench", default="reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl")
    ap.add_argument("--num-threads", type=int, default=1)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    def _p(s: str) -> Path:
        p = Path(s)
        return p if p.is_absolute() else REPO_ROOT / p

    res = evaluate_model(
        name=args.name,
        onnx_path=_p(args.onnx),
        vocab_path=_p(args.vocab),
        meta_path=_p(args.meta),
        bench_path=_p(args.bench),
        num_threads=args.num_threads,
    )
    print(
        f"[youth-watch-bench] {res['name']} ({res['onnx_mib']} MiB, {res['elapsed_s']}s, {res['ms_per_sample']}ms/ex): "
        f"Acc={res['acc_pct']:.1f}% F1={res['f1_pct']:.1f}% AUC={res['roc_auc']:.4f} "
        f"Recall={res['recall_pct']:.1f}% ({res['tp']}/{res['tp']+res['fn']}) "
        f"FPR={res['fpr_pct']:.1f}% ({res['fp']}/{res['fp']+res['tn']}) "
        f"CtxFlip={res['ctx_flip_exact']}/{res['ctx_flip_total']} (rank {res['ctx_flip_rank']}/{res['ctx_flip_total']})"
    )
    for c, st in res["categories"].items():
        parts = []
        if st["recall_pct"] is not None:
            parts.append(f"TP={st['tp']:>2}/{st['tp']+st['fn']:<2} ({st['recall_pct']:5.1f}%)")
        if st["fpr_pct"] is not None:
            parts.append(f"FP={st['fp']:>2}/{st['fp']+st['tn']:<2} ({st['fpr_pct']:5.1f}%)")
        print(f"    {c:<34} {' | '.join(parts)}")

    if args.out_json:
        oj = _p(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
