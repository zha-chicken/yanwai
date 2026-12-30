#!/usr/bin/env python3
"""Zero-PyTorch ONNX evaluator for strictly held-out 384-case WATCH_CHAT_BENCH_V16.

Supports TWO clean modes:
  - `--mode v15_raw`  (Before-v16 Baseline): formats raw preceding turns as clean
    concatenated `speaker: text | speaker: text` context with `--v15-domain` (default
    `social`), passing the target turn's raw text as `reply` (no unknown v16 tokens!).
  - `--mode v16_chat` (Native v16 Multi-Turn Chat): calls `pred.predict_chat_window(turns)`
    using the canonical `[MODE_CHAT] ... [TURN] ... / [SELF] ...` representation!

Computes exact Acc, F1, Precision, Recall, FPR, Max-Risk ROC-AUC, Overall & Per-Category
Paired Role-Flip/Context-Flip Exact & Rank Accuracy, and per-category TP/FP across all 8
categories (`c1..c8`). Runs under ~130 MB RSS on 1 CPU thread.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return wins / float(len(pos) * len(neg))


def extract_turns(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for t in row.get("turns") or []:
        if isinstance(t, dict):
            out.append((str(t.get("speaker", "")).strip(), str(t.get("text", "")).strip()))
        elif isinstance(t, (list, tuple)) and len(t) >= 2:
            out.append((str(t[0]).strip(), str(t[1]).strip()))
    return out


def extract_label(row: Dict[str, Any]) -> int:
    for k in ("expected_hostile", "hostile", "hostility"):
        if k in row and row[k] is not None:
            v = row[k]
            return int(bool(v)) if isinstance(v, bool) else int(v)
    raise KeyError(f"Row missing label key: {row.keys()}")


def evaluate_model(
    *,
    name: str,
    onnx_path: Path,
    vocab_path: Path,
    meta_path: Path,
    bench_path: Path,
    mode: str = "v15_raw",
    v15_domain: str = "social",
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
    pair_cat: Dict[str, str] = {}
    misses: List[Dict[str, Any]] = []
    fps: List[Dict[str, Any]] = []

    for row in rows:
        turns = extract_turns(row)
        if mode == "v16_chat":
            if hasattr(pred, "predict_chat_window"):
                res = pred.predict_chat_window(turns)
            else:
                res = pred.predict(
                    str(row["reply"]),
                    previous=str(row.get("context") or row.get("previous") or ""),
                    domain="chat",
                )
        elif mode == "v15_raw":
            if len(turns) >= 2:
                raw_ctx = " | ".join(f"{spk}: {txt}" for spk, txt in turns[:-1])
                raw_rep = turns[-1][1]
            else:
                raw_ctx = str(row.get("context") or row.get("previous") or "")
                raw_rep = str(row["reply"])
            res = pred.predict(raw_rep, previous=raw_ctx, domain=v15_domain)
        else:
            raise ValueError(f"Unknown mode: {mode}")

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

        exp = extract_label(row)
        c = str(row.get("category") or row.get("subtype") or "unknown")
        y_true.append(exp)
        y_score.append(score)

        target_txt = turns[-1][1] if turns else str(row.get("reply", ""))
        ctx_snip = " | ".join(f"{s}:{t}" for s, t in turns[:-1])[:90] if turns else str(row.get("context", ""))[:90]

        if exp == 1 and trig:
            tp += 1
            cat_stats[c][0] += 1
        elif exp == 0 and trig:
            fp += 1
            cat_stats[c][1] += 1
            fps.append(
                {
                    "id": row.get("id") or row.get("uid"),
                    "category": c,
                    "ctx": ctx_snip,
                    "reply": target_txt[:80],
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
                    "id": row.get("id") or row.get("uid"),
                    "category": c,
                    "ctx": ctx_snip,
                    "reply": target_txt[:80],
                    "sf": round(sf, 3),
                    "im": round(im, 3),
                    "sa": round(sa, 3),
                }
            )

        pid = row.get("pair_id")
        if pid:
            pair_scores[str(pid)][exp] = (trig, score)
            pair_cat[str(pid)] = c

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

    pair_by_cat: Dict[str, Dict[str, int]] = {}
    for pid, d in pair_scores.items():
        pc = pair_cat[pid]
        st = pair_by_cat.setdefault(pc, {"total": 0, "exact": 0, "rank": 0})
        st["total"] += 1
        if d.get(1, (False, 0.0))[0] and not d.get(0, (True, 0.0))[0]:
            st["exact"] += 1
        if d.get(1, (False, 0.0))[1] > d.get(0, (True, 1.0))[1]:
            st["rank"] += 1

    cats_out: Dict[str, Dict[str, Any]] = {}
    for c in sorted(cat_stats):
        ctp, cfp, ctn, cfn = cat_stats[c]
        tot = ctp + cfp + ctn + cfn
        cats_out[c] = {
            "tp": ctp,
            "fp": cfp,
            "tn": ctn,
            "fn": cfn,
            "acc_pct": round((ctp + ctn) / max(1, tot) * 100.0, 2),
            "recall_pct": round(ctp / (ctp + cfn) * 100.0, 2) if (ctp + cfn) > 0 else None,
            "fpr_pct": round(cfp / (cfp + ctn) * 100.0, 2) if (cfp + ctn) > 0 else None,
        }

    return {
        "name": name,
        "mode": mode,
        "v15_domain": v15_domain if mode == "v15_raw" else "chat",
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
        "pair_exact": pair_exact,
        "pair_rank": pair_rank,
        "pair_total": n_pairs,
        "pair_by_cat": pair_by_cat,
        "elapsed_s": round(elapsed_s, 3),
        "ms_per_sample": round(elapsed_s * 1000.0 / max(1, len(rows)), 2),
        "categories": cats_out,
        "fp_examples": fps[:20],
        "fn_examples": misses[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ONNX model on held-out WATCH_CHAT_BENCH_V16 (384 cases)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--bench", default="reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl")
    ap.add_argument("--mode", choices=("v15_raw", "v16_chat"), default="v15_raw")
    ap.add_argument("--v15-domain", default="social")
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
        mode=args.mode,
        v15_domain=args.v15_domain,
        num_threads=args.num_threads,
    )
    print(
        f"[watch-chat-v16:{res['mode']}] {res['name']} ({res['onnx_mib']} MiB, {res['elapsed_s']}s, {res['ms_per_sample']}ms/ex): "
        f"Acc={res['acc_pct']:.1f}% F1={res['f1_pct']:.1f}% AUC={res['roc_auc']:.4f} "
        f"Recall={res['recall_pct']:.1f}% ({res['tp']}/{res['tp']+res['fn']}) "
        f"FPR={res['fpr_pct']:.1f}% ({res['fp']}/{res['fp']+res['tn']}) "
        f"Pairs={res['pair_exact']}/{res['pair_total']} (rank {res['pair_rank']}/{res['pair_total']})"
    )
    for c, st in res["categories"].items():
        parts = [f"Acc={st['acc_pct']:5.1f}%"]
        if st["recall_pct"] is not None:
            parts.append(f"TP={st['tp']:>2}/{st['tp']+st['fn']:<2} ({st['recall_pct']:5.1f}%)")
        if st["fpr_pct"] is not None:
            parts.append(f"FP={st['fp']:>2}/{st['fp']+st['tn']:<2} ({st['fpr_pct']:5.1f}%)")
        pcat = res["pair_by_cat"].get(c)
        if pcat:
            parts.append(f"Pair={pcat['exact']}/{pcat['total']} (rk {pcat['rank']})")
        print(f"    {c:<36} {' | '.join(parts)}")

    if args.out_json:
        oj = _p(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
