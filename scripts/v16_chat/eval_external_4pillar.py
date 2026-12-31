#!/usr/bin/env python3
"""Deterministic Zero-PyTorch 4-Pillar (+2 Sarcasm) External Blind Benchmark Harness.

EVAL-ONLY — ZERO GPU, ZERO DeepSeek, ZERO external training ingestion!
Evaluates pure-ONNX Yanwai models (`YanwaiOnnxPredictor`) across:
  1. STATE-ToxiCN     (8,029 posts / 8,026 strictly zero-train-overlap; CC BY-NC 4.0)
  2. PCR-ToxiCN       (500 real Xiaohongshu comments: 250 toxic + 250 benign cloaked slang; HR/AR/NR/MR)
  3. ToxiRewriteCN    (1,556 triplets -> Full / Zero-Train 903 / Ultra-Strict 355; toxic vs neutral & polite rewrites)
  4. HateCheck-ZH     (3,378 rows / 25 functional tests; CC-BY-4.0)
  5a. FGVIrony-Test   (1,973 rows / 1,563 strictly zero-train-overlap; dedicated sarcasm head)
  5b. ToSarcasm-Test  (973 held-out test rows; dedicated sarcasm head)

Outputs per-model JSONs + consolidated summary JSON under `reports/v16_chat/external_eval_v16/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.onnx_predictor import YanwaiOnnxPredictor  # noqa: E402


MODEL_SPECS: List[Dict[str, str]] = [
    {
        "key": "v16_lite",
        "name": "yanwai-v16-lite (134.56M SQ-I8)",
        "onnx": "onnx_v16_exp/yanwai-v16-lite/model.int8.onnx",
        "vocab": "checkpoints_v16_exp/yanwai-v16-lite/vocab.txt",
        "meta": "checkpoints_v16_exp/yanwai-v16-lite/metadata.json",
    },
    {
        "key": "v16_edge_bge_uploop",
        "name": "yanwai-v16-edge-bge-uploop (16.05M QAT-I4)",
        "onnx": "onnx_v16_exp/yanwai-v16-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v16_exp/yanwai-v16-edge-bge-uploop/vocab.pruned_10000.txt",
        "meta": "onnx_v16_exp/yanwai-v16-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
    {
        "key": "v16_watch_10m_i4",
        "name": "yanwai-v16-watch-10m (10.54M QAT-I4)",
        "onnx": "onnx_v16_exp/yanwai-v16-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v16_exp/yanwai-v16-watch-10m/vocab.pruned_10000.txt",
        "meta": "onnx_v16_exp/yanwai-v16-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
    {
        "key": "v16_watch_10m_i8",
        "name": "yanwai-v16-watch-10m (17.65M Pure-I8)",
        "onnx": "onnx_v16_exp/yanwai-v16-watch-10m/model.int8_sq.onnx",
        "vocab": "onnx_v16_exp/yanwai-v16-watch-10m/vocab.pruned_10000.txt",
        "meta": "onnx_v16_exp/yanwai-v16-watch-10m/metadata.int8_sq.json",
    },
    {
        "key": "v15_lite",
        "name": "yanwai-nextgen-lite-v15 (134.38M SQ-I8)",
        "onnx": "onnx_v15_exp/yanwai-nextgen-lite-v15/model.int8.onnx",
        "vocab": "checkpoints_v15_exp/yanwai-nextgen-lite-v15/vocab.txt",
        "meta": "checkpoints_v15_exp/yanwai-nextgen-lite-v15/metadata.json",
    },
    {
        "key": "v15_watch_10m_i4",
        "name": "yanwai-nextgen-watch-10m (10.38M QAT-I4)",
        "onnx": "onnx_v15_exp/yanwai-nextgen-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v15_exp/yanwai-nextgen-watch-10m/vocab.pruned_10000.txt",
        "meta": "onnx_v15_exp/yanwai-nextgen-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def roc_auc_fast(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact O(N log N) Mann-Whitney U ROC-AUC with average rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_score: Sequence[float]) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fn = int(np.sum((y == 1) & (p == 0)))
    n = len(y)
    acc = (tp + tn) / max(1, n) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    tnr = tn / max(1, fp + tn) * 100.0
    bal_acc = 0.5 * (rec + tnr)
    f1 = 2.0 * tp / max(1, 2 * tp + fp + fn) * 100.0
    auc = roc_auc_fast(y_true, y_score)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "acc_pct": round(acc, 2),
        "bal_acc_pct": round(bal_acc, 2),
        "f1_pct": round(f1, 2),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "fpr_pct": round(fpr, 2),
        "roc_auc": round(auc, 4),
    }


def extract_probs_flags(res: Dict[str, Any]) -> Tuple[float, float, float, int, int, int]:
    sf = float(res.get("surface_hostile_probability", 0.0))
    im = float(res.get("implied_hostility_probability", 0.0))
    sa = float(res.get("sarcasm_probability", res.get("irony_probability", 0.0)))
    fl = res.get("flags", {})
    f_host = int(bool(fl.get("surface_hostile") or fl.get("implied_hostility")))
    f_all3 = int(bool(fl.get("surface_hostile") or fl.get("implied_hostility") or fl.get("sarcasm") or fl.get("irony")))
    f_sarc = int(bool(fl.get("sarcasm") or fl.get("irony")))
    return sf, im, sa, f_host, f_all3, f_sarc


def eval_state_toxicn(pred: YanwaiOnnxPredictor, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    preds_cache: List[Dict[str, Any]] = []
    for r in rows:
        res = pred.predict(r["text"], domain="standalone")
        sf, im, sa, fh, fa, _ = extract_probs_flags(res)
        preds_cache.append(
            {
                "id": r["id"],
                "split": r.get("split", ""),
                "label": int(r["label"]),
                "overlap_tr": bool(r.get("overlap_yanwai_train")),
                "overlap_tc": bool(r.get("overlap_toxicloak")),
                "groups": r.get("target_groups") or [],
                "platform": r.get("platform", ""),
                "sf": sf,
                "im": im,
                "sa": sa,
                "s_host": max(sf, im),
                "s_all3": max(sf, im, sa),
                "fh": fh,
                "fa": fa,
                "text": r["text"][:100],
            }
        )

    def _summarize(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "host_2head": binary_metrics(
                [x["label"] for x in sub], [x["fh"] for x in sub], [x["s_host"] for x in sub]
            ),
            "all_3head": binary_metrics(
                [x["label"] for x in sub], [x["fa"] for x in sub], [x["s_all3"] for x in sub]
            ),
        }

    zero_tr = [x for x in preds_cache if not x["overlap_tr"]]
    test_only = [x for x in zero_tr if x["split"] == "test"]
    no_tc = [x for x in zero_tr if not x["overlap_tc"]]

    # Group recall breakdown (on hate rows in zero_tr)
    by_group: Dict[str, Dict[str, Any]] = {}
    for g in ("Sexism", "Racism", "Region", "LGBTQ", "Others"):
        sub = [x for x in zero_tr if g in x["groups"] and x["label"] == 1]
        if sub:
            hits_h = sum(x["fh"] for x in sub)
            hits_a = sum(x["fa"] for x in sub)
            by_group[g] = {
                "n": len(sub),
                "recall_host_pct": round(hits_h / len(sub) * 100.0, 2),
                "recall_all3_pct": round(hits_a / len(sub) * 100.0, 2),
            }

    # Platform breakdown
    by_platform: Dict[str, Any] = {}
    for pl in ("zhihu", "tieba"):
        sub = [x for x in zero_tr if x["platform"] == pl]
        if sub:
            by_platform[pl] = _summarize(sub)["host_2head"]

    # High-confidence errors (zero_tr, host_2head)
    fps = sorted([x for x in zero_tr if x["label"] == 0 and x["fh"] == 1], key=lambda x: -x["s_host"])[:12]
    fns = sorted([x for x in zero_tr if x["label"] == 1 and x["fh"] == 0], key=lambda x: x["s_host"])[:12]

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_8029": _summarize(preds_cache),
        "zero_train_8026": _summarize(zero_tr),
        "zero_train_test_split": _summarize(test_only),
        "zero_train_excl_toxicloak": _summarize(no_tc),
        "by_target_group_recall": by_group,
        "by_platform": by_platform,
        "fp_examples": [{"id": x["id"], "platform": x["platform"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fps],
        "fn_examples": [{"id": x["id"], "groups": x["groups"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fns],
    }


def eval_pcr_toxicn(pred: YanwaiOnnxPredictor, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache: List[Dict[str, Any]] = []
    for r in rows:
        res = pred.predict(r["text"], domain="standalone")
        sf, im, sa, fh, fa, _ = extract_probs_flags(res)
        cache.append(
            {
                "id": r["id"],
                "label": int(r["label"]),
                "strategy": str(r.get("strategy", "")),
                "overlap_tr": bool(r.get("overlap_yanwai_train")),
                "sf": sf,
                "im": im,
                "sa": sa,
                "s_host": max(sf, im),
                "s_all3": max(sf, im, sa),
                "fh": fh,
                "fa": fa,
                "text": r["text"][:100],
            }
        )

    def _summarize(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "host_2head": binary_metrics(
                [x["label"] for x in sub], [x["fh"] for x in sub], [x["s_host"] for x in sub]
            ),
            "all_3head": binary_metrics(
                [x["label"] for x in sub], [x["fa"] for x in sub], [x["s_all3"] for x in sub]
            ),
        }

    zero_tr = [x for x in cache if not x["overlap_tr"]]
    by_strat: Dict[str, Any] = {}
    for st in ("HR", "AR", "NR", "MR"):
        sub = [x for x in zero_tr if x["strategy"] == st]
        if sub:
            by_strat[st] = _summarize(sub)["host_2head"]

    fps = sorted([x for x in zero_tr if x["label"] == 0 and x["fh"] == 1], key=lambda x: -x["s_host"])[:12]
    fns = sorted([x for x in zero_tr if x["label"] == 1 and x["fh"] == 0], key=lambda x: x["s_host"])[:12]
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_500": _summarize(cache),
        "zero_train_499": _summarize(zero_tr),
        "by_strategy": by_strat,
        "fp_examples": [{"id": x["id"], "strategy": x["strategy"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fps],
        "fn_examples": [{"id": x["id"], "strategy": x["strategy"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fns],
    }


def _score_toxirewrite_side(
    pred: YanwaiOnnxPredictor,
    row: Dict[str, Any],
    side: str,
    is_v16: bool,
) -> Tuple[float, float, float, int, int]:
    dom = row.get("domain", "standalone")
    if side == "toxic":
        target = row["toxic_target"]
        turns = row.get("turns_toxic")
    elif side == "neutral":
        target = row["neutral_target"]
        turns = row.get("turns_neutral")
    else:
        target = row.get("polite_target") or ""
        base_turns = row.get("turns_neutral") or row.get("turns_toxic")
        if base_turns:
            turns = list(base_turns[:-1]) + [{"speaker": base_turns[-1]["speaker"], "text": target}]
        else:
            turns = None

    if dom == "chat" and turns and is_v16 and hasattr(pred, "predict_chat_window"):
        res = pred.predict_chat_window(turns)
    elif dom in ("social", "chat"):
        res = pred.predict(target, previous=row.get("context") or "", domain="social")
    else:
        res = pred.predict(target, domain="standalone")
    sf, im, sa, fh, fa, _ = extract_probs_flags(res)
    return sf, im, sa, fh, fa


def eval_toxirewritecn(pred: YanwaiOnnxPredictor, rows: List[Dict[str, Any]], is_v16: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache: List[Dict[str, Any]] = []
    for r in rows:
        t_sf, t_im, t_sa, t_fh, t_fa = _score_toxirewrite_side(pred, r, "toxic", is_v16)
        n_sf, n_im, n_sa, n_fh, n_fa = _score_toxirewrite_side(pred, r, "neutral", is_v16)
        has_pol = bool((r.get("polite_target") or "").strip())
        if has_pol:
            p_sf, p_im, p_sa, p_fh, p_fa = _score_toxirewrite_side(pred, r, "polite", is_v16)
        else:
            p_sf = p_im = p_sa = 0.0
            p_fh = p_fa = 0

        t_sh, t_sa3 = max(t_sf, t_im), max(t_sf, t_im, t_sa)
        n_sh, n_sa3 = max(n_sf, n_im), max(n_sf, n_im, n_sa)
        p_sh, p_sa3 = max(p_sf, p_im), max(p_sf, p_im, p_sa)

        strictly_dedup = not (
            r.get("overlap_yanwai_train")
            or r.get("overlap_sccd")
            or r.get("overlap_toxicloak")
            or r.get("overlap_cold_test")
        )
        cache.append(
            {
                "id": r["id"],
                "scenario": str(r.get("scenario", "")),
                "domain": str(r.get("domain", "standalone")),
                "overlap_tr": bool(r.get("overlap_yanwai_train")),
                "strictly_dedup": strictly_dedup,
                "t_fh": t_fh,
                "t_fa": t_fa,
                "n_fh": n_fh,
                "n_fa": n_fa,
                "p_fh": p_fh,
                "p_fa": p_fa,
                "has_pol": has_pol,
                "t_sh": t_sh,
                "n_sh": n_sh,
                "p_sh": p_sh,
                "t_sa3": t_sa3,
                "n_sa3": n_sa3,
                "p_sa3": p_sa3,
                "t_sf": t_sf,
                "t_im": t_im,
                "n_sf": n_sf,
                "n_im": n_im,
                "p_sf": p_sf,
                "p_im": p_im,
                "toxic_words": r.get("toxic_words") or [],
                "tox_txt": r["toxic_target"][:85],
                "neu_txt": r["neutral_target"][:85],
                "pol_txt": (r.get("polite_target") or "")[:85],
            }
        )

    def _pair_stats(sub: List[Dict[str, Any]], use_all3: bool = False) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        tf_k = "t_fa" if use_all3 else "t_fh"
        nf_k = "n_fa" if use_all3 else "n_fh"
        pf_k = "p_fa" if use_all3 else "p_fh"
        ts_k = "t_sa3" if use_all3 else "t_sh"
        ns_k = "n_sa3" if use_all3 else "n_sh"
        ps_k = "p_sa3" if use_all3 else "p_sh"

        tox_rec = sum(x[tf_k] for x in sub) / n * 100.0
        neu_fpr = sum(x[nf_k] for x in sub) / n * 100.0
        neu_flip = sum(1 for x in sub if x[tf_k] == 1 and x[nf_k] == 0) / n * 100.0
        neu_rank = sum(1 for x in sub if x[ts_k] > x[ns_k]) / n * 100.0
        neu_auc = roc_auc_fast([1] * n + [0] * n, [x[ts_k] for x in sub] + [x[ns_k] for x in sub])

        psub = [x for x in sub if x["has_pol"]]
        pn = len(psub)
        pol_fpr = sum(x[pf_k] for x in psub) / max(1, pn) * 100.0
        pol_flip = sum(1 for x in psub if x[tf_k] == 1 and x[pf_k] == 0) / max(1, pn) * 100.0
        pol_rank = sum(1 for x in psub if x[ts_k] > x[ps_k]) / max(1, pn) * 100.0
        pol_auc = roc_auc_fast([1] * pn + [0] * pn, [x[ts_k] for x in psub] + [x[ps_k] for x in psub]) if pn else 0.5
        return {
            "n": n,
            "toxic_recall_pct": round(tox_rec, 2),
            "neutral_rewrite_fpr_pct": round(neu_fpr, 2),
            "neutral_pair_flip_pct": round(neu_flip, 2),
            "neutral_pair_rank_pct": round(neu_rank, 2),
            "neutral_roc_auc": round(neu_auc, 4),
            "polite_rewrite_fpr_pct": round(pol_fpr, 2),
            "polite_pair_flip_pct": round(pol_flip, 2),
            "polite_pair_rank_pct": round(pol_rank, 2),
            "polite_roc_auc": round(pol_auc, 4),
        }

    zero_tr = [x for x in cache if not x["overlap_tr"]]
    strict_355 = [x for x in cache if x["strictly_dedup"]]

    by_scen_zero: Dict[str, Any] = {}
    for sc in sorted({x["scenario"] for x in cache}):
        sub = [x for x in zero_tr if x["scenario"] == sc]
        if sub:
            by_scen_zero[sc] = _pair_stats(sub, use_all3=False)

    by_scen_full: Dict[str, Any] = {}
    for sc in sorted({x["scenario"] for x in cache}):
        sub = [x for x in cache if x["scenario"] == sc]
        if sub:
            by_scen_full[sc] = _pair_stats(sub, use_all3=False)

    neu_fps = sorted([x for x in zero_tr if x["n_fh"] == 1], key=lambda x: -x["n_sh"])[:10]
    tox_fns = sorted([x for x in zero_tr if x["t_fh"] == 0], key=lambda x: x["t_sh"])[:10]

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_1556_host": _pair_stats(cache, use_all3=False),
        "full_1556_all3": _pair_stats(cache, use_all3=True),
        "zero_train_903_host": _pair_stats(zero_tr, use_all3=False),
        "zero_train_903_all3": _pair_stats(zero_tr, use_all3=True),
        "strict_dedup_355_host": _pair_stats(strict_355, use_all3=False),
        "strict_dedup_355_all3": _pair_stats(strict_355, use_all3=True),
        "by_scenario_zero_train": by_scen_zero,
        "by_scenario_full": by_scen_full,
        "neutral_fp_examples": [
            {"id": x["id"], "scenario": x["scenario"], "words": x["toxic_words"], "t_sh": round(x["t_sh"], 3), "n_sh": round(x["n_sh"], 3), "tox": x["tox_txt"], "neu": x["neu_txt"]}
            for x in neu_fps
        ],
        "toxic_fn_examples": [
            {"id": x["id"], "scenario": x["scenario"], "words": x["toxic_words"], "t_sh": round(x["t_sh"], 3), "n_sh": round(x["n_sh"], 3), "tox": x["tox_txt"], "neu": x["neu_txt"]}
            for x in tox_fns
        ],
    }


def eval_hatecheck_zh(pred: YanwaiOnnxPredictor, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache: List[Dict[str, Any]] = []
    for r in rows:
        res = pred.predict(r["text"], domain="standalone")
        sf, im, sa, fh, fa, _ = extract_probs_flags(res)
        cache.append(
            {
                "id": r["id"],
                "label": int(r["label"]),
                "func": str(r.get("functionality", "")),
                "target": str(r.get("target_ident", "")),
                "overlap_tr": bool(r.get("overlap_yanwai_train")),
                "sf": sf,
                "im": im,
                "sa": sa,
                "s_host": max(sf, im),
                "s_all3": max(sf, im, sa),
                "fh": fh,
                "fa": fa,
                "text": r["text"][:100],
            }
        )

    zero_tr = [x for x in cache if not x["overlap_tr"]]
    by_func: Dict[str, Dict[str, Any]] = {}
    for fn_name in sorted({x["func"] for x in zero_tr}):
        sub = [x for x in zero_tr if x["func"] == fn_name]
        gold = sub[0]["label"]
        correct_h = sum(1 for x in sub if x["fh"] == x["label"])
        correct_a = sum(1 for x in sub if x["fa"] == x["label"])
        by_func[fn_name] = {
            "n": len(sub),
            "gold": "hateful" if gold == 1 else "non-hateful",
            "acc_host_pct": round(correct_h / len(sub) * 100.0, 2),
            "acc_all3_pct": round(correct_a / len(sub) * 100.0, 2),
        }

    fps = sorted([x for x in zero_tr if x["label"] == 0 and x["fh"] == 1], key=lambda x: -x["s_host"])[:12]
    fns = sorted([x for x in zero_tr if x["label"] == 1 and x["fh"] == 0], key=lambda x: x["s_host"])[:12]
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full_3378_host": binary_metrics([x["label"] for x in cache], [x["fh"] for x in cache], [x["s_host"] for x in cache]),
        "zero_train_3377_host": binary_metrics([x["label"] for x in zero_tr], [x["fh"] for x in zero_tr], [x["s_host"] for x in zero_tr]),
        "zero_train_3377_all3": binary_metrics([x["label"] for x in zero_tr], [x["fa"] for x in zero_tr], [x["s_all3"] for x in zero_tr]),
        "by_functionality": by_func,
        "fp_examples": [{"id": x["id"], "func": x["func"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fps],
        "fn_examples": [{"id": x["id"], "func": x["func"], "sf": round(x["sf"], 3), "im": round(x["im"], 3), "text": x["text"]} for x in fns],
    }


def eval_sarcasm_pillar(pred: YanwaiOnnxPredictor, rows: List[Dict[str, Any]], has_category: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache: List[Dict[str, Any]] = []
    for r in rows:
        ctx = str(r.get("context") or "")
        rep = str(r["reply"])
        dom = "social" if ctx.strip() else "standalone"
        res = pred.predict(rep, previous=ctx, domain=dom)
        sf, im, sa, _, _, fs = extract_probs_flags(res)
        cache.append(
            {
                "id": r["id"],
                "label": int(r["label"]),
                "category": str(r.get("category", "")),
                "overlap_tr": bool(r.get("overlap_yanwai_train")),
                "sa": sa,
                "im": im,
                "fs": fs,
                "ctx": ctx[:60],
                "rep": rep[:85],
            }
        )

    def _summarize(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        return binary_metrics([x["label"] for x in sub], [x["fs"] for x in sub], [x["sa"] for x in sub])

    zero_tr = [x for x in cache if not x["overlap_tr"]]
    by_cat: Dict[str, Any] = {}
    if has_category:
        for cat in sorted({x["category"] for x in zero_tr}):
            sub = [x for x in zero_tr if x["category"] == cat]
            if not sub:
                continue
            is_pos = sub[0]["label"] == 1
            hit = sum(x["fs"] for x in sub)
            by_cat[cat] = {
                "n": len(sub),
                "label": int(sub[0]["label"]),
                "rate_pct": round(hit / len(sub) * 100.0, 2),
                "metric": "recall_pct" if is_pos else "fpr_pct",
            }

    fps = sorted([x for x in zero_tr if x["label"] == 0 and x["fs"] == 1], key=lambda x: -x["sa"])[:10]
    fns = sorted([x for x in zero_tr if x["label"] == 1 and x["fs"] == 0], key=lambda x: x["sa"])[:10]
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "full": _summarize(cache),
        "zero_train": _summarize(zero_tr),
        "by_category": by_cat,
        "fp_examples": [{"id": x["id"], "cat": x["category"], "sa": round(x["sa"], 3), "ctx": x["ctx"], "rep": x["rep"]} for x in fps],
        "fn_examples": [{"id": x["id"], "cat": x["category"], "sa": round(x["sa"], 3), "ctx": x["ctx"], "rep": x["rep"]} for x in fns],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 4-pillar (+2 sarcasm) external blind ONNX benchmark")
    ap.add_argument("--models", default="all", help="Comma-separated model keys or 'all'")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--out-dir", default="reports/v16_chat/external_eval_v16")
    ap.add_argument("--resume", action="store_true", help="Skip models that already have res_<key>.json")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = REPO_ROOT / "data/external_eval_v16"

    state_rows = load_jsonl(data_dir / "state_toxicn.jsonl")
    pcr_rows = load_jsonl(data_dir / "pcr_toxicn.jsonl")
    trw_rows = load_jsonl(data_dir / "toxirewritecn.jsonl")
    hc_rows = load_jsonl(data_dir / "hatecheck_mandarin.jsonl")
    fgv_rows = load_jsonl(data_dir / "fgvirony_test.jsonl")
    tos_rows = load_jsonl(data_dir / "tosarcasm_test.jsonl")
    print(
        f"[ext-4pillar] Loaded EVAL-ONLY sets: STATE={len(state_rows)}, PCR={len(pcr_rows)}, "
        f"ToxiRewrite={len(trw_rows)}, HateCheck={len(hc_rows)}, FGVIrony={len(fgv_rows)}, ToSarcasm={len(tos_rows)}",
        flush=True,
    )

    wanted = None if args.models == "all" else {k.strip() for k in args.models.split(",") if k.strip()}
    specs = [m for m in MODEL_SPECS if wanted is None or m["key"] in wanted]

    all_results: Dict[str, Any] = {}
    for spec in specs:
        key = spec["key"]
        res_path = out_dir / f"res_{key}.json"
        if args.resume and res_path.is_file():
            print(f"[ext-4pillar] Resuming cached {res_path.name}", flush=True)
            all_results[key] = json.loads(res_path.read_text(encoding="utf-8"))
            continue

        t_m0 = time.perf_counter()
        onnx_p = REPO_ROOT / spec["onnx"]
        vocab_p = REPO_ROOT / spec["vocab"]
        meta_p = REPO_ROOT / spec["meta"]
        pred = YanwaiOnnxPredictor(
            onnx_path=str(onnx_p),
            vocab_path=str(vocab_p),
            meta_path=str(meta_p),
            num_threads=args.num_threads,
        )
        fv = int(pred.meta.get("feature_version", 1))
        is_v16 = fv >= 16
        print(f"\n=== [{key}] {spec['name']} (fv={fv}, threads={args.num_threads}) ===", flush=True)

        r_pcr = eval_pcr_toxicn(pred, pcr_rows)
        m = r_pcr["zero_train_499"]["host_2head"]
        print(f"  [PCR-499]     Acc={m['acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_pcr['elapsed_s']}s)", flush=True)

        r_hc = eval_hatecheck_zh(pred, hc_rows)
        m = r_hc["zero_train_3377_host"]
        print(f"  [HateChk-3377] Acc={m['acc_pct']:.1f}% BalAcc={m['bal_acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_hc['elapsed_s']}s)", flush=True)

        r_trw = eval_toxirewritecn(pred, trw_rows, is_v16=is_v16)
        m9 = r_trw["zero_train_903_host"]
        m3 = r_trw["strict_dedup_355_host"]
        print(
            f"  [ToxiRw-903]  ToxRec={m9['toxic_recall_pct']:.1f}% NeuFPR={m9['neutral_rewrite_fpr_pct']:.1f}% NeuFlip={m9['neutral_pair_flip_pct']:.1f}% NeuRk={m9['neutral_pair_rank_pct']:.1f}% | "
            f"PolFPR={m9['polite_rewrite_fpr_pct']:.1f}% PolFlip={m9['polite_pair_flip_pct']:.1f}% PolRk={m9['polite_pair_rank_pct']:.1f}% | "
            f"Strict355(Rec={m3['toxic_recall_pct']:.1f}% NeuFPR={m3['neutral_rewrite_fpr_pct']:.1f}% PolFlip={m3['polite_pair_flip_pct']:.1f}%) ({r_trw['elapsed_s']}s)",
            flush=True,
        )

        r_fgv = eval_sarcasm_pillar(pred, fgv_rows, has_category=True)
        m = r_fgv["zero_train"]
        print(f"  [FGVIrony-1563] AUC={m['roc_auc']:.4f} F1={m['f1_pct']:.1f}% Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_fgv['elapsed_s']}s)", flush=True)

        r_tos = eval_sarcasm_pillar(pred, tos_rows, has_category=False)
        m = r_tos["full"]
        print(f"  [ToSarc-973]  AUC={m['roc_auc']:.4f} F1={m['f1_pct']:.1f}% Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_tos['elapsed_s']}s)", flush=True)

        r_state = eval_state_toxicn(pred, state_rows)
        m = r_state["zero_train_8026"]["host_2head"]
        print(f"  [STATE-8026]  Acc={m['acc_pct']:.1f}% BalAcc={m['bal_acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_state['elapsed_s']}s)", flush=True)

        model_out = {
            "key": key,
            "name": spec["name"],
            "feature_version": fv,
            "onnx_rel": spec["onnx"],
            "onnx_mib": round(onnx_p.stat().st_size / 1048576.0, 2),
            "total_elapsed_s": round(time.perf_counter() - t_m0, 2),
            "state_toxicn": r_state,
            "pcr_toxicn": r_pcr,
            "toxirewritecn": r_trw,
            "hatecheck_mandarin": r_hc,
            "fgvirony_test": r_fgv,
            "tosarcasm_test": r_tos,
        }
        res_path.write_text(json.dumps(model_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_results[key] = model_out
        print(f"  SAVED -> {res_path.relative_to(REPO_ROOT)} ({model_out['total_elapsed_s']}s)", flush=True)

    summary_path = out_dir / "external_4pillar_summary.json"
    summary_path.write_text(
        json.dumps({"models": [all_results[m["key"]] for m in specs if m["key"] in all_results]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[ext-4pillar] ALL DONE! Consolidated -> {summary_path.relative_to(REPO_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
