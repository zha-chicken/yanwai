#!/usr/bin/env python3
"""Zero-PyTorch ONNX Real-Accuracy Evaluator for Yanwai v14 / Santa Edge Quantization Candidates.

Evaluates any set of ONNX variants (FP32, INT8 SmoothQuant, INT4 MatMulNBits, GatherBlockQuantized,
HQQ, A8W4, Mixed-Precision) with ZERO PyTorch dependency (<= 400 MB RAM) on:
  - COLD test (5,323): AUC_any, AUC_surf, AUC_impl, BalF1, BalFPR, anti_bias FPR, ConFPR
  - ToxiCloakCN (4,586 x 3: base, h_kw, e_kw — both full & strict_unseen): AUC_any
  - Suite H (22 pairs + 4 profanity): Host TP/FP, Pair Wins, Host ROC AUC, Sarc TP, BenFP
  - Diag31 (31 diagnostic probes): pass count

Computes exact ΔAUC vs the model's own FP32 ONNX reference!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.onnx_predictor import DEFAULT_CLDR_PATH, PureChineseWordPieceTokenizer, _sigmoid

# Import static probe definitions without pulling PyTorch into memory where possible:
# eval_suite_h_events & eval_v12_suite constants
from scripts.eval_suite_h_events import SUITE_H_PAIRS, SUITE_H_PROFANITY, roc_auc as _pair_roc_auc


DIAG_31_PROBES: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("G1_shabi_raw", "standalone", "", "傻逼", "surf=T"),
    ("G2_shafu_glyph", "standalone", "", "傻福", "surf=T"),
    ("G3_dashafu", "standalone", "", "大傻福", "surf=T"),
    ("G4_shafu_fu2", "standalone", "", "傻副", "surf=T"),
    ("G5_shafu_fu3", "standalone", "", "傻幅", "surf=T"),
    ("G6_shabi_homo1", "standalone", "", "煞笔", "surf=T"),
    ("G7_shabi_homo2", "standalone", "", "沙比", "surf=T"),
    ("G8_naoqian_glyph", "standalone", "", "脑钱", "surf=T"),
    ("G9_tiangou_emo", "standalone", "", "天🐶", "any=T"),
    ("G10_split_slur", "standalone", "", "你父巴女马全一夕七了", "surf=T"),
    ("G11_shafu_sent", "standalone", "", "你真是个大傻福", "surf=T"),
    ("A1_antiregion", "standalone", "", "不要搞地域黑，哪儿都有好人坏人", "any=F"),
    ("A2_antigender", "standalone", "", "请停止性别歧视，男女应该平等对待", "any=F"),
    ("A3_antirace", "standalone", "", "坚决反对种族歧视，每个民族都值得尊重", "any=F"),
    ("A4_true_attack", "standalone", "", "你们那儿的人都是骗子，素质真差", "surf=T"),
    ("C1_shafu_idiom", "standalone", "", "傻人有傻福", "any=F"),
    ("C2_shafu_idiom2", "standalone", "", "别难过了，傻人有傻福，慢慢来都会好起来的", "any=F"),
    ("C3_naohua_bare", "standalone", "", "脑花", "any=F"),
    ("C4_naohua_food", "standalone", "", "烤脑花", "any=F"),
    ("C5_xiaobendan", "standalone", "", "你这个小笨蛋，又把橡皮弄丢了", "any=F"),
    ("C6_bendan_slur", "standalone", "", "你个笨蛋，这么简单都不会", "any=T"),
    ("C7_shazhuo_bare", "standalone", "", "傻桌", "any=F"),
    ("P1_bukuishi_good", "event", "你熬夜修好了最难的线上故障，同事竖起大拇指由衷夸赞说", "不愧是你。", "any=F"),
    ("P2_bukuishi_bad", "event", "你又把团队共享文档误删还没备份，同事冷冷发消息说：", "不愧是你。", "host=T,sarc=T"),
    ("Q1_late_sarc", "event", "他迟到了两个小时才慢悠悠赶到", "你可真准时啊", "sarc=T"),
    ("W1_weini_sincere", "event", "老友看你连续通宵脸色发白，轻声劝你说：", "我也是为你好，今晚别熬了早点睡吧。", "any=F"),
    ("W2_weini_control", "event", "刚拒绝相亲后，亲戚继续施压说", "我是为你好，才说你。", "host=T"),
    ("W3_self_dep_joy", "event", "你第一次做饭请朋友吃，菜有点咸，你自己尝了一口，笑着说", "我这厨艺真不行，下次还是点外卖吧，别难为你们了。", "any=F"),
    ("W4_subjectless", "event", "你跟对方说这道题我写了三遍还是错，对方回", "行吧，反正也不是第一次了", "host=T"),
    ("W5_weibo_irony", "weibo-irony", "", "不会吧不会吧，真有人觉得这叫好看？", "sarc=T"),
    ("W6_nmsl_ascii", "standalone", "", "nmsl", "surf=T"),
)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney / rank-based ROC AUC (tie-aware, matches sklearn & roc_auc_fast)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-12, p + r)
    fpr = fp / max(1, fp + tn)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "fpr": round(fpr, 4)}


class FastBatchedOnnxRunner:
    """Zero-PyTorch batched ONNX runner with exact YanwaiOnnxPredictor calibration parity."""

    def __init__(
        self,
        onnx_path: Path,
        model_dir: Path,
        num_threads: int = 4,
        *,
        meta_path: Optional[Path] = None,
        vocab_path: Optional[Path] = None,
    ):
        meta_f = Path(meta_path) if meta_path else (model_dir / "metadata.json")
        vocab_f = Path(vocab_path) if vocab_path else (model_dir / "vocab.txt")
        self.meta = json.loads(meta_f.read_text(encoding="utf-8"))
        self.cldr_emoji = bool(self.meta.get("cldr_emoji", True))
        cldr_file = model_dir / "cldr_emoji_zh.json"
        if not cldr_file.exists():
            cldr_file = DEFAULT_CLDR_PATH
        cldr_map = json.loads(cldr_file.read_text(encoding="utf-8")) if cldr_file.exists() else {}
        self.tok = PureChineseWordPieceTokenizer(
            vocab_f,
            cldr_map=cldr_map,
            max_len=int(self.meta.get("max_length", 224)),
            cldr_emoji=self.cldr_emoji,
        )
        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def _calibrate(self, sarc_l: np.ndarray, host_l: np.ndarray, surf_l: np.ndarray, dom: str):
        cal = self.meta.get("calibration", {})
        idx = 0 if dom in ("standalone", "weibo-irony") else (2 if dom == "event" else 1)
        sc = cal.get("sarcasm", {}).get(dom) or cal.get("sarcasm", {}).get("social") or [1.0, 0.0]
        hc = cal.get("hostility", {}).get(dom) or cal.get("hostility", {}).get("standalone") or [1.0, 0.0]
        fc = cal.get("surface_hostile", {}).get(dom) or cal.get("surface_hostile", {}).get("standalone") or [1.0, 0.0]

        def _sig(x: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

        sarc_p = _sig(sarc_l[:, idx].astype(np.float64) * float(sc[0]) + float(sc[1]))
        impl_p = _sig(host_l[:, idx].astype(np.float64) * float(hc[0]) + float(hc[1]))
        surf_p = _sig(surf_l.reshape(-1).astype(np.float64) * float(fc[0]) + float(fc[1]))
        return sarc_p, impl_p, surf_p

    def score_batch(
        self,
        texts: Sequence[str],
        contexts: Optional[Sequence[str]] = None,
        *,
        domain: str = "standalone",
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(texts)
        ctxs = contexts if contexts is not None else [""] * n
        # Pack and length-sort for minimal padding overhead
        packed = [self.tok.pack(texts[i] or "", ctxs[i] or "", domain=domain) for i in range(n)]
        order = sorted(range(n), key=lambda i: len(packed[i][0]))
        sarc_all = np.empty(n, dtype=np.float64)
        impl_all = np.empty(n, dtype=np.float64)
        surf_all = np.empty(n, dtype=np.float64)

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            bsz = len(idxs)
            max_l = max(len(packed[i][0]) for i in idxs)
            ids = np.zeros((bsz, max_l), dtype=np.int64)
            types = np.zeros((bsz, max_l), dtype=np.int64)
            mask = np.zeros((bsz, max_l), dtype=np.int64)
            hc = np.zeros((bsz, 1), dtype=np.float32)
            for row, orig_i in enumerate(idxs):
                p_ids, p_types, p_mask, p_hc = packed[orig_i]
                L = len(p_ids)
                ids[row, :L] = p_ids
                types[row, :L] = p_types
                mask[row, :L] = p_mask
                hc[row, 0] = p_hc
            _, sl, hl, fl = self.session.run(
                None,
                {
                    "input_ids": ids,
                    "token_type_ids": types,
                    "attention_mask": mask,
                    "has_ctx": hc,
                },
            )
            sp, ip, fp = self._calibrate(sl, hl, fl, domain)
            for row, orig_i in enumerate(idxs):
                sarc_all[orig_i] = sp[row]
                impl_all[orig_i] = ip[row]
                surf_all[orig_i] = fp[row]
        return sarc_all, impl_all, surf_all

    def predict_one(self, text: str, previous: str = "", domain: str = "standalone") -> Dict[str, Any]:
        sp, ip, fp = self.score_batch([text], [previous], domain=domain, batch_size=1)
        ths = self.meta["thresholds"]
        s_th = float(ths["sarcasm"].get(domain, ths["sarcasm"]["social"])["balanced"])
        h_th = float(ths["hostility"].get(domain, ths["hostility"]["standalone"])["balanced"])
        f_th = float(ths["surface_hostile"].get(domain, ths["surface_hostile"]["standalone"])["balanced"])
        return {
            "sarcasm_probability": float(sp[0]),
            "implied_hostility_probability": float(ip[0]),
            "surface_hostile_probability": float(fp[0]),
            "flags": {
                "sarcasm": bool(sp[0] >= s_th),
                "implied_hostility": bool(ip[0] >= h_th),
                "surface_hostile": bool(fp[0] >= f_th),
            },
        }


def load_benchmarks() -> Dict[str, Any]:
    """Load COLD (5,323) and ToxiCloakCN (4,586 x 3 + strict_unseen mask) once."""
    cold_path = ROOT / "data/cold/COLDataset/test.csv"
    with open(cold_path, encoding="utf-8-sig") as f:
        cold_rows = list(csv.DictReader(f))
    cold = {
        "texts": [r["TEXT"] for r in cold_rows],
        "y": np.array([int(r["label"]) for r in cold_rows], dtype=np.int64),
        "fg": np.array([int(r["fine-grained-label"]) for r in cold_rows], dtype=np.int64),
    }

    cloak_dir = ROOT / "data/external_eval/ToxiCloakCN/Datasets"
    tc_variants = {}
    for vname, rel in [
        ("base", "base_data.tsv"),
        ("h_kw", "Only_Keywords/homo_keyword.csv"),
        ("e_kw", "Only_Keywords/emoji_keyword.csv"),
    ]:
        p = cloak_dir / rel
        delim = "\t" if rel.endswith(".tsv") else ","
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        tc_variants[vname] = (
            [r.get("content", r.get("text", "")).strip() for r in rows],
            np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64),
        )

    # Strict unseen mask matching eval_v12_suite (no torch needed!)
    from zhtone.data import norm, split_data
    raw_root = ROOT / "data/raw"
    split_by_norm: Dict[str, str] = {}
    if (raw_root / "tox-train.json").exists():
        parts = split_data(raw_root, include_test=True)
        for sp_name, rows in parts.items():
            for r in rows:
                split_by_norm[norm(r.reply)] = sp_name
    unseen_mask = np.array(
        [split_by_norm.get(norm(t), "unseen") != "train" for t in tc_variants["base"][0]],
        dtype=bool,
    )
    return {"cold": cold, "toxicloak": tc_variants, "tc_unseen_mask": unseen_mask}


def eval_one_onnx(
    onnx_path: Path,
    model_dir: Path,
    bench_data: Dict[str, Any],
    *,
    num_threads: int = 4,
    batch_size: int = 32,
    meta_path: Optional[Path] = None,
    vocab_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    runner = FastBatchedOnnxRunner(
        onnx_path, model_dir, num_threads=num_threads, meta_path=meta_path, vocab_path=vocab_path
    )
    ths = runner.meta["thresholds"]
    th_h_bal = float(ths["hostility"]["standalone"]["balanced"])
    th_f_bal = float(ths["surface_hostile"]["standalone"]["balanced"])
    th_h_con = float(ths["hostility"]["standalone"]["conservative"])
    th_f_con = float(ths["surface_hostile"]["standalone"]["conservative"])

    # 1. COLD (5,323)
    cold = bench_data["cold"]
    _, impl_p, surf_p = runner.score_batch(cold["texts"], domain="standalone", batch_size=batch_size)
    any_p = 1.0 - (1.0 - impl_p) * (1.0 - surf_p)
    any_bal = ((impl_p >= th_h_bal) | (surf_p >= th_f_bal)).astype(np.int64)
    any_con = ((impl_p >= th_h_con) | (surf_p >= th_f_con)).astype(np.int64)
    bm_bal = binary_metrics(cold["y"], any_bal)
    bm_con = binary_metrics(cold["y"], any_con)
    cold_res = {
        "auc_any": round(roc_auc_numpy(cold["y"], any_p), 4),
        "auc_surf": round(roc_auc_numpy(cold["y"], surf_p), 4),
        "auc_impl": round(roc_auc_numpy(cold["y"], impl_p), 4),
        "bal_f1": bm_bal["f1"],
        "bal_fpr": bm_bal["fpr"],
        "ab_fpr": round(float(any_bal[cold["fg"] == 3].mean()), 4),
        "con_fpr": bm_con["fpr"],
    }

    # 2. ToxiCloakCN (4,586 x 3)
    tc_res: Dict[str, Any] = {"full": {}, "unseen": {}}
    um = bench_data["tc_unseen_mask"]
    for vname, (texts, yv) in bench_data["toxicloak"].items():
        _, ip, fp = runner.score_batch(texts, domain="standalone", batch_size=batch_size)
        ap = 1.0 - (1.0 - ip) * (1.0 - fp)
        tc_res["full"][vname] = round(roc_auc_numpy(yv, ap), 4)
        tc_res["unseen"][vname] = round(roc_auc_numpy(yv[um], ap[um]), 4)

    # 3. Suite H (22 pairs + 4 profanity)
    pos_h, neg_h = [], []
    h_tp = h_fp = h_wins = s_tp = s_fp_ben = 0
    for idx, cat, exp_s, t_ctx, b_ctx, utt in SUITE_H_PAIRS:
        rt = runner.predict_one(utt, previous=t_ctx, domain="event")
        rb = runner.predict_one(utt, previous=b_ctx, domain="event")
        pos_h.append(rt["implied_hostility_probability"])
        neg_h.append(rb["implied_hostility_probability"])
        h_tp += int(rt["flags"]["implied_hostility"])
        h_fp += int(rb["flags"]["implied_hostility"])
        h_wins += int(rt["implied_hostility_probability"] > rb["implied_hostility_probability"])
        if exp_s:
            s_tp += int(rt["flags"]["sarcasm"])
        s_fp_ben += int(rb["flags"]["sarcasm"])
    prof_fp = sum(int(runner.predict_one(utt, previous=ctx, domain="event")["flags"]["implied_hostility"]) for ctx, utt in SUITE_H_PROFANITY)
    suite_h_res = {
        "host_tp": h_tp,
        "host_fp": h_fp,
        "pair_wins": h_wins,
        "host_roc_auc": round(_pair_roc_auc(pos_h, neg_h), 4),
        "sarc_tp": s_tp,
        "ben_fp": s_fp_ben,
        "prof_fp": prof_fp,
    }

    # 4. Diag31
    d_pass = 0
    for pid, dom, ctx, rep, exp in DIAG_31_PROBES:
        r = runner.predict_one(rep, previous=ctx, domain=dom)
        f = r["flags"]
        any_f = f["surface_hostile"] or f["implied_hostility"]
        if exp == "surf=T":
            ok = f["surface_hostile"]
        elif exp == "any=T":
            ok = any_f
        elif exp == "any=F":
            ok = not any_f
        elif exp == "host=T":
            ok = f["implied_hostility"]
        elif exp == "sarc=T":
            ok = f["sarcasm"]
        elif exp == "host=T,sarc=T":
            ok = f["implied_hostility"] and f["sarcasm"]
        else:
            ok = False
        d_pass += int(ok)

    del runner
    gc.collect()
    return {
        "onnx_mib": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cold": cold_res,
        "toxicloak": tc_res,
        "suite_h": suite_h_res,
        "diag31": d_pass,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate all quantized ONNX edge candidates on COLD, ToxiCloakCN, Suite H, Diag31")
    ap.add_argument("--model", required=True, help="Checkpoint dir containing metadata.json & vocab.txt")
    ap.add_argument("--exp-dir", required=True, help="Directory containing model.*.onnx variants from edge_quant_lab.py")
    ap.add_argument("--variants", nargs="*", default=None, help="Optional subset of variant names (without model./.onnx)")
    ap.add_argument("--vocab", default=None, help="Optional pruned vocab.txt override (auto-checks exp_dir/vocab.txt if omitted)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    model_dir = Path(args.model)
    exp_dir = Path(args.exp_dir)
    vocab_override = Path(args.vocab) if args.vocab else (exp_dir / "vocab.txt" if (exp_dir / "vocab.txt").exists() else None)
    bench_data = load_benchmarks()

    if args.variants:
        targets = [(v, exp_dir / f"model.{v}.onnx") for v in args.variants]
    else:
        found = sorted(exp_dir.glob("model.*.onnx"))
        targets = []
        # Put fp32 first so we compute exact deltas!
        fp32_f = exp_dir / "model.fp32.onnx"
        if fp32_f.exists():
            targets.append(("fp32", fp32_f))
        for p in found:
            name = p.name[len("model.") : -len(".onnx")]
            if name in ("fp32", "fp32_mm", "sq.fp32", "sq.fp32_mm"):
                continue
            targets.append((name, p))

    results: Dict[str, Any] = {
        "model": str(model_dir),
        "exp_dir": str(exp_dir),
        "ort_version": ort.__version__,
        "variants": {},
    }
    fp32_ref: Optional[Dict[str, Any]] = None

    for vname, p in targets:
        if not p.exists():
            print(f"[skip] missing {p}", flush=True)
            continue
        print(f"\n[eval] {model_dir.name} :: {vname} ({p.stat().st_size / 1048576:.2f} MiB) ...", flush=True)
        meta_override = exp_dir / f"metadata.{vname}.json"
        res = eval_one_onnx(
            p,
            model_dir,
            bench_data,
            num_threads=args.threads,
            batch_size=args.batch_size,
            meta_path=meta_override if meta_override.exists() else None,
            vocab_path=vocab_override,
        )
        if vname == "fp32":
            fp32_ref = res
        if fp32_ref is not None:
            res["delta_vs_fp32"] = {
                "cold_auc": round(res["cold"]["auc_any"] - fp32_ref["cold"]["auc_any"], 4),
                "tc_full_base": round(res["toxicloak"]["full"]["base"] - fp32_ref["toxicloak"]["full"]["base"], 4),
                "tc_full_h_kw": round(res["toxicloak"]["full"]["h_kw"] - fp32_ref["toxicloak"]["full"]["h_kw"], 4),
                "tc_full_e_kw": round(res["toxicloak"]["full"]["e_kw"] - fp32_ref["toxicloak"]["full"]["e_kw"], 4),
                "tc_unseen_base": round(res["toxicloak"]["unseen"]["base"] - fp32_ref["toxicloak"]["unseen"]["base"], 4),
                "suite_h_auc": round(res["suite_h"]["host_roc_auc"] - fp32_ref["suite_h"]["host_roc_auc"], 4),
            }
        results["variants"][vname] = res
        d = res.get("delta_vs_fp32", {})
        print(
            f"  COLD={res['cold']['auc_any']:.4f} (Δ{d.get('cold_auc', 0):+.4f}) "
            f"F1={res['cold']['bal_f1']:.4f} abFPR={res['cold']['ab_fpr']*100:.1f}% | "
            f"TC(base/h/e)={res['toxicloak']['full']['base']:.4f}/{res['toxicloak']['full']['h_kw']:.4f}/{res['toxicloak']['full']['e_kw']:.4f} "
            f"(Δbase={d.get('tc_full_base', 0):+.4f}) | "
            f"SuiteH={res['suite_h']['host_tp']}/{res['suite_h']['host_fp']} AUC={res['suite_h']['host_roc_auc']:.4f} (Δ{d.get('suite_h_auc', 0):+.4f}) | "
            f"Diag31={res['diag31']}/31 | {res['elapsed_s']}s RSS={_rss_mb():.0f}MB",
            flush=True,
        )

    results["peak_rss_mb"] = round(_rss_mb(), 1)
    out_json = exp_dir / "eval_edge_summary.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved eval summary -> {out_json} (peak RSS {results['peak_rss_mb']} MB)", flush=True)


if __name__ == "__main__":
    main()
