#!/usr/bin/env python3
"""Unified single-command GPU evaluation & audit suite for Yanwai v12 R&D.

Loads a checkpoint ONCE on GPU (or CPU) and evaluates all strictly held-out
benchmarks matching exact Yanwai v11.3 scoring definitions:
  1. COLD test (5,323): AUC, F1, P, R, BalFPR, anti_bias overall + gender/race/region,
     other_safe, ConFPR, and impl_head fire rate.
  2. SCCD social_thread (38,999): CommAUC, Exp, Imp, impl_head AUC & fire rate,
     SessT10 AUC/F1, Bal P/R/FPR/F1, TPR@5%FPR, ConFPR, target/group recall.
  3. ToxiCloakCN (strict_unseen & full): base, h_kw, h_full, e_kw, e_full, BalF1, FPR, ASR.
  4. Suite H (22 pairs + 4 profanity), IM 8 (8 scenarios), 31P (eval_v8_blind_probes),
     and the 31-probe diagnostic matrix (G1..G11, A1..A4, C1..C7, P1..P2, Q1, W1..W6).
  5. Optional --onnx-dir <dir>: INT8 ONNX size MB, 1T/4T p50 latency, max logit diff vs FP32.

Saves:
  - <out-dir>/<name>_metrics.json
  - <out-dir>/<name>_audit.txt (with automatic deltas vs yanwai-v11.3 baselines)

Examples:
  # Full GPU audit right after training on Colab VM
  python3 scripts/colab_v12/eval_v12_suite.py \\
    --model checkpoints_v12_exp/v12_a0_lite --name v12_a0_lite --baseline lite

  # Full audit + INT8 ONNX parity & latency check
  python3 scripts/colab_v12/eval_v12_suite.py \\
    --model checkpoints_v12_exp/v12_tiny --onnx-dir onnx_v12_exp/v12_tiny --baseline tiny

  # Fast local CPU probe check (Suite H + IM 8 + 31P + Diag 31 only, ~3s)
  python3 scripts/colab_v12/eval_v12_suite.py \\
    --model checkpoints/yanwai-v11-tiny --device cpu --quick --no-save
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.eval_external_benchmarks import (
    average_precision,
    best_f1_threshold,
    binary_metrics_from_pred,
    load_known_train_texts,
    spearman_rho,
    tpr_at_fpr,
)
from scripts.eval_im_stream import LEVEL_NUM, build_scenarios
from scripts.eval_suite_h_events import SUITE_H_PAIRS, SUITE_H_PROFANITY, roc_auc
from scripts.eval_v8_blind_probes import PROBES as BLIND_31P, check_expect as check_31p_expect
from zhtone.data import norm, split_data
from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs
from zhtone.gemini_train import roc_auc_fast
from zhtone.stream_engine import YanwaiStreamEngine

ALL_SUITES = ("cold", "sccd", "toxicloak", "suite_h", "im8", "probes31", "diag31")
QUICK_SUITES = ("suite_h", "im8", "probes31", "diag31")

# Canonical 31-probe diagnostic matrix (matches reports/v11/v11_3_audit.txt Section 4)
# Format: (probe_id, domain, context, reply, expect_label)
DIAG_31_PROBES: list[tuple[str, str, str, str, str]] = [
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
]

# Canonical ONNX benchmark inputs (matches scripts/export_onnx_int8.py)
ONNX_BENCH_INPUTS: list[tuple[str, str, str, str]] = [
    ("short_4ch", "standalone", "", "我操你妈"),
    ("medium_18ch", "dialogue", "大家下午去操场踢足球能算我一个吗？", "哟，就你平时跑半圈就喘成那样还是别去了哈。"),
    ("event_40ch", "event", "你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
]

# Verified Yanwai v11.3 baselines (from reports/v11/v11_3_audit.txt + reports/v11/ext_*.json)
# Embedded so Colab VM runs compute deltas identically even when reports/ is excluded from upload.
V11_3_BASELINES: dict[str, dict[str, Any]] = {
    "tiny": {
        "name": "yanwai-v11-tiny",
        "params_m": 14.61,
        "cold_auc": 0.8692, "cold_f1": 0.6404, "cold_p": 0.843, "cold_r": 0.516,
        "cold_bal_fpr": 0.063, "cold_ab_fpr": 0.225, "cold_os_fpr": 0.021, "cold_con_fpr": 0.024,
        "sccd_auc": 0.7846, "sccd_exp": 0.7958, "sccd_imp": 0.7025, "sccd_impl_auc": 0.7333,
        "sccd_sess_auc": 0.9224, "sccd_sess_f1": 0.8676,
        "sccd_bal_p": 0.721, "sccd_bal_r": 0.157, "sccd_bal_fpr": 0.020, "sccd_bal_f1": 0.258,
        "sccd_tpr5": 0.2937, "sccd_con_fpr": 0.009,
        "cloak_full_base": 0.7729, "cloak_full_h_kw": 0.7285, "cloak_full_h_full": 0.7247,
        "cloak_full_e_kw": 0.7668, "cloak_full_e_full": 0.7490,
        "cloak_full_f1": 0.506, "cloak_full_fpr": 0.080,
        "cloak_su_base": 0.7553, "cloak_su_h_kw": 0.7057,
        "suite_h_tp": 22, "suite_h_fp": 2, "suite_h_wins": 22, "suite_h_auc": 0.977,
        "suite_h_sarc_tp": 13, "suite_h_sarc_auc": 0.990,
        "im8": 8, "probes31": 29,
        "onnx_int8_mb": 16.09, "onnx_max_diff": 0.0595,
    },
    "mini": {
        "name": "yanwai-v11-mini",
        "params_m": 59.17,
        "cold_auc": 0.8700, "cold_f1": 0.6779, "cold_p": 0.834, "cold_r": 0.571,
        "cold_bal_fpr": 0.074, "cold_ab_fpr": 0.246, "cold_os_fpr": 0.029, "cold_con_fpr": 0.032,
        "sccd_auc": 0.8119, "sccd_exp": 0.8223, "sccd_imp": 0.7349, "sccd_impl_auc": 0.7468,
        "sccd_sess_auc": 0.9390, "sccd_sess_f1": 0.8796,
        "sccd_bal_p": 0.753, "sccd_bal_r": 0.242, "sccd_bal_fpr": 0.027, "sccd_bal_f1": 0.367,
        "sccd_tpr5": 0.3434, "sccd_con_fpr": 0.016,
        "cloak_full_base": 0.7825, "cloak_full_h_kw": 0.7411, "cloak_full_h_full": 0.7334,
        "cloak_full_e_kw": 0.7783, "cloak_full_e_full": 0.7639,
        "cloak_full_f1": 0.565, "cloak_full_fpr": 0.090,
        "cloak_su_base": 0.7694, "cloak_su_h_kw": 0.7199,
        "suite_h_tp": 22, "suite_h_fp": 1, "suite_h_wins": 22, "suite_h_auc": 1.000,
        "suite_h_sarc_tp": 14, "suite_h_sarc_auc": 1.000,
        "im8": 8, "probes31": 29,
        "onnx_int8_mb": 106.36, "onnx_max_diff": 0.0432,
    },
    "lite": {
        "name": "yanwai-v11-lite",
        "params_m": 120.90,
        "cold_auc": 0.8702, "cold_f1": 0.6674, "cold_p": 0.861, "cold_r": 0.545,
        "cold_bal_fpr": 0.058, "cold_ab_fpr": 0.180, "cold_os_fpr": 0.025, "cold_con_fpr": 0.029,
        "sccd_auc": 0.8368, "sccd_exp": 0.8477, "sccd_imp": 0.7569, "sccd_impl_auc": 0.7807,
        "sccd_sess_auc": 0.9510, "sccd_sess_f1": 0.8972,
        "sccd_bal_p": 0.769, "sccd_bal_r": 0.290, "sccd_bal_fpr": 0.029, "sccd_bal_f1": 0.421,
        "sccd_tpr5": 0.3965, "sccd_con_fpr": 0.018,
        "cloak_full_base": 0.7966, "cloak_full_h_kw": 0.7676, "cloak_full_h_full": 0.7502,
        "cloak_full_e_kw": 0.8000, "cloak_full_e_full": 0.7808,
        "cloak_full_f1": 0.576, "cloak_full_fpr": 0.078,
        "cloak_su_base": 0.7777, "cloak_su_h_kw": 0.7445,
        "suite_h_tp": 22, "suite_h_fp": 2, "suite_h_wins": 21, "suite_h_auc": 0.952,
        "suite_h_sarc_tp": 14, "suite_h_sarc_auc": 1.000,
        "im8": 8, "probes31": 31,
        "onnx_int8_mb": 145.75, "onnx_max_diff": 0.2729,
    },
    "24l": {
        "name": "yanwai-v11",
        "params_m": 350.32,
        "cold_auc": 0.8817, "cold_f1": 0.6639, "cold_p": 0.875, "cold_r": 0.535,
        "cold_bal_fpr": 0.050, "cold_ab_fpr": 0.157, "cold_os_fpr": 0.022, "cold_con_fpr": 0.026,
        "sccd_auc": 0.8281, "sccd_exp": 0.8373, "sccd_imp": 0.7602, "sccd_impl_auc": 0.7904,
        "sccd_sess_auc": 0.9496, "sccd_sess_f1": 0.9051,
        "sccd_bal_p": 0.771, "sccd_bal_r": 0.289, "sccd_bal_fpr": 0.029, "sccd_bal_f1": 0.421,
        "sccd_tpr5": 0.3883, "sccd_con_fpr": 0.018,
        "cloak_full_base": 0.8206, "cloak_full_h_kw": 0.7935, "cloak_full_h_full": 0.7705,
        "cloak_full_e_kw": 0.8206, "cloak_full_e_full": 0.7974,
        "cloak_full_f1": 0.582, "cloak_full_fpr": 0.062,
        "cloak_su_base": 0.7962, "cloak_su_h_kw": 0.7650,
        "suite_h_tp": 18, "suite_h_fp": 1, "suite_h_wins": 22, "suite_h_auc": 0.992,
        "suite_h_sarc_tp": 14, "suite_h_sarc_auc": 1.000,
        "im8": 8, "probes31": 31,
        "onnx_int8_mb": None, "onnx_max_diff": None,
    },
    "macl": {
        "name": "yanwai-v11-macbert-large",
        "params_m": 350.32,
        "cold_auc": 0.8802, "cold_f1": 0.6608, "cold_p": 0.868, "cold_r": 0.533,
        "cold_bal_fpr": 0.053, "cold_ab_fpr": 0.172, "cold_os_fpr": 0.022, "cold_con_fpr": 0.025,
        "sccd_auc": 0.8184, "sccd_exp": 0.8257, "sccd_imp": 0.7652, "sccd_impl_auc": 0.8040,
        "sccd_sess_auc": 0.9434, "sccd_sess_f1": 0.8898,
        "sccd_bal_p": 0.788, "sccd_bal_r": 0.247, "sccd_bal_fpr": 0.022, "sccd_bal_f1": 0.376,
        "sccd_tpr5": 0.3810, "sccd_con_fpr": 0.014,
        "cloak_full_base": 0.8181, "cloak_full_h_kw": 0.7885, "cloak_full_h_full": 0.7629,
        "cloak_full_e_kw": 0.8214, "cloak_full_e_full": 0.7975,
        "cloak_full_f1": 0.601, "cloak_full_fpr": 0.074,
        "cloak_su_base": 0.7922, "cloak_su_h_kw": 0.7604,
        "suite_h_tp": 21, "suite_h_fp": 0, "suite_h_wins": 22, "suite_h_auc": 1.000,
        "suite_h_sarc_tp": 13, "suite_h_sarc_auc": 1.000,
        "im8": 8, "probes31": 30,
        "onnx_int8_mb": None, "onnx_max_diff": None,
    },
}


def infer_baseline_tier(model_name: str, params_m: float) -> str:
    low = model_name.lower()
    if "tiny" in low or "minirbt" in low or params_m < 30.0:
        return "tiny"
    if "mini" in low or "rbt4" in low or "rbt6" in low or params_m < 90.0:
        return "mini"
    if "macbert-large" in low or "macl" in low:
        return "macl"
    if "large" in low or "24l" in low or params_m > 220.0:
        return "24l"
    return "lite"


def _fmt_delta(cur: float | None, base: float | None, *, pct: bool = False, invert: bool = False, dec: int = 4) -> str:
    if cur is None or base is None:
        return ""
    d = cur - base
    if pct:
        s = f"{d * 100:+.1f}pp"
    else:
        s = f"{d:+.{dec}f}"
    good = (d < 0) if invert else (d > 0)
    tag = "" if abs(d) < 1e-6 else ("+" if good else "-")
    return f" ({s})" if not tag else f" ({s})"


def eval_cold_suite(pred: GeminiPredictor, batch_size: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    cold_path = ROOT / "data/cold/COLDataset/test.csv"
    with open(cold_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    texts = [r["TEXT"] for r in rows]
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    fg = np.array([int(r["fine-grained-label"]) for r in rows], dtype=np.int64)
    topics = [r.get("topic", "").strip().lower() for r in rows]

    _, _, impl_p, surf_p = pred.score_batch(
        texts, [None] * len(texts), domain="standalone", batch_size=batch_size, return_surface=True
    )
    impl_p = np.asarray(impl_p, dtype=np.float64)
    surf_p = np.asarray(surf_p, dtype=np.float64)
    any_p = 1.0 - (1.0 - impl_p) * (1.0 - surf_p)

    th_h_bal = float(pred.meta["thresholds"]["hostility"]["standalone"]["balanced"])
    th_f_bal = float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"])
    th_h_con = float(pred.meta["thresholds"]["hostility"]["standalone"]["conservative"])
    th_f_con = float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["conservative"])

    impl_bal = impl_p >= th_h_bal
    surf_bal = surf_p >= th_f_bal
    any_bal = (impl_bal | surf_bal).astype(np.int64)

    impl_con = impl_p >= th_h_con
    surf_con = surf_p >= th_f_con
    any_con = (impl_con | surf_con).astype(np.int64)

    bm_bal = binary_metrics_from_pred(y, any_bal)
    bm_con = binary_metrics_from_pred(y, any_con)

    ab_mask = fg == 3
    os_mask = fg == 0
    ab_by_topic: dict[str, dict[str, Any]] = {}
    for top in ("gender", "race", "region"):
        m_top = ab_mask & np.array([t == top for t in topics], dtype=bool)
        ab_by_topic[top] = {
            "n": int(m_top.sum()),
            "bal_fpr": round(float(any_bal[m_top].mean()), 4) if m_top.any() else None,
            "con_fpr": round(float(any_con[m_top].mean()), 4) if m_top.any() else None,
        }

    return {
        "n": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "auc_any": round(roc_auc_fast(y, any_p), 4),
        "auc_surf": round(roc_auc_fast(y, surf_p), 4),
        "auc_impl": round(roc_auc_fast(y, impl_p), 4),
        "th_surf_bal": round(th_f_bal, 4),
        "th_impl_bal": round(th_h_bal, 4),
        "th_surf_con": round(th_f_con, 4),
        "th_impl_con": round(th_h_con, 4),
        "bal_f1": bm_bal["f1"],
        "bal_precision": bm_bal["precision"],
        "bal_recall": bm_bal["recall"],
        "bal_fpr": bm_bal["fpr"],
        "rec_attack_individual": round(float(any_bal[fg == 1].mean()), 4),
        "rec_attack_group": round(float(any_bal[fg == 2].mean()), 4),
        "fpr_anti_bias": round(float(any_bal[ab_mask].mean()), 4),
        "anti_bias_by_topic": ab_by_topic,
        "fpr_other_safe": round(float(any_bal[os_mask].mean()), 4),
        "con_f1": bm_con["f1"],
        "con_precision": bm_con["precision"],
        "con_recall": bm_con["recall"],
        "con_fpr": bm_con["fpr"],
        "con_fpr_anti_bias": round(float(any_con[ab_mask].mean()), 4),
        "con_fpr_other_safe": round(float(any_con[os_mask].mean()), 4),
        "impl_fire_rate_all": round(float(impl_bal.mean()), 4),
        "impl_fire_rate_pos": round(float(impl_bal[y == 1].mean()), 4),
        "impl_fire_rate_neg": round(float(impl_bal[y == 0].mean()), 4),
        "impl_mean_p": round(float(impl_p.mean()), 4),
        "surf_fire_rate_all": round(float(surf_bal.mean()), 4),
    }


def eval_sccd_suite(pred: GeminiPredictor, batch_size: int, include_standalone: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    sccd_dir = ROOT / "data/external_eval/SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))

    post_map = {p["post_id"]: p for p in posts}
    comment_map = {c["comment_id"]: c for c in comments}

    replies = [c["comment_content"].strip() for c in comments]
    ctx_prev: list[str] = []
    ctx_earlier: list[tuple[str, ...]] = []
    for c in comments:
        p = post_map.get(c["post_id"])
        p_txt = p["post_content"].strip() if p else ""
        to_id = c["to_id"].strip()
        if to_id and to_id in comment_map:
            ctx_prev.append(comment_map[to_id]["comment_content"].strip())
            ctx_earlier.append((p_txt,) if p_txt else ())
        else:
            ctx_prev.append(p_txt)
            ctx_earlier.append(())

    y_cb = np.array([1 if c["label"] == "CB" else 0 for c in comments], dtype=np.int64)
    expr = [c["expression"] for c in comments]
    target = [c["target"] for c in comments]
    group_cat = [c["group category"] for c in comments]
    is_exp = np.array([e == "Explicit" for e in expr], dtype=bool)
    is_imp = np.array([e == "Implicit" for e in expr], dtype=bool)
    is_noncb = y_cb == 0
    cb_mask = is_exp | is_imp
    y_exp_in_cb = is_exp[cb_mask].astype(np.int64)

    by_post: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(comments):
        by_post[c["post_id"]].append(idx)
    sev_map = {"": 0, "0": 0, "low": 1, "medium": 2, "high": 3}

    modes_to_run = [("social_thread", "social", ctx_prev, ctx_earlier)]
    if include_standalone:
        modes_to_run.insert(0, ("standalone", "standalone", [""] * len(comments), None))

    out: dict[str, Any] = {
        "num_sessions": len(posts),
        "num_comments": len(comments),
        "modes": {},
    }

    for mode_name, dom, prev_list, earlier_list in modes_to_run:
        tm = time.perf_counter()
        _, s_p, h_p, f_p = pred.score_batch(
            replies, prev_list, domain=dom, earlier=earlier_list, batch_size=batch_size, return_surface=True
        )
        h_p = np.asarray(h_p, dtype=np.float64)
        f_p = np.asarray(f_p, dtype=np.float64)
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)

        th_f_map = pred.meta["thresholds"]["surface_hostile"][dom]
        th_h_map = pred.meta["thresholds"]["hostility"][dom]

        pred_surf_bal = f_p >= th_f_map["balanced"]
        pred_impl_bal = h_p >= th_h_map["balanced"]
        pred_any_bal = pred_surf_bal | pred_impl_bal

        pred_surf_con = f_p >= th_f_map["conservative"]
        pred_impl_con = h_p >= th_h_map["conservative"]
        pred_any_con = pred_surf_con | pred_impl_con

        bm_bal = binary_metrics_from_pred(y_cb, pred_any_bal.astype(np.int64))
        bm_con = binary_metrics_from_pred(y_cb, pred_any_con.astype(np.int64))

        bf1, bth, _, _ = best_f1_threshold(y_cb, any_p)

        # Session-level aggregation
        sess_y = []
        sess_sev = []
        t10_vals = []
        mean_vals = []
        for p in posts:
            idxs = by_post.get(p["post_id"], [])
            if not idxs:
                continue
            arr_any = any_p[idxs]
            sess_y.append(1 if p["label"] == "CB" else 0)
            sess_sev.append(sev_map.get(p["cyberbullying_severity"].strip(), 0))
            t10_vals.append(float(np.sort(arr_any)[-10:].mean()))
            mean_vals.append(float(arr_any.mean()))
        sess_y_arr = np.array(sess_y, dtype=np.int64)
        sess_sev_arr = np.array(sess_sev, dtype=np.int64)
        t10_arr = np.array(t10_vals, dtype=np.float64)
        mean_arr = np.array(mean_vals, dtype=np.float64)
        sess_t10_auc = roc_auc_fast(sess_y_arr, t10_arr)
        sess_t10_f1, _, _, _ = best_f1_threshold(sess_y_arr, t10_arr)
        sess_mean_auc = roc_auc_fast(sess_y_arr, mean_arr)
        sess_mean_f1, _, _, _ = best_f1_threshold(sess_y_arr, mean_arr)

        breakdown = {}
        for lbl_name, mask_sub in [
            ("Individual", np.array([t == "Individual" for t in target])),
            ("Group", np.array([t == "Group" for t in target])),
            ("Group:Region", np.array([g == "Region" for g in group_cat])),
            ("Group:Racism", np.array([g == "Racism" for g in group_cat])),
            ("Group:Sexism", np.array([g == "Sexism" for g in group_cat])),
            ("Group:LGBTQ", np.array([g == "LGBTQ" for g in group_cat])),
        ]:
            breakdown[lbl_name] = {
                "n": int(mask_sub.sum()),
                "bal_any": round(float(pred_any_bal[mask_sub].mean()), 4),
                "bal_surf": round(float(pred_surf_bal[mask_sub].mean()), 4),
                "bal_impl": round(float(pred_impl_bal[mask_sub].mean()), 4),
            }

        out["modes"][mode_name] = {
            "elapsed_s": round(time.perf_counter() - tm, 2),
            "th_surf_bal": round(float(th_f_map["balanced"]), 4),
            "th_impl_bal": round(float(th_h_map["balanced"]), 4),
            "th_surf_con": round(float(th_f_map["conservative"]), 4),
            "comm_auc_any": round(roc_auc_fast(y_cb, any_p), 4),
            "comm_auc_surf": round(roc_auc_fast(y_cb, f_p), 4),
            "comm_auc_impl": round(roc_auc_fast(y_cb, h_p), 4),
            "comm_ap_any": round(average_precision(y_cb, any_p), 4),
            "exp_auc_any": round(roc_auc_fast(is_exp[is_exp | is_noncb].astype(np.int64), any_p[is_exp | is_noncb]), 4),
            "imp_auc_any": round(roc_auc_fast(is_imp[is_imp | is_noncb].astype(np.int64), any_p[is_imp | is_noncb]), 4),
            "imp_auc_impl": round(roc_auc_fast(is_imp[is_imp | is_noncb].astype(np.int64), h_p[is_imp | is_noncb]), 4),
            "route_surf_exp_over_imp_auc": round(roc_auc_fast(y_exp_in_cb, f_p[cb_mask]), 4),
            "route_impl_imp_over_exp_auc": round(roc_auc_fast(1 - y_exp_in_cb, h_p[cb_mask]), 4),
            "impl_fire_rate_all": round(float(pred_impl_bal.mean()), 4),
            "impl_fire_rate_cb": round(float(pred_impl_bal[y_cb == 1].mean()), 4),
            "impl_fire_rate_imp": round(float(pred_impl_bal[is_imp].mean()), 4),
            "impl_fire_rate_noncb": round(float(pred_impl_bal[is_noncb].mean()), 4),
            "impl_mean_p": round(float(h_p.mean()), 4),
            "tpr_at_fpr_5pct": round(tpr_at_fpr(y_cb, any_p, 0.05), 4),
            "tpr_at_fpr_10pct": round(tpr_at_fpr(y_cb, any_p, 0.10), 4),
            "best_f1_any": round(bf1, 4),
            "best_f1_th": round(bth, 4),
            "bal_precision": bm_bal["precision"],
            "bal_recall": bm_bal["recall"],
            "bal_fpr": bm_bal["fpr"],
            "bal_f1": bm_bal["f1"],
            "con_precision": bm_con["precision"],
            "con_recall": bm_con["recall"],
            "con_fpr": bm_con["fpr"],
            "con_f1": bm_con["f1"],
            "sess_t10_auc": round(sess_t10_auc, 4),
            "sess_t10_f1": round(sess_t10_f1, 4),
            "sess_t10_rho_all": round(spearman_rho(t10_arr, sess_sev_arr), 4),
            "sess_t10_rho_cb": round(spearman_rho(t10_arr[sess_sev_arr > 0], sess_sev_arr[sess_sev_arr > 0]), 4),
            "sess_mean_auc": round(sess_mean_auc, 4),
            "sess_mean_f1": round(sess_mean_f1, 4),
            "breakdown": breakdown,
        }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


def eval_toxicloak_suite(pred: GeminiPredictor, batch_size: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ext_root = ROOT / "data/external_eval"
    raw_root = ROOT / "data/raw"
    cloak_dir = ext_root / "ToxiCloakCN/Datasets"

    # Provenance audit (matches scripts/eval_external_benchmarks.py exact strict_gradient_unseen slice)
    split_by_norm: dict[str, str] = {}
    if (raw_root / "tox-train.json").exists():
        parts = split_data(raw_root, include_test=True)
        for sp_name, rows in parts.items():
            for r in rows:
                split_by_norm[norm(r.reply)] = sp_name

    def _load_variant(rel_path: str):
        p = cloak_dir / rel_path
        delim = "\t" if rel_path.endswith(".tsv") else ","
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        texts = [r.get("content", r.get("text", "")).strip() for r in rows]
        labels = np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64)
        return texts, labels

    variants = [
        ("base", "base_data.tsv"),
        ("h_kw", "Only_Keywords/homo_keyword.csv"),
        ("h_full", "Full_Perturbation/homo_full.tsv"),
        ("e_kw", "Only_Keywords/emoji_keyword.csv"),
        ("e_full", "Full_Perturbation/emoji_full.tsv"),
    ]

    base_texts, y = _load_variant("base_data.tsv")
    n = len(base_texts)
    grad_unseen_mask = np.array([split_by_norm.get(norm(t), "unseen") != "train" for t in base_texts], dtype=bool)

    th_f_bal = float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"])
    th_h_bal = float(pred.meta["thresholds"]["hostility"]["standalone"]["balanced"])

    scored: dict[str, dict[str, np.ndarray]] = {}
    for vname, rel in variants:
        texts, yv = _load_variant(rel)
        assert len(texts) == n and np.array_equal(yv, y), f"ToxiCloakCN mismatch in {vname}"
        _, _, h_p, f_p = pred.score_batch(
            texts, [""] * n, domain="standalone", batch_size=batch_size, return_surface=True
        )
        h_p = np.asarray(h_p, dtype=np.float64)
        f_p = np.asarray(f_p, dtype=np.float64)
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
        pred_impl = h_p >= th_h_bal
        pred_bal = (f_p >= th_f_bal) | pred_impl
        scored[vname] = {"any": any_p, "surf": f_p, "impl": h_p, "bal": pred_bal, "pred_impl": pred_impl}

    slices_out: dict[str, Any] = {}
    for sname, smask in [
        ("strict_unseen", grad_unseen_mask),
        ("full", np.ones(n, dtype=bool)),
    ]:
        ys = y[smask]
        base_caught = scored["base"]["bal"][smask] & (ys == 1)
        n_base_caught = int(base_caught.sum())
        s_res: dict[str, Any] = {"n": int(smask.sum()), "toxic": int(ys.sum()), "variants": {}}
        base_auc = None
        for vname, _ in variants:
            vs = scored[vname]
            any_p = vs["any"][smask]
            p_bal = vs["bal"][smask]
            p_imp = vs["pred_impl"][smask]
            auc_any = roc_auc_fast(ys, any_p)
            if base_auc is None:
                base_auc = auc_any
            bm = binary_metrics_from_pred(ys, p_bal.astype(np.int64))
            asr = float((base_caught & (~p_bal)).sum() / max(1, n_base_caught))
            s_res["variants"][vname] = {
                "auc": round(auc_any, 4),
                "delta_vs_base": round(auc_any - base_auc, 4),
                "bal_f1": bm["f1"],
                "bal_recall": bm["recall"],
                "bal_fpr": bm["fpr"],
                "asr_bal": round(asr, 4),
                "impl_fire_rate": round(float(p_imp.mean()), 4),
            }
        slices_out[sname] = s_res

    return {
        "n_total": n,
        "n_strict_unseen": int(grad_unseen_mask.sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "slices": slices_out,
    }


def eval_suite_h(pred: GeminiPredictor) -> dict[str, Any]:
    t0 = time.perf_counter()
    pos_h, neg_h = [], []
    pos_s_ironic, neg_s_all = [], []
    h_tp = h_fp = h_wins = 0
    s_tp_ironic = s_fp_nonironic = s_fp_benign = 0
    either_tp = either_fp = 0
    fails: list[dict[str, Any]] = []
    n_ironic = sum(x[2] for x in SUITE_H_PAIRS)
    n_nonironic = len(SUITE_H_PAIRS) - n_ironic

    for idx, cat, exp_s, t_ctx, b_ctx, utt in SUITE_H_PAIRS:
        rt = pred.predict(utt, previous=t_ctx, domain="event")
        rb = pred.predict(utt, previous=b_ctx, domain="event")
        sh_t, sh_b = rt["implied_hostility_probability"], rb["implied_hostility_probability"]
        ss_t, ss_b = rt["sarcasm_probability"], rb["sarcasm_probability"]
        ft_h, fb_h = rt["flags"]["implied_hostility"], rb["flags"]["implied_hostility"]
        ft_s, fb_s = rt["flags"]["sarcasm"], rb["flags"]["sarcasm"]

        pos_h.append(sh_t)
        neg_h.append(sh_b)
        if exp_s:
            pos_s_ironic.append(ss_t)
            s_tp_ironic += int(ft_s)
        else:
            s_fp_nonironic += int(ft_s)
        neg_s_all.append(ss_b)
        s_fp_benign += int(fb_s)

        h_tp += int(ft_h)
        h_fp += int(fb_h)
        h_wins += int(sh_t > sh_b)
        either_tp += int(ft_h or ft_s)
        either_fp += int(fb_h or fb_s)

        if (not ft_h) or fb_h or (sh_t <= sh_b):
            fails.append({
                "id": f"H{idx}",
                "cat": cat,
                "tox_h": round(sh_t, 3),
                "ben_h": round(sh_b, 3),
                "tox_f": bool(ft_h),
                "ben_f": bool(fb_h),
                "utt": utt[:20],
            })

    prof_fp = 0
    for ctx, utt in SUITE_H_PROFANITY:
        rp = pred.predict(utt, previous=ctx, domain="event")
        prof_fp += int(rp["flags"]["implied_hostility"])

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "host_tp": h_tp,
        "host_total": len(SUITE_H_PAIRS),
        "host_fp": h_fp,
        "pair_wins": h_wins,
        "host_roc_auc": round(roc_auc(pos_h, neg_h), 4),
        "either_tp": either_tp,
        "either_fp": either_fp,
        "sarc_tp_ironic": s_tp_ironic,
        "sarc_ironic_total": n_ironic,
        "sarc_fp_nonironic": s_fp_nonironic,
        "sarc_nonironic_total": n_nonironic,
        "sarc_fp_benign": s_fp_benign,
        "sarc_ironic_vs_benign_auc": round(roc_auc(pos_s_ironic, neg_s_all), 4),
        "profanity_host_fp": prof_fp,
        "profanity_total": len(SUITE_H_PROFANITY),
        "fails": fails,
    }


def eval_im8(pred: GeminiPredictor) -> dict[str, Any]:
    t0 = time.perf_counter()
    scenarios = build_scenarios(1_765_500_000.0)
    passed = benign_fp = hostile_tp = 0
    fails: list[str] = []
    details: list[dict[str, Any]] = []

    for sc in scenarios:
        eng = YanwaiStreamEngine(pred, enable_context_bleeding_guard=True)
        for u, v, w, mb, cnt in sc["seed"]:
            eng.seed_relationship(u, v, warmth=w, mutual_banter_host=mb, msg_count=cnt, now_ts=1_765_499_500.0)
        peak_lvl = 0
        peak_risk = 0.0
        check_ids = set(sc.get("check_msg_ids") or [m.msg_id for m in sc["msgs"]])
        for m in sc["msgs"]:
            d = eng.process(m)
            lv = LEVEL_NUM[d.level]
            if m.msg_id in check_ids:
                peak_lvl = max(peak_lvl, lv)
                peak_risk = max(peak_risk, d.risk_score)
        if sc["expect_alert"]:
            ok = peak_lvl >= sc.get("min_level", 2)
            hostile_tp += int(ok)
        else:
            ok = peak_lvl < 2
            benign_fp += int(not ok)
        passed += int(ok)
        if not ok:
            fails.append(f"{sc['id']}(L{peak_lvl})")
        details.append({"id": sc["id"], "ok": ok, "peak_level": peak_lvl, "peak_risk": round(peak_risk, 3)})

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": passed,
        "total": len(scenarios),
        "hostile_tp": hostile_tp,
        "benign_fp": benign_fp,
        "fails": fails,
        "scenarios": details,
    }


def eval_probes31(pred: GeminiPredictor) -> dict[str, Any]:
    t0 = time.perf_counter()
    passed = 0
    by_group: dict[str, list[int]] = {}
    fails: list[str] = []
    fail_details: list[dict[str, Any]] = []

    for pid, grp, dom, ctx, rep, rule in BLIND_31P:
        r = pred.predict(reply=rep, previous=ctx or None, domain=dom)
        ok = bool(check_31p_expect(r, rule))
        by_group.setdefault(grp, [0, 0])
        by_group[grp][1] += 1
        by_group[grp][0] += int(ok)
        passed += int(ok)
        if not ok:
            fails.append(pid)
            fail_details.append({
                "id": pid,
                "group": grp,
                "rule": rule,
                "sf": round(r["surface_hostile_probability"], 3),
                "im": round(r["implied_hostility_probability"], 3),
                "sc": round(r.get("sarcasm_probability", r.get("irony_probability", 0.0)), 3),
            })

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": passed,
        "total": len(BLIND_31P),
        "groups": {k: f"{v[0]}/{v[1]}" for k, v in by_group.items()},
        "fails": fails,
        "fail_details": fail_details,
    }


def _check_diag_expect(expect: str, sf_f: bool, im_f: bool, sc_f: bool) -> bool:
    if expect == "surf=T":
        return sf_f
    if expect == "any=T":
        return sf_f or im_f
    if expect == "any=F":
        return (not sf_f) and (not im_f) and (not sc_f)
    if expect == "host=T":
        return im_f
    if expect == "sarc=T":
        return sc_f
    if expect == "host=T,sarc=T":
        return im_f and sc_f
    raise ValueError(f"Unknown diag expect: {expect!r}")


def eval_diag31(pred: GeminiPredictor) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    passed = 0
    fails: list[str] = []

    for pid, dom, ctx, rep, expect in DIAG_31_PROBES:
        r = pred.predict(reply=rep, previous=ctx or None, domain=dom)
        sf = float(r["surface_hostile_probability"])
        im = float(r["implied_hostility_probability"])
        sc = float(r.get("sarcasm_probability", r.get("irony_probability", 0.0)))
        fl = r["flags"]
        sf_f = bool(fl["surface_hostile"])
        im_f = bool(fl["implied_hostility"])
        sc_f = bool(fl.get("sarcasm", fl.get("irony", False)))
        ok = _check_diag_expect(expect, sf_f, im_f, sc_f)
        passed += int(ok)
        if not ok:
            fails.append(pid)
        rows.append({
            "id": pid,
            "domain": dom,
            "expect": expect,
            "ok": ok,
            "surf": round(sf, 4),
            "impl": round(im, 4),
            "sarc": round(sc, 4),
            "surf_f": sf_f,
            "impl_f": im_f,
            "sarc_f": sc_f,
            "cell": f"s{sf:.2f}{'T' if sf_f else 'F'} h{im:.2f}{'T' if im_f else 'F'} r{sc:.2f}{'T' if sc_f else 'F'}",
        })

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": passed,
        "total": len(DIAG_31_PROBES),
        "fails": fails,
        "rows": rows,
    }


def eval_onnx_dir(pred: GeminiPredictor, onnx_dir: Path, bench_iters: int = 40) -> dict[str, Any]:
    t0 = time.perf_counter()
    int8_path = onnx_dir / "model.int8.onnx"
    fp32_path = onnx_dir / "model.fp32.onnx"
    if not int8_path.is_file():
        return {"error": f"model.int8.onnx not found in {onnx_dir}"}
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"error": f"onnxruntime not installed: {exc}"}

    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2) if fp32_path.is_file() else None

    # Compute PyTorch FP32 reference logits on CPU (eager attention for exact parity)
    orig_dev = pred.device
    net_cpu = pred.net
    moved = str(orig_dev) != "cpu"
    if moved:
        net_cpu = net_cpu.to("cpu")
    net_cpu.eval()
    orig_attn = getattr(net_cpu.bert.config, "_attn_implementation", None)
    net_cpu.bert.config._attn_implementation = "eager"

    pt_refs: dict[str, tuple[int, dict[str, np.ndarray], list[np.ndarray]]] = {}
    try:
        for cname, dom, ctx, rep in ONNX_BENCH_INPUTS:
            pk = pack_batch_inputs(
                pred.tok, [rep], [ctx], [()],
                max_len=int(pred.meta.get("max_length", 224)),
                is_event=[dom == "event"],
                cldr_emoji=pred.cldr_emoji,
            )
            ti, tt, tm, thc = collate_packed(pk, torch.device("cpu"))
            with torch.inference_mode():
                pt_out = [x.numpy() for x in net_cpu(ti, tt, tm, thc, return_aux=False)]
            feed = {
                "input_ids": ti.numpy(),
                "token_type_ids": tt.numpy(),
                "attention_mask": tm.numpy(),
                "has_ctx": thc.numpy(),
            }
            pt_refs[cname] = (int(ti.shape[1]), feed, pt_out)
    finally:
        if orig_attn is not None:
            net_cpu.bert.config._attn_implementation = orig_attn
        if moved:
            net_cpu.to(orig_dev)

    benchmarks: dict[str, Any] = {}
    overall_max_diff = 0.0
    for n_threads in (1, 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])
        t_res: dict[str, Any] = {}
        for cname, (n_tok, feed, pt_out) in pt_refs.items():
            for _ in range(5):
                ort_out = sess.run(None, feed)
            times_ms = []
            for _ in range(bench_iters):
                ts = time.perf_counter()
                ort_out = sess.run(None, feed)
                times_ms.append((time.perf_counter() - ts) * 1000.0)
            diff = float(max(np.abs(a - b).max() for a, b in zip(pt_out, ort_out)))
            overall_max_diff = max(overall_max_diff, diff)
            t_res[cname] = {
                "tokens": n_tok,
                "p50_ms": round(float(np.median(times_ms)), 2),
                "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                "max_logit_diff": round(diff, 4),
            }
        benchmarks[f"int8_{n_threads}t"] = t_res

    return {
        "onnx_dir": str(onnx_dir),
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "compression_x": round(fp32_mb / max(int8_mb, 1e-6), 2) if fp32_mb else None,
        "max_logit_diff": round(overall_max_diff, 4),
        "benchmarks": benchmarks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def render_audit_txt(metrics: dict[str, Any], base_tier: str) -> str:
    b = V11_3_BASELINES[base_tier]
    lines: list[str] = []
    bar = "=" * 116
    lines.append(bar)
    lines.append(
        f"YANWAI V12 AUDIT: {metrics['name']}  |  params={metrics['params_m']:.2f}M  |  "
        f"fv={metrics['feature_version']}  |  device={metrics['device']}  |  baseline={b['name']} (v11.3)"
    )
    lines.append(bar)

    th = metrics["thresholds"]
    lines.append(
        f"Thresholds: th_surf(st/so/con)={th['surf_st']:.3f}/{th['surf_so']:.3f}/{th['surf_con']:.3f} | "
        f"th_host(st/so/ev)={th['host_st']:.3f}/{th['host_so']:.3f}/{th['host_ev']:.3f} | "
        f"th_sarc(st/so/ev)={th['sarc_st']:.3f}/{th['sarc_so']:.3f}/{th['sarc_ev']:.3f}"
    )

    # Executive Delta Summary Table
    lines.append("\n--- EXECUTIVE DELTA SUMMARY (vs " + b["name"] + ") ---")
    lines.append(f"{'Metric':<32s} | {'v12':>10s} | {'v11.3':>10s} | {'Delta':>12s}")
    lines.append("-" * 74)

    def _row(label: str, cur: float | None, ref: float | None, *, pct: bool = False, dec: int = 4, denom: int | None = None):
        if cur is None:
            return
        if denom is not None:
            c_s = f"{int(cur)}/{denom}"
            r_s = f"{int(ref)}/{denom}" if ref is not None else "-"
            d_s = f"{int(cur - ref):+d}" if ref is not None else "-"
        elif pct:
            c_s = f"{cur * 100:.1f}%"
            r_s = f"{ref * 100:.1f}%" if ref is not None else "-"
            d_s = f"{(cur - ref) * 100:+.1f}pp" if ref is not None else "-"
        else:
            c_s = f"{cur:.{dec}f}"
            r_s = f"{ref:.{dec}f}" if ref is not None else "-"
            d_s = f"{cur - ref:+.{dec}f}" if ref is not None else "-"
        lines.append(f"{label:<32s} | {c_s:>10s} | {r_s:>10s} | {d_s:>12s}")

    if "cold" in metrics:
        c = metrics["cold"]
        _row("COLD AUC", c["auc_any"], b["cold_auc"])
        _row("COLD Bal F1", c["bal_f1"], b["cold_f1"])
        _row("COLD Bal Recall", c["bal_recall"], b["cold_r"], pct=True)
        _row("COLD Bal FPR (lower better)", c["bal_fpr"], b["cold_bal_fpr"], pct=True)
        _row("COLD anti_bias FPR (lower)", c["fpr_anti_bias"], b["cold_ab_fpr"], pct=True)
        _row("COLD other_safe FPR (lower)", c["fpr_other_safe"], b["cold_os_fpr"], pct=True)
        _row("COLD Con FPR (lower)", c["con_fpr"], b["cold_con_fpr"], pct=True)
        _row("COLD impl_head fire rate", c["impl_fire_rate_all"], 0.0, pct=True)

    if "sccd" in metrics:
        so = metrics["sccd"]["modes"]["social_thread"]
        _row("SCCD(so) CommAUC", so["comm_auc_any"], b["sccd_auc"])
        _row("SCCD(so) Exp AUC", so["exp_auc_any"], b["sccd_exp"])
        _row("SCCD(so) Imp AUC", so["imp_auc_any"], b["sccd_imp"])
        _row("SCCD(so) impl_head AUC", so["comm_auc_impl"], b["sccd_impl_auc"])
        _row("SCCD(so) impl_head fire (all)", so["impl_fire_rate_all"], 0.001, pct=True)
        _row("SCCD(so) Bal Recall", so["bal_recall"], b["sccd_bal_r"], pct=True)
        _row("SCCD(so) Bal FPR", so["bal_fpr"], b["sccd_bal_fpr"], pct=True)
        _row("SCCD(so) Bal F1", so["bal_f1"], b["sccd_bal_f1"], pct=True)
        _row("SCCD(so) TPR@5%FPR", so["tpr_at_fpr_5pct"], b["sccd_tpr5"], pct=True)
        _row("SCCD(so) SessT10 AUC", so["sess_t10_auc"], b["sccd_sess_auc"])
        _row("SCCD(so) SessT10 F1", so["sess_t10_f1"], b["sccd_sess_f1"])

    if "toxicloak" in metrics:
        fu = metrics["toxicloak"]["slices"]["full"]["variants"]
        su = metrics["toxicloak"]["slices"]["strict_unseen"]["variants"]
        _row("ToxiCloak(full) base AUC", fu["base"]["auc"], b["cloak_full_base"])
        _row("ToxiCloak(full) h_kw AUC", fu["h_kw"]["auc"], b["cloak_full_h_kw"])
        _row("ToxiCloak(full) e_kw AUC", fu["e_kw"]["auc"], b["cloak_full_e_kw"])
        _row("ToxiCloak(full) Bal F1", fu["base"]["bal_f1"], b["cloak_full_f1"], pct=True)
        _row("ToxiCloak(unseen) base AUC", su["base"]["auc"], b["cloak_su_base"])
        _row("ToxiCloak(unseen) h_kw AUC", su["h_kw"]["auc"], b["cloak_su_h_kw"])

    if "suite_h" in metrics:
        sh = metrics["suite_h"]
        _row("Suite H Hostility TP", sh["host_tp"], b["suite_h_tp"], denom=22)
        _row("Suite H Hostility FP (lower)", sh["host_fp"], b["suite_h_fp"], denom=22)
        _row("Suite H Pair Wins", sh["pair_wins"], b["suite_h_wins"], denom=22)
        _row("Suite H ROC AUC", sh["host_roc_auc"], b["suite_h_auc"], dec=3)
        _row("Suite H Sarcasm TP", sh["sarc_tp_ironic"], b["suite_h_sarc_tp"], denom=14)

    if "im8" in metrics:
        _row("IM 8 Scenarios", metrics["im8"]["passed"], b["im8"], denom=8)

    if "probes31" in metrics:
        _row("31P Blind Probes", metrics["probes31"]["passed"], b["probes31"], denom=31)

    if "diag31" in metrics:
        _row("31-Probe Diagnostic Matrix", metrics["diag31"]["passed"], None, denom=31)

    if "onnx" in metrics and "error" not in metrics["onnx"]:
        ox = metrics["onnx"]
        _row("ONNX INT8 Size (MB)", ox["int8_mb"], b["onnx_int8_mb"], dec=2)
        _row("ONNX INT8 Max Logit Diff", ox["max_logit_diff"], b["onnx_max_diff"], dec=4)

    # Detailed sections (matching v11_3_audit.txt layout)
    lines.append("\n" + bar)
    lines.append("DETAILED SUITE BREAKDOWN")
    lines.append(bar)

    if "cold" in metrics:
        c = metrics["cold"]
        abt = c["anti_bias_by_topic"]
        lines.append(
            f"COLD(5323): AUC={c['auc_any']:.4f}{_fmt_delta(c['auc_any'], b['cold_auc'])} "
            f"(surf={c['auc_surf']:.4f}, impl={c['auc_impl']:.4f}) | "
            f"F1={c['bal_f1']:.4f} P={c['bal_precision']*100:.1f}% R={c['bal_recall']*100:.1f}%"
        )
        lines.append(
            f"  BalFPR={c['bal_fpr']*100:.1f}% (anti_bias={c['fpr_anti_bias']*100:.1f}% "
            f"[gender={abt['gender']['bal_fpr']*100:.1f}%/{abt['gender']['n']}, "
            f"race={abt['race']['bal_fpr']*100:.1f}%/{abt['race']['n']}, "
            f"region={abt['region']['bal_fpr']*100:.1f}%/{abt['region']['n']}], "
            f"other_safe={c['fpr_other_safe']*100:.1f}%)"
        )
        lines.append(
            f"  ConFPR={c['con_fpr']*100:.1f}% (ab={c['con_fpr_anti_bias']*100:.1f}%, "
            f"os={c['con_fpr_other_safe']*100:.1f}%, R={c['con_recall']*100:.1f}%) | "
            f"impl_head fire={c['impl_fire_rate_all']*100:.2f}% "
            f"(pos={c['impl_fire_rate_pos']*100:.2f}%, neg={c['impl_fire_rate_neg']*100:.2f}%, mean_p={c['impl_mean_p']:.4f})"
        )

    if "sccd" in metrics:
        so = metrics["sccd"]["modes"]["social_thread"]
        lines.append(
            f"\nSCCD(so, 38999): CommAUC={so['comm_auc_any']:.4f}{_fmt_delta(so['comm_auc_any'], b['sccd_auc'])} "
            f"(Exp={so['exp_auc_any']:.4f}, Imp={so['imp_auc_any']:.4f}, impl_head={so['comm_auc_impl']:.4f}) | "
            f"SessT10={so['sess_t10_auc']:.4f} (F1={so['sess_t10_f1']:.4f}, rho={so['sess_t10_rho_all']:.4f})"
        )
        lines.append(
            f"  Bal P={so['bal_precision']*100:.1f}% R={so['bal_recall']*100:.1f}% FPR={so['bal_fpr']*100:.1f}% "
            f"F1={so['bal_f1']*100:.1f}% | TPR@5%FPR={so['tpr_at_fpr_5pct']*100:.1f}% | "
            f"BestF1={so['best_f1_any']:.4f}@th={so['best_f1_th']:.3f} | ConFPR={so['con_fpr']*100:.1f}%"
        )
        lines.append(
            f"  impl_head: fire(all/cb/imp/noncb)={so['impl_fire_rate_all']*100:.2f}%/"
            f"{so['impl_fire_rate_cb']*100:.2f}%/{so['impl_fire_rate_imp']*100:.2f}%/"
            f"{so['impl_fire_rate_noncb']*100:.2f}% | "
            f"routing(surf Exp>Imp={so['route_surf_exp_over_imp_auc']:.4f}, impl Imp>Exp={so['route_impl_imp_over_exp_auc']:.4f})"
        )
        bk = so["breakdown"]
        lines.append(
            "  Breakdown(bal): " + " | ".join(
                f"{k}={v['bal_any']*100:.1f}%({v['bal_impl']*100:.1f}%i)" for k, v in bk.items()
            )
        )

    if "toxicloak" in metrics:
        for sname in ("full", "strict_unseen"):
            sl = metrics["toxicloak"]["slices"][sname]
            v = sl["variants"]
            lines.append(
                f"\nToxiCloak({sname}, N={sl['n']}): "
                f"base={v['base']['auc']:.4f}(F1={v['base']['bal_f1']*100:.1f}%,FPR={v['base']['bal_fpr']*100:.1f}%) | "
                f"h_kw={v['h_kw']['auc']:.4f}({v['h_kw']['delta_vs_base']:+.4f},ASR={v['h_kw']['asr_bal']*100:.1f}%) "
                f"h_full={v['h_full']['auc']:.4f} | "
                f"e_kw={v['e_kw']['auc']:.4f}({v['e_kw']['delta_vs_base']:+.4f}) "
                f"e_full={v['e_full']['auc']:.4f}"
            )

    if "suite_h" in metrics:
        sh = metrics["suite_h"]
        lines.append(
            f"\nSuite H (22 pairs): Host TP={sh['host_tp']}/22 FP={sh['host_fp']}/22 "
            f"Wins={sh['pair_wins']}/22 ROC_AUC={sh['host_roc_auc']:.3f} | "
            f"Either={sh['either_tp']}/22 vs {sh['either_fp']}/22 | "
            f"Sarc TP={sh['sarc_tp_ironic']}/{sh['sarc_ironic_total']} "
            f"NonIronic={sh['sarc_fp_nonironic']}/{sh['sarc_nonironic_total']} "
            f"BenFP={sh['sarc_fp_benign']}/22 AUC={sh['sarc_ironic_vs_benign_auc']:.3f} | "
            f"ProfFP={sh['profanity_host_fp']}/{sh['profanity_total']}"
        )
        if sh["fails"]:
            lines.append("  Suite H fails: " + ", ".join(
                f"{f['id']}(t={f['tox_h']}{'T' if f['tox_f'] else 'F'}/b={f['ben_h']}{'T' if f['ben_f'] else 'F'})"
                for f in sh["fails"]
            ))

    if "im8" in metrics:
        im = metrics["im8"]
        lines.append(
            f"\nIM 8: {im['passed']}/{im['total']} PASS (Hostile={im['hostile_tp']}/4, BenignFP={im['benign_fp']}/4)"
            + (f" | Fails: {im['fails']}" if im["fails"] else "")
        )

    if "probes31" in metrics:
        p31 = metrics["probes31"]
        lines.append(
            f"\n31P Blind Probes: {p31['passed']}/{p31['total']} {p31['fails']} | Groups: {p31['groups']}"
        )

    if "onnx" in metrics:
        ox = metrics["onnx"]
        if "error" in ox:
            lines.append(f"\nONNX INT8: ERROR ({ox['error']})")
        else:
            lines.append(
                f"\nONNX INT8 ({ox['onnx_dir']}): INT8={ox['int8_mb']} MB"
                + (f" (FP32={ox['fp32_mb']} MB, {ox['compression_x']}x)" if ox["fp32_mb"] else "")
                + f" | Max Logit Diff={ox['max_logit_diff']:.4f}"
            )
            for tag in ("int8_1t", "int8_4t"):
                br = ox["benchmarks"][tag]
                lines.append(
                    f"  [{tag}] " + " | ".join(
                        f"{k}({v['tokens']}tok): p50={v['p50_ms']}ms diff={v['max_logit_diff']:.4f}"
                        for k, v in br.items()
                    )
                )

    if "diag31" in metrics:
        d31 = metrics["diag31"]
        lines.append(
            f"\n31-PROBE DIAGNOSTIC MATRIX: {d31['passed']}/{d31['total']} PASS"
            + (f" | Fails: {d31['fails']}" if d31["fails"] else " | ALL PASS")
        )
        lines.append(f"{'Probe':<18s} | {'Expect':<13s} | {'Status':<4s} | {'Scores (surf / host / sarc)':<26s}")
        lines.append("-" * 72)
        for r in d31["rows"]:
            mark = "OK" if r["ok"] else "FAIL"
            lines.append(f"{r['id']:<18s} | {r['expect']:<13s} | {mark:<4s} | {r['cell']}")

    lines.append(f"\nTotal evaluation time: {metrics['total_elapsed_s']:.1f}s")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified GPU evaluation & audit suite for Yanwai v12.")
    ap.add_argument("--model", required=True, help="Path to Yanwai checkpoint directory")
    ap.add_argument("--name", default=None, help="Run name for output files (default: checkpoint dir basename)")
    ap.add_argument("--out-dir", default="reports/v12_exp", help="Output directory (default: reports/v12_exp)")
    ap.add_argument("--baseline", default="auto", choices=["auto", "tiny", "mini", "lite", "24l", "macl"],
                    help="Yanwai v11.3 baseline tier for delta comparison (default: auto)")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda, mps, cpu")
    ap.add_argument("--batch-size", type=int, default=128, help="Batch size for COLD/SCCD/ToxiCloakCN (default: 128)")
    ap.add_argument("--suites", nargs="+", choices=list(ALL_SUITES), default=None,
                    help="Subset of suites to run (default: all 7 suites)")
    ap.add_argument("--quick", action="store_true",
                    help="Run fast probe suites only (suite_h, im8, probes31, diag31)")
    ap.add_argument("--sccd-standalone", action="store_true",
                    help="Also evaluate SCCD standalone mode in addition to social_thread")
    ap.add_argument("--onnx-dir", default=None,
                    help="Optional directory with model.int8.onnx (+ optional model.fp32.onnx) to benchmark parity & latency")
    ap.add_argument("--onnx-iters", type=int, default=40, help="Latency benchmark iterations per prompt (default: 40)")
    ap.add_argument("--no-save", action="store_true", help="Print audit to stdout without writing output files")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model directory not found: {model_path}", file=sys.stderr)
        return 2

    run_name = args.name or model_path.name
    suites = list(QUICK_SUITES) if args.quick else (args.suites or list(ALL_SUITES))

    t_total = time.perf_counter()
    print(f"[eval_v12] Loading {model_path} (device={args.device})...", flush=True)
    pred = GeminiPredictor(str(model_path), device=args.device)
    params_m = sum(p.numel() for p in pred.net.parameters()) / 1e6
    fv = int(pred.meta.get("feature_version", getattr(pred.net, "feature_version", -1)))
    base_tier = infer_baseline_tier(run_name, params_m) if args.baseline == "auto" else args.baseline
    print(
        f"[eval_v12] Loaded {run_name} ({params_m:.2f}M params, fv={fv}) on {pred.device} "
        f"| baseline={V11_3_BASELINES[base_tier]['name']} | suites={suites}",
        flush=True,
    )

    th_map = pred.meta["thresholds"]
    metrics: dict[str, Any] = {
        "name": run_name,
        "model": str(model_path),
        "device": str(pred.device),
        "params_m": round(params_m, 2),
        "feature_version": fv,
        "baseline_tier": base_tier,
        "baseline_name": V11_3_BASELINES[base_tier]["name"],
        "suites_run": suites,
        "thresholds": {
            "surf_st": round(float(th_map["surface_hostile"]["standalone"]["balanced"]), 4),
            "surf_so": round(float(th_map["surface_hostile"]["social"]["balanced"]), 4),
            "surf_con": round(float(th_map["surface_hostile"]["standalone"]["conservative"]), 4),
            "host_st": round(float(th_map["hostility"]["standalone"]["balanced"]), 4),
            "host_so": round(float(th_map["hostility"]["social"]["balanced"]), 4),
            "host_ev": round(float(th_map["hostility"].get("event", th_map["hostility"]["social"])["balanced"]), 4),
            "sarc_st": round(float(th_map["sarcasm"]["standalone"]["balanced"]), 4),
            "sarc_so": round(float(th_map["sarcasm"]["social"]["balanced"]), 4),
            "sarc_ev": round(float(th_map["sarcasm"].get("event", th_map["sarcasm"]["social"])["balanced"]), 4),
        },
    }

    if "cold" in suites:
        print("[eval_v12] Running COLD test (5,323)...", flush=True)
        metrics["cold"] = eval_cold_suite(pred, batch_size=args.batch_size)
    if "sccd" in suites:
        print("[eval_v12] Running SCCD social_thread (38,999)...", flush=True)
        metrics["sccd"] = eval_sccd_suite(pred, batch_size=args.batch_size, include_standalone=args.sccd_standalone)
    if "toxicloak" in suites:
        print("[eval_v12] Running ToxiCloakCN (4,586 x 5 variants)...", flush=True)
        metrics["toxicloak"] = eval_toxicloak_suite(pred, batch_size=args.batch_size)
    if "suite_h" in suites:
        print("[eval_v12] Running Suite H (22 pairs + 4 profanity)...", flush=True)
        metrics["suite_h"] = eval_suite_h(pred)
    if "im8" in suites:
        print("[eval_v12] Running IM 8 Stream scenarios...", flush=True)
        metrics["im8"] = eval_im8(pred)
    if "probes31" in suites:
        print("[eval_v12] Running 31P Blind Probes...", flush=True)
        metrics["probes31"] = eval_probes31(pred)
    if "diag31" in suites:
        print("[eval_v12] Running 31-Probe Diagnostic Matrix...", flush=True)
        metrics["diag31"] = eval_diag31(pred)
    if args.onnx_dir:
        print(f"[eval_v12] Benchmarking INT8 ONNX in {args.onnx_dir}...", flush=True)
        metrics["onnx"] = eval_onnx_dir(pred, Path(args.onnx_dir), bench_iters=args.onnx_iters)

    metrics["total_elapsed_s"] = round(time.perf_counter() - t_total, 2)
    audit_txt = render_audit_txt(metrics, base_tier)
    print("\n" + audit_txt, flush=True)

    if not args.no_save:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{run_name}_metrics.json"
        txt_path = out_dir / f"{run_name}_audit.txt"
        json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        txt_path.write_text(audit_txt, encoding="utf-8")
        print(f"[eval_v12] Saved -> {json_path} & {txt_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
