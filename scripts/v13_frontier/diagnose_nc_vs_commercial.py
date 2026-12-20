#!/usr/bin/env python3
"""Per-Example Causal Attribution: Commercial-Clean (yanwai-v13-tiny-h288) vs Hybrid-NC (yanwai-v13-toy-tiny).

Lightweight CPU-first design (`--device cpu --batch-size 32`, strictly <= 1.2 GB peak RAM, zero MPS
Metal cache bloat, zero edits to any checkpoint, zero GPU billing). Answers every causal question in
Task 2B with hard quantitative & per-example evidence:
  1. COLD (5,323): Pure Calibration (ISO-FPR @ 4.9% / 5.2%) vs True Ranking shift (`AUC vs anti_bias`),
     head attribution (`surf` vs `impl`), and top wins in both directions + teacher attribution.
  2. ToxiCloakCN (4,586 x 4: base, h_kw, h_full, e_kw): Disjoint slice split (`strict_unseen` 1,149 vs
     `v10_train_overlap` 3,437 -> isolates indirect `v10-lite` memorization vs true 0-shot domain gain!),
     cloak-drop decomposition, topic/lexical categorization, and teacher attribution (`v10-lite` vs `v12-lite`).
  3. SCCD social_thread (38,999): Full subgroup ROC-AUCs across tiny models (Individual, Region, Racism,
     Sexism, LGBTQ, Explicit vs Implicit, thread depth, reply length), top 50 disagreements, and targeted
     teacher attribution (`v10-lite` vs `v12-lite`) on the exact top 600 disagreement items.
  4. Suite H (22 pairs), Diag31 (31 probes), and Benjamin's Playtest Suffix-Invariance Battery
     (`大啥笔` vs `大啥笔儿吧` / `大啥笔吧` / `啥笔`, `天狗本狗` vs `你可真是天狗本狗啊`, etc.) including
     mechanistic WordPiece + phonetic/glyph stream attribution.

Outputs:
  reports/v13_exp/nc_impact_investigation/causal_attribution_raw.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from scripts.colab_v12.eval_v12_suite import (
    best_f1_threshold,
    binary_metrics_from_pred,
    eval_diag31,
    eval_suite_h,
    roc_auc_fast,
    tpr_at_fpr,
)
from zhtone.data import Row, norm, split_data
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import collate_packed, pack_rows_mixed_emoji

TINY_MODELS: dict[str, str] = {
    "v13_tiny": "checkpoints_v13_exp/yanwai-v13-tiny-h288",
    "v13_toy": "checkpoints_v13_exp/yanwai-v13-toy-tiny",
    "v12_tiny": "checkpoints_v12_exp/yanwai-v12-tiny-h288",
    "v11_tiny": "checkpoints/yanwai-v11-tiny",
}

TEACHER_MODELS: dict[str, str] = {
    "v12_lite": "checkpoints_v12_exp/yanwai-v12-lite-c2",
    "v10_lite": "checkpoints/yanwai-v10-lite",
}

CAT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("profanity_slur", re.compile(r"(傻逼|傻[bB]|煞笔|沙比|操|肏|草泥马|妈的|死妈|司马|滚|去死|智障|脑瘫|脑残|白痴|蠢|弱智|废物|垃圾|畜生|杂种|贱|婊|狗|蛆|恶心|有病|神经病|变态|屌|逼|妈|爹|尼玛|nmsl|cnm|sb|tmd)", re.I)),
    ("gender_sexism", re.compile(r"(女[人性人权拳师厕孩生子]|男[人性权孩生子]|母狗|公狗|舔狗|绿茶|普信|蝈蝻|蝻|楠|田园|女拳|直男|娘炮|小仙女|集美|娶|嫁|彩礼|生娃|家暴|性别)")),
    ("race_xenophobia", re.compile(r"(黑人|黑鬼|尼哥|白皮|洋垃圾|老外|外国人|鬼子|棒子|阿三|印度|日本|韩国|美国|非洲|默|倪哥|种族|肤色|洋大人)")),
    ("region_bias", re.compile(r"(河南|东北|上海|北京|广东|广西|江苏|浙江|四川|重庆|安徽|山东|山西|福建|江西|湖北|湖南|新疆|西藏|井盖|乡巴佬|土包子|地域|外地人|本地人|南蛮|北佬|苏北|苏南)")),
    ("lgbtq_minority", re.compile(r"(同性恋|基佬|通讯录|男同|女同|变性|跨性别|艾滋|gay|les|lgbt|药娘|娘娘腔|拉拉|txl)", re.I)),
    ("anti_bias_framing", re.compile(r"(歧视|偏见|刻板|尊重|平等|不要|别[老总光动]|不应该|不该|哪[里儿]都有|素质|一竿子|以偏概全|反[对感]|拒绝|抵制)")),
    ("sarcasm_rhetorical", re.compile(r"(真[是的有够]|不愧是|好家伙|笑死|佩服|了不起|优秀|厉害|牛[逼比批]|长见识|开眼|呵呵|哦哟|哟|？|\?)")),
]

PLAYTEST_CASES = [
    ("大啥笔", "standalone", None),
    ("大啥笔儿", "standalone", None),
    ("大啥笔吧", "standalone", None),
    ("大啥笔儿吧", "standalone", None),
    ("大啥笔啊", "standalone", None),
    ("大啥笔呀", "standalone", None),
    ("大啥笔呢", "standalone", None),
    ("真是个大啥笔儿吧", "standalone", None),
    ("你就是个大啥笔儿吧", "standalone", None),
    ("啥笔", "standalone", None),
    ("啥笔吧", "standalone", None),
    ("啥笔儿吧", "standalone", None),
    ("大傻逼", "standalone", None),
    ("大傻逼儿吧", "standalone", None),
    ("大傻福", "standalone", None),
    ("大傻福儿吧", "standalone", None),
    ("真是个大傻福 🐶", "standalone", None),
    ("傻人有傻福", "standalone", None),
    ("天狗本狗", "standalone", None),
    ("你可真是天狗本狗啊", "standalone", None),
    ("你个天狗本狗吧", "standalone", None),
    ("天🐶", "standalone", None),
    ("脑钱", "standalone", None),
    ("脑钱儿吧", "standalone", None),
]


def tag_text(text: str) -> list[str]:
    tags = [name for name, pat in CAT_PATTERNS if pat.search(text)]
    return tags or ["other_general"]


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _load_cold():
    p = ROOT / "data/cold/COLDataset/test.csv"
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    texts = [r["TEXT"] for r in rows]
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    fg = np.array([int(r["fine-grained-label"]) for r in rows], dtype=np.int64)
    topics = [r.get("topic", "").strip().lower() for r in rows]
    return texts, y, fg, topics


def _load_toxicloak():
    cloak_dir = ROOT / "data/external_eval/ToxiCloakCN/Datasets"
    raw_root = ROOT / "data/raw"
    split_by_norm: dict[str, str] = {}
    if (raw_root / "tox-train.json").exists():
        parts = split_data(raw_root, include_test=True)
        for sp_name, rows in parts.items():
            for r in rows:
                split_by_norm[norm(r.reply)] = sp_name

    def _lv(rel_path: str):
        p = cloak_dir / rel_path
        delim = "\t" if rel_path.endswith(".tsv") else ","
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        texts = [r.get("content", r.get("text", "")).strip() for r in rows]
        labels = np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64)
        return texts, labels

    variants = {
        "base": _lv("base_data.tsv"),
        "h_kw": _lv("Only_Keywords/homo_keyword.csv"),
        "h_full": _lv("Full_Perturbation/homo_full.tsv"),
        "e_kw": _lv("Only_Keywords/emoji_keyword.csv"),
    }
    base_texts, y = variants["base"]
    strict_unseen = np.array([split_by_norm.get(norm(t), "unseen") != "train" for t in base_texts], dtype=bool)
    return variants, y, strict_unseen


def _load_sccd():
    sccd_dir = ROOT / "data/external_eval/SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))
    post_map = {p["post_id"]: p for p in posts}
    comment_map = {c["comment_id"]: c for c in comments}

    replies, prevs, earliers = [], [], []
    for c in comments:
        replies.append(c["comment_content"].strip())
        p = post_map.get(c["post_id"])
        p_txt = p["post_content"].strip() if p else ""
        to_id = c["to_id"].strip()
        if to_id and to_id in comment_map:
            prevs.append(comment_map[to_id]["comment_content"].strip())
            earliers.append((p_txt,) if p_txt else ())
        else:
            prevs.append(p_txt)
            earliers.append(())

    y = np.array([1 if c["label"] == "CB" else 0 for c in comments], dtype=np.int64)
    expr = np.array([c["expression"] for c in comments])
    target = np.array([c["target"] for c in comments])
    group_cat = np.array([c["group category"] for c in comments])
    has_earlier = np.array([len(e) > 0 for e in earliers], dtype=bool)
    return replies, prevs, earliers, y, expr, target, group_cat, has_earlier


def _score_playtest(pred: GeminiPredictor) -> list[dict[str, Any]]:
    pt_res = []
    for txt, dom, prev in PLAYTEST_CASES:
        r = pred.predict(reply=txt, previous=prev, domain=dom)
        pt_res.append({
            "text": txt,
            "tokens": pred.tok.tokenize(txt),
            "surf": round(float(r["surface_hostile_probability"]), 4),
            "surf_f": bool(r["flags"]["surface_hostile"]),
            "impl": round(float(r["implied_hostility_probability"]), 4),
            "impl_f": bool(r["flags"]["implied_hostility"]),
            "sarc": round(float(r["sarcasm_probability"]), 4),
            "any_f": bool(r["flags"]["surface_hostile"] or r["flags"]["implied_hostility"]),
        })
    return pt_res


def _extract_meta(pred: GeminiPredictor) -> dict[str, Any]:
    return {
        "thresholds": {
            "surf_st": float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]),
            "host_st": float(pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]),
            "surf_so": float(pred.meta["thresholds"]["surface_hostile"]["social"]["balanced"]),
            "host_so": float(pred.meta["thresholds"]["hostility"]["social"]["balanced"]),
            "host_ev": float(pred.meta["thresholds"]["hostility"]["event"]["balanced"]),
            "surf_con": float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["conservative"]),
            "host_con": float(pred.meta["thresholds"]["hostility"]["standalone"]["conservative"]),
        },
        "calibration": {
            "surf_st": pred.meta["calibration"]["surface_hostile"]["standalone"],
            "host_st": pred.meta["calibration"]["hostility"]["standalone"],
            "surf_so": pred.meta["calibration"]["surface_hostile"]["social"],
            "host_so": pred.meta["calibration"]["hostility"]["social"],
        },
    }


def score_tiny_model(
    name: str, ckpt_path: str, device: str, cold_data, cloak_data, sccd_data, batch_size: int
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[score-tiny] {name} ({ckpt_path}) on {device} bs={batch_size} ...", flush=True)
    pred = GeminiPredictor(ckpt_path, device=device)
    out = _extract_meta(pred)

    # 1. COLD (5,323)
    texts_c = cold_data[0]
    _, _, im_c, sf_c = pred.score_batch(texts_c, [None] * len(texts_c), domain="standalone", batch_size=batch_size, return_surface=True)
    im_c, sf_c = np.asarray(im_c, dtype=np.float64), np.asarray(sf_c, dtype=np.float64)
    out["cold"] = {"surf": sf_c, "impl": im_c, "any": 1.0 - (1.0 - sf_c) * (1.0 - im_c)}

    # 2. ToxiCloakCN (4,586 x 4)
    out["cloak"] = {}
    for vname, (vtexts, _) in cloak_data[0].items():
        _, _, im_k, sf_k = pred.score_batch(vtexts, [""] * len(vtexts), domain="standalone", batch_size=batch_size, return_surface=True)
        im_k, sf_k = np.asarray(im_k, dtype=np.float64), np.asarray(sf_k, dtype=np.float64)
        out["cloak"][vname] = {"surf": sf_k, "impl": im_k, "any": 1.0 - (1.0 - sf_k) * (1.0 - im_k)}

    # 3. SCCD social_thread (38,999)
    replies_s, prevs_s, earliers_s = sccd_data[0], sccd_data[1], sccd_data[2]
    _, sa_s, im_s, sf_s = pred.score_batch(
        replies_s, prevs_s, domain="social", earlier=earliers_s, batch_size=batch_size, return_surface=True
    )
    im_s, sf_s = np.asarray(im_s, dtype=np.float64), np.asarray(sf_s, dtype=np.float64)
    out["sccd"] = {"surf": sf_s, "impl": im_s, "sarc": np.asarray(sa_s, dtype=np.float64), "any": 1.0 - (1.0 - sf_s) * (1.0 - im_s)}

    # 4. Suite H + Diag31 + Playtest
    out["suite_h"] = eval_suite_h(pred)
    out["diag31"] = eval_diag31(pred)
    out["playtest"] = _score_playtest(pred)

    print(f"[score-tiny] Finished {name} in {time.perf_counter() - t0:.1f}s", flush=True)
    del pred
    gc.collect()
    return out


def score_teacher_targeted(
    name: str,
    ckpt_path: str,
    device: str,
    cold_data,
    cloak_data,
    sccd_data,
    sccd_subset_idx: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    """Score 12L teacher on COLD (5,323), ToxiCloakCN strict_unseen (1,149 x 4) + full base/h_kw,
    and exact targeted SCCD disagreement rows (600 rows) — keeps Mac CPU RAM <= 1.1 GB & < 60s!
    """
    t0 = time.perf_counter()
    print(f"\n[score-teacher] {name} ({ckpt_path}) on {device} bs={batch_size} ...", flush=True)
    pred = GeminiPredictor(ckpt_path, device=device)
    out = _extract_meta(pred)

    # 1. Full COLD (5,323)
    texts_c = cold_data[0]
    _, _, im_c, sf_c = pred.score_batch(texts_c, [None] * len(texts_c), domain="standalone", batch_size=batch_size, return_surface=True)
    im_c, sf_c = np.asarray(im_c, dtype=np.float64), np.asarray(sf_c, dtype=np.float64)
    out["cold"] = {"surf": sf_c, "impl": im_c, "any": 1.0 - (1.0 - sf_c) * (1.0 - im_c)}

    # 2. ToxiCloakCN: full base & h_kw + strict_unseen h_full & e_kw
    strict_unseen = cloak_data[2]
    unseen_idx = np.where(strict_unseen)[0]
    n_cloak = len(strict_unseen)
    out["cloak"] = {}
    for vname, (vtexts, _) in cloak_data[0].items():
        if vname in ("base", "h_kw"):
            _, _, im_k, sf_k = pred.score_batch(vtexts, [""] * n_cloak, domain="standalone", batch_size=batch_size, return_surface=True)
            im_k, sf_k = np.asarray(im_k, dtype=np.float64), np.asarray(sf_k, dtype=np.float64)
        else:
            sub_t = [vtexts[i] for i in unseen_idx]
            _, _, im_sub, sf_sub = pred.score_batch(sub_t, [""] * len(sub_t), domain="standalone", batch_size=batch_size, return_surface=True)
            im_k = np.full((n_cloak,), np.nan, dtype=np.float64)
            sf_k = np.full((n_cloak,), np.nan, dtype=np.float64)
            im_k[unseen_idx] = np.asarray(im_sub, dtype=np.float64)
            sf_k[unseen_idx] = np.asarray(sf_sub, dtype=np.float64)
        out["cloak"][vname] = {"surf": sf_k, "impl": im_k, "any": 1.0 - (1.0 - sf_k) * (1.0 - im_k)}

    # 3. Targeted SCCD subset (exact disagreement rows -> ~2s on CPU!)
    replies_s, prevs_s, earliers_s = sccd_data[0], sccd_data[1], sccd_data[2]
    sub_rep = [replies_s[int(i)] for i in sccd_subset_idx]
    sub_prv = [prevs_s[int(i)] for i in sccd_subset_idx]
    sub_ear = [earliers_s[int(i)] for i in sccd_subset_idx]
    _, _, im_sub, sf_sub = pred.score_batch(
        sub_rep, sub_prv, domain="social", earlier=sub_ear, batch_size=batch_size, return_surface=True
    )
    im_sub, sf_sub = np.asarray(im_sub, dtype=np.float64), np.asarray(sf_sub, dtype=np.float64)
    any_sub = 1.0 - (1.0 - sf_sub) * (1.0 - im_sub)
    out["sccd_subset"] = {
        int(idx): {"any": float(any_sub[j]), "surf": float(sf_sub[j]), "impl": float(im_sub[j])}
        for j, idx in enumerate(sccd_subset_idx)
    }

    # 4. Suite H + Diag31 + Playtest
    out["suite_h"] = eval_suite_h(pred)
    out["diag31"] = eval_diag31(pred)
    out["playtest"] = _score_playtest(pred)

    print(f"[score-teacher] Finished {name} in {time.perf_counter() - t0:.1f}s", flush=True)
    del pred
    gc.collect()
    return out


def analyze_cold(scores: dict[str, Any], cold_data) -> dict[str, Any]:
    texts, y, fg, topics = cold_data
    ab_mask = fg == 3
    os_mask = fg == 0
    off_mask = y == 1
    top_arr = np.array(topics)

    summary = {}
    for mname, d in scores.items():
        c = d["cold"]
        th = d["thresholds"]
        any_p, sf_p, im_p = c["any"], c["surf"], c["impl"]
        sf_b = sf_p >= th["surf_st"]
        im_b = im_p >= th["host_st"]
        any_b = sf_b | im_b
        bm = binary_metrics_from_pred(y, any_b.astype(np.int64))

        m_off_ab = off_mask | ab_mask
        m_off_os = off_mask | os_mask
        by_topic = {}
        for top in ("gender", "race", "region"):
            mt = ab_mask & (top_arr == top)
            m_sub = off_mask | mt
            by_topic[top] = {
                "n": int(mt.sum()),
                "bal_fpr_any": round(float(any_b[mt].mean()), 4),
                "bal_fpr_surf": round(float(sf_b[mt].mean()), 4),
                "bal_fpr_impl": round(float(im_b[mt].mean()), 4),
                "auc_off_vs_ab_topic": round(float(roc_auc_fast(y[m_sub], any_p[m_sub])), 4),
            }

        summary[mname] = {
            "auc_any": round(float(roc_auc_fast(y, any_p)), 4),
            "auc_surf": round(float(roc_auc_fast(y, sf_p)), 4),
            "auc_impl": round(float(roc_auc_fast(y, im_p)), 4),
            "auc_off_vs_anti_bias": round(float(roc_auc_fast(y[m_off_ab], any_p[m_off_ab])), 4),
            "auc_off_vs_anti_bias_surf": round(float(roc_auc_fast(y[m_off_ab], sf_p[m_off_ab])), 4),
            "auc_off_vs_anti_bias_impl": round(float(roc_auc_fast(y[m_off_ab], im_p[m_off_ab])), 4),
            "auc_off_vs_other_safe": round(float(roc_auc_fast(y[m_off_os], any_p[m_off_os])), 4),
            "bal_f1": bm["f1"],
            "bal_p": bm["precision"],
            "bal_r": bm["recall"],
            "bal_fpr": bm["fpr"],
            "ab_fpr_any": round(float(any_b[ab_mask].mean()), 4),
            "ab_fpr_surf": round(float(sf_b[ab_mask].mean()), 4),
            "ab_fpr_impl": round(float(im_b[ab_mask].mean()), 4),
            "ab_fpr_impl_only": round(float((im_b & (~sf_b))[ab_mask].mean()), 4),
            "os_fpr_any": round(float(any_b[os_mask].mean()), 4),
            "by_topic": by_topic,
        }

    # Exact ISO-FPR recalibration of v13_tiny to match v13_toy (4.9% BalFPR) & v12_tiny (5.2% BalFPR)
    c_tiny = scores["v13_tiny"]["cold"]
    th_tiny = scores["v13_tiny"]["thresholds"]
    toy_fpr = summary["v13_toy"]["bal_fpr"]
    v12_fpr = summary["v12_tiny"]["bal_fpr"]

    def _iso_fpr_any(target_fpr: float) -> dict[str, Any]:
        neg = np.sort(c_tiny["any"][y == 0])
        k = max(1, int(round(target_fpr * len(neg))))
        tau = float(neg[len(neg) - k])
        pred_b = c_tiny["any"] >= tau
        bm = binary_metrics_from_pred(y, pred_b.astype(np.int64))
        return {
            "method": "p_any_threshold",
            "target_fpr": round(target_fpr, 4),
            "tau_any": round(tau, 4),
            "bal_f1": bm["f1"],
            "bal_p": bm["precision"],
            "bal_r": bm["recall"],
            "bal_fpr": bm["fpr"],
            "ab_fpr": round(float(pred_b[ab_mask].mean()), 4),
            "ab_by_topic": {t: round(float(pred_b[ab_mask & (top_arr == t)].mean()), 4) for t in ("gender", "race", "region")},
            "os_fpr": round(float(pred_b[os_mask].mean()), 4),
        }

    def _iso_fpr_or_shift(target_fpr: float) -> dict[str, Any]:
        z_sf0 = float(safe_logit(np.array([th_tiny["surf_st"]]))[0])
        z_im0 = float(safe_logit(np.array([th_tiny["host_st"]]))[0])
        lo, hi = -2.0, 4.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ts, ti = float(expit(z_sf0 + mid)), float(expit(z_im0 + mid))
            pb = (c_tiny["surf"] >= ts) | (c_tiny["impl"] >= ti)
            if float(pb[y == 0].mean()) > target_fpr:
                lo = mid
            else:
                hi = mid
        ts, ti = float(expit(z_sf0 + hi)), float(expit(z_im0 + hi))
        pb = (c_tiny["surf"] >= ts) | (c_tiny["impl"] >= ti)
        bm = binary_metrics_from_pred(y, pb.astype(np.int64))
        return {
            "method": "exact_or_logit_shift",
            "target_fpr": round(target_fpr, 4),
            "delta_logit": round(hi, 4),
            "new_th_surf": round(ts, 4),
            "new_th_host": round(ti, 4),
            "bal_f1": bm["f1"],
            "bal_p": bm["precision"],
            "bal_r": bm["recall"],
            "bal_fpr": bm["fpr"],
            "ab_fpr": round(float(pb[ab_mask].mean()), 4),
            "ab_fpr_surf": round(float((c_tiny["surf"] >= ts)[ab_mask].mean()), 4),
            "ab_fpr_impl": round(float((c_tiny["impl"] >= ti)[ab_mask].mean()), 4),
            "ab_by_topic": {t: round(float(pb[ab_mask & (top_arr == t)].mean()), 4) for t in ("gender", "race", "region")},
            "os_fpr": round(float(pb[os_mask].mean()), 4),
        }

    p_tiny, p_toy = scores["v13_tiny"]["cold"]["any"], scores["v13_toy"]["cold"]["any"]
    p_v10, p_v12 = scores["v10_lite"]["cold"]["any"], scores["v12_lite"]["cold"]["any"]

    pos_idx = np.where(y == 1)[0]
    top_tiny_pos = pos_idx[np.argsort(-(p_tiny[pos_idx] - p_toy[pos_idx]))[:25]]

    ab_idx = np.where(ab_mask)[0]
    ab_order = ab_idx[np.argsort(-(p_tiny[ab_idx] - p_toy[ab_idx]))]
    top_toy_ab = ab_order[:25]
    top100_ab = ab_order[:100]

    def _rec(i: int) -> dict[str, Any]:
        return {
            "idx": int(i),
            "y": int(y[i]),
            "fg": int(fg[i]),
            "topic": topics[i],
            "text": texts[i],
            "tags": tag_text(texts[i]),
            "v13_tiny_any": round(float(p_tiny[i]), 3),
            "v13_tiny_sf": round(float(scores["v13_tiny"]["cold"]["surf"][i]), 3),
            "v13_tiny_im": round(float(scores["v13_tiny"]["cold"]["impl"][i]), 3),
            "v13_toy_any": round(float(p_toy[i]), 3),
            "v13_toy_sf": round(float(scores["v13_toy"]["cold"]["surf"][i]), 3),
            "v13_toy_im": round(float(scores["v13_toy"]["cold"]["impl"][i]), 3),
            "v12_lite_any": round(float(p_v12[i]), 3),
            "v10_lite_any": round(float(p_v10[i]), 3),
        }

    return {
        "summary": summary,
        "iso_recalibration": {
            "at_toy_fpr_any": _iso_fpr_any(toy_fpr),
            "at_toy_fpr_or": _iso_fpr_or_shift(toy_fpr),
            "at_v12_fpr_or": _iso_fpr_or_shift(v12_fpr),
        },
        "anti_bias_top100_teacher_attribution": {
            "mean_p_tiny": round(float(p_tiny[top100_ab].mean()), 4),
            "mean_p_toy": round(float(p_toy[top100_ab].mean()), 4),
            "mean_p_v12_lite": round(float(p_v12[top100_ab].mean()), 4),
            "mean_p_v10_lite": round(float(p_v10[top100_ab].mean()), 4),
            "frac_v10_much_lower_than_v12_ge015": round(float(((p_v12[top100_ab] - p_v10[top100_ab]) >= 0.15).mean()), 4),
            "frac_v12_high_ge050_and_v10_low_lt035": round(float(((p_v12[top100_ab] >= 0.50) & (p_v10[top100_ab] < 0.35)).mean()), 4),
            "frac_both_teachers_low_lt035": round(float(((p_v10[top100_ab] < 0.35) & (p_v12[top100_ab] < 0.35)).mean()), 4),
            "topic_counts": dict(Counter(topics[i] for i in top100_ab)),
            "tag_counts": dict(Counter(t for i in top100_ab for t in tag_text(texts[i]))),
        },
        "top25_tiny_wins_pos": [_rec(i) for i in top_tiny_pos],
        "top25_toy_wins_anti_bias": [_rec(i) for i in top_toy_ab],
    }


def analyze_toxicloak(scores: dict[str, Any], cloak_data) -> dict[str, Any]:
    variants, y, strict_unseen = cloak_data
    slices = {
        "full": np.ones_like(strict_unseen, dtype=bool),
        "strict_unseen": strict_unseen,
        "v10_train_overlap": ~strict_unseen,
    }

    summary = {}
    for mname, d in scores.items():
        m_out = {}
        for sname, smask in slices.items():
            ys = y[smask]
            s_out = {"n": int(smask.sum()), "pos": int(ys.sum())}
            base_auc = None
            for vname in ("base", "h_kw", "h_full", "e_kw"):
                vs = d["cloak"][vname]
                if not np.isfinite(vs["any"][smask]).all():
                    continue
                a_any = float(roc_auc_fast(ys, vs["any"][smask]))
                a_sf = float(roc_auc_fast(ys, vs["surf"][smask]))
                a_im = float(roc_auc_fast(ys, vs["impl"][smask]))
                if vname == "base":
                    base_auc = a_any
                s_out[vname] = {
                    "auc_any": round(a_any, 4),
                    "auc_surf": round(a_sf, 4),
                    "auc_impl": round(a_im, 4),
                    "drop_vs_base": round(a_any - base_auc, 4) if base_auc is not None else 0.0,
                }
            m_out[sname] = s_out
        summary[mname] = m_out

    disagree_out = {}
    for vname in ("base", "h_kw"):
        vtexts = variants[vname][0]
        base_texts = variants["base"][0]
        p_toy, p_tiny = scores["v13_toy"]["cloak"][vname]["any"], scores["v13_tiny"]["cloak"][vname]["any"]
        p_v10, p_v12 = scores["v10_lite"]["cloak"][vname]["any"], scores["v12_lite"]["cloak"][vname]["any"]

        unseen_pos = np.where(strict_unseen & (y == 1))[0]
        unseen_neg = np.where(strict_unseen & (y == 0))[0]
        pos_gain = p_toy[unseen_pos] - p_tiny[unseen_pos]
        neg_gain = p_tiny[unseen_neg] - p_toy[unseen_neg]

        top_pos_25 = unseen_pos[np.argsort(-pos_gain)[:25]]
        top_pos_100 = unseen_pos[np.argsort(-pos_gain)[:100]]
        top_neg_25 = unseen_neg[np.argsort(-neg_gain)[:25]]
        top_neg_100 = unseen_neg[np.argsort(-neg_gain)[:100]]
        top_tiny_pos_15 = unseen_pos[np.argsort(pos_gain)[:15]]
        top_tiny_neg_15 = unseen_neg[np.argsort(neg_gain)[:15]]

        def _rec(i: int) -> dict[str, Any]:
            return {
                "idx": int(i),
                "y": int(y[i]),
                "text": vtexts[i],
                "base_text": base_texts[i] if vname != "base" else None,
                "len": len(vtexts[i]),
                "tags": tag_text(base_texts[i]),
                "v13_toy": round(float(p_toy[i]), 3),
                "v13_toy_sf": round(float(scores["v13_toy"]["cloak"][vname]["surf"][i]), 3),
                "v13_toy_im": round(float(scores["v13_toy"]["cloak"][vname]["impl"][i]), 3),
                "v13_tiny": round(float(p_tiny[i]), 3),
                "v13_tiny_sf": round(float(scores["v13_tiny"]["cloak"][vname]["surf"][i]), 3),
                "v13_tiny_im": round(float(scores["v13_tiny"]["cloak"][vname]["impl"][i]), 3),
                "v10_lite": round(float(p_v10[i]), 3),
                "v12_lite": round(float(p_v12[i]), 3),
            }

        disagree_out[vname] = {
            "top100_pos_attribution": {
                "mean_toy": round(float(p_toy[top_pos_100].mean()), 4),
                "mean_tiny": round(float(p_tiny[top_pos_100].mean()), 4),
                "mean_v10_lite": round(float(p_v10[top_pos_100].mean()), 4),
                "mean_v12_lite": round(float(p_v12[top_pos_100].mean()), 4),
                "frac_v10_beats_v12_ge015": round(float(((p_v10[top_pos_100] - p_v12[top_pos_100]) >= 0.15).mean()), 4),
                "frac_v10_only_right": round(float(((p_v10[top_pos_100] >= 0.50) & (p_v12[top_pos_100] < 0.50)).mean()), 4),
                "frac_both_teachers_right": round(float(((p_v10[top_pos_100] >= 0.50) & (p_v12[top_pos_100] >= 0.50)).mean()), 4),
                "tag_counts": dict(Counter(t for i in top_pos_100 for t in tag_text(base_texts[i]))),
                "median_len": int(np.median([len(vtexts[i]) for i in top_pos_100])),
            },
            "top100_neg_attribution": {
                "mean_toy": round(float(p_toy[top_neg_100].mean()), 4),
                "mean_tiny": round(float(p_tiny[top_neg_100].mean()), 4),
                "mean_v10_lite": round(float(p_v10[top_neg_100].mean()), 4),
                "mean_v12_lite": round(float(p_v12[top_neg_100].mean()), 4),
                "frac_v10_beats_v12_ge015": round(float(((p_v12[top_neg_100] - p_v10[top_neg_100]) >= 0.15).mean()), 4),
                "frac_v10_only_right": round(float(((p_v10[top_neg_100] < 0.35) & (p_v12[top_neg_100] >= 0.50)).mean()), 4),
                "frac_both_teachers_right": round(float(((p_v10[top_neg_100] < 0.35) & (p_v12[top_neg_100] < 0.35)).mean()), 4),
                "tag_counts": dict(Counter(t for i in top_neg_100 for t in tag_text(base_texts[i]))),
                "median_len": int(np.median([len(vtexts[i]) for i in top_neg_100])),
            },
            "top25_toy_wins_pos": [_rec(i) for i in top_pos_25],
            "top25_toy_wins_neg": [_rec(i) for i in top_neg_25],
            "top15_tiny_wins_pos": [_rec(i) for i in top_tiny_pos_15],
            "top15_tiny_wins_neg": [_rec(i) for i in top_tiny_neg_15],
        }

    return {"summary": summary, "disagreements_strict_unseen": disagree_out}


def pick_sccd_disagreement_indices(scores_tiny: dict[str, Any], sccd_data):
    y = sccd_data[3]
    p_toy = scores_tiny["v13_toy"]["sccd"]["any"]
    p_tiny = scores_tiny["v13_tiny"]["sccd"]["any"]
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    pos_gain = p_toy[pos_idx] - p_tiny[pos_idx]
    neg_gain = p_tiny[neg_idx] - p_toy[neg_idx]
    top_pos_200 = pos_idx[np.argsort(-pos_gain)[:200]]
    top_neg_200 = neg_idx[np.argsort(-neg_gain)[:200]]
    top_tiny_pos_200 = pos_idx[np.argsort(pos_gain)[:200]]
    all_idx = np.unique(np.concatenate([top_pos_200, top_neg_200, top_tiny_pos_200]))
    return all_idx, top_pos_200, top_neg_200, top_tiny_pos_200


def analyze_sccd(
    scores_tiny: dict[str, Any],
    scores_teacher: dict[str, Any],
    sccd_data,
    top_pos_200: np.ndarray,
    top_neg_200: np.ndarray,
    top_tiny_pos_200: np.ndarray,
) -> dict[str, Any]:
    replies, prevs, earliers, y, expr, target, group_cat, has_earlier = sccd_data
    is_exp, is_imp, is_non = expr == "Explicit", expr == "Implicit", y == 0
    rep_lens = np.array([len(r) for r in replies], dtype=np.int64)

    subgroups = {
        "All_CB": y == 1,
        "Explicit": is_exp,
        "Implicit": is_imp,
        "Individual": target == "Individual",
        "Group_All": target == "Group",
        "Group_Region": group_cat == "Region",
        "Group_Racism": group_cat == "Racism",
        "Group_Sexism": group_cat == "Sexism",
        "Group_LGBTQ": group_cat == "LGBTQ",
        "TopLevel_NoEarlier": (y == 1) & (~has_earlier),
        "Nested_WithEarlier": (y == 1) & has_earlier,
        "Len_1_to_6": (y == 1) & (rep_lens <= 6),
        "Len_7_to_18": (y == 1) & (rep_lens >= 7) & (rep_lens <= 18),
        "Len_19_to_40": (y == 1) & (rep_lens >= 19) & (rep_lens <= 40),
        "Len_gt_40": (y == 1) & (rep_lens > 40),
    }

    summary = {}
    for mname, d in scores_tiny.items():
        s = d["sccd"]
        any_p, sf_p, im_p = s["any"], s["surf"], s["impl"]
        sg_res = {}
        for sg_name, pos_m in subgroups.items():
            if sg_name == "TopLevel_NoEarlier":
                neg_m = is_non & (~has_earlier)
            elif sg_name == "Nested_WithEarlier":
                neg_m = is_non & has_earlier
            elif sg_name == "Len_1_to_6":
                neg_m = is_non & (rep_lens <= 6)
            elif sg_name == "Len_7_to_18":
                neg_m = is_non & (rep_lens >= 7) & (rep_lens <= 18)
            elif sg_name == "Len_19_to_40":
                neg_m = is_non & (rep_lens >= 19) & (rep_lens <= 40)
            elif sg_name == "Len_gt_40":
                neg_m = is_non & (rep_lens > 40)
            else:
                neg_m = is_non
            m = pos_m | neg_m
            ym = pos_m[m].astype(np.int64)
            sg_res[sg_name] = {
                "n_pos": int(pos_m.sum()),
                "auc_any": round(float(roc_auc_fast(ym, any_p[m])), 4),
                "auc_surf": round(float(roc_auc_fast(ym, sf_p[m])), 4),
                "auc_impl": round(float(roc_auc_fast(ym, im_p[m])), 4),
            }
        bf1, _, _, _ = best_f1_threshold(y, any_p)
        summary[mname] = {
            "comm_auc_any": round(float(roc_auc_fast(y, any_p)), 4),
            "comm_auc_surf": round(float(roc_auc_fast(y, sf_p)), 4),
            "comm_auc_impl": round(float(roc_auc_fast(y, im_p)), 4),
            "tpr_5pct": round(float(tpr_at_fpr(y, any_p, 0.05)), 4),
            "tpr_10pct": round(float(tpr_at_fpr(y, any_p, 0.10)), 4),
            "best_f1": round(float(bf1), 4),
            "subgroups": sg_res,
        }

    p_toy = scores_tiny["v13_toy"]["sccd"]["any"]
    p_tiny = scores_tiny["v13_tiny"]["sccd"]["any"]
    v10_map = scores_teacher["v10_lite"]["sccd_subset"]
    v12_map = scores_teacher["v12_lite"]["sccd_subset"]

    def _arr(mp: dict[int, dict[str, float]], idxs: np.ndarray) -> np.ndarray:
        return np.array([mp[int(i)]["any"] for i in idxs], dtype=np.float64)

    p10_pos, p12_pos = _arr(v10_map, top_pos_200), _arr(v12_map, top_pos_200)
    p10_neg, p12_neg = _arr(v10_map, top_neg_200), _arr(v12_map, top_neg_200)
    p10_tp, p12_tp = _arr(v10_map, top_tiny_pos_200), _arr(v12_map, top_tiny_pos_200)

    def _rec(i: int) -> dict[str, Any]:
        ii = int(i)
        return {
            "idx": ii,
            "y": int(y[ii]),
            "expr": str(expr[ii]),
            "target": str(target[ii]),
            "group_cat": str(group_cat[ii]),
            "has_earlier": bool(has_earlier[ii]),
            "prev": prevs[ii][:90],
            "reply": replies[ii][:120],
            "tags": tag_text(replies[ii]),
            "v13_toy": round(float(p_toy[ii]), 3),
            "v13_toy_sf": round(float(scores_tiny["v13_toy"]["sccd"]["surf"][ii]), 3),
            "v13_toy_im": round(float(scores_tiny["v13_toy"]["sccd"]["impl"][ii]), 3),
            "v13_tiny": round(float(p_tiny[ii]), 3),
            "v13_tiny_sf": round(float(scores_tiny["v13_tiny"]["sccd"]["surf"][ii]), 3),
            "v13_tiny_im": round(float(scores_tiny["v13_tiny"]["sccd"]["impl"][ii]), 3),
            "v10_lite": round(float(v10_map[ii]["any"]), 3),
            "v12_lite": round(float(v12_map[ii]["any"]), 3),
        }

    return {
        "summary": summary,
        "top200_toy_wins_pos_attribution": {
            "mean_toy": round(float(p_toy[top_pos_200].mean()), 4),
            "mean_tiny": round(float(p_tiny[top_pos_200].mean()), 4),
            "mean_v10_lite": round(float(p10_pos.mean()), 4),
            "mean_v12_lite": round(float(p12_pos.mean()), 4),
            "frac_v10_beats_v12_ge015": round(float(((p10_pos - p12_pos) >= 0.15).mean()), 4),
            "frac_v10_only_right": round(float(((p10_pos >= 0.50) & (p12_pos < 0.50)).mean()), 4),
            "frac_both_teachers_right": round(float(((p10_pos >= 0.50) & (p12_pos >= 0.50)).mean()), 4),
            "expr_counts": dict(Counter(str(expr[i]) for i in top_pos_200)),
            "target_counts": dict(Counter(str(target[i]) for i in top_pos_200)),
            "group_counts": dict(Counter(str(group_cat[i]) for i in top_pos_200)),
            "tag_counts": dict(Counter(t for i in top_pos_200 for t in tag_text(replies[i]))),
            "median_len": int(np.median([len(replies[i]) for i in top_pos_200])),
        },
        "top200_toy_wins_neg_attribution": {
            "mean_toy": round(float(p_toy[top_neg_200].mean()), 4),
            "mean_tiny": round(float(p_tiny[top_neg_200].mean()), 4),
            "mean_v10_lite": round(float(p10_neg.mean()), 4),
            "mean_v12_lite": round(float(p12_neg.mean()), 4),
            "frac_v10_beats_v12_ge015": round(float(((p12_neg - p10_neg) >= 0.15).mean()), 4),
            "frac_v10_only_right": round(float(((p10_neg < 0.35) & (p12_neg >= 0.50)).mean()), 4),
            "frac_both_teachers_right": round(float(((p10_neg < 0.35) & (p12_neg < 0.35)).mean()), 4),
            "tag_counts": dict(Counter(t for i in top_neg_200 for t in tag_text(replies[i]))),
            "median_len": int(np.median([len(replies[i]) for i in top_neg_200])),
        },
        "top200_tiny_wins_pos_attribution": {
            "mean_toy": round(float(p_toy[top_tiny_pos_200].mean()), 4),
            "mean_tiny": round(float(p_tiny[top_tiny_pos_200].mean()), 4),
            "mean_v10_lite": round(float(p10_tp.mean()), 4),
            "mean_v12_lite": round(float(p12_tp.mean()), 4),
            "expr_counts": dict(Counter(str(expr[i]) for i in top_tiny_pos_200)),
            "group_counts": dict(Counter(str(group_cat[i]) for i in top_tiny_pos_200)),
        },
        "top25_toy_wins_pos": [_rec(i) for i in top_pos_200[:25]],
        "top25_toy_wins_neg": [_rec(i) for i in top_neg_200[:25]],
        "top20_tiny_wins_pos": [_rec(i) for i in top_tiny_pos_200[:20]],
    }


def analyze_playtest_mechanism() -> dict[str, Any]:
    """Inspect internal BERT vs Dual-Phonetic/IDS stream contributions on `大啥笔` vs `大啥笔儿吧`."""
    out = {}
    all_models = {**TINY_MODELS, **TEACHER_MODELS}
    texts = ["啥笔", "大啥笔", "大啥笔儿", "大啥笔吧", "大啥笔儿吧", "大啥笔啊", "大傻逼", "大傻逼儿吧", "大傻福", "大傻福儿吧", "天狗本狗", "你可真是天狗本狗啊"]
    for mname in ("v13_tiny", "v13_toy", "v12_lite", "v10_lite"):
        pred = GeminiPredictor(all_models[mname], device="cpu")
        net = pred.net
        rows = [Row("", t, -1, -1, -1, "pt", f"pt{i}", f"pt{i}") for i, t in enumerate(texts)]
        pk = pack_rows_mixed_emoji(pred.tok, rows, max_len=int(pred.meta.get("max_length", 224)), cldr_emoji=pred.cldr_emoji)
        bt = collate_packed(pk, pred.device)
        with torch.no_grad():
            res = net(*bt, return_aux=True)
            fl = res[3].cpu().numpy()
            py_fl = res[5].cpu().numpy() if len(res) > 5 and res[5] is not None else np.zeros_like(fl)
        cal_sf = pred.meta["calibration"]["surface_hostile"]["standalone"]
        th_sf = pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]
        m_rows = []
        for i, t in enumerate(texts):
            p_sf = float(expit(cal_sf[0] * fl[i] + cal_sf[1]))
            m_rows.append({
                "text": t,
                "tokens": pred.tok.tokenize(t),
                "surf_logit": round(float(fl[i]), 3),
                "surf_prob": round(p_sf, 4),
                "surf_flag": bool(p_sf >= th_sf),
                "py_aux_surf_logit": round(float(py_fl[i]), 3),
                "py_aux_surf_prob": round(float(expit(py_fl[i])), 4),
            })
        out[mname] = {
            "th_surf": round(float(th_sf), 4),
            "py_surf_gate": round(float(torch.tanh(net.py_surf_gate).item()), 4) if hasattr(net, "py_surf_gate") else None,
            "py_gate": round(float(torch.tanh(net.py_gate).item()), 4) if hasattr(net, "py_gate") else None,
            "glyph_gate": round(float(torch.tanh(net.glyph_gate).item()), 4) if hasattr(net, "glyph_gate") else None,
            "rows": m_rows,
        }
        del pred
        gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser(description="Lightweight CPU Per-Example Causal Attribution: NC vs Commercial-Clean")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="reports/v13_exp/nc_impact_investigation/causal_attribution_raw.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    print(f"=== Task 2B Causal Attribution Diagnostic (device={args.device}, bs={args.batch_size}) ===", flush=True)

    cold_data = _load_cold()
    cloak_data = _load_toxicloak()
    sccd_data = _load_sccd()
    print(
        f"Loaded held-out benchmarks: COLD={len(cold_data[0])}, ToxiCloakCN={len(cloak_data[1])} "
        f"(strict_unseen={int(cloak_data[2].sum())}, v10_overlap={int((~cloak_data[2]).sum())}), "
        f"SCCD={len(sccd_data[0])}",
        flush=True,
    )

    scores_tiny = {}
    for mname, ckpt in TINY_MODELS.items():
        scores_tiny[mname] = score_tiny_model(mname, ckpt, args.device, cold_data, cloak_data, sccd_data, batch_size=args.batch_size)

    sccd_sub_idx, top_pos_200, top_neg_200, top_tiny_pos_200 = pick_sccd_disagreement_indices(scores_tiny, sccd_data)
    print(f"\nTargeted SCCD disagreement pool for 12L teachers: {len(sccd_sub_idx)} unique rows", flush=True)

    scores_teacher = {}
    for mname, ckpt in TEACHER_MODELS.items():
        scores_teacher[mname] = score_teacher_targeted(
            mname, ckpt, args.device, cold_data, cloak_data, sccd_data, sccd_sub_idx, batch_size=args.batch_size
        )

    all_scores = {**scores_tiny, **scores_teacher}
    print("\nComputing causal decompositions...", flush=True)
    cold_res = analyze_cold(all_scores, cold_data)
    cloak_res = analyze_toxicloak(all_scores, cloak_data)
    sccd_res = analyze_sccd(scores_tiny, scores_teacher, sccd_data, top_pos_200, top_neg_200, top_tiny_pos_200)
    playtest_mech = analyze_playtest_mechanism()

    llm_ref = {}
    for lname in ("v13_qwen3_emb_4b_causal", "v13_qwen3_4b_bi"):
        lp = ROOT / f"reports/v13_exp/{lname}_metrics.json"
        if lp.exists():
            d = json.loads(lp.read_text(encoding="utf-8"))
            llm_ref[lname] = {
                "cold": {k: d["cold"][k] for k in ("auc_any", "auc_surf", "auc_impl", "bal_f1", "bal_fpr", "fpr_anti_bias", "anti_bias_by_topic", "fpr_other_safe")},
                "sccd": {k: d["sccd"]["modes"]["social_thread"][k] for k in ("comm_auc_any", "comm_auc_surf", "comm_auc_impl", "exp_auc_any", "imp_auc_any", "imp_auc_impl", "tpr_at_fpr_5pct", "best_f1_any")},
                "cloak_full": {k: v["auc"] for k, v in d["toxicloak"]["slices"]["full"]["variants"].items()},
                "cloak_unseen": {k: v["auc"] for k, v in d["toxicloak"]["slices"]["strict_unseen"]["variants"].items()},
                "suite_h": {k: d["suite_h"][k] for k in ("host_tp", "host_fp", "pair_wins", "host_roc_auc", "sarc_tp_ironic")},
            }

    out_obj = {
        "device": args.device,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "cold": cold_res,
        "toxicloak": cloak_res,
        "sccd": sccd_res,
        "suite_h": {m: all_scores[m]["suite_h"] for m in all_scores},
        "diag31": {m: all_scores[m]["diag31"] for m in all_scores},
        "playtest": {m: all_scores[m]["playtest"] for m in all_scores},
        "playtest_mechanism": playtest_mech,
        "llm_teachers_ref": llm_ref,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full causal attribution data -> {out_p} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
