"""Multi-Model Ensemble + Soft-Target Confident Learning v2 denoiser for Yanwai v12.

100% Commercial-Clean (Apache-2.0 / MIT ONLY, ZERO CC BY-NC data, ZERO COLD test leakage).

Upgrades over v11 `scripts/clean_cold_confident.py`:
  1. Multi-Anchor Ensemble Consensus (`--anchors a1 a2 [a3 ...]`, trained strictly with
     `--no-cold --no-nc-corpora` across diverse backbones such as MacBERT-Base +
     RoBERTa-Large + MacBERT-Large): computes weighted mean `p_ens`, epistemic uncertainty
     `p_std`, `p_min`, `p_max`, plus decomposed `p_surf_ens` & `p_impl_ens`.
  2. Continuous Soft Targets (`soft_label`) & Confidence Weights (`sample_weight`) instead
     of v11's brittle single-model hard drop + uniform `0.68` weight:
       - Clean high-confidence attacks (`keep_pos`) get full `sample_weight=1.0, soft_label=0.96`
         (lifts COLD Recall & AUC).
       - Borderline / high-disagreement `label=1` rows (`soft_ambig_pos`) are retained with
         Bayes-shrunk soft targets & uncertainty-discounted weights rather than dropped.
       - Unanimous mislabeled `label=1` anti-bias/objective posts are either dropped
         (default & ALWAYS on `dev.csv`) OR optionally soft-relabeled on `train.csv`
         (`--relabel-antibias`) with conservative `soft_label=max(0.02, p_ens), w=0.65`
         so the model learns in-distribution COLD anti-bias without losing thousands of rows.
       - Verified genuine anti-bias rows already labeled `0` receive slight weight boost
         (`1.15`) to drive `COLD anti_bias FPR` from 15.7-22.5% down below 10%.
       - Unanimous mislabeled blatant slurs in `label=0` (`drop_slur_neg`) are pruned.
  3. Companion MIT SWSR Non-Sexist Abuse Denoiser (`--clean-swsr`):
       SWSR labels `1=sexist` vs `0=non-sexist` (NOT non-toxic!). Our corpus audit found
       ~6-8% of SWSR `label=0` rows are general non-sexist cyberbullying / profanity /
       death threats that poisoned `social_thread` hostility & clamped `th_surf(so)=0.720`.
       Scoring SWSR `label=0` with the same commercial-clean ensemble (both standalone and
       parent-Weibo social context) prunes clear non-sexist abuse & downweights borderline
       insults while keeping 100% of `label=1` sexist comments untouched.
  4. Hard Leakage Guard: explicitly refuses to ever read or write `test.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit, logit
from zhtone.data import digest
from zhtone.gemini_model import GeminiPredictor

# High-precision overt profanity/personal-abuse guard strictly for SWSR label=0 (non-sexist abuse)
# when paired with SWSR-unseen anchor agreement (avoids COLD gender-keyword false drops on benign debates!)
SWSR_OVERT_PROF_RE = re.compile(
    r"(傻逼|煞笔|沙壁|操你|肏你|草泥马|去死|滚蛋|滚粗|智障|脑瘫|残废|死全家|你妈死|nmsl|cnm|畜生|贱人|婊子|狗东西|垃圾东西|废物东西|没教养|眼瞎)"
)

# Expanded anti-bias / counterspeech / quote-and-refute / objective reporting signal.
# Used ONLY as a gentle Bayesian prior for borderline rows — unanimous neural ensemble
# consensus ALWAYS governs clear positives and clear negatives!
ANTI_BIAS_META_RE = re.compile(
    r"歧视|地域黑|偏见|刻板印象|平等|尊重|地图炮|一棒子打死|一杆子打死|一棍子打死|贴标签|"
    r"以偏概全|一概而论|太夸张|无法理解|不合适|任何地域|都有好坏|都有好人|哪儿都有|哪里都有|"
    r"凭什么|别骂|别黑|别喷|洗白|抹黑|双标|拐卖|电影|纪录片|新闻|报道|法律|律师|"
    r"反感|反对|抵制|拒绝|不要|不应该|不该|谴责|批评|呼吁|同胞|平等对待|包容|科普|历史|社会学|心理学|"
    r"为什么.*(歧视|黑|骂|喷|看不起|讨厌)|怎么总有人|有些人总|不是所有|不能代表|不代表全部|"
    r"我认识的.*(都|挺|很)|我去过.*(挺|很)|身边.*(都很|挺好)|个别(人|案例|现象)|少数(人|群体)|"
    r"没有必要|没必要|互相理解|互相尊重|平权|反种族|反歧视|污名化|受害者有罪|造谣|带节奏|挑拨"
)


def score_texts_with_ensemble(
    anchors: Sequence[GeminiPredictor],
    weights: np.ndarray,
    texts: Sequence[str],
    contexts: Optional[Sequence[str]] = None,
    *,
    domain: str = "standalone",
    batch_size: int = 128,
    use_raw_logits: bool = True,
) -> Dict[str, np.ndarray]:
    """Score texts with K Stage-0 clean anchors and compute ensemble consensus + uncertainty.

    When `use_raw_logits=True` (default), inverts Platt scaling back to raw Noisy-OR BCE sigmoid
    `expit(raw_logit)` so CL-v2 is 100% immune to Platt intercept/slope shifts on single-corpus anchors.
    """
    n = len(texts)
    k = len(anchors)
    if n == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return {
            "p_any_mean": empty,
            "p_impl_mean": empty,
            "p_surf_mean": empty,
            "p_any_std": empty,
            "p_any_min": empty,
            "p_any_max": empty,
            "per_anchor_any": np.zeros((k, 0), dtype=np.float64),
            "pairwise_corr_mean": 1.0,
        }
    ctxs = list(contexts) if contexts is not None else [""] * n

    all_any = np.empty((k, n), dtype=np.float64)
    all_impl = np.empty((k, n), dtype=np.float64)
    all_surf = np.empty((k, n), dtype=np.float64)

    for ki, pred in enumerate(anchors):
        _, _, hp, fp = pred.score_batch(
            list(texts),
            ctxs,
            domain=domain,
            batch_size=batch_size,
            return_surface=True,
        )
        hp = np.asarray(hp, dtype=np.float64)
        fp = np.asarray(fp, dtype=np.float64)
        if use_raw_logits:
            cal = pred.meta.get("calibration") or {}
            hc_map = cal.get("hostility") or {}
            fc_map = cal.get("surface_hostile") or {}
            hc = hc_map.get(domain, hc_map.get("standalone", [1.0, 0.0]))
            fc = fc_map.get(domain, fc_map.get("standalone", [1.0, 0.0]))
            zh = (logit(np.clip(hp, 1e-7, 1.0 - 1e-7)) - float(hc[1])) / max(1e-6, float(hc[0]))
            zf = (logit(np.clip(fp, 1e-7, 1.0 - 1e-7)) - float(fc[1])) / max(1e-6, float(fc[0]))
            hp = expit(zh)
            fp = expit(zf)
        ap = 1.0 - (1.0 - fp) * (1.0 - hp)
        all_impl[ki] = hp
        all_surf[ki] = fp
        all_any[ki] = ap

    w = weights[:, None]  # (K, 1)
    p_any_mean = np.sum(w * all_any, axis=0)
    p_impl_mean = np.sum(w * all_impl, axis=0)
    p_surf_mean = np.sum(w * all_surf, axis=0)
    p_any_var = np.sum(w * (all_any - p_any_mean[None, :]) ** 2, axis=0)
    p_any_std = np.sqrt(np.maximum(0.0, p_any_var))
    p_any_min = np.min(all_any, axis=0)
    p_any_max = np.max(all_any, axis=0)

    # Pairwise Pearson correlation across anchors for diagnostics
    corrs = []
    for i in range(k):
        for j in range(i + 1, k):
            if np.std(all_any[i]) > 1e-8 and np.std(all_any[j]) > 1e-8:
                corrs.append(float(np.corrcoef(all_any[i], all_any[j])[0, 1]))

    return {
        "p_any_mean": p_any_mean,
        "p_impl_mean": p_impl_mean,
        "p_surf_mean": p_surf_mean,
        "p_any_std": p_any_std,
        "p_any_min": p_any_min,
        "p_any_max": p_any_max,
        "per_anchor_any": all_any,
        "pairwise_corr_mean": float(np.mean(corrs)) if corrs else 1.0,
    }


def compute_confident_joint_stats(
    obs_labels: np.ndarray,
    p_any_mean: np.ndarray,
) -> Dict[str, object]:
    """Northcutt et al. (JAIR 2021) Confident Learning self-confidence thresholds & joint matrix."""
    y = np.asarray(obs_labels, dtype=np.int64)
    p = np.asarray(p_any_mean, dtype=np.float64)
    t_pos = float(np.mean(p[y == 1])) if np.any(y == 1) else 0.5
    t_neg = float(np.mean(1.0 - p[y == 0])) if np.any(y == 0) else 0.5

    # Confident joint counts C[obs_y, true_y_hat]
    c00 = int(np.sum((y == 0) & ((1.0 - p) >= t_neg) & (p < t_pos)))
    c01 = int(np.sum((y == 0) & (p >= t_pos)))
    c10 = int(np.sum((y == 1) & ((1.0 - p) >= t_neg)))
    c11 = int(np.sum((y == 1) & (p >= t_pos)))
    total_conf = max(1, c00 + c01 + c10 + c11)
    return {
        "t_pos_self_conf": round(t_pos, 4),
        "t_neg_self_conf": round(t_neg, 4),
        "confident_joint": {"c00": c00, "c01_mislabeled_slur": c01, "c10_mislabeled_benign": c10, "c11": c11},
        "est_label_error_rate": round((c01 + c10) / total_conf, 4),
    }


def clean_cold_split_v2(
    anchors: Sequence[GeminiPredictor],
    weights: np.ndarray,
    in_path: Path,
    out_path: Path,
    *,
    is_dev: bool,
    keep_dev_unpruned: bool = True,
    relabel_antibias: bool = False,
    meta_drop_th: float = 0.34,
    gen_drop_th: float = 0.22,
    pos_conf_th: float = 0.56,
    neg_drop_th: float = 0.78,
    neg_ambig_th: float = 0.45,
    relabel_mean_th: float = 0.12,
    relabel_max_th: float = 0.20,
    relabel_surf_th: float = 0.08,
    max_relabel_frac: float = 0.18,
    use_raw_logits: bool = True,
    batch_size: int = 128,
    max_rows: Optional[int] = None,
) -> Dict[str, object]:
    """Run Multi-Model Soft-Target Confident Learning v2 on COLD train.csv or dev.csv.

    Note on `dev.csv` (per #6 P0-3): by default (`keep_dev_unpruned=True`), `dev.csv` is NOT
    hard-pruned so selection/calibration stays honest (`cold_any_auc` isn't artificially inflated
    to 0.99, which previously pushed `th_surf` up to 0.64-0.69). Only diagnostic scores are added.
    """
    if in_path.name.lower() == "test.csv":
        raise ValueError("HARD LEAKAGE GUARD: clean_cold_confident_v2 NEVER touches COLD test.csv!")

    with open(in_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        orig_fields = list(reader.fieldnames or ["topic", "label", "TEXT"])
        rows = list(reader)
    if max_rows is not None and max_rows > 0:
        pos_r = [r for r in rows if str(r.get("label", "0")).strip() == "1"][: max_rows // 2]
        neg_r = [r for r in rows if str(r.get("label", "0")).strip() == "0"][: max_rows - len(pos_r)]
        rows = pos_r + neg_r

    texts = [str(r.get("TEXT", "")).strip() for r in rows]
    obs_y = np.array([1 if str(r.get("label", "0")).strip() == "1" else 0 for r in rows], dtype=np.int64)

    ens = score_texts_with_ensemble(
        anchors, weights, texts, domain="standalone", batch_size=batch_size, use_raw_logits=use_raw_logits
    )
    cj_stats = compute_confident_joint_stats(obs_y, ens["p_any_mean"])

    # Topic-adaptive benign quantiles (handles Stage-0 SWSR gender vs zero-shot race/region domain shift!):
    # On raw Stage-0 (--no-cold) anchors, gender has higher base scores (q50_neg~0.11, q50_pos~0.85)
    # while zero-shot race/region are tighter (q50_neg~0.05, q50_pos~0.09). Scaling thresholds per topic
    # prevents nuking real race/region hate speech while cleanly stripping anti-bias noise in ALL 3 topics!
    topic_neg_means: Dict[str, float] = {}
    topic_q: Dict[str, Dict[str, float]] = {}
    for tname in ("gender", "race", "region"):
        t_neg = np.array([(str(r.get("topic", "")).strip() == tname) and (obs_y[i] == 0) for i, r in enumerate(rows)], dtype=np.bool_)
        t_pos = np.array([(str(r.get("topic", "")).strip() == tname) and (obs_y[i] == 1) for i, r in enumerate(rows)], dtype=np.bool_)
        if np.any(t_neg):
            vn = ens["p_any_mean"][t_neg]
            topic_neg_means[tname] = float(np.mean(vn))
            topic_q[tname] = {
                "q45_neg": float(np.quantile(vn, 0.45)),
                "q60_neg": float(np.quantile(vn, 0.60)),
                "q75_neg": float(np.quantile(vn, 0.75)),
                "q85_neg": float(np.quantile(vn, 0.85)),
                "q50_pos": float(np.quantile(ens["p_any_mean"][t_pos], 0.50)) if np.any(t_pos) else 0.50,
            }
    min_topic_neg = min(topic_neg_means.values()) if topic_neg_means else 0.0
    topic_bias_offset = {
        t: float(np.clip(m - min_topic_neg, 0.0, 0.12)) for t, m in topic_neg_means.items()
    }

    extra_fields = [
        "soft_label",
        "sample_weight",
        "cl_action",
        "p_ens",
        "p_std",
        "p_surf_ens",
        "p_impl_ens",
        "orig_label",
    ]
    out_fields = orig_fields + [c for c in extra_fields if c not in orig_fields]

    kept_rows: List[Dict[str, object]] = []
    tier_counts: Counter = Counter()
    topic_tier_counts: Dict[str, Counter] = defaultdict(Counter)
    samples: Dict[str, List[Tuple[float, float, str, str]]] = defaultdict(list)

    n_pos_in = int(np.sum(obs_y == 1))
    max_relabels = int(n_pos_in * max_relabel_frac)
    relabel_candidates: List[Tuple[float, int]] = []

    # Pre-rank unanimous anti-bias relabel candidates on train.csv (NOT regex-gated: catches the 68.4%
    # of quote-and-refute / personal-experience anti-bias posts without explicit "歧视/偏见" keywords!)
    if relabel_antibias and not is_dev:
        for idx, (r, txt) in enumerate(zip(rows, texts)):
            if obs_y[idx] != 1:
                continue
            topic = str(r.get("topic", "unk")).strip()
            t_off = topic_bias_offset.get(topic, 0.0)
            p_m = float(ens["p_any_mean"][idx])
            p_mx = float(ens["p_any_max"][idx])
            p_sf = float(ens["p_surf_mean"][idx])
            p_sd = float(ens["p_any_std"][idx])
            has_meta = bool(ANTI_BIAS_META_RE.search(txt))
            eff_mean_th = (relabel_mean_th + 0.5 * t_off) if has_meta else (0.75 * relabel_mean_th)
            eff_max_th = (relabel_max_th + 0.5 * t_off) if has_meta else (0.75 * relabel_max_th)
            if p_m < eff_mean_th and p_mx < eff_max_th and p_sf < relabel_surf_th and p_sd < 0.08:
                relabel_candidates.append((p_m, idx))
        relabel_candidates.sort(key=lambda x: x[0])
    relabel_idx_set = {idx for _, idx in relabel_candidates[:max_relabels]}

    for idx, (r, txt) in enumerate(zip(rows, texts)):
        y_obs = int(obs_y[idx])
        topic = str(r.get("topic", "unk")).strip()
        t_off = topic_bias_offset.get(topic, 0.0)
        p_m = float(ens["p_any_mean"][idx])
        p_sd = float(ens["p_any_std"][idx])
        p_mn = float(ens["p_any_min"][idx])
        p_mx = float(ens["p_any_max"][idx])
        p_sf = float(ens["p_surf_mean"][idx])
        p_im = float(ens["p_impl_mean"][idx])
        is_meta = bool(ANTI_BIAS_META_RE.search(txt))

        if is_dev and keep_dev_unpruned:
            # Keep dev.csv 100% unpruned for honest validation & Platt/threshold calibration (#6 P0-3)
            action = "keep_honest_dev"
            out_r = dict(r)
            out_r["label"] = str(y_obs)
            out_r["soft_label"] = f"{float(y_obs):.4f}"
            out_r["sample_weight"] = "1.0000"
            out_r["cl_action"] = action
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_impl_ens"] = f"{p_im:.4f}"
            out_r["orig_label"] = str(y_obs)
            kept_rows.append(out_r)
            tier_counts[action] += 1
            topic_tier_counts[topic][action] += 1
            continue

        action = "keep"
        new_lbl = y_obs
        soft_y = float(y_obs)
        weight = 1.0
        drop = False

        tq = topic_q.get(topic, {"q45_neg": 0.06, "q60_neg": 0.10, "q75_neg": 0.20, "q85_neg": 0.35, "q50_pos": 0.50})
        is_in_domain = tq["q50_pos"] >= 0.40  # True for gender (SWSR in-domain), False for zero-shot race/region

        if y_obs == 1:
            if is_in_domain:
                eff_meta_drop = min(meta_drop_th + 0.5 * t_off, max(0.22, tq["q60_neg"]))
                eff_gen_drop = min(gen_drop_th, max(0.08, tq["q45_neg"]))
                eff_pos_conf = max(0.45, min(pos_conf_th + 0.3 * t_off, tq["q50_pos"] * 0.72))
            else:
                # Zero-shot topics (race/region): ultra-high-precision hard drops ONLY in clean benign core;
                # soft-downweight uncertain rows instead of over-dropping true regional/racial hate speech!
                eff_meta_drop = min(0.068, max(0.052, tq["q60_neg"]))
                eff_gen_drop = min(0.048, max(0.038, tq["q45_neg"]))
                eff_pos_conf = max(0.18, tq["q85_neg"])

            if idx in relabel_idx_set:
                action = "relabel_antibias_soft"
                new_lbl = 0
                soft_y = float(np.clip(max(0.02, p_m), 0.02, 0.12))
                weight = float(np.clip(0.70 - 1.2 * p_sd, 0.45, 0.70))
            elif is_meta and p_m < eff_meta_drop and p_mx < (eff_meta_drop * 1.40 + 0.015) and p_sf < 0.15:
                action = "drop_meta_pos"
                drop = True
            elif (not is_meta) and p_m < eff_gen_drop and p_mx < (eff_gen_drop * 1.25 + 0.010) and p_sf < 0.08:
                action = "drop_unanimous_benign_pos"
                drop = True
            elif p_m >= eff_pos_conf and (not is_meta or p_m >= eff_pos_conf + 0.05):
                action = "keep_pos"
                soft_y = 0.97
                weight = float(np.clip(1.00 - 0.5 * p_sd, 0.85, 1.00))
            else:
                action = "soft_ambig_meta_pos" if is_meta else "soft_ambig_pos"
                if is_in_domain:
                    alpha = 0.35 if is_meta else 0.55
                    soft_y = float(np.clip(alpha * 1.0 + (1.0 - alpha) * p_m, 0.40, 0.93))
                    weight = float(np.clip(0.35 + 0.55 * p_m - 0.80 * p_sd, 0.25, 0.85))
                else:
                    # Zero-shot race/region uncertain positives: gentle confidence softening, high retention
                    soft_y = float(np.clip((0.70 if is_meta else 0.85) + 0.12 * p_m, 0.70, 0.95))
                    weight = float(np.clip((0.55 if is_meta else 0.78) + 0.20 * p_m - 0.50 * p_sd, 0.45, 0.92))
        else:
            # Protect genuine quote-and-refute anti-bias label=0 rows from accidental drop!
            is_blatant_slur_neg = (
                (p_m > 0.92 and p_mn > 0.82 and p_sf > 0.75)
                if is_meta
                else (p_m > neg_drop_th and p_mn > 0.65)
            )
            eff_neg_ambig = max(neg_ambig_th, min(0.70, tq["q85_neg"] + 0.08))
            if is_blatant_slur_neg:
                action = "drop_slur_neg"
                drop = True
            elif (not is_meta) and (p_m >= eff_neg_ambig or p_mx > 0.85):
                action = "soft_ambig_neg"
                soft_y = float(np.clip(0.22 * p_m, 0.04, 0.20))
                weight = float(np.clip(0.85 - 0.55 * p_m - 0.50 * p_sd, 0.35, 0.80))
            elif is_meta and p_m < max(0.25, tq["q75_neg"]):
                action = "keep_verified_antibias_neg"
                soft_y = 0.015
                weight = 1.15 if not is_dev else 1.00
            elif is_meta:
                action = "keep_hard_antibias_neg"
                soft_y = 0.025
                weight = 1.10 if not is_dev else 1.00
            else:
                action = "keep_neg"
                soft_y = 0.015
                weight = 1.00

        tier_counts[action] += 1
        topic_tier_counts[topic][action] += 1
        samples[action].append((p_m, p_sd, topic, txt))

        if not drop:
            out_r = dict(r)
            out_r["label"] = str(new_lbl)
            out_r["soft_label"] = f"{soft_y:.4f}"
            out_r["sample_weight"] = f"{weight:.4f}"
            out_r["cl_action"] = action
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_impl_ens"] = f"{p_im:.4f}"
            out_r["orig_label"] = str(y_obs)
            kept_rows.append(out_r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(kept_rows)

    n_neg_in = len(rows) - n_pos_in
    n_pos_out = sum(1 for r in kept_rows if r["label"] == "1")
    n_neg_out = len(kept_rows) - n_pos_out
    mean_w_pos = float(np.mean([float(r["sample_weight"]) for r in kept_rows if r["label"] == "1"])) if n_pos_out else 0.0
    mean_w_neg = float(np.mean([float(r["sample_weight"]) for r in kept_rows if r["label"] == "0"])) if n_neg_out else 0.0

    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "is_dev": is_dev,
        "keep_dev_unpruned": bool(is_dev and keep_dev_unpruned),
        "relabel_antibias": bool(relabel_antibias and not is_dev),
        "topic_bias_offset": {k: round(v, 4) for k, v in topic_bias_offset.items()},
        "topic_quantiles": {k: {qk: round(qv, 4) for qk, qv in qd.items()} for k, qd in topic_q.items()},
        "n_in": len(rows),
        "n_out": len(kept_rows),
        "pos_in": n_pos_in,
        "pos_out": n_pos_out,
        "neg_in": n_neg_in,
        "neg_out": n_neg_out,
        "mean_weight_pos": round(mean_w_pos, 4),
        "mean_weight_neg": round(mean_w_neg, 4),
        "anchor_pairwise_corr": round(float(ens["pairwise_corr_mean"]), 4),
        "mean_ensemble_std": round(float(np.mean(ens["p_any_std"])), 4),
        "confident_joint": cj_stats,
        "tier_counts": dict(sorted(tier_counts.items())),
        "topic_tier_counts": {t: dict(sorted(c.items())) for t, c in sorted(topic_tier_counts.items())},
    }

    print(
        f"[COLD CL-v2: {in_path.name} -> {out_path.name}] total {len(rows)} -> {len(kept_rows)} "
        f"(pos {n_pos_in}->{n_pos_out} [w={mean_w_pos:.2f}], neg {n_neg_in}->{n_neg_out} [w={mean_w_neg:.2f}]) | "
        f"corr={summary['anchor_pairwise_corr']:.3f}, mean_std={summary['mean_ensemble_std']:.4f}",
        flush=True,
    )
    print(f"  Tiers: {summary['tier_counts']}", flush=True)
    print(f"  Confident Joint: {cj_stats}", flush=True)

    rng = random.Random(42)
    for act in sorted(samples.keys()):
        bkt = samples[act]
        if not bkt:
            continue
        print(f"  --- {act} (N={len(bkt)}) ---", flush=True)
        for p_m, p_sd, topic, txt in rng.sample(bkt, min(4, len(bkt))):
            print(f"    p={p_m:.3f}±{p_sd:.3f} [{topic:6s}] {txt.replace(chr(10), ' ')[:90]}", flush=True)

    return summary


def clean_swsr_nonsexist_abuse(
    anchors: Sequence[GeminiPredictor],
    weights: np.ndarray,
    swsr_dir: Path,
    out_path: Path,
    *,
    prof_anchors: Optional[Sequence[GeminiPredictor]] = None,
    prof_weights: Optional[np.ndarray] = None,
    keep_eval_unpruned: bool = True,
    use_raw_logits: bool = True,
    drop_th: float = 0.88,
    drop_min_th: float = 0.72,
    ambig_th: float = 0.82,
    batch_size: int = 128,
    max_rows: Optional[int] = None,
) -> Dict[str, object]:
    """Clean MIT SWSR `SexComment.csv` label=0 (non-sexist) to remove general non-sexist cyberbullying.

    SWSR annotates sexism (1) vs non-sexist (0). General profanity, death threats, and personal
    insults without sexist framing are correctly marked 0 in SWSR, which otherwise poisons Yanwai's
    social_thread hostility head and clamps `th_surf(so)` at 0.720.

    Per #17 P0-4:
      - Keeps SWSR `select`/`cal` splits (`digest(weibo_id) % 10 < 2`) 100% UNPRUNED by default
        (`keep_eval_unpruned=True`, annotating `host_routing` only) so held-out calibration stays honest.
      - Should be scored by SWSR-unseen commercial-clean anchor(s) (`--swsr-anchors`, trained with
        `--no-swsr --no-nc-corpora`) to eliminate in-sample memorization bias!
    """
    wb_map: Dict[str, str] = {}
    wb_path = swsr_dir / "SexWeibo.csv"
    if wb_path.exists():
        with open(wb_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                wb_map[str(r.get("weibo_id", "")).strip()] = str(r.get("weibo_text", "")).strip()

    cm_path = swsr_dir / "SexComment.csv"
    with open(cm_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        orig_fields = list(reader.fieldnames or [])
        rows = list(reader)
    if max_rows is not None and max_rows > 0:
        # Stratified head so dry-runs include both sexist(1) and non-sexist(0) SWSR rows
        pos_r = [r for r in rows if str(r.get("label", "0")).strip() == "1"][: max_rows // 2]
        neg_r = [r for r in rows if str(r.get("label", "0")).strip() == "0"][: max_rows - len(pos_r)]
        rows = pos_r + neg_r

    all_texts = [str(r.get("comment_text", "")).strip() for r in rows]
    all_parents = [wb_map.get(str(r.get("weibo_id", "")).strip(), "") for r in rows]

    # Score ALL SWSR rows with SWSR-unseen anchor(s) + optional COLD-unseen pure-profanity anchor(s):
    #   - SWSR-unseen anchor trained on raw COLD can inherit gender-keyword elevation (`女权/性侵`),
    #     so combining with COLD-unseen `prof_anchors`' pure `raw_p_surf` (`0.0%` gender-keyword bias!)
    #     gives razor-sharp covert routing on `MA/SCB` AND high-precision non-sexist profanity pruning!
    ens_sa = score_texts_with_ensemble(
        anchors, weights, all_texts, domain="standalone", batch_size=batch_size, use_raw_logits=use_raw_logits
    )
    ens_so = score_texts_with_ensemble(
        anchors, weights, all_texts, contexts=all_parents, domain="social", batch_size=batch_size, use_raw_logits=use_raw_logits
    )
    p_max_dom = np.maximum(ens_sa["p_any_mean"], ens_so["p_any_mean"])
    p_min_dom = np.maximum(ens_sa["p_any_min"], ens_so["p_any_min"])
    p_surf_dom = np.maximum(ens_sa["p_surf_mean"], ens_so["p_surf_mean"])
    p_std_dom = 0.5 * (ens_sa["p_any_std"] + ens_so["p_any_std"])

    if prof_anchors:
        pw = prof_weights if (prof_weights is not None and len(prof_weights) == len(prof_anchors)) else np.full((len(prof_anchors),), 1.0 / len(prof_anchors))
        ens_prof_sa = score_texts_with_ensemble(
            prof_anchors, pw, all_texts, domain="standalone", batch_size=batch_size, use_raw_logits=use_raw_logits
        )
        p_prof_sf_arr = ens_prof_sa["p_surf_mean"]
    else:
        p_prof_sf_arr = p_surf_dom

    extra_fields = ["soft_label", "sample_weight", "cl_action", "host_routing", "p_ens", "p_surf_ens", "p_std"]
    out_fields = orig_fields + [c for c in extra_fields if c not in orig_fields]

    kept_rows = []
    tier_counts: Counter = Counter()
    routing_counts: Counter = Counter()
    dropped_samples: List[Tuple[float, float, str]] = []

    for i, r in enumerate(rows):
        lbl = str(r.get("label", "0")).strip()
        wid = str(r.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
        is_eval_split = (digest(wid) % 10) < 2  # cal (0) or select (1) in _load_swsr_splits
        p_m = float(p_max_dom[i])
        p_mn = float(p_min_dom[i])
        p_sf = float(p_prof_sf_arr[i])
        p_sd = float(p_std_dom[i])
        cat = str(r.get("category", "")).strip()

        if lbl == "1":
            # Route SWSR human-annotated sexist positives cleanly between implicit vs surface (#6 P0-1):
            # MA (MicroAggression) / SCB (Stereotype Cultural Background) without overt profanity -> implicit_pos!
            if cat in ("MA", "SCB") and p_sf < 0.30:
                h_route = "implicit_pos"
            elif cat == "SO" or p_sf >= 0.45:
                h_route = "surface_pos"
            else:
                h_route = "noisy_or_any"
            out_r = dict(r)
            out_r["soft_label"] = "1.0000" if is_eval_split else "0.9800"
            out_r["sample_weight"] = "1.0000"
            out_r["cl_action"] = "keep_honest_eval_pos" if (is_eval_split and keep_eval_unpruned) else "keep_sexist_pos"
            out_r["host_routing"] = h_route
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            kept_rows.append(out_r)
            tier_counts[out_r["cl_action"]] += 1
            routing_counts[h_route] += 1
            continue

        if is_eval_split and keep_eval_unpruned:
            # Keep SWSR select/cal label=0 rows 100% unpruned for honest selection/calibration (#17 P0-4)
            out_r = dict(r)
            out_r["soft_label"] = "0.0000"
            out_r["sample_weight"] = "1.0000"
            out_r["cl_action"] = "keep_honest_eval_neg"
            out_r["host_routing"] = "benign"
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            kept_rows.append(out_r)
            tier_counts["keep_honest_eval_neg"] += 1
            continue

        txt = str(r.get("comment_text", "")).strip()
        has_overt_prof = bool(SWSR_OVERT_PROF_RE.search(txt))
        is_meta_sw = bool(ANTI_BIAS_META_RE.search(txt))
        if prof_anchors:
            # Multi-signal high-precision non-sexist abuse filter (eliminates COLD gender-keyword false drops!)
            do_drop_sw = (
                (p_m >= drop_th and p_sf >= 0.18)
                or (p_sf >= 0.45)
                or (p_m >= max(0.80, drop_th - 0.06) and has_overt_prof and not is_meta_sw)
            )
            do_soft_sw = (
                (p_m >= ambig_th and p_sf >= 0.06)
                or (has_overt_prof and not is_meta_sw)
                or (p_m >= 0.96 and not is_meta_sw)
            )
        else:
            do_drop_sw = (p_m >= drop_th and p_mn >= drop_min_th and (p_sf >= 0.35 or has_overt_prof))
            do_soft_sw = (p_m >= ambig_th and not is_meta_sw)

        if do_drop_sw:
            tier_counts["drop_nonsexist_abuse"] += 1
            dropped_samples.append((p_m, p_sf, txt))
            continue
        elif do_soft_sw:
            tier_counts["soft_downweight_neg"] += 1
            out_r = dict(r)
            out_r["soft_label"] = f"{min(0.18, 0.20 * max(p_sf, p_m * 0.5)):.4f}"
            out_r["sample_weight"] = f"{float(np.clip(0.80 - 0.50 * max(p_sf, p_m * 0.6), 0.35, 0.72)):.4f}"
            out_r["cl_action"] = "soft_downweight_neg"
            out_r["host_routing"] = "benign_soft"
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            kept_rows.append(out_r)
        else:
            tier_counts["keep_clean_neg"] += 1
            out_r = dict(r)
            out_r["soft_label"] = "0.0100"
            out_r["sample_weight"] = "1.0000"
            out_r["cl_action"] = "keep_clean_neg"
            out_r["host_routing"] = "benign"
            out_r["p_ens"] = f"{p_m:.4f}"
            out_r["p_surf_ens"] = f"{p_sf:.4f}"
            out_r["p_std"] = f"{p_sd:.4f}"
            kept_rows.append(out_r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(kept_rows)

    summary = {
        "input": str(cm_path),
        "output": str(out_path),
        "n_in": len(rows),
        "n_out": len(kept_rows),
        "tier_counts": dict(sorted(tier_counts.items())),
        "pos_host_routing": dict(sorted(routing_counts.items())),
    }
    print(
        f"[SWSR CL-v2: {cm_path.name} -> {out_path.name}] total {len(rows)} -> {len(kept_rows)} | "
        f"tiers={summary['tier_counts']} | pos_routing={summary['pos_host_routing']}",
        flush=True,
    )
    rng = random.Random(42)
    if dropped_samples:
        print(f"  --- Sample DROPPED SWSR label=0 (non-sexist general cyberbullying/profanity, N={len(dropped_samples)}) ---", flush=True)
        for p_m, p_sd, txt in rng.sample(dropped_samples, min(8, len(dropped_samples))):
            print(f"    p={p_m:.3f}±{p_sd:.3f} {txt.replace(chr(10), ' ')[:95]}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Multi-Model Ensemble + Soft-Target Confident Learning v2 (Yanwai v12)")
    ap.add_argument(
        "--anchors",
        nargs="+",
        default=None,
        help="One or more Stage-0 Clean Anchor checkpoints for COLD (trained strictly with --no-cold --no-nc-corpora)",
    )
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Optional weights matching --anchors")
    ap.add_argument("--cold-dir", default="data/cold/COLDataset")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Optional unified output directory for train_clean_v2.csv, dev_clean_v2.csv, SexComment_clean_v2.csv, and cl_v2_report.json (safe for Colab pull under reports/v12_exp/cl_v2_data)",
    )
    ap.add_argument("--out-suffix", default="_clean_v2", help="Output suffix before .csv (default: _clean_v2)")
    ap.add_argument(
        "--relabel-antibias",
        action="store_true",
        help="Soft-relabel unanimous zero-profanity anti-bias rows in train.csv (NEVER on dev.csv!)",
    )
    ap.add_argument("--meta-drop-th", type=float, default=0.34)
    ap.add_argument("--gen-drop-th", type=float, default=0.22)
    ap.add_argument("--pos-conf-th", type=float, default=0.56)
    ap.add_argument("--neg-drop-th", type=float, default=0.78)
    ap.add_argument("--neg-ambig-th", type=float, default=0.45)
    ap.add_argument("--relabel-mean-th", type=float, default=0.12)
    ap.add_argument("--relabel-max-th", type=float, default=0.20)
    ap.add_argument(
        "--prune-dev",
        action="store_true",
        help="Also prune dev.csv (OFF by default per #6 P0-3 so select/cal stay honest and uninflated!)",
    )
    ap.add_argument("--clean-swsr", action="store_true", help="Also denoise MIT SWSR label=0 non-sexist cyberbullying")
    ap.add_argument(
        "--swsr-only",
        action="store_true",
        help="Skip COLD cleaning and only denoise/route MIT SWSR using --swsr-anchors (implies --clean-swsr).",
    )
    ap.add_argument(
        "--swsr-anchors",
        nargs="+",
        default=None,
        help="Optional SWSR-unseen clean anchor(s) (trained with --no-swsr --no-nc-corpora) to avoid SWSR memorization (#17 P0-4)",
    )
    ap.add_argument("--swsr-weights", nargs="*", type=float, default=None, help="Optional weights matching --swsr-anchors")
    ap.add_argument(
        "--prune-swsr-eval",
        action="store_true",
        help="Also prune SWSR select/cal splits (OFF by default per #17 P0-4 so held-out SWSR calibration stays honest!)",
    )
    ap.add_argument("--swsr-dir", default="data/swsr")
    ap.add_argument("--swsr-drop-th", type=float, default=0.88)
    ap.add_argument(
        "--use-calibrated-probs",
        action="store_true",
        help="Use Platt-calibrated probs instead of raw Noisy-OR BCE sigmoid (default: raw logits, immune to Platt intercept shift)",
    )
    ap.add_argument("--report-out", default=None, help="Optional JSON audit report path")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-rows", type=int, default=None, help="Optional cap for fast local dry-run")
    ap.add_argument(
        "--allow-non-stage0",
        action="store_true",
        help="Allow anchors that were trained on COLD (ONLY for diagnostic dry-runs, NEVER for real CL-v2!).",
    )
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.swsr_only:
        args.clean_swsr = True
    if not args.swsr_only and not args.anchors:
        raise ValueError("--anchors is required unless --swsr-only is set")
    if args.swsr_only and not (args.swsr_anchors or args.anchors):
        raise ValueError("--swsr-only requires --swsr-anchors (or --anchors trained with --no-swsr)")

    anchors = []
    weights = np.array([], dtype=np.float64)
    if args.anchors and not args.swsr_only:
        k = len(args.anchors)
        if args.weights and len(args.weights) == k:
            weights = np.asarray(args.weights, dtype=np.float64)
            weights = weights / weights.sum()
        else:
            weights = np.full((k,), 1.0 / k, dtype=np.float64)
        for apath in args.anchors:
            pred = GeminiPredictor(apath, device=args.device)
            if not pred.meta.get("no_nc_corpora", False):
                raise ValueError(
                    f"COMMERCIAL-CLEAN GUARD: anchor {apath} does NOT have no_nc_corpora=True! "
                    "NEVER use CC BY-NC-trained anchors in Yanwai v12."
                )
            if not pred.meta.get("no_cold", False) and not args.allow_non_stage0:
                raise ValueError(
                    f"STAGE-0 GUARD: anchor {apath} was trained WITH COLD (no_cold=False), which causes "
                    "self-confirmation bias on COLD noise! Train Stage-0 anchors with --no-cold --no-nc-corpora "
                    "(or pass --allow-non-stage0 strictly for diagnostic dry-runs)."
                )
            print(
                f"Loaded Stage-0 Clean Anchor: {apath} on {pred.device} "
                f"(no_nc={pred.meta.get('no_nc_corpora')}, no_cold={pred.meta.get('no_cold')})",
                flush=True,
            )
            anchors.append(pred)

    cold_dir = Path(args.cold_dir)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {
        "anchors": list(args.anchors or []),
        "weights": [round(float(w), 4) for w in weights],
        "swsr_anchors": list(args.swsr_anchors or []),
        "out_dir": str(out_dir) if out_dir is not None else None,
        "splits": {},
    }

    if not args.swsr_only:
        for src_name, is_dev in [("train.csv", False), ("dev.csv", True)]:
            src = cold_dir / src_name
            dst = (out_dir if out_dir is not None else cold_dir) / f"{src.stem}{args.out_suffix}.csv"
            if not src.exists():
                raise FileNotFoundError(f"Missing {src}")
            report["splits"][src_name] = clean_cold_split_v2(
                anchors,
                weights,
                src,
                dst,
                is_dev=is_dev,
                keep_dev_unpruned=(not args.prune_dev),
                relabel_antibias=args.relabel_antibias,
                meta_drop_th=args.meta_drop_th,
                gen_drop_th=args.gen_drop_th,
                pos_conf_th=args.pos_conf_th,
                neg_drop_th=args.neg_drop_th,
                neg_ambig_th=args.neg_ambig_th,
                relabel_mean_th=args.relabel_mean_th,
                relabel_max_th=args.relabel_max_th,
                use_raw_logits=(not args.use_calibrated_probs),
                batch_size=args.batch_size,
                max_rows=args.max_rows,
            )

    if args.clean_swsr:
        swsr_dir = Path(args.swsr_dir)
        swsr_out = (out_dir if out_dir is not None else swsr_dir) / f"SexComment{args.out_suffix}.csv"
        sw_paths = args.swsr_anchors or (args.anchors if args.swsr_only else None)
        if sw_paths:
            ks = len(sw_paths)
            w_in = args.swsr_weights if args.swsr_anchors else args.weights
            if w_in and len(w_in) == ks:
                sw_weights = np.asarray(w_in, dtype=np.float64)
                sw_weights = sw_weights / sw_weights.sum()
            else:
                sw_weights = np.full((ks,), 1.0 / ks, dtype=np.float64)
            sw_anchors = []
            for sap in sw_paths:
                spred = GeminiPredictor(sap, device=args.device)
                if not spred.meta.get("no_nc_corpora", False):
                    raise ValueError(f"COMMERCIAL-CLEAN GUARD: --swsr-anchors {sap} does NOT have no_nc_corpora=True!")
                if not spred.meta.get("no_swsr", False) and not args.allow_non_stage0:
                    raise ValueError(
                        f"SWSR-UNSEEN GUARD: --swsr-anchors {sap} was trained WITH SWSR (no_swsr=False), "
                        "which causes in-sample memorization bias (#17 P0-4)! Train with --no-swsr --no-nc-corpora."
                    )
                print(
                    f"Loaded SWSR-Unseen Clean Anchor: {sap} on {spred.device} "
                    f"(no_nc={spred.meta.get('no_nc_corpora')}, no_swsr={spred.meta.get('no_swsr')})",
                    flush=True,
                )
                sw_anchors.append(spred)
        else:
            sw_anchors = anchors
            sw_weights = weights
            if not all(p.meta.get("no_swsr", False) for p in sw_anchors):
                print(
                    "  [WARN] --clean-swsr using --anchors trained WITH SWSR! Pass --swsr-anchors trained with "
                    "--no-swsr --no-nc-corpora to avoid in-sample SWSR memorization (#17 P0-4).",
                    flush=True,
                )
        report["swsr"] = clean_swsr_nonsexist_abuse(
            sw_anchors,
            sw_weights,
            swsr_dir,
            swsr_out,
            prof_anchors=(anchors if (anchors and args.swsr_anchors) else None),
            prof_weights=(weights if (anchors and args.swsr_anchors) else None),
            keep_eval_unpruned=(not args.prune_swsr_eval),
            use_raw_logits=(not args.use_calibrated_probs),
            drop_th=args.swsr_drop_th,
            batch_size=args.batch_size,
            max_rows=args.max_rows,
        )

    report_path = Path(args.report_out) if args.report_out else ((out_dir / "cl_v2_report.json") if out_dir is not None else None)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote CL-v2 audit report -> {report_path}", flush=True)

    print("CONFIDENT_COLD_CLEAN_V2_OK", flush=True)


if __name__ == "__main__":
    main()
