"""End-to-end multi-source, multi-task fine-tuning for GeminiToneNet (hfl/chinese-macbert-base).

Zero regex post-processing layers: trains the full 12-layer encoder and coupled
multi-task heads jointly on 7 natural Chinese corpora + a strictly non-overlapping
contrastive curriculum, with held-out natural calibration and model selection.
"""

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

from .data import LABELS, Row, ciron, digest, norm, split_data, topic_data
from .encoder_trial import dataset as ccac_dataset
from .event_synth import build_event_rows
from .gemini_contrastive import build_contrastive_rows
from .gemini_synth import build_v3_contrastive_rows
from .yanwai_v2_synth import build_yanwai_v2_rows
from .yanwai_v5_synth import SURFACE_HOSTILE_SUBTYPES, build_yanwai_v5_rows
from .yanwai_v6_synth import SURFACE_HOSTILE_SUBTYPES_V6, build_yanwai_v6_rows
from .yanwai_v7_synth import build_yanwai_v7_rows
from .yanwai_v8_synth import SURFACE_HOSTILE_SUBTYPES_V8, build_yanwai_v8_event_rows, build_yanwai_v8_rows
from .yanwai_v9_synth import SURFACE_HOSTILE_SUBTYPES_V9, build_yanwai_v9_event_rows, build_yanwai_v9_rows
from .yanwai_v10_synth import SURFACE_HOSTILE_SUBTYPES_V10, build_yanwai_v10_event_rows, build_yanwai_v10_rows
from .yanwai_v11_synth import SURFACE_HOSTILE_SUBTYPES_V11, build_yanwai_v11_event_rows, build_yanwai_v11_rows
from .yanwai_v12_synth import (
    SURFACE_HOSTILE_SUBTYPES_V12,
    V12_FOCUS_SUBTYPES,
    build_yanwai_v12_event_rows,
    build_yanwai_v12_rows,
)
from .glyph import build_vocab_glyph_tables
from .glyph_aug import ChineseGlyphAugmenter, collect_commercial_clean_common_chars
from .glyph_aug_v12 import build_v12_cloak_views
from .homophone_aug import MandarinHomophoneAugmenter
from .phonetic import (
    FINAL_TO_ID,
    INITIAL_TO_ID,
    build_gpu_homophone_table,
    build_vocab_phonetic_tables,
)

# Optional v12/v13 loss, TAKD & honest calibration helpers from scripts/v12_arch/losses_kd_v13.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from scripts.v12_arch.losses_kd_v13 import (
    calibrate_host_and_surf_v13,
    compute_teacher_agreement_weights,
    ctx_flip_margin_loss,
    fit_platt_regularized,
    multiteacher_kd_v13_loss,
    rdrop_multitask_loss,
    surf_ctx_invariance_loss,
    unstarved_noisy_or_loss,
)

SURFACE_HOSTILE_SUBTYPES_V7 = SURFACE_HOSTILE_SUBTYPES_V6 | {"v7_ind_surf_pos"}
from .chat_window import (
    MODE_CHAT_TOKEN,
    V16_CHAT_TOKENS,
    V16_SEED_WORDS,
    build_vocab_v16_role_table,
)
from .gemini_model import (
    MAX_LEN,
    MODE_EVENT_TOKEN,
    SPECIAL_EMOJI_TOKENS,
    SPECIAL_TOKENS_V3,
    SPECIAL_TOKENS_V16,
    V17_CURLY_QUOTE_TOKENS,
    GeminiPredictor,
    GeminiToneNet,
    build_vocab_v17_quote_table,
    collate_packed,
    pack_batch_inputs,
)
from .metrics import binary_metrics, emotion_metrics
from .phrase_train import comments, pools
from .revision_train import weibo
from .train import buckets, write

EMOJI_SEED_WORDS = {
    "[EMO_IRONIC_SMILE]": ["冷", "笑", "讽"],
    "[EMO_WARM_SMILE]": ["开", "心", "笑"],
    "[EMO_DOGE]": ["调", "侃", "反"],
    "[EMO_ROLL_EYE]": ["无", "语", "烦"],
    "[EMO_CELEBRATE]": ["庆", "祝", "喜"],
    "[EMO_ANGRY]": ["生", "气", "怒"],
    "[EMO_DISGUST]": ["恶", "心", "吐"],
    "[EMO_SAD]": ["难", "过", "哭"],
    "[EMO_FEAR]": ["害", "怕", "惊"],
    "[EMO_SURPRISE]": ["惊", "讶", "奇"],
    "[MODE_EVENT]": ["事", "件", "背", "景"],
    **{k: list(v) for k, v in V16_SEED_WORDS.items()},
    "“": ['"'],
    "”": ['"'],
    "‘": ["'"],
    "’": ["'"],
}


def init_special_emoji_embeddings(net: GeminiToneNet, tok: BertTokenizerFast):
    emb = net.bert.get_input_embeddings().weight.data
    with torch.no_grad():
        for sp_tok, chars in EMOJI_SEED_WORDS.items():
            sp_id = tok.convert_tokens_to_ids(sp_tok)
            if sp_id is None or sp_id == tok.unk_token_id or sp_id >= emb.shape[0]:
                continue
            seed_ids = [tok.convert_tokens_to_ids(c) for c in chars]
            seed_ids = [i for i in seed_ids if i is not None and i != tok.unk_token_id]
            if seed_ids:
                emb[sp_id] = emb[seed_ids].mean(dim=0)


def load_warm_weights(net: GeminiToneNet, src_sd: dict, tok: BertTokenizerFast):
    """Load compatible weights from a v1/v2/v3 checkpoint, expanding vocab/heads when upgrading to v3."""
    dst_sd = net.state_dict()
    new_sd = {}
    v14_optional_prefixes = ("py_surf_logit_gate", "sarc_to_host_", "sal_")
    v15_optional_prefixes = ("loop_readout_", "uploop_")
    v16_optional_prefixes = ("vocab_v16_role", "v16_spk_")
    v17_optional_prefixes = ("vocab_v17_quote", "v17_quote_")
    v18_optional_prefixes = ("v18_quote_py_", "py_seq_encoder.conv5_")
    need_uploop_ln_sync = False
    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            if getattr(net, "is_v14", False) and k.startswith(v14_optional_prefixes):
                new_sd[k] = dst_t
                continue
            if getattr(net, "is_v15", False) and k.startswith(v15_optional_prefixes):
                new_sd[k] = dst_t
                if k == "uploop_l1_attn_ln2.weight":
                    need_uploop_ln_sync = True
                continue
            if getattr(net, "is_v16", False) and k.startswith(v16_optional_prefixes):
                new_sd[k] = dst_t
                continue
            if getattr(net, "is_v17", False) and k.startswith(v17_optional_prefixes):
                new_sd[k] = dst_t
                continue
            if getattr(net, "is_v18", False) and k.startswith(v18_optional_prefixes):
                new_sd[k] = dst_t
                continue
            raise KeyError(f"Missing parameter in init checkpoint: {k}")
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            new_sd[k] = src_t
        elif k == "bert.embeddings.word_embeddings.weight" and src_t.shape[1] == dst_t.shape[1] and src_t.shape[0] < dst_t.shape[0]:
            w = dst_t.clone()
            w[: src_t.shape[0]] = src_t
            new_sd[k] = w
            print(f"  Expanded token embeddings: {src_t.shape[0]} -> {dst_t.shape[0]}", flush=True)
        elif k.startswith("vocab_") and src_t.ndim == 1 and dst_t.ndim == 1 and src_t.shape[0] < dst_t.shape[0]:
            w = dst_t.clone()
            w[: src_t.shape[0]] = src_t.to(dtype=dst_t.dtype)
            new_sd[k] = w
        elif k in ("sarc_head.weight", "sarc_head.bias") and src_t.shape[0] == 2 and dst_t.shape[0] == 3:
            w = dst_t.clone()
            w[:2] = src_t
            w[2] = src_t[1]  # seed event sarcasm head from contextual sarcasm head
            new_sd[k] = w
            print(f"  Expanded {k}: 2 -> 3 (event head seeded from contextual)", flush=True)
        elif k in ("host_head.weight", "host_head.bias") and src_t.shape[0] == 1 and dst_t.shape[0] == 2:
            w = dst_t.clone()
            w[0] = src_t[0]
            w[1] = src_t[0]  # seed event hostility head from general hostility head
            new_sd[k] = w
            print(f"  Expanded {k}: 1 -> 2 (event head seeded from general)", flush=True)
        else:
            raise ValueError(f"Incompatible shape for {k}: src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}")
    net.load_state_dict(new_sd, strict=True)
    if need_uploop_ln_sync and hasattr(net, "sync_uploop_layernorms"):
        net.sync_uploop_layernorms()
        print("  [v15 UpLoop] Seeded r=2 per-step LayerNorms from warm-start layer.{1,2}", flush=True)
    # Seed newly added special token embeddings ([MODE_EVENT] + v16 chat tokens) cleanly if vocab grew
    old_v = int(src_sd["bert.embeddings.word_embeddings.weight"].shape[0])
    new_v = int(dst_sd["bert.embeddings.word_embeddings.weight"].shape[0])
    if old_v < new_v:
        emb = net.bert.get_input_embeddings().weight.data
        with torch.no_grad():
            for sp_tok, chars in EMOJI_SEED_WORDS.items():
                sp_id = tok.convert_tokens_to_ids(sp_tok)
                if sp_id is None or sp_id == tok.unk_token_id or sp_id < old_v or sp_id >= new_v:
                    continue
                seeds = [tok.convert_tokens_to_ids(c) for c in chars]
                seeds = [i for i in seeds if i is not None and i != tok.unk_token_id and i < old_v]
                if seeds:
                    emb[sp_id] = emb[seeds].mean(dim=0)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def loss(x):
        t = float(np.exp(x[0]))
        scaled = logits / t
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[np.arange(len(y)), y]))

    res = minimize(loss, np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.3, 5.0))


def fit_platt(logits: np.ndarray, y: np.ndarray):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    def loss(ab):
        a, b = ab
        s = a * z + b
        nll = np.mean(np.logaddexp(0.0, s) - y * s)
        reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        p = expit(s)
        da = np.mean((p - y) * z) + 2e-3 * (a - 1.0)
        db = np.mean(p - y) + 2e-3 * b
        return float(nll + reg), np.array([da, db], dtype=np.float64)

    res = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.05, 8.0), (-8.0, 8.0)])
    return [float(res.x[0]), float(res.x[1])]


def threshold_for_fpr(probs: np.ndarray, y: np.ndarray, fpr_target: float) -> float:
    neg = np.sort(probs[y == 0])
    if len(neg) == 0:
        return 0.5
    # Choose threshold so at most fpr_target fraction of negatives are >= threshold
    k = int(math.floor(fpr_target * len(neg)))
    if k <= 0:
        return float(min(0.99, neg[-1] + 1e-4))
    idx = max(0, len(neg) - k)
    return float(np.clip(neg[idx], 0.05, 0.98))


def max_margin_threshold(probs: np.ndarray, y: np.ndarray, fpr_target: float, min_floor: float = 0.25) -> float:
    """For high-separation heads (e.g. event), place cutoff in the max-margin valley instead of collapsing to 0.05."""
    th_fpr = threshold_for_fpr(probs, y, fpr_target)
    pos = np.sort(probs[y == 1])
    neg = np.sort(probs[y == 0])
    if len(pos) > 0 and len(neg) > 0:
        neg_hi = float(np.quantile(neg, min(0.99, 1.0 - fpr_target)))
        pos_lo = float(np.quantile(pos, max(0.02, fpr_target)))
        if pos_lo > neg_hi:
            mid = 0.5 * (neg_hi + pos_lo)
            return float(np.clip(max(th_fpr, mid), min_floor, 0.90))
    return float(np.clip(th_fpr, min_floor, 0.90))


def calibrate_fixed_fpr_max_recall(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    max_fpr: float = 0.055,
    min_floor: float = 0.32,
    max_ceil: float = 0.85,
    clean_neg_probs=None,
    min_con_gap: float = 0.08,
):
    """Yanwai v18 Dev-Only Fixed-FPR Max-Recall Calibration Guard (100% zero-leakage).

    Sweeps `[min_floor, max_ceil]` at step `0.005`, enforcing `dev_fpr <= max_fpr`
    (and `clean_neg_fpr <= 0.5 * max_fpr` when clean everyday benign dev probabilities
    are supplied), then selects the threshold maximizing internal-dev recall (breaking
    recall ties by highest F1, lowest FPR, and largest safety margin). Returns
    strictly monotonic `{conservative, balanced, sensitive}` thresholds plus a full
    diagnostic dictionary.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    yb = (np.asarray(y, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
    min_floor = float(min_floor)
    max_ceil = float(max(min_floor + 0.02, max_ceil))
    max_fpr = float(max(1e-4, max_fpr))
    min_con_gap = float(max(0.05, min_con_gap))

    cn = None
    if clean_neg_probs is not None:
        cn_arr = np.asarray(clean_neg_probs, dtype=np.float64).reshape(-1)
        if len(cn_arr) > 0:
            cn = cn_arr

    neg = np.sort(p[yb == 0])
    pos = np.sort(p[yb == 1])
    if len(neg) == 0 or len(pos) == 0:
        bal = float(np.clip(0.5 * (min_floor + max_ceil), min_floor, max_ceil))
        con = float(np.clip(bal + min_con_gap, min(0.95, bal + 0.05), 0.96))
        sen = float(np.clip(bal - 0.12, 0.10, max(0.12, bal - 0.04)))
        return (
            {"conservative": con, "balanced": bal, "sensitive": sen},
            {
                "mode": "degenerate_dev",
                "n_dev_pos": int(len(pos)),
                "n_dev_neg": int(len(neg)),
                "max_fpr": round(max_fpr, 4),
                "balanced": round(bal, 4),
            },
        )

    n_steps = max(10, int(round((max_ceil - min_floor) / 0.005)) + 1)
    grid = np.linspace(min_floor, max_ceil, n_steps)
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    cn_cap = 0.5 * max_fpr

    feasible = []
    all_pts = []
    for t_raw in grid:
        t = float(t_raw)
        pred = p >= t
        tp = float(np.sum(pred & (yb == 1)))
        fp = float(np.sum(pred & (yb == 0)))
        rec = tp / n_pos
        fpr = fp / n_neg
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + (n_pos - tp))
        cn_fpr = float(np.mean(cn >= t)) if cn is not None else 0.0
        pt = {"t": t, "rec": rec, "fpr": fpr, "f1": f1, "cn_fpr": cn_fpr}
        all_pts.append(pt)
        if fpr <= max_fpr + 1e-9 and (cn is None or cn_fpr <= cn_cap + 1e-9):
            feasible.append(pt)

    if feasible:
        # Maximize recall under fixed FPR ceiling; tie-break by F1, lowest FPR, then largest safety margin t
        best = max(
            feasible,
            key=lambda x: (round(x["rec"], 6), round(x["f1"], 6), -round(x["fpr"], 6), x["t"]),
        )
        mode = "fixed_fpr_max_recall"
    else:
        # Fallback: minimum combined excess above FPR budgets inside [min_floor, max_ceil], maximizing recall/F1
        def _excess(x):
            ex_dev = max(0.0, x["fpr"] - max_fpr)
            ex_cn = max(0.0, x["cn_fpr"] - cn_cap) if cn is not None else 0.0
            return ex_dev + ex_cn

        min_ex = min(_excess(x) for x in all_pts)
        near_min = [x for x in all_pts if _excess(x) <= min_ex + 0.005]
        best = max(near_min, key=lambda x: (round(x["rec"], 6), round(x["f1"], 6), -x["fpr"], x["t"]))
        mode = "min_fpr_fallback"

    t_bal = float(np.clip(best["t"], min_floor, max_ceil))
    t_con_q = float(np.quantile(neg, min(0.995, 1.0 - max(0.003, 0.40 * max_fpr))))
    if cn is not None:
        t_con_q = max(t_con_q, float(np.quantile(cn, min(0.998, 1.0 - max(0.002, 0.25 * max_fpr)))))
    t_con = float(np.clip(max(t_bal + min_con_gap, t_con_q), min(0.95, t_bal + 0.05), 0.96))
    t_sen_q = float(np.quantile(neg, max(0.50, 1.0 - min(0.25, 2.2 * max_fpr))))
    t_sen = float(np.clip(min(t_bal - 0.10, max(0.14, t_sen_q)), 0.10, max(0.12, t_bal - 0.04)))

    diag = {
        "mode": mode,
        "n_dev_pos": int(len(pos)),
        "n_dev_neg": int(len(neg)),
        "n_clean_neg": int(len(cn)) if cn is not None else 0,
        "max_fpr": round(max_fpr, 4),
        "bounds": [round(min_floor, 4), round(max_ceil, 4)],
        "balanced": round(t_bal, 4),
        "conservative": round(t_con, 4),
        "sensitive": round(t_sen, 4),
        "dev_recall": round(float(best["rec"]), 4),
        "dev_fpr": round(float(best["fpr"]), 4),
        "dev_f1": round(float(best["f1"]), 4),
        "clean_neg_fpr": round(float(best["cn_fpr"]), 4) if cn is not None else None,
    }
    return {"conservative": t_con, "balanced": t_bal, "sensitive": t_sen}, diag


def _calibrate_joint_or_fixed_fpr(
    p_sf: np.ndarray,
    p_ho: np.ndarray,
    y_any: np.ndarray,
    *,
    max_fpr: float,
    surf_bounds=(0.42, 0.86),
    host_bounds=(0.35, 0.76),
    clean_neg_p_sf=None,
    clean_neg_p_ho=None,
    extra_neg_p_sf=None,
    extra_neg_p_ho=None,
):
    """Joint-OR Fixed-FPR Max-Recall calibration for `(surface_hostile, implied_hostility)`.

    Starts from per-head `calibrate_fixed_fpr_max_recall` at `0.55 * max_fpr`, then verifies
    that the combined OR decision `(p_sf >= th_sf) | (p_ho >= th_ho)` satisfies `<= max_fpr`
    on both internal dev negatives and optional `extra_neg` (e.g. COLD-dev) negatives, plus
    `<= 0.5 * max_fpr` on clean everyday benign negatives.
    """
    ps = np.asarray(p_sf, dtype=np.float64).reshape(-1)
    ph = np.asarray(p_ho, dtype=np.float64).reshape(-1)
    yb = (np.asarray(y_any, dtype=np.float64).reshape(-1) > 0.5).astype(np.int64)
    head_cap = max(0.005, 0.55 * float(max_fpr))

    th_sf, diag_sf = calibrate_fixed_fpr_max_recall(
        ps,
        yb,
        max_fpr=head_cap,
        min_floor=surf_bounds[0],
        max_ceil=surf_bounds[1],
        clean_neg_probs=clean_neg_p_sf,
        min_con_gap=0.10,
    )
    th_ho, diag_ho = calibrate_fixed_fpr_max_recall(
        ph,
        yb,
        max_fpr=head_cap,
        min_floor=host_bounds[0],
        max_ceil=host_bounds[1],
        clean_neg_probs=clean_neg_p_ho,
        min_con_gap=0.10,
    )

    s_bal = float(th_sf["balanced"])
    h_bal = float(th_ho["balanced"])
    neg_m = yb == 0
    pos_m = yb == 1

    def _joint_fprs(st, ht):
        dev_f = float(((ps[neg_m] >= st) | (ph[neg_m] >= ht)).mean()) if neg_m.any() else 0.0
        ex_f = (
            float(((extra_neg_p_sf >= st) | (extra_neg_p_ho >= ht)).mean())
            if (extra_neg_p_sf is not None and extra_neg_p_ho is not None and len(extra_neg_p_sf) > 0)
            else 0.0
        )
        cn_f = (
            float(((clean_neg_p_sf >= st) | (clean_neg_p_ho >= ht)).mean())
            if (clean_neg_p_sf is not None and clean_neg_p_ho is not None and len(clean_neg_p_sf) > 0)
            else 0.0
        )
        return dev_f, ex_f, cn_f

    # Enforce joint-OR ceiling greedily on whichever head drives higher negative FPR
    for _ in range(160):
        dev_f, ex_f, cn_f = _joint_fprs(s_bal, h_bal)
        if dev_f <= max_fpr + 1e-9 and ex_f <= max_fpr + 1e-9 and cn_f <= 0.5 * max_fpr + 1e-9:
            break
        # Pick driver head on the currently violated negative set
        if ex_f > max_fpr + 1e-9 and extra_neg_p_sf is not None and len(extra_neg_p_sf) > 0:
            sf_d = float((extra_neg_p_sf >= s_bal).mean())
            ho_d = float((extra_neg_p_ho >= h_bal).mean())
        elif cn_f > 0.5 * max_fpr + 1e-9 and clean_neg_p_sf is not None and len(clean_neg_p_sf) > 0:
            sf_d = float((clean_neg_p_sf >= s_bal).mean())
            ho_d = float((clean_neg_p_ho >= h_bal).mean())
        else:
            sf_d = float((ps[neg_m] >= s_bal).mean()) if neg_m.any() else 0.0
            ho_d = float((ph[neg_m] >= h_bal).mean()) if neg_m.any() else 0.0
        if sf_d >= ho_d and s_bal < surf_bounds[1]:
            s_bal = min(float(surf_bounds[1]), s_bal + 0.005)
        elif h_bal < host_bounds[1]:
            h_bal = min(float(host_bounds[1]), h_bal + 0.005)
        elif s_bal < surf_bounds[1]:
            s_bal = min(float(surf_bounds[1]), s_bal + 0.005)
        else:
            break

    th_sf["balanced"] = float(s_bal)
    th_sf["conservative"] = float(np.clip(max(th_sf["conservative"], s_bal + 0.10), min(0.95, s_bal + 0.06), 0.96))
    th_sf["sensitive"] = float(np.clip(min(th_sf["sensitive"], s_bal - 0.10), 0.12, max(0.14, s_bal - 0.04)))
    th_ho["balanced"] = float(h_bal)
    th_ho["conservative"] = float(np.clip(max(th_ho["conservative"], h_bal + 0.10), min(0.95, h_bal + 0.06), 0.96))
    th_ho["sensitive"] = float(np.clip(min(th_ho["sensitive"], h_bal - 0.10), 0.12, max(0.14, h_bal - 0.04)))

    dev_f, ex_f, cn_f = _joint_fprs(s_bal, h_bal)
    dev_rec = float(((ps[pos_m] >= s_bal) | (ph[pos_m] >= h_bal)).mean()) if pos_m.any() else 0.0
    diag = {
        "max_fpr": round(float(max_fpr), 4),
        "joint_or_dev_recall": round(dev_rec, 4),
        "joint_or_dev_fpr": round(dev_f, 4),
        "joint_or_extra_neg_fpr": round(ex_f, 4) if (extra_neg_p_sf is not None and len(extra_neg_p_sf) > 0) else None,
        "joint_or_clean_neg_fpr": round(cn_f, 4) if (clean_neg_p_sf is not None and len(clean_neg_p_sf) > 0) else None,
        "surf": diag_sf,
        "host": diag_ho,
        "final_th_surf_bal": round(s_bal, 4),
        "final_th_host_bal": round(h_bal, 4),
    }
    return th_sf, th_ho, diag


def build_fuzzy_gpu_homophone_table(
    base_tbl: np.ndarray,
    base_cnt: np.ndarray,
    init_ids: np.ndarray,
    final_ids: np.ndarray,
    max_cands: int = 16,
):
    """Yanwai v18: Extend exact GPU homophone table with Mandarin fuzzy phonology peers.

    Adds deterministic common-Hanzi peers across canonical Mandarin fuzzy pairs:
      - Initials: z<->zh, c<->ch, s<->sh, n<->l
      - Finals:   an<->ang, en<->eng, in<->ing, ian<->iang, uan<->uang

    Strictly restricts both sources and targets to already-eligible common non-stop
    Hanzi (`base_cnt > 0`) while reserving >= ~69% of slots for exact homophones and
    up to `min(5, max_cands // 3)` slots for fuzzy peers. Zero edits to `phonetic.py`.
    """
    base_tbl = np.asarray(base_tbl, dtype=np.int64)
    base_cnt = np.asarray(base_cnt, dtype=np.int64)
    init_arr = np.asarray(init_ids, dtype=np.int64)
    final_arr = np.asarray(final_ids, dtype=np.int64)

    vocab_size = int(base_tbl.shape[0])
    width = int(max(max_cands, base_tbl.shape[1]))
    out_tbl = np.zeros((vocab_size, width), dtype=np.int64)
    out_tbl[:, : base_tbl.shape[1]] = base_tbl
    out_cnt = base_cnt.copy()

    f_init = {}
    for a, b in (("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l")):
        ia, ib = INITIAL_TO_ID[a], INITIAL_TO_ID[b]
        f_init[ia] = ib
        f_init[ib] = ia

    f_fin = {}
    for a, b in (("an", "ang"), ("en", "eng"), ("in", "ing"), ("ian", "iang"), ("uan", "uang")):
        fa, fb = FINAL_TO_ID[a], FINAL_TO_ID[b]
        f_fin[fa] = fb
        f_fin[fb] = fa

    # Group eligible common Hanzi tokens by canonical (init_id, final_id)
    by_if = defaultdict(list)
    n_lim = min(vocab_size, len(init_arr), len(final_arr))
    for tid in range(n_lim):
        if base_cnt[tid] > 0:
            i_id = int(init_arr[tid])
            f_id = int(final_arr[tid])
            if i_id > 0 or f_id > 0:
                by_if[(i_id, f_id)].append(tid)

    max_fuzzy = max(1, min(5, width // 3))
    exact_keep_cap = max(1, width - max_fuzzy)

    for tid in range(n_lim):
        cur_c = int(base_cnt[tid])
        if cur_c <= 0:
            continue
        i_id = int(init_arr[tid])
        f_id = int(final_arr[tid])
        fi = f_init.get(i_id)
        ff = f_fin.get(f_id)
        if fi is None and ff is None:
            continue

        fuzzy_pool = []
        if fi is not None:
            fuzzy_pool.extend(by_if.get((fi, f_id), ()))
        if ff is not None:
            fuzzy_pool.extend(by_if.get((i_id, ff), ()))
        if not fuzzy_pool:
            continue

        exact_cands = [int(x) for x in base_tbl[tid, :cur_c].tolist() if int(x) > 0 and int(x) != tid]
        # Keep exact homophones primary; reserve up to max_fuzzy slots for distinct fuzzy peers
        kept_exact = exact_cands[:exact_keep_cap]
        seen = set(kept_exact)
        seen.add(tid)
        added_fuzzy = []
        # Deterministic strided pick across fuzzy_pool for good token diversity
        step = max(1, len(fuzzy_pool) // max(1, max_fuzzy))
        for off_idx in range(len(fuzzy_pool)):
            cand = int(fuzzy_pool[(off_idx * step) % len(fuzzy_pool)])
            if cand not in seen:
                seen.add(cand)
                added_fuzzy.append(cand)
                if len(added_fuzzy) >= max_fuzzy:
                    break
        if not added_fuzzy:
            continue
        # If fuzzy peers used fewer than max_fuzzy slots, backfill remaining exact homophones
        merged = kept_exact + added_fuzzy
        if len(merged) < width and len(exact_cands) > len(kept_exact):
            for ex in exact_cands[len(kept_exact) :]:
                if ex not in seen:
                    seen.add(ex)
                    merged.append(ex)
                    if len(merged) >= width:
                        break
        merged = merged[:width]
        out_tbl[tid, :] = 0
        out_tbl[tid, : len(merged)] = merged
        out_cnt[tid] = len(merged)

    return out_tbl, out_cnt


def roc_auc_fast(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # handle ties cleanly
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_ranks = ranks[y == 1].sum()
    return float((pos_ranks - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


@torch.inference_mode()
def eval_logits(net: GeminiToneNet, packed, device, batch_size: int = 128, return_hints: bool = False):
    net.eval()
    n = len(packed)
    emo = np.empty((n, 7), dtype=np.float64)
    sarc = np.empty((n, net.num_sarc_heads), dtype=np.float64)
    host = np.empty((n, net.num_host_heads), dtype=np.float64)
    surf = np.empty((n,), dtype=np.float64) if net.has_surface_head else None
    hints = None
    order = np.argsort([len(x[0]) for x in packed])
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        bt = collate_packed([packed[i] for i in idx], device)
        out = net(*bt, return_aux=True) if (return_hints and getattr(net, "use_v13_hint", False)) else net(*bt)
        if net.has_surface_head:
            el, sl, hl, fl = out[:4]
            surf[idx] = fl.cpu().float().numpy()
        else:
            el, sl, hl = out[:3]
        emo[idx] = el.cpu().float().numpy()
        sarc[idx] = sl.cpu().float().numpy()
        hn = hl.cpu().float().numpy()
        host[idx] = hn[:, None] if hn.ndim == 1 else hn
        if return_hints:
            lh = getattr(net, "last_hint", None)
            if lh is not None:
                lh_np = lh.detach().cpu().float().numpy()
                if hints is None:
                    hints = np.empty((n, lh_np.shape[-1]), dtype=np.float32)
                hints[idx] = lh_np
    if return_hints:
        return emo, sarc, host, surf, hints
    return emo, sarc, host, surf


_V17_QUOTE_CHAR_SET = frozenset({'"', "'", "“", "”", "‘", "’", "「", "」", "『", "』", "《", "》", "【", "】"})


def load_v17_pack(jsonl_paths, *, default_source_prefix: str = "v17_"):
    """Load certified Yanwai v17/v18 blindspot + Tier-A commercial-clean JSONL pack(s).

    Supports flexible field aliases (`reply`/`text`, `context`/`previous`, `mode`/`domain`,
    `surface_hostile`/`is_surface`, `implied_hostility`/`hostility`, `sample_weight`/`row_w`),
    validates commercial-clean provenance, preserves both `v17_*` and `v18_*` source tags
    without double-prefixing, and extracts independent surface/implied labels,
    clean_anchor_text pairs, quote-counter py_aux masks, and same-reply pair_id flips.
    """
    from scripts.v13_frontier.data_schema import validate_provenance

    if isinstance(jsonl_paths, (str, Path)):
        paths = [Path(jsonl_paths)]
    else:
        paths = [Path(p) for p in jsonl_paths]

    default_pfx = str(default_source_prefix or "v17_")
    if not default_pfx.endswith("_"):
        default_pfx += "_"

    rows = []
    surf_map = {}
    impl_map = {}
    row_w_map = {}
    is_event_uids = set()
    clean_anchor_map = {}
    quote_counter_neg_uids = set()
    by_pair = defaultdict(list)
    source_counts = Counter()

    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                raw = raw.strip()
                if not raw:
                    continue
                d = json.loads(raw)
                lic = str(d.get("license", "Apache-2.0") or "Apache-2.0")
                prov = str(d.get("provenance", "") or "")
                err = validate_provenance(lic, prov)
                if err:
                    raise ValueError(f"Disallowed provenance in {default_pfx}pack {p}:{line_no}: {err}")

                reply = str(d.get("reply") if d.get("reply") is not None else (d.get("text") or "")).strip()
                if not reply:
                    continue
                ctx = str(d.get("context") if d.get("context") is not None else (d.get("previous") or "")).strip()
                mode = str(d.get("mode") if d.get("mode") is not None else (d.get("domain") or "")).strip().lower()
                if mode == "chat" and ctx and not ctx.startswith(MODE_CHAT_TOKEN):
                    ctx = f"{MODE_CHAT_TOKEN} {ctx}"
                src_raw = str(d.get("source") or f"{default_pfx}pack").strip()
                src = src_raw if src_raw.startswith(("v17_", "v18_")) else f"{default_pfx}{src_raw}"
                uid = str(d.get("uid") or "").strip()
                if not uid:
                    uid = f"{default_pfx}{hashlib.sha1(f'{p.name}:{line_no}:{src}:{ctx}:{reply}'.encode('utf-8')).hexdigest()[:16]}"
                grp = str(d.get("group") or uid).strip()
                subtype = str(d.get("subtype") or src).strip()
                earlier = tuple(str(x).strip() for x in (d.get("earlier") or []) if str(x).strip())

                emo = int(d.get("emotion", -1)) if d.get("emotion") is not None else -1
                sarc = int(d.get("sarcasm", -1)) if d.get("sarcasm") is not None else -1
                sf_raw = d.get("surface_hostile") if "surface_hostile" in d else d.get("is_surface", -1)
                im_raw = d.get("implied_hostility") if "implied_hostility" in d else d.get("hostility", -1)
                sf_v = int(sf_raw) if sf_raw is not None else -1
                im_v = int(im_raw) if im_raw is not None else -1
                any_h = 1 if (sf_v == 1 or im_v == 1) else (0 if (sf_v == 0 and im_v == 0) else im_v)
                sw_raw = d.get("sample_weight") if "sample_weight" in d else d.get("row_w", 1.0)
                sw = float(sw_raw) if sw_raw is not None else 1.0

                is_ev = (mode == "event") or ctx.startswith(MODE_EVENT_TOKEN) or src.endswith("_event")
                if is_ev:
                    is_event_uids.add(uid)

                row = Row(
                    previous=ctx,
                    reply=reply,
                    emotion=emo,
                    sarcasm=sarc,
                    hostility=any_h,
                    source=src,
                    group=grp,
                    uid=uid,
                    subtype=subtype,
                    earlier=earlier,
                )
                idx = len(rows)
                rows.append(row)
                surf_map[uid] = sf_v
                impl_map[uid] = im_v
                row_w_map[uid] = sw
                source_counts[src] += 1

                anchor = str(d.get("clean_anchor_text") or "").strip()
                if anchor and norm(anchor) != norm(reply):
                    clean_anchor_map[uid] = anchor

                # Mask pure-phonetic py_aux on quoted counter-speech negatives so py_seq_encoder stays sharp on slurs
                # while BERT + v17_quote_proj handle quote-condemnation framing without gradient tug-of-war.
                if sf_v == 0 and (
                    ("quote" in src.lower() or "quote" in subtype.lower() or "counter" in subtype.lower())
                    and any(ch in _V17_QUOTE_CHAR_SET for ch in reply)
                ):
                    quote_counter_neg_uids.add(uid)

                pid = str(d.get("pair_id") or "").strip()
                if pid:
                    by_pair[pid].append(idx)

    ctx_flip_pairs = []
    for pid, idxs in by_pair.items():
        if len(idxs) != 2:
            continue
        r0, r1 = rows[idxs[0]], rows[idxs[1]]
        if not (r0.previous.strip() and r1.previous.strip()):
            continue
        if norm(r0.reply) != norm(r1.reply):
            continue
        if {r0.hostility, r1.hostility} == {0, 1}:
            pos_i = idxs[0] if r0.hostility == 1 else idxs[1]
            neg_i = idxs[1] if r0.hostility == 1 else idxs[0]
            ctx_flip_pairs.append((pos_i, neg_i))
        elif {r0.sarcasm, r1.sarcasm} == {0, 1}:
            pos_i = idxs[0] if r0.sarcasm == 1 else idxs[1]
            neg_i = idxs[1] if r0.sarcasm == 1 else idxs[0]
            ctx_flip_pairs.append((pos_i, neg_i))

    return rows, {
        "n_rows": len(rows),
        "surf_map": surf_map,
        "impl_map": impl_map,
        "row_w_map": row_w_map,
        "is_event_uids": is_event_uids,
        "clean_anchor_map": clean_anchor_map,
        "quote_counter_neg_uids": quote_counter_neg_uids,
        "ctx_flip_pairs": ctx_flip_pairs,
        "source_counts": dict(source_counts),
    }


def load_v17_teacher_soft(jsonl_path, v17_rows, train_y_slice, *, split_host_ctx: bool = True, is_event_uids=None):
    """Load gold-guarded v17 teacher soft probabilities aligned by `uid` (or `row_idx`) to `v17_rows`.

    Defense-in-depth gold-consistency guard: on any head with an explicit gold label `y in {0, 1}`,
    if `abs(teacher_prob - y) >= 0.50` (teacher disagrees with surgical contrastive gold), that head's
    soft KD is automatically masked out (`valid=False`) so teachers never override gold contrastive labels.
    """
    n = len(v17_rows)
    uid_to_idx = {r.uid: i for i, r in enumerate(v17_rows)}
    ev_uids = set(is_event_uids or ())

    out = {
        "sarc_p": np.zeros((n,), dtype=np.float32),
        "sarc_m": np.zeros((n,), dtype=np.bool_),
        "surf_p": np.zeros((n,), dtype=np.float32),
        "surf_m": np.zeros((n,), dtype=np.bool_),
        "impl_p": np.zeros((n,), dtype=np.float32),
        "impl_m": np.zeros((n,), dtype=np.bool_),
        "emo_p": np.zeros((n, len(LABELS)), dtype=np.float32),
        "emo_m": np.zeros((n,), dtype=np.bool_),
        "tw": np.ones((n,), dtype=np.float32),
    }
    stats = {
        "matched_rows": 0,
        "kept_sarc": 0,
        "kept_surf": 0,
        "kept_impl": 0,
        "kept_emo": 0,
        "guarded_sarc": 0,
        "guarded_surf": 0,
        "guarded_impl": 0,
    }

    def _pick(d, keys):
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return None

    with open(jsonl_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            d = json.loads(raw)
            uid = str(d.get("uid") or "").strip()
            idx = uid_to_idx.get(uid)
            if idx is None and d.get("row_idx") is not None:
                ri = int(d["row_idx"])
                if 0 <= ri < n:
                    idx = ri
            if idx is None:
                continue
            tw = float(d.get("teacher_weight", 1.0) if d.get("teacher_weight") is not None else 1.0)
            if tw <= 0.0:
                continue
            stats["matched_rows"] += 1
            out["tw"][idx] = tw
            r = v17_rows[idx]
            has_prev = bool(r.previous.strip())
            is_ev = (r.uid in ev_uids) or r.source.endswith("_event")

            sp = _pick(d, ("teacher_sarc_prob", "sarc_prob", "sarcasm_prob"))
            if sp is not None and bool(d.get("sarc_valid", True)):
                p = float(np.clip(float(sp), 1e-4, 1.0 - 1e-4))
                s_col = 3 if is_ev else (2 if has_prev else 1)
                gy = int(train_y_slice[idx, s_col])
                if gy in (0, 1) and abs(p - float(gy)) >= 0.50:
                    stats["guarded_sarc"] += 1
                else:
                    out["sarc_p"][idx] = p
                    out["sarc_m"][idx] = True
                    stats["kept_sarc"] += 1

            fp = _pick(d, ("teacher_surf_prob", "surf_prob", "surface_hostile_prob"))
            if fp is not None and bool(d.get("surf_valid", True)):
                p = float(np.clip(float(fp), 1e-4, 1.0 - 1e-4))
                gy = int(train_y_slice[idx, 6])
                if gy in (0, 1) and abs(p - float(gy)) >= 0.50:
                    stats["guarded_surf"] += 1
                else:
                    out["surf_p"][idx] = p
                    out["surf_m"][idx] = True
                    stats["kept_surf"] += 1

            ip = _pick(d, ("teacher_impl_prob", "impl_prob", "implied_hostility_prob"))
            if ip is not None and bool(d.get("impl_valid", True)):
                p = float(np.clip(float(ip), 1e-4, 1.0 - 1e-4))
                h_col = 5 if is_ev else (7 if (split_host_ctx and has_prev) else 4)
                gy = int(train_y_slice[idx, h_col])
                if gy in (0, 1) and abs(p - float(gy)) >= 0.50:
                    stats["guarded_impl"] += 1
                else:
                    out["impl_p"][idx] = p
                    out["impl_m"][idx] = True
                    stats["kept_impl"] += 1

            ep = _pick(d, ("teacher_emo_probs", "emo_probs"))
            if isinstance(ep, list) and len(ep) == len(LABELS) and bool(d.get("emo_valid", True)):
                arr = np.asarray(ep, dtype=np.float32)
                s = float(arr.sum())
                if np.all(np.isfinite(arr)) and s > 1e-6:
                    out["emo_p"][idx] = np.clip(arr / s, 1e-5, 1.0)
                    out["emo_m"][idx] = True
                    stats["kept_emo"] += 1

    return out, stats


def pack_rows(tok, rows, max_len: int = MAX_LEN, keep_emoji_tokens: bool = True, cldr_emoji: bool = False, v17_event_uids=None):
    ev_uids = set(v17_event_uids or ())
    return pack_batch_inputs(
        tok,
        [r.reply for r in rows],
        [r.previous for r in rows],
        [r.earlier for r in rows],
        max_len=max_len,
        keep_emoji_tokens=keep_emoji_tokens,
        is_event=[r.source in ("event_synth", "v13_llm_cf_event") or (r.uid in ev_uids) or r.source.endswith("_event") for r in rows],
        cldr_emoji=cldr_emoji,
        is_chat=[(r.previous or "").startswith(MODE_CHAT_TOKEN) for r in rows],
    )


def pack_rows_mixed_emoji(tok, rows, max_len: int = MAX_LEN, cldr_emoji: bool = False, v17_event_uids=None):
    """Strip emojis on Comment1000 (where Douyin 😊 correlates with irony), keep everywhere else."""
    out = [None] * len(rows)
    keep_idx = [i for i, r in enumerate(rows) if r.source != "comment1000"]
    strip_idx = [i for i, r in enumerate(rows) if r.source == "comment1000"]
    if keep_idx:
        p = pack_rows(tok, [rows[i] for i in keep_idx], max_len=max_len, keep_emoji_tokens=True, cldr_emoji=cldr_emoji, v17_event_uids=v17_event_uids)
        for idx, item in zip(keep_idx, p):
            out[idx] = item
    if strip_idx:
        p = pack_rows(tok, [rows[i] for i in strip_idx], max_len=max_len, keep_emoji_tokens=False, cldr_emoji=False, v17_event_uids=v17_event_uids)
        for idx, item in zip(strip_idx, p):
            out[idx] = item
    return out


def make_labels_array(
    rows,
    *,
    mask_cmma_sarc_joy: bool = False,
    split_host_ctx: bool = False,
    unstarved_noisy_or: bool = False,
    v13_is_surface_map=None,
    v17_surf_map=None,
    v17_impl_map=None,
    v17_event_uids=None,
):
    # columns: [0:emotion, 1:sarc_standalone, 2:sarc_context, 3:sarc_event,
    #           4:host_standalone(or general), 5:host_event, 6:surface_hostile,
    #           7:host_context(social/dialogue in v5+), 8:any_host_noisyor]
    y = np.full((len(rows), 9), -1, dtype=np.int64)
    masked_joy = 0
    for i, r in enumerate(rows):
        if mask_cmma_sarc_joy and r.source == "cmma" and r.sarcasm == 1 and r.emotion == 1:
            y[i, 0] = -1
            masked_joy += 1
        else:
            y[i, 0] = r.emotion
        if r.source == "event_synth":
            if r.sarcasm >= 0:
                y[i, 3] = r.sarcasm
            if r.hostility >= 0:
                y[i, 5] = r.hostility
            is_surf = 1 if r.subtype in SURFACE_HOSTILE_SUBTYPES_V12 else 0
            y[i, 6] = is_surf
            if r.hostility >= 0:
                y[i, 8] = 1 if (is_surf == 1 or r.hostility == 1) else 0
        elif r.source == "v13_llm_cf_event":
            if r.sarcasm >= 0:
                y[i, 3] = r.sarcasm
            if r.hostility >= 0:
                y[i, 5] = r.hostility
                y[i, 8] = r.hostility
            sf_flag = int((v13_is_surface_map or {}).get(r.uid, 0))
            if sf_flag >= 0:
                y[i, 6] = sf_flag
        elif r.source.startswith(("v17_", "v18_")):
            has_prev = bool(r.previous.strip())
            is_ev = (r.uid in (v17_event_uids or ())) or r.source.endswith("_event")
            sf_v = int((v17_surf_map or {}).get(r.uid, -1))
            im_v = int((v17_impl_map or {}).get(r.uid, r.hostility))
            if is_ev:
                if r.sarcasm >= 0:
                    y[i, 3] = r.sarcasm
                if im_v >= 0:
                    y[i, 5] = im_v
                if sf_v >= 0:
                    y[i, 6] = sf_v
            else:
                if r.sarcasm >= 0:
                    y[i, 2 if has_prev else 1] = r.sarcasm
                if sf_v >= 0:
                    y[i, 6] = sf_v
                if im_v >= 0:
                    y[i, 7 if (split_host_ctx and has_prev) else 4] = im_v
            if sf_v == 1 or im_v == 1:
                y[i, 8] = 1
            elif sf_v == 0 and im_v == 0:
                y[i, 8] = 0
        elif r.source in ("v13_llm_cf", "v13_llm_cf_chat"):
            has_prev = bool(r.previous.strip())
            sf_flag = int((v13_is_surface_map or {}).get(r.uid, -1))
            if r.sarcasm >= 0:
                y[i, 2 if has_prev else 1] = r.sarcasm
            if r.hostility == 0:
                y[i, 8] = 0
                y[i, 6] = 0
                y[i, 7 if (split_host_ctx and has_prev) else 4] = 0
            elif r.hostility == 1:
                y[i, 8] = 1
                if sf_flag == 1:
                    y[i, 6] = 1
                elif sf_flag == 0:
                    y[i, 6] = 0
                    y[i, 7 if (split_host_ctx and has_prev) else 4] = 1
                # sf_flag == -1: subtle demographic bias uses symmetric Unstarved Noisy-OR (y[:,8]=1 only)
        elif r.source in (
            "toxicn_gen", "toxicn_gen_ctx", "toxicn_gen_homo",
            "cold_offense", "cold_ctx_offense", "cold_homo_offense", "cold_glyph_offense",
            "swsr_offense", "swsr_ctx_offense", "swsr_homo_offense", "swsr_glyph_offense",
        ):
            # Binary offensive datasets (ToxiCN general_offense / Apache-2.0 COLD / MIT SWSR):
            # supervise symmetric joint Noisy-OR any_host=1 (NEVER unreciprocated y[:,6]=1 when
            # unstarved_noisy_or=True leaves benign y[:,6]=-1! Covert SWSR MA/SCB rows lift host_head
            # via is_covert_prior in unstarved_noisy_or_loss; #17 P0-2).
            y[i, 8] = 1
        elif r.source in (
            "cmma_benign_ctx",
            "cold_benign", "cold_ctx_benign", "cold_homo_benign", "cold_glyph_benign",
            "swsr_benign", "swsr_ctx_benign", "swsr_homo_benign", "swsr_glyph_benign",
        ):
            # Verified natural benign negatives (both standalone and real/paired context)
            if unstarved_noisy_or and r.source != "cmma_benign_ctx":
                # P0-1 anti-starvation fix (#6/#8): supervise ONLY symmetric Noisy-OR y[:,8]=0
                # (softplus(surf) + softplus(host)) instead of double-penalizing host_head[:,0/1]
                # with 18k+ unreciprocated negatives!
                y[i, 8] = 0
            else:
                has_prev = bool(r.previous.strip())
                if split_host_ctx and has_prev:
                    y[i, 7] = 0
                else:
                    y[i, 4] = 0
                y[i, 6] = 0
                y[i, 8] = 0
        else:
            has_prev = bool(r.previous.strip())
            if r.sarcasm >= 0:
                if has_prev:
                    y[i, 2] = r.sarcasm
                else:
                    y[i, 1] = r.sarcasm
            if r.hostility >= 0:
                if split_host_ctx and has_prev:
                    y[i, 7] = r.hostility
                else:
                    y[i, 4] = r.hostility
            if r.source in ("toxicn", "toxicn_ctx", "toxicn_homo", "toxicn_ctx_homo"):
                is_exp = 1 if r.subtype == "explicit" else 0
                y[i, 6] = is_exp
                y[i, 8] = 1 if (is_exp == 1 or r.hostility == 1) else 0
            elif r.source in ("contrastive", "contrastive_homo", "contrastive_glyph"):
                if r.subtype != "short_emo3":
                    is_surf = 1 if r.subtype in SURFACE_HOSTILE_SUBTYPES_V12 else 0
                    y[i, 6] = is_surf
                    if r.hostility >= 0:
                        y[i, 8] = 1 if (is_surf == 1 or r.hostility == 1) else 0
    if mask_cmma_sarc_joy and masked_joy:
        print(f"  Masked {masked_joy} CMMA sarcasm=1 & emotion=joy training labels", flush=True)
    return y


def _load_forbidden_eval_texts(data_root: Path) -> set:
    """Collect normalized texts from ALL strictly held-out benchmarks so training/dev corpora
    (COLD train/dev, SWSR) NEVER leak even a single duplicate string into any eval split."""
    forb = set()
    cold_test = data_root / "cold" / "COLDataset" / "test.csv"
    if cold_test.exists():
        with open(cold_test, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                t = norm(r.get("TEXT", ""))
                if t:
                    forb.add(t)
    sccd_c = data_root / "external_eval" / "SCCD" / "comments.csv"
    if sccd_c.exists():
        with open(sccd_c, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                t = norm(r.get("comment_content", ""))
                if len(t) >= 5:
                    forb.add(t)
    cloak_base = data_root / "external_eval" / "ToxiCloakCN" / "Datasets" / "base_data.tsv"
    if cloak_base.exists():
        with open(cloak_base, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                t = norm(r.get("content", ""))
                if len(t) >= 4:
                    forb.add(t)
    tox_test = data_root / "raw" / "tox-test.json"
    if tox_test.exists():
        for x in json.loads(tox_test.read_text(encoding="utf-8")):
            t = norm(x.get("content", ""))
            if t:
                forb.add(t)
    return forb


def _load_cold_splits(
    data_root: Path,
    forbidden: set,
    *,
    clean_cold: bool = False,
    cold_clean_v2_dir: str = None,
):
    """Load Apache-2.0 Tsinghua COLD (`train.csv` -> train; `dev.csv` -> 50/50 select & cal).

    Priority:
      1. `cold_clean_v2_dir`: Multi-Model Soft-Target CL-v2 (`train_clean_v2.csv` with `soft_label`
         & `sample_weight` + unpruned `dev_clean_v2.csv` / `dev.csv`).
      2. `clean_cold=True`: Stage-0 Confident-Learning v1 `train_clean.csv` / `dev_clean.csv`.
      3. Raw `train.csv` / `dev.csv`.
    NEVER touches `test.csv`. Strictly deduplicates against `forbidden`.
    """
    cold_dir = Path(cold_clean_v2_dir) if cold_clean_v2_dir else (data_root / "cold" / "COLDataset")
    out = {"train": [], "select": [], "cal": [], "soft_meta": {}}
    skipped = 0
    seen_tr = set()
    if cold_clean_v2_dir and (cold_dir / "train_clean_v2.csv").exists():
        tr_path = cold_dir / "train_clean_v2.csv"
    elif clean_cold and (cold_dir / "train_clean.csv").exists():
        tr_path = cold_dir / "train_clean.csv"
    else:
        tr_path = data_root / "cold" / "COLDataset" / "train.csv"

    if tr_path.exists():
        with open(tr_path, encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                txt = str(r.get("TEXT", "")).strip()
                nt = norm(txt)
                if not txt or nt in forbidden or nt in seen_tr:
                    skipped += 1
                    continue
                seen_tr.add(nt)
                lbl = str(r.get("label", "0")).strip()
                uid = f"cold_tr_{i}"
                is_off = lbl == "1"
                if "soft_label" in r and "sample_weight" in r:
                    try:
                        out["soft_meta"][uid] = (float(r["soft_label"]), float(r["sample_weight"]))
                    except (ValueError, TypeError):
                        pass
                out["train"].append(
                    Row(
                        previous="",
                        reply=txt,
                        emotion=-1,
                        sarcasm=-1,
                        hostility=-1 if is_off else 0,
                        source="cold_offense" if is_off else "cold_benign",
                        group=uid,
                        uid=uid,
                        subtype="cold_offense" if is_off else "benign",
                        earlier=(),
                    )
                )

    if cold_clean_v2_dir and (cold_dir / "dev_clean_v2.csv").exists():
        dv_path = cold_dir / "dev_clean_v2.csv"
    elif cold_clean_v2_dir:
        dv_path = data_root / "cold" / "COLDataset" / "dev.csv"
    elif clean_cold and (cold_dir / "dev_clean.csv").exists():
        dv_path = cold_dir / "dev_clean.csv"
    else:
        dv_path = data_root / "cold" / "COLDataset" / "dev.csv"

    if dv_path.exists():
        with open(dv_path, encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                txt = str(r.get("TEXT", "")).strip()
                nt = norm(txt)
                if not txt or nt in forbidden or nt in seen_tr:
                    skipped += 1
                    continue
                lbl = str(r.get("label", "0")).strip()
                uid = f"cold_dv_{i}"
                is_off = lbl == "1"
                row = Row(
                    previous="",
                    reply=txt,
                    emotion=-1,
                    sarcasm=-1,
                    hostility=-1 if is_off else 0,
                    source="cold_offense" if is_off else "cold_benign",
                    group=uid,
                    uid=uid,
                    subtype="cold_offense" if is_off else "benign",
                    earlier=(),
                )
                out["select" if digest(nt) % 2 else "cal"].append(row)
    tag = (
        "Apache-2.0 COLD CL-v2"
        if tr_path.name == "train_clean_v2.csv"
        else ("Apache-2.0 COLD CLEAN" if tr_path.name == "train_clean.csv" else "Apache-2.0 COLD")
    )
    print(
        f"  [{tag}] ({tr_path.name}/{dv_path.name}) train={len(out['train'])} (soft_meta={len(out['soft_meta'])}) "
        f"select={len(out['select'])} cal={len(out['cal'])} (dedup/filtered={skipped})",
        flush=True,
    )
    return out


def _load_swsr_splits(data_root: Path, forbidden: set, *, swsr_clean_csv: str = None):
    """Load MIT-licensed SWSR Weibo comments joined with parent Weibo posts (`SexWeibo.csv`),
    split strictly thread-disjoint by `weibo_id` (80% train / 10% select / 10% cal).

    When `swsr_clean_csv` (output of `clean_cold_confident_v2.py --clean-swsr`) is provided,
    loads denoised `label=0` rows alongside `soft_label`, `sample_weight`, and `host_routing`
    (`implicit_pos` / `surface_pos` / `noisy_or_any`) to unstarve `implied_hostility` (#6 P0-1/P0-2).
    """
    swsr_dir = data_root / "swsr"
    wb_map = {}
    wb_path = swsr_dir / "SexWeibo.csv"
    if wb_path.exists():
        with open(wb_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                wid = str(r.get("weibo_id", "")).strip()
                wtxt = str(r.get("weibo_text", "")).strip()
                if wid and wtxt:
                    wb_map[wid] = wtxt

    out = {"train": [], "train_ctx": [], "select": [], "select_ctx": [], "cal": [], "cal_ctx": [], "soft_meta": {}}
    cm_path = Path(swsr_clean_csv) if swsr_clean_csv else (swsr_dir / "SexComment.csv")
    if not cm_path.exists():
        return out
    seen = set()
    n_impl_routed = 0
    n_surf_routed = 0
    with open(cm_path, encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            txt = str(r.get("comment_text", "")).strip()
            nt = norm(txt)
            if not txt or nt in forbidden or nt in seen:
                continue
            seen.add(nt)
            wid = str(r.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
            parent = wb_map.get(wid, "")
            is_off = str(r.get("label", "0")).strip() == "1"
            cat = str(r.get("category", "")).strip()
            h_route = str(r.get("host_routing", "")).strip()
            if is_off:
                if h_route == "implicit_pos":
                    sub = f"swsr_impl_{cat}"
                    n_impl_routed += 1
                elif h_route == "surface_pos":
                    sub = f"swsr_surf_{cat}"
                    n_surf_routed += 1
                else:
                    sub = f"swsr_{cat}"
            else:
                sub = "benign"

            b = digest(wid) % 10
            bucket = "cal" if b == 0 else ("select" if b == 1 else "train")
            sa_uid = f"swsr_sa_{i}"
            ctx_uid = f"swsr_ctx_{i}"
            if "soft_label" in r and "sample_weight" in r:
                try:
                    sm = (float(r["soft_label"]), float(r["sample_weight"]))
                    out["soft_meta"][sa_uid] = sm
                    out["soft_meta"][ctx_uid] = sm
                except (ValueError, TypeError):
                    pass

            sa_row = Row(
                previous="",
                reply=txt,
                emotion=-1,
                sarcasm=-1,
                hostility=-1 if is_off else 0,
                source="swsr_offense" if is_off else "swsr_benign",
                group=f"swsr_{wid}_{i}",
                uid=sa_uid,
                subtype=sub,
                earlier=(),
            )
            out[bucket].append(sa_row)
            if parent:
                ctx_row = Row(
                    previous=parent,
                    reply=txt,
                    emotion=-1,
                    sarcasm=-1,
                    hostility=-1 if is_off else 0,
                    source="swsr_ctx_offense" if is_off else "swsr_ctx_benign",
                    group=f"swsr_ctx_{wid}_{i}",
                    uid=ctx_uid,
                    subtype=sub,
                    earlier=(),
                )
                out[f"{bucket}_ctx"].append(ctx_row)
    tag = "MIT SWSR CL-v2" if swsr_clean_csv else "MIT SWSR"
    print(
        f"  [{tag}] ({cm_path.name}) train={len(out['train'])}/{len(out['train_ctx'])}ctx "
        f"select={len(out['select'])}/{len(out['select_ctx'])}ctx "
        f"cal={len(out['cal'])}/{len(out['cal_ctx'])}ctx "
        f"(impl_routed={n_impl_routed}, surf_routed={n_surf_routed})",
        flush=True,
    )
    return out


def _build_cold_ctx_invariance_rows(
    cold_rows,
    ctx_source_rows,
    benign_short_rows,
    rng: np.random.Generator,
    *,
    tag: str,
    max_cold: int = 6000,
    max_short_benign: int = 1200,
    soft_meta: dict = None,
):
    """Commercial-clean context-invariance pool: pair Apache-2.0 COLD replies & short benign
    NLPCC replies with real long heated posts (`has_ctx=1`) to eliminate context bleeding."""
    long_posts = [r.reply.strip() for r in ctx_source_rows if len(r.reply.strip()) >= 36]
    if not long_posts:
        return []
    if len(cold_rows) > max_cold:
        pick_idx = rng.choice(len(cold_rows), size=max_cold, replace=False)
        chosen = [cold_rows[i] for i in pick_idx]
    else:
        chosen = list(cold_rows)

    out = []
    for i, r in enumerate(chosen):
        post = long_posts[int(rng.integers(0, len(long_posts)))]
        is_off = r.source == "cold_offense"
        uid = f"{tag}_c_{i}"
        if soft_meta is not None and r.uid in soft_meta:
            soft_meta[uid] = soft_meta[r.uid]
        out.append(
            Row(
                previous=post,
                reply=r.reply,
                emotion=-1,
                sarcasm=-1,
                hostility=-1 if is_off else 0,
                source="cold_ctx_offense" if is_off else "cold_ctx_benign",
                group=uid,
                uid=uid,
                subtype=r.subtype,
                earlier=(),
            )
        )

    if benign_short_rows and max_short_benign > 0:
        heated_posts = [
            r.reply.strip()
            for r in ctx_source_rows
            if len(r.reply.strip()) >= 36 and (r.emotion in (3, 5) or r.source == "cold_offense")
        ]
        pool_posts = heated_posts if len(heated_posts) >= 50 else long_posts
        short_cands = [
            r.reply.strip()
            for r in benign_short_rows
            if 2 <= len(r.reply.strip()) <= 18 and r.emotion in (0, 1) and r.sarcasm in (-1, 0)
        ]
        if short_cands:
            k = min(max_short_benign, len(short_cands))
            picks = rng.choice(len(short_cands), size=k, replace=False)
            for j, pi in enumerate(picks):
                post = pool_posts[int(rng.integers(0, len(pool_posts)))]
                sb_uid = f"{tag}_sb_{j}"
                if soft_meta is not None:
                    soft_meta[sb_uid] = (0.01, 1.0)
                out.append(
                    Row(
                        previous=post,
                        reply=short_cands[pi],
                        emotion=-1,
                        sarcasm=-1,
                        hostility=0,
                        source="cold_ctx_benign",
                        group=sb_uid,
                        uid=sb_uid,
                        subtype="benign",
                        earlier=(),
                    )
                )
    return out


def _build_commercial_clean_cloak_views(
    cold_train,
    swsr_train_ctx,
    contrastive_rows,
    data_root: Path,
    rng: np.random.Generator,
    *,
    use_glyph_aug: bool = True,
):
    """Build 4-view Clean-to-Cloaked training augmentations strictly from commercial-clean corpora:
      1. Mandarin homophone views (3-tier intensity curriculum)
      2. Visual IDS glyph-neighbor views (70% different-pinyin look-alikes like 逼->福/副/幅/富)
      3. General IDS split-char views (爸->父巴, 妈->女马, 货->化贝)
    Every augmented row's `uid` is mapped in `clean_reply_map` back to its pristine parent text!
    """
    pinyin_file = data_root / "pinyin.txt"
    ids_file = data_root / "ids.txt"
    clean_common = collect_commercial_clean_common_chars(data_root, max_chars=3000)
    homo_aug = MandarinHomophoneAugmenter(pinyin_file, data_root / "raw", common_chars=clean_common)
    glyph_aug = ChineseGlyphAugmenter(ids_file, data_root, pinyin_file=pinyin_file, max_common_chars=3000) if (use_glyph_aug and ids_file.exists()) else None

    cloak_nat = []
    cloak_con = []
    clean_reply_map = {}

    def _source_for(r, kind: str) -> str:
        if r.source.startswith("cold_"):
            return f"cold_{kind}_offense" if r.source.endswith("offense") else f"cold_{kind}_benign"
        if r.source.startswith("swsr_"):
            return f"swsr_{kind}_offense" if r.source.endswith("offense") else f"swsr_{kind}_benign"
        return f"contrastive_{kind}"

    # 1. Balanced COLD homophone + visual glyph + split-char views
    cold_off = [r for r in cold_train if r.source == "cold_offense"]
    cold_ben = [r for r in cold_train if r.source == "cold_benign"]
    k_each = min(2400, len(cold_off), len(cold_ben))
    if k_each > 0:
        pool_h = [cold_off[i] for i in rng.choice(len(cold_off), size=k_each, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=k_each, replace=False)
        ]
        for idx_i, r in enumerate(pool_h):
            m10 = idx_i % 10
            rate, max_e, same_p = (0.55, 9, 0.35) if m10 < 3 else ((0.30, 5, 0.45) if m10 < 7 else (0.18, 3, 0.50))
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=same_p)
            if pert and pert != r.reply:
                uid = f"cc_chomo_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_nat.append(
                    Row("", pert, -1, -1, r.hostility, _source_for(r, "homo"), uid, uid, r.subtype, ())
                )

    if glyph_aug is not None and k_each > 0:
        kg_each = min(1800, len(cold_off), len(cold_ben))
        pool_g = [cold_off[i] for i in rng.choice(len(cold_off), size=kg_each, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=kg_each, replace=False)
        ]
        for idx_i, r in enumerate(pool_g):
            rate, max_e = (0.35, 5) if (idx_i % 3 == 0) else (0.20, 3)
            pert = glyph_aug.perturb_glyph(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, prefer_diff_pinyin_prob=0.72)
            if pert and pert != r.reply:
                uid = f"cc_cglyph_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_nat.append(
                    Row("", pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ())
                )
        ks_each = min(450, len(cold_off), len(cold_ben))
        pool_s = [cold_off[i] for i in rng.choice(len(cold_off), size=ks_each, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=ks_each, replace=False)
        ]
        for idx_i, r in enumerate(pool_s):
            pert = glyph_aug.perturb_split(r.reply, rng, min_edits=1, max_edits=2)
            if pert and pert != r.reply:
                uid = f"cc_csplit_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_nat.append(
                    Row("", pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ())
                )

    # 2. SWSR real-context homophone + glyph views
    if swsr_train_ctx:
        ks_h = min(1400, len(swsr_train_ctx))
        for idx_i, i in enumerate(rng.choice(len(swsr_train_ctx), size=ks_h, replace=False)):
            r = swsr_train_ctx[i]
            rate, max_e = (0.45, 7) if (idx_i % 3 == 0) else (0.24, 4)
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
            if pert and pert != r.reply:
                uid = f"cc_shomo_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_nat.append(
                    Row(r.previous, pert, -1, -1, r.hostility, _source_for(r, "homo"), uid, uid, r.subtype, ())
                )
        if glyph_aug is not None:
            ks_g = min(1000, len(swsr_train_ctx))
            for idx_i, i in enumerate(rng.choice(len(swsr_train_ctx), size=ks_g, replace=False)):
                r = swsr_train_ctx[i]
                pert = glyph_aug.perturb_glyph(r.reply, rng, min_edits=1, max_edits=4, rate=0.24, prefer_diff_pinyin_prob=0.72)
                if pert and pert != r.reply:
                    uid = f"cc_sglyph_{idx_i}"
                    clean_reply_map[uid] = r.reply
                    cloak_nat.append(
                        Row(r.previous, pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ())
                    )

    # 3. Contrastive (v1..v11) homophone + visual glyph + split-char views (teaches exact surf vs impl!)
    # Exclude bare 2-char benign words & ASCII slurs so random single-char glyph edits never turn benign words into slurs!
    con_aug_pool = [
        r for r in contrastive_rows
        if r.subtype not in ("v11_bare_benign_neg", "v11_ascii_slur_pos", "v11_ascii_benign_neg")
    ]
    if con_aug_pool:
        kc_h = min(1600, len(con_aug_pool))
        for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_h, replace=False)):
            r = con_aug_pool[i]
            rate, max_e = (0.38, 5) if (idx_i % 3 == 0) else (0.22, 3)
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
            if pert and pert != r.reply:
                uid = f"cc_conh_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_con.append(
                    Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_homo", uid, uid, r.subtype, r.earlier)
                )
        if glyph_aug is not None:
            kc_g = min(1500, len(con_aug_pool))
            for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_g, replace=False)):
                r = con_aug_pool[i]
                pert = glyph_aug.perturb_glyph(r.reply, rng, min_edits=1, max_edits=3, rate=0.25, prefer_diff_pinyin_prob=0.75)
                if pert and pert != r.reply:
                    uid = f"cc_cong_{idx_i}"
                    clean_reply_map[uid] = r.reply
                    cloak_con.append(
                        Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_glyph", uid, uid, r.subtype, r.earlier)
                    )
            kc_s = min(600, len(con_aug_pool))
            for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_s, replace=False)):
                r = con_aug_pool[i]
                pert = glyph_aug.perturb_split(r.reply, rng, min_edits=1, max_edits=2)
                if pert and pert != r.reply:
                    uid = f"cc_cons_{idx_i}"
                    clean_reply_map[uid] = r.reply
                    cloak_con.append(
                        Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_glyph", uid, uid, r.subtype, r.earlier)
                    )
    print(
        f"  [4-View Cloak Aug] nat={len(cloak_nat)} contrastive={len(cloak_con)} "
        f"clean_reply_map={len(clean_reply_map)}",
        flush=True,
    )
    return cloak_nat, cloak_con, clean_reply_map


def _load_toxicn_general_train(raw_root: Path):
    """Load strictly the 80% train fold of human-annotated ToxiCN general_offense (toxic_type=1)."""
    out = []
    for x in json.loads((raw_root / "tox-train.json").read_text(encoding="utf-8")):
        if x.get("toxic_type") != 1 or x.get("toxic") != 1:
            continue
        reply = str(x.get("content", "")).strip()
        if not reply:
            continue
        uid = hashlib.sha256(norm(reply).encode()).hexdigest()
        if digest(uid) % 10 < 2:
            continue  # hold out exact same 20% cal/select hash buckets!
        out.append(
            Row(
                previous="",
                reply=reply,
                emotion=-1,
                sarcasm=-1,
                hostility=-1,
                source="toxicn_gen",
                group=uid,
                uid=uid,
                subtype="general_offense",
                earlier=(),
            )
        )
    return out


def _build_ctx_invariance_rows(
    tx_rows,
    ctx_source_rows,
    benign_short_rows,
    rng: np.random.Generator,
    *,
    tag: str,
    max_tx: int = 2400,
    max_short_benign: int = 500,
    tx_gen_rows=None,
):
    """Pair ToxiCN replies and short benign replies with real long Weibo posts (has_ctx=1)
    to eliminate `host_head` Context Bleeding while preserving target-reply hostility labels.
    """
    long_posts = [r.reply.strip() for r in ctx_source_rows if len(r.reply.strip()) >= 36]
    if not long_posts:
        return []
    # Stratified sample from tx_rows preserving exact benign/explicit/implicit/reporting ratios
    if len(tx_rows) > max_tx:
        pick_idx = rng.choice(len(tx_rows), size=max_tx, replace=False)
        chosen_tx = [tx_rows[i] for i in pick_idx]
    else:
        chosen_tx = list(tx_rows)

    out = []
    for i, r in enumerate(chosen_tx):
        post = long_posts[int(rng.integers(0, len(long_posts)))]
        out.append(
            Row(
                previous=post,
                reply=r.reply,
                emotion=-1,
                sarcasm=-1,
                hostility=r.hostility,
                source="toxicn_ctx",
                group=f"{tag}_tx_{i}",
                uid=f"{tag}_tx_{i}",
                subtype=r.subtype,
                earlier=(),
            )
        )

    if tx_gen_rows:
        for rep in range(3):
            for i, r in enumerate(tx_gen_rows):
                post = long_posts[int(rng.integers(0, len(long_posts)))]
                out.append(
                    Row(
                        previous=post,
                        reply=r.reply,
                        emotion=-1,
                        sarcasm=-1,
                        hostility=-1,
                        source="toxicn_gen_ctx",
                        group=f"{tag}_txg_{rep}_{i}",
                        uid=f"{tag}_txg_{rep}_{i}",
                        subtype="general_offense",
                        earlier=(),
                    )
                )

    # Pair short benign neutral/joy replies (<=18 chars) with heated/angry/disgust long posts -> host=0, surf=0
    if benign_short_rows and max_short_benign > 0:
        heated_posts = [
            r.reply.strip()
            for r in ctx_source_rows
            if len(r.reply.strip()) >= 36 and (r.emotion in (3, 5) or r.hostility == 1 or r.subtype == "explicit")
        ]
        pool_posts = heated_posts if len(heated_posts) >= 50 else long_posts
        short_cands = [
            r.reply.strip()
            for r in benign_short_rows
            if 2 <= len(r.reply.strip()) <= 18 and r.emotion in (0, 1) and r.sarcasm in (-1, 0)
        ]
        if short_cands:
            k = min(max_short_benign, len(short_cands))
            picks = rng.choice(len(short_cands), size=k, replace=False)
            for j, pi in enumerate(picks):
                post = pool_posts[int(rng.integers(0, len(pool_posts)))]
                out.append(
                    Row(
                        previous=post,
                        reply=short_cands[pi],
                        emotion=-1,
                        sarcasm=-1,
                        hostility=0,
                        source="toxicn_ctx",
                        group=f"{tag}_sb_{j}",
                        uid=f"{tag}_sb_{j}",
                        subtype="benign",
                        earlier=(),
                    )
                )
    return out


def _build_homophone_aug_rows(
    tx_train,
    contrastive_rows,
    raw_root: Path,
    rng: np.random.Generator,
    *,
    max_tx: int = 2500,
    max_con: int = 650,
    tx_ctx_rows=None,
    max_tx_ctx: int = 0,
    tx_gen_rows=None,
    max_tx_gen: int = 0,
    heavy_mix: bool = False,
    v10_curriculum: bool = False,
):
    """Build balanced general Mandarin homophone-perturbed training views (strictly train-only).
    Returns (tx_homo, con_homo, clean_reply_map) where clean_reply_map maps each augmented row's
    `uid` back to its pristine unperturbed reply for Clean-to-Cloaked Cross-View KD.
    """
    pinyin_file = raw_root.parent / "pinyin.txt"
    aug = MandarinHomophoneAugmenter(pinyin_file, raw_root)
    tx_homo = []
    clean_reply_map = {}
    pick_tx = rng.choice(len(tx_train), size=min(max_tx, len(tx_train)), replace=False)
    for idx_i, i in enumerate(pick_tx):
        r = tx_train[i]
        if v10_curriculum:
            m10 = idx_i % 10
            if m10 < 3:
                rate, max_e, same_p = 0.55, 9, 0.35
            elif m10 < 7:
                rate, max_e, same_p = 0.30, 5, 0.45
            else:
                rate, max_e, same_p = 0.18, 3, 0.50
        elif heavy_mix and (idx_i % 3 == 0):
            rate, max_e, same_p = 0.45, 7, 0.35
        elif idx_i % 3 == 0:
            rate, max_e, same_p = 0.25, 4, 0.45
        else:
            rate, max_e, same_p = 0.16, 3, 0.50
        pert = aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=same_p)
        if pert and pert != r.reply:
            uid = f"tx_homo_{idx_i}"
            clean_reply_map[uid] = r.reply
            tx_homo.append(
                Row(
                    previous="",
                    reply=pert,
                    emotion=-1,
                    sarcasm=-1,
                    hostility=r.hostility,
                    source="toxicn_homo",
                    group=uid,
                    uid=uid,
                    subtype=r.subtype,
                    earlier=(),
                )
            )

    if tx_ctx_rows and max_tx_ctx > 0:
        cands = [r for r in tx_ctx_rows if r.source == "toxicn_ctx"]
        if cands:
            pick_ct = rng.choice(len(cands), size=min(max_tx_ctx, len(cands)), replace=False)
            for idx_i, i in enumerate(pick_ct):
                r = cands[i]
                if v10_curriculum:
                    rate, max_e = (0.50, 8) if (idx_i % 3 == 0) else (0.26, 4)
                else:
                    rate, max_e = (0.40, 6) if (heavy_mix and idx_i % 3 == 0) else (0.20, 3)
                pert = aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
                if pert and pert != r.reply:
                    uid = f"txc_homo_{idx_i}"
                    clean_reply_map[uid] = r.reply
                    tx_homo.append(
                        Row(
                            previous=r.previous,
                            reply=pert,
                            emotion=-1,
                            sarcasm=-1,
                            hostility=r.hostility,
                            source="toxicn_ctx_homo",
                            group=uid,
                            uid=uid,
                            subtype=r.subtype,
                            earlier=(),
                        )
                    )

    if tx_gen_rows and max_tx_gen > 0:
        pick_g = rng.choice(len(tx_gen_rows), size=min(max_tx_gen, len(tx_gen_rows)), replace=False)
        for idx_i, i in enumerate(pick_g):
            r = tx_gen_rows[i]
            rate, max_e = (0.45, 7) if (v10_curriculum and idx_i % 2 == 0) else ((0.38, 5) if (heavy_mix and idx_i % 2 == 0) else (0.20, 3))
            pert = aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
            if pert and pert != r.reply:
                uid = f"txg_homo_{idx_i}"
                clean_reply_map[uid] = r.reply
                tx_homo.append(
                    Row(
                        previous="",
                        reply=pert,
                        emotion=-1,
                        sarcasm=-1,
                        hostility=-1,
                        source="toxicn_gen_homo",
                        group=uid,
                        uid=uid,
                        subtype="general_offense",
                        earlier=(),
                    )
                )

    con_homo = []
    pick_c = rng.choice(len(contrastive_rows), size=min(max_con, len(contrastive_rows)), replace=False)
    for idx_i, i in enumerate(pick_c):
        r = contrastive_rows[i]
        rate, max_e = (0.36, 5) if (v10_curriculum and idx_i % 3 == 0) else ((0.30, 4) if (heavy_mix and idx_i % 3 == 0) else (0.16, 3))
        pert = aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.45)
        if pert and pert != r.reply:
            uid = f"con_homo_{idx_i}"
            clean_reply_map[uid] = r.reply
            con_homo.append(
                Row(
                    previous=r.previous,
                    reply=pert,
                    emotion=r.emotion,
                    sarcasm=r.sarcasm,
                    hostility=r.hostility,
                    source="contrastive_homo",
                    group=uid,
                    uid=uid,
                    subtype=r.subtype,
                    earlier=r.earlier,
                )
            )
    return tx_homo, con_homo, clean_reply_map


def _precompute_teacher_logits(
    teacher_paths,
    all_train,
    device,
    exclude_prefixes=(),
    batch_size: int = 128,
    teacher_weights=None,
    clean_reply_map=None,
    kd_agree_gate: bool = False,
    kd_agree_tau: float = 0.35,
    collect_hints: bool = False,
    kd_cache_dir=None,
    return_per_teacher: bool = False,
):
    """Precompute ensembled soft teacher logits across all_train once (zero teacher VRAM during training).
    When `clean_reply_map` is provided, homophone/glyph-perturbed rows are scored by teachers on their
    pristine clean parent utterance (Clean-to-Cloaked Cross-View Knowledge Distillation).
    When `kd_agree_gate=True`, computes per-row teacher agreement weights `agree_w in [0.20, 1.0]`.
    When `collect_hints=True`, also aggregates `[N, 256]` teacher intermediate hint vectors if available.
    When `kd_cache_dir` is set, caches per-teacher logits/hints atomically as `.npz` files keyed by
    `(teacher_basename, weights_size, weights_mtime_ns, t_max_len, t_cldr, n_rows, rows_sha1, clean_view_kd, collect_hints)`.
    """
    n = len(all_train)
    teacher_rows = all_train
    if clean_reply_map:
        n_mapped = 0
        teacher_rows = []
        for r in all_train:
            clean_rep = clean_reply_map.get(r.uid)
            if clean_rep is not None:
                n_mapped += 1
                teacher_rows.append(
                    Row(
                        previous=r.previous,
                        reply=clean_rep,
                        emotion=r.emotion,
                        sarcasm=r.sarcasm,
                        hostility=r.hostility,
                        source=r.source,
                        group=r.group,
                        uid=r.uid,
                        subtype=r.subtype,
                        earlier=r.earlier,
                    )
                )
            else:
                teacher_rows.append(r)
        print(f"  [KD] Clean-to-Cloaked Cross-View KD active on {n_mapped}/{n} cloaked rows", flush=True)

    cache_root = Path(str(kd_cache_dir)).expanduser() if kd_cache_dir else None
    rows_sha1 = None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
        h_rows = hashlib.sha1()
        for r in teacher_rows:
            h_rows.update(
                f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
                f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
            )
        rows_sha1 = h_rows.hexdigest()

    acc_emo = np.zeros((n, 7), dtype=np.float64)
    acc_sarc = np.zeros((n, 3), dtype=np.float64)
    acc_host = np.zeros((n, 3), dtype=np.float64)
    acc_surf = np.zeros((n,), dtype=np.float64)
    acc_hint = None
    hint_w_sum = 0.0
    per_teacher_bin = []
    k = len(teacher_paths)
    if teacher_weights and len(teacher_weights) == k:
        ws = np.asarray(teacher_weights, dtype=np.float64)
        ws = ws / ws.sum()
    else:
        ws = np.full((k,), 1.0 / k, dtype=np.float64)
    for ti, tp in enumerate(teacher_paths):
        t0 = time.monotonic()
        cache_path = None
        safe_name = ""
        key_hex = ""
        t_has_hint = False
        if cache_root is not None and rows_sha1 is not None:
            tp_p = Path(str(tp))
            meta_p = tp_p / "metadata.json"
            w_p = tp_p / "model.safetensors"
            if not w_p.exists():
                w_p = tp_p / "pytorch_model.bin"
            if meta_p.exists() and w_p.exists():
                try:
                    t_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    st = os.stat(os.path.realpath(str(w_p)))
                    t_has_hint = bool(t_meta.get("use_v13_hint", False))
                    key_obj = {
                        "v": 1,
                        "teacher_basename": tp_p.name,
                        "weights_size": int(st.st_size),
                        "weights_mtime_ns": int(st.st_mtime_ns),
                        "t_max_len": int(t_meta.get("max_length", MAX_LEN)),
                        "t_cldr": bool(t_meta.get("cldr_emoji", False)),
                        "n_rows": n,
                        "rows_sha1": rows_sha1,
                        "clean_view_kd": bool(clean_reply_map),
                        "collect_hints": bool(collect_hints),
                        "phase": "all_train",
                    }
                    key_hex = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", tp_p.name)
                    cache_path = cache_root / f"{safe_name}_{key_hex}.npz"
                except Exception as exc:
                    print(f"  [KD CACHE WARN] Failed to fingerprint {tp}: {exc}; computing fresh.", flush=True)
                    cache_path = None

        el = sl = hl = fl = ht = None
        cache_hit = False
        if cache_path is not None and cache_path.is_file():
            try:
                with np.load(str(cache_path)) as z:
                    c_el = z["emo"].astype(np.float32)
                    c_sl = z["sarc"].astype(np.float32)
                    c_hl = z["host"].astype(np.float32)
                    c_fl = z["surf"].astype(np.float32)
                    c_ht = z["hint"].astype(np.float32) if (collect_hints and "hint" in z.files) else None
                shapes_ok = (
                    c_el.shape == (n, 7)
                    and c_sl.shape == (n, 3)
                    and c_hl.shape == (n, 3)
                    and c_fl.shape == (n,)
                    and (not (collect_hints and t_has_hint) or (c_ht is not None and c_ht.shape[0] == n))
                )
                if shapes_ok and np.isfinite(c_fl).all():
                    el, sl, hl, fl, ht = c_el, c_sl, c_hl, c_fl, c_ht
                    cache_hit = True
                    print(
                        f"  [KD CACHE HIT] Teacher {ti + 1}/{k} (w={ws[ti]:.3f}): {cache_path.name} "
                        f"loaded in {time.monotonic() - t0:.2f}s",
                        flush=True,
                    )
                else:
                    print(f"  [KD CACHE WARN] Shape/finite mismatch in {cache_path.name}; recomputing.", flush=True)
            except Exception as exc:
                print(f"  [KD CACHE WARN] Corrupt cache {cache_path.name} ({exc}); recomputing.", flush=True)

        if not cache_hit:
            print(f"  [KD] Precomputing teacher {ti + 1}/{k} (w={ws[ti]:.3f}): {tp} ...", flush=True)
            pred = GeminiPredictor(str(tp), device=device)
            t_packed = pack_rows_mixed_emoji(
                pred.tok,
                teacher_rows,
                max_len=int(pred.meta.get("max_length", MAX_LEN)),
                cldr_emoji=pred.cldr_emoji,
            )
            if collect_hints:
                el, sl, hl, fl, ht = eval_logits(pred.net, t_packed, pred.device, batch_size=batch_size, return_hints=True)
            else:
                el, sl, hl, fl = eval_logits(pred.net, t_packed, pred.device, batch_size=batch_size)
                ht = None
            if sl.shape[1] != 3 or hl.shape[1] != 3 or fl is None:
                raise ValueError(f"Teacher {tp} must have 3 sarcasm heads, 3 hostility heads, and surface head (fv>=5)")
            del pred, t_packed
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            if cache_path is not None:
                tmp_p = cache_root / f".{safe_name}_{key_hex}.{os.getpid()}.tmp.npz"
                try:
                    save_dict = {
                        "emo": el.astype(np.float32),
                        "sarc": sl.astype(np.float32),
                        "host": hl.astype(np.float32),
                        "surf": fl.astype(np.float32),
                    }
                    if ht is not None:
                        save_dict["hint"] = ht.astype(np.float32)
                    np.savez(str(tmp_p), **save_dict)
                    os.replace(str(tmp_p), str(cache_path))
                    mb = cache_path.stat().st_size / (1024 ** 2)
                    print(f"  [KD CACHE SAVE] {cache_path.name} ({mb:.1f} MB)", flush=True)
                except Exception as exc:
                    print(f"  [KD CACHE WARN] Failed to save {cache_path.name}: {exc}", flush=True)
                    try:
                        tmp_p.unlink(missing_ok=True)
                    except OSError:
                        pass
            print(f"  [KD] Teacher {ti + 1}/{k} done in {time.monotonic() - t0:.1f}s", flush=True)

        acc_emo += ws[ti] * el
        acc_sarc += ws[ti] * sl
        acc_host += ws[ti] * hl
        acc_surf += ws[ti] * fl
        if kd_agree_gate:
            per_teacher_bin.append(np.concatenate([sl, hl, fl[:, None]], axis=1))
        if ht is not None:
            if acc_hint is None:
                acc_hint = np.zeros_like(ht, dtype=np.float64)
            if acc_hint.shape == ht.shape:
                acc_hint += ws[ti] * ht
                hint_w_sum += float(ws[ti])

    valid = np.ones((n,), dtype=np.bool_)
    if exclude_prefixes:
        ex_tuple = tuple(exclude_prefixes)
        for i, r in enumerate(all_train):
            if r.group.startswith(ex_tuple):
                valid[i] = False
        print(f"  [KD] Excluded {int((~valid).sum())}/{n} rows matching prefixes {ex_tuple}", flush=True)

    out = {
        "emo": acc_emo.astype(np.float16),
        "sarc": acc_sarc.astype(np.float16),
        "host": acc_host.astype(np.float16),
        "surf": acc_surf.astype(np.float16),
        "valid": valid,
    }
    if kd_agree_gate and len(per_teacher_bin) >= 2:
        agree_w = compute_teacher_agreement_weights(per_teacher_bin, tau=kd_agree_tau, min_w=0.20)
        out["agree_w"] = agree_w
        print(
            f"  [KD] Teacher-agreement confidence gating active: mean_w={float(agree_w.mean()):.3f}, "
            f"p10={float(np.quantile(agree_w, 0.10)):.3f}",
            flush=True,
        )
    if acc_hint is not None and hint_w_sum > 0.0:
        out["hint"] = (acc_hint / hint_w_sum).astype(np.float16)
        print(f"  [KD] Aggregated teacher feature hints: shape={out['hint'].shape}", flush=True)
    if return_per_teacher:
        out["_per_teacher_bin"] = per_teacher_bin
    return out


def load_all_corpora(
    *,
    use_synth_v3: bool = False,
    use_synth_v4: bool = False,
    use_synth_v5: bool = False,
    use_synth_v6: bool = False,
    use_synth_v7: bool = False,
    use_synth_v8: bool = False,
    use_synth_v9: bool = False,
    use_synth_v10: bool = False,
    use_synth_v11: bool = False,
    use_synth_v12: bool = False,
    no_nc_corpora: bool = False,
    toy_hybrid_nc: bool = False,
    no_cold: bool = False,
    no_swsr: bool = False,
    clean_cold: bool = False,
    cold_clean_v2_dir: str = None,
    swsr_clean_csv: str = None,
    glyph_aug: bool = False,
    glyph_aug_v12: bool = False,
    vocab_file: Path = None,
    with_event: bool = False,
    ctx_invariance: bool = False,
    homophone_aug: bool = False,
    social_boost: bool = False,
    phonetic_boost: bool = False,
    seed: int = 42,
):
    raw = Path("data/raw")
    data_root = raw.parent
    wb = weibo()

    ts_train = topic_data(raw / "to-sarcasm-train.json")
    ts_dev = topic_data(raw / "to-sarcasm-dev.json")
    ci_train = ciron(raw / "ciron-train.tsv")
    ci_dev = ciron(raw / "ciron-dev.tsv")

    ccac_splits, _ = ccac_dataset()
    ccac_train = [
        Row(title, rev, -1, y, -1, "ccac", str(tid), f"ccac_{i}")
        for i, (tid, title, rev, y) in enumerate(ccac_splits["train"])
    ]
    ccac_select = [
        Row(title, rev, -1, y, -1, "ccac", str(tid), f"ccac_s_{i}")
        for i, (tid, title, rev, y) in enumerate(ccac_splits["select"])
    ]
    ccac_cal = [
        Row(title, rev, -1, y, -1, "ccac", str(tid), f"ccac_c_{i}")
        for i, (tid, title, rev, y) in enumerate(ccac_splits["cal"])
    ]

    if use_synth_v12:
        contrastive = build_yanwai_v12_rows(include_social_v6=social_boost)
    elif use_synth_v11:
        contrastive = build_yanwai_v11_rows(include_social_v6=social_boost)
    elif use_synth_v10:
        contrastive = build_yanwai_v10_rows(include_social_v6=social_boost)
    elif use_synth_v9:
        contrastive = build_yanwai_v9_rows(include_social_v6=social_boost)
    elif use_synth_v8:
        contrastive = build_yanwai_v8_rows(include_social_v6=social_boost)
    elif use_synth_v7:
        contrastive = build_yanwai_v7_rows(include_social_v6=social_boost)
    elif use_synth_v6:
        contrastive = build_yanwai_v6_rows(include_social_v6=social_boost)
    elif use_synth_v5:
        contrastive = build_yanwai_v5_rows()
    elif use_synth_v4:
        contrastive = build_yanwai_v2_rows()
    elif use_synth_v3:
        contrastive = build_v3_contrastive_rows()
    else:
        contrastive = build_contrastive_rows()

    # Anti-leakage check against all natural test splits + external eval benchmarks
    test_replies = set()
    for r in wb["test"] + topic_data(raw / "to-sarcasm-test.json") + ciron(raw / "ciron-test.tsv"):
        test_replies.add(norm(r.reply))
    for _, _, rev, _ in ccac_splits["test"]:
        test_replies.add(norm(rev))
    if not no_nc_corpora and not toy_hybrid_nc:
        sp = split_data(raw, include_test=True)
        for r in sp["test"]:
            test_replies.add(norm(r.reply))
        for t, _ in comments("1000_for_test.csv"):
            test_replies.add(norm(t))
    else:
        forbidden_eval = _load_forbidden_eval_texts(data_root)
        # Check contrastive against COLD test & ToxiCN test (SCCD generic 1-word fillers audited separately)
        cold_test_p = data_root / "cold" / "COLDataset" / "test.csv"
        if cold_test_p.exists():
            with open(cold_test_p, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    t = norm(r.get("TEXT", ""))
                    if len(t) >= 4:
                        test_replies.add(t)
        if toy_hybrid_nc:
            sp = split_data(raw, include_test=True)
            for r in sp["test"]:
                t = norm(r.reply)
                if t:
                    test_replies.add(t)
                    forbidden_eval.add(t)
            for t_raw, _ in comments("1000_for_test.csv"):
                t = norm(t_raw)
                if t:
                    test_replies.add(t)
                    forbidden_eval.add(t)

    leaks = [r.reply for r in contrastive if norm(r.reply) in test_replies]
    if leaks:
        raise ValueError(f"Contrastive leakage detected against natural test splits: {leaks[:3]}")

    aug_rng = np.random.default_rng(seed + 606)

    if no_nc_corpora or toy_hybrid_nc:
        mode_tag = "TOY-HYBRID-NC MODE (Full v12/v13 + 0/0-filtered NC ToxiCN/CMMA/Comment1000)" if toy_hybrid_nc else "COMMERCIAL-CLEAN MODE (Excluding CC BY-NC corpora)"
        print(
            f"  [{mode_tag}] "
            f"(no_cold={no_cold}, no_swsr={no_swsr}, clean_cold={clean_cold}, cold_clean_v2={cold_clean_v2_dir}, swsr_clean={swsr_clean_csv})",
            flush=True,
        )
        cold_sp = (
            {"train": [], "select": [], "cal": [], "soft_meta": {}}
            if no_cold
            else _load_cold_splits(data_root, forbidden_eval, clean_cold=clean_cold, cold_clean_v2_dir=cold_clean_v2_dir)
        )
        swsr_sp = (
            {"train": [], "train_ctx": [], "select": [], "select_ctx": [], "cal": [], "cal_ctx": [], "soft_meta": {}}
            if no_swsr
            else _load_swsr_splits(data_root, forbidden_eval, swsr_clean_csv=swsr_clean_csv)
        )
        soft_meta = {}
        soft_meta.update(cold_sp.get("soft_meta", {}))
        soft_meta.update(swsr_sp.get("soft_meta", {}))

        out = {
            "train": {
                "nlpcc": wb["train"],
                "ccac": ccac_train,
                "tosarcasm": ts_train,
                "ciron": ci_train,
                "contrastive": contrastive,
            },
            "select": {
                "nlpcc": wb["dev"],
                "ccac": ccac_select,
                "tosarcasm": ts_dev,
                "ciron": ci_dev,
            },
            "cal": {
                "nlpcc": wb["dev"],
                "ccac": ccac_cal,
                "tosarcasm": ts_dev,
                "ciron": ci_dev,
            },
            "soft_meta": soft_meta,
        }
        if swsr_sp["train"]:
            out["train"]["swsr"] = swsr_sp["train"]
        if swsr_sp["train_ctx"]:
            out["train"]["swsr_ctx"] = swsr_sp["train_ctx"]
        if swsr_sp["select"]:
            out["select"]["swsr"] = swsr_sp["select"]
        if swsr_sp["select_ctx"]:
            out["select"]["swsr_ctx"] = swsr_sp["select_ctx"]
        if swsr_sp["cal"]:
            out["cal"]["swsr"] = swsr_sp["cal"]
        if swsr_sp["cal_ctx"]:
            out["cal"]["swsr_ctx"] = swsr_sp["cal_ctx"]
        if cold_sp["train"]:
            out["train"]["cold"] = cold_sp["train"]
        if cold_sp["select"]:
            out["select"]["cold"] = cold_sp["select"]
        if cold_sp["cal"]:
            out["cal"]["cold"] = cold_sp["cal"]
        if with_event:
            ev_tr, ev_cal = build_event_rows(include_v6=True)
            if use_synth_v12:
                ev12_tr, ev12_cal = build_yanwai_v12_event_rows()
                ev_tr = ev_tr + ev12_tr
                ev_cal = ev_cal + ev12_cal
            elif use_synth_v11:
                ev11_tr, ev11_cal = build_yanwai_v11_event_rows()
                ev_tr = ev_tr + ev11_tr
                ev_cal = ev_cal + ev11_cal
            elif use_synth_v10:
                ev10_tr, ev10_cal = build_yanwai_v10_event_rows()
                ev_tr = ev_tr + ev10_tr
                ev_cal = ev_cal + ev10_cal
            ev_leaks = [r.reply for r in ev_tr + ev_cal if norm(r.reply) in test_replies]
            if ev_leaks:
                raise ValueError(f"Event synthesis leakage detected against natural test splits: {ev_leaks[:3]}")
            out["train"]["event"] = ev_tr
            out["select"]["event"] = ev_cal
            out["cal"]["event"] = ev_cal

        if ctx_invariance:
            train_ctx_src = wb["train"] + ci_train + cold_sp["train"]
            dev_ctx_src = wb["dev"] + ci_dev
            if cold_sp["train"]:
                out["train"]["cold_ctx"] = _build_cold_ctx_invariance_rows(
                    cold_sp["train"],
                    train_ctx_src,
                    wb["train"],
                    aug_rng,
                    tag="v12ctx_tr" if use_synth_v12 else "v11ctx_tr",
                    max_cold=5200 if cold_clean_v2_dir else (4500 if clean_cold else 7500),
                    max_short_benign=1600 if (clean_cold or cold_clean_v2_dir) else 1400,
                    soft_meta=soft_meta,
                )
            else:
                out["train"]["cold_ctx"] = _build_cold_ctx_invariance_rows(
                    [],
                    train_ctx_src + swsr_sp["train"],
                    wb["train"],
                    aug_rng,
                    tag="v12ctx_tr" if use_synth_v12 else "v11ctx_tr",
                    max_cold=0,
                    max_short_benign=1600,
                    soft_meta=soft_meta,
                )
            if cold_sp["select"]:
                out["select"]["cold_ctx"] = _build_cold_ctx_invariance_rows(
                    cold_sp["select"],
                    dev_ctx_src,
                    wb["dev"],
                    aug_rng,
                    tag="v11ctx_sel",
                    max_cold=1800,
                    max_short_benign=300,
                )
            if cold_sp["cal"]:
                out["cal"]["cold_ctx"] = _build_cold_ctx_invariance_rows(
                    cold_sp["cal"],
                    dev_ctx_src,
                    wb["dev"],
                    aug_rng,
                    tag="v11ctx_cal",
                    max_cold=1800,
                    max_short_benign=300,
                )
            # Clean contextualized NLPCC dev benign negatives for honest social threshold calibration (#6/#8)
            out["select"]["nlpcc_ctx_benign"] = _build_cold_ctx_invariance_rows(
                [],
                dev_ctx_src + swsr_sp["select"],
                wb["dev"],
                aug_rng,
                tag="v12_nlpcc_ctx_sel",
                max_cold=0,
                max_short_benign=1000,
            )

        if glyph_aug_v12:
            cloak_nat, cloak_con, clean_reply_map = build_v12_cloak_views(
                cold_sp["train"],
                swsr_sp["train_ctx"],
                contrastive,
                wb["train"],
                data_root,
                aug_rng,
                vocab_file=vocab_file,
                soft_meta=soft_meta,
            )
            print(
                f"  [v12 Algorithmic 7321-IDS Cloak Aug] nat={len(cloak_nat)} contrastive={len(cloak_con)} "
                f"clean_reply_map={len(clean_reply_map)}",
                flush=True,
            )
            out["train"]["cloak_nat"] = cloak_nat
            out["train"]["cloak_con"] = cloak_con
            out["clean_reply_map"] = clean_reply_map
        elif homophone_aug or glyph_aug:
            cloak_nat, cloak_con, clean_reply_map = _build_commercial_clean_cloak_views(
                cold_sp["train"],
                swsr_sp["train_ctx"],
                contrastive,
                data_root,
                aug_rng,
                use_glyph_aug=glyph_aug,
            )
            out["train"]["cloak_nat"] = cloak_nat
            out["train"]["cloak_con"] = cloak_con
            out["clean_reply_map"] = clean_reply_map

        if toy_hybrid_nc:
            # Merge NC academic corpora (ToxiCN + CMMA + Comment1000) with STRICT 0/0 eval-suite filtering!
            def _keep_clean_nc(rs):
                kept, dropped = [], 0
                for r in rs:
                    if norm(r.reply) in forbidden_eval or (r.previous and norm(r.previous) in forbidden_eval):
                        dropped += 1
                    else:
                        kept.append(r)
                return kept, dropped

            cm_tr, d1 = _keep_clean_nc([r for r in sp["train"] if r.source == "cmma"])
            cm_sel, d2 = _keep_clean_nc([r for r in sp["select"] if r.source == "cmma"])
            cm_cal, d3 = _keep_clean_nc([r for r in sp["cal"] if r.source == "cmma"])
            tx_tr, d4 = _keep_clean_nc([r for r in sp["train"] if r.source == "toxicn"])
            tx_sel, d5 = _keep_clean_nc([r for r in sp["select"] if r.source == "toxicn"])
            tx_cal, d6 = _keep_clean_nc([r for r in sp["cal"] if r.source == "toxicn"])
            c_pools = pools()
            c1k_tr, d7 = _keep_clean_nc([Row("", t, -1, y, -1, "comment1000", f"c1k_{i}", f"c1k_{i}") for i, (t, y) in enumerate(c_pools["train"])])
            c1k_cal, d8 = _keep_clean_nc([Row("", t, -1, y, -1, "comment1000", f"c1kc_{i}", f"c1kc_{i}") for i, (t, y) in enumerate(c_pools["cal"])])
            c1k_op, d9 = _keep_clean_nc([Row("", t, -1, y, -1, "comment1000", f"c1ko_{i}", f"c1ko_{i}") for i, (t, y) in enumerate(c_pools["op"])])
            tx_gen_tr, d10 = _keep_clean_nc(_load_toxicn_general_train(raw) if social_boost else [])
            out["train"]["cmma"] = cm_tr
            out["train"]["toxicn"] = tx_tr
            out["train"]["comment1000"] = c1k_tr
            out["select"]["cmma"] = cm_sel
            out["select"]["toxicn"] = tx_sel
            out["select"]["comment1000"] = c1k_op
            out["cal"]["cmma"] = cm_cal
            out["cal"]["toxicn"] = tx_cal
            out["cal"]["comment1000"] = c1k_cal
            out["cal"]["comment1000_op"] = c1k_op
            if tx_gen_tr:
                out["train"]["toxicn_gen"] = tx_gen_tr
            if ctx_invariance and tx_tr:
                tx_ctx_src = wb["train"] + ci_train + tx_tr
                dev_ctx_src = wb["dev"] + ci_dev
                out["train"]["toxicn_ctx"] = _build_ctx_invariance_rows(
                    tx_tr, tx_ctx_src, wb["train"], aug_rng, tag="toy_txctx_tr",
                    max_tx=len(tx_tr), max_short_benign=900, tx_gen_rows=tx_gen_tr or None,
                )
                out["select"]["toxicn_ctx"] = _build_ctx_invariance_rows(
                    tx_sel, dev_ctx_src, wb["dev"], aug_rng, tag="toy_txctx_sel", max_tx=len(tx_sel), max_short_benign=250
                )
                out["cal"]["toxicn_ctx"] = _build_ctx_invariance_rows(
                    tx_cal, dev_ctx_src, wb["dev"], aug_rng, tag="toy_txctx_cal", max_tx=len(tx_cal), max_short_benign=250
                )
            if social_boost and cm_tr:
                cm_ben_cands = [r for r in cm_tr if r.previous.strip() and r.sarcasm == 0 and r.emotion in (0, 1)]
                if cm_ben_cands:
                    pick_cm = aug_rng.choice(len(cm_ben_cands), size=min(1200, len(cm_ben_cands)), replace=False)
                    out["train"]["cmma_benign_ctx"] = [
                        Row(
                            previous=cm_ben_cands[i].previous, reply=cm_ben_cands[i].reply,
                            emotion=-1, sarcasm=-1, hostility=0, source="cmma_benign_ctx",
                            group=f"cmben_{j}", uid=f"cmben_{j}", subtype="benign", earlier=cm_ben_cands[i].earlier,
                        )
                        for j, i in enumerate(pick_cm)
                    ]
            if homophone_aug and tx_tr:
                tx_homo, con_homo, nc_clean_map = _build_homophone_aug_rows(
                    tx_tr, contrastive, raw, aug_rng,
                    max_tx=min(4200, len(tx_tr)), max_con=1400,
                    tx_ctx_rows=out["train"].get("toxicn_ctx") if phonetic_boost else None,
                    max_tx_ctx=1600 if phonetic_boost else 0,
                    tx_gen_rows=tx_gen_tr if phonetic_boost else None,
                    max_tx_gen=450 if phonetic_boost else 0,
                    heavy_mix=phonetic_boost, v10_curriculum=True,
                )
                out["train"]["toxicn_homo"] = tx_homo
                out["train"]["contrastive_homo"] = con_homo
                out.setdefault("clean_reply_map", {}).update(nc_clean_map)
            print(
                f"  [TOY-HYBRID-NC 0/0 Filtered] cmma={len(cm_tr)} toxicn={len(tx_tr)} toxicn_gen={len(tx_gen_tr)} "
                f"c1000={len(c1k_tr)} (dropped_overlap={d1+d2+d3+d4+d5+d6+d7+d8+d9+d10} vs COLD/SCCD/ToxiCloak/tox-test)",
                flush=True,
            )
        return out

    cm_train = [r for r in sp["train"] if r.source == "cmma"]
    cm_select = [r for r in sp["select"] if r.source == "cmma"]
    cm_cal = [r for r in sp["cal"] if r.source == "cmma"]
    tx_train = [r for r in sp["train"] if r.source == "toxicn"]
    tx_select = [r for r in sp["select"] if r.source == "toxicn"]
    tx_cal = [r for r in sp["cal"] if r.source == "toxicn"]

    c_pools = pools()
    c1000_train = [Row("", t, -1, y, -1, "comment1000", f"c1k_{i}", f"c1k_{i}") for i, (t, y) in enumerate(c_pools["train"])]
    c1000_cal = [Row("", t, -1, y, -1, "comment1000", f"c1kc_{i}", f"c1kc_{i}") for i, (t, y) in enumerate(c_pools["cal"])]
    c1000_op = [Row("", t, -1, y, -1, "comment1000", f"c1ko_{i}", f"c1ko_{i}") for i, (t, y) in enumerate(c_pools["op"])]

    out = {
        "train": {
            "nlpcc": wb["train"],
            "cmma": cm_train,
            "toxicn": tx_train,
            "ccac": ccac_train,
            "tosarcasm": ts_train,
            "ciron": ci_train,
            "comment1000": c1000_train,
            "contrastive": contrastive,
        },
        "select": {
            "nlpcc": wb["dev"],
            "cmma": cm_select,
            "toxicn": tx_select,
            "ccac": ccac_select,
            "tosarcasm": ts_dev,
            "ciron": ci_dev,
            "comment1000": c1000_op,
        },
        "cal": {
            "nlpcc": wb["dev"],
            "cmma": cm_cal,
            "toxicn": tx_cal,
            "ccac": ccac_cal,
            "tosarcasm": ts_dev,
            "ciron": ci_dev,
            "comment1000": c1000_cal,
            "comment1000_op": c1000_op,
        },
    }
    if with_event:
        ev_tr, ev_cal = build_event_rows(include_v6=(use_synth_v6 or use_synth_v7 or use_synth_v8 or use_synth_v9 or use_synth_v10 or use_synth_v11))
        if use_synth_v11:
            ev11_tr, ev11_cal = build_yanwai_v11_event_rows()
            ev_tr = ev_tr + ev11_tr
            ev_cal = ev_cal + ev11_cal
        elif use_synth_v10:
            ev10_tr, ev10_cal = build_yanwai_v10_event_rows()
            ev_tr = ev_tr + ev10_tr
            ev_cal = ev_cal + ev10_cal
        elif use_synth_v9:
            ev9_tr, ev9_cal = build_yanwai_v9_event_rows()
            ev_tr = ev_tr + ev9_tr
            ev_cal = ev_cal + ev9_cal
        elif use_synth_v8:
            ev8_tr, ev8_cal = build_yanwai_v8_event_rows()
            ev_tr = ev_tr + ev8_tr
            ev_cal = ev_cal + ev8_cal
        ev_leaks = [r.reply for r in ev_tr + ev_cal if norm(r.reply) in test_replies]
        if ev_leaks:
            raise ValueError(f"Event synthesis leakage detected against natural test splits: {ev_leaks[:3]}")
        out["train"]["event"] = ev_tr
        out["select"]["event"] = ev_cal
        out["cal"]["event"] = ev_cal

    tx_gen_train = _load_toxicn_general_train(raw) if social_boost else []
    if tx_gen_train:
        out["train"]["toxicn_gen"] = tx_gen_train

    if ctx_invariance:
        train_ctx_src = wb["train"] + ci_train + tx_train
        dev_ctx_src = wb["dev"] + ci_dev
        out["train"]["toxicn_ctx"] = _build_ctx_invariance_rows(
            tx_train,
            train_ctx_src,
            wb["train"],
            aug_rng,
            tag="v6ctx_tr",
            max_tx=len(tx_train) if social_boost else 2400,
            max_short_benign=900 if social_boost else 600,
            tx_gen_rows=tx_gen_train if social_boost else None,
        )
        out["select"]["toxicn_ctx"] = _build_ctx_invariance_rows(
            tx_select,
            dev_ctx_src,
            wb["dev"],
            aug_rng,
            tag="v6ctx_sel",
            max_tx=len(tx_select),
            max_short_benign=250,
        )
        out["cal"]["toxicn_ctx"] = _build_ctx_invariance_rows(
            tx_cal,
            dev_ctx_src,
            wb["dev"],
            aug_rng,
            tag="v6ctx_cal",
            max_tx=len(tx_cal),
            max_short_benign=250,
        )
    if social_boost:
        # Real natural multi-turn benign dialogues (CMMA non-sarcastic neutral/joy) -> anchor low social FPR!
        cm_ben_cands = [
            r for r in cm_train
            if r.previous.strip() and r.sarcasm == 0 and r.emotion in (0, 1)
        ]
        if cm_ben_cands:
            pick_cm = aug_rng.choice(len(cm_ben_cands), size=min(1200, len(cm_ben_cands)), replace=False)
            out["train"]["cmma_benign_ctx"] = [
                Row(
                    previous=cm_ben_cands[i].previous,
                    reply=cm_ben_cands[i].reply,
                    emotion=-1,
                    sarcasm=-1,
                    hostility=0,
                    source="cmma_benign_ctx",
                    group=f"cmben_{j}",
                    uid=f"cmben_{j}",
                    subtype="benign",
                    earlier=cm_ben_cands[i].earlier,
                )
                for j, i in enumerate(pick_cm)
            ]
    if homophone_aug:
        tx_homo, con_homo, clean_reply_map = _build_homophone_aug_rows(
            tx_train,
            contrastive,
            raw,
            aug_rng,
            max_tx=4200 if (phonetic_boost and (use_synth_v10 or use_synth_v11)) else (2800 if phonetic_boost else (1600 if social_boost else 2500)),
            max_con=1400 if (phonetic_boost and (use_synth_v10 or use_synth_v11)) else (1150 if (phonetic_boost and use_synth_v9) else (1000 if (phonetic_boost and use_synth_v8) else (800 if phonetic_boost else (500 if social_boost else 650)))),
            tx_ctx_rows=out["train"].get("toxicn_ctx") if phonetic_boost else None,
            max_tx_ctx=1600 if (phonetic_boost and (use_synth_v10 or use_synth_v11)) else (1200 if phonetic_boost else 0),
            tx_gen_rows=tx_gen_train if phonetic_boost else None,
            max_tx_gen=450 if (phonetic_boost and (use_synth_v10 or use_synth_v11)) else (350 if phonetic_boost else 0),
            heavy_mix=phonetic_boost,
            v10_curriculum=(use_synth_v10 or use_synth_v11),
        )
        out["train"]["toxicn_homo"] = tx_homo
        out["train"]["contrastive_homo"] = con_homo
        out["clean_reply_map"] = clean_reply_map
    return out


def sample_epoch_indices(
    train_pools,
    offsets,
    rng: np.random.Generator,
    contrastive_repeats: int = 10,
    warm_boost_new: bool = False,
    event_repeats: int = 16,
    clean_cold: bool = False,
    v13_extra_repeats: int = 3,
    v13_ctx_flip_repeats: int = 1,
    v16_chat_repeats: int = 0,
    v17_pack_repeats: int = 2,
    v18_pack_repeats: int = 2,
    v18_mode_balance: bool = False,
    v18_min_chat_frac: float = 0.12,
    v18_min_event_frac: float = 0.06,
):
    """Balanced multi-source epoch sampling preventing any single corpus or class from drowning others."""
    idxs = []

    # 1. NLPCC: all non-neutral + random neutral
    nlpcc = train_pools["nlpcc"]
    off = offsets["nlpcc"]
    non_neut = [off + i for i, r in enumerate(nlpcc) if r.emotion != 0]
    neut = [off + i for i, r in enumerate(nlpcc) if r.emotion == 0]
    neut_cap = 6500 if "cmma" not in train_pools else 5500
    chosen_neut = rng.choice(neut, size=min(neut_cap, len(neut)), replace=False).tolist()
    idxs.extend(non_neut + chosen_neut)

    # 2. CMMA (legacy) OR Apache-2.0 COLD + MIT SWSR (commercial-clean)
    if "cmma" in train_pools:
        off = offsets["cmma"]
        idxs.extend(range(off, off + len(train_pools["cmma"])))
    if "toxicn" in train_pools:
        off = offsets["toxicn"]
        idxs.extend(range(off, off + len(train_pools["toxicn"])))
    if "cold" in train_pools:
        cold = train_pools["cold"]
        off = offsets["cold"]
        c_off = [off + i for i, r in enumerate(cold) if r.source == "cold_offense"]
        c_ben = [off + i for i, r in enumerate(cold) if r.source == "cold_benign"]
        k_pos = min(6000 if clean_cold else 7500, len(c_off))
        k_neg = min(6400 if clean_cold else 7500, len(c_ben))
        if not clean_cold:
            k_pos = k_neg = min(k_pos, k_neg)
        if k_pos > 0 and k_neg > 0:
            idxs.extend(rng.choice(c_off, size=k_pos, replace=False).tolist())
            idxs.extend(rng.choice(c_ben, size=k_neg, replace=False).tolist())
    if "swsr_ctx" in train_pools:
        off = offsets["swsr_ctx"]
        idxs.extend(range(off, off + len(train_pools["swsr_ctx"])))
    if "swsr" in train_pools:
        swsr = train_pools["swsr"]
        off = offsets["swsr"]
        k_sw = min(5500 if clean_cold else 3600, len(swsr))
        if k_sw > 0:
            idxs.extend((off + rng.choice(len(swsr), size=k_sw, replace=False)).tolist())

    # 4. CCAC: balanced 50/50 (all ~3,424 neg + 3,424 random pos = 6,848)
    ccac = train_pools["ccac"]
    off = offsets["ccac"]
    cc_neg = [off + i for i, r in enumerate(ccac) if r.sarcasm == 0]
    cc_pos = [off + i for i, r in enumerate(ccac) if r.sarcasm == 1]
    chosen_pos = rng.choice(cc_pos, size=min(len(cc_neg), len(cc_pos)), replace=False).tolist()
    idxs.extend(cc_neg + chosen_pos)

    # 5. ToSarcasm: x2 (~5,850) to balance against CCAC and prevent forgetting
    off = offsets["tosarcasm"]
    ts_range = list(range(off, off + len(train_pools["tosarcasm"])))
    idxs.extend(ts_range * 2)

    # 6. CIRON: all 774 pos + 3,226 random neg = 4,000
    ciron_rs = train_pools["ciron"]
    off = offsets["ciron"]
    ci_pos = [off + i for i, r in enumerate(ciron_rs) if r.sarcasm == 1]
    ci_neg = [off + i for i, r in enumerate(ciron_rs) if r.sarcasm == 0]
    idxs.extend(ci_pos + rng.choice(ci_neg, size=min(3226, len(ci_neg)), replace=False).tolist())

    # 7. Comment1000 (legacy only)
    if "comment1000" in train_pools:
        off = offsets["comment1000"]
        c1_range = list(range(off, off + len(train_pools["comment1000"])))
        idxs.extend(c1_range * 2)

    # 8. Contrastive curriculum
    off = offsets["contrastive"]
    con_rows = train_pools["contrastive"]
    if "event" in train_pools and warm_boost_new:
        has_comfort = any(r.subtype == "comfort_warm" for r in con_rows)
        for i, r in enumerate(con_rows):
            rep = max(12, contrastive_repeats * 5) if (has_comfort and r.subtype == "comfort_warm") else contrastive_repeats
            idxs.extend([off + i] * rep)
    elif warm_boost_new:
        has_v4 = any(r.group.startswith("v4_") for r in con_rows)
        if has_v4:
            old_rep = max(2, contrastive_repeats - 3)
            new_rep = contrastive_repeats + 5
            for i, r in enumerate(con_rows):
                rep = new_rep if r.group.startswith("v4_") else old_rep
                idxs.extend([off + i] * rep)
        else:
            new_prefixes = ("c_short_ctx_", "c_long_tail_", "c_earlier_", "c_short_emo_")
            old_rep = max(6, contrastive_repeats - 4)
            new_rep = contrastive_repeats + 6
            for i, r in enumerate(con_rows):
                rep = new_rep if r.group.startswith(new_prefixes) else old_rep
                idxs.extend([off + i] * rep)
    else:
        v11_1_focus = {
            "v11_antibias_neg",
            "v11_antibias_ctx_neg",
            "v11_group_attack_pos",
            "v11_bare_benign_neg",
            "v11_ascii_slur_pos",
            "v11_ascii_benign_neg",
            "v11_colloq_cb_surf_pos",
            "v11_colloq_cb_impl_pos",
            "v11_colloq_cb_benign_neg",
            "v11_simple_care_neg",
            "v11_simple_control_pos",
        } | set(V12_FOCUS_SUBTYPES)
        if clean_cold or any(r.subtype in v11_1_focus for r in con_rows):
            focus_rep = max(contrastive_repeats + 4, int(round(contrastive_repeats * 1.5)))
            for i, r in enumerate(con_rows):
                rep = focus_rep if r.subtype in v11_1_focus else contrastive_repeats
                idxs.extend([off + i] * rep)
        else:
            con_range = list(range(off, off + len(con_rows)))
            idxs.extend(con_range * contrastive_repeats)

    # 9. Narrative event curriculum (dedicated [MODE_EVENT] + event heads)
    if "event" in train_pools:
        off = offsets["event"]
        ev_range = list(range(off, off + len(train_pools["event"])))
        idxs.extend(ev_range * event_repeats)

    # 10. Context-invariance long-context hostility pool & social-boost natural pools
    if "toxicn_gen" in train_pools:
        off = offsets["toxicn_gen"]
        idxs.extend(list(range(off, off + len(train_pools["toxicn_gen"]))) * 2)
    if "toxicn_ctx" in train_pools:
        off = offsets["toxicn_ctx"]
        idxs.extend(range(off, off + len(train_pools["toxicn_ctx"])))
    if "cold_ctx" in train_pools:
        off = offsets["cold_ctx"]
        idxs.extend(range(off, off + len(train_pools["cold_ctx"])))
    if "cmma_benign_ctx" in train_pools:
        off = offsets["cmma_benign_ctx"]
        idxs.extend(range(off, off + len(train_pools["cmma_benign_ctx"])))

    # 11. General Mandarin homophone + visual glyph + split-char perturbation views
    if "toxicn_homo" in train_pools:
        off = offsets["toxicn_homo"]
        idxs.extend(range(off, off + len(train_pools["toxicn_homo"])))
    if "contrastive_homo" in train_pools:
        off = offsets["contrastive_homo"]
        ch_range = list(range(off, off + len(train_pools["contrastive_homo"])))
        idxs.extend(ch_range * 3)
    if "cloak_nat" in train_pools:
        off = offsets["cloak_nat"]
        idxs.extend(range(off, off + len(train_pools["cloak_nat"])))
    if "cloak_con" in train_pools:
        off = offsets["cloak_con"]
        cc_range = list(range(off, off + len(train_pools["cloak_con"])))
        idxs.extend(cc_range * 2)

    # 12. Opt-in v13 Frontier verified counterfactual & v16 multi-turn chat curriculum
    if "v13_extra" in train_pools and v13_extra_repeats > 0:
        off = offsets["v13_extra"]
        v13_rows = train_pools["v13_extra"]
        v13_cf_rep = max(int(v13_extra_repeats), int(v13_ctx_flip_repeats))
        chat_rep = int(v16_chat_repeats) if int(v16_chat_repeats) > 0 else 0
        if v13_cf_rep > int(v13_extra_repeats) or chat_rep > 0:
            for i, r in enumerate(v13_rows):
                st = r.subtype or ""
                is_chat = (r.previous or "").startswith(MODE_CHAT_TOKEN)
                is_cf = ("ctx_flip" in st) or ("v14v2_" in st)
                if is_chat and chat_rep > 0:
                    rep = chat_rep
                else:
                    rep = v13_cf_rep if is_cf else int(v13_extra_repeats)
                idxs.extend([off + i] * rep)
        else:
            v13_range = list(range(off, off + len(v13_rows)))
            idxs.extend(v13_range * int(v13_extra_repeats))

    # 13. Opt-in Yanwai v17 blindspot + Tier-A commercial-clean curriculum
    if "v17_pack" in train_pools and v17_pack_repeats > 0:
        off = offsets["v17_pack"]
        v17_range = list(range(off, off + len(train_pools["v17_pack"])))
        idxs.extend(v17_range * int(v17_pack_repeats))

    # 14. Opt-in Yanwai v18 frontier commercial-clean curriculum (stacks cleanly alongside v17_pack)
    if "v18_pack" in train_pools and v18_pack_repeats > 0:
        off = offsets["v18_pack"]
        v18_range = list(range(off, off + len(train_pools["v18_pack"])))
        idxs.extend(v18_range * int(v18_pack_repeats))

    # 15. Opt-in Yanwai v18 mode-balanced sampling floors for [MODE_CHAT] & [MODE_EVENT]
    if v18_mode_balance and (v18_min_chat_frac > 0.0 or v18_min_event_frac > 0.0):
        chat_pool = []
        event_pool = []
        for pname, prows in train_pools.items():
            poff = offsets[pname]
            for j_rel, r in enumerate(prows):
                prev_s = r.previous or ""
                if prev_s.startswith(MODE_CHAT_TOKEN):
                    chat_pool.append(poff + j_rel)
                elif (
                    r.source in ("event_synth", "v13_llm_cf_event")
                    or prev_s.startswith(MODE_EVENT_TOKEN)
                    or r.source.endswith("_event")
                ):
                    event_pool.append(poff + j_rel)
        chat_set = set(chat_pool)
        event_set = set(event_pool)
        cur_chat = sum(1 for gi in idxs if gi in chat_set)
        cur_event = sum(1 for gi in idxs if gi in event_set)
        n_base = len(idxs)
        f_chat = min(0.45, max(0.0, float(v18_min_chat_frac))) if chat_pool else 0.0
        f_event = min(0.35, max(0.0, float(v18_min_event_frac))) if event_pool else 0.0
        need_chat = 0
        need_event = 0
        for _ in range(5):
            n_tot = n_base + need_chat + need_event
            if f_chat > 0.0:
                need_chat = max(0, int(math.ceil(f_chat * n_tot)) - cur_chat)
            if f_event > 0.0:
                need_event = max(0, int(math.ceil(f_event * n_tot)) - cur_event)
        if need_chat > 0 and chat_pool:
            need_chat = min(need_chat, max(25000, 6 * len(chat_pool)))
            idxs.extend(rng.choice(chat_pool, size=need_chat, replace=(need_chat > len(chat_pool))).tolist())
        if need_event > 0 and event_pool:
            need_event = min(need_event, max(15000, 8 * len(event_pool)))
            idxs.extend(rng.choice(event_pool, size=need_event, replace=(need_event > len(event_pool))).tolist())

    return np.asarray(idxs, dtype=np.int64)


def run(args):
    t0 = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    )
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(6)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_from = getattr(args, "init_from", None)
    feature_version = int(getattr(args, "feature_version", 1))
    use_synth_v3 = bool(getattr(args, "synth_v3", False))
    use_synth_v4 = bool(getattr(args, "synth_v4", False))
    use_synth_v5 = bool(getattr(args, "synth_v5", False))
    use_synth_v6 = bool(getattr(args, "synth_v6", False))
    use_synth_v7 = bool(getattr(args, "synth_v7", False))
    use_synth_v8 = bool(getattr(args, "synth_v8", False))
    use_synth_v9 = bool(getattr(args, "synth_v9", False))
    use_synth_v10 = bool(getattr(args, "synth_v10", False))
    use_synth_v11 = bool(getattr(args, "synth_v11", False))
    use_synth_v12 = bool(getattr(args, "synth_v12", False))
    toy_hybrid_nc = bool(getattr(args, "toy_hybrid_nc", False))
    no_nc_corpora = bool(getattr(args, "no_nc_corpora", False)) and (not toy_hybrid_nc)
    no_cold = bool(getattr(args, "no_cold", False))
    no_swsr = bool(getattr(args, "no_swsr", False))
    clean_cold = bool(getattr(args, "clean_cold", False))
    cold_clean_v2_dir = getattr(args, "cold_clean_v2", None)
    swsr_clean_csv = getattr(args, "swsr_clean", None)
    no_cloak_aug = bool(getattr(args, "no_cloak_aug", False))
    use_glyph_aug = (not no_cloak_aug) and (bool(getattr(args, "glyph_aug", False)) or (feature_version >= 12))
    use_glyph_aug_v12 = (not no_cloak_aug) and bool(getattr(args, "glyph_aug_v12", False))
    clean_view_kd = bool(getattr(args, "clean_view_kd", False)) or use_synth_v10 or use_synth_v11 or use_synth_v12
    unstarved_noisy_or = bool(getattr(args, "unstarved_noisy_or", False))
    focal_gamma = float(getattr(args, "focal_gamma", 0.0))
    covert_route_weight = float(getattr(args, "covert_route_weight", 0.25))
    surf_route_weight = float(getattr(args, "surf_route_weight", 0.0))
    rdrop_weight = float(getattr(args, "rdrop_weight", 0.0))
    ctx_flip_margin_weight = float(getattr(args, "ctx_flip_margin_weight", 0.0))
    ctx_flip_every = max(1, int(getattr(args, "ctx_flip_every", 4)))
    ctx_flip_k = max(1, int(getattr(args, "ctx_flip_k", 6)))
    surf_inv_weight = float(getattr(args, "surf_inv_weight", 0.0))
    hint_kd_weight = float(getattr(args, "hint_kd_weight", 0.0))
    kd_agree_gate = bool(getattr(args, "kd_agree_gate", False))
    kd_temp_bin = float(getattr(args, "kd_temp_bin", 0.0))
    honest_cal = bool(getattr(args, "honest_cal", False))
    cal_cold_dev_fpr = float(getattr(args, "cal_cold_dev_fpr", 0.0))
    cal_stability_guard = bool(getattr(args, "cal_stability_guard", False))
    qat_int4_start_epoch = int(getattr(args, "qat_int4_start_epoch", 0))
    qat_block_size = max(16, int(getattr(args, "qat_block_size", 64)))
    qat_act_a8 = bool(getattr(args, "qat_act_a8", False))
    init_num_layers = int(getattr(args, "init_num_layers", 0))
    llama_pro_expand_layers = int(getattr(args, "llama_pro_expand_layers", 0))
    max_steps = int(getattr(args, "max_steps", 0))
    eval_cap = int(getattr(args, "eval_cap", 0))
    grad_accum = max(1, int(getattr(args, "grad_accum", 1)))
    grad_ckpt = bool(getattr(args, "grad_ckpt", False))
    # Shared fv=13 architecture ablation flags (backward-compatible with fv<=12)
    use_v13_glyph = not bool(getattr(args, "no_v13_glyph", False))
    use_v13_ascii = not bool(getattr(args, "no_v13_ascii", False))
    use_v13_dyn_gate = not bool(getattr(args, "no_v13_dyn_gate", False))
    use_v13_sym_xattn = not bool(getattr(args, "no_v13_sym_xattn", False))
    use_v13_hint = bool(getattr(args, "use_v13_hint", False)) or (hint_kd_weight > 0.0)
    use_v14_nonneg_py = not bool(getattr(args, "no_v14_nonneg_py", False))
    use_v14_sarc_bridge = not bool(getattr(args, "no_v14_sarc_bridge", False))
    use_v14_salience_pool = not bool(getattr(args, "no_v14_salience_pool", False))
    use_v15_loop_readout = not bool(getattr(args, "no_v15_loop_readout", False))
    use_v15_uploop = bool(getattr(args, "use_v15_uploop", False))
    v15_uploop_steps = max(2, int(getattr(args, "v15_uploop_steps", 2)))
    uploop_warm_lr_mult = float(getattr(args, "uploop_warm_lr_mult", 1.0))
    v15_r1_sarc_weight = float(getattr(args, "v15_r1_sarc_weight", 0.20))
    v15_r1_uploop_weight = float(getattr(args, "v15_r1_uploop_weight", 0.20))
    use_v16_speaker_contrast = not bool(getattr(args, "no_v16_speaker_contrast", False))
    _raw_cal_chat_frac = float(getattr(args, "cal_chat_frac", -1.0))
    cal_chat_frac = (0.05 if feature_version >= 16 else 0.0) if _raw_cal_chat_frac < 0.0 else _raw_cal_chat_frac
    v16_chat_repeats = int(getattr(args, "v16_chat_repeats", 0))
    use_v17_quote_attr = not bool(getattr(args, "no_v17_quote_attr", False))
    v17_pack_jsonl = list(getattr(args, "v17_pack_jsonl", None) or [])
    v17_pack_repeats = max(0, int(getattr(args, "v17_pack_repeats", 2)))
    v17_teacher_soft_jsonl = str(getattr(args, "v17_teacher_soft_jsonl", "") or "")
    v17_teacher_soft_weight = float(getattr(args, "v17_teacher_soft_weight", 0.35))
    v17_clean_anchor_weight = float(getattr(args, "v17_clean_anchor_weight", 0.25))
    use_v18_quote_py_suppress = not bool(getattr(args, "no_v18_quote_py_suppress", False))
    use_v18_k5_py = not bool(getattr(args, "no_v18_k5_py", False))
    v18_pack_jsonl = list(getattr(args, "v18_pack_jsonl", None) or [])
    v18_pack_repeats = max(0, int(getattr(args, "v18_pack_repeats", 2)))
    v18_teacher_soft_jsonl = str(getattr(args, "v18_teacher_soft_jsonl", "") or "")
    v18_teacher_soft_weight = float(getattr(args, "v18_teacher_soft_weight", 0.35))
    _raw_v18_anc_hid = float(getattr(args, "v18_clean_anchor_hidden_weight", -1.0))
    v18_clean_anchor_hidden_weight = (0.15 if feature_version >= 18 else 0.0) if _raw_v18_anc_hid < 0.0 else max(0.0, _raw_v18_anc_hid)
    v18_fuzzy_homo = bool(getattr(args, "v18_fuzzy_homo", False))
    v18_mode_balance = bool(getattr(args, "v18_mode_balance", False))
    v18_min_chat_frac = float(getattr(args, "v18_min_chat_frac", 0.12))
    v18_min_event_frac = float(getattr(args, "v18_min_event_frac", 0.06))
    v18_calguard_mode = str(getattr(args, "v18_calguard_mode", "legacy") or "legacy").strip().lower()
    v18_cal_max_fpr_sa = float(getattr(args, "v18_cal_max_fpr_sa", 0.055))
    v18_cal_max_fpr_so = float(getattr(args, "v18_cal_max_fpr_so", 0.055))
    v18_cal_max_fpr_ev = float(getattr(args, "v18_cal_max_fpr_ev", 0.050))
    v18_cal_max_fpr_chat = float(getattr(args, "v18_cal_max_fpr_chat", 0.010))
    py_d_model = int(getattr(args, "py_d_model", 0)) or None
    use_cldr_emoji = bool(getattr(args, "cldr_emoji", False))
    use_ctx_invariance = bool(getattr(args, "ctx_invariance", False))
    use_homophone_aug = (not no_cloak_aug) and bool(getattr(args, "homophone_aug", False))
    use_social_boost = bool(getattr(args, "social_boost", False))
    llrd = float(getattr(args, "llrd", 0.0))
    ortho_drop = float(getattr(args, "ortho_drop", 0.0))
    ema_decay = float(getattr(args, "ema", 0.0))
    homo_consist = float(getattr(args, "homo_consist", 0.0))
    online_homo_p = float(getattr(args, "online_homo_p", 0.0))
    py_aux_weight = float(getattr(args, "py_aux_weight", 0.25 if feature_version >= 9 else 0.0))
    teachers = list(getattr(args, "teachers", None) or [])
    teacher_weights = [float(x) for x in (getattr(args, "teacher_weights", None) or [])]
    kd_alpha = float(getattr(args, "kd_alpha", 0.35))
    kd_temp = float(getattr(args, "kd_temp", 2.0))
    kd_unlabeled_weight = float(getattr(args, "kd_unlabeled_weight", 0.20))
    kd_exclude_prefixes = list(getattr(args, "kd_exclude_prefixes", None) or [])
    kd_cache_dir = str(getattr(args, "kd_cache_dir", "") or "").strip()
    v13_extra_jsonl = list(getattr(args, "v13_extra_jsonl", None) or [])
    v13_extra_repeats = int(getattr(args, "v13_extra_repeats", 3))
    v13_ctx_flip_repeats = int(getattr(args, "v13_ctx_flip_repeats", 1))
    v13_external_kd_npz = list(getattr(args, "v13_external_kd_npz", None) or [])
    v13_external_kd_weights = [float(x) for x in (getattr(args, "v13_external_kd_weights", None) or [])]
    v13_kd_align_scale = not bool(getattr(args, "no_v13_kd_align_scale", False))
    v13_unlabeled_kd_jsonl = str(getattr(args, "v13_unlabeled_kd_jsonl", "") or "").strip()
    v13_unlabeled_kd_npz = str(getattr(args, "v13_unlabeled_kd_npz", "") or "").strip()
    v13_unlabeled_kd_weight = float(getattr(args, "v13_unlabeled_kd_weight", 0.30))
    v13_unlabeled_every = max(1, int(getattr(args, "v13_unlabeled_every", 2)))
    eval_half_epoch = bool(getattr(args, "eval_half_epoch", False))
    head_lr_mult = float(getattr(args, "head_lr_mult", 5.0))
    weight_decay = float(getattr(args, "weight_decay", 0.02))
    max_len = int(getattr(args, "max_len", MAX_LEN))
    with_event = bool(getattr(args, "with_event", False))
    event_repeats = int(getattr(args, "event_repeats", 16))
    bce_smooth = float(getattr(args, "bce_smooth", 0.0))
    if with_event and feature_version < 3:
        feature_version = 3
    print(
        f"[gemini_train] Device={device}, base={args.base}, init_from={init_from}, "
        f"feat_v={feature_version}, max_len={max_len}, synth_v11={use_synth_v11}, synth_v12={use_synth_v12}, "
        f"no_nc={no_nc_corpora}, no_cold={no_cold}, clean_cold={clean_cold}, cold_v2={cold_clean_v2_dir}, swsr_clean={swsr_clean_csv}, "
        f"glyph_aug={use_glyph_aug}, glyph_v12={use_glyph_aug_v12}, unstarved_or={unstarved_noisy_or}, "
        f"surf_rw={surf_route_weight}, cov_rw={covert_route_weight}, honest_cal={honest_cal} (cold_dev_fpr={cal_cold_dev_fpr}), "
        f"rdrop={rdrop_weight}, ctx_flip={ctx_flip_margin_weight}, surf_inv={surf_inv_weight}, hint_kd={hint_kd_weight}, "
        f"agree_gate={kd_agree_gate}, teachers={len(teachers)} (w={teacher_weights or 'uniform'}, kd_a={kd_alpha}, T={kd_temp}), "
        f"with_event={with_event}, ev_rep={event_repeats}, grad_accum={grad_accum}, grad_ckpt={grad_ckpt}, "
        f"max_steps={max_steps}, out={out_dir}, epochs={args.epochs}, lr={args.lr}",
        flush=True,
    )

    def _build_net(cfg_obj):
        sig_params = inspect.signature(GeminiToneNet.__init__).parameters
        extra_kw = {}
        if feature_version >= 13:
            for k_name, k_val in (
                ("use_v13_glyph", use_v13_glyph),
                ("use_v13_ascii", use_v13_ascii),
                ("use_v13_dyn_gate", use_v13_dyn_gate),
                ("use_v13_sym_xattn", use_v13_sym_xattn),
                ("use_v13_hint", use_v13_hint),
                ("py_d_model", py_d_model),
            ):
                if k_name in sig_params:
                    extra_kw[k_name] = k_val
        if feature_version >= 14:
            for k_name, k_val in (
                ("use_v14_nonneg_py", use_v14_nonneg_py),
                ("use_v14_sarc_bridge", use_v14_sarc_bridge),
                ("use_v14_salience_pool", use_v14_salience_pool),
            ):
                if k_name in sig_params:
                    extra_kw[k_name] = k_val
        if feature_version >= 15:
            for k_name, k_val in (
                ("use_v15_loop_readout", use_v15_loop_readout),
                ("use_v15_uploop", use_v15_uploop),
                ("v15_uploop_steps", v15_uploop_steps),
            ):
                if k_name in sig_params:
                    extra_kw[k_name] = k_val
        if feature_version >= 16:
            if "use_v16_speaker_contrast" in sig_params:
                extra_kw["use_v16_speaker_contrast"] = use_v16_speaker_contrast
        if feature_version >= 17:
            if "use_v17_quote_attr" in sig_params:
                extra_kw["use_v17_quote_attr"] = use_v17_quote_attr
        if feature_version >= 18:
            for k_name, k_val in (
                ("use_v18_quote_py_suppress", use_v18_quote_py_suppress),
                ("use_v18_k5_py", use_v18_k5_py),
            ):
                if k_name in sig_params:
                    extra_kw[k_name] = k_val
        return GeminiToneNet(
            cfg_obj,
            head_dim=args.head_dim,
            dropout=args.dropout,
            feature_version=feature_version,
            ortho_drop_p=ortho_drop,
            **extra_kw,
        )

    base_dir = Path(args.base)
    if init_from:
        init_dir = Path(init_from)
        init_meta = json.loads((init_dir / "metadata.json").read_text(encoding="utf-8"))
        src_fv = int(init_meta.get("feature_version", 1))
        feature_version = max(feature_version, src_fv)
        tok = BertTokenizerFast.from_pretrained(str(init_dir))
        vocab_now = tok.get_vocab()
        add_sp = []
        if feature_version >= 3 and MODE_EVENT_TOKEN not in vocab_now:
            add_sp.append(MODE_EVENT_TOKEN)
        if feature_version >= 16:
            for ct in V16_CHAT_TOKENS:
                if ct not in vocab_now:
                    add_sp.append(ct)
        if add_sp:
            existing_sp = list(
                getattr(tok, "additional_special_tokens", None)
                or getattr(tok, "extra_special_tokens", None)
                or []
            )
            merged_sp = list(dict.fromkeys(existing_sp + add_sp))
            tok.add_special_tokens({"additional_special_tokens": merged_sp})
        if feature_version >= 17:
            vocab_now = tok.get_vocab()
            add_q = [qt for qt in V17_CURLY_QUOTE_TOKENS if qt not in vocab_now]
            if add_q:
                tok.add_tokens(add_q)
        cfg = BertConfig.from_json_file(str(init_dir / "config.json"))
        cfg.vocab_size = len(tok)
        if device == "mps":
            cfg._attn_implementation = "eager"
        net = _build_net(cfg)
        load_warm_weights(net, load_file(str(init_dir / "model.safetensors")), tok)
        print(f"  Warm-started weights from {init_dir} (src_fv={src_fv} -> feat_v={feature_version})", flush=True)
    else:
        tok = BertTokenizerFast.from_pretrained(str(base_dir))
        sp_toks = SPECIAL_TOKENS_V16 if feature_version >= 16 else (SPECIAL_TOKENS_V3 if feature_version >= 3 else SPECIAL_EMOJI_TOKENS)
        tok.add_special_tokens({"additional_special_tokens": sp_toks})
        if feature_version >= 17:
            vocab_now = tok.get_vocab()
            add_q = [qt for qt in V17_CURLY_QUOTE_TOKENS if qt not in vocab_now]
            if add_q:
                tok.add_tokens(add_q)
        cfg = BertConfig.from_json_file(str(base_dir / "config.json"))
        cfg.vocab_size = len(tok)
        if device == "mps":
            cfg._attn_implementation = "eager"

        pretrained = BertModel.from_pretrained(str(base_dir), add_pooling_layer=False)
        pretrained.resize_token_embeddings(len(tok))
        if init_num_layers > 0 and init_num_layers < int(cfg.num_hidden_layers):
            src_l = int(cfg.num_hidden_layers)
            dst_l = int(init_num_layers)
            if dst_l == 1:
                keep_idx = [src_l - 1]
            else:
                keep_idx = [int(round(i * (src_l - 1) / (dst_l - 1))) for i in range(dst_l)]
            pretrained.encoder.layer = torch.nn.ModuleList([pretrained.encoder.layer[i] for i in keep_idx])
            cfg.num_hidden_layers = dst_l
            pretrained.config.num_hidden_layers = dst_l
            print(f"  [Layer-Pruned Init] Sliced {base_dir.name} {src_l}L -> {dst_l}L keeping layers {keep_idx}", flush=True)
        elif llama_pro_expand_layers > int(cfg.num_hidden_layers):
            import copy as _copy

            src_l = int(cfg.num_hidden_layers)
            dst_l = int(llama_pro_expand_layers)
            n_add = dst_l - src_l
            # Interleave zero-init identity residual blocks evenly across parent layers (LLaMA-Pro)
            # Distribute n_add insertions at positions ceil((j+1) * src_l / n_add) - 1
            insert_after = {}
            for j in range(n_add):
                parent_i = min(src_l - 1, max(0, int(math.ceil((j + 1) * src_l / n_add)) - 1))
                insert_after[parent_i] = insert_after.get(parent_i, 0) + 1
            new_layers = []
            expanded_slots = []
            for i in range(src_l):
                new_layers.append(pretrained.encoder.layer[i])
                for _ in range(insert_after.get(i, 0)):
                    blk = _copy.deepcopy(pretrained.encoder.layer[i])
                    with torch.no_grad():
                        blk.attention.output.dense.weight.zero_()
                        blk.attention.output.dense.bias.zero_()
                        blk.output.dense.weight.zero_()
                        blk.output.dense.bias.zero_()
                        # Preserve parent LayerNorm affine so Post-LN residual stays near-identity
                        blk.attention.output.LayerNorm.weight.fill_(1.0)
                        blk.attention.output.LayerNorm.bias.zero_()
                        blk.output.LayerNorm.weight.fill_(1.0)
                        blk.output.LayerNorm.bias.zero_()
                    expanded_slots.append(len(new_layers))
                    new_layers.append(blk)
            pretrained.encoder.layer = torch.nn.ModuleList(new_layers)
            cfg.num_hidden_layers = dst_l
            pretrained.config.num_hidden_layers = dst_l
            print(
                f"  [LLaMA-Pro Expand] Expanded {base_dir.name} {src_l}L -> {dst_l}L "
                f"(zero-init residual blocks at slots {expanded_slots})",
                flush=True,
            )
        net = _build_net(cfg)
        net.bert.load_state_dict(pretrained.state_dict(), strict=True)
        if hasattr(net, "sync_uploop_layernorms"):
            net.sync_uploop_layernorms()
        del pretrained
        init_special_emoji_embeddings(net, tok)
    if net.has_phonetic:
        i_t, f_t, t_t = build_vocab_phonetic_tables(tok, Path("data/pinyin.txt"))
        net.set_phonetic_tables(i_t, f_t, t_t)
        n_mapped = int(np.sum((i_t > 0) | (f_t > 0)))
        print(f"  Initialized neural phonetic embedding lookup: {n_mapped}/{len(tok)} vocab tokens mapped", flush=True)
    if feature_version >= 13 and hasattr(net, "set_glyph_v13_tables"):
        try:
            from .glyph import build_vocab_glyph_v13_tables
        except ImportError:
            from scripts.v12_arch.glyph_v13 import build_vocab_glyph_v13_tables
        g1, g2, g3, g4, tst, sst, idf_init = build_vocab_glyph_v13_tables(tok, Path("data/ids.txt"))
        net.set_glyph_v13_tables(g1, g2, g3, g4, tst, sst, comp_idf_init=idf_init)
        print(
            f"  Initialized v13 4-slot recursive IDS glyph lookup: {int(np.sum(g1 > 0))}/{len(tok)} vocab tokens mapped",
            flush=True,
        )
    elif net.has_glyph:
        c1_t, c2_t, c3_t, st_t = build_vocab_glyph_tables(tok, Path("data/ids.txt"))
        net.set_glyph_tables(c1_t, c2_t, c3_t, st_t)
        n_gm = int(np.sum(c1_t > 0))
        print(f"  Initialized Public-Domain IDS glyph component lookup: {n_gm}/{len(tok)} vocab tokens mapped", flush=True)
    if feature_version >= 13 and hasattr(net, "set_ascii_tables") and getattr(net, "use_v13_ascii", getattr(net, "use_ascii_stream", False)):
        try:
            from .glyph import build_vocab_ascii_tables
        except ImportError:
            from scripts.v12_arch.glyph_v13 import build_vocab_ascii_tables
        a1, a2, a3, a4 = build_vocab_ascii_tables(tok)
        net.set_ascii_tables(a1, a2, a3, a4)
        print(f"  Initialized v13 static ASCII subword lookup: {int(np.sum(a1 > 0))}/{len(tok)} ASCII tokens mapped", flush=True)
    if feature_version >= 16 and hasattr(net, "set_v16_role_table") and getattr(net, "use_v16_speaker_contrast", False):
        role_tbl = build_vocab_v16_role_table(tok.get_vocab(), vocab_size=len(tok))
        net.set_v16_role_table(role_tbl)
        n_v16_tok = sum(1 for x in role_tbl if x > 0)
        print(f"  Initialized fv=16 speaker/chat role LUT: {n_v16_tok}/{len(tok)} special tokens mapped", flush=True)
    if feature_version >= 17 and hasattr(net, "set_v17_quote_table") and getattr(net, "use_v17_quote_attr", False):
        quote_tbl = build_vocab_v17_quote_table(tok.get_vocab(), vocab_size=len(tok))
        net.set_v17_quote_table(quote_tbl)
        n_v17_tok = sum(1 for x in quote_tbl if x > 0)
        print(f"  Initialized fv=17 quote/attribution LUT: {n_v17_tok}/{len(tok)} quote tokens mapped", flush=True)
    if grad_ckpt and hasattr(net.bert, "gradient_checkpointing_enable"):
        if hasattr(net.bert, "config"):
            net.bert.config.use_cache = False
        try:
            net.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            print("  Enabled BERT gradient checkpointing (use_reentrant=False, R-Drop/grad_accum safe)", flush=True)
        except TypeError:
            net.bert.gradient_checkpointing_enable()
            print("  Enabled BERT gradient checkpointing (legacy API)", flush=True)
    net.to(device)

    homo_tbl_gpu, homo_cnt_gpu = None, None
    v18_fuzzy_homo_enriched = 0
    if homo_consist > 0.0 or online_homo_p > 0.0:
        ht_np, hc_np = build_gpu_homophone_table(tok, Path("data/pinyin.txt"), Path("data/raw"), max_cands=16)
        if v18_fuzzy_homo:
            if net.has_phonetic and hasattr(net, "vocab_init_ids") and hasattr(net, "vocab_final_ids"):
                py_i_np = net.vocab_init_ids.detach().cpu().numpy()
                py_f_np = net.vocab_final_ids.detach().cpu().numpy()
            else:
                py_i_np, py_f_np, _ = build_vocab_phonetic_tables(tok, Path("data/pinyin.txt"))
            ht_old = ht_np.copy()
            ht_np, hc_np = build_fuzzy_gpu_homophone_table(ht_np, hc_np, py_i_np, py_f_np, max_cands=16)
            v18_fuzzy_homo_enriched = int(np.any(ht_np != ht_old, axis=1).sum())
        homo_tbl_gpu = torch.as_tensor(ht_np, dtype=torch.long, device=device)
        homo_cnt_gpu = torch.as_tensor(hc_np, dtype=torch.long, device=device)
        print(
            f"  GPU homophone table ready (consist={homo_consist}, online_p={online_homo_p}, fuzzy_v18={v18_fuzzy_homo}): "
            f"{int((hc_np > 0).sum())} common Hanzi tokens (fuzzy_enriched={v18_fuzzy_homo_enriched})",
            flush=True,
        )

    split_host_ctx = net.num_host_heads >= 3
    ctx_h_idx = 1 if split_host_ctx else 0
    ev_h_idx = 2 if split_host_ctx else 1
    ctx_y_col = 7 if split_host_ctx else 4
    ev_tok_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN) if MODE_EVENT_TOKEN in tok.get_vocab() else -1

    base_vocab_path = (base_dir / "vocab.txt") if (base_dir / "vocab.txt").exists() else Path("data/macbert-base/vocab.txt")
    corpora = load_all_corpora(
        use_synth_v3=use_synth_v3,
        use_synth_v4=use_synth_v4,
        use_synth_v5=use_synth_v5,
        use_synth_v6=use_synth_v6,
        use_synth_v7=use_synth_v7,
        use_synth_v8=use_synth_v8,
        use_synth_v9=use_synth_v9,
        use_synth_v10=use_synth_v10,
        use_synth_v11=use_synth_v11,
        use_synth_v12=use_synth_v12,
        no_nc_corpora=no_nc_corpora,
        toy_hybrid_nc=toy_hybrid_nc,
        no_cold=no_cold,
        no_swsr=no_swsr,
        clean_cold=clean_cold,
        cold_clean_v2_dir=cold_clean_v2_dir,
        swsr_clean_csv=swsr_clean_csv,
        glyph_aug=use_glyph_aug,
        glyph_aug_v12=use_glyph_aug_v12,
        vocab_file=base_vocab_path,
        with_event=with_event,
        ctx_invariance=use_ctx_invariance,
        homophone_aug=use_homophone_aug,
        social_boost=use_social_boost,
        phonetic_boost=net.has_phonetic,
        seed=args.seed,
    )
    train_pools = corpora["train"]
    all_train = []
    offsets = {}
    for name, rs in train_pools.items():
        offsets[name] = len(all_train)
        all_train.extend(rs)
        print(f"  train/{name:16s}: {len(rs):6d} rows", flush=True)
    base_train_len = len(all_train)

    # Opt-in v13 Frontier verified counterfactual curriculum (appended AFTER base_train_len so cached 4B LLM KD aligns 100%!)
    v13_cf_meta = {}
    if v13_extra_jsonl:
        from scripts.v13_frontier.v13_data_bridge import load_v13_cf_pack

        v13_rows, v13_cf_meta = load_v13_cf_pack(v13_extra_jsonl)
        # fv=16: Deterministically carve out a pair-disjoint dev-cal holdout from [MODE_CHAT] rows for domain="chat" calibration
        if feature_version >= 16 and cal_chat_frac > 0.0:
            chat_idxs = [i for i, r in enumerate(v13_rows) if (r.previous or "").startswith(MODE_CHAT_TOKEN)]
            if len(chat_idxs) >= 100:
                import hashlib as _hl

                # Keep paired ctx_flip rows in the same group so minimal pairs never split across train & cal["chat"]
                idx_to_grp = {}
                for gi, (pi, ni) in enumerate(v13_cf_meta.get("ctx_flip_pairs", [])):
                    gkey = f"pair_{gi}"
                    idx_to_grp[pi] = gkey
                    idx_to_grp[ni] = gkey
                grp_members = defaultdict(list)
                for ci in chat_idxs:
                    gk = idx_to_grp.get(ci) or f"row_{norm(v13_rows[ci].reply)}"
                    grp_members[gk].append(ci)
                cal_chat_set = set()
                cal_chat_cap = min(600, max(80, int(round(len(chat_idxs) * cal_chat_frac))))
                ordered_grps = sorted(
                    grp_members.keys(),
                    key=lambda g: _hl.sha256(f"v16_chat_cal:{g}".encode("utf-8")).hexdigest(),
                )
                for gk in ordered_grps:
                    if len(cal_chat_set) >= cal_chat_cap:
                        break
                    for ci in grp_members[gk]:
                        cal_chat_set.add(ci)
                if cal_chat_set:
                    cal_chat_rows = [v13_rows[i] for i in sorted(cal_chat_set)]
                    old_to_new = {}
                    kept_rows = []
                    for oi, r in enumerate(v13_rows):
                        if oi in cal_chat_set:
                            continue
                        old_to_new[oi] = len(kept_rows)
                        kept_rows.append(r)
                    v13_rows = kept_rows
                    v13_cf_meta["ctx_flip_pairs"] = [
                        (old_to_new[p], old_to_new[n])
                        for p, n in v13_cf_meta.get("ctx_flip_pairs", [])
                        if p in old_to_new and n in old_to_new
                    ]
                    corpora["cal"]["chat"] = cal_chat_rows
                    print(
                        f"  [v16 Chat Cal] Carved pair-disjoint cal['chat']={len(cal_chat_rows)} rows "
                        f"(remaining v13_extra={len(v13_rows)}, ctx_flip={len(v13_cf_meta['ctx_flip_pairs'])})",
                        flush=True,
                    )
        offsets["v13_extra"] = len(all_train)
        train_pools["v13_extra"] = v13_rows
        all_train.extend(v13_rows)
        n_chat_tr = sum(1 for r in v13_rows if (r.previous or "").startswith(MODE_CHAT_TOKEN))
        print(
            f"  train/{'v13_extra':16s}: {len(v13_rows):6d} rows "
            f"(repeats={v13_extra_repeats}, chat={n_chat_tr}, chat_rep={v16_chat_repeats or v13_extra_repeats}, "
            f"ctx_flip={len(v13_cf_meta.get('ctx_flip_pairs', []))}, "
            f"surf={len(v13_cf_meta.get('surf_uids', ()))}, covert={len(v13_cf_meta.get('covert_uids', ()))})",
            flush=True,
        )

    # Opt-in Yanwai v17 blindspot + Tier-A commercial-clean pack (appended AFTER base_train_len so base KD caches align 100%!)
    v17_pack_rows = []
    v17_pack_meta = {}
    if v17_pack_jsonl:
        v17_pack_rows, v17_pack_meta = load_v17_pack(v17_pack_jsonl, default_source_prefix="v17_")
        offsets["v17_pack"] = len(all_train)
        train_pools["v17_pack"] = v17_pack_rows
        all_train.extend(v17_pack_rows)
        print(
            f"  train/{'v17_pack':16s}: {len(v17_pack_rows):6d} rows "
            f"(repeats={v17_pack_repeats}, anchors={len(v17_pack_meta.get('clean_anchor_map', {}))}, "
            f"quote_py_mask={len(v17_pack_meta.get('quote_counter_neg_uids', ()))}, "
            f"ctx_flip={len(v17_pack_meta.get('ctx_flip_pairs', []))}, sources={v17_pack_meta.get('source_counts', {})})",
            flush=True,
        )

    # Opt-in Yanwai v18 frontier commercial-clean pack (stacks cleanly alongside v17_pack AFTER base_train_len!)
    v18_pack_rows = []
    v18_pack_meta = {}
    if v18_pack_jsonl:
        v18_pack_rows, v18_pack_meta = load_v17_pack(v18_pack_jsonl, default_source_prefix="v18_")
        offsets["v18_pack"] = len(all_train)
        train_pools["v18_pack"] = v18_pack_rows
        all_train.extend(v18_pack_rows)
        print(
            f"  train/{'v18_pack':16s}: {len(v18_pack_rows):6d} rows "
            f"(repeats={v18_pack_repeats}, anchors={len(v18_pack_meta.get('clean_anchor_map', {}))}, "
            f"quote_py_mask={len(v18_pack_meta.get('quote_counter_neg_uids', ()))}, "
            f"ctx_flip={len(v18_pack_meta.get('ctx_flip_pairs', []))}, sources={v18_pack_meta.get('source_counts', {})})",
            flush=True,
        )

    kd_targets = None
    if (teachers or v13_external_kd_npz) and kd_alpha > 0.0:
        base_kd = None
        base_per_t = None
        if teachers:
            base_kd = _precompute_teacher_logits(
                teachers,
                all_train[:base_train_len],
                device=device,
                exclude_prefixes=kd_exclude_prefixes,
                batch_size=max(64, args.batch_size),
                teacher_weights=teacher_weights or None,
                clean_reply_map=corpora.get("clean_reply_map") if clean_view_kd else None,
                kd_agree_gate=kd_agree_gate,
                collect_hints=(hint_kd_weight > 0.0),
                kd_cache_dir=(kd_cache_dir or None),
                return_per_teacher=bool(v13_external_kd_npz),
            )
            if v13_external_kd_npz and "_per_teacher_bin" in base_kd:
                base_per_t = base_kd.pop("_per_teacher_bin")
        if v13_external_kd_npz:
            from scripts.v13_frontier.v13_data_bridge import merge_external_kd_caches

            base_w_sum = (
                float(sum(teacher_weights))
                if (teachers and teacher_weights and len(teacher_weights) == len(teachers))
                else float(len(teachers))
            )
            kd_targets = merge_external_kd_caches(
                v13_external_kd_npz,
                v13_external_kd_weights or None,
                base_kd,
                base_teacher_weight_sum=base_w_sum,
                base_n=base_train_len,
                total_n=len(all_train),
                align_scale=v13_kd_align_scale,
                kd_agree_gate=kd_agree_gate,
                base_per_teacher_bin=base_per_t,
            )
        else:
            kd_targets = base_kd
            if len(all_train) > base_train_len and kd_targets is not None:
                pad_n = len(all_train) - base_train_len
                kd_targets["emo"] = np.concatenate([kd_targets["emo"], np.zeros((pad_n, 7), dtype=np.float16)], axis=0)
                kd_targets["sarc"] = np.concatenate([kd_targets["sarc"], np.zeros((pad_n, 3), dtype=np.float16)], axis=0)
                kd_targets["host"] = np.concatenate([kd_targets["host"], np.zeros((pad_n, 3), dtype=np.float16)], axis=0)
                kd_targets["surf"] = np.concatenate([kd_targets["surf"], np.zeros((pad_n,), dtype=np.float16)], axis=0)
                kd_targets["valid"] = np.concatenate([kd_targets["valid"], np.zeros((pad_n,), dtype=np.bool_)], axis=0)
                if "agree_w" in kd_targets:
                    kd_targets["agree_w"] = np.concatenate([kd_targets["agree_w"], np.ones((pad_n,), dtype=np.float32)], axis=0)
                if "hint" in kd_targets:
                    kd_targets["hint"] = np.concatenate([kd_targets["hint"], np.zeros((pad_n, kd_targets["hint"].shape[1]), dtype=np.float16)], axis=0)

    # Opt-in Track 3B MIT LCCC semi-supervised unlabeled social dialogue pack
    v13_unlab_packed = None
    v13_unlab_kd = None
    if v13_unlabeled_kd_jsonl and v13_unlabeled_kd_npz and v13_unlabeled_kd_weight > 0.0:
        from scripts.v13_frontier.v13_data_bridge import load_v13_semisup_pack

        u_rows, v13_unlab_kd = load_v13_semisup_pack(Path(v13_unlabeled_kd_jsonl), Path(v13_unlabeled_kd_npz))
        v13_unlab_packed = pack_rows_mixed_emoji(tok, u_rows, max_len=max_len, cldr_emoji=use_cldr_emoji)
        print(
            f"  [v13 Semi-Sup LCCC KD] Loaded {len(u_rows):,} unlabeled social dialogues "
            f"(w={v13_unlabeled_kd_weight}, every={v13_unlabeled_every} steps, mean_agree_w={float(v13_unlab_kd['agree_w'].mean()):.3f})",
            flush=True,
        )

    print(f"Tokenizing training & validation pools (max_len={max_len})...", flush=True)
    vp_event_uids = set(v17_pack_meta.get("is_event_uids", set())) | set(v18_pack_meta.get("is_event_uids", set()))
    vp_surf_map = {**v17_pack_meta.get("surf_map", {}), **v18_pack_meta.get("surf_map", {})}
    vp_impl_map = {**v17_pack_meta.get("impl_map", {}), **v18_pack_meta.get("impl_map", {})}
    vp_row_w_map = {**v17_pack_meta.get("row_w_map", {}), **v18_pack_meta.get("row_w_map", {})}
    vp_q_skip_uids = set(v17_pack_meta.get("quote_counter_neg_uids", set())) | set(v18_pack_meta.get("quote_counter_neg_uids", set()))
    train_packed = pack_rows_mixed_emoji(tok, all_train, max_len=max_len, cldr_emoji=use_cldr_emoji, v17_event_uids=vp_event_uids)
    train_y = make_labels_array(
        all_train,
        mask_cmma_sarc_joy=True,
        split_host_ctx=split_host_ctx,
        unstarved_noisy_or=unstarved_noisy_or,
        v13_is_surface_map=v13_cf_meta.get("is_surface_map"),
        v17_surf_map=vp_surf_map,
        v17_impl_map=vp_impl_map,
        v17_event_uids=vp_event_uids,
    )
    # Pre-tokenize v17 + v18 clean_anchor_text views for Multi-Syllable Clean-Anchor Cross-View Consistency KD
    v17_anchor_packed = [None] * len(all_train)
    v17_n_anchors = 0
    if v17_clean_anchor_weight > 0.0 or v18_clean_anchor_hidden_weight > 0.0:
        anc_gidxs = []
        anc_rows = []
        for pool_key, p_rows, p_meta in (
            ("v17_pack", v17_pack_rows, v17_pack_meta),
            ("v18_pack", v18_pack_rows, v18_pack_meta),
        ):
            p_anc_map = p_meta.get("clean_anchor_map", {})
            if not p_anc_map or pool_key not in offsets:
                continue
            p_off = offsets[pool_key]
            for k_rel, r_vp in enumerate(p_rows):
                anc_txt = p_anc_map.get(r_vp.uid)
                if anc_txt:
                    anc_gidxs.append(p_off + k_rel)
                    anc_rows.append(
                        Row(
                            previous=r_vp.previous,
                            reply=anc_txt,
                            emotion=r_vp.emotion,
                            sarcasm=r_vp.sarcasm,
                            hostility=r_vp.hostility,
                            source=r_vp.source,
                            group=r_vp.group,
                            uid=r_vp.uid,
                            subtype=r_vp.subtype,
                            earlier=r_vp.earlier,
                        )
                    )
        if anc_rows:
            anc_pk = pack_rows(tok, anc_rows, max_len=max_len, keep_emoji_tokens=True, cldr_emoji=use_cldr_emoji, v17_event_uids=vp_event_uids)
            for gi, pk_item in zip(anc_gidxs, anc_pk):
                v17_anchor_packed[gi] = pk_item
            v17_n_anchors = len(anc_rows)
            print(
                f"  [v17/v18 Clean-Anchor KD] Pre-tokenized {v17_n_anchors:,} multi-syllable cloaked<->clean anchor pairs "
                f"(logit_w={v17_clean_anchor_weight}, py_hidden_w={v18_clean_anchor_hidden_weight})",
                flush=True,
            )

    # Optional gold-guarded v17 & v18 teacher soft-label sidecars aligned to v17_pack / v18_pack rows
    v17_tsoft = None
    v17_tsoft_stats = {}
    v18_tsoft_stats = {}
    _tsoft_specs = []
    if v17_teacher_soft_jsonl and v17_pack_rows and "v17_pack" in offsets and v17_teacher_soft_weight > 0.0:
        _tsoft_specs.append(("v17_pack", Path(v17_teacher_soft_jsonl), v17_pack_rows, v17_teacher_soft_weight))
    if v18_teacher_soft_jsonl and v18_pack_rows and "v18_pack" in offsets and v18_teacher_soft_weight > 0.0:
        _tsoft_specs.append(("v18_pack", Path(v18_teacher_soft_jsonl), v18_pack_rows, v18_teacher_soft_weight))
    if _tsoft_specs:
        n_all = len(all_train)
        v17_tsoft = {
            "sarc_p": np.zeros((n_all,), dtype=np.float32),
            "sarc_m": np.zeros((n_all,), dtype=np.bool_),
            "surf_p": np.zeros((n_all,), dtype=np.float32),
            "surf_m": np.zeros((n_all,), dtype=np.bool_),
            "impl_p": np.zeros((n_all,), dtype=np.float32),
            "impl_m": np.zeros((n_all,), dtype=np.bool_),
            "emo_p": np.zeros((n_all, len(LABELS)), dtype=np.float32),
            "emo_m": np.zeros((n_all,), dtype=np.bool_),
            "tw": np.ones((n_all,), dtype=np.float32),
            "loss_w": np.zeros((n_all,), dtype=np.float32),
        }
        for pool_key, ts_path, p_rows, ts_lw in _tsoft_specs:
            p_off = offsets[pool_key]
            ts_local, ts_stats = load_v17_teacher_soft(
                ts_path,
                p_rows,
                train_y[p_off : p_off + len(p_rows)],
                split_host_ctx=split_host_ctx,
                is_event_uids=vp_event_uids,
            )
            sl_end = p_off + len(p_rows)
            for tk_name, t_arr in ts_local.items():
                v17_tsoft[tk_name][p_off:sl_end] = t_arr
            v17_tsoft["loss_w"][p_off:sl_end] = float(ts_lw)
            if pool_key == "v17_pack":
                v17_tsoft_stats = ts_stats
            else:
                v18_tsoft_stats = ts_stats
            print(
                f"  [{pool_key} Gold-Guarded Teacher KD] Loaded {ts_path} (w={ts_lw}): {ts_stats}",
                flush=True,
            )
    train_is_cold = np.array([r.source.startswith("cold_") for r in all_train], dtype=np.bool_)
    soft_meta_map = dict(corpora.get("soft_meta", {}))
    if v13_cf_meta.get("soft_meta"):
        soft_meta_map.update(v13_cf_meta["soft_meta"])
    v13_surf_uids = v13_cf_meta.get("surf_uids", set())
    v13_covert_uids = v13_cf_meta.get("covert_uids", set())
    clean_reply_map_tr = corpora.get("clean_reply_map") or {}
    # Generic commercial-clean overt verbal hostility/profanity/slur prior (ZERO held-out probes!)
    # Applied strictly to natural y[:,8]==1 rows on clean parent text so cloaked views inherit routing (#52)
    _overt_surface_re = re.compile(
        r"(傻逼|傻B|傻b|煞笔|沙壁|沙比|操你|肏你|草泥马|草你|妈的|他妈|你妈|死妈|司马|滚蛋|滚粗|滚出去|滚回|去死|死全家|暴毙|"
        r"智障|脑瘫|脑残|残废|白痴|蠢货|蠢猪|弱智|低能|废物|垃圾|渣滓|人渣|败类|臭虫|蛆|畜生|畜牲|杂种|野种|贱人|贱货|下贱|婊子|荡妇|母狗|公狗|狗东西|狗腿|"
        r"恶心|恶臭|滚开|闭嘴|有病|神经病|疯子|变态|臭屌|屌丝|普信|蝻|楠|蝈蝻|拳师|田园女权|媚黑|黑鬼|尼哥|洋垃圾|阿三|鬼子|棒子|白皮猪|猴子|猩猩|"
        r"偷井盖|穷鬼|乡巴佬|土包子|泥腿子|叫花子|要饭的|没教养|没素质|缺德|不要脸|无耻|下流|猥琐|丑逼|丑八怪|肥猪|坦克|矮冬瓜|矮矬|屌癌|直男癌|舔狗|绿茶|白莲花|"
        r"(?<![A-Za-z])(?:nmsl|cnm|tmd|sb|nt|fw)(?![A-Za-z]))",
        re.IGNORECASE,
    )
    _nat_off_sources = frozenset({
        "cold_offense", "cold_ctx_offense", "cold_homo_offense", "cold_glyph_offense",
        "swsr_offense", "swsr_ctx_offense", "swsr_homo_offense", "swsr_glyph_offense",
    })
    train_soft_y = np.full((len(all_train),), -1.0, dtype=np.float32)
    train_row_w = np.ones((len(all_train),), dtype=np.float32)
    train_v17_row_w = np.ones((len(all_train),), dtype=np.float32)
    train_is_surf = np.zeros((len(all_train),), dtype=np.bool_)
    train_is_covert = np.zeros((len(all_train),), dtype=np.bool_)
    train_py_aux_skip = np.zeros((len(all_train),), dtype=np.bool_)
    v17_surf_map = vp_surf_map
    v17_impl_map = vp_impl_map
    v17_row_w_map = vp_row_w_map
    v17_q_skip_uids = vp_q_skip_uids
    n_soft_rows = 0
    n_surf_rows = 0
    n_covert_rows = 0
    for i, r in enumerate(all_train):
        sm = soft_meta_map.get(r.uid)
        if sm is not None:
            train_soft_y[i] = float(sm[0])
            train_row_w[i] = float(sm[1])
            n_soft_rows += 1
        if r.source in _nat_off_sources:
            clean_txt = clean_reply_map_tr.get(r.uid, r.reply)
            conf_pos = (train_soft_y[i] < 0.0) or (train_soft_y[i] >= 0.70)
            is_sf_p = r.subtype.startswith("swsr_surf_") or (conf_pos and bool(_overt_surface_re.search(clean_txt)))
            if is_sf_p:
                train_is_surf[i] = True
                n_surf_rows += 1
            elif r.source.startswith("swsr_") and (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA"):
                train_is_covert[i] = True
                n_covert_rows += 1
        elif r.source in ("v13_llm_cf", "v13_llm_cf_event", "v13_llm_cf_chat"):
            if r.uid in v13_surf_uids:
                train_is_surf[i] = True
                n_surf_rows += 1
            elif r.uid in v13_covert_uids:
                train_is_covert[i] = True
                n_covert_rows += 1
        elif r.source.startswith(("v17_", "v18_")):
            rw17 = float(v17_row_w_map.get(r.uid, 1.0))
            train_row_w[i] = rw17
            train_v17_row_w[i] = rw17
            sf17 = int(v17_surf_map.get(r.uid, -1))
            im17 = int(v17_impl_map.get(r.uid, -1))
            if sf17 == 1:
                train_is_surf[i] = True
                n_surf_rows += 1
            elif sf17 == 0 and im17 == 1:
                train_is_covert[i] = True
                n_covert_rows += 1
            if r.uid in v17_q_skip_uids:
                train_py_aux_skip[i] = True
    if n_soft_rows or n_surf_rows or n_covert_rows:
        print(
            f"  [v12 Data Signals] per-row CL-v2 soft targets={n_soft_rows}, "
            f"natural overt surf-prior={n_surf_rows}, natural covert-prior={n_covert_rows} (mutually exclusive)",
            flush=True,
        )

    # Index minimal-pair context flips (identical reply under opposite contexts) for ctx_flip_margin_loss.
    # 1) Honor explicit pair_id pairs from v13_extra (exact scenario pairing, zero dropped pairs).
    # 2) For all remaining rows sharing (is_ev, norm(reply)), pair ALL zip(pos, neg) instead of [0] only!
    ctx_flip_pairs = []
    ctx_flip_pairs_social = []
    ctx_flip_pairs_event = []
    if ctx_flip_margin_weight > 0.0:
        paired_via_pid = set()
        seen_pairs = set()
        if "v13_extra" in offsets and v13_cf_meta.get("ctx_flip_pairs"):
            v13_off = offsets["v13_extra"]
            for pos_rel, neg_rel in v13_cf_meta["ctx_flip_pairs"]:
                pi, ni = v13_off + int(pos_rel), v13_off + int(neg_rel)
                rp, rn = all_train[pi], all_train[ni]
                if not (rp.previous.strip() and rn.previous.strip()):
                    continue
                if rp.source != rn.source:
                    continue
                is_ev_k = rp.source in ("event_synth", "v13_llm_cf_event")
                paired_via_pid.add(pi)
                paired_via_pid.add(ni)
                if rp.hostility == 1 and rn.hostility == 0:
                    key = (pi, ni, "host", is_ev_k)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        ctx_flip_pairs.append(key)
                if rp.sarcasm == 1 and rn.sarcasm == 0:
                    key = (pi, ni, "sarc", is_ev_k)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        ctx_flip_pairs.append(key)
                elif rp.sarcasm == 0 and rn.sarcasm == 1:
                    key = (ni, pi, "sarc", is_ev_k)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        ctx_flip_pairs.append(key)

        for _vp_key, _vp_meta in (("v17_pack", v17_pack_meta), ("v18_pack", v18_pack_meta)):
            if _vp_key in offsets and _vp_meta.get("ctx_flip_pairs"):
                _vp_off = offsets[_vp_key]
                for pos_rel, neg_rel in _vp_meta["ctx_flip_pairs"]:
                    pi, ni = _vp_off + int(pos_rel), _vp_off + int(neg_rel)
                    rp, rn = all_train[pi], all_train[ni]
                    if not (rp.previous.strip() and rn.previous.strip()):
                        continue
                    is_ev_k = (rp.uid in vp_event_uids) or rp.source.endswith("_event")
                    paired_via_pid.add(pi)
                    paired_via_pid.add(ni)
                    if rp.hostility == 1 and rn.hostility == 0:
                        key = (pi, ni, "host", is_ev_k)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            ctx_flip_pairs.append(key)
                    if rp.sarcasm == 1 and rn.sarcasm == 0:
                        key = (pi, ni, "sarc", is_ev_k)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            ctx_flip_pairs.append(key)
                    elif rp.sarcasm == 0 and rn.sarcasm == 1:
                        key = (ni, pi, "sarc", is_ev_k)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            ctx_flip_pairs.append(key)

        by_rep = defaultdict(list)
        for i, r in enumerate(all_train):
            if i in paired_via_pid:
                continue
            if r.previous.strip() and (
                r.source in ("contrastive", "event_synth", "v13_llm_cf", "v13_llm_cf_event", "v13_llm_cf_chat")
                or r.source.startswith(("v17_", "v18_"))
            ):
                is_chat_k = (r.source == "v13_llm_cf_chat") or (r.previous or "").startswith(MODE_CHAT_TOKEN)
                is_ev_k = (r.source in ("event_synth", "v13_llm_cf_event")) or (r.uid in vp_event_uids) or r.source.endswith("_event")
                by_rep[(is_ev_k, is_chat_k, norm(r.reply))].append(i)
        for (is_ev_k, _, _), idxs_k in by_rep.items():
            if len(idxs_k) < 2:
                continue
            h_pos = [j for j in idxs_k if all_train[j].hostility == 1]
            h_neg = [j for j in idxs_k if all_train[j].hostility == 0 and all_train[j].sarcasm in (-1, 0)]
            s_pos = [j for j in idxs_k if all_train[j].sarcasm == 1]
            s_neg = [j for j in idxs_k if all_train[j].sarcasm == 0 and all_train[j].hostility in (-1, 0)]
            for pi, ni in zip(h_pos, h_neg):
                key = (pi, ni, "host", is_ev_k)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    ctx_flip_pairs.append(key)
            for pi, ni in zip(s_pos, s_neg):
                key = (pi, ni, "sarc", is_ev_k)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    ctx_flip_pairs.append(key)
        ctx_flip_pairs_social = [p for p in ctx_flip_pairs if not p[3]]
        ctx_flip_pairs_event = [p for p in ctx_flip_pairs if p[3]]
        print(
            f"  [v12 Margin] Indexed {len(ctx_flip_pairs)} exact same-utterance context-flip pairs "
            f"(social={len(ctx_flip_pairs_social)}, event={len(ctx_flip_pairs_event)}, "
            f"every={ctx_flip_every}, k={ctx_flip_k})",
            flush=True,
        )

    def _cap_pool(rs, cap):
        if cap <= 0 or len(rs) <= cap:
            return rs
        step_c = max(1, len(rs) // cap)
        return rs[::step_c][:cap]

    sel_packed = {}
    sel_y = {}
    for name, rs in corpora["select"].items():
        rs_use = _cap_pool(rs, eval_cap)
        corpora["select"][name] = rs_use
        sel_packed[name] = pack_rows(
            tok,
            rs_use,
            max_len=max_len,
            keep_emoji_tokens=(name != "comment1000"),
            cldr_emoji=(use_cldr_emoji and name != "comment1000"),
        )
        sel_y[name] = make_labels_array(rs_use, mask_cmma_sarc_joy=False, split_host_ctx=split_host_ctx)

    # Emotion class weights computed on sampled pool frequencies
    rng = np.random.default_rng(args.seed)
    warm_boost = bool(init_from)
    eff_clean_cold = clean_cold or bool(cold_clean_v2_dir)
    sample_idx0 = sample_epoch_indices(
        train_pools,
        offsets,
        rng,
        args.contrastive_repeats,
        warm_boost_new=warm_boost,
        event_repeats=event_repeats,
        clean_cold=eff_clean_cold,
        v13_extra_repeats=v13_extra_repeats,
        v13_ctx_flip_repeats=v13_ctx_flip_repeats,
        v16_chat_repeats=v16_chat_repeats,
        v17_pack_repeats=v17_pack_repeats,
        v18_pack_repeats=v18_pack_repeats,
        v18_mode_balance=v18_mode_balance,
        v18_min_chat_frac=v18_min_chat_frac,
        v18_min_event_frac=v18_min_event_frac,
    )
    emo_y0 = train_y[sample_idx0, 0]
    freq = np.bincount(emo_y0[emo_y0 >= 0], minlength=7).astype(np.float64)
    ew = torch.tensor((freq.max() / np.maximum(freq, 1.0)) ** 0.35, dtype=torch.float32, device=device)
    print("Emotion sampled counts:", dict(zip(LABELS, freq.astype(int))), "weights:", np.round(ew.cpu().numpy(), 2), flush=True)

    # Differential LR (supports 4/6/12/24-layer encoders + optional Layer-Wise LR Decay)
    num_layers = int(getattr(cfg, "num_hidden_layers", 12))
    no_decay_keys = (
        "bias",
        "LayerNorm.weight",
        "LayerNorm.bias",
        "layer_weights",
        "py_gate",
        "glyph_gate",
        "py_surf_gate",
        "py_host_gate",
        "max_damp",
        "rev_r_gate",
        "py_surf_logit_gate",
        "sarc_to_host_gate",
        "sal_gate",
        "sal_temp",
        "loop_readout_q_gate",
        "loop_readout_sarc_gate",
        "loop_readout_host_gate",
        "uploop_alpha",
        "uploop_gate_l1",
        "uploop_gate_l2",
        "uploop_recall_ln",
        "_ln2.",
        "v16_spk_gate",
        "v17_quote_surf_gate",
        "v17_quote_host_gate",
        "conv5_gate",
    )
    grouped = {}  # (lr_mult, wd) -> list[Parameter]
    for pname, param in net.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(k in pname for k in no_decay_keys)
        if pname.startswith("bert."):
            wd = 0.0 if is_no_decay else weight_decay
            layer_idx = -1
            if "encoder.layer." in pname:
                try:
                    layer_idx = int(pname.split("encoder.layer.")[1].split(".")[0])
                except ValueError:
                    layer_idx = -1
            if llrd > 0.0:
                if layer_idx >= 0:
                    mult = float(llrd ** (num_layers - 1 - layer_idx))
                else:
                    mult = float(llrd ** num_layers)
            else:
                half = num_layers // 2
                mult = 1.0 if layer_idx >= half else 0.5
            if uploop_warm_lr_mult != 1.0 and getattr(net, "use_v15_uploop", False) and layer_idx in (0, num_layers - 1):
                mult = mult * uploop_warm_lr_mult
        elif pname.startswith(("py_", "glyph_", "ascii_")):
            wd = 0.0 if is_no_decay else 0.01
            mult = max(head_lr_mult, 6.0)
        else:
            wd = 0.0 if is_no_decay else max(0.01, weight_decay * 0.5)
            mult = head_lr_mult
        key = (round(mult, 6), wd)
        grouped.setdefault(key, []).append(param)

    param_groups = [
        {"params": plist, "lr": args.lr * mult, "lr_mult": mult, "weight_decay": wd}
        for (mult, wd), plist in sorted(grouped.items())
    ]
    opt = torch.optim.AdamW(param_groups)
    print(
        f"Optimizer: {len(param_groups)} param groups (num_layers={num_layers}, llrd={llrd}, "
        f"min_mult={min(g['lr_mult'] for g in param_groups):.4f}, max_mult={max(g['lr_mult'] for g in param_groups):.2f})",
        flush=True,
    )

    micro_per_epoch = int(math.ceil(len(sample_idx0) / args.batch_size))
    steps_per_epoch = int(math.ceil(micro_per_epoch / grad_accum))
    total_steps = args.epochs * steps_per_epoch
    warm_steps = max(1, int(total_steps * 0.08))
    print(
        f"Micro-batches/epoch ~{micro_per_epoch} (grad_accum={grad_accum}, eff_bs={args.batch_size * grad_accum}) -> "
        f"Opt steps/epoch ~{steps_per_epoch}, total opt steps ~{total_steps}, warmup={warm_steps}",
        flush=True,
    )

    pos_sa = torch.tensor([1.5], device=device)
    pos_ctx = torch.tensor([1.2], device=device)
    pos_host = torch.tensor([1.8], device=device)
    pos_host_ctx = torch.tensor([2.1], device=device)
    pos_surf = torch.tensor([1.8], device=device)

    amp_device = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else None)
    use_amp = False
    amp_dtype = torch.float32
    scaler = None
    if amp_device == "cuda":
        # T4 (SM 7.5) emulates BF16 ~6x slower than native FP16! Require SM >= 8.0 for BF16.
        major_cc = torch.cuda.get_device_capability(0)[0]
        if major_cc >= 8 and torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
            print(f"Using CUDA bfloat16 autocast + TF32 ({torch.cuda.get_device_name(0)}, SM {major_cc}.x)", flush=True)
        else:
            use_amp = True
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
            print(f"Using CUDA float16 autocast + GradScaler ({torch.cuda.get_device_name(0)}, SM {major_cc}.x)", flush=True)
    elif amp_device == "mps" and hasattr(torch, "bfloat16"):
        try:
            with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                _t = torch.ones((2, 2), device="mps") @ torch.ones((2, 2), device="mps")
            use_amp = True
            amp_dtype = torch.bfloat16
            print("Using MPS bfloat16 autocast", flush=True)
        except Exception:
            use_amp = False
            print("Fallback to MPS fp32", flush=True)

    step = 0
    best_score = -1.0
    best_epoch = 0
    history = []
    ema_state = None
    ema_updates = 0

    def _update_ema():
        nonlocal ema_state, ema_updates
        if ema_decay <= 0.0 or step < warm_steps:
            return
        if ema_state is None:
            ema_state = {k: v.detach().float().clone() for k, v in net.state_dict().items()}
            ema_updates = 1
            return
        ema_updates += 1
        d = min(ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                else:
                    ema_state[k].copy_(v)

    def _eval_and_maybe_save(eval_ep_label, avg_loss, tag="live"):
        nonlocal best_score, best_epoch
        metrics = {"epoch": eval_ep_label, "tag": tag, "train_loss": round(avg_loss, 4)}
        if net.has_phonetic:
            metrics["py_gate"] = round(float(torch.tanh(net.py_gate).item()), 4)
        if net.has_glyph:
            metrics["glyph_gate"] = round(float(torch.tanh(net.glyph_gate).item()), 4)
        if net.has_dual_phonetic:
            metrics["py_surf_gate"] = round(float(torch.tanh(net.py_surf_gate).item()), 4)
            metrics["py_host_gate"] = round(float(torch.tanh(net.py_host_gate).item()), 4)
            if getattr(net, "use_v14_nonneg_py", False):
                metrics["py_sf_lgate"] = round(float(torch.sigmoid(net.py_surf_logit_gate).item()), 4)
        if getattr(net, "use_v14_sarc_bridge", False) and hasattr(net, "sarc_to_host_gate"):
            metrics["s2h_gate"] = round(float(torch.tanh(net.sarc_to_host_gate).item()), 4)
        if getattr(net, "use_v14_salience_pool", False) and hasattr(net, "sal_gate"):
            metrics["sal_gate"] = round(float(torch.tanh(net.sal_gate).item()), 4)
            metrics["sal_tau"] = round(float((1.0 + F.softplus(net.sal_temp.float())).item()), 3)
        if net.has_ctx_film:
            metrics["film_g_norm"] = round(float(net.ctx_film_gamma.weight.norm().item()), 4)
            metrics["film_b_norm"] = round(float(net.ctx_film_beta.weight.norm().item()), 4)
        if getattr(net, "use_v18_k5_py", False) and hasattr(net, "py_seq_encoder") and hasattr(net.py_seq_encoder, "conv5_gate"):
            metrics["conv5_gate"] = round(float(torch.tanh(net.py_seq_encoder.conv5_gate).item()), 4)
        if getattr(net, "use_v18_quote_py_suppress", False) and hasattr(net, "v18_quote_py_suppress"):
            metrics["v18_qpy_w"] = round(float(net.v18_quote_py_suppress.weight.norm().item()), 4)
        el_n, _, _, _ = eval_logits(net, sel_packed["nlpcc"], device)
        metrics["nlpcc_emo_f1"] = round(emotion_metrics(sel_y["nlpcc"][:, 0], el_n)["macro_f1"], 4)

        score_terms = [metrics["nlpcc_emo_f1"]]

        if "cmma" in sel_packed:
            el_cm, sl_cm, _, _ = eval_logits(net, sel_packed["cmma"], device)
            metrics["cmma_emo_f1"] = round(emotion_metrics(sel_y["cmma"][:, 0], el_cm)["macro_f1"], 4)
            cm_sel_m = sel_y["cmma"][:, 2] >= 0
            metrics["cmma_sarc_auc"] = round(roc_auc_fast(sel_y["cmma"][cm_sel_m, 2], sl_cm[cm_sel_m, 1]), 4)
            score_terms.extend([metrics["cmma_emo_f1"], metrics["cmma_sarc_auc"]])

        _, sl_cc, _, _ = eval_logits(net, sel_packed["ccac"], device)
        metrics["ccac_sarc_auc"] = round(roc_auc_fast(sel_y["ccac"][:, 2], sl_cc[:, 1]), 4)
        score_terms.append(metrics["ccac_sarc_auc"])

        _, sl_ts, _, _ = eval_logits(net, sel_packed["tosarcasm"], device)
        metrics["tosarc_auc"] = round(roc_auc_fast(sel_y["tosarcasm"][:, 2], sl_ts[:, 1]), 4)
        score_terms.append(metrics["tosarc_auc"])

        _, sl_ci, _, _ = eval_logits(net, sel_packed["ciron"], device)
        metrics["ciron_auc"] = round(roc_auc_fast(sel_y["ciron"][:, 1], sl_ci[:, 0]), 4)

        if "comment1000" in sel_packed:
            _, sl_c1, _, _ = eval_logits(net, sel_packed["comment1000"], device)
            metrics["c1000_auc"] = round(roc_auc_fast(sel_y["comment1000"][:, 1], sl_c1[:, 0]), 4)
            score_terms.append(0.5 * (metrics["c1000_auc"] + metrics["ciron_auc"]))
        else:
            score_terms.append(metrics["ciron_auc"])

        if "toxicn" in sel_packed:
            _, _, hl_tx, fl_tx = eval_logits(net, sel_packed["toxicn"], device)
            metrics["toxicn_auc"] = round(roc_auc_fast(sel_y["toxicn"][:, 4], hl_tx[:, 0]), 4)
            score_terms.append(metrics["toxicn_auc"])
            if net.has_surface_head and fl_tx is not None:
                metrics["toxicn_surf_auc"] = round(roc_auc_fast(sel_y["toxicn"][:, 6], fl_tx), 4)
                score_terms.append(metrics["toxicn_surf_auc"])

        if "cold" in sel_packed:
            _, _, hl_cd, fl_cd = eval_logits(net, sel_packed["cold"], device)
            m_cd = sel_y["cold"][:, 8] >= 0
            p_cd_any = 1.0 - (1.0 - expit(hl_cd[m_cd, 0])) * (1.0 - expit(fl_cd[m_cd])) if (net.has_surface_head and fl_cd is not None) else expit(hl_cd[m_cd, 0])
            metrics["cold_any_auc"] = round(roc_auc_fast(sel_y["cold"][m_cd, 8], p_cd_any), 4)
            score_terms.append(metrics["cold_any_auc"])
            if net.has_surface_head and fl_cd is not None:
                metrics["cold_surf_auc"] = round(roc_auc_fast(sel_y["cold"][m_cd, 8], fl_cd[m_cd]), 4)

        if "swsr_ctx" in sel_packed:
            _, _, hl_sw, fl_sw = eval_logits(net, sel_packed["swsr_ctx"], device)
            m_sw = sel_y["swsr_ctx"][:, 8] >= 0
            p_sw_any = 1.0 - (1.0 - expit(hl_sw[m_sw, ctx_h_idx])) * (1.0 - expit(fl_sw[m_sw])) if (net.has_surface_head and fl_sw is not None) else expit(hl_sw[m_sw, ctx_h_idx])
            metrics["swsr_ctx_auc"] = round(roc_auc_fast(sel_y["swsr_ctx"][m_sw, 8], p_sw_any), 4)
            score_terms.append(metrics["swsr_ctx_auc"])

        if "cold_ctx" in sel_packed:
            _, _, hl_ccx, fl_ccx = eval_logits(net, sel_packed["cold_ctx"], device)
            m_ccx = sel_y["cold_ctx"][:, 8] >= 0
            p_ccx_any = 1.0 - (1.0 - expit(hl_ccx[m_ccx, ctx_h_idx])) * (1.0 - expit(fl_ccx[m_ccx])) if (net.has_surface_head and fl_ccx is not None) else expit(hl_ccx[m_ccx, ctx_h_idx])
            metrics["cold_ctx_auc"] = round(roc_auc_fast(sel_y["cold_ctx"][m_ccx, 8], p_ccx_any), 4)
            score_terms.append(metrics["cold_ctx_auc"])

        if "toxicn_ctx" in sel_packed:
            _, _, hl_txctx, fl_txctx = eval_logits(net, sel_packed["toxicn_ctx"], device)
            m_txctx = sel_y["toxicn_ctx"][:, ctx_y_col] >= 0
            metrics["toxicn_ctx_auc"] = round(
                roc_auc_fast(sel_y["toxicn_ctx"][m_txctx, ctx_y_col], hl_txctx[m_txctx, ctx_h_idx]), 4
            )
            score_terms.append(metrics["toxicn_ctx_auc"])
            if net.has_surface_head and fl_txctx is not None:
                m_txctxs = sel_y["toxicn_ctx"][:, 6] >= 0
                metrics["toxicn_ctx_surf_auc"] = round(
                    roc_auc_fast(sel_y["toxicn_ctx"][m_txctxs, 6], fl_txctx[m_txctxs]), 4
                )
        if "event" in sel_packed and net.num_sarc_heads >= 3 and net.num_host_heads >= 2:
            _, sl_ev, hl_ev, fl_ev = eval_logits(net, sel_packed["event"], device)
            metrics["event_sarc_auc"] = round(roc_auc_fast(sel_y["event"][:, 3], sl_ev[:, 2]), 4)
            metrics["event_host_auc"] = round(roc_auc_fast(sel_y["event"][:, 5], hl_ev[:, ev_h_idx]), 4)
            if net.has_surface_head and fl_ev is not None:
                metrics["event_surf_auc"] = round(roc_auc_fast(sel_y["event"][:, 6], fl_ev), 4)
                score_terms.append(
                    (metrics["event_sarc_auc"] + metrics["event_host_auc"] + metrics["event_surf_auc"]) / 3.0
                )
            else:
                score_terms.append(0.5 * (metrics["event_sarc_auc"] + metrics["event_host_auc"]))

        score = float(np.mean(score_terms))
        metrics["composite_score"] = round(score, 4)
        history.append(metrics)
        print("VALIDATION:", json.dumps(metrics), flush=True)

        if score > best_score:
            best_score = score
            best_epoch = eval_ep_label
            save_file(
                {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
                str(out_dir / "model.safetensors.part"),
            )
            (out_dir / "model.safetensors.part").replace(out_dir / "model.safetensors")

    # Optional differentiable W4-b64-sym (+ A8) QAT controller (zero schema/state_dict drift!)
    qat_ctrl = None
    if qat_int4_start_epoch > 0:
        from scripts.v15_nextgen.qat_int4 import QATInt4Controller

        qat_ctrl = QATInt4Controller(block_size=qat_block_size, act_a8=qat_act_a8)
        q_info = qat_ctrl.attach(net)
        qat_ctrl.set_state(False, 0.0)
        print(
            f"  [QAT-INT4] Attached W4-b{qat_block_size}-sym STE controller (act_a8={qat_act_a8}, "
            f"start_ep={qat_int4_start_epoch}, linear={q_info['n_linear']}, emb={q_info['n_embedding']})",
            flush=True,
        )

    def _run_validation(eval_ep_label, avg_loss):
        prev_qat = (qat_ctrl.active, qat_ctrl.mix) if qat_ctrl is not None else None
        if qat_ctrl is not None and qat_ctrl.active:
            qat_ctrl.set_state(True, 1.0)
        _eval_and_maybe_save(eval_ep_label, avg_loss, tag="live")
        if ema_state is not None:
            live_backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(live_backup[k].dtype) for k, v in ema_state.items()}, strict=True)
            _eval_and_maybe_save(f"{eval_ep_label}_ema", avg_loss, tag="ema")
            net.load_state_dict(live_backup, strict=True)
        if qat_ctrl is not None and prev_qat is not None:
            qat_ctrl.set_state(prev_qat[0], prev_qat[1])
        net.train()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.monotonic()
        if qat_ctrl is not None and ep == qat_int4_start_epoch:
            best_score = -1.0
            qat_ctrl.set_state(True, 0.05)
            q_err = qat_ctrl.measure_quant_error()
            print(
                f"  [QAT-INT4] Activating W4-b{qat_block_size}-sym STE at ep {ep}/{args.epochs} "
                f"(reset best_score for QAT selection; pre-QAT rel_rmse={q_err['mean_rel_rmse']:.4f} / max={q_err['max_rel_rmse']:.4f})",
                flush=True,
            )
        elif qat_ctrl is not None and ep > qat_int4_start_epoch:
            qat_ctrl.set_state(True, 1.0)
        net.train()
        ep_indices = sample_epoch_indices(
            train_pools,
            offsets,
            rng,
            args.contrastive_repeats,
            warm_boost_new=warm_boost,
            event_repeats=event_repeats,
            clean_cold=eff_clean_cold,
            v13_extra_repeats=v13_extra_repeats,
            v13_ctx_flip_repeats=v13_ctx_flip_repeats,
            v16_chat_repeats=v16_chat_repeats,
            v17_pack_repeats=v17_pack_repeats,
            v18_pack_repeats=v18_pack_repeats,
            v18_mode_balance=v18_mode_balance,
            v18_min_chat_frac=v18_min_chat_frac,
            v18_min_event_frac=v18_min_event_frac,
        )
        order = rng.permutation(ep_indices)
        batches = buckets(train_packed, order, args.batch_size, shuffle=True, rng=rng)
        running = 0.0
        micro_seen = 0
        opt.zero_grad(set_to_none=True)
        n_batches = len(batches)
        half_eval_bi = max(grad_accum, ((n_batches // 2) // grad_accum) * grad_accum)
        for bi, idx in enumerate(batches):
            if max_steps > 0 and step >= max_steps:
                break
            if qat_ctrl is not None and ep == qat_int4_start_epoch:
                ramp_batches = max(1, int(0.25 * n_batches))
                qat_ctrl.set_state(True, min(1.0, float(bi + 1) / float(ramp_batches)))
            opt_win = bi // grad_accum
            win_start = opt_win * grad_accum
            cur_window = min(grad_accum, n_batches - win_start)
            is_first_in_win = (bi == win_start)
            is_accum_boundary = (bi == win_start + cur_window - 1)
            next_step = step + 1

            bt = collate_packed([train_packed[i] for i in idx], device)
            ty = torch.from_numpy(train_y[idx]).to(device)
            is_cold_b = torch.from_numpy(train_is_cold[idx]).to(device)
            soft_y_b = torch.from_numpy(train_soft_y[idx]).to(device)
            row_w_b = torch.from_numpy(train_row_w[idx]).to(device)
            has_vp_rows = bool(v17_pack_rows or v18_pack_rows)
            v17_row_w_b = torch.from_numpy(train_v17_row_w[idx]).to(device) if has_vp_rows else None
            is_surf_b = torch.from_numpy(train_is_surf[idx]).to(device)
            is_covert_b = torch.from_numpy(train_is_covert[idx]).to(device)
            py_aux_skip_b = torch.from_numpy(train_py_aux_skip[idx]).to(device) if has_vp_rows else None

            # Optional on-the-fly ground-truth GPU homophone augmentation on a random slice of sentences
            if online_homo_p > 0.0 and homo_tbl_gpu is not None:
                ids_b, types_b, mask_b, hc_b_t = bt
                row_sel = (torch.rand((ids_b.size(0), 1), device=device) < online_homo_p)
                if row_sel.any():
                    cnt_b = homo_cnt_gpu[ids_b]
                    elig = row_sel & (types_b == 0) & (ids_b != 101) & (ids_b != 102) & (cnt_b > 0)
                    rate_b = torch.empty((ids_b.size(0), 1), device=device).uniform_(0.18, 0.42)
                    pick = elig & (torch.rand(ids_b.shape, device=device) < rate_b)
                    if pick.any():
                        r_idx = (torch.rand(ids_b.shape, device=device) * cnt_b.clamp(min=1).float()).long()
                        repl = homo_tbl_gpu[ids_b, r_idx]
                        bt = (torch.where(pick, repl, ids_b), types_b, mask_b, hc_b_t)

            if use_amp:
                with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                    out = net(*bt, return_aux=net.has_att_trunk)
            else:
                out = net(*bt, return_aux=net.has_att_trunk)

            att_el = None
            py_fl = None
            py_hl = None
            has_py_r = None
            if net.has_dual_phonetic:
                el, sl, hl, fl, att_el, py_fl, py_hl, has_py_r = out
                fl = fl.float()
                att_el = att_el.float()
                py_fl = py_fl.float()
                py_hl = py_hl.float()
                has_py_r = has_py_r.float()
            elif net.has_att_trunk:
                el, sl, hl, fl, att_el = out
                fl = fl.float()
                att_el = att_el.float()
            elif net.has_surface_head:
                el, sl, hl, fl = out
                fl = fl.float()
            else:
                el, sl, hl = out
                fl = None
            py_cloaked_main = getattr(net, "last_py_pooled", None)

            el = el.float()
            sl = sl.float()
            hl = hl.float()

            # 1. Masked emotion loss (+ auxiliary upstream attitude trunk loss in v5+)
            loss = torch.tensor(0.0, device=device)
            em_mask = ty[:, 0] >= 0
            if em_mask.any():
                em_loss = F.cross_entropy(
                    el[em_mask], ty[em_mask, 0], weight=ew, label_smoothing=0.03
                )
                loss = loss + em_loss
                if att_el is not None:
                    att_loss = F.cross_entropy(
                        att_el[em_mask], ty[em_mask, 0], weight=ew, label_smoothing=0.03
                    )
                    loss = loss + 0.5 * att_loss

            def _smooth_bin(t):
                if bce_smooth > 0.0:
                    return t * (1.0 - 2.0 * bce_smooth) + bce_smooth
                return t

            def _wbce(z, target, *, pos_weight, mask_sel):
                if v17_row_w_b is None:
                    return F.binary_cross_entropy_with_logits(z, target, pos_weight=pos_weight)
                per = F.binary_cross_entropy_with_logits(z, target, pos_weight=pos_weight, reduction="none")
                w = v17_row_w_b[mask_sel].clamp(min=0.0)
                return (per * w).sum() / w.sum().clamp(min=1e-6)

            # 2. Masked standalone sarcasm loss (logit 0)
            sa_mask = ty[:, 1] >= 0
            if sa_mask.any():
                sa_loss = _wbce(sl[sa_mask, 0], _smooth_bin(ty[sa_mask, 1].float()), pos_weight=pos_sa, mask_sel=sa_mask)
                loss = loss + (1.15 if use_social_boost else 1.0) * sa_loss

            # 3. Masked contextual sarcasm loss (logit 1)
            ctx_mask = ty[:, 2] >= 0
            if ctx_mask.any():
                ctx_loss = _wbce(sl[ctx_mask, 1], _smooth_bin(ty[ctx_mask, 2].float()), pos_weight=pos_ctx, mask_sel=ctx_mask)
                loss = loss + (1.10 if use_social_boost else 1.0) * ctx_loss

            # 3b. Masked event sarcasm loss (logit 2 in v3+)
            if net.num_sarc_heads >= 3:
                ev_sa_mask = ty[:, 3] >= 0
                if ev_sa_mask.any():
                    ev_sa_loss = _wbce(sl[ev_sa_mask, 2], _smooth_bin(ty[ev_sa_mask, 3].float()), pos_weight=pos_ctx, mask_sel=ev_sa_mask)
                    loss = loss + (1.30 if use_social_boost else 1.2) * ev_sa_loss

            # 4. Masked standalone/general hostility loss (logit 0)
            hl_2d = hl.unsqueeze(-1) if hl.ndim == 1 else hl
            ho_mask = ty[:, 4] >= 0
            if ho_mask.any():
                ho_loss = _wbce(hl_2d[ho_mask, 0], _smooth_bin(ty[ho_mask, 4].float()), pos_weight=pos_host, mask_sel=ho_mask)
                loss = loss + 1.2 * ho_loss

            # 4a. Dedicated contextual (social/dialogue) hostility loss (logit 1 in v5+)
            if split_host_ctx:
                ho_ctx_mask = ty[:, 7] >= 0
                if ho_ctx_mask.any():
                    ho_ctx_loss = _wbce(hl_2d[ho_ctx_mask, 1], _smooth_bin(ty[ho_ctx_mask, 7].float()), pos_weight=pos_host_ctx, mask_sel=ho_ctx_mask)
                    loss = loss + 1.5 * ho_ctx_loss

            # 4b. Masked event hostility loss (logit 2 in v5+, logit 1 in v3-v4)
            if net.num_host_heads >= 2:
                ev_ho_mask = ty[:, 5] >= 0
                if ev_ho_mask.any():
                    ev_ho_loss = _wbce(hl_2d[ev_ho_mask, ev_h_idx], _smooth_bin(ty[ev_ho_mask, 5].float()), pos_weight=pos_ctx, mask_sel=ev_ho_mask)
                    loss = loss + (1.65 if use_social_boost else 1.5) * ev_ho_loss

            # 5. Masked surface hostility loss (explicit / overt verbal hostility in v4+)
            if net.has_surface_head and fl is not None:
                sf_mask = ty[:, 6] >= 0
                if sf_mask.any():
                    sf_loss = _wbce(fl[sf_mask], _smooth_bin(ty[sf_mask, 6].float()), pos_weight=pos_surf, mask_sel=sf_mask)
                    loss = loss + 1.2 * sf_loss

            # 6. Exact differentiable Noisy-OR joint any-hostility loss (preserves surf vs impl orthogonality
            #    while unlocking COLD / SWSR / ToxiCN general_offense & tightening joint decision boundary)
            if use_social_boost and net.has_surface_head and fl is not None:
                any_mask = ty[:, 8] >= 0
                if any_mask.any():
                    hc_b = bt[3].squeeze(-1) > 0.5
                    is_ev_b = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_b)
                    h_for_any = torch.where(
                        is_ev_b,
                        hl_2d[:, ev_h_idx],
                        torch.where(hc_b, hl_2d[:, ctx_h_idx], hl_2d[:, 0]),
                    )
                    y_a = ty[any_mask, 8].float()
                    any_pos_w = 1.35 if no_nc_corpora else 1.4
                    if unstarved_noisy_or:
                        has_sm = soft_y_b[any_mask] >= 0.0
                        cold_a = is_cold_b[any_mask]
                        fallback_soft = torch.where(cold_a, y_a * 0.88 + 0.06, y_a) if (clean_cold and not cold_clean_v2_dir) else y_a
                        y_soft_a = torch.where(has_sm, soft_y_b[any_mask], fallback_soft)
                        rw_a = torch.where(has_sm, row_w_b[any_mask], torch.where(cold_a, torch.full_like(y_a, 0.72), torch.full_like(y_a, 1.05)))
                        any_loss = unstarved_noisy_or_loss(
                            fl[any_mask],
                            h_for_any[any_mask],
                            y_a,
                            y_soft=y_soft_a,
                            row_weight=rw_a,
                            pos_weight=any_pos_w,
                            focal_gamma=focal_gamma,
                            is_covert_prior=is_covert_b[any_mask],
                            covert_route_weight=covert_route_weight,
                            is_surf_prior=is_surf_b[any_mask],
                            surf_route_weight=surf_route_weight,
                        )
                    else:
                        neg_log_1m_p = F.softplus(fl[any_mask]) + F.softplus(h_for_any[any_mask])
                        loss_pos = -torch.log((-torch.expm1(-neg_log_1m_p.clamp(min=1e-5))).clamp(min=1e-6))
                        loss_neg = neg_log_1m_p
                        if clean_cold or cold_clean_v2_dir:
                            has_sm = soft_y_b[any_mask] >= 0.0
                            cold_a = is_cold_b[any_mask]
                            y_soft = torch.where(has_sm, soft_y_b[any_mask], torch.where(cold_a, y_a * 0.88 + 0.06, y_a))
                            row_w = torch.where(has_sm, row_w_b[any_mask], torch.where(cold_a, torch.full_like(y_a, 0.68), torch.full_like(y_a, 1.15)))
                            per_row = y_soft * (any_pos_w * loss_pos) + (1.0 - y_soft) * loss_neg
                            any_loss = (row_w * per_row).sum() / row_w.sum().clamp(min=1e-6)
                        else:
                            any_loss = torch.where(y_a > 0.5, any_pos_w * loss_pos, loss_neg).mean()
                    loss = loss + (1.15 if no_nc_corpora else 0.55) * any_loss

            # 6b. Auxiliary pure-phonetic (+ IDS glyph + ASCII in fv>=12/13) supervision
            if net.has_dual_phonetic and py_aux_weight > 0.0 and py_fl is not None and py_hl is not None:
                py_ok = (has_py_r > 0.5) & (~py_aux_skip_b) if py_aux_skip_b is not None else (has_py_r > 0.5)
                py_loss = torch.tensor(0.0, device=device)
                py_sf_m = (ty[:, 6] >= 0) & py_ok
                if py_sf_m.any():
                    py_loss = py_loss + 1.2 * F.binary_cross_entropy_with_logits(
                        py_fl[py_sf_m], _smooth_bin(ty[py_sf_m, 6].float()), pos_weight=pos_surf
                    )
                py_ho_m = (ty[:, 4] >= 0) & py_ok
                if py_ho_m.any():
                    py_loss = py_loss + 0.7 * F.binary_cross_entropy_with_logits(
                        py_hl[py_ho_m, 0], _smooth_bin(ty[py_ho_m, 4].float()), pos_weight=pos_host
                    )
                if split_host_ctx:
                    py_hc_m = (ty[:, 7] >= 0) & py_ok
                    if py_hc_m.any():
                        py_loss = py_loss + 0.8 * F.binary_cross_entropy_with_logits(
                            py_hl[py_hc_m, 1], _smooth_bin(ty[py_hc_m, 7].float()), pos_weight=pos_host_ctx
                        )
                py_any_m = (ty[:, 8] >= 0) & py_ok
                if py_any_m.any():
                    hc_pb = bt[3].squeeze(-1) > 0.5
                    py_h_sel = torch.where(hc_pb, py_hl[:, ctx_h_idx], py_hl[:, 0])
                    y_pa = ty[py_any_m, 8].float()
                    if unstarved_noisy_or:
                        has_sm_p = soft_y_b[py_any_m] >= 0.0
                        cold_pa = is_cold_b[py_any_m]
                        y_ps = torch.where(has_sm_p, soft_y_b[py_any_m], torch.where(cold_pa, y_pa * 0.88 + 0.06, y_pa) if (clean_cold and not cold_clean_v2_dir) else y_pa)
                        rw_pa = torch.where(has_sm_p, row_w_b[py_any_m], torch.where(cold_pa, torch.full_like(y_pa, 0.72), torch.full_like(y_pa, 1.05)))
                        py_any_loss = unstarved_noisy_or_loss(
                            py_fl[py_any_m],
                            py_h_sel[py_any_m],
                            y_pa,
                            y_soft=y_ps,
                            row_weight=rw_pa,
                            pos_weight=1.30,
                            focal_gamma=focal_gamma,
                            is_covert_prior=is_covert_b[py_any_m],
                            covert_route_weight=min(covert_route_weight, 0.12),
                            is_surf_prior=is_surf_b[py_any_m],
                            surf_route_weight=surf_route_weight,
                        )
                    else:
                        py_nl = F.softplus(py_fl[py_any_m]) + F.softplus(py_h_sel[py_any_m])
                        py_lp = -torch.log((-torch.expm1(-py_nl.clamp(min=1e-5))).clamp(min=1e-6))
                        if clean_cold or cold_clean_v2_dir:
                            has_sm_p = soft_y_b[py_any_m] >= 0.0
                            cold_pa = is_cold_b[py_any_m]
                            y_ps = torch.where(has_sm_p, soft_y_b[py_any_m], torch.where(cold_pa, y_pa * 0.88 + 0.06, y_pa))
                            rw_pa = torch.where(has_sm_p, row_w_b[py_any_m], torch.where(cold_pa, torch.full_like(y_pa, 0.68), torch.full_like(y_pa, 1.15)))
                            pr_pa = y_ps * (1.3 * py_lp) + (1.0 - y_ps) * py_nl
                            py_any_loss = (rw_pa * pr_pa).sum() / rw_pa.sum().clamp(min=1e-6)
                        else:
                            py_any_loss = torch.where(y_pa > 0.5, 1.3 * py_lp, py_nl).mean()
                    py_loss = py_loss + (0.95 if no_nc_corpora else 0.40) * py_any_loss
                loss = loss + py_aux_weight * py_loss

            # 6b2. fv=15 Proposal 1A auxiliary r=1 sarcasm supervision (main labeled pass only)
            sl_r1_aux = getattr(net, "last_r1_sarc_logits", None)
            if sl_r1_aux is not None and v15_r1_sarc_weight > 0.0:
                sl_r1_f = sl_r1_aux.float()
                r1_s_loss = torch.tensor(0.0, device=device)
                if sa_mask.any():
                    r1_s_loss = r1_s_loss + (1.15 if use_social_boost else 1.0) * F.binary_cross_entropy_with_logits(
                        sl_r1_f[sa_mask, 0], _smooth_bin(ty[sa_mask, 1].float()), pos_weight=pos_sa
                    )
                if ctx_mask.any():
                    r1_s_loss = r1_s_loss + (1.10 if use_social_boost else 1.0) * F.binary_cross_entropy_with_logits(
                        sl_r1_f[ctx_mask, 1], _smooth_bin(ty[ctx_mask, 2].float()), pos_weight=pos_ctx
                    )
                if net.num_sarc_heads >= 3:
                    ev_sa_m_r1 = ty[:, 3] >= 0
                    if ev_sa_m_r1.any():
                        r1_s_loss = r1_s_loss + (1.30 if use_social_boost else 1.2) * F.binary_cross_entropy_with_logits(
                            sl_r1_f[ev_sa_m_r1, 2], _smooth_bin(ty[ev_sa_m_r1, 3].float()), pos_weight=pos_ctx
                        )
                loss = loss + v15_r1_sarc_weight * r1_s_loss

            # 6b3. fv=15 Proposal 2 UpLoop training-only r=1 deep supervision (L_sup(r1) + 0.5*L_kd(r1))
            r1_up_logits = getattr(net, "last_r1_logits", None)
            if r1_up_logits is not None and v15_r1_uploop_weight > 0.0:
                w_r1 = v15_r1_uploop_weight * (0.5 if (qat_ctrl is not None and qat_ctrl.active) else 1.0)
                el_r1, sl_r1, hl_r1, fl_r1 = (t.float() for t in r1_up_logits)
                hl_r1_2d = hl_r1.unsqueeze(-1) if hl_r1.ndim == 1 else hl_r1
                r1_sup = torch.tensor(0.0, device=device)
                if em_mask.any():
                    r1_sup = r1_sup + F.cross_entropy(el_r1[em_mask], ty[em_mask, 0], weight=ew, label_smoothing=0.03)
                if sa_mask.any():
                    r1_sup = r1_sup + F.binary_cross_entropy_with_logits(
                        sl_r1[sa_mask, 0], _smooth_bin(ty[sa_mask, 1].float()), pos_weight=pos_sa
                    )
                if ctx_mask.any():
                    r1_sup = r1_sup + F.binary_cross_entropy_with_logits(
                        sl_r1[ctx_mask, 1], _smooth_bin(ty[ctx_mask, 2].float()), pos_weight=pos_ctx
                    )
                if net.num_sarc_heads >= 3 and (ty[:, 3] >= 0).any():
                    m_e3 = ty[:, 3] >= 0
                    r1_sup = r1_sup + 1.2 * F.binary_cross_entropy_with_logits(
                        sl_r1[m_e3, 2], _smooth_bin(ty[m_e3, 3].float()), pos_weight=pos_ctx
                    )
                if ho_mask.any():
                    r1_sup = r1_sup + 1.2 * F.binary_cross_entropy_with_logits(
                        hl_r1_2d[ho_mask, 0], _smooth_bin(ty[ho_mask, 4].float()), pos_weight=pos_host
                    )
                if split_host_ctx and (ty[:, 7] >= 0).any():
                    m_h7 = ty[:, 7] >= 0
                    r1_sup = r1_sup + 1.5 * F.binary_cross_entropy_with_logits(
                        hl_r1_2d[m_h7, 1], _smooth_bin(ty[m_h7, 7].float()), pos_weight=pos_host_ctx
                    )
                if net.num_host_heads >= 2 and (ty[:, 5] >= 0).any():
                    m_h5 = ty[:, 5] >= 0
                    r1_sup = r1_sup + 1.5 * F.binary_cross_entropy_with_logits(
                        hl_r1_2d[m_h5, ev_h_idx], _smooth_bin(ty[m_h5, 5].float()), pos_weight=pos_ctx
                    )
                if net.has_surface_head and (ty[:, 6] >= 0).any():
                    m_f6 = ty[:, 6] >= 0
                    r1_sup = r1_sup + 1.2 * F.binary_cross_entropy_with_logits(
                        fl_r1[m_f6], _smooth_bin(ty[m_f6, 6].float()), pos_weight=pos_surf
                    )
                r1_kd = torch.tensor(0.0, device=device)
                if kd_targets is not None and kd_alpha > 0.0:
                    t_valid_r1 = torch.from_numpy(kd_targets["valid"][idx]).to(device)
                    if t_valid_r1.any():
                        hc_bk_r1 = bt[3].squeeze(-1) > 0.5
                        is_ev_bk_r1 = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_bk_r1)
                        t_batch_r1 = {
                            "valid": t_valid_r1,
                            "emo": torch.from_numpy(kd_targets["emo"][idx]).to(device=device, dtype=torch.float32),
                            "sarc": torch.from_numpy(kd_targets["sarc"][idx]).to(device=device, dtype=torch.float32),
                            "host": torch.from_numpy(kd_targets["host"][idx]).to(device=device, dtype=torch.float32),
                            "surf": torch.from_numpy(kd_targets["surf"][idx]).to(device=device, dtype=torch.float32),
                        }
                        if "agree_w" in kd_targets:
                            t_batch_r1["agree_w"] = torch.from_numpy(kd_targets["agree_w"][idx]).to(device=device, dtype=torch.float32)
                        r1_kd = multiteacher_kd_v13_loss(
                            {
                                "emo_logits": el_r1,
                                "att_emo_logits": None,
                                "sarc_logits": sl_r1,
                                "host_logits": hl_r1_2d,
                                "surf_logits": fl_r1,
                                "hint_vec": None,
                            },
                            t_batch_r1,
                            ty,
                            hc_bk_r1,
                            is_ev_bk_r1,
                            t_emo=kd_temp,
                            t_bin=(kd_temp_bin if kd_temp_bin > 0.0 else 1.5),
                            unlabeled_weight=kd_unlabeled_weight,
                            hint_weight=0.0,
                        )
                loss = loss + w_r1 * (r1_sup + 0.5 * r1_kd)

            # 6c. Multi-Teacher Knowledge Distillation (v13 multi-head temp + agreement-gated TAKD + hint KD, or v11 fallback)
            if kd_targets is not None and kd_alpha > 0.0:
                t_valid = torch.from_numpy(kd_targets["valid"][idx]).to(device)
                if t_valid.any():
                    use_v13_kd = kd_agree_gate or (hint_kd_weight > 0.0) or (kd_temp_bin > 0.0)
                    if use_v13_kd and fl is not None:
                        hc_bk = bt[3].squeeze(-1) > 0.5
                        is_ev_bk = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_bk)
                        s_out_kd = {
                            "emo_logits": el,
                            "att_emo_logits": att_el,
                            "sarc_logits": sl,
                            "host_logits": hl_2d,
                            "surf_logits": fl,
                            "hint_vec": getattr(net, "last_hint", None),
                        }
                        t_batch_kd = {
                            "valid": t_valid,
                            "emo": torch.from_numpy(kd_targets["emo"][idx]).to(device=device, dtype=torch.float32),
                            "sarc": torch.from_numpy(kd_targets["sarc"][idx]).to(device=device, dtype=torch.float32),
                            "host": torch.from_numpy(kd_targets["host"][idx]).to(device=device, dtype=torch.float32),
                            "surf": torch.from_numpy(kd_targets["surf"][idx]).to(device=device, dtype=torch.float32),
                        }
                        if "agree_w" in kd_targets:
                            t_batch_kd["agree_w"] = torch.from_numpy(kd_targets["agree_w"][idx]).to(device=device, dtype=torch.float32)
                        if "hint" in kd_targets:
                            t_batch_kd["hint"] = torch.from_numpy(kd_targets["hint"][idx]).to(device=device, dtype=torch.float32)
                        kd_loss = multiteacher_kd_v13_loss(
                            s_out_kd,
                            t_batch_kd,
                            ty,
                            hc_bk,
                            is_ev_bk,
                            t_emo=kd_temp,
                            t_bin=(kd_temp_bin if kd_temp_bin > 0.0 else 1.5),
                            unlabeled_weight=kd_unlabeled_weight,
                            hint_weight=hint_kd_weight,
                        )
                        loss = loss + kd_alpha * kd_loss
                    else:
                        T = kd_temp
                        T2 = T * T
                        t_el = torch.from_numpy(kd_targets["emo"][idx]).to(device=device, dtype=torch.float32)
                        t_sl = torch.from_numpy(kd_targets["sarc"][idx]).to(device=device, dtype=torch.float32)
                        t_hl = torch.from_numpy(kd_targets["host"][idx]).to(device=device, dtype=torch.float32)
                        t_fl = torch.from_numpy(kd_targets["surf"][idx]).to(device=device, dtype=torch.float32)

                        kd_loss = torch.tensor(0.0, device=device)
                        em_kd_l = em_mask & t_valid
                        if em_kd_l.any():
                            t_emo_p = F.softmax(t_el[em_kd_l] / T, dim=-1)
                            kd_loss = kd_loss + F.kl_div(
                                F.log_softmax(el[em_kd_l] / T, dim=-1),
                                t_emo_p,
                                reduction="batchmean",
                            ) * T2
                            if att_el is not None:
                                kd_loss = kd_loss + 0.30 * F.kl_div(
                                    F.log_softmax(att_el[em_kd_l] / T, dim=-1),
                                    t_emo_p,
                                    reduction="batchmean",
                                ) * T2
                        em_kd_u = (~em_mask) & t_valid
                        if kd_unlabeled_weight > 0.0 and em_kd_u.any():
                            t_emo_u = F.softmax(t_el[em_kd_u] / T, dim=-1)
                            kd_loss = kd_loss + kd_unlabeled_weight * F.kl_div(
                                F.log_softmax(el[em_kd_u] / T, dim=-1),
                                t_emo_u,
                                reduction="batchmean",
                            ) * T2
                            if att_el is not None:
                                kd_loss = kd_loss + (0.30 * kd_unlabeled_weight) * F.kl_div(
                                    F.log_softmax(att_el[em_kd_u] / T, dim=-1),
                                    t_emo_u,
                                    reduction="batchmean",
                                ) * T2

                        def _bin_kd(s_z, t_z, m):
                            if not m.any():
                                return 0.0
                            return F.binary_cross_entropy_with_logits(
                                s_z[m] / T, torch.sigmoid(t_z[m] / T)
                            ) * T2

                        kd_loss = kd_loss + _bin_kd(sl[:, 0], t_sl[:, 0], sa_mask & t_valid)
                        kd_loss = kd_loss + _bin_kd(sl[:, 1], t_sl[:, 1], ctx_mask & t_valid)
                        if net.num_sarc_heads >= 3:
                            kd_loss = kd_loss + _bin_kd(sl[:, 2], t_sl[:, 2], (ty[:, 3] >= 0) & t_valid)
                        if kd_unlabeled_weight > 0.0 and (use_synth_v10 or use_synth_v11 or use_synth_v12):
                            hc_b_s = bt[3].squeeze(-1) > 0.5
                            is_ev_b_s = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_b_s)
                            u_sa_s = (~hc_b_s) & (~is_ev_b_s) & (~sa_mask) & t_valid
                            kd_loss = kd_loss + (0.5 * kd_unlabeled_weight) * _bin_kd(sl[:, 0], t_sl[:, 0], u_sa_s)
                            u_ctx_s = hc_b_s & (~is_ev_b_s) & (~ctx_mask) & t_valid
                            kd_loss = kd_loss + (0.5 * kd_unlabeled_weight) * _bin_kd(sl[:, 1], t_sl[:, 1], u_ctx_s)

                        kd_loss = kd_loss + 1.2 * _bin_kd(hl_2d[:, 0], t_hl[:, 0], ho_mask & t_valid)
                        if split_host_ctx:
                            kd_loss = kd_loss + 1.4 * _bin_kd(hl_2d[:, 1], t_hl[:, 1], (ty[:, 7] >= 0) & t_valid)
                        if net.num_host_heads >= 2:
                            kd_loss = kd_loss + 1.3 * _bin_kd(hl_2d[:, ev_h_idx], t_hl[:, 2], (ty[:, 5] >= 0) & t_valid)

                        if net.has_surface_head and fl is not None:
                            sf_kd_l = (ty[:, 6] >= 0) & t_valid
                            kd_loss = kd_loss + 1.3 * _bin_kd(fl, t_fl, sf_kd_l)
                            if kd_unlabeled_weight > 0.0:
                                sf_kd_u = (ty[:, 6] < 0) & t_valid
                                kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(fl, t_fl, sf_kd_u)
                                hc_b2 = bt[3].squeeze(-1) > 0.5
                                is_ev_b2 = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_b2)
                                u_sa_h = (~hc_b2) & (~is_ev_b2) & (ty[:, 4] < 0) & t_valid
                                kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(hl_2d[:, 0], t_hl[:, 0], u_sa_h)
                                if split_host_ctx:
                                    u_ctx_h = hc_b2 & (~is_ev_b2) & (ty[:, 7] < 0) & t_valid
                                    kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(hl_2d[:, 1], t_hl[:, 1], u_ctx_h)

                        loss = loss + kd_alpha * kd_loss

            # 6d. Multi-task R-Drop consistency (33% of optimizer steps post-warmup; safe with grad_accum & grad_ckpt!)
            if rdrop_weight > 0.0 and fl is not None and (opt_win % 3 == 0) and (next_step > min(100, warm_steps) or max_steps > 0):
                if use_amp:
                    with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                        out_rd = net(*bt, return_aux=False)
                else:
                    out_rd = net(*bt, return_aux=False)
                el2, sl2, hl2, fl2 = out_rd[:4]
                hl2_2d = hl2.unsqueeze(-1) if hl2.ndim == 1 else hl2
                rd_loss = rdrop_multitask_loss(
                    {"emo_logits": el, "sarc_logits": sl, "host_logits": hl_2d, "surf_logits": fl},
                    {"emo_logits": el2, "sarc_logits": sl2, "host_logits": hl2_2d, "surf_logits": fl2},
                )
                loss = loss + rdrop_weight * rd_loss

            # 6e. Minimal-pair context-flip margin loss (stratified social + event on first micro-batch)
            extra_unscaled_loss = None
            if ctx_flip_margin_weight > 0.0 and ctx_flip_pairs and is_first_in_win and (opt_win % ctx_flip_every == (1 % ctx_flip_every) or max_steps > 0):
                picked_pairs = []
                if ctx_flip_pairs_social and ctx_flip_pairs_event:
                    k_ev = min(len(ctx_flip_pairs_event), max(1, ctx_flip_k // 2))
                    k_soc = min(len(ctx_flip_pairs_social), ctx_flip_k - k_ev)
                    rem = ctx_flip_k - (k_ev + k_soc)
                    if rem > 0 and len(ctx_flip_pairs_event) > k_ev:
                        add_ev = min(rem, len(ctx_flip_pairs_event) - k_ev)
                        k_ev += add_ev
                        rem -= add_ev
                    if rem > 0 and len(ctx_flip_pairs_social) > k_soc:
                        k_soc += min(rem, len(ctx_flip_pairs_social) - k_soc)
                    for pi_e in rng.choice(len(ctx_flip_pairs_event), size=k_ev, replace=False):
                        picked_pairs.append(ctx_flip_pairs_event[int(pi_e)])
                    for pi_s in rng.choice(len(ctx_flip_pairs_social), size=k_soc, replace=False):
                        picked_pairs.append(ctx_flip_pairs_social[int(pi_s)])
                else:
                    k_mp = min(ctx_flip_k, len(ctx_flip_pairs))
                    for pi_mp in rng.choice(len(ctx_flip_pairs), size=k_mp, replace=False):
                        picked_pairs.append(ctx_flip_pairs[int(pi_mp)])
                mp_packed = []
                mp_meta = []
                for pos_i, neg_i, kind_mp, is_ev_mp in picked_pairs:
                    mp_packed.append(train_packed[pos_i])
                    mp_packed.append(train_packed[neg_i])
                    mp_meta.append((kind_mp, is_ev_mp))
                bt_mp = collate_packed(mp_packed, device)
                if use_amp:
                    with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                        out_mp = net(*bt_mp, return_aux=False)
                else:
                    out_mp = net(*bt_mp, return_aux=False)
                _, sl_mp, hl_mp = out_mp[:3]
                hl_mp_2d = hl_mp.unsqueeze(-1) if hl_mp.ndim == 1 else hl_mp
                z_tox_list, z_ben_list = [], []
                for mi, (kind_mp, is_ev_mp) in enumerate(mp_meta):
                    p_pos, p_neg = 2 * mi, 2 * mi + 1
                    if kind_mp == "sarc":
                        col_s = 2 if (is_ev_mp and net.num_sarc_heads >= 3) else 1
                        z_tox_list.append(sl_mp[p_pos, col_s])
                        z_ben_list.append(sl_mp[p_neg, col_s])
                    else:
                        col_h = ev_h_idx if (is_ev_mp and net.num_host_heads >= 2) else ctx_h_idx
                        z_tox_list.append(hl_mp_2d[p_pos, col_h])
                        z_ben_list.append(hl_mp_2d[p_neg, col_h])
                if z_tox_list:
                    mp_loss = ctx_flip_margin_loss(torch.stack(z_tox_list), torch.stack(z_ben_list), margin=2.0)
                    extra_unscaled_loss = ctx_flip_margin_weight * mp_loss

            # 6f. Reply-pure surface context-invariance loss (25% of optimizer steps -> fixes SP15!)
            if surf_inv_weight > 0.0 and fl is not None and (opt_win % 4 == 2 or max_steps > 0):
                hc_bi = bt[3].squeeze(-1) > 0.5
                is_ev_bi = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_bi)
                inv_m = hc_bi & (~is_ev_bi) & ((ty[:, 6] >= 0) | (ty[:, 8] >= 0))
                if inv_m.any():
                    ids_i, types_i, mask_i, hc_i = bt
                    sa_m = (types_i[inv_m] == 0) & (mask_i[inv_m] > 0)
                    sa_ids = ids_i[inv_m] * sa_m.long()
                    sa_types = torch.zeros_like(types_i[inv_m])
                    sa_mask = sa_m.long()
                    sa_hc = torch.zeros_like(hc_i[inv_m])
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                                out_sa = net(sa_ids, sa_types, sa_mask, sa_hc, return_aux=False)
                        else:
                            out_sa = net(sa_ids, sa_types, sa_mask, sa_hc, return_aux=False)
                        fl_sa = out_sa[3].float()
                    loss = loss + surf_inv_weight * surf_ctx_invariance_loss(fl[inv_m], fl_sa.detach())

            # 6g. Gold-Guarded Yanwai v17 + v18 Teacher Soft-Label KD (boosts calm threats/dehumanization/irony on edge!)
            if v17_tsoft is not None:
                ts_sm = torch.from_numpy(v17_tsoft["sarc_m"][idx]).to(device)
                ts_fm = torch.from_numpy(v17_tsoft["surf_m"][idx]).to(device)
                ts_im = torch.from_numpy(v17_tsoft["impl_m"][idx]).to(device)
                ts_em = torch.from_numpy(v17_tsoft["emo_m"][idx]).to(device)
                if ts_sm.any() or ts_fm.any() or ts_im.any() or ts_em.any():
                    ts_tw = torch.from_numpy(v17_tsoft["tw"][idx]).to(device)
                    ts_lw = torch.from_numpy(v17_tsoft["loss_w"][idx]).to(device)
                    hc_ts = bt[3].squeeze(-1) > 0.5
                    is_ev_ts = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_ts)
                    v17_kd_l = torch.tensor(0.0, device=device)
                    if ts_sm.any():
                        s_sel_ts = torch.where(
                            is_ev_ts & (net.num_sarc_heads >= 3),
                            sl[:, min(2, net.num_sarc_heads - 1)],
                            torch.where(hc_ts, sl[:, 1], sl[:, 0]),
                        )
                        tp_s = torch.from_numpy(v17_tsoft["sarc_p"][idx]).to(device)
                        per_s = F.binary_cross_entropy_with_logits(s_sel_ts[ts_sm], tp_s[ts_sm], reduction="none")
                        v17_kd_l = v17_kd_l + 0.9 * (per_s * ts_tw[ts_sm] * ts_lw[ts_sm]).sum() / ts_tw[ts_sm].sum().clamp(min=1e-6)
                    if ts_fm.any() and fl is not None:
                        tp_f = torch.from_numpy(v17_tsoft["surf_p"][idx]).to(device)
                        per_f = F.binary_cross_entropy_with_logits(fl[ts_fm], tp_f[ts_fm], reduction="none")
                        v17_kd_l = v17_kd_l + 1.1 * (per_f * ts_tw[ts_fm] * ts_lw[ts_fm]).sum() / ts_tw[ts_fm].sum().clamp(min=1e-6)
                    if ts_im.any():
                        h_sel_ts = torch.where(
                            is_ev_ts & (net.num_host_heads >= 2),
                            hl_2d[:, ev_h_idx],
                            torch.where(hc_ts, hl_2d[:, ctx_h_idx], hl_2d[:, 0]),
                        )
                        tp_i = torch.from_numpy(v17_tsoft["impl_p"][idx]).to(device)
                        per_i = F.binary_cross_entropy_with_logits(h_sel_ts[ts_im], tp_i[ts_im], reduction="none")
                        v17_kd_l = v17_kd_l + 1.2 * (per_i * ts_tw[ts_im] * ts_lw[ts_im]).sum() / ts_tw[ts_im].sum().clamp(min=1e-6)
                    if ts_em.any():
                        tp_e = torch.from_numpy(v17_tsoft["emo_p"][idx]).to(device)
                        per_e = F.kl_div(F.log_softmax(el[ts_em], dim=-1), tp_e[ts_em], reduction="none").sum(dim=-1)
                        v17_kd_l = v17_kd_l + 0.35 * (per_e * ts_tw[ts_em] * ts_lw[ts_em]).sum() / ts_tw[ts_em].sum().clamp(min=1e-6)
                    loss = loss + v17_kd_l

            # 6h. Yanwai v17/v18 Multi-Syllable Clean-Anchor Cross-View Consistency + Phonetic Hidden Cosine KD
            if v17_n_anchors > 0 and (v17_clean_anchor_weight > 0.0 or v18_clean_anchor_hidden_weight > 0.0) and (next_step > min(100, warm_steps) or max_steps > 0):
                anc_pos = [j for j, gi in enumerate(idx) if v17_anchor_packed[gi] is not None]
                if anc_pos:
                    bt_anc = collate_packed([v17_anchor_packed[idx[j]] for j in anc_pos], device)
                    need_py_hid = bool(
                        v18_clean_anchor_hidden_weight > 0.0
                        and net.has_dual_phonetic
                        and py_cloaked_main is not None
                    )
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                                out_anc = net(*bt_anc, return_aux=need_py_hid)
                        else:
                            out_anc = net(*bt_anc, return_aux=need_py_hid)
                        sl_a = out_anc[1].float()
                        hl_a = out_anc[2].float()
                        hl_a_2d = hl_a.unsqueeze(-1) if hl_a.ndim == 1 else hl_a
                        fl_a = out_anc[3].float() if net.has_surface_head else None
                        py_anc_clean = getattr(net, "last_py_pooled", None) if need_py_hid else None
                    ap_t = torch.as_tensor(anc_pos, dtype=torch.long, device=device)
                    if v17_clean_anchor_weight > 0.0:
                        anc_l = (
                            0.5 * F.binary_cross_entropy_with_logits(sl[ap_t], torch.sigmoid(sl_a.detach()))
                            + 1.0 * F.binary_cross_entropy_with_logits(hl_2d[ap_t], torch.sigmoid(hl_a_2d.detach()))
                        )
                        if fl is not None and fl_a is not None:
                            anc_l = anc_l + 1.2 * F.binary_cross_entropy_with_logits(fl[ap_t], torch.sigmoid(fl_a.detach()))
                        if net.has_dual_phonetic and py_fl is not None and py_hl is not None and fl_a is not None:
                            py_ap_ok = has_py_r[ap_t] > 0.5
                            if py_ap_ok.any():
                                anc_l = anc_l + 0.6 * F.binary_cross_entropy_with_logits(
                                    py_fl[ap_t][py_ap_ok], torch.sigmoid(fl_a.detach()[py_ap_ok])
                                )
                                anc_l = anc_l + 0.4 * F.binary_cross_entropy_with_logits(
                                    py_hl[ap_t][py_ap_ok], torch.sigmoid(hl_a_2d.detach()[py_ap_ok])
                                )
                        loss = loss + v17_clean_anchor_weight * anc_l
                    if need_py_hid and py_anc_clean is not None and has_py_r is not None:
                        py_ap_ok = has_py_r[ap_t] > 0.5
                        if py_ap_ok.any():
                            py_cos = (
                                1.0
                                - F.cosine_similarity(
                                    py_cloaked_main[ap_t][py_ap_ok].float(),
                                    py_anc_clean.detach()[py_ap_ok].float(),
                                    dim=-1,
                                )
                            ).mean()
                            loss = loss + v18_clean_anchor_hidden_weight * py_cos

            # 7. GPU-native paired Clean <-> Homophone consistency distillation (25% of opt steps post-warmup)
            if homo_consist > 0.0 and homo_tbl_gpu is not None and next_step > min(200, warm_steps) and (opt_win % 4 == 0):
                ids_b, types_b, mask_b, hc_b_t = bt
                cnt_b = homo_cnt_gpu[ids_b]
                elig = (types_b == 0) & (ids_b != 101) & (ids_b != 102) & (cnt_b > 0)
                rate_b = torch.empty((ids_b.size(0), 1), device=device).uniform_(0.22, 0.45)
                pick = elig & (torch.rand(ids_b.shape, device=device) < rate_b)
                if pick.any():
                    r_idx = (torch.rand(ids_b.shape, device=device) * cnt_b.clamp(min=1).float()).long()
                    repl = homo_tbl_gpu[ids_b, r_idx]
                    ids_h = torch.where(pick, repl, ids_b)
                    if use_amp:
                        with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                            out_h = net(ids_h, types_b, mask_b, hc_b_t, return_aux=False)
                    else:
                        out_h = net(ids_h, types_b, mask_b, hc_b_t, return_aux=False)
                    if net.has_surface_head:
                        el_h, sl_h, hl_h, fl_h = out_h
                        fl_h = fl_h.float()
                    else:
                        el_h, sl_h, hl_h = out_h
                        fl_h = None
                    el_h, sl_h, hl_h = el_h.float(), sl_h.float(), hl_h.float()
                    hl_h_2d = hl_h.unsqueeze(-1) if hl_h.ndim == 1 else hl_h

                    # Soft-target probability distillation from clean twin -> homophone twin
                    c_emo = F.kl_div(F.log_softmax(el_h, dim=-1), F.softmax(el.detach(), dim=-1), reduction="batchmean")
                    c_sarc = F.binary_cross_entropy_with_logits(sl_h, torch.sigmoid(sl.detach()))
                    c_host = F.binary_cross_entropy_with_logits(hl_h_2d, torch.sigmoid(hl_2d.detach()))
                    c_tot = 0.25 * c_emo + 0.6 * c_sarc + 1.0 * c_host
                    if fl_h is not None and fl is not None:
                        c_surf = F.binary_cross_entropy_with_logits(fl_h, torch.sigmoid(fl.detach()))
                        c_tot = c_tot + 1.2 * c_surf
                    loss = loss + homo_consist * c_tot

            # 7b. Opt-in Track 3B Semi-Supervised Unlabeled MIT LCCC Cross-Family KD (once per v13_unlabeled_every opt steps)
            if (
                v13_unlab_packed is not None
                and v13_unlab_kd is not None
                and v13_unlabeled_kd_weight > 0.0
                and is_first_in_win
                and (opt_win % v13_unlabeled_every == 0 or max_steps > 0)
            ):
                u_bs = min(max(16, args.batch_size), 64, len(v13_unlab_packed))
                u_pick = rng.choice(len(v13_unlab_packed), size=u_bs, replace=False)
                bt_u = collate_packed([v13_unlab_packed[int(j)] for j in u_pick], device)
                if use_amp:
                    with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                        out_u = net(*bt_u, return_aux=(hint_kd_weight > 0.0))
                else:
                    out_u = net(*bt_u, return_aux=(hint_kd_weight > 0.0))
                el_u, sl_u, hl_u = out_u[:3]
                fl_u = out_u[3] if net.has_surface_head else None
                hl_u_2d = hl_u.unsqueeze(-1) if hl_u.ndim == 1 else hl_u
                hc_u = bt_u[3].squeeze(-1) > 0.5
                is_ev_u = torch.zeros_like(hc_u)
                ty_u = torch.full((u_bs, 9), -1, dtype=torch.long, device=device)
                t_u_kd = {
                    "valid": torch.ones((u_bs,), dtype=torch.bool, device=device),
                    "emo": torch.from_numpy(v13_unlab_kd["emo"][u_pick]).to(device=device, dtype=torch.float32),
                    "sarc": torch.from_numpy(v13_unlab_kd["sarc"][u_pick]).to(device=device, dtype=torch.float32),
                    "host": torch.from_numpy(v13_unlab_kd["host"][u_pick]).to(device=device, dtype=torch.float32),
                    "surf": torch.from_numpy(v13_unlab_kd["surf"][u_pick]).to(device=device, dtype=torch.float32),
                    "agree_w": torch.from_numpy(v13_unlab_kd["agree_w"][u_pick]).to(device=device, dtype=torch.float32),
                }
                if "hint" in v13_unlab_kd:
                    t_u_kd["hint"] = torch.from_numpy(v13_unlab_kd["hint"][u_pick]).to(device=device, dtype=torch.float32)
                s_u_kd = {
                    "emo_logits": el_u.float(),
                    "att_emo_logits": None,
                    "sarc_logits": sl_u.float(),
                    "host_logits": hl_u_2d.float(),
                    "surf_logits": fl_u.float() if fl_u is not None else torch.zeros((u_bs,), device=device),
                    "hint_vec": getattr(net, "last_hint", None),
                }
                u_kd_loss = multiteacher_kd_v13_loss(
                    s_u_kd,
                    t_u_kd,
                    ty_u,
                    hc_u,
                    is_ev_u,
                    t_emo=kd_temp,
                    t_bin=(kd_temp_bin if kd_temp_bin > 0.0 else 1.5),
                    unlabeled_weight=1.0,
                    hint_weight=(hint_kd_weight if "hint" in t_u_kd else 0.0),
                )
                extra_unscaled_loss = (
                    (v13_unlabeled_kd_weight * u_kd_loss)
                    if extra_unscaled_loss is None
                    else (extra_unscaled_loss + v13_unlabeled_kd_weight * u_kd_loss)
                )

            scaled_loss = loss / float(cur_window)
            if extra_unscaled_loss is not None:
                scaled_loss = scaled_loss + extra_unscaled_loss
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running += loss.item() + (extra_unscaled_loss.item() if extra_unscaled_loss is not None else 0.0)
            micro_seen += 1

            if is_accum_boundary:
                step += 1
                if step <= warm_steps:
                    factor = step / warm_steps
                else:
                    prog = (step - warm_steps) / max(1, total_steps - warm_steps)
                    factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for g in opt.param_groups:
                    g["lr"] = args.lr * g["lr_mult"] * factor
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                _update_ema()

                if step % 200 == 0 or (bi + 1) == n_batches:
                    print(
                        f"  ep {ep}/{args.epochs} step {step} (batch {bi + 1}/{n_batches}) "
                        f"loss={running / max(1, micro_seen):.3f} elapsed={time.monotonic() - ep_t0:.1f}s",
                        flush=True,
                    )
                if eval_half_epoch and (bi + 1) == half_eval_bi and ep >= 1:
                    _run_validation(ep - 0.5, running / max(1, micro_seen))

                if max_steps > 0 and step >= max_steps:
                    break

        # Evaluate on all held-out natural selection splits
        _run_validation(ep, running / max(1, micro_seen))
        if max_steps > 0 and step >= max_steps:
            break

    # =========================================================================
    # POST-HOC CALIBRATION ON HELD-OUT NATURAL CALIBRATION SPLITS
    # =========================================================================
    print(f"\nLoading best epoch {best_epoch} (score={best_score:.4f}) for held-out calibration...", flush=True)
    net.load_state_dict(load_file(str(out_dir / "model.safetensors")), strict=True)
    net.to(device).eval()
    qat_final_err = None
    if qat_ctrl is not None:
        qat_final_err = qat_ctrl.measure_quant_error()
        # Keep post-hoc calibration in FP32 so base metadata.json is exact for PT/INT8 and
        # recalibrate_int4_onnx.py aligns deployed SQ-A8W4-b64-sym INT4 cleanly (zero double-shift!)
        qat_ctrl.set_state(False, 0.0)
        print(
            f"  [QAT-INT4] Best QAT checkpoint loaded (post-QAT W4 rel_rmse={qat_final_err['mean_rel_rmse']:.4f} "
            f"/ max={qat_final_err['max_rel_rmse']:.4f}); calibrating base metadata in FP32",
            flush=True,
        )

    cal_pools = {k: _cap_pool(rs, eval_cap) for k, rs in corpora["cal"].items()}
    cal_packed = {
        k: pack_rows(
            tok,
            rs,
            max_len=max_len,
            keep_emoji_tokens=(not k.startswith("comment1000")),
            cldr_emoji=(use_cldr_emoji and not k.startswith("comment1000")),
        )
        for k, rs in cal_pools.items()
    }
    cal_y = {
        k: make_labels_array(
            rs,
            split_host_ctx=split_host_ctx,
            v13_is_surface_map=(v13_cf_meta.get("is_surface_map") if k == "chat" else None),
        )
        for k, rs in cal_pools.items()
    }

    # 1. Emotion temperature on NLPCC dev (+ CMMA cal if present, else + event cal)
    el_n, _, _, _ = eval_logits(net, cal_packed["nlpcc"], device)
    emo_z_list = [el_n]
    emo_y_list = [cal_y["nlpcc"][:, 0]]
    sl_cm = None
    if "cmma" in cal_packed:
        el_cm, sl_cm, _, _ = eval_logits(net, cal_packed["cmma"], device)
        emo_z_list.append(el_cm)
        emo_y_list.append(cal_y["cmma"][:, 0])
    elif "event" in cal_packed:
        el_ev_t, _, _, _ = eval_logits(net, cal_packed["event"], device)
        m_ev_e = cal_y["event"][:, 0] >= 0
        if m_ev_e.any():
            emo_z_list.append(el_ev_t[m_ev_e])
            emo_y_list.append(cal_y["event"][m_ev_e, 0])
    emo_temp = fit_temperature(np.vstack(emo_z_list), np.concatenate(emo_y_list))

    # 2. Weibo-irony Platt & thresholds (CIRON dev)
    _, sl_ci, _, _ = eval_logits(net, cal_packed["ciron"], device)
    m_ci = cal_y["ciron"][:, 1] >= 0
    platt_wb = fit_platt(sl_ci[m_ci, 0], cal_y["ciron"][m_ci, 1])
    p_ci = expit(platt_wb[0] * sl_ci[m_ci, 0] + platt_wb[1])
    th_wb = {
        "conservative": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.02),
        "balanced": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.05),
        "sensitive": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.10),
    }

    # 3. Standalone sarcasm Platt & thresholds (Comment1000 if present, else CIRON dev)
    if "comment1000" in cal_packed and "comment1000_op" in cal_packed:
        _, sl_c1c, _, _ = eval_logits(net, cal_packed["comment1000"], device)
        _, sl_c1o, _, _ = eval_logits(net, cal_packed["comment1000_op"], device)
        m_c1c = cal_y["comment1000"][:, 1] >= 0
        m_c1o = cal_y["comment1000_op"][:, 1] >= 0
        platt_sa = fit_platt(sl_c1c[m_c1c, 0], cal_y["comment1000"][m_c1c, 1])
        p_c1o = expit(platt_sa[0] * sl_c1o[m_c1o, 0] + platt_sa[1])
        th_sa = {
            "conservative": threshold_for_fpr(p_c1o, cal_y["comment1000_op"][m_c1o, 1], 0.025),
            "balanced": threshold_for_fpr(p_c1o, cal_y["comment1000_op"][m_c1o, 1], 0.06),
            "sensitive": threshold_for_fpr(p_c1o, cal_y["comment1000_op"][m_c1o, 1], 0.14),
        }
    else:
        platt_sa = list(platt_wb)
        th_sa = {
            "conservative": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.025),
            "balanced": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.06),
            "sensitive": threshold_for_fpr(p_ci, cal_y["ciron"][m_ci, 1], 0.14),
        }

    # 4. Social sarcasm Platt & thresholds on balanced CCAC cal + ToSarcasm dev (+ CMMA cal if present)
    _, sl_ccc, _, _ = eval_logits(net, cal_packed["ccac"], device)
    _, sl_tsd, _, _ = eval_logits(net, cal_packed["tosarcasm"], device)
    cc_cal_y = cal_y["ccac"][:, 2]
    c_neg_i = np.flatnonzero(cc_cal_y == 0)
    c_pos_i = np.flatnonzero(cc_cal_y == 1)
    sub_cc = np.concatenate([
        rng.choice(c_neg_i, size=min(500, len(c_neg_i)), replace=False),
        rng.choice(c_pos_i, size=min(500, len(c_pos_i)), replace=False),
    ])
    m_tsd = cal_y["tosarcasm"][:, 2] >= 0
    soc_z_parts = [sl_ccc[sub_cc, 1], sl_tsd[m_tsd, 1]]
    soc_y_parts = [cc_cal_y[sub_cc], cal_y["tosarcasm"][m_tsd, 2]]
    if "cmma" in cal_packed and sl_cm is not None:
        m_cm = cal_y["cmma"][:, 2] >= 0
        soc_z_parts.append(sl_cm[m_cm, 1])
        soc_y_parts.append(cal_y["cmma"][m_cm, 2])
    soc_z = np.concatenate(soc_z_parts)
    soc_y = np.concatenate(soc_y_parts)
    platt_soc = fit_platt(soc_z, soc_y)
    p_soc = expit(platt_soc[0] * soc_z + platt_soc[1])
    th_soc = {
        "conservative": threshold_for_fpr(p_soc, soc_y, 0.025),
        "balanced": threshold_for_fpr(p_soc, soc_y, 0.06),
        "sensitive": threshold_for_fpr(p_soc, soc_y, 0.12),
    }

    # 5. Dialogue sarcasm Platt & thresholds (CMMA cal if present, else ToSarcasm dev)
    if "cmma" in cal_packed and sl_cm is not None:
        m_cm = cal_y["cmma"][:, 2] >= 0
        platt_dlg = fit_platt(sl_cm[m_cm, 1], cal_y["cmma"][m_cm, 2])
        p_dlg = expit(platt_dlg[0] * sl_cm[m_cm, 1] + platt_dlg[1])
        th_dlg = {
            "conservative": threshold_for_fpr(p_dlg, cal_y["cmma"][m_cm, 2], 0.03),
            "balanced": threshold_for_fpr(p_dlg, cal_y["cmma"][m_cm, 2], 0.10),
            "sensitive": threshold_for_fpr(p_dlg, cal_y["cmma"][m_cm, 2], 0.22),
        }
    else:
        platt_dlg = fit_platt(sl_tsd[m_tsd, 1], cal_y["tosarcasm"][m_tsd, 2])
        p_dlg = expit(platt_dlg[0] * sl_tsd[m_tsd, 1] + platt_dlg[1])
        th_dlg = {
            "conservative": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_tsd, 2], 0.03),
            "balanced": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_tsd, 2], 0.08),
            "sensitive": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_tsd, 2], 0.18),
        }

    # 6. Implied hostility & surface hostility Platt + empirical FPR thresholds
    platt_host_soc = None
    th_host_soc = None
    platt_surf = None
    th_surf_gen = None
    platt_surf_soc = None
    th_surf_soc = None

    v18_fixed_fpr_diag = {}
    if "toxicn" in cal_packed and "toxicn" in sel_packed and not (honest_cal and net.has_surface_head and ("cold" in cal_packed or "swsr" in cal_packed)):
        _, _, hl_txc, fl_txc = eval_logits(net, cal_packed["toxicn"], device)
        _, _, hl_txs, fl_txs = eval_logits(net, sel_packed["toxicn"], device)
        m_txc = cal_y["toxicn"][:, 4] >= 0
        m_txs = sel_y["toxicn"][:, 4] >= 0
        platt_host = fit_platt(hl_txc[m_txc, 0], cal_y["toxicn"][m_txc, 4])
        p_txs = expit(platt_host[0] * hl_txs[m_txs, 0] + platt_host[1])
        th_host_sa = {
            "conservative": threshold_for_fpr(p_txs, sel_y["toxicn"][m_txs, 4], 0.02),
            "balanced": threshold_for_fpr(p_txs, sel_y["toxicn"][m_txs, 4], 0.05),
            "sensitive": threshold_for_fpr(p_txs, sel_y["toxicn"][m_txs, 4], 0.12),
        }
        platt_host_soc = platt_host
        th_host_soc = th_host_sa
        if net.has_surface_head and fl_txc is not None and fl_txs is not None:
            m_sfc = cal_y["toxicn"][:, 6] >= 0
            m_sfs = sel_y["toxicn"][:, 6] >= 0
            platt_surf = fit_platt(fl_txc[m_sfc], cal_y["toxicn"][m_sfc, 6])
            p_sfs = expit(platt_surf[0] * fl_txs[m_sfs] + platt_surf[1])
            th_surf_gen = {
                "conservative": threshold_for_fpr(p_sfs, sel_y["toxicn"][m_sfs, 6], 0.015),
                "balanced": threshold_for_fpr(p_sfs, sel_y["toxicn"][m_sfs, 6], 0.04),
                "sensitive": threshold_for_fpr(p_sfs, sel_y["toxicn"][m_sfs, 6], 0.10),
            }
            platt_surf_soc = platt_surf
            th_surf_soc = th_surf_gen
    elif honest_cal and net.has_surface_head:
        # Honest, Unstarved v13 Calibration (#6 P0-1/P0-2/P0-3 + #8 calibrate_host_and_surf_v13):
        # Removes `hlc >= flc` positive starvation AND folds clean NLPCC dev benigns into both heads!
        h_cz, f_cz, y_cz, cov_cz = [], [], [], []
        h_sz, f_sz, y_sz = [], [], []
        cold_dev_hz, cold_dev_fz, cold_dev_y = None, None, None
        for cname in ("cold", "swsr", "toxicn"):
            if cname in cal_packed and cname in sel_packed:
                _, _, hlc, flc = eval_logits(net, cal_packed[cname], device)
                _, _, hls, fls = eval_logits(net, sel_packed[cname], device)
                if cname == "toxicn":
                    yc = np.where((cal_y[cname][:, 4] >= 0) | (cal_y[cname][:, 6] >= 0), np.maximum(cal_y[cname][:, 4], cal_y[cname][:, 6]), -1)
                    ys = np.where((sel_y[cname][:, 4] >= 0) | (sel_y[cname][:, 6] >= 0), np.maximum(sel_y[cname][:, 4], sel_y[cname][:, 6]), -1)
                else:
                    yc = cal_y[cname][:, 8]
                    ys = sel_y[cname][:, 8]
                mc = yc >= 0
                ms = ys >= 0
                h_cz.append(hlc[mc, 0])
                f_cz.append(flc[mc])
                y_cz.append(yc[mc])
                if cname == "swsr":
                    cov_arr = np.array(
                        [1 if (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA") else 0 for r in cal_pools[cname]],
                        dtype=np.int64,
                    )[mc]
                elif cname == "toxicn":
                    cov_arr = ((cal_y[cname][:, 4] == 1) & (cal_y[cname][:, 6] == 0)).astype(np.int64)[mc]
                else:
                    cov_arr = np.zeros(int(mc.sum()), dtype=np.int64)
                cov_cz.append(cov_arr)
                h_sz.append(hls[ms, 0])
                f_sz.append(fls[ms])
                y_sz.append(ys[ms])
                if cname == "cold":
                    cold_dev_hz = hls[ms, 0]
                    cold_dev_fz = fls[ms]
                    cold_dev_y = ys[ms]
        clean_h_sa, clean_f_sa = None, None
        if "nlpcc" in sel_packed:
            _, _, hl_np, fl_np = eval_logits(net, sel_packed["nlpcc"], device)
            np_ben = np.isin(sel_y["nlpcc"][:, 0], [0, 1])
            if np_ben.any():
                clean_h_sa = hl_np[np_ben, 0][:1200]
                clean_f_sa = fl_np[np_ben][:1200]
        if h_cz:
            cal_sa = calibrate_host_and_surf_v13(
                np.concatenate(h_cz),
                np.concatenate(f_cz),
                np.concatenate(y_cz),
                np.concatenate(h_sz),
                np.concatenate(f_sz),
                np.concatenate(y_sz),
                clean_neg_host_sel_z=clean_h_sa,
                clean_neg_surf_sel_z=clean_f_sa,
                y_cal_covert=np.concatenate(cov_cz),
                cold_dev_host_z=cold_dev_hz,
                cold_dev_surf_z=cold_dev_fz,
                cold_dev_y=cold_dev_y,
                cold_dev_max_fpr=cal_cold_dev_fpr,
            )
            platt_surf = cal_sa["platt_surf"]
            platt_host = cal_sa["platt_host"]
            th_surf_gen = cal_sa["th_surf"]
            th_host_sa = cal_sa["th_host"]
            if v18_calguard_mode == "fixed_fpr":
                sa_fs = np.concatenate(f_sz)
                sa_hs = np.concatenate(h_sz)
                sa_ys = np.concatenate(y_sz)
                p_sf_sa = expit(platt_surf[0] * sa_fs + platt_surf[1])
                p_ho_sa = expit(platt_host[0] * sa_hs + platt_host[1])
                cn_sf_sa, cn_ho_sa = None, None
                if clean_h_sa is not None and clean_f_sa is not None and len(clean_h_sa) >= 20:
                    n_cal_c = min(len(clean_h_sa) // 2, max(200, len(np.concatenate(f_cz)) // 2))
                    cn_sf_sa = expit(platt_surf[0] * clean_f_sa[n_cal_c:] + platt_surf[1])
                    cn_ho_sa = expit(platt_host[0] * clean_h_sa[n_cal_c:] + platt_host[1])
                cd_sf_neg, cd_ho_neg = None, None
                if cold_dev_y is not None and cold_dev_fz is not None and cold_dev_hz is not None:
                    cd_m = np.asarray(cold_dev_y, dtype=np.int64) == 0
                    if int(cd_m.sum()) >= 50:
                        cd_sf_neg = expit(platt_surf[0] * np.asarray(cold_dev_fz, dtype=np.float64)[cd_m] + platt_surf[1])
                        cd_ho_neg = expit(platt_host[0] * np.asarray(cold_dev_hz, dtype=np.float64)[cd_m] + platt_host[1])
                th_surf_gen, th_host_sa, v18_fixed_fpr_diag["standalone"] = _calibrate_joint_or_fixed_fpr(
                    p_sf_sa,
                    p_ho_sa,
                    sa_ys,
                    max_fpr=v18_cal_max_fpr_sa,
                    surf_bounds=(0.42, 0.86),
                    host_bounds=(0.35, 0.76),
                    clean_neg_p_sf=cn_sf_sa,
                    clean_neg_p_ho=cn_ho_sa,
                    extra_neg_p_sf=cd_sf_neg,
                    extra_neg_p_ho=cd_ho_neg,
                )
                print(f"  [v18 Fixed-FPR Standalone] {v18_fixed_fpr_diag['standalone']}", flush=True)
            print(
                f"  [Honest Cal Standalone] platt_surf={np.round(platt_surf, 3).tolist()} th_surf={th_surf_gen} | "
                f"platt_host={np.round(platt_host, 3).tolist()} th_host={th_host_sa}",
                flush=True,
            )
        elif "event" in cal_packed and "event" in sel_packed:
            # Fallback for dual-ablated anchors (--no-cold --no-swsr): calibrate on event + NLPCC benigns
            _, _, hl_ec, fl_ec = eval_logits(net, cal_packed["event"], device)
            yc_ev = cal_y["event"][:, 8]
            mc_ev = yc_ev >= 0
            cov_ev = (cal_y["event"][mc_ev, 5] == 1).astype(np.int64)
            cal_sa = calibrate_host_and_surf_v13(
                hl_ec[mc_ev, 0],
                fl_ec[mc_ev],
                yc_ev[mc_ev],
                hl_ec[mc_ev, 0],
                fl_ec[mc_ev],
                yc_ev[mc_ev],
                clean_neg_host_sel_z=clean_h_sa,
                clean_neg_surf_sel_z=clean_f_sa,
                y_cal_covert=cov_ev,
            )
            platt_surf = cal_sa["platt_surf"]
            platt_host = cal_sa["platt_host"]
            th_surf_gen = cal_sa["th_surf"]
            th_host_sa = cal_sa["th_host"]
            print(
                f"  [Honest Cal Standalone (event fallback)] platt_surf={np.round(platt_surf, 3).tolist()} "
                f"platt_host={np.round(platt_host, 3).tolist()}",
                flush=True,
            )
        else:
            platt_surf = [1.0, 0.0]
            platt_host = [1.0, 0.0]
            th_surf_gen = {"conservative": 0.82, "balanced": 0.62, "sensitive": 0.42}
            th_host_sa = {"conservative": 0.72, "balanced": 0.52, "sensitive": 0.35}
        platt_surf_soc = platt_surf
        th_surf_soc = th_surf_gen
        platt_host_soc = platt_host
        th_host_soc = th_host_sa
    else:
        # Commercial-clean calibration on held-out Apache-2.0 COLD + MIT SWSR!
        # Fits clean Platt scaling on all natural negatives (y==0) + head-routed positives so
        # explicit/implicit orthogonality is preserved, then sets empirical FPR cutoffs strictly on all y==0!
        h_cal_z, h_cal_y, f_cal_z, f_cal_y = [], [], [], []
        h_sel_z, h_sel_y, f_sel_z, f_sel_y = [], [], [], []
        for cname in ("cold", "swsr"):
            if cname in cal_packed and cname in sel_packed:
                _, _, hlc, flc = eval_logits(net, cal_packed[cname], device)
                _, _, hls, fls = eval_logits(net, sel_packed[cname], device)
                yc = cal_y[cname][:, 8]
                ys = sel_y[cname][:, 8]
                mc = yc >= 0
                ms = ys >= 0
                if net.has_surface_head and flc is not None and fls is not None:
                    # Keep all negatives (y==0) + positives where this head leads (preserves orthogonality)
                    mh_c = mc & ((yc == 0) | (hlc[:, 0] >= flc))
                    mf_c = mc & ((yc == 0) | (flc >= hlc[:, 0]))
                    h_cal_z.append(hlc[mh_c, 0])
                    h_cal_y.append(yc[mh_c])
                    f_cal_z.append(flc[mf_c])
                    f_cal_y.append(yc[mf_c])
                    f_sel_z.append(fls[ms])
                    f_sel_y.append(ys[ms])
                else:
                    h_cal_z.append(hlc[mc, 0])
                    h_cal_y.append(yc[mc])
                h_sel_z.append(hls[ms, 0])
                h_sel_y.append(ys[ms])
        if h_cal_z:
            hz_c, hy_c = np.concatenate(h_cal_z), np.concatenate(h_cal_y)
            hz_s, hy_s = np.concatenate(h_sel_z), np.concatenate(h_sel_y)
            platt_host = fit_platt(hz_c, hy_c)
            platt_host = [float(np.clip(platt_host[0], 0.35, 2.5)), float(np.clip(platt_host[1], -2.5, 2.0))]
            p_hs = expit(platt_host[0] * hz_s + platt_host[1])
            h_bal = float(np.clip(max(0.38, threshold_for_fpr(p_hs, hy_s, 0.05)), 0.38, 0.78))
            h_con = float(np.clip(max(h_bal + 0.12, 0.55, threshold_for_fpr(p_hs, hy_s, 0.02)), 0.50, 0.92))
            h_sen = float(np.clip(min(h_bal - 0.12, max(0.20, threshold_for_fpr(p_hs, hy_s, 0.12))), 0.18, h_bal - 0.05))
            th_host_sa = {
                "conservative": h_con,
                "balanced": h_bal,
                "sensitive": h_sen,
            }
        else:
            platt_host = [1.0, 0.0]
            th_host_sa = {"conservative": 0.72, "balanced": 0.52, "sensitive": 0.35}
        platt_host_soc = platt_host
        th_host_soc = th_host_sa
        if net.has_surface_head and f_cal_z:
            fz_c, fy_c = np.concatenate(f_cal_z), np.concatenate(f_cal_y)
            fz_s, fy_s = np.concatenate(f_sel_z), np.concatenate(f_sel_y)
            platt_surf = fit_platt(fz_c, fy_c)
            platt_surf = [float(np.clip(platt_surf[0], 0.45, 2.5)), float(np.clip(platt_surf[1], -2.5, 2.0))]
            # Fold clean everyday benign NLPCC dev negatives (neutral/joy) into FPR calibration so
            # non-sexist SWSR insults & residual COLD noise cannot over-inflate th_surf to ~0.85!
            if (clean_cold or no_cold) and "nlpcc" in sel_packed:
                _, _, _, fl_np = eval_logits(net, sel_packed["nlpcc"], device)
                if fl_np is not None:
                    np_ben = np.isin(sel_y["nlpcc"][:, 0], [0, 1])
                    if np_ben.any():
                        fz_s = np.concatenate([fz_s, fl_np[np_ben][:1200]])
                        fy_s = np.concatenate([fy_s, np.zeros(min(1200, int(np_ben.sum())), dtype=fy_s.dtype)])
            p_fs = expit(platt_surf[0] * fz_s + platt_surf[1])
            if clean_cold or no_cold:
                sf_bal = float(np.clip(threshold_for_fpr(p_fs, fy_s, 0.030), 0.62, 0.72))
                sf_con = float(np.clip(max(sf_bal + 0.16, threshold_for_fpr(p_fs, fy_s, 0.010)), 0.80, 0.90))
                sf_sen = float(np.clip(min(sf_bal - 0.20, threshold_for_fpr(p_fs, fy_s, 0.09)), 0.30, 0.46))
                th_surf_gen = {"conservative": sf_con, "balanced": sf_bal, "sensitive": sf_sen}
            else:
                th_surf_gen = {
                    "conservative": threshold_for_fpr(p_fs, fy_s, 0.015),
                    "balanced": threshold_for_fpr(p_fs, fy_s, 0.04),
                    "sensitive": threshold_for_fpr(p_fs, fy_s, 0.10),
                }
            platt_surf_soc = platt_surf
            th_surf_soc = th_surf_gen
        elif net.has_surface_head:
            platt_surf = [1.0, 0.0]
            th_surf_gen = {"conservative": 0.82, "balanced": 0.62, "sensitive": 0.42}
            platt_surf_soc = platt_surf
            th_surf_soc = th_surf_gen

    # 6b. Dedicated contextual (has_ctx=1) hostility & surface calibration for social / dialogue
    if "toxicn_ctx" in cal_packed and "toxicn_ctx" in sel_packed and not (honest_cal and net.has_surface_head and any(k in cal_packed and k in sel_packed for k in ("cold_ctx", "swsr_ctx"))):
        _, _, hl_txcc, fl_txcc = eval_logits(net, cal_packed["toxicn_ctx"], device)
        _, _, hl_txcs, fl_txcs = eval_logits(net, sel_packed["toxicn_ctx"], device)
        m_tcc = cal_y["toxicn_ctx"][:, ctx_y_col] >= 0
        m_tcs = sel_y["toxicn_ctx"][:, ctx_y_col] >= 0
        platt_host_soc = fit_platt(hl_txcc[m_tcc, ctx_h_idx], cal_y["toxicn_ctx"][m_tcc, ctx_y_col])
        p_tcs = expit(platt_host_soc[0] * hl_txcs[m_tcs, ctx_h_idx] + platt_host_soc[1])
        th_host_soc = {
            "conservative": threshold_for_fpr(p_tcs, sel_y["toxicn_ctx"][m_tcs, ctx_y_col], 0.02),
            "balanced": threshold_for_fpr(p_tcs, sel_y["toxicn_ctx"][m_tcs, ctx_y_col], 0.05),
            "sensitive": threshold_for_fpr(p_tcs, sel_y["toxicn_ctx"][m_tcs, ctx_y_col], 0.12),
        }
        if net.has_surface_head and fl_txcc is not None and fl_txcs is not None:
            m_sfcc = cal_y["toxicn_ctx"][:, 6] >= 0
            m_sfcs = sel_y["toxicn_ctx"][:, 6] >= 0
            platt_surf_soc = fit_platt(fl_txcc[m_sfcc], cal_y["toxicn_ctx"][m_sfcc, 6])
            p_sfcs = expit(platt_surf_soc[0] * fl_txcs[m_sfcs] + platt_surf_soc[1])
            th_surf_soc = {
                "conservative": threshold_for_fpr(p_sfcs, sel_y["toxicn_ctx"][m_sfcs, 6], 0.015),
                "balanced": threshold_for_fpr(p_sfcs, sel_y["toxicn_ctx"][m_sfcs, 6], 0.04),
                "sensitive": threshold_for_fpr(p_sfcs, sel_y["toxicn_ctx"][m_sfcs, 6], 0.10),
            }
    elif honest_cal and net.has_surface_head and any(k in cal_packed and k in sel_packed for k in ("cold_ctx", "swsr_ctx")):
        # Honest, Unstarved v13 Social Calibration (#6 P0-1/P0-2 + #8):
        # Folds clean contextualized NLPCC dev benign negatives into social FPR sweeps (fixes th_surf(so)=0.720 clamp!)
        hc_cz, fc_cz, yc_cz, cov_cz = [], [], [], []
        hc_sz, fc_sz, yc_sz = [], [], []
        for cname in ("cold_ctx", "swsr_ctx", "toxicn_ctx"):
            if cname in cal_packed and cname in sel_packed:
                _, _, hlc, flc = eval_logits(net, cal_packed[cname], device)
                _, _, hls, fls = eval_logits(net, sel_packed[cname], device)
                if cname == "toxicn_ctx":
                    yc = np.where((cal_y[cname][:, ctx_y_col] >= 0) | (cal_y[cname][:, 6] >= 0), np.maximum(cal_y[cname][:, ctx_y_col], cal_y[cname][:, 6]), -1)
                    ys = np.where((sel_y[cname][:, ctx_y_col] >= 0) | (sel_y[cname][:, 6] >= 0), np.maximum(sel_y[cname][:, ctx_y_col], sel_y[cname][:, 6]), -1)
                else:
                    yc = cal_y[cname][:, 8]
                    ys = sel_y[cname][:, 8]
                mc = yc >= 0
                ms = ys >= 0
                hc_cz.append(hlc[mc, ctx_h_idx])
                fc_cz.append(flc[mc])
                yc_cz.append(yc[mc])
                if cname == "swsr_ctx":
                    cov_arr = np.array(
                        [1 if (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA") else 0 for r in cal_pools[cname]],
                        dtype=np.int64,
                    )[mc]
                elif cname == "toxicn_ctx":
                    cov_arr = ((cal_y[cname][:, ctx_y_col] == 1) & (cal_y[cname][:, 6] == 0)).astype(np.int64)[mc]
                else:
                    cov_arr = np.zeros(int(mc.sum()), dtype=np.int64)
                cov_cz.append(cov_arr)
                hc_sz.append(hls[ms, ctx_h_idx])
                fc_sz.append(fls[ms])
                yc_sz.append(ys[ms])
        clean_h_so, clean_f_so = None, None
        if "nlpcc_ctx_benign" in sel_packed and len(sel_packed["nlpcc_ctx_benign"]) > 0:
            _, _, hl_nc, fl_nc = eval_logits(net, sel_packed["nlpcc_ctx_benign"], device)
            clean_h_so = hl_nc[:, ctx_h_idx]
            clean_f_so = fl_nc
        cal_so = calibrate_host_and_surf_v13(
            np.concatenate(hc_cz),
            np.concatenate(fc_cz),
            np.concatenate(yc_cz),
            np.concatenate(hc_sz),
            np.concatenate(fc_sz),
            np.concatenate(yc_sz),
            clean_neg_host_sel_z=clean_h_so,
            clean_neg_surf_sel_z=clean_f_so,
            y_cal_covert=np.concatenate(cov_cz),
        )
        platt_surf_soc = cal_so["platt_surf"]
        platt_host_soc = cal_so["platt_host"]
        th_surf_soc = cal_so["th_surf"]
        th_host_soc = cal_so["th_host"]
        if v18_calguard_mode == "fixed_fpr":
            so_fs = np.concatenate(fc_sz)
            so_hs = np.concatenate(hc_sz)
            so_ys = np.concatenate(yc_sz)
            p_sf_so = expit(platt_surf_soc[0] * so_fs + platt_surf_soc[1])
            p_ho_so = expit(platt_host_soc[0] * so_hs + platt_host_soc[1])
            cn_sf_so, cn_ho_so = None, None
            if clean_h_so is not None and clean_f_so is not None and len(clean_h_so) >= 20:
                n_cal_c = min(len(clean_h_so) // 2, max(200, len(np.concatenate(fc_cz)) // 2))
                cn_sf_so = expit(platt_surf_soc[0] * clean_f_so[n_cal_c:] + platt_surf_soc[1])
                cn_ho_so = expit(platt_host_soc[0] * clean_h_so[n_cal_c:] + platt_host_soc[1])
            th_surf_soc, th_host_soc, v18_fixed_fpr_diag["social"] = _calibrate_joint_or_fixed_fpr(
                p_sf_so,
                p_ho_so,
                so_ys,
                max_fpr=v18_cal_max_fpr_so,
                surf_bounds=(0.40, 0.82),
                host_bounds=(0.35, 0.78),
                clean_neg_p_sf=cn_sf_so,
                clean_neg_p_ho=cn_ho_so,
            )
            print(f"  [v18 Fixed-FPR Social] {v18_fixed_fpr_diag['social']}", flush=True)
        print(
            f"  [Honest Cal Social] platt_surf={np.round(platt_surf_soc, 3).tolist()} th_surf={th_surf_soc} | "
            f"platt_host={np.round(platt_host_soc, 3).tolist()} th_host={th_host_soc}",
            flush=True,
        )
    elif any(k in cal_packed and k in sel_packed for k in ("cold_ctx", "swsr_ctx")):
        hc_cal_z, hc_cal_y, fc_cal_z, fc_cal_y = [], [], [], []
        hc_sel_z, hc_sel_y, fc_sel_z, fc_sel_y = [], [], [], []
        for cname in ("cold_ctx", "swsr_ctx"):
            if cname in cal_packed and cname in sel_packed:
                _, _, hlc, flc = eval_logits(net, cal_packed[cname], device)
                _, _, hls, fls = eval_logits(net, sel_packed[cname], device)
                yc = cal_y[cname][:, 8]
                ys = sel_y[cname][:, 8]
                mc = yc >= 0
                ms = ys >= 0
                if net.has_surface_head and flc is not None and fls is not None:
                    mh_c = mc & ((yc == 0) | (hlc[:, ctx_h_idx] >= flc))
                    mf_c = mc & ((yc == 0) | (flc >= hlc[:, ctx_h_idx]))
                    hc_cal_z.append(hlc[mh_c, ctx_h_idx])
                    hc_cal_y.append(yc[mh_c])
                    fc_cal_z.append(flc[mf_c])
                    fc_cal_y.append(yc[mf_c])
                    fc_sel_z.append(fls[ms])
                    fc_sel_y.append(ys[ms])
                else:
                    hc_cal_z.append(hlc[mc, ctx_h_idx])
                    hc_cal_y.append(yc[mc])
                hc_sel_z.append(hls[ms, ctx_h_idx])
                hc_sel_y.append(ys[ms])
        hcz_c, hcy_c = np.concatenate(hc_cal_z), np.concatenate(hc_cal_y)
        hcz_s, hcy_s = np.concatenate(hc_sel_z), np.concatenate(hc_sel_y)
        platt_host_soc = fit_platt(hcz_c, hcy_c)
        platt_host_soc = [float(np.clip(platt_host_soc[0], 0.35, 2.5)), float(np.clip(platt_host_soc[1], -2.5, 2.0))]
        p_hcs = expit(platt_host_soc[0] * hcz_s + platt_host_soc[1])
        hc_bal = float(np.clip(max(0.38, threshold_for_fpr(p_hcs, hcy_s, 0.05)), 0.38, 0.78))
        hc_con = float(np.clip(max(hc_bal + 0.12, 0.55, threshold_for_fpr(p_hcs, hcy_s, 0.02)), 0.50, 0.92))
        hc_sen = float(np.clip(min(hc_bal - 0.12, max(0.20, threshold_for_fpr(p_hcs, hcy_s, 0.12))), 0.18, hc_bal - 0.05))
        th_host_soc = {
            "conservative": hc_con,
            "balanced": hc_bal,
            "sensitive": hc_sen,
        }
        if net.has_surface_head and fc_cal_z:
            fcz_c, fcy_c = np.concatenate(fc_cal_z), np.concatenate(fc_cal_y)
            fcz_s, fcy_s = np.concatenate(fc_sel_z), np.concatenate(fc_sel_y)
            platt_surf_soc = fit_platt(fcz_c, fcy_c)
            platt_surf_soc = [float(np.clip(platt_surf_soc[0], 0.45, 2.5)), float(np.clip(platt_surf_soc[1], -2.5, 2.0))]
            p_fcs = expit(platt_surf_soc[0] * fcz_s + platt_surf_soc[1])
            if clean_cold or no_cold:
                sfc_bal = float(np.clip(threshold_for_fpr(p_fcs, fcy_s, 0.030), 0.62, 0.72))
                sfc_con = float(np.clip(max(sfc_bal + 0.16, threshold_for_fpr(p_fcs, fcy_s, 0.010)), 0.80, 0.90))
                sfc_sen = float(np.clip(min(sfc_bal - 0.20, threshold_for_fpr(p_fcs, fcy_s, 0.09)), 0.30, 0.46))
                th_surf_soc = {"conservative": sfc_con, "balanced": sfc_bal, "sensitive": sfc_sen}
            else:
                th_surf_soc = {
                    "conservative": threshold_for_fpr(p_fcs, fcy_s, 0.015),
                    "balanced": threshold_for_fpr(p_fcs, fcy_s, 0.04),
                    "sensitive": threshold_for_fpr(p_fcs, fcy_s, 0.10),
                }

    # 7. Event sarcasm, implied hostility & surface hostility Platt + thresholds on held-out event cal
    platt_ev_sarc = None
    platt_ev_host = None
    th_ev_sarc = None
    th_ev_host = None
    th_ev_surf = None
    cal_guard_ev_sarc_diag = None
    cal_guard_ev_host_diag = None
    if "event" in cal_packed and net.num_sarc_heads >= 3 and net.num_host_heads >= 2:
        _, sl_evc, hl_evc, fl_evc = eval_logits(net, cal_packed["event"], device)
        m_evs = cal_y["event"][:, 3] >= 0
        m_evh = cal_y["event"][:, 5] >= 0
        if honest_cal:
            platt_ev_sarc = fit_platt_regularized(
                sl_evc[m_evs, 2], cal_y["event"][m_evs, 3], reg_a=0.05, reg_b=0.05, class_balance=True
            )
        else:
            platt_ev_sarc = fit_platt(sl_evc[m_evs, 2], cal_y["event"][m_evs, 3])
        p_evs = expit(platt_ev_sarc[0] * sl_evc[m_evs, 2] + platt_ev_sarc[1])
        if v18_calguard_mode == "fixed_fpr":
            th_ev_sarc, cal_guard_ev_sarc_diag = calibrate_fixed_fpr_max_recall(
                p_evs,
                cal_y["event"][m_evs, 3],
                max_fpr=min(0.08, v18_cal_max_fpr_ev + 0.015),
                min_floor=0.32,
                max_ceil=0.55,
            )
            v18_fixed_fpr_diag["event_sarc"] = cal_guard_ev_sarc_diag
            print(f"  [v18 Fixed-FPR event_sarc] {cal_guard_ev_sarc_diag}", flush=True)
        elif cal_stability_guard:
            from scripts.v15_nextgen.cal_stability_guard import calibrate_event_threshold_guarded

            th_ev_sarc, cal_guard_ev_sarc_diag = calibrate_event_threshold_guarded(
                p_evs, cal_y["event"][m_evs, 3], max_dev_fpr=0.08, min_floor=0.35, max_ceil=0.55, target_mid=0.42
            )
            print(f"  [CalGuard event_sarc] {cal_guard_ev_sarc_diag}", flush=True)
        else:
            ev_s_bal = max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.08, min_floor=0.35)
            ev_s_con = max(ev_s_bal + 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.04, min_floor=0.55))
            ev_s_sen = min(ev_s_bal - 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.16, min_floor=0.20))
            th_ev_sarc = {
                "conservative": float(np.clip(ev_s_con, 0.25, 0.90)),
                "balanced": float(ev_s_bal),
                "sensitive": float(np.clip(ev_s_sen, 0.10, ev_s_bal)),
            }
        if honest_cal:
            platt_ev_host = fit_platt_regularized(
                hl_evc[m_evh, ev_h_idx], cal_y["event"][m_evh, 5], reg_a=0.05, reg_b=0.05, class_balance=True
            )
        else:
            platt_ev_host = fit_platt(hl_evc[m_evh, ev_h_idx], cal_y["event"][m_evh, 5])
        p_evh = expit(platt_ev_host[0] * hl_evc[m_evh, ev_h_idx] + platt_ev_host[1])
        if v18_calguard_mode == "fixed_fpr":
            soc_h_bal = float(th_host_soc["balanced"]) if isinstance(th_host_soc, dict) and "balanced" in th_host_soc else 0.68
            ev_h_ceil = min(0.58, max(0.45, soc_h_bal - 0.05))
            th_ev_host, cal_guard_ev_host_diag = calibrate_fixed_fpr_max_recall(
                p_evh,
                cal_y["event"][m_evh, 5],
                max_fpr=v18_cal_max_fpr_ev,
                min_floor=0.32,
                max_ceil=ev_h_ceil,
            )
            v18_fixed_fpr_diag["event_host"] = cal_guard_ev_host_diag
            print(f"  [v18 Fixed-FPR event_host] {cal_guard_ev_host_diag}", flush=True)
        elif cal_stability_guard:
            from scripts.v15_nextgen.cal_stability_guard import calibrate_event_threshold_guarded

            soc_h_bal = float(th_host_soc["balanced"]) if isinstance(th_host_soc, dict) and "balanced" in th_host_soc else 0.68
            ev_h_ceil = min(0.58, max(0.45, soc_h_bal - 0.05))
            th_ev_host, cal_guard_ev_host_diag = calibrate_event_threshold_guarded(
                p_evh, cal_y["event"][m_evh, 5], max_dev_fpr=0.09, min_floor=0.35, max_ceil=ev_h_ceil, target_mid=0.46
            )
            print(f"  [CalGuard event_host] {cal_guard_ev_host_diag}", flush=True)
        else:
            ev_h_bal = max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.09, min_floor=0.35)
            ev_h_con = max(ev_h_bal + 0.08, max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.04, min_floor=0.55))
            ev_h_sen = min(ev_h_bal - 0.15, max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.16, min_floor=0.20))
            th_ev_host = {
                "conservative": float(np.clip(ev_h_con, 0.25, 0.90)),
                "balanced": float(ev_h_bal),
                "sensitive": float(np.clip(ev_h_sen, 0.10, ev_h_bal)),
            }
        if net.has_surface_head and fl_evc is not None and platt_surf is not None:
            m_evf = cal_y["event"][:, 6] >= 0
            p_evf = expit(platt_surf[0] * fl_evc[m_evf] + platt_surf[1])
            # In honest_cal + cold_dev guard mode (v13.2+), keep reply-pure event surface floor aligned
            # with social surface calibration (>= 0.62) so affectionate event teasing (0.45-0.55) doesn't FP.
            if honest_cal and cal_cold_dev_fpr > 0.0:
                ev_f_floor = max(0.62, float(th_surf_soc["balanced"]) - 0.14)
                ev_f_con_floor = max(0.80, ev_f_floor + 0.14)
            else:
                ev_f_floor = 0.40
                ev_f_con_floor = 0.60
            ev_f_bal = max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.05, min_floor=ev_f_floor)
            ev_f_con = max(ev_f_bal + 0.10, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.02, min_floor=ev_f_con_floor))
            ev_f_sen = min(ev_f_bal - 0.15, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.12, min_floor=0.22))
            th_ev_surf = {
                "conservative": float(np.clip(ev_f_con, 0.25, 0.94)),
                "balanced": float(ev_f_bal),
                "sensitive": float(np.clip(ev_f_sen, 0.10, ev_f_bal)),
            }

    # 8. fv=16 Native Multi-Turn Chat (`domain="chat"`, col 1) Platt + CalGuard calibration on pair-disjoint cal["chat"]
    platt_chat_sarc = None
    platt_chat_host = None
    th_chat_sarc = None
    th_chat_host = None
    th_chat_surf = None
    cal_guard_chat_host_diag = None
    cal_guard_chat_sarc_diag = None
    if "chat" in cal_packed and net.num_host_heads >= 2:
        _, sl_ch, hl_ch, fl_ch = eval_logits(net, cal_packed["chat"], device)
        chat_h_idx = 1
        chat_s_idx = 1
        y_ch_h = cal_y["chat"][:, 7]
        # Fall back to any_host_noisyor (col 8) if col 7 has sparse positives (e.g. surface-only chat positives)
        m_ch_h = y_ch_h >= 0
        if int((y_ch_h[m_ch_h] == 1).sum()) < 15 or int((y_ch_h[m_ch_h] == 0).sum()) < 15:
            y_ch_h = cal_y["chat"][:, 8]
            m_ch_h = y_ch_h >= 0
        if int((y_ch_h[m_ch_h] == 1).sum()) >= 15 and int((y_ch_h[m_ch_h] == 0).sum()) >= 15:
            if honest_cal:
                platt_chat_host = fit_platt_regularized(
                    hl_ch[m_ch_h, chat_h_idx], y_ch_h[m_ch_h], reg_a=0.05, reg_b=0.05, class_balance=True
                )
            else:
                platt_chat_host = fit_platt(hl_ch[m_ch_h, chat_h_idx], y_ch_h[m_ch_h])
            p_ch_h = expit(platt_chat_host[0] * hl_ch[m_ch_h, chat_h_idx] + platt_chat_host[1])
            soc_h_bal = float(th_host_soc["balanced"]) if isinstance(th_host_soc, dict) and "balanced" in th_host_soc else 0.68
            if v18_calguard_mode == "fixed_fpr":
                chat_h_ceil = min(0.74, max(0.55, soc_h_bal))
                th_chat_host, cal_guard_chat_host_diag = calibrate_fixed_fpr_max_recall(
                    p_ch_h,
                    y_ch_h[m_ch_h],
                    max_fpr=v18_cal_max_fpr_chat,
                    min_floor=0.38,
                    max_ceil=chat_h_ceil,
                )
                v18_fixed_fpr_diag["chat_host"] = cal_guard_chat_host_diag
                print(f"  [v18 Fixed-FPR chat_host] {cal_guard_chat_host_diag}", flush=True)
            elif cal_stability_guard:
                from scripts.v15_nextgen.cal_stability_guard import calibrate_event_threshold_guarded

                chat_h_ceil = min(0.70, max(0.55, soc_h_bal))
                th_chat_host, cal_guard_chat_host_diag = calibrate_event_threshold_guarded(
                    p_ch_h, y_ch_h[m_ch_h], max_dev_fpr=0.06, min_floor=0.42, max_ceil=chat_h_ceil, target_mid=0.52
                )
                print(f"  [CalGuard chat_host] {cal_guard_chat_host_diag}", flush=True)
            else:
                ch_bal = max_margin_threshold(p_ch_h, y_ch_h[m_ch_h], 0.06, min_floor=0.42)
                ch_con = max(ch_bal + 0.08, max_margin_threshold(p_ch_h, y_ch_h[m_ch_h], 0.025, min_floor=0.58))
                ch_sen = min(ch_bal - 0.12, max_margin_threshold(p_ch_h, y_ch_h[m_ch_h], 0.14, min_floor=0.22))
                th_chat_host = {
                    "conservative": float(np.clip(ch_con, 0.30, 0.92)),
                    "balanced": float(ch_bal),
                    "sensitive": float(np.clip(ch_sen, 0.12, ch_bal)),
                }
        m_ch_s = cal_y["chat"][:, 2] >= 0
        if int((cal_y["chat"][m_ch_s, 2] == 1).sum()) >= 15 and int((cal_y["chat"][m_ch_s, 2] == 0).sum()) >= 15:
            if honest_cal:
                platt_chat_sarc = fit_platt_regularized(
                    sl_ch[m_ch_s, chat_s_idx], cal_y["chat"][m_ch_s, 2], reg_a=0.05, reg_b=0.05, class_balance=True
                )
            else:
                platt_chat_sarc = fit_platt(sl_ch[m_ch_s, chat_s_idx], cal_y["chat"][m_ch_s, 2])
            p_ch_s = expit(platt_chat_sarc[0] * sl_ch[m_ch_s, chat_s_idx] + platt_chat_sarc[1])
            if v18_calguard_mode == "fixed_fpr":
                th_chat_sarc, cal_guard_chat_sarc_diag = calibrate_fixed_fpr_max_recall(
                    p_ch_s,
                    cal_y["chat"][m_ch_s, 2],
                    max_fpr=min(0.05, max(0.025, 2.5 * v18_cal_max_fpr_chat)),
                    min_floor=0.38,
                    max_ceil=0.72,
                )
                v18_fixed_fpr_diag["chat_sarc"] = cal_guard_chat_sarc_diag
                print(f"  [v18 Fixed-FPR chat_sarc] {cal_guard_chat_sarc_diag}", flush=True)
            elif cal_stability_guard:
                from scripts.v15_nextgen.cal_stability_guard import calibrate_event_threshold_guarded

                th_chat_sarc, cal_guard_chat_sarc_diag = calibrate_event_threshold_guarded(
                    p_ch_s, cal_y["chat"][m_ch_s, 2], max_dev_fpr=0.07, min_floor=0.40, max_ceil=0.72, target_mid=0.52
                )
                print(f"  [CalGuard chat_sarc] {cal_guard_chat_sarc_diag}", flush=True)
            else:
                cs_bal = max_margin_threshold(p_ch_s, cal_y["chat"][m_ch_s, 2], 0.07, min_floor=0.40)
                th_chat_sarc = {
                    "conservative": float(np.clip(cs_bal + 0.10, 0.45, 0.92)),
                    "balanced": float(cs_bal),
                    "sensitive": float(np.clip(cs_bal - 0.12, 0.15, cs_bal)),
                }
        if net.has_surface_head and platt_surf_soc is not None and th_surf_soc is not None:
            th_chat_surf = dict(th_surf_soc)
            if v18_calguard_mode == "fixed_fpr" and fl_ch is not None:
                y_ch_sf_neg = cal_y["chat"][:, 6]
                if int((y_ch_sf_neg == 0).sum()) < 15:
                    y_ch_sf_neg = cal_y["chat"][:, 8]
                m_ch_sf_neg = y_ch_sf_neg == 0
                if int(m_ch_sf_neg.sum()) >= 15:
                    p_ch_sf_neg = expit(platt_surf_soc[0] * fl_ch[m_ch_sf_neg] + platt_surf_soc[1])
                    chat_sf_min = float(np.clip(threshold_for_fpr(p_ch_sf_neg, np.zeros(len(p_ch_sf_neg), dtype=np.int64), v18_cal_max_fpr_chat), 0.42, 0.85))
                    if chat_sf_min > float(th_chat_surf["balanced"]):
                        th_chat_surf["balanced"] = chat_sf_min
                        th_chat_surf["conservative"] = float(np.clip(max(th_chat_surf["conservative"], chat_sf_min + 0.10), min(0.95, chat_sf_min + 0.06), 0.96))
                        th_chat_surf["sensitive"] = float(np.clip(min(th_chat_surf["sensitive"], chat_sf_min - 0.10), 0.12, max(0.14, chat_sf_min - 0.04)))
                        v18_fixed_fpr_diag["chat_surf_guard_bal"] = round(chat_sf_min, 4)

    # Save tokenizer, config, metadata, and guarantee pristine vocab.txt (fixes transformers 5.x missing vocab.txt!)
    tok.save_pretrained(str(out_dir))
    vocab_dst = out_dir / "vocab.txt"
    if feature_version >= 17:
        # Write complete len(tok)-line vocab.txt (incl. V16 chat tokens + V17 Chinese curly quotes “”‘’)
        # so BertTokenizerFast and zero-PyTorch PureChineseWordPieceTokenizer match 100% bit-exact!
        ordered_v = [tok.convert_ids_to_tokens(i) for i in range(len(tok))]
        vocab_dst.write_text("\n".join(ordered_v) + "\n", encoding="utf-8")
        print(f"  Wrote full fv=17 vocab.txt ({len(ordered_v)} tokens, incl. V17 curly quotes) -> {vocab_dst}", flush=True)
    elif not vocab_dst.exists() or vocab_dst.stat().st_size < 1000:
        for cand_v in (
            base_dir / "vocab.txt",
            Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
            Path("data/macbert-base/vocab.txt"),
        ):
            if cand_v.exists() and cand_v.stat().st_size >= 1000:
                shutil.copy2(cand_v, vocab_dst)
                print(f"  Preserved pristine vocab.txt from {cand_v} -> {vocab_dst}", flush=True)
                break
        if not vocab_dst.exists():
            ordered_v = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
            vocab_dst.write_text("\n".join(t for t, _ in ordered_v) + "\n", encoding="utf-8")
            print(f"  Reconstructed vocab.txt ({len(ordered_v)} tokens) -> {vocab_dst}", flush=True)
    tc_path = out_dir / "tokenizer_config.json"
    if tc_path.exists():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(tc.get("extra_special_tokens"), list):
            if "additional_special_tokens" not in tc:
                tc["additional_special_tokens"] = list(tc["extra_special_tokens"])
            tc["extra_special_tokens"] = {}
            tc_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cfg.save_pretrained(str(out_dir))

    meta = {
        "architecture": "GeminiToneNet",
        "feature_version": feature_version,
        "synth_v3": use_synth_v3,
        "synth_v4": use_synth_v4,
        "synth_v5": use_synth_v5,
        "synth_v6": use_synth_v6,
        "synth_v7": use_synth_v7,
        "synth_v8": use_synth_v8,
        "synth_v9": use_synth_v9,
        "synth_v10": use_synth_v10,
        "synth_v11": use_synth_v11,
        "synth_v12": use_synth_v12,
        "no_nc_corpora": no_nc_corpora,
        "toy_hybrid_nc": toy_hybrid_nc,
        "no_cold": no_cold,
        "no_swsr": no_swsr,
        "clean_cold": clean_cold,
        "cold_clean_v2": str(cold_clean_v2_dir) if cold_clean_v2_dir else None,
        "swsr_clean": str(swsr_clean_csv) if swsr_clean_csv else None,
        "has_phonetic": net.has_phonetic,
        "has_glyph": net.has_glyph,
        "glyph_aug": use_glyph_aug,
        "glyph_aug_v12": use_glyph_aug_v12,
        "unstarved_noisy_or": unstarved_noisy_or,
        "surf_route_weight": surf_route_weight,
        "covert_route_weight": covert_route_weight,
        "honest_cal": honest_cal,
        "cal_cold_dev_fpr": cal_cold_dev_fpr,
        "rdrop_weight": rdrop_weight,
        "ctx_flip_margin_weight": ctx_flip_margin_weight,
        "surf_inv_weight": surf_inv_weight,
        "hint_kd_weight": hint_kd_weight if teachers else 0.0,
        "kd_agree_gate": bool(kd_agree_gate and teachers),
        "kd_temp_bin": kd_temp_bin if teachers else 0.0,
        "use_v13_glyph": bool(getattr(net, "use_v13_glyph", use_v13_glyph if feature_version >= 13 else False)),
        "use_v13_ascii": bool(getattr(net, "use_v13_ascii", use_v13_ascii if feature_version >= 13 else False)),
        "use_v13_dyn_gate": bool(getattr(net, "use_v13_dyn_gate", use_v13_dyn_gate if feature_version >= 13 else False)),
        "use_v13_sym_xattn": bool(getattr(net, "use_v13_sym_xattn", use_v13_sym_xattn if feature_version >= 13 else False)),
        "use_v13_hint": bool(getattr(net, "use_v13_hint", use_v13_hint if feature_version >= 13 else False)),
        "use_v14_nonneg_py": bool(getattr(net, "use_v14_nonneg_py", use_v14_nonneg_py if feature_version >= 14 else False)),
        "use_v14_sarc_bridge": bool(getattr(net, "use_v14_sarc_bridge", use_v14_sarc_bridge if feature_version >= 14 else False)),
        "use_v14_salience_pool": bool(getattr(net, "use_v14_salience_pool", use_v14_salience_pool if feature_version >= 14 else False)),
        "use_v15_loop_readout": bool(getattr(net, "use_v15_loop_readout", use_v15_loop_readout if feature_version >= 15 else False)),
        "use_v15_uploop": bool(getattr(net, "use_v15_uploop", use_v15_uploop if feature_version >= 15 else False)),
        "v15_uploop_steps": int(getattr(net, "v15_uploop_steps", v15_uploop_steps if (feature_version >= 15 and use_v15_uploop) else 1)),
        "use_v16_speaker_contrast": bool(getattr(net, "use_v16_speaker_contrast", use_v16_speaker_contrast if feature_version >= 16 else False)),
        "v16_chat_tokens": list(V16_CHAT_TOKENS) if feature_version >= 16 else [],
        "use_v17_quote_attr": bool(getattr(net, "use_v17_quote_attr", use_v17_quote_attr if feature_version >= 17 else False)),
        "v17_curly_quote_tokens": list(V17_CURLY_QUOTE_TOKENS) if feature_version >= 17 else [],
        "v17_pack_rows": len(v17_pack_rows),
        "v17_clean_anchor_pairs": v17_n_anchors,
        "v17_teacher_soft_stats": v17_tsoft_stats,
        "use_v18_quote_py_suppress": bool(getattr(net, "use_v18_quote_py_suppress", use_v18_quote_py_suppress if feature_version >= 18 else False)),
        "use_v18_k5_py": bool(getattr(net, "use_v18_k5_py", use_v18_k5_py if feature_version >= 18 else False)),
        "v18_pack_rows": len(v18_pack_rows),
        "v18_teacher_soft_stats": v18_tsoft_stats,
        "v18_clean_anchor_hidden_weight": v18_clean_anchor_hidden_weight,
        "v18_fuzzy_homo": bool(v18_fuzzy_homo),
        "v18_fuzzy_homo_enriched": int(v18_fuzzy_homo_enriched),
        "v18_mode_balance": bool(v18_mode_balance),
        "v18_min_chat_frac": float(v18_min_chat_frac) if v18_mode_balance else 0.0,
        "v18_min_event_frac": float(v18_min_event_frac) if v18_mode_balance else 0.0,
        "v18_calguard_mode": v18_calguard_mode,
        "py_d_model": getattr(net, "py_d_model", py_d_model),
        "grad_accum": grad_accum,
        "grad_ckpt": grad_ckpt,
        "has_dual_phonetic": net.has_dual_phonetic,
        "has_multi_aspect_pool": net.has_multi_aspect_pool,
        "has_ctx_film": net.has_ctx_film,
        "clean_view_kd": bool(clean_view_kd and teachers),
        "py_aux_weight": py_aux_weight if net.has_dual_phonetic else 0.0,
        "teachers": teachers,
        "teacher_weights": teacher_weights if teachers else [],
        "kd_alpha": kd_alpha if teachers else 0.0,
        "kd_temp": kd_temp if teachers else 0.0,
        "ortho_drop": ortho_drop if net.has_phonetic else 0.0,
        "ema": ema_decay,
        "homo_consist": homo_consist,
        "online_homo_p": online_homo_p,
        "llrd": llrd,
        "social_boost": use_social_boost,
        "cldr_emoji": use_cldr_emoji,
        "ctx_invariance": use_ctx_invariance,
        "homophone_aug": use_homophone_aug,
        "with_event": with_event,
        "bce_smooth": bce_smooth,
        "base": str(base_dir),
        "init_from": str(init_from) if init_from else None,
        "labels": list(LABELS),
        "max_length": max_len,
        "head_dim": args.head_dim,
        "parameters": int(sum(p.numel() for p in net.parameters())),
        "best_epoch": best_epoch,
        "best_composite_score": round(best_score, 4),
        "training_seconds": round(time.monotonic() - t0, 1),
        "selection_history": history,
        "default_profiles": {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
        },
        "default_hostility_profiles": {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
        },
        "calibration": {
            "emotion_temperature": emo_temp,
            "sarcasm": {
                "standalone": platt_sa,
                "weibo-irony": platt_wb,
                "social": platt_soc,
                "dialogue": platt_dlg,
            },
            "hostility": {
                "standalone": platt_host,
                "social": platt_host_soc,
                "dialogue": platt_host_soc,
                "weibo-irony": platt_host,
            },
        },
        "thresholds": {
            "sarcasm": {
                "standalone": th_sa,
                "weibo-irony": th_wb,
                "social": th_soc,
                "dialogue": th_dlg,
            },
            "hostility": {
                "standalone": th_host_sa,
                "social": th_host_soc,
                "dialogue": th_host_soc,
                "weibo-irony": th_host_sa,
            },
        },
    }
    if platt_surf is not None and th_surf_gen is not None:
        meta["default_surface_profiles"] = {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
        }
        meta["calibration"]["surface_hostile"] = {
            "standalone": platt_surf,
            "social": platt_surf_soc,
            "dialogue": platt_surf_soc,
            "weibo-irony": platt_surf,
        }
        meta["thresholds"]["surface_hostile"] = {
            "standalone": th_surf_gen,
            "social": th_surf_soc,
            "dialogue": th_surf_soc,
            "weibo-irony": th_surf_gen,
        }
    if platt_ev_sarc is not None and platt_ev_host is not None:
        meta["default_profiles"]["event"] = "balanced"
        meta["default_hostility_profiles"]["event"] = "balanced"
        meta["calibration"]["sarcasm"]["event"] = platt_ev_sarc
        meta["calibration"]["hostility"]["event"] = platt_ev_host
        meta["thresholds"]["sarcasm"]["event"] = th_ev_sarc
        meta["thresholds"]["hostility"]["event"] = th_ev_host
        if platt_surf is not None and th_ev_surf is not None:
            meta["default_surface_profiles"]["event"] = "balanced"
            meta["calibration"]["surface_hostile"]["event"] = platt_surf
            meta["thresholds"]["surface_hostile"]["event"] = th_ev_surf
    if feature_version >= 16 or platt_chat_host is not None:
        meta["default_profiles"]["chat"] = "balanced"
        meta["default_hostility_profiles"]["chat"] = "balanced"
        meta["calibration"]["sarcasm"]["chat"] = platt_chat_sarc if platt_chat_sarc is not None else platt_soc
        meta["calibration"]["hostility"]["chat"] = platt_chat_host if platt_chat_host is not None else platt_host_soc
        meta["thresholds"]["sarcasm"]["chat"] = th_chat_sarc if th_chat_sarc is not None else dict(th_soc)
        meta["thresholds"]["hostility"]["chat"] = th_chat_host if th_chat_host is not None else dict(th_host_soc)
        if platt_surf is not None and "surface_hostile" in meta["calibration"]:
            meta["default_surface_profiles"]["chat"] = "balanced"
            meta["calibration"]["surface_hostile"]["chat"] = platt_surf_soc if platt_surf_soc is not None else platt_surf
            meta["thresholds"]["surface_hostile"]["chat"] = th_chat_surf if th_chat_surf is not None else dict(th_surf_soc)
    if cal_stability_guard or v18_calguard_mode == "fixed_fpr":
        from scripts.v15_nextgen.cal_stability_guard import guard_multidomain_thresholds

        if v18_calguard_mode == "fixed_fpr":
            guarded_th, guard_events = guard_multidomain_thresholds(
                meta["thresholds"],
                standalone_host_bounds=(0.35, 0.76),
                social_host_bounds=(0.35, 0.78),
                standalone_surf_bounds=(0.42, 0.88),
                social_surf_bounds=(0.40, 0.85),
                chat_host_bounds=(0.38, 0.74),
            )
        else:
            guarded_th, guard_events = guard_multidomain_thresholds(meta["thresholds"])
        meta["thresholds"] = guarded_th
        meta["calibration_guard"] = {
            "enabled": True,
            "mode": v18_calguard_mode,
            "event_sarc_diag": cal_guard_ev_sarc_diag,
            "event_host_diag": cal_guard_ev_host_diag,
            "chat_sarc_diag": cal_guard_chat_sarc_diag,
            "chat_host_diag": cal_guard_chat_host_diag,
            "v18_fixed_fpr": v18_fixed_fpr_diag if v18_calguard_mode == "fixed_fpr" else None,
            "guard_events": guard_events,
        }
        if guard_events:
            print(f"  [CalGuard multidomain ({v18_calguard_mode})] Applied {len(guard_events)} guard adjustment(s): {guard_events}", flush=True)
    if qat_ctrl is not None:
        meta["qat_int4"] = {
            "enabled": True,
            "start_epoch": qat_int4_start_epoch,
            "block_size": qat_block_size,
            "act_a8": qat_act_a8,
            "n_linear": qat_ctrl.n_linear,
            "n_embedding": qat_ctrl.n_embedding,
            "post_qat_error": qat_final_err,
        }
        qat_ctrl.restore()
    if init_num_layers > 0:
        meta["init_num_layers"] = int(cfg.num_hidden_layers)
    if llama_pro_expand_layers > 0:
        meta["llama_pro_expand_layers"] = int(cfg.num_hidden_layers)
    write(out_dir / "metadata.json", meta)
    print("\nSaved GeminiToneNet checkpoint to:", out_dir, flush=True)
    print("Thresholds:", json.dumps(meta["thresholds"], indent=2), flush=True)
    print(f"Total training time: {meta['training_seconds']}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="data/macbert-base")
    p.add_argument("--init-from", default=None)
    p.add_argument("--out", default="artifacts/gemini-v1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-dim", type=int, default=384)
    p.add_argument("--feature-version", type=int, default=2)
    p.add_argument("--synth-v3", action="store_true")
    p.add_argument("--synth-v4", action="store_true")
    p.add_argument("--synth-v5", action="store_true")
    p.add_argument("--synth-v6", action="store_true")
    p.add_argument("--synth-v7", action="store_true")
    p.add_argument("--synth-v8", action="store_true")
    p.add_argument("--synth-v9", action="store_true")
    p.add_argument("--synth-v10", action="store_true")
    p.add_argument("--synth-v11", action="store_true")
    p.add_argument("--synth-v12", action="store_true")
    p.add_argument("--no-nc-corpora", action="store_true")
    p.add_argument("--no-cold", action="store_true")
    p.add_argument("--no-swsr", action="store_true")
    p.add_argument("--clean-cold", action="store_true")
    p.add_argument("--cold-clean-v2", default=None)
    p.add_argument("--swsr-clean", default=None)
    p.add_argument("--glyph-aug", action="store_true")
    p.add_argument("--glyph-aug-v12", action="store_true")
    p.add_argument("--clean-view-kd", action="store_true")
    p.add_argument("--unstarved-noisy-or", action="store_true")
    p.add_argument("--focal-gamma", type=float, default=0.0)
    p.add_argument("--covert-route-weight", type=float, default=0.25)
    p.add_argument("--rdrop-weight", type=float, default=0.0)
    p.add_argument("--ctx-flip-margin-weight", type=float, default=0.0)
    p.add_argument("--surf-inv-weight", type=float, default=0.0)
    p.add_argument("--hint-kd-weight", type=float, default=0.0)
    p.add_argument("--kd-agree-gate", action="store_true")
    p.add_argument("--kd-temp-bin", type=float, default=0.0)
    p.add_argument("--honest-cal", action="store_true")
    p.add_argument("--cal-cold-dev-fpr", type=float, default=0.0)
    p.add_argument("--no-v13-glyph", action="store_true")
    p.add_argument("--no-v13-ascii", action="store_true")
    p.add_argument("--no-v13-dyn-gate", action="store_true")
    p.add_argument("--no-v13-sym-xattn", action="store_true")
    p.add_argument("--use-v13-hint", action="store_true")
    p.add_argument("--no-v15-loop-readout", action="store_true")
    p.add_argument("--use-v15-uploop", action="store_true")
    p.add_argument("--v15-uploop-steps", type=int, default=2)
    p.add_argument("--uploop-warm-lr-mult", type=float, default=1.0)
    p.add_argument("--v15-r1-sarc-weight", type=float, default=0.20)
    p.add_argument("--v15-r1-uploop-weight", type=float, default=0.20)
    p.add_argument("--no-v16-speaker-contrast", action="store_true")
    p.add_argument("--cal-chat-frac", type=float, default=-1.0)
    p.add_argument("--v16-chat-repeats", type=int, default=0)
    p.add_argument("--no-v17-quote-attr", action="store_true")
    p.add_argument("--v17-pack-jsonl", nargs="*", default=None)
    p.add_argument("--v17-pack-repeats", type=int, default=2)
    p.add_argument("--v17-teacher-soft-jsonl", default="")
    p.add_argument("--v17-teacher-soft-weight", type=float, default=0.35)
    p.add_argument("--v17-clean-anchor-weight", type=float, default=0.25)
    p.add_argument("--no-v18-quote-py-suppress", action="store_true")
    p.add_argument("--no-v18-k5-py", action="store_true")
    p.add_argument("--v18-pack-jsonl", nargs="*", default=None)
    p.add_argument("--v18-pack-repeats", type=int, default=2)
    p.add_argument("--v18-teacher-soft-jsonl", default="")
    p.add_argument("--v18-teacher-soft-weight", type=float, default=0.35)
    p.add_argument("--v18-clean-anchor-hidden-weight", type=float, default=-1.0)
    p.add_argument("--v18-fuzzy-homo", action="store_true")
    p.add_argument("--v18-mode-balance", action="store_true")
    p.add_argument("--v18-min-chat-frac", type=float, default=0.12)
    p.add_argument("--v18-min-event-frac", type=float, default=0.06)
    p.add_argument("--v18-calguard-mode", default="legacy", choices=["legacy", "fixed_fpr"])
    p.add_argument("--v18-cal-max-fpr-sa", type=float, default=0.055)
    p.add_argument("--v18-cal-max-fpr-so", type=float, default=0.055)
    p.add_argument("--v18-cal-max-fpr-ev", type=float, default=0.050)
    p.add_argument("--v18-cal-max-fpr-chat", type=float, default=0.010)
    p.add_argument("--py-d-model", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-cap", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--py-aux-weight", type=float, default=0.25)
    p.add_argument("--teachers", nargs="*", default=None)
    p.add_argument("--teacher-weights", nargs="*", type=float, default=None)
    p.add_argument("--kd-alpha", type=float, default=0.35)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--kd-unlabeled-weight", type=float, default=0.20)
    p.add_argument("--kd-exclude-prefixes", nargs="*", default=None)
    p.add_argument("--llrd", type=float, default=0.0)
    p.add_argument("--ortho-drop", type=float, default=0.0)
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--homo-consist", type=float, default=0.0)
    p.add_argument("--online-homo-p", type=float, default=0.0)
    p.add_argument("--eval-half-epoch", action="store_true")
    p.add_argument("--head-lr-mult", type=float, default=5.0)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--social-boost", action="store_true")
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--cldr-emoji", action="store_true")
    p.add_argument("--ctx-invariance", action="store_true")
    p.add_argument("--homophone-aug", action="store_true")
    p.add_argument("--with-event", action="store_true")
    p.add_argument("--event-repeats", type=int, default=16)
    p.add_argument("--bce-smooth", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--contrastive-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    run(p.parse_args())
