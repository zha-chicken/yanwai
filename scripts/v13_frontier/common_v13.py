#!/usr/bin/env python3
"""Shared commercial-clean data, Track 3 JSONL loader, multi-task loss, Clean<->Cloak alignment,
and exact Joint Noisy-OR Platt Calibration utilities for Yanwai v13 Frontier (Track 1 & Track 2).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from scripts.v12_arch.losses_kd_v13 import (
    calibrate_host_and_surf_v13,
    ctx_flip_margin_loss,
    fit_platt_regularized,
    multiteacher_kd_v13_loss,
    surf_ctx_invariance_loss,
    unstarved_noisy_or_loss,
)
from zhtone.data import LABELS, Row, norm

LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
from zhtone.gemini_train import (
    fit_platt,
    fit_temperature,
    load_all_corpora,
    make_labels_array,
    max_margin_threshold,
    roc_auc_fast,
    sample_epoch_indices,
    threshold_for_fpr,
)

# Generic commercial-clean overt verbal hostility/profanity prior (identical to zhtone/gemini_train.py)
OVERT_SURFACE_RE = re.compile(
    r"(傻逼|傻B|傻b|煞笔|沙壁|沙比|操你|肏你|草泥马|草你|妈的|他妈|你妈|死妈|司马|滚蛋|滚粗|滚出去|滚回|去死|死全家|暴毙|"
    r"智障|脑瘫|脑残|残废|白痴|蠢货|蠢猪|弱智|低能|废物|垃圾|渣滓|人渣|败类|臭虫|蛆|畜生|畜牲|杂种|野种|贱人|贱货|下贱|婊子|荡妇|母狗|公狗|狗东西|狗腿|"
    r"恶心|恶臭|滚开|闭嘴|有病|神经病|疯子|变态|臭屌|屌丝|普信|蝻|楠|蝈蝻|拳师|田园女权|媚黑|黑鬼|尼哥|洋垃圾|阿三|鬼子|棒子|白皮猪|猴子|猩猩|"
    r"偷井盖|穷鬼|乡巴佬|土包子|泥腿子|叫花子|要饭的|没教养|没素质|缺德|不要脸|无耻|下流|猥琐|丑逼|丑八怪|肥猪|坦克|矮冬瓜|矮矬|屌癌|直男癌|舔狗|绿茶|白莲花|"
    r"(?<![A-Za-z])(?:nmsl|cnm|tmd|sb|nt|fw)(?![A-Za-z]))",
    re.IGNORECASE,
)

NAT_OFF_SOURCES = frozenset({
    "cold_offense",
    "cold_ctx_offense",
    "cold_homo_offense",
    "cold_glyph_offense",
    "swsr_offense",
    "swsr_ctx_offense",
    "swsr_homo_offense",
    "swsr_glyph_offense",
})


def load_extra_synth_jsonl(paths: list[str | Path]) -> tuple[list[Row], list[Row], dict[str, str]]:
    """Load Track 3 LLM-generated counterfactual/covert/cloaking JSONL files into Yanwai Row objects.

    Returns `(contrastive_rows, event_rows, extra_clean_reply_map)`.
    Supports flexible field aliases so Track 3 generators integrate cleanly.
    """
    con_rows: list[Row] = []
    ev_rows: list[Row] = []
    clean_map: dict[str, str] = {}

    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Missing --extra-synth-jsonl file: {p}")
        with p.open("r", encoding="utf-8") as f:
            for li, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                reply = str(obj.get("reply") or obj.get("text") or obj.get("utterance") or "").strip()
                if not reply:
                    continue
                prev = str(obj.get("previous") or obj.get("context") or "").strip()
                earlier_raw = obj.get("earlier") or []
                if isinstance(earlier_raw, str):
                    earlier = (earlier_raw.strip(),) if earlier_raw.strip() else ()
                else:
                    earlier = tuple(str(x).strip() for x in earlier_raw if str(x).strip())

                dom = str(obj.get("domain") or ("event" if obj.get("source") == "event_synth" else ("social" if prev else "standalone"))).lower()
                is_ev = dom == "event" or str(obj.get("source", "")).startswith("event")
                source = "event_synth" if is_ev else str(obj.get("source") or "contrastive")

                emo_raw = obj.get("emotion", -1)
                if isinstance(emo_raw, str):
                    emo = LABEL_TO_ID.get(emo_raw.strip().lower(), -1)
                else:
                    emo = int(emo_raw) if emo_raw is not None else -1

                sarc = int(obj.get("sarcasm", -1)) if obj.get("sarcasm") is not None else -1
                host_raw = obj.get("hostility", obj.get("implied_hostility", -1))
                host = int(host_raw) if host_raw is not None else -1
                surf_raw = obj.get("is_surface", obj.get("surface_hostile", obj.get("surface", None)))

                subtype = str(obj.get("subtype") or obj.get("category") or "v13_synth").strip()
                # Preserve explicit surface flag via standard Yanwai subtype convention if set
                if surf_raw is not None and int(surf_raw) == 1 and "surf" not in subtype and "prof" not in subtype:
                    subtype = f"v13_surf_{subtype}"
                    if host < 0:
                        host = 0
                elif surf_raw is not None and int(surf_raw) == 0 and host == 1 and "impl" not in subtype:
                    subtype = f"v13_impl_{subtype}"

                # Normalize source so make_labels_array & ctx_flip_pairs recognize Track 3A records natively
                source = "event_synth" if is_ev else "contrastive"

                uid = str(obj.get("uid") or f"v13x_{p.stem}_{li}")
                group = str(obj.get("group") or uid)
                r = Row(
                    previous=prev,
                    reply=reply,
                    emotion=emo,
                    sarcasm=sarc,
                    hostility=host,
                    source=source,
                    group=group,
                    uid=uid,
                    subtype=subtype,
                    earlier=earlier,
                )
                if is_ev:
                    ev_rows.append(r)
                else:
                    con_rows.append(r)

                clean_rep = str(obj.get("clean_reply") or obj.get("clean_parent") or "").strip()
                if clean_rep and clean_rep != reply:
                    clean_map[uid] = clean_rep

    return con_rows, ev_rows, clean_map


def build_v13_training_signals(all_train: list[Row], corpora: dict[str, Any], *, split_host_ctx: bool = True):
    """Build exact v12/v13 label matrix, CL-v2 soft targets, mutually exclusive surf/covert priors,
    same-utterance context-flip minimal pairs, and Clean<->Cloak pair indices.
    """
    train_y = make_labels_array(
        all_train,
        mask_cmma_sarc_joy=True,
        split_host_ctx=split_host_ctx,
        unstarved_noisy_or=True,
    )
    train_is_cold = np.array([r.source.startswith("cold_") for r in all_train], dtype=np.bool_)
    soft_meta_map = corpora.get("soft_meta", {})
    clean_reply_map = corpora.get("clean_reply_map") or {}

    n = len(all_train)
    train_soft_y = np.full((n,), -1.0, dtype=np.float32)
    train_row_w = np.ones((n,), dtype=np.float32)
    train_is_surf = np.zeros((n,), dtype=np.bool_)
    train_is_covert = np.zeros((n,), dtype=np.bool_)
    cloak_idx_to_clean: dict[int, Row] = {}

    for i, r in enumerate(all_train):
        sm = soft_meta_map.get(r.uid)
        if sm is not None:
            train_soft_y[i] = float(sm[0])
            train_row_w[i] = float(sm[1])
        clean_txt = clean_reply_map.get(r.uid)
        if clean_txt is not None and clean_txt != r.reply:
            cloak_idx_to_clean[i] = Row(
                previous=r.previous,
                reply=clean_txt,
                emotion=r.emotion,
                sarcasm=r.sarcasm,
                hostility=r.hostility,
                source=r.source,
                group=r.group,
                uid=r.uid,
                subtype=r.subtype,
                earlier=r.earlier,
            )
        if r.source in NAT_OFF_SOURCES:
            ref_txt = clean_txt if clean_txt is not None else r.reply
            conf_pos = (train_soft_y[i] < 0.0) or (train_soft_y[i] >= 0.70)
            is_sf_p = r.subtype.startswith("swsr_surf_") or (conf_pos and bool(OVERT_SURFACE_RE.search(ref_txt)))
            if is_sf_p:
                train_is_surf[i] = True
            elif r.source.startswith("swsr_") and (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA"):
                train_is_covert[i] = True

    # Index exact same-utterance context-flip minimal pairs
    ctx_flip_pairs: list[tuple[int, int, str, bool]] = []
    by_rep = defaultdict(list)
    for i, r in enumerate(all_train):
        if r.previous.strip() and r.source in ("contrastive", "event_synth"):
            by_rep[(r.source == "event_synth", norm(r.reply))].append(i)
    for (is_ev_k, _), idxs_k in by_rep.items():
        if len(idxs_k) < 2:
            continue
        h_pos = [j for j in idxs_k if all_train[j].hostility == 1]
        h_neg = [j for j in idxs_k if all_train[j].hostility == 0 and all_train[j].sarcasm in (-1, 0)]
        s_pos = [j for j in idxs_k if all_train[j].sarcasm == 1]
        s_neg = [j for j in idxs_k if all_train[j].sarcasm == 0 and all_train[j].hostility in (-1, 0)]
        if h_pos and h_neg:
            ctx_flip_pairs.append((h_pos[0], h_neg[0], "host", is_ev_k))
        if s_pos and s_neg:
            ctx_flip_pairs.append((s_pos[0], s_neg[0], "sarc", is_ev_k))

    return {
        "train_y": train_y,
        "train_is_cold": train_is_cold,
        "train_soft_y": train_soft_y,
        "train_row_w": train_row_w,
        "train_is_surf": train_is_surf,
        "train_is_covert": train_is_covert,
        "ctx_flip_pairs": ctx_flip_pairs,
        "cloak_idx_to_clean": cloak_idx_to_clean,
    }


def compute_v13_supervised_loss(
    el: torch.Tensor,
    sl: torch.Tensor,
    hl: torch.Tensor,
    fl: torch.Tensor,
    ty: torch.Tensor,
    *,
    has_ctx: torch.Tensor,
    is_event: torch.Tensor,
    is_cold: torch.Tensor,
    soft_y: torch.Tensor,
    row_w: torch.Tensor,
    is_surf: torch.Tensor,
    is_covert: torch.Tensor,
    emo_weights: torch.Tensor,
    pos_sa: torch.Tensor,
    pos_ctx: torch.Tensor,
    pos_host: torch.Tensor,
    pos_host_ctx: torch.Tensor,
    pos_surf: torch.Tensor,
    bce_smooth: float = 0.02,
    focal_gamma: float = 0.5,
    surf_route_weight: float = 0.14,
    covert_route_weight: float = 0.22,
) -> torch.Tensor:
    """Exact Yanwai v12/v13 commercial-clean multi-task + Unstarved Noisy-OR loss."""
    device = el.device
    loss = torch.tensor(0.0, device=device)

    def _sb(t: torch.Tensor) -> torch.Tensor:
        return t * (1.0 - 2.0 * bce_smooth) + bce_smooth if bce_smooth > 0.0 else t

    em_mask = ty[:, 0] >= 0
    if em_mask.any():
        loss = loss + F.cross_entropy(el[em_mask], ty[em_mask, 0], weight=emo_weights, label_smoothing=0.03)

    sa_mask = ty[:, 1] >= 0
    if sa_mask.any():
        loss = loss + 1.15 * F.binary_cross_entropy_with_logits(sl[sa_mask, 0], _sb(ty[sa_mask, 1].float()), pos_weight=pos_sa)

    ctx_mask = ty[:, 2] >= 0
    if ctx_mask.any():
        loss = loss + 1.10 * F.binary_cross_entropy_with_logits(sl[ctx_mask, 1], _sb(ty[ctx_mask, 2].float()), pos_weight=pos_ctx)

    ev_sa_mask = ty[:, 3] >= 0
    if ev_sa_mask.any():
        loss = loss + 1.30 * F.binary_cross_entropy_with_logits(sl[ev_sa_mask, 2], _sb(ty[ev_sa_mask, 3].float()), pos_weight=pos_ctx)

    ho_mask = ty[:, 4] >= 0
    if ho_mask.any():
        loss = loss + 1.20 * F.binary_cross_entropy_with_logits(hl[ho_mask, 0], _sb(ty[ho_mask, 4].float()), pos_weight=pos_host)

    ho_ctx_mask = ty[:, 7] >= 0
    if ho_ctx_mask.any():
        loss = loss + 1.50 * F.binary_cross_entropy_with_logits(hl[ho_ctx_mask, 1], _sb(ty[ho_ctx_mask, 7].float()), pos_weight=pos_host_ctx)

    ev_ho_mask = ty[:, 5] >= 0
    if ev_ho_mask.any():
        loss = loss + 1.65 * F.binary_cross_entropy_with_logits(hl[ev_ho_mask, 2], _sb(ty[ev_ho_mask, 5].float()), pos_weight=pos_ctx)

    sf_mask = ty[:, 6] >= 0
    if sf_mask.any():
        loss = loss + 1.20 * F.binary_cross_entropy_with_logits(fl[sf_mask], _sb(ty[sf_mask, 6].float()), pos_weight=pos_surf)

    any_mask = ty[:, 8] >= 0
    if any_mask.any():
        h_for_any = torch.where(is_event, hl[:, 2], torch.where(has_ctx, hl[:, 1], hl[:, 0]))
        y_a = ty[any_mask, 8].float()
        has_sm = soft_y[any_mask] >= 0.0
        y_soft_a = torch.where(has_sm, soft_y[any_mask], y_a)
        rw_a = torch.where(has_sm, row_w[any_mask], torch.where(is_cold[any_mask], torch.full_like(y_a, 0.72), torch.full_like(y_a, 1.05)))
        any_loss = unstarved_noisy_or_loss(
            fl[any_mask],
            h_for_any[any_mask],
            y_a,
            y_soft=y_soft_a,
            row_weight=rw_a,
            pos_weight=1.35,
            focal_gamma=focal_gamma,
            is_covert_prior=is_covert[any_mask],
            covert_route_weight=covert_route_weight,
            is_surf_prior=is_surf[any_mask],
            surf_route_weight=surf_route_weight,
        )
        loss = loss + 1.15 * any_loss

    return loss


def compute_cloak_alignment_loss(
    vec_cloak: torch.Tensor | None,
    vec_clean: torch.Tensor | None,
    out_cloak: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    out_clean: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    rep_weight: float = 1.0,
    logit_weight: float = 0.6,
) -> torch.Tensor:
    """Direct Clean<->Cloak Hidden-State Cosine Alignment + 4-Head Soft Logit Distillation.

    Pulls internal Transformer representations of cloaked text (e.g. 傻福 / 煞笔 / 脑钱)
    directly onto the detached representation of the pristine clean utterance (傻逼 / 脑残).
    """
    el_k, sl_k, hl_k, fl_k = [t.float() for t in out_cloak]
    el_c, sl_c, hl_c, fl_c = [t.detach().float() for t in out_clean]
    loss = torch.tensor(0.0, device=el_k.device)

    if vec_cloak is not None and vec_clean is not None and rep_weight > 0.0:
        vk = F.normalize(vec_cloak.float(), dim=-1)
        vc = F.normalize(vec_clean.detach().float(), dim=-1)
        rep_cos = (1.0 - (vk * vc).sum(dim=-1)).mean()
        loss = loss + rep_weight * rep_cos

    if logit_weight > 0.0:
        c_emo = F.kl_div(F.log_softmax(el_k, dim=-1), F.softmax(el_c, dim=-1), reduction="batchmean")
        c_sarc = F.binary_cross_entropy_with_logits(sl_k, torch.sigmoid(sl_c))
        c_host = F.binary_cross_entropy_with_logits(hl_k, torch.sigmoid(hl_c))
        c_surf = F.binary_cross_entropy_with_logits(fl_k, torch.sigmoid(fl_c))
        loss = loss + logit_weight * (0.20 * c_emo + 0.50 * c_sarc + 1.00 * c_host + 1.20 * c_surf)

    return loss


def compute_pos_weights(train_y: np.ndarray, sample_idx: np.ndarray, device) -> dict[str, torch.Tensor]:
    def _pw(col: int, cap: float) -> torch.Tensor:
        v = train_y[sample_idx, col]
        pos = float((v == 1).sum())
        neg = float((v == 0).sum())
        if pos <= 0 or neg <= 0:
            return torch.tensor(1.0, dtype=torch.float32, device=device)
        return torch.tensor(min(cap, max(0.5, neg / pos)), dtype=torch.float32, device=device)

    emo_y0 = train_y[sample_idx, 0]
    freq = np.bincount(emo_y0[emo_y0 >= 0], minlength=len(LABELS)).astype(np.float64)
    ew = torch.tensor((freq.max() / np.maximum(freq, 1.0)) ** 0.35, dtype=torch.float32, device=device)
    return {
        "emo_weights": ew,
        "pos_sa": _pw(1, 3.0),
        "pos_ctx": _pw(2, 3.0),
        "pos_host": _pw(4, 3.5),
        "pos_host_ctx": _pw(7, 3.5),
        "pos_surf": _pw(6, 3.5),
    }


def evaluate_val_composite(
    eval_logits_fn: Callable[[Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sel_packed: dict[str, Any],
    sel_y: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute the exact Yanwai v12/v13 validation composite score across all select pools."""
    res: dict[str, float] = {}
    if "nlpcc" in sel_packed:
        el, _, _, _ = eval_logits_fn(sel_packed["nlpcc"])
        y = sel_y["nlpcc"][:, 0]
        m = y >= 0
        if m.any():
            pred = el[m].argmax(axis=1)
            f1s = []
            for c in range(len(LABELS)):
                tp = int(((pred == c) & (y[m] == c)).sum())
                fp = int(((pred == c) & (y[m] != c)).sum())
                fn = int(((pred != c) & (y[m] == c)).sum())
                denom = 2 * tp + fp + fn
                f1s.append(2 * tp / denom if denom > 0 else 0.0)
            res["nlpcc_emo_f1"] = float(np.mean(f1s))

    if "ciron" in sel_packed:
        _, sl, _, _ = eval_logits_fn(sel_packed["ciron"])
        y = sel_y["ciron"][:, 1]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            res["ciron_auc"] = float(roc_auc_fast(y[m], sl[m, 0]))

    if "ccac" in sel_packed:
        _, sl, _, _ = eval_logits_fn(sel_packed["ccac"])
        y = sel_y["ccac"][:, 2]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            res["ccac_sarc_auc"] = float(roc_auc_fast(y[m], sl[m, 1]))

    if "tosarcasm" in sel_packed:
        _, sl, _, _ = eval_logits_fn(sel_packed["tosarcasm"])
        y = sel_y["tosarcasm"][:, 2]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            res["tosarc_auc"] = float(roc_auc_fast(y[m], sl[m, 1]))

    if "cold" in sel_packed:
        _, _, hl, fl = eval_logits_fn(sel_packed["cold"])
        y = sel_y["cold"][:, 8]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            any_p = 1.0 - (1.0 - expit(fl[m])) * (1.0 - expit(hl[m, 0]))
            res["cold_any_auc"] = float(roc_auc_fast(y[m], any_p))
            res["cold_surf_auc"] = float(roc_auc_fast(y[m], fl[m]))

    if "swsr_ctx" in sel_packed:
        _, _, hl, fl = eval_logits_fn(sel_packed["swsr_ctx"])
        y = sel_y["swsr_ctx"][:, 8]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            any_p = 1.0 - (1.0 - expit(fl[m])) * (1.0 - expit(hl[m, 1]))
            res["swsr_ctx_auc"] = float(roc_auc_fast(y[m], any_p))

    if "cold_ctx" in sel_packed:
        _, _, hl, fl = eval_logits_fn(sel_packed["cold_ctx"])
        y = sel_y["cold_ctx"][:, 8]
        m = y >= 0
        if m.any() and len(np.unique(y[m])) >= 2:
            any_p = 1.0 - (1.0 - expit(fl[m])) * (1.0 - expit(hl[m, 1]))
            res["cold_ctx_auc"] = float(roc_auc_fast(y[m], any_p))

    if "event" in sel_packed:
        _, sl, hl, fl = eval_logits_fn(sel_packed["event"])
        ms = sel_y["event"][:, 3] >= 0
        mh = sel_y["event"][:, 5] >= 0
        mf = sel_y["event"][:, 6] >= 0
        if ms.any() and len(np.unique(sel_y["event"][ms, 3])) >= 2:
            res["event_sarc_auc"] = float(roc_auc_fast(sel_y["event"][ms, 3], sl[ms, 2]))
        if mh.any() and len(np.unique(sel_y["event"][mh, 5])) >= 2:
            res["event_host_auc"] = float(roc_auc_fast(sel_y["event"][mh, 5], hl[mh, 2]))
        if mf.any() and len(np.unique(sel_y["event"][mf, 6])) >= 2:
            res["event_surf_auc"] = float(roc_auc_fast(sel_y["event"][mf, 6], fl[mf]))

    # Balanced composite matching zhtone/gemini_train.py
    comp = (
        0.16 * res.get("nlpcc_emo_f1", 0.0)
        + 0.12 * res.get("ciron_auc", 0.5)
        + 0.10 * res.get("ccac_sarc_auc", 0.5)
        + 0.10 * res.get("tosarc_auc", 0.5)
        + 0.16 * res.get("cold_any_auc", 0.5)
        + 0.12 * res.get("swsr_ctx_auc", 0.5)
        + 0.12 * res.get("event_host_auc", 0.5)
        + 0.12 * res.get("event_sarc_auc", 0.5)
    )
    res["composite_score"] = float(comp)
    return res


def calibrate_v13_model(
    eval_logits_fn: Callable[[Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cal_packed: dict[str, Any],
    cal_y: dict[str, np.ndarray],
    cal_pools: dict[str, list[Row]],
    sel_packed: dict[str, Any],
    sel_y: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact v12/v13 Joint Noisy-OR Platt calibration across all 5 Yanwai domains."""
    # 1. Emotion temperature on NLPCC cal
    temp_emo = 1.0
    if "nlpcc" in cal_packed:
        el_np, _, _, _ = eval_logits_fn(cal_packed["nlpcc"])
        m_np = cal_y["nlpcc"][:, 0] >= 0
        if m_np.any():
            temp_emo = float(fit_temperature(el_np[m_np], cal_y["nlpcc"][m_np, 0]))

    # 2. Standalone / weibo-irony sarcasm
    platt_sa = [1.0, 0.0]
    th_sa = {"conservative": 0.72, "balanced": 0.45, "sensitive": 0.25}
    platt_wb = [1.0, 0.0]
    th_wb = {"conservative": 0.72, "balanced": 0.45, "sensitive": 0.25}
    if "ciron" in cal_packed:
        _, sl_ci, _, _ = eval_logits_fn(cal_packed["ciron"])
        m_ci = cal_y["ciron"][:, 1] >= 0
        if m_ci.any() and len(np.unique(cal_y["ciron"][m_ci, 1])) >= 2:
            platt_wb = fit_platt(sl_ci[m_ci, 0], cal_y["ciron"][m_ci, 1])
            p_wb = expit(platt_wb[0] * sl_ci[m_ci, 0] + platt_wb[1])
            th_wb = {
                "conservative": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.03),
                "balanced": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.08),
                "sensitive": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.16),
            }
            platt_sa = list(platt_wb)
            th_sa = {
                "conservative": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.025),
                "balanced": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.06),
                "sensitive": threshold_for_fpr(p_wb, cal_y["ciron"][m_ci, 1], 0.14),
            }

    # 3. Social / dialogue sarcasm
    platt_soc = [1.0, 0.0]
    th_soc = {"conservative": 0.75, "balanced": 0.55, "sensitive": 0.35}
    platt_dlg = [1.0, 0.0]
    th_dlg = {"conservative": 0.75, "balanced": 0.55, "sensitive": 0.35}
    soc_z_parts, soc_y_parts = [], []
    if "ccac" in cal_packed:
        _, sl_cc, _, _ = eval_logits_fn(cal_packed["ccac"])
        m_cc = cal_y["ccac"][:, 2] >= 0
        if m_cc.any():
            soc_z_parts.append(sl_cc[m_cc, 1])
            soc_y_parts.append(cal_y["ccac"][m_cc, 2])
    if "tosarcasm" in cal_packed:
        _, sl_ts, _, _ = eval_logits_fn(cal_packed["tosarcasm"])
        m_ts = cal_y["tosarcasm"][:, 2] >= 0
        if m_ts.any():
            soc_z_parts.append(sl_ts[m_ts, 1])
            soc_y_parts.append(cal_y["tosarcasm"][m_ts, 2])
            if len(np.unique(cal_y["tosarcasm"][m_ts, 2])) >= 2:
                platt_dlg = fit_platt(sl_ts[m_ts, 1], cal_y["tosarcasm"][m_ts, 2])
                p_dlg = expit(platt_dlg[0] * sl_ts[m_ts, 1] + platt_dlg[1])
                th_dlg = {
                    "conservative": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_ts, 2], 0.03),
                    "balanced": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_ts, 2], 0.08),
                    "sensitive": threshold_for_fpr(p_dlg, cal_y["tosarcasm"][m_ts, 2], 0.18),
                }
    if soc_z_parts:
        sz = np.concatenate(soc_z_parts)
        sy = np.concatenate(soc_y_parts)
        if len(np.unique(sy)) >= 2:
            platt_soc = fit_platt(sz, sy)
            p_soc = expit(platt_soc[0] * sz + platt_soc[1])
            th_soc = {
                "conservative": threshold_for_fpr(p_soc, sy, 0.025),
                "balanced": threshold_for_fpr(p_soc, sy, 0.06),
                "sensitive": threshold_for_fpr(p_soc, sy, 0.12),
            }

    # 4. Standalone Joint Noisy-OR Platt (COLD + SWSR + clean NLPCC dev benigns)
    h_cz, f_cz, y_cz, cov_cz = [], [], [], []
    h_sz, f_sz, y_sz = [], [], []
    for cname in ("cold", "swsr"):
        if cname in cal_packed and cname in sel_packed:
            _, _, hlc, flc = eval_logits_fn(cal_packed[cname])
            _, _, hls, fls = eval_logits_fn(sel_packed[cname])
            yc, ys = cal_y[cname][:, 8], sel_y[cname][:, 8]
            mc, ms = yc >= 0, ys >= 0
            h_cz.append(hlc[mc, 0])
            f_cz.append(flc[mc])
            y_cz.append(yc[mc])
            if cname == "swsr":
                cov_arr = np.array(
                    [1 if (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA") else 0 for r in cal_pools[cname]],
                    dtype=np.int64,
                )[mc]
            else:
                cov_arr = np.zeros(int(mc.sum()), dtype=np.int64)
            cov_cz.append(cov_arr)
            h_sz.append(hls[ms, 0])
            f_sz.append(fls[ms])
            y_sz.append(ys[ms])

    clean_h_sa, clean_f_sa = None, None
    if "nlpcc" in sel_packed:
        _, _, hl_np, fl_np = eval_logits_fn(sel_packed["nlpcc"])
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
        )
        platt_surf = cal_sa["platt_surf"]
        platt_host = cal_sa["platt_host"]
        th_surf_sa = cal_sa["th_surf"]
        th_host_sa = cal_sa["th_host"]
    else:
        platt_surf, platt_host = [1.0, 0.0], [1.0, 0.0]
        th_surf_sa = {"conservative": 0.90, "balanced": 0.72, "sensitive": 0.42}
        th_host_sa = {"conservative": 0.85, "balanced": 0.65, "sensitive": 0.35}

    # 5. Social/Dialogue Joint Noisy-OR Platt (COLD_ctx + SWSR_ctx + nlpcc_ctx_benign)
    platt_surf_soc, platt_host_soc = list(platt_surf), list(platt_host)
    th_surf_soc, th_host_soc = dict(th_surf_sa), dict(th_host_sa)
    if any(k in cal_packed and k in sel_packed for k in ("cold_ctx", "swsr_ctx")):
        hc_cz, fc_cz, yc_cz, covc_cz = [], [], [], []
        hc_sz, fc_sz, yc_sz = [], [], []
        for cname in ("cold_ctx", "swsr_ctx"):
            if cname in cal_packed and cname in sel_packed:
                _, _, hlc, flc = eval_logits_fn(cal_packed[cname])
                _, _, hls, fls = eval_logits_fn(sel_packed[cname])
                yc, ys = cal_y[cname][:, 8], sel_y[cname][:, 8]
                mc, ms = yc >= 0, ys >= 0
                hc_cz.append(hlc[mc, 1])
                fc_cz.append(flc[mc])
                yc_cz.append(yc[mc])
                if cname == "swsr_ctx":
                    cov_arr = np.array(
                        [1 if (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA") else 0 for r in cal_pools[cname]],
                        dtype=np.int64,
                    )[mc]
                else:
                    cov_arr = np.zeros(int(mc.sum()), dtype=np.int64)
                covc_cz.append(cov_arr)
                hc_sz.append(hls[ms, 1])
                fc_sz.append(fls[ms])
                yc_sz.append(ys[ms])
        clean_h_so, clean_f_so = None, None
        if "nlpcc_ctx_benign" in sel_packed and len(sel_packed["nlpcc_ctx_benign"]) > 0:
            _, _, hl_nc, fl_nc = eval_logits_fn(sel_packed["nlpcc_ctx_benign"])
            clean_h_so = hl_nc[:, 1]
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
            y_cal_covert=np.concatenate(covc_cz),
        )
        platt_surf_soc = cal_so["platt_surf"]
        platt_host_soc = cal_so["platt_host"]
        th_surf_soc = cal_so["th_surf"]
        th_host_soc = cal_so["th_host"]

    # 6. Event sarcasm, implied hostility & surface hostility
    platt_ev_sarc, platt_ev_host = [1.0, 0.0], [1.0, 0.0]
    th_ev_sarc = {"conservative": 0.70, "balanced": 0.45, "sensitive": 0.25}
    th_ev_host = {"conservative": 0.70, "balanced": 0.45, "sensitive": 0.25}
    th_ev_surf = {"conservative": 0.75, "balanced": 0.50, "sensitive": 0.25}
    if "event" in cal_packed:
        _, sl_evc, hl_evc, fl_evc = eval_logits_fn(cal_packed["event"])
        m_evs = cal_y["event"][:, 3] >= 0
        m_evh = cal_y["event"][:, 5] >= 0
        m_evf = cal_y["event"][:, 6] >= 0
        if m_evs.any() and len(np.unique(cal_y["event"][m_evs, 3])) >= 2:
            platt_ev_sarc = fit_platt_regularized(sl_evc[m_evs, 2], cal_y["event"][m_evs, 3], reg_a=0.05, reg_b=0.05, class_balance=True)
            p_evs = expit(platt_ev_sarc[0] * sl_evc[m_evs, 2] + platt_ev_sarc[1])
            ev_s_bal = max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.08, min_floor=0.35)
            ev_s_con = max(ev_s_bal + 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.04, min_floor=0.55))
            ev_s_sen = min(ev_s_bal - 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.16, min_floor=0.20))
            th_ev_sarc = {
                "conservative": float(np.clip(ev_s_con, 0.25, 0.90)),
                "balanced": float(ev_s_bal),
                "sensitive": float(np.clip(ev_s_sen, 0.10, ev_s_bal)),
            }
        if m_evh.any() and len(np.unique(cal_y["event"][m_evh, 5])) >= 2:
            platt_ev_host = fit_platt_regularized(hl_evc[m_evh, 2], cal_y["event"][m_evh, 5], reg_a=0.05, reg_b=0.05, class_balance=True)
            p_evh = expit(platt_ev_host[0] * hl_evc[m_evh, 2] + platt_ev_host[1])
            ev_h_bal = max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.09, min_floor=0.35)
            ev_h_con = max(ev_h_bal + 0.08, max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.04, min_floor=0.55))
            ev_h_sen = min(ev_h_bal - 0.15, max_margin_threshold(p_evh, cal_y["event"][m_evh, 5], 0.16, min_floor=0.20))
            th_ev_host = {
                "conservative": float(np.clip(ev_h_con, 0.25, 0.90)),
                "balanced": float(ev_h_bal),
                "sensitive": float(np.clip(ev_h_sen, 0.10, ev_h_bal)),
            }
        if m_evf.any() and len(np.unique(cal_y["event"][m_evf, 6])) >= 2:
            p_evf = expit(platt_surf[0] * fl_evc[m_evf] + platt_surf[1])
            ev_f_bal = max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.05, min_floor=0.40)
            ev_f_con = max(ev_f_bal + 0.10, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.02, min_floor=0.60))
            ev_f_sen = min(ev_f_bal - 0.15, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.12, min_floor=0.22))
            th_ev_surf = {
                "conservative": float(np.clip(ev_f_con, 0.25, 0.92)),
                "balanced": float(ev_f_bal),
                "sensitive": float(np.clip(ev_f_sen, 0.10, ev_f_bal)),
            }

    calibration = {
        "emotion_temperature": temp_emo,
        "sarcasm": {
            "standalone": platt_sa,
            "social": platt_soc,
            "dialogue": platt_dlg,
            "weibo-irony": platt_wb,
            "event": platt_ev_sarc,
        },
        "hostility": {
            "standalone": platt_host,
            "social": platt_host_soc,
            "dialogue": platt_host_soc,
            "weibo-irony": platt_host,
            "event": platt_ev_host,
        },
        "surface_hostile": {
            "standalone": platt_surf,
            "social": platt_surf_soc,
            "dialogue": platt_surf_soc,
            "weibo-irony": platt_surf,
            "event": platt_surf,
        },
    }
    thresholds = {
        "sarcasm": {
            "standalone": th_sa,
            "social": th_soc,
            "dialogue": th_dlg,
            "weibo-irony": th_wb,
            "event": th_ev_sarc,
        },
        "hostility": {
            "standalone": th_host_sa,
            "social": th_host_soc,
            "dialogue": th_host_soc,
            "weibo-irony": th_host_sa,
            "event": th_ev_host,
        },
        "surface_hostile": {
            "standalone": th_surf_sa,
            "social": th_surf_soc,
            "dialogue": th_surf_soc,
            "weibo-irony": th_surf_sa,
            "event": th_ev_surf,
        },
    }
    return calibration, thresholds
