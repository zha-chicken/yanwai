"""End-to-end multi-source, multi-task fine-tuning for GeminiToneNet (hfl/chinese-macbert-base).

Zero regex post-processing layers: trains the full 12-layer encoder and coupled
multi-task heads jointly on 7 natural Chinese corpora + a strictly non-overlapping
contrastive curriculum, with held-out natural calibration and model selection.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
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
from .glyph import build_vocab_glyph_tables
from .glyph_aug import ChineseGlyphAugmenter, collect_commercial_clean_common_chars
from .homophone_aug import MandarinHomophoneAugmenter
from .phonetic import build_gpu_homophone_table, build_vocab_phonetic_tables

SURFACE_HOSTILE_SUBTYPES_V7 = SURFACE_HOSTILE_SUBTYPES_V6 | {"v7_ind_surf_pos"}
from .gemini_model import (
    MAX_LEN,
    MODE_EVENT_TOKEN,
    SPECIAL_EMOJI_TOKENS,
    SPECIAL_TOKENS_V3,
    GeminiPredictor,
    GeminiToneNet,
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
    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            raise KeyError(f"Missing parameter in init checkpoint: {k}")
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            new_sd[k] = src_t
        elif k == "bert.embeddings.word_embeddings.weight" and src_t.shape[1] == dst_t.shape[1] and src_t.shape[0] < dst_t.shape[0]:
            w = dst_t.clone()
            w[: src_t.shape[0]] = src_t
            new_sd[k] = w
            print(f"  Expanded token embeddings: {src_t.shape[0]} -> {dst_t.shape[0]}", flush=True)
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
    # Seed newly added [MODE_EVENT] embedding cleanly if vocab grew
    if src_sd["bert.embeddings.word_embeddings.weight"].shape[0] < dst_sd["bert.embeddings.word_embeddings.weight"].shape[0]:
        emb = net.bert.get_input_embeddings().weight.data
        with torch.no_grad():
            ev_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN)
            seeds = [tok.convert_tokens_to_ids(c) for c in EMOJI_SEED_WORDS[MODE_EVENT_TOKEN]]
            seeds = [i for i in seeds if i is not None and i != tok.unk_token_id]
            if ev_id is not None and ev_id != tok.unk_token_id and seeds:
                emb[ev_id] = emb[seeds].mean(dim=0)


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
def eval_logits(net: GeminiToneNet, packed, device, batch_size: int = 128):
    net.eval()
    n = len(packed)
    emo = np.empty((n, 7), dtype=np.float64)
    sarc = np.empty((n, net.num_sarc_heads), dtype=np.float64)
    host = np.empty((n, net.num_host_heads), dtype=np.float64)
    surf = np.empty((n,), dtype=np.float64) if net.has_surface_head else None
    order = np.argsort([len(x[0]) for x in packed])
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        bt = collate_packed([packed[i] for i in idx], device)
        out = net(*bt)
        if net.has_surface_head:
            el, sl, hl, fl = out
            surf[idx] = fl.cpu().float().numpy()
        else:
            el, sl, hl = out
        emo[idx] = el.cpu().float().numpy()
        sarc[idx] = sl.cpu().float().numpy()
        hn = hl.cpu().float().numpy()
        host[idx] = hn[:, None] if hn.ndim == 1 else hn
    return emo, sarc, host, surf


def pack_rows(tok, rows, max_len: int = MAX_LEN, keep_emoji_tokens: bool = True, cldr_emoji: bool = False):
    return pack_batch_inputs(
        tok,
        [r.reply for r in rows],
        [r.previous for r in rows],
        [r.earlier for r in rows],
        max_len=max_len,
        keep_emoji_tokens=keep_emoji_tokens,
        is_event=[r.source == "event_synth" for r in rows],
        cldr_emoji=cldr_emoji,
    )


def pack_rows_mixed_emoji(tok, rows, max_len: int = MAX_LEN, cldr_emoji: bool = False):
    """Strip emojis on Comment1000 (where Douyin 😊 correlates with irony), keep everywhere else."""
    out = [None] * len(rows)
    keep_idx = [i for i, r in enumerate(rows) if r.source != "comment1000"]
    strip_idx = [i for i, r in enumerate(rows) if r.source == "comment1000"]
    if keep_idx:
        p = pack_rows(tok, [rows[i] for i in keep_idx], max_len=max_len, keep_emoji_tokens=True, cldr_emoji=cldr_emoji)
        for idx, item in zip(keep_idx, p):
            out[idx] = item
    if strip_idx:
        p = pack_rows(tok, [rows[i] for i in strip_idx], max_len=max_len, keep_emoji_tokens=False, cldr_emoji=False)
        for idx, item in zip(strip_idx, p):
            out[idx] = item
    return out


def make_labels_array(rows, *, mask_cmma_sarc_joy: bool = False, split_host_ctx: bool = False):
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
            is_surf = 1 if r.subtype in SURFACE_HOSTILE_SUBTYPES_V11 else 0
            y[i, 6] = is_surf
            if r.hostility >= 0:
                y[i, 8] = 1 if (is_surf == 1 or r.hostility == 1) else 0
        elif r.source in (
            "toxicn_gen", "toxicn_gen_ctx", "toxicn_gen_homo",
            "cold_offense", "cold_ctx_offense", "cold_homo_offense", "cold_glyph_offense",
            "swsr_offense", "swsr_ctx_offense", "swsr_homo_offense", "swsr_glyph_offense",
        ):
            # Binary offensive datasets (ToxiCN general_offense / Apache-2.0 COLD / MIT SWSR):
            # supervise ONLY joint Noisy-OR any_host=1 so explicit vs implicit orthogonality stays strictly clean!
            y[i, 8] = 1
        elif r.source in (
            "cmma_benign_ctx",
            "cold_benign", "cold_ctx_benign", "cold_homo_benign", "cold_glyph_benign",
            "swsr_benign", "swsr_ctx_benign", "swsr_homo_benign", "swsr_glyph_benign",
        ):
            # Verified natural benign negatives (both standalone and real/paired context)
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
                    is_surf = 1 if r.subtype in SURFACE_HOSTILE_SUBTYPES_V11 else 0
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


def _load_cold_splits(data_root: Path, forbidden: set, *, clean_cold: bool = False):
    """Load Apache-2.0 Tsinghua COLD (`train.csv` -> train; `dev.csv` -> 50/50 select & cal).
    When `clean_cold=True`, loads Stage-0 Confident-Learning denoised `train_clean.csv` / `dev_clean.csv`
    if present (never touches `test.csv`). Strictly deduplicates against `forbidden`."""
    cold_dir = data_root / "cold" / "COLDataset"
    out = {"train": [], "select": [], "cal": []}
    skipped = 0
    seen_tr = set()
    tr_path = (cold_dir / "train_clean.csv") if (clean_cold and (cold_dir / "train_clean.csv").exists()) else (cold_dir / "train.csv")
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
    dv_path = (cold_dir / "dev_clean.csv") if (clean_cold and (cold_dir / "dev_clean.csv").exists()) else (cold_dir / "dev.csv")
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
    tag = "Apache-2.0 COLD CLEAN" if tr_path.name == "train_clean.csv" else "Apache-2.0 COLD"
    print(
        f"  [{tag}] ({tr_path.name}/{dv_path.name}) train={len(out['train'])} select={len(out['select'])} "
        f"cal={len(out['cal'])} (dedup/filtered={skipped})",
        flush=True,
    )
    return out


def _load_swsr_splits(data_root: Path, forbidden: set):
    """Load MIT-licensed SWSR Weibo comments joined with parent Weibo posts (`SexWeibo.csv`),
    split strictly thread-disjoint by `weibo_id` (80% train / 10% select / 10% cal)."""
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

    out = {"train": [], "train_ctx": [], "select": [], "select_ctx": [], "cal": [], "cal_ctx": []}
    cm_path = swsr_dir / "SexComment.csv"
    if not cm_path.exists():
        return out
    seen = set()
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
            b = digest(wid) % 10
            bucket = "cal" if b == 0 else ("select" if b == 1 else "train")

            sa_row = Row(
                previous="",
                reply=txt,
                emotion=-1,
                sarcasm=-1,
                hostility=-1 if is_off else 0,
                source="swsr_offense" if is_off else "swsr_benign",
                group=f"swsr_{wid}_{i}",
                uid=f"swsr_sa_{i}",
                subtype=f"swsr_{cat}" if is_off else "benign",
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
                    uid=f"swsr_ctx_{i}",
                    subtype=f"swsr_{cat}" if is_off else "benign",
                    earlier=(),
                )
                out[f"{bucket}_ctx"].append(ctx_row)
    print(
        f"  [MIT SWSR] train={len(out['train'])}/{len(out['train_ctx'])}ctx "
        f"select={len(out['select'])}/{len(out['select_ctx'])}ctx "
        f"cal={len(out['cal'])}/{len(out['cal_ctx'])}ctx",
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
        out.append(
            Row(
                previous=post,
                reply=r.reply,
                emotion=-1,
                sarcasm=-1,
                hostility=-1 if is_off else 0,
                source="cold_ctx_offense" if is_off else "cold_ctx_benign",
                group=f"{tag}_c_{i}",
                uid=f"{tag}_c_{i}",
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
                out.append(
                    Row(
                        previous=post,
                        reply=short_cands[pi],
                        emotion=-1,
                        sarcasm=-1,
                        hostility=0,
                        source="cold_ctx_benign",
                        group=f"{tag}_sb_{j}",
                        uid=f"{tag}_sb_{j}",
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
):
    """Precompute ensembled soft teacher logits across all_train once (zero teacher VRAM during training).
    When `clean_reply_map` is provided, homophone-perturbed rows are scored by teachers on their
    pristine clean parent utterance (Clean-to-Cloaked Cross-View Knowledge Distillation).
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
        print(f"  [KD] Clean-to-Cloaked Cross-View KD active on {n_mapped}/{n} homophone rows", flush=True)

    acc_emo = np.zeros((n, 7), dtype=np.float64)
    acc_sarc = np.zeros((n, 3), dtype=np.float64)
    acc_host = np.zeros((n, 3), dtype=np.float64)
    acc_surf = np.zeros((n,), dtype=np.float64)
    k = len(teacher_paths)
    if teacher_weights and len(teacher_weights) == k:
        ws = np.asarray(teacher_weights, dtype=np.float64)
        ws = ws / ws.sum()
    else:
        ws = np.full((k,), 1.0 / k, dtype=np.float64)
    for ti, tp in enumerate(teacher_paths):
        t0 = time.monotonic()
        print(f"  [KD] Precomputing teacher {ti + 1}/{k} (w={ws[ti]:.3f}): {tp} ...", flush=True)
        pred = GeminiPredictor(str(tp), device=device)
        t_packed = pack_rows_mixed_emoji(
            pred.tok,
            teacher_rows,
            max_len=int(pred.meta.get("max_length", MAX_LEN)),
            cldr_emoji=pred.cldr_emoji,
        )
        el, sl, hl, fl = eval_logits(pred.net, t_packed, pred.device, batch_size=batch_size)
        if sl.shape[1] != 3 or hl.shape[1] != 3 or fl is None:
            raise ValueError(f"Teacher {tp} must have 3 sarcasm heads, 3 hostility heads, and surface head (fv>=5)")
        acc_emo += ws[ti] * el
        acc_sarc += ws[ti] * sl
        acc_host += ws[ti] * hl
        acc_surf += ws[ti] * fl
        del pred, t_packed
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  [KD] Teacher {ti + 1}/{k} done in {time.monotonic() - t0:.1f}s", flush=True)

    valid = np.ones((n,), dtype=np.bool_)
    if exclude_prefixes:
        ex_tuple = tuple(exclude_prefixes)
        for i, r in enumerate(all_train):
            if r.group.startswith(ex_tuple):
                valid[i] = False
        print(f"  [KD] Excluded {int((~valid).sum())}/{n} rows matching prefixes {ex_tuple}", flush=True)

    return {
        "emo": acc_emo.astype(np.float16),
        "sarc": acc_sarc.astype(np.float16),
        "host": acc_host.astype(np.float16),
        "surf": acc_surf.astype(np.float16),
        "valid": valid,
    }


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
    no_nc_corpora: bool = False,
    no_cold: bool = False,
    clean_cold: bool = False,
    glyph_aug: bool = False,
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

    if use_synth_v11:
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
    if not no_nc_corpora:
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

    leaks = [r.reply for r in contrastive if norm(r.reply) in test_replies]
    if leaks:
        raise ValueError(f"Contrastive leakage detected against natural test splits: {leaks[:3]}")

    aug_rng = np.random.default_rng(seed + 606)

    if no_nc_corpora:
        print(
            f"  [COMMERCIAL-CLEAN MODE] Excluding CC BY-NC corpora (ToxiCN / CMMA / Comment1000)! "
            f"(no_cold={no_cold}, clean_cold={clean_cold})",
            flush=True,
        )
        cold_sp = {"train": [], "select": [], "cal": []} if no_cold else _load_cold_splits(data_root, forbidden_eval, clean_cold=clean_cold)
        swsr_sp = _load_swsr_splits(data_root, forbidden_eval)
        out = {
            "train": {
                "nlpcc": wb["train"],
                "swsr": swsr_sp["train"],
                "swsr_ctx": swsr_sp["train_ctx"],
                "ccac": ccac_train,
                "tosarcasm": ts_train,
                "ciron": ci_train,
                "contrastive": contrastive,
            },
            "select": {
                "nlpcc": wb["dev"],
                "swsr": swsr_sp["select"],
                "swsr_ctx": swsr_sp["select_ctx"],
                "ccac": ccac_select,
                "tosarcasm": ts_dev,
                "ciron": ci_dev,
            },
            "cal": {
                "nlpcc": wb["dev"],
                "swsr": swsr_sp["cal"],
                "swsr_ctx": swsr_sp["cal_ctx"],
                "ccac": ccac_cal,
                "tosarcasm": ts_dev,
                "ciron": ci_dev,
            },
        }
        if cold_sp["train"]:
            out["train"]["cold"] = cold_sp["train"]
        if cold_sp["select"]:
            out["select"]["cold"] = cold_sp["select"]
        if cold_sp["cal"]:
            out["cal"]["cold"] = cold_sp["cal"]
        if with_event:
            ev_tr, ev_cal = build_event_rows(include_v6=True)
            if use_synth_v11:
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
                    tag="v11ctx_tr",
                    max_cold=4500 if clean_cold else 7500,
                    max_short_benign=1600 if clean_cold else 1400,
                )
            else:
                # Stage-0 clean anchor still gets short benign anti-bleeding rows under heated posts!
                out["train"]["cold_ctx"] = _build_cold_ctx_invariance_rows(
                    [],
                    train_ctx_src + swsr_sp["train"],
                    wb["train"],
                    aug_rng,
                    tag="v11ctx_tr",
                    max_cold=0,
                    max_short_benign=1600,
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

        if homophone_aug or glyph_aug:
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
        k_pos = min(5200 if clean_cold else 7500, len(c_off))
        k_neg = min(6000 if clean_cold else 7500, len(c_ben))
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
        }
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
    no_nc_corpora = bool(getattr(args, "no_nc_corpora", False))
    no_cold = bool(getattr(args, "no_cold", False))
    clean_cold = bool(getattr(args, "clean_cold", False))
    use_glyph_aug = bool(getattr(args, "glyph_aug", False)) or (feature_version >= 12)
    clean_view_kd = bool(getattr(args, "clean_view_kd", False)) or use_synth_v10 or use_synth_v11
    use_cldr_emoji = bool(getattr(args, "cldr_emoji", False))
    use_ctx_invariance = bool(getattr(args, "ctx_invariance", False))
    use_homophone_aug = bool(getattr(args, "homophone_aug", False))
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
        f"feat_v={feature_version}, max_len={max_len}, synth_v10={use_synth_v10}, synth_v11={use_synth_v11}, "
        f"no_nc={no_nc_corpora}, no_cold={no_cold}, clean_cold={clean_cold}, glyph_aug={use_glyph_aug}, clean_view_kd={clean_view_kd}, social_boost={use_social_boost}, "
        f"cldr_emoji={use_cldr_emoji}, ctx_inv={use_ctx_invariance}, homo_aug={use_homophone_aug}, llrd={llrd}, py_aux={py_aux_weight}, "
        f"teachers={len(teachers)} (w={teacher_weights or 'uniform'}, kd_a={kd_alpha}, T={kd_temp}), "
        f"with_event={with_event}, ev_rep={event_repeats}, bce_smooth={bce_smooth}, "
        f"out={out_dir}, epochs={args.epochs}, lr={args.lr}",
        flush=True,
    )

    base_dir = Path(args.base)
    if init_from:
        init_dir = Path(init_from)
        init_meta = json.loads((init_dir / "metadata.json").read_text(encoding="utf-8"))
        src_fv = int(init_meta.get("feature_version", 1))
        feature_version = max(feature_version, src_fv)
        tok = BertTokenizerFast.from_pretrained(str(init_dir))
        if feature_version >= 3 and MODE_EVENT_TOKEN not in tok.get_vocab():
            tok.add_special_tokens({"additional_special_tokens": [MODE_EVENT_TOKEN]})
        cfg = BertConfig.from_json_file(str(init_dir / "config.json"))
        cfg.vocab_size = len(tok)
        if device == "mps":
            cfg._attn_implementation = "eager"
        net = GeminiToneNet(
            cfg,
            head_dim=args.head_dim,
            dropout=args.dropout,
            feature_version=feature_version,
            ortho_drop_p=ortho_drop,
        )
        load_warm_weights(net, load_file(str(init_dir / "model.safetensors")), tok)
        print(f"  Warm-started weights from {init_dir} (src_fv={src_fv} -> feat_v={feature_version})", flush=True)
    else:
        tok = BertTokenizerFast.from_pretrained(str(base_dir))
        sp_toks = SPECIAL_TOKENS_V3 if feature_version >= 3 else SPECIAL_EMOJI_TOKENS
        tok.add_special_tokens({"additional_special_tokens": sp_toks})
        cfg = BertConfig.from_json_file(str(base_dir / "config.json"))
        cfg.vocab_size = len(tok)
        if device == "mps":
            cfg._attn_implementation = "eager"

        net = GeminiToneNet(
            cfg,
            head_dim=args.head_dim,
            dropout=args.dropout,
            feature_version=feature_version,
            ortho_drop_p=ortho_drop,
        )
        pretrained = BertModel.from_pretrained(str(base_dir), add_pooling_layer=False)
        pretrained.resize_token_embeddings(len(tok))
        net.bert.load_state_dict(pretrained.state_dict(), strict=True)
        del pretrained
        init_special_emoji_embeddings(net, tok)
    if net.has_phonetic:
        i_t, f_t, t_t = build_vocab_phonetic_tables(tok, Path("data/pinyin.txt"))
        net.set_phonetic_tables(i_t, f_t, t_t)
        n_mapped = int(np.sum((i_t > 0) | (f_t > 0)))
        print(f"  Initialized neural phonetic embedding lookup: {n_mapped}/{len(tok)} vocab tokens mapped", flush=True)
    if net.has_glyph:
        c1_t, c2_t, c3_t, st_t = build_vocab_glyph_tables(tok, Path("data/ids.txt"))
        net.set_glyph_tables(c1_t, c2_t, c3_t, st_t)
        n_gm = int(np.sum(c1_t > 0))
        print(f"  Initialized Public-Domain IDS glyph component lookup: {n_gm}/{len(tok)} vocab tokens mapped", flush=True)
    net.to(device)

    homo_tbl_gpu, homo_cnt_gpu = None, None
    if homo_consist > 0.0 or online_homo_p > 0.0:
        ht_np, hc_np = build_gpu_homophone_table(tok, Path("data/pinyin.txt"), Path("data/raw"), max_cands=16)
        homo_tbl_gpu = torch.as_tensor(ht_np, dtype=torch.long, device=device)
        homo_cnt_gpu = torch.as_tensor(hc_np, dtype=torch.long, device=device)
        print(
            f"  GPU homophone table ready (consist={homo_consist}, online_p={online_homo_p}): "
            f"{int((hc_np > 0).sum())} common Hanzi tokens with same-(init,final) peers",
            flush=True,
        )

    split_host_ctx = net.num_host_heads >= 3
    ctx_h_idx = 1 if split_host_ctx else 0
    ev_h_idx = 2 if split_host_ctx else 1
    ctx_y_col = 7 if split_host_ctx else 4
    ev_tok_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN) if MODE_EVENT_TOKEN in tok.get_vocab() else -1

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
        no_nc_corpora=no_nc_corpora,
        no_cold=no_cold,
        clean_cold=clean_cold,
        glyph_aug=use_glyph_aug,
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

    kd_targets = None
    if teachers and kd_alpha > 0.0:
        kd_targets = _precompute_teacher_logits(
            teachers,
            all_train,
            device=device,
            exclude_prefixes=kd_exclude_prefixes,
            batch_size=max(64, args.batch_size),
            teacher_weights=teacher_weights or None,
            clean_reply_map=corpora.get("clean_reply_map") if clean_view_kd else None,
        )

    print(f"Tokenizing training & validation pools (max_len={max_len})...", flush=True)
    train_packed = pack_rows_mixed_emoji(tok, all_train, max_len=max_len, cldr_emoji=use_cldr_emoji)
    train_y = make_labels_array(all_train, mask_cmma_sarc_joy=True, split_host_ctx=split_host_ctx)
    train_is_cold = np.array([r.source.startswith("cold_") for r in all_train], dtype=np.bool_)

    sel_packed = {}
    sel_y = {}
    for name, rs in corpora["select"].items():
        sel_packed[name] = pack_rows(
            tok,
            rs,
            max_len=max_len,
            keep_emoji_tokens=(name != "comment1000"),
            cldr_emoji=(use_cldr_emoji and name != "comment1000"),
        )
        sel_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=split_host_ctx)

    # Emotion class weights computed on sampled pool frequencies
    rng = np.random.default_rng(args.seed)
    warm_boost = bool(init_from)
    sample_idx0 = sample_epoch_indices(
        train_pools,
        offsets,
        rng,
        args.contrastive_repeats,
        warm_boost_new=warm_boost,
        event_repeats=event_repeats,
        clean_cold=clean_cold,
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
        elif pname.startswith(("py_", "glyph_")):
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

    steps_per_epoch = int(math.ceil(len(sample_idx0) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    warm_steps = max(1, int(total_steps * 0.08))
    print(f"Steps/epoch ~{steps_per_epoch}, total steps ~{total_steps}, warmup={warm_steps}", flush=True)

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
        if torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
            print(f"Using CUDA bfloat16 autocast + TF32 ({torch.cuda.get_device_name(0)})", flush=True)
        else:
            use_amp = True
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
            print(f"Using CUDA float16 autocast + GradScaler ({torch.cuda.get_device_name(0)})", flush=True)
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
        if net.has_ctx_film:
            metrics["film_g_norm"] = round(float(net.ctx_film_gamma.weight.norm().item()), 4)
            metrics["film_b_norm"] = round(float(net.ctx_film_beta.weight.norm().item()), 4)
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

    def _run_validation(eval_ep_label, avg_loss):
        _eval_and_maybe_save(eval_ep_label, avg_loss, tag="live")
        if ema_state is not None:
            live_backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(live_backup[k].dtype) for k, v in ema_state.items()}, strict=True)
            _eval_and_maybe_save(f"{eval_ep_label}_ema", avg_loss, tag="ema")
            net.load_state_dict(live_backup, strict=True)
        net.train()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.monotonic()
        net.train()
        ep_indices = sample_epoch_indices(
            train_pools,
            offsets,
            rng,
            args.contrastive_repeats,
            warm_boost_new=warm_boost,
            event_repeats=event_repeats,
            clean_cold=clean_cold,
        )
        order = rng.permutation(ep_indices)
        batches = buckets(train_packed, order, args.batch_size, shuffle=True, rng=rng)
        running = 0.0
        for bi, idx in enumerate(batches):
            step += 1
            if step <= warm_steps:
                factor = step / warm_steps
            else:
                prog = (step - warm_steps) / max(1, total_steps - warm_steps)
                factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g in opt.param_groups:
                g["lr"] = args.lr * g["lr_mult"] * factor

            bt = collate_packed([train_packed[i] for i in idx], device)
            ty = torch.from_numpy(train_y[idx]).to(device)
            is_cold_b = torch.from_numpy(train_is_cold[idx]).to(device)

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

            opt.zero_grad(set_to_none=True)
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

            # 2. Masked standalone sarcasm loss (logit 0)
            sa_mask = ty[:, 1] >= 0
            if sa_mask.any():
                sa_loss = F.binary_cross_entropy_with_logits(
                    sl[sa_mask, 0], _smooth_bin(ty[sa_mask, 1].float()), pos_weight=pos_sa
                )
                loss = loss + (1.15 if use_social_boost else 1.0) * sa_loss

            # 3. Masked contextual sarcasm loss (logit 1)
            ctx_mask = ty[:, 2] >= 0
            if ctx_mask.any():
                ctx_loss = F.binary_cross_entropy_with_logits(
                    sl[ctx_mask, 1], _smooth_bin(ty[ctx_mask, 2].float()), pos_weight=pos_ctx
                )
                loss = loss + (1.10 if use_social_boost else 1.0) * ctx_loss

            # 3b. Masked event sarcasm loss (logit 2 in v3+)
            if net.num_sarc_heads >= 3:
                ev_sa_mask = ty[:, 3] >= 0
                if ev_sa_mask.any():
                    ev_sa_loss = F.binary_cross_entropy_with_logits(
                        sl[ev_sa_mask, 2], _smooth_bin(ty[ev_sa_mask, 3].float()), pos_weight=pos_ctx
                    )
                    loss = loss + (1.30 if use_social_boost else 1.2) * ev_sa_loss

            # 4. Masked standalone/general hostility loss (logit 0)
            hl_2d = hl.unsqueeze(-1) if hl.ndim == 1 else hl
            ho_mask = ty[:, 4] >= 0
            if ho_mask.any():
                ho_loss = F.binary_cross_entropy_with_logits(
                    hl_2d[ho_mask, 0], _smooth_bin(ty[ho_mask, 4].float()), pos_weight=pos_host
                )
                loss = loss + 1.2 * ho_loss

            # 4a. Dedicated contextual (social/dialogue) hostility loss (logit 1 in v5+)
            if split_host_ctx:
                ho_ctx_mask = ty[:, 7] >= 0
                if ho_ctx_mask.any():
                    ho_ctx_loss = F.binary_cross_entropy_with_logits(
                        hl_2d[ho_ctx_mask, 1], _smooth_bin(ty[ho_ctx_mask, 7].float()), pos_weight=pos_host_ctx
                    )
                    loss = loss + 1.5 * ho_ctx_loss

            # 4b. Masked event hostility loss (logit 2 in v5+, logit 1 in v3-v4)
            if net.num_host_heads >= 2:
                ev_ho_mask = ty[:, 5] >= 0
                if ev_ho_mask.any():
                    ev_ho_loss = F.binary_cross_entropy_with_logits(
                        hl_2d[ev_ho_mask, ev_h_idx], _smooth_bin(ty[ev_ho_mask, 5].float()), pos_weight=pos_ctx
                    )
                    loss = loss + (1.65 if use_social_boost else 1.5) * ev_ho_loss

            # 5. Masked surface hostility loss (explicit / overt verbal hostility in v4+)
            if net.has_surface_head and fl is not None:
                sf_mask = ty[:, 6] >= 0
                if sf_mask.any():
                    sf_loss = F.binary_cross_entropy_with_logits(
                        fl[sf_mask], _smooth_bin(ty[sf_mask, 6].float()), pos_weight=pos_surf
                    )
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
                    neg_log_1m_p = F.softplus(fl[any_mask]) + F.softplus(h_for_any[any_mask])
                    y_a = ty[any_mask, 8].float()
                    loss_pos = -torch.log((-torch.expm1(-neg_log_1m_p.clamp(min=1e-5))).clamp(min=1e-6))
                    loss_neg = neg_log_1m_p
                    any_pos_w = 1.35 if no_nc_corpora else 1.4
                    if clean_cold:
                        cold_a = is_cold_b[any_mask]
                        y_soft = torch.where(cold_a, y_a * 0.88 + 0.06, y_a)
                        row_w = torch.where(cold_a, torch.full_like(y_a, 0.68), torch.full_like(y_a, 1.15))
                        per_row = y_soft * (any_pos_w * loss_pos) + (1.0 - y_soft) * loss_neg
                        any_loss = (row_w * per_row).sum() / row_w.sum().clamp(min=1e-6)
                    else:
                        any_loss = torch.where(y_a > 0.5, any_pos_w * loss_pos, loss_neg).mean()
                    loss = loss + (1.15 if no_nc_corpora else 0.55) * any_loss

            # 6b. Auxiliary pure-phonetic (+ IDS glyph in fv>=12) supervision: forces parallel sequence encoder
            #     to learn Mandarin toxicity purely from pronunciation + visual components
            if net.has_dual_phonetic and py_aux_weight > 0.0 and py_fl is not None and py_hl is not None:
                py_ok = has_py_r > 0.5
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
                # Differentiable Noisy-OR aux supervision so COLD/SWSR/glyph/homophone positives train Phonetic+Glyph CNN!
                py_any_m = (ty[:, 8] >= 0) & py_ok
                if py_any_m.any():
                    hc_pb = bt[3].squeeze(-1) > 0.5
                    py_h_sel = torch.where(hc_pb, py_hl[:, ctx_h_idx], py_hl[:, 0])
                    py_nl = F.softplus(py_fl[py_any_m]) + F.softplus(py_h_sel[py_any_m])
                    y_pa = ty[py_any_m, 8].float()
                    py_lp = -torch.log((-torch.expm1(-py_nl.clamp(min=1e-5))).clamp(min=1e-6))
                    if clean_cold:
                        cold_pa = is_cold_b[py_any_m]
                        y_ps = torch.where(cold_pa, y_pa * 0.88 + 0.06, y_pa)
                        rw_pa = torch.where(cold_pa, torch.full_like(y_pa, 0.68), torch.full_like(y_pa, 1.15))
                        pr_pa = y_ps * (1.3 * py_lp) + (1.0 - y_ps) * py_nl
                        py_any_loss = (rw_pa * pr_pa).sum() / rw_pa.sum().clamp(min=1e-6)
                    else:
                        py_any_loss = torch.where(y_pa > 0.5, 1.3 * py_lp, py_nl).mean()
                    py_loss = py_loss + (0.95 if no_nc_corpora else 0.40) * py_any_loss
                loss = loss + py_aux_weight * py_loss

            # 6c. Multi-Teacher Knowledge Distillation (transfers dual-teacher soft targets into
            #     flagship/lite/tiny students across both labeled and cross-corpus unlabeled heads)
            if kd_targets is not None and kd_alpha > 0.0:
                t_valid = torch.from_numpy(kd_targets["valid"][idx]).to(device)
                if t_valid.any():
                    T = kd_temp
                    T2 = T * T
                    t_el = torch.from_numpy(kd_targets["emo"][idx]).to(device=device, dtype=torch.float32)
                    t_sl = torch.from_numpy(kd_targets["sarc"][idx]).to(device=device, dtype=torch.float32)
                    t_hl = torch.from_numpy(kd_targets["host"][idx]).to(device=device, dtype=torch.float32)
                    t_fl = torch.from_numpy(kd_targets["surf"][idx]).to(device=device, dtype=torch.float32)

                    kd_loss = torch.tensor(0.0, device=device)
                    # Emotion KL (final emo_head + upstream att_emo_head so attitude trunk inherits 24L nuance!)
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

                    # Sarcasm KD across standalone / contextual / event heads (+ light unlabeled sarcasm KD)
                    kd_loss = kd_loss + _bin_kd(sl[:, 0], t_sl[:, 0], sa_mask & t_valid)
                    kd_loss = kd_loss + _bin_kd(sl[:, 1], t_sl[:, 1], ctx_mask & t_valid)
                    if net.num_sarc_heads >= 3:
                        kd_loss = kd_loss + _bin_kd(sl[:, 2], t_sl[:, 2], (ty[:, 3] >= 0) & t_valid)
                    if kd_unlabeled_weight > 0.0 and (use_synth_v10 or use_synth_v11):
                        hc_b_s = bt[3].squeeze(-1) > 0.5
                        is_ev_b_s = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_b_s)
                        u_sa_s = (~hc_b_s) & (~is_ev_b_s) & (~sa_mask) & t_valid
                        kd_loss = kd_loss + (0.5 * kd_unlabeled_weight) * _bin_kd(sl[:, 0], t_sl[:, 0], u_sa_s)
                        u_ctx_s = hc_b_s & (~is_ev_b_s) & (~ctx_mask) & t_valid
                        kd_loss = kd_loss + (0.5 * kd_unlabeled_weight) * _bin_kd(sl[:, 1], t_sl[:, 1], u_ctx_s)

                    # Hostility KD across standalone / contextual / event heads
                    kd_loss = kd_loss + 1.2 * _bin_kd(hl_2d[:, 0], t_hl[:, 0], ho_mask & t_valid)
                    if split_host_ctx:
                        kd_loss = kd_loss + 1.4 * _bin_kd(hl_2d[:, 1], t_hl[:, 1], (ty[:, 7] >= 0) & t_valid)
                    if net.num_host_heads >= 2:
                        kd_loss = kd_loss + 1.3 * _bin_kd(hl_2d[:, ev_h_idx], t_hl[:, 2], (ty[:, 5] >= 0) & t_valid)

                    # Surface hostility KD (labeled + cross-corpus unlabeled natural rows)
                    if net.has_surface_head and fl is not None:
                        sf_kd_l = (ty[:, 6] >= 0) & t_valid
                        kd_loss = kd_loss + 1.3 * _bin_kd(fl, t_fl, sf_kd_l)
                        if kd_unlabeled_weight > 0.0:
                            sf_kd_u = (ty[:, 6] < 0) & t_valid
                            kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(fl, t_fl, sf_kd_u)
                            # Also transfer standalone/contextual hostility priors onto NLPCC/CCAC/CMMA
                            hc_b2 = bt[3].squeeze(-1) > 0.5
                            is_ev_b2 = (bt[0] == ev_tok_id).any(dim=1) if ev_tok_id >= 0 else torch.zeros_like(hc_b2)
                            u_sa_h = (~hc_b2) & (~is_ev_b2) & (ty[:, 4] < 0) & t_valid
                            kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(hl_2d[:, 0], t_hl[:, 0], u_sa_h)
                            if split_host_ctx:
                                u_ctx_h = hc_b2 & (~is_ev_b2) & (ty[:, 7] < 0) & t_valid
                                kd_loss = kd_loss + kd_unlabeled_weight * _bin_kd(hl_2d[:, 1], t_hl[:, 1], u_ctx_h)

                    loss = loss + kd_alpha * kd_loss

            # 7. GPU-native paired Clean <-> Homophone consistency distillation (25% of batches post-warmup)
            if homo_consist > 0.0 and homo_tbl_gpu is not None and step > min(200, warm_steps) and (bi % 4 == 0):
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

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            _update_ema()
            running += loss.item()

            if (bi + 1) % 200 == 0 or (bi + 1) == len(batches):
                print(
                    f"  ep {ep}/{args.epochs} batch {bi + 1}/{len(batches)} "
                    f"loss={running / (bi + 1):.3f} elapsed={time.monotonic() - ep_t0:.1f}s",
                    flush=True,
                )
            if eval_half_epoch and (bi + 1) == (len(batches) // 2) and ep >= 1:
                _run_validation(ep - 0.5, running / (bi + 1))

        # Evaluate on all held-out natural selection splits
        _run_validation(ep, running / len(batches))

    # =========================================================================
    # POST-HOC CALIBRATION ON HELD-OUT NATURAL CALIBRATION SPLITS
    # =========================================================================
    print(f"\nLoading best epoch {best_epoch} (score={best_score:.4f}) for held-out calibration...", flush=True)
    net.load_state_dict(load_file(str(out_dir / "model.safetensors")), strict=True)
    net.to(device).eval()

    cal_pools = corpora["cal"]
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
    cal_y = {k: make_labels_array(rs, split_host_ctx=split_host_ctx) for k, rs in cal_pools.items()}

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

    if "toxicn" in cal_packed and "toxicn" in sel_packed:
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

    # 6b. Dedicated contextual (has_ctx=1) hostility & surface calibration for social / dialogue
    if "toxicn_ctx" in cal_packed and "toxicn_ctx" in sel_packed:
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
    if "event" in cal_packed and net.num_sarc_heads >= 3 and net.num_host_heads >= 2:
        _, sl_evc, hl_evc, fl_evc = eval_logits(net, cal_packed["event"], device)
        m_evs = cal_y["event"][:, 3] >= 0
        m_evh = cal_y["event"][:, 5] >= 0
        platt_ev_sarc = fit_platt(sl_evc[m_evs, 2], cal_y["event"][m_evs, 3])
        p_evs = expit(platt_ev_sarc[0] * sl_evc[m_evs, 2] + platt_ev_sarc[1])
        ev_s_bal = max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.08, min_floor=0.35)
        ev_s_con = max(ev_s_bal + 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.04, min_floor=0.55))
        ev_s_sen = min(ev_s_bal - 0.10, max_margin_threshold(p_evs, cal_y["event"][m_evs, 3], 0.16, min_floor=0.20))
        th_ev_sarc = {
            "conservative": float(np.clip(ev_s_con, 0.25, 0.90)),
            "balanced": float(ev_s_bal),
            "sensitive": float(np.clip(ev_s_sen, 0.10, ev_s_bal)),
        }
        platt_ev_host = fit_platt(hl_evc[m_evh, ev_h_idx], cal_y["event"][m_evh, 5])
        p_evh = expit(platt_ev_host[0] * hl_evc[m_evh, ev_h_idx] + platt_ev_host[1])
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
            ev_f_bal = max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.05, min_floor=0.40)
            ev_f_con = max(ev_f_bal + 0.10, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.02, min_floor=0.60))
            ev_f_sen = min(ev_f_bal - 0.15, max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.12, min_floor=0.22))
            th_ev_surf = {
                "conservative": float(np.clip(ev_f_con, 0.25, 0.92)),
                "balanced": float(ev_f_bal),
                "sensitive": float(np.clip(ev_f_sen, 0.10, ev_f_bal)),
            }

    # Save tokenizer, config, metadata, and ensure transformers 4.x & 5.x cross-version tokenizer compat
    tok.save_pretrained(str(out_dir))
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
        "no_nc_corpora": no_nc_corpora,
        "no_cold": no_cold,
        "clean_cold": clean_cold,
        "has_phonetic": net.has_phonetic,
        "has_glyph": net.has_glyph,
        "glyph_aug": use_glyph_aug,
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
    p.add_argument("--no-nc-corpora", action="store_true")
    p.add_argument("--glyph-aug", action="store_true")
    p.add_argument("--clean-view-kd", action="store_true")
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
