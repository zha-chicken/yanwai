#!/usr/bin/env python3
"""Track 2 Trainer: Yanwai v14 Layer-0 Early-Fusion Phonetic+IDS+ASCII + Clean<->Cloak Hidden Alignment
+ Cross-Family LLM->Edge KD + Semi-Supervised Unlabeled Dialogue Distillation (MIT LCCC).

Works with BERT/LERT/rbt6/minirbt-h288 AND modern Apache-2.0/MIT encoders
(Erlangshen-DeBERTa-v2-320M-Chinese, gte-multilingual-base, bge-reranker-v2-m3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

from scripts.v12_arch.losses_kd_v13 import ctx_flip_margin_loss, multiteacher_kd_v13_loss, rdrop_multitask_loss, surf_ctx_invariance_loss, unstarved_noisy_or_loss
from scripts.v13_frontier.common_v13 import (
    build_v13_training_signals,
    calibrate_v13_model,
    compute_cloak_alignment_loss,
    compute_pos_weights,
    compute_v13_supervised_loss,
    evaluate_val_composite,
    load_extra_synth_jsonl,
)
from scripts.v13_frontier.early_fusion_model import (
    EarlyFusionToneNet,
    _backbone_accepts_token_type_ids,
    collate_v14_packed,
    pack_v14_inputs,
    pack_v14_rows,
)
from zhtone.data import LABELS, Row
from zhtone.gemini_train import (
    _precompute_teacher_logits,
    buckets,
    load_all_corpora,
    make_labels_array,
    sample_epoch_indices,
)


class FullEMA:
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def apply(self, model: nn.Module):
        self.backup = {}
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].to(device=p.device, dtype=p.dtype))

    def restore(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}


@torch.inference_mode()
def eval_v14_logits(net: EarlyFusionToneNet, packed, pad_id: int, device, batch_size: int = 64):
    was_training = net.training
    net.eval()
    n = len(packed)
    el_all = np.empty((n, len(LABELS)), dtype=np.float32)
    sl_all = np.empty((n, 3), dtype=np.float32)
    hl_all = np.empty((n, 3), dtype=np.float32)
    fl_all = np.empty((n,), dtype=np.float32)
    order = np.argsort([len(x[0]) for x in packed])
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        bt = collate_v14_packed([packed[i] for i in idx], pad_id, device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                el, sl, hl, fl = net(*bt, return_aux=False)
        else:
            el, sl, hl, fl = net(*bt, return_aux=False)
        el_all[idx] = el.float().cpu().numpy()
        sl_all[idx] = sl.float().cpu().numpy()
        hl_all[idx] = hl.float().cpu().numpy()
        fl_all[idx] = fl.float().cpu().numpy()
    if was_training:
        net.train()
    return el_all, sl_all, hl_all, fl_all


def _compute_base_rows_sha1(rows, clean_reply_map=None) -> str:
    h = hashlib.sha1()
    for r in rows:
        rep = clean_reply_map.get(r.uid, r.reply) if clean_reply_map else r.reply
        h.update(
            f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
            f"{r.previous}\x1f{rep}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
        )
    return h.hexdigest()


def _load_external_kd_targets(
    npz_paths: list[str],
    expected_n: int,
    expected_sha1: str,
    weights: list[float] | None = None,
    mode: str = "logit_zscore",
    use_agree_gate: bool = True,
    collect_hints: bool = True,
) -> dict[str, np.ndarray]:
    """Load 1 pre-fused .npz or fuse multiple heterogeneous teacher .npz caches with strict SHA1 verification."""
    paths = [Path(p) for p in npz_paths]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"External KD cache not found: {p}")

    if len(paths) == 1:
        with np.load(str(paths[0]), allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        n = int(d["surf"].shape[0])
        if n != expected_n:
            raise ValueError(f"External KD row mismatch in {paths[0]}: {n} != {expected_n}")
        if "rows_sha1" in d:
            s = str(d["rows_sha1"].item())
            if s and not (s == expected_sha1 or expected_sha1.startswith(s) or s.startswith(expected_sha1)):
                raise ValueError(f"External KD rows_sha1 mismatch in {paths[0]}: {s} != {expected_sha1}")
        out = {
            "valid": d["valid"].astype(np.bool_) if "valid" in d else np.ones((n,), dtype=np.bool_),
            "emo": d["emo"].astype(np.float16),
            "sarc": d["sarc"].astype(np.float16),
            "host": d["host"].astype(np.float16),
            "surf": d["surf"].astype(np.float16).reshape(-1),
        }
        if use_agree_gate and "agree_w" in d:
            out["agree_w"] = d["agree_w"].astype(np.float16).reshape(-1)
        if collect_hints and "hint" in d:
            out["hint"] = d["hint"].astype(np.float16)
        print(
            f"  [External KD] Loaded {paths[0].name} (N={n}, agree={'agree_w' in out}, hint={'hint' in out})",
            flush=True,
        )
        return out

    from scripts.v13_frontier.kd_fuse_cache import fuse_teacher_caches

    fused, rep = fuse_teacher_caches(paths, weights=weights or None, mode=mode)
    if int(rep["n_rows"]) != expected_n:
        raise ValueError(f"Fused external KD row mismatch: {rep['n_rows']} != {expected_n}")
    if rep.get("rows_sha1"):
        s = str(rep["rows_sha1"])
        if not (s == expected_sha1 or expected_sha1.startswith(s) or s.startswith(expected_sha1)):
            raise ValueError(f"Fused external KD rows_sha1 mismatch: {s} != {expected_sha1}")
    out = {
        "valid": np.ones((expected_n,), dtype=np.bool_),
        "emo": fused["emo"].astype(np.float16),
        "sarc": fused["sarc"].astype(np.float16),
        "host": fused["host"].astype(np.float16),
        "surf": fused["surf"].astype(np.float16).reshape(-1),
    }
    if use_agree_gate and "agree_w" in fused:
        out["agree_w"] = fused["agree_w"].astype(np.float16).reshape(-1)
    if collect_hints:
        ws = fused["teacher_weights"].astype(np.float64)
        h_acc = None
        h_wsum = 0.0
        for ti, p in enumerate(paths):
            with np.load(str(p), allow_pickle=True) as z:
                if "hint" in z.files:
                    hv = z["hint"].astype(np.float32)
                    hv = hv / np.maximum(np.linalg.norm(hv, axis=-1, keepdims=True), 1e-6)
                    w = float(ws[ti])
                    h_acc = hv * w if h_acc is None else (h_acc + hv * w)
                    h_wsum += w
        if h_acc is not None and h_wsum > 0:
            h_acc = h_acc / np.maximum(np.linalg.norm(h_acc, axis=-1, keepdims=True), 1e-6)
            out["hint"] = h_acc.astype(np.float16)
    print(f"  [External KD Fused] {json.dumps(rep, ensure_ascii=False)} (hint={'hint' in out})", flush=True)
    return out


def _pad_kd_targets(kd_targets: dict[str, np.ndarray], total_n: int) -> dict[str, np.ndarray]:
    cur_n = int(kd_targets["valid"].shape[0])
    if total_n <= cur_n:
        return kd_targets
    pad = total_n - cur_n
    out = {}
    for k, arr in kd_targets.items():
        shape = (pad,) + arr.shape[1:]
        fill = np.zeros(shape, dtype=arr.dtype)
        out[k] = np.concatenate([arr, fill], axis=0)
    return out


def _load_unlabeled_kd_pack(tok, jsonl_path: str, npz_path: str, *, max_len: int, cldr_emoji: bool):
    """Load Track 3B semi-supervised unlabeled social threads + soft teacher targets."""
    z = np.load(npz_path, allow_pickle=True)
    replies, contexts, earlier, domains = [], [], [], []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rep = str(obj.get("reply") or obj.get("text") or "").strip()
            if not rep:
                continue
            prev = str(obj.get("previous") or obj.get("context") or "").strip()
            ear = tuple(str(x).strip() for x in (obj.get("earlier") or []) if str(x).strip())
            dom = str(obj.get("domain") or ("social" if (prev or ear) else "standalone")).lower()
            replies.append(rep)
            contexts.append(prev)
            earlier.append(ear)
            domains.append(dom)
    n = min(len(replies), len(z["surf"]))
    packed = pack_v14_inputs(tok, replies[:n], contexts[:n], earlier[:n], domains=domains[:n], max_len=max_len, cldr_emoji=cldr_emoji)
    targets = {
        "emo": z["emo"][:n].astype(np.float16),
        "sarc": z["sarc"][:n].astype(np.float16),
        "host": z["host"][:n].astype(np.float16),
        "surf": z["surf"][:n].astype(np.float16),
    }
    if "agree_w" in z.files:
        targets["agree_w"] = z["agree_w"][:n].astype(np.float16)
    if "hint" in z.files:
        targets["hint"] = z["hint"][:n].astype(np.float16)
    print(f"  [Track 3B Unlabeled KD] Loaded {n} pseudo-labeled social rows from {jsonl_path} + {npz_path}", flush=True)
    return packed, targets


def parse_args():
    p = argparse.ArgumentParser(description="Train Yanwai v14 Layer-0 Early-Fusion + Clean<->Cloak Alignment")
    p.add_argument("--base", required=True, help="Local HF dir or HF ID (lert-base, minirbt-h288, erlangshen-deberta-320m, etc.)")
    p.add_argument("--out", required=True, help="Output dir under checkpoints_v13_exp/")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--head-dim", type=int, default=384)
    p.add_argument("--side-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--no-early-fusion", action="store_true", help="Ablation flag: disable Layer-0 early fusion")
    p.add_argument("--no-side-skip", action="store_true")
    p.add_argument("--ortho-drop", type=float, default=0.10, help="Layer-0 Hanzi word-embedding dropout forcing phonology/IDS use")
    p.add_argument("--top-k-layers", type=int, default=4)
    p.add_argument("--max-len", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=3.2e-5)
    p.add_argument("--head-lr-mult", type=float, default=5.0)
    p.add_argument("--llrd", type=float, default=0.92)
    p.add_argument("--weight-decay", type=float, default=0.025)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-cap", type=int, default=2000)

    # Commercial-clean data & Track 3 hooks
    p.add_argument("--cold-clean-v2", default="reports/v12_exp/cl_v2_data")
    p.add_argument("--swsr-clean", default="reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv")
    p.add_argument("--extra-synth-jsonl", action="append", default=[])
    p.add_argument("--extra-repeats", type=int, default=4, help="Epoch repeats for Track 3 extra verified JSONL rows (appended after base 120,415 to preserve KD cache SHA1)")
    p.add_argument("--contrastive-repeats", type=int, default=12)
    p.add_argument("--event-repeats", type=int, default=14)
    p.add_argument("--no-cldr-emoji", action="store_true")

    # Losses & Early-Fusion Alignment
    p.add_argument("--focal-gamma", type=float, default=0.5)
    p.add_argument("--surf-route-weight", type=float, default=0.14)
    p.add_argument("--covert-route-weight", type=float, default=0.22)
    p.add_argument("--side-aux-weight", type=float, default=0.30)
    p.add_argument("--cloak-align-weight", type=float, default=0.35, help="Direct Clean<->Cloak hidden cosine + 4-head alignment")
    p.add_argument("--rdrop-weight", type=float, default=0.25)
    p.add_argument("--ctx-flip-margin-weight", type=float, default=0.25)
    p.add_argument("--surf-inv-weight", type=float, default=0.20)
    p.add_argument("--bce-smooth", type=float, default=0.02)

    # Cross-Family Multi-Teacher KD (supports v12 24L teachers AND Track 1 Qwen3-4B via --kd-cache-dir OR --external-kd-npz!)
    p.add_argument("--teachers", nargs="*", default=[])
    p.add_argument("--teacher-weights", nargs="*", type=float, default=[])
    p.add_argument("--external-kd-npz", nargs="*", default=[], help="Precomputed/fused heterogeneous .npz KD caches aligned to base 120,415 rows")
    p.add_argument("--external-kd-weights", nargs="*", type=float, default=[])
    p.add_argument("--external-kd-mode", default="logit_zscore", choices=["logit_zscore", "prob_logit", "raw"])
    p.add_argument("--kd-cache-dir", default="/tmp/kd_cache_v13")
    p.add_argument("--kd-alpha", type=float, default=0.45)
    p.add_argument("--kd-temp", type=float, default=2.5)
    p.add_argument("--kd-temp-bin", type=float, default=1.5)
    p.add_argument("--kd-agree-gate", action="store_true")
    p.add_argument("--hint-kd-weight", type=float, default=0.25)
    p.add_argument("--kd-unlabeled-weight", type=float, default=0.25)

    # Track 3B Semi-Supervised Unlabeled Distillation (e.g. MIT thu-coai/lccc)
    p.add_argument("--unlabeled-kd-jsonl", default="")
    p.add_argument("--unlabeled-kd-npz", default="")
    p.add_argument("--unlabeled-kd-weight", type=float, default=0.35)
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.monotonic()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    cldr_emoji = not args.no_cldr_emoji

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Track 2 Early-Fusion v14 Trainer: base={args.base} early_fusion={not args.no_early_fusion} device={device} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=args.trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token or "[PAD]"
    pad_id = int(tok.pad_token_id)

    cfg = AutoConfig.from_pretrained(args.base, trust_remote_code=args.trust_remote_code)
    if device.type == "mps":
        cfg._attn_implementation = "eager"
    try:
        backbone = AutoModel.from_pretrained(args.base, config=cfg, add_pooling_layer=False, trust_remote_code=args.trust_remote_code)
    except TypeError:
        backbone = AutoModel.from_pretrained(args.base, config=cfg, trust_remote_code=args.trust_remote_code)
    accepts_tt = _backbone_accepts_token_type_ids(backbone)

    net = EarlyFusionToneNet(
        backbone,
        cfg,
        head_dim=args.head_dim,
        side_dim=args.side_dim,
        dropout=args.dropout,
        use_early_fusion=(not args.no_early_fusion),
        use_side_skip=(not args.no_side_skip),
        use_hint=True,
        accepts_token_type_ids=accepts_tt,
        reply_pure_surf=True,
        v14_rev=2,
        ortho_drop_p=args.ortho_drop,
        top_k_layers=args.top_k_layers,
    )
    tbl_stats = net.set_tables_from_tokenizer(tok, Path("data/pinyin.txt"), Path("data/ids.txt"))
    print(f"  [Layer-0 Tables] {tbl_stats} | accepts_token_type_ids={accepts_tt}", flush=True)

    if args.grad_ckpt and hasattr(net.backbone, "gradient_checkpointing_enable"):
        if hasattr(net.backbone, "config"):
            net.backbone.config.use_cache = False
        try:
            net.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            net.backbone.gradient_checkpointing_enable()
        print("  Enabled backbone gradient checkpointing", flush=True)

    net.to(device)
    n_total = sum(p.numel() for p in net.parameters())
    print(f"  Params: {n_total / 1e6:.2f}M", flush=True)

    # Commercial-clean corpora (bit-identical vocab_file & row order to v12!)
    base_vocab_path = None
    for cand_v in (
        Path(args.base) / "vocab.txt",
        Path("data/lert-base/vocab.txt"),
        Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
        Path("data/macbert-base/vocab.txt"),
    ):
        if cand_v.exists() and cand_v.stat().st_size >= 1000:
            base_vocab_path = cand_v
            break
    corpora = load_all_corpora(
        use_synth_v3=True,
        use_synth_v4=True,
        use_synth_v5=True,
        use_synth_v6=True,
        use_synth_v7=True,
        use_synth_v8=True,
        use_synth_v9=True,
        use_synth_v10=True,
        use_synth_v11=True,
        use_synth_v12=True,
        no_nc_corpora=True,
        cold_clean_v2_dir=args.cold_clean_v2,
        swsr_clean_csv=args.swsr_clean,
        glyph_aug=False,
        glyph_aug_v12=True,
        vocab_file=base_vocab_path,
        with_event=True,
        ctx_invariance=True,
        homophone_aug=True,
        social_boost=True,
        phonetic_boost=True,
        seed=args.seed,
    )

    train_pools = corpora["train"]
    all_train: list[Row] = []
    offsets: dict[str, int] = {}
    for name, rs in train_pools.items():
        offsets[name] = len(all_train)
        all_train.extend(rs)
        print(f"  train/{name:16s}: {len(rs):6d} rows", flush=True)
    base_n = len(all_train)
    base_sha1 = _compute_base_rows_sha1(all_train, corpora.get("clean_reply_map"))

    # Cross-family Multi-Teacher KD on EXACT base N=120,415 rows (preserves 100% cache hit even with --extra-synth-jsonl!)
    kd_targets = None
    if args.external_kd_npz and args.kd_alpha > 0.0:
        kd_targets = _load_external_kd_targets(
            args.external_kd_npz,
            expected_n=base_n,
            expected_sha1=base_sha1,
            weights=args.external_kd_weights or None,
            mode=args.external_kd_mode,
            use_agree_gate=args.kd_agree_gate,
            collect_hints=(args.hint_kd_weight > 0.0),
        )
    elif args.teachers and args.kd_alpha > 0.0:
        kd_targets = _precompute_teacher_logits(
            args.teachers,
            all_train,
            device=device,
            batch_size=max(64, args.batch_size),
            teacher_weights=args.teacher_weights or None,
            clean_reply_map=corpora.get("clean_reply_map"),
            kd_agree_gate=args.kd_agree_gate,
            collect_hints=(args.hint_kd_weight > 0.0),
            kd_cache_dir=(args.kd_cache_dir or None),
        )

    # Append Track 3 verified extra counterfactuals AFTER base_n so base KD cache alignment stays bit-exact
    # and verified GT counterfactuals receive 100% crisp GT supervision (kd valid=False).
    extra_idx: list[int] = []
    if args.extra_synth_jsonl:
        extra_con, extra_ev, extra_clean = load_extra_synth_jsonl(args.extra_synth_jsonl)
        extra_all = extra_con + extra_ev
        if extra_all:
            extra_start = len(all_train)
            all_train.extend(extra_all)
            extra_idx = list(range(extra_start, len(all_train)))
        if extra_clean:
            corpora.setdefault("clean_reply_map", {}).update(extra_clean)
        if kd_targets is not None and extra_idx:
            kd_targets = _pad_kd_targets(kd_targets, len(all_train))
        print(
            f"  [Track 3 Extra Synth] +{len(extra_con)} contrastive/social, +{len(extra_ev)} event, "
            f"+{len(extra_clean)} clean_map (appended at idx {base_n}..{len(all_train) - 1}, repeats={args.extra_repeats})",
            flush=True,
        )

    sigs = build_v13_training_signals(all_train, corpora, split_host_ctx=True)
    train_y = sigs["train_y"]
    train_is_cold = sigs["train_is_cold"]
    train_soft_y = sigs["train_soft_y"]
    train_row_w = sigs["train_row_w"]
    train_is_surf = sigs["train_is_surf"]
    train_is_covert = sigs["train_is_covert"]
    ctx_flip_pairs = sigs["ctx_flip_pairs"]
    cloak_idx_to_clean = sigs["cloak_idx_to_clean"]
    train_is_event = np.array([r.source == "event_synth" for r in all_train], dtype=np.bool_)

    print(f"Tokenizing pools (max_len={args.max_len}, cldr={cldr_emoji})...", flush=True)
    train_packed = pack_v14_rows(tok, all_train, max_len=args.max_len, cldr_emoji=cldr_emoji)
    surf_inv_packed: dict[int, tuple] = {}
    if args.surf_inv_weight > 0.0:
        inv_keys = [
            i for i, r in enumerate(all_train)
            if (r.previous.strip() or r.earlier) and r.source != "event_synth" and (train_y[i, 6] >= 0 or train_y[i, 8] >= 0)
        ]
        if inv_keys:
            inv_pk = pack_v14_inputs(
                tok,
                [all_train[k].reply for k in inv_keys],
                [""] * len(inv_keys),
                [() for _ in inv_keys],
                domains=["standalone"] * len(inv_keys),
                max_len=args.max_len,
                cldr_emoji=cldr_emoji,
            )
            surf_inv_packed = dict(zip(inv_keys, inv_pk))
            print(f"  [Surf-Inv] Pre-packed {len(surf_inv_packed)} reply-only standalone twins (w={args.surf_inv_weight})", flush=True)

    cloak_clean_packed: dict[int, tuple] = {}
    if args.cloak_align_weight > 0.0 and cloak_idx_to_clean:
        c_keys = list(cloak_idx_to_clean.keys())
        c_pk = pack_v14_rows(tok, [cloak_idx_to_clean[k] for k in c_keys], max_len=args.max_len, cldr_emoji=cldr_emoji)
        cloak_clean_packed = dict(zip(c_keys, c_pk))

    unlab_packed, unlab_targets = None, None
    if args.unlabeled_kd_jsonl and args.unlabeled_kd_npz and args.unlabeled_kd_weight > 0.0:
        unlab_packed, unlab_targets = _load_unlabeled_kd_pack(
            tok, args.unlabeled_kd_jsonl, args.unlabeled_kd_npz, max_len=args.max_len, cldr_emoji=cldr_emoji
        )

    def _cap(rs, cap):
        if cap <= 0 or len(rs) <= cap:
            return rs
        step_c = max(1, len(rs) // cap)
        return rs[::step_c][:cap]

    sel_packed, sel_y = {}, {}
    for name, rs in corpora["select"].items():
        rs_u = _cap(rs, args.eval_cap)
        sel_packed[name] = pack_v14_rows(tok, rs_u, max_len=args.max_len, cldr_emoji=cldr_emoji)
        sel_y[name] = make_labels_array(rs_u, mask_cmma_sarc_joy=False, split_host_ctx=True)

    rng = np.random.default_rng(args.seed)
    sample_idx0 = sample_epoch_indices(
        train_pools, offsets, rng, args.contrastive_repeats, warm_boost_new=False, event_repeats=args.event_repeats, clean_cold=True
    )
    if extra_idx and args.extra_repeats > 0:
        sample_idx0 = np.concatenate([sample_idx0, np.asarray(extra_idx * args.extra_repeats, dtype=np.int64)])
    pw = compute_pos_weights(train_y, sample_idx0, device)

    # Layer-wise LR decay for backbone + head_lr_mult for Early-Fusion projections & heads
    num_layers = int(getattr(cfg, "num_hidden_layers", 12))
    layer_re = re.compile(r"\.layer\.(\d+)\.")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = n.endswith(".bias") or "norm" in n.lower() or "alpha_" in n or "gate" in n or "glyph_idf" in n
        wd = 0.0 if is_nd else args.weight_decay
        if n.startswith("backbone."):
            m = layer_re.search(n)
            if m:
                depth = int(m.group(1))
                lr_g = args.lr * (args.llrd ** (num_layers - 1 - depth))
            else:
                lr_g = args.lr * (args.llrd ** num_layers)
        else:
            lr_g = args.lr * args.head_lr_mult
        groups.setdefault((lr_g, wd), []).append(p)

    opt_groups = [{"params": ps, "lr": lr_g, "weight_decay": wd, "base_lr": lr_g} for (lr_g, wd), ps in groups.items()]
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8)

    steps_per_ep = math.ceil(len(sample_idx0) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_ep * args.epochs)
    warm_steps = max(10, int(0.08 * total_steps))
    ema = FullEMA(net, decay=args.ema) if args.ema > 0.0 else None

    print(
        f"Training: epochs={args.epochs} bs={args.batch_size}x{args.grad_accum} steps~{total_steps} "
        f"lr={args.lr} head_mult={args.head_lr_mult} cloak_align={args.cloak_align_weight} kd={bool(kd_targets)}",
        flush=True,
    )

    best_score = -1.0
    best_sd: dict[str, torch.Tensor] | None = None
    step = 0

    def _run_val(tag: str, ep_label: str):
        nonlocal best_score, best_sd
        eval_fn = lambda pk: eval_v14_logits(net, pk, pad_id, device, batch_size=max(64, args.batch_size))
        metrics = evaluate_val_composite(eval_fn, sel_packed, sel_y)
        sc = metrics["composite_score"]
        gates = {}
        if net.use_early_fusion:
            gates = {
                "a_py": round(float(torch.tanh(net.alpha_py).item()), 4),
                "a_gl": round(float(torch.tanh(net.alpha_gl).item()), 4),
                "a_asc": round(float(torch.tanh(net.alpha_asc).item()), 4),
            }
        print(f"VALIDATION [{ep_label} {tag}] gates={gates}: {json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)
        if sc > best_score:
            best_score = sc
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        return sc

    for ep in range(1, args.epochs + 1):
        if args.max_steps > 0 and step >= args.max_steps:
            break
        ep_idx = sample_epoch_indices(
            train_pools, offsets, rng, args.contrastive_repeats, warm_boost_new=False, event_repeats=args.event_repeats, clean_cold=True
        )
        if extra_idx and args.extra_repeats > 0:
            ep_idx = np.concatenate([ep_idx, np.asarray(extra_idx * args.extra_repeats, dtype=np.int64)])
        order = rng.permutation(ep_idx)
        batches = buckets(train_packed, order, args.batch_size, shuffle=True, rng=rng)
        n_batches = len(batches)
        half_bi = max(args.grad_accum, ((n_batches // 2) // args.grad_accum) * args.grad_accum)

        net.train()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        micro_seen = 0
        t_ep = time.monotonic()

        for bi, idx in enumerate(batches):
            if args.max_steps > 0 and step >= args.max_steps:
                break
            opt_win = bi // args.grad_accum
            win_start = opt_win * args.grad_accum
            cur_window = min(args.grad_accum, n_batches - win_start)
            is_first = (bi == win_start)
            is_boundary = (bi == win_start + cur_window - 1)

            bt = collate_v14_packed([train_packed[i] for i in idx], pad_id, device)
            ty = torch.from_numpy(train_y[idx]).to(device)
            is_cold_b = torch.from_numpy(train_is_cold[idx]).to(device)
            soft_y_b = torch.from_numpy(train_soft_y[idx]).to(device)
            row_w_b = torch.from_numpy(train_row_w[idx]).to(device)
            is_surf_b = torch.from_numpy(train_is_surf[idx]).to(device)
            is_covert_b = torch.from_numpy(train_is_covert[idx]).to(device)
            is_ev_b = torch.from_numpy(train_is_event[idx]).to(device)
            hc_b = bt[5].squeeze(-1) > 0.5

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    el, sl, hl, fl, side_fl, side_hl, has_side = net(*bt, return_aux=True)
            else:
                el, sl, hl, fl, side_fl, side_hl, has_side = net(*bt, return_aux=True)

            el_f, sl_f, hl_f, fl_f = el.float(), sl.float(), hl.float(), fl.float()
            loss = compute_v13_supervised_loss(
                el_f,
                sl_f,
                hl_f,
                fl_f,
                ty,
                has_ctx=hc_b,
                is_event=is_ev_b,
                is_cold=is_cold_b,
                soft_y=soft_y_b,
                row_w=row_w_b,
                is_surf=is_surf_b,
                is_covert=is_covert_b,
                emo_weights=pw["emo_weights"],
                pos_sa=pw["pos_sa"],
                pos_ctx=pw["pos_ctx"],
                pos_host=pw["pos_host"],
                pos_host_ctx=pw["pos_host_ctx"],
                pos_surf=pw["pos_surf"],
                bce_smooth=args.bce_smooth,
                focal_gamma=args.focal_gamma,
                surf_route_weight=args.surf_route_weight,
                covert_route_weight=args.covert_route_weight,
            )

            # Auxiliary side-skip supervision with CL-v2 soft targets & row weights (zero raw COLD noise!)
            if args.side_aux_weight > 0.0 and side_fl is not None and has_side is not None:
                s_ok = has_side > 0.5
                s_loss = torch.tensor(0.0, device=device)
                sf_m = (ty[:, 6] >= 0) & s_ok
                if sf_m.any():
                    t_sf = ty[sf_m, 6].float() * (1.0 - 2.0 * args.bce_smooth) + args.bce_smooth
                    s_loss = s_loss + 1.2 * F.binary_cross_entropy_with_logits(side_fl.float()[sf_m], t_sf, pos_weight=pw["pos_surf"])
                any_m = (ty[:, 8] >= 0) & s_ok
                if any_m.any():
                    ya = ty[any_m, 8].float()
                    has_sm_s = soft_y_b[any_m] >= 0.0
                    y_soft_s = torch.where(has_sm_s, soft_y_b[any_m], ya)
                    rw_s = torch.where(has_sm_s, row_w_b[any_m], torch.where(is_cold_b[any_m], torch.full_like(ya, 0.72), torch.full_like(ya, 1.05)))
                    s_any = unstarved_noisy_or_loss(
                        side_fl.float()[any_m],
                        side_hl.float()[any_m],
                        ya,
                        y_soft=y_soft_s,
                        row_weight=rw_s,
                        pos_weight=1.30,
                        focal_gamma=args.focal_gamma,
                        is_covert_prior=is_covert_b[any_m],
                        covert_route_weight=args.covert_route_weight,
                        is_surf_prior=is_surf_b[any_m],
                        surf_route_weight=args.surf_route_weight,
                    )
                    s_loss = s_loss + 0.90 * s_any
                loss = loss + args.side_aux_weight * s_loss

            # Cross-Family Multi-Teacher KD (Qwen3-4B + 24L BERT + Hint KD!)
            if kd_targets is not None and args.kd_alpha > 0.0:
                t_valid = torch.from_numpy(kd_targets["valid"][idx]).to(device)
                if t_valid.any():
                    s_out_kd = {
                        "emo_logits": el_f,
                        "att_emo_logits": None,
                        "sarc_logits": sl_f,
                        "host_logits": hl_f,
                        "surf_logits": fl_f,
                        "hint_vec": net.last_hint,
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
                        hc_b,
                        is_ev_b,
                        t_emo=args.kd_temp,
                        t_bin=args.kd_temp_bin,
                        unlabeled_weight=args.kd_unlabeled_weight,
                        hint_weight=args.hint_kd_weight,
                    )
                    loss = loss + args.kd_alpha * kd_loss

            # Track 2B: Direct Clean<->Cloak Hidden-State Cosine + 4-Head Alignment
            if args.cloak_align_weight > 0.0 and cloak_clean_packed and (opt_win % 2 == 0 or args.max_steps > 0):
                cl_pos = [j for j, row_i in enumerate(idx) if int(row_i) in cloak_clean_packed]
                if cl_pos:
                    cl_pos = cl_pos[:12]
                    vec_k = net.last_reply_vec[cl_pos] if net.last_reply_vec is not None else None
                    out_k = (el_f[cl_pos], sl_f[cl_pos], hl_f[cl_pos], fl_f[cl_pos])
                    bt_c = collate_v14_packed([cloak_clean_packed[int(idx[j])] for j in cl_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                out_c = net(*bt_c, return_aux=True)
                        else:
                            out_c = net(*bt_c, return_aux=True)
                        vec_c = net.last_reply_vec.detach() if net.last_reply_vec is not None else None
                    loss = loss + args.cloak_align_weight * compute_cloak_alignment_loss(vec_k, vec_c, out_k, out_c[:4])

            # Reply-pure surface context-invariance loss (every 4 opt steps)
            if args.surf_inv_weight > 0.0 and surf_inv_packed and (opt_win % 4 == 2 or args.max_steps > 0):
                inv_pos = [j for j, row_i in enumerate(idx) if int(row_i) in surf_inv_packed]
                if inv_pos:
                    inv_pos = inv_pos[:12]
                    bt_sa = collate_v14_packed([surf_inv_packed[int(idx[j])] for j in inv_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                fl_sa = net(*bt_sa, return_aux=False)[3].float()
                        else:
                            fl_sa = net(*bt_sa, return_aux=False)[3].float()
                    loss = loss + args.surf_inv_weight * surf_ctx_invariance_loss(fl_f[inv_pos], fl_sa.detach())

            # R-Drop consistency (33% of steps post-warmup)
            if args.rdrop_weight > 0.0 and (opt_win % 3 == 0) and (step > min(100, warm_steps) or args.max_steps > 0):
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        el2, sl2, hl2, fl2 = net(*bt, return_aux=False)
                else:
                    el2, sl2, hl2, fl2 = net(*bt, return_aux=False)
                rd_loss = rdrop_multitask_loss(
                    {"emo_logits": el_f, "sarc_logits": sl_f, "host_logits": hl_f, "surf_logits": fl_f},
                    {"emo_logits": el2.float(), "sarc_logits": sl2.float(), "host_logits": hl2.float(), "surf_logits": fl2.float()},
                )
                loss = loss + args.rdrop_weight * rd_loss

            # Track 3B: Semi-Supervised Unlabeled Social Dialogue Distillation (MIT LCCC!)
            if unlab_packed is not None and unlab_targets is not None and (opt_win % 2 == 1 or args.max_steps > 0):
                u_bs = min(args.batch_size // 2, len(unlab_packed))
                u_idx = rng.choice(len(unlab_packed), size=max(4, u_bs), replace=False)
                bt_u = collate_v14_packed([unlab_packed[int(j)] for j in u_idx], pad_id, device)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        uel, usl, uhl, ufl = net(*bt_u, return_aux=True)[:4]
                else:
                    uel, usl, uhl, ufl = net(*bt_u, return_aux=True)[:4]
                t_u_emo = torch.from_numpy(unlab_targets["emo"][u_idx]).to(device=device, dtype=torch.float32)
                t_u_sarc = torch.from_numpy(unlab_targets["sarc"][u_idx]).to(device=device, dtype=torch.float32)
                t_u_host = torch.from_numpy(unlab_targets["host"][u_idx]).to(device=device, dtype=torch.float32)
                t_u_surf = torch.from_numpy(unlab_targets["surf"][u_idx]).to(device=device, dtype=torch.float32)
                w_u = (
                    torch.from_numpy(unlab_targets["agree_w"][u_idx]).to(device=device, dtype=torch.float32)
                    if "agree_w" in unlab_targets
                    else torch.ones((len(u_idx),), device=device)
                )
                T_e, T_b = args.kd_temp, args.kd_temp_bin
                hc_u = bt_u[5].squeeze(-1) > 0.5
                s_u_sarc = torch.where(hc_u, usl.float()[:, 1], usl.float()[:, 0])
                t_u_sarc_sel = torch.where(hc_u, t_u_sarc[:, 1], t_u_sarc[:, 0])
                s_u_host = torch.where(hc_u, uhl.float()[:, 1], uhl.float()[:, 0])
                t_u_host_sel = torch.where(hc_u, t_u_host[:, 1], t_u_host[:, 0])
                u_emo = (F.kl_div(F.log_softmax(uel.float() / T_e, dim=-1), F.softmax(t_u_emo / T_e, dim=-1), reduction="none").sum(-1) * w_u).mean() * (T_e * T_e)
                u_sarc = (F.binary_cross_entropy_with_logits(s_u_sarc / T_b, torch.sigmoid(t_u_sarc_sel / T_b), reduction="none") * w_u).mean() * (T_b * T_b)
                u_host = (F.binary_cross_entropy_with_logits(s_u_host / T_b, torch.sigmoid(t_u_host_sel / T_b), reduction="none") * w_u).mean() * (T_b * T_b)
                u_surf = (F.binary_cross_entropy_with_logits(ufl.float() / T_b, torch.sigmoid(t_u_surf / T_b), reduction="none") * w_u).mean() * (T_b * T_b)
                u_loss = 0.25 * u_emo + 0.60 * u_sarc + 1.10 * u_host + 1.10 * u_surf
                if args.hint_kd_weight > 0.0 and "hint" in unlab_targets and net.last_hint is not None:
                    t_u_h = torch.from_numpy(unlab_targets["hint"][u_idx]).to(device=device, dtype=torch.float32)
                    u_hint = (1.0 - (F.normalize(net.last_hint.float(), dim=-1) * F.normalize(t_u_h, dim=-1)).sum(-1)).mean()
                    u_loss = u_loss + args.hint_kd_weight * u_hint
                loss = loss + args.unlabeled_kd_weight * u_loss

            # Minimal-pair context-flip margin
            extra_loss = None
            if args.ctx_flip_margin_weight > 0.0 and ctx_flip_pairs and is_first and (opt_win % 4 == 1 or args.max_steps > 0):
                k_mp = min(6, len(ctx_flip_pairs))
                picks = rng.choice(len(ctx_flip_pairs), size=k_mp, replace=False)
                mp_items, mp_meta = [], []
                for pi in picks:
                    pos_i, neg_i, kind, is_ev_k = ctx_flip_pairs[int(pi)]
                    mp_items.append(train_packed[pos_i])
                    mp_items.append(train_packed[neg_i])
                    mp_meta.append((kind, is_ev_k))
                bt_mp = collate_v14_packed(mp_items, pad_id, device)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, sl_mp, hl_mp, _ = net(*bt_mp, return_aux=False)
                else:
                    _, sl_mp, hl_mp, _ = net(*bt_mp, return_aux=False)
                z_pos, z_neg = [], []
                for mi, (kind, is_ev_k) in enumerate(mp_meta):
                    col = 2 if is_ev_k else 1
                    src = sl_mp if kind == "sarc" else hl_mp
                    z_pos.append(src[2 * mi, col].float())
                    z_neg.append(src[2 * mi + 1, col].float())
                if z_pos:
                    extra_loss = args.ctx_flip_margin_weight * ctx_flip_margin_loss(torch.stack(z_pos), torch.stack(z_neg), margin=2.0)

            scaled = loss / float(cur_window)
            if extra_loss is not None:
                scaled = scaled + extra_loss
            scaled.backward()

            running += float(loss.item()) + (float(extra_loss.item()) if extra_loss is not None else 0.0)
            micro_seen += 1

            if is_boundary:
                step += 1
                if step <= warm_steps:
                    factor = step / float(warm_steps)
                else:
                    prog = (step - warm_steps) / float(max(1, total_steps - warm_steps))
                    factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * factor
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(net)

                if step % 200 == 0 or (args.max_steps > 0 and step == args.max_steps):
                    print(
                        f"  ep {ep}/{args.epochs} step {step}/{total_steps} (batch {bi + 1}/{n_batches}) "
                        f"loss={running / max(1, micro_seen):.3f} elapsed={time.monotonic() - t_ep:.1f}s",
                        flush=True,
                    )
                    running = 0.0
                    micro_seen = 0

                if args.max_steps == 0 and (bi + 1) == half_bi:
                    _run_val("raw", f"{ep - 0.5:.1f}")
                    if ema is not None:
                        ema.apply(net)
                        _run_val("ema", f"{ep - 0.5:.1f}")
                        ema.restore(net)
                    net.train()

        _run_val("raw", str(ep))
        if ema is not None:
            ema.apply(net)
            _run_val("ema", str(ep))
            ema.restore(net)

    if best_sd is not None:
        net.load_state_dict(best_sd, strict=True)
    net.eval()

    print("Running full Joint Noisy-OR Platt Calibration across all 5 Yanwai domains (full uncapped select)...", flush=True)
    cal_pools = corpora["cal"]
    cal_packed, cal_y = {}, {}
    for name, rs in cal_pools.items():
        cal_packed[name] = pack_v14_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        cal_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    full_sel_packed, full_sel_y = {}, {}
    for name, rs in corpora["select"].items():
        full_sel_packed[name] = pack_v14_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        full_sel_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    eval_fn = lambda pk: eval_v14_logits(net, pk, pad_id, device, batch_size=max(64, args.batch_size))
    calibration, thresholds = calibrate_v13_model(eval_fn, cal_packed, cal_y, cal_pools, full_sel_packed, full_sel_y)

    tok.save_pretrained(str(out_dir))
    cfg.save_pretrained(str(out_dir))
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out_dir / "model.safetensors"))

    meta = {
        "arch_family": "v13_early_fusion",
        "architecture": "EarlyFusionToneNet",
        "feature_version": 14,
        "no_nc_corpora": True,
        "base": str(args.base),
        "trust_remote_code": bool(args.trust_remote_code),
        "accepts_token_type_ids": bool(accepts_tt),
        "head_dim": args.head_dim,
        "side_dim": args.side_dim,
        "use_early_fusion": not args.no_early_fusion,
        "use_side_skip": not args.no_side_skip,
        "use_v13_hint": True,
        "reply_pure_surf": True,
        "v14_rev": 2,
        "top_k_layers": args.top_k_layers,
        "ortho_drop_p": args.ortho_drop,
        "l0_norm_ratios": dict(net.last_l0_ratios),
        "max_length": args.max_len,
        "cldr_emoji": cldr_emoji,
        "params_m": round(n_total / 1e6, 2),
        "best_val_composite": round(best_score, 4),
        "early_fusion_gates": {
            "alpha_py": round(float(torch.tanh(net.alpha_py).item()), 4) if net.use_early_fusion else 0.0,
            "alpha_gl": round(float(torch.tanh(net.alpha_gl).item()), 4) if net.use_early_fusion else 0.0,
            "alpha_asc": round(float(torch.tanh(net.alpha_asc).item()), 4) if net.use_early_fusion else 0.0,
        },
        "calibration": calibration,
        "thresholds": thresholds,
        "default_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
        "default_hostility_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
        "default_surface_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved Track 2 Early-Fusion checkpoint -> {out_dir} (best_composite={best_score:.4f}, "
        f"gates={meta['early_fusion_gates']}, elapsed={time.monotonic() - t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
