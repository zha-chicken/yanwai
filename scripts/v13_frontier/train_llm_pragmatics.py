#!/usr/bin/env python3
"""Track 1 Trainer: Modern Apache-2.0 LLM-as-Pragmatics-Encoder (Qwen3-4B / Qwen3-Embedding-4B / Qwen3-1.7B / Qwen3-0.6B).

Strictly commercial-clean (`--no-nc-corpora`), zero test-set leakage, 100% compatible with
Yanwai v12's 7-suite evaluator (`eval_v13_suite.py`) and `--kd-cache-dir` cross-family distillation!

Example (A100-80GB):
  python3 scripts/v13_frontier/train_llm_pragmatics.py \
    --base data/qwen3-4b --base-model-id Qwen/Qwen3-4B \
    --out checkpoints_v13_exp/v13_qwen3_4b_bi \
    --attn-mode bidirectional --lora-r 32 --lora-alpha 64 \
    --cold-clean-v2 cl_v2_in --swsr-clean cl_v2_in/SexComment_clean_v2.csv \
    --batch-size 32 --grad-accum 2 --grad-ckpt --epochs 1 \
    --export-kd-cache /tmp/kd_cache_v13
"""

from __future__ import annotations

import argparse
import copy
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
from transformers import AutoTokenizer

from scripts.v12_arch.losses_kd_v13 import ctx_flip_margin_loss, surf_ctx_invariance_loss
from scripts.v13_frontier.common_v13 import (
    build_v13_training_signals,
    calibrate_v13_model,
    compute_cloak_alignment_loss,
    compute_pos_weights,
    compute_v13_supervised_loss,
    evaluate_val_composite,
    load_extra_synth_jsonl,
)
from scripts.v13_frontier.llm_pragmatics import (
    DEFAULT_LORA_TARGETS,
    LLMPragmaticsNet,
    _load_auto_model,
    collate_llm_packed,
    pack_llm_inputs,
    pack_llm_rows,
)
from zhtone.data import LABELS, Row
from zhtone.gemini_train import buckets, load_all_corpora, make_labels_array, sample_epoch_indices


class TrainableEMA:
    """Memory-lean EMA tracking ONLY trainable parameters (LoRA + pooling + heads)."""

    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.detach().float().clone()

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
def eval_llm_logits(net: LLMPragmaticsNet, packed, pad_id: int, device, batch_size: int = 32, return_hints: bool = False):
    was_training = net.training
    net.eval()
    n = len(packed)
    el_all = np.empty((n, len(LABELS)), dtype=np.float32)
    sl_all = np.empty((n, 3), dtype=np.float32)
    hl_all = np.empty((n, 3), dtype=np.float32)
    fl_all = np.empty((n,), dtype=np.float32)
    ht_all = None

    order = np.argsort([len(x[0]) for x in packed])
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        bt = collate_llm_packed([packed[i] for i in idx], pad_id, device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                el, sl, hl, fl = net(*bt, return_aux=return_hints)
        else:
            el, sl, hl, fl = net(*bt, return_aux=return_hints)
        el_all[idx] = el.float().cpu().numpy()
        sl_all[idx] = sl.float().cpu().numpy()
        hl_all[idx] = hl.float().cpu().numpy()
        fl_all[idx] = fl.float().cpu().numpy()
        if return_hints and net.last_hint is not None:
            hn = net.last_hint.float().cpu().numpy()
            if ht_all is None:
                ht_all = np.empty((n, hn.shape[1]), dtype=np.float32)
            ht_all[idx] = hn

    if was_training:
        net.train()
    if return_hints:
        return el_all, sl_all, hl_all, fl_all, ht_all
    return el_all, sl_all, hl_all, fl_all


def _export_kd_cache_inplace(
    net: LLMPragmaticsNet,
    tok,
    out_dir: Path,
    meta: dict,
    all_train: list[Row],
    kd_cache_dir: str | Path,
    clean_reply_map: dict[str, str] | None,
    device,
    batch_size: int = 32,
):
    t0 = time.monotonic()
    n = len(all_train)
    teacher_rows = all_train
    if clean_reply_map:
        teacher_rows = [
            Row(
                previous=r.previous,
                reply=clean_reply_map[r.uid],
                emotion=r.emotion,
                sarcasm=r.sarcasm,
                hostility=r.hostility,
                source=r.source,
                group=r.group,
                uid=r.uid,
                subtype=r.subtype,
                earlier=r.earlier,
            )
            if r.uid in clean_reply_map
            else r
            for r in all_train
        ]

    h_rows = hashlib.sha1()
    for r in teacher_rows:
        h_rows.update(
            f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
            f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
        )
    rows_sha1 = h_rows.hexdigest()

    w_p = out_dir / "model.safetensors"
    st = os.stat(os.path.realpath(str(w_p)))
    key_obj = {
        "v": 1,
        "teacher_basename": out_dir.name,
        "weights_size": int(st.st_size),
        "weights_mtime_ns": int(st.st_mtime_ns),
        "t_max_len": int(meta.get("max_length", 256)),
        "t_cldr": bool(meta.get("cldr_emoji", True)),
        "n_rows": n,
        "rows_sha1": rows_sha1,
        "clean_view_kd": bool(clean_reply_map),
        "collect_hints": True,
        "phase": "all_train",
    }
    key_hex = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", out_dir.name)
    cache_root = Path(str(kd_cache_dir)).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{safe_name}_{key_hex}.npz"

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    packed = pack_llm_rows(tok, teacher_rows, max_len=int(meta["max_length"]), cldr_emoji=bool(meta["cldr_emoji"]))
    el, sl, hl, fl, ht = eval_llm_logits(net, packed, pad_id, device, batch_size=batch_size, return_hints=True)
    cal = meta["calibration"]
    p_surf = 1.0 / (1.0 + np.exp(-np.clip(fl.astype(np.float64) * cal["surface_hostile"]["standalone"][0] + cal["surface_hostile"]["standalone"][1], -30.0, 30.0)))
    p_host = np.empty((n,), dtype=np.float32)
    p_sarc = np.empty((n,), dtype=np.float32)
    for i, r in enumerate(teacher_rows):
        d = "event" if r.source == "event_synth" else ("social" if (r.previous.strip() or r.earlier) else "standalone")
        h_idx = 2 if d == "event" else (1 if d == "social" else 0)
        s_idx = h_idx
        hc = cal["hostility"].get(d, cal["hostility"]["standalone"])
        sc = cal["sarcasm"].get(d, cal["sarcasm"]["social"])
        p_host[i] = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(hl[i, h_idx]) * hc[0] + hc[1])))))
        p_sarc[i] = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(sl[i, s_idx]) * sc[0] + sc[1])))))

    save_dict = {
        "emo": el.astype(np.float32),
        "sarc": sl.astype(np.float32),
        "host": hl.astype(np.float32),
        "surf": fl.astype(np.float32),
        "p_host": p_host.astype(np.float32),
        "p_sarc": p_sarc.astype(np.float32),
        "p_surf": p_surf.astype(np.float32),
        "uids": np.array([r.uid for r in teacher_rows], dtype=object),
        "rows_sha1": np.array(rows_sha1),
    }
    if ht is not None:
        save_dict["hint"] = ht.astype(np.float32)
    tmp_p = cache_root / f".{safe_name}_{key_hex}.{os.getpid()}.tmp.npz"
    np.savez(str(tmp_p), **save_dict)
    os.replace(str(tmp_p), str(cache_path))
    mb = cache_path.stat().st_size / (1024 ** 2)
    print(f"  [LLM KD CACHE SAVED] {cache_path} ({mb:.1f} MB, N={n}, sha1={rows_sha1[:12]}) in {time.monotonic() - t0:.1f}s", flush=True)
    return cache_path


def _score_unlabeled_jsonl_inplace(
    net: LLMPragmaticsNet,
    tok,
    meta: dict,
    in_jsonl: str | Path,
    out_npz: str | Path,
    device,
    batch_size: int = 32,
):
    """Score Track 3B unlabeled social dialogues (e.g. MIT thu-coai/lccc) while LLM is hot in VRAM."""
    t0 = time.monotonic()
    replies, contexts, earlier, domains, uids = [], [], [], [], []
    with Path(in_jsonl).open("r", encoding="utf-8") as f:
        for li, line in enumerate(f):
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
            uids.append(str(obj.get("uid") or f"u_{li}"))

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    packed = pack_llm_inputs(
        tok,
        replies,
        contexts,
        earlier,
        domains=domains,
        max_len=int(meta["max_length"]),
        cldr_emoji=bool(meta["cldr_emoji"]),
    )
    el, sl, hl, fl, ht = eval_llm_logits(net, packed, pad_id, device, batch_size=batch_size, return_hints=True)
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h_u = hashlib.sha1()
    for uid_i, prev_i, rep_i, ear_i in zip(uids, contexts, replies, earlier):
        h_u.update(f"{uid_i}\x1f{prev_i}\x1f{rep_i}\x1f{'|'.join(ear_i)}\n".encode("utf-8"))
    cal = meta["calibration"]
    p_surf = 1.0 / (1.0 + np.exp(-np.clip(fl.astype(np.float64) * cal["surface_hostile"]["social"][0] + cal["surface_hostile"]["social"][1], -30.0, 30.0)))
    p_host = 1.0 / (1.0 + np.exp(-np.clip(hl[:, 1].astype(np.float64) * cal["hostility"]["social"][0] + cal["hostility"]["social"][1], -30.0, 30.0)))
    p_sarc = 1.0 / (1.0 + np.exp(-np.clip(sl[:, 1].astype(np.float64) * cal["sarcasm"]["social"][0] + cal["sarcasm"]["social"][1], -30.0, 30.0)))
    sd = {
        "uids": np.array(uids, dtype=object),
        "rows_sha1": np.array(h_u.hexdigest()),
        "emo": el.astype(np.float32),
        "sarc": sl.astype(np.float32),
        "host": hl.astype(np.float32),
        "surf": fl.astype(np.float32),
        "p_host": p_host.astype(np.float32),
        "p_sarc": p_sarc.astype(np.float32),
        "p_surf": p_surf.astype(np.float32),
    }
    if ht is not None:
        sd["hint"] = ht.astype(np.float32)
    np.savez(str(out_p), **sd)
    mb = out_p.stat().st_size / (1024 ** 2)
    print(f"  [UNLABELED SCORE SAVED] {out_p} ({mb:.1f} MB, N={len(replies)}) in {time.monotonic() - t0:.1f}s", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train Yanwai v13 Track 1 Apache-2.0 LLM Pragmatics Encoder")
    p.add_argument("--base", required=True, help="Local HF snapshot dir or HF model ID (e.g. data/qwen3-4b)")
    p.add_argument("--base-model-id", default="", help="Canonical HF Hub ID recorded in metadata (e.g. Qwen/Qwen3-4B)")
    p.add_argument("--out", required=True, help="Output checkpoint dir under checkpoints_v13_exp/")
    p.add_argument("--attn-mode", choices=["causal", "bidirectional"], default="bidirectional")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--head-dim", type=int, default=512)
    p.add_argument("--top-k-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (smoke test / fast ablation)")
    p.add_argument("--lr", type=float, default=1.5e-4, help="LoRA adapter learning rate")
    p.add_argument("--head-lr", type=float, default=5.0e-4, help="Pooling & classification head learning rate")
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-cap", type=int, default=1500, help="Cap per-pool validation rows during training")

    # Commercial-clean data flags
    p.add_argument("--cold-clean-v2", default="reports/v12_exp/cl_v2_data")
    p.add_argument("--swsr-clean", default="reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv")
    p.add_argument("--extra-synth-jsonl", action="append", default=[], help="Optional Track 3 LLM counterfactual JSONL(s)")
    p.add_argument("--contrastive-repeats", type=int, default=12)
    p.add_argument("--event-repeats", type=int, default=14)
    p.add_argument("--no-cldr-emoji", action="store_true")

    # Loss weights
    p.add_argument("--focal-gamma", type=float, default=0.5)
    p.add_argument("--surf-route-weight", type=float, default=0.14)
    p.add_argument("--covert-route-weight", type=float, default=0.22)
    p.add_argument("--ctx-flip-margin-weight", type=float, default=0.25)
    p.add_argument("--surf-inv-weight", type=float, default=0.20)
    p.add_argument("--cloak-align-weight", type=float, default=0.30, help="Clean<->Cloak hidden cosine + logit alignment")
    p.add_argument("--bce-smooth", type=float, default=0.02)

    # Cross-family KD export & Track 3B unlabeled scoring
    p.add_argument("--export-kd-cache", default="", help="Directory to save zhtone/gemini_train.py-compatible .npz KD cache")
    p.add_argument("--score-unlabeled-jsonl", default="", help="Optional Track 3B unlabeled JSONL to score while hot in VRAM")
    p.add_argument("--score-unlabeled-out", default="", help="Output .npz path for --score-unlabeled-jsonl")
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
    base_dtype = torch.bfloat16 if use_amp else torch.float32
    cldr_emoji = not args.no_cldr_emoji

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model_id = args.base_model_id or args.base

    print(f"=== Track 1 LLM Pragmatics Trainer: base={args.base} ({base_model_id}) attn={args.attn_mode} device={device} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    pad_id = int(tok.pad_token_id)

    backbone = _load_auto_model(args.base, dtype=base_dtype)
    hidden_size = int(backbone.config.hidden_size)
    net = LLMPragmaticsNet(
        backbone,
        hidden_size=hidden_size,
        attn_mode=args.attn_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=DEFAULT_LORA_TARGETS,
        head_dim=args.head_dim,
        dropout=args.dropout,
        top_k_layers=args.top_k_layers,
        use_hint=True,
    )
    if args.grad_ckpt:
        net.enable_gradient_checkpointing()
        print("  Enabled LLM gradient checkpointing (use_reentrant=False, input_require_grads=True)", flush=True)
    net.to(device)

    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  Params: total={n_total / 1e6:.2f}M | trainable={n_train / 1e6:.2f}M ({100.0 * n_train / n_total:.2f}%) | LoRA layers={net.n_lora_wrapped}", flush=True)

    # Mandatory runtime self-test proving bidirectional/causal mask works cleanly on installed transformers
    attn_check = net.verify_attention_mode(device, vocab_size=len(tok))
    print(f"  [ATTN SELF-TEST PASS] mode={args.attn_mode} | future_diff={attn_check['future_to_tok0_diff']:.4f} | pad_diff={attn_check['pad_to_tok0_diff']:.2e}", flush=True)

    # Load 100% commercial-clean corpora (bit-identical vocab_file & row order to v12!)
    vocab_ref = None
    for cand_v in (
        Path("data/lert-base/vocab.txt"),
        Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
        Path("data/macbert-base/vocab.txt"),
        Path("data/roberta-large/vocab.txt"),
    ):
        if cand_v.exists() and cand_v.stat().st_size >= 1000:
            vocab_ref = cand_v
            break
    print(f"  [Cloak Vocab Ref] {vocab_ref}", flush=True)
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
        vocab_file=vocab_ref,
        with_event=True,
        ctx_invariance=True,
        homophone_aug=True,
        social_boost=True,
        phonetic_boost=True,
        seed=args.seed,
    )

    if args.extra_synth_jsonl:
        extra_con, extra_ev, extra_clean = load_extra_synth_jsonl(args.extra_synth_jsonl)
        if extra_con:
            corpora["train"]["contrastive"].extend(extra_con)
        if extra_ev:
            corpora["train"]["event"].extend(extra_ev)
        if extra_clean:
            corpora.setdefault("clean_reply_map", {}).update(extra_clean)
        print(
            f"  [Track 3 Extra Synth] Added {len(extra_con)} contrastive/social + {len(extra_ev)} event rows "
            f"(+{len(extra_clean)} clean_reply_map pairs) from {args.extra_synth_jsonl}",
            flush=True,
        )

    train_pools = corpora["train"]
    all_train: list[Row] = []
    offsets: dict[str, int] = {}
    for name, rs in train_pools.items():
        offsets[name] = len(all_train)
        all_train.extend(rs)
        print(f"  train/{name:16s}: {len(rs):6d} rows", flush=True)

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

    print(
        f"  [Signals] CL-v2 soft={int((train_soft_y >= 0).sum())}, overt_surf={int(train_is_surf.sum())}, "
        f"covert_impl={int(train_is_covert.sum())}, ctx_flip_pairs={len(ctx_flip_pairs)}, cloak_pairs={len(cloak_idx_to_clean)}",
        flush=True,
    )

    print(f"Tokenizing train/select/cal pools for LLM (max_len={args.max_len}, cldr={cldr_emoji})...", flush=True)
    train_packed = pack_llm_rows(tok, all_train, max_len=args.max_len, cldr_emoji=cldr_emoji)
    # Pre-pack reply-only twins for --surf-inv-weight (prevents causal ctx->reply attention bleed into surf_logit!)
    surf_inv_packed: dict[int, tuple] = {}
    if args.surf_inv_weight > 0.0:
        inv_keys = [
            i for i, r in enumerate(all_train)
            if (r.previous.strip() or r.earlier) and r.source != "event_synth" and (train_y[i, 6] >= 0 or train_y[i, 8] >= 0)
        ]
        if inv_keys:
            inv_reps = [all_train[k].reply for k in inv_keys]
            inv_pk = pack_llm_inputs(
                tok,
                inv_reps,
                [""] * len(inv_keys),
                [() for _ in inv_keys],
                domains=["standalone"] * len(inv_keys),
                max_len=args.max_len,
                cldr_emoji=cldr_emoji,
            )
            surf_inv_packed = dict(zip(inv_keys, inv_pk))
            print(f"  [Surf-Inv] Pre-packed {len(surf_inv_packed)} reply-only standalone twins (w={args.surf_inv_weight})", flush=True)

    # Pre-pack clean twins for Clean<->Cloak representation alignment
    cloak_clean_packed: dict[int, tuple] = {}
    if args.cloak_align_weight > 0.0 and cloak_idx_to_clean:
        c_keys = list(cloak_idx_to_clean.keys())
        c_rows = [cloak_idx_to_clean[k] for k in c_keys]
        c_pk = pack_llm_rows(tok, c_rows, max_len=args.max_len, cldr_emoji=cldr_emoji)
        cloak_clean_packed = dict(zip(c_keys, c_pk))

    def _cap(rs, cap):
        if cap <= 0 or len(rs) <= cap:
            return rs
        step_c = max(1, len(rs) // cap)
        return rs[::step_c][:cap]

    # Keep validation select pools capped for speed, but preserve FULL uncapped corpora["select"] for calibration!
    sel_packed, sel_y = {}, {}
    for name, rs in corpora["select"].items():
        rs_u = _cap(rs, args.eval_cap)
        sel_packed[name] = pack_llm_rows(tok, rs_u, max_len=args.max_len, cldr_emoji=cldr_emoji)
        sel_y[name] = make_labels_array(rs_u, mask_cmma_sarc_joy=False, split_host_ctx=True)

    rng = np.random.default_rng(args.seed)
    sample_idx0 = sample_epoch_indices(
        train_pools, offsets, rng, args.contrastive_repeats, warm_boost_new=False, event_repeats=args.event_repeats, clean_cold=True
    )
    pw = compute_pos_weights(train_y, sample_idx0, device)

    # Separate parameter groups: LoRA adapters vs heads/pooling
    lora_decay, lora_nodecay, head_decay, head_nodecay = [], [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = n.endswith(".bias") or "norm" in n.lower() or "layer_logits" in n
        if "lora_" in n:
            (lora_nodecay if is_nd else lora_decay).append(p)
        else:
            (head_nodecay if is_nd else head_decay).append(p)

    opt_groups = [
        {"params": lora_decay, "lr": args.lr, "weight_decay": args.weight_decay, "base_lr": args.lr},
        {"params": lora_nodecay, "lr": args.lr, "weight_decay": 0.0, "base_lr": args.lr},
        {"params": head_decay, "lr": args.head_lr, "weight_decay": args.weight_decay, "base_lr": args.head_lr},
        {"params": head_nodecay, "lr": args.head_lr, "weight_decay": 0.0, "base_lr": args.head_lr},
    ]
    opt_groups = [g for g in opt_groups if g["params"]]
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8)

    steps_per_ep = math.ceil(len(sample_idx0) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_ep * args.epochs)
    warm_steps = max(10, int(0.08 * total_steps))
    ema = TrainableEMA(net, decay=args.ema) if args.ema > 0.0 else None

    print(
        f"Training: epochs={args.epochs} bs={args.batch_size}x{args.grad_accum} total_opt_steps~{total_steps} "
        f"warmup={warm_steps} lr_lora={args.lr} lr_head={args.head_lr} bf16={use_amp}",
        flush=True,
    )

    best_score = -1.0
    best_sd: dict[str, torch.Tensor] | None = None
    step = 0

    def _run_val(tag: str, ep_label: str):
        nonlocal best_score, best_sd
        eval_fn = lambda pk: eval_llm_logits(net, pk, pad_id, device, batch_size=args.eval_batch_size, return_hints=False)
        metrics = evaluate_val_composite(eval_fn, sel_packed, sel_y)
        sc = metrics["composite_score"]
        print(f"VALIDATION [{ep_label} {tag}]: {json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)
        if sc > best_score:
            best_score = sc
            best_sd = net.trainable_state_dict()
        return sc

    for ep in range(1, args.epochs + 1):
        if args.max_steps > 0 and step >= args.max_steps:
            break
        ep_idx = sample_epoch_indices(
            train_pools, offsets, rng, args.contrastive_repeats, warm_boost_new=False, event_repeats=args.event_repeats, clean_cold=True
        )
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

            bt = collate_llm_packed([train_packed[i] for i in idx], pad_id, device)
            ty = torch.from_numpy(train_y[idx]).to(device)
            is_cold_b = torch.from_numpy(train_is_cold[idx]).to(device)
            soft_y_b = torch.from_numpy(train_soft_y[idx]).to(device)
            row_w_b = torch.from_numpy(train_row_w[idx]).to(device)
            is_surf_b = torch.from_numpy(train_is_surf[idx]).to(device)
            is_covert_b = torch.from_numpy(train_is_covert[idx]).to(device)
            is_ev_b = torch.from_numpy(train_is_event[idx]).to(device)
            hc_b = bt[4].squeeze(-1) > 0.5

            need_cloak = (
                args.cloak_align_weight > 0.0
                and bool(cloak_clean_packed)
                and (opt_win % 3 == 0 or args.max_steps > 0)
            )
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    el, sl, hl, fl = net(*bt, return_aux=need_cloak)
            else:
                el, sl, hl, fl = net(*bt, return_aux=need_cloak)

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

            # Clean<->Cloak Hidden-State Cosine + 4-Head Logit Alignment
            if need_cloak:
                cl_pos = [j for j, row_i in enumerate(idx) if int(row_i) in cloak_clean_packed]
                if cl_pos:
                    cl_pos = cl_pos[:8]
                    vec_k = net.last_reply_vec[cl_pos] if net.last_reply_vec is not None else None
                    out_k = (el_f[cl_pos], sl_f[cl_pos], hl_f[cl_pos], fl_f[cl_pos])
                    bt_clean = collate_llm_packed([cloak_clean_packed[int(idx[j])] for j in cl_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                out_c = net(*bt_clean, return_aux=True)
                        else:
                            out_c = net(*bt_clean, return_aux=True)
                        vec_c = net.last_reply_vec.detach() if net.last_reply_vec is not None else None
                    loss = loss + args.cloak_align_weight * compute_cloak_alignment_loss(vec_k, vec_c, out_k, out_c)

            # Reply-pure surface context-invariance loss (every 4 opt steps -> stops causal ctx->reply bleed into surf_logit!)
            if args.surf_inv_weight > 0.0 and surf_inv_packed and (opt_win % 4 == 2 or args.max_steps > 0):
                inv_pos = [j for j, row_i in enumerate(idx) if int(row_i) in surf_inv_packed]
                if inv_pos:
                    inv_pos = inv_pos[:8]
                    bt_sa = collate_llm_packed([surf_inv_packed[int(idx[j])] for j in inv_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                fl_sa = net(*bt_sa, return_aux=False)[3].float()
                        else:
                            fl_sa = net(*bt_sa, return_aux=False)[3].float()
                    loss = loss + args.surf_inv_weight * surf_ctx_invariance_loss(fl_f[inv_pos], fl_sa.detach())

            # Minimal-pair context-flip margin loss (once per 4 optimizer steps)
            extra_loss = None
            if args.ctx_flip_margin_weight > 0.0 and ctx_flip_pairs and is_first and (opt_win % 4 == 1 or args.max_steps > 0):
                k_mp = min(4, len(ctx_flip_pairs))
                picks = rng.choice(len(ctx_flip_pairs), size=k_mp, replace=False)
                mp_items, mp_meta = [], []
                for pi in picks:
                    pos_i, neg_i, kind, is_ev_k = ctx_flip_pairs[int(pi)]
                    mp_items.append(train_packed[pos_i])
                    mp_items.append(train_packed[neg_i])
                    mp_meta.append((kind, is_ev_k))
                bt_mp = collate_llm_packed(mp_items, pad_id, device)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, sl_mp, hl_mp, _ = net(*bt_mp, return_aux=False)
                else:
                    _, sl_mp, hl_mp, _ = net(*bt_mp, return_aux=False)
                z_pos, z_neg = [], []
                for mi, (kind, is_ev_k) in enumerate(mp_meta):
                    if kind == "sarc":
                        col = 2 if is_ev_k else 1
                        z_pos.append(sl_mp[2 * mi, col].float())
                        z_neg.append(sl_mp[2 * mi + 1, col].float())
                    else:
                        col = 2 if is_ev_k else 1
                        z_pos.append(hl_mp[2 * mi, col].float())
                        z_neg.append(hl_mp[2 * mi + 1, col].float())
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
                torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(net)

                if step % 100 == 0 or (args.max_steps > 0 and step == args.max_steps):
                    lw = F.softmax(net.layer_logits.detach().float(), dim=0).cpu().numpy().round(3).tolist()
                    print(
                        f"  ep {ep}/{args.epochs} step {step}/{total_steps} (batch {bi + 1}/{n_batches}) "
                        f"loss={running / max(1, micro_seen):.3f} layer_w={lw} elapsed={time.monotonic() - t_ep:.1f}s",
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

    # Restore best checkpoint weights for calibration & save
    if best_sd is not None:
        net.load_trainable_state_dict(best_sd)
    net.eval()

    # Run full Joint Noisy-OR Platt Calibration on held-out cal + FULL UNCAPPED select pools!
    print("Running full Joint Noisy-OR Platt Calibration across all 5 Yanwai domains (full uncapped select)...", flush=True)
    cal_pools = corpora["cal"]
    cal_packed, cal_y = {}, {}
    for name, rs in cal_pools.items():
        cal_packed[name] = pack_llm_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        cal_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    full_sel_packed, full_sel_y = {}, {}
    for name, rs in corpora["select"].items():
        full_sel_packed[name] = pack_llm_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        full_sel_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    eval_fn = lambda pk: eval_llm_logits(net, pk, pad_id, device, batch_size=args.eval_batch_size, return_hints=False)
    calibration, thresholds = calibrate_v13_model(eval_fn, cal_packed, cal_y, cal_pools, full_sel_packed, full_sel_y)

    # Save tokenizer + compact trainable-only model.safetensors + metadata.json
    tok.save_pretrained(str(out_dir))
    save_file(net.trainable_state_dict(), str(out_dir / "model.safetensors"))
    st_mb = (out_dir / "model.safetensors").stat().st_size / (1024 ** 2)

    meta = {
        "arch_family": "v13_llm_pragmatics",
        "architecture": "LLMPragmaticsNet",
        "feature_version": 14,
        "no_nc_corpora": True,
        "base_model_id": base_model_id,
        "base_local_path": str(args.base),
        "attn_mode": args.attn_mode,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": list(DEFAULT_LORA_TARGETS),
        "head_dim": args.head_dim,
        "top_k_layers": args.top_k_layers,
        "use_v13_hint": True,
        "reply_pure_surf": True,
        "max_length": args.max_len,
        "cldr_emoji": cldr_emoji,
        "params_total_m": round(n_total / 1e6, 2),
        "params_trainable_m": round(n_train / 1e6, 2),
        "best_val_composite": round(best_score, 4),
        "layer_mix_weights": [round(float(x), 4) for x in F.softmax(net.layer_logits.detach().float(), dim=0).cpu().tolist()],
        "calibration": calibration,
        "thresholds": thresholds,
        "default_profiles": {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
            "event": "balanced",
        },
        "default_hostility_profiles": {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
            "event": "balanced",
        },
        "default_surface_profiles": {
            "standalone": "balanced",
            "social": "balanced",
            "dialogue": "balanced",
            "weibo-irony": "balanced",
            "event": "balanced",
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved compact Track 1 LLM checkpoint -> {out_dir} (model.safetensors={st_mb:.1f} MB, "
        f"best_composite={best_score:.4f}, layer_w={meta['layer_mix_weights']})",
        flush=True,
    )

    if args.export_kd_cache:
        _export_kd_cache_inplace(
            net,
            tok,
            out_dir,
            meta,
            all_train,
            args.export_kd_cache,
            corpora.get("clean_reply_map"),
            device,
            batch_size=args.eval_batch_size,
        )

    if args.score_unlabeled_jsonl and args.score_unlabeled_out:
        _score_unlabeled_jsonl_inplace(
            net,
            tok,
            meta,
            args.score_unlabeled_jsonl,
            args.score_unlabeled_out,
            device,
            batch_size=args.eval_batch_size,
        )

    print(f"Total Track 1 LLM training+calibration time: {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
