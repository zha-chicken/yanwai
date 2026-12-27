#!/usr/bin/env python3
"""Yanwai v14 Direction A — 100% Apache-2.0 Super-Teacher Trainer & KD Cache Exporter.

Upgrades v13's 4B LLM pragmatics encoder (`v13_qwen3_emb_4b_causal`) to a v14 8B/14B Super-Teacher
(`Qwen/Qwen3-Embedding-8B`, `Qwen/Qwen3-8B`, or `Qwen/Qwen3-14B` — all verified Apache-2.0!)
designed specifically to smash the v13 teacher ceiling (`covert_sarcasm 63.0% -> <15-20%`,
`COLD >= 0.920`, `fp_traps <= 8%`, `SCCD >= 0.860`, `ToxiCloak unseen >= 0.820`) while keeping:
  1. 100% Apache-2.0 / MIT commercial-clean purity (`no_nc_corpora=True`, ZERO NC data, ZERO DeepSeek text).
  2. Dual-hardware A100 support: native BF16 LoRA (`40GB` & `80GB` A100 with `grad_ckpt`) AND
     4-bit NF4 QLoRA (`--qlora-4bit` via `bitsandbytes`, enabling 14B even on `40GB` A100).
  3. Anti-Dilution Salience-Gated Pooling + Sharp-Temperature Query (`h_r_sharp` + `h_r_sal`):
     prevents 1 sharp sarcastic clause inside a 50-char polite paragraph from being averaged away.
  4. Context-Gated Zero-Init `sarc -> impl` Pragmatic Residual Bridge + Multi-Head Pragmatic
     Alignment Loss: cures `#271`'s 20.4% cross-head disconnect without lifting benign irony.
  5. Quote #2 Emoji-Preserving Safe CJK Separator Normalization (`真/是/个/大/傻/福` -> `真是个大傻福`,
     leaving `男/女`, `2026/12/22`, `性价比/体验`, `A/B`, and native UTF-8 ZWJ emojis untouched!).
  6. Dedicated `v14_extra` curriculum pool (`--v14-extra-jsonl`, `--v14-extra-repeats 1`) preventing
     `contrastive_repeats=12` from drowning natural COLD/SWSR/NLPCC corpora, PLUS pairwise margin
     ranking across BOTH same-reply `ctx_flip` pairs AND `pair_id` pragmatic contrast pairs!
  7. Zero-Leakage COLD-Dev Joint-OR Calibration (`--cal-cold-dev-fpr 0.045`) + aligned `event`
     surface floor (`>= 0.62`).
  8. Hot-VRAM `.npz` soft-target export 100% compatible with `zhtone/gemini_train.py`
     (`--v13-external-kd-npz` for base `N=120,415`, plus `--score-pack` for `v14_pragmatics_pack`
     and `@data-lab`'s Pareto-balanced MIT LCCC mix `.jsonl`/`.jsonl.gz`!).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.special import expit, softmax
from transformers import AutoConfig, AutoModel, AutoTokenizer

from scripts.v12_arch.losses_kd_v13 import (
    calibrate_host_and_surf_v13,
    ctx_flip_margin_loss,
    fit_platt_regularized,
    surf_ctx_invariance_loss,
)
from scripts.v13_frontier.common_v13 import (
    NAT_OFF_SOURCES,
    OVERT_SURFACE_RE,
    compute_cloak_alignment_loss,
    compute_pos_weights,
    compute_v13_supervised_loss,
    evaluate_val_composite,
)
from scripts.v13_frontier.data_schema import (
    FORBIDDEN_PROVENANCE_PATTERNS,
    V13Record,
    validate_provenance,
)
from scripts.v13_frontier.kd_semisup_mine import _apply_domain_platt, compute_rows_sha1
from zhtone.data import LABELS, Row, norm
from zhtone.gemini_train import (
    buckets,
    fit_platt,
    fit_temperature,
    load_all_corpora,
    make_labels_array,
    max_margin_threshold,
    sample_epoch_indices,
    threshold_for_fpr,
)

# ---------------------------------------------------------------------------
# 1. Commercial-Clean License & Provenance Guardrails (100% Apache-2.0 / MIT)
# ---------------------------------------------------------------------------

ALLOWED_V14_BASE_PATTERNS = (
    r"^qwen/qwen3-(?:embedding-)?(?:0\.6b|1\.7b|4b|8b|14b|32b)(?:-[a-z0-9._-]+)?$",
    r"^qwen/qwen2\.5-(?:0\.5b|1\.5b|7b|14b)(?:-[a-z0-9._-]+)?$",
    r"^(?:.*/)?qwen3-(?:emb-)?(?:0\.6b|1\.7b|4b|8b|14b|32b)(?:-[a-z0-9._-]+)?$",
)

DISQUALIFIED_BASE_PATTERNS = (
    r"qwen2\.5-3b",
    r"deepseek",
    r"cc[-_\s]?by[-_\s]?nc",
    r"non[-_\s]?commercial",
    r"research[-_\s]?only",
    r"jina-embeddings-v3",
    r"llama",
)

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def assert_commercial_clean_base(base_id: str) -> None:
    low = str(base_id or "").strip().lower()
    if not low:
        raise ValueError("Empty base model ID")
    for bad in DISQUALIFIED_BASE_PATTERNS:
        if re.search(bad, low):
            raise ValueError(f"Blocked non-commercial / forbidden base model: {base_id!r} (matched {bad!r})")
    if not any(re.search(pat, low) for pat in ALLOWED_V14_BASE_PATTERNS):
        raise ValueError(
            f"Base model {base_id!r} is not on the verified Apache-2.0 Qwen3/Qwen2.5 allowlist. "
            f"Verify Apache-2.0 license before adding!"
        )


# ---------------------------------------------------------------------------
# 2. Quote #2 Emoji-Preserving Safe CJK Separator Normalization & Packing
# ---------------------------------------------------------------------------

_ZW_NON_ZWJ_RE = re.compile(r"[\u200b\u200c\u2060\ufeff\u00ad]")
_ZWJ_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff])\u200d|\u200d(?=[\u4e00-\u9fff])")
# Matches >=2 consecutive single-Hanzi separator links (e.g. 真/是/个/大/傻/福, 真·是·个·大·傻·福, 大/啥/笔)
# while leaving 2-item slashes (男/女, 早/晚), multi-char terms (性价比/体验, 张三·李四·王五),
# dates (2026/12/22), ratios (3/5), Latin (A/B/C), and URLs 100% untouched!
_CJK_PUNCT_SEP_RE = re.compile(
    r"[\u4e00-\u9fff](?:[ \t\u3000]*[/／·•・∙‧|｜.][ \t\u3000]*[\u4e00-\u9fff]){2,}"
)
_CJK_PUNCT_STRIP_RE = re.compile(r"[ \t\u3000]*[/／·•・∙‧|｜.][ \t\u3000]*")
_CJK_SPACE_SEP_RE = re.compile(
    r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?:[ \t\u3000]+[\u4e00-\u9fff]){2,}(?![\u4e00-\u9fff])"
)
_CJK_SPACE_STRIP_RE = re.compile(r"[ \t\u3000]+")


def clean_v14_llm_text(text: str) -> str:
    """Preserve native UTF-8 emojis (incl. ZWJ sequences like 🤦‍♂️) & CJK Ext-B for Qwen3 BPE
    while applying Quote #2 safe CJK obfuscation-separator folding + enclosed CJK NFKC.
    """
    if not isinstance(text, str):
        return ""
    if len(text) > 8000:
        text = text[:4000] + " " + text[-4000:]
    out = _ZW_NON_ZWJ_RE.sub("", text)
    out = _ZWJ_CJK_RE.sub("", out)
    out = "".join(
        unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch
        for ch in out
    )
    out = _CJK_PUNCT_SEP_RE.sub(lambda m: _CJK_PUNCT_STRIP_RE.sub("", m.group(0)), out)
    out = _CJK_SPACE_SEP_RE.sub(lambda m: _CJK_SPACE_STRIP_RE.sub("", m.group(0)), out)
    out = re.sub(r"[ \t\u3000]+", " ", out).strip()
    return out


def _clip_ids_head_tail(ids: list[int], budget: int) -> list[int]:
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return ids
    head = budget // 2
    tail = budget - head
    return ids[:head] + ids[-tail:] if tail > 0 else ids[:head]


def pack_v14_llm_inputs(
    tok,
    replies: Sequence[str],
    contexts: Sequence[Optional[str]],
    earlier: Optional[Sequence[Sequence[str]]] = None,
    *,
    domains: Optional[Sequence[str]] = None,
    max_len: int = 320,
    cldr_emoji: bool = True,
) -> list[tuple[list[int], list[int], list[int], float]]:
    """Build role-separated Context-Before-Reply inputs with exact token-level `reply_mask` & `ctx_mask`."""
    n = len(replies)
    if earlier is None:
        earlier = [() for _ in range(n)]
    if domains is None:
        domains = ["social" if (contexts[i] and str(contexts[i]).strip()) else "standalone" for i in range(n)]

    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    extra_special = (1 if bos_id is not None else 0) + (1 if eos_id is not None else 0)
    budget = max(32, int(max_len) - extra_special)

    out: list[tuple[list[int], list[int], list[int], float]] = []
    for i in range(n):
        rep = clean_v14_llm_text(replies[i] or "")
        prev = clean_v14_llm_text(contexts[i] or "") if contexts[i] is not None else ""
        ear_list = [clean_v14_llm_text(x) for x in (earlier[i] or ()) if str(x).strip()]
        dom = domains[i]

        if dom == "event":
            ctx_str = f"背景：{prev}\n" if prev else ""
            role_tag = "话语："
        elif prev or ear_list:
            parts = []
            if ear_list:
                parts.append(f"前文：{' | '.join(ear_list[-2:])}")
            if prev:
                parts.append(f"上文：{prev}")
            ctx_str = "\n".join(parts) + "\n"
            role_tag = "回复："
        else:
            ctx_str = ""
            role_tag = "评论："

        ctx_ids = tok.encode(ctx_str, add_special_tokens=False) if ctx_str else []
        tag_ids = tok.encode(role_tag, add_special_tokens=False)
        rep_ids = tok.encode(rep, add_special_tokens=False)
        if not rep_ids:
            rep_ids = [eos_id if eos_id is not None else 0]

        ctx_reserve = min(len(ctx_ids), max(0, budget // 2 - len(tag_ids))) if ctx_ids else 0
        rep_budget = max(24, budget - len(tag_ids) - ctx_reserve)
        rep_ids = _clip_ids_head_tail(rep_ids, rep_budget)
        ctx_budget = max(0, budget - len(tag_ids) - len(rep_ids))
        ctx_ids = _clip_ids_head_tail(ctx_ids, ctx_budget) if ctx_ids else []
        has_ctx = 1.0 if len(ctx_ids) > 0 else 0.0

        ids: list[int] = []
        r_mask: list[int] = []
        c_mask: list[int] = []
        if bos_id is not None:
            ids.append(int(bos_id))
            r_mask.append(0)
            c_mask.append(0)
        if ctx_ids:
            ids.extend(ctx_ids)
            r_mask.extend([0] * len(ctx_ids))
            c_mask.extend([1] * len(ctx_ids))
        ids.extend(tag_ids)
        r_mask.extend([0] * len(tag_ids))
        c_mask.extend([0] * len(tag_ids))
        ids.extend(rep_ids)
        r_mask.extend([1] * len(rep_ids))
        c_mask.extend([0] * len(rep_ids))
        if eos_id is not None:
            ids.append(int(eos_id))
            r_mask.append(0)
            c_mask.append(0)
        out.append((ids, r_mask, c_mask, has_ctx))
    return out


def is_event_row(r: Row) -> bool:
    return r.source in ("event_synth", "v13_llm_cf_event")


def pack_v14_llm_rows(tok, rows: Sequence[Row], *, max_len: int = 320, cldr_emoji: bool = True):
    replies = [r.reply for r in rows]
    contexts = [r.previous for r in rows]
    earlier = [r.earlier for r in rows]
    domains = [
        "event" if is_event_row(r) else ("social" if (r.previous.strip() or r.earlier) else "standalone")
        for r in rows
    ]
    return pack_v14_llm_inputs(tok, replies, contexts, earlier, domains=domains, max_len=max_len, cldr_emoji=cldr_emoji)


def collate_v14_llm_packed(items, pad_token_id: int, device):
    w = max(len(x[0]) for x in items)
    b = len(items)
    ids = np.full((b, w), int(pad_token_id), dtype=np.int64)
    attn_mask = np.zeros((b, w), dtype=np.int64)
    r_mask = np.zeros((b, w), dtype=np.float32)
    c_mask = np.zeros((b, w), dtype=np.float32)
    has_ctx = np.zeros((b, 1), dtype=np.float32)
    last_idx = np.zeros((b,), dtype=np.int64)
    for i, (seq, rm, cm, hc) in enumerate(items):
        L = len(seq)
        ids[i, :L] = seq
        attn_mask[i, :L] = 1
        r_mask[i, :L] = rm
        c_mask[i, :L] = cm
        has_ctx[i, 0] = hc
        last_idx[i] = max(0, L - 1)
    return (
        torch.from_numpy(ids).to(device),
        torch.from_numpy(attn_mask).to(device),
        torch.from_numpy(r_mask).to(device),
        torch.from_numpy(c_mask).to(device),
        torch.from_numpy(has_ctx).to(device),
        torch.from_numpy(last_idx).to(device),
    )


# ---------------------------------------------------------------------------
# 3. Pure-PyTorch LoRA (BF16 + 4-bit NF4 QLoRA compatible) & V14 Architecture
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper compatible with nn.Linear AND bnb Linear4bit."""

    def __init__(self, base_linear: nn.Module, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / max(1, self.r)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        in_f = int(base_linear.in_features)
        out_f = int(base_linear.out_features)
        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xd = self.drop(x)
        a = self.lora_A.to(dtype=xd.dtype, device=xd.device)
        b = self.lora_B.to(dtype=xd.dtype, device=xd.device)
        delta = F.linear(F.linear(xd, a), b) * self.scaling
        return out + delta.to(dtype=out.dtype)


def inject_lora(
    module: nn.Module,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> int:
    """Recursively wrap matching nn.Linear / bnb Linear4bit modules with LoRALinear."""
    target_set = set(target_names)
    wrapped = 0
    for child_name, child in list(module.named_children()):
        is_lin = isinstance(child, nn.Linear) or (
            hasattr(child, "in_features") and hasattr(child, "out_features") and child.__class__.__name__.startswith("Linear")
        )
        if is_lin and child_name in target_set:
            setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
        elif not isinstance(child, LoRALinear):
            wrapped += inject_lora(child, target_names=target_names, r=r, alpha=alpha, dropout=dropout)
    return wrapped


def load_v14_backbone(
    model_path_or_id: str,
    *,
    dtype: Optional[torch.dtype] = None,
    qlora_4bit: bool = False,
    device: Optional[torch.device] = None,
    attn_implementation: Optional[str] = None,
    trust_remote_code: bool = False,
):
    """Load HF AutoModel in BF16/FP32 or 4-bit NF4 QLoRA (transformers 4.x & 5.x compatible)."""
    kw: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    if qlora_4bit:
        from transformers import BitsAndBytesConfig

        compute_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dt,
        )
        kw["quantization_config"] = bnb_cfg
        dev_idx = 0 if (device is None or device.index is None) else int(device.index)
        kw["device_map"] = {"": dev_idx}
        return AutoModel.from_pretrained(model_path_or_id, **kw)

    if dtype is not None:
        try:
            return AutoModel.from_pretrained(model_path_or_id, dtype=dtype, **kw)
        except TypeError:
            return AutoModel.from_pretrained(model_path_or_id, torch_dtype=dtype, **kw)
    return AutoModel.from_pretrained(model_path_or_id, **kw)


class V14LLMPragmaticsNet(nn.Module):
    """Yanwai v14 Super-Teacher: 8B/14B Apache-2.0 LLM + Salience-Gated Anti-Dilution Pooling
    + Context-Gated Zero-Init `sarc -> impl` Residual Bridge + Reply-Pure Surface Branch.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        attn_mode: str = "causal",
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        lora_dropout: float = 0.05,
        lora_targets: tuple[str, ...] = DEFAULT_LORA_TARGETS,
        pool_dim: int = 1024,
        head_dim: int = 512,
        dropout: float = 0.15,
        top_k_layers: int = 6,
        sharp_temp: float = 0.5,
        use_hint: bool = False,
        hint_dim: int = 256,
        reply_pure_surf: bool = True,
        qlora_4bit: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.pool_dim = int(min(pool_dim, self.hidden_size))
        self.attn_mode = str(attn_mode).lower().strip()
        if self.attn_mode not in ("causal", "bidirectional"):
            raise ValueError(f"Unsupported attn_mode: {attn_mode}")
        self.head_dim = int(head_dim)
        self.top_k_layers = max(1, int(top_k_layers))
        self.sharp_temp = float(max(0.15, sharp_temp))
        self.use_v13_hint = bool(use_hint)
        self.reply_pure_surf = bool(reply_pure_surf)
        self.qlora_4bit = bool(qlora_4bit)
        self.num_sarc_heads = 3
        self.num_host_heads = 3
        self.has_surface_head = True

        # Freeze entire backbone first, then inject trainable LoRA adapters
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.n_lora_wrapped = 0
        if lora_r > 0:
            self.n_lora_wrapped = inject_lora(
                self.backbone,
                target_names=lora_targets,
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )

        if self.attn_mode == "bidirectional":
            self._apply_bidirectional_flags()

        # Learnable Top-K (K=6) layer mix initialized favoring top layer
        init_lw = torch.zeros(self.top_k_layers, dtype=torch.float32)
        init_lw[-1] = 1.0
        self.layer_logits = nn.Parameter(init_lw)

        # Shared token bottleneck (keeps head params lean ~10M even at hidden=4096/5120!)
        self.tok_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.pool_dim),
            nn.GELU(),
        )

        # Attention & Salience queries operate directly on full LLM hidden states
        # 3 reply queries: [0]=surf, [1]=prag, [2]=sharp anti-dilution clause query
        self.reply_q = nn.Linear(self.hidden_size, 3)
        self.ctx_q = nn.Linear(self.hidden_size, 1)
        # Anti-dilution salience gate: learns to pass sharp sarcastic clauses & mute polite filler
        self.sal_gate_proj = nn.Linear(self.hidden_size, 1)

        # Pooled features in pool_dim: [h_eos, h_r_surf, h_r_prag, h_r_sharp, h_r_sal, h_c, diff, prod, has_ctx]
        in_dim = self.pool_dim * 8 + 1
        self.feat_norm = nn.LayerNorm(in_dim)
        self.feat_proj = nn.Sequential(
            nn.Linear(in_dim, self.head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.head_dim),
        )

        d = self.head_dim
        self.sarc_proj = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.sarc_head = nn.Linear(d // 2, 3)

        if self.reply_pure_surf:
            # Reply-pure surface branch (ZERO h_c / diff / prod / h_eos -> zero toxic context bleed!)
            surf_in = self.pool_dim * 3
            self.surf_norm = nn.LayerNorm(surf_in)
            self.surf_proj = nn.Sequential(nn.Linear(surf_in, d // 2), nn.GELU(), nn.Dropout(dropout))
        else:
            self.surf_norm = None
            self.surf_proj = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.surf_head = nn.Linear(d // 2, 1)

        self.host_proj = nn.Sequential(nn.Linear(d + d, d // 2), nn.GELU(), nn.Dropout(dropout))
        # Zero-init sarc -> host representation residual + context-gated positive logit bridge
        self.sarc_to_host_res = nn.Linear(d // 2, d // 2)
        nn.init.zeros_(self.sarc_to_host_res.weight)
        nn.init.zeros_(self.sarc_to_host_res.bias)
        self.sarc_host_gate = nn.Linear(d + d // 2, 3)
        nn.init.zeros_(self.sarc_host_gate.weight)
        nn.init.constant_(self.sarc_host_gate.bias, -2.0)  # ~0.12 initial gate, learns to open on hostile sarcasm
        self.host_head = nn.Linear(d // 2, 3)

        self.emo_proj = nn.Sequential(nn.Linear(d + 3 * (d // 2), d // 2), nn.GELU(), nn.Dropout(dropout))
        self.emo_head = nn.Linear(d // 2, len(LABELS))

        if self.use_v13_hint:
            self.hint_proj = nn.Sequential(nn.Linear(d, hint_dim), nn.LayerNorm(hint_dim))
        else:
            self.hint_proj = None

        self.last_hint: Optional[torch.Tensor] = None
        self.last_reply_vec: Optional[torch.Tensor] = None

    def move_to_device(self, device: torch.device):
        """Device transfer safe for BOTH BF16 models and 4-bit bitsandbytes quantized backbones."""
        if not self.qlora_4bit:
            return self.to(device)
        # Backbone is already placed on device by bitsandbytes device_map; move LoRA params & all head modules
        for mod in self.backbone.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.data = mod.lora_A.data.to(device)
                mod.lora_B.data = mod.lora_B.data.to(device)
        for name, child in self.named_children():
            if name != "backbone":
                child.to(device)
        self.layer_logits.data = self.layer_logits.data.to(device)
        return self

    def _apply_bidirectional_flags(self):
        for mod in self.backbone.modules():
            if hasattr(mod, "is_causal"):
                try:
                    mod.is_causal = False
                except Exception:
                    pass

    @torch.no_grad()
    def verify_attention_mode(self, device, vocab_size: int = 100) -> dict[str, float]:
        """Runtime self-test proving causal vs bidirectional attention works cleanly under real dtype."""
        was_training = self.training
        self.eval()
        ids = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 0, 0]], dtype=torch.long, device=device)
        ids = ids.clamp(max=max(10, vocab_size - 1))
        mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long, device=device)
        ids_pert = ids.clone()
        ids_pert[0, 3] = min(9, max(2, vocab_size - 2))
        ids_pad = ids.clone()
        ids_pad[0, 4] = min(8, max(2, vocab_size - 3))

        use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                h1 = self._encode_hidden(ids, mask)
                h2 = self._encode_hidden(ids_pert, mask)
                h3 = self._encode_hidden(ids_pad, mask)
        else:
            h1 = self._encode_hidden(ids, mask)
            h2 = self._encode_hidden(ids_pert, mask)
            h3 = self._encode_hidden(ids_pad, mask)

        if not (torch.isfinite(h1).all() and torch.isfinite(h2).all() and torch.isfinite(h3).all()):
            raise RuntimeError(f"Attention self-test produced non-finite hidden states (mode={self.attn_mode})!")
        future_diff = float((h1[0, 0] - h2[0, 0]).abs().max().item())
        pad_diff = float((h1[0, 0] - h3[0, 0]).abs().max().item())
        if was_training:
            self.train()
        if self.attn_mode == "bidirectional" and future_diff < 1e-4:
            raise RuntimeError(
                f"Bidirectional attention self-test FAILED (tok0 diff when tok3 changed = {future_diff:.2e})."
            )
        if self.attn_mode == "causal" and future_diff > 1e-3:
            raise RuntimeError(f"Causal attention self-test FAILED (future leak = {future_diff:.2e})!")
        if pad_diff > 1e-3:
            raise RuntimeError(f"Pad masking self-test FAILED (pad leak = {pad_diff:.2e})!")
        return {"future_to_tok0_diff": future_diff, "pad_to_tok0_diff": pad_diff}

    def enable_gradient_checkpointing(self):
        if hasattr(self.backbone, "config"):
            self.backbone.config.use_cache = False
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.backbone.gradient_checkpointing_enable()

    def _encode_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        pos_ids = torch.arange(L, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, L)
        if self.attn_mode == "bidirectional":
            if torch.is_autocast_enabled():
                mask_dtype = torch.get_autocast_dtype(input_ids.device.type)
            else:
                mask_dtype = torch.bfloat16 if (input_ids.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            min_val = torch.finfo(mask_dtype).min
            attn_in = torch.zeros((B, 1, L, L), dtype=mask_dtype, device=input_ids.device)
            attn_in = attn_in.masked_fill(attention_mask[:, None, None, :] == 0, min_val)
        else:
            attn_in = attention_mask

        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attn_in,
            position_ids=pos_ids,
            output_hidden_states=(self.top_k_layers > 1),
            use_cache=False,
            return_dict=True,
        )
        if self.top_k_layers > 1 and out.hidden_states is not None:
            k = min(self.top_k_layers, len(out.hidden_states))
            w = F.softmax(self.layer_logits[-k:], dim=0)
            # Per-layer LayerNorm BEFORE mixing: in Qwen3-8B, only hidden_states[-1] passed final RMSNorm,
            # while layers -2..-6 have 10x-50x larger outlier norms! Normalizing each layer prevents blowup.
            h = sum(w[j] * F.layer_norm(out.hidden_states[-k + j].float(), (self.hidden_size,)) for j in range(k))
        else:
            h = F.layer_norm(out.last_hidden_state.float(), (self.hidden_size,))
        return h

    def _masked_attn_pool(self, h: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        has_any = (mask.sum(dim=1, keepdim=True) > 0.5).float()
        masked_scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e4)
        w = F.softmax(masked_scores, dim=1) * mask.unsqueeze(-1)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        pooled = torch.einsum("blq,bld->bqd", w, h)
        return pooled * has_any.unsqueeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        reply_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        has_ctx: torch.Tensor,
        last_idx: torch.Tensor,
        return_aux: bool = False,
    ):
        h_raw = self._encode_hidden(input_ids, attention_mask)  # [B, L, H] float32
        h = self.tok_proj(h_raw)  # [B, L, D_pool] float32
        B = h.size(0)
        b_idx = torch.arange(B, device=h.device)
        h_eos = h[b_idx, last_idx.clamp(max=h.size(1) - 1)]

        # 3 reply queries (standard surf/prag + sharp-temperature anti-dilution query)
        r_scores = self.reply_q(h_raw)  # [B, L, 3]
        r_scores_scaled = torch.stack(
            [r_scores[:, :, 0], r_scores[:, :, 1], r_scores[:, :, 2] / self.sharp_temp],
            dim=-1,
        ).clamp(-30.0, 30.0)
        r_pooled = self._masked_attn_pool(h, r_scores_scaled, reply_mask)  # [B, 3, D_pool]
        h_r_surf = r_pooled[:, 0, :]
        h_r_prag = r_pooled[:, 1, :]
        h_r_sharp = r_pooled[:, 2, :]

        # Anti-dilution salience-gated reply max-pool
        rm_f = reply_mask.float().unsqueeze(-1)  # [B, L, 1]
        has_r = (rm_f.sum(dim=1) > 0.5).float()
        sal_gate = torch.sigmoid(self.sal_gate_proj(h_raw).clamp(-15.0, 15.0))  # [B, L, 1]
        h_sal_seq = h * sal_gate
        h_r_sal = h_sal_seq.masked_fill(rm_f < 0.5, -1e4).max(dim=1).values * has_r

        # Context attention pooling & reply-context interaction
        c_scores = self.ctx_q(h_raw).clamp(-30.0, 30.0)  # [B, L, 1]
        h_c = self._masked_attn_pool(h, c_scores, ctx_mask)[:, 0, :]
        hc = has_ctx.float()
        h_c = h_c * hc
        diff = (h_r_prag - h_c) * hc
        prod = (h_r_prag * h_c) * hc

        feats = torch.cat([h_eos, h_r_surf, h_r_prag, h_r_sharp, h_r_sal, h_c, diff, prod, hc], dim=-1)
        base = self.feat_proj(self.feat_norm(feats))

        sarc_h = self.sarc_proj(base)
        sarc_logits = self.sarc_head(sarc_h)  # [B, 3]

        if self.reply_pure_surf and self.surf_norm is not None:
            r_mean = (h * rm_f).sum(dim=1) / rm_f.sum(dim=1).clamp(min=1.0)
            r_max = h.masked_fill(rm_f < 0.5, -1e4).max(dim=1).values * has_r
            surf_in_vec = self.surf_norm(torch.cat([h_r_surf, r_mean, r_max], dim=-1))
            surf_h = self.surf_proj(surf_in_vec)
        else:
            surf_h = self.surf_proj(base)
        surf_logit = self.surf_head(surf_h).squeeze(-1)  # [B]

        # Context-gated zero-init sarc -> impl pragmatic residual bridge
        host_h_raw = self.host_proj(torch.cat([base, sarc_h, surf_h], dim=-1))
        host_h = host_h_raw + self.sarc_to_host_res(sarc_h)
        bridge_gate = torch.sigmoid(self.sarc_host_gate(torch.cat([base, sarc_h], dim=-1)))
        host_logits = self.host_head(host_h) + bridge_gate * F.relu(sarc_logits)

        emo_h = self.emo_proj(torch.cat([base, sarc_h, host_h, surf_h], dim=-1))
        emo_logits = self.emo_head(emo_h)  # [B, 7]

        if return_aux:
            self.last_reply_vec = F.normalize(base, dim=-1)
            self.last_hint = self.hint_proj(base) if self.hint_proj is not None else None
        else:
            self.last_reply_vec = None
            self.last_hint = None

        return emo_logits, sarc_logits, host_logits, surf_logit

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items() if k in keep}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        bad_missing = [k for k in missing if k in trainable]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"V14LLMPragmaticsNet load mismatch: missing_trainable={bad_missing[:8]}, unexpected={unexpected[:8]}"
            )


class V14LLMPragmaticsPredictor:
    """Drop-in GeminiPredictor-compatible wrapper for v14 Super-Teacher checkpoints (BF16 or 4-bit)."""

    def __init__(
        self,
        folder: str | Path,
        device: str = "auto",
        base_override: Optional[str] = None,
        qlora_4bit: Optional[bool] = None,
    ):
        self.folder = Path(folder)
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.meta = json.loads((self.folder / "metadata.json").read_text(encoding="utf-8"))
        self.cldr_emoji = bool(self.meta.get("cldr_emoji", True))
        self.max_length = int(self.meta.get("max_length", 320))

        base_src = base_override or self.meta.get("base_local_path") or self.meta["base_model_id"]
        if base_override is None and not Path(base_src).exists():
            base_src = self.meta["base_model_id"]
        use_4bit = bool(self.meta.get("qlora_4bit", False)) if qlora_4bit is None else bool(qlora_4bit)
        if self.device.type != "cuda":
            use_4bit = False

        self.tok = AutoTokenizer.from_pretrained(str(self.folder), trust_remote_code=False)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token

        if self.device.type == "cuda":
            major_cc = torch.cuda.get_device_capability(0)[0]
            base_dtype = torch.bfloat16 if (major_cc >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        else:
            base_dtype = torch.float32

        attn_mode_meta = str(self.meta.get("attn_mode", "causal")).lower().strip()
        backbone = load_v14_backbone(
            base_src,
            dtype=base_dtype,
            qlora_4bit=use_4bit,
            device=self.device,
            attn_implementation=("sdpa" if attn_mode_meta == "bidirectional" else None),
        )
        cfg = backbone.config
        self.net = V14LLMPragmaticsNet(
            backbone,
            hidden_size=int(cfg.hidden_size),
            attn_mode=self.meta.get("attn_mode", "causal"),
            lora_r=int(self.meta.get("lora_r", 32)),
            lora_alpha=float(self.meta.get("lora_alpha", 64.0)),
            lora_dropout=0.0,
            lora_targets=tuple(self.meta.get("lora_targets", DEFAULT_LORA_TARGETS)),
            pool_dim=int(self.meta.get("pool_dim", 1024)),
            head_dim=int(self.meta.get("head_dim", 512)),
            dropout=0.0,
            top_k_layers=int(self.meta.get("top_k_layers", 6)),
            sharp_temp=float(self.meta.get("sharp_temp", 0.5)),
            use_hint=bool(self.meta.get("use_v13_hint", False)),
            reply_pure_surf=bool(self.meta.get("reply_pure_surf", True)),
            qlora_4bit=use_4bit,
        )
        sd = load_file(str(self.folder / "model.safetensors"))
        self.net.load_trainable_state_dict(sd)
        self.net.move_to_device(self.device)
        self.net.eval()

    def _domain_for(self, domain, previous):
        if domain is not None:
            return domain
        if previous is None or not str(previous).strip():
            return "standalone"
        return "social"

    @torch.inference_mode()
    def eval_logits_packed(self, packed, batch_size: int = 48, return_hints: bool = False):
        return eval_v14_llm_logits(
            self.net,
            packed,
            int(self.tok.pad_token_id if self.tok.pad_token_id is not None else 0),
            self.device,
            batch_size=batch_size,
            return_hints=return_hints,
            log_progress=(len(packed) >= 10000),
        )

    @torch.inference_mode()
    def score_batch(self, replies, contexts, domain=None, earlier=None, batch_size=48, return_surface=False):
        n = len(replies)
        if earlier is None:
            earlier = [() for _ in range(n)]
        domains = [self._domain_for(domain, contexts[i]) for i in range(n)]
        packed = pack_v14_llm_inputs(
            self.tok,
            replies,
            contexts,
            earlier,
            domains=domains,
            max_len=self.max_length,
            cldr_emoji=self.cldr_emoji,
        )
        emo_all, sarc_all, host_all, surf_all = self.eval_logits_packed(packed, batch_size=batch_size, return_hints=False)

        cal = self.meta["calibration"]
        e_probs = softmax(emo_all.astype(np.float64) / cal["emotion_temperature"], axis=1)
        s_probs = np.empty((n,), dtype=np.float64)
        h_probs = np.empty((n,), dtype=np.float64)
        surf_probs = np.empty((n,), dtype=np.float64)
        surf_cal_map = cal.get("surface_hostile") or {}
        for i in range(n):
            d = domains[i]
            if d in ("standalone", "weibo-irony"):
                s_idx, h_idx = 0, 0
            elif d == "event":
                s_idx, h_idx = 2, 2
            else:
                s_idx, h_idx = 1, 1
            sc = cal["sarcasm"].get(d, cal["sarcasm"]["social"])
            hc = cal["hostility"].get(d, cal["hostility"]["standalone"])
            fc = surf_cal_map.get(d, surf_cal_map.get("standalone", [1.0, 0.0]))
            s_probs[i] = expit(float(sarc_all[i, s_idx]) * sc[0] + sc[1])
            h_probs[i] = expit(float(host_all[i, h_idx]) * hc[0] + hc[1])
            surf_probs[i] = expit(float(surf_all[i]) * fc[0] + fc[1])
        if return_surface:
            return e_probs, s_probs, h_probs, surf_probs
        return e_probs, s_probs, h_probs

    def predict(
        self,
        reply=None,
        previous=None,
        profile=None,
        domain=None,
        earlier=None,
        *,
        context=None,
        event=None,
    ):
        if event is not None or context is not None:
            if reply is None:
                reply = event
            if previous is None:
                previous = context
            if domain is None:
                domain = "event"
        if reply is None:
            raise ValueError("Provide `reply` (or `event` for event mode).")
        d = self._domain_for(domain, previous)
        p_sarc = profile or self.meta["default_profiles"].get(d, "balanced")
        p_host = profile or self.meta.get("default_hostility_profiles", {}).get(d, "balanced")
        p_surf = profile or self.meta.get("default_surface_profiles", {}).get(d, "balanced")
        e, s, h, f = self.score_batch(
            [reply],
            ["" if previous is None else previous],
            domain=d,
            earlier=[() if earlier is None else tuple(earlier)],
            return_surface=True,
        )
        th_s = self.meta["thresholds"]["sarcasm"].get(d, self.meta["thresholds"]["sarcasm"]["social"])[p_sarc]
        th_h = self.meta["thresholds"]["hostility"].get(d, self.meta["thresholds"]["hostility"]["standalone"])[p_host]
        th_f = self.meta["thresholds"]["surface_hostile"].get(d, self.meta["thresholds"]["surface_hostile"]["standalone"])[p_surf]
        s_key = "irony" if d == "weibo-irony" else "sarcasm"
        return {
            "emotions": dict(zip(LABELS, map(float, e[0]))),
            f"{s_key}_probability": float(s[0]),
            "implied_hostility_probability": float(h[0]),
            "surface_hostile_probability": float(f[0]),
            "flags": {
                s_key: bool(s[0] >= th_s),
                "implied_hostility": bool(h[0] >= th_h),
                "surface_hostile": bool(f[0] >= th_f),
            },
            "profile": profile or "domain-default",
            "domain": d,
            "profiles": {s_key: p_sarc, "implied_hostility": p_host, "surface_hostile": p_surf},
        }


# ---------------------------------------------------------------------------
# 4. Data Loading, Signals, Multi-Head Pragmatic Alignment & Calibration
# ---------------------------------------------------------------------------

class TrainableEMA:
    """Memory-lean EMA tracking ONLY trainable parameters (LoRA + pooling + bridge + heads)."""

    def __init__(self, model: nn.Module, decay: float = 0.996, keep_on_cpu: bool = False):
        self.decay = float(decay)
        self.keep_on_cpu = bool(keep_on_cpu)
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                t = p.detach().float().clone()
                self.shadow[n] = t.cpu() if self.keep_on_cpu else t

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if n in self.shadow:
                src = p.detach().float()
                if self.keep_on_cpu:
                    src = src.cpu()
                self.shadow[n].mul_(d).add_(src, alpha=1.0 - d)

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


def _iter_jsonl_lines(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield s
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield s


def load_v14_extra_packs(paths: Sequence[str | Path]) -> Tuple[List[Row], Dict[str, Any]]:
    """Load certified 100% Apache-2.0/MIT v14 pragmatic/invariance JSONL packs with strict
    provenance validation, cross-pack dedup, and BOTH ctx_flip + pair_id pragmatic contrast pairs.
    """
    rows: List[Row] = []
    recs_kept: List[Dict[str, Any]] = []
    soft_meta: Dict[str, Tuple[float, float]] = {}
    is_surface_map: Dict[str, int] = {}
    surf_uids: set[str] = set()
    covert_uids: set[str] = set()
    clean_reply_map: Dict[str, str] = {}
    seen_keys: set[tuple[str, str, str]] = set()
    per_file_stats: Dict[str, Dict[str, int]] = {}
    by_pair: Dict[str, List[int]] = defaultdict(list)

    for p_raw in paths:
        p = Path(p_raw)
        if not p.exists():
            raise FileNotFoundError(f"Missing --v14-extra-jsonl file: {p}")
        file_total, file_kept, file_dedup = 0, 0, 0
        for li, raw_line in enumerate(_iter_jsonl_lines(p)):
            file_total += 1
            obj = json.loads(raw_line)
            lic = str(obj.get("license", "Apache-2.0"))
            prov = str(obj.get("provenance", ""))
            err = validate_provenance(lic, prov)
            if err:
                raise ValueError(f"Commercial-clean guard BLOCKED row {p.name}:{li}: {err}")
            for bad in FORBIDDEN_PROVENANCE_PATTERNS:
                if re.search(bad, str(obj.get("source", "")).lower()) or re.search(bad, str(obj.get("subtype", "")).lower()):
                    raise ValueError(f"Blocked forbidden source/subtype in {p.name}:{li}: {obj.get('source')}/{obj.get('subtype')}")

            reply = str(obj.get("reply") or obj.get("text") or obj.get("utterance") or "").strip()
            if not reply:
                continue
            prev = str(obj.get("previous") or obj.get("context") or "").strip()
            earlier_raw = obj.get("earlier") or []
            if isinstance(earlier_raw, str):
                earlier = (earlier_raw.strip(),) if earlier_raw.strip() else ()
            else:
                earlier = tuple(str(x).strip() for x in earlier_raw if str(x).strip())

            dom = str(
                obj.get("domain")
                or ("event" if str(obj.get("source", "")).startswith("event") else ("social" if (prev or earlier) else "standalone"))
            ).lower().strip()
            is_ev = dom == "event" or str(obj.get("source", "")).endswith("_event")

            dedup_key = (dom, norm(prev), norm(reply))
            if dedup_key in seen_keys:
                file_dedup += 1
                continue
            seen_keys.add(dedup_key)

            uid = str(obj.get("uid") or f"v14x_{p.stem}_{li}")
            # Ensure globally unique UID even across multiple packs
            if uid in is_surface_map:
                uid = f"{uid}_{p.stem}_{li}"
            group = str(obj.get("group") or uid)
            emo_raw = obj.get("emotion", -1)
            emo = int(emo_raw) if isinstance(emo_raw, (int, float)) else -1
            sarc = int(obj.get("sarcasm", -1)) if obj.get("sarcasm") is not None else -1
            host = int(obj.get("hostility", -1)) if obj.get("hostility") is not None else -1
            is_sf = int(obj.get("is_surface", -1)) if obj.get("is_surface") is not None else -1
            soft_y = float(obj.get("soft_y", -1.0)) if obj.get("soft_y") is not None else -1.0
            row_w = float(obj.get("row_w", 1.0)) if obj.get("row_w") is not None else 1.0
            subtype = str(obj.get("subtype") or obj.get("category") or "v14_prag").strip()
            pair_id = str(obj.get("pair_id") or "").strip()

            source = "v13_llm_cf_event" if is_ev else "v13_llm_cf"
            row = Row(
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
            idx_local = len(rows)
            rows.append(row)
            recs_kept.append({"domain": dom, "pair_id": pair_id, "hostility": host, "sarcasm": sarc, "is_surface": is_sf})
            is_surface_map[uid] = is_sf
            if soft_y >= 0.0 or row_w != 1.0:
                soft_meta[uid] = (soft_y, row_w)
            if host == 1:
                if is_sf == 1:
                    surf_uids.add(uid)
                elif is_sf == 0:
                    covert_uids.add(uid)
            clean_rep = str(obj.get("clean_reply") or obj.get("clean_parent") or "").strip()
            if clean_rep and clean_rep != reply:
                clean_reply_map[uid] = clean_rep
            if pair_id:
                by_pair[f"{p.stem}::{pair_id}"].append(idx_local)
            file_kept += 1
        per_file_stats[p.name] = {"total": file_total, "kept": file_kept, "dedup": file_dedup}

    # Extract pair_id pairs: separate same-reply ctx_flip_pairs vs pragmatic contrast pairs
    ctx_flip_local: list[tuple[int, int, str, int]] = []
    prag_contrast_local: list[tuple[int, int, str, int]] = []
    for _, idxs in by_pair.items():
        if len(idxs) != 2:
            continue
        i0, i1 = idxs[0], idxs[1]
        r0, r1 = rows[i0], rows[i1]
        m0, m1 = recs_kept[i0], recs_kept[i1]
        dom_col0 = 2 if is_event_row(r0) else (1 if (r0.previous.strip() or r0.earlier) else 0)
        dom_col1 = 2 if is_event_row(r1) else (1 if (r1.previous.strip() or r1.earlier) else 0)
        if dom_col0 != dom_col1:
            continue
        same_rep = (norm(r0.reply) == norm(r1.reply)) and bool(r0.previous.strip() and r1.previous.strip())

        if {m0["hostility"], m1["hostility"]} == {0, 1}:
            pi, ni = (i0, i1) if m0["hostility"] == 1 else (i1, i0)
            pm = m0 if m0["hostility"] == 1 else m1
            kind = "surf" if pm["is_surface"] == 1 else "host"
            if same_rep:
                ctx_flip_local.append((pi, ni, "host", dom_col0))
            else:
                prag_contrast_local.append((pi, ni, kind, dom_col0))
        if {m0["sarcasm"], m1["sarcasm"]} == {0, 1}:
            pi, ni = (i0, i1) if m0["sarcasm"] == 1 else (i1, i0)
            if same_rep:
                ctx_flip_local.append((pi, ni, "sarc", dom_col0))
            else:
                prag_contrast_local.append((pi, ni, "sarc", dom_col0))

    meta = {
        "n_rows": len(rows),
        "per_file": per_file_stats,
        "soft_meta": soft_meta,
        "is_surface_map": is_surface_map,
        "surf_uids": surf_uids,
        "covert_uids": covert_uids,
        "clean_reply_map": clean_reply_map,
        "ctx_flip_local": ctx_flip_local,
        "prag_contrast_local": prag_contrast_local,
        "domain_counts": dict(Counter(m["domain"] for m in recs_kept)),
        "hostility_counts": dict(Counter(m["hostility"] for m in recs_kept)),
        "sarcasm_counts": dict(Counter(m["sarcasm"] for m in recs_kept)),
    }
    return rows, meta


def build_v14_training_signals(
    all_train: list[Row],
    corpora: dict[str, Any],
    extra_meta: Optional[dict[str, Any]] = None,
    extra_offset: int = 0,
) -> dict[str, Any]:
    """Build exact 9-column v14 label matrix, soft targets, surf/covert priors, ctx_flip pairs,
    pragmatic contrast pairs, and Clean<->Cloak pair indices.
    """
    is_surface_map = (extra_meta or {}).get("is_surface_map") or None
    train_y = make_labels_array(
        all_train,
        mask_cmma_sarc_joy=True,
        split_host_ctx=True,
        unstarved_noisy_or=True,
        v13_is_surface_map=is_surface_map,
    )
    train_is_cold = np.array([r.source.startswith("cold_") for r in all_train], dtype=np.bool_)
    train_is_event = np.array([is_event_row(r) for r in all_train], dtype=np.bool_)
    train_is_prag_benign = np.array(
        [r.source in ("contrastive", "event_synth", "v13_llm_cf", "v13_llm_cf_event") for r in all_train],
        dtype=np.bool_,
    )

    soft_meta_map = dict(corpora.get("soft_meta") or {})
    if extra_meta and extra_meta.get("soft_meta"):
        soft_meta_map.update(extra_meta["soft_meta"])
    clean_reply_map = dict(corpora.get("clean_reply_map") or {})
    if extra_meta and extra_meta.get("clean_reply_map"):
        clean_reply_map.update(extra_meta["clean_reply_map"])
    extra_surf_uids = (extra_meta or {}).get("surf_uids") or set()
    extra_covert_uids = (extra_meta or {}).get("covert_uids") or set()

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
        if r.uid in extra_surf_uids:
            train_is_surf[i] = True
        elif r.uid in extra_covert_uids:
            train_is_covert[i] = True
        elif r.source in NAT_OFF_SOURCES:
            ref_txt = clean_txt if clean_txt is not None else r.reply
            conf_pos = (train_soft_y[i] < 0.0) or (train_soft_y[i] >= 0.70)
            is_sf_p = r.subtype.startswith("swsr_surf_") or (conf_pos and bool(OVERT_SURFACE_RE.search(ref_txt)))
            if is_sf_p:
                train_is_surf[i] = True
            elif r.source.startswith("swsr_") and (r.subtype.startswith("swsr_impl_") or r.subtype == "swsr_MA"):
                train_is_covert[i] = True

    # 1. Same-reply context-flip pairs:
    #    (a) Honor ALL explicit pair_id ctx_flip pairs from v14_extra FIRST (exact scenario pairing!)
    #    (b) For all remaining rows sharing (is_ev, norm(reply)), pair ALL zip(pos, neg) instead of [0] only!
    ctx_flip_pairs: list[tuple[int, int, str, int]] = []
    seen_cf: set[tuple[int, int, str, int]] = set()
    paired_via_pid: set[int] = set()

    if extra_meta:
        for pi, ni, kind, col in extra_meta.get("ctx_flip_local", []):
            g_pi, g_ni = extra_offset + pi, extra_offset + ni
            tup = (g_pi, g_ni, kind, col)
            if tup not in seen_cf:
                ctx_flip_pairs.append(tup)
                seen_cf.add(tup)
                paired_via_pid.add(g_pi)
                paired_via_pid.add(g_ni)

    by_rep = defaultdict(list)
    for i, r in enumerate(all_train):
        if i in paired_via_pid:
            continue
        if r.previous.strip() and r.source in ("contrastive", "event_synth", "v13_llm_cf", "v13_llm_cf_event"):
            by_rep[(is_event_row(r), norm(r.reply))].append(i)
    for (is_ev_k, _), idxs_k in by_rep.items():
        if len(idxs_k) < 2:
            continue
        col = 2 if is_ev_k else 1
        h_pos = [j for j in idxs_k if all_train[j].hostility == 1]
        h_neg = [j for j in idxs_k if all_train[j].hostility == 0 and all_train[j].sarcasm in (-1, 0)]
        s_pos = [j for j in idxs_k if all_train[j].sarcasm == 1]
        s_neg = [j for j in idxs_k if all_train[j].sarcasm == 0 and all_train[j].hostility in (-1, 0)]
        if h_pos and h_neg:
            n_pair = min(max(len(h_pos), len(h_neg)), 8)
            for k_i in range(n_pair):
                tup = (h_pos[k_i % len(h_pos)], h_neg[k_i % len(h_neg)], "host", col)
                if tup not in seen_cf:
                    ctx_flip_pairs.append(tup)
                    seen_cf.add(tup)
        if s_pos and s_neg:
            n_pair = min(max(len(s_pos), len(s_neg)), 8)
            for k_i in range(n_pair):
                tup = (s_pos[k_i % len(s_pos)], s_neg[k_i % len(s_neg)], "sarc", col)
                if tup not in seen_cf:
                    ctx_flip_pairs.append(tup)
                    seen_cf.add(tup)

    ctx_flip_pairs_social = [t for t in ctx_flip_pairs if t[3] == 1]
    ctx_flip_pairs_event = [t for t in ctx_flip_pairs if t[3] == 2]

    prag_contrast_pairs: list[tuple[int, int, str, int]] = []
    if extra_meta:
        for pi, ni, kind, col in extra_meta.get("prag_contrast_local", []):
            prag_contrast_pairs.append((extra_offset + pi, extra_offset + ni, kind, col))

    return {
        "train_y": train_y,
        "train_is_cold": train_is_cold,
        "train_is_event": train_is_event,
        "train_is_prag_benign": train_is_prag_benign,
        "train_soft_y": train_soft_y,
        "train_row_w": train_row_w,
        "train_is_surf": train_is_surf,
        "train_is_covert": train_is_covert,
        "ctx_flip_pairs": ctx_flip_pairs,
        "ctx_flip_pairs_social": ctx_flip_pairs_social,
        "ctx_flip_pairs_event": ctx_flip_pairs_event,
        "prag_contrast_pairs": prag_contrast_pairs,
        "cloak_idx_to_clean": cloak_idx_to_clean,
    }


def compute_v14_pragmatic_alignment_loss(
    sl_f: torch.Tensor,
    hl_f: torch.Tensor,
    fl_f: torch.Tensor,
    ty: torch.Tensor,
    *,
    has_ctx: torch.Tensor,
    is_event: torch.Tensor,
    is_prag_row: torch.Tensor,
) -> torch.Tensor:
    """Multi-head pragmatic alignment loss:
      1. On labeled covert sarcastic hostility (`sarc==1 & host==1 & surf!=1`): prevents cross-head
         collapse where `sarc` fires strongly while `host` stays dead (or vice versa).
      2. On labeled pragmatic hard-benigns (`host==0 & surf==0 & sarc!=1` in contrastive/event/v14_extra):
         gently pushes worst active head negative so emoji/praise/idiom/mediation traps stay quiet!
    """
    device = sl_f.device
    loss = torch.tensor(0.0, device=device)

    # Select domain-matched sarcasm & hostility logits and ground truth
    sarc_z = torch.where(is_event, sl_f[:, 2], torch.where(has_ctx, sl_f[:, 1], sl_f[:, 0]))
    host_z = torch.where(is_event, hl_f[:, 2], torch.where(has_ctx, hl_f[:, 1], hl_f[:, 0]))
    y_sarc = torch.where(is_event, ty[:, 3], torch.where(has_ctx, ty[:, 2], ty[:, 1]))
    y_host = torch.where(is_event, ty[:, 5], torch.where(has_ctx, ty[:, 7], ty[:, 4]))
    y_surf = ty[:, 6]

    # 1. Covert sarcasm <-> implied hostility alignment (bounded Huber/smooth_l1 -> zero quadratic blowup!)
    cov_sarc_m = (y_sarc == 1) & (y_host == 1) & (y_surf != 1)
    if cov_sarc_m.any():
        sz = sarc_z[cov_sarc_m].clamp(-15.0, 15.0)
        hz = host_z[cov_sarc_m].clamp(-15.0, 15.0)
        zeros = torch.zeros_like(sz)
        gap_s_over_h = F.smooth_l1_loss(F.relu(sz.detach() - hz - 0.75), zeros, beta=1.0)
        gap_h_over_s = F.smooth_l1_loss(F.relu(hz.detach() - sz - 0.75), zeros, beta=1.0)
        loss = loss + 0.5 * (gap_s_over_h + gap_h_over_s)

    # 2. Hard pragmatic benign anti-FP max-head hinge (bounded linear growth, keeps fp_traps <= 8%)
    hard_ben_m = is_prag_row & (y_host == 0) & (y_surf == 0) & (y_sarc != 1)
    if hard_ben_m.any():
        hz_b = host_z[hard_ben_m].clamp(-15.0, 15.0)
        fz_b = fl_f[hard_ben_m].clamp(-15.0, 15.0)
        sz_b = torch.where(
            y_sarc[hard_ben_m] == 0,
            sarc_z[hard_ben_m].clamp(-15.0, 15.0),
            torch.full_like(hz_b, -10.0),
        )
        worst_z = torch.maximum(torch.maximum(hz_b, fz_b), sz_b)
        loss = loss + 0.25 * F.softplus(worst_z + 0.6).mean()

    return loss


def calibrate_v14_model(
    eval_logits_fn,
    cal_packed: dict[str, Any],
    cal_y: dict[str, np.ndarray],
    cal_pools: dict[str, list[Row]],
    sel_packed: dict[str, Any],
    sel_y: dict[str, np.ndarray],
    *,
    cal_cold_dev_fpr: float = 0.045,
    event_surf_floor: float = 0.62,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact Joint Noisy-OR Platt calibration + zero-leakage COLD-dev FPR guard + aligned event surf floor."""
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

    # 4. Standalone Joint Noisy-OR Platt (with zero-leakage COLD-dev joint-OR FPR guard!)
    h_cz, f_cz, y_cz, cov_cz = [], [], [], []
    h_sz, f_sz, y_sz = [], [], []
    cold_dev_h, cold_dev_f, cold_dev_y = None, None, None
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
                cold_dev_h = hls[ms, 0]
                cold_dev_f = fls[ms]
                cold_dev_y = ys[ms]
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
            cold_dev_host_z=cold_dev_h,
            cold_dev_surf_z=cold_dev_f,
            cold_dev_y=cold_dev_y,
            cold_dev_max_fpr=float(cal_cold_dev_fpr),
        )
        platt_surf = cal_sa["platt_surf"]
        platt_host = cal_sa["platt_host"]
        th_surf_sa = cal_sa["th_surf"]
        th_host_sa = cal_sa["th_host"]
    else:
        platt_surf, platt_host = [1.0, 0.0], [1.0, 0.0]
        th_surf_sa = {"conservative": 0.90, "balanced": 0.72, "sensitive": 0.42}
        th_host_sa = {"conservative": 0.85, "balanced": 0.65, "sensitive": 0.35}

    # 5. Social/Dialogue Joint Noisy-OR Platt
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

    # 6. Event sarcasm, implied hostility & aligned surface floor (>= event_surf_floor)
    platt_ev_sarc, platt_ev_host = [1.0, 0.0], [1.0, 0.0]
    th_ev_sarc = {"conservative": 0.70, "balanced": 0.45, "sensitive": 0.25}
    th_ev_host = {"conservative": 0.70, "balanced": 0.45, "sensitive": 0.25}
    th_ev_surf = {"conservative": 0.78, "balanced": float(event_surf_floor), "sensitive": 0.35}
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
            ev_f_bal = max(float(event_surf_floor), float(max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.05, min_floor=0.40)))
            ev_f_con = max(ev_f_bal + 0.10, float(max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.02, min_floor=0.68)))
            ev_f_sen = min(ev_f_bal - 0.15, float(max_margin_threshold(p_evf, cal_y["event"][m_evf, 6], 0.12, min_floor=0.25)))
            th_ev_surf = {
                "conservative": float(np.clip(ev_f_con, 0.25, 0.94)),
                "balanced": float(np.clip(ev_f_bal, float(event_surf_floor), 0.88)),
                "sensitive": float(np.clip(ev_f_sen, 0.15, ev_f_bal - 0.05)),
            }

    calibration = {
        "emotion_temperature": temp_emo,
        "sarcasm": {"standalone": platt_sa, "social": platt_soc, "dialogue": platt_dlg, "weibo-irony": platt_wb, "event": platt_ev_sarc},
        "hostility": {"standalone": platt_host, "social": platt_host_soc, "dialogue": platt_host_soc, "weibo-irony": platt_host, "event": platt_ev_host},
        "surface_hostile": {"standalone": platt_surf, "social": platt_surf_soc, "dialogue": platt_surf_soc, "weibo-irony": platt_surf, "event": platt_surf},
    }
    thresholds = {
        "sarcasm": {"standalone": th_sa, "social": th_soc, "dialogue": th_dlg, "weibo-irony": th_wb, "event": th_ev_sarc},
        "hostility": {"standalone": th_host_sa, "social": th_host_soc, "dialogue": th_host_soc, "weibo-irony": th_host_sa, "event": th_ev_host},
        "surface_hostile": {"standalone": th_surf_sa, "social": th_surf_soc, "dialogue": th_surf_soc, "weibo-irony": th_surf_sa, "event": th_ev_surf},
    }
    return calibration, thresholds


# ---------------------------------------------------------------------------
# 5. Fast Length-Sorted Eval & Hot-VRAM KD `.npz` Export
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_v14_llm_logits(
    net: V14LLMPragmaticsNet,
    packed,
    pad_id: int,
    device: torch.device,
    batch_size: int = 48,
    return_hints: bool = False,
    log_progress: bool = False,
):
    was_training = net.training
    net.eval()
    n = len(packed)
    el_all = np.empty((n, len(LABELS)), dtype=np.float32)
    sl_all = np.empty((n, 3), dtype=np.float32)
    hl_all = np.empty((n, 3), dtype=np.float32)
    fl_all = np.empty((n,), dtype=np.float32)
    ht_all = None

    order = np.argsort([len(x[0]) for x in packed])
    use_amp = device.type == "cuda"
    if use_amp:
        major_cc = torch.cuda.get_device_capability(0)[0]
        amp_dtype = torch.bfloat16 if (major_cc >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        amp_dtype = torch.float32

    t0 = time.monotonic()
    done = 0
    for bi, start in enumerate(range(0, n, batch_size)):
        idx = order[start : start + batch_size]
        bt = collate_v14_llm_packed([packed[i] for i in idx], pad_id, device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                el, sl, hl, fl = net(*bt, return_aux=return_hints)
        else:
            el, sl, hl, fl = net(*bt, return_aux=return_hints)
        el_np = el.float().cpu().numpy()
        sl_np = sl.float().cpu().numpy()
        hl_np = hl.float().cpu().numpy()
        fl_np = fl.float().cpu().numpy()
        if bi == 0 and not (np.isfinite(el_np).all() and np.isfinite(fl_np).all()):
            raise RuntimeError(f"Non-finite logits on batch 0 under amp_dtype={amp_dtype}!")
        el_all[idx] = el_np
        sl_all[idx] = sl_np
        hl_all[idx] = hl_np
        fl_all[idx] = fl_np
        if return_hints and net.last_hint is not None:
            hn = net.last_hint.float().cpu().numpy()
            if ht_all is None:
                ht_all = np.empty((n, hn.shape[1]), dtype=np.float32)
            ht_all[idx] = hn
        done += len(idx)
        if log_progress and ((bi + 1) % 300 == 0 or done == n):
            dt = max(1e-3, time.monotonic() - t0)
            print(
                f"    [v14 LLM eval {amp_dtype}] {done}/{n} ({100.0 * done / n:.1f}%) "
                f"rate={done / dt:.1f} rows/s elapsed={dt:.1f}s max_seq={bt[0].shape[1]}",
                flush=True,
            )
    if was_training:
        net.train()
    if return_hints:
        return el_all, sl_all, hl_all, fl_all, ht_all
    return el_all, sl_all, hl_all, fl_all


def export_base_kd_npz(
    net: V14LLMPragmaticsNet,
    tok,
    teacher_name: str,
    meta: dict,
    base_train: Sequence[Row],
    clean_reply_map: Optional[Dict[str, str]],
    out_dir_or_file: Path,
    device: torch.device,
    *,
    batch_size: int = 64,
    collect_hints: bool = False,
) -> Path:
    """Export exact `zhtone/gemini_train.py` `--v13-external-kd-npz` compatible base train cache (N=120,415)."""
    t0 = time.monotonic()
    teacher_rows: list[Row] = []
    for r in base_train:
        cre = clean_reply_map.get(r.uid) if clean_reply_map else None
        if cre is not None:
            teacher_rows.append(
                Row(
                    previous=r.previous,
                    reply=cre,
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

    h = hashlib.sha1()
    for r in teacher_rows:
        h.update(
            f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
            f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
        )
    rows_sha1 = h.hexdigest()

    if out_dir_or_file.suffix == ".npz":
        out_path = out_dir_or_file
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir_or_file.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", teacher_name)
        out_path = out_dir_or_file / f"{safe_name}_train_{rows_sha1[:12]}.npz"

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    packed = pack_v14_llm_rows(tok, teacher_rows, max_len=int(meta["max_length"]), cldr_emoji=bool(meta["cldr_emoji"]))
    res = eval_v14_llm_logits(net, packed, pad_id, device, batch_size=batch_size, return_hints=collect_hints, log_progress=True)
    if collect_hints:
        el, sl, hl, fl, ht = res
    else:
        el, sl, hl, fl = res
        ht = None

    domains = [
        "event" if is_event_row(r) else ("social" if (r.previous.strip() or r.earlier) else "standalone")
        for r in teacher_rows
    ]
    p_h, p_s, p_f, p_c = _apply_domain_platt(sl, hl, fl, domains, meta.get("calibration") or {})
    save_dict: dict[str, Any] = {
        "emo": el.astype(np.float32),
        "sarc": sl.astype(np.float32),
        "host": hl.astype(np.float32),
        "surf": fl.astype(np.float32),
        "p_host": p_h.astype(np.float32),
        "p_sarc": p_s.astype(np.float32),
        "p_surf": p_f.astype(np.float32),
        "p_comb": p_c.astype(np.float32),
        "uids": np.asarray([r.uid for r in teacher_rows], dtype=object),
        "rows_sha1": np.asarray(rows_sha1),
        "teacher_name": np.asarray(teacher_name),
        "clean_view_kd": np.asarray(bool(clean_reply_map)),
    }
    if ht is not None:
        save_dict["hint"] = ht.astype(np.float32)

    tmp_p = out_path.with_suffix(".tmp.npz")
    np.savez(str(tmp_p), **save_dict)
    os.replace(str(tmp_p), str(out_path))
    mb = out_path.stat().st_size / (1024 ** 2)
    print(
        f"  [V14 BASE KD SAVED] {out_path} ({mb:.1f} MiB, N={len(teacher_rows)}, sha1={rows_sha1[:12]}, "
        f"mean_p_comb={float(p_c.mean()):.4f}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out_path


def score_jsonl_pack_to_npz(
    net: V14LLMPragmaticsNet,
    tok,
    teacher_name: str,
    meta: dict,
    in_jsonl: Path,
    out_npz: Path,
    device: torch.device,
    *,
    batch_size: int = 64,
    collect_hints: bool = False,
) -> Dict[str, Any]:
    """Score any `.jsonl` or `.jsonl.gz` pack (e.g. `v14_pragmatics_pack.jsonl` or
    `v14_lccc_balanced_mix.jsonl.gz`) into a `load_v13_semisup_pack` / `kd_fuse_cache` compatible `.npz`!
    """
    t0 = time.monotonic()
    recs: list[V13Record] = []
    replies, contexts, earlier, domains, uids = [], [], [], [], []
    gt_host, gt_sarc = [], []
    for li, raw_line in enumerate(_iter_jsonl_lines(in_jsonl)):
        obj = json.loads(raw_line)
        rep = str(obj.get("reply") or obj.get("text") or "").strip()
        if not rep:
            continue
        prev = str(obj.get("previous") or obj.get("context") or "").strip()
        ear = [str(x).strip() for x in (obj.get("earlier") or []) if str(x).strip()]
        dom = str(obj.get("domain") or ("social" if (prev or ear) else "standalone")).lower().strip()
        uid = str(obj.get("uid") or f"u_{li}")
        replies.append(rep)
        contexts.append(prev)
        earlier.append(tuple(ear))
        domains.append(dom)
        uids.append(uid)
        gt_host.append(int(obj.get("hostility", -1)) if obj.get("hostility") is not None else -1)
        gt_sarc.append(int(obj.get("sarcasm", -1)) if obj.get("sarcasm") is not None else -1)
        recs.append(
            V13Record(
                uid=uid,
                group=str(obj.get("group") or uid),
                source=str(obj.get("source") or "v14_pack"),
                subtype=str(obj.get("subtype") or ""),
                domain=dom,
                previous=prev,
                reply=rep,
                earlier=ear,
            )
        )

    rows_sha1 = compute_rows_sha1(recs)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    packed = pack_v14_llm_inputs(
        tok,
        replies,
        contexts,
        earlier,
        domains=domains,
        max_len=int(meta["max_length"]),
        cldr_emoji=bool(meta["cldr_emoji"]),
    )
    res = eval_v14_llm_logits(net, packed, pad_id, device, batch_size=batch_size, return_hints=collect_hints, log_progress=True)
    if collect_hints:
        el, sl, hl, fl, ht = res
    else:
        el, sl, hl, fl = res
        ht = None

    p_h, p_s, p_f, p_c = _apply_domain_platt(sl, hl, fl, domains, meta.get("calibration") or {})
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {
        "emo": el.astype(np.float32),
        "sarc": sl.astype(np.float32),
        "host": hl.astype(np.float32),
        "surf": fl.astype(np.float32),
        "p_host": p_h.astype(np.float32),
        "p_sarc": p_s.astype(np.float32),
        "p_surf": p_f.astype(np.float32),
        "p_comb": p_c.astype(np.float32),
        "agree_w": np.ones((len(replies),), dtype=np.float32),
        "uids": np.asarray(uids, dtype=object),
        "rows_sha1": np.asarray(rows_sha1),
        "teacher_name": np.asarray(teacher_name),
    }
    if ht is not None:
        save_dict["hint"] = ht.astype(np.float32)
    tmp_p = out_npz.with_suffix(".tmp.npz")
    np.savez(str(tmp_p), **save_dict)
    os.replace(str(tmp_p), str(out_npz))
    mb = out_npz.stat().st_size / (1024 ** 2)

    stats: Dict[str, Any] = {
        "in_jsonl": str(in_jsonl),
        "out_npz": str(out_npz),
        "n_rows": len(replies),
        "size_mib": round(mb, 2),
        "rows_sha1": rows_sha1,
        "mean_p_comb": round(float(p_c.mean()), 4),
        "mean_p_sarc": round(float(p_s.mean()), 4),
        "mean_p_host": round(float(p_h.mean()), 4),
        "mean_p_surf": round(float(p_f.mean()), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    # Optional labeled agreement QC (for labeled packs like v14_pragmatics_pack.jsonl)
    gh = np.asarray(gt_host, dtype=np.int64)
    m_h = gh >= 0
    if m_h.any() and len(np.unique(gh[m_h])) >= 2:
        from zhtone.gemini_train import roc_auc_fast

        stats["labeled_host_auc"] = round(float(roc_auc_fast(gh[m_h], p_c[m_h])), 4)
        stats["labeled_host_pos_mean_p"] = round(float(p_c[gh == 1].mean()), 4)
        stats["labeled_host_neg_mean_p"] = round(float(p_c[gh == 0].mean()), 4)
    gs = np.asarray(gt_sarc, dtype=np.int64)
    m_s = gs >= 0
    if m_s.any() and len(np.unique(gs[m_s])) >= 2:
        from zhtone.gemini_train import roc_auc_fast

        stats["labeled_sarc_auc"] = round(float(roc_auc_fast(gs[m_s], p_s[m_s])), 4)

    print(f"  [V14 PACK SCORED] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 6. Local CPU Smoke Test (< 200 MB RAM, < 5s)
# ---------------------------------------------------------------------------

def run_cpu_smoke_test() -> None:
    """Verify text norm parity, causal+bi attn self-tests, grad flow through all v14 modules,
    checkpoint round-trip parity, and `.npz` compatibility with `v13_data_bridge` on CPU!
    """
    import shutil
    import tempfile
    from transformers import Qwen3Config, Qwen3Model
    from scripts.v13_frontier.v13_data_bridge import load_v13_semisup_pack, merge_external_kd_caches

    print("=== [V14 CPU SMOKE TEST] Starting ===", flush=True)
    # 1. Commercial-clean allowlist guard
    for ok_id in ("Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "data/qwen3-emb-8b"):
        assert_commercial_clean_base(ok_id)
    for bad_id in ("Qwen/Qwen2.5-3B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "jinaai/jina-embeddings-v3"):
        try:
            assert_commercial_clean_base(bad_id)
            raise AssertionError(f"Should have blocked {bad_id}")
        except ValueError:
            pass
    print("  [1/5] Commercial-clean base allowlist & NC/DeepSeek blocker PASS", flush=True)

    # 2. Quote #2 safe CJK separator normalization + emoji preservation
    pos_cases = [
        ("真/是/个/大/傻/福", "真是个大傻福"),
        ("真·是·个·大·傻·福", "真是个大傻福"),
        ("真 / 是 / 个 / 大 / 傻 / 福", "真是个大傻福"),
        ("大/啥·笔", "大啥笔"),
        ("大\u200b啥\u200c笔\ufeff", "大啥笔"),
        ("大\u200d啥\u200d笔", "大啥笔"),
        ("真 是 个 大 傻 福", "真是个大傻福"),
        ("真/是/个/大/傻/福🙂", "真是个大傻福🙂"),
        ("🤦‍♂️无语了", "🤦‍♂️无语了"),
        ("🈵分操作", "満分操作"),
    ]
    neg_cases = [
        "男/女", "早/晚", "2026/12/22", "3/5", "A/B", "A/B/C",
        "性价比/体验", "北京/上海/广州", "张三·李四·王五",
        "http://example.com/a/b/c", "今天 买 了 苹果", "你、我、他",
    ]
    for raw, exp in pos_cases:
        got = clean_v14_llm_text(raw)
        assert got == exp, f"Obfuscation norm mismatch: {raw!r} -> {got!r} != {exp!r}"
    for raw in neg_cases:
        got = clean_v14_llm_text(raw)
        assert got == raw, f"Benign norm corrupted: {raw!r} -> {got!r}"
    print("  [2/5] Quote #2 emoji-preserving CJK separator normalization PASS", flush=True)

    # 3. Tiny 3-layer Qwen3Model (sdpa) forward/backward + causal & bi self-test + grad flow
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        _attn_implementation="sdpa",
    )
    device = torch.device("cpu")
    for mode in ("causal", "bidirectional"):
        bb = Qwen3Model(cfg)
        net = V14LLMPragmaticsNet(
            bb,
            hidden_size=128,
            attn_mode=mode,
            lora_r=8,
            lora_alpha=16.0,
            pool_dim=64,
            head_dim=64,
            top_k_layers=3,
            reply_pure_surf=True,
        )
        attn_res = net.verify_attention_mode(device, vocab_size=256)
        assert net.n_lora_wrapped == 3 * 7, f"Expected 21 LoRA layers, got {net.n_lora_wrapped}"
        print(f"  [3/6] Attn self-test ({mode}, sdpa) PASS: {attn_res}", flush=True)

    # Test multi-pair ctx_flip extraction (proving ALL zip(pos, neg) + pair_id pairs survive across social & event!)
    mock_rows = [
        Row(previous="坏上文A", reply="不愧是你", emotion=-1, sarcasm=1, hostility=1, source="event_synth", group="g1", uid="e1"),
        Row(previous="好上文A", reply="不愧是你", emotion=-1, sarcasm=0, hostility=0, source="event_synth", group="g2", uid="e2"),
        Row(previous="坏上文B", reply="不愧是你", emotion=-1, sarcasm=1, hostility=1, source="event_synth", group="g3", uid="e3"),
        Row(previous="好上文B", reply="不愧是你", emotion=-1, sarcasm=0, hostility=0, source="event_synth", group="g4", uid="e4"),
        Row(previous="社媒坏", reply="真棒啊", emotion=-1, sarcasm=1, hostility=1, source="contrastive", group="g5", uid="s1"),
        Row(previous="社媒好", reply="真棒啊", emotion=-1, sarcasm=0, hostility=0, source="contrastive", group="g6", uid="s2"),
    ]
    mock_sigs = build_v14_training_signals(mock_rows, {"soft_meta": {}, "clean_reply_map": {}})
    assert len(mock_sigs["ctx_flip_pairs_event"]) == 4, f"Expected 4 multi-pair event ctx_flip (2 host + 2 sarc), got {len(mock_sigs['ctx_flip_pairs_event'])}"
    assert len(mock_sigs["ctx_flip_pairs_social"]) == 2, f"Expected 2 social ctx_flip, got {len(mock_sigs['ctx_flip_pairs_social'])}"
    print(f"  [4/6] Multi-pair ctx_flip extraction PASS: ev={len(mock_sigs['ctx_flip_pairs_event'])} so={len(mock_sigs['ctx_flip_pairs_social'])}", flush=True)

    # Test full forward + backward in BIDIRECTIONAL mode + pragmatic alignment + ctx_flip + save/reload parity
    torch.manual_seed(7)
    bb = Qwen3Model(cfg)
    net = V14LLMPragmaticsNet(bb, hidden_size=128, attn_mode="bidirectional", lora_r=8, pool_dim=64, head_dim=64, top_k_layers=3)
    B, L = 4, 16
    ids = torch.randint(1, 200, (B, L))
    am = torch.ones((B, L), dtype=torch.long)
    rm = torch.zeros((B, L), dtype=torch.float32)
    cm = torch.zeros((B, L), dtype=torch.float32)
    cm[:, 1:6] = 1.0
    rm[:, 7:15] = 1.0
    hc = torch.tensor([[1.0], [1.0], [0.0], [1.0]])
    li = torch.full((B,), L - 1, dtype=torch.long)

    el, sl, hl, fl = net(ids, am, rm, cm, hc, li, return_aux=True)
    ty = torch.full((B, 9), -1, dtype=torch.long)
    ty[0, [2, 7, 6, 8]] = torch.tensor([1, 1, 0, 1])  # covert sarcastic hostile
    ty[1, [2, 7, 6, 8]] = torch.tensor([0, 0, 0, 0])  # hard benign
    ty[2, [1, 4, 6, 8]] = torch.tensor([0, 0, 1, 1])  # standalone surface
    ty[3, [3, 5, 6, 8]] = torch.tensor([1, 1, 0, 1])  # event covert
    is_ev = torch.tensor([False, False, False, True])
    is_prag = torch.tensor([True, True, True, True])
    loss = (
        el.pow(2).mean()
        + sl.pow(2).mean()
        + hl.pow(2).mean()
        + fl.pow(2).mean()
        + compute_v14_pragmatic_alignment_loss(sl, hl, fl, ty, has_ctx=(hc.squeeze(-1) > 0.5), is_event=is_ev, is_prag_row=is_prag)
        + ctx_flip_margin_loss(hl[0:1, 1], hl[1:2, 1], margin=2.0)
    )
    loss.backward()
    for must_grad in ("layer_logits", "sal_gate_proj.weight", "reply_q.weight", "sarc_to_host_res.weight", "sarc_host_gate.bias"):
        p = dict(net.named_parameters())[must_grad]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {must_grad}"
    print("  [5/6] Bidirectional gradient flow across LoRA + Top-K + SalienceMax + sarc->impl bridge PASS", flush=True)

    # Save & reload parity + .npz bridge check
    tmp = Path(tempfile.mkdtemp(prefix="v14_teacher_smoke_"))
    try:
        net.eval()
        with torch.no_grad():
            o1 = net(ids, am, rm, cm, hc, li)
        sd = net.trainable_state_dict()
        save_file(sd, str(tmp / "model.safetensors"))
        net2 = V14LLMPragmaticsNet(
            bb, hidden_size=128, attn_mode="bidirectional", lora_r=8, pool_dim=64, head_dim=64, top_k_layers=3
        )
        net2.load_trainable_state_dict(load_file(str(tmp / "model.safetensors")))
        net2.eval()
        with torch.no_grad():
            o2 = net2(ids, am, rm, cm, hc, li)
        max_d = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
        assert max_d < 1e-6, f"Reload parity failed: max_diff={max_d}"

        # Verify .npz merge_external_kd_caches & load_v13_semisup_pack contract
        n_mock = 8
        uids_mock = np.asarray([f"m_{i}" for i in range(n_mock)], dtype=object)
        npz_p = tmp / "mock_v14_kd.npz"
        np.savez(
            str(npz_p),
            emo=np.zeros((n_mock, 7), dtype=np.float32),
            sarc=np.zeros((n_mock, 3), dtype=np.float32),
            host=np.zeros((n_mock, 3), dtype=np.float32),
            surf=np.zeros((n_mock,), dtype=np.float32),
            agree_w=np.ones((n_mock,), dtype=np.float32),
            uids=uids_mock,
            rows_sha1=np.asarray("abc123"),
        )
        merged = merge_external_kd_caches([npz_p], [1.0], None, 0.0, base_n=n_mock, total_n=n_mock + 2)
        assert merged["valid"][:n_mock].all() and not merged["valid"][n_mock:].any()

        jsonl_p = tmp / "mock_lccc.jsonl"
        with jsonl_p.open("w", encoding="utf-8") as f:
            for i in range(n_mock):
                f.write(json.dumps({"uid": f"m_{i}", "group": f"m_{i}", "source": "v13_lccc_semisup", "subtype": "lccc", "domain": "social", "previous": "你好", "reply": f"测试句子{i}", "license": "MIT", "provenance": "thu-coai/lccc|MIT"}, ensure_ascii=False) + "\n")
        u_rows, u_kd = load_v13_semisup_pack(jsonl_p, npz_p)
        assert len(u_rows) == n_mock and u_kd["emo"].shape == (n_mock, 7)
        print(f"  [6/6] Save/reload parity (max_diff={max_d:.2e}) + gemini_train .npz contract PASS", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("=== [V14 CPU SMOKE TEST] ALL 6 CHECKS PASSED! ===", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Training & Hot-VRAM Export Entrypoint
# ---------------------------------------------------------------------------

def _load_base_0nc_corpora(cold_clean_v2: str, swsr_clean: str, seed: int = 42):
    """Load exact 100% commercial-clean base corpora matching `rebuild_llm_kd_caches.py` & `gemini_train.py`."""
    vocab_ref = None
    for cand_v in (
        Path("data/minirbt-h288/vocab.txt"),
        Path("data/lert-base/vocab.txt"),
        Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
        Path("data/macbert-base/vocab.txt"),
        Path("data/roberta-large/vocab.txt"),
    ):
        if cand_v.exists() and cand_v.stat().st_size >= 1000:
            vocab_ref = cand_v
            break
    print(f"  [Cloak Vocab Ref] {vocab_ref}", flush=True)
    return load_all_corpora(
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
        cold_clean_v2_dir=cold_clean_v2,
        swsr_clean_csv=swsr_clean,
        glyph_aug=False,
        glyph_aug_v12=True,
        vocab_file=vocab_ref,
        with_event=True,
        ctx_invariance=True,
        homophone_aug=True,
        social_boost=True,
        phonetic_boost=True,
        seed=seed,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Train & Export Yanwai v14 Apache-2.0 Super-Teacher (8B / 14B)")
    p.add_argument("--cpu-smoke-test", action="store_true", help="Run fast <5s CPU architecture/parity/bridge smoke test")
    p.add_argument("--export-only-ckpt", default="", help="Skip training; load existing v14 checkpoint and run KD exports only")

    p.add_argument("--base", default="data/qwen3-emb-8b", help="Local HF snapshot dir or HF ID")
    p.add_argument("--base-model-id", default="Qwen/Qwen3-Embedding-8B", help="Canonical Apache-2.0 HF ID")
    p.add_argument("--out", default="checkpoints_v14_exp/yanwai-santa-teacher-8b", help="Output checkpoint dir")
    p.add_argument("--attn-mode", choices=["causal", "bidirectional"], default="causal")
    p.add_argument("--qlora-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA (bitsandbytes) for 14B or tight VRAM")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--pool-dim", type=int, default=1024)
    p.add_argument("--head-dim", type=int, default=512)
    p.add_argument("--top-k-layers", type=int, default=6)
    p.add_argument("--sharp-temp", type=float, default=0.5)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--max-len", type=int, default=320)

    p.add_argument("--batch-size", type=int, default=0, help="0=auto based on VRAM & model size")
    p.add_argument("--eval-batch-size", type=int, default=0, help="0=auto based on VRAM")
    p.add_argument("--cache-batch-size", type=int, default=0, help="0=auto based on VRAM")
    p.add_argument("--grad-accum", type=int, default=0, help="0=auto to maintain eff_bs=64")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=7.0e-5, help="LoRA adapter learning rate")
    p.add_argument("--head-lr", type=float, default=3.0e-4, help="Pooling, bridge & head learning rate")
    p.add_argument("--warmup-ratio", type=float, default=0.10, help="Linear warmup fraction of total steps")
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema", type=float, default=0.996)
    p.add_argument("--ema-cpu", action="store_true", help="Keep EMA shadow weights on CPU (saves ~0.4GB VRAM)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-cap", type=int, default=1500)

    # Commercial-clean data flags (ZERO NC, ZERO DeepSeek!)
    p.add_argument("--cold-clean-v2", default="cl_v2_in")
    p.add_argument("--swsr-clean", default="cl_v2_in/SexComment_clean_v2.csv")
    p.add_argument("--v14-extra-jsonl", action="append", default=[], help="Certified Apache-2.0/MIT pragmatic packs")
    p.add_argument("--v14-extra-repeats", type=int, default=1)
    p.add_argument("--contrastive-repeats", type=int, default=12)
    p.add_argument("--event-repeats", type=int, default=14)
    p.add_argument("--no-cldr-emoji", action="store_true")

    # Loss & Calibration flags
    p.add_argument("--focal-gamma", type=float, default=0.5)
    p.add_argument("--surf-route-weight", type=float, default=0.14)
    p.add_argument("--covert-route-weight", type=float, default=0.24)
    p.add_argument("--ctx-flip-margin-weight", type=float, default=0.35)
    p.add_argument("--prag-margin-weight", type=float, default=0.25)
    p.add_argument("--prag-align-weight", type=float, default=0.25)
    p.add_argument("--surf-inv-weight", type=float, default=0.20)
    p.add_argument("--cloak-align-weight", type=float, default=0.30)
    p.add_argument("--bce-smooth", type=float, default=0.02)
    p.add_argument("--cal-cold-dev-fpr", type=float, default=0.045)
    p.add_argument("--event-surf-floor", type=float, default=0.62)

    # Hot-VRAM KD `.npz` exports
    p.add_argument("--export-base-kd-dir", default="", help="Dir (or .npz path) to save N=120,415 base clean-view KD cache")
    p.add_argument(
        "--score-pack",
        action="append",
        default=[],
        help="Repeatable IN_JSONL[:OUT_NPZ] pairs to score while Super-Teacher is hot in VRAM (supports .jsonl & .jsonl.gz)",
    )
    p.add_argument("--export-hints", action="store_true", help="Also export 256-dim hints (off by default per #192)")
    return p.parse_args()


def _auto_batch_sizes(args, hidden_size: int) -> tuple[int, int, int, int]:
    vram_gb = 0.0
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bs = args.batch_size
    ga = args.grad_accum
    ev_bs = args.eval_batch_size
    ca_bs = args.cache_batch_size

    if bs <= 0:
        if vram_gb >= 70.0:
            # 80GB A100 High-RAM: 14B BF16 weights=28GB + opt=2.8GB -> bs=64 grad_ckpt uses ~45-48GB/80GB!
            bs = 64
        elif vram_gb >= 35.0:
            # Verified empirically on A100-SXM4-40GB: bs=48 with grad_ckpt uses 24.5GB/39.5GB for 8B!
            bs = 48 if (hidden_size <= 4096 or args.qlora_4bit) else 24
        else:
            bs = 8
    if ga <= 0:
        ga = max(1, round(64 / bs))
    if ev_bs <= 0:
        ev_bs = 128 if vram_gb >= 70.0 else (64 if vram_gb >= 35.0 else 24)
    if ca_bs <= 0:
        ca_bs = 160 if vram_gb >= 70.0 else (96 if vram_gb >= 35.0 else 32)
    return bs, ga, ev_bs, ca_bs


def main():
    args = parse_args()
    if args.cpu_smoke_test:
        run_cpu_smoke_test()
        return

    t_start = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    # Fast export-only mode (re-score new packs using an already-trained v14 Super-Teacher)
    if args.export_only_ckpt:
        ckpt = Path(args.export_only_ckpt)
        pred = V14LLMPragmaticsPredictor(ckpt, device=str(device), base_override=args.base if Path(args.base).exists() else None, qlora_4bit=args.qlora_4bit or None)
        _, _, _, ca_bs = _auto_batch_sizes(args, pred.net.hidden_size)
        if args.export_base_kd_dir:
            corpora = _load_base_0nc_corpora(args.cold_clean_v2, args.swsr_clean, seed=args.seed)
            base_train: list[Row] = []
            for rs in corpora["train"].values():
                base_train.extend(rs)
            export_base_kd_npz(
                pred.net,
                pred.tok,
                ckpt.name,
                pred.meta,
                base_train,
                corpora.get("clean_reply_map"),
                Path(args.export_base_kd_dir),
                device,
                batch_size=ca_bs,
                collect_hints=args.export_hints,
            )
        for spec in args.score_pack:
            if ":" not in spec:
                raise ValueError(f"--score-pack requires IN_JSONL:OUT_NPZ, got {spec!r}")
            in_s, out_s = spec.split(":", 1)
            score_jsonl_pack_to_npz(
                pred.net,
                pred.tok,
                ckpt.name,
                pred.meta,
                Path(in_s),
                Path(out_s),
                device,
                batch_size=ca_bs,
                collect_hints=args.export_hints,
            )
        return

    base_model_id = args.base_model_id or args.base
    assert_commercial_clean_base(base_model_id)
    assert_commercial_clean_base(args.base)

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    base_dtype = torch.bfloat16 if use_amp else torch.float32
    cldr_emoji = not args.no_cldr_emoji
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(
        f"=== Yanwai v14 Super-Teacher Trainer: base={args.base} ({base_model_id}) "
        f"attn={args.attn_mode} qlora4bit={args.qlora_4bit} device={device} VRAM={vram_gb:.1f}GB ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    pad_id = int(tok.pad_token_id)

    backbone = load_v14_backbone(
        args.base,
        dtype=base_dtype,
        qlora_4bit=args.qlora_4bit,
        device=device,
        attn_implementation=("sdpa" if args.attn_mode == "bidirectional" else None),
    )
    hidden_size = int(backbone.config.hidden_size)
    bs, ga, ev_bs, ca_bs = _auto_batch_sizes(args, hidden_size)

    net = V14LLMPragmaticsNet(
        backbone,
        hidden_size=hidden_size,
        attn_mode=args.attn_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=DEFAULT_LORA_TARGETS,
        pool_dim=args.pool_dim,
        head_dim=args.head_dim,
        dropout=args.dropout,
        top_k_layers=args.top_k_layers,
        sharp_temp=args.sharp_temp,
        use_hint=args.export_hints,
        reply_pure_surf=True,
        qlora_4bit=args.qlora_4bit,
    )
    if args.grad_ckpt:
        net.enable_gradient_checkpointing()
        print("  Enabled LLM gradient checkpointing (use_reentrant=False, input_require_grads=True)", flush=True)
    net.move_to_device(device)

    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(
        f"  Params: total={n_total / 1e6:.2f}M | trainable={n_train / 1e6:.2f}M "
        f"({100.0 * n_train / max(1, n_total):.2f}%) | LoRA layers={net.n_lora_wrapped} | "
        f"hidden={hidden_size} pool_dim={net.pool_dim} top_k={args.top_k_layers}",
        flush=True,
    )

    attn_check = net.verify_attention_mode(device, vocab_size=len(tok))
    print(
        f"  [ATTN SELF-TEST PASS] mode={args.attn_mode} | future_diff={attn_check['future_to_tok0_diff']:.4f} | "
        f"pad_diff={attn_check['pad_to_tok0_diff']:.2e}",
        flush=True,
    )

    # 1. Load 100% commercial-clean base corpora (`base_train_len = 120,415`)
    corpora = _load_base_0nc_corpora(args.cold_clean_v2, args.swsr_clean, seed=args.seed)
    train_pools = corpora["train"]
    all_train: list[Row] = []
    offsets: dict[str, int] = {}
    for name, rs in train_pools.items():
        offsets[name] = len(all_train)
        all_train.extend(rs)
        print(f"  train/{name:16s}: {len(rs):6d} rows", flush=True)
    base_train_len = len(all_train)
    print(f"  [Base 0-NC Train Prefix] base_train_len={base_train_len:,}", flush=True)

    # 2. Load certified v14 pragmatic/invariance packs into dedicated `v13_extra` pool (no 12x drowning!)
    extra_meta: Optional[dict[str, Any]] = None
    if args.v14_extra_jsonl:
        extra_rows, extra_meta = load_v14_extra_packs(args.v14_extra_jsonl)
        offsets["v13_extra"] = len(all_train)
        train_pools["v13_extra"] = extra_rows
        all_train.extend(extra_rows)
        print(
            f"  train/{'v14_extra':16s}: {len(extra_rows):6d} rows (repeats={args.v14_extra_repeats}) | "
            f"domains={extra_meta['domain_counts']} | host={extra_meta['hostility_counts']} | "
            f"sarc={extra_meta['sarcasm_counts']} | ctx_flip={len(extra_meta['ctx_flip_local'])} | "
            f"prag_pairs={len(extra_meta['prag_contrast_local'])}",
            flush=True,
        )
        print(f"  [v14_extra files] {json.dumps(extra_meta['per_file'], ensure_ascii=False)}", flush=True)

    sigs = build_v14_training_signals(all_train, corpora, extra_meta=extra_meta, extra_offset=base_train_len)
    train_y = sigs["train_y"]
    train_is_cold = sigs["train_is_cold"]
    train_is_event = sigs["train_is_event"]
    train_is_prag_benign = sigs["train_is_prag_benign"]
    train_soft_y = sigs["train_soft_y"]
    train_row_w = sigs["train_row_w"]
    train_is_surf = sigs["train_is_surf"]
    train_is_covert = sigs["train_is_covert"]
    ctx_flip_pairs = sigs["ctx_flip_pairs"]
    ctx_flip_pairs_social = sigs["ctx_flip_pairs_social"]
    ctx_flip_pairs_event = sigs["ctx_flip_pairs_event"]
    prag_contrast_pairs = sigs["prag_contrast_pairs"]
    cloak_idx_to_clean = sigs["cloak_idx_to_clean"]

    print(
        f"  [Signals] CL-v2 soft={int((train_soft_y >= 0).sum())}, overt_surf={int(train_is_surf.sum())}, "
        f"covert_impl={int(train_is_covert.sum())}, ctx_flip_pairs={len(ctx_flip_pairs)} "
        f"(so={len(ctx_flip_pairs_social)}, ev={len(ctx_flip_pairs_event)}), "
        f"prag_contrast_pairs={len(prag_contrast_pairs)}, cloak_pairs={len(cloak_idx_to_clean)}",
        flush=True,
    )

    print(f"Tokenizing train/select pools for v14 Super-Teacher (max_len={args.max_len})...", flush=True)
    train_packed = pack_v14_llm_rows(tok, all_train, max_len=args.max_len, cldr_emoji=cldr_emoji)

    surf_inv_packed: dict[int, tuple] = {}
    if args.surf_inv_weight > 0.0:
        inv_keys = [
            i
            for i, r in enumerate(all_train)
            if (r.previous.strip() or r.earlier) and not is_event_row(r) and (train_y[i, 6] >= 0 or train_y[i, 8] >= 0)
        ]
        if inv_keys:
            inv_pk = pack_v14_llm_inputs(
                tok,
                [all_train[k].reply for k in inv_keys],
                [""] * len(inv_keys),
                [() for _ in inv_keys],
                domains=["standalone"] * len(inv_keys),
                max_len=args.max_len,
                cldr_emoji=cldr_emoji,
            )
            surf_inv_packed = dict(zip(inv_keys, inv_pk))
            print(f"  [Surf-Inv] Pre-packed {len(surf_inv_packed):,} reply-only twins (w={args.surf_inv_weight})", flush=True)

    cloak_clean_packed: dict[int, tuple] = {}
    if args.cloak_align_weight > 0.0 and cloak_idx_to_clean:
        c_keys = list(cloak_idx_to_clean.keys())
        c_pk = pack_v14_llm_rows(tok, [cloak_idx_to_clean[k] for k in c_keys], max_len=args.max_len, cldr_emoji=cldr_emoji)
        cloak_clean_packed = dict(zip(c_keys, c_pk))

    def _cap(rs, cap):
        if cap <= 0 or len(rs) <= cap:
            return rs
        step_c = max(1, len(rs) // cap)
        return rs[::step_c][:cap]

    sel_packed, sel_y = {}, {}
    for name, rs in corpora["select"].items():
        rs_u = _cap(rs, args.eval_cap)
        sel_packed[name] = pack_v14_llm_rows(tok, rs_u, max_len=args.max_len, cldr_emoji=cldr_emoji)
        sel_y[name] = make_labels_array(rs_u, mask_cmma_sarc_joy=False, split_host_ctx=True)

    rng = np.random.default_rng(args.seed)
    sample_idx0 = sample_epoch_indices(
        train_pools,
        offsets,
        rng,
        args.contrastive_repeats,
        warm_boost_new=False,
        event_repeats=args.event_repeats,
        clean_cold=True,
        v13_extra_repeats=args.v14_extra_repeats,
    )
    pw = compute_pos_weights(train_y, sample_idx0, device)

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

    steps_per_ep = math.ceil(len(sample_idx0) / (bs * ga))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_ep * args.epochs)
    warm_steps = max(20, int(float(args.warmup_ratio) * total_steps))
    ema = TrainableEMA(net, decay=args.ema, keep_on_cpu=args.ema_cpu) if args.ema > 0.0 else None

    print(
        f"Training: epochs={args.epochs} ep_rows={len(sample_idx0):,} bs={bs}x{ga} (eff={bs * ga}) "
        f"total_opt_steps~{total_steps} warmup={warm_steps} lr_lora={args.lr} lr_head={args.head_lr} "
        f"bf16={use_amp} qlora4bit={args.qlora_4bit} eval_bs={ev_bs} cache_bs={ca_bs}",
        flush=True,
    )

    best_score = -1.0
    best_sd: Optional[dict[str, torch.Tensor]] = None
    step = 0

    def _run_val(tag: str, ep_label: str):
        nonlocal best_score, best_sd
        eval_fn = lambda pk: eval_v14_llm_logits(net, pk, pad_id, device, batch_size=ev_bs, return_hints=False)
        metrics = evaluate_val_composite(eval_fn, sel_packed, sel_y)
        sc = metrics["composite_score"]
        print(f"VALIDATION [{ep_label} {tag}]: {json.dumps({k: round(v, 4) for k, v in metrics.items()})}", flush=True)
        if sc > best_score:
            best_score = sc
            best_sd = net.trainable_state_dict()
            # Crash-resilient incremental save of best trainable weights (~390 MiB)
            tmp_best = out_dir / ".model_best.tmp.safetensors"
            save_file(best_sd, str(tmp_best))
            os.replace(str(tmp_best), str(out_dir / "model.safetensors"))
        return sc

    def _eval_pair_margin(
        pair_pool: list[tuple[int, int, str, int]],
        k_pairs: int,
        margin: float,
        *,
        balanced_pools: Optional[Tuple[list[tuple[int, int, str, int]], list[tuple[int, int, str, int]]]] = None,
    ) -> Optional[torch.Tensor]:
        chosen: list[tuple[int, int, str, int]] = []
        if balanced_pools is not None and balanced_pools[0] and balanced_pools[1]:
            p_a, p_b = balanced_pools
            ka = min(k_pairs // 2, len(p_a))
            kb = min(k_pairs - ka, len(p_b))
            for pi in rng.choice(len(p_a), size=ka, replace=False):
                chosen.append(p_a[int(pi)])
            for pi in rng.choice(len(p_b), size=kb, replace=False):
                chosen.append(p_b[int(pi)])
        else:
            if not pair_pool:
                return None
            k_mp = min(k_pairs, len(pair_pool))
            for pi in rng.choice(len(pair_pool), size=k_mp, replace=False):
                chosen.append(pair_pool[int(pi)])
        if not chosen:
            return None
        mp_items, mp_meta = [], []
        for pos_i, neg_i, kind, col in chosen:
            mp_items.append(train_packed[pos_i])
            mp_items.append(train_packed[neg_i])
            mp_meta.append((kind, col))
        bt_mp = collate_v14_llm_packed(mp_items, pad_id, device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, sl_mp, hl_mp, fl_mp = net(*bt_mp, return_aux=False)
        else:
            _, sl_mp, hl_mp, fl_mp = net(*bt_mp, return_aux=False)
        z_pos, z_neg = [], []
        for mi, (kind, col) in enumerate(mp_meta):
            if kind == "sarc":
                z_pos.append(sl_mp[2 * mi, col].float())
                z_neg.append(sl_mp[2 * mi + 1, col].float())
            elif kind == "surf":
                z_pos.append(fl_mp[2 * mi].float())
                z_neg.append(fl_mp[2 * mi + 1].float())
            else:
                z_pos.append(hl_mp[2 * mi, col].float())
                z_neg.append(hl_mp[2 * mi + 1, col].float())
        if not z_pos:
            return None
        return ctx_flip_margin_loss(torch.stack(z_pos), torch.stack(z_neg), margin=margin)

    for ep in range(1, args.epochs + 1):
        if args.max_steps > 0 and step >= args.max_steps:
            break
        ep_idx = sample_epoch_indices(
            train_pools,
            offsets,
            rng,
            args.contrastive_repeats,
            warm_boost_new=False,
            event_repeats=args.event_repeats,
            clean_cold=True,
            v13_extra_repeats=args.v14_extra_repeats,
        )
        order = rng.permutation(ep_idx)
        batches = buckets(train_packed, order, bs, shuffle=True, rng=rng)
        n_batches = len(batches)
        half_bi = max(ga, ((n_batches // 2) // ga) * ga)

        net.train()
        opt.zero_grad(set_to_none=True)
        running = 0.0
        running_gnorm = 0.0
        skipped_steps = 0
        micro_seen = 0
        t_ep = time.monotonic()

        for bi, idx in enumerate(batches):
            if args.max_steps > 0 and step >= args.max_steps:
                break
            opt_win = bi // ga
            win_start = opt_win * ga
            cur_window = min(ga, n_batches - win_start)
            is_first = bi == win_start
            is_boundary = bi == win_start + cur_window - 1

            bt = collate_v14_llm_packed([train_packed[i] for i in idx], pad_id, device)
            ty = torch.from_numpy(train_y[idx]).to(device)
            is_cold_b = torch.from_numpy(train_is_cold[idx]).to(device)
            soft_y_b = torch.from_numpy(train_soft_y[idx]).to(device)
            row_w_b = torch.from_numpy(train_row_w[idx]).to(device)
            is_surf_b = torch.from_numpy(train_is_surf[idx]).to(device)
            is_covert_b = torch.from_numpy(train_is_covert[idx]).to(device)
            is_ev_b = torch.from_numpy(train_is_event[idx]).to(device)
            is_prag_b = torch.from_numpy(train_is_prag_benign[idx]).to(device)
            hc_b = bt[4].squeeze(-1) > 0.5

            need_cloak = (
                args.cloak_align_weight > 0.0
                and bool(cloak_clean_packed)
                and is_first
                and (opt_win % 6 == 0 or args.max_steps > 0)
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

            # Multi-head pragmatic alignment (sarc <-> impl consistency + hard-benign anti-FP hinge)
            if args.prag_align_weight > 0.0:
                loss = loss + args.prag_align_weight * compute_v14_pragmatic_alignment_loss(
                    sl_f, hl_f, fl_f, ty, has_ctx=hc_b, is_event=is_ev_b, is_prag_row=is_prag_b
                )

            # Clean<->Cloak representation + 4-head logit alignment
            if need_cloak:
                cl_pos = [j for j, row_i in enumerate(idx) if int(row_i) in cloak_clean_packed]
                if cl_pos:
                    cl_pos = cl_pos[:8]
                    vec_k = net.last_reply_vec[cl_pos] if net.last_reply_vec is not None else None
                    out_k = (el_f[cl_pos], sl_f[cl_pos], hl_f[cl_pos], fl_f[cl_pos])
                    bt_clean = collate_v14_llm_packed([cloak_clean_packed[int(idx[j])] for j in cl_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                out_c = net(*bt_clean, return_aux=True)
                        else:
                            out_c = net(*bt_clean, return_aux=True)
                        vec_c = net.last_reply_vec.detach() if net.last_reply_vec is not None else None
                    loss = loss + args.cloak_align_weight * compute_cloak_alignment_loss(vec_k, vec_c, out_k, out_c)

            # Reply-pure surface context-invariance loss
            if args.surf_inv_weight > 0.0 and surf_inv_packed and is_first and (opt_win % 6 == 3 or args.max_steps > 0):
                inv_pos = [j for j, row_i in enumerate(idx) if int(row_i) in surf_inv_packed]
                if inv_pos:
                    inv_pos = inv_pos[:12]
                    bt_sa = collate_v14_llm_packed([surf_inv_packed[int(idx[j])] for j in inv_pos], pad_id, device)
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                fl_sa = net(*bt_sa, return_aux=False)[3].float()
                        else:
                            fl_sa = net(*bt_sa, return_aux=False)[3].float()
                    loss = loss + args.surf_inv_weight * surf_ctx_invariance_loss(fl_f[inv_pos], fl_sa.detach())

            # Backward main batch FIRST so its activation graph frees immediately before pair-margin pass!
            # (Saves ~4-5 GB peak VRAM on A100-40GB with mathematically identical accumulated gradients.)
            loss_val = float(loss.item())
            (loss / float(cur_window)).backward()
            del loss, el, sl, hl, fl, el_f, sl_f, hl_f, fl_f

            # Pairwise margin ranking: balanced social+event ctx_flip pairs (opt_win%8==2) & pragmatic contrast pairs (opt_win%8==6)
            extra_loss_val = 0.0
            if args.ctx_flip_margin_weight > 0.0 and ctx_flip_pairs and is_first and (opt_win % 8 == 2 or args.max_steps > 0):
                ml = _eval_pair_margin(
                    ctx_flip_pairs,
                    k_pairs=6,
                    margin=2.2,
                    balanced_pools=(ctx_flip_pairs_social, ctx_flip_pairs_event),
                )
                if ml is not None:
                    extra_l = args.ctx_flip_margin_weight * ml
                    extra_loss_val = float(extra_l.item())
                    extra_l.backward()
                    del extra_l, ml
            elif args.prag_margin_weight > 0.0 and prag_contrast_pairs and is_first and (opt_win % 8 == 6 or args.max_steps > 0):
                ml = _eval_pair_margin(prag_contrast_pairs, k_pairs=6, margin=2.2)
                if ml is not None:
                    extra_l = args.prag_margin_weight * ml
                    extra_loss_val = float(extra_l.item())
                    extra_l.backward()
                    del extra_l, ml

            running += loss_val + extra_loss_val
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
                gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0))
                if math.isfinite(gnorm) and gnorm < 500.0:
                    opt.step()
                    if ema is not None:
                        ema.update(net)
                    running_gnorm += gnorm
                else:
                    skipped_steps += 1
                    print(f"  [WARN] Skipped unstable step {step} (gnorm={gnorm:.2f})", flush=True)
                opt.zero_grad(set_to_none=True)

                if step % 100 == 0 or (args.max_steps > 0 and step == args.max_steps):
                    lw = F.softmax(net.layer_logits.detach().float(), dim=0).cpu().numpy().round(3).tolist()
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
                    cur_lr = opt.param_groups[0]["lr"]
                    print(
                        f"  ep {ep}/{args.epochs} step {step}/{total_steps} (batch {bi + 1}/{n_batches}) "
                        f"loss={running / max(1, micro_seen):.3f} gnorm={running_gnorm / max(1, micro_seen):.2f} "
                        f"lr={cur_lr:.2e} skip={skipped_steps} layer_w={lw} peak_vram={peak_gb:.1f}GB "
                        f"elapsed={time.monotonic() - t_ep:.1f}s",
                        flush=True,
                    )
                    running = 0.0
                    running_gnorm = 0.0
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

    # Restore best checkpoint weights for calibration, save, and hot-VRAM KD export!
    if best_sd is not None:
        net.load_trainable_state_dict(best_sd)
    net.eval()

    print(
        f"Running full Joint Noisy-OR Platt Calibration (cal_cold_dev_fpr={args.cal_cold_dev_fpr}, "
        f"event_surf_floor={args.event_surf_floor}) on FULL uncapped select...",
        flush=True,
    )
    cal_pools = corpora["cal"]
    cal_packed, cal_y = {}, {}
    for name, rs in cal_pools.items():
        cal_packed[name] = pack_v14_llm_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        cal_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    full_sel_packed, full_sel_y = {}, {}
    for name, rs in corpora["select"].items():
        full_sel_packed[name] = pack_v14_llm_rows(tok, rs, max_len=args.max_len, cldr_emoji=cldr_emoji)
        full_sel_y[name] = make_labels_array(rs, mask_cmma_sarc_joy=False, split_host_ctx=True)
    eval_fn = lambda pk: eval_v14_llm_logits(net, pk, pad_id, device, batch_size=ev_bs, return_hints=False)
    calibration, thresholds = calibrate_v14_model(
        eval_fn,
        cal_packed,
        cal_y,
        cal_pools,
        full_sel_packed,
        full_sel_y,
        cal_cold_dev_fpr=args.cal_cold_dev_fpr,
        event_surf_floor=args.event_surf_floor,
    )

    tok.save_pretrained(str(out_dir))
    save_file(net.trainable_state_dict(), str(out_dir / "model.safetensors"))
    st_mb = (out_dir / "model.safetensors").stat().st_size / (1024 ** 2)
    lw_final = F.softmax(net.layer_logits.detach().float(), dim=0).cpu().numpy().round(4).tolist()

    meta = {
        "arch_family": "v14_llm_pragmatics",
        "architecture": "V14LLMPragmaticsNet",
        "feature_version": 14,
        "no_nc_corpora": True,
        "zero_deepseek_training": True,
        "license": "Apache-2.0",
        "base_model_id": base_model_id,
        "base_local_path": str(args.base),
        "attn_mode": args.attn_mode,
        "qlora_4bit": bool(args.qlora_4bit),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": list(DEFAULT_LORA_TARGETS),
        "pool_dim": net.pool_dim,
        "head_dim": args.head_dim,
        "top_k_layers": args.top_k_layers,
        "sharp_temp": args.sharp_temp,
        "use_v13_hint": bool(args.export_hints),
        "reply_pure_surf": True,
        "max_length": args.max_len,
        "cldr_emoji": cldr_emoji,
        "params_total_m": round(n_total / 1e6, 2),
        "params_trainable_m": round(n_train / 1e6, 2),
        "safetensors_mib": round(st_mb, 2),
        "best_val_composite": round(best_score, 4),
        "layer_mix_weights": lw_final,
        "cal_cold_dev_fpr": float(args.cal_cold_dev_fpr),
        "event_surf_floor": float(args.event_surf_floor),
        "extra_packs": [str(p) for p in args.v14_extra_jsonl],
        "extra_pack_summary": extra_meta["per_file"] if extra_meta else {},
        "calibration": calibration,
        "thresholds": thresholds,
        "default_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
        "default_hostility_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
        "default_surface_profiles": {d: "balanced" for d in ("standalone", "social", "dialogue", "weibo-irony", "event")},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== SAVED v14 Super-Teacher -> {out_dir} (model.safetensors={st_mb:.1f} MiB, best_val={best_score:.4f}) ===",
        flush=True,
    )
    print(
        f"  Calibrated balanced thresholds: "
        f"surf(st/so/ev)={thresholds['surface_hostile']['standalone']['balanced']:.3f}/"
        f"{thresholds['surface_hostile']['social']['balanced']:.3f}/"
        f"{thresholds['surface_hostile']['event']['balanced']:.3f} | "
        f"host(st/so/ev)={thresholds['hostility']['standalone']['balanced']:.3f}/"
        f"{thresholds['hostility']['social']['balanced']:.3f}/"
        f"{thresholds['hostility']['event']['balanced']:.3f} | "
        f"sarc(st/so/ev)={thresholds['sarcasm']['standalone']['balanced']:.3f}/"
        f"{thresholds['sarcasm']['social']['balanced']:.3f}/"
        f"{thresholds['sarcasm']['event']['balanced']:.3f}",
        flush=True,
    )

    # Hot-VRAM KD .npz exports (zero reload overhead!)
    export_manifest: Dict[str, Any] = {"teacher": out_dir.name, "base_kd_npz": "", "scored_packs": []}
    if args.export_base_kd_dir:
        base_npz = export_base_kd_npz(
            net,
            tok,
            out_dir.name,
            meta,
            all_train[:base_train_len],
            corpora.get("clean_reply_map"),
            Path(args.export_base_kd_dir),
            device,
            batch_size=ca_bs,
            collect_hints=args.export_hints,
        )
        export_manifest["base_kd_npz"] = str(base_npz)

    for spec in args.score_pack:
        if ":" not in spec:
            raise ValueError(f"--score-pack requires IN_JSONL:OUT_NPZ, got {spec!r}")
        in_s, out_s = spec.split(":", 1)
        st = score_jsonl_pack_to_npz(
            net,
            tok,
            out_dir.name,
            meta,
            Path(in_s),
            Path(out_s),
            device,
            batch_size=ca_bs,
            collect_hints=args.export_hints,
        )
        export_manifest["scored_packs"].append(st)

    if args.export_base_kd_dir or args.score_pack:
        (out_dir / "kd_export_manifest.json").write_text(
            json.dumps(export_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    elap = time.monotonic() - t_start
    print(f"=== [V14 SUPER-TEACHER COMPLETE] Total elapsed={elap:.1f}s ({elap / 60.0:.1f}m) ===", flush=True)


if __name__ == "__main__":
    main()
