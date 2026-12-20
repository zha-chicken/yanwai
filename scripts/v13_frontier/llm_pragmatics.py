#!/usr/bin/env python3
"""Track 1: Modern Apache-2.0 LLM-as-Pragmatics-Encoder (Qwen3 / Qwen2.5 / Qwen3-Embedding).

Key frontier architecture features:
  1. Pure-PyTorch LoRA (zero peft version dependency; works identically across transformers 4.x & 5.x).
  2. Switchable `causal` vs `bidirectional` (LLM2Vec-style) attention with runtime self-test verifying
     exact backward token flow and zero pad leakage.
  3. Top-K (K=4) learnable layer-mix pooling (escapes final-layer next-token specialization).
  4. Role-separated Context-Before-Reply prompting with exact token-level `reply_mask` & `ctx_mask`,
     2-query reply attention pooling (`surf` vs `prag`), context attention pooling, and context-gated
     interaction (`diff`, `prod`) -> Yanwai 4-head Noisy-OR cascade + `256-dim` Hint KD projection.
  5. Compact checkpointing: saves ONLY trainable LoRA + head weights (~150-270 MB) in `model.safetensors`.
  6. Drop-in `LLMPragmaticsPredictor` matching `GeminiPredictor` API for 100% apples-to-apples
     7-suite evaluation (`eval_v12_suite.py`) + exact `zhtone/gemini_train.py` `--kd-cache-dir` `.npz` export!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.special import expit, softmax
from transformers import AutoConfig, AutoModel, AutoTokenizer

import unicodedata

from zhtone.data import LABELS


def _clean_llm_text(text: str) -> str:
    """Preserve native UTF-8 emojis & CJK Ext-B for Qwen3's byte-level BPE while NFKC-normalizing enclosed CJK."""
    if not isinstance(text, str):
        return ""
    if len(text) > 8000:
        text = text[:4000] + " " + text[-4000:]
    return "".join(
        unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch
        for ch in text
    ).strip()

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base_linear: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / max(1, self.r)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xd = self.drop(x)
        # Compute LoRA delta in input dtype (safe under BF16 autocast and FP32 master weights)
        a = self.lora_A.to(dtype=xd.dtype)
        b = self.lora_B.to(dtype=xd.dtype)
        delta = F.linear(F.linear(xd, a), b) * self.scaling
        return out + delta.to(dtype=out.dtype)


def inject_lora(
    module: nn.Module,
    target_names: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> int:
    """Recursively wrap matching nn.Linear modules with LoRALinear. Returns number of wrapped layers."""
    target_set = set(target_names)
    wrapped = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child_name in target_set:
            setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
        elif not isinstance(child, LoRALinear):
            wrapped += inject_lora(child, target_names=target_names, r=r, alpha=alpha, dropout=dropout)
    return wrapped


def _load_auto_model(model_path_or_id: str, dtype: torch.dtype | None = None, trust_remote_code: bool = False):
    """Load HF AutoModel compatible with both transformers 4.x (`torch_dtype`) and 5.x (`dtype`)."""
    kw: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        try:
            return AutoModel.from_pretrained(model_path_or_id, dtype=dtype, **kw)
        except TypeError:
            return AutoModel.from_pretrained(model_path_or_id, torch_dtype=dtype, **kw)
    return AutoModel.from_pretrained(model_path_or_id, **kw)


def _clip_ids_head_tail(ids: list[int], budget: int) -> list[int]:
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return ids
    head = budget // 2
    tail = budget - head
    return ids[:head] + ids[-tail:] if tail > 0 else ids[:head]


def pack_llm_inputs(
    tok,
    replies: list[str],
    contexts: list[str | None],
    earlier: list[tuple[str, ...]] | None = None,
    *,
    domains: list[str] | None = None,
    max_len: int = 256,
    cldr_emoji: bool = True,
) -> list[tuple[list[int], list[int], list[int], float]]:
    """Build role-separated Context-Before-Reply inputs with exact token-level `reply_mask` & `ctx_mask`.

    Returns list of `(input_ids, reply_mask, ctx_mask, has_ctx)`.
    """
    n = len(replies)
    if earlier is None:
        earlier = [() for _ in range(n)]
    if domains is None:
        domains = ["social" if (contexts[i] and str(contexts[i]).strip()) else "standalone" for i in range(n)]

    bos_id = getattr(tok, "bos_token_id", None)
    eos_id = getattr(tok, "eos_token_id", None)
    # Qwen3/Qwen2.5 tokenizers often have bos_token_id=None and eos_token_id=151643/151645
    extra_special = (1 if bos_id is not None else 0) + (1 if eos_id is not None else 0)
    budget = max(32, int(max_len) - extra_special)

    out: list[tuple[list[int], list[int], list[int], float]] = []
    for i in range(n):
        rep = _clean_llm_text(replies[i] or "")
        prev = _clean_llm_text(contexts[i] or "") if contexts[i] is not None else ""
        ear_list = [_clean_llm_text(x) for x in (earlier[i] or ()) if str(x).strip()]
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

        has_ctx = 1.0 if len(ctx_ids) > 0 else 0.0
        # Preserve reply first (at least half budget), give remainder to context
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


def pack_llm_rows(tok, rows, *, max_len: int = 256, cldr_emoji: bool = True):
    replies = [r.reply for r in rows]
    contexts = [r.previous for r in rows]
    earlier = [r.earlier for r in rows]
    domains = [
        "event" if r.source == "event_synth" else ("social" if r.previous.strip() or r.earlier else "standalone")
        for r in rows
    ]
    return pack_llm_inputs(tok, replies, contexts, earlier, domains=domains, max_len=max_len, cldr_emoji=cldr_emoji)


def collate_llm_packed(items, pad_token_id: int, device):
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


class LLMPragmaticsNet(nn.Module):
    """Apache-2.0 LLM Pragmatics Encoder with Top-K Layer Mix + Span-Aware Multi-Query Pooling."""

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
        head_dim: int = 512,
        dropout: float = 0.15,
        top_k_layers: int = 4,
        use_hint: bool = True,
        hint_dim: int = 256,
        reply_pure_surf: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.attn_mode = str(attn_mode).lower().strip()
        if self.attn_mode not in ("causal", "bidirectional"):
            raise ValueError(f"Unsupported attn_mode: {attn_mode}")
        self.head_dim = int(head_dim)
        self.top_k_layers = max(1, int(top_k_layers))
        self.use_v13_hint = bool(use_hint)
        self.reply_pure_surf = bool(reply_pure_surf)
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

        # Learnable Top-K layer mix (initialized favoring the top layer, smoothly learns optimal mix)
        init_lw = torch.zeros(self.top_k_layers, dtype=torch.float32)
        init_lw[-1] = 1.0
        self.layer_logits = nn.Parameter(init_lw)

        # Span-aware learned attention pooling queries (in float32 for numerical stability)
        # 2 reply queries (overt/surface vs covert/pragmatic) + 1 context query
        self.reply_q = nn.Linear(self.hidden_size, 2)
        self.ctx_q = nn.Linear(self.hidden_size, 1)

        # Projection from [h_eos, h_r_surf, h_r_prag, h_c, diff, prod, has_ctx] -> head_dim
        in_dim = self.hidden_size * 6 + 1
        self.feat_norm = nn.LayerNorm(in_dim)
        self.feat_proj = nn.Sequential(
            nn.Linear(in_dim, self.head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.head_dim),
        )

        # Exact Yanwai 4-head cascade (sarc -> surf -> host -> emo) + 256-dim Hint KD head
        d = self.head_dim
        self.sarc_proj = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.sarc_head = nn.Linear(d // 2, 3)

        if self.reply_pure_surf:
            # Reply-pure surface branch (ZERO h_c / diff / prod / h_eos -> prevents toxic context bleed!)
            surf_in = self.hidden_size * 3
            self.surf_norm = nn.LayerNorm(surf_in)
            self.surf_proj = nn.Sequential(nn.Linear(surf_in, d // 2), nn.GELU(), nn.Dropout(dropout))
        else:
            self.surf_norm = None
            self.surf_proj = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.surf_head = nn.Linear(d // 2, 1)

        self.host_proj = nn.Sequential(nn.Linear(d + d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.host_head = nn.Linear(d // 2, 3)

        self.emo_proj = nn.Sequential(nn.Linear(d + 3 * (d // 2), d // 2), nn.GELU(), nn.Dropout(dropout))
        self.emo_head = nn.Linear(d // 2, len(LABELS))

        if self.use_v13_hint:
            self.hint_proj = nn.Sequential(
                nn.Linear(d, hint_dim),
                nn.LayerNorm(hint_dim),
            )
        else:
            self.hint_proj = None

        self.last_hint: torch.Tensor | None = None
        self.last_reply_vec: torch.Tensor | None = None

    def _apply_bidirectional_flags(self):
        for mod in self.backbone.modules():
            if hasattr(mod, "is_causal"):
                try:
                    mod.is_causal = False
                except Exception:
                    pass

    @torch.no_grad()
    def verify_attention_mode(self, device, vocab_size: int = 100) -> dict[str, float]:
        """Runtime self-test proving causal vs bidirectional attention works on installed transformers."""
        was_training = self.training
        self.eval()
        ids = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 0, 0]], dtype=torch.long, device=device)
        ids = ids.clamp(max=max(10, vocab_size - 1))
        mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long, device=device)
        ids_pert = ids.clone()
        ids_pert[0, 3] = min(9, max(2, vocab_size - 2))
        ids_pad = ids.clone()
        ids_pad[0, 4] = min(8, max(2, vocab_size - 3))

        h1 = self._encode_hidden(ids, mask)
        h2 = self._encode_hidden(ids_pert, mask)
        h3 = self._encode_hidden(ids_pad, mask)
        future_diff = float((h1[0, 0] - h2[0, 0]).abs().max().item())
        pad_diff = float((h1[0, 0] - h3[0, 0]).abs().max().item())
        if was_training:
            self.train()
        if self.attn_mode == "bidirectional" and future_diff < 1e-5:
            raise RuntimeError(
                f"Bidirectional attention self-test FAILED (tok0 diff when tok3 changed = {future_diff:.2e}). "
                f"Check transformers version mask handling!"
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
            # Full 4D additive pad-only mask [B, 1, L, L] compatible with transformers 4.x & 5.x SDPA/eager
            base_dtype = next(self.backbone.parameters()).dtype
            if torch.is_autocast_enabled():
                mask_dtype = torch.get_autocast_dtype(input_ids.device.type)
            else:
                mask_dtype = base_dtype if base_dtype.is_floating_point else torch.float32
            min_val = torch.finfo(mask_dtype).min
            m4 = attention_mask[:, None, None, :].to(dtype=mask_dtype).expand(B, 1, L, L)
            attn_in = (1.0 - m4) * min_val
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
            h = sum(w[j] * out.hidden_states[-k + j].float() for j in range(k))
        else:
            h = out.last_hidden_state.float()
        return h

    def _masked_attn_pool(self, h: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # h: [B, L, H], scores: [B, L, Q], mask: [B, L] in {0,1}
        has_any = (mask.sum(dim=1, keepdim=True) > 0.5).float()  # [B, 1]
        masked_scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e4)
        w = F.softmax(masked_scores, dim=1) * mask.unsqueeze(-1)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        pooled = torch.einsum("blq,blh->bqh", w, h)  # [B, Q, H]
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
        h = self._encode_hidden(input_ids, attention_mask)  # [B, L, H] float32
        B = h.size(0)
        b_idx = torch.arange(B, device=h.device)
        h_eos = h[b_idx, last_idx.clamp(max=h.size(1) - 1)]  # [B, H]

        r_scores = self.reply_q(h)  # [B, L, 2]
        r_pooled = self._masked_attn_pool(h, r_scores, reply_mask)  # [B, 2, H]
        h_r_surf = r_pooled[:, 0, :]
        h_r_prag = r_pooled[:, 1, :]

        c_scores = self.ctx_q(h)  # [B, L, 1]
        h_c = self._masked_attn_pool(h, c_scores, ctx_mask)[:, 0, :]  # [B, H]

        hc = has_ctx.float()
        h_c = h_c * hc
        diff = (h_r_prag - h_c) * hc
        prod = (h_r_prag * h_c) * hc

        feats = torch.cat([h_eos, h_r_surf, h_r_prag, h_c, diff, prod, hc], dim=-1)
        base = self.feat_proj(self.feat_norm(feats))

        sarc_h = self.sarc_proj(base)
        sarc_logits = self.sarc_head(sarc_h)  # [B, 3]

        if self.reply_pure_surf and self.surf_norm is not None:
            rm_f = reply_mask.float().unsqueeze(-1)  # [B, L, 1]
            r_mean = (h * rm_f).sum(dim=1) / rm_f.sum(dim=1).clamp(min=1.0)
            r_max = h.masked_fill(rm_f < 0.5, -1e4).max(dim=1).values
            has_r = (rm_f.sum(dim=1) > 0.5).float()
            r_max = r_max * has_r
            surf_in_vec = self.surf_norm(torch.cat([h_r_surf, r_mean, r_max], dim=-1))
            surf_h = self.surf_proj(surf_in_vec)
        else:
            surf_h = self.surf_proj(base)
        surf_logit = self.surf_head(surf_h).squeeze(-1)  # [B]

        host_h = self.host_proj(torch.cat([base, sarc_h, surf_h], dim=-1))
        host_logits = self.host_head(host_h)  # [B, 3]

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
        """Return ONLY trainable weights (LoRA adapters + pooling/head/hint parameters)."""
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items() if k in keep}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        bad_missing = [k for k in missing if k in trainable]
        if bad_missing or unexpected:
            raise RuntimeError(f"LLMPragmaticsNet load mismatch: missing_trainable={bad_missing[:8]}, unexpected={unexpected[:8]}")


class LLMPragmaticsPredictor:
    """Drop-in GeminiPredictor-compatible wrapper for v13 Frontier LLM checkpoints."""

    def __init__(self, folder: str | Path, device: str = "auto", base_override: str | None = None):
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
        self.max_length = int(self.meta.get("max_length", 256))

        base_src = base_override or self.meta.get("base_local_path") or self.meta["base_model_id"]
        if base_override is None and not Path(base_src).exists():
            base_src = self.meta["base_model_id"]

        self.tok = AutoTokenizer.from_pretrained(str(self.folder), trust_remote_code=False)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token

        if self.device.type == "cuda":
            major_cc = torch.cuda.get_device_capability(0)[0]
            base_dtype = torch.bfloat16 if (major_cc >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        else:
            base_dtype = torch.float32
        backbone = _load_auto_model(base_src, dtype=base_dtype)
        cfg = backbone.config
        self.net = LLMPragmaticsNet(
            backbone,
            hidden_size=int(cfg.hidden_size),
            attn_mode=self.meta.get("attn_mode", "causal"),
            lora_r=int(self.meta.get("lora_r", 32)),
            lora_alpha=float(self.meta.get("lora_alpha", 64.0)),
            lora_dropout=0.0,
            lora_targets=tuple(self.meta.get("lora_targets", DEFAULT_LORA_TARGETS)),
            head_dim=int(self.meta.get("head_dim", 512)),
            dropout=0.0,
            top_k_layers=int(self.meta.get("top_k_layers", 4)),
            use_hint=bool(self.meta.get("use_v13_hint", True)),
            reply_pure_surf=bool(self.meta.get("reply_pure_surf", False)),
        )
        sd = load_file(str(self.folder / "model.safetensors"))
        self.net.load_trainable_state_dict(sd)
        self.net.to(self.device).eval()

    def _domain_for(self, domain, previous):
        if domain is not None:
            return domain
        if previous is None or not str(previous).strip():
            return "standalone"
        return "social"

    @torch.inference_mode()
    def eval_logits_packed(self, packed, batch_size: int = 32, return_hints: bool = False):
        n = len(packed)
        el_all = np.empty((n, len(LABELS)), dtype=np.float32)
        sl_all = np.empty((n, 3), dtype=np.float32)
        hl_all = np.empty((n, 3), dtype=np.float32)
        fl_all = np.empty((n,), dtype=np.float32)
        ht_all = None

        order = np.argsort([len(x[0]) for x in packed])
        use_amp = self.device.type == "cuda"
        if use_amp:
            major_cc = torch.cuda.get_device_capability(0)[0]
            amp_dtype = torch.bfloat16 if (major_cc >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        else:
            amp_dtype = torch.float32
        pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else 0)
        t_start = time.monotonic()
        done_n = 0
        for bi, start in enumerate(range(0, n, batch_size)):
            idx = order[start : start + batch_size]
            bt = collate_llm_packed([packed[i] for i in idx], pad_id, self.device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    el, sl, hl, fl = self.net(*bt, return_aux=return_hints)
            else:
                el, sl, hl, fl = self.net(*bt, return_aux=return_hints)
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
            if return_hints and self.net.last_hint is not None:
                hn = self.net.last_hint.float().cpu().numpy()
                if ht_all is None:
                    ht_all = np.empty((n, hn.shape[1]), dtype=np.float32)
                ht_all[idx] = hn
            done_n += len(idx)
            if n >= 10000 and ((bi + 1) % 400 == 0 or done_n == n):
                dt = max(1e-3, time.monotonic() - t_start)
                print(
                    f"    [LLM eval {amp_dtype}] {done_n}/{n} ({100.0 * done_n / n:.1f}%) "
                    f"rate={done_n / dt:.1f} rows/s elapsed={dt:.1f}s max_seq={bt[0].shape[1]}",
                    flush=True,
                )
        if return_hints:
            return el_all, sl_all, hl_all, fl_all, ht_all
        return el_all, sl_all, hl_all, fl_all

    @torch.inference_mode()
    def score_batch(self, replies, contexts, domain=None, earlier=None, batch_size=32, return_surface=False):
        n = len(replies)
        if earlier is None:
            earlier = [() for _ in range(n)]
        domains = [self._domain_for(domain, contexts[i]) for i in range(n)]
        packed = pack_llm_inputs(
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
                s_idx = 0
                h_idx = 0
            elif d == "event":
                s_idx = 2
                h_idx = 2
            else:
                s_idx = 1
                h_idx = 1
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

    def export_kd_cache(
        self,
        all_train,
        kd_cache_dir: str | Path,
        *,
        clean_reply_map: dict[str, str] | None = None,
        batch_size: int = 32,
        collect_hints: bool = True,
    ) -> Path:
        """Write an exact `zhtone/gemini_train.py` `--kd-cache-dir` compatible `.npz` teacher cache!

        Allows ANY downstream BERT/LERT/MiniRBT/EarlyFusion student to distill directly from this
        LLM Super-Teacher in ~0.15s with ZERO tokenizer mismatch and ZERO edits to zhtone/.
        """
        from zhtone.data import Row

        t0 = time.monotonic()
        n = len(all_train)
        teacher_rows = all_train
        if clean_reply_map:
            teacher_rows = []
            for r in all_train:
                clean_rep = clean_reply_map.get(r.uid)
                if clean_rep is not None:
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

        h_rows = hashlib.sha1()
        for r in teacher_rows:
            h_rows.update(
                f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
                f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
            )
        rows_sha1 = h_rows.hexdigest()

        w_p = self.folder / "model.safetensors"
        st = os.stat(os.path.realpath(str(w_p)))
        key_obj = {
            "v": 1,
            "teacher_basename": self.folder.name,
            "weights_size": int(st.st_size),
            "weights_mtime_ns": int(st.st_mtime_ns),
            "t_max_len": int(self.meta.get("max_length", 256)),
            "t_cldr": bool(self.meta.get("cldr_emoji", True)),
            "n_rows": n,
            "rows_sha1": rows_sha1,
            "clean_view_kd": bool(clean_reply_map),
            "collect_hints": bool(collect_hints),
            "phase": "all_train",
        }
        key_hex = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", self.folder.name)
        cache_root = Path(str(kd_cache_dir)).expanduser()
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / f"{safe_name}_{key_hex}.npz"

        packed = pack_llm_rows(self.tok, teacher_rows, max_len=self.max_length, cldr_emoji=self.cldr_emoji)
        el, sl, hl, fl, ht = self.eval_logits_packed(packed, batch_size=batch_size, return_hints=collect_hints)
        save_dict = {
            "emo": el.astype(np.float32),
            "sarc": sl.astype(np.float32),
            "host": hl.astype(np.float32),
            "surf": fl.astype(np.float32),
        }
        if ht is not None:
            save_dict["hint"] = ht.astype(np.float32)
        tmp_p = cache_root / f".{safe_name}_{key_hex}.{os.getpid()}.tmp.npz"
        np.savez(str(tmp_p), **save_dict)
        os.replace(str(tmp_p), str(cache_path))
        mb = cache_path.stat().st_size / (1024 ** 2)
        print(f"  [LLM KD CACHE EXPORT] {cache_path} ({mb:.1f} MB) in {time.monotonic() - t0:.1f}s", flush=True)
        return cache_path
