#!/usr/bin/env python3
"""Track 2: Yanwai v14 Layer-0 Early-Fusion Phonetic + Recursive-IDS + ASCII Architecture.

Genuiely new representation paradigm vs v12 (fv=13):
  1. Zero-initialized Gated Layer-0 Early-Fusion (`inputs_embeds` injection):
     Injects Mandarin phonology (initial/final/tone with training-time fuzzy consonant/nasal
     swap & tone dropout), 2-level recursive 4-slot IDS visual glyph radicals (1,536 IDs),
     and 4-char ASCII subword embeddings DIRECTLY into Layer 0 before Transformer Block 0!
     Every self-attention layer 0..L-1 sees phonology & visual radicals natively, enabling true
     contextual disambiguation (`傻人有傻福` benign vs `你真是个大傻福` slur) inside the backbone!
  2. 4-Query Task-Specialized Attention Pooling (dedicated reply queries for surface, implicit
     hostility, sarcasm, and emotion + 2 context queries) so overt profanity & covert sarcasm
     never compete for a single bottleneck vector.
  3. Backbone-agnostic (`AutoModel` + `AutoTokenizer`): supports BERT / LERT / rbt6 / minirbt-h288
     (<= 18.0 MB INT8 ONNX!) AND non-BERT Apache-2.0/MIT encoders (Erlangshen-DeBERTa-v2-320M,
     gte-multilingual-base, bge-m3).
  4. 100% ONNX/WASM/MPS-safe: pure standard ops (Gather, Cast, Mul, Add, MatMul, Conv1d),
     ZERO boolean `torch.where`, compact `int16`/`uint8` buffers (+0.25 MB INT8 ONNX overhead).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.special import expit, softmax
from transformers import AutoConfig, AutoModel, AutoTokenizer

from zhtone.data import LABELS
from zhtone.gemini_model import normalize_text
from zhtone.glyph import (
    NUM_ASCII_CHARS,
    NUM_GLYPH_COMPS_V13,
    build_vocab_ascii_tables,
    build_vocab_glyph_v13_tables,
)
from zhtone.phonetic import (
    FINAL_TO_ID,
    INITIAL_TO_ID,
    NUM_FINALS,
    NUM_INITIALS,
    NUM_TONES,
    build_vocab_phonetic_tables,
)

MODE_EVENT_PREFIX = "[事件]"


def _clip_head_tail(ids: list[int], budget: int) -> list[int]:
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return ids
    h = budget // 2
    t = budget - h
    return ids[:h] + ids[-t:] if t > 0 else ids[:h]


def pack_v14_inputs(
    tok,
    replies: list[str],
    contexts: list[str | None],
    earlier: list[tuple[str, ...]] | None = None,
    *,
    domains: list[str] | None = None,
    max_len: int = 224,
    cldr_emoji: bool = True,
) -> list[tuple[list[int], list[int], list[int], list[int], float]]:
    """Backbone-agnostic tokenizer packing returning `(input_ids, token_type_ids, reply_mask, ctx_mask, has_ctx)`.

    Works identically for BERT/LERT/MiniRBT (`[CLS]..[SEP]`), DeBERTa-v2, GTE, and XLM-R/BGE (`<s>..</s>`).
    """
    n = len(replies)
    if earlier is None:
        earlier = [() for _ in range(n)]
    if domains is None:
        domains = ["social" if (contexts[i] and str(contexts[i]).strip()) else "standalone" for i in range(n)]

    cls_id = tok.cls_token_id if tok.cls_token_id is not None else (tok.bos_token_id if tok.bos_token_id is not None else 0)
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    ev_tag_ids = tok.encode(MODE_EVENT_PREFIX, add_special_tokens=False)

    budget = max(32, int(max_len) - 3)
    out = []
    for i in range(n):
        rep = str(replies[i] or "").strip()
        prev = str(contexts[i] or "").strip() if contexts[i] is not None else ""
        ear_list = [str(x).strip() for x in (earlier[i] or ()) if str(x).strip()]
        dom = domains[i]

        if cldr_emoji:
            rep = normalize_text(rep, keep_emoji_tokens=True, cldr_emoji=True) or "。"
            if prev:
                prev = normalize_text(prev, keep_emoji_tokens=True, cldr_emoji=True)
            if ear_list:
                ear_list = [normalize_text(x, keep_emoji_tokens=True, cldr_emoji=True) for x in ear_list]

        r_ids = tok.encode(rep, add_special_tokens=False)
        if not r_ids:
            r_ids = [sep_id]

        ctx_parts = []
        if dom == "event":
            ctx_parts.extend(ev_tag_ids)
        if ear_list:
            for hh in ear_list[-2:]:
                ctx_parts.extend(tok.encode(hh, add_special_tokens=False))
                ctx_parts.append(sep_id)
        if prev:
            ctx_parts.extend(tok.encode(prev, add_special_tokens=False))

        ctx_reserve = min(len(ctx_parts), budget // 2) if ctx_parts else 0
        r_budget = max(24, budget - ctx_reserve)
        r_ids = _clip_head_tail(r_ids, r_budget)
        c_budget = max(0, budget - len(r_ids))
        c_ids = _clip_head_tail(ctx_parts, c_budget) if ctx_parts else []

        has_ctx = 1.0 if len(c_ids) > 0 else 0.0
        if c_ids:
            ids = [cls_id] + r_ids + [sep_id] + c_ids + [sep_id]
            types = [0] * (len(r_ids) + 2) + [1] * (len(c_ids) + 1)
            r_mask = [0] + [1] * len(r_ids) + [0] * (len(c_ids) + 2)
            c_mask = [0] * (len(r_ids) + 2) + [1] * len(c_ids) + [0]
        else:
            ids = [cls_id] + r_ids + [sep_id]
            types = [0] * (len(r_ids) + 2)
            r_mask = [0] + [1] * len(r_ids) + [0]
            c_mask = [0] * (len(r_ids) + 2)
        out.append((ids, types, r_mask, c_mask, has_ctx))
    return out


def pack_v14_rows(tok, rows, *, max_len: int = 224, cldr_emoji: bool = True):
    replies = [r.reply for r in rows]
    contexts = [r.previous for r in rows]
    earlier = [r.earlier for r in rows]
    domains = [
        "event" if r.source == "event_synth" else ("social" if r.previous.strip() or r.earlier else "standalone")
        for r in rows
    ]
    return pack_v14_inputs(tok, replies, contexts, earlier, domains=domains, max_len=max_len, cldr_emoji=cldr_emoji)


def collate_v14_packed(items, pad_token_id: int, device):
    w = max(len(x[0]) for x in items)
    b = len(items)
    ids = np.full((b, w), int(pad_token_id), dtype=np.int64)
    types = np.zeros((b, w), dtype=np.int64)
    mask = np.zeros((b, w), dtype=np.int64)
    r_mask = np.zeros((b, w), dtype=np.float32)
    c_mask = np.zeros((b, w), dtype=np.float32)
    has_ctx = np.zeros((b, 1), dtype=np.float32)
    for i, (seq, tt, rm, cm, hc) in enumerate(items):
        L = len(seq)
        ids[i, :L] = seq
        types[i, :L] = tt
        mask[i, :L] = 1
        r_mask[i, :L] = rm
        c_mask[i, :L] = cm
        has_ctx[i, 0] = hc
    return (
        torch.from_numpy(ids).to(device),
        torch.from_numpy(types).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(r_mask).to(device),
        torch.from_numpy(c_mask).to(device),
        torch.from_numpy(has_ctx).to(device),
    )


def _zero_linear(in_f: int, out_f: int) -> nn.Linear:
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class EarlyFusionToneNet(nn.Module):
    """Yanwai v14: ControlNet Layer-0 Early-Fusion Phonetic+IDS+ASCII + Top-4 Mix + ctx_film + 4-Query Pooling."""

    def __init__(
        self,
        backbone: nn.Module,
        config: Any,
        *,
        head_dim: int = 384,
        side_dim: int = 128,
        dropout: float = 0.20,
        use_early_fusion: bool = True,
        use_side_skip: bool = True,
        use_hint: bool = True,
        hint_dim: int = 256,
        accepts_token_type_ids: bool = True,
        reply_pure_surf: bool = True,
        v14_rev: int = 2,
        ortho_drop_p: float = 0.10,
        top_k_layers: int = 4,
    ):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.hidden_size = int(getattr(config, "hidden_size", 768))
        self.vocab_size = int(self.backbone.get_input_embeddings().num_embeddings)
        self.head_dim = int(head_dim)
        self.side_dim = int(side_dim)
        self.use_early_fusion = bool(use_early_fusion)
        self.use_side_skip = bool(use_side_skip)
        self.use_v13_hint = bool(use_hint)
        self.accepts_token_type_ids = bool(accepts_token_type_ids)
        self.reply_pure_surf = bool(reply_pure_surf)
        self.v14_rev = int(v14_rev)
        self.ortho_drop_p = float(ortho_drop_p)
        self.top_k_layers = max(1, int(top_k_layers)) if self.v14_rev >= 2 else 1
        self.num_sarc_heads = 3
        self.num_host_heads = 3
        self.has_surface_head = True

        # Compact static lookup tables (int16/uint8 -> <0.3 MB total!)
        v = self.vocab_size
        self.register_buffer("vocab_py_init", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_py_final", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_py_tone", torch.zeros(v, dtype=torch.uint8))
        self.register_buffer("vocab_g1", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_g2", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_g3", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_g4", torch.zeros(v, dtype=torch.int16))
        self.register_buffer("vocab_a1", torch.zeros(v, dtype=torch.uint8))
        self.register_buffer("vocab_a2", torch.zeros(v, dtype=torch.uint8))
        self.register_buffer("vocab_a3", torch.zeros(v, dtype=torch.uint8))
        self.register_buffer("vocab_a4", torch.zeros(v, dtype=torch.uint8))

        # Static Mandarin fuzzy-phonology peer tables (training-time stochastic invariance!)
        f_init = list(range(NUM_INITIALS))
        for a, b in (("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l"), ("f", "h")):
            ia, ib = INITIAL_TO_ID[a], INITIAL_TO_ID[b]
            f_init[ia], f_init[ib] = ib, ia
        f_init[INITIAL_TO_ID["r"]] = INITIAL_TO_ID["l"]
        f_fin = list(range(NUM_FINALS))
        for a, b in (("an", "ang"), ("en", "eng"), ("in", "ing"), ("ian", "iang"), ("uan", "uang"), ("u", "v")):
            fa, fb = FINAL_TO_ID[a], FINAL_TO_ID[b]
            f_fin[fa], f_fin[fb] = fb, fa
        self.register_buffer("fuzzy_init_peer", torch.tensor(f_init, dtype=torch.int16))
        self.register_buffer("fuzzy_final_peer", torch.tensor(f_fin, dtype=torch.int16))

        # Compact modality embeddings (shared between Layer-0 Early Fusion and optional side skip)
        self.py_init_emb = nn.Embedding(NUM_INITIALS, 24, padding_idx=0)
        self.py_final_emb = nn.Embedding(NUM_FINALS, 32, padding_idx=0)
        self.py_tone_emb = nn.Embedding(NUM_TONES, 8, padding_idx=0)
        self.glyph_emb = nn.Embedding(NUM_GLYPH_COMPS_V13, 32, padding_idx=0)
        self.glyph_idf = nn.Parameter(torch.ones(NUM_GLYPH_COMPS_V13, dtype=torch.float32))
        self.ascii_emb = nn.Embedding(NUM_ASCII_CHARS, 16, padding_idx=0)

        h = self.hidden_size
        if self.use_early_fusion:
            if self.v14_rev >= 2:
                # ControlNet-style zero-init final projection: delta=0 at step 0, immediate FULL grad at step 1!
                mid_py = min(192, h)
                mid_gl = min(128, h)
                mid_asc = min(64, h)
                self.l0_py_proj = nn.Sequential(nn.Linear(64, mid_py), nn.GELU(), nn.LayerNorm(mid_py), _zero_linear(mid_py, h))
                self.l0_gl_proj = nn.Sequential(nn.Linear(32, mid_gl), nn.GELU(), nn.LayerNorm(mid_gl), _zero_linear(mid_gl, h))
                self.l0_asc_proj = nn.Sequential(nn.Linear(16, mid_asc), nn.GELU(), nn.LayerNorm(mid_asc), _zero_linear(mid_asc, h))
                self.alpha_py = nn.Parameter(torch.tensor(0.25))
                self.alpha_gl = nn.Parameter(torch.tensor(0.25))
                self.alpha_asc = nn.Parameter(torch.tensor(0.25))
            else:
                self.l0_py_proj = nn.Sequential(nn.Linear(64, h), nn.LayerNorm(h))
                self.l0_gl_proj = nn.Sequential(nn.Linear(32, h), nn.LayerNorm(h))
                self.l0_asc_proj = nn.Sequential(nn.Linear(16, h), nn.LayerNorm(h))
                self.alpha_py = nn.Parameter(torch.tensor(0.0))
                self.alpha_gl = nn.Parameter(torch.tensor(0.0))
                self.alpha_asc = nn.Parameter(torch.tensor(0.0))

        if self.v14_rev >= 2 and self.top_k_layers > 1:
            init_lw = torch.zeros(self.top_k_layers, dtype=torch.float32)
            init_lw[-1] = 1.0
            self.layer_logits = nn.Parameter(init_lw)
        else:
            self.layer_logits = None

        # Lightweight multi-scale phonetic+IDS+ASCII skip for bare 2-char slurs (gives crisp auxiliary grad)
        if self.use_side_skip:
            sd = self.side_dim
            self.side_in = nn.Sequential(nn.LayerNorm(112), nn.Linear(112, sd), nn.GELU())
            c_ch = sd // 4
            self.side_c1 = nn.Conv1d(sd, c_ch, kernel_size=1)
            self.side_c2 = nn.Conv1d(sd, c_ch, kernel_size=2)
            self.side_c3 = nn.Conv1d(sd, c_ch, kernel_size=3)
            self.side_c4 = nn.Conv1d(sd, sd - 3 * c_ch, kernel_size=4)
            self.side_norm = nn.LayerNorm(sd)
            self.side_pool_q = nn.Linear(sd, 1)
            self.side_surf_head = nn.Linear(sd * 2, 1)
            self.side_host_head = nn.Linear(sd * 2, 1)
            self.side_surf_gate = nn.Parameter(torch.tensor(0.15))
            self.side_host_gate = nn.Parameter(torch.tensor(0.05))

        # 4-Query Task-Specialized Reply Pooling (surf, host, sarc, emo) + 2 Context Queries (prag, emo)
        self.reply_q = nn.Linear(h, 4)
        self.ctx_q = nn.Linear(h, 2)

        # Compact symmetric cross-attention projection (pure matmul, zero torch.where)
        xd = min(256, h)
        self.xattn_q = nn.Linear(h, xd)
        self.xattn_k = nn.Linear(h, xd)
        self.xattn_v = nn.Linear(h, xd)
        self.xattn_scale = 1.0 / math.sqrt(float(xd))

        if self.v14_rev >= 2:
            # ONNX-safe FiLM context modulation on pragmatic reply vectors (fixes SCCD impl & Suite H flips!)
            self.ctx_film = nn.Sequential(nn.Linear(h, h), nn.GELU(), _zero_linear(h, h * 2))
            # Fuse [cls, q_surf, q_host_f, q_sarc_f, q_emo, c_prag, c_emo, diff_prag, abs_diff_prag, prod_prag, x_r2c, has_ctx]
            feat_in = h * 10 + xd + 1
        else:
            self.ctx_film = None
            feat_in = h * 9 + xd + 1
        self.feat_norm = nn.LayerNorm(feat_in)
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_in, self.head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.head_dim),
        )

        # Dedicated task heads with direct query skip connections
        d = self.head_dim
        self.sarc_proj = nn.Sequential(nn.Linear(d + h, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.sarc_head = nn.Linear(d // 2, 3)

        if self.reply_pure_surf:
            # Reply-pure surface branch (pure standard ops, 0 context vectors -> prevents toxic context bleed!)
            self.surf_norm = nn.LayerNorm(h * 3)
            self.surf_proj = nn.Sequential(nn.Linear(h * 3, d // 2), nn.GELU(), nn.Dropout(dropout))
        else:
            self.surf_norm = None
            self.surf_proj = nn.Sequential(nn.Linear(d + h, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.surf_head = nn.Linear(d // 2, 1)

        self.host_proj = nn.Sequential(nn.Linear(d + h + d, d // 2), nn.GELU(), nn.Dropout(dropout))
        self.host_head = nn.Linear(d // 2, 3)

        self.emo_proj = nn.Sequential(nn.Linear(d + h + 3 * (d // 2), d // 2), nn.GELU(), nn.Dropout(dropout))
        self.emo_head = nn.Linear(d // 2, len(LABELS))

        if self.use_v13_hint:
            self.hint_proj = nn.Sequential(nn.Linear(d, hint_dim), nn.LayerNorm(hint_dim))
        else:
            self.hint_proj = None

        self.last_hint: torch.Tensor | None = None
        self.last_reply_vec: torch.Tensor | None = None
        self.last_l0_ratios: dict[str, float] = {}

    def set_tables_from_tokenizer(self, tok, pinyin_path: Path = Path("data/pinyin.txt"), ids_path: Path = Path("data/ids.txt")):
        """Populate phonetic, 4-slot recursive IDS, and 4-char ASCII lookup buffers for ANY tokenizer."""
        pi, pf, pt = build_vocab_phonetic_tables(tok, pinyin_path)
        g1, g2, g3, g4, _, _, idf_init = build_vocab_glyph_v13_tables(tok, ids_path)
        a1, a2, a3, a4 = build_vocab_ascii_tables(tok)

        v = self.vocab_size
        def _fit(arr, dtype):
            out = np.zeros((v,), dtype=np.int64)
            m = min(v, len(arr))
            out[:m] = arr[:m]
            return torch.from_numpy(out).to(dtype=dtype)

        self.vocab_py_init.copy_(_fit(pi, torch.int16))
        self.vocab_py_final.copy_(_fit(pf, torch.int16))
        self.vocab_py_tone.copy_(_fit(pt, torch.uint8))
        self.vocab_g1.copy_(_fit(g1, torch.int16))
        self.vocab_g2.copy_(_fit(g2, torch.int16))
        self.vocab_g3.copy_(_fit(g3, torch.int16))
        self.vocab_g4.copy_(_fit(g4, torch.int16))
        self.vocab_a1.copy_(_fit(a1, torch.uint8))
        self.vocab_a2.copy_(_fit(a2, torch.uint8))
        self.vocab_a3.copy_(_fit(a3, torch.uint8))
        self.vocab_a4.copy_(_fit(a4, torch.uint8))
        with torch.no_grad():
            n_idf = min(len(idf_init), self.glyph_idf.numel())
            self.glyph_idf[:n_idf].copy_(torch.as_tensor(idf_init[:n_idf], dtype=torch.float32))
        return {
            "py_mapped": int((pi > 0).sum() + ((pi == 0) & (pf > 0)).sum()),
            "glyph_mapped": int((g1 > 0).sum()),
            "ascii_mapped": int((a1 > 0).sum()),
        }

    def _extract_modality_features(self, input_ids: torch.Tensor):
        pi = self.vocab_py_init[input_ids].long()
        pf = self.vocab_py_final[input_ids].long()
        pt = self.vocab_py_tone[input_ids].long()

        # Training-time Mandarin fuzzy phonology & tone dropout RIGHT at Layer 0!
        if self.training:
            sw_i = (torch.rand(pi.shape, device=pi.device) < 0.12).long()
            peer_i = self.fuzzy_init_peer[pi].long()
            pi = pi * (1 - sw_i) + peer_i * sw_i

            sw_f = (torch.rand(pf.shape, device=pf.device) < 0.12).long()
            peer_f = self.fuzzy_final_peer[pf].long()
            pf = pf * (1 - sw_f) + peer_f * sw_f

            keep_t = (torch.rand(pt.shape, device=pt.device) >= 0.35).long()
            pt = pt * keep_t

        e_py_raw = torch.cat([self.py_init_emb(pi), self.py_final_emb(pf), self.py_tone_emb(pt)], dim=-1)  # [B, L, 64]
        has_py = ((pi + pf) > 0).float().unsqueeze(-1)  # [B, L, 1]

        g1 = self.vocab_g1[input_ids].long()
        g2 = self.vocab_g2[input_ids].long()
        g3 = self.vocab_g3[input_ids].long()
        g4 = self.vocab_g4[input_ids].long()
        idf = F.softplus(self.glyph_idf)
        w1 = (g1 > 0).float() * idf[g1]
        w2 = (g2 > 0).float() * idf[g2]
        w3 = (g3 > 0).float() * idf[g3]
        w4 = (g4 > 0).float() * idf[g4]
        w_sum = (w1 + w2 + w3 + w4).clamp(min=1e-6).unsqueeze(-1)
        e_gl_raw = (
            self.glyph_emb(g1) * w1.unsqueeze(-1)
            + self.glyph_emb(g2) * w2.unsqueeze(-1)
            + self.glyph_emb(g3) * w3.unsqueeze(-1)
            + self.glyph_emb(g4) * w4.unsqueeze(-1)
        ) / w_sum  # [B, L, 32]
        has_gl = (g1 > 0).float().unsqueeze(-1)

        a1 = self.vocab_a1[input_ids].long()
        a2 = self.vocab_a2[input_ids].long()
        a3 = self.vocab_a3[input_ids].long()
        a4 = self.vocab_a4[input_ids].long()
        ac1, ac2, ac3, ac4 = (a1 > 0).float(), (a2 > 0).float(), (a3 > 0).float(), (a4 > 0).float()
        ac_sum = (ac1 + ac2 + ac3 + ac4).clamp(min=1.0).unsqueeze(-1)
        e_asc_raw = (
            self.ascii_emb(a1) * ac1.unsqueeze(-1)
            + self.ascii_emb(a2) * ac2.unsqueeze(-1)
            + self.ascii_emb(a3) * ac3.unsqueeze(-1)
            + self.ascii_emb(a4) * ac4.unsqueeze(-1)
        ) / ac_sum  # [B, L, 16]
        has_asc = (a1 > 0).float().unsqueeze(-1)

        return e_py_raw, has_py, e_gl_raw, has_gl, e_asc_raw, has_asc

    def _masked_attn_pool(self, h: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Pure standard ops (ZERO torch.where -> 100% ONNX/WASM/MPS-safe!)
        m = mask.float().unsqueeze(-1)  # [B, L, 1]
        has_any = (mask.float().sum(dim=1, keepdim=True) > 0.5).float().unsqueeze(-1)  # [B, 1, 1]
        s_masked = scores + (1.0 - m) * (-1e4)
        w = F.softmax(s_masked, dim=1) * m
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.einsum("blq,blh->bqh", w, h) * has_any

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        reply_mask: torch.Tensor,
        ctx_mask: torch.Tensor,
        has_ctx: torch.Tensor,
        return_aux: bool = False,
    ):
        e_py_raw, has_py, e_gl_raw, has_gl, e_asc_raw, has_asc = self._extract_modality_features(input_ids)

        word_emb_layer = self.backbone.get_input_embeddings()
        e_word = word_emb_layer(input_ids)
        if self.use_early_fusion:
            # Training-time orthographic dropout on Hanzi reply tokens (forces backbone to read Layer-0 phonology+IDS!)
            if self.training and self.v14_rev >= 2 and self.ortho_drop_p > 0.0:
                elig = ((has_py + has_gl) > 0.5).float() * reply_mask.float().unsqueeze(-1)
                drop_m = (torch.rand(e_word.shape[:2], device=e_word.device).unsqueeze(-1) < self.ortho_drop_p).float() * elig
                e_word_in = e_word * (1.0 - drop_m)
            else:
                e_word_in = e_word
            delta_py = torch.tanh(self.alpha_py) * (self.l0_py_proj(e_py_raw) * has_py)
            delta_gl = torch.tanh(self.alpha_gl) * (self.l0_gl_proj(e_gl_raw) * has_gl)
            delta_asc = torch.tanh(self.alpha_asc) * (self.l0_asc_proj(e_asc_raw) * has_asc)
            e_fused = e_word_in + delta_py + delta_gl + delta_asc
            if return_aux and not torch.onnx.is_in_onnx_export():
                with torch.no_grad():
                    w_norm = e_word.detach().float().norm(dim=-1).mean().clamp(min=1e-6)
                    self.last_l0_ratios = {
                        "py": round(float(delta_py.detach().float().norm(dim=-1).mean() / w_norm), 4),
                        "gl": round(float(delta_gl.detach().float().norm(dim=-1).mean() / w_norm), 4),
                        "asc": round(float(delta_asc.detach().float().norm(dim=-1).mean() / w_norm), 4),
                    }
        else:
            e_fused = e_word

        bb_kw: dict[str, Any] = {
            "inputs_embeds": e_fused,
            "attention_mask": attention_mask,
            "output_hidden_states": (self.layer_logits is not None),
        }
        if self.accepts_token_type_ids:
            bb_kw["token_type_ids"] = token_type_ids
        out = self.backbone(**bb_kw)
        if self.layer_logits is not None and out.hidden_states is not None:
            k = min(self.top_k_layers, len(out.hidden_states))
            lw = F.softmax(self.layer_logits[-k:], dim=0)
            h = sum(lw[j] * out.hidden_states[-k + j] for j in range(k))
        else:
            h = out.last_hidden_state  # [B, L, H]

        cls_vec = h[:, 0, :]
        r_pooled = self._masked_attn_pool(h, self.reply_q(h), reply_mask)  # [B, 4, H]
        q_surf = r_pooled[:, 0, :]
        q_host = r_pooled[:, 1, :]
        q_sarc = r_pooled[:, 2, :]
        q_emo = r_pooled[:, 3, :]

        hc = has_ctx.float()
        c_pooled = self._masked_attn_pool(h, self.ctx_q(h), ctx_mask) * hc.unsqueeze(-1)  # [B, 2, H]
        c_prag = c_pooled[:, 0, :]
        c_emo = c_pooled[:, 1, :]

        if self.ctx_film is not None:
            gb = self.ctx_film(c_prag)
            gam, bet = gb.chunk(2, dim=-1)
            gamma = 1.0 + 0.5 * torch.tanh(gam) * hc
            beta = 0.5 * torch.tanh(bet) * hc
            q_host_f = gamma * q_host + beta
            q_sarc_f = gamma * q_sarc + beta
        else:
            q_host_f = q_host
            q_sarc_f = q_sarc

        diff_prag = (q_host - c_prag) * hc
        abs_diff_prag = torch.abs(q_host - c_prag) * hc
        prod_prag = (q_host * c_prag) * hc

        # Pure-matmul Reply->Context cross-attention (zero torch.where)
        Q = self.xattn_q(h)  # [B, L, xd]
        K = self.xattn_k(h)
        V = self.xattn_v(h)
        attn_logits = torch.matmul(Q, K.transpose(1, 2)) * self.xattn_scale  # [B, L, L]
        cm_k = ctx_mask.float().unsqueeze(1)  # [B, 1, L]
        attn_logits = attn_logits + (1.0 - cm_k) * (-1e4)
        attn_w = F.softmax(attn_logits, dim=-1) * cm_k
        x_ctx = torch.matmul(attn_w, V)  # [B, L, xd]
        rm_f = reply_mask.float().unsqueeze(-1)
        x_r2c = ((x_ctx * rm_f).sum(dim=1) / rm_f.sum(dim=1).clamp(min=1.0)) * hc

        if self.v14_rev >= 2:
            feats = torch.cat(
                [cls_vec, q_surf, q_host_f, q_sarc_f, q_emo, c_prag, c_emo, diff_prag, abs_diff_prag, prod_prag, x_r2c, hc],
                dim=-1,
            )
        else:
            feats = torch.cat(
                [cls_vec, q_surf, q_host, q_sarc, q_emo, c_prag, c_emo, diff_prag, prod_prag, x_r2c, hc],
                dim=-1,
            )
        base = self.feat_proj(self.feat_norm(feats))

        sarc_h = self.sarc_proj(torch.cat([base, q_sarc_f], dim=-1))
        sarc_logits = self.sarc_head(sarc_h)  # [B, 3]

        if self.reply_pure_surf and self.surf_norm is not None:
            r_mean = (h * rm_f).sum(dim=1) / rm_f.sum(dim=1).clamp(min=1.0)
            r_max = (h + (1.0 - rm_f) * (-1e4)).max(dim=1).values * (rm_f.sum(dim=1) > 0.5).float()
            surf_h = self.surf_proj(self.surf_norm(torch.cat([q_surf, r_mean, r_max], dim=-1)))
        else:
            surf_h = self.surf_proj(torch.cat([base, q_surf], dim=-1))
        surf_logit = self.surf_head(surf_h).squeeze(-1)  # [B]

        host_h = self.host_proj(torch.cat([base, q_host_f, sarc_h, surf_h], dim=-1))
        host_logits = self.host_head(host_h)  # [B, 3]

        emo_h = self.emo_proj(torch.cat([base, q_emo, sarc_h, host_h, surf_h], dim=-1))
        emo_logits = self.emo_head(emo_h)  # [B, 7]

        side_fl = None
        side_hl = None
        has_side = None
        if self.use_side_skip:
            side_mask = ((has_py + has_gl + has_asc) > 0.5).float() * reply_mask.float().unsqueeze(-1)
            raw_cat = torch.cat([e_py_raw * has_py, e_gl_raw * has_gl, e_asc_raw * has_asc], dim=-1)  # [B, L, 112]
            sx = self.side_in(raw_cat) * side_mask  # [B, L, sd]
            st = sx.transpose(1, 2)  # [B, sd, L]
            c1 = self.side_c1(st)
            c2 = self.side_c2(F.pad(st, (0, 1)))
            c3 = self.side_c3(F.pad(st, (1, 1)))
            c4 = self.side_c4(F.pad(st, (1, 2)))
            sc = self.side_norm(F.gelu(torch.cat([c1, c2, c3, c4], dim=1).transpose(1, 2)) + sx) * side_mask
            s_attn = self._masked_attn_pool(sc, self.side_pool_q(sc), side_mask.squeeze(-1))[:, 0, :]
            s_max = (sc + (1.0 - side_mask) * (-1e4)).max(dim=1).values
            has_side = (side_mask.squeeze(-1).sum(dim=1) > 0.5).float()
            s_max = s_max * has_side.unsqueeze(-1)
            s_vec = torch.cat([s_attn, s_max], dim=-1)
            side_fl = self.side_surf_head(s_vec).squeeze(-1) * has_side
            side_hl = self.side_host_head(s_vec).squeeze(-1) * has_side
            surf_logit = surf_logit + torch.tanh(self.side_surf_gate) * side_fl
            # Add gentle phonological residual ONLY to standalone & social host heads (never event!)
            h_res = (torch.tanh(self.side_host_gate) * side_hl).unsqueeze(-1)
            h_mask = torch.tensor([[1.0, 0.5, 0.0]], device=host_logits.device, dtype=host_logits.dtype)
            host_logits = host_logits + h_res * h_mask

        if return_aux:
            self.last_reply_vec = F.normalize(torch.cat([q_surf, q_host], dim=-1), dim=-1)
            self.last_hint = self.hint_proj(base) if self.hint_proj is not None else None
            return emo_logits, sarc_logits, host_logits, surf_logit, side_fl, side_hl, has_side
        else:
            self.last_reply_vec = None
            self.last_hint = None
            return emo_logits, sarc_logits, host_logits, surf_logit


def _backbone_accepts_token_type_ids(backbone: nn.Module) -> bool:
    import inspect

    sig = inspect.signature(backbone.forward)
    if "token_type_ids" not in sig.parameters:
        return False
    t_vocab = int(getattr(getattr(backbone, "config", None), "type_vocab_size", 0) or 0)
    return t_vocab >= 2


class EarlyFusionPredictor:
    """Drop-in GeminiPredictor-compatible wrapper for v14 Early-Fusion checkpoints."""

    def __init__(self, folder: str | Path, device: str = "auto"):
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
        self.max_length = int(self.meta.get("max_length", 224))
        trust_rc = bool(self.meta.get("trust_remote_code", False))

        self.tok = AutoTokenizer.from_pretrained(str(self.folder), trust_remote_code=trust_rc)
        cfg = AutoConfig.from_pretrained(str(self.folder), trust_remote_code=trust_rc)
        if self.device.type == "mps":
            cfg._attn_implementation = "eager"
        try:
            backbone = AutoModel.from_config(cfg, add_pooling_layer=False, trust_remote_code=trust_rc)
        except TypeError:
            backbone = AutoModel.from_config(cfg, trust_remote_code=trust_rc)
        accepts_tt = bool(self.meta.get("accepts_token_type_ids", _backbone_accepts_token_type_ids(backbone)))
        self.net = EarlyFusionToneNet(
            backbone,
            cfg,
            head_dim=int(self.meta.get("head_dim", 384)),
            side_dim=int(self.meta.get("side_dim", 128)),
            dropout=0.0,
            use_early_fusion=bool(self.meta.get("use_early_fusion", True)),
            use_side_skip=bool(self.meta.get("use_side_skip", True)),
            use_hint=bool(self.meta.get("use_v13_hint", True)),
            accepts_token_type_ids=accepts_tt,
            reply_pure_surf=bool(self.meta.get("reply_pure_surf", False)),
            v14_rev=int(self.meta.get("v14_rev", 1)),
            ortho_drop_p=0.0,
            top_k_layers=int(self.meta.get("top_k_layers", 4)),
        )
        self.net.load_state_dict(load_file(str(self.folder / "model.safetensors")), strict=True)
        self.net.to(self.device).eval()

    def _domain_for(self, domain, previous):
        if domain is not None:
            return domain
        if previous is None or not str(previous).strip():
            return "standalone"
        return "social"

    @torch.inference_mode()
    def eval_logits_packed(self, packed, batch_size: int = 64, return_hints: bool = False):
        n = len(packed)
        el_all = np.empty((n, len(LABELS)), dtype=np.float32)
        sl_all = np.empty((n, 3), dtype=np.float32)
        hl_all = np.empty((n, 3), dtype=np.float32)
        fl_all = np.empty((n,), dtype=np.float32)
        ht_all = None

        pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else 0)
        order = np.argsort([len(x[0]) for x in packed])
        use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            bt = collate_v14_packed([packed[i] for i in idx], pad_id, self.device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = self.net(*bt, return_aux=return_hints)
            else:
                out = self.net(*bt, return_aux=return_hints)
            el, sl, hl, fl = out[:4]
            el_all[idx] = el.float().cpu().numpy()
            sl_all[idx] = sl.float().cpu().numpy()
            hl_all[idx] = hl.float().cpu().numpy()
            fl_all[idx] = fl.float().cpu().numpy()
            if return_hints and self.net.last_hint is not None:
                hn = self.net.last_hint.float().cpu().numpy()
                if ht_all is None:
                    ht_all = np.empty((n, hn.shape[1]), dtype=np.float32)
                ht_all[idx] = hn
        if return_hints:
            return el_all, sl_all, hl_all, fl_all, ht_all
        return el_all, sl_all, hl_all, fl_all

    @torch.inference_mode()
    def score_batch(self, replies, contexts, domain=None, earlier=None, batch_size=64, return_surface=False):
        n = len(replies)
        if earlier is None:
            earlier = [() for _ in range(n)]
        domains = [self._domain_for(domain, contexts[i]) for i in range(n)]
        packed = pack_v14_inputs(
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

    def predict(self, reply=None, previous=None, profile=None, domain=None, earlier=None, *, context=None, event=None):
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
