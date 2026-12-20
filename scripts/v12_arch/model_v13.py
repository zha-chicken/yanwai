"""Standalone Yanwai v12 (`feature_version=13`) Architecture Prototype.

Every v13 upgrade is cleanly gated by an ablation flag (defaulting to full `fv=13`)
so every single component can be independently ablated on Colab GPU:
  1. `use_glyph_v13`: 2-level Recursive 4-Slot IDS Visual-Glyph Encoder with IDF-initialized
     learnable per-component salience attention + max-component channel + 2-level struct
     embeddings + compact `int16` lookup buffers (saves ~0.75 MB vs v11's `int64` buffers!).
  2. `use_ascii_stream`: Static `uint8` vocab-aligned ASCII 4-char subword encoder (~84 KB!)
     feeding the parallel k=1..4 CNN+attention stream so WordPiece-fragmented ASCII tokens
     (`nmsl -> ['n','##ms','##l']`, `yyds`, `xswl`) are never zeroed out!
  3. `use_gated_dual_fusion`: BERT-conditioned dynamic gate (`sigmoid(Linear([r_attn, py_pooled]))`)
     + 2-head attentive + soft-attenuated max pooling inside `PhoneticGlyphAsciiSequenceEncoder`
     (prevents `py_max` false positives on benign idioms like `傻人有傻福` while unlocking strong
     cloaked-slur recall on `傻副` / `我操你妈` in social threads!).
  4. `use_sym_ctx_film`: Symmetric Bidirectional Multi-Aspect Cross-Attention (`r -> c` AND
     `c -> r` 4-head manual attention) + Dual-Slot Context-Gated FiLM modulating BOTH `r_attn`
     and `r_cross_c` while keeping `surf_proj` **100% strictly reply-pure**!
  5. `hint_dim`: Optional training-only feature hint projection (`return_aux=True`, NOT run in
     inference/ONNX export!) for 24L -> lite/mini/tiny intermediate pragmatic representation KD.

STRICT SAFETY GUARANTEES:
  - 100% ONNX opset 17 / ORT-CPU / ORT-WASM / Apple MPS safe
  - ZERO boolean `torch.where` in inference forward
  - ZERO `F.scaled_dot_product_attention` (explicit manual QKV matmul + softmax)
  - ZERO external runtime dependencies (all phonetic/glyph/ASCII tables are model buffers)
  - `tiny` INT8 ONNX projected <= 17.5 MB even on `hfl/minirbt-h288` (strictly <= 18.0 MB)!
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import LABELS
from zhtone.phonetic import FINAL_TO_ID, INITIAL_TO_ID, NUM_FINALS, NUM_INITIALS, NUM_TONES

try:
    from .glyph_v13 import NUM_ASCII_CHARS, NUM_GLYPH_COMPS_V13, NUM_GLYPH_STRUCTS
except ImportError:
    from glyph_v13 import NUM_ASCII_CHARS, NUM_GLYPH_COMPS_V13, NUM_GLYPH_STRUCTS


class PhoneticGlyphAsciiSequenceEncoder(nn.Module):
    """Parallel multi-scale (k=1..4) CNN + manual self-attention stream over:
      - Mandarin phonology (initial + final + tone, with tone/fuzzy dropout)
      - Hierarchical IDF-weighted IDS visual glyph components (balanced 96 dims)
      - Vocab-aligned ASCII subword characters (32 dims; solves WordPiece splits like `nmsl`)

    Upgrades over v11 `PhoneticSequenceEncoder`:
      - 2-head attentive pool + learnably-damped max pool (reduces single-ngram false triggers
        on benign idioms like `傻人有傻福` while keeping sharp cloaked-slur recall).
      - Configurable `d_model` (192 for `tiny` to guarantee <= 18 MB INT8 ONNX on `minirbt-h288`;
        256 for `mini`/`lite`/`24L`).
      - ZERO `torch.where` in eval mode; manual QKV attention (MPS/ONNX safe).
    """

    def __init__(
        self,
        d_in: int,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.15,
        damped_max_pool: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.damped_max_pool = bool(damped_max_pool)

        # Static Mandarin fuzzy-phonology peer tables (training-only jitter)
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

        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_model),
            nn.GELU(),
        )
        c_ch = d_model // 4
        self.conv1 = nn.Conv1d(d_model, c_ch, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, c_ch, kernel_size=2)
        self.conv3 = nn.Conv1d(d_model, c_ch, kernel_size=3)
        self.conv4 = nn.Conv1d(d_model, c_ch, kernel_size=4)
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_drop = nn.Dropout(dropout)

        # Manual multi-head self-attention (avoids MPS SDPA L<=8 bug; 100% ONNX opset 17 safe)
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # 2-head attentive pool over reply tokens (captures multi-part cloaked expressions + idiom context)
        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.Tanh(),
            nn.Linear(128, 2),
        )
        if self.damped_max_pool:
            # Learnable scalar damping on global max pool (initialized gently at ~0.5 via sigmoid(0))
            self.max_damp = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        pi,
        pf,
        pt,
        py_init_emb,
        py_final_emb,
        py_tone_emb,
        r_mask,
        hanzi_mask,
        full_mask,
        gl_cat=None,
        glyph_mask=None,
        asc_cat=None,
        ascii_mask=None,
    ):
        active_tok = hanzi_mask
        if glyph_mask is not None:
            active_tok = active_tok | glyph_mask
        if ascii_mask is not None:
            active_tok = active_tok | ascii_mask
        py_r_mask = r_mask & active_tok

        if self.training:
            py_h_r = r_mask & hanzi_mask
            td = py_h_r & (torch.rand(pt.shape, device=pt.device) < 0.45)
            pt_eff = pt.masked_fill(td, 0)
            fi_swap = py_h_r & (torch.rand(pi.shape, device=pi.device) < 0.12)
            ff_swap = py_h_r & (torch.rand(pf.shape, device=pf.device) < 0.12)
            pi_eff = torch.where(fi_swap, self.fuzzy_init_peer[pi].long(), pi)
            pf_eff = torch.where(ff_swap, self.fuzzy_final_peer[pf].long(), pf)
        else:
            pi_eff, pf_eff, pt_eff = pi, pf, pt

        parts = [py_init_emb(pi_eff), py_final_emb(pf_eff), py_tone_emb(pt_eff)]
        base_dtype = parts[0].dtype
        if gl_cat is not None:
            parts.append(gl_cat.to(base_dtype))
        if asc_cat is not None:
            parts.append(asc_cat.to(base_dtype))
        py_cat = torch.cat(parts, dim=-1)

        m_f = py_r_mask.unsqueeze(-1).to(base_dtype)
        x = self.in_proj(py_cat) * m_f

        # Multi-scale 1..4-token CNN with explicit ONNX-safe padding
        xt = x.transpose(1, 2)
        c1 = self.conv1(xt)
        c2 = self.conv2(F.pad(xt, (0, 1)))
        c3 = self.conv3(F.pad(xt, (1, 1)))
        c4 = self.conv4(F.pad(xt, (1, 2)))
        c_cat = torch.cat([c1, c2, c3, c4], dim=1).transpose(1, 2)
        x = self.conv_norm(x + self.conv_drop(F.gelu(c_cat))) * m_f

        # Manual multi-head self-attention restricted to active reply tokens
        has_any = py_r_mask.any(dim=1, keepdim=True)
        safe_m = (has_any & py_r_mask) | ((~has_any) & full_mask.bool())
        xn = self.attn_norm(x)
        B, L, D = xn.shape
        qkv = self.qkv(xn).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~safe_m[:, None, None, :], -1e4)
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        w = self.attn_drop(w)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = (x + self.attn_drop(self.out_proj(ctx))) * m_f
        x = (x + self.ffn(self.ffn_norm(x))) * m_f

        # 2-head attentive pool + damped max pool (output dim = 2 * d_model)
        p_scores = self.pool_attn(x).transpose(1, 2)  # [B, 2, L]
        p_scores = p_scores.masked_fill(~safe_m[:, None, :], -1e4)
        p_w = torch.softmax(p_scores.float(), dim=-1).to(x.dtype)  # [B, 2, L]
        py_attn2 = torch.matmul(p_w, x)  # [B, 2, D]
        py_attn = 0.5 * (py_attn2[:, 0, :] + py_attn2[:, 1, :])
        py_max = x.masked_fill(~safe_m.unsqueeze(-1), -1e4).max(dim=1).values
        if self.damped_max_pool:
            py_max = py_max * torch.sigmoid(self.max_damp).to(x.dtype)
        has_py = has_any.to(x.dtype)
        return torch.cat([py_attn, py_max], dim=-1) * has_py, has_py


class YanwaiV13Net(nn.Module):
    """Standalone Yanwai v12 (`feature_version=13`) multi-task Chinese pragmatic tone encoder."""

    def __init__(
        self,
        config: BertConfig,
        head_dim: int = 384,
        dropout: float = 0.2,
        ortho_drop_p: float = 0.0,
        *,
        py_d_model: Optional[int] = None,
        use_glyph_v13: bool = True,
        use_ascii_stream: bool = True,
        use_gated_dual_fusion: bool = True,
        use_sym_ctx_film: bool = True,
        hint_dim: int = 256,
    ):
        super().__init__()
        config.output_hidden_states = True
        self.feature_version = 13
        self.ortho_drop_p = float(ortho_drop_p) if dropout > 0.0 else 0.0
        self.use_glyph_v13 = bool(use_glyph_v13)
        self.use_ascii_stream = bool(use_ascii_stream)
        self.use_gated_dual_fusion = bool(use_gated_dual_fusion)
        self.use_sym_ctx_film = bool(use_sym_ctx_film)
        self.hint_dim = int(hint_dim)

        self.num_sarc_heads = 3
        self.num_host_heads = 3
        self.has_surface_head = True
        self.has_att_trunk = True
        self.has_phonetic = True
        self.has_glyph = True
        self.has_dual_phonetic = True
        self.has_multi_aspect_pool = True
        self.has_ctx_film = True
        self.reply_pure_surf = True
        self.use_msd = True

        self.bert = BertModel(config, add_pooling_layer=False)
        self.layer_weights = nn.Parameter(torch.zeros(4))
        h = config.hidden_size
        # Auto-scale dual sequence stream width on tiny backbones (H <= 312) to guarantee <= 18 MB INT8 ONNX
        self.py_d_model = int(py_d_model) if py_d_model is not None else (192 if h <= 312 else 256)

        # 1. Native Mandarin Phonetic Buffers (int16 -> 4x smaller than v11 int64!)
        self.register_buffer("vocab_init_ids", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_final_ids", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_tone_ids", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.py_init_emb = nn.Embedding(NUM_INITIALS, 64, padding_idx=0)
        self.py_final_emb = nn.Embedding(NUM_FINALS, 64, padding_idx=0)
        self.py_tone_emb = nn.Embedding(NUM_TONES, 16, padding_idx=0)
        self.py_proj = nn.Sequential(
            nn.LayerNorm(144),
            nn.Linear(144, 256),
            nn.GELU(),
            nn.Linear(256, h),
        )
        nn.init.normal_(self.py_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.py_proj[-1].bias)
        self.py_gate = nn.Parameter(torch.tensor(0.06))

        # 2. Hierarchical 4-Slot Recursive IDS Visual-Glyph Encoder (int16 buffers!)
        self.register_buffer("vocab_glyph_c1", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_glyph_c2", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_glyph_c3", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_glyph_c4", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_glyph_top_st", torch.zeros(config.vocab_size, dtype=torch.int16))
        self.register_buffer("vocab_glyph_sub_st", torch.zeros(config.vocab_size, dtype=torch.int16))

        n_gc = NUM_GLYPH_COMPS_V13 if self.use_glyph_v13 else 1024
        self.glyph_comp_emb = nn.Embedding(n_gc, 48, padding_idx=0)
        self.glyph_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 16, padding_idx=0)
        if self.use_glyph_v13:
            # IDF-initialized learnable per-component salience (4 KB!) + sub-struct + max-component channel
            self.glyph_comp_salience = nn.Embedding(n_gc, 1, padding_idx=0)
            self.glyph_sub_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 8, padding_idx=0)
            self.glyph_max_proj = nn.Linear(48, 24)
            self.register_buffer("glyph_slot_fallback", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32))
            self.glyph_dim = 48 + 24 + 16 + 8  # 96 balanced dims (vs 64 in v11)
        else:
            self.glyph_dim = 64

        self.glyph_proj = nn.Sequential(
            nn.LayerNorm(self.glyph_dim),
            nn.Linear(self.glyph_dim, 128),
            nn.GELU(),
            nn.Linear(128, h),
        )
        nn.init.normal_(self.glyph_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.glyph_proj[-1].bias)
        self.glyph_gate = nn.Parameter(torch.tensor(0.08))

        # 3. Static Vocab-Aligned ASCII Char-Ngram Encoder (uint8 buffers -> 84 KB!)
        self.ascii_dim = 32 if self.use_ascii_stream else 0
        if self.use_ascii_stream:
            self.register_buffer("vocab_ascii_c1", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c2", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c3", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c4", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.ascii_char_emb = nn.Embedding(NUM_ASCII_CHARS, 16, padding_idx=0)
            # Position-sensitive projection of [a1, a2, a3, a4] (64 -> 32) so 'cnm' != 'mnc'
            self.ascii_proj = nn.Sequential(
                nn.Linear(64, self.ascii_dim),
                nn.GELU(),
            )

        # 4. Parallel Dual-Stream Phonetic + Glyph + ASCII Sequence Encoder
        seq_in_dim = 144 + self.glyph_dim + self.ascii_dim
        self.py_seq_encoder = PhoneticGlyphAsciiSequenceEncoder(
            d_in=seq_in_dim,
            d_model=self.py_d_model,
            n_heads=4,
            dropout=min(dropout, 0.2),
            damped_max_pool=self.use_gated_dual_fusion,
        )
        py_out_dim = self.py_d_model * 2
        self.py_to_surf = nn.Sequential(
            nn.Linear(py_out_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.py_to_host = nn.Sequential(
            nn.Linear(py_out_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.py_surf_gate = nn.Parameter(torch.tensor(0.15))
        self.py_host_gate = nn.Parameter(torch.tensor(0.15))
        if self.use_gated_dual_fusion:
            # BERT-conditioned dynamic gates suppress benign-idiom ngram false positives (`傻人有傻福`)
            # while letting cloaked slurs (`傻副`, `我操你妈` under neutral post) pass cleanly!
            self.py_surf_dyn_gate = nn.Sequential(
                nn.Linear(h + py_out_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.py_surf_dyn_gate[-1].weight)
            nn.init.constant_(self.py_surf_dyn_gate[-1].bias, 1.0)  # starts ~0.73 open
            self.py_host_dyn_gate = nn.Sequential(
                nn.Linear(h + py_out_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.py_host_dyn_gate[-1].weight)
            nn.init.constant_(self.py_host_dyn_gate[-1].bias, 0.5)

        self.py_aux_surf_head = nn.Linear(head_dim, 1)
        self.py_aux_host_head = nn.Linear(head_dim, self.num_host_heads)

        # 5. Multi-Aspect 4-Head Pooling + Symmetric Bidirectional Cross-Attention + Dual-Slot FiLM
        self.n_pool_heads = 4
        self.r_attn_proj = nn.Sequential(
            nn.Linear(h, 256),
            nn.Tanh(),
            nn.Linear(256, self.n_pool_heads),
        )
        self.r_v_proj = nn.Linear(h, h)
        self.r_out_proj = nn.Linear(h, h)

        # Reply -> Context 4-head cross-attention
        self.cross_q = nn.Linear(h, 256)
        self.cross_k = nn.Linear(h, 256)
        self.cross_v = nn.Linear(h, h)
        self.c_out_proj = nn.Linear(h, h)

        if self.use_sym_ctx_film:
            # Context -> Reply 4-head cross-attention (isolates reply pragmatics conditioned on context!)
            self.rev_cross_q = nn.Linear(h, 256)
            self.rev_cross_k = nn.Linear(h, 256)
            self.rev_cross_v = nn.Linear(h, h)
            self.rev_r_out_proj = nn.Linear(h, h)
            # Zero-init residual blend from context-guided reply pool into r_prag
            self.rev_r_gate = nn.Parameter(torch.tensor(0.0))

        self.ctx_film_trunk = nn.Sequential(
            nn.Linear(h * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ctx_film_gamma = nn.Linear(256, h)
        self.ctx_film_beta = nn.Linear(256, h)
        nn.init.zeros_(self.ctx_film_gamma.weight)
        nn.init.zeros_(self.ctx_film_gamma.bias)
        nn.init.zeros_(self.ctx_film_beta.weight)
        nn.init.zeros_(self.ctx_film_beta.bias)

        # Feature vector: [cls, r_mean, r_ctx, r_max, c_mean, c_cross, c_max, prod, signed_diff, abs_diff, hc]
        in_dim = h * 10 + 1
        self.feat_norm = nn.LayerNorm(in_dim)
        self.msd_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])

        self.att_proj = nn.Sequential(
            nn.Linear(in_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.att_emo_head = nn.Linear(head_dim, len(LABELS))

        self.sarc_proj = nn.Sequential(
            nn.Linear(in_dim + head_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sarc_head = nn.Linear(head_dim, self.num_sarc_heads)

        # Strictly reply-pure surface_hostile head (reads ONLY unmodulated [r_mean, r_attn, r_max]!)
        self.surf_feat_norm = nn.LayerNorm(h * 3)
        self.surf_proj = nn.Sequential(
            nn.Linear(h * 3, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.surf_head = nn.Linear(head_dim, 1)

        self.host_proj = nn.Sequential(
            nn.Linear(in_dim + head_dim * 3, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.host_head = nn.Linear(head_dim, self.num_host_heads)

        self.emo_proj = nn.Sequential(
            nn.Linear(in_dim + head_dim * 4, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.emo_head = nn.Linear(head_dim, len(LABELS))

        # 6. Training-only Feature Hint Projection (aligned across 24L -> lite/mini/tiny; unused at inference!)
        if self.hint_dim > 0:
            self.hint_proj = nn.Sequential(
                nn.Linear(head_dim * 4, self.hint_dim),
                nn.LayerNorm(self.hint_dim),
            )
        else:
            self.hint_proj = None

    def set_phonetic_tables(self, init_ids, final_ids, tone_ids):
        dev = self.vocab_init_ids.device
        self.vocab_init_ids.copy_(torch.as_tensor(init_ids, dtype=torch.int16, device=dev))
        self.vocab_final_ids.copy_(torch.as_tensor(final_ids, dtype=torch.int16, device=dev))
        self.vocab_tone_ids.copy_(torch.as_tensor(tone_ids, dtype=torch.int16, device=dev))

    def set_glyph_v13_tables(self, c1, c2, c3, c4, top_st, sub_st, comp_idf_init=None):
        dev = self.vocab_glyph_c1.device
        self.vocab_glyph_c1.copy_(torch.as_tensor(c1, dtype=torch.int16, device=dev))
        self.vocab_glyph_c2.copy_(torch.as_tensor(c2, dtype=torch.int16, device=dev))
        self.vocab_glyph_c3.copy_(torch.as_tensor(c3, dtype=torch.int16, device=dev))
        self.vocab_glyph_c4.copy_(torch.as_tensor(c4, dtype=torch.int16, device=dev))
        self.vocab_glyph_top_st.copy_(torch.as_tensor(top_st, dtype=torch.int16, device=dev))
        self.vocab_glyph_sub_st.copy_(torch.as_tensor(sub_st, dtype=torch.int16, device=dev))
        if self.use_glyph_v13 and comp_idf_init is not None:
            with torch.no_grad():
                t = torch.as_tensor(comp_idf_init, dtype=self.glyph_comp_salience.weight.dtype, device=dev)
                self.glyph_comp_salience.weight[:, 0].copy_(t)
                self.glyph_comp_salience.weight[0, 0].zero_()

    def set_ascii_tables(self, a1, a2, a3, a4):
        if not self.use_ascii_stream:
            return
        dev = self.vocab_ascii_c1.device
        self.vocab_ascii_c1.copy_(torch.as_tensor(a1, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c2.copy_(torch.as_tensor(a2, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c3.copy_(torch.as_tensor(a3, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c4.copy_(torch.as_tensor(a4, dtype=torch.uint8, device=dev))

    def _encode_glyph_v13(self, ids, dtype):
        """IDF-salience weighted 4-slot recursive IDS pooling + 2-level structure (ONNX/WASM/MPS safe)."""
        gc1 = self.vocab_glyph_c1[ids].long()
        gc2 = self.vocab_glyph_c2[ids].long()
        gc3 = self.vocab_glyph_c3[ids].long()
        gc4 = self.vocab_glyph_c4[ids].long()
        top_st = self.vocab_glyph_top_st[ids].long()
        sub_st = self.vocab_glyph_sub_st[ids].long()
        glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0) | (gc4 > 0)

        if self.training:
            # Multi-slot component dropout: randomly drop 1 slot when >=2 components exist (p=0.25)
            # + 20% structural operator dropout so visual bodies match across radical/structure shifts!
            has_multi = (gc1 > 0) & (gc2 > 0)
            u = torch.rand(ids.shape, device=ids.device)
            gc1_e = gc1.masked_fill(has_multi & (u < 0.08), 0)
            gc2_e = gc2.masked_fill(has_multi & (u >= 0.08) & (u < 0.18), 0)
            gc3_e = gc3.masked_fill(has_multi & (u >= 0.18) & (u < 0.25), 0)
            gc4_e = gc4
            top_e = top_st.masked_fill(glyph_mask & (torch.rand(ids.shape, device=ids.device) < 0.20), 0)
            sub_e = sub_st.masked_fill(glyph_mask & (torch.rand(ids.shape, device=ids.device) < 0.25), 0)
        else:
            gc1_e, gc2_e, gc3_e, gc4_e, top_e, sub_e = gc1, gc2, gc3, gc4, top_st, sub_st

        if not self.use_glyph_v13:
            m1 = (gc1_e > 0).unsqueeze(-1).to(dtype)
            m2 = (gc2_e > 0).unsqueeze(-1).to(dtype)
            m3 = (gc3_e > 0).unsqueeze(-1).to(dtype)
            cnt = (m1 + m2 + m3).clamp(min=1.0)
            comp_mean = (
                self.glyph_comp_emb(gc1_e).to(dtype) * m1
                + self.glyph_comp_emb(gc2_e).to(dtype) * m2
                + self.glyph_comp_emb(gc3_e).to(dtype) * m3
            ) / cnt
            return torch.cat([comp_mean, self.glyph_struct_emb(top_e).to(dtype)], dim=-1), glyph_mask

        # Stack 4 component slots -> [B, L, 4]
        slots = torch.stack([gc1_e, gc2_e, gc3_e, gc4_e], dim=-1)  # [B, L, 4]
        slot_active = slots > 0  # [B, L, 4]
        e_slots = self.glyph_comp_emb(slots).to(dtype)  # [B, L, 4, 48]

        # IDF-initialized learnable salience attention over the 4 slots (pure masked softmax!)
        sal_logits = self.glyph_comp_salience(slots).squeeze(-1).float()  # [B, L, 4]
        # Avoid all -1e4 row when non-Hanzi (safe fallback: slot 0 unmasked, then masked out by glyph_mask)
        has_slot = slot_active.any(dim=-1, keepdim=True)  # [B, L, 1]
        sal_masked = sal_logits.masked_fill(~slot_active, -1e4)
        # Ensure non-Hanzi rows have finite softmax (0.0 on slot 0) without boolean torch.where:
        sal_safe = sal_masked * has_slot.float() + (1.0 - has_slot.float()) * (-1e4 * (1.0 - self.glyph_slot_fallback))
        sal_w = torch.softmax(sal_safe, dim=-1).to(dtype) * has_slot.to(dtype)  # [B, L, 4]

        comp_sal = (e_slots * sal_w.unsqueeze(-1)).sum(dim=-2)  # [B, L, 48]
        # Elementwise max across active slots (preserves sharpest diagnostic body cue)
        e_max_in = e_slots.masked_fill(~slot_active.unsqueeze(-1), -1e4)
        comp_max = self.glyph_max_proj(e_max_in.max(dim=-2).values * has_slot.to(dtype))  # [B, L, 24]

        gl_cat = torch.cat(
            [
                comp_sal,
                comp_max,
                self.glyph_struct_emb(top_e).to(dtype),
                self.glyph_sub_struct_emb(sub_e).to(dtype),
            ],
            dim=-1,
        ) * glyph_mask.unsqueeze(-1).to(dtype)
        return gl_cat, glyph_mask

    def _encode_ascii(self, ids, dtype):
        """Vocab-aligned position-sensitive ASCII 4-char embedding (84 KB buffers, ONNX safe)."""
        a1 = self.vocab_ascii_c1[ids].long()
        a2 = self.vocab_ascii_c2[ids].long()
        a3 = self.vocab_ascii_c3[ids].long()
        a4 = self.vocab_ascii_c4[ids].long()
        ascii_mask = (a1 > 0) | (a2 > 0) | (a3 > 0) | (a4 > 0)
        cat = torch.cat(
            [
                self.ascii_char_emb(a1),
                self.ascii_char_emb(a2),
                self.ascii_char_emb(a3),
                self.ascii_char_emb(a4),
            ],
            dim=-1,
        ).to(dtype)
        asc_vec = self.ascii_proj(cat) * ascii_mask.unsqueeze(-1).to(dtype)
        return asc_vec, ascii_mask

    def _msd_linear(self, x, head):
        if self.use_msd and self.training:
            return torch.stack([head(d(x)) for d in self.msd_drops], dim=0).mean(dim=0)
        return head(x)

    def forward(self, ids, types, mask, has_ctx, return_aux: bool = False):
        w_emb = self.bert.embeddings.word_embeddings(ids)
        pi = self.vocab_init_ids[ids].long()
        pf = self.vocab_final_ids[ids].long()
        pt = self.vocab_tone_ids[ids].long()
        hanzi_mask = (pi > 0) | (pf > 0)
        has_py = hanzi_mask.unsqueeze(-1).to(w_emb.dtype)

        if self.training:
            tone_drop = hanzi_mask & (torch.rand(ids.shape, device=ids.device) < 0.25)
            pt_eff = pt.masked_fill(tone_drop, 0)
        else:
            pt_eff = pt

        py_cat = torch.cat(
            [self.py_init_emb(pi), self.py_final_emb(pf), self.py_tone_emb(pt_eff)],
            dim=-1,
        )
        py_vec = self.py_proj(py_cat).to(w_emb.dtype)
        gate_eff = torch.tanh(self.py_gate).to(w_emb.dtype) * has_py

        if self.training and self.ortho_drop_p > 0.0 and hanzi_mask.any():
            u = torch.rand(ids.shape, device=ids.device)
            p_zero = self.ortho_drop_p * 0.625
            zero_m = hanzi_mask & (u < p_zero)
            swap_m = hanzi_mask & (u >= p_zero) & (u < self.ortho_drop_p)
            if swap_m.any():
                hanzi_embs = w_emb.detach()[hanzi_mask]
                if hanzi_embs.size(0) > 1:
                    rand_idx = torch.randint(0, hanzi_embs.size(0), (int(swap_m.sum().item()),), device=ids.device)
                    w_emb = w_emb.clone()
                    w_emb[swap_m] = hanzi_embs[rand_idx]
            if zero_m.any():
                w_emb = w_emb.masked_fill(zero_m.unsqueeze(-1), 0.0)
                zm_f = zero_m.unsqueeze(-1).to(gate_eff.dtype)
                gate_eff = zm_f + (1.0 - zm_f) * gate_eff

        gl_cat, glyph_mask = self._encode_glyph_v13(ids, w_emb.dtype)
        gl_delta = self.glyph_proj(gl_cat).to(w_emb.dtype) * (
            torch.tanh(self.glyph_gate).to(w_emb.dtype) * glyph_mask.unsqueeze(-1).to(w_emb.dtype)
        )
        emb_in = w_emb + py_vec * gate_eff + gl_delta

        asc_cat, ascii_mask = (
            self._encode_ascii(ids, w_emb.dtype) if self.use_ascii_stream else (None, None)
        )

        out = self.bert(
            inputs_embeds=emb_in,
            token_type_ids=types,
            attention_mask=mask,
            output_hidden_states=True,
        )
        last4 = torch.stack(out.hidden_states[-4:], dim=0)
        lw = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        h = (last4 * lw).sum(dim=0)

        words = mask.bool() & (ids != 101) & (ids != 102)
        r_mask = words & (types == 0)
        c_mask = words & (types == 1)

        def _mean(m):
            mf = m.unsqueeze(-1).to(h.dtype)
            return (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)

        def _max(m):
            has_any = m.any(dim=1, keepdim=True)
            safe_m = (has_any & m) | ((~has_any) & mask.bool())
            return h.masked_fill(~safe_m.unsqueeze(-1), -1e4).max(dim=1).values

        cls_vec = h[:, 0]
        r_mean = _mean(r_mask)
        r_max = _max(r_mask)
        hc = has_ctx.to(h.dtype)
        c_mean = _mean(c_mask) * hc
        c_max = _max(c_mask) * hc

        r_has = r_mask.any(dim=1, keepdim=True)
        safe_r = (r_has & r_mask) | ((~r_has) & mask.bool())
        c_has = c_mask.any(dim=1, keepdim=True)
        safe_c = (c_has & c_mask) | ((~c_has) & mask.bool())

        B, L, H_dim = h.shape
        nh = self.n_pool_heads
        hd = H_dim // nh

        # 4-head multi-aspect reply pooling (pure reply tokens -> used by reply-pure surf_head too!)
        r_scores = self.r_attn_proj(h).transpose(1, 2).masked_fill(~safe_r[:, None, :], -1e4)
        r_w = torch.softmax(r_scores.float(), dim=-1).to(h.dtype)
        r_v = self.r_v_proj(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
        r_attn = self.r_out_proj(torch.matmul(r_w.unsqueeze(2), r_v).squeeze(2).reshape(B, H_dim))

        # 4-head Reply -> Context cross-attention
        q = self.cross_q(r_attn).view(B, nh, 1, 64)
        k = self.cross_k(h).view(B, L, nh, 64).permute(0, 2, 1, 3)
        v = self.cross_v(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
        c_scores = (torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / 8.0).masked_fill(~safe_c[:, None, :], -1e4)
        c_w = torch.softmax(c_scores.float(), dim=-1).to(h.dtype)
        c_cross = self.c_out_proj(torch.matmul(c_w.unsqueeze(2), v).squeeze(2).reshape(B, H_dim)) * hc

        # Symmetric Context -> Reply 4-head cross-attention + Dual-Slot FiLM modulation
        if self.use_sym_ctx_film:
            rq = self.rev_cross_q(c_cross + c_mean).view(B, nh, 1, 64)
            rk = self.rev_cross_k(h).view(B, L, nh, 64).permute(0, 2, 1, 3)
            rv = self.rev_cross_v(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
            rr_scores = (torch.matmul(rq, rk.transpose(-2, -1)).squeeze(2) / 8.0).masked_fill(~safe_r[:, None, :], -1e4)
            rr_w = torch.softmax(rr_scores.float(), dim=-1).to(h.dtype)
            r_cross_c = self.rev_r_out_proj(torch.matmul(rr_w.unsqueeze(2), rv).squeeze(2).reshape(B, H_dim)) * hc
            r_prag_base = r_attn + torch.tanh(self.rev_r_gate).to(h.dtype) * r_cross_c
        else:
            r_prag_base = r_attn

        film_h = self.ctx_film_trunk(torch.cat([c_mean, c_cross], dim=-1))
        gamma = 1.0 + 0.5 * torch.tanh(self.ctx_film_gamma(film_h)) * hc
        beta = 0.5 * torch.tanh(self.ctx_film_beta(film_h)) * hc
        r_ctx = r_prag_base * gamma + beta

        prod = (r_ctx * c_cross) * hc
        signed_diff = (r_ctx - c_cross) * hc
        abs_diff = signed_diff.abs()
        feats = torch.cat(
            [cls_vec, r_mean, r_ctx, r_max, c_mean, c_cross, c_max, prod, signed_diff, abs_diff, hc],
            dim=-1,
        )
        base = self.feat_norm(feats)

        att_h = self.att_proj(base)
        att_emo_logits = self._msd_linear(att_h, self.att_emo_head)

        sarc_h = self.sarc_proj(torch.cat([base, att_h], dim=-1))
        sarc_logits = self._msd_linear(sarc_h, self.sarc_head)

        # Dual-stream Phonetic + Glyph + ASCII Sequence Encoder
        py_pooled, has_py_reply = self.py_seq_encoder(
            pi,
            pf,
            pt,
            self.py_init_emb,
            self.py_final_emb,
            self.py_tone_emb,
            r_mask,
            hanzi_mask,
            mask,
            gl_cat=gl_cat,
            glyph_mask=glyph_mask,
            asc_cat=asc_cat,
            ascii_mask=ascii_mask,
        )
        py_pooled = py_pooled.to(h.dtype)
        has_py_reply = has_py_reply.to(h.dtype)
        py_surf_h = self.py_to_surf(py_pooled) * has_py_reply
        py_host_h = self.py_to_host(py_pooled) * has_py_reply

        # Strictly reply-pure surface_hostile trunk + BERT-conditioned dynamic dual-stream fusion
        surf_base = self.surf_feat_norm(torch.cat([r_mean, r_attn, r_max], dim=-1))
        surf_h = self.surf_proj(surf_base)
        if self.use_gated_dual_fusion:
            dyn_sf = torch.sigmoid(self.py_surf_dyn_gate(torch.cat([r_attn, py_pooled], dim=-1))).to(h.dtype)
            dyn_ho = torch.sigmoid(self.py_host_dyn_gate(torch.cat([r_ctx, py_pooled], dim=-1))).to(h.dtype)
            surf_h = surf_h + (torch.tanh(self.py_surf_gate).to(h.dtype) * dyn_sf) * py_surf_h
        else:
            dyn_ho = None
            surf_h = surf_h + torch.tanh(self.py_surf_gate).to(h.dtype) * py_surf_h
        surf_logit = self._msd_linear(surf_h, self.surf_head).squeeze(-1)

        host_h = self.host_proj(torch.cat([base, att_h, sarc_h, surf_h], dim=-1))
        if self.use_gated_dual_fusion and dyn_ho is not None:
            host_h = host_h + (torch.tanh(self.py_host_gate).to(h.dtype) * dyn_ho) * py_host_h
        else:
            host_h = host_h + torch.tanh(self.py_host_gate).to(h.dtype) * py_host_h
        host_logit = self._msd_linear(host_h, self.host_head)

        emo_h = self.emo_proj(torch.cat([base, att_h, sarc_h, host_h, surf_h], dim=-1))
        emo_logits = self._msd_linear(emo_h, self.emo_head)

        if return_aux:
            py_surf_aux = self._msd_linear(py_surf_h, self.py_aux_surf_head).squeeze(-1)
            py_host_aux = self._msd_linear(py_host_h, self.py_aux_host_head)
            hint_vec = (
                self.hint_proj(torch.cat([att_h, sarc_h, host_h, surf_h], dim=-1))
                if self.hint_proj is not None
                else None
            )
            return {
                "emo_logits": emo_logits,
                "sarc_logits": sarc_logits,
                "host_logits": host_logit,
                "surf_logits": surf_logit,
                "att_emo_logits": att_emo_logits,
                "py_surf_aux": py_surf_aux,
                "py_host_aux": py_host_aux,
                "has_py_reply": has_py_reply.squeeze(-1),
                "hint_vec": hint_vec,
            }
        return emo_logits, sarc_logits, host_logit, surf_logit


def estimate_int8_onnx_mb(net: nn.Module) -> dict:
    """Estimate realistic dynamic-INT8 ONNX file size (matching ORT MatMul/Gemm/Gather QUInt8).

    Linear + Embedding weights -> ~1.02 bytes/param (INT8 + per-channel scales/zps).
    Conv1d, LayerNorm, biases, scalars -> 4 bytes/param (kept FP32).
    Buffers -> exact `numel * element_size` bytes (`int16` = 2B, `uint8` = 1B).
    Training-only modules (`py_aux_*`, `hint_proj`) excluded since ONNX export runs `return_aux=False`.
    """
    quant_bytes = 0.0
    fp32_bytes = 0.0
    buf_bytes = 0.0
    total_params = 0
    infer_params = 0

    train_only_prefixes = ("py_aux_surf_head.", "py_aux_host_head.", "hint_proj.", "py_seq_encoder.fuzzy_")
    linear_or_emb_weight_names = set()
    for mname, mod in net.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            linear_or_emb_weight_names.add(f"{mname}.weight")

    for pname, p in net.named_parameters():
        total_params += p.numel()
        if pname.startswith(train_only_prefixes):
            continue
        infer_params += p.numel()
        if pname in linear_or_emb_weight_names:
            # 1 byte weight + small per-channel scale/zp overhead (~2%)
            quant_bytes += p.numel() * 1.02
        else:
            fp32_bytes += p.numel() * 4.0

    for bname, b in net.named_buffers():
        if bname.startswith(train_only_prefixes):
            continue
        buf_bytes += b.numel() * b.element_size()

    # ONNX protobuf graph metadata overhead (~0.25 MB)
    est_mb = (quant_bytes + fp32_bytes + buf_bytes) / (1024 * 1024) + 0.25
    return {
        "total_params": total_params,
        "infer_params": infer_params,
        "quant_weights_mb": round(quant_bytes / (1024 * 1024), 2),
        "fp32_ops_mb": round(fp32_bytes / (1024 * 1024), 2),
        "buffers_mb": round(buf_bytes / (1024 * 1024), 2),
        "est_int8_onnx_mb": round(est_mb, 2),
    }
