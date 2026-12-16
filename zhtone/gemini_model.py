"""End-to-end multi-task Chinese tone model (emotions, sarcasm, implied hostility).

Zero regex post-processing layers: all pragmatic reasoning is learned directly
in the neural encoder and coupled multi-task heads.
"""

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

from .data import LABELS
from .glyph import NUM_GLYPH_COMPS, NUM_GLYPH_STRUCTS
from .phonetic import FINAL_TO_ID, INITIAL_TO_ID, NUM_FINALS, NUM_INITIALS, NUM_TONES

MAX_LEN = 160

EMOJI_SPECS = [
    ("[EMO_IRONIC_SMILE]", ("🙂", "[微笑]")),
    ("[EMO_WARM_SMILE]", ("😊", "😄", "😃", "😁", "🥰", "☺️", "[开心]", "[嘻嘻]", "[愉快]")),
    ("[EMO_DOGE]", ("🙃", "🐶", "[狗头]", "[doge]", "[二哈]")),
    ("[EMO_ROLL_EYE]", ("🙄", "[白眼]")),
    ("[EMO_CELEBRATE]", ("🎉", "🎊", "🥳", "[庆祝]", "[撒花]")),
    ("[EMO_ANGRY]", ("😡", "😠", "🤬", "[怒]", "[愤怒]")),
    ("[EMO_DISGUST]", ("🤢", "🤮", "[吐]", "[恶心]")),
    ("[EMO_SAD]", ("😢", "😭", "😞", "😔", "[泪]", "[悲伤]", "[大哭]")),
    ("[EMO_FEAR]", ("😨", "😱", "😰", "[害怕]", "[惊恐]")),
    ("[EMO_SURPRISE]", ("😲", "😮", "🤯", "[吃惊]", "[惊讶]")),
]
SPECIAL_EMOJI_TOKENS = [tok for tok, _ in EMOJI_SPECS]
MODE_EVENT_TOKEN = "[MODE_EVENT]"
SPECIAL_TOKENS_V3 = SPECIAL_EMOJI_TOKENS + [MODE_EVENT_TOKEN]
SYMBOL_TO_TOKEN = {sym.lower(): tok for tok, syms in EMOJI_SPECS for sym in syms}
EMOJI_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(SYMBOL_TO_TOKEN, key=len, reverse=True)),
    re.IGNORECASE,
)
# v6+ CLDR mode: detach literal `🐶` from `[EMO_DOGE]` (keeping `[狗头]/[doge]/[二哈]/🙃`)
# so standard Unicode CLDR linearizes `🐶` to `狗脸` instead of forcing playful doge-meme semantics.
SYMBOL_TO_TOKEN_V6 = {k: v for k, v in SYMBOL_TO_TOKEN.items() if k != "🐶"}
EMOJI_RE_V6 = re.compile(
    "|".join(re.escape(k) for k in sorted(SYMBOL_TO_TOKEN_V6, key=len, reverse=True)),
    re.IGNORECASE,
)

_CLDR_CACHE = None


def _get_cldr_emoji():
    global _CLDR_CACHE
    if _CLDR_CACHE is None:
        p = Path(__file__).resolve().parent / "cldr_emoji_zh.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            keys = sorted([k for k in raw.keys() if k.lower() not in SYMBOL_TO_TOKEN_V6], key=len, reverse=True)
            pat = re.compile("|".join(re.escape(k) for k in keys)) if keys else None
            _CLDR_CACHE = (raw, pat)
        else:
            _CLDR_CACHE = ({}, None)
    return _CLDR_CACHE


def normalize_text(text: str, *, keep_emoji_tokens: bool = True, cldr_emoji: bool = False) -> str:
    """General text normalization: preserve known affective symbols as special tokens;
    when `cldr_emoji=True` (v6+), linearize remaining emojis via standard Unicode CLDR zh names
    and NFKC-normalize enclosed CJK ideographs before stripping unmapped supplementary Unicode.
    """
    if not isinstance(text, str):
        return ""
    if len(text) > 8000:
        text = text[:4000] + " " + text[-4000:]

    if cldr_emoji and keep_emoji_tokens:
        sym_map = SYMBOL_TO_TOKEN_V6
        sym_re = EMOJI_RE_V6
    else:
        sym_map = SYMBOL_TO_TOKEN
        sym_re = EMOJI_RE

    def _replace(m):
        return f" {sym_map[m.group().lower()]} " if keep_emoji_tokens else ""

    text = sym_re.sub(_replace, text)

    if cldr_emoji and keep_emoji_tokens:
        # Normalize Enclosed Ideographic Supplement (e.g., 🈵 -> 満, 🈶 -> 有, 🈚 -> 無) before stripping
        text = "".join(
            unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch
            for ch in text
        )
        cldr_map, cldr_re = _get_cldr_emoji()
        if cldr_re is not None:
            text = cldr_re.sub(lambda m: cldr_map[m.group()], text)

    # Strip unmapped supplementary Unicode (unmapped emojis, Ext-B CJK) & variation selectors so [UNK] never leaks.
    cleaned = []
    for ch in text:
        cp = ord(ch)
        if cp in (0xFE0E, 0xFE0F, 0x200D):
            continue
        if cp >= 0x10000:
            continue
        if 0x2600 <= cp <= 0x27BF or 0x2300 <= cp <= 0x23FF:
            continue
        cleaned.append(ch)
    out = unicodedata.normalize("NFKC", "".join(cleaned))
    out = re.sub(r"\s+", " ", out).strip()
    return out


def clip_head_tail(ids, limit: int):
    if len(ids) <= limit:
        return ids
    if limit <= 0:
        return []
    head = limit // 3
    return ids[:head] + ids[-(limit - head) :]


def pack_batch_inputs(
    tok,
    replies,
    contexts,
    earlier_list=None,
    max_len: int = MAX_LEN,
    keep_emoji_tokens: bool = True,
    is_event=None,
    cldr_emoji: bool = False,
):
    """Pack (reply/event, previous/context, earlier) with segment IDs and guaranteed tail preservation."""
    n = len(replies)
    if earlier_list is None:
        earlier_list = [() for _ in range(n)]
    if is_event is None:
        ev_flags = [False] * n
    elif isinstance(is_event, bool):
        ev_flags = [is_event] * n
    else:
        ev_flags = [bool(x) for x in is_event]

    ev_tok_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN)
    has_ev_tok = ev_tok_id is not None and ev_tok_id != tok.unk_token_id

    r_texts = [normalize_text(r, keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) or "。" for r in replies]
    p_texts = [normalize_text(p or "", keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) for p in contexts]
    e1_texts = [normalize_text(ts[-1], keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) if ts else "" for ts in earlier_list]
    e2_texts = [normalize_text(ts[-2], keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) if len(ts) > 1 else "" for ts in earlier_list]

    def _enc(texts):
        return tok(texts, add_special_tokens=False, verbose=False)["input_ids"]

    rs, ps, h1s, h2s = _enc(r_texts), _enc(p_texts), _enc(e1_texts), _enc(e2_texts)
    out = []
    for r, p, h1, h2, ev_flag in zip(rs, ps, h1s, h2s, ev_flags):
        ev_prefix = [ev_tok_id] if (ev_flag and has_ev_tok) else []
        budget = max_len - 3 - len(ev_prefix)
        ctx_reserve = min(len(p), budget // 2) if p else 0
        hist_reserve = min(len(h1) + len(h2), budget // 6) if h1 else 0
        r_budget = max(24, budget - ctx_reserve - hist_reserve)
        r_ids = clip_head_tail(r, r_budget)

        rem = budget - len(r_ids)
        hist_budget = min(rem // 3, len(h1) + len(h2) + 2) if h1 else 0
        p_ids = clip_head_tail(p, max(0, rem - hist_budget))

        free = rem - len(p_ids)
        hist_ids = []
        for hh, alloc in ((h1, free * 2 // 3 if h2 else free), (h2, free)):
            take = min(alloc, free - len(hist_ids)) - 1
            if hh and take > 0:
                hist_ids = [*clip_head_tail(hh, take), tok.sep_token_id, *hist_ids]

        tail = ev_prefix + hist_ids + p_ids
        has_ctx = 1.0 if len(tail) > 0 else 0.0
        if tail:
            ids = [tok.cls_token_id] + r_ids + [tok.sep_token_id] + tail + [tok.sep_token_id]
            types = [0] * (len(r_ids) + 2) + [1] * (len(tail) + 1)
        else:
            ids = [tok.cls_token_id] + r_ids + [tok.sep_token_id]
            types = [0] * (len(r_ids) + 2)
        out.append((ids, types, has_ctx))
    return out


def collate_packed(items, device):
    w = max(len(x[0]) for x in items)
    b = len(items)
    ids = np.zeros((b, w), dtype=np.int64)
    types = np.zeros((b, w), dtype=np.int64)
    mask = np.zeros((b, w), dtype=np.int64)
    has_ctx = np.zeros((b, 1), dtype=np.float32)
    for i, (a, t, hc) in enumerate(items):
        L = len(a)
        ids[i, :L] = a
        types[i, :L] = t
        mask[i, :L] = 1
        has_ctx[i, 0] = hc
    return (
        torch.from_numpy(ids).to(device),
        torch.from_numpy(types).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(has_ctx).to(device),
    )


class PhoneticSequenceEncoder(nn.Module):
    """Lightweight dual-stream Mandarin syllable sequence encoder (v8 / feature_version=9).

    Operates purely on reply Hanzi phonology (initial + final + tone) using multi-scale
    n-gram convolutions (k=1..4) and manual self-attention (MPS/ONNX safe), with training-time
    tone dropout & Mandarin fuzzy consonant/nasal invariance (`z<->zh`, `c<->ch`, `s<->sh`,
    `n<->l`, `an<->ang`, `en<->eng`, `in<->ing`, `ian<->iang`, `uan<->uang`).
    """

    def __init__(
        self,
        d_in: int = 144,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.15,
        extra_fuzzy: bool = False,
        extra_fuzzy_v11: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Static Mandarin fuzzy-phonology peer tables (no external runtime dependencies)
        f_init = list(range(NUM_INITIALS))
        fuzzy_pairs = [("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l")]
        if extra_fuzzy:
            fuzzy_pairs.append(("f", "h"))
        for a, b in fuzzy_pairs:
            ia, ib = INITIAL_TO_ID[a], INITIAL_TO_ID[b]
            f_init[ia], f_init[ib] = ib, ia
        if extra_fuzzy_v11:
            # Map retroflex `r` -> `l` cleanly without overwriting symmetric `n <-> l`
            f_init[INITIAL_TO_ID["r"]] = INITIAL_TO_ID["l"]
        f_fin = list(range(NUM_FINALS))
        fin_pairs = [("an", "ang"), ("en", "eng"), ("in", "ing"), ("ian", "iang"), ("uan", "uang")]
        if extra_fuzzy_v11:
            fin_pairs.append(("u", "v"))
        for a, b in fin_pairs:
            fa, fb = FINAL_TO_ID[a], FINAL_TO_ID[b]
            f_fin[fa], f_fin[fb] = fb, fa
        self.register_buffer("fuzzy_init_peer", torch.tensor(f_init, dtype=torch.long))
        self.register_buffer("fuzzy_final_peer", torch.tensor(f_fin, dtype=torch.long))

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

        # Manual multi-head self-attention block (avoids PyTorch 2.8 MPS SDPA L<=8 bug)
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
        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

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
    ):
        active_hanzi = hanzi_mask if glyph_mask is None else (hanzi_mask | glyph_mask)
        py_r_mask = r_mask & active_hanzi
        if self.training:
            # Stronger tone dropout + 12% Mandarin fuzzy initial/final jitter purely in phonetic stream
            td = py_r_mask & (torch.rand(pt.shape, device=pt.device) < 0.45)
            pt_eff = pt.masked_fill(td, 0)
            fi_swap = py_r_mask & (torch.rand(pi.shape, device=pi.device) < 0.12)
            ff_swap = py_r_mask & (torch.rand(pf.shape, device=pf.device) < 0.12)
            pi_eff = torch.where(fi_swap, self.fuzzy_init_peer[pi], pi)
            pf_eff = torch.where(ff_swap, self.fuzzy_final_peer[pf], pf)
        else:
            pi_eff, pf_eff, pt_eff = pi, pf, pt

        py_cat = torch.cat([py_init_emb(pi_eff), py_final_emb(pf_eff), py_tone_emb(pt_eff)], dim=-1)
        if gl_cat is not None:
            py_cat = torch.cat([py_cat, gl_cat.to(py_cat.dtype)], dim=-1)
        m_f = py_r_mask.unsqueeze(-1).to(py_cat.dtype)
        x = self.in_proj(py_cat) * m_f  # [B, L, D]

        # Multi-scale phonetic n-grams (1..4 syllables) with explicit ONNX-safe padding
        xt = x.transpose(1, 2)  # [B, D, L]
        c1 = self.conv1(xt)
        c2 = self.conv2(F.pad(xt, (0, 1)))
        c3 = self.conv3(F.pad(xt, (1, 1)))
        c4 = self.conv4(F.pad(xt, (1, 2)))
        c_cat = torch.cat([c1, c2, c3, c4], dim=1).transpose(1, 2)
        x = self.conv_norm(x + self.conv_drop(F.gelu(c_cat))) * m_f

        # Manual multi-head self-attention restricted to reply Hanzi tokens
        has_any = py_r_mask.any(dim=1, keepdim=True)
        safe_m = (has_any & py_r_mask) | ((~has_any) & full_mask.bool())
        xn = self.attn_norm(x)
        B, L, D = xn.shape
        qkv = self.qkv(xn).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, hd]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~safe_m[:, None, None, :], -1e4)
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        w = self.attn_drop(w)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = (x + self.attn_drop(self.out_proj(ctx))) * m_f
        x = (x + self.ffn(self.ffn_norm(x))) * m_f

        # Attentive + max pool over reply Hanzi tokens, zeroed cleanly if reply has no Hanzi
        p_scores = self.pool_attn(x).squeeze(-1).masked_fill(~safe_m, -1e4)
        p_w = torch.softmax(p_scores.float(), dim=-1).to(x.dtype)
        py_attn = torch.bmm(p_w.unsqueeze(1), x).squeeze(1)
        py_max = x.masked_fill(~safe_m.unsqueeze(-1), -1e4).max(dim=1).values
        has_py = has_any.to(x.dtype)
        return torch.cat([py_attn, py_max], dim=-1) * has_py, has_py


class GeminiToneNet(nn.Module):
    """Multi-task Chinese tone encoder with coupled sarcasm -> hostility -> true-emotion heads."""

    def __init__(
        self,
        config: BertConfig,
        head_dim: int = 384,
        dropout: float = 0.2,
        feature_version: int = 1,
        ortho_drop_p: float = 0.0,
    ):
        super().__init__()
        config.output_hidden_states = True
        self.feature_version = int(feature_version)
        self.ortho_drop_p = float(ortho_drop_p) if dropout > 0.0 else 0.0
        self.bert = BertModel(config, add_pooling_layer=False)
        self.layer_weights = nn.Parameter(torch.zeros(4))
        h = config.hidden_size
        # v1: cls, r_mean, r_max, c_mean, r*c, |r-c|, has_ctx (6h + 1), 2 sarc, 1 host
        # v2: cls, r_mean, r_max, c_mean, c_max, r*c, r-c (signed!), |r-c|, has_ctx (8h + 1), 2 sarc, 1 host
        # v3: same 8h + 1 pooling + [MODE_EVENT] token + dedicated event heads (3 sarc, 2 host)
        # v4: v3 + dedicated orthogonal surface_hostile head coupled into host_proj & emo_proj
        # v5: v4 + learned attentive reply pool (r_attn) + reply-guided context cross-attention (c_cross)
        #     (10h + 1) + upstream emotion/attitude trunk (att_h) feeding sarc/surf/host/emo
        #     + 3 dedicated hostility heads ([0]=standalone, [1]=social/dialogue, [2]=event)
        # v6: v5 + detached probability residual bridge (att_emo_probs + sarc_probs [+ surf_prob]) directly
        #     into surf_head & host_head so hostility heads can leverage 45K Weibo emotion + 27K sarcasm
        #     priors cleanly without distorting emotion/sarcasm calibration or breaking orthogonality.
        # v7: v5 + native Mandarin Chinese Pinyin phonetic residual embedding (initial+final+tone fused
        #     into BERT word embeddings via learned gate, zero runtime dependency via model buffers)
        #     + Multi-Sample Dropout (MSD) across all task readouts for stronger OOD generalization.
        # v8: v7 + reply-pure surface_hostile head (`surf_proj` reads only reply token pools
        #     [r_mean, r_attn, r_max], eliminating post-topic pollution in long social/event threads
        #     while keeping full context cross-attention for sarcasm, implied hostility, and emotion).
        # v9: v8 + Dual-Stream Phonetic Sequence Encoder (parallel multi-scale 1..4-syllable CNN +
        #     1-layer manual self-attention over reply Hanzi phonology with tone dropout & Mandarin
        #     fuzzy initial/final invariance) + late gated residual fusion into surf_h & host_h +
        #     auxiliary phonetic-only supervision heads during training.
        # v10: v9 + Multi-Aspect 4-Head Reply Pooling & 4-Head Reply-Guided Context Cross-Attention
        #      (prevents single-head pooling collapse on concessive/faux-empathy pivots & long threads)
        #      + expanded Mandarin fuzzy-initial invariance (`f<->h`).
        # v11: v10 + Context-Gated FiLM Modulation (`ctx_film_trunk/gamma/beta`, zero-init identity
        #      residual from `[c_mean, c_cross]` multiplicatively gating reply pragmatics while keeping
        #      `surf_proj` strictly reply-pure; 100% ONNX/WASM/MPS safe) + `r->l` & `u<->v` fuzzy phonology.
        # v12: v11 + Static IDS Glyph Component Encoder (Public-Domain BabelStone IDS.TXT buffers
        #      embedded inside model.safetensors, position-invariant shared component pooling with
        #      training-time component & structure dropout, fused into both BERT input embeddings
        #      and the multi-scale k=1..4 Phonetic+Glyph sequence encoder; zero runtime deps).
        in_dim = h * (10 if self.feature_version >= 5 else (8 if self.feature_version >= 2 else 6)) + 1
        self.num_sarc_heads = 3 if self.feature_version >= 3 else 2
        self.num_host_heads = 3 if self.feature_version >= 5 else (2 if self.feature_version >= 3 else 1)
        self.has_surface_head = self.feature_version >= 4
        self.has_att_trunk = self.feature_version >= 5
        self.has_prob_skip = self.feature_version == 6
        self.has_phonetic = self.feature_version >= 7
        self.use_msd = self.feature_version >= 7
        self.reply_pure_surf = self.feature_version >= 8
        self.has_dual_phonetic = self.feature_version >= 9
        self.has_multi_aspect_pool = self.feature_version >= 10
        self.has_ctx_film = self.feature_version >= 11
        self.has_glyph = self.feature_version >= 12

        if self.has_phonetic:
            self.register_buffer("vocab_init_ids", torch.zeros(config.vocab_size, dtype=torch.long))
            self.register_buffer("vocab_final_ids", torch.zeros(config.vocab_size, dtype=torch.long))
            self.register_buffer("vocab_tone_ids", torch.zeros(config.vocab_size, dtype=torch.long))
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
            self.py_gate = nn.Parameter(torch.tensor(0.05))

        if self.has_glyph:
            self.register_buffer("vocab_glyph_c1", torch.zeros(config.vocab_size, dtype=torch.long))
            self.register_buffer("vocab_glyph_c2", torch.zeros(config.vocab_size, dtype=torch.long))
            self.register_buffer("vocab_glyph_c3", torch.zeros(config.vocab_size, dtype=torch.long))
            self.register_buffer("vocab_glyph_struct", torch.zeros(config.vocab_size, dtype=torch.long))
            self.glyph_comp_emb = nn.Embedding(NUM_GLYPH_COMPS, 48, padding_idx=0)
            self.glyph_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 16, padding_idx=0)
            self.glyph_proj = nn.Sequential(
                nn.LayerNorm(64),
                nn.Linear(64, 128),
                nn.GELU(),
                nn.Linear(128, h),
            )
            nn.init.normal_(self.glyph_proj[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.glyph_proj[-1].bias)
            self.glyph_gate = nn.Parameter(torch.tensor(0.05))

        if self.has_dual_phonetic:
            self.py_seq_encoder = PhoneticSequenceEncoder(
                d_in=208 if self.has_glyph else 144,
                d_model=256,
                n_heads=4,
                dropout=min(dropout, 0.2),
                extra_fuzzy=self.feature_version >= 10,
                extra_fuzzy_v11=self.feature_version >= 11,
            )
            self.py_to_surf = nn.Sequential(
                nn.Linear(512, head_dim),
                nn.LayerNorm(head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.py_to_host = nn.Sequential(
                nn.Linear(512, head_dim),
                nn.LayerNorm(head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.py_surf_gate = nn.Parameter(torch.tensor(0.15))
            self.py_host_gate = nn.Parameter(torch.tensor(0.15))
            self.py_aux_surf_head = nn.Linear(head_dim, 1)
            self.py_aux_host_head = nn.Linear(head_dim, self.num_host_heads)

        if self.use_msd:
            self.msd_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])

        if self.has_att_trunk:
            if self.has_multi_aspect_pool:
                self.n_pool_heads = 4
                self.r_attn_proj = nn.Sequential(
                    nn.Linear(h, 256),
                    nn.Tanh(),
                    nn.Linear(256, self.n_pool_heads),
                )
                self.r_v_proj = nn.Linear(h, h)
                self.r_out_proj = nn.Linear(h, h)
                self.cross_q = nn.Linear(h, 256)
                self.cross_k = nn.Linear(h, 256)
                self.cross_v = nn.Linear(h, h)
                self.c_out_proj = nn.Linear(h, h)
            else:
                self.r_attn_proj = nn.Sequential(
                    nn.Linear(h, 256),
                    nn.Tanh(),
                    nn.Linear(256, 1),
                )
                self.cross_q = nn.Linear(h, 256)
                self.cross_k = nn.Linear(h, 256)
            if self.has_ctx_film:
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

        self.feat_norm = nn.LayerNorm(in_dim)

        if self.has_att_trunk:
            self.att_proj = nn.Sequential(
                nn.Linear(in_dim, head_dim),
                nn.LayerNorm(head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.att_emo_head = nn.Linear(head_dim, len(LABELS))

        sarc_in_dim = in_dim + (head_dim if self.has_att_trunk else 0)
        self.sarc_proj = nn.Sequential(
            nn.Linear(sarc_in_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # sarcasm logits: [0]=standalone, [1]=contextual (social/dialogue), ([2]=event in v3+)
        self.sarc_head = nn.Linear(head_dim, self.num_sarc_heads)

        if self.has_surface_head:
            if self.reply_pure_surf:
                self.surf_feat_norm = nn.LayerNorm(h * 3)
                surf_in_dim = h * 3
            else:
                surf_in_dim = in_dim + (head_dim * 2 if self.has_att_trunk else 0)
            self.surf_proj = nn.Sequential(
                nn.Linear(surf_in_dim, head_dim),
                nn.LayerNorm(head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # surface_hostile logit: explicit/overt verbal hostility across all domains
            surf_head_in = head_dim + (len(LABELS) + self.num_sarc_heads if self.has_prob_skip else 0)
            self.surf_head = nn.Linear(surf_head_in, 1)

        if self.has_att_trunk:
            host_in_dim = in_dim + head_dim * 3
        else:
            host_in_dim = in_dim + head_dim * (2 if self.has_surface_head else 1)
        self.host_proj = nn.Sequential(
            nn.Linear(host_in_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # hostility logits: v1-v2=[general], v3-v4=[general, event], v5-v6=[standalone, social/dialogue, event]
        host_head_in = head_dim + (len(LABELS) + self.num_sarc_heads + 1 if self.has_prob_skip else 0)
        self.host_head = nn.Linear(host_head_in, self.num_host_heads)

        if self.has_att_trunk:
            emo_in_dim = in_dim + head_dim * 4
        else:
            emo_in_dim = in_dim + head_dim * (3 if self.has_surface_head else 2)
        self.emo_proj = nn.Sequential(
            nn.Linear(emo_in_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.emo_head = nn.Linear(head_dim, len(LABELS))

    def set_phonetic_tables(self, init_ids, final_ids, tone_ids):
        """Populate registered vocab phonetic lookup buffers from `data/pinyin.txt`."""
        if not self.has_phonetic:
            return
        self.vocab_init_ids.copy_(torch.as_tensor(init_ids, dtype=torch.long, device=self.vocab_init_ids.device))
        self.vocab_final_ids.copy_(torch.as_tensor(final_ids, dtype=torch.long, device=self.vocab_final_ids.device))
        self.vocab_tone_ids.copy_(torch.as_tensor(tone_ids, dtype=torch.long, device=self.vocab_tone_ids.device))

    def set_glyph_tables(self, c1_ids, c2_ids, c3_ids, struct_ids):
        """Populate registered vocab IDS glyph component buffers from `data/ids.txt`."""
        if not self.has_glyph:
            return
        dev = self.vocab_glyph_c1.device
        self.vocab_glyph_c1.copy_(torch.as_tensor(c1_ids, dtype=torch.long, device=dev))
        self.vocab_glyph_c2.copy_(torch.as_tensor(c2_ids, dtype=torch.long, device=dev))
        self.vocab_glyph_c3.copy_(torch.as_tensor(c3_ids, dtype=torch.long, device=dev))
        self.vocab_glyph_struct.copy_(torch.as_tensor(struct_ids, dtype=torch.long, device=dev))

    def _encode_glyph(self, ids, dtype):
        """Position-invariant IDS glyph component pooling (ONNX/WASM/MPS safe)."""
        gc1 = self.vocab_glyph_c1[ids]
        gc2 = self.vocab_glyph_c2[ids]
        gc3 = self.vocab_glyph_c3[ids]
        gst = self.vocab_glyph_struct[ids]
        glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0)
        if self.training:
            # 20% single-component dropout when >=2 components exist (e.g., drop radical 辶/礻
            # to align 逼/福/幅/副/富 purely through shared visual body 畐) + 20% structure dropout
            has_multi = (gc1 > 0) & (gc2 > 0)
            u = torch.rand(ids.shape, device=ids.device)
            gc1_eff = gc1.masked_fill(has_multi & (u < 0.10), 0)
            gc2_eff = gc2.masked_fill(has_multi & (u >= 0.10) & (u < 0.20), 0)
            gst_eff = gst.masked_fill(glyph_mask & (torch.rand(ids.shape, device=ids.device) < 0.20), 0)
        else:
            gc1_eff, gc2_eff, gst_eff = gc1, gc2, gst
        gc3_eff = gc3
        m1 = (gc1_eff > 0).unsqueeze(-1).to(dtype)
        m2 = (gc2_eff > 0).unsqueeze(-1).to(dtype)
        m3 = (gc3_eff > 0).unsqueeze(-1).to(dtype)
        cnt = (m1 + m2 + m3).clamp(min=1.0)
        comp_mean = (
            self.glyph_comp_emb(gc1_eff).to(dtype) * m1
            + self.glyph_comp_emb(gc2_eff).to(dtype) * m2
            + self.glyph_comp_emb(gc3_eff).to(dtype) * m3
        ) / cnt
        gl_cat = torch.cat([comp_mean, self.glyph_struct_emb(gst_eff).to(dtype)], dim=-1)
        return gl_cat, glyph_mask

    def _msd_linear(self, x, head):
        if self.use_msd and self.training:
            return torch.stack([head(d(x)) for d in self.msd_drops], dim=0).mean(dim=0)
        return head(x)

    def forward(self, ids, types, mask, has_ctx, return_aux: bool = False):
        gl_cat = None
        glyph_mask = None
        if self.has_phonetic:
            w_emb = self.bert.embeddings.word_embeddings(ids)
            pi = self.vocab_init_ids[ids]
            pf = self.vocab_final_ids[ids]
            pt = self.vocab_tone_ids[ids]
            hanzi_mask = (pi > 0) | (pf > 0)
            has_py = hanzi_mask.unsqueeze(-1).to(w_emb.dtype)
            if self.training:
                # 25% tone dropout teaches (initial, final) invariance to cross-tone homophones
                # without perturbing pretrained orthographic BERT word embeddings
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
                # Stochastic orthographic dropout (5/8 pure phonetic + 3/8 wrong-Hanzi + true phonetic)
                # forces all transformer layers to understand spoken Mandarin across all 100k+ training rows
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
                    gate_eff = torch.where(zero_m.unsqueeze(-1), torch.ones_like(gate_eff), gate_eff)
            emb_in = w_emb + py_vec * gate_eff
            if self.has_glyph:
                gl_cat, glyph_mask = self._encode_glyph(ids, w_emb.dtype)
                gl_delta = self.glyph_proj(gl_cat).to(w_emb.dtype) * (
                    torch.tanh(self.glyph_gate).to(w_emb.dtype) * glyph_mask.unsqueeze(-1).to(w_emb.dtype)
                )
                emb_in = emb_in + gl_delta
            out = self.bert(
                inputs_embeds=emb_in,
                token_type_ids=types,
                attention_mask=mask,
                output_hidden_states=True,
            )
        else:
            out = self.bert(
                input_ids=ids,
                token_type_ids=types,
                attention_mask=mask,
                output_hidden_states=True,
            )
        # Weighted combination of the last 4 transformer layers
        last4 = torch.stack(out.hidden_states[-4:], dim=0)  # [4, B, L, H]
        lw = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        h = (last4 * lw).sum(dim=0)  # [B, L, H]

        words = mask.bool() & (ids != 101) & (ids != 102)
        r_mask = words & (types == 0)
        c_mask = words & (types == 1)

        def _mean(m):
            mf = m.unsqueeze(-1).to(h.dtype)
            return (h * mf).sum(1) / mf.sum(1).clamp(min=1.0)

        def _max(m):
            # Fallback to CLS if reply has no non-special tokens
            has_any = m.any(dim=1, keepdim=True)
            safe_m = (has_any & m) | ((~has_any) & mask.bool())
            masked = h.masked_fill(~safe_m.unsqueeze(-1), -1e4)
            return masked.max(dim=1).values

        cls_vec = h[:, 0]
        r_mean = _mean(r_mask)
        r_max = _max(r_mask)
        hc = has_ctx.to(h.dtype)
        c_mean = _mean(c_mask) * hc

        if self.has_att_trunk:
            r_has = r_mask.any(dim=1, keepdim=True)
            safe_r = (r_has & r_mask) | ((~r_has) & mask.bool())
            c_has = c_mask.any(dim=1, keepdim=True)
            safe_c = (c_has & c_mask) | ((~c_has) & mask.bool())

            if self.has_multi_aspect_pool:
                B, L, H_dim = h.shape
                nh = self.n_pool_heads
                hd = H_dim // nh
                # 4-head multi-aspect reply pooling (isolates opener, pivot, sarcasm & target spans simultaneously)
                r_scores = self.r_attn_proj(h).transpose(1, 2)  # [B, 4, L]
                r_scores = r_scores.masked_fill(~safe_r[:, None, :], -1e4)
                r_w = torch.softmax(r_scores.float(), dim=-1).to(h.dtype)  # [B, 4, L]
                r_v = self.r_v_proj(h).view(B, L, nh, hd).permute(0, 2, 1, 3)  # [B, 4, L, hd]
                r_slots = torch.matmul(r_w.unsqueeze(2), r_v).squeeze(2).reshape(B, H_dim)
                r_attn = self.r_out_proj(r_slots)

                # 4-head reply-guided context cross-attention (attends to multiple context evidence spans)
                q = self.cross_q(r_attn).view(B, nh, 1, 64)  # [B, 4, 1, 64]
                k = self.cross_k(h).view(B, L, nh, 64).permute(0, 2, 1, 3)  # [B, 4, L, 64]
                v = self.cross_v(h).view(B, L, nh, hd).permute(0, 2, 1, 3)  # [B, 4, L, hd]
                c_scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / 8.0  # [B, 4, L]
                c_scores = c_scores.masked_fill(~safe_c[:, None, :], -1e4)
                c_w = torch.softmax(c_scores.float(), dim=-1).to(h.dtype)  # [B, 4, L]
                c_slots = torch.matmul(c_w.unsqueeze(2), v).squeeze(2).reshape(B, H_dim)
                c_cross = self.c_out_proj(c_slots) * hc
            else:
                # Learned attentive reply pool (focuses on key pragmatic/hostile tokens in reply)
                r_scores = self.r_attn_proj(h).squeeze(-1)
                r_scores = r_scores.masked_fill(~safe_r, -1e4)
                r_w = torch.softmax(r_scores.float(), dim=-1).to(h.dtype)
                r_attn = torch.bmm(r_w.unsqueeze(1), h).squeeze(1)

                # Reply-guided cross-attention over context tokens (isolates referenced topic/target in long threads)
                q = self.cross_q(r_attn)  # [B, 256]
                k = self.cross_k(h)  # [B, L, 256]
                c_scores = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / (256.0 ** 0.5)
                c_scores = c_scores.masked_fill(~safe_c, -1e4)
                c_w = torch.softmax(c_scores.float(), dim=-1).to(h.dtype)
                c_cross = torch.bmm(c_w.unsqueeze(1), h).squeeze(1) * hc

            c_max = _max(c_mask) * hc
            if self.has_ctx_film:
                film_h = self.ctx_film_trunk(torch.cat([c_mean, c_cross], dim=-1))
                gamma = 1.0 + 0.5 * torch.tanh(self.ctx_film_gamma(film_h)) * hc
                beta = 0.5 * torch.tanh(self.ctx_film_beta(film_h)) * hc
                r_ctx = r_attn * gamma + beta
            else:
                r_ctx = r_attn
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

            py_surf_aux = None
            py_host_aux = None
            has_py_reply = None
            if self.has_dual_phonetic:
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
                )
                py_pooled = py_pooled.to(h.dtype)
                has_py_reply = has_py_reply.to(h.dtype)
                py_surf_h = self.py_to_surf(py_pooled) * has_py_reply
                py_host_h = self.py_to_host(py_pooled) * has_py_reply
                if return_aux:
                    py_surf_aux = self._msd_linear(py_surf_h, self.py_aux_surf_head).squeeze(-1)
                    py_host_aux = self._msd_linear(py_host_h, self.py_aux_host_head)

            if self.reply_pure_surf:
                surf_base = self.surf_feat_norm(torch.cat([r_mean, r_attn, r_max], dim=-1))
                surf_h = self.surf_proj(surf_base)
            else:
                surf_h = self.surf_proj(torch.cat([base, att_h, sarc_h], dim=-1))
            if self.has_dual_phonetic:
                surf_h = surf_h + torch.tanh(self.py_surf_gate).to(h.dtype) * py_surf_h

            if self.has_prob_skip:
                att_p = torch.softmax(att_emo_logits.float(), dim=-1).detach().to(h.dtype)
                sarc_p = torch.sigmoid(sarc_logits.float()).detach().to(h.dtype)
                surf_logit = self.surf_head(torch.cat([surf_h, att_p, sarc_p], dim=-1)).squeeze(-1)
                surf_p = torch.sigmoid(surf_logit.float()).unsqueeze(-1).detach().to(h.dtype)
                host_h = self.host_proj(torch.cat([base, att_h, sarc_h, surf_h], dim=-1))
                host_logit = self.host_head(torch.cat([host_h, att_p, sarc_p, surf_p], dim=-1))  # [B, 3]
            else:
                surf_logit = self._msd_linear(surf_h, self.surf_head).squeeze(-1)
                host_h = self.host_proj(torch.cat([base, att_h, sarc_h, surf_h], dim=-1))
                if self.has_dual_phonetic:
                    host_h = host_h + torch.tanh(self.py_host_gate).to(h.dtype) * py_host_h
                host_logit = self._msd_linear(host_h, self.host_head)  # [B, 3]

            emo_h = self.emo_proj(torch.cat([base, att_h, sarc_h, host_h, surf_h], dim=-1))
            emo_logits = self._msd_linear(emo_h, self.emo_head)

            if return_aux:
                if self.has_dual_phonetic:
                    return (
                        emo_logits,
                        sarc_logits,
                        host_logit,
                        surf_logit,
                        att_emo_logits,
                        py_surf_aux,
                        py_host_aux,
                        has_py_reply.squeeze(-1),
                    )
                return emo_logits, sarc_logits, host_logit, surf_logit, att_emo_logits
            return emo_logits, sarc_logits, host_logit, surf_logit

        prod = (r_mean * c_mean) * hc
        signed_diff = (r_mean - c_mean) * hc
        abs_diff = signed_diff.abs()

        if self.feature_version >= 2:
            c_max = _max(c_mask) * hc
            feats = torch.cat(
                [cls_vec, r_mean, r_max, c_mean, c_max, prod, signed_diff, abs_diff, hc], dim=-1
            )
        else:
            feats = torch.cat([cls_vec, r_mean, r_max, c_mean, prod, abs_diff, hc], dim=-1)
        base = self.feat_norm(feats)

        sarc_h = self.sarc_proj(base)
        sarc_logits = self.sarc_head(sarc_h)  # [B, 2] or [B, 3]

        if self.has_surface_head:
            surf_h = self.surf_proj(base)
            surf_logit = self.surf_head(surf_h).squeeze(-1)  # [B]
            host_h = self.host_proj(torch.cat([base, sarc_h, surf_h], dim=-1))
            host_logit = self.host_head(host_h)  # [B, 2]
            emo_h = self.emo_proj(torch.cat([base, sarc_h, host_h, surf_h], dim=-1))
            emo_logits = self.emo_head(emo_h)  # [B, 7]
            host_out = host_logit.squeeze(-1) if self.num_host_heads == 1 else host_logit
            return emo_logits, sarc_logits, host_out, surf_logit

        host_h = self.host_proj(torch.cat([base, sarc_h], dim=-1))
        host_logit = self.host_head(host_h)  # [B, 1] or [B, 2]

        emo_h = self.emo_proj(torch.cat([base, sarc_h, host_h], dim=-1))
        emo_logits = self.emo_head(emo_h)  # [B, 7]

        host_out = host_logit.squeeze(-1) if self.num_host_heads == 1 else host_logit
        return emo_logits, sarc_logits, host_out


class GeminiPredictor:
    """Drop-in Predictor for end-to-end GeminiToneNet checkpoints."""

    def __init__(self, folder, device="auto"):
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
        self.tok = BertTokenizerFast.from_pretrained(str(self.folder))
        cfg = BertConfig.from_json_file(str(self.folder / "config.json"))
        if self.device.type == "mps":
            # Work around PyTorch 2.8 Apple MPS SDPA silent corruption on short sequences (L <= 8)
            cfg._attn_implementation = "eager"
        self.net = GeminiToneNet(
            cfg,
            head_dim=self.meta.get("head_dim", 384),
            dropout=0.0,
            feature_version=self.meta.get("feature_version", 1),
        )
        self.net.load_state_dict(load_file(str(self.folder / "model.safetensors")), strict=True)
        self.net.to(self.device).eval()
        self.cldr_emoji = bool(self.meta.get("cldr_emoji", False))

    def _domain_for(self, domain, previous):
        if domain is not None:
            return domain
        if previous is None or not str(previous).strip():
            return "standalone"
        return "social"

    @torch.inference_mode()
    def score_batch(self, replies, contexts, domain=None, earlier=None, batch_size=64, return_surface=False):
        n = len(replies)
        if earlier is None:
            earlier = [() for _ in range(n)]
        domains = [self._domain_for(domain, contexts[i]) for i in range(n)]
        ev_flags = [d == "event" for d in domains]
        packed = pack_batch_inputs(
            self.tok,
            replies,
            contexts,
            earlier,
            max_len=self.meta["max_length"],
            is_event=ev_flags,
            cldr_emoji=self.cldr_emoji,
        )
        num_s = self.net.num_sarc_heads
        num_h = self.net.num_host_heads
        has_surf = self.net.has_surface_head
        emo_all = np.empty((n, 7), dtype=np.float64)
        sarc_all = np.empty((n, num_s), dtype=np.float64)
        host_all = np.empty((n, num_h), dtype=np.float64)
        surf_all = np.empty((n,), dtype=np.float64) if has_surf else None

        order = np.argsort([len(x[0]) for x in packed])
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            batch_tensors = collate_packed([packed[i] for i in idx], self.device)
            out = self.net(*batch_tensors)
            if has_surf:
                el, sl, hl, fl = out
                surf_all[idx] = fl.cpu().float().numpy()
            else:
                el, sl, hl = out
            emo_all[idx] = el.cpu().float().numpy()
            sarc_all[idx] = sl.cpu().float().numpy()
            hn = hl.cpu().float().numpy()
            host_all[idx] = hn[:, None] if hn.ndim == 1 else hn

        cal = self.meta["calibration"]
        e_probs = softmax(emo_all / cal["emotion_temperature"], axis=1)

        s_probs = np.empty((n,), dtype=np.float64)
        h_probs = np.empty((n,), dtype=np.float64)
        surf_probs = np.empty((n,), dtype=np.float64) if has_surf else None
        surf_cal_map = cal.get("surface_hostile") or {}
        for i in range(n):
            d = domains[i]
            if d in ("standalone", "weibo-irony"):
                s_idx = 0
            elif d == "event" and num_s >= 3:
                s_idx = 2
            else:
                s_idx = 1
            if num_h >= 3:
                if d in ("standalone", "weibo-irony"):
                    h_idx = 0
                elif d == "event":
                    h_idx = 2
                else:
                    h_idx = 1
            else:
                h_idx = 1 if (d == "event" and num_h >= 2) else 0
            sc = cal["sarcasm"].get(d, cal["sarcasm"]["social"])
            hc = cal["hostility"].get(d, cal["hostility"]["standalone"])
            s_probs[i] = expit(sarc_all[i, s_idx] * sc[0] + sc[1])
            h_probs[i] = expit(host_all[i, h_idx] * hc[0] + hc[1])
            if has_surf:
                fc = surf_cal_map.get(d, surf_cal_map.get("standalone", [1.0, 0.0]))
                surf_probs[i] = expit(surf_all[i] * fc[0] + fc[1])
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
        has_surf = self.net.has_surface_head and "surface_hostile" in self.meta.get("calibration", {})
        if has_surf:
            e, s, h, f = self.score_batch(
                [reply],
                ["" if previous is None else previous],
                domain=d,
                earlier=[() if earlier is None else tuple(earlier)],
                return_surface=True,
            )
        else:
            e, s, h = self.score_batch(
                [reply],
                ["" if previous is None else previous],
                domain=d,
                earlier=[() if earlier is None else tuple(earlier)],
            )
            f = None
        s_th_map = self.meta["thresholds"]["sarcasm"].get(d, self.meta["thresholds"]["sarcasm"]["social"])
        h_th_map = self.meta["thresholds"]["hostility"].get(d, self.meta["thresholds"]["hostility"]["standalone"])
        th_s = s_th_map[p_sarc]
        th_h = h_th_map[p_host]
        s_key = "irony" if d == "weibo-irony" else "sarcasm"
        result = {
            "emotions": dict(zip(LABELS, map(float, e[0]))),
            f"{s_key}_probability": float(s[0]),
            "implied_hostility_probability": float(h[0]),
        }
        flags = {
            s_key: bool(s[0] >= th_s),
            "implied_hostility": bool(h[0] >= th_h),
        }
        profiles = {
            s_key: p_sarc,
            "implied_hostility": p_host,
        }
        if has_surf and f is not None:
            p_surf = profile or self.meta.get("default_surface_profiles", {}).get(d, "balanced")
            f_th_map = self.meta["thresholds"]["surface_hostile"].get(
                d, self.meta["thresholds"]["surface_hostile"]["standalone"]
            )
            th_f = f_th_map[p_surf]
            result["surface_hostile_probability"] = float(f[0])
            flags["surface_hostile"] = bool(f[0] >= th_f)
            profiles["surface_hostile"] = p_surf
        result["flags"] = flags
        result["profile"] = profile or "domain-default"
        result["domain"] = d
        result["profiles"] = profiles
        return result
