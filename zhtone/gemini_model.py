"""End-to-end multi-task Chinese tone model (emotions, sarcasm, implied hostility).

Zero regex post-processing layers: all pragmatic reasoning is learned directly
in the neural encoder and coupled multi-task heads.
"""

import json
import math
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

from .chat_window import (
    MODE_CHAT_TOKEN,
    TURN_TOKEN,
    V16_CHAT_TOKENS,
    build_vocab_v16_role_table,
    format_chat_window,
    truncate_chat_context_ids,
)
from .data import LABELS
from .glyph import (
    NUM_ASCII_CHARS,
    NUM_GLYPH_COMPS,
    NUM_GLYPH_COMPS_V13,
    NUM_GLYPH_STRUCTS,
)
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
SPECIAL_TOKENS_V16 = SPECIAL_TOKENS_V3 + list(V16_CHAT_TOKENS)
# fv=17: Standard Chinese curly quotation marks absent from bert-base-chinese vocab.txt
# (previously collapsed to [UNK], blinding models to 70% of Chinese quoted counter-speech!).
V17_CURLY_QUOTE_TOKENS = ("“", "”", "‘", "’")
V17_QUOTE_OPEN_TOKENS = frozenset({"“", "‘", "「", "『", "《", "【"})
V17_QUOTE_CLOSE_TOKENS = frozenset({"”", "’", "」", "』", "》", "】"})
V17_QUOTE_SYM_TOKENS = frozenset({'"', "'"})


def build_vocab_v17_quote_table(vocab, vocab_size: int = None):
    """Build 1D uint8 vocab-aligned lookup table for fv=17 quote/attribution tokens.

    Codes:
      0 = normal token
      1 = opening quotation / bracket token (“ ‘ 「 『 《 【)
      2 = closing quotation / bracket token (” ’ 」 』 》 】)
      3 = symmetric quotation mark (" ')
    Automatically slices under V=10,000 vocab pruning with zero hardcoded token IDs.
    """
    n = int(vocab_size) if vocab_size is not None else (max(vocab.values()) + 1 if vocab else 0)
    table = [0] * n
    for tok, tid in vocab.items():
        if not (0 <= tid < n):
            continue
        if tok in V17_QUOTE_OPEN_TOKENS:
            table[tid] = 1
        elif tok in V17_QUOTE_CLOSE_TOKENS:
            table[tid] = 2
        elif tok in V17_QUOTE_SYM_TOKENS:
            table[tid] = 3
    return table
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

# Pure-text Unicode & CJK obfuscation-separator cleanup (ZERO hostility/slur regex!).
# 1) Strip invisible zero-width chars (\u200b ZWSP, \u200c ZWNJ, \ufeff BOM, \u2060 WJ, \u00ad SHY).
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\ufeff\u2060\u00ad]+")
# 2) Collapse repeated single-Hanzi obfuscation separators ONLY when >= 2 consecutive single-Hanzi
#    links appear (>= 3 single Hanzi linked by /, ·, •, ・, ∙, ‧, |, or .):
#      "真/是/个/大/傻/福" -> "真是个大傻福", "放·你·女·马·的" -> "放你女马的", "大/啥/笔" -> "大啥笔"
#    Normal 2-item slashes ("男/女", "早/晚", "吃/喝"), multi-char slashes ("性价比/体验", "北京/上海/广州"),
#    dates/numbers ("2026/12/22", "3/5"), Latin ("A/B", "http://...") remain 100% untouched.
_CJK_PUNCT_SEP_RE = re.compile(
    r"[\u4e00-\u9fff](?:[ \t]*[/·•・∙‧|.][ \t]*[\u4e00-\u9fff]){2,}"
)
_CJK_PUNCT_STRIP_RE = re.compile(r"[ \t]*[/·•・∙‧|.][ \t]*")
# 3) Collapse isolated runs of >= 3 single space-separated Hanzi ("真 是 个 大 傻 福" -> "真是个大傻福")
#    without touching normal multi-char spaced sentences ("今天 买 了 苹果").
_CJK_SPACE_SEP_RE = re.compile(
    r"(?<![\u4e00-\u9fff])[\u4e00-\u9fff](?:[ \t]+[\u4e00-\u9fff]){2,}(?![\u4e00-\u9fff])"
)
_CJK_SPACE_STRIP_RE = re.compile(r"[ \t]+")


def _collapse_cjk_obf_separators(text: str) -> str:
    if not text:
        return ""
    out = _CJK_PUNCT_SEP_RE.sub(lambda m: _CJK_PUNCT_STRIP_RE.sub("", m.group(0)), text)
    out = _CJK_SPACE_SEP_RE.sub(lambda m: _CJK_SPACE_STRIP_RE.sub("", m.group(0)), out)
    return out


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
    when `cldr_emoji=True` (v6+), linearize remaining emojis via standard Unicode CLDR zh names,
    NFKC-normalize enclosed CJK ideographs, strip invisible zero-width / unmapped supplementary
    Unicode, and collapse >= 2 consecutive single-Hanzi obfuscation separator links.
    """
    if not isinstance(text, str):
        return ""
    if len(text) > 8000:
        text = text[:4000] + " " + text[-4000:]
    text = _ZERO_WIDTH_RE.sub("", text)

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
    out = _collapse_cjk_obf_separators(out)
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
    is_chat=None,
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
    if is_chat is None:
        chat_flags = [False] * n
    elif isinstance(is_chat, bool):
        chat_flags = [is_chat] * n
    else:
        chat_flags = [bool(x) for x in is_chat]

    ev_tok_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN)
    has_ev_tok = ev_tok_id is not None and ev_tok_id != tok.unk_token_id
    chat_tok_id = tok.convert_tokens_to_ids(MODE_CHAT_TOKEN)
    has_chat_tok = chat_tok_id is not None and chat_tok_id != tok.unk_token_id
    turn_tok_id = tok.convert_tokens_to_ids(TURN_TOKEN)
    has_turn_tok = turn_tok_id is not None and turn_tok_id != tok.unk_token_id

    r_texts = [normalize_text(r, keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) or "。" for r in replies]
    p_texts = [normalize_text(p or "", keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) for p in contexts]
    e1_texts = [normalize_text(ts[-1], keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) if ts else "" for ts in earlier_list]
    e2_texts = [normalize_text(ts[-2], keep_emoji_tokens=keep_emoji_tokens, cldr_emoji=cldr_emoji) if len(ts) > 1 else "" for ts in earlier_list]

    def _enc(texts):
        return tok(texts, add_special_tokens=False, verbose=False)["input_ids"]

    rs, ps, h1s, h2s = _enc(r_texts), _enc(p_texts), _enc(e1_texts), _enc(e2_texts)
    out = []
    for r, p, h1, h2, ev_flag, chat_flag in zip(rs, ps, h1s, h2s, ev_flags, chat_flags):
        is_chat_row = (chat_flag or (has_chat_tok and len(p) > 0 and p[0] == chat_tok_id)) and (not ev_flag)
        if is_chat_row and len(p) > 0:
            # v16 native multi-turn chat window: always preserve FULL target reply, truncate oldest turns from context
            r_ids = clip_head_tail(r, max(16, max_len - 3))
            ctx_budget = max_len - 3 - len(r_ids)
            p_eff = list(p)
            if has_chat_tok and (not p_eff or p_eff[0] != chat_tok_id):
                p_eff = [chat_tok_id] + p_eff
            tail = truncate_chat_context_ids(
                p_eff,
                ctx_budget,
                mode_chat_id=int(chat_tok_id) if has_chat_tok else -1,
                turn_id=int(turn_tok_id) if has_turn_tok else -1,
            )
        else:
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
        v13_pool: bool = False,
        compact_buffers: bool = False,
        use_v18_k5: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.v13_pool = bool(v13_pool)
        self.use_v18_k5 = bool(use_v18_k5)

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
        peer_dtype = torch.int16 if compact_buffers else torch.long
        self.register_buffer("fuzzy_init_peer", torch.tensor(f_init, dtype=peer_dtype))
        self.register_buffer("fuzzy_final_peer", torch.tensor(f_fin, dtype=peer_dtype))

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
        if self.use_v18_k5:
            # fv=18: Lightweight depthwise k=5 (5-syllable) + low-rank pointwise residual (~9 KiB ONNX!)
            # Zero-init conv5_pw2 guarantees 0.00e+00 fv=17->fv=18 step-0 identity; conv5_gate=0.5 avoids 0*0 saddle.
            k5_r = 24 if d_model <= 192 else 32
            self.conv5_dw = nn.Conv1d(d_model, d_model, kernel_size=5, groups=d_model)
            self.conv5_pw1 = nn.Linear(d_model, k5_r)
            self.conv5_pw2 = nn.Linear(k5_r, d_model)
            nn.init.zeros_(self.conv5_pw2.weight)
            nn.init.zeros_(self.conv5_pw2.bias)
            self.conv5_gate = nn.Parameter(torch.tensor(0.5))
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
            nn.Linear(128, 2 if self.v13_pool else 1),
        )
        if self.v13_pool:
            # Learnable scalar damping on global max pool (prevents single-ngram benign idiom FPs)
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
        active_hanzi = hanzi_mask if glyph_mask is None else (hanzi_mask | glyph_mask)
        if ascii_mask is not None:
            active_hanzi = active_hanzi | ascii_mask
        py_r_mask = r_mask & active_hanzi
        if self.training:
            # Stronger tone dropout + Mandarin fuzzy initial/final jitter purely in phonetic stream
            py_h_r = r_mask & hanzi_mask
            td_p = 0.50 if self.use_v18_k5 else 0.45
            fz_p = 0.16 if self.use_v18_k5 else 0.12
            td = py_h_r & (torch.rand(pt.shape, device=pt.device) < td_p)
            pt_eff = pt.masked_fill(td, 0)
            fi_swap = py_h_r & (torch.rand(pi.shape, device=pi.device) < fz_p)
            ff_swap = py_h_r & (torch.rand(pf.shape, device=pf.device) < fz_p)
            pi_eff = torch.where(fi_swap, self.fuzzy_init_peer[pi].long(), pi)
            pf_eff = torch.where(ff_swap, self.fuzzy_final_peer[pf].long(), pf)
        else:
            pi_eff, pf_eff, pt_eff = pi, pf, pt

        py_cat = torch.cat([py_init_emb(pi_eff), py_final_emb(pf_eff), py_tone_emb(pt_eff)], dim=-1)
        if gl_cat is not None:
            py_cat = torch.cat([py_cat, gl_cat.to(py_cat.dtype)], dim=-1)
        if asc_cat is not None:
            py_cat = torch.cat([py_cat, asc_cat.to(py_cat.dtype)], dim=-1)
        m_f = py_r_mask.unsqueeze(-1).to(py_cat.dtype)
        x = self.in_proj(py_cat) * m_f  # [B, L, D]

        # Multi-scale phonetic n-grams (1..4 syllables) with explicit ONNX-safe padding
        xt = x.transpose(1, 2)  # [B, D, L]
        c1 = self.conv1(xt)
        c2 = self.conv2(F.pad(xt, (0, 1)))
        c3 = self.conv3(F.pad(xt, (1, 1)))
        c4 = self.conv4(F.pad(xt, (1, 2)))
        c_cat = torch.cat([c1, c2, c3, c4], dim=1).transpose(1, 2)
        conv_res = self.conv_drop(F.gelu(c_cat))
        if self.use_v18_k5:
            c5_dw = self.conv5_dw(F.pad(xt, (2, 2))).transpose(1, 2)
            c5 = self.conv5_pw2(F.gelu(self.conv5_pw1(c5_dw)))
            conv_res = conv_res + torch.tanh(self.conv5_gate).to(x.dtype) * self.conv_drop(c5)
        x = self.conv_norm(x + conv_res) * m_f

        # Manual multi-head self-attention restricted to active reply tokens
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

        # Attentive + (optionally damped) max pool over active reply tokens
        if self.v13_pool:
            p_scores = self.pool_attn(x).transpose(1, 2).masked_fill(~safe_m[:, None, :], -1e4)
            p_w = torch.softmax(p_scores.float(), dim=-1).to(x.dtype)
            py_attn2 = torch.matmul(p_w, x)  # [B, 2, D]
            py_attn = 0.5 * (py_attn2[:, 0, :] + py_attn2[:, 1, :])
            py_max = x.masked_fill(~safe_m.unsqueeze(-1), -1e4).max(dim=1).values
            py_max = py_max * torch.sigmoid(self.max_damp).to(x.dtype)
        else:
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
        use_v13_glyph: bool = True,
        use_v13_ascii: bool = True,
        use_v13_dyn_gate: bool = True,
        use_v13_sym_xattn: bool = True,
        use_v13_hint: bool = False,
        py_d_model: int = None,
        use_v14_nonneg_py: bool = True,
        use_v14_sarc_bridge: bool = True,
        use_v14_salience_pool: bool = True,
        use_v15_loop_readout: bool = True,
        use_v15_uploop: bool = False,
        v15_uploop_steps: int = 2,
        use_v16_speaker_contrast: bool = True,
        use_v17_quote_attr: bool = True,
        use_v18_quote_py_suppress: bool = True,
        use_v18_k5_py: bool = True,
    ):
        super().__init__()
        config.output_hidden_states = True
        self.feature_version = int(feature_version)
        self.ortho_drop_p = float(ortho_drop_p) if dropout > 0.0 else 0.0
        self.bert = BertModel(config, add_pooling_layer=False)
        self.layer_weights = nn.Parameter(torch.zeros(4))
        h = config.hidden_size
        # v1..v12: see git history;
        # v13: v12 + (a) 2-level recursive 4-slot IDS visual-glyph encoder with IDF-initialized
        #      learnable salience pooling & 2-level struct + compact int16 vocab buffers;
        #      (b) static uint8 vocab-aligned ASCII 4-char subword stream (fixes WordPiece splits
        #      like `nmsl -> ['n','##ms','##l']`); (c) BERT-conditioned dynamic dual-stream fusion
        #      gates + damped max pool; (d) symmetric bidirectional 4-head cross-attention (`c->r`
        #      + `r->c`) into dual-slot context FiLM while keeping `surf_proj` strictly reply-pure;
        #      (e) optional training-only `hint_proj` (stored on `self.last_hint`, dropped at export).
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
        self.is_v13 = self.feature_version >= 13
        self.is_v14 = self.feature_version >= 14
        self.is_v15 = self.feature_version >= 15
        self.is_v16 = self.feature_version >= 16
        self.is_v17 = self.feature_version >= 17
        self.is_v18 = self.feature_version >= 18
        self.use_v13_glyph = bool(self.is_v13 and use_v13_glyph)
        self.use_v13_ascii = bool(self.is_v13 and use_v13_ascii)
        self.use_v13_dyn_gate = bool(self.is_v13 and use_v13_dyn_gate)
        self.use_v13_sym_xattn = bool(self.is_v13 and use_v13_sym_xattn)
        self.use_v13_hint = bool(self.is_v13 and use_v13_hint)
        self.use_v14_nonneg_py = bool(self.is_v14 and use_v14_nonneg_py)
        self.use_v14_sarc_bridge = bool(self.is_v14 and use_v14_sarc_bridge)
        self.use_v14_salience_pool = bool(self.is_v14 and use_v14_salience_pool)
        self.use_v15_loop_readout = bool(
            self.is_v15
            and use_v15_loop_readout
            and self.has_att_trunk
            and self.has_multi_aspect_pool
            and self.use_v14_salience_pool
        )
        self.use_v15_uploop = bool(self.is_v15 and use_v15_uploop and int(config.num_hidden_layers) >= 4)
        self.v15_uploop_steps = max(2, int(v15_uploop_steps)) if self.use_v15_uploop else 1
        self.use_v16_speaker_contrast = bool(
            self.is_v16 and use_v16_speaker_contrast and self.has_att_trunk and self.has_ctx_film
        )
        self.use_v17_quote_attr = bool(
            self.is_v17
            and use_v17_quote_attr
            and self.has_att_trunk
            and self.has_surface_head
            and self.reply_pure_surf
        )
        self.use_v18_quote_py_suppress = bool(
            self.is_v18 and use_v18_quote_py_suppress and self.use_v17_quote_attr and self.has_dual_phonetic
        )
        self.use_v18_k5_py = bool(self.is_v18 and use_v18_k5_py and self.has_dual_phonetic)
        self.py_d_model = int(py_d_model) if py_d_model is not None else (192 if (self.is_v13 and h <= 312) else 256)
        self.last_hint = None
        self.last_r1_sarc_logits = None
        self.last_r1_logits = None
        self.last_py_pooled = None

        buf_dtype = torch.int16 if self.is_v13 else torch.long

        if self.has_phonetic:
            self.register_buffer("vocab_init_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_final_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_tone_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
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
            self.py_gate = nn.Parameter(torch.tensor(0.06 if self.is_v13 else 0.05))

        self.glyph_dim = 0
        if self.has_glyph:
            self.register_buffer("vocab_glyph_c1", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_glyph_c2", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_glyph_c3", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_glyph_struct", torch.zeros(config.vocab_size, dtype=buf_dtype))
            if self.use_v13_glyph:
                self.register_buffer("vocab_glyph_c4", torch.zeros(config.vocab_size, dtype=buf_dtype))
                self.register_buffer("vocab_glyph_sub_struct", torch.zeros(config.vocab_size, dtype=buf_dtype))
                self.register_buffer("glyph_slot_fallback", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32))
                self.glyph_comp_emb = nn.Embedding(NUM_GLYPH_COMPS_V13, 48, padding_idx=0)
                self.glyph_comp_salience = nn.Embedding(NUM_GLYPH_COMPS_V13, 1, padding_idx=0)
                self.glyph_max_proj = nn.Linear(48, 24)
                self.glyph_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 16, padding_idx=0)
                self.glyph_sub_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 8, padding_idx=0)
                self.glyph_dim = 96  # 48 sal + 24 max + 16 top_st + 8 sub_st
            else:
                self.glyph_comp_emb = nn.Embedding(NUM_GLYPH_COMPS, 48, padding_idx=0)
                self.glyph_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 16, padding_idx=0)
                self.glyph_dim = 64
            self.glyph_proj = nn.Sequential(
                nn.LayerNorm(self.glyph_dim),
                nn.Linear(self.glyph_dim, 128),
                nn.GELU(),
                nn.Linear(128, h),
            )
            nn.init.normal_(self.glyph_proj[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.glyph_proj[-1].bias)
            self.glyph_gate = nn.Parameter(torch.tensor(0.08 if self.use_v13_glyph else 0.05))

        self.ascii_dim = 32 if self.use_v13_ascii else 0
        if self.use_v13_ascii:
            self.register_buffer("vocab_ascii_c1", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c2", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c3", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c4", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.ascii_char_emb = nn.Embedding(NUM_ASCII_CHARS, 16, padding_idx=0)
            self.ascii_proj = nn.Sequential(
                nn.Linear(64, self.ascii_dim),
                nn.GELU(),
            )

        if self.has_dual_phonetic:
            py_in_dim = 144 + self.glyph_dim + self.ascii_dim
            py_out_dim = self.py_d_model * 2
            self.py_seq_encoder = PhoneticSequenceEncoder(
                d_in=py_in_dim,
                d_model=self.py_d_model,
                n_heads=4,
                dropout=min(dropout, 0.2),
                extra_fuzzy=self.feature_version >= 10,
                extra_fuzzy_v11=self.feature_version >= 11,
                v13_pool=self.use_v13_dyn_gate,
                compact_buffers=self.is_v13,
                use_v18_k5=self.use_v18_k5_py,
            )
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
            if self.use_v13_dyn_gate:
                self.py_surf_dyn_gate = nn.Sequential(
                    nn.Linear(h + py_out_dim, 64),
                    nn.GELU(),
                    nn.Linear(64, 1),
                )
                nn.init.zeros_(self.py_surf_dyn_gate[-1].weight)
                nn.init.constant_(self.py_surf_dyn_gate[-1].bias, 1.0)
                self.py_host_dyn_gate = nn.Sequential(
                    nn.Linear(h + py_out_dim, 64),
                    nn.GELU(),
                    nn.Linear(64, 1),
                )
                nn.init.zeros_(self.py_host_dyn_gate[-1].weight)
                nn.init.constant_(self.py_host_dyn_gate[-1].bias, 0.5)
            self.py_aux_surf_head = nn.Linear(head_dim, 1)
            self.py_aux_host_head = nn.Linear(head_dim, self.num_host_heads)
            if self.use_v14_nonneg_py:
                # Non-negative phonetic logit boost scale (sigmoid(-1.5) ~= 0.182 in (0, 1); ONNX/WASM/MPS safe)
                self.py_surf_logit_gate = nn.Parameter(torch.tensor(-1.5))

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
                if self.use_v13_sym_xattn:
                    self.rev_cross_q = nn.Linear(h, 256)
                    self.rev_cross_k = nn.Linear(h, 256)
                    self.rev_cross_v = nn.Linear(h, h)
                    self.rev_r_out_proj = nn.Linear(h, h)
                    self.rev_r_gate = nn.Parameter(torch.tensor(0.0))
                if self.use_v14_salience_pool:
                    # Anti-dilution local 3/5-gram span conv + sharp-temperature salience attention + span max pool
                    # (100% standard groups=1 Conv1d / Linear / Softmax / ReduceMax; ONNX/WASM/MPS native)
                    self.sal_dim = 64 if h <= 312 else 128
                    self.sal_in = nn.Linear(h, self.sal_dim)
                    self.sal_conv3 = nn.Conv1d(self.sal_dim, self.sal_dim // 2, kernel_size=3, padding=1)
                    self.sal_conv5 = nn.Conv1d(self.sal_dim, self.sal_dim - self.sal_dim // 2, kernel_size=5, padding=2)
                    self.sal_scorer = nn.Linear(self.sal_dim, 2)
                    self.sal_temp = nn.Parameter(torch.tensor(1.0))
                    self.sal_norm = nn.LayerNorm(self.sal_dim * 3)
                    self.sal_out = nn.Linear(self.sal_dim * 3, h)
                    nn.init.zeros_(self.sal_out.weight)
                    nn.init.zeros_(self.sal_out.bias)
                    self.sal_gate = nn.Parameter(torch.tensor(0.5))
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
        if self.use_v14_sarc_bridge and self.has_att_trunk:
            # Zero-init attitude-conditioned sarcasm -> implied-hostility residual bridge
            # Bridges biting sarcasm to host_h while att_h keeps joyful banter benign; gate=0.5 avoids 0*0 saddle!
            br_hidden = max(64, head_dim // 2)
            self.sarc_to_host_bridge = nn.Sequential(
                nn.Linear(head_dim * 2 + self.num_sarc_heads, br_hidden),
                nn.LayerNorm(br_hidden),
                nn.GELU(),
                nn.Linear(br_hidden, head_dim),
            )
            nn.init.zeros_(self.sarc_to_host_bridge[-1].weight)
            nn.init.zeros_(self.sarc_to_host_bridge[-1].bias)
            self.sarc_to_host_gate = nn.Parameter(torch.tensor(0.5))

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

        if self.use_v13_hint:
            self.hint_proj = nn.Sequential(
                nn.Linear(head_dim * 4, 256),
                nn.LayerNorm(256),
            )

        # fv=15 Proposal 1A: Iterative Looped Pragmatic Readout (re-attends cached u_span conditioned on r=1 sarcasm+attitude)
        if self.use_v15_loop_readout:
            d_s = self.sal_dim
            q_in = head_dim * 2 + self.num_sarc_heads
            self.loop_readout_q = nn.Sequential(
                nn.Linear(q_in, d_s),
                nn.LayerNorm(d_s),
                nn.GELU(),
                nn.Linear(d_s, 2 * d_s),
            )
            self.loop_readout_q_gate = nn.Parameter(torch.tensor(0.25))
            ref_in = 2 * d_s + head_dim * 2 + self.num_sarc_heads + (256 if self.has_ctx_film else 0)
            br_h = 64
            self.loop_readout_refine = nn.Sequential(
                nn.Linear(ref_in, 2 * br_h),
                nn.LayerNorm(2 * br_h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * br_h, 2 * head_dim),
            )
            # Zero-init final projection for bit-exact fv=14 identity at step 0; non-zero gates prevent 0*0 saddle
            nn.init.zeros_(self.loop_readout_refine[-1].weight)
            nn.init.zeros_(self.loop_readout_refine[-1].bias)
            self.loop_readout_sarc_gate = nn.Parameter(torch.tensor(0.5))
            self.loop_readout_host_gate = nn.Parameter(torch.tensor(0.5))

        # fv=15 Proposal 2: Weight-Tied UpLoop ([L1->L2]xR) with Per-Step LayerNorms & Input Recall
        if self.use_v15_uploop:
            ln_eps = float(getattr(config, "layer_norm_eps", 1e-12))
            self.uploop_recall_ln = nn.LayerNorm(h, eps=ln_eps)
            self.uploop_alpha = nn.Parameter(torch.full((h,), 0.25))
            self.uploop_gate_l1 = nn.Parameter(torch.zeros(h))
            self.uploop_gate_l2 = nn.Parameter(torch.zeros(h))
            self.uploop_l1_attn_ln2 = nn.LayerNorm(h, eps=ln_eps)
            self.uploop_l1_out_ln2 = nn.LayerNorm(h, eps=ln_eps)
            self.uploop_l2_attn_ln2 = nn.LayerNorm(h, eps=ln_eps)
            self.uploop_l2_out_ln2 = nn.LayerNorm(h, eps=ln_eps)
            self.sync_uploop_layernorms()

        # fv=16: Lightweight opset-17-native Speaker-Contrastive Context Pooling (+~17-30 KiB INT4)
        # 1D vocab-aligned uint8 lookup buffer `vocab_v16_role` (0=normal, 1=[SELF], 2=[U1..U4], 3=[MODE_CHAT]/[TURN])
        # automatically slices under V=10,000 vocab pruning with zero hardcoded token IDs and zero new ONNX inputs.
        if self.use_v16_speaker_contrast:
            self.register_buffer("vocab_v16_role", torch.zeros(config.vocab_size, dtype=torch.uint8))
            spk_d = 32 if h <= 512 else 48
            self.v16_spk_proj = nn.Sequential(
                nn.Linear(h * 3, spk_d),
                nn.LayerNorm(spk_d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(spk_d, 256),
            )
            # Zero-init final projection for bit-exact fv=15 identity at step 0; non-zero gate avoids 0*0 saddle
            nn.init.zeros_(self.v16_spk_proj[-1].weight)
            nn.init.zeros_(self.v16_spk_proj[-1].bias)
            self.v16_spk_gate = nn.Parameter(torch.tensor(0.5))

        # fv=17: Reply-Internal Quote/Attribution-Aware Residual for surf_head & impl_head (+~14-23 KiB Q4)
        # 1D vocab-aligned uint8 lookup buffer `vocab_v17_quote` (0=normal, 1=open, 2=close, 3=sym)
        # operates STRICTLY inside r_mask (types == 0) -> SP15 ∂surface_hostile/∂context == 0.00e+00!
        # Gated by has_quote -> 0.00e+00 perturbation on all non-quoted utterances; zero-init final Linear -> 0.00e+00 step-0 parity!
        if self.use_v17_quote_attr:
            self.register_buffer("vocab_v17_quote", torch.zeros(config.vocab_size, dtype=torch.uint8))
            q_d = 24 if h <= 512 else 48
            self.v17_quote_proj = nn.Sequential(
                nn.Linear(h * 3, q_d),
                nn.LayerNorm(q_d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(q_d, head_dim * 2),
            )
            nn.init.zeros_(self.v17_quote_proj[-1].weight)
            nn.init.zeros_(self.v17_quote_proj[-1].bias)
            self.v17_quote_surf_gate = nn.Parameter(torch.tensor(0.5))
            self.v17_quote_host_gate = nn.Parameter(torch.tensor(0.5))
            if self.use_v18_quote_py_suppress:
                # fv=18: Reply-pure scalar gate attenuating additive py_fl boost ONLY on condemning quotes!
                # Zero-init guarantees py_quote_scale == 1.0 at step 0 (0.00e+00 fv=17->fv=18 parity) and on non-quoted text!
                self.v18_quote_py_suppress = nn.Linear(q_d, 1)
                nn.init.zeros_(self.v18_quote_py_suppress.weight)
                nn.init.zeros_(self.v18_quote_py_suppress.bias)

    def sync_uploop_layernorms(self) -> None:
        """Seed Proposal-2 r=2 per-step LayerNorms from bert.encoder.layer.{1,2} LayerNorms."""
        if not getattr(self, "use_v15_uploop", False):
            return
        l1 = self.bert.encoder.layer[1]
        l2 = self.bert.encoder.layer[2]
        with torch.no_grad():
            self.uploop_l1_attn_ln2.load_state_dict(l1.attention.output.LayerNorm.state_dict())
            self.uploop_l1_out_ln2.load_state_dict(l1.output.LayerNorm.state_dict())
            self.uploop_l2_attn_ln2.load_state_dict(l2.attention.output.LayerNorm.state_dict())
            self.uploop_l2_out_ln2.load_state_dict(l2.output.LayerNorm.state_dict())

    def _run_bert_layer_with_ln(self, layer, hidden_states, ext_mask, attn_ln, out_ln):
        """Run a BertLayer reusing its exact nn.Linear submodules with explicit LayerNorms (opset-17/MPS/QAT safe)."""
        sa = layer.attention.self
        B, L, H = hidden_states.shape
        nh = sa.num_attention_heads
        hd = sa.attention_head_size
        q = sa.query(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        k = sa.key(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        v = sa.value(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(hd))
        scores = scores + ext_mask
        probs = torch.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        probs = sa.dropout(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, H)
        attn_out = attn_ln(layer.attention.output.dropout(layer.attention.output.dense(ctx)) + hidden_states)
        inter = layer.intermediate.intermediate_act_fn(layer.intermediate.dense(attn_out))
        return out_ln(layer.output.dropout(layer.output.dense(inter)) + attn_out)

    def set_phonetic_tables(self, init_ids, final_ids, tone_ids):
        """Populate registered vocab phonetic lookup buffers from `data/pinyin.txt`."""
        if not self.has_phonetic:
            return
        dt = self.vocab_init_ids.dtype
        dev = self.vocab_init_ids.device
        self.vocab_init_ids.copy_(torch.as_tensor(init_ids, dtype=dt, device=dev))
        self.vocab_final_ids.copy_(torch.as_tensor(final_ids, dtype=dt, device=dev))
        self.vocab_tone_ids.copy_(torch.as_tensor(tone_ids, dtype=dt, device=dev))

    def set_glyph_tables(self, c1_ids, c2_ids, c3_ids, struct_ids):
        """Populate registered vocab IDS glyph component buffers (fv=12)."""
        if not self.has_glyph:
            return
        dt = self.vocab_glyph_c1.dtype
        dev = self.vocab_glyph_c1.device
        self.vocab_glyph_c1.copy_(torch.as_tensor(c1_ids, dtype=dt, device=dev))
        self.vocab_glyph_c2.copy_(torch.as_tensor(c2_ids, dtype=dt, device=dev))
        self.vocab_glyph_c3.copy_(torch.as_tensor(c3_ids, dtype=dt, device=dev))
        self.vocab_glyph_struct.copy_(torch.as_tensor(struct_ids, dtype=dt, device=dev))

    def set_glyph_v13_tables(self, c1_ids, c2_ids, c3_ids, c4_ids, top_st_ids, sub_st_ids, comp_idf_init=None):
        """Populate registered fv=13 recursive 4-slot IDS buffers + IDF salience prior."""
        if not self.has_glyph:
            return
        dt = self.vocab_glyph_c1.dtype
        dev = self.vocab_glyph_c1.device
        self.vocab_glyph_c1.copy_(torch.as_tensor(c1_ids, dtype=dt, device=dev))
        self.vocab_glyph_c2.copy_(torch.as_tensor(c2_ids, dtype=dt, device=dev))
        self.vocab_glyph_c3.copy_(torch.as_tensor(c3_ids, dtype=dt, device=dev))
        self.vocab_glyph_struct.copy_(torch.as_tensor(top_st_ids, dtype=dt, device=dev))
        if self.use_v13_glyph:
            self.vocab_glyph_c4.copy_(torch.as_tensor(c4_ids, dtype=dt, device=dev))
            self.vocab_glyph_sub_struct.copy_(torch.as_tensor(sub_st_ids, dtype=dt, device=dev))
            if comp_idf_init is not None:
                with torch.no_grad():
                    t = torch.as_tensor(comp_idf_init, dtype=self.glyph_comp_salience.weight.dtype, device=dev)
                    self.glyph_comp_salience.weight[:, 0].copy_(t)
                    self.glyph_comp_salience.weight[0, 0].zero_()

    def set_ascii_tables(self, a1_ids, a2_ids, a3_ids, a4_ids):
        """Populate registered fv=13 static vocab-aligned ASCII 4-char lookup buffers."""
        if not self.use_v13_ascii:
            return
        dev = self.vocab_ascii_c1.device
        self.vocab_ascii_c1.copy_(torch.as_tensor(a1_ids, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c2.copy_(torch.as_tensor(a2_ids, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c3.copy_(torch.as_tensor(a3_ids, dtype=torch.uint8, device=dev))
        self.vocab_ascii_c4.copy_(torch.as_tensor(a4_ids, dtype=torch.uint8, device=dev))

    def set_v16_role_table(self, role_ids):
        """Populate registered fv=16 1D vocab-aligned speaker/chat role lookup buffer (`uint8`)."""
        if not self.use_v16_speaker_contrast:
            return
        dev = self.vocab_v16_role.device
        self.vocab_v16_role.copy_(torch.as_tensor(role_ids, dtype=torch.uint8, device=dev))

    def set_v17_quote_table(self, quote_ids):
        """Populate registered fv=17 1D vocab-aligned quote/attribution lookup buffer (`uint8`)."""
        if not self.use_v17_quote_attr:
            return
        dev = self.vocab_v17_quote.device
        self.vocab_v17_quote.copy_(torch.as_tensor(quote_ids, dtype=torch.uint8, device=dev))

    def _encode_glyph(self, ids, dtype):
        """Position-invariant IDS glyph component pooling (fv=12 & fv=13, ONNX/WASM/MPS safe)."""
        gc1 = self.vocab_glyph_c1[ids].long()
        gc2 = self.vocab_glyph_c2[ids].long()
        gc3 = self.vocab_glyph_c3[ids].long()
        gst = self.vocab_glyph_struct[ids].long()
        if self.use_v13_glyph:
            gc4 = self.vocab_glyph_c4[ids].long()
            sub_st = self.vocab_glyph_sub_struct[ids].long()
            glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0) | (gc4 > 0)
            if self.training:
                has_multi = (gc1 > 0) & (gc2 > 0)
                u = torch.rand(ids.shape, device=ids.device)
                gc1_e = gc1.masked_fill(has_multi & (u < 0.08), 0)
                gc2_e = gc2.masked_fill(has_multi & (u >= 0.08) & (u < 0.18), 0)
                gc3_e = gc3.masked_fill(has_multi & (u >= 0.18) & (u < 0.25), 0)
                gc4_e = gc4
                top_e = gst.masked_fill(glyph_mask & (torch.rand(ids.shape, device=ids.device) < 0.20), 0)
                sub_e = sub_st.masked_fill(glyph_mask & (torch.rand(ids.shape, device=ids.device) < 0.25), 0)
            else:
                gc1_e, gc2_e, gc3_e, gc4_e, top_e, sub_e = gc1, gc2, gc3, gc4, gst, sub_st
            slots = torch.stack([gc1_e, gc2_e, gc3_e, gc4_e], dim=-1)  # [B, L, 4]
            slot_active = slots > 0
            e_slots = self.glyph_comp_emb(slots).to(dtype)  # [B, L, 4, 48]
            has_slot = slot_active.any(dim=-1, keepdim=True)
            sal_logits = self.glyph_comp_salience(slots).squeeze(-1).float().masked_fill(~slot_active, -1e4)
            sal_safe = sal_logits * has_slot.float() + (1.0 - has_slot.float()) * (-1e4 * (1.0 - self.glyph_slot_fallback))
            sal_w = torch.softmax(sal_safe, dim=-1).to(dtype) * has_slot.to(dtype)
            comp_sal = (e_slots * sal_w.unsqueeze(-1)).sum(dim=-2)
            comp_max = self.glyph_max_proj(
                e_slots.masked_fill(~slot_active.unsqueeze(-1), -1e4).max(dim=-2).values * has_slot.to(dtype)
            )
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

        glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0)
        if self.training:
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

    def _encode_ascii(self, ids, dtype):
        """Vocab-aligned position-sensitive ASCII 4-char subword encoding (fv=13, ONNX safe)."""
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
        return self.ascii_proj(cat) * ascii_mask.unsqueeze(-1).to(dtype), ascii_mask

    def _msd_linear(self, x, head):
        if self.use_msd and self.training:
            return torch.stack([head(d(x)) for d in self.msd_drops], dim=0).mean(dim=0)
        return head(x)

    def forward(self, ids, types, mask, has_ctx, return_aux: bool = False):
        gl_cat = None
        glyph_mask = None
        asc_cat = None
        ascii_mask = None
        v16_role = self.vocab_v16_role[ids].long() if self.use_v16_speaker_contrast else None
        v17_quote = self.vocab_v17_quote[ids].long() if self.use_v17_quote_attr else None
        non_v16 = (v16_role == 0) if v16_role is not None else None
        if self.has_phonetic:
            w_emb = self.bert.embeddings.word_embeddings(ids)
            pi = self.vocab_init_ids[ids].long()
            pf = self.vocab_final_ids[ids].long()
            pt = self.vocab_tone_ids[ids].long()
            hanzi_mask = (pi > 0) | (pf > 0)
            if non_v16 is not None:
                hanzi_mask = hanzi_mask & non_v16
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
                    zm_f = zero_m.unsqueeze(-1).to(gate_eff.dtype)
                    gate_eff = zm_f + (1.0 - zm_f) * gate_eff
            emb_in = w_emb + py_vec * gate_eff
            if self.has_glyph:
                gl_cat, glyph_mask = self._encode_glyph(ids, w_emb.dtype)
                gl_delta = self.glyph_proj(gl_cat).to(w_emb.dtype) * (
                    torch.tanh(self.glyph_gate).to(w_emb.dtype) * glyph_mask.unsqueeze(-1).to(w_emb.dtype)
                )
                emb_in = emb_in + gl_delta
            if self.use_v13_ascii:
                asc_cat, ascii_mask = self._encode_ascii(ids, w_emb.dtype)
                if non_v16 is not None:
                    ascii_mask = ascii_mask & non_v16
                    asc_cat = asc_cat * non_v16.unsqueeze(-1).to(w_emb.dtype)
        else:
            pi = pf = pt = hanzi_mask = emb_in = None

        self.last_r1_sarc_logits = None
        self.last_r1_logits = None
        last4_r1 = None

        if self.use_v15_uploop:
            if self.has_phonetic:
                emb_out = self.bert.embeddings(inputs_embeds=emb_in, token_type_ids=types)
            else:
                emb_out = self.bert.embeddings(input_ids=ids, token_type_ids=types)
            ext_mask = (1.0 - mask[:, None, None, :].to(emb_out.dtype)) * -10000.0
            layers = self.bert.encoder.layer
            l0, l1, l2, l3 = layers[0], layers[1], layers[2], layers[3]
            h_pre = self._run_bert_layer_with_ln(l0, emb_out, ext_mask, l0.attention.output.LayerNorm, l0.output.LayerNorm)
            h_l1_r1 = self._run_bert_layer_with_ln(l1, h_pre, ext_mask, l1.attention.output.LayerNorm, l1.output.LayerNorm)
            h_l2_r1 = self._run_bert_layer_with_ln(l2, h_l1_r1, ext_mask, l2.attention.output.LayerNorm, l2.output.LayerNorm)
            h_cur = h_l2_r1
            h_l1_r2 = h_l1_r1
            h_l2_r2 = h_l2_r1
            for _ in range(1, self.v15_uploop_steps):
                h_in_r2 = self.uploop_recall_ln(h_cur + self.uploop_alpha.to(h_pre.dtype) * h_pre)
                h_l1_r2 = self._run_bert_layer_with_ln(l1, h_in_r2, ext_mask, self.uploop_l1_attn_ln2, self.uploop_l1_out_ln2)
                h_l2_r2 = self._run_bert_layer_with_ln(l2, h_l1_r2, ext_mask, self.uploop_l2_attn_ln2, self.uploop_l2_out_ln2)
                h_cur = h_l2_r2
            h_l1_eff = h_l1_r1 + torch.tanh(self.uploop_gate_l1).to(h_pre.dtype) * (h_l1_r2 - h_l1_r1)
            h_mid = h_l2_r1 + torch.tanh(self.uploop_gate_l2).to(h_pre.dtype) * (h_l2_r2 - h_l2_r1)
            h_l3 = self._run_bert_layer_with_ln(l3, h_mid, ext_mask, l3.attention.output.LayerNorm, l3.output.LayerNorm)
            last4 = torch.stack([h_pre, h_l1_eff, h_mid, h_l3], dim=0)
            if self.training and return_aux:
                h_l3_r1 = self._run_bert_layer_with_ln(l3, h_l2_r1, ext_mask, l3.attention.output.LayerNorm, l3.output.LayerNorm)
                last4_r1 = torch.stack([h_pre, h_l1_r1, h_l2_r1, h_l3_r1], dim=0)
        elif self.has_phonetic:
            out = self.bert(
                inputs_embeds=emb_in,
                token_type_ids=types,
                attention_mask=mask,
                output_hidden_states=True,
            )
            last4 = torch.stack(out.hidden_states[-4:], dim=0)
        else:
            out = self.bert(
                input_ids=ids,
                token_type_ids=types,
                attention_mask=mask,
                output_hidden_states=True,
            )
            last4 = torch.stack(out.hidden_states[-4:], dim=0)

        main_out = self._forward_pragmatic_heads(
            last4,
            ids,
            types,
            mask,
            has_ctx,
            pi=pi,
            pf=pf,
            pt=pt,
            hanzi_mask=hanzi_mask,
            gl_cat=gl_cat,
            glyph_mask=glyph_mask,
            asc_cat=asc_cat,
            ascii_mask=ascii_mask,
            v16_role=v16_role,
            v17_quote=v17_quote,
            return_aux=return_aux,
            record_aux=True,
        )
        if last4_r1 is not None:
            r1_out = self._forward_pragmatic_heads(
                last4_r1,
                ids,
                types,
                mask,
                has_ctx,
                pi=pi,
                pf=pf,
                pt=pt,
                hanzi_mask=hanzi_mask,
                gl_cat=gl_cat,
                glyph_mask=glyph_mask,
                asc_cat=asc_cat,
                ascii_mask=ascii_mask,
                v16_role=v16_role,
                v17_quote=v17_quote,
                return_aux=False,
                record_aux=False,
            )
            self.last_r1_logits = r1_out[:4]
        return main_out

    def _forward_pragmatic_heads(
        self,
        last4,
        ids,
        types,
        mask,
        has_ctx,
        *,
        pi=None,
        pf=None,
        pt=None,
        hanzi_mask=None,
        gl_cat=None,
        glyph_mask=None,
        asc_cat=None,
        ascii_mask=None,
        v16_role=None,
        v17_quote=None,
        return_aux: bool = False,
        record_aux: bool = True,
    ):
        # Weighted combination of the last 4 transformer layers
        lw = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        h = (last4 * lw).sum(dim=0)  # [B, L, H]

        words = mask.bool() & (ids != 101) & (ids != 102)
        if v16_role is not None:
            # Exclude [SELF]/[U1..U4]/[MODE_CHAT]/[TURN] from reply/surface mask -> strict SP15 reply-pure surf!
            r_mask = words & (types == 0) & (v16_role == 0)
        else:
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
                if self.use_v13_sym_xattn:
                    # Symmetric 4-head Context -> Reply cross-attention (isolates reply pragmatics conditioned on context)
                    rq = self.rev_cross_q(c_cross + c_mean).view(B, nh, 1, 64)
                    rk = self.rev_cross_k(h).view(B, L, nh, 64).permute(0, 2, 1, 3)
                    rv = self.rev_cross_v(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
                    rr_scores = (torch.matmul(rq, rk.transpose(-2, -1)).squeeze(2) / 8.0).masked_fill(~safe_r[:, None, :], -1e4)
                    rr_w = torch.softmax(rr_scores.float(), dim=-1).to(h.dtype)
                    r_cross_c = self.rev_r_out_proj(torch.matmul(rr_w.unsqueeze(2), rv).squeeze(2).reshape(B, H_dim)) * hc
                    r_prag_base = r_attn + torch.tanh(self.rev_r_gate).to(h.dtype) * r_cross_c
                else:
                    r_prag_base = r_attn
                u_span = None
                sal_scores_raw = None
                u_attn_1 = None
                if self.use_v14_salience_pool:
                    r_mf = safe_r.unsqueeze(-1).to(h.dtype)
                    u_tok = F.gelu(self.sal_in(h)) * r_mf  # [B, L, D_s]
                    u_t = u_tok.transpose(1, 2)
                    u_conv = F.gelu(torch.cat([self.sal_conv3(u_t), self.sal_conv5(u_t)], dim=1).transpose(1, 2))
                    u_span = (u_tok + u_conv) * r_mf  # [B, L, D_s]
                    sal_tau = 1.0 + F.softplus(self.sal_temp.float())
                    sal_scores_raw = self.sal_scorer(u_span).transpose(1, 2).float() * sal_tau
                    sal_scores = sal_scores_raw.masked_fill(~safe_r[:, None, :], -1e4)
                    sal_w = torch.softmax(sal_scores, dim=-1).to(h.dtype)
                    u_attn = torch.matmul(sal_w, u_span)  # [B, 2, D_s]
                    u_attn_1 = u_attn
                    u_max = u_span.masked_fill(~safe_r.unsqueeze(-1), -1e4).max(dim=1).values  # [B, D_s]
                    r_sal = self.sal_out(self.sal_norm(torch.cat([u_attn[:, 0, :], u_attn[:, 1, :], u_max], dim=-1)))
                    r_prag_base = r_prag_base + torch.tanh(self.sal_gate).to(h.dtype) * r_sal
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
                r_prag_base = r_attn

            c_max = _max(c_mask) * hc
            film_h = None
            if self.has_ctx_film:
                film_h = self.ctx_film_trunk(torch.cat([c_mean, c_cross], dim=-1))
                if self.use_v16_speaker_contrast and v16_role is not None:
                    # Pure elementwise opset-17 Speaker-Contrastive Context Pooling over Segment 1 (types == 1)
                    m_self_f = (c_mask & (v16_role == 1)).unsqueeze(-1).to(h.dtype)
                    m_other_f = (c_mask & (v16_role == 2)).unsqueeze(-1).to(h.dtype)
                    self_cnt = m_self_f.sum(dim=1)
                    other_cnt = m_other_f.sum(dim=1)
                    has_any_spk = (self_cnt.clamp(max=1.0) + other_cnt.clamp(max=1.0)).clamp(max=1.0) * hc
                    self_ctx = (h * m_self_f).sum(dim=1) / self_cnt.clamp(min=1.0)
                    other_ctx = (h * m_other_f).sum(dim=1) / other_cnt.clamp(min=1.0)
                    spk_delta = self.v16_spk_proj(torch.cat([self_ctx, other_ctx, self_ctx - other_ctx], dim=-1)) * has_any_spk
                    film_h = film_h + torch.tanh(self.v16_spk_gate).to(h.dtype) * spk_delta
                gamma = 1.0 + 0.5 * torch.tanh(self.ctx_film_gamma(film_h)) * hc
                beta = 0.5 * torch.tanh(self.ctx_film_beta(film_h)) * hc
                r_ctx = r_prag_base * gamma + beta
            else:
                r_ctx = r_prag_base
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

            # fv=15 Proposal 1A: Iterative Looped Pragmatic Readout (re-attends cached u_span; surf stays reply-pure!)
            d_host_pre = None
            if self.use_v15_loop_readout and u_span is not None:
                sarc_h_1 = sarc_h
                sarc_logits_1 = sarc_logits
                sarc_p_1 = torch.sigmoid(sarc_logits_1.float()).to(h.dtype)
                q_loop = self.loop_readout_q(torch.cat([sarc_h_1, att_h, sarc_p_1], dim=-1)).view(B, 2, self.sal_dim)
                dq_scores = torch.matmul(q_loop, u_span.transpose(1, 2)).float() / math.sqrt(float(self.sal_dim))
                sal_scores_2 = (
                    sal_scores_raw + torch.tanh(self.loop_readout_q_gate).float() * dq_scores
                ).masked_fill(~safe_r[:, None, :], -1e4)
                sal_w_2 = torch.softmax(sal_scores_2, dim=-1).to(h.dtype)
                u_attn_2 = torch.matmul(sal_w_2, u_span)  # [B, 2, D_s]
                u_delta = (u_attn_2 - u_attn_1).reshape(B, 2 * self.sal_dim)
                ref_parts = [u_delta, sarc_h_1, att_h, sarc_p_1]
                if film_h is not None:
                    ref_parts.append(film_h)
                d_sarc, d_host_pre = self.loop_readout_refine(torch.cat(ref_parts, dim=-1)).chunk(2, dim=-1)
                sarc_h = sarc_h_1 + torch.tanh(self.loop_readout_sarc_gate).to(h.dtype) * d_sarc
                sarc_logits = self._msd_linear(sarc_h, self.sarc_head)
                if record_aux and self.training and return_aux:
                    self.last_r1_sarc_logits = sarc_logits_1

            py_surf_aux = None
            py_host_aux = None
            has_py_reply = None
            py_pooled = None
            py_surf_raw = None
            py_host_raw = None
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
                    asc_cat=asc_cat,
                    ascii_mask=ascii_mask,
                )
                py_pooled = py_pooled.to(h.dtype)
                has_py_reply = has_py_reply.to(h.dtype)
                if record_aux and self.training and return_aux:
                    self.last_py_pooled = py_pooled
                elif record_aux:
                    self.last_py_pooled = None
                py_surf_h = self.py_to_surf(py_pooled) * has_py_reply
                py_host_h = self.py_to_host(py_pooled) * has_py_reply
                if self.use_v14_nonneg_py:
                    py_surf_raw = self.py_aux_surf_head(py_surf_h)  # [B, 1]
                    py_host_raw = self.py_aux_host_head(py_host_h)  # [B, 3]
                if return_aux:
                    py_surf_aux = self._msd_linear(py_surf_h, self.py_aux_surf_head).squeeze(-1)
                    py_host_aux = self._msd_linear(py_host_h, self.py_aux_host_head)

            if self.reply_pure_surf:
                surf_base = self.surf_feat_norm(torch.cat([r_mean, r_attn, r_max], dim=-1))
                surf_h = self.surf_proj(surf_base)
            else:
                surf_h = self.surf_proj(torch.cat([base, att_h, sarc_h], dim=-1))

            q_host_delta = None
            py_quote_scale = None
            if self.use_v17_quote_attr and v17_quote is not None:
                # Strictly reply-pure (r_mask == types==0 & non-special & non-v16-role), opset-17 native (ZERO CumSum!)
                q_tok_m = r_mask & (v17_quote > 0)
                q_f = q_tok_m.to(h.dtype)  # [B, L]
                q_left = F.pad(q_f[:, 1:], (0, 1))
                q_right = F.pad(q_f[:, :-1], (1, 0))
                q_adj_m = r_mask & ((q_left + q_right) > 0.5) & (~q_tok_m)
                q_cnt = q_f.sum(dim=1, keepdim=True)  # [B, 1]
                has_quote = q_cnt.clamp(max=1.0)
                q_mark_pool = (h * q_f.unsqueeze(-1)).sum(dim=1) / q_cnt.clamp(min=1.0)
                adj_f = q_adj_m.unsqueeze(-1).to(h.dtype)
                q_adj_pool = (h * adj_f).sum(dim=1) / adj_f.sum(dim=1).clamp(min=1.0)
                q_feat = torch.cat([q_mark_pool, q_adj_pool, r_attn - q_mark_pool], dim=-1)
                q_mid = self.v17_quote_proj[3](
                    self.v17_quote_proj[2](self.v17_quote_proj[1](self.v17_quote_proj[0](q_feat)))
                )
                q_surf_delta, q_host_delta = (self.v17_quote_proj[4](q_mid) * has_quote).chunk(2, dim=-1)
                surf_h = surf_h + torch.tanh(self.v17_quote_surf_gate).to(h.dtype) * q_surf_delta
                if self.use_v18_quote_py_suppress:
                    q_py_raw = self.v18_quote_py_suppress(q_mid)  # [B, 1]
                    py_quote_scale = (1.0 - 0.90 * torch.tanh(q_py_raw).to(h.dtype) * has_quote).clamp(min=0.10, max=1.25)
            dyn_sf = None
            if self.has_dual_phonetic:
                if self.use_v13_dyn_gate:
                    dyn_sf = torch.sigmoid(self.py_surf_dyn_gate(torch.cat([r_attn, py_pooled], dim=-1))).to(h.dtype)
                    if py_quote_scale is not None:
                        dyn_sf = dyn_sf * py_quote_scale
                    if self.use_v14_nonneg_py:
                        # Non-negative phonetic evidence gate: ZERO whenever py_surf_raw <= 0 (cures #271 negative veto)
                        py_pos_ev = torch.relu(py_surf_raw).to(h.dtype)
                        py_pos_gate = torch.tanh(py_pos_ev)
                        surf_h = surf_h + (torch.tanh(self.py_surf_gate).to(h.dtype) * dyn_sf * py_pos_gate) * py_surf_h
                    else:
                        surf_h = surf_h + (torch.tanh(self.py_surf_gate).to(h.dtype) * dyn_sf) * py_surf_h
                else:
                    py_sf_mul = torch.tanh(self.py_surf_gate).to(h.dtype)
                    if py_quote_scale is not None:
                        py_sf_mul = py_sf_mul * py_quote_scale
                    surf_h = surf_h + py_sf_mul * py_surf_h

            if self.has_prob_skip:
                att_p = torch.softmax(att_emo_logits.float(), dim=-1).detach().to(h.dtype)
                sarc_p = torch.sigmoid(sarc_logits.float()).detach().to(h.dtype)
                surf_logit = self.surf_head(torch.cat([surf_h, att_p, sarc_p], dim=-1)).squeeze(-1)
                surf_p = torch.sigmoid(surf_logit.float()).unsqueeze(-1).detach().to(h.dtype)
                host_h = self.host_proj(torch.cat([base, att_h, sarc_h, surf_h], dim=-1))
                host_logit = self.host_head(torch.cat([host_h, att_p, sarc_p, surf_p], dim=-1))  # [B, 3]
            else:
                surf_logit = self._msd_linear(surf_h, self.surf_head).squeeze(-1)
                if self.use_v14_nonneg_py and self.has_dual_phonetic and dyn_sf is not None:
                    surf_logit = surf_logit + (
                        torch.sigmoid(self.py_surf_logit_gate).to(h.dtype)
                        * dyn_sf.squeeze(-1)
                        * torch.relu(py_surf_raw.squeeze(-1)).to(h.dtype)
                    )
                host_h = self.host_proj(torch.cat([base, att_h, sarc_h, surf_h], dim=-1))
                if self.has_dual_phonetic:
                    if self.use_v13_dyn_gate:
                        dyn_ho = torch.sigmoid(self.py_host_dyn_gate(torch.cat([r_ctx, py_pooled], dim=-1))).to(h.dtype)
                        if self.use_v14_nonneg_py:
                            py_host_pos_gate = torch.tanh(torch.relu(py_host_raw.max(dim=-1, keepdim=True).values)).to(h.dtype)
                            host_h = host_h + (torch.tanh(self.py_host_gate).to(h.dtype) * dyn_ho * py_host_pos_gate) * py_host_h
                        else:
                            host_h = host_h + (torch.tanh(self.py_host_gate).to(h.dtype) * dyn_ho) * py_host_h
                    else:
                        host_h = host_h + torch.tanh(self.py_host_gate).to(h.dtype) * py_host_h
                if self.use_v14_sarc_bridge:
                    sarc_p_br = torch.sigmoid(sarc_logits.float()).to(h.dtype)
                    s2h_res = self.sarc_to_host_bridge(torch.cat([sarc_h, att_h, sarc_p_br], dim=-1))
                    host_h = host_h + torch.tanh(self.sarc_to_host_gate).to(h.dtype) * s2h_res
                if d_host_pre is not None:
                    host_h = host_h + torch.tanh(self.loop_readout_host_gate).to(h.dtype) * d_host_pre
                if q_host_delta is not None:
                    host_h = host_h + torch.tanh(self.v17_quote_host_gate).to(h.dtype) * q_host_delta
                host_logit = self._msd_linear(host_h, self.host_head)  # [B, 3]

            emo_h = self.emo_proj(torch.cat([base, att_h, sarc_h, host_h, surf_h], dim=-1))
            emo_logits = self._msd_linear(emo_h, self.emo_head)

            if self.use_v13_hint and record_aux and return_aux:
                self.last_hint = self.hint_proj(torch.cat([att_h, sarc_h, host_h, surf_h], dim=-1))
            elif self.use_v13_hint and record_aux:
                self.last_hint = None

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
            use_v13_glyph=self.meta.get("use_v13_glyph", True),
            use_v13_ascii=self.meta.get("use_v13_ascii", True),
            use_v13_dyn_gate=self.meta.get("use_v13_dyn_gate", True),
            use_v13_sym_xattn=self.meta.get("use_v13_sym_xattn", True),
            use_v13_hint=self.meta.get("use_v13_hint", False),
            py_d_model=self.meta.get("py_d_model", None),
            use_v14_nonneg_py=self.meta.get("use_v14_nonneg_py", True),
            use_v14_sarc_bridge=self.meta.get("use_v14_sarc_bridge", True),
            use_v14_salience_pool=self.meta.get("use_v14_salience_pool", True),
            use_v15_loop_readout=self.meta.get("use_v15_loop_readout", True),
            use_v15_uploop=self.meta.get("use_v15_uploop", False),
            v15_uploop_steps=self.meta.get("v15_uploop_steps", 2),
            use_v16_speaker_contrast=self.meta.get("use_v16_speaker_contrast", True),
            use_v17_quote_attr=self.meta.get("use_v17_quote_attr", True),
            use_v18_quote_py_suppress=self.meta.get("use_v18_quote_py_suppress", True),
            use_v18_k5_py=self.meta.get("use_v18_k5_py", True),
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
        chat_flags = [d == "chat" for d in domains]
        packed = pack_batch_inputs(
            self.tok,
            replies,
            contexts,
            earlier,
            max_len=self.meta["max_length"],
            is_event=ev_flags,
            cldr_emoji=self.cldr_emoji,
            is_chat=chat_flags,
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
            hc_fallback = cal["hostility"].get("social", cal["hostility"]["standalone"]) if d == "chat" else cal["hostility"]["standalone"]
            hc = cal["hostility"].get(d, hc_fallback)
            s_probs[i] = expit(sarc_all[i, s_idx] * sc[0] + sc[1])
            h_probs[i] = expit(host_all[i, h_idx] * hc[0] + hc[1])
            if has_surf:
                fc_fallback = surf_cal_map.get("social", surf_cal_map.get("standalone", [1.0, 0.0])) if d == "chat" else surf_cal_map.get("standalone", [1.0, 0.0])
                fc = surf_cal_map.get(d, fc_fallback)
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
        h_th_fb = self.meta["thresholds"]["hostility"].get("social", self.meta["thresholds"]["hostility"]["standalone"]) if d == "chat" else self.meta["thresholds"]["hostility"]["standalone"]
        h_th_map = self.meta["thresholds"]["hostility"].get(d, h_th_fb)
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
            f_th_fb = self.meta["thresholds"]["surface_hostile"].get("social", self.meta["thresholds"]["surface_hostile"]["standalone"]) if d == "chat" else self.meta["thresholds"]["surface_hostile"]["standalone"]
            f_th_map = self.meta["thresholds"]["surface_hostile"].get(d, f_th_fb)
            th_f = f_th_map[p_surf]
            result["surface_hostile_probability"] = float(f[0])
            flags["surface_hostile"] = bool(f[0] >= th_f)
            profiles["surface_hostile"] = p_surf
        result["flags"] = flags
        result["profile"] = profile or "domain-default"
        result["domain"] = d
        result["profiles"] = profiles
        return result

    def predict_chat_window(self, turns, *, profile=None, max_turns: int = 6):
        """Score raw multi-turn chat window `[(speaker, text), ...]` (last turn = target) with zero LLM summary."""
        w = format_chat_window(turns, max_turns=max_turns)
        res = self.predict(
            reply=w["reply"],
            previous=w["context"],
            domain=w["domain"],
            profile=profile,
        )
        res["chat_window"] = {
            "num_turns": w["num_turns"],
            "speaker_map": w["speaker_map"],
        }
        return res
