"""Self-contained HuggingFace PreTrainedModel for 言外 (Yanwai).

Supports one-line loading with `AutoModel.from_pretrained(..., trust_remote_code=True)`:
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained("zha-chicken/yanwai-v8", trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained("zha-chicken/yanwai-v8")
    res = model.predict("你可真是个人才。", context="项目复盘刚讲完，资深同事当着全组说", domain="event", tokenizer=tok)

Zero regex hostility post-processing rules; zero external runtime dependencies beyond torch & transformers.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel, PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_yanwai import YanwaiConfig

# Static Mandarin phonology table sizes (exact match to zhtone/phonetic.py)
INITIALS = [
    "<NONE>", "<ZERO>",
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
]
FINALS = [
    "<NONE>",
    "a", "o", "e", "i", "u", "v", "er",
    "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong",
    "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "ui", "uan", "un", "uang", "ueng",
    "ve", "van", "vn", "<OTHER>",
]
INITIAL_TO_ID = {s: i for i, s in enumerate(INITIALS)}
FINAL_TO_ID = {s: i for i, s in enumerate(FINALS)}
NUM_INITIALS = len(INITIALS)
NUM_FINALS = len(FINALS)
NUM_TONES = 6
NUM_GLYPH_COMPS = 1024
NUM_GLYPH_COMPS_V13 = 1536
NUM_GLYPH_STRUCTS = 14
NUM_ASCII_CHARS = 38

MODE_EVENT_TOKEN = "[MODE_EVENT]"
MODE_CHAT_TOKEN = "[MODE_CHAT]"
TURN_TOKEN = "[TURN]"
SELF_TOKEN = "[SELF]"
V16_CHAT_TOKENS = ("[MODE_CHAT]", "[TURN]", "[SELF]", "[U1]", "[U2]", "[U3]", "[U4]")
V16_OTHER_SPEAKER_TOKENS = ("[U1]", "[U2]", "[U3]", "[U4]")
_V16_TOKEN_STRIP_RE = re.compile("|".join(re.escape(t) for t in V16_CHAT_TOKENS))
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
SYMBOL_TO_TOKEN = {sym.lower(): tok for tok, syms in EMOJI_SPECS for sym in syms}
EMOJI_RE = re.compile("|".join(re.escape(k) for k in sorted(SYMBOL_TO_TOKEN, key=len, reverse=True)), re.IGNORECASE)
SYMBOL_TO_TOKEN_V6 = {k: v for k, v in SYMBOL_TO_TOKEN.items() if k != "🐶"}
EMOJI_RE_V6 = re.compile("|".join(re.escape(k) for k in sorted(SYMBOL_TO_TOKEN_V6, key=len, reverse=True)), re.IGNORECASE)

_CLDR_CACHE = None

# Pure-text Unicode & CJK obfuscation-separator cleanup (100% bit-identical to zhtone/gemini_model.py).
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\ufeff\u2060\u00ad]+")
_CJK_PUNCT_SEP_RE = re.compile(
    r"[\u4e00-\u9fff](?:[ \t]*[/·•・∙‧|.][ \t]*[\u4e00-\u9fff]){2,}"
)
_CJK_PUNCT_STRIP_RE = re.compile(r"[ \t]*[/·•・∙‧|.][ \t]*")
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
        if not p.exists():
            alt = Path(__file__).resolve().parents[1] / "zhtone" / "cldr_emoji_zh.json"
            if alt.exists():
                p = alt
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            keys = sorted([k for k in raw.keys() if k.lower() not in SYMBOL_TO_TOKEN_V6], key=len, reverse=True)
            pat = re.compile("|".join(re.escape(k) for k in keys)) if keys else None
            _CLDR_CACHE = (raw, pat)
        else:
            _CLDR_CACHE = ({}, None)
    return _CLDR_CACHE


def _normalize_text(text: str, keep_emoji_tokens: bool = True, cldr_emoji: bool = False) -> str:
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
        text = "".join(
            unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch
            for ch in text
        )
        cldr_map, cldr_re = _get_cldr_emoji()
        if cldr_re is not None:
            text = cldr_re.sub(lambda m: cldr_map[m.group()], text)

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


def _truncate_chat_context_ids(ctx_ids, budget: int, *, mode_chat_id: int, turn_id: int) -> List[int]:
    ids = list(ctx_ids)
    if budget <= 0 or not ids:
        return []
    if len(ids) <= budget:
        return ids
    has_mode = mode_chat_id >= 0 and ids[0] == mode_chat_id
    prefix = [mode_chat_id] if has_mode else []
    body = ids[1:] if has_mode else ids
    rem_budget = budget - len(prefix)
    if rem_budget <= 0:
        return prefix[:budget]
    segments: List[List[int]] = []
    cur: List[int] = []
    for tid in body:
        if turn_id >= 0 and tid == turn_id:
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        segments.append(cur)
    if not segments:
        return (prefix + body[-rem_budget:])[:budget]
    kept_rev: List[List[int]] = []
    used = 0
    for seg in reversed(segments):
        need = len(seg) + (1 if kept_rev and turn_id >= 0 else 0)
        if used + need <= rem_budget:
            kept_rev.append(seg)
            used += need
        elif not kept_rev:
            kept_rev.append([seg[0]] + seg[-(rem_budget - 1):] if rem_budget >= 2 else seg[-rem_budget:])
            break
        else:
            break
    out = list(prefix)
    for idx, seg in enumerate(reversed(kept_rev)):
        if idx > 0 and turn_id >= 0:
            out.append(turn_id)
        out.extend(seg)
    return out[:budget]


def _format_chat_window(turns, *, max_turns: int = 6):
    raw_turns: List[Tuple[str, str]] = []
    for item in turns or ():
        if isinstance(item, dict):
            sp = item.get("speaker", item.get("sender_id", item.get("user", "")))
            txt = item.get("text", item.get("content", ""))
            raw_turns.append((str(sp or "").strip(), str(txt or "").strip()))
        else:
            raw_turns.append((str(item[0] or "").strip(), str(item[1] or "").strip()))
    if not raw_turns:
        return {"reply": "。", "context": "", "domain": "standalone", "speaker_map": {}, "num_turns": 0}
    target_sp, target_txt = raw_turns[-1]
    prior = [(sp, txt) for sp, txt in raw_turns[:-1] if txt]
    if max_turns >= 1 and len(prior) + 1 > max_turns:
        prior = prior[-(max_turns - 1):]
    clean = lambda t: re.sub(r"\s+", " ", _V16_TOKEN_STRIP_RE.sub("", t or "")).strip()
    target_clean = clean(target_txt) or "。"
    if not prior:
        return {"reply": target_clean, "context": "", "domain": "standalone", "speaker_map": {target_sp: SELF_TOKEN} if target_sp else {}, "num_turns": 1}
    speaker_map: Dict[str, str] = {target_sp: SELF_TOKEN} if target_sp else {}
    next_other = 0
    mapped_prior: List[Tuple[str, str]] = []
    for sp, txt in prior:
        if sp and sp in speaker_map:
            sp_tok = speaker_map[sp]
        else:
            sp_tok = V16_OTHER_SPEAKER_TOKENS[min(next_other, len(V16_OTHER_SPEAKER_TOKENS) - 1)]
            next_other += 1
            if sp:
                speaker_map[sp] = sp_tok
        mapped_prior.append((sp_tok, clean(txt)))
    names = [k for k in sorted(speaker_map.keys(), key=len, reverse=True) if k and k not in V16_CHAT_TOKENS]
    pat = re.compile(r"@(?:" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9_])") if names else None
    norm_m = (lambda s: pat.sub(lambda m: f"@{speaker_map[m.group(0)[1:]]}", s) if (pat and "@" in s) else s)
    final_prior = [(sp_tok, norm_m(t)) for sp_tok, t in mapped_prior if norm_m(t)]
    target_norm = norm_m(target_clean) or "。"
    if not final_prior:
        return {"reply": target_norm, "context": "", "domain": "standalone", "speaker_map": speaker_map, "num_turns": 1}
    ctx = f"{MODE_CHAT_TOKEN} " + f" {TURN_TOKEN} ".join(f"{sp_tok} {t}" for sp_tok, t in final_prior)
    return {"reply": f"{SELF_TOKEN} {target_norm}", "context": ctx, "domain": "chat", "speaker_map": speaker_map, "num_turns": len(final_prior) + 1}


def _pack_inputs(tok, replies, contexts, earlier_list=None, max_len=224, is_event=None, cldr_emoji=True, is_chat=None):
    n = len(replies)
    if earlier_list is None:
        earlier_list = [() for _ in range(n)]
    if is_event is None:
        is_event = [False] * n
    if is_chat is None:
        is_chat = [False] * n
    ev_tok_id = tok.convert_tokens_to_ids(MODE_EVENT_TOKEN)
    has_ev_tok = ev_tok_id is not None and ev_tok_id != tok.unk_token_id
    chat_tok_id = tok.convert_tokens_to_ids(MODE_CHAT_TOKEN)
    has_chat_tok = chat_tok_id is not None and chat_tok_id != tok.unk_token_id
    turn_tok_id = tok.convert_tokens_to_ids(TURN_TOKEN)
    has_turn_tok = turn_tok_id is not None and turn_tok_id != tok.unk_token_id
    r_clean = [_normalize_text(r, True, cldr_emoji) for r in replies]
    p_clean = [_normalize_text(p, True, cldr_emoji) for p in contexts]
    e_clean = [" ; ".join(_normalize_text(x, True, cldr_emoji) for x in ear if x) for ear in earlier_list]
    r_enc = tok(r_clean, add_special_tokens=False)["input_ids"]
    p_enc = tok(p_clean, add_special_tokens=False)["input_ids"]
    e_enc = tok(e_clean, add_special_tokens=False)["input_ids"]

    items = []
    for i in range(n):
        p_ids = p_enc[i]
        is_chat_row = (bool(is_chat[i]) or (has_chat_tok and len(p_ids) > 0 and p_ids[0] == chat_tok_id)) and (not is_event[i])
        if is_chat_row and len(p_ids) > 0:
            r_ids = r_enc[i][: max(16, max_len - 3)]
            ctx_budget = max_len - len(r_ids) - 3
            p_eff = list(p_ids)
            if has_chat_tok and (not p_eff or p_eff[0] != chat_tok_id):
                p_eff = [chat_tok_id] + p_eff
            tail = _truncate_chat_context_ids(
                p_eff,
                ctx_budget,
                mode_chat_id=int(chat_tok_id) if has_chat_tok else -1,
                turn_id=int(turn_tok_id) if has_turn_tok else -1,
            )
        else:
            r_ids = r_enc[i][: max_len - 4]
            e_ids = e_enc[i]
            tail = list(p_ids)
            if e_ids:
                tail = tail + [tok.sep_token_id] + e_ids
            if is_event[i] and has_ev_tok:
                tail = [ev_tok_id] + tail
            budget = max_len - len(r_ids) - 3
            if budget <= 0:
                tail = []
            elif len(tail) > budget:
                if is_event[i] and has_ev_tok and budget >= 2:
                    tail = [ev_tok_id] + tail[-(budget - 1):]
                else:
                    tail = tail[-budget:]
        has_ctx = 1.0 if len(tail) > 0 else 0.0
        if tail:
            ids = [tok.cls_token_id] + r_ids + [tok.sep_token_id] + tail + [tok.sep_token_id]
            types = [0] * (len(r_ids) + 2) + [1] * (len(tail) + 1)
        else:
            ids = [tok.cls_token_id] + r_ids + [tok.sep_token_id]
            types = [0] * (len(r_ids) + 2)
        items.append((ids, types, has_ctx))
    return items


def _sigmoid_scalar(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class YanwaiOutput(ModelOutput):
    emotion_logits: torch.FloatTensor = None
    sarcasm_logits: torch.FloatTensor = None
    hostility_logits: torch.FloatTensor = None
    surface_hostile_logits: Optional[torch.FloatTensor] = None


class PhoneticSequenceEncoder(nn.Module):
    """Lightweight dual-stream Mandarin syllable + IDS glyph + ASCII sequence encoder (fv=9..13)."""

    def __init__(
        self,
        d_in: int = 144,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.0,
        extra_fuzzy: bool = False,
        extra_fuzzy_v11: bool = False,
        v13_pool: bool = False,
        compact_buffers: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.v13_pool = bool(v13_pool)

        f_init = list(range(NUM_INITIALS))
        fuzzy_pairs = [("z", "zh"), ("c", "ch"), ("s", "sh"), ("n", "l")]
        if extra_fuzzy:
            fuzzy_pairs.append(("f", "h"))
        for a, b in fuzzy_pairs:
            ia, ib = INITIAL_TO_ID[a], INITIAL_TO_ID[b]
            f_init[ia], f_init[ib] = ib, ia
        if extra_fuzzy_v11:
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

        self.in_proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_model), nn.GELU())
        c_ch = d_model // 4
        self.conv1 = nn.Conv1d(d_model, c_ch, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, c_ch, kernel_size=2)
        self.conv3 = nn.Conv1d(d_model, c_ch, kernel_size=3)
        self.conv4 = nn.Conv1d(d_model, c_ch, kernel_size=4)
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_drop = nn.Dropout(dropout)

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
        self.pool_attn = nn.Sequential(nn.Linear(d_model, 128), nn.Tanh(), nn.Linear(128, 2 if self.v13_pool else 1))
        if self.v13_pool:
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
        py_cat = torch.cat([py_init_emb(pi), py_final_emb(pf), py_tone_emb(pt)], dim=-1)
        if gl_cat is not None:
            py_cat = torch.cat([py_cat, gl_cat.to(py_cat.dtype)], dim=-1)
        if asc_cat is not None:
            py_cat = torch.cat([py_cat, asc_cat.to(py_cat.dtype)], dim=-1)
        m_f = py_r_mask.unsqueeze(-1).to(py_cat.dtype)
        x = self.in_proj(py_cat) * m_f

        xt = x.transpose(1, 2)
        c1 = self.conv1(xt)
        c2 = self.conv2(F.pad(xt, (0, 1)))
        c3 = self.conv3(F.pad(xt, (1, 1)))
        c4 = self.conv4(F.pad(xt, (1, 2)))
        c_cat = torch.cat([c1, c2, c3, c4], dim=1).transpose(1, 2)
        x = self.conv_norm(x + self.conv_drop(F.gelu(c_cat))) * m_f

        has_any = py_r_mask.any(dim=1, keepdim=True)
        safe_m = (has_any & py_r_mask) | ((~has_any) & full_mask.bool())
        xn = self.attn_norm(x)
        B, L, D = xn.shape
        qkv = self.qkv(xn).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~safe_m[:, None, None, :], -1e4)
        w = self.attn_drop(torch.softmax(scores.float(), dim=-1).to(x.dtype))
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, D)
        x = (x + self.attn_drop(self.out_proj(ctx))) * m_f
        x = (x + self.ffn(self.ffn_norm(x))) * m_f

        if self.v13_pool:
            p_scores = self.pool_attn(x).transpose(1, 2).masked_fill(~safe_m[:, None, :], -1e4)
            p_w = torch.softmax(p_scores.float(), dim=-1).to(x.dtype)
            py_attn2 = torch.matmul(p_w, x)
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


class YanwaiForPragmatics(PreTrainedModel):
    """Multi-task Chinese pragmatics model predicting 7-class underlying emotion, sarcasm,
    implied hostility, and surface hostility."""

    config_class = YanwaiConfig
    _supports_sdpa = True

    def __init__(self, config: YanwaiConfig):
        super().__init__(config)
        config.output_hidden_states = True
        self.feature_version = int(config.feature_version)
        head_dim = int(config.head_dim)
        dropout = float(config.head_dropout)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.layer_weights = nn.Parameter(torch.zeros(4))
        h = config.hidden_size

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
        self.use_v13_glyph = bool(self.is_v13 and getattr(config, "use_v13_glyph", True))
        self.use_v13_ascii = bool(self.is_v13 and getattr(config, "use_v13_ascii", True))
        self.use_v13_dyn_gate = bool(self.is_v13 and getattr(config, "use_v13_dyn_gate", True))
        self.use_v13_sym_xattn = bool(self.is_v13 and getattr(config, "use_v13_sym_xattn", True))
        self.use_v13_hint = bool(self.is_v13 and getattr(config, "use_v13_hint", False))
        self.use_v14_nonneg_py = bool(self.is_v14 and getattr(config, "use_v14_nonneg_py", True))
        self.use_v14_sarc_bridge = bool(self.is_v14 and getattr(config, "use_v14_sarc_bridge", True))
        self.use_v14_salience_pool = bool(self.is_v14 and getattr(config, "use_v14_salience_pool", True))
        self.use_v15_loop_readout = bool(
            self.is_v15
            and getattr(config, "use_v15_loop_readout", True)
            and self.has_att_trunk
            and self.has_multi_aspect_pool
            and self.use_v14_salience_pool
        )
        self.use_v15_uploop = bool(
            self.is_v15 and getattr(config, "use_v15_uploop", False) and int(config.num_hidden_layers) >= 4
        )
        self.v15_uploop_steps = max(2, int(getattr(config, "v15_uploop_steps", 2))) if self.use_v15_uploop else 1
        self.use_v16_speaker_contrast = bool(
            self.is_v16 and getattr(config, "use_v16_speaker_contrast", True) and self.has_att_trunk and self.has_ctx_film
        )
        cfg_py_d = getattr(config, "py_d_model", None)
        self.py_d_model = int(cfg_py_d) if cfg_py_d is not None else (192 if (self.is_v13 and h <= 312) else 256)

        buf_dtype = torch.int16 if self.is_v13 else torch.long

        if self.has_phonetic:
            self.register_buffer("vocab_init_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_final_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.register_buffer("vocab_tone_ids", torch.zeros(config.vocab_size, dtype=buf_dtype))
            self.py_init_emb = nn.Embedding(NUM_INITIALS, 64, padding_idx=0)
            self.py_final_emb = nn.Embedding(NUM_FINALS, 64, padding_idx=0)
            self.py_tone_emb = nn.Embedding(NUM_TONES, 16, padding_idx=0)
            self.py_proj = nn.Sequential(
                nn.LayerNorm(144), nn.Linear(144, 256), nn.GELU(), nn.Linear(256, h)
            )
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
                self.glyph_dim = 96
            else:
                self.glyph_comp_emb = nn.Embedding(NUM_GLYPH_COMPS, 48, padding_idx=0)
                self.glyph_struct_emb = nn.Embedding(NUM_GLYPH_STRUCTS, 16, padding_idx=0)
                self.glyph_dim = 64
            self.glyph_proj = nn.Sequential(
                nn.LayerNorm(self.glyph_dim), nn.Linear(self.glyph_dim, 128), nn.GELU(), nn.Linear(128, h)
            )
            self.glyph_gate = nn.Parameter(torch.tensor(0.08 if self.use_v13_glyph else 0.05))

        self.ascii_dim = 32 if self.use_v13_ascii else 0
        if self.use_v13_ascii:
            self.register_buffer("vocab_ascii_c1", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c2", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c3", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.register_buffer("vocab_ascii_c4", torch.zeros(config.vocab_size, dtype=torch.uint8))
            self.ascii_char_emb = nn.Embedding(NUM_ASCII_CHARS, 16, padding_idx=0)
            self.ascii_proj = nn.Sequential(nn.Linear(64, self.ascii_dim), nn.GELU())

        if self.has_dual_phonetic:
            py_in_dim = 144 + self.glyph_dim + self.ascii_dim
            py_out_dim = self.py_d_model * 2
            self.py_seq_encoder = PhoneticSequenceEncoder(
                d_in=py_in_dim, d_model=self.py_d_model, n_heads=4, dropout=dropout,
                extra_fuzzy=self.feature_version >= 10,
                extra_fuzzy_v11=self.feature_version >= 11,
                v13_pool=self.use_v13_dyn_gate,
                compact_buffers=self.is_v13,
            )
            self.py_to_surf = nn.Sequential(nn.Linear(py_out_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
            self.py_to_host = nn.Sequential(nn.Linear(py_out_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
            self.py_surf_gate = nn.Parameter(torch.tensor(0.15))
            self.py_host_gate = nn.Parameter(torch.tensor(0.15))
            if self.use_v13_dyn_gate:
                self.py_surf_dyn_gate = nn.Sequential(nn.Linear(h + py_out_dim, 64), nn.GELU(), nn.Linear(64, 1))
                self.py_host_dyn_gate = nn.Sequential(nn.Linear(h + py_out_dim, 64), nn.GELU(), nn.Linear(64, 1))
            self.py_aux_surf_head = nn.Linear(head_dim, 1)
            self.py_aux_host_head = nn.Linear(head_dim, self.num_host_heads)
            if self.use_v14_nonneg_py:
                self.py_surf_logit_gate = nn.Parameter(torch.tensor(-1.5))

        if self.use_msd:
            self.msd_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])

        if self.has_att_trunk:
            if self.has_multi_aspect_pool:
                self.n_pool_heads = 4
                self.r_attn_proj = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, self.n_pool_heads))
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
                    self.sal_dim = 64 if h <= 312 else 128
                    self.sal_in = nn.Linear(h, self.sal_dim)
                    self.sal_conv3 = nn.Conv1d(self.sal_dim, self.sal_dim // 2, kernel_size=3, padding=1)
                    self.sal_conv5 = nn.Conv1d(self.sal_dim, self.sal_dim - self.sal_dim // 2, kernel_size=5, padding=2)
                    self.sal_scorer = nn.Linear(self.sal_dim, 2)
                    self.sal_temp = nn.Parameter(torch.tensor(1.0))
                    self.sal_norm = nn.LayerNorm(self.sal_dim * 3)
                    self.sal_out = nn.Linear(self.sal_dim * 3, h)
                    self.sal_gate = nn.Parameter(torch.tensor(0.5))
            else:
                self.r_attn_proj = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, 1))
                self.cross_q = nn.Linear(h, 256)
                self.cross_k = nn.Linear(h, 256)
            if self.has_ctx_film:
                self.ctx_film_trunk = nn.Sequential(nn.Linear(h * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
                self.ctx_film_gamma = nn.Linear(256, h)
                self.ctx_film_beta = nn.Linear(256, h)

        self.feat_norm = nn.LayerNorm(in_dim)
        num_labels = len(config.labels)

        if self.has_att_trunk:
            self.att_proj = nn.Sequential(nn.Linear(in_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
            self.att_emo_head = nn.Linear(head_dim, num_labels)

        sarc_in_dim = in_dim + (head_dim if self.has_att_trunk else 0)
        self.sarc_proj = nn.Sequential(nn.Linear(sarc_in_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
        self.sarc_head = nn.Linear(head_dim, self.num_sarc_heads)

        if self.has_surface_head:
            if self.reply_pure_surf:
                self.surf_feat_norm = nn.LayerNorm(h * 3)
                surf_in_dim = h * 3
            else:
                surf_in_dim = in_dim + (head_dim * 2 if self.has_att_trunk else 0)
            self.surf_proj = nn.Sequential(nn.Linear(surf_in_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
            surf_head_in = head_dim + (num_labels + self.num_sarc_heads if self.has_prob_skip else 0)
            self.surf_head = nn.Linear(surf_head_in, 1)

        if self.has_att_trunk:
            host_in_dim = in_dim + head_dim * 3
        else:
            host_in_dim = in_dim + head_dim * (2 if self.has_surface_head else 1)
        self.host_proj = nn.Sequential(nn.Linear(host_in_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
        host_head_in = head_dim + (num_labels + self.num_sarc_heads + 1 if self.has_prob_skip else 0)
        self.host_head = nn.Linear(host_head_in, self.num_host_heads)
        if self.use_v14_sarc_bridge and self.has_att_trunk:
            br_hidden = max(64, head_dim // 2)
            self.sarc_to_host_bridge = nn.Sequential(
                nn.Linear(head_dim * 2 + self.num_sarc_heads, br_hidden),
                nn.LayerNorm(br_hidden),
                nn.GELU(),
                nn.Linear(br_hidden, head_dim),
            )
            self.sarc_to_host_gate = nn.Parameter(torch.tensor(0.5))

        if self.has_att_trunk:
            emo_in_dim = in_dim + head_dim * 4
        else:
            emo_in_dim = in_dim + head_dim * (3 if self.has_surface_head else 2)
        self.emo_proj = nn.Sequential(nn.Linear(emo_in_dim, head_dim), nn.LayerNorm(head_dim), nn.GELU(), nn.Dropout(dropout))
        self.emo_head = nn.Linear(head_dim, num_labels)

        if self.use_v13_hint:
            self.hint_proj = nn.Sequential(nn.Linear(head_dim * 4, 256), nn.LayerNorm(256))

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
            self.loop_readout_sarc_gate = nn.Parameter(torch.tensor(0.5))
            self.loop_readout_host_gate = nn.Parameter(torch.tensor(0.5))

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
            self.v16_spk_gate = nn.Parameter(torch.tensor(0.5))

        self.post_init()

    def _init_weights(self, module):
        pass

    def _run_bert_layer_with_ln(self, layer, hidden_states, ext_mask, attn_ln, out_ln):
        sa = layer.attention.self
        B, L, H = hidden_states.shape
        nh = sa.num_attention_heads
        hd = sa.attention_head_size
        q = sa.query(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        k = sa.key(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        v = sa.value(hidden_states).view(B, L, nh, hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(hd))
        scores = scores + ext_mask
        probs = sa.dropout(torch.softmax(scores.float(), dim=-1).to(hidden_states.dtype))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, H)
        attn_out = attn_ln(layer.attention.output.dropout(layer.attention.output.dense(ctx)) + hidden_states)
        inter = layer.intermediate.intermediate_act_fn(layer.intermediate.dense(attn_out))
        return out_ln(layer.output.dropout(layer.output.dense(inter)) + attn_out)

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        # Work around PyTorch 2.8 Apple MPS SDPA silent corruption on short sequences (L <= 8)
        try:
            dev = next(res.parameters()).device
            if dev.type == "mps":
                res.config._attn_implementation = "eager"
                res.bert.config._attn_implementation = "eager"
        except StopIteration:
            pass
        return res

    def forward(
        self,
        input_ids: torch.LongTensor,
        token_type_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        has_ctx: Optional[torch.FloatTensor] = None,
    ) -> YanwaiOutput:
        ids = input_ids
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(ids)
        if attention_mask is None:
            attention_mask = (ids != 0).long()
        if has_ctx is None:
            has_ctx = (token_type_ids == 1).any(dim=1, keepdim=True).float()
        types = token_type_ids
        mask = attention_mask

        gl_cat = None
        glyph_mask = None
        asc_cat = None
        ascii_mask = None
        v16_role = self.vocab_v16_role[ids].long() if self.use_v16_speaker_contrast else None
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
            py_cat = torch.cat([self.py_init_emb(pi), self.py_final_emb(pf), self.py_tone_emb(pt)], dim=-1)
            py_delta = self.py_proj(py_cat).to(w_emb.dtype) * (torch.tanh(self.py_gate).to(w_emb.dtype) * has_py)
            emb_in = w_emb + py_delta
            if self.has_glyph:
                gc1 = self.vocab_glyph_c1[ids].long()
                gc2 = self.vocab_glyph_c2[ids].long()
                gc3 = self.vocab_glyph_c3[ids].long()
                gst = self.vocab_glyph_struct[ids].long()
                if self.use_v13_glyph:
                    gc4 = self.vocab_glyph_c4[ids].long()
                    sub_st = self.vocab_glyph_sub_struct[ids].long()
                    glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0) | (gc4 > 0)
                    slots = torch.stack([gc1, gc2, gc3, gc4], dim=-1)
                    slot_active = slots > 0
                    e_slots = self.glyph_comp_emb(slots).to(w_emb.dtype)
                    has_slot = slot_active.any(dim=-1, keepdim=True)
                    sal_logits = self.glyph_comp_salience(slots).squeeze(-1).float().masked_fill(~slot_active, -1e4)
                    sal_safe = sal_logits * has_slot.float() + (1.0 - has_slot.float()) * (-1e4 * (1.0 - self.glyph_slot_fallback))
                    sal_w = torch.softmax(sal_safe, dim=-1).to(w_emb.dtype) * has_slot.to(w_emb.dtype)
                    comp_sal = (e_slots * sal_w.unsqueeze(-1)).sum(dim=-2)
                    comp_max = self.glyph_max_proj(
                        e_slots.masked_fill(~slot_active.unsqueeze(-1), -1e4).max(dim=-2).values * has_slot.to(w_emb.dtype)
                    )
                    gl_cat = torch.cat(
                        [
                            comp_sal,
                            comp_max,
                            self.glyph_struct_emb(gst).to(w_emb.dtype),
                            self.glyph_sub_struct_emb(sub_st).to(w_emb.dtype),
                        ],
                        dim=-1,
                    ) * glyph_mask.unsqueeze(-1).to(w_emb.dtype)
                else:
                    glyph_mask = (gc1 > 0) | (gc2 > 0) | (gc3 > 0)
                    m1 = (gc1 > 0).unsqueeze(-1).to(w_emb.dtype)
                    m2 = (gc2 > 0).unsqueeze(-1).to(w_emb.dtype)
                    m3 = (gc3 > 0).unsqueeze(-1).to(w_emb.dtype)
                    cnt = (m1 + m2 + m3).clamp(min=1.0)
                    comp_mean = (
                        self.glyph_comp_emb(gc1).to(w_emb.dtype) * m1
                        + self.glyph_comp_emb(gc2).to(w_emb.dtype) * m2
                        + self.glyph_comp_emb(gc3).to(w_emb.dtype) * m3
                    ) / cnt
                    gl_cat = torch.cat([comp_mean, self.glyph_struct_emb(gst).to(w_emb.dtype)], dim=-1)
                gl_delta = self.glyph_proj(gl_cat).to(w_emb.dtype) * (
                    torch.tanh(self.glyph_gate).to(w_emb.dtype) * glyph_mask.unsqueeze(-1).to(w_emb.dtype)
                )
                emb_in = emb_in + gl_delta
            if self.use_v13_ascii:
                a1 = self.vocab_ascii_c1[ids].long()
                a2 = self.vocab_ascii_c2[ids].long()
                a3 = self.vocab_ascii_c3[ids].long()
                a4 = self.vocab_ascii_c4[ids].long()
                ascii_mask = (a1 > 0) | (a2 > 0) | (a3 > 0) | (a4 > 0)
                asc_raw = torch.cat(
                    [self.ascii_char_emb(a1), self.ascii_char_emb(a2), self.ascii_char_emb(a3), self.ascii_char_emb(a4)],
                    dim=-1,
                ).to(w_emb.dtype)
                asc_cat = self.ascii_proj(asc_raw) * ascii_mask.unsqueeze(-1).to(w_emb.dtype)
                if non_v16 is not None:
                    ascii_mask = ascii_mask & non_v16
                    asc_cat = asc_cat * non_v16.unsqueeze(-1).to(w_emb.dtype)
        else:
            emb_in = None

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
        elif self.has_phonetic:
            out = self.bert(inputs_embeds=emb_in, token_type_ids=types, attention_mask=mask, output_hidden_states=True)
            last4 = torch.stack(out.hidden_states[-4:], dim=0)
        else:
            out = self.bert(input_ids=ids, token_type_ids=types, attention_mask=mask, output_hidden_states=True)
            last4 = torch.stack(out.hidden_states[-4:], dim=0)

        lw = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        h = (last4 * lw).sum(dim=0)

        words = mask.bool() & (ids != 101) & (ids != 102)
        if v16_role is not None:
            r_mask = words & (types == 0) & (v16_role == 0)
        else:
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

        r_has = r_mask.any(dim=1, keepdim=True)
        safe_r = (r_has & r_mask) | ((~r_has) & mask.bool())
        c_has = c_mask.any(dim=1, keepdim=True)
        safe_c = (c_has & c_mask) | ((~c_has) & mask.bool())

        if self.has_multi_aspect_pool:
            B, L, H_dim = h.shape
            nh = self.n_pool_heads
            hd = H_dim // nh
            r_scores = self.r_attn_proj(h).transpose(1, 2).masked_fill(~safe_r[:, None, :], -1e4)
            r_w = torch.softmax(r_scores.float(), dim=-1).to(h.dtype)
            r_v = self.r_v_proj(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
            r_attn = self.r_out_proj(torch.matmul(r_w.unsqueeze(2), r_v).squeeze(2).reshape(B, H_dim))

            q = self.cross_q(r_attn).view(B, nh, 1, 64)
            k = self.cross_k(h).view(B, L, nh, 64).permute(0, 2, 1, 3)
            v = self.cross_v(h).view(B, L, nh, hd).permute(0, 2, 1, 3)
            c_scores = (torch.matmul(q, k.transpose(-2, -1)).squeeze(2) / 8.0).masked_fill(~safe_c[:, None, :], -1e4)
            c_w = torch.softmax(c_scores.float(), dim=-1).to(h.dtype)
            c_cross = self.c_out_proj(torch.matmul(c_w.unsqueeze(2), v).squeeze(2).reshape(B, H_dim)) * hc
            if self.use_v13_sym_xattn:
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
                u_tok = F.gelu(self.sal_in(h)) * r_mf
                u_t = u_tok.transpose(1, 2)
                u_conv = F.gelu(torch.cat([self.sal_conv3(u_t), self.sal_conv5(u_t)], dim=1).transpose(1, 2))
                u_span = (u_tok + u_conv) * r_mf
                sal_tau = 1.0 + F.softplus(self.sal_temp.float())
                sal_scores_raw = self.sal_scorer(u_span).transpose(1, 2).float() * sal_tau
                sal_scores = sal_scores_raw.masked_fill(~safe_r[:, None, :], -1e4)
                sal_w = torch.softmax(sal_scores, dim=-1).to(h.dtype)
                u_attn = torch.matmul(sal_w, u_span)
                u_attn_1 = u_attn
                u_max = u_span.masked_fill(~safe_r.unsqueeze(-1), -1e4).max(dim=1).values
                r_sal = self.sal_out(self.sal_norm(torch.cat([u_attn[:, 0, :], u_attn[:, 1, :], u_max], dim=-1)))
                r_prag_base = r_prag_base + torch.tanh(self.sal_gate).to(h.dtype) * r_sal
        else:
            r_scores = self.r_attn_proj(h).squeeze(-1)
            r_w = torch.softmax(r_scores.masked_fill(~safe_r, -1e4).float(), dim=-1).to(h.dtype)
            r_attn = torch.bmm(r_w.unsqueeze(1), h).squeeze(1)

            q = self.cross_q(r_attn)
            k = self.cross_k(h)
            c_scores = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / (256.0 ** 0.5)
            c_w = torch.softmax(c_scores.masked_fill(~safe_c, -1e4).float(), dim=-1).to(h.dtype)
            c_cross = torch.bmm(c_w.unsqueeze(1), h).squeeze(1) * hc
            r_prag_base = r_attn

        c_max = _max(c_mask) * hc
        film_h = None
        if self.has_ctx_film:
            film_h = self.ctx_film_trunk(torch.cat([c_mean, c_cross], dim=-1))
            if self.use_v16_speaker_contrast and v16_role is not None:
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
        base = self.feat_norm(torch.cat([cls_vec, r_mean, r_ctx, r_max, c_mean, c_cross, c_max, prod, signed_diff, abs_diff, hc], dim=-1))

        att_h = self.att_proj(base)
        sarc_h = self.sarc_proj(torch.cat([base, att_h], dim=-1))
        sarc_logits = self.sarc_head(sarc_h)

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
            u_attn_2 = torch.matmul(sal_w_2, u_span)
            u_delta = (u_attn_2 - u_attn_1).reshape(B, 2 * self.sal_dim)
            ref_parts = [u_delta, sarc_h_1, att_h, sarc_p_1]
            if film_h is not None:
                ref_parts.append(film_h)
            d_sarc, d_host_pre = self.loop_readout_refine(torch.cat(ref_parts, dim=-1)).chunk(2, dim=-1)
            sarc_h = sarc_h_1 + torch.tanh(self.loop_readout_sarc_gate).to(h.dtype) * d_sarc
            sarc_logits = self.sarc_head(sarc_h)

        py_pooled = None
        py_surf_raw = None
        py_host_raw = None
        if self.has_dual_phonetic:
            py_pooled, has_py_reply = self.py_seq_encoder(
                pi, pf, pt, self.py_init_emb, self.py_final_emb, self.py_tone_emb, r_mask, hanzi_mask, mask,
                gl_cat=gl_cat, glyph_mask=glyph_mask, asc_cat=asc_cat, ascii_mask=ascii_mask,
            )
            py_pooled = py_pooled.to(h.dtype)
            has_py_reply = has_py_reply.to(h.dtype)
            py_surf_h = self.py_to_surf(py_pooled) * has_py_reply
            py_host_h = self.py_to_host(py_pooled) * has_py_reply
            if self.use_v14_nonneg_py:
                py_surf_raw = self.py_aux_surf_head(py_surf_h)
                py_host_raw = self.py_aux_host_head(py_host_h)

        if self.reply_pure_surf:
            surf_base = self.surf_feat_norm(torch.cat([r_mean, r_attn, r_max], dim=-1))
            surf_h = self.surf_proj(surf_base)
        else:
            surf_h = self.surf_proj(torch.cat([base, att_h, sarc_h], dim=-1))
        dyn_sf = None
        if self.has_dual_phonetic:
            if self.use_v13_dyn_gate:
                dyn_sf = torch.sigmoid(self.py_surf_dyn_gate(torch.cat([r_attn, py_pooled], dim=-1))).to(h.dtype)
                if self.use_v14_nonneg_py:
                    py_pos_ev = torch.relu(py_surf_raw).to(h.dtype)
                    py_pos_gate = torch.tanh(py_pos_ev)
                    surf_h = surf_h + (torch.tanh(self.py_surf_gate).to(h.dtype) * dyn_sf * py_pos_gate) * py_surf_h
                else:
                    surf_h = surf_h + (torch.tanh(self.py_surf_gate).to(h.dtype) * dyn_sf) * py_surf_h
            else:
                surf_h = surf_h + torch.tanh(self.py_surf_gate).to(h.dtype) * py_surf_h

        surf_logit = self.surf_head(surf_h).squeeze(-1)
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
        host_logit = self.host_head(host_h)

        emo_h = self.emo_proj(torch.cat([base, att_h, sarc_h, host_h, surf_h], dim=-1))
        emo_logits = self.emo_head(emo_h)
        return YanwaiOutput(
            emotion_logits=emo_logits,
            sarcasm_logits=sarc_logits,
            hostility_logits=host_logit,
            surface_hostile_logits=surf_logit,
        )

    @torch.inference_mode()
    def predict(
        self,
        reply: Optional[str] = None,
        previous: Optional[str] = None,
        *,
        tokenizer,
        domain: Optional[str] = None,
        profile: Optional[str] = None,
        earlier: Optional[Sequence[str]] = None,
        context: Optional[str] = None,
        event: Optional[str] = None,
    ) -> Dict[str, object]:
        """High-level calibrated prediction matching `GeminiPredictor.predict`."""
        if event is not None or context is not None:
            if reply is None:
                reply = event
            if previous is None:
                previous = context
            if domain is None:
                domain = "event"
        if reply is None:
            raise ValueError("Provide `reply` (or `event` for event mode).")
        d = domain or ("standalone" if not (previous and str(previous).strip()) else "social")

        packed = _pack_inputs(
            tokenizer,
            [reply],
            ["" if previous is None else previous],
            [() if earlier is None else tuple(earlier)],
            max_len=self.config.max_length,
            is_event=[d == "event"],
            cldr_emoji=self.config.cldr_emoji,
            is_chat=[d == "chat"],
        )
        ids, types, hc = packed[0]
        dev = next(self.parameters()).device
        t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        t_types = torch.tensor([types], dtype=torch.long, device=dev)
        t_mask = torch.ones_like(t_ids)
        t_hc = torch.tensor([[hc]], dtype=torch.float32, device=dev)

        self.eval()
        out = self.forward(t_ids, t_types, t_mask, t_hc)
        el = out.emotion_logits[0].cpu().float().numpy()
        sl = out.sarcasm_logits[0].cpu().float().numpy()
        hl = out.hostility_logits[0].cpu().float().numpy()
        fl = float(out.surface_hostile_logits[0].cpu().float().item())

        cal = self.config.calibration
        e_t = float(cal.get("emotion_temperature", 1.0))
        scaled = el / e_t
        scaled = scaled - scaled.max()
        e_probs = np.exp(scaled) / np.exp(scaled).sum()

        s_idx = 0 if d in ("standalone", "weibo-irony") else (2 if d == "event" else 1)
        h_idx = 0 if d in ("standalone", "weibo-irony") else (2 if d == "event" else 1)
        sc = cal.get("sarcasm", {}).get(d, cal.get("sarcasm", {}).get("social", [1.0, 0.0]))
        hc_fb = cal.get("hostility", {}).get("social", cal.get("hostility", {}).get("standalone", [1.0, 0.0])) if d == "chat" else cal.get("hostility", {}).get("standalone", [1.0, 0.0])
        hc_cal = cal.get("hostility", {}).get(d, hc_fb)
        fc_fb = cal.get("surface_hostile", {}).get("social", cal.get("surface_hostile", {}).get("standalone", [1.0, 0.0])) if d == "chat" else cal.get("surface_hostile", {}).get("standalone", [1.0, 0.0])
        fc = cal.get("surface_hostile", {}).get(d, fc_fb)

        s_prob = _sigmoid_scalar(float(sl[s_idx]) * sc[0] + sc[1])
        h_prob = _sigmoid_scalar(float(hl[h_idx]) * hc_cal[0] + hc_cal[1])
        f_prob = _sigmoid_scalar(fl * fc[0] + fc[1])

        p_sarc = profile or self.config.default_profiles.get(d, "balanced")
        p_host = profile or self.config.default_hostility_profiles.get(d, "balanced")
        p_surf = profile or self.config.default_surface_profiles.get(d, "balanced")
        ths = self.config.thresholds
        th_s = ths.get("sarcasm", {}).get(d, ths.get("sarcasm", {}).get("social", {})).get(p_sarc, 0.5)
        h_th_fb = ths.get("hostility", {}).get("social", ths.get("hostility", {}).get("standalone", {})) if d == "chat" else ths.get("hostility", {}).get("standalone", {})
        th_h = ths.get("hostility", {}).get(d, h_th_fb).get(p_host, 0.5)
        f_th_fb = ths.get("surface_hostile", {}).get("social", ths.get("surface_hostile", {}).get("standalone", {})) if d == "chat" else ths.get("surface_hostile", {}).get("standalone", {})
        th_f = ths.get("surface_hostile", {}).get(d, f_th_fb).get(p_surf, 0.5)

        s_key = "irony" if d == "weibo-irony" else "sarcasm"
        return {
            "emotions": dict(zip(self.config.labels, map(float, e_probs))),
            f"{s_key}_probability": float(s_prob),
            "implied_hostility_probability": float(h_prob),
            "surface_hostile_probability": float(f_prob),
            "flags": {
                s_key: bool(s_prob >= th_s),
                "implied_hostility": bool(h_prob >= th_h),
                "surface_hostile": bool(f_prob >= th_f),
            },
            "profile": profile or "domain-default",
            "domain": d,
            "profiles": {s_key: p_sarc, "implied_hostility": p_host, "surface_hostile": p_surf},
        }

    @torch.inference_mode()
    def predict_chat_window(self, turns, *, tokenizer, profile: Optional[str] = None, max_turns: int = 6) -> Dict[str, object]:
        w = _format_chat_window(turns, max_turns=max_turns)
        res = self.predict(reply=w["reply"], previous=w["context"], tokenizer=tokenizer, domain=w["domain"], profile=profile)
        res["chat_window"] = {"num_turns": w["num_turns"], "speaker_map": w["speaker_map"]}
        return res
