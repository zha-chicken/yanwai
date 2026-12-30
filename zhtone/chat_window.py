"""Canonical multi-turn speaker-aware chat window formatter for Yanwai v16 (feature_version=16).

Pure standard-library Python (zero PyTorch / transformers dependencies) so the exact same
canonicalization runs identically across:
  - PyTorch training & inference (`zhtone/gemini_model.py`, `zhtone/gemini_train.py`)
  - Zero-PyTorch ONNX edge predictor (`zhtone/onnx_predictor.py`)
  - Real-time smartwatch/IM stream engine (`zhtone/stream_engine.py`)
  - Dataset & benchmark builders (`scripts/v16_chat/build_v16_chat_packs.py`)

Segment Convention (100% backward-compatible with Yanwai fv=1..15):
  - Segment 0 (`token_type_ids == 0`, reply / `r_mask`): `[CLS] [SELF] <target_txt> [SEP]`
  - Segment 1 (`token_type_ids == 1`, context / `c_mask`):
        `[MODE_CHAT] <sp_0> <txt_0> [TURN] <sp_1> <txt_1> ... [SEP]`
  - Single-turn fallback (`len(turns) <= 1`): standard `standalone` (`context=""`, `has_ctx=0`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

MODE_CHAT_TOKEN = "[MODE_CHAT]"
TURN_TOKEN = "[TURN]"
SELF_TOKEN = "[SELF]"
U1_TOKEN = "[U1]"
U2_TOKEN = "[U2]"
U3_TOKEN = "[U3]"
U4_TOKEN = "[U4]"

V16_CHAT_TOKENS: Tuple[str, ...] = (
    MODE_CHAT_TOKEN,
    TURN_TOKEN,
    SELF_TOKEN,
    U1_TOKEN,
    U2_TOKEN,
    U3_TOKEN,
    U4_TOKEN,
)
V16_OTHER_SPEAKER_TOKENS: Tuple[str, ...] = (U1_TOKEN, U2_TOKEN, U3_TOKEN, U4_TOKEN)
V16_STRUCT_TOKENS: Tuple[str, ...] = (MODE_CHAT_TOKEN, TURN_TOKEN)

# Role IDs stored in the vocab_v16_role lookup buffer (100% vocab-pruning safe):
#   0 = normal token
#   1 = [SELF]
#   2 = [U1] | [U2] | [U3] | [U4]
#   3 = [MODE_CHAT] | [TURN]
V16_ROLE_NORMAL = 0
V16_ROLE_SELF = 1
V16_ROLE_OTHER = 2
V16_ROLE_STRUCT = 3

V16_TOKEN_TO_ROLE: Dict[str, int] = {
    SELF_TOKEN: V16_ROLE_SELF,
    U1_TOKEN: V16_ROLE_OTHER,
    U2_TOKEN: V16_ROLE_OTHER,
    U3_TOKEN: V16_ROLE_OTHER,
    U4_TOKEN: V16_ROLE_OTHER,
    MODE_CHAT_TOKEN: V16_ROLE_STRUCT,
    TURN_TOKEN: V16_ROLE_STRUCT,
}

# Semantic Mandarin words used to gently seed newly added v16 special token embeddings
# (never overwrites existing pretrained BERT tokens).
V16_SEED_WORDS: Dict[str, Tuple[str, ...]] = {
    MODE_CHAT_TOKEN: ("群", "聊", "对", "话"),
    TURN_TOKEN: ("说", "回", "复"),
    SELF_TOKEN: ("我", "自", "己"),
    U1_TOKEN: ("他", "她", "人"),
    U2_TOKEN: ("他", "她", "友"),
    U3_TOKEN: ("他", "她", "同"),
    U4_TOKEN: ("他", "她", "众"),
}

TurnInput = Union[Tuple[str, str], Mapping[str, Any]]

_V16_TOKEN_STRIP_RE = re.compile("|".join(re.escape(t) for t in V16_CHAT_TOKENS))


def _coerce_turn(item: TurnInput) -> Tuple[str, str]:
    if isinstance(item, Mapping):
        sp = item.get("speaker")
        if sp is None:
            sp = item.get("sender_id")
        if sp is None:
            sp = item.get("user")
        txt = item.get("text")
        if txt is None:
            txt = item.get("content", "")
        return (str(sp).strip() if sp is not None else ""), str(txt or "").strip()
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return str(item[0] or "").strip(), str(item[1] or "").strip()
    raise TypeError(f"Unsupported turn entry (expected (speaker, text) or dict): {type(item)!r}")


def _normalize_mentions(text: str, speaker_map: Mapping[str, str]) -> str:
    """Deterministically map `@<speaker>` mentions inside text to `@[SELF]` / `@[U1..U4]`."""
    if not text or "@" not in text or not speaker_map:
        return text
    # Sort longest-first so prefix collisions (e.g. "小明" vs "小明明") match cleanly.
    names = [k for k in sorted(speaker_map.keys(), key=len, reverse=True) if k and k not in V16_CHAT_TOKENS]
    if not names:
        return text
    pat = re.compile(
        r"@(?:" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9_])"
    )
    return pat.sub(lambda m: f"@{speaker_map[m.group(0)[1:]]}", text)


def format_chat_window(
    turns: Sequence[TurnInput],
    *,
    max_turns: int = 6,
    normalize_mentions: bool = True,
) -> Dict[str, Any]:
    """Convert raw multi-turn chat history `[(speaker, text), ...]` (last turn = target)
    into Yanwai v16 canonical `(reply, context, domain)` inputs.

    Rules:
      1. Keeps up to `max_turns` (default 6) most recent turns, always keeping the final target turn.
      2. If `len(turns) <= 1`: returns standard `standalone` (`context=""`, no `[SELF]` prefix).
      3. For `len(turns) >= 2`:
         - Target turn's speaker -> `[SELF]`
         - Distinct prior non-self speakers in chronological order of first appearance ->
           `[U1]`, `[U2]`, `[U3]`, `[U4]` (any 5th+ distinct speaker maps to `[U4]`)
         - `@<speaker>` mentions for mapped speakers -> `@[SELF]` / `@[U1..U4]`
         - `context` (Segment 1, `token_type_ids=1`):
               `[MODE_CHAT] <sp_0> <txt_0> [TURN] <sp_1> <txt_1> ...`
         - `reply` (Segment 0, `token_type_ids=0`):
               `[SELF] <target_txt>`
         - `domain`: `"chat"`
    """
    raw_turns: List[Tuple[str, str]] = [_coerce_turn(t) for t in (turns or ())]
    if not raw_turns:
        return {
            "reply": "。",
            "context": "",
            "domain": "standalone",
            "speaker_map": {},
            "num_turns": 0,
            "formatted_turns": [],
        }

    # Drop empty prior turns, always keep final target turn
    target_sp, target_txt = raw_turns[-1]
    prior = [(sp, txt) for sp, txt in raw_turns[:-1] if txt]
    if max_turns >= 1 and len(prior) + 1 > max_turns:
        prior = prior[-(max_turns - 1) :]

    # Prevent user-supplied text from spoofing control tokens
    def _clean_user_text(t: str) -> str:
        t = _V16_TOKEN_STRIP_RE.sub("", t or "")
        return re.sub(r"\s+", " ", t).strip()

    target_txt_clean = _clean_user_text(target_txt) or "。"
    if not prior:
        return {
            "reply": target_txt_clean,
            "context": "",
            "domain": "standalone",
            "speaker_map": {target_sp: SELF_TOKEN} if target_sp else {},
            "num_turns": 1,
            "formatted_turns": [(SELF_TOKEN, target_txt_clean)],
        }

    speaker_map: Dict[str, str] = {}
    if target_sp:
        speaker_map[target_sp] = SELF_TOKEN

    next_other_idx = 0

    def _map_speaker(sp: str) -> str:
        nonlocal next_other_idx
        if sp in speaker_map:
            return speaker_map[sp]
        if not sp:
            # Anonymous prior turn cannot be reliably equated with target speaker
            tok = V16_OTHER_SPEAKER_TOKENS[min(next_other_idx, len(V16_OTHER_SPEAKER_TOKENS) - 1)]
            next_other_idx += 1
            return tok
        tok = V16_OTHER_SPEAKER_TOKENS[min(next_other_idx, len(V16_OTHER_SPEAKER_TOKENS) - 1)]
        speaker_map[sp] = tok
        next_other_idx += 1
        return tok

    mapped_prior: List[Tuple[str, str]] = []
    for sp, txt in prior:
        sp_tok = _map_speaker(sp)
        mapped_prior.append((sp_tok, _clean_user_text(txt)))

    # Normalize @mentions using complete speaker_map
    final_prior: List[Tuple[str, str]] = []
    for sp_tok, txt in mapped_prior:
        t_norm = _normalize_mentions(txt, speaker_map) if normalize_mentions else txt
        if t_norm:
            final_prior.append((sp_tok, t_norm))

    target_norm = _normalize_mentions(target_txt_clean, speaker_map) if normalize_mentions else target_txt_clean
    target_norm = target_norm or "。"

    if not final_prior:
        return {
            "reply": target_norm,
            "context": "",
            "domain": "standalone",
            "speaker_map": speaker_map,
            "num_turns": 1,
            "formatted_turns": [(SELF_TOKEN, target_norm)],
        }

    ctx_parts = [f"{sp_tok} {txt}" for sp_tok, txt in final_prior]
    context = f"{MODE_CHAT_TOKEN} " + f" {TURN_TOKEN} ".join(ctx_parts)
    reply = f"{SELF_TOKEN} {target_norm}"
    return {
        "reply": reply,
        "context": context,
        "domain": "chat",
        "speaker_map": speaker_map,
        "num_turns": len(final_prior) + 1,
        "formatted_turns": final_prior + [(SELF_TOKEN, target_norm)],
    }


def truncate_chat_context_ids(
    ctx_ids: Sequence[int],
    budget: int,
    *,
    mode_chat_id: int,
    turn_id: int,
) -> List[int]:
    """Truncate encoded `[MODE_CHAT] <sp_0> ... [TURN] <sp_1> ...` context token IDs
    to fit within `budget` tokens by dropping oldest turns first while preserving `[MODE_CHAT]`
    and the newest turns.
    """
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

    # Split body into chronological turn segments on `turn_id`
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

    # Greedily keep newest turns from the back
    kept_rev: List[List[int]] = []
    used = 0
    for seg in reversed(segments):
        need = len(seg) + (1 if kept_rev and turn_id >= 0 else 0)
        if used + need <= rem_budget:
            kept_rev.append(seg)
            used += need
        elif not kept_rev:
            # Even the single newest prior turn exceeds budget: keep its speaker header + newest tail
            if rem_budget >= 2:
                kept_rev.append([seg[0]] + seg[-(rem_budget - 1) :])
            else:
                kept_rev.append(seg[-rem_budget:])
            break
        else:
            break

    kept = list(reversed(kept_rev))
    out = list(prefix)
    for idx, seg in enumerate(kept):
        if idx > 0 and turn_id >= 0:
            out.append(turn_id)
        out.extend(seg)
    return out[:budget]


def build_vocab_v16_role_table(vocab: Mapping[str, int], vocab_size: Optional[int] = None) -> List[int]:
    """Build 1D role lookup table `[V]` mapping token_id -> {0: normal, 1: [SELF], 2: [U1..U4], 3: [MODE_CHAT]/[TURN]}."""
    v = int(vocab_size) if vocab_size is not None else (max(vocab.values()) + 1 if vocab else 0)
    table = [V16_ROLE_NORMAL] * v
    for tok, role in V16_TOKEN_TO_ROLE.items():
        tid = vocab.get(tok)
        if tid is not None and 0 <= int(tid) < v:
            table[int(tid)] = role
    return table
