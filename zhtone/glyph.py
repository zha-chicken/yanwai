"""Static CJK Ideographic Description Sequence (IDS) Glyph Component Encoder lookup.

Uses Public-Domain / uncopyrighted BabelStone `IDS.TXT` (`data/ids.txt`, Unicode 16.0)
to map every Hanzi token in a BERT tokenizer vocabulary to deterministic position-invariant
structural component IDs `(comp1_id, comp2_id, comp3_id, struct_id)`.

Stored as constant `register_buffer` tensors inside `model.safetensors` and ONNX:
  - ZERO external runtime dependencies (no IDS file needed at inference time)
  - ZERO regex rules (pure neural component embeddings)
  - Position-invariant shared component embedding unifies:
      1. Visual glyph-similar swaps with unrelated pronunciation (e.g., 逼/福/幅/副/富 -> 畐;
         残/钱/浅/贱 -> 戋; 妈/吗/冯/马 -> 马; 货/贷 -> 贝)
      2. Split-character cloaking (e.g., 父+巴 <-> 爸, 女+马 <-> 妈) via k=1..4 CNN pooling.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

# 0 = non-Hanzi / padding, 1 = atomic / unsplit ideograph, 2..13 = standard Unicode IDC operators
IDC_CHARS = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"
IDC_TO_ID: Dict[str, int] = {ch: i + 2 for i, ch in enumerate(IDC_CHARS)}
IDC_SET: Set[str] = set(IDC_CHARS)
NUM_GLYPH_STRUCTS = len(IDC_CHARS) + 2  # 14

# Fixed component vocabulary size (fv=12: 0 = <NONE>/pad, 1 = <RARE>, 2..1023 = top 1022 CJK components)
NUM_GLYPH_COMPS = 1024
# Expanded component vocabulary size for fv=13 recursive 4-slot IDS (fits int16 cleanly)
NUM_GLYPH_COMPS_V13 = 1536
# Static vocab-aligned ASCII character vocabulary for fv=13 subword stream (0=none, 1..26=a..z, 27..36=0..9, 37=other)
NUM_ASCII_CHARS = 38

# Normalize common Kangxi/CJK radical variants that denote the exact same visual component
COMPONENT_EQUIV: Dict[str, str] = {
    "示": "礻",
    "衣": "衤",
    "人": "亻",
    "手": "扌",
    "水": "氵",
    "心": "忄",
    "犬": "犭",
    "言": "讠",
    "金": "钅",
    "食": "饣",
    "糸": "纟",
    "刀": "刂",
    "火": "灬",
    "草": "艹",
    "艸": "艹",
    "辵": "辶",
    "阜": "阝",
    "邑": "阝",
    "玉": "王",
    "肉": "月",
    "攴": "攵",
    "竹": "⺮",
    "网": "罒",
    "老": "耂",
    "虎": "虍",
    "足": "⻊",
    "走": "辶",
    "㦮": "戋",
    "馬": "马",
    "貝": "贝",
    "鳥": "鸟",
    "魚": "鱼",
    "車": "车",
    "門": "门",
    "頁": "页",
    "風": "风",
    "韋": "韦",
    "見": "见",
    "長": "长",
    "東": "东",
    "麥": "麦",
    "齊": "齐",
    "齒": "齿",
    "龍": "龙",
    "龜": "龟",
}

_BRACE_RE = re.compile(r"\{[0-9]+\}")


def _is_hanzi(ch: str) -> bool:
    return len(ch) == 1 and "\u4e00" <= ch <= "\u9fff"


def _canon_comp(comp: str) -> str:
    return COMPONENT_EQUIV.get(comp, comp)


def _select_ids_seq(raw_fields: List[str]) -> str:
    """Prefer Mainland Simplified (G) IDS sequence when multiple regional variants exist."""
    chosen = raw_fields[0]
    for cand in raw_fields:
        tail = cand.split("$")[-1] if "$" in cand else ""
        if "G" in tail:
            chosen = cand
            break
    seq = chosen.split("$")[0]
    seq = seq.lstrip("^").lstrip("〾").strip()
    return seq


def _parse_ids_children(seq: str) -> Tuple[int, List[str]]:
    """Parse an IDS expression into (top_struct_id, immediate_subcomponents).

    For example:
      '⿺辶畐' -> (IDC_TO_ID['⿺'], ['辶', '畐'])
      '⿰亻⿱匕矢' -> (IDC_TO_ID['⿰'], ['亻', '匕', '矢'])  (nested ops flattened cleanly)
      '女' -> (1, ['女'])
    """
    if not seq:
        return 0, []
    # Strip unencoded BabelStone stroke placeholders like {52}
    clean = _BRACE_RE.sub("", seq)
    if not clean:
        return 1, []
    first = clean[0]
    if first in IDC_SET:
        struct_id = IDC_TO_ID[first]
    else:
        struct_id = 1  # atomic

    comps: List[str] = []
    for ch in clean:
        if ch in IDC_SET or ch in ("〾", "↔", "↷", "⊖", " ", "\t"):
            continue
        c = _canon_comp(ch)
        if c not in comps:
            comps.append(c)
    return struct_id, comps


def load_ids_map(ids_file: Path) -> Dict[str, Tuple[int, List[str]]]:
    """Load BabelStone `IDS.TXT` into `{char: (struct_id, components)}`."""
    out: Dict[str, Tuple[int, List[str]]] = {}
    if not ids_file.exists():
        return out
    with open(ids_file, encoding="utf-8-sig") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1]
            if len(ch) != 1:
                continue
            seq = _select_ids_seq(parts[2:])
            struct_id, comps = _parse_ids_children(seq)
            if struct_id > 0:
                out[ch] = (struct_id, comps)
    return out


def _extract_char_components(
    ch: str,
    ids_map: Dict[str, Tuple[int, List[str]]],
    common_components: Set[str],
) -> Tuple[int, List[str]]:
    """Extract up to 3 canonical visual components for `ch`.

    Key properties:
      1. If `ch` itself is a common building block (e.g., 父, 巴, 女, 马, 中, 贝), include
         `_canon_comp(ch)` first so split-char tokens (`父` + `巴`) directly match the
         compound character (`爸 = ⿱父巴`) in shared component embedding space.
      2. For any immediate child that is NOT in `common_components`, expand 1 level via
         `ids_map` so rare intermediate pieces (like 𡕩 or compound parts) resolve into
         shared visual sub-components.
      3. Rank non-radical phonetic/body components alongside radicals so major shared bodies
         (畐 in 逼/福/幅/副/富, 戋 in 残/钱/浅/贱, 马 in 妈/吗/冯) are ALWAYS preserved
         within the 3 slots.
    """
    entry = ids_map.get(ch)
    if entry is None:
        return (1, [_canon_comp(ch)]) if _is_hanzi(ch) else (0, [])

    struct_id, direct = entry
    ordered: List[str] = []

    def _push(c: str):
        c = _canon_comp(c)
        if c and c not in ordered:
            ordered.append(c)

    # 1. Include self if this char itself acts as a recurring component in other Hanzi
    self_c = _canon_comp(ch)
    if self_c in common_components:
        _push(self_c)

    # 2. Direct immediate children (preserving both radical and main phonetic/visual body!)
    for c in direct:
        if c in common_components:
            _push(c)
        elif c in ids_map:
            # Expand rare intermediate sub-glyph 1 level down
            for sub in ids_map[c][1]:
                if sub in common_components:
                    _push(sub)
        else:
            _push(c)

    # 3. Fallback to self if everything filtered out
    if not ordered:
        _push(self_c)

    return struct_id, ordered[:3]


def build_vocab_glyph_tables(
    tokenizer,
    ids_file: Path,
    num_comps: int = NUM_GLYPH_COMPS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic vocab-aligned `(c1_ids, c2_ids, c3_ids, struct_ids)` arrays.

    Deterministic across runs and architectures for a given `(vocab, ids.txt)`.
    """
    ids_map = load_ids_map(ids_file)
    vocab_size = len(tokenizer)
    vocab_items = tokenizer.get_vocab()

    hanzi_tokens: List[Tuple[str, int]] = []
    for tok, tid in vocab_items.items():
        if 0 <= tid < vocab_size and _is_hanzi(tok):
            hanzi_tokens.append((tok, tid))

    # Pass 1: count component frequency across all BERT Hanzi tokens (including 1-level expansion)
    comp_freq: Counter = Counter()
    for ch, _ in hanzi_tokens:
        entry = ids_map.get(ch)
        if not entry:
            continue
        _, direct = entry
        for c in direct:
            comp_freq[_canon_comp(c)] += 1
            if c in ids_map and len(ids_map[c][1]) >= 2:
                for sub in ids_map[c][1]:
                    comp_freq[_canon_comp(sub)] += 1

    # Top (num_comps - 2) components occurring >= 2 times get dedicated IDs 2..(num_comps-1)
    # Deterministic tie-breaking by (-count, codepoint)
    ranked = sorted(
        [(c, cnt) for c, cnt in comp_freq.items() if cnt >= 2],
        key=lambda x: (-x[1], x[0]),
    )
    max_ded = max(2, num_comps - 2)
    comp_to_id: Dict[str, int] = {c: idx + 2 for idx, (c, _) in enumerate(ranked[:max_ded])}
    common_set = set(comp_to_id.keys())

    c1_arr = np.zeros(vocab_size, dtype=np.int64)
    c2_arr = np.zeros(vocab_size, dtype=np.int64)
    c3_arr = np.zeros(vocab_size, dtype=np.int64)
    st_arr = np.zeros(vocab_size, dtype=np.int64)

    for ch, tid in hanzi_tokens:
        struct_id, comps = _extract_char_components(ch, ids_map, common_set)
        st_arr[tid] = struct_id
        c_ids = [comp_to_id.get(c, 1) for c in comps]
        if len(c_ids) >= 1:
            c1_arr[tid] = c_ids[0]
        if len(c_ids) >= 2:
            c2_arr[tid] = c_ids[1]
        if len(c_ids) >= 3:
            c3_arr[tid] = c_ids[2]

    return c1_arr, c2_arr, c3_arr, st_arr


def build_glyph_neighbor_groups(
    ids_file: Path,
    common_chars: Set[str],
    min_group_size: int = 2,
    max_group_size: int = 45,
) -> Dict[str, List[str]]:
    """Build visual glyph-neighbor lookup `{char: [visually_similar_chars]}` from IDS.TXT.

    For each character in `common_chars`, selects peers sharing its MOST SPECIFIC
    visual/phonetic body component (smallest non-trivial component group, e.g.
    `畐` for 逼/福/幅/副/富, `戋` for 残/钱/浅/贱, `马` for 妈/吗/冯, `中` for 种/仲),
    naturally ignoring huge generic semantic radicals (`亻/氵/口/木/艹/女/扌/钅`).
    """
    ids_map = load_ids_map(ids_file)
    comp_to_chars: Dict[str, List[str]] = defaultdict(list)
    char_comps: Dict[str, List[str]] = {}

    for ch in sorted(common_chars):
        if not _is_hanzi(ch) or ch not in ids_map:
            continue
        _, direct = ids_map[ch]
        seen_c: List[str] = []
        for c in direct:
            cc = _canon_comp(c)
            if cc and cc != _canon_comp(ch) and cc not in seen_c:
                comp_to_chars[cc].append(ch)
                seen_c.append(cc)
        char_comps[ch] = seen_c

    neighbors: Dict[str, List[str]] = {}
    for ch, comps in char_comps.items():
        # Filter to valid specific component groups, pick the most visually specific (smallest group)
        valid_groups = [
            comp_to_chars[c]
            for c in comps
            if min_group_size <= len(comp_to_chars[c]) <= max_group_size
        ]
        if not valid_groups:
            continue
        valid_groups.sort(key=len)
        best_peers = [p for p in valid_groups[0] if p != ch]
        if best_peers:
            neighbors[ch] = best_peers

    return neighbors


def _parse_ids_with_substruct(seq: str) -> Tuple[int, int, List[str]]:
    """Parse IDS expression into (top_struct_id, sub_struct_id, immediate_components)."""
    if not seq:
        return 0, 0, []
    clean = _BRACE_RE.sub("", seq)
    if not clean:
        return 1, 0, []

    top_struct = IDC_TO_ID[clean[0]] if clean[0] in IDC_SET else 1
    sub_struct = 0
    comps: List[str] = []
    for idx, ch in enumerate(clean):
        if ch in IDC_SET:
            if idx > 0 and sub_struct == 0:
                sub_struct = IDC_TO_ID[ch]
            continue
        if ch in ("〾", "↔", "↷", "⊖", " ", "\t"):
            continue
        c = _canon_comp(ch)
        if c not in comps:
            comps.append(c)
    return top_struct, sub_struct, comps


def load_ids_map_v13(ids_file: Path) -> Dict[str, Tuple[int, int, List[str]]]:
    """Load BabelStone `IDS.TXT` into `{char: (top_struct, sub_struct, components)}`."""
    out: Dict[str, Tuple[int, int, List[str]]] = {}
    if not ids_file.exists():
        return out
    with open(ids_file, encoding="utf-8-sig") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1]
            if len(ch) != 1:
                continue
            seq = _select_ids_seq(parts[2:])
            top_st, sub_st, comps = _parse_ids_with_substruct(seq)
            if top_st > 0:
                out[ch] = (top_st, sub_st, comps)
    return out


def _extract_recursive_components_v13(
    ch: str,
    ids_map: Dict[str, Tuple[int, int, List[str]]],
    comp_freq: Counter,
    common_components: Set[str],
) -> Tuple[int, int, List[str]]:
    """Extract up to 4 hierarchical visual components + `(top_struct, sub_struct)` for `ch` (fv=13)."""
    entry = ids_map.get(ch)
    if entry is None:
        return (1, 0, [_canon_comp(ch)]) if _is_hanzi(ch) else (0, 0, [])

    top_st, sub_st, direct = entry
    ordered: List[str] = []

    def _push(c: str):
        cc = _canon_comp(c)
        if cc and cc not in ordered:
            ordered.append(cc)

    self_c = _canon_comp(ch)
    if self_c in common_components and len(direct) <= 2:
        _push(self_c)

    direct_sorted = sorted(direct, key=lambda c: (comp_freq.get(_canon_comp(c), 10**6), c))
    for c in direct_sorted:
        cc = _canon_comp(c)
        if cc in common_components:
            _push(cc)
        elif c in ids_map:
            if sub_st == 0 and ids_map[c][0] > 1:
                sub_st = ids_map[c][0]
            for sub in ids_map[c][2]:
                if _canon_comp(sub) in common_components:
                    _push(sub)
        else:
            _push(cc)

    for c in direct_sorted:
        if len(ordered) >= 4:
            break
        sub_entry = ids_map.get(c)
        if not sub_entry:
            continue
        c_top, _, c_children = sub_entry
        if len(c_children) < 2:
            continue
        if sub_st == 0 and c_top > 1:
            sub_st = c_top
        for sub in sorted(c_children, key=lambda s: (comp_freq.get(_canon_comp(s), 10**6), s)):
            sc = _canon_comp(sub)
            if sc in common_components:
                _push(sc)
                if len(ordered) >= 4:
                    break

    if not ordered:
        _push(self_c)

    return top_st, sub_st, ordered[:4]


def build_vocab_glyph_v13_tables(
    tokenizer,
    ids_file: Path,
    num_comps: int = NUM_GLYPH_COMPS_V13,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic vocab-aligned `(c1, c2, c3, c4, top_st, sub_st, comp_idf_init)` (fv=13).

    Compact `int16` lookup arrays + normalized corpus-independent log-IDF salience initializer.
    """
    ids_map = load_ids_map_v13(ids_file)
    vocab_size = len(tokenizer)
    vocab_items = tokenizer.get_vocab()

    hanzi_tokens: List[Tuple[str, int]] = []
    for tok, tid in vocab_items.items():
        if 0 <= tid < vocab_size and _is_hanzi(tok):
            hanzi_tokens.append((tok, tid))

    comp_df: Counter = Counter()
    for ch, _ in hanzi_tokens:
        entry = ids_map.get(ch)
        if not entry:
            continue
        seen_for_ch: Set[str] = set()
        _, _, direct = entry
        for c in direct:
            seen_for_ch.add(_canon_comp(c))
            if c in ids_map and len(ids_map[c][2]) >= 2:
                for sub in ids_map[c][2]:
                    seen_for_ch.add(_canon_comp(sub))
        for sc in seen_for_ch:
            comp_df[sc] += 1

    ranked = sorted(
        [(c, cnt) for c, cnt in comp_df.items() if cnt >= 2],
        key=lambda x: (-x[1], x[0]),
    )
    max_ded = max(2, num_comps - 2)
    comp_to_id: Dict[str, int] = {c: idx + 2 for idx, (c, _) in enumerate(ranked[:max_ded])}
    common_set = set(comp_to_id.keys())

    n_hanzi = max(1, len(hanzi_tokens))
    idf_arr = np.zeros(num_comps, dtype=np.float32)
    active_idfs = []
    for c, cid in comp_to_id.items():
        raw_idf = math.log((n_hanzi + 1.0) / (comp_df[c] + 1.0))
        idf_arr[cid] = raw_idf
        active_idfs.append(raw_idf)
    if active_idfs:
        mean_idf = float(np.mean(active_idfs))
        std_idf = float(np.std(active_idfs)) + 1e-6
        for cid in comp_to_id.values():
            idf_arr[cid] = float(np.clip((idf_arr[cid] - mean_idf) / std_idf, -2.0, 2.0)) * 0.75
    idf_arr[1] = 0.0

    c1 = np.zeros(vocab_size, dtype=np.int16)
    c2 = np.zeros(vocab_size, dtype=np.int16)
    c3 = np.zeros(vocab_size, dtype=np.int16)
    c4 = np.zeros(vocab_size, dtype=np.int16)
    top_st = np.zeros(vocab_size, dtype=np.int16)
    sub_st = np.zeros(vocab_size, dtype=np.int16)

    for ch, tid in hanzi_tokens:
        tst, sst, comps = _extract_recursive_components_v13(ch, ids_map, comp_df, common_set)
        top_st[tid] = tst
        sub_st[tid] = sst
        c_ids = [comp_to_id.get(c, 1) for c in comps]
        if len(c_ids) >= 1:
            c1[tid] = c_ids[0]
        if len(c_ids) >= 2:
            c2[tid] = c_ids[1]
        if len(c_ids) >= 3:
            c3[tid] = c_ids[2]
        if len(c_ids) >= 4:
            c4[tid] = c_ids[3]

    return c1, c2, c3, c4, top_st, sub_st, idf_arr


def _ascii_char_id(ch: str) -> int:
    o = ord(ch)
    if 97 <= o <= 122:
        return o - 96
    if 48 <= o <= 57:
        return 27 + (o - 48)
    return 37


def build_vocab_ascii_tables(tokenizer) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic `[vocab_size]` `uint8` ASCII subword character tables `(a1, a2, a3, a4)` (fv=13)."""
    vocab_size = len(tokenizer)
    vocab_items = tokenizer.get_vocab()
    a1 = np.zeros(vocab_size, dtype=np.uint8)
    a2 = np.zeros(vocab_size, dtype=np.uint8)
    a3 = np.zeros(vocab_size, dtype=np.uint8)
    a4 = np.zeros(vocab_size, dtype=np.uint8)

    for tok, tid in vocab_items.items():
        if tid < 0 or tid >= vocab_size:
            continue
        if tok.startswith("[") and tok.endswith("]"):
            continue
        s = tok[2:] if tok.startswith("##") else tok
        if not s or len(s) > 12:
            continue
        s_low = s.lower()
        if not all(("a" <= ch <= "z") or ("0" <= ch <= "9") for ch in s_low):
            continue
        chars = list(s_low) if len(s_low) <= 4 else [s_low[0], s_low[1], s_low[-2], s_low[-1]]
        ids = [_ascii_char_id(c) for c in chars]
        if len(ids) >= 1:
            a1[tid] = ids[0]
        if len(ids) >= 2:
            a2[tid] = ids[1]
        if len(ids) >= 3:
            a3[tid] = ids[2]
        if len(ids) >= 4:
            a4[tid] = ids[3]

    return a1, a2, a3, a4
