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

# Fixed component vocabulary size (0 = <NONE>/pad, 1 = <RARE>, 2..1023 = top 1022 CJK components)
NUM_GLYPH_COMPS = 1024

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
