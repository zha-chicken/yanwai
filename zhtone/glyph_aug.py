"""General Chinese visual glyph-neighbor & split-character perturbation augmentation.

Uses Public-Domain BabelStone `IDS.TXT` (`data/ids.txt`) filtered strictly to common
everyday Simplified Chinese characters observed in non-NC training corpora (COLD train,
SWSR, NLPCC, CIRON, ToSarcasm, CCAC) — ZERO leakage against any test split or external
benchmark, and ZERO dependency on CC BY-NC corpora.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .glyph import _canon_comp, _is_hanzi, build_glyph_neighbor_groups, load_ids_map
from .homophone_aug import STOP_CHARS, strip_tone


def collect_commercial_clean_common_chars(data_root: Path, max_chars: int = 3000) -> Set[str]:
    """Collect common everyday Simplified Chinese characters strictly from commercial-clean corpora."""
    counts: Counter = Counter()

    def _feed(text: str):
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                counts[ch] += 1

    # 1. COLD train (Apache-2.0)
    cold_tr = data_root / "cold" / "COLDataset" / "train.csv"
    if cold_tr.exists():
        with open(cold_tr, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                _feed(r.get("TEXT", ""))

    # 2. SWSR (MIT)
    swsr_c = data_root / "swsr" / "SexComment.csv"
    if swsr_c.exists():
        with open(swsr_c, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                _feed(r.get("comment_text", ""))

    # 3. CIRON train (non-NC academic)
    ci_tr = data_root / "raw" / "ciron-train.tsv"
    if ci_tr.exists():
        for line in ci_tr.read_text(encoding="utf-8", errors="ignore").splitlines():
            _feed(line)

    # 4. ToSarcasm train (non-NC academic)
    ts_tr = data_root / "raw" / "to-sarcasm-train.json"
    if ts_tr.exists():
        _feed(ts_tr.read_text(encoding="utf-8", errors="ignore"))

    return {ch for ch, _ in counts.most_common(max_chars)}


def _load_plain_pinyin(pinyin_file: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not pinyin_file.exists():
        return out
    line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
    for line in pinyin_file.read_text(encoding="utf-8").splitlines():
        m = line_re.match(line.strip())
        if not m:
            continue
        ch = chr(int(m.group(1), 16))
        pys = [p.strip() for p in m.group(2).split(",") if p.strip()]
        if pys:
            out[ch] = strip_tone(pys[0])
    return out


class ChineseGlyphAugmenter:
    """Stochastic visual glyph-neighbor & split-character augmenter backed by Public-Domain IDS.TXT."""

    def __init__(
        self,
        ids_file: Path,
        data_root: Path,
        *,
        pinyin_file: Optional[Path] = None,
        max_common_chars: int = 3000,
    ):
        self.common = collect_commercial_clean_common_chars(data_root, max_chars=max_common_chars)
        self.neighbors: Dict[str, List[str]] = build_glyph_neighbor_groups(
            ids_file,
            self.common,
            min_group_size=2,
            max_group_size=45,
        )
        plain_py = _load_plain_pinyin(pinyin_file) if pinyin_file else {}
        # Pre-split neighbors into different-pinyin look-alikes (forces Glyph stream!) vs any look-alike
        self.diff_py_neighbors: Dict[str, List[str]] = {}
        for ch, peers in self.neighbors.items():
            py_ch = plain_py.get(ch, "")
            dp = [p for p in peers if py_ch and plain_py.get(p, "") != py_ch]
            if dp:
                self.diff_py_neighbors[ch] = dp

        # Build clean 2-component split-char table (only when both halves are common everyday Hanzi!)
        ids_map = load_ids_map(ids_file)
        self.split_map: Dict[str, str] = {}
        for ch in self.common:
            entry = ids_map.get(ch)
            if not entry:
                continue
            struct_id, comps = entry
            # Only clean left-right (2) or top-bottom (3) 2-part splits whose halves are standalone common Hanzi
            if struct_id in (2, 3) and len(comps) == 2:
                a, b = comps[0], comps[1]
                if _is_hanzi(a) and _is_hanzi(b) and a in self.common and b in self.common and a != ch and b != ch:
                    self.split_map[ch] = a + b

    def perturb_glyph(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        min_edits: int = 1,
        max_edits: int = 3,
        rate: float = 0.22,
        prefer_diff_pinyin_prob: float = 0.70,
    ) -> Optional[str]:
        """Replace 1..max_edits content Hanzi with visually look-alike IDS peers."""
        chars = list(text)
        in_bracket = False
        cand_indices: List[int] = []
        for i, ch in enumerate(chars):
            if ch == "[":
                in_bracket = True
                continue
            if ch == "]":
                in_bracket = False
                continue
            if in_bracket:
                continue
            if ch in self.neighbors and ch not in STOP_CHARS:
                cand_indices.append(i)
        if not cand_indices:
            return None

        n_edits = max(min_edits, min(max_edits, int(round(len(cand_indices) * rate)) or 1))
        n_edits = min(n_edits, len(cand_indices))
        chosen = rng.choice(cand_indices, size=n_edits, replace=False)

        changed = False
        for idx in chosen:
            ch = chars[int(idx)]
            if ch in self.diff_py_neighbors and rng.random() < prefer_diff_pinyin_prob:
                pool = self.diff_py_neighbors[ch]
            else:
                pool = self.neighbors[ch]
            if not pool:
                continue
            chars[int(idx)] = str(pool[int(rng.integers(0, len(pool)))])
            changed = True

        out = "".join(chars)
        return out if (changed and out != text) else None

    def perturb_split(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        min_edits: int = 1,
        max_edits: int = 2,
    ) -> Optional[str]:
        """Split 1..max_edits common compound Hanzi into their 2 visual constituent Hanzi."""
        chars = list(text)
        in_bracket = False
        cand_indices: List[int] = []
        for i, ch in enumerate(chars):
            if ch == "[":
                in_bracket = True
                continue
            if ch == "]":
                in_bracket = False
                continue
            if in_bracket:
                continue
            if ch in self.split_map and ch not in STOP_CHARS:
                cand_indices.append(i)
        if not cand_indices:
            return None

        n_edits = min(len(cand_indices), int(rng.integers(min_edits, max_edits + 1)))
        chosen = set(int(x) for x in rng.choice(cand_indices, size=n_edits, replace=False))
        out_parts: List[str] = []
        for i, ch in enumerate(chars):
            if i in chosen:
                out_parts.append(self.split_map[ch])
            else:
                out_parts.append(ch)
        out = "".join(out_parts)
        return out if out != text else None
