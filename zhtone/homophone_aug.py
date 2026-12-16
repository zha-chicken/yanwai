"""General Mandarin homophone perturbation augmentation for training robustness.

Uses MIT-licensed `mozillazg/pinyin-data` (`data/pinyin.txt`) filtered strictly to
common everyday Simplified Chinese characters observed in standard local training corpora.
Strictly ZERO leakage: never reads any test split or external benchmark (e.g., ToxiCloakCN).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

TONE_MAP = str.maketrans(
    "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü",
    "aaaaeeeeiiiioooouuuuvvvvv",
)

# High-frequency structural/grammatical function words kept intact during light perturbation
# so basic sentence syntax stays natural while content characters vary phonetically.
STOP_CHARS = frozenset(
    "的了是在我你他她它不有这就都很和与及或但而把被让给向从到在为以于之乎者也吗呢吧啊呀哦嗯哈呵嘛呗"
    "一二三四五六七八九十百千万个些种样次位名条件事"
)


def strip_tone(py: str) -> str:
    return py.translate(TONE_MAP)


def _load_common_chars(raw_root: Path, max_chars: int = 2800) -> set:
    """Collect common simplified Chinese characters strictly from local training splits."""
    counts = Counter()
    # 1. ToxiCN train
    tx = raw_root / "tox-train.json"
    if tx.exists():
        for x in json.loads(tx.read_text(encoding="utf-8")):
            if x.get("toxic_type") == 1:
                continue
            for ch in str(x.get("content", "")):
                if "\u4e00" <= ch <= "\u9fff":
                    counts[ch] += 1
    # 2. CMMA train
    cm = raw_root / "train.csv"
    if cm.exists():
        for line in cm.read_text(encoding="utf-8", errors="ignore").splitlines():
            for ch in line:
                if "\u4e00" <= ch <= "\u9fff":
                    counts[ch] += 1
    # 3. CIRON train
    ci = raw_root / "ciron-train.tsv"
    if ci.exists():
        for line in ci.read_text(encoding="utf-8", errors="ignore").splitlines():
            for ch in line:
                if "\u4e00" <= ch <= "\u9fff":
                    counts[ch] += 1
    return {ch for ch, _ in counts.most_common(max_chars)}


class MandarinHomophoneAugmenter:
    """Stochastic general homophone character substitutor using standard Mandarin pinyin."""

    def __init__(
        self,
        pinyin_file: Path,
        raw_root: Path,
        *,
        max_common_chars: int = 2800,
        common_chars: Optional[set] = None,
    ):
        common = common_chars if common_chars is not None else _load_common_chars(raw_root, max_chars=max_common_chars)
        self.char_to_toned: Dict[str, str] = {}
        self.char_to_plain: Dict[str, str] = {}
        self.toned_groups: Dict[str, List[str]] = defaultdict(list)
        self.plain_groups: Dict[str, List[str]] = defaultdict(list)

        if pinyin_file.exists():
            line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
            for line in pinyin_file.read_text(encoding="utf-8").splitlines():
                m = line_re.match(line.strip())
                if not m:
                    continue
                cp = int(m.group(1), 16)
                ch = chr(cp)
                if ch not in common:
                    continue
                pys = [p.strip() for p in m.group(2).split(",") if p.strip()]
                if not pys:
                    continue
                # Primary reading
                py_toned = pys[0]
                py_plain = strip_tone(py_toned)
                self.char_to_toned[ch] = py_toned
                self.char_to_plain[ch] = py_plain
                self.toned_groups[py_toned].append(ch)
                self.plain_groups[py_plain].append(ch)

    def perturb(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        min_edits: int = 1,
        max_edits: int = 3,
        rate: float = 0.18,
        same_tone_prob: float = 0.55,
    ) -> Optional[str]:
        """Return a homophone-perturbed version of `text`, or None if no valid edits exist."""
        chars = list(text)
        # Protect bracketed special tokens like [EMO_DOGE] or [狗头]
        in_bracket = False
        cand_indices = []
        for i, ch in enumerate(chars):
            if ch == "[":
                in_bracket = True
                continue
            if ch == "]":
                in_bracket = False
                continue
            if in_bracket:
                continue
            if ch in self.char_to_plain and ch not in STOP_CHARS:
                if len(self.plain_groups[self.char_to_plain[ch]]) >= 2:
                    cand_indices.append(i)

        if not cand_indices:
            return None

        n_edits = max(min_edits, min(max_edits, int(round(len(cand_indices) * rate))))
        n_edits = min(n_edits, len(cand_indices))
        chosen = rng.choice(cand_indices, size=n_edits, replace=False)

        changed = False
        for idx in chosen:
            orig = chars[idx]
            use_same_tone = float(rng.random()) < same_tone_prob
            pool = []
            if use_same_tone:
                t_py = self.char_to_toned.get(orig)
                if t_py:
                    pool = [c for c in self.toned_groups[t_py] if c != orig]
            if not pool:
                p_py = self.char_to_plain[orig]
                pool = [c for c in self.plain_groups[p_py] if c != orig]
            if pool:
                chars[idx] = pool[int(rng.integers(0, len(pool)))]
                changed = True

        return "".join(chars) if changed else None
