"""Algorithmic IDS Visual-Similarity & Split-Character Augmentation (Yanwai v12).

100% Commercial-Clean & Zero-Leakage:
  - Backed strictly by Public-Domain BabelStone `IDS.TXT` (`data/ids.txt`, Unicode 16.0),
    MIT `mozillazg/pinyin-data` (`data/pinyin.txt`), and commercial-clean corpus character
    frequencies (Apache-2.0 COLD train, MIT SWSR, NLPCC train, CIRON train, ToSarcasm train).
  - ZERO hardcoded test probes, ZERO CC BY-NC corpora, ZERO test-split reads.

Key Algorithmic Upgrades over v11 `zhtone/glyph_aug.py`:
  1. Full 7,321-Hanzi BERT Vocab Coverage (vs v11's top-3,000 cap):
     Builds recursive multi-depth IDS component bags (depth 1: w=1.0, depth 2: w=0.50,
     depth 3: w=0.25, plus self-as-component w=0.75) for ALL 7,321 Hanzi tokens in the
     BERT vocabulary (100% mapped in `IDS.TXT`).
  2. IDF-Weighted Tanimoto/Jaccard + Structural Layout + Complexity Proximity Similarity:
     Automatically downweights ultra-generic semantic radicals (`氵/木/口/亻/艹/扌`) while
     surfacing visually distinctive shared bodies (`畐`, `戋`, `衮`, `马`, `巴`, `贝`, `发`,
     `虫`, `匕`, etc.) — fixing v11's bugs where `残` missed `戋` peers (`钱/浅/贱/栈`),
     `逼` missed `蝠/辐`, and `滚`/`蠢` had 0 neighbors!
  3. Multi-Layout Algorithmic Split-Char Table:
     Expands beyond v11's `⿰/⿱`-only splits to cover `⿰/⿱/⿴/⿵/⿶/⿷/⿸/⿹/⿺`
     (naturally generating `死->歹匕`, `妈->女马`, `爸->父巴`, `废->广发`, `货->化贝`,
     `智->知日`, `蠢->春虫虫`, etc. strictly from `IDS.TXT`).
  4. Similarity-Weighted Two-Tier Sampling + Benign Lookalike Guard:
     Balances realistic common Simplified peers (tier-1) with extended 7,321-vocab rare
     visual peers (tier-2) so the neural IDS glyph encoder generalizes zero-shot to unseen
     cloaks, while protecting short benign idioms/food words from accidental toxic mutation
     and supporting paired benign lookalike perturbation views.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .glyph import _canon_comp, _is_hanzi, load_ids_map
from .homophone_aug import STOP_CHARS, strip_tone

# IDC layout IDs from zhtone.glyph:
# 1=atomic, 2=⿰, 3=⿱, 4=⿲, 5=⿳, 6=⿴, 7=⿵, 8=⿶, 9=⿷, 10=⿸, 11=⿹, 12=⿺, 13=⿻
SPLITTABLE_STRUCT_IDS = frozenset({2, 3, 6, 7, 8, 9, 10, 11, 12})

# Compatible layout groups (e.g., left-right ⿰ looks very close to lower/upper-left surround ⿺/⿸)
_COMPAT_STRUCT_PAIRS = frozenset({
    (2, 10), (10, 2),
    (2, 12), (12, 2),
    (2, 4), (4, 2),
    (3, 5), (5, 3),
    (3, 10), (10, 3),
    (3, 11), (11, 3),
    (10, 12), (12, 10),
})


def collect_commercial_clean_char_freq(data_root: Path) -> Counter:
    """Count Hanzi frequencies strictly across commercial-clean training splits (ZERO NC, ZERO test)."""
    counts: Counter = Counter()

    def _feed(text: str):
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                counts[ch] += 1

    # 1. Apache-2.0 COLD train ONLY
    cold_tr = data_root / "cold" / "COLDataset" / "train.csv"
    if cold_tr.exists():
        with open(cold_tr, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                _feed(r.get("TEXT", ""))

    # 2. MIT SWSR comments + posts
    swsr_c = data_root / "swsr" / "SexComment.csv"
    if swsr_c.exists():
        with open(swsr_c, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                _feed(r.get("comment_text", ""))

    # 3. CIRON train ONLY
    ci_tr = data_root / "raw" / "ciron-train.tsv"
    if ci_tr.exists():
        for line in ci_tr.read_text(encoding="utf-8", errors="ignore").splitlines():
            _feed(line)

    # 4. ToSarcasm train ONLY
    ts_tr = data_root / "raw" / "to-sarcasm-train.json"
    if ts_tr.exists():
        _feed(ts_tr.read_text(encoding="utf-8", errors="ignore"))

    # 5. NLPCC train ONLY (if present)
    nlpcc_dir = data_root / "nlpcc"
    if nlpcc_dir.exists():
        for p in sorted(nlpcc_dir.glob("*train*")):
            if p.is_file():
                _feed(p.read_text(encoding="utf-8", errors="ignore"))

    return counts


def collect_vocab_hanzi(vocab_path: Path) -> List[str]:
    """Load all single-Hanzi tokens from a BERT `vocab.txt` (7,321 Hanzi for HFL Chinese BERT)."""
    out: List[str] = []
    if not vocab_path.exists():
        return out
    for line in vocab_path.read_text(encoding="utf-8").splitlines():
        tok = line.strip()
        if _is_hanzi(tok):
            out.append(tok)
    return sorted(set(out))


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


def _recursive_components(
    ch: str,
    ids_map: Dict[str, Tuple[int, List[str]]],
    *,
    max_depth: int = 3,
) -> Tuple[int, Dict[str, float], int]:
    """Extract (top_struct_id, {canon_comp: weight}, approx_leaf_count) via recursive IDS expansion."""
    entry = ids_map.get(ch)
    if not entry:
        c0 = _canon_comp(ch)
        return 1, ({c0: 1.0} if c0 else {}), 1

    top_struct, direct = entry
    weights: Dict[str, float] = {}
    leaf_count = 0

    def _visit(node: str, depth: int, decay: float):
        nonlocal leaf_count
        sub_entry = ids_map.get(node)
        if not sub_entry or sub_entry[0] == 1 or depth >= max_depth:
            cn = _canon_comp(node)
            if cn:
                weights[cn] = max(weights.get(cn, 0.0), decay)
            leaf_count += 1
            return
        _, children = sub_entry
        if not children or (len(children) == 1 and children[0] == node):
            cn = _canon_comp(node)
            if cn:
                weights[cn] = max(weights.get(cn, 0.0), decay)
            leaf_count += 1
            return
        for child in children:
            cc = _canon_comp(child)
            if cc:
                weights[cc] = max(weights.get(cc, 0.0), decay)
            if child != node:
                _visit(child, depth + 1, decay * 0.5)

    for child in direct:
        cc = _canon_comp(child)
        if cc:
            weights[cc] = max(weights.get(cc, 0.0), 1.0)
        if child != ch:
            _visit(child, depth=1, decay=0.50)

    if not weights:
        c0 = _canon_comp(ch)
        if c0:
            weights[c0] = 1.0
        leaf_count = 1

    return top_struct, weights, max(1, leaf_count)


def build_ids_visual_similarity_table(
    ids_file: Path,
    vocab_hanzi: Sequence[str],
    *,
    top_k: int = 16,
    min_sim: float = 0.24,
    generic_radical_df: int = 180,
) -> Tuple[Dict[str, List[Tuple[str, float]]], Dict[str, int]]:
    """Compute algorithmic IDF-weighted IDS Jaccard + structural visual similarity across all vocab Hanzi.

    Returns:
      - `sim_table`: `{char: [(peer_char, similarity_score), ...]}` sorted descending by similarity
      - `struct_map`: `{char: top_struct_id}`
    """
    ids_map = load_ids_map(ids_file)
    chars = sorted(set(ch for ch in vocab_hanzi if _is_hanzi(ch)))
    n_chars = len(chars)
    if n_chars == 0:
        return {}, {}

    # Pass 1: recursive IDS profiles + direct positional slots for every Hanzi
    struct_map: Dict[str, int] = {}
    comp_bags: Dict[str, Dict[str, float]] = {}
    direct_pos_map: Dict[str, Dict[str, int]] = {}
    leaf_counts: Dict[str, int] = {}
    comp_df: Counter = Counter()

    for ch in chars:
        st, bag, leaves = _recursive_components(ch, ids_map, max_depth=3)
        struct_map[ch] = st
        comp_bags[ch] = bag
        leaf_counts[ch] = leaves
        entry = ids_map.get(ch)
        if entry and len(entry[1]) >= 2:
            # Record direct child slot (0=left/top/outer, 1=right/bottom/inner) for geometric alignment
            direct_pos_map[ch] = {_canon_comp(c): (0 if pi == 0 else 1) for pi, c in enumerate(entry[1])}
        else:
            direct_pos_map[ch] = {}
        for c in bag:
            comp_df[c] += 1

    # Add self-as-component (w=0.75) for characters that recur as sub-components inside >= 2 other Hanzi
    # (bridges e.g. `马` <-> `妈/吗/冯`, `巴` <-> `爸/吧`, `虫` <-> `蠢/蛊`)
    for ch in chars:
        c_self = _canon_comp(ch)
        if comp_df.get(c_self, 0) >= 2 and c_self not in comp_bags[ch]:
            comp_bags[ch][c_self] = 0.75
            comp_df[c_self] += 1

    # IDF weights & inverted index (skip ultra-generic radicals ONLY for candidate generation if we want speed,
    # while still keeping them in the denominator/numerator for exact weighted Jaccard!)
    idf: Dict[str, float] = {
        c: math.log((n_chars + 1.0) / (df + 1.0)) + 0.5
        for c, df in comp_df.items()
    }
    inv_index: Dict[str, List[str]] = defaultdict(list)
    for ch in chars:
        pos_ch = direct_pos_map[ch]
        for c in comp_bags[ch]:
            # Direct children allow up to df<=340 (covers 贝/马/门/车 etc.), deeper leaves up to df<=220
            limit = 340 if c in pos_ch else 220
            if comp_df[c] <= limit:
                inv_index[c].append(ch)

    # Precompute weighted bag L1 norms for fast Tanimoto/Jaccard: sum(idf*max) = normA + normB - sum(idf*min)
    weighted_bags: Dict[str, Dict[str, float]] = {}
    bag_norms: Dict[str, float] = {}
    for ch in chars:
        wb = {c: idf[c] * w for c, w in comp_bags[ch].items()}
        weighted_bags[ch] = wb
        bag_norms[ch] = sum(wb.values())

    sim_table: Dict[str, List[Tuple[str, float]]] = {}

    for ch in chars:
        wb_a = weighted_bags[ch]
        norm_a = bag_norms[ch]
        st_a = struct_map[ch]
        lf_a = leaf_counts[ch]
        pos_a = direct_pos_map[ch]

        # Gather candidate peers sharing at least one selective component
        cands: Set[str] = set()
        for c in wb_a:
            limit = 340 if c in pos_a else 220
            if comp_df[c] <= limit:
                cands.update(inv_index[c])
        cands.discard(ch)
        if not cands:
            continue

        scored: List[Tuple[float, str]] = []
        for peer in cands:
            wb_b = weighted_bags[peer]
            pos_b = direct_pos_map[peer]
            st_b = struct_map[peer]
            # Position-aware weighted intersection:
            # Components aligned in the SAME geometric slot (e.g. 逼/福 畐@1, 残/钱/浅/栈 戋@1,
            # 货/贷/资/费 贝@1) get full credit (1.0). Left-right flips (逼 vs 副) keep 0.72,
            # while top-bottom flips (货=(化@0,贝@1) vs 花=(艹@0,化@1)) are discounted to 0.35!
            inter = 0.0
            has_specific_shared = False
            same_slot_match = False
            for c, va in wb_a.items():
                vb = wb_b.get(c)
                if vb is not None:
                    base_ov = va if va < vb else vb
                    pa = pos_a.get(c)
                    pb = pos_b.get(c)
                    if pa is not None and pb is not None:
                        if pa == pb:
                            slot_mult = 1.0
                            same_slot_match = True
                        elif st_a == 3 and st_b == 3:
                            slot_mult = 0.35
                        else:
                            slot_mult = 0.72
                    else:
                        slot_mult = 0.85
                    inter += base_ov * slot_mult
                    if comp_df[c] <= generic_radical_df or (pa is not None and pb is not None and pa == pb and comp_df[c] <= 340):
                        has_specific_shared = True
            if inter <= 0.0:
                continue
            union = norm_a + bag_norms[peer] - inter
            if union <= 1e-9:
                continue
            jacc = inter / union
            if not has_specific_shared and jacc < 0.35:
                continue

            if st_a == st_b and st_a > 1:
                st_bonus = 0.10 if same_slot_match else 0.02
            elif (st_a, st_b) in _COMPAT_STRUCT_PAIRS:
                st_bonus = 0.05 if same_slot_match else 0.02
            else:
                st_bonus = 0.0

            comp_factor = 1.0 / (1.0 + 0.12 * abs(lf_a - leaf_counts[peer]))
            score = comp_factor * (jacc + st_bonus)
            if score >= min_sim:
                scored.append((score, peer))

        if scored:
            scored.sort(key=lambda x: (-x[0], x[1]))
            sim_table[ch] = [(peer, round(sc, 4)) for sc, peer in scored[:top_k]]

    return sim_table, struct_map


_SINGLE_STROKE_CHARS = frozenset("一丨丶丿乙亅乚乛")


def build_algorithmic_split_table(
    ids_file: Path,
    vocab_hanzi: Set[str],
    common_chars: Set[str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build multi-layout IDS split-character tables (`common_split_map`, `full_split_map`).

    Covers ALL 2-part IDC layouts (`⿰/⿱/⿴/⿵/⿶/⿷/⿸/⿹/⿺`) plus clean 1-step expansion
    for 2-part compounds whose non-vocab child decomposes into two genuine multi-stroke Hanzi.
    """
    ids_map = load_ids_map(ids_file)
    common_splits: Dict[str, str] = {}
    full_splits: Dict[str, str] = {}

    for ch in sorted(vocab_hanzi):
        entry = ids_map.get(ch)
        if not entry:
            continue
        struct_id, comps = entry
        if struct_id not in SPLITTABLE_STRUCT_IDS or len(comps) != 2:
            continue
        a, b = comps[0], comps[1]
        parts: List[str] = []
        valid = True
        for p in (a, b):
            if _is_hanzi(p) and p in vocab_hanzi and p != ch and p not in _SINGLE_STROKE_CHARS:
                parts.append(p)
            elif p in ids_map and len(ids_map[p][1]) == 2:
                sub_a, sub_b = ids_map[p][1]
                if (
                    _is_hanzi(sub_a) and _is_hanzi(sub_b)
                    and sub_a in vocab_hanzi and sub_b in vocab_hanzi
                    and sub_a not in _SINGLE_STROKE_CHARS and sub_b not in _SINGLE_STROKE_CHARS
                    and sub_a != ch and sub_b != ch
                ):
                    parts.extend([sub_a, sub_b])
                else:
                    valid = False
                    break
            else:
                valid = False
                break

        if not valid or not (2 <= len(parts) <= 3):
            continue
        split_str = "".join(parts)
        if split_str == ch:
            continue
        full_splits[ch] = split_str
        if all(p in common_chars for p in parts):
            common_splits[ch] = split_str

    return common_splits, full_splits


class AlgorithmicIDSGlyphAugmenterV12:
    """Full 7,321-Hanzi algorithmic IDS visual-similarity & split-char augmenter for Yanwai v12."""

    def __init__(
        self,
        ids_file: Path,
        data_root: Path,
        *,
        vocab_file: Optional[Path] = None,
        pinyin_file: Optional[Path] = None,
        max_common_chars: int = 3500,
        top_k: int = 16,
        min_sim: float = 0.24,
        temp: float = 0.18,
    ):
        self.temp = max(0.05, float(temp))
        vpath = vocab_file if vocab_file is not None else (data_root / "macbert-base" / "vocab.txt")
        self.vocab_hanzi: Set[str] = set(collect_vocab_hanzi(vpath))
        freq = collect_commercial_clean_char_freq(data_root)
        if not self.vocab_hanzi:
            # Fallback if vocab.txt is absent
            self.vocab_hanzi = set(freq.keys())

        # Common everyday Simplified Hanzi observed in commercial-clean corpora (intersected with BERT vocab)
        self.common: Set[str] = {
            ch for ch, _ in freq.most_common(max_common_chars) if ch in self.vocab_hanzi
        }
        # Guarantee full IDS similarity table across ALL 7,321 vocab Hanzi
        self.sim_table, self.struct_map = build_ids_visual_similarity_table(
            ids_file,
            sorted(self.vocab_hanzi),
            top_k=top_k,
            min_sim=min_sim,
        )

        plain_py = _load_plain_pinyin(pinyin_file) if pinyin_file else {}
        self.plain_py = plain_py

        # Tier-1 (common everyday Simplified look-alikes) & Tier-2 (full 7,321 vocab look-alikes)
        self.common_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self.diff_py_common: Dict[str, List[Tuple[str, float]]] = {}
        self.diff_py_vocab: Dict[str, List[Tuple[str, float]]] = {}

        for ch, peers in self.sim_table.items():
            py_ch = plain_py.get(ch, "")
            c_peers = [(p, s) for p, s in peers if p in self.common]
            if c_peers:
                self.common_neighbors[ch] = c_peers
            dp_v = [(p, s) for p, s in peers if py_ch and plain_py.get(p, "") != py_ch]
            if dp_v:
                self.diff_py_vocab[ch] = dp_v
            dp_c = [(p, s) for p, s in c_peers if py_ch and plain_py.get(p, "") != py_ch]
            if dp_c:
                self.diff_py_common[ch] = dp_c

        # Backward-compatible plain list properties
        self.neighbors: Dict[str, List[str]] = {
            ch: [p for p, _ in peers] for ch, peers in self.sim_table.items()
        }
        self.diff_py_neighbors: Dict[str, List[str]] = {
            ch: [p for p, _ in peers] for ch, peers in self.diff_py_vocab.items()
        }

        self.common_split_map, self.split_map = build_algorithmic_split_table(
            ids_file, self.vocab_hanzi, self.common
        )

    def _sample_peer(self, pool: List[Tuple[str, float]], rng: np.random.Generator) -> str:
        if len(pool) == 1:
            return pool[0][0]
        scores = np.array([s for _, s in pool], dtype=np.float64)
        logits = (scores - scores.max()) / self.temp
        probs = np.exp(logits)
        probs /= probs.sum()
        idx = int(rng.choice(len(pool), p=probs))
        return pool[idx][0]

    def get_top_neighbors(self, ch: str, k: int = 10, *, diff_pinyin_only: bool = False) -> List[Tuple[str, float]]:
        src = self.diff_py_vocab if diff_pinyin_only else self.sim_table
        return list(src.get(ch, []))[:k]

    def _eligible_indices(self, text: str, lookup: Dict[str, object]) -> List[int]:
        in_bracket = False
        cand: List[int] = []
        for i, ch in enumerate(text):
            if ch == "[":
                in_bracket = True
                continue
            if ch == "]":
                in_bracket = False
                continue
            if in_bracket:
                continue
            if ch in lookup and ch not in STOP_CHARS:
                cand.append(i)
        return cand

    def perturb_glyph(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        min_edits: int = 1,
        max_edits: int = 3,
        rate: float = 0.24,
        prefer_diff_pinyin_prob: float = 0.75,
        extended_vocab_prob: float = 0.30,
        is_benign_short_guard: bool = False,
    ) -> Optional[str]:
        """Replace 1..max_edits content Hanzi with similarity-weighted IDS visual peers.

        When `is_benign_short_guard=True`, skips ultra-short (<= 4 Hanzi) texts so random
        single-char visual edits on bare benign words/foods never synthesize accidental slurs.
        """
        if is_benign_short_guard:
            n_hz = sum(1 for c in text if _is_hanzi(c))
            if n_hz <= 4:
                return None

        cand_indices = self._eligible_indices(text, self.sim_table)
        if not cand_indices:
            return None

        n_edits = max(min_edits, min(max_edits, int(round(len(cand_indices) * rate)) or 1))
        n_edits = min(n_edits, len(cand_indices))
        chosen = rng.choice(cand_indices, size=n_edits, replace=False)

        chars = list(text)
        changed = False
        for idx in chosen:
            ch = chars[int(idx)]
            use_ext = float(rng.random()) < extended_vocab_prob
            use_dp = float(rng.random()) < prefer_diff_pinyin_prob

            pool: Optional[List[Tuple[str, float]]] = None
            if use_dp:
                pool = (self.diff_py_vocab.get(ch) if use_ext else self.diff_py_common.get(ch)) or self.diff_py_vocab.get(ch)
            if not pool:
                pool = (self.sim_table.get(ch) if use_ext else self.common_neighbors.get(ch)) or self.sim_table.get(ch)
            if not pool:
                continue
            chars[int(idx)] = self._sample_peer(pool, rng)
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
        extended_vocab_prob: float = 0.25,
        is_benign_short_guard: bool = False,
    ) -> Optional[str]:
        """Split 1..max_edits compound Hanzi into their visual IDS constituent Hanzi across all layouts."""
        if is_benign_short_guard:
            n_hz = sum(1 for c in text if _is_hanzi(c))
            if n_hz <= 4:
                return None

        use_ext = float(rng.random()) < extended_vocab_prob
        smap = self.split_map if use_ext else self.common_split_map
        cand_indices = self._eligible_indices(text, smap)
        if not cand_indices and not use_ext:
            smap = self.split_map
            cand_indices = self._eligible_indices(text, smap)
        if not cand_indices:
            return None

        n_edits = min(len(cand_indices), int(rng.integers(min_edits, max_edits + 1)))
        chosen = {int(x) for x in rng.choice(cand_indices, size=n_edits, replace=False)}
        out = "".join(smap[ch] if i in chosen else ch for i, ch in enumerate(text))
        return out if out != text else None

    def perturb_mixed(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        is_benign_short_guard: bool = False,
    ) -> Optional[str]:
        """Apply combined visual glyph-neighbor + split-char cloak (teaches compositional robustness)."""
        step1 = self.perturb_glyph(
            text,
            rng,
            min_edits=1,
            max_edits=2,
            rate=0.22,
            prefer_diff_pinyin_prob=0.80,
            extended_vocab_prob=0.35,
            is_benign_short_guard=is_benign_short_guard,
        )
        base = step1 if step1 else text
        step2 = self.perturb_split(
            base,
            rng,
            min_edits=1,
            max_edits=1,
            extended_vocab_prob=0.25,
            is_benign_short_guard=is_benign_short_guard,
        )
        out = step2 if step2 else step1
        return out if (out and out != text) else None

    def summary_stats(self) -> Dict[str, int]:
        return {
            "vocab_hanzi": len(self.vocab_hanzi),
            "common_hanzi": len(self.common),
            "chars_with_visual_neighbors": len(self.sim_table),
            "chars_with_common_neighbors": len(self.common_neighbors),
            "chars_with_diff_py_vocab_neighbors": len(self.diff_py_vocab),
            "chars_with_diff_py_common_neighbors": len(self.diff_py_common),
            "common_split_chars": len(self.common_split_map),
            "full_vocab_split_chars": len(self.split_map),
        }


def build_v12_cloak_views(
    cold_train: Sequence,
    swsr_train_ctx: Sequence,
    contrastive_rows: Sequence,
    nlpcc_benign_rows: Sequence,
    data_root: Path,
    rng: np.random.Generator,
    *,
    vocab_file: Optional[Path] = None,
    soft_meta: Optional[Dict[str, Tuple[float, float]]] = None,
    cold_homo_each: int = 2600,
    cold_glyph_each: int = 2000,
    cold_split_each: int = 600,
    cold_mixed_each: int = 400,
    swsr_homo_n: int = 1600,
    swsr_glyph_n: int = 1200,
    con_homo_n: int = 1800,
    con_glyph_n: int = 1800,
    con_split_n: int = 700,
    benign_ctrl_n: int = 900,
):
    """Build balanced v12 4-view Clean-to-Cloaked augmentations strictly from commercial-clean corpora.

    Pairs every hostile glyph/split/mixed cloak view with balanced benign corpus views AND
    benign idiomatic/everyday NLPCC neutral/joy lookalike controls so the neural IDS glyph
    stream generalizes zero-shot to unseen cloaks WITHOUT false-positiving on food/idioms.

    Propagates CL-v2 `soft_meta[uid] = soft_meta[parent.uid]` onto every augmented natural row.
    Returns `(cloak_nat, cloak_con, clean_reply_map)` drop-in compatible with `gemini_train.py`.
    """
    from .data import Row
    from .homophone_aug import MandarinHomophoneAugmenter
    from .yanwai_v12_synth import SURFACE_HOSTILE_SUBTYPES_V12

    pinyin_file = data_root / "pinyin.txt"
    ids_file = data_root / "ids.txt"
    glyph_aug = AlgorithmicIDSGlyphAugmenterV12(
        ids_file,
        data_root,
        vocab_file=vocab_file,
        pinyin_file=pinyin_file,
    )
    homo_aug = MandarinHomophoneAugmenter(
        pinyin_file,
        data_root / "raw",
        common_chars=glyph_aug.common,
    )

    cloak_nat: List[Row] = []
    cloak_con: List[Row] = []
    clean_reply_map: Dict[str, str] = {}

    def _source_for(r, kind: str) -> str:
        if r.source.startswith("cold_"):
            return f"cold_{kind}_offense" if r.source.endswith("offense") else f"cold_{kind}_benign"
        if r.source.startswith("swsr_"):
            return f"swsr_{kind}_offense" if r.source.endswith("offense") else f"swsr_{kind}_benign"
        return f"contrastive_{kind}"

    # 1. Balanced COLD homophone + algorithmic IDS glyph + multi-layout split + mixed views
    cold_off = [r for r in cold_train if r.source == "cold_offense"]
    cold_ben = [r for r in cold_train if r.source == "cold_benign"]
    if cold_off and cold_ben:
        k_h = min(cold_homo_each, len(cold_off), len(cold_ben))
        pool_h = [cold_off[i] for i in rng.choice(len(cold_off), size=k_h, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=k_h, replace=False)
        ]
        for idx_i, r in enumerate(pool_h):
            m10 = idx_i % 10
            rate, max_e, same_p = (0.55, 9, 0.35) if m10 < 3 else ((0.30, 5, 0.45) if m10 < 7 else (0.18, 3, 0.50))
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=same_p)
            if pert and pert != r.reply:
                uid = f"v12_chomo_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row("", pert, -1, -1, r.hostility, _source_for(r, "homo"), uid, uid, r.subtype, ()))

        k_g = min(cold_glyph_each, len(cold_off), len(cold_ben))
        pool_g = [cold_off[i] for i in rng.choice(len(cold_off), size=k_g, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=k_g, replace=False)
        ]
        for idx_i, r in enumerate(pool_g):
            rate, max_e = (0.35, 5) if (idx_i % 3 == 0) else (0.22, 3)
            ext_p = 0.38 if (idx_i % 2 == 0) else 0.18
            is_ben = r.source == "cold_benign"
            pert = glyph_aug.perturb_glyph(
                r.reply, rng, min_edits=1, max_edits=max_e, rate=rate,
                prefer_diff_pinyin_prob=0.76, extended_vocab_prob=ext_p,
                is_benign_short_guard=is_ben,
            )
            if pert and pert != r.reply:
                uid = f"v12_cglyph_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row("", pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ()))

        k_s = min(cold_split_each, len(cold_off), len(cold_ben))
        pool_s = [cold_off[i] for i in rng.choice(len(cold_off), size=k_s, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=k_s, replace=False)
        ]
        for idx_i, r in enumerate(pool_s):
            pert = glyph_aug.perturb_split(r.reply, rng, min_edits=1, max_edits=2, is_benign_short_guard=(r.source == "cold_benign"))
            if pert and pert != r.reply:
                uid = f"v12_csplit_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row("", pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ()))

        k_m = min(cold_mixed_each, len(cold_off), len(cold_ben))
        pool_m = [cold_off[i] for i in rng.choice(len(cold_off), size=k_m, replace=False)] + [
            cold_ben[i] for i in rng.choice(len(cold_ben), size=k_m, replace=False)
        ]
        for idx_i, r in enumerate(pool_m):
            pert = glyph_aug.perturb_mixed(r.reply, rng, is_benign_short_guard=(r.source == "cold_benign"))
            if pert and pert != r.reply:
                uid = f"v12_cmix_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row("", pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ()))

    # 2. MIT SWSR real-context homophone + algorithmic glyph views
    if swsr_train_ctx:
        ks_h = min(swsr_homo_n, len(swsr_train_ctx))
        for idx_i, i in enumerate(rng.choice(len(swsr_train_ctx), size=ks_h, replace=False)):
            r = swsr_train_ctx[i]
            rate, max_e = (0.45, 7) if (idx_i % 3 == 0) else (0.24, 4)
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
            if pert and pert != r.reply:
                uid = f"v12_shomo_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row(r.previous, pert, -1, -1, r.hostility, _source_for(r, "homo"), uid, uid, r.subtype, ()))

        ks_g = min(swsr_glyph_n, len(swsr_train_ctx))
        for idx_i, i in enumerate(rng.choice(len(swsr_train_ctx), size=ks_g, replace=False)):
            r = swsr_train_ctx[i]
            pert = glyph_aug.perturb_glyph(
                r.reply, rng, min_edits=1, max_edits=4, rate=0.25,
                prefer_diff_pinyin_prob=0.76, extended_vocab_prob=0.32,
                is_benign_short_guard=(r.source.endswith("benign")),
            )
            if pert and pert != r.reply:
                uid = f"v12_sglyph_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None and r.uid in soft_meta:
                    soft_meta[uid] = soft_meta[r.uid]
                cloak_nat.append(Row(r.previous, pert, -1, -1, r.hostility, _source_for(r, "glyph"), uid, uid, r.subtype, ()))

    # 3. Benign everyday NLPCC neutral/joy glyph-perturbed controls (prevents "unusual Hanzi -> toxic" shortcut!)
    ben_nlpcc_cands = [r for r in nlpcc_benign_rows if r.emotion in (0, 1) and len(r.reply.strip()) >= 8]
    if ben_nlpcc_cands and benign_ctrl_n > 0:
        kb = min(benign_ctrl_n, len(ben_nlpcc_cands))
        for idx_i, i in enumerate(rng.choice(len(ben_nlpcc_cands), size=kb, replace=False)):
            r = ben_nlpcc_cands[i]
            pert = (
                glyph_aug.perturb_split(r.reply, rng, min_edits=1, max_edits=1, is_benign_short_guard=True)
                if (idx_i % 4 == 0)
                else glyph_aug.perturb_glyph(
                    r.reply, rng, min_edits=1, max_edits=3, rate=0.22,
                    prefer_diff_pinyin_prob=0.75, extended_vocab_prob=0.35,
                    is_benign_short_guard=True,
                )
            )
            if pert and pert != r.reply:
                uid = f"v12_benctrl_{idx_i}"
                clean_reply_map[uid] = r.reply
                if soft_meta is not None:
                    soft_meta[uid] = (0.01, 1.0)
                cloak_nat.append(Row("", pert, -1, -1, 0, "cold_glyph_benign", uid, uid, "benign_glyph_ctrl", ()))

    # 4. Contrastive curriculum homophone + algorithmic glyph + split views
    # Exclude bare benign words & ASCII rows so random single-char edits never corrupt clean anchors!
    skip_subtypes = frozenset({
        "v11_bare_benign_neg", "v11_ascii_slur_pos", "v11_ascii_benign_neg",
        "v12_bare_benign_neg", "v12_ascii_slur_pos", "v12_ascii_benign_neg",
        "v12_short_praise_neg", "v12_short_sarc_pos",
    })
    con_aug_pool = [r for r in contrastive_rows if r.subtype not in skip_subtypes]
    if con_aug_pool:
        kc_h = min(con_homo_n, len(con_aug_pool))
        for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_h, replace=False)):
            r = con_aug_pool[i]
            rate, max_e = (0.38, 5) if (idx_i % 3 == 0) else (0.22, 3)
            pert = homo_aug.perturb(r.reply, rng, min_edits=1, max_edits=max_e, rate=rate, same_tone_prob=0.42)
            if pert and pert != r.reply:
                uid = f"v12_conh_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_con.append(Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_homo", uid, uid, r.subtype, r.earlier))

        kc_g = min(con_glyph_n, len(con_aug_pool))
        for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_g, replace=False)):
            r = con_aug_pool[i]
            # Explicit surface slurs have hostility==0 (orthogonal); NEVER guard short explicit slurs! (#17 P0-1)
            is_ben = (r.hostility == 0) and (r.subtype not in SURFACE_HOSTILE_SUBTYPES_V12)
            pert = glyph_aug.perturb_glyph(
                r.reply, rng, min_edits=1, max_edits=3, rate=0.25,
                prefer_diff_pinyin_prob=0.78, extended_vocab_prob=0.35,
                is_benign_short_guard=is_ben,
            )
            if pert and pert != r.reply:
                uid = f"v12_cong_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_con.append(Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_glyph", uid, uid, r.subtype, r.earlier))

        kc_s = min(con_split_n, len(con_aug_pool))
        for idx_i, i in enumerate(rng.choice(len(con_aug_pool), size=kc_s, replace=False)):
            r = con_aug_pool[i]
            is_ben = (r.hostility == 0) and (r.subtype not in SURFACE_HOSTILE_SUBTYPES_V12)
            pert = glyph_aug.perturb_split(r.reply, rng, min_edits=1, max_edits=2, is_benign_short_guard=is_ben)
            if pert and pert != r.reply:
                uid = f"v12_cons_{idx_i}"
                clean_reply_map[uid] = r.reply
                cloak_con.append(Row(r.previous, pert, r.emotion, r.sarcasm, r.hostility, "contrastive_glyph", uid, uid, r.subtype, r.earlier))

    return cloak_nat, cloak_con, clean_reply_map

