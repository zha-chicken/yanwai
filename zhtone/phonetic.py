"""Native Mandarin Chinese phonetic (Pinyin initial + final + tone) vocabulary lookup.

Uses MIT-licensed `mozillazg/pinyin-data` (`data/pinyin.txt`) to map every Hanzi token
in a BERT tokenizer vocabulary to deterministic (initial_id, final_id, tone_id) indices.
Stored as model buffers in `model.safetensors`, so inference has ZERO external runtime
dependencies and O(1) GPU tensor lookup cost.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# 0 = non-Hanzi / padding, 1 = zero-initial (a/e/o/er...), 2..24 = standard Mandarin initials
INITIALS = [
    "<NONE>",
    "<ZERO>",
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "zh", "ch", "sh", "r",
    "z", "c", "s",
    "y", "w",
]
INITIAL_TO_ID = {s: i for i, s in enumerate(INITIALS)}
NUM_INITIALS = len(INITIALS)

# 0 = non-Hanzi / padding, 1.. = canonical Mandarin finals
FINALS = [
    "<NONE>",
    "a", "o", "e", "i", "u", "v", "er",
    "ai", "ei", "ao", "ou",
    "an", "en", "ang", "eng", "ong",
    "ia", "ie", "iao", "iu", "ian", "in", "iang", "ing", "iong",
    "ua", "uo", "uai", "ui", "uan", "un", "uang", "ueng",
    "ve", "van", "vn",
    "<OTHER>",
]
FINAL_TO_ID = {s: i for i, s in enumerate(FINALS)}
NUM_FINALS = len(FINALS)

# 0 = non-Hanzi / padding, 1..4 = tones 1..4, 5 = neutral tone
NUM_TONES = 6

_TONED_VOWELS: Dict[str, Tuple[str, int]] = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("v", 1), "ǘ": ("v", 2), "ǚ": ("v", 3), "ǜ": ("v", 4),
    "ü": ("v", 5),
    "ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4),
    "ḿ": ("m", 2),
}


def parse_pinyin_syllable(raw_py: str) -> Tuple[int, int, int]:
    """Decompose a toned Mandarin pinyin syllable into (initial_id, final_id, tone_id)."""
    raw_py = raw_py.strip().lower()
    if not raw_py:
        return 0, 0, 0

    tone = 5
    chars = []
    for ch in raw_py:
        if ch in _TONED_VOWELS:
            base, t = _TONED_VOWELS[ch]
            chars.append(base)
            if t != 5:
                tone = t
        elif "a" <= ch <= "z":
            chars.append(ch)
    syl = "".join(chars)
    if not syl:
        return 0, 0, 0

    # Split initial (check 2-char zh/ch/sh first)
    if syl.startswith(("zh", "ch", "sh")):
        init_s = syl[:2]
        fin_s = syl[2:]
    elif syl[0] in INITIAL_TO_ID:
        init_s = syl[0]
        fin_s = syl[1:]
    else:
        init_s = "<ZERO>"
        fin_s = syl

    # Canonicalize orthographic Pinyin variants to shared phonological finals
    if init_s in ("j", "q", "x") and fin_s.startswith("u"):
        fin_s = "v" + fin_s[1:]
    elif init_s == "y":
        if fin_s == "i":
            fin_s = "i"
        elif fin_s.startswith("u"):
            fin_s = "v" + fin_s[1:]
        elif fin_s in ("in", "ing"):
            pass
        elif not fin_s.startswith("i"):
            fin_s = "i" + fin_s
    elif init_s == "w":
        if fin_s == "u":
            fin_s = "u"
        elif not fin_s.startswith("u"):
            fin_s = "u" + fin_s

    # Map rare orthographic forms
    fin_alias = {
        "iou": "iu",
        "uei": "ui",
        "uen": "un",
        "io": "uo",
        "hm": "en",
        "hng": "eng",
        "ng": "eng",
        "n": "en",
        "m": "en",
        "r": "er",
    }
    fin_s = fin_alias.get(fin_s, fin_s)

    init_id = INITIAL_TO_ID.get(init_s, INITIAL_TO_ID["<ZERO>"])
    fin_id = FINAL_TO_ID.get(fin_s, FINAL_TO_ID["<OTHER>"])
    return init_id, fin_id, tone


def load_char_phonetics(pinyin_file: Path) -> Dict[str, Tuple[int, int, int]]:
    """Load Unicode Hanzi -> (initial_id, final_id, tone_id) map from `data/pinyin.txt`."""
    mapping: Dict[str, Tuple[int, int, int]] = {}
    if not pinyin_file.exists():
        return mapping
    line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
    for line in pinyin_file.read_text(encoding="utf-8").splitlines():
        m = line_re.match(line.strip())
        if not m:
            continue
        cp = int(m.group(1), 16)
        ch = chr(cp)
        pys = [p.strip() for p in m.group(2).split(",") if p.strip()]
        if not pys:
            continue
        mapping[ch] = parse_pinyin_syllable(pys[0])
    return mapping


def build_vocab_phonetic_tables(tok, pinyin_file: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build [vocab_size] int64 arrays (init_ids, final_ids, tone_ids) aligned with tokenizer IDs."""
    vocab_size = len(tok)
    init_ids = np.zeros(vocab_size, dtype=np.int64)
    final_ids = np.zeros(vocab_size, dtype=np.int64)
    tone_ids = np.zeros(vocab_size, dtype=np.int64)

    char_map = load_char_phonetics(pinyin_file)
    if not char_map:
        return init_ids, final_ids, tone_ids

    vocab = tok.get_vocab()
    for token_str, tid in vocab.items():
        if tid < 0 or tid >= vocab_size:
            continue
        s = token_str[2:] if token_str.startswith("##") else token_str
        if len(s) == 1 and s in char_map:
            i_id, f_id, t_id = char_map[s]
            init_ids[tid] = i_id
            final_ids[tid] = f_id
            tone_ids[tid] = t_id
    return init_ids, final_ids, tone_ids


def build_gpu_homophone_table(
    tok,
    pinyin_file: Path,
    raw_root: Path,
    max_cands: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build [vocab_size, max_cands] int64 table of common-Hanzi same-(initial, final) token IDs.

    Uses strictly train-only common character frequencies (`MandarinHomophoneAugmenter`) and
    MIT `data/pinyin.txt`. Enables O(1) GPU-native paired clean<->homophone consistency training
    across all training corpora with zero CPU re-tokenization and zero runtime dependency.
    """
    from .homophone_aug import STOP_CHARS, MandarinHomophoneAugmenter

    vocab_size = len(tok)
    cand_table = np.zeros((vocab_size, max_cands), dtype=np.int64)
    cand_count = np.zeros(vocab_size, dtype=np.int64)

    aug = MandarinHomophoneAugmenter(pinyin_file, raw_root)
    vocab = tok.get_vocab()

    # Map common chars to single-char BERT token IDs
    char_to_tid = {}
    for ch in aug.char_to_plain:
        tid = vocab.get(ch)
        if tid is not None and 0 <= tid < vocab_size:
            char_to_tid[ch] = tid

    for ch, tid in char_to_tid.items():
        if ch in STOP_CHARS:
            continue
        plain = aug.char_to_plain[ch]
        toned = aug.char_to_toned.get(ch, "")
        # Prioritize balanced mix of same-tone & cross-tone common homophones
        same_t = [char_to_tid[c] for c in aug.toned_groups.get(toned, []) if c != ch and c in char_to_tid]
        diff_t = [char_to_tid[c] for c in aug.plain_groups.get(plain, []) if c != ch and c in char_to_tid and char_to_tid[c] not in same_t]
        cands = (same_t[: max_cands // 2] + diff_t)[:max_cands]
        if not cands:
            continue
        cand_table[tid, : len(cands)] = cands
        cand_count[tid] = len(cands)

    return cand_table, cand_count
