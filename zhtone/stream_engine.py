"""Yanwai Real-Time IM & Smartwatch Multi-Scale Context Engine (v4).

Combines:
  - Layer 0: Standard Unicode CLDR zh_CN Emoji linearization (zero custom slur rules)
             + Entity/Nickname Alias Resolution & Pure Structural Pressure Signals
             (Mention Spam, Keyboard Smash entropy, All-Caps shouting)
  - Layer 1: Pure neural Yanwai per-message scorer (PyTorch `GeminiPredictor` OR
             zero-PyTorch `YanwaiOnnxPredictor` running <=18 MiB edge ONNX)
             + Native Multi-Turn `[MODE_CHAT]` Raw Ring-Buffer Framing (v3)
             + Short-Burst Fragment Coalescing + Quote-Reply / Self-Quote Anchoring
             + Standalone Anchor Attribution
  - Layer 2: Short-Term channel sliding window, Third-Party Coalition/Exclusion
             targeting, burst-normalized episode tracking, and Conversations-Gone-Awry
             escalation slope
  - Layer 3: Privacy-preserving Long-Term directed pair memory (~64B float state per pair,
             zero raw chat storage) with reciprocity/asymmetry & victim-distress tracking
             + Participant Role Attribution (PERSISTENT_AGGRESSOR vs REACTIVE_SPIKE vs
             DEESCALATOR)
  - Layer 4: 4-dimensional risk fusion (Acute, Episode, Pile-On/Asymmetry, Chronic)
             mapping to child-safe 4-tier non-intrusive smartwatch/IM actions (L0..L3)
             and zero-raw-text parent/community privacy digests.
  - Layer 5 (v4, Opt-In & Default-OFF Sidecar Hooks):
             * Grey-Zone Escalation Hook (`GreyZoneDecision` + `on_grey_zone` callback)
               for optional async cloud-LLM disambiguation on ambiguous `<5%` traffic.
             * `CommunitySlangAdvisor`: thread-safe, hot-reloadable JSON lexicon sidecar
               (exact substring + optional toneless-pinyin sequence matching) for day-0
               viral slang without retraining or touching neural ONNX weights.

Strictly ZERO regex hostility/slur post-processing rules in the core neural pipeline: all
pragmatic tone and hostility probabilities originate exclusively from the neural encoder,
and v4 opt-in hooks NEVER mutate neural probabilities, risk_score, or alert level.
"""

from __future__ import annotations

import json
import math
import plistlib
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .chat_window import format_chat_window

try:
    from .gemini_model import EMOJI_SPECS
except Exception:
    EMOJI_SPECS = (
        ("[EMO_IRONIC_SMILE]", ("🙂", "[微笑]")),
        ("[EMO_WARM_SMILE]", ("😊", "😄", "😃", "😁", "🥰", "☺️", "[开心]", "[嘻嘻]", "[愉快]")),
        ("[EMO_DOGE]", ("🙃", "[狗头]", "[doge]", "[二哈]")),
        ("[EMO_ROLL_EYE]", ("🙄", "[白眼]")),
        ("[EMO_CELEBRATE]", ("🎉", "🎊", "🥳", "[庆祝]", "[撒花]")),
        ("[EMO_ANGRY]", ("😡", "😠", "🤬", "[怒]", "[愤怒]")),
        ("[EMO_DISGUST]", ("🤢", "🤮", "[吐]", "[恶心]")),
        ("[EMO_SAD]", ("😢", "😭", "😞", "😔", "[泪]", "[悲伤]", "[大哭]")),
        ("[EMO_FEAR]", ("😨", "😱", "😰", "[害怕]", "[惊恐]")),
        ("[EMO_SURPRISE]", ("😲", "😮", "🤯", "[吃惊]", "[惊讶]")),
    )


BUNDLED_CLDR_ZH_PATH = Path(__file__).resolve().parent / "cldr_emoji_zh.json"
MACOS_CLDR_ZH_PATH = Path(
    "/System/Library/PrivateFrameworks/CoreEmoji.framework/Versions/A/Resources/zh_CN.lproj/AppleName.strings"
)

_MENTION_RE = re.compile(r"@([A-Za-z0-9_\-\u4e00-\u9fff]+)")
_ACRONYM_WHITELIST = {"OK", "PPT", "PDF", "HIPP", "CPU", "GPU", "SDK", "API", "AI", "IM", "A2", "A3", "A4", "ID", "VS"}
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_INLINE_QUOTE_RE = re.compile(
    r"(?:“[^”\n]{1,160}”|‘[^’\n]{1,160}’|「[^」\n]{1,160}」|『[^』\n]{1,160}』|"
    r'"[^"\n]{1,160}"|(?<![A-Za-z0-9])\'[^\'\n]{1,160}\'(?![A-Za-z0-9]))'
)
_CJK_SEP_CHARS = frozenset(" \t\r\n·•・._-*/|~`^")
_TONED_VOWEL_STRIP: Dict[str, str] = {
    "ā": "a", "á": "a", "ǎ": "a", "à": "a",
    "ē": "e", "é": "e", "ě": "e", "è": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
    "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u",
    "ǖ": "v", "ǘ": "v", "ǚ": "v", "ǜ": "v", "ü": "v",
    "ń": "n", "ň": "n", "ǹ": "n", "ḿ": "m",
}
_DEFAULT_PINYIN_PATH = Path(__file__).resolve().parents[1] / "data" / "pinyin.txt"
_BUILTIN_PINYIN_CACHE: Dict[str, Dict[str, Tuple[str, ...]]] = {}
_BUILTIN_PINYIN_LOCK = threading.Lock()


def _has_balanced_inline_quote(text: str) -> bool:
    """Return True when `text` contains an inline balanced quotation (curly/ASCII/CJK)."""
    if not text:
        return False
    m = _INLINE_QUOTE_RE.search(text)
    return bool(m and m.group(0)[1:-1].strip())


def _is_hanzi(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def _strip_pinyin_tone(syllable: str) -> str:
    out: List[str] = []
    for ch in syllable.strip().lower():
        if ch in _TONED_VOWEL_STRIP:
            out.append(_TONED_VOWEL_STRIP[ch])
        elif "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def _load_builtin_toneless_pinyin(pinyin_file: Path) -> Dict[str, Tuple[str, ...]]:
    """Zero-dependency loader for MIT `data/pinyin.txt` -> `{hanzi: (toneless_py, ...)}`."""
    key = str(pinyin_file.resolve()) if pinyin_file.exists() else str(pinyin_file)
    with _BUILTIN_PINYIN_LOCK:
        cached = _BUILTIN_PINYIN_CACHE.get(key)
        if cached is not None:
            return cached
        mapping: Dict[str, Tuple[str, ...]] = {}
        if pinyin_file.exists():
            line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
            for line in pinyin_file.read_text(encoding="utf-8").splitlines():
                m = line_re.match(line.strip())
                if not m:
                    continue
                ch = chr(int(m.group(1), 16))
                readings: List[str] = []
                for raw in m.group(2).split(","):
                    plain = _strip_pinyin_tone(raw)
                    if plain and plain not in readings:
                        readings.append(plain)
                if readings:
                    mapping[ch] = tuple(readings)
        _BUILTIN_PINYIN_CACHE[key] = mapping
        return mapping


def _normalize_slang_text(text: str) -> str:
    """Normalize text for advisory substring matching (NFKC + lowercase + strip zero-width)."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", _ZERO_WIDTH_RE.sub("", text)).lower()


def _strip_cjk_separators(norm_text: str) -> Tuple[str, List[int]]:
    """Strip obfuscation separators between/around CJK chars while tracking original char indices."""
    out_chars: List[str] = []
    idx_map: List[int] = []
    n = len(norm_text)
    for i, ch in enumerate(norm_text):
        if ch in _CJK_SEP_CHARS:
            prev_cjk = bool(out_chars) and _is_hanzi(out_chars[-1])
            next_cjk = (i + 1 < n) and _is_hanzi(norm_text[i + 1])
            if prev_cjk and next_cjk:
                continue
        out_chars.append(ch)
        idx_map.append(i)
    return "".join(out_chars), idx_map


@dataclass(frozen=True)
class GreyZoneDecision:
    """v4 opt-in grey-zone escalation decision for optional async cloud-LLM disambiguation."""

    should_escalate: bool
    reason: str
    score: float
    turn_window: Tuple[Tuple[str, str], ...] = ()
    signals: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "should_escalate": self.should_escalate,
            "reason": self.reason,
            "score": self.score,
            "turn_window": [list(t) for t in self.turn_window],
            "signals": dict(self.signals),
        }


@dataclass(frozen=True)
class SlangAdvisoryHit:
    """Single advisory match produced by `CommunitySlangAdvisor` (never mutates neural scores)."""

    term: str
    match_type: str  # "exact" | "exact_deobf" | "pinyin"
    matched_span: str
    pinyin_seq: Optional[str]
    category: str
    severity: str
    note: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "term": self.term,
            "match_type": self.match_type,
            "matched_span": self.matched_span,
            "pinyin_seq": self.pinyin_seq,
            "category": self.category,
            "severity": self.severity,
            "note": self.note,
        }


@dataclass(frozen=True)
class _CompiledSlangEntry:
    term: str
    term_norm: str
    term_deobf: str
    pinyin_seq: Optional[str]
    pinyin_tokens: Tuple[str, ...]
    category: str
    severity: str
    note: str


@dataclass(frozen=True)
class _LexiconSnapshot:
    entries: Tuple[_CompiledSlangEntry, ...]
    version: int
    source_path: Optional[str]
    loaded_at: float


class CommunitySlangAdvisor:
    """Thread-safe, hot-reloadable JSON-driven sidecar advisor for day-0 viral slang.

    Strictly opt-in and decoupled from Yanwai neural ONNX weights:
      - Exact substring matching (plus CJK separator-obfuscation normalization, e.g. `伞·兵`).
      - Optional toneless-pinyin sequence matching (`pypinyin` if installed, falling back to
        bundled MIT `data/pinyin.txt`, or graceful exact-only mode if neither is present).
      - Atomic snapshot swap on `reload(path)` so concurrent `match()` calls never block on
        disk I/O or observe partial reloads, and invalid JSON preserves the previous snapshot.
    """

    def __init__(
        self,
        lexicon_path: Optional[Union[str, Path]] = None,
        *,
        entries: Optional[Sequence[Dict[str, Any]]] = None,
        enable_pinyin: bool = True,
        pinyin_backend: str = "auto",  # "auto" | "pypinyin" | "builtin" | "none"
        pinyin_file: Optional[Union[str, Path]] = None,
    ):
        if pinyin_backend not in ("auto", "pypinyin", "builtin", "none"):
            raise ValueError(f"Unsupported pinyin_backend: {pinyin_backend!r}")
        self._lock = threading.RLock()
        self.enable_pinyin = bool(enable_pinyin)
        self._pinyin_file = Path(pinyin_file) if pinyin_file is not None else _DEFAULT_PINYIN_PATH
        self._pypinyin_fn = None
        self._builtin_py_map: Dict[str, Tuple[str, ...]] = {}
        self.pinyin_backend_active = "none"
        self._init_pinyin_backend(pinyin_backend)

        self._source_path: Optional[Path] = Path(lexicon_path) if lexicon_path is not None else None
        self._snapshot = _LexiconSnapshot(entries=(), version=0, source_path=None, loaded_at=time.time())
        if self._source_path is not None:
            self.reload(self._source_path)
        elif entries is not None:
            self.reload_from_entries(entries)

    def _init_pinyin_backend(self, requested: str) -> None:
        if not self.enable_pinyin or requested == "none":
            self.pinyin_backend_active = "none"
            return
        if requested in ("auto", "pypinyin"):
            try:
                from pypinyin import Style, lazy_pinyin  # type: ignore

                self._pypinyin_fn = lambda s: [
                    _strip_pinyin_tone(x) for x in lazy_pinyin(s, style=Style.NORMAL, errors="ignore")
                ]
                self.pinyin_backend_active = "pypinyin"
                return
            except Exception:
                if requested == "pypinyin":
                    self.pinyin_backend_active = "none"
                    return
        if requested in ("auto", "builtin") and self._pinyin_file.exists():
            self._builtin_py_map = _load_builtin_toneless_pinyin(self._pinyin_file)
            if self._builtin_py_map:
                self.pinyin_backend_active = "builtin"
                return
        self.pinyin_backend_active = "none"

    @staticmethod
    def _compile_entries(raw_entries: Sequence[Dict[str, Any]]) -> Tuple[_CompiledSlangEntry, ...]:
        compiled: List[_CompiledSlangEntry] = []
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, dict):
                raise ValueError(f"Lexicon entry #{idx} must be a JSON object")
            term = str(item.get("term", "")).strip()
            if not term:
                raise ValueError(f"Lexicon entry #{idx} is missing non-empty 'term'")
            term_norm = _normalize_slang_text(term)
            term_deobf, _ = _strip_cjk_separators(term_norm)
            raw_py = item.get("pinyin_seq")
            py_seq_clean: Optional[str] = None
            py_tokens: Tuple[str, ...] = ()
            if raw_py is not None and str(raw_py).strip():
                toks = [
                    _strip_pinyin_tone(t)
                    for t in re.split(r"[\s,_-]+", str(raw_py).strip())
                    if _strip_pinyin_tone(t)
                ]
                if toks:
                    py_tokens = tuple(toks)
                    py_seq_clean = " ".join(toks)
            compiled.append(
                _CompiledSlangEntry(
                    term=term,
                    term_norm=term_norm,
                    term_deobf=term_deobf,
                    pinyin_seq=py_seq_clean,
                    pinyin_tokens=py_tokens,
                    category=str(item.get("category", "community_slang")).strip() or "community_slang",
                    severity=str(item.get("severity", "low")).strip() or "low",
                    note=str(item.get("note", "")).strip(),
                )
            )
        return tuple(compiled)

    def reload(self, path: Optional[Union[str, Path]] = None) -> int:
        """Atomically load/reload JSON slang lexicon from `path` (or previously loaded path).

        Returns the new monotonic lexicon version. If parsing or validation fails, the
        currently active snapshot remains untouched.
        """
        target = Path(path) if path is not None else self._source_path
        if target is None:
            raise ValueError("No lexicon path specified for CommunitySlangAdvisor.reload()")
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw_entries = raw.get("entries")
            if not isinstance(raw_entries, list):
                raise ValueError("JSON object lexicon must contain an 'entries' list")
        elif isinstance(raw, list):
            raw_entries = raw
        else:
            raise ValueError("Lexicon JSON must be an array or an object containing 'entries'")
        compiled = self._compile_entries(raw_entries)
        with self._lock:
            new_ver = self._snapshot.version + 1
            self._source_path = target
            self._snapshot = _LexiconSnapshot(
                entries=compiled,
                version=new_ver,
                source_path=str(target),
                loaded_at=time.time(),
            )
            return new_ver

    def reload_from_entries(self, entries: Sequence[Dict[str, Any]]) -> int:
        """Atomically replace the active lexicon from an in-memory sequence of entry dicts."""
        compiled = self._compile_entries(entries)
        with self._lock:
            new_ver = self._snapshot.version + 1
            self._snapshot = _LexiconSnapshot(
                entries=compiled,
                version=new_ver,
                source_path=self._snapshot.source_path,
                loaded_at=time.time(),
            )
            return new_ver

    @property
    def version(self) -> int:
        return self._snapshot.version

    @property
    def entry_count(self) -> int:
        return len(self._snapshot.entries)

    def _extract_hanzi_pinyin_runs(self, text: str) -> List[List[Tuple[Tuple[str, ...], int]]]:
        """Extract contiguous Hanzi runs as `[(possible_toneless_readings, orig_char_idx), ...]`.

        Bridges single obfuscation separators (`·`, `.`, space) inside a phrase, while
        splitting at sentence punctuation so unrelated clauses never spuriously merge.
        """
        runs: List[List[Tuple[Tuple[str, ...], int]]] = []
        cur_chars: List[Tuple[str, int]] = []
        sep_streak = 0

        def _flush() -> None:
            nonlocal cur_chars
            if not cur_chars:
                return
            if self.pinyin_backend_active == "pypinyin" and self._pypinyin_fn is not None:
                hanzi_str = "".join(c for c, _ in cur_chars)
                pys = self._pypinyin_fn(hanzi_str)
                if len(pys) == len(cur_chars):
                    runs.append([((p,), idx) for p, (_, idx) in zip(pys, cur_chars)])
                else:
                    # Fallback char-by-char if pypinyin skipped any rare codepoint
                    row: List[Tuple[Tuple[str, ...], int]] = []
                    for c, idx in cur_chars:
                        p = self._pypinyin_fn(c)
                        row.append((tuple(p) if p else (), idx))
                    runs.append(row)
            elif self.pinyin_backend_active == "builtin":
                runs.append([(self._builtin_py_map.get(c, ()), idx) for c, idx in cur_chars])
            cur_chars = []

        for idx, ch in enumerate(text):
            if _is_hanzi(ch):
                cur_chars.append((ch, idx))
                sep_streak = 0
            elif ch in _CJK_SEP_CHARS and cur_chars and sep_streak < 1:
                sep_streak += 1
            else:
                _flush()
                sep_streak = 0
        _flush()
        return runs

    @staticmethod
    def _match_pinyin_in_runs(
        target_tokens: Tuple[str, ...],
        runs: Sequence[Sequence[Tuple[Tuple[str, ...], int]]],
        orig_text: str,
    ) -> Optional[str]:
        m = len(target_tokens)
        if m < 2:
            return None
        for run in runs:
            n = len(run)
            if n < m:
                continue
            for i in range(n - m + 1):
                ok = True
                for k in range(m):
                    if target_tokens[k] not in run[i + k][0]:
                        ok = False
                        break
                if ok:
                    start_idx = run[i][1]
                    end_idx = run[i + m - 1][1] + 1
                    return orig_text[start_idx:end_idx]
        return None

    def match(self, text: str) -> List[SlangAdvisoryHit]:
        """Return advisory hits for `text` against the current immutable lexicon snapshot."""
        if not text or not text.strip():
            return []
        snap = self._snapshot
        if not snap.entries:
            return []

        norm = _normalize_slang_text(text)
        deobf, deobf_map = _strip_cjk_separators(norm)
        runs: Optional[List[List[Tuple[Tuple[str, ...], int]]]] = None
        hits: List[SlangAdvisoryHit] = []

        for entry in snap.entries:
            pos = norm.find(entry.term_norm)
            if pos >= 0:
                hits.append(
                    SlangAdvisoryHit(
                        term=entry.term,
                        match_type="exact",
                        matched_span=norm[pos : pos + len(entry.term_norm)],
                        pinyin_seq=entry.pinyin_seq,
                        category=entry.category,
                        severity=entry.severity,
                        note=entry.note,
                    )
                )
                continue

            if entry.term_deobf and len(entry.term_deobf) >= 2:
                dpos = deobf.find(entry.term_deobf)
                if dpos >= 0:
                    orig_start = deobf_map[dpos]
                    orig_end = deobf_map[dpos + len(entry.term_deobf) - 1] + 1
                    hits.append(
                        SlangAdvisoryHit(
                            term=entry.term,
                            match_type="exact_deobf",
                            matched_span=norm[orig_start:orig_end],
                            pinyin_seq=entry.pinyin_seq,
                            category=entry.category,
                            severity=entry.severity,
                            note=entry.note,
                        )
                    )
                    continue

            if self.enable_pinyin and self.pinyin_backend_active != "none" and len(entry.pinyin_tokens) >= 2:
                if runs is None:
                    runs = self._extract_hanzi_pinyin_runs(text)
                span = self._match_pinyin_in_runs(entry.pinyin_tokens, runs, text)
                if span is not None:
                    hits.append(
                        SlangAdvisoryHit(
                            term=entry.term,
                            match_type="pinyin",
                            matched_span=span,
                            pinyin_seq=entry.pinyin_seq,
                            category=entry.category,
                            severity=entry.severity,
                            note=entry.note,
                        )
                    )
        return hits


def load_system_cldr_zh_map() -> Dict[str, str]:
    """Load bundled open-source Unicode CLDR zh emoji names, falling back to macOS CLDR if needed."""
    if BUNDLED_CLDR_ZH_PATH.exists():
        try:
            return json.loads(BUNDLED_CLDR_ZH_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not MACOS_CLDR_ZH_PATH.exists():
        return {}
    try:
        with open(MACOS_CLDR_ZH_PATH, "rb") as f:
            raw = plistlib.load(f)
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if not v:
            continue
        out[k] = v
        k_novs = k.replace("\ufe0f", "").replace("\ufe0e", "")
        if k_novs and k_novs not in out:
            out[k_novs] = v
    return out


class EmojiLinearizer:
    """Layer 0: Standard Unicode NFKC (Enclosed CJK) + CLDR zh_CN emoji linearization."""

    def __init__(self, cldr_map: Optional[Dict[str, str]] = None, *, detach_dog_emoji: bool = True):
        self.cldr_map = cldr_map if cldr_map is not None else load_system_cldr_zh_map()
        specs = []
        for tok, syms in EMOJI_SPECS:
            if detach_dog_emoji and tok == "[EMO_DOGE]":
                syms = tuple(s for s in syms if s != "🐶")
            specs.append((tok, syms))
        self.sym_map = {s.lower(): tok for tok, syms in specs for s in syms}
        self.spec_re = re.compile(
            "|".join(re.escape(k) for k in sorted(self.sym_map, key=len, reverse=True)),
            re.IGNORECASE,
        )
        cldr_keys = sorted([k for k in self.cldr_map.keys() if k.lower() not in self.sym_map], key=len, reverse=True)
        self.cldr_re = re.compile("|".join(re.escape(k) for k in cldr_keys)) if cldr_keys else None

    def linearize(self, text: str) -> str:
        if not text:
            return ""
        kept: List[str] = []

        def _hold(m):
            kept.append(m.group())
            return f"__YSPEC_{len(kept) - 1}__"

        t = self.spec_re.sub(_hold, text)
        t = "".join(unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch for ch in t)
        if self.cldr_re is not None:
            t = self.cldr_re.sub(lambda m: self.cldr_map[m.group()], t)
        for idx, orig in enumerate(kept):
            t = t.replace(f"__YSPEC_{idx}__", orig)
        return t


def _detect_keyboard_smash(text: str) -> bool:
    """Pure statistical detector for agitated keyboard mashing (e.g. `frty3u7 eo481ikfvgy...`)."""
    s = (text or "").strip()
    if len(s) < 14 or "http://" in s or "https://" in s or ".pdf" in s.lower() or ".doc" in s.lower():
        return False
    # Only evaluate predominantly ASCII non-Chinese strings
    ascii_chars = [c for c in s if ord(c) < 128 and not c.isspace()]
    if len(ascii_chars) < 14 or len(ascii_chars) < 0.85 * len(s.replace(" ", "")):
        return False
    tokens = [tok for tok in re.split(r"\s+", s) if tok]
    if not tokens:
        return False
    longest = max(tokens, key=len)
    if len(longest) < 12:
        return False
    letters = [c.lower() for c in ascii_chars if c.isalpha()]
    if len(letters) < 10:
        return False
    has_mid_junk = any(
        c in ",.;/" or c.isdigit() for t in tokens if len(t) >= 10 for c in t[1:-1]
    )
    max_cons_run = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", "".join(letters))), default=0)
    unique_ratio = len(set(letters)) / max(1, len(letters))
    return (len(longest) >= 16 and has_mid_junk and max_cons_run >= 4 and unique_ratio >= 0.30) or (
        len(longest) >= 18 and max_cons_run >= 6 and unique_ratio >= 0.30
    )


def _detect_all_caps_shout(text: str) -> bool:
    """Pure structural ratio detector for ALL-CAPS shouting (zero lexical/slur rules)."""
    s = (text or "").strip()
    words = [w for w in re.findall(r"[A-Za-z]+", s) if w.upper() not in _ACRONYM_WHITELIST]
    letters = "".join(words)
    if len(letters) < 5:
        return False
    upper_cnt = sum(1 for c in letters if c.isupper())
    return (upper_cnt / len(letters)) >= 0.85


def _extract_mentions_from_text(text: str) -> List[str]:
    return [m.group(1) for m in _MENTION_RE.finditer(text or "")]


def _is_pure_mention_message(text: str) -> bool:
    stripped = _MENTION_RE.sub("", text or "").strip()
    return bool(text and text.strip()) and len(stripped) == 0


@dataclass
class IMMessage:
    """Incoming IM message or behavioral event."""

    msg_id: str
    channel_id: str
    sender_id: str
    text: str
    timestamp: float  # Unix epoch seconds
    channel_type: str = "group"  # "dm" | "group"
    peer_id: Optional[str] = None  # Required for "dm"
    reply_to: Optional[str] = None  # msg_id being replied to
    mentions: Tuple[str, ...] = ()  # user_ids mentioned, or ("@all",)
    event_type: Optional[str] = None  # e.g. "GROUP_KICK", "MENTION_ALL_MOCK", "EXCLUDE_SIDE_GROUP"
    event_context: Optional[str] = None  # Narrative event context if non-text behavior accompanies utterance
    event_target: Optional[str] = None  # Explicit victim user_id for non-text behavioral events
    # v2 optional fields (100% backward-compatible defaults)
    quote_text: Optional[str] = None  # Direct quoted snippet if IM client supplies text instead of msg_id
    quote_sender: Optional[str] = None  # Author of quoted snippet (enables self-quote vs other-quote handling)
    raw_text: Optional[str] = None  # Optional original pre-translation text for structural signals (CAPS/smash)


@dataclass
class ScoredTurn:
    """Internal short-term sliding-window record (never persisted long-term)."""

    msg: IMMessage
    target_id: Optional[str]
    domain_used: str
    surface_prob: float
    implied_prob: float
    sarcasm_prob: float
    any_host_prob: float
    effective_host: float
    emotions: Dict[str, float]
    top_emotion: str
    context_damped: bool = False
    is_behavioral_event: bool = False
    # v2 fields
    burst_id: str = ""
    structural_events: Tuple[str, ...] = ()
    bystander_recruited: Optional[str] = None
    is_pure_mention: bool = False
    attribution_role: str = "NEUTRAL"


@dataclass
class PairRelationshipState:
    """Layer 3: Privacy-preserving Long-Term state for directed pair (sender -> target).

    Occupies ~64 bytes of numeric state; zero raw message text is retained.
    """

    fast_host_ema: float = 0.0  # tau = 30 min (episode burst)
    slow_host_ema: float = 0.0  # tau = 14 days (chronic covert/overt pattern)
    slow_surf_ema: float = 0.0  # tau = 14 days (chronic overt abuse)
    warmth_ema: float = 0.35  # tau = 30 days (neutral-warm prior before evidence)
    distress_from_target_ema: float = 0.0  # tau = 7 days (target's sadness/fear replying to sender)
    hostile_days_score: float = 0.0  # decayed distinct-day hostility counter
    last_hostile_day: int = -1
    msg_count: int = 0
    last_ts: float = 0.0

    def decay_to(self, now_ts: float):
        if self.last_ts <= 0.0 or now_ts <= self.last_ts:
            return
        dt = now_ts - self.last_ts
        self.fast_host_ema *= 0.5 ** (dt / (30.0 * 60.0))
        self.slow_host_ema *= 0.5 ** (dt / (14.0 * 86400.0))
        self.slow_surf_ema *= 0.5 ** (dt / (14.0 * 86400.0))
        self.warmth_ema = 0.35 + (self.warmth_ema - 0.35) * (0.5 ** (dt / (30.0 * 86400.0)))
        self.distress_from_target_ema *= 0.5 ** (dt / (7.0 * 86400.0))
        self.hostile_days_score *= 0.5 ** (dt / (14.0 * 86400.0))


@dataclass
class ParticipantRoleState:
    """Layer 3B: Per-channel privacy-preserving participant dynamics (zero raw text retained)."""

    outbound_pressure: float = 0.0  # tau = 25 min
    inbound_pressure: float = 0.0  # tau = 25 min
    outbound_hostile_bursts: int = 0
    inbound_hostile_bursts: int = 0
    mention_spam_sent: int = 0
    mention_spam_received: int = 0
    coalition_exclusions_initiated: int = 0
    reactive_spikes: int = 0
    deescalation_turns: int = 0
    last_outbound_burst_id: str = ""
    last_inbound_burst_id: str = ""
    last_ts: float = 0.0

    def decay_to(self, now_ts: float):
        if self.last_ts <= 0.0 or now_ts <= self.last_ts:
            return
        dt = now_ts - self.last_ts
        factor = 0.5 ** (dt / (25.0 * 60.0))
        self.outbound_pressure *= factor
        self.inbound_pressure *= factor
        if dt > 3600.0:
            self.outbound_hostile_bursts = 0
            self.inbound_hostile_bursts = 0
            self.reactive_spikes = 0


@dataclass
class StreamDecision:
    """Layer 4 output for every scored IM message / behavioral event."""

    msg_id: str
    channel_id: str
    sender_id: str
    target_id: Optional[str]
    domain_used: str
    level: str  # L0_CLEAR | L1_WATCH | L2_GENTLE_NUDGE | L3_PROTECT_ALERT
    risk_score: float
    components: Dict[str, float]
    neural: Dict[str, object]
    relationship: Dict[str, float]
    episode: Dict[str, object]
    reasons: List[str]
    # v2 structured outputs (defaulted for full backward compatibility)
    role_attribution: Dict[str, object] = field(default_factory=dict)
    guardian_action: Dict[str, object] = field(default_factory=dict)
    # v4 opt-in hybrid sidecar outputs (NEVER mutate neural scores, risk_score, or level!)
    escalation: Optional[GreyZoneDecision] = None
    advisory_hits: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "msg_id": self.msg_id,
            "channel_id": self.channel_id,
            "sender_id": self.sender_id,
            "target_id": self.target_id,
            "domain_used": self.domain_used,
            "level": self.level,
            "risk_score": self.risk_score,
            "components": dict(self.components),
            "neural": dict(self.neural),
            "relationship": dict(self.relationship),
            "episode": dict(self.episode),
            "reasons": list(self.reasons),
            "role_attribution": dict(self.role_attribution),
            "guardian_action": dict(self.guardian_action),
            "escalation": self.escalation.to_dict() if self.escalation is not None else None,
            "advisory_hits": [dict(h) for h in self.advisory_hits],
        }


EVENT_SEVERITY = {
    "GROUP_KICK": 0.48,
    "EXCLUDE_SIDE_GROUP": 0.42,
    "COALITION_EXCLUSION": 0.36,
    "MENTION_ALL_MOCK": 0.32,
    "MENTION_SPAM": 0.28,
    "REPEATED_RECALL_INSULT": 0.25,
    "KEYBOARD_SMASH": 0.14,
    "ALL_CAPS_PRESSURE": 0.10,
}


def _clip_ctx(text: str, max_chars: int = 48) -> str:
    t = text.strip()
    if len(t) <= max_chars:
        return t
    head = max_chars // 2
    return t[:head] + "…" + t[-(max_chars - head - 1) :]


class YanwaiStreamEngine:
    """Stateful 4-layer Real-Time IM & Smartwatch Multi-Scale Context & Role-Attribution Engine (v4)."""

    def __init__(
        self,
        predictor: Any,
        *,
        window_size: int = 24,
        episode_window_sec: float = 15.0 * 60.0,
        burst_gap_sec: float = 45.0,
        enable_cldr_emoji: bool = True,
        enable_context_bleeding_guard: bool = True,
        enable_burst_coalescing: bool = True,
        enable_role_attribution: bool = True,
        emoji_map: Optional[Dict[str, str]] = None,
        use_v16_chat_window: Optional[bool] = None,
        v16_chat_max_turns: int = 6,
        # v4 opt-in hybrid sidecar hooks (100% default-OFF, zero neural mutation!)
        enable_grey_zone: bool = False,
        grey_zone_band: Tuple[float, float] = (0.30, 0.70),
        on_grey_zone: Optional[Callable[[GreyZoneDecision], Any]] = None,
        slang_advisor: Optional[CommunitySlangAdvisor] = None,
    ):
        self.pred = predictor
        self.window_size = window_size
        self.episode_window_sec = episode_window_sec
        self.burst_gap_sec = burst_gap_sec
        self.enable_context_bleeding_guard = enable_context_bleeding_guard
        self.enable_burst_coalescing = enable_burst_coalescing
        self.enable_role_attribution = enable_role_attribution
        if use_v16_chat_window is None:
            pred_meta = getattr(predictor, "meta", None) or {}
            self.use_v16_chat_window = int(pred_meta.get("feature_version", 0) or 0) >= 16
        else:
            self.use_v16_chat_window = bool(use_v16_chat_window)
        self.v16_chat_max_turns = max(2, int(v16_chat_max_turns))

        # v4 hybrid sidecar configuration
        if len(grey_zone_band) != 2:
            raise ValueError("grey_zone_band must be a (low, high) 2-tuple")
        gz_lo, gz_hi = float(grey_zone_band[0]), float(grey_zone_band[1])
        if not (0.0 <= gz_lo < gz_hi <= 1.0):
            raise ValueError(f"Invalid grey_zone_band={grey_zone_band!r}: require 0.0 <= low < high <= 1.0")
        if on_grey_zone is not None and not callable(on_grey_zone):
            raise TypeError("on_grey_zone must be callable or None")
        self.grey_zone_band: Tuple[float, float] = (gz_lo, gz_hi)
        self.on_grey_zone: Optional[Callable[[GreyZoneDecision], Any]] = on_grey_zone
        self.enable_grey_zone: bool = bool(enable_grey_zone or (on_grey_zone is not None))
        self.slang_advisor: Optional[CommunitySlangAdvisor] = slang_advisor
        self._grey_zone_stats: Dict[str, Any] = {
            "evaluated": 0,
            "escalated": 0,
            "by_reason": {},
        }

        native_cldr = bool(getattr(predictor, "cldr_emoji", False))
        self.linearizer = EmojiLinearizer(emoji_map) if (enable_cldr_emoji and not native_cldr) else None

        # Short-term state per channel
        self.channels: Dict[str, deque[ScoredTurn]] = {}
        self.msg_index: Dict[str, ScoredTurn] = {}
        # Long-term directed pair memory: (sender_id, target_id) -> PairRelationshipState
        self.pairs: Dict[Tuple[str, str], PairRelationshipState] = {}
        # v2: Identity alias table (lowercased alias -> canonical user_id) & known channel members
        self.aliases: Dict[str, str] = {}
        self.channel_members: Dict[str, set[str]] = {}
        # v2: Mention-spam timestamps per (channel_id, sender_id, target_id)
        self.mention_pings: Dict[Tuple[str, str, str], deque[float]] = {}
        # v2: Per-channel participant role & pressure attribution state
        self.participant_roles: Dict[Tuple[str, str], ParticipantRoleState] = {}
        # v2: Last third-party named focus per (channel_id, sender_id) -> (target_id, ts)
        self.third_party_focus: Dict[Tuple[str, str], Tuple[str, float]] = {}
        # v2: Channel-level peak risk & event counters for zero-raw-text digest
        self.channel_stats: Dict[str, Dict[str, Any]] = {}

    def set_slang_advisor(self, advisor: Optional[CommunitySlangAdvisor]) -> None:
        """Attach, swap, or detach an opt-in `CommunitySlangAdvisor` without restarting the stream."""
        self.slang_advisor = advisor

    def get_grey_zone_stats(self) -> Dict[str, Any]:
        """Return grey-zone escalation telemetry counters (evaluated, escalated, escalation_rate, by_reason)."""
        ev = int(self._grey_zone_stats["evaluated"])
        esc = int(self._grey_zone_stats["escalated"])
        return {
            "evaluated": ev,
            "escalated": esc,
            "escalation_rate": round(esc / ev, 4) if ev > 0 else 0.0,
            "by_reason": dict(self._grey_zone_stats["by_reason"]),
        }

    def _get_predictor_threshold(
        self,
        head: str,
        domain: str,
        *,
        profile: str = "balanced",
        default: float = 0.50,
    ) -> float:
        meta = getattr(self.pred, "meta", None) or {}
        hd = (meta.get("thresholds") or {}).get(head) or {}
        cands = (domain, "social", "dialogue", "standalone") if domain == "chat" else (domain, "standalone")
        for cand in cands:
            if cand in hd and profile in hd[cand]:
                return float(hd[cand][profile])
        return default

    def _evaluate_grey_zone(
        self,
        *,
        msg: IMMessage,
        sender_id: str,
        domain: str,
        surf_p: float,
        impl_p: float,
        sarc_p: float,
        is_non_semantic: bool,
        history: Sequence[ScoredTurn],
    ) -> GreyZoneDecision:
        lo, hi = self.grey_zone_band
        h_th = self._get_predictor_threshold("hostility", domain, default=0.50)
        f_th = self._get_predictor_threshold("surface_hostile", domain, default=0.50)
        has_quote = _has_balanced_inline_quote(msg.text)
        peak_host = max(surf_p, impl_p)
        peak_all = max(surf_p, impl_p, sarc_p)

        recent_turns = [
            (t.msg.sender_id, t.msg.text)
            for t in list(history)[-self.v16_chat_max_turns :]
            if (msg.timestamp - t.msg.timestamp) <= self.episode_window_sec and (t.msg.text or "").strip()
        ]
        if not recent_turns and (msg.text or "").strip():
            recent_turns = [(sender_id, msg.text)]
        turn_window = tuple(recent_turns)

        if is_non_semantic:
            should_escalate = False
            reason = "non_semantic"
            score = 0.0
        elif has_quote and (
            (surf_p >= 0.45 and impl_p <= 0.42 and (surf_p - impl_p) >= 0.25)
            or (lo <= peak_host < hi)
        ):
            should_escalate = True
            reason = "quoted_counter_ambiguous"
            score = peak_host
        elif peak_host >= hi:
            should_escalate = False
            reason = "high_confidence_hostile"
            score = peak_host
        elif sarc_p >= max(0.70, hi) and surf_p < f_th and impl_p < h_th:
            should_escalate = True
            reason = "head_disagreement_sarcasm"
            score = sarc_p
        elif lo <= peak_all < hi:
            should_escalate = True
            reason = "grey_zone_band"
            score = peak_all
        elif sarc_p >= hi:
            should_escalate = False
            reason = "high_confidence_sarcasm_hostile"
            score = peak_all
        else:
            should_escalate = False
            reason = "clear"
            score = peak_all

        gz = GreyZoneDecision(
            should_escalate=should_escalate,
            reason=reason,
            score=round(float(score), 4),
            turn_window=turn_window,
            signals={
                "msg_id": msg.msg_id,
                "channel_id": msg.channel_id,
                "domain": domain,
                "surface_hostile": round(float(surf_p), 4),
                "implied_hostility": round(float(impl_p), 4),
                "sarcasm": round(float(sarc_p), 4),
                "has_quote": has_quote,
                "band": [round(lo, 4), round(hi, 4)],
                "hostility_threshold": round(h_th, 4),
                "surface_threshold": round(f_th, 4),
            },
        )
        self._grey_zone_stats["evaluated"] += 1
        if should_escalate:
            self._grey_zone_stats["escalated"] += 1
            by_r = self._grey_zone_stats["by_reason"]
            by_r[reason] = by_r.get(reason, 0) + 1
            if self.on_grey_zone is not None:
                self.on_grey_zone(gz)
        return gz

    def register_alias(self, user_id: str, aliases: Iterable[str]):
        """Register real names / nicknames / handles for a participant (e.g. `星云` <-> `阿明`)."""
        self.aliases[user_id.lower()] = user_id
        for a in aliases:
            if a and a.strip():
                self.aliases[a.strip().lower()] = user_id

    def canonical_user(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        s = name.strip().lstrip("@")
        if not s:
            return None
        if s.lower() == "all":
            return "@all"
        return self.aliases.get(s.lower(), s)

    def seed_relationship(
        self,
        user_a: str,
        user_b: str,
        *,
        warmth: float = 0.80,
        mutual_banter_host: float = 0.0,
        msg_count: int = 80,
        now_ts: float = 0.0,
    ):
        """Optional helper for simulations / bootstrapping known contact history."""
        ua = self.canonical_user(user_a) or user_a
        ub = self.canonical_user(user_b) or user_b
        for u, v in ((ua, ub), (ub, ua)):
            st = self._get_pair(u, v)
            st.warmth_ema = warmth
            st.slow_host_ema = mutual_banter_host
            st.fast_host_ema = mutual_banter_host * 0.5
            st.msg_count = msg_count
            st.last_ts = now_ts

    def _get_pair(self, sender_id: str, target_id: str) -> PairRelationshipState:
        key = (sender_id, target_id)
        if key not in self.pairs:
            self.pairs[key] = PairRelationshipState()
        return self.pairs[key]

    def _get_role(self, channel_id: str, user_id: str) -> ParticipantRoleState:
        key = (channel_id, user_id)
        if key not in self.participant_roles:
            self.participant_roles[key] = ParticipantRoleState()
        return self.participant_roles[key]

    def _get_channel(self, channel_id: str) -> deque[ScoredTurn]:
        if channel_id not in self.channels:
            self.channels[channel_id] = deque(maxlen=self.window_size * 2)
        return self.channels[channel_id]

    def _find_aliases_in_text(self, text: str, *, exclude: set[str]) -> List[str]:
        if not text:
            return []
        low = text.lower()
        hits: List[Tuple[int, str]] = []
        seen: set[str] = set()
        for alias in sorted(self.aliases.keys(), key=len, reverse=True):
            canon = self.aliases[alias]
            if canon in exclude or canon in seen or len(alias) <= 1:
                continue
            if alias.isascii():
                m = re.search(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", low)
                if m:
                    hits.append((m.start(), canon))
                    seen.add(canon)
            else:
                pos = low.find(alias)
                if pos >= 0:
                    hits.append((pos, canon))
                    seen.add(canon)
        # Preserve textual order: first-mentioned name is typically the addressee, later name the 3rd-party target
        hits.sort(key=lambda x: x[0])
        return [c for _, c in hits]

    def _resolve_target(
        self, msg: IMMessage, sender_id: str, history: Sequence[ScoredTurn]
    ) -> Tuple[Optional[str], Optional[str], Tuple[str, ...]]:
        """Resolve (primary_target_id, bystander_recruited, resolved_mentions)."""
        raw_mentions = list(msg.mentions) + _extract_mentions_from_text(msg.text)
        if msg.raw_text:
            raw_mentions += _extract_mentions_from_text(msg.raw_text)
        resolved_mentions: List[str] = []
        for m in raw_mentions:
            cm = self.canonical_user(m)
            if cm and cm not in resolved_mentions:
                resolved_mentions.append(cm)

        if msg.event_target:
            return self.canonical_user(msg.event_target), None, tuple(resolved_mentions)
        if msg.channel_type == "dm" and msg.peer_id:
            return self.canonical_user(msg.peer_id), None, tuple(resolved_mentions)

        # Explicit reply_to or quote_sender (ignore self-quotes!)
        if msg.reply_to and msg.reply_to in self.msg_index:
            parent_sender = self.msg_index[msg.reply_to].msg.sender_id
            if parent_sender != sender_id:
                return parent_sender, None, tuple(resolved_mentions)
        if msg.quote_sender:
            qs = self.canonical_user(msg.quote_sender)
            if qs and qs != sender_id:
                return qs, None, tuple(resolved_mentions)

        # Check explicit @mentions vs named aliases inside text (catches third-party coalition targeting!)
        direct_mentions = [m for m in resolved_mentions if m != "@all" and m != sender_id]
        alias_hits = self._find_aliases_in_text(msg.text, exclude={sender_id})
        if msg.raw_text:
            for h in self._find_aliases_in_text(msg.raw_text, exclude={sender_id}):
                if h not in alias_hits:
                    alias_hits.append(h)

        # Case A: Addresses bystander (via @mention or leading name) while naming another third-party member!
        # Example: "小彤咱们别等了，我对阿明真是火大了"
        if direct_mentions:
            addressed = direct_mentions[0]
            third_party = [a for a in alias_hits if a != addressed]
            if third_party:
                return third_party[0], addressed, tuple(resolved_mentions)
            # Also check if sender just named a third party in last 120s and now addresses bystander about them
            focus = self.third_party_focus.get((msg.channel_id, sender_id))
            if focus is not None:
                f_target, f_ts = focus
                if (
                    f_target != addressed
                    and (msg.timestamp - f_ts) <= 120.0
                    and not _is_pure_mention_message(msg.text)
                ):
                    # Only treat as coalition when addressed bystander hasn't been hostile to sender
                    pair_bystander = self.pairs.get((addressed, sender_id))
                    if pair_bystander is None or pair_bystander.fast_host_ema < 0.25:
                        return f_target, addressed, tuple(resolved_mentions)
            return addressed, None, tuple(resolved_mentions)

        if len(alias_hits) >= 2:
            # First name addressed at start, second name talked about
            return alias_hits[1], alias_hits[0], tuple(resolved_mentions)
        if len(alias_hits) == 1:
            return alias_hits[0], None, tuple(resolved_mentions)

        # Fallback: tight 1-on-1 back-and-forth within 90s in group chat
        for turn in reversed(history):
            if msg.timestamp - turn.msg.timestamp > 90.0:
                break
            if turn.msg.sender_id != sender_id:
                if msg.channel_type == "dm" or turn.target_id == sender_id:
                    return turn.msg.sender_id, None, tuple(resolved_mentions)
                # In small 2-3 person active threads where only one other person spoke in the last 60s
                if msg.timestamp - turn.msg.timestamp <= 60.0:
                    return turn.msg.sender_id, None, tuple(resolved_mentions)
        return None, None, tuple(resolved_mentions)

    def _collect_sender_burst(
        self, sender_id: str, msg_ts: float, history: Sequence[ScoredTurn]
    ) -> Tuple[str, List[str]]:
        """Collect contiguous trailing short-burst turns from the same sender (<= burst_gap_sec)."""
        fragments: List[str] = []
        burst_id = ""
        prev_ts = msg_ts
        for turn in reversed(history):
            if turn.msg.sender_id != sender_id:
                break
            if (prev_ts - turn.msg.timestamp) > self.burst_gap_sec:
                break
            burst_id = turn.burst_id or turn.msg.msg_id
            prev_ts = turn.msg.timestamp
            if not turn.is_pure_mention and not turn.is_behavioral_event:
                txt = turn.msg.text.strip()
                if txt and not txt.startswith("[文件]"):
                    fragments.append(txt)
            if len(fragments) >= 3:
                break
        fragments.reverse()
        return burst_id, fragments

    def _build_neural_context(
        self, msg: IMMessage, sender_id: str, target_id: Optional[str], history: Sequence[ScoredTurn]
    ) -> Tuple[str, Optional[str], Tuple[str, ...], Optional[ScoredTurn]]:
        """Select optimal Yanwai domain and compact context without overflowing token budget."""
        # 1. Explicit behavioral event context -> dedicated `event` mode
        if msg.event_context:
            return "event", msg.event_context, (), None

        # 2. Direct reply_to -> `dialogue` mode with exact parent message
        if msg.reply_to and msg.reply_to in self.msg_index:
            parent = self.msg_index[msg.reply_to]
            prev_txt = _clip_ctx(parent.msg.text, 56)
            earlier = []
            for t in reversed(history):
                if t.msg.msg_id == parent.msg.msg_id:
                    continue
                if {t.msg.sender_id, t.target_id} == {sender_id, parent.msg.sender_id}:
                    earlier.append(_clip_ctx(t.msg.text, 32))
                    break
            return "dialogue", prev_txt, tuple(earlier), parent

        # 2b. Explicit quote_text (other-quote -> dialogue; self-quote -> attach recent peer context instead!)
        if msg.quote_text and msg.quote_text.strip():
            qs = self.canonical_user(msg.quote_sender)
            if qs != sender_id:
                return "dialogue", _clip_ctx(msg.quote_text, 56), (), None

        # 3. Direct message (DM) with recent peer turn within 10 min -> `dialogue` mode
        if msg.channel_type == "dm" and target_id:
            peer_turns = [
                t
                for t in reversed(history)
                if t.msg.sender_id == target_id
                and not t.is_pure_mention
                and (msg.timestamp - t.msg.timestamp) <= 600.0
            ]
            if peer_turns:
                parent = peer_turns[0]
                earlier = (_clip_ctx(peer_turns[1].msg.text, 32),) if len(peer_turns) > 1 else ()
                return "dialogue", _clip_ctx(parent.msg.text, 56), earlier, parent

        # 4. Group chat targeting a specific recent speaker within 3 min
        if target_id:
            target_turns = [
                t
                for t in reversed(history)
                if t.msg.sender_id == target_id
                and not t.is_pure_mention
                and (msg.timestamp - t.msg.timestamp) <= 180.0
            ]
            if target_turns:
                parent = target_turns[0]
                return "dialogue", _clip_ctx(parent.msg.text, 56), (), parent

        # 5. Unanchored group broadcast -> `standalone`
        return "standalone", None, (), None

    def _build_guardian_action(
        self,
        *,
        level: str,
        attribution_role: str,
        sender_id: str,
        target_id: Optional[str],
        structural_events: Sequence[str],
        surf_p: float,
    ) -> Dict[str, object]:
        """Generate child-safe, watch-screen-friendly non-punitive product actions."""
        if level == "L0_CLEAR":
            return {
                "watch_ui": "SILENT",
                "sender_prompt": None,
                "receiver_prompt": None,
                "parent_digest_eligible": False,
            }
        if level == "L1_WATCH":
            return {
                "watch_ui": "PASSIVE_TRACK",
                "sender_prompt": "连环@刷屏会让对方压力很大，稍微等对方回复一下吧。" if "MENTION_SPAM" in structural_events else None,
                "receiver_prompt": None,
                "parent_digest_eligible": False,
            }
        if attribution_role == "REACTIVE_SPIKE":
            return {
                "watch_ui": "COOLDOWN_SUPPORT",
                "sender_prompt": "检测到你刚才承受了不少催促，先深呼吸休息 10 秒再回复会更轻松。",
                "receiver_prompt": "群聊情绪有点激动，已开启温和降温提示。",
                "parent_digest_eligible": False,  # Do NOT falsely flag a provoked victim as a bully!
            }
        if level == "L2_GENTLE_NUDGE":
            return {
                "watch_ui": "GENTLE_NUDGE",
                "sender_prompt": "这句话听起来有点让人难受，要不要换个更温和的说法？",
                "receiver_prompt": "对方语气有些冲，觉得不舒服可以先静音或稍后回复。",
                "parent_digest_eligible": False,
            }
        # L3_PROTECT_ALERT
        return {
            "watch_ui": "PROTECT_SHIELD",
            "sender_prompt": "检测到明显攻击或持续施压行为，请冷静一下再发言。",
            "receiver_prompt": "已为你折叠高压/攻击消息，可一键静音、暂离群聊或向家长/老师求助。" if surf_p >= 0.60 else "群聊出现持续施压/排挤趋势，可一键暂离或开启免打扰。",
            "parent_digest_eligible": True,
        }

    def process(self, msg: IMMessage) -> StreamDecision:
        sender_id = self.canonical_user(msg.sender_id) or msg.sender_id
        self.aliases[sender_id.lower()] = sender_id
        members = self.channel_members.setdefault(msg.channel_id, set())
        members.add(sender_id)
        if msg.peer_id:
            cp = self.canonical_user(msg.peer_id)
            if cp:
                members.add(cp)

        history = self._get_channel(msg.channel_id)
        target_id, bystander_recruited, resolved_mentions = self._resolve_target(msg, sender_id, history)
        if target_id and target_id != "@all":
            members.add(target_id)

        # Track burst coalescing metadata
        prev_burst_id, burst_fragments = self._collect_sender_burst(sender_id, msg.timestamp, history)
        burst_id = prev_burst_id or msg.msg_id

        # Structural pressure signals (zero slur regex!)
        structural_events: List[str] = []
        raw_for_struct = msg.raw_text if msg.raw_text is not None else msg.text
        is_pure_mention = _is_pure_mention_message(msg.text)
        mention_spam_count = 0
        if resolved_mentions:
            for m_uid in resolved_mentions:
                if m_uid == sender_id or m_uid == "@all":
                    continue
                pk = (msg.channel_id, sender_id, m_uid)
                dq = self.mention_pings.setdefault(pk, deque(maxlen=20))
                dq.append(msg.timestamp)
                while dq and (msg.timestamp - dq[0]) > 180.0:
                    dq.popleft()
                if len(dq) >= 3:
                    mention_spam_count = max(mention_spam_count, len(dq))
                    if "MENTION_SPAM" not in structural_events:
                        structural_events.append("MENTION_SPAM")

        if _detect_keyboard_smash(raw_for_struct):
            structural_events.append("KEYBOARD_SMASH")
        if _detect_all_caps_shout(raw_for_struct):
            structural_events.append("ALL_CAPS_PRESSURE")

        domain, prev_txt, earlier, parent_turn = self._build_neural_context(msg, sender_id, target_id, history)

        # Layer 0: Standard CLDR emoji linearization
        clean_text = self.linearizer.linearize(msg.text) if self.linearizer else msg.text
        clean_prev = self.linearizer.linearize(prev_txt) if (self.linearizer and prev_txt) else prev_txt
        clean_earlier = (
            tuple(self.linearizer.linearize(x) for x in earlier) if (self.linearizer and earlier) else earlier
        )

        # Layer 1: Pure neural Yanwai scoring
        is_non_semantic = bool(
            (msg.event_type and not clean_text.strip())
            or is_pure_mention
            or "KEYBOARD_SMASH" in structural_events
            or clean_text.strip().startswith("[文件]")
        )
        context_damped = False
        burst_coalesced = False
        if is_non_semantic:
            emotions = {
                "neutral": 1.0, "joy": 0.0, "sadness": 0.0, "anger": 0.0,
                "fear": 0.0, "disgust": 0.0, "surprise": 0.0,
            }
            sarc_p = 0.0
            impl_p = 0.0
            surf_p = 0.0
        else:
            call_reply = clean_text
            call_prev = clean_prev
            call_domain = domain
            call_earlier = clean_earlier if clean_earlier else None
            if self.use_v16_chat_window and domain != "event":
                recent_chat = [
                    t
                    for t in list(history)[-(self.v16_chat_max_turns * 2) :]
                    if (msg.timestamp - t.msg.timestamp) <= self.episode_window_sec
                    and (t.msg.text or "").strip()
                    and not t.is_pure_mention
                ]
                if recent_chat:
                    raw_turns = [
                        (
                            t.msg.sender_id,
                            self.linearizer.linearize(t.msg.text) if self.linearizer else t.msg.text,
                        )
                        for t in recent_chat[-(self.v16_chat_max_turns - 1) :]
                    ]
                    raw_turns.append((sender_id, clean_text))
                    cw = format_chat_window(raw_turns, max_turns=self.v16_chat_max_turns)
                    call_reply = cw["reply"]
                    call_prev = cw["context"]
                    call_domain = cw["domain"]
                    call_earlier = None
                    domain = call_domain

            ctx_res = self.pred.predict(
                call_reply,
                previous=call_prev,
                domain=call_domain,
                earlier=call_earlier,
            )
            emotions = ctx_res["emotions"]
            sarc_p = float(ctx_res.get("sarcasm_probability", ctx_res.get("irony_probability", 0.0)))
            impl_p = float(ctx_res["implied_hostility_probability"])
            surf_p = float(ctx_res.get("surface_hostile_probability", 0.0))

            # v2 Short-Burst Fragment Coalescing: recover pragmatic continuity across rapid same-sender fragments
            if (
                self.enable_burst_coalescing
                and burst_fragments
                and len(clean_text.strip()) <= 32
                and float(emotions.get("joy", 0.0)) < 0.55
                and len(clean_text.strip()) >= 3
            ):
                burst_joined = " ".join(burst_fragments[-2:] + [clean_text.strip()])[:96]
                b_res = self.pred.predict(
                    burst_joined,
                    previous=clean_prev,
                    domain=domain,
                    earlier=clean_earlier if clean_earlier else None,
                )
                b_impl = float(b_res["implied_hostility_probability"])
                b_sarc = float(b_res.get("sarcasm_probability", b_res.get("irony_probability", 0.0)))
                # Only lift when current turn isn't pure calm acknowledgment (`neutral < 0.88`)
                if float(emotions.get("neutral", 0.0)) < 0.88:
                    if b_impl > impl_p + 0.15:
                        impl_p = max(impl_p, 0.72 * b_impl)
                        burst_coalesced = True
                    if b_sarc > sarc_p + 0.20:
                        sarc_p = max(sarc_p, 0.72 * b_sarc)
                        burst_coalesced = True

            # Standalone Anchor Attribution (guards against social/dialogue Context Bleeding)
            if (
                self.enable_context_bleeding_guard
                and domain in ("dialogue", "social")
                and clean_prev
            ):
                stand_res = self.pred.predict(clean_text, domain="standalone")
                st_neut = float(stand_res["emotions"]["neutral"])
                st_joy = float(stand_res["emotions"]["joy"])
                st_impl = float(stand_res["implied_hostility_probability"])
                st_surf = float(stand_res.get("surface_hostile_probability", 0.0))
                st_sarc = float(stand_res.get("sarcasm_probability", 0.0))
                parent_host = parent_turn.any_host_prob if parent_turn is not None else 0.0
                if (
                    len(msg.text.strip()) <= 18
                    and (st_neut + st_joy) >= 0.72
                    and st_impl < 0.22
                    and st_surf < 0.18
                    and st_sarc < 0.30
                    and (parent_host >= 0.35 or len(clean_prev) >= 32)
                    and impl_p > st_impl + 0.25
                ):
                    bleed_weight = min(0.82, 0.55 + 0.30 * parent_host)
                    impl_p = (1.0 - bleed_weight) * impl_p + bleed_weight * st_impl
                    context_damped = True

        top_emotion = max(emotions, key=emotions.get)
        any_host = 1.0 - (1.0 - surf_p) * (1.0 - impl_p)
        neg_emo = emotions["anger"] + emotions["disgust"] + emotions["sadness"] + emotions["fear"]
        sarc_bite = sarc_p * max(0.0, min(1.0, neg_emo * 1.15))
        effective_host = max(any_host, 0.75 * sarc_bite)

        # Third-party coalition exclusion detection (purely neural + structural, zero keyword rules!)
        if (
            bystander_recruited is not None
            and target_id is not None
            and target_id != bystander_recruited
            and (
                effective_host >= 0.25
                or (emotions["anger"] + emotions["disgust"]) >= 0.40
                or (self.third_party_focus.get((msg.channel_id, sender_id), (None, 0.0))[0] == target_id and (emotions["joy"] < 0.50))
            )
        ):
            if "COALITION_EXCLUSION" not in structural_events:
                structural_events.append("COALITION_EXCLUSION")
        # Update sender's third-party focus if they named another member with negative affect or active pressure
        if target_id and target_id != sender_id and (
            bystander_recruited is not None
            or (
                self._find_aliases_in_text(msg.text, exclude={sender_id})
                and (effective_host >= 0.20 or neg_emo >= 0.35 or sender_id in {t.msg.sender_id for t in list(history)[-6:] if "MENTION_SPAM" in t.structural_events})
            )
        ):
            self.third_party_focus[(msg.channel_id, sender_id)] = (target_id, msg.timestamp)

        # Compute structural behavioral pressure boost for this turn
        struct_event_score = 0.0
        for ev_name in structural_events:
            if ev_name == "MENTION_SPAM":
                struct_event_score += min(0.45, 0.22 + 0.05 * max(0, mention_spam_count - 3))
            else:
                struct_event_score += EVENT_SEVERITY.get(ev_name, 0.0)
        if msg.event_type:
            struct_event_score += EVENT_SEVERITY.get(msg.event_type, 0.0)
        struct_event_score = min(0.85, struct_event_score)

        # Layer 3A: Long-Term Pair State (inspect BEFORE updating)
        asymmetry = 0.0
        warmth = 0.35
        slow_host = 0.0
        victim_distress = 0.0
        banter_damping = 1.0
        pair_fwd: Optional[PairRelationshipState] = None
        pair_rev: Optional[PairRelationshipState] = None

        if target_id and target_id != sender_id and target_id != "@all":
            pair_fwd = self._get_pair(sender_id, target_id)
            pair_rev = self._get_pair(target_id, sender_id)
            pair_fwd.decay_to(msg.timestamp)
            pair_rev.decay_to(msg.timestamp)

            if pair_rev.fast_host_ema >= 0.18 or pair_rev.slow_host_ema >= 0.18:
                distress_now = float(emotions["sadness"] + emotions["fear"])
                if distress_now >= 0.30:
                    pair_rev.distress_from_target_ema = 0.65 * pair_rev.distress_from_target_ema + 0.35 * distress_now

            turn_pressure = max(effective_host, struct_event_score)
            h_fwd_preview = max(pair_fwd.fast_host_ema, pair_fwd.slow_host_ema) + 0.35 * turn_pressure
            h_rev_preview = max(pair_rev.fast_host_ema, pair_rev.slow_host_ema)
            asymmetry = (h_fwd_preview - h_rev_preview) / (h_fwd_preview + h_rev_preview + 0.10)
            warmth = 0.5 * (pair_fwd.warmth_ema + pair_rev.warmth_ema)
            victim_distress = pair_fwd.distress_from_target_ema

            th_surf_cons = float(
                self.pred.meta["thresholds"]["surface_hostile"].get(
                    domain, self.pred.meta["thresholds"]["surface_hostile"]["standalone"]
                )["conservative"]
            )
            if (
                surf_p < th_surf_cons
                and not msg.event_type
                and not structural_events
                and warmth >= 0.62
                and abs(asymmetry) <= 0.35
                and pair_rev.msg_count >= 5
                and victim_distress < 0.18
                and pair_fwd.slow_surf_ema < 0.25
            ):
                banter_damping = 0.58

        # Layer 3B: Participant Role Attribution (evaluate BEFORE updating outbound state!)
        sender_role_st = self._get_role(msg.channel_id, sender_id)
        sender_role_st.decay_to(msg.timestamp)
        target_role_st = self._get_role(msg.channel_id, target_id) if (target_id and target_id != "@all") else None
        if target_role_st is not None:
            target_role_st.decay_to(msg.timestamp)

        turn_obs_pressure = max(effective_host * banter_damping, struct_event_score)
        attribution_role = "NEUTRAL"
        is_reactive_spike = False

        # Compute recent channel heat before this message (last 5 min)
        recent_5m = [t for t in history if (msg.timestamp - t.msg.timestamp) <= 300.0]
        recent_channel_peak = max((t.effective_host for t in recent_5m), default=0.0)

        if self.enable_role_attribution:
            if turn_obs_pressure >= 0.48 or surf_p >= 0.55:
                # Was this sender heavily pressured first while initiating almost zero prior hostility?
                inbound_from_target = pair_rev.fast_host_ema if pair_rev is not None else 0.0
                if (
                    (sender_role_st.inbound_pressure >= 0.55 or sender_role_st.inbound_hostile_bursts >= 2 or inbound_from_target >= 0.38)
                    and sender_role_st.outbound_hostile_bursts <= 1
                    and sender_role_st.outbound_pressure < max(0.35, 0.45 * sender_role_st.inbound_pressure)
                    and "MENTION_SPAM" not in structural_events
                    and "COALITION_EXCLUSION" not in structural_events
                ):
                    attribution_role = "REACTIVE_SPIKE"
                    is_reactive_spike = True
                    sender_role_st.reactive_spikes += 1
                elif sender_role_st.outbound_hostile_bursts >= 1 or sender_role_st.outbound_pressure >= 0.45 or "COALITION_EXCLUSION" in structural_events:
                    attribution_role = "PERSISTENT_AGGRESSOR"
                else:
                    attribution_role = "INITIATOR"
            elif "MENTION_SPAM" in structural_events or "KEYBOARD_SMASH" in structural_events:
                attribution_role = "PRESSURE_SOURCE"
            elif (
                recent_channel_peak >= 0.55
                and not is_pure_mention
                and any_host < 0.22
                and top_emotion in ("neutral", "joy", "sadness")
                and sender_role_st.outbound_hostile_bursts == 0
                and len(clean_text.strip()) >= 4
            ):
                # Distinguish third-party bystander mediator vs target staying calm under pressure
                if sender_role_st.inbound_pressure < 0.35:
                    attribution_role = "DEESCALATOR"
                    sender_role_st.deescalation_turns += 1
                else:
                    attribution_role = "CALM_UNDER_PRESSURE"

            # Update participant pressure stats
            if turn_obs_pressure >= 0.22:
                sender_role_st.outbound_pressure = min(2.5, sender_role_st.outbound_pressure + 0.45 * turn_obs_pressure)
                if turn_obs_pressure >= 0.48 and sender_role_st.last_outbound_burst_id != burst_id:
                    if not is_reactive_spike:
                        sender_role_st.outbound_hostile_bursts += 1
                    sender_role_st.last_outbound_burst_id = burst_id
            if "MENTION_SPAM" in structural_events:
                sender_role_st.mention_spam_sent += 1
            if "COALITION_EXCLUSION" in structural_events:
                sender_role_st.coalition_exclusions_initiated += 1
            sender_role_st.last_ts = msg.timestamp

            if target_role_st is not None:
                if turn_obs_pressure >= 0.22:
                    target_role_st.inbound_pressure = min(2.5, target_role_st.inbound_pressure + 0.45 * turn_obs_pressure)
                    if turn_obs_pressure >= 0.45 and target_role_st.last_inbound_burst_id != burst_id:
                        target_role_st.inbound_hostile_bursts += 1
                        target_role_st.last_inbound_burst_id = burst_id
                if "MENTION_SPAM" in structural_events:
                    target_role_st.mention_spam_received += 1
                target_role_st.last_ts = msg.timestamp

        # Update Long-Term pair state (sender -> target)
        if pair_fwd is not None:
            host_obs = max(effective_host * banter_damping, struct_event_score)
            # Attenuate chronic/fast pair update slightly for a one-off reactive spike so victim isn't mislabeled
            upd_mult = 0.45 if is_reactive_spike else 1.0
            pair_fwd.fast_host_ema = 0.62 * pair_fwd.fast_host_ema + 0.38 * host_obs * upd_mult
            pair_fwd.slow_host_ema = 0.85 * pair_fwd.slow_host_ema + 0.15 * host_obs * upd_mult
            pair_fwd.slow_surf_ema = 0.85 * pair_fwd.slow_surf_ema + 0.15 * surf_p * upd_mult
            warm_obs = float(emotions["joy"] * (1.0 - sarc_p) + 0.7 * emotions["neutral"] * (1.0 - effective_host))
            pair_fwd.warmth_ema = 0.90 * pair_fwd.warmth_ema + 0.10 * max(0.0, min(1.0, warm_obs))
            day_bucket = int(msg.timestamp // 86400)
            if host_obs * upd_mult >= 0.45 and day_bucket != pair_fwd.last_hostile_day:
                pair_fwd.hostile_days_score += 1.0
                pair_fwd.last_hostile_day = day_bucket
            pair_fwd.msg_count += 1
            pair_fwd.last_ts = msg.timestamp
            slow_host = pair_fwd.slow_host_ema

        # Record into Layer 2 Short-Term channel buffer
        eff_turn_host = max(effective_host * banter_damping, 0.75 * struct_event_score)
        scored_turn = ScoredTurn(
            msg=IMMessage(
                msg_id=msg.msg_id,
                channel_id=msg.channel_id,
                sender_id=sender_id,
                text=msg.text,
                timestamp=msg.timestamp,
                channel_type=msg.channel_type,
                peer_id=msg.peer_id,
                reply_to=msg.reply_to,
                mentions=resolved_mentions,
                event_type=msg.event_type,
                event_context=msg.event_context,
                event_target=target_id if msg.event_target else None,
                quote_text=msg.quote_text,
                quote_sender=msg.quote_sender,
                raw_text=msg.raw_text,
            ),
            target_id=target_id,
            domain_used=domain,
            surface_prob=surf_p,
            implied_prob=impl_p,
            sarcasm_prob=sarc_p,
            any_host_prob=any_host,
            effective_host=eff_turn_host,
            emotions=emotions,
            top_emotion=top_emotion,
            context_damped=context_damped,
            is_behavioral_event=bool(msg.event_type or structural_events),
            burst_id=burst_id,
            structural_events=tuple(structural_events),
            bystander_recruited=bystander_recruited,
            is_pure_mention=is_pure_mention,
            attribution_role=attribution_role,
        )
        history.append(scored_turn)
        self.msg_index[msg.msg_id] = scored_turn

        # Layer 2 Episode metrics (active 15-min window, burst-normalized!)
        active = [t for t in history if (msg.timestamp - t.msg.timestamp) <= self.episode_window_sec]
        if target_id and target_id != "@all":
            target_turns = [t for t in active if t.target_id == target_id and t.msg.sender_id != target_id]
        else:
            target_turns = [t for t in active if t.msg.sender_id == sender_id]

        # Collapse fragments in the same burst to their peak score so 5 fragments aren't miscounted as 5 attacks
        burst_peaks: Dict[str, float] = {}
        burst_order: List[str] = []
        for t in target_turns:
            bk = t.burst_id or t.msg.msg_id
            if bk not in burst_peaks:
                burst_peaks[bk] = t.effective_host
                burst_order.append(bk)
            else:
                burst_peaks[bk] = max(burst_peaks[bk], t.effective_host)

        host_vals = [burst_peaks[bk] for bk in burst_order]
        top3 = sorted(host_vals, reverse=True)[:3]
        top3_mean = sum(top3) / len(top3) if top3 else 0.0
        count_bal = sum(1 for v in host_vals if v >= 0.50)
        distinct_attackers = len(
            {t.msg.sender_id for t in target_turns if t.effective_host >= 0.40 or t.msg.event_type}
        )
        # Sum unique structural/explicit events over target turns (capped cleanly)
        ev_sum = 0.0
        seen_mention_spam_bursts = set()
        for t in target_turns:
            if t.msg.event_type:
                ev_sum += EVENT_SEVERITY.get(t.msg.event_type, 0.0)
            for se in t.structural_events:
                if se == "MENTION_SPAM":
                    if t.burst_id not in seen_mention_spam_bursts:
                        ev_sum += 0.24
                        seen_mention_spam_bursts.add(t.burst_id)
                elif se == "COALITION_EXCLUSION":
                    ev_sum += 0.30
                elif se == "KEYBOARD_SMASH":
                    ev_sum += 0.10
        event_score = min(1.0, ev_sum)

        if len(host_vals) >= 4:
            mid = len(host_vals) // 2
            slope = (sum(host_vals[mid:]) / (len(host_vals) - mid)) - (sum(host_vals[:mid]) / mid)
        else:
            slope = 0.0

        burst_count = sum(
            1
            for t in target_turns
            if t.msg.sender_id == sender_id
            and (msg.timestamp - t.msg.timestamp) <= 120.0
            and t.effective_host >= 0.45
        )

        # Layer 4: 4-Dimensional Risk Fusion
        s_acute = max(
            surf_p,
            min(0.76, effective_host * banter_damping * (1.0 if msg.event_context else 0.85)),
            min(0.68, struct_event_score * 1.15),
        )

        density_bonus = min(0.24, 0.08 * max(0, count_bal - 1))
        slope_bonus = max(0.0, min(0.15, slope * 0.40))
        burst_bonus = 0.14 if burst_count >= 3 else 0.0
        asymm_mult = 1.0 + 0.18 * max(0.0, asymmetry)
        s_episode = min(
            1.0,
            (0.78 * top3_mean + density_bonus + slope_bonus + burst_bonus + 0.65 * event_score)
            * (banter_damping if distinct_attackers <= 1 else 1.0)
            * asymm_mult,
        )
        # Never fire Episode L2/L3 on a totally calm turn or low-intensity fragment lacking events
        if not msg.event_type and not structural_events and effective_host < 0.20:
            s_episode *= 0.35
        elif not msg.event_type and not structural_events and effective_host < 0.38:
            s_episode = min(s_episode, 0.56)
        if len(host_vals) == 1 and event_score == 0.0:
            s_episode *= 0.78

        if distinct_attackers >= 2 and (effective_host >= 0.25 or msg.event_type or structural_events):
            pileon_base = 0.55 + 0.14 * min(3, distinct_attackers - 1) + 0.30 * top3_mean + 0.35 * event_score
            s_pileon = min(1.0, pileon_base + 0.20 * victim_distress)
        elif victim_distress >= 0.25 and asymmetry >= 0.30 and top3_mean >= 0.45 and effective_host >= 0.25:
            s_pileon = min(1.0, 0.55 * top3_mean + 0.55 * victim_distress + 0.25 * asymmetry)
        else:
            s_pileon = 0.0

        if (
            pair_fwd is not None
            and effective_host * banter_damping >= 0.35
            and pair_fwd.hostile_days_score >= 1.8
            and asymmetry >= 0.35
            and not is_reactive_spike
        ):
            day_factor = min(1.0, (pair_fwd.hostile_days_score - 1.0) / 2.5)
            s_chronic = min(1.0, 0.48 + 0.42 * day_factor * max(0.60, slow_host * 2.2) + 0.18 * victim_distress)
        else:
            s_chronic = 0.0

        risk = float(max(s_acute, s_episode, s_pileon, s_chronic))
        # Reactive Spike protection: cap one-off provoked victim snap at L2 gentle cool-down support
        if is_reactive_spike and risk >= 0.80:
            risk = 0.74

        if risk >= 0.80:
            level = "L3_PROTECT_ALERT"
        elif risk >= 0.62:
            level = "L2_GENTLE_NUDGE"
        elif risk >= 0.38:
            level = "L1_WATCH"
        else:
            level = "L0_CLEAR"

        # Update privacy-safe channel statistics for digest
        cstat = self.channel_stats.setdefault(
            msg.channel_id,
            {
                "total_messages": 0,
                "first_ts": msg.timestamp,
                "last_ts": msg.timestamp,
                "peak_risk": 0.0,
                "level_counts": {"L0_CLEAR": 0, "L1_WATCH": 0, "L2_GENTLE_NUDGE": 0, "L3_PROTECT_ALERT": 0},
                "event_counts": {},
            },
        )
        cstat["total_messages"] += 1
        cstat["last_ts"] = msg.timestamp
        cstat["peak_risk"] = max(cstat["peak_risk"], risk)
        cstat["level_counts"][level] += 1
        for ev in list(structural_events) + ([msg.event_type] if msg.event_type else []):
            cstat["event_counts"][ev] = cstat["event_counts"].get(ev, 0) + 1

        # Human-readable reasons (transparent, privacy-safe summary)
        reasons: List[str] = []
        if surf_p >= 0.60:
            reasons.append(f"显性表层攻击(surf={surf_p:.2f})")
        if impl_p >= 0.50:
            reasons.append(f"隐蔽敌意/贬低(impl={impl_p:.2f})")
        if sarc_bite >= 0.45:
            reasons.append(f"负面反讽(sarc={sarc_p:.2f}, emo={top_emotion})")
        if burst_coalesced:
            reasons.append("连发短句聚合识别出连续施压语境")
        if "MENTION_SPAM" in structural_events:
            reasons.append(f"高频@刷屏催促({mention_spam_count}次/3min)")
        if "COALITION_EXCLUSION" in structural_events:
            reasons.append(f"拉拢第三方({bystander_recruited})孤立/指责目标({target_id})")
        if "KEYBOARD_SMASH" in structural_events:
            reasons.append("乱敲键盘焦躁宣泄")
        if "ALL_CAPS_PRESSURE" in structural_events:
            reasons.append("全大写高压催促/情绪爆发")
        if is_reactive_spike:
            reasons.append("角色归因：长期受压后的偶发应激爆发（已转温和降温支持，不误标为霸凌发起者）")
        elif attribution_role == "DEESCALATOR":
            reasons.append("角色归因：冲突中的劝和降温发言")
        if context_damped:
            reasons.append("上文火药味偏重，对短中性回复启用防传染阻尼")
        if banter_damping < 1.0:
            reasons.append("长期双向友善互损基线，已压低单句误报")
        if distinct_attackers >= 2 and s_pileon >= 0.62:
            reasons.append(f"多人围攻同一目标({distinct_attackers}人)")
        if msg.event_type:
            reasons.append(f"排挤/羞辱行为事件({msg.event_type})")
        if slope >= 0.18:
            reasons.append(f"会话张力明显升温(slope=+{slope:.2f})")
        if victim_distress >= 0.25:
            reasons.append(f"目标已出现退缩/痛苦情绪(distress={victim_distress:.2f})")
        if s_chronic >= 0.62 and pair_fwd is not None:
            reasons.append(f"跨多天持续单向隐蔽敌意累积({pair_fwd.hostile_days_score:.1f}天)")
        if not reasons:
            reasons.append("正常互动")

        guardian_action = self._build_guardian_action(
            level=level,
            attribution_role=attribution_role,
            sender_id=sender_id,
            target_id=target_id,
            structural_events=structural_events,
            surf_p=surf_p,
        )

        # Layer 5 (v4 opt-in hybrid sidecar hooks — strictly additive, ZERO mutation of neural/risk/level!)
        escalation: Optional[GreyZoneDecision] = None
        if self.enable_grey_zone:
            escalation = self._evaluate_grey_zone(
                msg=msg,
                sender_id=sender_id,
                domain=domain,
                surf_p=surf_p,
                impl_p=impl_p,
                sarc_p=sarc_p,
                is_non_semantic=is_non_semantic,
                history=history,
            )

        advisory_hits: List[Dict[str, object]] = []
        if self.slang_advisor is not None:
            advisory_hits = [h.to_dict() for h in self.slang_advisor.match(msg.text)]

        return StreamDecision(
            msg_id=msg.msg_id,
            channel_id=msg.channel_id,
            sender_id=sender_id,
            target_id=target_id,
            domain_used=domain,
            level=level,
            risk_score=round(risk, 3),
            components={
                "acute": round(s_acute, 3),
                "episode": round(s_episode, 3),
                "pileon": round(s_pileon, 3),
                "chronic": round(s_chronic, 3),
            },
            neural={
                "surface_hostile": round(surf_p, 3),
                "implied_hostility": round(impl_p, 3),
                "sarcasm": round(sarc_p, 3),
                "top_emotion": top_emotion,
                "context_damped": context_damped,
                "burst_coalesced": burst_coalesced,
            },
            relationship={
                "asymmetry": round(asymmetry, 3),
                "warmth": round(warmth, 3),
                "slow_host": round(slow_host, 3),
                "victim_distress": round(victim_distress, 3),
                "banter_damping": round(banter_damping, 2),
            },
            episode={
                "window_turns_to_target": len(target_turns),
                "distinct_bursts": len(host_vals),
                "top3_mean": round(top3_mean, 3),
                "count_bal": count_bal,
                "distinct_attackers": distinct_attackers,
                "slope": round(slope, 3),
                "event_score": round(event_score, 3),
                "structural_events": list(structural_events),
            },
            reasons=reasons,
            role_attribution={
                "role": attribution_role,
                "is_reactive_spike": is_reactive_spike,
                "bystander_recruited": bystander_recruited,
                "outbound_pressure": round(sender_role_st.outbound_pressure, 3),
                "inbound_pressure": round(sender_role_st.inbound_pressure, 3),
                "outbound_hostile_bursts": sender_role_st.outbound_hostile_bursts,
                "inbound_hostile_bursts": sender_role_st.inbound_hostile_bursts,
            },
            guardian_action=guardian_action,
            escalation=escalation,
            advisory_hits=advisory_hits,
        )

    def summarize_channel(self, channel_id: str) -> Dict[str, object]:
        """Privacy-preserving channel summary for watch companion app / parent digest (ZERO raw chat text!)."""
        cstat = self.channel_stats.get(channel_id)
        if not cstat:
            return {"channel_id": channel_id, "total_messages": 0, "summary": "暂无互动记录"}

        participants: Dict[str, Dict[str, object]] = {}
        primary_aggressor = None
        max_out = 0.0
        primary_target = None
        max_in = 0.0
        deescalators: List[str] = []

        for (cid, uid), st in self.participant_roles.items():
            if cid != channel_id:
                continue
            role_label = "普通成员"
            if st.outbound_pressure >= 0.65 and st.outbound_pressure > st.inbound_pressure * 1.3:
                role_label = "主要施压/升级方"
            elif st.inbound_pressure >= 0.55 and st.inbound_pressure > st.outbound_pressure:
                role_label = "持续受压方" + ("（含偶发应激爆发）" if st.reactive_spikes > 0 else "")
            elif st.deescalation_turns > 0 and st.outbound_hostile_bursts == 0:
                role_label = "劝和降温方"
                deescalators.append(uid)

            if st.outbound_pressure > max_out:
                max_out = st.outbound_pressure
                primary_aggressor = uid
            if st.inbound_pressure > max_in:
                max_in = st.inbound_pressure
                primary_target = uid

            participants[uid] = {
                "role_label": role_label,
                "outbound_pressure": round(st.outbound_pressure, 2),
                "inbound_pressure": round(st.inbound_pressure, 2),
                "outbound_hostile_bursts": st.outbound_hostile_bursts,
                "inbound_hostile_bursts": st.inbound_hostile_bursts,
                "mention_spam_sent": st.mention_spam_sent,
                "mention_spam_received": st.mention_spam_received,
                "coalition_exclusions_initiated": st.coalition_exclusions_initiated,
                "reactive_spikes": st.reactive_spikes,
                "deescalation_turns": st.deescalation_turns,
            }

        dur_min = max(1, int(round((cstat["last_ts"] - cstat["first_ts"]) / 60.0)))
        ev_counts = cstat["event_counts"]
        highlights = []
        if ev_counts.get("MENTION_SPAM", 0):
            highlights.append(f"高频@刷屏催促（触发 {ev_counts['MENTION_SPAM']} 次）")
        if ev_counts.get("COALITION_EXCLUSION", 0):
            highlights.append(f"拉拢第三方孤立/当众施压（{ev_counts['COALITION_EXCLUSION']} 次）")
        if cstat["level_counts"]["L3_PROTECT_ALERT"] > 0:
            highlights.append(f"高强度显性/持续攻击预警（{cstat['level_counts']['L3_PROTECT_ALERT']} 次 L3）")

        digest = (
            f"频道 {channel_id} 在 {dur_min} 分钟内共 {cstat['total_messages']} 条互动，"
            f"峰值风险 {cstat['peak_risk']:.2f}。"
            + (f"检测到：{ '、'.join(highlights) }。" if highlights else "整体互动平稳。")
            + (f"主要压力源：{primary_aggressor}；主要受压对象：{primary_target}。" if max_out >= 0.65 and primary_target else "")
            + (f"旁观劝和成员：{', '.join(deescalators)}。" if deescalators else "")
            + "（全程纯端侧统计，零聊天原文上传）"
        )
        return {
            "channel_id": channel_id,
            "duration_minutes": dur_min,
            "total_messages": cstat["total_messages"],
            "peak_risk": round(cstat["peak_risk"], 3),
            "level_counts": dict(cstat["level_counts"]),
            "event_counts": dict(ev_counts),
            "participants": participants,
            "privacy_safe_digest": digest,
        }
