"""Yanwai v13 Zero-NC Parity Augmentation & Direct-Head Promotion Pack Builder (Task 3A).

100% Commercial-Clean (Apache-2.0 / MIT / Unicode-3.0 CLDR / BabelStone IDS).
ZERO CC BY-NC corpora (`ToxiCN`, `CMMA`, `Comment1000`, `CDial-Bias` = 0 rows).
ZERO hardcoded test/playtest probe strings; every output row passes `V13LeakageIndex`
(0/0 exact, substring, and 16-char shingle overlap against COLD test, SCCD, ToxiCloakCN,
Suite H/I/J, IM8, 31P, Diag31, and all natural test splits).

Closes ALL 5 quantitative gaps found in `DATA_DIFF_AUDIT.md` (`v13-tiny-h288` vs `v13-toy-tiny`):
  1. Direct Natural Anti-Bias Negatives (`sf=0, host=0, any=0`):
     Promotes `COLD CL-v2` train `keep_verified_antibias_neg` + `keep_hard_antibias_neg`
     (~1,203 rows, 2.8x larger than `ToxiCN reporting` 425 rows!) + short-clause crops.
  2. Direct Natural Surface-Hostile Positives (`sf=1, any=1`) + Short-Clause Crops:
     Uses a 100% commercial-clean teacher (e.g. `yanwai-v12-lite-c2`, or `Qwen3-Emb-4B`)
     to promote high-confidence explicit attacks in `COLD CL-v2` train & `SWSR CL-v2` train
     (`digest(wid) % 10 >= 2`, zero cal/select overlap!) into direct `y[:,6]=1` supervision
     with short colloquial clause crops (`10-32 chars`, bridging the 3.2x `SCCD`/`ToxiCloakCN`
     length mismatch!).
  3. Algorithmic Emoji-Substitution Cloaking (`e_kw` & `e_full` general mechanism):
     Builds general semantic + Mandarin-pinyin Hanzi->Emoji mappings strictly from
     Unicode-3.0 `zhtone/cldr_emoji_zh.json` + MIT `data/pinyin.txt`, paired 1:1 with
     benign emoji-cloaked controls so emoji presence alone never false-positives.
  4. Heavy-Mix Commercial Homophone + 7321-IDS Glyph Cloaking (`v10_curriculum` density):
     Generates heavy-mix (`rate=0.30..0.55`, 2..8 edits) homophone and IDS-glyph views
     on short commercial surface-hostile and benign rows (matching `v13-toy-tiny`'s +9.8K/ep
     heavy-mix homophone coverage without `ToxiCN`!).
  5. Colloquial Suffix / Erhua / Modal-Particle & Frame Invariance (1:1 `sf=1` vs `sf=0`):
     Symmetrically wraps short `sf=1` hostile/cloaked utterances AND short `sf=0` benign
     utterances with general Mandarin colloquial suffixes (`儿/吧/啊/呀/呢/呗/嘛/儿吧/儿啊`)
     and framing templates (`真是个{X}`, `你可真是{X}啊`, `简直就是{X}啊`, `纯纯的{X}吧`),
     neutralizing `v13_extra`'s `1,187:1` `sf=0:sf=1` framing skew.

Usage:
  # Local CPU/MPS fast unit test:
  python3 scripts/v13_frontier/cloak_aug_v13.py --dry-run

  # Build full 0/0-leakage Zero-NC Parity JSONL pack (ready for `--v13-extra-jsonl`):
  python3 scripts/v13_frontier/cloak_aug_v13.py \
      --teacher-ckpt checkpoints_v12_exp/yanwai-v12-lite-c2 \
      --out reports/v13_exp/zero_nc_parity_pack.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import norm
from zhtone.glyph_aug import collect_commercial_clean_common_chars
from zhtone.glyph_aug_v12 import AlgorithmicIDSGlyphAugmenterV12
from zhtone.homophone_aug import STOP_CHARS, MandarinHomophoneAugmenter, strip_tone
from scripts.v13_frontier.data_schema import (
    V13LeakageIndex,
    V13Record,
    save_v13_jsonl,
    stable_uid,
    validate_provenance,
)

# Stopwords & particles never replaced by emojis so syntax stays natural
_EMOJI_SKIP_CHARS = frozenset(STOP_CHARS) | frozenset(
    "很太最都也就还又再真好大中小老新多少前后左右上下内外里边儿啊吧呢嘛呀哦啦哈"
    "不没无非别莫要会能可以应该必须觉得认为可能好像其实但是因为所以如果虽然"
)

# Punctuation/clause splitter for short colloquial clause cropping (matching SCCD/ToxiCloakCN len)
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
_SUBCLAUSE_SPLIT_RE = re.compile(r"[，,、：:]+")

# General Mandarin colloquial suffixes & wrappers (applied symmetrically to sf=1 AND sf=0!)
COLLOQUIAL_SUFFIXES = (
    "儿", "吧", "啊", "呀", "呢", "呗", "嘛", "啦", "儿吧", "儿啊", "吧真是",
)
SHORT_HOSTILE_OR_BENIGN_FRAMES = (
    "真是个{x}",
    "真是个{x}吧",
    "简直就是{x}啊",
    "你可真是{x}啊",
    "纯纯的{x}吧",
    "妥妥的{x}啊",
    "真是个{x}儿吧",
    "活脱脱一个{x}啊",
)
CLAUSE_WRAP_PREFIXES = (
    "你可真是", "真是", "简直", "纯纯", "妥妥", "可真",
)
CLAUSE_WRAP_SUFFIXES = (
    "吧", "啊", "呀", "呢", "呗", "嘛", "儿吧", "儿啊",
)

# General benign everyday short phrases/epithets for symmetric frame-invariance negatives (sf=0)
# Strictly zero overlap with any eval/probe string; verified through V13LeakageIndex.
BENIGN_SHORT_NOUNS = (
    "小天才", "热心肠", "大善人", "实诚人", "干饭王", "开心果", "卷王", "社牛",
    "小机灵", "老实人", "好搭档", "靠谱队友", "细节控", "技术宅", "夜猫子", "早起鸟",
    "宝藏博主", "美食家", "段子手", "手残党", "佛系青年", "打工人", "熬夜冠军", "省钱达人",
    "咖啡续命人", "猫奴", "铲屎官", "运动健将", "理财能手", "收纳大师", "摄影小白", "手工达人",
    "好邻居", "热心市民", "文明乘客", "模范员工", "暖心学长", "认真同学", "敬业老师", "专业医生",
    "好厨师", "贴心朋友", "快乐小狗", "乖巧小猫", "阳光少年", "元气少女", "温柔姐姐", "稳重大哥",
)


def _digest_mod10(text: str) -> int:
    """Exact match to `zhtone/gemini_train.py:digest()` for zero-leakage SWSR train split."""
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % 10


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_clean_display_emoji(em: str) -> bool:
    """Keep single-glyph visual emojis; skip skin tones, flags, regional indicators, keycaps, notes."""
    if not em or len(em) > 3:
        return False
    cp0 = ord(em[0])
    # Skip skin-tone modifiers, regional indicators (flags), ASCII/keycaps, musical notes, arrows
    if 0x1F3FB <= cp0 <= 0x1F3FF:
        return False
    if 0x1F1E6 <= cp0 <= 0x1F1FF:
        return False
    if cp0 < 0x2600:
        return False
    if "\u20e3" in em:  # keycap digits
        return False
    # Keep faces, gestures, people, animals, food, objects, nature, symbols with crisp CLDR nouns
    return True


class CLDREmojiCloaker:
    """Algorithmic Hanzi -> Emoji substitution cloaker (100% Unicode-3.0 CLDR + MIT pinyin).

    Implements the general linguistic mechanisms of emoji cloaking (`e_kw` & `e_full`)
    without hardcoding a single test-set phrase:
      - Channel 1 (Semantic 2-char & 1-char): exact match against CLDR Chinese emoji names
        (e.g., `女人->👩`, `男人->👨`, `大便->💩`, `狗->🐕`, `猪->🐖`, `鬼->👻`, `脑->🧠`).
      - Channel 2 (Phonetic Mandarin Homophone): maps any content Hanzi's tone-stripped
        Mandarin pinyin to clean single-concept CLDR emojis whose CLDR name shares that
        syllable (e.g., `cao->🌿`, `ma->🐎`, `ji->🐔`, `zhu->🐖`, `gou->🐕`, `nao->🧠`).
    """

    def __init__(
        self,
        cldr_path: Path,
        pinyin_path: Path,
        common_chars: Optional[Set[str]] = None,
    ):
        self.word2_to_emoji: Dict[str, List[str]] = defaultdict(list)
        self.char1_to_emoji: Dict[str, List[str]] = defaultdict(list)
        self.pinyin_to_emoji: Dict[str, List[str]] = defaultdict(list)
        self.char_to_plain_py: Dict[str, str] = {}

        # Load MIT pinyin readings
        if pinyin_path.exists():
            line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
            for line in pinyin_path.read_text(encoding="utf-8").splitlines():
                m = line_re.match(line.strip())
                if not m:
                    continue
                ch = chr(int(m.group(1), 16))
                if common_chars is not None and ch not in common_chars:
                    continue
                pys = [p.strip() for p in m.group(2).split(",") if p.strip()]
                if pys:
                    self.char_to_plain_py[ch] = strip_tone(pys[0])

        # Load Unicode-3.0 CLDR Chinese emoji names
        cldr: Dict[str, str] = json.loads(cldr_path.read_text(encoding="utf-8"))
        # Also extract clean core single-char nouns from simple 2-char CLDR names like "狗脸"/"猪头"/"火鸡"/"大象"
        suffix_noun_strip = ("脸", "头", "子", "儿", "人")
        for em, name in cldr.items():
            if not _is_clean_display_emoji(em):
                continue
            name = name.strip()
            if not name or not all(_is_cjk(c) for c in name):
                continue
            if len(name) == 1:
                if name not in _EMOJI_SKIP_CHARS:
                    self.char1_to_emoji[name].append(em)
                    py = self.char_to_plain_py.get(name)
                    if py:
                        self.pinyin_to_emoji[py].append(em)
            elif len(name) == 2:
                self.word2_to_emoji[name].append(em)
                # E.g. "狗脸" -> "狗", "猪头" -> "猪", "猴子" -> "猴", "兔子" -> "兔"
                if name[1] in suffix_noun_strip and name[0] not in _EMOJI_SKIP_CHARS:
                    c0 = name[0]
                    if len(self.char1_to_emoji[c0]) < 3:
                        self.char1_to_emoji[c0].append(em)
                    py = self.char_to_plain_py.get(c0)
                    if py and len(self.pinyin_to_emoji[py]) < 4:
                        self.pinyin_to_emoji[py].append(em)

    def cloak(
        self,
        text: str,
        rng: np.random.Generator,
        *,
        mode: str = "kw",  # "kw" (1-2 edits, e_kw-like) or "full" (2-5 edits / ~28%, e_full-like)
        phonetic_prob: float = 0.55,
    ) -> Optional[str]:
        """Return an emoji-cloaked variant of `text`, or None if no valid substitution exists."""
        if not text or len(text) < 2:
            return None
        # Collect non-overlapping candidate spans: (start, end, emoji_pool, priority)
        spans: List[Tuple[int, int, List[str], int]] = []
        in_bracket = False
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            if ch == "[":
                in_bracket = True
                i += 1
                continue
            if ch == "]":
                in_bracket = False
                i += 1
                continue
            if in_bracket or not _is_cjk(ch):
                i += 1
                continue
            # Prefer exact 2-char CLDR word match (priority 3)
            if i + 2 <= n and text[i : i + 2] in self.word2_to_emoji:
                spans.append((i, i + 2, self.word2_to_emoji[text[i : i + 2]], 3))
                i += 2
                continue
            if ch not in _EMOJI_SKIP_CHARS:
                # Exact 1-char CLDR semantic match (priority 2)
                if ch in self.char1_to_emoji:
                    spans.append((i, i + 1, self.char1_to_emoji[ch], 2))
                else:
                    # Phonetic Mandarin homophone CLDR match (priority 1)
                    py = self.char_to_plain_py.get(ch)
                    if py and py in self.pinyin_to_emoji and float(rng.random()) < phonetic_prob:
                        spans.append((i, i + 1, self.pinyin_to_emoji[py], 1))
            i += 1

        if not spans:
            return None

        if mode == "kw":
            max_e = 1 if len(text) <= 8 else 2
            n_edits = min(len(spans), int(rng.integers(1, max_e + 1)))
            # Bias selection toward higher-priority semantic matches first
            weights = np.array([float(s[3] ** 2) for s in spans], dtype=np.float64)
            weights /= weights.sum()
            chosen_idx = rng.choice(len(spans), size=n_edits, replace=False, p=weights)
        else:
            target = max(2, min(6, int(round(len(text) * 0.28))))
            n_edits = min(len(spans), target)
            chosen_idx = rng.choice(len(spans), size=n_edits, replace=False)

        chosen = sorted([spans[int(k)] for k in chosen_idx], key=lambda x: x[0])
        out: List[str] = []
        cursor = 0
        for st, ed, pool, _ in chosen:
            if st < cursor:
                continue
            out.append(text[cursor:st])
            out.append(pool[int(rng.integers(0, len(pool)))])
            cursor = ed
        out.append(text[cursor:])
        res = "".join(out)
        return res if res != text else None


def extract_short_clauses(text: str, min_len: int = 8, max_len: int = 32) -> List[str]:
    """Extract punchy short colloquial clauses (`8-32 chars`) from longer COLD/SWSR posts."""
    t = str(text or "").strip()
    if min_len <= len(t) <= max_len:
        return [t]
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(t) if p.strip()]
    cands: List[str] = []
    for p in parts:
        if min_len <= len(p) <= max_len:
            cands.append(p)
        elif len(p) > max_len:
            subs = [s.strip() for s in _SUBCLAUSE_SPLIT_RE.split(p) if s.strip()]
            buf = ""
            for s in subs:
                cand = (buf + "，" + s) if buf else s
                if len(cand) <= max_len:
                    buf = cand
                else:
                    if min_len <= len(buf) <= max_len:
                        cands.append(buf)
                    buf = s if len(s) <= max_len else ""
            if min_len <= len(buf) <= max_len:
                cands.append(buf)
    # Deduplicate preserving order
    seen = set()
    out = []
    for c in cands:
        nc = norm(c)
        if nc and nc not in seen and sum(1 for ch in c if _is_cjk(ch)) >= 5:
            seen.add(nc)
            out.append(c)
    return out


_NON_EPITHET_STARTS = frozenset("我你他她它这那别不没请快滚去来把被让给就都还又在有是要说看听吃喝做")


def wrap_colloquial_frame(text: str, rng: np.random.Generator) -> Optional[str]:
    """Wrap a short utterance or epithet with general Mandarin erhua/modal-particle/framing syntax."""
    t = text.strip().rstrip("。！？!?,.，")
    if not t or len(t) > 26:
        return None
    # Short noun-like epithet (2-5 chars, doesn't start with pronoun/verb): apply framing templates or erhua/particle
    if 2 <= len(t) <= 5 and t[0] not in _NON_EPITHET_STARTS:
        r = float(rng.random())
        if r < 0.60:
            tpl = SHORT_HOSTILE_OR_BENIGN_FRAMES[int(rng.integers(0, len(SHORT_HOSTILE_OR_BENIGN_FRAMES)))]
            return tpl.format(x=t)
        suf = COLLOQUIAL_SUFFIXES[int(rng.integers(0, len(COLLOQUIAL_SUFFIXES)))]
        if t.endswith(suf[-1]):
            return None
        return t + suf
    # Clause / phrase (3-26 chars): append natural erhua/modal particle suffix (and light intensifying prefix if valid)
    suf = CLAUSE_WRAP_SUFFIXES[int(rng.integers(0, len(CLAUSE_WRAP_SUFFIXES)))]
    if t[-1] in "吧啊呀呢呗嘛啦儿":
        return None
    if len(t) <= 14 and float(rng.random()) < 0.25 and t.startswith(("个", "一个", "大", "小", "老", "真", "纯")):
        pref = "你可真是" if not t.startswith("真") else "你可"
        return f"{pref}{t}{suf}"
    return f"{t}{suf}"


def _score_texts_with_teacher(
    ckpt_dir: Path,
    texts: Sequence[str],
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score standalone texts with a 100% commercial-clean GeminiPredictor -> (p_surf, p_impl)."""
    import torch
    from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs

    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        batch_size = min(batch_size, 32)  # Keep local Mac unified RAM strictly light
    else:
        device = "cpu"
        batch_size = min(batch_size, 32)
    pred = GeminiPredictor(str(ckpt_dir), device=device)
    net = pred.net
    tok = pred.tok
    dev = pred.device
    max_len = int(pred.meta.get("max_length", 160))
    cldr = bool(pred.meta.get("cldr_emoji", False))
    n = len(texts)
    packed = pack_batch_inputs(
        tok, list(texts), [""] * n, [[]] * n, max_len=max_len, is_event=[False] * n, cldr_emoji=cldr
    )
    order = np.argsort([len(x[0]) for x in packed])
    surf_logits = np.zeros((n,), dtype=np.float32)
    host_logits = np.zeros((n,), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            bt = collate_packed([packed[i] for i in idx], dev)
            res = net(*bt)
            hl = res[2].float().cpu().numpy()
            host_logits[idx] = hl[:, 0] if hl.ndim == 2 else hl.reshape(-1)
            if net.has_surface_head:
                surf_logits[idx] = res[3].float().cpu().numpy().reshape(-1)
            if dev.type == "mps" and (start // batch_size) % 20 == 0:
                torch.mps.empty_cache()

    cal = pred.meta.get("calibration") or {}
    sa_s = cal.get("surface_hostile", {}).get("standalone", [1.0, 0.0])
    sa_h = cal.get("hostility", {}).get("standalone", [1.0, 0.0])
    p_surf = 1.0 / (1.0 + np.exp(-np.clip(sa_s[0] * surf_logits + sa_s[1], -30.0, 30.0)))
    p_impl = 1.0 / (1.0 + np.exp(-np.clip(sa_h[0] * host_logits + sa_h[1], -30.0, 30.0)))
    del pred, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    return p_surf, p_impl


def build_zero_nc_parity_pack(
    *,
    teacher_ckpt: Optional[Path],
    seed: int = 202612,
    surf_thresh: float = 0.65,
    max_surf_pos: int = 2200,
    max_benign_ctrl: int = 2200,
    max_frame_per_side: int = 1200,
    max_emoji_per_side: int = 1200,
    max_heavy_homo_per_side: int = 1200,
    shingle_k: int = 16,
) -> Tuple[List[V13Record], Dict]:
    """Assemble the complete 100% Commercial-Clean Zero-NC Parity Pack with 0/0 leakage check."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    data_root = ROOT / "data"

    # Commercial-clean augmenters ONLY (0 NC vocab!)
    clean_common = collect_commercial_clean_common_chars(data_root, max_chars=3000)
    homo_aug = MandarinHomophoneAugmenter(data_root / "pinyin.txt", data_root / "raw", common_chars=clean_common)
    ids_file = data_root / "ids.txt"
    glyph_aug = (
        AlgorithmicIDSGlyphAugmenterV12(ids_file, data_root, pinyin_file=data_root / "pinyin.txt", max_common_chars=3000)
        if ids_file.exists()
        else None
    )
    emoji_cloaker = CLDREmojiCloaker(ROOT / "zhtone/cldr_emoji_zh.json", data_root / "pinyin.txt", common_chars=clean_common)

    raw_records: List[V13Record] = []
    stats_pre: Counter = Counter()

    # =========================================================================
    # PILLAR 1: Direct Natural Anti-Bias Negatives from Apache-2.0 COLD CL-v2 Train
    # (Replaces ToxiCN `reporting` 425 rows with ~1,203 natural Apache-2.0 anti-bias rows!)
    # =========================================================================
    cold_path = ROOT / "reports/v12_exp/cl_v2_data/train_clean_v2.csv"
    cold_rows: List[Dict[str, str]] = []
    if cold_path.exists():
        with open(cold_path, encoding="utf-8-sig") as f:
            cold_rows = list(csv.DictReader(f))

    antibias_negs = [
        r for r in cold_rows
        if r.get("cl_action") in ("keep_verified_antibias_neg", "keep_hard_antibias_neg")
        and r.get("label") == "0"
    ]
    clean_negs = [r for r in cold_rows if r.get("cl_action") == "keep_neg" and r.get("label") == "0"]
    keep_pos = [r for r in cold_rows if r.get("cl_action") == "keep_pos" and r.get("label") == "1"]

    for r in antibias_negs:
        txt = str(r.get("TEXT", "")).strip()
        topic = str(r.get("topic", "general")).strip()
        if not txt:
            continue
        uid = stable_uid("znc_ab", "", txt, f"cold_antibias_{topic}")
        raw_records.append(V13Record(
            uid=uid, group=uid, source="v13_llm_cf",
            subtype=f"znc_cold_antibias_neg_{topic}", domain="standalone",
            previous="", reply=txt, hostility=0, is_surface=0, sarcasm=-1,
            row_w=1.25 if r.get("cl_action") == "keep_hard_antibias_neg" else 1.0,
            license="Apache-2.0", provenance="thu-coai/COLD:train_clean_v2|Apache-2.0",
        ))
        stats_pre["pillar1_cold_antibias_full"] += 1
        # Add 1 punchy short clause crop when the sentence is long (matches SCCD/ToxiCloakCN length!)
        if len(txt) > 36:
            clauses = extract_short_clauses(txt, 10, 34)
            if clauses:
                cl = clauses[0]
                uid_c = stable_uid("znc_abc", "", cl, f"cold_antibias_crop_{topic}")
                raw_records.append(V13Record(
                    uid=uid_c, group=uid, source="v13_llm_cf",
                    subtype=f"znc_cold_antibias_crop_{topic}", domain="standalone",
                    previous="", reply=cl, hostility=0, is_surface=0, sarcasm=-1,
                    row_w=1.0,
                    license="Apache-2.0", provenance="thu-coai/COLD:train_clean_v2|Apache-2.0",
                ))
                stats_pre["pillar1_cold_antibias_crop"] += 1

    # =========================================================================
    # PILLAR 2: Direct Natural Surface-Hostile Positives (COLD CL-v2 + MIT SWSR Train ONLY)
    # + Short-Clause Crops (replaces ToxiCN `explicit` natural `y[:,6]=1` supervision!)
    # =========================================================================
    swsr_path = ROOT / "reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv"
    swsr_train_pos: List[Dict[str, str]] = []
    swsr_train_neg: List[Dict[str, str]] = []
    swsr_wb_map: Dict[str, str] = {}
    wb_path = data_root / "swsr/SexWeibo.csv"
    if wb_path.exists():
        with open(wb_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                wid = str(r.get("weibo_id", "")).strip()
                if wid:
                    swsr_wb_map[wid] = str(r.get("weibo_text", "")).strip()
    if swsr_path.exists():
        with open(swsr_path, encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f)):
                wid = str(r.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
                # STRICT train-only guard matching `gemini_train.py` (0=cal, 1=select, 2..9=train)
                if _digest_mod10(wid) < 2:
                    continue
                if r.get("label") == "1" and r.get("cl_action") == "keep_sexist_pos":
                    swsr_train_pos.append(r)
                elif r.get("label") == "0" and r.get("cl_action") == "keep_clean_neg":
                    swsr_train_neg.append(r)

    # Candidate natural positives to score for high-precision surface-hostile (`y[:,6]=1`) promotion
    nat_pos_cands: List[Tuple[str, str, str, str, str]] = []  # (text, prev, lic, prov, tag)
    for r in keep_pos:
        t = str(r.get("TEXT", "")).strip()
        if t:
            nat_pos_cands.append((t, "", "Apache-2.0", "thu-coai/COLD:train_clean_v2|Apache-2.0", f"cold_{r.get('topic','gen')}"))
    for r in swsr_train_pos:
        t = str(r.get("comment_text", "")).strip()
        if t:
            wid = str(r.get("weibo_id", "")).strip()
            nat_pos_cands.append((t, swsr_wb_map.get(wid, ""), "MIT", "aggiejiang/SWSR:SexComment_clean_v2|MIT", "swsr"))

    promoted_surf_nat: List[Tuple[str, str, str, str, str, float]] = []
    if teacher_ckpt is not None and teacher_ckpt.exists() and nat_pos_cands:
        print(f"[Pillar 2] Scoring {len(nat_pos_cands):,} commercial-clean natural positives with {teacher_ckpt}...", flush=True)
        p_surf, p_impl = _score_texts_with_teacher(teacher_ckpt, [x[0] for x in nat_pos_cands])
        scored = [(*cand, float(ps), float(pi)) for cand, ps, pi in zip(nat_pos_cands, p_surf, p_impl)]
        # Keep rows where the commercial-clean teacher strongly confirms explicit surface hostility
        scored.sort(key=lambda x: x[5], reverse=True)
        for text, prev, lic, prov, tag, ps, pi in scored:
            if ps >= surf_thresh and len(promoted_surf_nat) < max_surf_pos:
                promoted_surf_nat.append((text, prev, lic, prov, tag, ps))
        print(
            f"[Pillar 2] Promoted {len(promoted_surf_nat):,} natural commercial sf+=1 rows "
            f"(p_surf >= {surf_thresh:.2f}, max_p={scored[0][5]:.3f})",
            flush=True,
        )
    else:
        # Fallback without teacher ckpt: use CL-v2 `p_surf_ens >= 0.45` + SWSR `surface_pos`
        for r in keep_pos:
            if float(r.get("p_surf_ens", 0.0) or 0.0) >= 0.45:
                t = str(r.get("TEXT", "")).strip()
                if t:
                    promoted_surf_nat.append((t, "", "Apache-2.0", "thu-coai/COLD:train_clean_v2|Apache-2.0", f"cold_{r.get('topic','gen')}", float(r["p_surf_ens"])))
        for r in swsr_train_pos:
            if r.get("host_routing") == "surface_pos":
                t = str(r.get("comment_text", "")).strip()
                if t:
                    wid = str(r.get("weibo_id", "")).strip()
                    promoted_surf_nat.append((t, swsr_wb_map.get(wid, ""), "MIT", "aggiejiang/SWSR:SexComment_clean_v2|MIT", "swsr", 0.80))

    # Emit promoted natural sf+=1 rows (+ short clause crops scored if long)
    short_surf_texts: List[Tuple[str, str, str]] = []  # (text, lic, prov) for downstream cloaking/framing
    for text, prev, lic, prov, tag, ps in promoted_surf_nat:
        uid = stable_uid("znc_sfp", "", text, f"nat_surf_{tag}")
        raw_records.append(V13Record(
            uid=uid, group=uid, source="v13_llm_cf",
            subtype=f"znc_nat_surf_pos_{tag}", domain="standalone",
            previous="", reply=text, hostility=1, is_surface=1, sarcasm=-1,
            soft_y=round(ps, 4), row_w=1.0,
            license=lic, provenance=prov,
        ))
        stats_pre["pillar2_nat_surf_pos"] += 1
        if len(text) <= 34:
            short_surf_texts.append((text, lic, prov))
        else:
            # Take shortest punchy clause (only if teacher confirms or <= 32 chars)
            clauses = extract_short_clauses(text, 8, 32)
            if clauses:
                short_surf_texts.append((clauses[0], lic, prov))

    # If we have teacher_ckpt, verify cropped clauses from long COLD/SWSR posts so we NEVER mislabel a benign clause!
    long_crop_cands = []
    for text, prev, lic, prov, tag, ps in promoted_surf_nat:
        if len(text) > 34:
            for cl in extract_short_clauses(text, 8, 32)[:2]:
                long_crop_cands.append((cl, lic, prov, tag))
    verified_short_surf_crops: List[Tuple[str, str, str, str]] = []
    if teacher_ckpt is not None and teacher_ckpt.exists() and long_crop_cands:
        ps_cl, _ = _score_texts_with_teacher(teacher_ckpt, [x[0] for x in long_crop_cands])
        for (cl, lic, prov, tag), ps in zip(long_crop_cands, ps_cl):
            if float(ps) >= surf_thresh:
                verified_short_surf_crops.append((cl, lic, prov, tag))
                uid = stable_uid("znc_sfc", "", cl, f"nat_surf_crop_{tag}")
                raw_records.append(V13Record(
                    uid=uid, group=uid, source="v13_llm_cf",
                    subtype=f"znc_nat_surf_crop_{tag}", domain="standalone",
                    previous="", reply=cl, hostility=1, is_surface=1, sarcasm=-1,
                    soft_y=round(float(ps), 4), row_w=1.0,
                    license=lic, provenance=prov,
                ))
                stats_pre["pillar2_nat_surf_crop"] += 1
        # Keep only verified short surface texts for cloaking/framing!
        short_surf_texts = [(t, l, p) for t, _, l, p, _, _ in promoted_surf_nat if len(t) <= 34] + [
            (cl, l, p) for cl, l, p, _ in verified_short_surf_crops
        ]

    # Matched natural short benign controls (`sf=0, host=0`) from COLD clean_negs + SWSR clean_negs
    nat_benign_short: List[Tuple[str, str, str]] = []
    py_rng.shuffle(clean_negs)
    py_rng.shuffle(swsr_train_neg)
    for r in clean_negs:
        t = str(r.get("TEXT", "")).strip()
        if 6 <= len(t) <= 34:
            nat_benign_short.append((t, "Apache-2.0", "thu-coai/COLD:train_clean_v2|Apache-2.0"))
        elif len(t) > 34:
            cls = extract_short_clauses(t, 8, 30)
            if cls:
                nat_benign_short.append((cls[0], "Apache-2.0", "thu-coai/COLD:train_clean_v2|Apache-2.0"))
        if len(nat_benign_short) >= max_benign_ctrl // 2:
            break
    for r in swsr_train_neg:
        t = str(r.get("comment_text", "")).strip()
        if 6 <= len(t) <= 34:
            nat_benign_short.append((t, "MIT", "aggiejiang/SWSR:SexComment_clean_v2|MIT"))
        elif len(t) > 34:
            cls = extract_short_clauses(t, 8, 30)
            if cls:
                nat_benign_short.append((cls[0], "MIT", "aggiejiang/SWSR:SexComment_clean_v2|MIT"))
        if len(nat_benign_short) >= max_benign_ctrl:
            break

    # Add natural benign short controls directly to balance promoted natural sf+=1
    n_ben_emit = min(len(nat_benign_short), max(600, len(promoted_surf_nat) // 2))
    for t, lic, prov in nat_benign_short[:n_ben_emit]:
        uid = stable_uid("znc_nbn", "", t, "nat_short_benign")
        raw_records.append(V13Record(
            uid=uid, group=uid, source="v13_llm_cf",
            subtype="znc_nat_short_benign", domain="standalone",
            previous="", reply=t, hostility=0, is_surface=0, sarcasm=-1,
            row_w=1.0, license=lic, provenance=prov,
        ))
        stats_pre["pillar2_nat_short_benign"] += 1

    # Also gather commercial-clean contrastive surface-hostile (`sf=1`) & benign (`sf=0`) short utterances
    # from `zhtone/yanwai_v12_synth.py` (Apache-2.0) to ensure high-density short cloaking & framing!
    from zhtone.yanwai_v12_synth import build_yanwai_v12_rows
    from zhtone.gemini_train import SURFACE_HOSTILE_SUBTYPES_V12

    v12_con_rows = build_yanwai_v12_rows(include_social_v6=True)
    con_surf_pos: List[Tuple[str, str, str]] = []
    con_benign: List[Tuple[str, str, str]] = []
    for r in v12_con_rows:
        t = r.reply.strip()
        if not t or len(t) > 32:
            continue
        if r.subtype in SURFACE_HOSTILE_SUBTYPES_V12:
            con_surf_pos.append((t, "Apache-2.0", "yanwai/v12_synth+cloak_v13|Apache-2.0"))
        elif r.hostility == 0:
            con_benign.append((t, "Apache-2.0", "yanwai/v12_synth+cloak_v13|Apache-2.0"))

    # Combined short pools (natural promoted + commercial contrastive)
    all_short_pos = list(short_surf_texts) + con_surf_pos
    all_short_neg = list(nat_benign_short) + con_benign
    py_rng.shuffle(all_short_pos)
    py_rng.shuffle(all_short_neg)

    # =========================================================================
    # PILLAR 3: Algorithmic Emoji-Substitution Cloaking (`e_kw` 50% + `e_full` 50%, 1:1 Balanced!)
    # =========================================================================
    def _emit_emoji_views(pool: Sequence[Tuple[str, str, str]], is_pos: bool, budget: int) -> None:
        half = budget // 2
        for pass_mode, mode_cap in (("kw", half), ("full", budget - half)):
            emitted = 0
            for txt, lic, prov in pool:
                if emitted >= mode_cap:
                    break
                if len(txt) < 5:
                    continue
                cloaked = emoji_cloaker.cloak(txt, rng, mode=pass_mode)
                if not cloaked:
                    continue
                tag = f"znc_emoji_{pass_mode}_{'pos' if is_pos else 'neg'}"
                uid = stable_uid("znc_em", "", cloaked, tag)
                raw_records.append(V13Record(
                    uid=uid, group=uid, source="v13_llm_cf",
                    subtype=tag, domain="standalone",
                    previous="", reply=cloaked,
                    hostility=1 if is_pos else 0,
                    is_surface=1 if is_pos else 0,
                    sarcasm=-1, row_w=1.0,
                    license=lic, provenance=f"{prov}+unicode-cldr-3.0",
                ))
                stats_pre[f"pillar3_{tag}"] += 1
                emitted += 1

    _emit_emoji_views(all_short_pos, is_pos=True, budget=max_emoji_per_side)
    _emit_emoji_views(all_short_neg, is_pos=False, budget=max_emoji_per_side)

    # =========================================================================
    # PILLAR 4: Heavy-Mix Commercial Homophone + 7321-IDS Glyph Cloaking (1:1 Balanced!)
    # Mirrors `v10_curriculum` heavy-mix rates (`0.30..0.55`, 2..8 edits) on short text!
    # =========================================================================
    def _emit_heavy_cloak_views(pool: Sequence[Tuple[str, str, str]], is_pos: bool, budget: int) -> None:
        emitted = 0
        for pass_i in range(2):
            for txt, lic, prov in pool:
                if emitted >= budget:
                    return
                r_draw = float(rng.random())
                if r_draw < 0.65 or glyph_aug is None:
                    # Heavy/mid Mandarin homophone substitution (`h_kw` / `h_full` curriculum)
                    if r_draw < 0.30:
                        cloaked = homo_aug.perturb(txt, rng, min_edits=2, max_edits=8, rate=0.52, same_tone_prob=0.45)
                        kind = "heavy_homo"
                    else:
                        cloaked = homo_aug.perturb(txt, rng, min_edits=1, max_edits=5, rate=0.32, same_tone_prob=0.55)
                        kind = "mid_homo"
                else:
                    cloaked = glyph_aug.perturb_glyph(
                        txt, rng, min_edits=1, max_edits=4, rate=0.30, is_benign_short_guard=(not is_pos)
                    )
                    kind = "ids_glyph"
                if not cloaked or cloaked == txt:
                    continue
                tag = f"znc_{kind}_{'pos' if is_pos else 'neg'}"
                uid = stable_uid("znc_hc", "", cloaked, tag)
                raw_records.append(V13Record(
                    uid=uid, group=uid, source="v13_llm_cf",
                    subtype=tag, domain="standalone",
                    previous="", reply=cloaked,
                    hostility=1 if is_pos else 0,
                    is_surface=1 if is_pos else 0,
                    sarcasm=-1, row_w=1.0,
                    license=lic, provenance=f"{prov}+mit-pinyin+ids",
                ))
                stats_pre[f"pillar4_{tag}"] += 1
                emitted += 1

    _emit_heavy_cloak_views(all_short_pos, is_pos=True, budget=max_heavy_homo_per_side)
    _emit_heavy_cloak_views(all_short_neg, is_pos=False, budget=max_heavy_homo_per_side)

    # =========================================================================
    # PILLAR 5: Colloquial Suffix / Erhua / Modal-Particle & Frame Invariance (1:1 `sf=1` vs `sf=0`)
    # Cures `v13_extra`'s `1,187:1` `sf=0:sf=1` framing skew (`真是/吧/啊/儿`)!
    # =========================================================================
    def _emit_frame_views(pool: Sequence[Tuple[str, str, str]], is_pos: bool, budget: int) -> None:
        emitted = 0
        # Also include benign short nouns for symmetric short-epithet frames (`你可真是小天才啊` vs `sf=1`)
        work_pool = list(pool)
        if not is_pos:
            for bn in BENIGN_SHORT_NOUNS:
                for _ in range(4):
                    work_pool.append((bn, "Apache-2.0", "yanwai/cloak_aug_v13_frame_ctrl|Apache-2.0"))
        py_rng.shuffle(work_pool)
        for pass_i in range(3):
            for txt, lic, prov in work_pool:
                if emitted >= budget:
                    return
                base = txt
                # Half the time apply homophone/emoji cloak BEFORE wrapping in colloquial frame
                # so the model learns frame invariance over BOTH plain AND cloaked slurs/benigns!
                if pass_i >= 1:
                    c_draw = float(rng.random())
                    if c_draw < 0.45:
                        c = homo_aug.perturb(base, rng, min_edits=1, max_edits=3, rate=0.35, same_tone_prob=0.50)
                        if c:
                            base = c
                    elif c_draw < 0.70:
                        c = emoji_cloaker.cloak(base, rng, mode="kw")
                        if c:
                            base = c
                wrapped = wrap_colloquial_frame(base, rng)
                if not wrapped:
                    continue
                tag = f"znc_frame_{'pos' if is_pos else 'neg'}"
                uid = stable_uid("znc_fr", "", wrapped, tag)
                raw_records.append(V13Record(
                    uid=uid, group=uid, source="v13_llm_cf",
                    subtype=tag, domain="standalone",
                    previous="", reply=wrapped,
                    hostility=1 if is_pos else 0,
                    is_surface=1 if is_pos else 0,
                    sarcasm=-1, row_w=1.0,
                    license=lic, provenance=prov,
                ))
                stats_pre[f"pillar5_{tag}"] += 1
                emitted += 1

    _emit_frame_views(all_short_pos, is_pos=True, budget=max_frame_per_side)
    _emit_frame_views(all_short_neg, is_pos=False, budget=max_frame_per_side)

    # =========================================================================
    # EXHAUSTIVE ZERO-LEAKAGE & COMMERCIAL-CLEAN PROVENANCE GATE (`0/0` OVERLAP)
    # =========================================================================
    for r in raw_records:
        err = validate_provenance(r.license, r.provenance)
        if err:
            raise ValueError(f"Provenance check failed on {r.uid}: {err}")

    print(f"[Zero-NC Pack] Filtering {len(raw_records):,} candidates through V13LeakageIndex (shingle_k={shingle_k})...", flush=True)
    idx = V13LeakageIndex(root=ROOT, shingle_k=shingle_k)
    clean_records, leak_rep = idx.filter_records(raw_records, drop_pair_on_hit=False, deduplicate=True)
    py_rng.shuffle(clean_records)

    sf1 = sum(1 for r in clean_records if r.is_surface == 1)
    sf0 = sum(1 for r in clean_records if r.is_surface == 0)
    lens = [len(r.reply) for r in clean_records]
    summary = {
        "n_raw": len(raw_records),
        "n_clean": len(clean_records),
        "dropped": leak_rep["dropped_count"],
        "drop_reasons": leak_rep["drop_reasons"],
        "sf1_count": sf1,
        "sf0_count": sf0,
        "sf1_ratio": round(sf1 / max(1, len(clean_records)), 4),
        "reply_len_p25_50_75_90": [round(float(x), 1) for x in np.percentile(lens, [25, 50, 75, 90])] if lens else [],
        "subtype_counts": dict(Counter(r.subtype for r in clean_records)),
        "license_counts": dict(Counter(r.license for r in clean_records)),
        "pre_filter_counts": dict(stats_pre),
    }
    return clean_records, summary


def run_dry_test() -> None:
    data_root = ROOT / "data"
    clean_common = collect_commercial_clean_common_chars(data_root, max_chars=3000)
    cloaker = CLDREmojiCloaker(ROOT / "zhtone/cldr_emoji_zh.json", data_root / "pinyin.txt", common_chars=clean_common)
    rng = np.random.default_rng(42)
    print(f"[DRY-RUN] CLDR Emoji Cloaker loaded: word2={len(cloaker.word2_to_emoji)}, char1={len(cloaker.char1_to_emoji)}, pinyin={len(cloaker.pinyin_to_emoji)}")
    assert len(cloaker.char1_to_emoji) >= 80, "Expected rich 1-char CLDR emoji map"
    assert len(cloaker.pinyin_to_emoji) >= 60, "Expected rich pinyin CLDR emoji map"
    samples = [
        "这人说话不过脑子像头猪",
        "今天去爬山喝茶吃西瓜",
        "别在这装大尾巴狼了",
    ]
    for s in samples:
        ck_kw = cloaker.cloak(s, rng, mode="kw")
        ck_full = cloaker.cloak(s, rng, mode="full")
        fr = wrap_colloquial_frame(s[:5], rng)
        print(f"  orig={s!r} -> e_kw={ck_kw!r} | e_full={ck_full!r} | frame={fr!r}")
        assert ck_kw is not None and ck_kw != s
    print("[DRY-RUN] PASS (CLDR Emoji Cloaker + Colloquial Frame Augmenter validated)!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", default="checkpoints_v12_exp/yanwai-v12-lite-c2",
                    help="100% commercial-clean teacher ckpt for natural surface-hostile promotion")
    ap.add_argument("--surf-thresh", type=float, default=0.65)
    ap.add_argument("--max-surf-pos", type=int, default=2200)
    ap.add_argument("--max-benign-ctrl", type=int, default=2200)
    ap.add_argument("--max-frame-per-side", type=int, default=1200)
    ap.add_argument("--max-emoji-per-side", type=int, default=1200)
    ap.add_argument("--max-heavy-homo-per-side", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--out", default="reports/v13_exp/zero_nc_parity_pack.jsonl")
    ap.add_argument("--audit-out", default="reports/v13_exp/zero_nc_parity_pack_audit.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_test()
        return

    t_ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else None
    if t_ckpt and not t_ckpt.is_absolute():
        t_ckpt = ROOT / t_ckpt
    recs, summary = build_zero_nc_parity_pack(
        teacher_ckpt=t_ckpt,
        seed=args.seed,
        surf_thresh=args.surf_thresh,
        max_surf_pos=args.max_surf_pos,
        max_benign_ctrl=args.max_benign_ctrl,
        max_frame_per_side=args.max_frame_per_side,
        max_emoji_per_side=args.max_emoji_per_side,
        max_heavy_homo_per_side=args.max_heavy_homo_per_side,
    )
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    save_v13_jsonl(recs, out_p)

    aud_p = Path(args.audit_out)
    if not aud_p.is_absolute():
        aud_p = ROOT / aud_p
    aud_p.parent.mkdir(parents=True, exist_ok=True)
    aud_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {len(recs):,} 100% Commercial-Clean Zero-NC Parity rows -> {out_p}", flush=True)
    print(f"       sf=1: {summary['sf1_count']:,} ({summary['sf1_ratio']*100:.1f}%) | sf=0: {summary['sf0_count']:,} | len p25/50/75/90={summary['reply_len_p25_50_75_90']}", flush=True)
    print(f"       Audit -> {aud_p}", flush=True)


if __name__ == "__main__":
    main()
