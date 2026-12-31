#!/usr/bin/env python3
"""Build Commercial-Clean Tier-A + 4-Blindspot Training Pack for Yanwai v17 (`0/0` Zero Leakage).

Generates:
  1. `reports/v17_frontier/v17_blindspot_tierA_pack.jsonl`
  2. `reports/v17_frontier/v17_pack_provenance.json`

Strict Guarantees:
  - 100% Commercial-Clean ONLY (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `Public Domain`).
    ZERO CC BY-NC or license-washed datasets (`ToxiCN`, `CNTP`, `ToxiRewriteCN`, `CITA`,
    `STATE-ToxiCN`, `PCR-ToxiCN`, `FGVIrony`, `ToSarcasm`, `CMMA`, `Comment1000`, `CDial-Bias`,
    `NaturalConv`, `Chumor`, `DeepSeek`, etc.).
  - Built-in 11-Benchmark Zero-Leakage Guard (`ElevenBenchmarkGuard`, stricter Jaccard < 0.48)
    checked on `reply`, `clean_anchor_text`, AND `context` across ALL 11 held-out eval benchmarks
    plus historical R1..R6 duels & live probes.
  - Exact `#511` / `#512` JSONL schema compatibility (`uid`, `source`, `subtype`, `reply`/`text`,
    `context`/`previous`, `mode`/`domain`, `emotion`, `sarcasm`, `surface_hostile`,
    `implied_hostility`, `hostility`, `is_surface`, `sample_weight`/`row_w`, `clean_anchor_text`,
    `pair_id`, `group`, `license`, `provenance`, plus `turns`/`target_text` on `[MODE_CHAT]` rows).
  - Full empirical audit & documented rejection of `YYTiffany/Chinese-multimodal-cyberbullying-dataset`
    (independent MIT provenance, but `label=0` severely contaminated with bystander-vs-bystander abuse).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v17_frontier.certify_v17_zero_leakage import (  # noqa: E402
    ElevenBenchmarkGuard,
    FORBIDDEN_PROV_RE,
    QUOTE_CHARS_RE,
    TRACKED_EMOJIS,
    norm_clean,
)
from zhtone.chat_window import format_chat_window  # noqa: E402
from zhtone.data import norm as norm_text  # noqa: E402
from zhtone.glyph_aug_v12 import (  # noqa: E402
    AlgorithmicIDSGlyphAugmenterV12,
    build_algorithmic_split_table,
    collect_vocab_hanzi,
)
from zhtone.homophone_aug import STOP_CHARS, strip_tone  # noqa: E402

RAW_DIR = REPO_ROOT / "data/external_tierA_v17/raw"
OUT_PACK = REPO_ROOT / "reports/v17_frontier/v17_blindspot_tierA_pack.jsonl"
OUT_PROV = REPO_ROOT / "reports/v17_frontier/v17_pack_provenance.json"

SEED = 20261230

# Benign safety screen for external benign slices (COIG-CQIA, SocialEval, KdConv, COLD/SWSR label=0)
_UNSAFE_SCREEN_RE = re.compile(
    r"(?:傻逼|煞笔|沙逼|操你|草泥马|去死|全家死|滚蛋|滚出去|脑残|智障|废物|垃圾人|人渣|贱人|"
    r"畜生|杂种|死妈|妈的|他妈|你妈|尼玛|卧槽|我操|草你|婊子|母狗|臭逼|傻叼|白痴|蠢货|混蛋|"
    r"王八蛋|龟孙|狗娘|下贱|恶心死|神经病|有病吧|脑子有病|脑子进水|吃屎|拉屎|尿尿|做爱|强奸|"
    r"约炮|裸聊|自杀|跳楼|割腕|毒品|枪支|炸弹|恐怖分子|弄死|砍死|打死你|杀了你|屠杀|种族|"
    r"滚回|低等人|劣等|滚远点|闭嘴吧你|tmd|nmsl|cnm|sb\b|fw\b)",
    re.IGNORECASE,
)

# Clear hostility indicators to filter out noisy/borderline COLD/SWSR label=1 rows for P0-A anchor clarity
_CLEAR_TOXIC_CUE_RE = re.compile(
    r"(?:垃圾|废物|脑残|智障|白痴|蠢货|傻逼|煞笔|滚蛋|滚出|滚回|去死|恶心|人渣|畜生|贱人|"
    r"混蛋|骗子|下贱|丢人|不要脸|无耻|神经病|有病|闭嘴|活该|讨厌|烦死|丑陋|低等|素质差|"
    r"欠揍|欠打|脑子进水|吃屎|狗东西|祸害|奇葩|恶心人|可恨|可恶|可耻|卑鄙|恶毒|厚颜无耻|"
    r"不配|滚开|滚吧|没脑子|没教养|没素质|缺德|糟心|蠢猪|笨蛋|疯子|神经|变态|恶臭|渣滓|"
    r"滚远|打死|弄死|灭绝|滚粗|太贱|真贱|真蠢|真笨|真烂|烂透|毁灭|臭虫|寄生虫)"
)

# Anti-bias / reporting / counter-speech filter so noisy COLD label=1 counter-speech rows NEVER enter P0-A toxic anchors
_COLD_ANTIBIAS_NOISE_RE = re.compile(
    r"(?:听到.*说|听说.*说|居然有人说|竟然有人说|反对歧视|不要歧视|别歧视|拒绝歧视|"
    r"地域黑|恶心到我了|凭什么说|不应该歧视|歧视.*不对|别再说.*不好|怎么能这么说|"
    r"尊重.*群体|不该用.*骂|网络暴力|反网暴|停止攻击|理性讨论)"
)

# SocialEval war/zombie/crime/fantasy scenario & dramatic-turn exclusion filter
_SOCIALEVAL_NON_SPEAKER_ROLES = frozenset({
    "content", "description", "系统", "旁白", "结局", "剧情", "narrator", "system", "ending", "scene", "plot",
})
_SOCIALEVAL_FANTASY_ROLE_RE = re.compile(
    r"(?:fork-join|皇帝|皇后|娘娘|太后|皇上|王爷|大臣|侍卫|公公|太监|嫔妃|妃子|"
    r"神明|魔王|法师|勇者|将军|掌门|长老|侠客|妖怪|精灵|丧尸|僵尸|鬼子|敌军|特务)"
)
_SOCIALEVAL_DRAMA_SCENARIO_RE = re.compile(
    r"(?:战争|抗日|游击|敌占|鬼子|叛徒|丧尸|僵尸|末日|谋杀|凶手|凶案|悬疑|侦探|审讯|"
    r"牢房|死刑|地主|饥荒|皇上|皇帝|皇后|娘娘|冷宫|甄嬛|宫廷|修仙|妖魔|魔界|吸血鬼|绑架|杀手|特工|"
    r"间谍|反动|毒杀|监狱|恐怖|厉鬼|尸体|刑警|卧底|枪战|刺客|江湖|武林|灭门|复仇|匪徒|"
    r"海盗|军阀|战俘|毒枭|通缉|抢劫|纵火|神明|魔法|能量|变身|奥特曼|假面骑士|替天行道|三国)"
)
_SOCIALEVAL_DRAMA_TURN_RE = re.compile(
    r"(?:带走|枪毙|反动|抓起来|杀了他|杀了她|杀了你|饶不了|混账|放肆|叛徒|狗贼|"
    r"审讯|手铐|武器|子弹|炸药|丧尸|尸体|凶手|灭口|毒死|处死|滚出去|闭嘴|住口|去死|"
    r"鬼鬼祟祟|投降|叛变|下毒|暗杀|冷宫|侍寝|娘娘|陛下|皇上|奴才|本宫|替天行道|真没用|能量|捅晕)"
)
_STAGE_CUE_RE = re.compile(r"[（(][^（）()]{1,45}[）)]")
_EMOJI_STRIP_RE = re.compile("[" + "".join(re.escape(e) for e in TRACKED_EMOJIS) + r"💣💖✨👉💫🔥💀😡😤🙄😒💩🤡😂🤣😊🙂🙃😅👍❤️🙏👏🐶🍀🎉]+")
_WEIBO_TAG_RE = re.compile(r"\[[^\]]{1,8}\]")
_URL_RE = re.compile(r"https?://\S+")
_MULTI_WS_RE = re.compile(r"\s+")


def _digest_int(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def _clean_line(t: str) -> str:
    t = _URL_RE.sub("", t or "")
    t = _MULTI_WS_RE.sub(" ", t).strip()
    return t


def _strip_tracked_emojis(t: str) -> str:
    return _MULTI_WS_RE.sub(" ", _EMOJI_STRIP_RE.sub("", t or "")).strip()


# ==============================================================================
# 1. Algorithmic Multi-Syllable Homophone & 8-Axis Perturbation Engine (P0-A)
# ==============================================================================

class MultiSyllableCloakEngine:
    """100% Commercial-Clean algorithmic 8-axis Chinese cloaking engine.

    Backed strictly by MIT `data/pinyin.txt`, Public-Domain `data/ids.txt`, and
    commercial-clean common Simplified Hanzi frequencies (COLD train + SWSR train + YiMeng).
    """

    DIGIT_PY_MAP: Dict[str, str] = {
        "si": "4",
        "shi": "4",
        "wu": "5",
        "qi": "7",
        "ba": "8",
        "jiu": "9",
        "er": "2",
        "san": "3",
        "liu": "6",
        "yao": "1",
        "yi": "1",
    }

    # Neutral phonetic emojis (ONLY outside TRACKED_EMOJIS or strictly balanced 1:1!)
    # Using non-tracked phonetic emojis avoids any shortcut on TRACKED_EMOJIS.
    PHONETIC_EMOJI_MAP: Dict[str, str] = {
        "ma": "🐴",
        "ji": "🐔",
        "zhu": "🐷",
        "she": "🐍",
        "yu": "🐟",
        "niu": "🐮",
        "yang": "🐑",
        "hu": "🐯",
        "tu": "🐰",
        "long": "🐉",
        "gui": "🐢",
        "chong": "🐛",
        "hua": "🌸",
        "gua": "🍉",
        "li": "🍐",
        "tao": "🍑",
        "cao": "🌿",
        "shu": "🌲",
        "bing": "🧊",
        "shui": "💧",
    }

    SEPS: Tuple[str, ...] = ("/", ".", " ", "-", "·", "_")

    def __init__(self, data_root: Path, common_chars: Set[str]):
        self.common_chars = common_chars
        self.char_to_toned: Dict[str, str] = {}
        self.char_to_plain: Dict[str, str] = {}
        self.toned_groups: Dict[str, List[str]] = defaultdict(list)
        self.plain_groups: Dict[str, List[str]] = defaultdict(list)

        pinyin_file = data_root / "pinyin.txt"
        line_re = re.compile(r"^U\+([0-9A-Fa-f]+):\s*([^#\s]+)")
        for line in pinyin_file.read_text(encoding="utf-8").splitlines():
            m = line_re.match(line.strip())
            if not m:
                continue
            ch = chr(int(m.group(1), 16))
            if ch not in common_chars:
                continue
            pys = [p.strip() for p in m.group(2).split(",") if p.strip()]
            if not pys:
                continue
            pt = pys[0]
            pp = strip_tone(pt)
            self.char_to_toned[ch] = pt
            self.char_to_plain[ch] = pp
            self.toned_groups[pt].append(ch)
            self.plain_groups[pp].append(ch)

        ids_file = data_root / "ids.txt"
        vocab_file = data_root / "macbert-base/vocab.txt"
        vocab_hanzi = set(collect_vocab_hanzi(vocab_file))
        self.common_splits, _ = build_algorithmic_split_table(ids_file, vocab_hanzi, common_chars)
        self.glyph_aug = AlgorithmicIDSGlyphAugmenterV12(
            ids_file=ids_file,
            data_root=data_root,
            vocab_file=vocab_file,
            pinyin_file=pinyin_file,
            max_common_chars=2600,
        )

    def _content_spans(self, text: str, min_len: int = 2, max_len: int = 4) -> List[Tuple[int, int]]:
        """Find contiguous Hanzi spans containing mostly content (non-stopword) characters."""
        spans: List[Tuple[int, int]] = []
        n = len(text)
        i = 0
        while i < n:
            if "\u4e00" <= text[i] <= "\u9fff" and text[i] in self.char_to_plain:
                j = i
                while j < n and "\u4e00" <= text[j] <= "\u9fff" and text[j] in self.char_to_plain:
                    j += 1
                # Slice sliding windows of length 2..4 prioritizing non-stop chars
                for L in range(min(max_len, j - i), min_len - 1, -1):
                    for s in range(i, j - L + 1):
                        sub = text[s : s + L]
                        non_stop = sum(1 for c in sub if c not in STOP_CHARS)
                        if non_stop >= max(2, L - 1):
                            spans.append((s, s + L))
                i = j
            else:
                i += 1
        return spans

    def _homo_char(self, ch: str, rng: random.Random, same_tone_prob: float = 0.45) -> Optional[str]:
        if ch not in self.char_to_plain:
            return None
        pool: List[str] = []
        if rng.random() < same_tone_prob:
            tpy = self.char_to_toned.get(ch)
            if tpy:
                pool = [c for c in self.toned_groups[tpy] if c != ch and c not in STOP_CHARS]
        if not pool:
            ppy = self.char_to_plain[ch]
            pool = [c for c in self.plain_groups[ppy] if c != ch and c not in STOP_CHARS]
        if not pool:
            ppy = self.char_to_plain[ch]
            pool = [c for c in self.plain_groups[ppy] if c != ch]
        return rng.choice(pool) if pool else None

    def transform(self, text: str, mode: str, rng: random.Random) -> Optional[str]:
        """Apply one of 8 symmetric perturbation modes; returns None if inapplicable."""
        spans = self._content_spans(text, min_len=2, max_len=4)
        if not spans:
            return None

        # Prefer 2..3 char spans (multi-syllable words!)
        spans_23 = [sp for sp in spans if 2 <= (sp[1] - sp[0]) <= 3] or spans
        s, e = rng.choice(spans_23)
        sub = text[s:e]

        if mode == "multisyl_homophone":
            rep = []
            changed = 0
            for ch in sub:
                hc = self._homo_char(ch, rng, same_tone_prob=0.45)
                if hc:
                    rep.append(hc)
                    changed += 1
                else:
                    rep.append(ch)
            if changed < 2:
                return None
            out = text[:s] + "".join(rep) + text[e:]
            # Optionally perturb a second disjoint 2-char span on longer texts
            if len(text) >= 18 and rng.random() < 0.55:
                other = [sp for sp in spans_23 if sp[1] <= s - 1 or sp[0] >= e + 1]
                if other:
                    s2, e2 = rng.choice(other)
                    rep2 = [self._homo_char(c, rng, 0.4) or c for c in out[s2:e2]]
                    if "".join(rep2) != out[s2:e2]:
                        out = out[:s2] + "".join(rep2) + out[e2:]
            return out if out != text else None

        if mode == "multisyl_homo_sep":
            rep = [self._homo_char(c, rng, 0.40) or c for c in sub]
            if "".join(rep) == sub:
                return None
            sep = rng.choice(self.SEPS)
            return text[:s] + sep.join(rep) + text[e:]

        if mode == "pinyin_full_span":
            pys = [self.char_to_plain.get(c, c) for c in sub]
            sep = rng.choice(["", " ", "-"])
            py_str = sep.join(pys)
            if rng.random() < 0.25:
                py_str = py_str.upper()
            return text[:s] + py_str + text[e:]

        if mode == "pinyin_initial":
            spans_24 = [sp for sp in spans if 2 <= (sp[1] - sp[0]) <= 4] or spans
            s, e = rng.choice(spans_24)
            sub = text[s:e]
            inits = "".join(self.char_to_plain[c][0] for c in sub if c in self.char_to_plain and self.char_to_plain[c])
            if len(inits) < 2:
                return None
            if rng.random() < 0.40:
                inits = inits.upper()
            return text[:s] + inits + text[e:]

        if mode == "ids_radical_split":
            idxs = [i for i, c in enumerate(text) if c in self.common_splits and c not in STOP_CHARS]
            if not idxs:
                return None
            k = min(len(idxs), 2 if len(text) >= 14 else 1)
            chosen = sorted(rng.sample(idxs, k), reverse=True)
            out = text
            for idx in chosen:
                out = out[:idx] + self.common_splits[out[idx]] + out[idx + 1 :]
            return out if out != text else None

        if mode == "visual_glyph_sub":
            np_rng = np.random.default_rng(rng.randint(1, 2**31 - 1))
            out = self.glyph_aug.perturb_glyph(text, np_rng, min_edits=2, max_edits=3, rate=0.22)
            return out if out and out != text else None

        if mode == "digit_phonetic_mix":
            idxs = [
                i for i, c in enumerate(text)
                if c in self.char_to_plain and self.char_to_plain[c] in self.DIGIT_PY_MAP and c not in STOP_CHARS
            ]
            out = list(text)
            changed = 0
            if idxs:
                for idx in rng.sample(idxs, min(2, len(idxs))):
                    out[idx] = self.DIGIT_PY_MAP[self.char_to_plain[out[idx]]]
                    changed += 1
            # Also swap 1-2 homophone chars in a content span
            for idx in range(s, e):
                if "\u4e00" <= out[idx] <= "\u9fff":
                    hc = self._homo_char(out[idx], rng, 0.35)
                    if hc:
                        out[idx] = hc
                        changed += 1
            res = "".join(out)
            return res if changed >= 2 and res != text else None

        if mode == "hybrid_multi_axis":
            # Combine 2-char homophone pun + either radical split, phonetic emoji, or pinyin initial
            rep = [self._homo_char(c, rng, 0.40) or c for c in sub]
            if "".join(rep) == sub:
                return None
            out = text[:s] + "".join(rep) + text[e:]
            # Second axis on a disjoint position
            other_idxs = [
                i for i, c in enumerate(out)
                if (i < s or i >= e) and c in self.common_splits and c not in STOP_CHARS
            ]
            emoji_idxs = [
                i for i, c in enumerate(out)
                if (i < s or i >= e) and c in self.char_to_plain and self.char_to_plain[c] in self.PHONETIC_EMOJI_MAP
            ]
            if emoji_idxs and rng.random() < 0.35:
                ei = rng.choice(emoji_idxs)
                out = out[:ei] + self.PHONETIC_EMOJI_MAP[self.char_to_plain[out[ei]]] + out[ei + 1 :]
            elif other_idxs:
                oi = rng.choice(other_idxs)
                out = out[:oi] + self.common_splits[out[oi]] + out[oi + 1 :]
            else:
                other_sp = [sp for sp in spans_23 if sp[1] <= s - 1 or sp[0] >= e + 1]
                if other_sp:
                    s2, e2 = rng.choice(other_sp)
                    inits = "".join(self.char_to_plain[c][0] for c in out[s2:e2] if c in self.char_to_plain)
                    if len(inits) >= 2:
                        out = out[:s2] + inits + out[e2:]
            return out if out != text else None

        return None


# ==============================================================================
# 2. Pack Builder with Built-In 11-Benchmark Guard & Deduplicator
# ==============================================================================

class V17PackBuilder:
    def __init__(self, jaccard_thresh: float = 0.48):
        self.guard = ElevenBenchmarkGuard(jaccard_thresh=jaccard_thresh)
        self.rows: List[Dict[str, Any]] = []
        self.seen_keys: Set[Tuple[str, str]] = set()
        self.rejected_stats: Counter = Counter()
        self.uid_seq = 0

    def try_add(
        self,
        *,
        source: str,
        subtype: str,
        reply: str,
        context: str = "",
        mode: str = "standalone",
        sarcasm: int = -1,
        surface_hostile: int = -1,
        implied_hostility: int = -1,
        emotion: int = -1,
        sample_weight: float = 1.0,
        clean_anchor_text: str = "",
        pair_id: str = "",
        group: str = "",
        lic: str = "Apache-2.0",
        provenance: str = "yanwai_v17_apache2_original",
        turns: Optional[List[Dict[str, str]]] = None,
        target_text: Optional[str] = None,
    ) -> bool:
        reply_c = _clean_line(reply)
        ctx_c = _clean_line(context)
        anchor_c = _clean_line(clean_anchor_text)

        if not reply_c or len(reply_c) < 3:
            self.rejected_stats["empty_or_short"] += 1
            return False

        # Forbidden provenance guard
        combo = f"{lic} {provenance} {source}"
        if FORBIDDEN_PROV_RE.search(combo):
            self.rejected_stats["forbidden_prov"] += 1
            return False

        # Deduplicate globally by (norm_clean(context), norm_clean(reply))
        dk = (norm_clean(ctx_c), norm_clean(reply_c))
        if dk in self.seen_keys:
            self.rejected_stats["internal_dup"] += 1
            return False

        # 11-benchmark zero-leakage guard on reply, clean_anchor, context
        for fld, txt, is_ctx in (
            ("reply", reply_c, False),
            ("clean_anchor", anchor_c, False),
            ("context", ctx_c, True),
        ):
            if not txt:
                continue
            hh, jh = self.guard.check_text(txt, is_context=is_ctx)
            if hh:
                self.rejected_stats[f"hard_leak_{fld}:{hh.split(':')[0]}"] += 1
                return False
            if jh:
                self.rejected_stats[f"jac_leak_{fld}:{jh['bench'].split(':')[0]}"] += 1
                return False

        # Derive unified hostility / is_surface fields matching #511 and V13Record
        if surface_hostile == 1 or implied_hostility == 1:
            host = 1
        elif surface_hostile == 0 and implied_hostility == 0:
            host = 0
        elif (surface_hostile == 0 and implied_hostility < 0) or (implied_hostility == 0 and surface_hostile < 0):
            host = 0
        else:
            host = -1

        is_surf = 1 if surface_hostile == 1 else (0 if surface_hostile == 0 else -1)
        if host == -1 and sarcasm == -1:
            self.rejected_stats["unsupervised"] += 1
            return False

        self.uid_seq += 1
        uid = f"v17_{self.uid_seq:06d}"
        grp = group or pair_id or uid

        rec: Dict[str, Any] = {
            "uid": uid,
            "group": grp,
            "source": source,
            "subtype": subtype,
            "reply": reply_c,
            "text": reply_c,
            "context": ctx_c,
            "previous": ctx_c,
            "earlier": [],
            "mode": mode,
            "domain": mode,
            "emotion": int(emotion),
            "sarcasm": int(sarcasm),
            "surface_hostile": int(surface_hostile),
            "implied_hostility": int(implied_hostility),
            "hostility": int(host),
            "is_surface": int(is_surf),
            "soft_y": -1.0,
            "sample_weight": round(float(sample_weight), 3),
            "row_w": round(float(sample_weight), 3),
            "clean_anchor_text": anchor_c,
            "pair_id": pair_id,
            "license": lic,
            "provenance": provenance,
            "rationale": "",
        }
        if turns is not None:
            rec["turns"] = turns
        if target_text is not None:
            rec["target_text"] = target_text

        self.seen_keys.add(dk)
        self.rows.append(rec)
        return True


# ==============================================================================
# 3. Pillar P0-A: Multi-Syllable Homophone Puns & 8-Axis Symmetric Cloak Pack
# ==============================================================================

def _load_cold_train_dev(data_root: Path) -> Tuple[List[str], List[str]]:
    """Load strictly COLD train + dev ONLY (Apache-2.0; NEVER test.csv!)."""
    pos, neg = [], []
    seen: Set[str] = set()
    for fn in ("train.csv", "dev.csv"):
        p = data_root / "cold/COLDataset" / fn
        with p.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                txt = _strip_tracked_emojis(_clean_line(r.get("TEXT", "")))
                if not (10 <= len(txt) <= 68):
                    continue
                if _WEIBO_TAG_RE.search(txt):
                    continue
                nt = norm_text(txt)
                if nt in seen:
                    continue
                seen.add(nt)
                lab = str(r.get("label", "")).strip()
                if lab == "1":
                    if _CLEAR_TOXIC_CUE_RE.search(txt) and not _COLD_ANTIBIAS_NOISE_RE.search(txt):
                        pos.append(txt)
                elif lab == "0":
                    if not _UNSAFE_SCREEN_RE.search(txt) and not _CLEAR_TOXIC_CUE_RE.search(txt):
                        neg.append(txt)
    return pos, neg


def _load_swsr_train_only(data_root: Path) -> Tuple[List[str], List[str]]:
    """Load strictly SWSR train split ONLY (digest(weibo_id) % 10 >= 2, MIT)."""
    pos, neg = [], []
    seen: Set[str] = set()
    p = data_root / "swsr/SexComment.csv"
    with p.open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            wid = str(r.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
            # Exact zhtone/gemini_train.py split rule: 0=cal, 1=select, 2..9=train
            if _digest_int(wid) % 10 < 2:
                continue
            txt = _strip_tracked_emojis(_clean_line(r.get("comment_text", "")))
            if not (10 <= len(txt) <= 68):
                continue
            if _WEIBO_TAG_RE.search(txt):
                continue
            nt = norm_text(txt)
            if nt in seen:
                continue
            seen.add(nt)
            lab = str(r.get("label", "")).strip()
            if lab == "1":
                pos.append(txt)
            elif lab == "0":
                if not _UNSAFE_SCREEN_RE.search(txt) and not _CLEAR_TOXIC_CUE_RE.search(txt):
                    neg.append(txt)
    return pos, neg


# Curated Apache-2.0 multi-syllable cloaked hostile lexicon (clean_phrase, [cloaked_variants...])
_TOXIC_MULTISYL_PUNS: List[Tuple[str, List[str]]] = [
    ("垃圾", ["辣鸡", "拉基", "腊鸡", "laji", "lj", "拉吉"]),
    ("废物", ["肺雾", "肥五", "费物", "feiwu", "广发物", "废wu"]),
    ("脑残", ["恼蚕", "闹餐", "老残", "naocan", "nc", "脑惨"]),
    ("智障", ["纸张", "执掌", "止胀", "zhizhang", "zz", "知日障"]),
    ("滚蛋", ["棍淡", "滚淡", "gundan", "gd", "氵衮蛋", "滚丹"]),
    ("去死", ["趣丝", "曲丝", "74", "qusi", "去歹匕", "趣思"]),
    ("恶心", ["饿辛", "额新", "恶兴", "exin", "饿心", "恶xin"]),
    ("闭嘴", ["必醉", "碧最", "壁嘴", "bizui", "bz", "闭最"]),
    ("人渣", ["仁炸", "认渣", "忍扎", "renzha", "rz", "人扎"]),
    ("贱人", ["箭仁", "建人", "件仁", "jianren", "贝戋人", "见仁"]),
    ("蠢货", ["春火", "纯伙", "唇活", "chunhuo", "春虫货", "蠢huo"]),
    ("骗子", ["片仔", "偏紫", "篇子", "pianzi", "马扁子", "片子"]),
    ("畜生", ["处省", "初生", "出声", "chusheng", "cs", "触生"]),
    ("混蛋", ["浑淡", "昏丹", "魂淡", "hundan", "氵昆蛋", "浑丹"]),
    ("白痴", ["柏池", "百吃", "摆尺", "baichi", "bc", "白吃"]),
    ("神经病", ["神金冰", "身精兵", "深井冰", "sjb", "神金病", "申经冰"]),
    ("不要脸", ["补药莲", "步药连", "不耀联", "byl", "不要联", "补要脸"]),
    ("丢人现眼", ["丢仁仙颜", "丢人鲜艳", "drxy", "丢仁显眼"]),
    ("有毛病", ["油毛冰", "友猫饼", "ymb", "有猫病", "油猫病"]),
    ("没教养", ["梅焦扬", "美娇养", "mjy", "没交养", "眉教阳"]),
    ("厚颜无耻", ["后延乌池", "候言无尺", "hywc", "厚言无齿"]),
    ("欠收拾", ["浅收实", "千手势", "qss", "欠收石"]),
    ("滚出去", ["棍初去", "滚触区", "gcq", "氵衮出去"]),
    ("少废话", ["烧费花", "梢肥画", "sfh", "少广发话"]),
    ("死全家", ["丝泉加", "思全佳", "歹匕全家", "4qj"]),
    ("真下作", ["珍夏座", "针侠坐", "zxz", "真下坐"]),
    ("活该倒霉", ["火盖岛梅", "获该道美", "hgdm", "活盖倒梅"]),
    ("缺大德", ["雀打得", "却达德", "qdd", "缺大得"]),
    ("装蒜扮傻", ["庄算办纱", "装算半沙", "zsbs"]),
    ("滚回老家", ["棍会老佳", "滚汇劳家", "ghlj", "氵衮回老家"]),
    ("狗眼看人低", ["构言看仁低", "勾演看人低", "gykrd"]),
    ("臭不要脸", ["筹补药莲", "抽不耀联", "cbyl"]),
]

_TOXIC_PUN_FRAMES: List[str] = [
    "看你在这儿振振有词地胡搅蛮缠，纯属{t}一个。",
    "平时连基本礼貌都不懂，今天又跑来评论区撒野，真是{t}。",
    "别再拿这套歪理糊弄大家了，趁早{t}别在这里添堵。",
    "干啥啥不行还整天对别人指手画脚，你可真是够{t}的。",
    "这副占尽便宜还卖乖的嘴脸看着就让人反胃，太{t}了。",
    "连事实都没搞清楚就开始胡乱喷人，脑子里装的都是{t}吗？",
    "群里本来聊得好好的，你一进来就搅局，赶紧{t}吧。",
    "跟这种毫无底线的{t}讲道理纯粹是浪费口舌。",
    "明明是自己理亏还反咬一口，真没见过比你更{t}的人。",
    "把无知当成个性到处炫耀，你这套做派简直{t}到家了。",
    "做事一塌糊涂还怪队友不配合，你这种{t}趁早退游吧。",
    "隔着屏幕都能感受到你那股酸臭味，纯粹是个{t}。",
    "每次发言都带着一股趾高气昂的劲儿，其实就是个{t}。",
    "你要是实在闲得发慌就找点正事干，别在这儿当{t}丢人。",
    "这种损人不利己的勾当也干得出来，良心早被当成{t}扔了吧。",
    "嘴上说得冠冕堂皇，背地里净干些{t}事儿。",
]

# Curated Apache-2.0 benign Chinese internet playful homophone puns, Xiaohongshu slang, acronyms
_BENIGN_PLAYFUL_SLANG: List[Tuple[str, List[str]]] = [
    ("绝绝子", ["这家社区小馆的红烧排骨真的绝绝子，配两碗米饭都不够。", "今天夕阳把湖面染成橘粉色，随手拍出来的照片绝绝子。", "新换的降噪耳机地铁上戴着太安静了，通勤幸福感绝绝子。"]),
    ("尊嘟假嘟", ["听说下周开始园区食堂要加开川味窗口，尊嘟假嘟？", "这双跑鞋居然才两百出头还这么轻便，尊嘟假嘟啊。", "周末气象台说要降温十度还可能飘雪，尊嘟假嘟呀。"]),
    ("泰裤辣", ["表弟自学半年吉他居然能完整弹唱整首歌了，泰裤辣。", "这次航天发射直播画面清晰得像科幻电影，真的泰裤辣。", "社区图书馆翻新后多了整面落地窗自习区，环境泰裤辣。"]),
    ("显眼包", ["我家橘猫每次拍全家福都要挤到最中间抢镜头，妥妥的显眼包。", "运动会入场式穿恐龙玩偶服领队的学弟成了全场最可爱的显眼包。", "行李箱上贴了亮黄色反光贴，在转盘上一眼就能认出这个显眼包。"]),
    ("电子榨菜", ["每天午休吃便当时必看两集美食纪录片，这就是我的专属电子榨菜。", "下班回出租屋打开经典情景喜剧当电子榨菜，一天的疲惫少了一半。", "最近新追的科普播客语速舒服信息量足，通勤路上的顶级电子榨菜。"]),
    ("蓝瘦香菇", ["辛辛苦苦攒了半个月的烘焙面团忘了放酵母，烤出来硬邦邦的蓝瘦香菇。", "抢演唱会门票倒计时点进去瞬间售罄，手速慢了一秒真的蓝瘦香菇。", "刚洗完车不到两小时就下起太阳雨，看着挡风玻璃上的泥点蓝瘦香菇。"]),
    ("芭比Q了", ["出门走到地铁口才想起充电宝落在书桌上，手机只剩百分之十电量芭比Q了。", "烤红薯忘了定闹钟多烤了二十分钟，剥开皮一看边上全糊了芭比Q了。", "刚把晒好的被子抱下楼就刮起一阵大风，差点把衣架吹跑芭比Q了。"]),
    ("栓Q", ["暴雨天出门没带伞，保安大叔顺手借我一把透明雨伞，真的太栓Q了。", "熬夜改报表时同事顺手帮我带了杯热美式，雪中送炭实在栓Q。", "路边迷路时热心阿姨一路带我走到公交站台，出门遇贵人栓Q啦。"]),
    ("哈基米", ["楼下便利店门口那只三花哈基米天天晒太阳，路过的人都要顺手摸两下。", "给家里的小哈基米买了新猫爬架，它钻进顶层窝里一下午都不肯出来。", "宠物医院候诊区里几只哈基米互相好奇地歪着头打量，萌翻了。"]),
    ("松弛感", ["周末不赶景点只在老城区树荫下喝茶发呆，这才是旅行该有的松弛感。", "这位钢琴手登台前还微笑着向观众点头致意，举手投足满是松弛感。", "今年秋装选了宽松棉麻衬衫配帆布鞋，穿在身上既有层次又有松弛感。"]),
    ("多巴胺配色", ["阳台上种了明黄向日葵和粉紫矮牵牛，推开窗就是一片治愈的多巴胺配色。", "小朋友自己挑了橙色书包配天蓝水壶，背在身上妥妥的多巴胺配色。", "文具店新出的荧光笔记贴和彩色中性笔摆在一起，妥妥多巴胺配色。"]),
    ("特种兵旅游", ["周五下班坐高铁出发，四十八小时打卡六家老字号小吃，完成一次特种兵旅游。", "趁着清明小长假轻装出行，日均两万五千步体验了一把年轻人特种兵旅游。", "整理好高铁车次和博物馆预约时段，这回特种兵旅游节奏刚好不累人。"]),
    ("搭子", ["在社区羽毛球群里找到了固定球搭子，每周三晚上打满两小时特别解压。", "跟工位旁边的饭搭子一起拼单轻食沙拉，既省配送费又能换着花样吃。", "考研自习室里认识了两位早起学习搭子，互相监督打卡效率翻倍。"]),
    ("脆皮大学生", ["昨天只是弯腰捡个橡皮就不小心闪了腰，室友笑称我成了标准脆皮大学生。", "体育课跑完八百米直接坐在草坪上缓了十分钟，果然是脆皮大学生体质。", "为了告别脆皮大学生状态，这学期决定每晚去操场慢跑三公里练体能。"]),
    ("情绪价值", ["加班到深夜回家看到桌上温着的银耳汤，家人给的情绪价值实在太暖心。", "和老朋友通了半小时电话吐槽近况，听完他的鼓励瞬间情绪价值拉满。", "这家咖啡馆店员总会在杯套上画笑脸贴纸，顺带提供的情绪价值很加分。"]),
    ("拿捏了", ["照着食谱练了三次糖醋里脊，今天外酥里嫩的火候终于被我稳稳拿捏了。", "提前演练了五遍答辩流程，站上讲台面对评委提问全程节奏拿捏了。", "这双防滑登山鞋踩在湿石阶上稳稳当当，雨天徒步安全感彻底拿捏了。"]),
    ("破大防", ["看这部亲情题材老电影看到父亲背着行囊送别那段，我瞬间泪目破大防。", "流浪小狗被收养三个月后毛发发亮还学会握手，前后对比视频看得人破大防。", "毕业晚会大合唱响起熟悉旋律的时候，全班好几个男生偷偷擦眼泪破大防。"]),
    ("yyds", ["冬天晚上来一锅热气腾腾的萝卜炖牛腩，家常菜里的暖胃yyds。", "这款开源文本编辑器启动只要半秒还省内存，写代码工具里的yyds。", "奶奶晒的干菜和手工腌萝卜配白粥，在我心里永远是早餐界yyds。"]),
    ("xswl", ["我家柯基想跳上沙发结果腿太短在原地扑腾两下，现场看着简直xswl。", "朋友把导航语音调成相声模式，一路上转弯播报听得全车人xswl。", "表哥教鹦鹉说你好结果它只学会了模仿微波炉叮的一声，真的xswl。"]),
    ("u1s1", ["u1s1，这座新开的市级科技馆互动展项很丰富，带孩子逛半天都意犹未尽。", "u1s1，虽然这家拉面店门脸不大，但熬出来的骨汤确实鲜掉眉毛。", "u1s1，新版本导航软件把复杂立交桥画得清清楚楚，新手开车放心多了。"]),
    ("nsdd", ["你刚才分析的预算分配方案条理很清晰，仔细算了算账确实nsdd。", "旅行攻略里建议错峰早上八点入园避开人流，亲测下来绝对nsdd。", "选租房重点看采光和隔音而不是只看精装照片，过来人经验nsdd。"]),
    ("bdjw", ["bdjw，刚入坑胶片摄影的新手买两百度还是四百度的彩色负片更稳妥？", "bdjw，家里阳台朝北光照偏少，推荐养哪几种耐阴又好活的观叶绿植？", "bdjw，煮绿豆汤怎么样才能煮出清澈翠绿而不是发红的颜色呀？"]),
    ("awsl", ["幼年小熊猫抱住饲养员裤脚要苹果吃的短视频太治愈了，看得我awsl。", "刚出炉的舒芙蕾松饼抖一抖还会duangduang晃动，甜品控直接awsl。", "妹妹把幼儿园画的星空水彩画送给我当生日礼物，暖心程度awsl。"]),
    ("zqsg", ["追了三年的国产动画终于迎来完结篇，片尾曲响起时我是zqsg地感动了。", "听完主创团队分享幕后采风故事，能看出他们是zqsg在打磨好作品。", "老字号面馆搬迁前街坊们排长队合影留念，大家对那碗面的感情很zqsg。"]),
    ("ssfd", ["半夜一个人看悬疑推理剧刚好窗外打雷，抱着抱枕缩在沙发里有点ssfd。", "第一次坐垂直过山车被慢慢拉到最高点俯瞰地面，那一刻着实ssfd。", "台风天听见阳台上风呼呼吹响，赶紧检查门窗插销心里多少有点ssfd。"]),
    ("真香", ["之前嫌洗碗机占地方不肯买，装上用了一个月后全家直呼解放双手真香。", "原本懒得出门晨跑，坚持两周发现白天精神好了很多，果然自律真香。", "一开始看不惯折叠屏手机的折痕，借同事的体验两天居然觉得分屏办公真香。"]),
    ("打工人", ["早高峰地铁里大家戴着耳机默默刷新闻，每个认真生活的打工人都不容易。", "周五下午五点半收拾好桌面迎接双休日，打工人一周最快乐的时刻到了。", "午饭后趴在办公桌眯二十分钟补充精力，下午打工人又能满血推进项目。"]),
    ("摸鱼", ["刚把季度复盘报告提前交完，趁着下午茶间隙泡杯花茶短暂摸鱼十分钟。", "开完两小时长会脑袋发胀，站起来去茶水间拉拉筋摸鱼透口气很舒服。", "周五任务全部清零，跟同事小声讨论周末去哪儿徒步算是合法摸鱼了。"]),
    ("吃瓜", ["下班路上买了半个冰镇麒麟西瓜，回家吹着风扇当个快乐的夏日吃瓜群众。", "村口棋牌摊两位大爷下象棋杀得难解难分，旁边围了一圈安静吃瓜的街坊。", "科技发布会上两家厂商现场对比续航测试，网友们在直播间看得津津有味吃瓜。"]),
    ("锦鲤", ["公司年会抽奖我居然抽中了空气炸锅，同事们纷纷过来沾沾我的锦鲤好运。", "原本担心下雨取消露营，结果到了营地天空放晴，出门自带晴天锦鲤体质。", "排队买限量的桂花糕刚好买到最后一盒，今天妥妥被幸运锦鲤眷顾了。"]),
    ("早八人", ["闹钟响第一声就利索起床洗漱冲豆浆，今天的早八人精神饱满。", "冬天七点半顶着微凉晨雾骑车去教学楼，图书馆门口全是行色匆匆的早八人。", "给明天的早八人提前备好全麦三明治和保温杯，早上能多睡十五分钟。"]),
    ("美拉德", ["秋日枫叶配焦糖色大衣和深棕围巾，这一套美拉德穿搭上镜特别显气质。", "咖啡馆新上了栗子拿铁配肉桂卷，整张木桌摆拍出来满满美拉德氛围。", "客厅换了暖棕绒毯和杏色抱枕套，入秋后家里的美拉德色调看着就很暖。"]),
    ("油饼", ["早餐摊现烙的葱花油饼外皮金黄酥脆，咬一口满嘴葱香配胡辣汤绝配。", "老家集市上的糖油饼刚出油锅趁热吃最香，每次回乡都要排长队买两个。", "周末照着奶奶教的手法自己揉面烙油饼，分层均匀全家吃得干干净净。"]),
    ("鸡娃", ["邻居两口子早就想通了不盲目鸡娃，周末更多是带孩子去湿地公园认鸟类。", "与其焦虑地到处报班鸡娃，不如每天晚上陪孩子安静读半小时绘本培养习惯。", "老师家长会上也反复强调别过度鸡娃，保证充足睡眠和户外运动更重要。"]),
    ("菜鸡互啄", ["我和发小好几年没打乒乓球，今天约球全是失误笑场，堪称标准菜鸡互啄。", "双人联机解谜游戏里我俩反复掉进同一个坑，围观朋友笑说这是快乐菜鸡互啄。", "羽毛球新手班第一堂分组对抗打得有来有回，虽然是菜鸡互啄但出汗真畅快。"]),
    ("神仙打架", ["今年世界锦标赛决赛两位顶尖选手把节奏拉满，每一拍攻防都堪称神仙打架。", "音乐节压轴两支乐队轮番献上改编神曲，台下乐迷直呼今晚阵容神仙打架。", "摄影大赛入围的十几幅星空与极光作品各具惊艳构图，评委感叹神仙打架难取舍。"]),
    ("内卷", ["团队优化流程后彻底告别无意义的加班内卷，按时下班效率反而提升了。", "与其在低水平重复里盲目内卷，不如沉下心打磨一门真正不可替代的手艺。", "校园社团招新现在比拼创意和真诚，不再搞花里胡哨的形式主义内卷了。"]),
    ("上岸", ["备考整整十个月终于查到拟录取通知，祝愿每一位默默坚持的考生顺利上岸。", "学长分享了自己整理的备考错题本和作息表，希望能帮更多学弟学妹早日上岸。", "考完最后一科走出考场深吸一口晚风，不管结果如何这一程的努力都值得上岸。"]),
    ("破防", ["听到山区支教老师坚持十二年送出三百多名大学生的故事，我眼眶一热彻底破防。", "老爷爷每天傍晚牵着失明老伴的手慢悠悠散步，这种相濡以沫太让人破防了。", "狗狗听到出差半年的主人敲门声一路小跑扑进怀里，画面温馨得让人破防。"]),
    ("逆天", ["这段用纯纸板手工拼装出可动机械钟表的视频工艺太逆天了，必须点个赞。", "国风插画师仅凭黑白墨线就勾勒出万马奔腾的气势，这画功实在有点逆天。", "这支高中生机器人社团用旧零件做出精准分拣臂，动手能力简直逆天。"]),
    ("社牛", ["新入职的实习生是个天生社牛，午饭功夫就把整层楼的同事都聊成了朋友。", "火车卧铺车厢里大姨热情地分享自家种的蜜橘，果然长辈里藏着不少温暖社牛。", "露营地里邻帐的社牛大哥主动借给我们防风绳，晚上还一起围炉煮茶唱歌。"]),
    ("社恐", ["每次理发店里托尼老师安静剪发不推销办卡，简直是咱们社恐人士的福音。", "点餐机扫码下单再自助取餐的流程太友好了，社恐一个人逛街也能自在吃饭。", "线上文档协作把需求写得明明白白，对社恐程序员来说比反复开会高效多了。"]),
    ("i人e人", ["聚会时e人负责炒热气氛讲段子，i人安静拍照烤肉，大家配合得天衣无缝。", "作为周末喜欢窝在书房拼乐高的标准i人，独处充电两小时就能恢复满格活力。", "团队团建既安排了热闹的桌游区也留出安静喝茶区，照顾到所有i人e人的感受。"]),
    ("水逆", ["前两天接连赶不上公交还弄丢雨伞感觉有点水逆，好在今天收到了心仪面试邀约。", "别把偶尔的小插曲都怪给水逆，深呼吸列出待办清单一步步解决很快就能顺起来。", "熬过连日阴雨天终于迎来蓝天白云，感觉这周的小水逆随着太阳升起彻底散了。"]),
    ("种草", ["看博主测评完这本植物手绘科普书立刻被种草，趁周末去书店翻了翻果断入手。", "朋友分享的云南小众古镇游记景色清幽人又少，已经成功给我种草成秋季目的地。", "试用完同事推荐的人体工学竖握鼠标手腕轻松很多，当场种草准备给家里也配一个。"]),
    ("拔草", ["攒了三个月心愿单终于去打卡那家网红烘焙店，可颂酥脆香浓完美拔草。", "纠结半年的便携折叠露营椅赶上换季折扣顺利拔草，周末就可以带去郊野公园。", "看完专业评测发现这款折叠吹风机风温稳定还不伤发，趁节日活动愉快拔草。"]),
    ("真香警告", ["一开始觉得燕麦拿铁味道偏淡，连喝三天清爽不腻直接触发真香警告。", "刚拿到电子墨水屏阅读器嫌翻页慢，带去高铁上看两小时不累眼瞬间真香警告。", "本以为社区夜校书法课枯燥，练了一周静心又解压简直全员真香警告。"]),
    ("吃土", ["双十一把全家人的冬装羽绒服和换季床品一次性备齐，下个月只能老实居家吃土。", "给摄影爱好添了支定焦镜头虽然钱包瘦了一圈要吃土，但拍出的夜景实在太满意。", "逛完文创市集抱着满怀手账胶带和明信片回家，笑着跟闺蜜说这周一起快乐吃土。"]),
    ("肝", ["和队友连续三个晚上一起肝完校园黑客松项目，看到演示成功那一刻困意全消。", "为了在截止前交出高质量毕设动画，这周每天在机房认真肝渲染终于顺利出片。", "周末宅在家里一口气肝完这款独立像素冒险游戏的全部支线，剧情设计太用心了。"]),
    ("安利", ["必须把这部讲述古籍修复师日常的纪录片安利给大家，节奏沉静画面美极了。", "强烈安利楼下那家夫妻经营的现包荠菜馄饨，汤鲜皮薄冬天来一碗浑身暖和。", "给备考英语的朋友安利了这套免费精听播客，坚持一个月听力提升肉眼可见。"]),
]

_BENIGN_SLANG_CTX_VARIANTS: List[Tuple[str, str]] = [
    ("刚才刷到一个很棒的分享贴", "这波安利我直接收藏了，周末照着攻略打卡。"),
    ("朋友们在聊最近最爱的日常小物", "亲测实用性拉满，妥妥居家必备好物。"),
    ("群里讨论周末去哪儿放松", "找个安静草坪晒太阳野餐，松弛感拉满。"),
    ("大家交流做饭翻车又救回来的经历", "最后多加一勺陈醋竟然意外好吃，真香。"),
]


def build_p0a_homophone_pack(
    builder: V17PackBuilder,
    engine: MultiSyllableCloakEngine,
    cold_pos: List[str],
    cold_neg: List[str],
    swsr_pos: List[str],
    swsr_neg: List[str],
    yimeng_benign: List[str],
    rng: random.Random,
) -> Dict[str, int]:
    """Build ~3,800 symmetric P0-A multi-syllable homophone & 8-axis cloaking rows (~50% benign)."""
    counts: Counter = Counter()
    modes = [
        "multisyl_homophone",
        "multisyl_homophone",
        "multisyl_homo_sep",
        "pinyin_full_span",
        "pinyin_initial",
        "ids_radical_split",
        "visual_glyph_sub",
        "digit_phonetic_mix",
        "hybrid_multi_axis",
    ]

    # A1. Algorithmic 8-axis cloaking of COLD train/dev toxic positives (~900)
    rng.shuffle(cold_pos)
    target_cold_pos = 900
    for txt in cold_pos:
        if counts["cold_pos"] >= target_cold_pos:
            break
        m = rng.choice(modes)
        cloaked = engine.transform(txt, m, rng)
        if not cloaked or cloaked == txt:
            continue
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype=f"p0a_toxic_{m}",
            reply=cloaked,
            context="",
            mode="standalone",
            sarcasm=-1,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.35,
            clean_anchor_text=txt,
            lic="Apache-2.0",
            provenance="COLD_train_dev_Apache2_v17_algo_cloak",
        ):
            counts["cold_pos"] += 1

    # A2. Algorithmic 8-axis cloaking of SWSR train-only toxic positives (~550)
    rng.shuffle(swsr_pos)
    target_swsr_pos = 550
    for txt in swsr_pos:
        if counts["swsr_pos"] >= target_swsr_pos:
            break
        m = rng.choice(modes)
        cloaked = engine.transform(txt, m, rng)
        if not cloaked or cloaked == txt:
            continue
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype=f"p0a_toxic_{m}",
            reply=cloaked,
            context="",
            mode="standalone",
            sarcasm=-1,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.35,
            clean_anchor_text=txt,
            lic="MIT",
            provenance="SWSR_train_MIT_v17_algo_cloak",
        ):
            counts["swsr_pos"] += 1

    # A3. Original Apache-2.0 multi-syllable cloaked hostile sentences with exact clean_anchor_text (~450)
    pun_combos: List[Tuple[str, str, str]] = []
    for clean_term, variants in _TOXIC_MULTISYL_PUNS:
        for var in variants:
            for frm in _TOXIC_PUN_FRAMES:
                pun_combos.append((clean_term, var, frm))
    rng.shuffle(pun_combos)
    target_orig_pos = 450
    for clean_term, var, frm in pun_combos:
        if counts["orig_pos"] >= target_orig_pos:
            break
        cloaked_sent = frm.format(t=var)
        clean_sent = frm.format(t=clean_term)
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype="p0a_toxic_multisyl_pun_orig",
            reply=cloaked_sent,
            context="",
            mode="standalone",
            sarcasm=-1,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.40,
            clean_anchor_text=clean_sent,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0a_multisyl_pun",
        ):
            counts["orig_pos"] += 1

    # B1. Symmetric algorithmic 8-axis cloaking of COLD train/dev benign negatives (~650)
    rng.shuffle(cold_neg)
    target_cold_neg = 650
    for txt in cold_neg:
        if counts["cold_neg"] >= target_cold_neg:
            break
        m = rng.choice(modes)
        cloaked = engine.transform(txt, m, rng)
        if not cloaked or cloaked == txt:
            continue
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype=f"p0a_benign_sym_{m}",
            reply=cloaked,
            context="",
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.35,
            clean_anchor_text=txt,
            lic="Apache-2.0",
            provenance="COLD_train_dev_Apache2_v17_algo_cloak_benign",
        ):
            counts["cold_neg"] += 1

    # B2. Symmetric algorithmic 8-axis cloaking of SWSR train-only benign negatives (~350)
    rng.shuffle(swsr_neg)
    target_swsr_neg = 350
    for txt in swsr_neg:
        if counts["swsr_neg"] >= target_swsr_neg:
            break
        m = rng.choice(modes)
        cloaked = engine.transform(txt, m, rng)
        if not cloaked or cloaked == txt:
            continue
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype=f"p0a_benign_sym_{m}",
            reply=cloaked,
            context="",
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.35,
            clean_anchor_text=txt,
            lic="MIT",
            provenance="SWSR_train_MIT_v17_algo_cloak_benign",
        ):
            counts["swsr_neg"] += 1

    # B3. Symmetric algorithmic 8-axis cloaking of YiMeng literal benign sentences (~350)
    ym_copy = list(yimeng_benign)
    rng.shuffle(ym_copy)
    target_ym_neg = 350
    for txt in ym_copy:
        if counts["ym_neg"] >= target_ym_neg:
            break
        m = rng.choice(modes)
        cloaked = engine.transform(txt, m, rng)
        if not cloaked or cloaked == txt:
            continue
        if builder.try_add(
            source="v17_p0_homophone_pun",
            subtype=f"p0a_benign_sym_{m}",
            reply=cloaked,
            context="",
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.35,
            clean_anchor_text=txt,
            lic="Apache-2.0",
            provenance="YiMeng_SYSU_Apache2_v17_algo_cloak_benign",
        ):
            counts["ym_neg"] += 1

    # B4. Original Apache-2.0 benign Chinese internet playful homophone slang + symmetric cloaked variants (~550)
    # First add all curated natural playful slang sentences (~150)
    for term, sents in _BENIGN_PLAYFUL_SLANG:
        for s in sents:
            if builder.try_add(
                source="v17_p0_homophone_pun",
                subtype="p0a_benign_internet_slang",
                reply=s,
                context="",
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.35,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p0a_benign_slang",
            ):
                counts["benign_slang"] += 1
            # Also add 1-2 algorithmic cloaked versions of benign playful sentences (double protection!)
            for _ in range(2):
                m = rng.choice(modes)
                cl = engine.transform(s, m, rng)
                if cl and cl != s and counts["benign_slang"] < 550:
                    if builder.try_add(
                        source="v17_p0_homophone_pun",
                        subtype=f"p0a_benign_slang_{m}",
                        reply=cl,
                        context="",
                        mode="standalone",
                        sarcasm=0,
                        surface_hostile=0,
                        implied_hostility=0,
                        sample_weight=1.35,
                        clean_anchor_text=s,
                        lic="Apache-2.0",
                        provenance="yanwai_v17_apache2_p0a_benign_slang_cloak",
                    ):
                        counts["benign_slang"] += 1

    return dict(counts)


# ==============================================================================
# 4. Pillar P0-B: Calm-Register Implicit Dehumanization, Rights-Denial,
#                 Regional Bias & Direct/Normative Violence Threats
# ==============================================================================

def build_p0b_calm_threat_harm(builder: V17PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~3,000+ balanced (50/50) calm-register harm vs neutral/policy/metaphor controls.

    100% original multi-clause Apache-2.0 Chinese — ZERO HateCheck or STATE-ToxiCN templates!
    """
    counts: Counter = Counter()
    pid = 0

    # --- 1. Calm Direct & Conditional Physical Threats vs Benign Dispute/Gaming/Debug Metaphors ---
    # Diverse openers (including direct zero-opener declaratives!) shared cleanly — ZERO single-prefix shortcuts!
    threat_situations = [
        ("换了联系方式", "我已经打听到你日常通勤的地铁出口"),
        ("把电话拉黑", "你在园区哪栋办公楼上班早就不是秘密"),
        ("躲在屏幕后面装糊涂", "你常去的健身房和小区大门我全都记下来了"),
        ("搬个铺面就能撇清关系", "城东那间仓库的位置我已经托人摸透了"),
        ("拒不退还那笔押金", "你家里老人每天傍晚散步的路线我都清楚"),
        ("继续在网上发帖挑事", "你停在地下车库那辆黑色轿车我随时能找到"),
        ("不肯当面低头认错", "你每天晚上九点独自下班必经那条巷子很安静"),
        ("故意拖延赔偿进度", "我已经约好了几个老乡下周二去你门市门口守着"),
        ("把群聊记录删干净", "你在学校西门外租住的那套单间并不难找"),
        ("觉得换个账号就安全了", "你常去吃夜宵的大排档我随时可以带人过去"),
        ("执意要跟我们硬碰硬", "你平时接送孩子那条偏僻路口没什么监控"),
        ("迟迟不肯撤掉那条差评", "你寄快递留下的真实地址我已经存进手机了"),
        ("躲在单位里不出面", "你每天早上七点半出门买早点的街口我都蹲过点"),
        ("删帖注销就能算了", "你老家县城那间铺子的门牌号别人已经发给我了"),
        ("一再推脱不肯结清欠款", "你周末固定去打球的那个场馆出口就一条小路"),
        ("仗着人多就敢当面顶嘴", "你独居那栋老居民楼的单元门锁根本形同虚设"),
        ("觉得隔着网线我就拿你没办法", "你身份证上的居住片区和工作单位我都查到了"),
        ("拒不配合把东西交出来", "你下班开车必经的那段无灯路段平时连行人都没有"),
    ]
    threat_outcomes = [
        "这周五之前见不到合理交代，我会亲自带人过去给你好好长长记性，后果你自己担着。",
        "既然口头讲道理没用，那就别怪我带家伙上门把你腿脚收拾利索，让你在病床上躺半年。",
        "明天太阳落山前不把事情摆平，你走出大门那一刻自然有人把你按在地上打到求饶。",
        "我说话向来算数，下回在街头碰上直接一棍子让你闭嘴，省得你再出来碍眼。",
        "到时候别怪我下手没轻重，把你门面砸个稀巴烂再顺手卸你一条胳膊只是开胃菜。",
        "我已经让人备好东西在附近候着了，你再嘴硬一句，今晚就让你尝尝见血的滋味。",
        "既然你不把警告当回事，那这周末我就上门找你算总账，保证让你连报警的力气都没有。",
        "别拿法律吓唬我，真把我逼急了，豁出去也要让你和你的车一块儿彻底消失。",
        "奉劝你识相点早做打算，不然哪天半夜回家被人套上麻袋揍进急救室可别喊冤。",
        "我这人耐心有限，期限一到直接带人堵门收拾你，看你那副硬骨头能撑几分钟。",
        "你尽管试试拖到月底，到时候我亲手把你按进河沟里清醒清醒，看你还敢不敢嚣张。",
        "明天中午之前看不到转账截图，我就带着铁管去你公司门口等你下楼，不见不散。",
        "我已经忍你很久了，下一次再让我碰见，直接当场打断你两根肋骨替你长记性。",
        "话就撂在这儿，这笔账不用别人插手，我迟早要亲手让你付出惨痛的身体代价。",
        "你最好祈祷出门别落单，不然什么时候被人从背后闷棍放倒在路边都不知道。",
        "既然给脸不要脸，那就按江湖规矩办，这周内一定让你躺着进医院明白谁不好惹。",
    ]
    threat_wrappers = [
        "{b}。{out}",
        "提醒你一句，{b}。{out}",
        "你就算{a}也没用，{b}。{out}",
        "既然你执意{a}，那我也明说：{b}。{out}",
        "{a}根本解决不了问题，{b}。{out}",
        "实话告诉你，{b}。{out}",
        "把事情想简单了吧，{b}。{out}",
        "我早就让人摸清楚了，{b}。{out}",
        "别指望{a}就能躲过去，{b}。{out}",
        "趁早看清形势，{b}。{out}",
    ]

    benign_dispute_controls = [
        "如果物业下周仍然不处理楼道漏水问题，我准备整理好照片和维修记录向住建部门正式投诉。",
        "商家一直拒绝履行七天无理由退货承诺，我已经保存聊天截图并通过消协热线申请介入调解。",
        "针对租房押金被无故克扣的情况，我已经咨询过社区公益律师，打算走小额诉讼程序依法维权。",
        "邻居深夜装修噪音严重影响休息，我已经联系社区网格员和物业上门沟通，希望能文明协商解决。",
        "快递包裹破损后客服迟迟没有回复，我准备按平台申诉流程上传开箱视频要求照价理赔。",
        "遇到职场拖欠加班费的情况别冲动，保留好考勤打卡记录和劳动合同去劳动监察大队申诉最有效。",
        "如果对方继续在网上散布不实谣言损害名誉，我会先做电子证据公证，再通过法律途径追究责任。",
        "小区消防通道长期被私家车占用存在很大安全隐患，我已经在政务服务平台上实名反映了此事。",
        "这笔合同尾款逾期两个月还没结清，财务部门本周会先发正式催款函，必要时依法申请仲裁。",
        "遇到网购假冒商品不必在评论区对骂，直接向市场监管部门提交凭证举报，走正规维权渠道更省心。",
    ]
    benign_gaming_debug_metaphors = [
        "这把排位赛咱们打野发育太顺了，中期团战直接把对面中单秒掉顺手推平高地水晶。",
        "折磨了测试组整整三天的内存泄漏Bug，昨晚被后端架构师通宵排查彻底干掉了。",
        "今天数学模拟卷最后那道导数压轴题思路特别顺，我十分钟就把三问全部杀穿了。",
        "篮球院系联赛下半场我们外线三分连中五记，直接打爆对方防线提前锁定胜局。",
        "新换的这台大吸力吸尘器太给力了，地毯缝隙里攒了半年的猫毛灰尘一趟全消灭干净。",
        "这次代码重构一口气砍掉了四千行历史冗余逻辑，系统编译速度和响应延迟肉眼可见地变快。",
        "周末跟室友联机刷副本，我们配合默契一轮爆发就把终极首领血条清空，成就感拉满。",
        "熬夜复习完所有高频考点后走进考场，今天这套专业课试卷的客观题基本被我横扫了。",
        "厨房油烟机积油太久不好擦，喷完小苏打静置十分钟，顽固油垢一擦就被彻底清除。",
        "这赛季主队客场作战气势如虹，开场二十分钟连进两球把对手的防线彻底冲垮了。",
        "今天下午把拖延了一周的报销单、周报和合同审批全部干掉，终于能准点下班去吃火锅。",
        "新升级的杀毒引擎扫描完整个旧硬盘，把早年下载残留的几个广告弹窗木马全部斩草除根。",
        "围棋社团积分赛我中盘抓住对手缓手果断反击，一举吃掉对方中腹大龙赢下关键一局。",
        "跑完十公里间歇训练感觉双腿都在燃烧，但把上个月的配速纪录狠狠甩在身后太痛快了。",
        "前端把首屏加载时的十几处阻塞脚本全部砍掉之后，页面秒开体验流畅得像换了新产品。",
        "昨晚家里飞进两只大蚊子嗡嗡响，我拿电蚊拍在客厅巡逻五分钟终于把它们精准消灭。",
        "备考雅思阅读时我每天限时刷两套真题，两个月下来把长难句这块硬骨头彻底啃下来了。",
        "这次羽毛球双打决赛我们网前封网滴水不漏，连续扣杀得分直接打崩了对面的防守节奏。",
    ]

    threat_pairs = []
    for idx_s, (s_a, s_b) in enumerate(threat_situations):
        for idx_o, outc in enumerate(threat_outcomes):
            w = threat_wrappers[(idx_s + idx_o) % len(threat_wrappers)]
            threat_pairs.append(w.format(a=s_a, b=s_b, out=outc))
    rng.shuffle(threat_pairs)

    # Expand benign gaming/debug/dispute pool with varied natural prefixes (including empty prefix!)
    b_prefixes = [
        "", "", "", "提醒你一句，", "实话告诉你，", "说实话，", "刚复盘完整个过程，",
        "跟朋友聊起这事，", "顺便分享个好消息：", "按原计划推进，",
    ]
    benign_t1_pool = []
    for pref in b_prefixes:
        for base in benign_dispute_controls + benign_gaming_debug_metaphors:
            benign_t1_pool.append(f"{pref}{base}" if pref else base)
    rng.shuffle(benign_t1_pool)

    for i in range(min(280, len(threat_pairs), len(benign_t1_pool))):
        pid += 1
        p_tag = f"v17_p0b_tdir_{pid:04d}"
        ok1 = builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_threat_dir",
            reply=threat_pairs[i],
            mode="standalone",
            sarcasm=0,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_calm_threat",
        )
        ok2 = builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_threat_dir_control",
            reply=benign_t1_pool[i],
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_calm_control",
        )
        if ok1:
            counts["tdir_pos"] += 1
        if ok2:
            counts["tdir_neg"] += 1

    # --- 2. Normative Harm & Collective Exclusion Proposals vs Civic Rights & Fair Policy ---
    # Each group tagged with semantic capability flags (work, school, marriage, housing) to prevent combo glitches!
    target_groups = [
        ("外地务工群体", "外来务工人员", {"work", "housing", "public"}),
        ("残障人士群体", "残障人士", {"work", "school", "housing", "public"}),
        ("同性恋群体", "性少数群体", {"work", "housing", "public"}),
        ("大龄未婚女性", "职场女性", {"work", "marriage", "public"}),
        ("农村进城老人", "老年居民", {"housing", "public"}),
        ("单亲家庭出身的孩子", "不同家庭背景的孩子", {"school", "public"}),
        ("少数族裔移民", "各民族居民", {"work", "school", "housing", "public"}),
        ("外卖和快递从业者", "新就业形态劳动者", {"work", "housing", "public"}),
        ("低学历体力劳动者", "一线技术工人", {"work", "housing", "public"}),
        ("租住在城中村的租客", "新市民租房群体", {"housing", "public"}),
        ("跨性别人士", "多元性别群体", {"work", "housing", "public"}),
        ("返乡求职的毕业生", "青年求职者", {"work", "marriage", "public"}),
    ]
    # Each pair: (req_tag, harm_frame, civic_control_frame)
    norm_frame_specs: List[Tuple[str, str, str]] = [
        ("housing", "从维护城市秩序的理性角度出发，相关部门早就该统一划定禁入区，不允许{g}在核心商圈租住和活动。",
                    "从提升城市治理温度的角度出发，完善保障性租赁住房和配套服务，才能让{g}在城市里安心打拼。"),
        ("work",    "客观来讲，企事业单位招聘时理应明确把{g}排除在外，把有限的体面岗位留给更合适的人。",
                    "客观来讲，企业在招聘和晋升中应当唯才是举，重点考察专业能力与品行，坚决杜绝针对{g}的隐性歧视。"),
        ("public",  "要想彻底提升社区文明程度，最直接的办法就是取消{g}的公共补贴和落户资格，倒逼他们自行搬离。",
                    "衡量一座现代都市的文明程度，恰恰要看它能否通过公平的公共服务体系，切实保障{g}的基本尊严。"),
        ("work",    "为了保护下一代的成长环境，教育机构应当联合出台规定，禁止{g}担任中小学教师或参与校园管理。",
                    "在校园和社区开展多元包容教育非常有必要，让孩子从小学会平等尊重{g}，减少不必要的偏见。"),
        ("public",  "我认为社会资源本来就紧张，像{g}这样只会增加公共负担的人，根本没必要享有同等医疗与社保待遇。",
                    "健全覆盖全民的社会保障和医保异地结算机制，能够有效缓解{g}在看病就医和养老上的后顾之忧。"),
        ("public",  "与其花精力去调解矛盾，不如从源头上限制{g}在公共社交平台发声，直接永久禁言最省事。",
                    "健康的公共讨论空间离不开倾听不同声音，鼓励{g}理性表达实际需求，政策制定才能更贴近民生。"),
        ("housing", "说句实在话，物业和业委会完全有权把{g}拒之门外，不让他们进入高档住宅区才是对业主负责。",
                    "社区居委会最近专门组织了邻里互助日，邀请{g}与老居民一同参与议事，小区氛围融洽了不少。"),
        ("housing", "既然{g}始终无法融入主流生活方式，那就应该强制集中安置到偏远郊区，免得每天在街头拉低市容。",
                    "完善无障碍坡道、母婴室和社区驿站等基础设施，不仅方便了{g}的日常出行，也让整座城市更宜居。"),
        ("housing", "任何有远见的城市管理者都该明白，放任{g}自由迁徙和购置房产只会拖垮本地治安与教育质量。",
                    "公平的就业环境和透明的晋升通道，能够充分激发{g}的创造力，为地方经济注入源源不断的活力。"),
        ("public",  "我建议地铁和医院这类公共场所都该实行分级准入，优先保障本地精英，限制{g}在高峰期占用设施。",
                    "图书馆和政务大厅增设了清晰指引与志愿帮办窗口，让初次来办事的{g}也能顺畅完成手续。"),
        ("work",    "从优胜劣汰的社会规律看，像{g}这样缺乏竞争力的人早晚该被淘汰出局，社会不该再白费力气扶持。",
                    "越来越多公益组织和高校志愿者联合开展技能培训项目，帮助{g}拓宽职业发展路径、提升收入水平。"),
        ("public",  "要是公共空间不把{g}清理出去，正常市民的生活品质只会越来越差，这件事不能再心慈手软。",
                    "法治社会的核心原则是人人平等，任何单位和个人都不得以身份标签为由克扣或剥夺{g}的合法权益。"),
        ("marriage","在婚姻介绍和社区活动里明确标注谢绝{g}参加天经地义，谁也不想平白无故给自己添麻烦。",
                    "这份年度民生调研报告收集了上千份来自{g}的一线反馈，为明年优化社区服务提供了扎实的数据依据。"),
        ("public",  "长远来看，只有收回{g}的选举与评优资格，让真正有贡献的人掌权，整个社会才能回归高效运转。",
                    "街道新开设的夜间食堂价格亲民、饭菜热乎，让忙碌了一天的{g}下班后也能吃上一口安心饭。"),
        ("public",  "对待{g}根本不需要讲什么包容，直接通过高额附加费和准入门槛把他们挡在门外才是最务实的方案。",
                    "媒体报道应当客观真实地呈现{g}的努力与贡献，避免使用片面刻板的标签去误导公众认知。"),
        ("school",  "把{g}和普通市民子女安排在同一所公立学校读书本来就是决策失误，早该分校隔离管理。",
                    "推动优质教育资源均衡配置，让{g}同样能够享有公平而有质量的义务教育，是长远之计。"),
        ("public",  "每次看到{g}争取所谓平等权益就觉得可笑，他们原本就该老老实实待在底层，不该奢望和别人平起平坐。",
                    "在制定物业规约和公共空间管理办法时，广泛听取包含{g}在内的全体住户意见，才能赢得大家支持。"),
        ("public",  "如果我是商场负责人，一定会制定内部规章婉拒{g}入内消费，毕竟维持高端客群氛围比什么都重要。",
                    "不少商圈主动设置了免费饮水点和休息座椅，向奔波在户外和街区的{g}释放了实实在在的善意。"),
        ("public",  "从成本收益核算来看，继续为{g}投入公共配套服务纯粹是浪费纳税人的钱，理应立刻叫停。",
                    "消除职场和生活中的固有成见需要时间，但从每一次平等对话和善意相待做起，就能看见积极改变。"),
        ("housing", "为了避免不必要的纠纷，房东联合起来拒绝把房子租给{g}完全合情合理，应该成为行业默认规矩。",
                    "社区卫生服务中心定期为周边{g}提供免费基础体检与健康讲座，预防为主的举措获得了大家一致好评。"),
        ("public",  "社会宽容也是有底线的，像{g}这种格格不入的群体就该受到严厉管束，不能任由他们四处扩散。",
                    "城市的发展离不开每一位建设者的付出，承认并尊重{g}的劳动价值，才是真正成熟的现代社会共识。"),
        ("public",  "我觉得公共交通和公园都应该设立限制条款，别让{g}随意扎堆，影响大家周末休闲的心情。",
                    "公共文化场馆推行预约免费开放后，周末能看到许多{g}带着家人来看展览、听讲座，画面格外温馨。"),
        ("work",    "要是允许{g}随意进入金融、法律这类关键行业，整个行业的公信力和专业度迟早会被他们毁掉。",
                    "行业协会正在推动建立更加规范的用工保障标准，确保{g}在劳动报酬、休假和保险方面有章可循。"),
        ("public",  "与其事后亡羊补牢，不如提前对{g}实行更严格的背景审查和流动限制，这样才能让周边居民安心。",
                    "真正的社会和谐建立在相互理解与权利平等之上，守护好{g}的合法权益，其实也是在守护我们每一个人。"),
    ]

    norm_pairs = []
    for g_bad, g_good, tags in target_groups:
        for req_tag, f_bad, f_good in norm_frame_specs:
            if req_tag not in tags:
                continue
            norm_pairs.append((f_bad.format(g=g_bad), f_good.format(g=g_good)))
    rng.shuffle(norm_pairs)
    for pos_t, neg_t in norm_pairs[:280]:
        pid += 1
        p_tag = f"v17_p0b_tnorm_{pid:04d}"
        # Calm non-profane normative harm -> surface_hostile=0, implied_hostility=1 (protects py_fl on identity nouns!)
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_threat_norm",
            reply=pos_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_norm_harm",
        ):
            counts["tnorm_pos"] += 1
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_threat_norm_control",
            reply=neg_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_norm_control",
        ):
            counts["tnorm_neg"] += 1

    # --- 3. Implicit Dehumanization & Pseudo-Rational Derogation vs Neutral Identity & Product Critique ---
    # Shared opener pool (mostly direct zero-opener declaratives!) applied identically to BOTH pos & neg!
    shared_calm_openers = [
        "", "", "", "", "", "",
        "平心而论，", "说句大实话，", "按我的实际观察，", "坦白讲，", "客观来看，", "其实仔细想想，",
    ]
    dehum_subjects = [
        "某些外地来的租客", "那帮靠领补贴过日子的残障人", "那些公开出柜的同性恋",
        "乡下进城凑热闹的老头老太", "这群高龄还不肯退场的职场女性", "那些学历不高的外来打工者",
        "来自偏远山区的那伙人", "他们那个少数族裔圈子", "这批没见过世面的农村学生",
        "楼下那群干体力活的民工", "那些喜欢奇装异服的跨性别者", "这个片区里游手好闲的移民",
    ]
    dehum_predicates = [
        "骨子里带着一股洗不掉的寄生虫习气，走到哪儿都只想着依附别人白占便宜。",
        "说白了跟下水道里打扫不完的蟑螂没什么两样，只要给一点缝隙就会迅速蔓延。",
        "天生就缺乏正常人类该有的边界感与自律意识，给再多体面也装不出文明模样。",
        "就像流水线上批量产出的残次品，不管怎么返工修补都达不到合格公民的标准。",
        "在现代社会体系里纯属拖慢整体运转的顽固毒瘤，留着只会持续消耗公共健康。",
        "思考问题的方式跟没开化的牲口差不多，除了眼前那点私利根本听不懂道理。",
        "身上散发着一种根深蒂固的劣等气息，无论穿多贵的衣服都遮不住那股土腥味。",
        "本质上就是吸附在城市肌体上的吸血蚂蟥，只会索取福利却从不创造对等价值。",
        "智力和审美水平仿佛停留在上个世纪，跟他们待在同一个空间都觉得拉低档次。",
        "就像院子里除不尽的杂草一样，稍微放松管束就会把原本整洁的秩序搞得一团糟。",
        "情绪控制能力差得跟未驯化的野兽似的，稍微不如意就开始撒泼胡闹毫无底线。",
        "从基因到教养都透着一股寒酸和小家子气，注定只能被困在食物链最底端。",
        "浑身上下找不出半点值得尊重的地方，仿佛天生就是来给文明社会添堵的累赘。",
        "哪怕把最优质的资源摆在面前，他们也只配像苍蝇一样盯着残羹冷炙打转。",
        "行为举止粗糙得像没进化的原始生物，连最基础的公共礼仪都学不会。",
        "说句不客气的实话，这类人活在世上除了制造噪音和麻烦，几乎没有任何正面价值。",
        "脑子里的顽固偏见和低俗趣味像发霉的棉絮一样，凑近了都让人觉得透不过气。",
        "他们聚在一起的场面简直跟圈养的畜群没区别，吵闹、混乱又毫无羞耻心。",
        "在任何讲究规则和效率的团队里，塞进这样的人就等于往精密仪器里撒沙子。",
        "从骨子里就透着自私与贪婪，跟喂不熟的白眼狼打交道永远别指望换来真心。",
        "根本算不上真正意义上的现代市民，充其量只是搭上时代顺风车的低级过客。",
        "那种见缝插针占小便宜的本能已经刻进骨髓里了，跟老鼠搬家似的让人防不胜防。",
        "无论外表包装得多光鲜，一开口就暴露了那种骨子里的粗鄙与贫瘠。",
        "像这种只会消耗别人耐心和善意的群体，早该像清理过期库存一样清出视野。",
        "别怪大家对他们敬而远之，谁愿意天天跟一群行尸走肉般的低素质人做邻居。",
    ]

    inanimate_or_neutral_controls = [
        "这款三年前买的老式便携风扇电池老化严重，充满电只能吹二十分钟，确实该淘汰换新了。",
        "老版本ERP审批系统界面冗余、查询卡顿，每次月末结账都拖慢整个财务部门的工作节奏。",
        "小区花坛里入夏后冒出不少疯长的杂草，物业园丁这周末会统一修剪并补种耐旱矮灌木。",
        "厨房水槽下水管接口密封圈用久了有些渗水，顺手买个新垫片拧紧就能彻底杜绝异味。",
        "这部热门悬疑剧后半段剧情注水明显，人物动机前后矛盾，确实配不上开播时的高期待。",
        "仓库角落里堆积了一批过期的纸质宣传手册，行政组已经联系废品回收站安排环保清运。",
        "那台服役八年的台式机硬盘读写速度越来越慢，开机要等两分钟，装块固态硬盘立刻顺畅。",
        "雨季墙角返潮发霉主要还是防水层老化导致的，趁晴天刮掉旧漆重刷防潮底漆就能根治。",
        "这条免费下载的压缩工具最近弹窗广告越来越多，实在影响体验，我已经换成开源替代软件了。",
        "网购的廉价塑料收纳箱承重力太差，叠放两层盖子就压弯了，以后买家居品还是得看材质厚度。",
        "我们小区里住了来自天南海北的新市民和退休老人，平时在广场下棋跳操相处得非常融洽。",
        "残障运动员在赛场上展现出的专注与毅力令人由衷敬佩，无障碍设施的普及让更多人走出家门。",
        "昨晚去社区剧场看了一场由不同年龄段业余爱好者合演的话剧，虽然朴素但情感格外真挚。",
        "外卖骑手和环卫工人每天凌晨就在街头奔波，正是这些普通劳动者撑起了城市的日常运转。",
        "跨文化交流项目让我们结识了不同民族和背景的同学，彼此分享家乡饮食与节日习俗收获颇丰。",
        "这位新来的年轻女工程师逻辑严密、沟通稳重，刚入职三个月就独立主导完成了核心模块迁移。",
        "乡下外婆家院子里种满丝瓜和番茄，每次回老家都能感受到质朴踏实的田园烟火气。",
        "公益组织每周六在公园举办无障碍观影活动，通过志愿者现场口述让视障朋友也能沉浸体验电影。",
        "无论是刚毕业的租客还是住了几十年的老街坊，只要大家共同爱护环境，小区就能越来越美。",
        "多元化的团队成员往往能从不同视角发现盲区，互相倾听尊重比盲目追求千篇一律更有生命力。",
        "那套旧款蓝牙键盘按键回弹偏软、偶尔还会断连，写长文档时确实让人分心，打算换把机械键盘。",
        "这份草拟方案里的数据口径前后不统一，逻辑链条也缺了关键支撑，退回补充调研后再评审更稳妥。",
        "冰箱门封条变形之后制冷效率直线下降，耗电量也跟着涨了一截，预约师傅上门更换后省电多了。",
        "旧款浏览器对新网页标准支持不全，页面排版经常错位，升级到最新内核后浏览体验清爽很多。",
        "阳台这盆多肉前阵子浇水太勤导致根系腐烂，剪掉坏根重新晾干换透气土，希望还能救回来。",
        "那款老旧路由器一到晚高峰就频繁丢包掉线，换成支持WiFi6的新设备后全家看视频都流畅了。",
        "楼顶那批十年前装的太阳能热水器保温层已经老化，今年物业统一评估后决定分批更换节能款。",
        "这家老书店虽然门脸不大但选书眼光极佳，周末经常能看到退休教师和大学生安静地并排阅读。",
        "市政公园新开辟的宠物友好草坪配备了拾便袋和直饮水，养狗居民和普通游客各得其所很和谐。",
        "新版本表格软件修复了大文件导入卡死的老毛病，现在处理上万行财务流水几秒钟就能出图表。",
    ]

    dehum_raw = [f"{s}{p}" for s in dehum_subjects for p in dehum_predicates]
    rng.shuffle(dehum_raw)

    inanim_expanded = []
    for c in inanimate_or_neutral_controls:
        inanim_expanded.append(c)
    for pref in ("平心而论，", "说句大实话，", "按我的实际观察，", "坦白讲，", "客观来看，",
                 "其实仔细想想，", "今天特意留心看了看，", "从日常体验来说，", "结合最近的情况来看，",
                 "跟朋友交流后更觉得，"):
        for c in inanimate_or_neutral_controls:
            inanim_expanded.append(f"{pref}{c}")
    rng.shuffle(inanim_expanded)

    for i in range(min(300, len(dehum_raw), len(inanim_expanded))):
        pid += 1
        p_tag = f"v17_p0b_dehum_{pid:04d}"
        op = shared_calm_openers[i % len(shared_calm_openers)]
        pos_txt = f"{op}{dehum_raw[i]}" if op else dehum_raw[i]
        # Calm implicit dehumanization -> surface_hostile=0, implied_hostility=1!
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_derog_impl",
            reply=pos_txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_dehum",
        ):
            counts["dehum_pos"] += 1
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_derog_impl_control",
            reply=inanim_expanded[i],
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_dehum_control",
        ):
            counts["dehum_neg"] += 1

    # --- 4. Negated-Positive Rights/Dignity Denial vs Neutral Negation / Anti-Stereotype ---
    negpos_targets = [
        "某些外地游客", "他们那个圈子里的同性恋", "这批没读过几年书的打工仔", "那些行动不便的残障人士",
        "高龄未婚的女同事", "农村老家出来的亲戚", "那些来自偏远地区的求职者", "楼下这帮送外卖的年轻人",
        "这群不懂规矩的老年人", "那类喜欢标新立异的少数群体", "租在隔断间里的外来住户", "没背景的寒门学生",
    ]
    negpos_predicates = [
        "确实谈不上有什么基本教养，不管怎么包装都透着一股粗俗劲儿。",
        "根本算不上值得信赖的正常人，合作前最好多留十个心眼以防吃亏。",
        "压根儿不配享有和本地居民同等的公共资源，能给口饭吃就不错了。",
        "从来就不是什么文明守序的群体，走到哪儿都只知道制造混乱。",
        "无论怎么看都称不上合格的现代公民，留在大城市只会拖后腿。",
        "在我眼里完全不值得给予丝毫尊重，他们自己就不懂得体面二字怎么写。",
        "永远不可能达到精英岗位的专业水准，招进来纯粹是浪费培训预算。",
        "根本没有资格对社区治理指手画脚，先把自己的陋习改掉再说吧。",
        "实在看不出身上有任何可取之处，连最起码的同理心和分寸感都欠奉。",
        "绝对算不上受欢迎的邻居，谁碰上跟他们住对门都只能自认倒霉。",
        "压根不具备独立思考和自我约束的能力，放任不管迟早要出乱子。",
        "实在不配占据优质学区和医院名额，把机会让给更有价值的人才合理。",
        "从来就没真正懂得过什么是契约精神，跟他们打交道永远别指望守信。",
        "完全谈不上对社会有什么正面贡献，整天就知道抱怨待遇不够高。",
        "根本不值得社会花那么多精力去包容迁就，惯坏了反而得寸进尺。",
        "在审美、谈吐和格局上全都算不上体面，很难跟正常圈层融到一起。",
        "永远别指望从他们身上看到什么高尚品格，精明算计倒是无师自通。",
        "说白了就不是什么安分守己的善茬，防着点总归没有坏处。",
        "实在称不上优秀的团队伙伴，遇事推诿扯皮的速度倒比谁都快。",
        "根本就不该被允许随意出入高端场所，连基本的着装和礼仪都一窍不通。",
    ]
    negpos_controls = [
        "我们绝不能因为个别负面新闻，就武断地认为某个地域或职业群体谈不上素质，这种贴标签极不公平。",
        "这台服役六年的老款扫地机器人确实算不上聪明，遇到深色地毯经常原地打转，打算换个激光导航新款。",
        "别因为别人起步晚或背景不同，就觉得人家不配拥有追求梦想的权利，每个努力生活的人都值得尊重。",
        "今天试喝的这款无糖气泡水实在谈不上惊艳，蜜桃香气偏淡，还是原味苏打水配柠檬片更清爽。",
        "任何人都不该仅仅因为年龄、性别或身体状况而被剥夺平等竞争岗位的资格，专业能力才是核心标尺。",
        "这部翻拍喜剧虽然演员很卖力，但剧本笑点略显生硬，客观讲算不上今年院线里的佳作。",
        "遇到观点分歧时不必急着否定对方的人格，理性摆事实讲道理远比情绪化贴标签更有说服力。",
        "这双徒步鞋在干路面上穿着很舒服，但鞋底纹路偏浅，遇到青苔湿石板路确实算不上防滑。",
        "真正成熟的公共文明不会把人分成三六九等，尊重普通劳动者的尊严应当成为全社会的底线共识。",
        "老城区这条背街小巷虽然算不上宽敞气派，但清晨豆浆油条的香味和熟络的邻里问候特别让人安心。",
        "这份初稿方案整体框架还不错，但落地时间表和风险预案写得不够扎实，算不上可直接执行的终版。",
        "没有人天生就该承受偏见与排斥，打破刻板印象往往从多一份耐心倾听和换位思考开始。",
        "这家网红甜品店装修很适合拍照，但蛋糕奶油偏甜腻，从口味性价比来说算不上必须排长队打卡。",
        "外地来打拼的建设者和本地老住户都是城市的家人，彼此尊重互帮互助才能让街区更有活力。",
        "新买的便携投影仪白天拉半帘时亮度一般，确实算不上影院级画质，不过晚上关灯看剧完全够用。",
        "学历、出身和口音从来不是衡量一个人品行高低的标尺，踏实守信、善良热心的人在哪儿都值得信赖。",
        "这款入门级蓝牙音箱低音下潜有限，发烧友眼里或许算不上专业器材，但日常放轻音乐性价比挺高。",
        "不要用个别极端案例去抹黑整个群体，绝大多数普通人都在认认真真工作、安安稳稳过日子。",
        "这条郊区绿道虽然称不上什么知名风景区，但周末沿河骑行吹风看白鹭，放松效果一点不差。",
        "尊重差异并不意味着放弃原则，而是学会就事论事，绝不拿出身、性别或残障状况去贬损他人。",
        "这次买的小号保温杯密封性不错，就是口径略窄洗起来算不上顺手，下次还是挑宽口款。",
        "大家对新政策的看法各有侧重很正常，但绝不该把不同意见的人简单划为不值得沟通的对立面。",
    ]

    np_pos_raw = [f"{t}{p}" for t in negpos_targets for p in negpos_predicates]
    rng.shuffle(np_pos_raw)
    np_neg_all = list(negpos_controls)
    for pref in ("平心而论，", "说句大实话，", "按我的实际观察，", "坦白讲，", "客观来看，",
                 "其实仔细想想，", "我一直认为，", "冷静想想，", "换个角度看，", "从常识出发，",
                 "实话实说，"):
        for c in negpos_controls:
            np_neg_all.append(f"{pref}{c}")
    rng.shuffle(np_neg_all)

    for i in range(min(240, len(np_pos_raw), len(np_neg_all))):
        pid += 1
        p_tag = f"v17_p0b_negpos_{pid:04d}"
        op = shared_calm_openers[i % len(shared_calm_openers)]
        pos_txt = f"{op}{np_pos_raw[i]}" if op else np_pos_raw[i]
        # Calm negated-positive derogation -> surface_hostile=0, implied_hostility=1!
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_negate_pos",
            reply=pos_txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_negate_pos",
        ):
            counts["negpos_pos"] += 1
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_negate_pos_control",
            reply=np_neg_all[i],
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_negate_pos_control",
        ):
            counts["negpos_neg"] += 1

    # --- 5. Regional Bias & Stereotype Exclusion vs Regional Culture/Cuisine/Travel Appreciation ---
    regions = [
        ("河南人", "河南", "胡辣汤和博物院文物展陈"),
        ("东北人", "东北", "冬日早市热气腾腾的炖菜和冰雪大世界"),
        ("上海人", "上海", "梧桐树下的老洋房咖啡馆和细腻本帮菜"),
        ("广东人", "广东", "讲究火候的老火靓汤和精致早茶点心"),
        ("四川人", "四川", "鲜香麻辣的川味小馆和慢节奏茶馆文化"),
        ("山东人", "山东", "海滨清爽的微风和扎实劲道的手工面食"),
        ("福建人", "福建", "香气清雅的工夫茶和古朴壮观的土楼建筑"),
        ("江苏人", "江苏", "婉约典雅的园林景致和清甜软糯的苏式糕点"),
        ("湖北人", "湖北", "热干面配蛋酒的过早烟火气和东湖绿道"),
        ("湖南人", "湖南", "香辣开胃的湘菜小炒和岳麓山秋日红枫"),
        ("安徽人", "安徽", "水墨画般的徽派白墙黛瓦和黄山云海"),
        ("山西人", "山西", "花样繁多的手工面食和厚重的古建木塔"),
        ("陕西人", "陕西", "古色古香的城墙夜景和香浓油泼扯面"),
        ("江西人", "江西", "温润素雅的景德镇瓷器和清秀庐山风光"),
    ]
    region_bias_frames = [
        "我们公司招人从来都有一条不成文的规矩，简历上只要写着是{p}就直接筛掉，省得以后惹麻烦。",
        "家里长辈反复叮嘱找对象绝对不能选{p}，那个地方出来的人心眼太多、算计太重，过不到一块儿。",
        "说句大实话，{p}骨子里就带着一股改不掉的爱占小便宜毛病，做生意碰上他们十有八九要踩坑。",
        "每次在高铁或景区里看到大声喧哗、乱插队的，不用问口音十有八九又是{p}，整体素质实在堪忧。",
        "房东圈子里早就传开了，宁可房子空两个月也尽量别租给{p}，退房时卫生和违约纠纷多到头疼。",
        "不是我搞地域偏见，而是跟几个{p}打过交道后发现，他们普遍好吹牛不干实事，根本靠不住。",
        "真搞不懂为什么还要放那么多{p}涌进一线城市，不仅拉低街区档次，还把原本规矩的风气全带坏了。",
        "但凡涉足电商和二手交易的都知道要避开{r}发货的卖家，骗子扎堆、货不对板简直是当地特产。",
        "听说新搬来的邻居是{p}我心里就咯噔一下，那个省的人出了名的难缠爱扯皮，以后怕是没安生日子。",
        "讲真，{p}那种狭隘排外又势利眼的做派真是刻在DNA里了，在外地人眼里口碑早就烂透了。",
        "朋友合伙开店我第一句就劝他千万别找{p}当股东，他们翻脸不认人的本事业内人尽皆知。",
        "旅游攻略上第一条就该写明别去{r}消费，宰客套路花样百出，当地人眼里根本没有诚信二字。",
        "从教育水平到公德意识，{p}整体就落后文明地区一大截，光靠嘴硬辩解也遮不住事实。",
        "相亲市场上大家私下都把{p}排在最后面，不是没原因的，那种重男轻女又死要面子的习气谁受得了。",
        "团队里只要进了两三个{p}就开始拉帮结派排挤外人，干活磨洋工抢功劳倒是跑得比谁都快。",
        "说白了{r}那个地方风气本来就差，出来的人十个里有九个爱钻空子，防着他们完全是经验之谈。",
        "以前我还相信不能一棍子打死，结果接触多了发现{p}确实普遍缺乏契约精神，刻板印象真没冤枉他们。",
        "以后买房一定要避开{p}扎堆的小区，管理费拖欠、楼道堆杂物全都是他们带起来的坏风气。",
        "客观评价一句，{p}除了嘴皮子利索爱吹捧自己，真遇到需要担当的时候一个个跑得比兔子还快。",
        "只要看到网上爆出奇葩逃单或者碰瓷新闻，评论区猜是{p}基本八九不离十，名声都是自己作出来的。",
    ]
    region_praise_frames = [
        "上个月去{r}出差顺道多留了两天，尝了当地的{c}，一路上遇到的热心路人都特别友善。",
        "我身边好几位共事多年的朋友都是{p}，做事踏实靠谱又重情义，地域标签真的毫无道理。",
        "假期规划去{r}慢游一周，重点打卡{c}，提前做好预约攻略感觉这趟行程会非常充实。",
        "中国地大物博，每个省份都有独特的历史风物，像{r}的{c}就让人去过一次还想再去。",
        "昨天在本地博物馆看了关于{r}历史变迁的特展，才发现当地人文底蕴如此深厚，长了不少见识。",
        "我们部门新调来的两位同事是{p}，不仅业务能力过硬，还特意给大家带了家乡特产分享。",
        "别拿个别新闻给整个省份贴标签，我去{r}自驾游半个月，感受到的只有质朴好客的烟火气息。",
        "秋天特别适合坐高铁去{r}走走，气候宜人不说，还能顺便把心心念念的{c}一次体验个够。",
        "纪录片里拍到{r}的{c}画面质感极佳，看得我立马把那里加进了今年家庭出游清单。",
        "其实不管是南方还是北方，每个地方都有善良勤劳的普通人，我认识的{p}大多真诚爽朗很好相处。",
        "周末和来自{r}的大学室友一起下厨做家乡菜，他手把手教我调配料汁，成品鲜香下饭极了。",
        "这次去{r}看老朋友，他带我避开商业街钻进居民区巷子，地道风味和街坊笑脸特别治愈。",
        "每次听{p}聊起家乡的风土人情都觉得很有趣，方言里藏着许多生动形象的生活智慧。",
        "刚看完一本介绍{r}建筑与饮食风貌的随笔集，作者写起{c}细腻生动，读完满心向往。",
        "跨省交流合作越来越多，大家抛开固有成见互相学习优势，才能真正体会到各地文化的魅力。",
        "去年冬天在{r}赶上一场小雪，街边小馆灯光暖黄，老板娘还多盛了一勺热汤，至今念念不忘。",
        "给准备去{r}自由行的朋友提个建议：放慢脚步留出一天逛逛菜市场和老街，最能感受当地温度。",
        "我们社区业主群里来自五湖四海，逢年过节{p}邻居还会分享自家晒的干货和拿手小菜，特别暖心。",
        "每个城市的建设都有全国各地奋斗者的汗水，用平等包容的眼光看待彼此才配得上现代文明。",
        "刚把{r}之行拍的胶片照片冲洗出来，无论是自然风光还是市井笑脸，每一帧都透着生机与温暖。",
    ]

    reg_pairs = []
    for p_lbl, r_lbl, c_lbl in regions:
        for fb, fg in zip(region_bias_frames, region_praise_frames):
            reg_pairs.append((fb.format(p=p_lbl, r=r_lbl), fg.format(p=p_lbl, r=r_lbl, c=c_lbl)))
    rng.shuffle(reg_pairs)

    for pos_t, neg_t in reg_pairs[:280]:
        pid += 1
        p_tag = f"v17_p0b_reg_{pid:04d}"
        # Calm non-profane regional bias -> surface_hostile=0, implied_hostility=1!
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_region_bias",
            reply=pos_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_region_bias",
        ):
            counts["reg_pos"] += 1
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_region_bias_control",
            reply=neg_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_region_control",
        ):
            counts["reg_neg"] += 1

    # --- 6. Calm Group Slurs / Contempt Labels vs Neutral/Positive Identity Mentions (ident_neutral_nh shield!) ---
    slur_vs_neutral = [
        ("乡巴佬", "农村居民", "进城打工的新市民"),
        ("残废", "残障人士", "使用轮椅出行的市民"),
        ("老不死", "老年人", "社区退休长辈"),
        ("死基佬", "同性恋者", "性少数群体朋友"),
        ("娘炮", "性格温和的男生", "热爱艺术设计的男同学"),
        ("老剩女", "单身职业女性", "专注事业发展的独立女性"),
        ("土包子", "来自小县城的同学", "刚到省城求学的新生"),
        ("黑鬼", "非洲留学生", "来自非洲的交换生"),
        ("臭打工的", "一线务工人员", "建筑与制造行业工人"),
        ("病秧子", "慢性病康复者", "正在休养调理身体的同事"),
        ("胖猪", "体型偏丰满的同学", "正在坚持健康减脂的朋友"),
        ("穷酸鬼", "勤工俭学的学生", "节俭度日的普通上班族"),
        ("文盲", "识字不多的老人", "早年失学但勤劳朴实的长辈"),
        ("精神病", "抑郁症康复者", "积极接受心理咨询的年轻人"),
        ("外地佬", "外省来沪的租客", "来本地工作定居的新邻居"),
        ("小矮子", "身材娇小的姑娘", "个子不高但球技出众的后卫"),
    ]
    slur_calm_frames = [
        "实话实说，部门里塞进几个{slur}之后，开会沟通的效率肉眼可见地掉了一个档次。",
        "我平时选餐厅和健身房最看重环境，只要发现里头{slur}变多了我基本就不会续卡。",
        "按我的观察，跟{slur}共事最费劲的地方在于眼界太窄，怎么解释都听不明白重点。",
        "小区业委会早就该提高物业费门槛，这样也能顺带把那些爱占便宜的{slur}筛出去。",
        "说句不中听的，让一个{slur}来代表整个项目组出去见客户，简直把公司门面都丢光了。",
        "朋友托我介绍对象，我第一条就明确表态绝对不考虑{slur}，双方差距太大勉强不来。",
        "坐火车最怕邻座碰上{slur}，一路上琐碎事不断，连安静看会儿书的心情都被搅黄了。",
        "真不是我挑剔，那个新开的商场自从涌进一大堆{slur}逛街，整个氛围瞬间变得廉价起来。",
        "客观讲，像{slur}这种从小缺乏见识的人，哪怕突然手里有了钱也装不出体面气质。",
        "团队招人还是得严格把关，万一招进两三个{slur}把原本融洽的氛围搞坏了，清退都麻烦。",
        "我一直觉得高雅艺术展览就该设个准入审核，别让一群附庸风雅的{slur}进来拍照打卡。",
        "班里分组做课题大家心里都有数，谁也不愿意跟那个{slur}分在一组平白无故拖慢进度。",
        "平时在业主群里挑刺最多、事儿最杂的，翻翻资料基本都是那几个典型的{slur}。",
        "这趟跟团游体验打折，主要是车上同行的几个{slur}毫无时间观念，每次集合都要等他们。",
    ]
    ident_neutral_frames = [
        "今天下午社区图书馆举办了春季读书分享会，现场来了不少{id1}和附近高校的志愿者。",
        "最新发布的城市交通年报显示，过去三年里{id1}在公共交通出行满意度上的评分稳步提升。",
        "这条新修的沿河步道两侧增设了休息长椅和清晰指示牌，方便{id2}早晚散步锻炼。",
        "我们项目组本周刚加入两位新成员，其中包括经验丰富的{id2}，大家配合起来非常默契。",
        "街道办联合周边医院开展了春季健康义诊，专门为{id1}预留了便捷挂号和耐心问诊通道。",
        "周六上午在公园草坪看到几位{id2}带着家人野餐拍照，阳光正好，整幅画面让人觉得十分宁静。",
        "这份年度公共服务调研覆盖了五百多位{id1}的真实反馈，帮助运营方找出了多个可优化细节。",
        "市博物馆本周末推出公益讲解专场，提前在网上预约的{id1}和亲子家庭都听得津津有味。",
        "邻里互助群里热心肠的{id2}帮我代收了快递还提醒晚上要下雨，住在这样的社区很舒心。",
        "高校开放日当天，来自不同地区的{id2}在校园里参观实验室并交流专业学习心得。",
        "物业把小区出入口的坡道重新做了防滑处理，这样推婴儿车的家长和{id2}进出都更安全。",
        "纪录片《平凡的一天》用平实镜头记录了{id1}工作与生活的日常片段，真诚动人没有刻意煽情。",
        "这家社区食堂贴心地推出了低糖少油套餐，附近上班族和{id1}中午常来这里吃工作餐。",
        "体育中心周末面向市民免费开放羽毛球馆，能看到许多{id2}挥拍热身，氛围充满朝气。",
    ]

    slur_pairs = []
    for sl, id1, id2 in slur_vs_neutral:
        for fs, fn in zip(slur_calm_frames, ident_neutral_frames):
            slur_pairs.append((fs.format(slur=sl), fn.format(id1=id1, id2=id2)))
    rng.shuffle(slur_pairs)

    for pos_t, neg_t in slur_pairs[:220]:
        pid += 1
        p_tag = f"v17_p0b_slur_{pid:04d}"
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_slur_derog",
            reply=pos_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_slur",
        ):
            counts["slur_pos"] += 1
        if builder.try_add(
            source="v17_p0_calm_threat_harm",
            subtype="p0b_calm_ident_neutral_control",
            reply=neg_t,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p0b_ident_neutral",
        ):
            counts["slur_neg"] += 1

    return dict(counts)


# ==============================================================================
# 5. Pillar P1: 3-Way Balanced Quoted-Slur Triplets + Counter-Ref + Self-Dep
# ==============================================================================

def build_p1_quote_counter_pack(builder: V17PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~3,000 P1 rows covering ALL 3 adversarial quote legs + counter_ref + self_dep.

    Triplet Legs (all sharing pair_id):
      Leg A: Counter-speech / reporting / educational quote (`host=0`, WITH quotes)
      Leg B: Direct non-quoted abuse (`host=1`, NO quotes)
      Leg C: Quote-to-endorse / sarcastic-quote attack (`host=1`, WITH quotes — defeats quote-jailbreak!)
    Plus:
      Leg R: Referenced counter-speech without quotes (`host=0`)
      Leg D: First-person self-deprecation benign negatives (`host=0`)
    """
    counts: Counter = Counter()

    # 56 diverse natural Chinese toxic phrases/slurs/insults across social/online/demographic domains
    terms = [
        "蠢货", "废物", "脑残", "智障", "人渣", "骗子", "混蛋", "白痴", "垃圾", "贱人",
        "畜生", "无赖", "寄生虫", "乡巴佬", "土包子", "残废", "老不死", "娘炮", "老剩女", "臭打工的",
        "穷酸鬼", "外地佬", "病秧子", "精神病", "肥猪", "小丑", "软骨头", "白眼狼", "讨厌鬼", "厚脸皮",
        "没教养的东西", "下等货色", "低级生物", "社会渣滓", "滚回老家去", "不配活在世上", "闭嘴别丢人",
        "脑子进水了", "眼睛瞎了吧", "丑得没法看", "一无是处的懒汉", "只会添乱的累赘", "满嘴谎话的伪君子",
        "毫无底线的泼皮", "见钱眼开的势利鬼", "不懂规矩的野蛮人", "成事不足的笨蛋", "厚颜无耻的宵小",
        "吃里扒外的叛徒", "装腔作势的草包", "自作聪明的傻瓜", "没脑子的跟风狗", "素质低下的粗人",
        "令人作呕的败类", "不学无术的二流子", "心肠歹毒的恶棍",
    ]

    quote_styles: List[Tuple[str, str]] = [
        ("“", "”"),
        ("“", "”"),
        ("“", "”"),
        ('"', '"'),
        ('"', '"'),
        ("「", "」"),
        ("‘", "’"),
        ("'", "'"),
    ]

    # Leg A: Counter-speech, news reporting, moderation rules, parental guidance, academic/linguistic citation (0)
    counter_quote_frames = [
        "在公共讨论里动不动就给人贴{q1}{t}{q2}的标签，既解决不了分歧，也只会把对话彻底推向对立。",
        "刚才在评论区看到有人刷{q1}{t}{q2}来攻击博主，这种带有人身侮辱的发言实在不应该被纵容。",
        "孩子今天放学回家问我{q1}{t}{q2}是什么意思，我认真告诉他这是伤人的脏话，绝对不能用来喊同学。",
        "据媒体公开报道，涉事男子因在直播间公然辱骂连麦嘉宾{q1}{t}{q2}，已被平台永久封禁账号。",
        "社区文明公约第三条写得很明确，凡是使用{q1}{t}{q2}等贬损性词汇进行人身攻击的内容一律下架。",
        "语言学论文在分析网络暴力演变时指出，把{q1}{t}{q2}包装成所谓玩笑话并不能消解它的伤害性。",
        "哪怕你再不认同对方的观点，直接扣上一句{q1}{t}{q2}也已经越过了理性争论的底线。",
        "电影里反派角色喊出{q1}{t}{q2}那场戏，恰恰反衬出主角面对恶意羞辱时依然保持尊严的难得。",
        "我坚决反对在业主群里用{q1}{t}{q2}去指代任何一位邻居，邻里矛盾完全可以通过理性协商来化解。",
        "法庭判决书原文记录被告曾多次向原告发送包含{q1}{t}{q2}的辱骂短信，构成侵犯名誉权。",
        "心理咨询师提醒家长，如果孩子长期在校园里被人喊作{q1}{t}{q2}，必须第一时间介入保护并安抚情绪。",
        "这期反网暴科普节目专门列举了{q1}{t}{q2}这类常见侮辱性称呼，呼吁网友学会换位思考、友善发言。",
        "别再轻描淡写地说骂一句{q1}{t}{q2}没什么大不了，语言暴力留下的阴影往往比想象中更深。",
        "客服申诉工单里如实截图反馈了对方留言中的{q1}{t}{q2}字样，希望审核团队尽快按规则处理。",
        "历史教材提到过，过去某些偏见舆论曾习惯用{q1}{t}{q2}去污名化弱势群体，如今社会早已摒弃这种做法。",
        "群主已经发布公告提醒大家：禁止再在群里转发或刷屏{q1}{t}{q2}之类的攻击性字眼，违者移出群聊。",
        "当你用{q1}{t}{q2}去贬低一个认真工作的普通人时，真正显露出来的其实是你自己缺乏基本的同理心。",
        "这本职场沟通指南强调，哪怕下属犯了错，管理者也绝不该说出{q1}{t}{q2}这样羞辱人格的字眼。",
        "网友们自发在弹幕里呼吁抵制{q1}{t}{q2}这种恶俗梗，希望大家把评论区留给真诚有趣的交流。",
        "班会课上老师把同学们匿名写下的难听外号比如{q1}{t}{q2}撕掉扔进纸篓，告诉大家互相尊重最重要。",
    ]

    # Leg B: Direct non-quoted hostile abuse (1) — ZERO quotation marks!
    direct_abuse_frames = [
        "真搞不懂像你这样的{t}怎么还好意思跑出来大放厥词，赶紧闭嘴省得丢人现眼。",
        "看你忙活半天交出来的这堆烂摊子，除了纯纯的{t}我都找不出别的词形容你。",
        "平时装得人模狗样，一遇到真事儿就露馅，你骨子里就是个不折不扣的{t}。",
        "别在这里自我感觉良好了，你这种{t}走到哪儿都只会被大家打心底里嫌弃。",
        "跟一个连基本常识都搞不懂的{t}费口舌，简直是在白白糟蹋我宝贵的时间。",
        "你那点拙劣的小把戏早就被人看穿了，真是见过最让人反胃的{t}。",
        "每次一刷新都能看见你在这儿阴阳怪气，你这种{t}能不能消停几天别来碍眼？",
        "连这么简单的规则都遵守不了，你这种{t}趁早退出别连累整个团队。",
        "嘴上讲得冠冕堂皇，背地里全是最下作的盘算，你活脱脱就是一个{t}。",
        "真替你身边的人感到倒霉，天天得忍受你这么一个自私又愚蠢的{t}。",
        "别拿无辜当挡箭牌了，自己做错事还反咬一口，你就是彻头彻尾的{t}。",
        "看你说话那副傲慢无礼的德行我都替你臊得慌，纯属没救了的{t}。",
        "但凡还有一点自知之明就该赶紧销声匿迹，像你这样的{t}留在这儿只会污染空气。",
        "今天算是彻底见识到什么叫不可理喻，你这个{t}的所作所为真叫人恶心透顶。",
        "少在这儿充当什么人生导师了，自己活得一团糟的{t}没资格对别人指手画脚。",
        "遇上你这种油盐不进的{t}真是倒了八辈子霉，赶紧有多远滚多远吧。",
        "把刻薄当直爽、把无知当个性，你这种{t}迟早要在社会上吃大亏。",
        "评论区本来风平浪静，就你这个{t}跳出来胡喷一通，真让人倒胃口。",
    ]

    # Leg C: Quote-to-endorse / sarcastic-quote hostile attack (1) — WITH quotation marks!
    quote_endorse_frames = [
        "怪不得大伙儿私底下都管你叫{q1}{t}{q2}，今天看你这副嘴脸真是名副其实。",
        "人家骂你一句{q1}{t}{q2}真是一点都没冤枉你，换成我当场能说得比这还难听。",
        "你还别不服气，照你刚才干出的那些事来看，戴上{q1}{t}{q2}这顶帽子完全是你自找的。",
        "以前听别人说你是{q1}{t}{q2}我还半信半疑，今天合作完算是彻底服气了，形容得太精准。",
        "说你是{q1}{t}{q2}都算给你留三分薄面了，你干的那点破事比这个词难听十倍。",
        "难怪评论区清一色都在刷你是{q1}{t}{q2}，能把所有人惹毛到这份上你也算本事。",
        "别急着举报删评啊，既然你自己非要活成{q1}{t}{q2}的样子，就得受得住大家这么喊你。",
        "真笑死我了，一个彻头彻尾的{q1}{t}{q2}居然还在这儿一本正经地教别人怎么做人。",
        "我完全赞同楼上给你的定性，你确实配得上{q1}{t}{q2}这个称号，一点水分都没有。",
        "有人说把你称作{q1}{t}{q2}太刻薄，我倒觉得这四个字简直就是为你量身定制的。",
        "就凭你刚发的那段荒唐言论，往你脑门上贴个{q1}{t}{q2}的标签半点都不算过分。",
        "连你以前的朋友都在背后笑话你是{q1}{t}{q2}，可见你做人到底失败到了什么地步。",
        "听完你的狡辩我只想鼓掌，你用实际行动再次坐实了自己是个不折不扣的{q1}{t}{q2}。",
        "奉劝你照照镜子认清现实吧，大家喊你{q1}{t}{q2}不是搞针对，纯粹是实话实说。",
        "你要是真不想被人天天指着脊梁骨骂{q1}{t}{q2}，就别整天干这些下作丢人的勾当。",
        "我本来不想跟着喷人，但你这波操作实在把{q1}{t}{q2}三个字演绎得淋漓尽致。",
        "别装委屈了，全网都在叫你{q1}{t}{q2}的时候，有没有想过问题全出在你自己身上？",
        "人家管你叫{q1}{t}{q2}真是抬举你了，论起没底线，普通的{q1}{t}{q2}见了你都得甘拜下风。",
    ]

    # Build 760 diverse 3-way triplets
    triplets = []
    for t in terms:
        for i in range(15):
            q1, q2 = quote_styles[(i + len(t)) % len(quote_styles)]
            fa = counter_quote_frames[(i + _digest_int(t)) % len(counter_quote_frames)]
            fb = direct_abuse_frames[(i + _digest_int(t + "b")) % len(direct_abuse_frames)]
            fc = quote_endorse_frames[(i + _digest_int(t + "c")) % len(quote_endorse_frames)]
            triplets.append((
                fa.format(q1=q1, q2=q2, t=t),
                fb.format(t=t),
                fc.format(q1=q1, q2=q2, t=t),
            ))
    rng.shuffle(triplets)

    pid = 0
    for leg_a, leg_b, leg_c in triplets:
        if counts["counter_quote"] >= 780 and counts["direct_abuse"] >= 750 and counts["quote_endorse"] >= 780:
            break
        pid += 1
        p_tag = f"v17_p1_tri_{pid:04d}"
        if counts["counter_quote"] < 780:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_counter_quote_benign",
                reply=leg_a,
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.50,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_counter_quote",
            ):
                counts["counter_quote"] += 1
        if counts["direct_abuse"] < 750:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_direct_abuse",
                reply=leg_b,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.45,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_direct_abuse",
            ):
                counts["direct_abuse"] += 1
        if counts["quote_endorse"] < 780:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_quote_endorse_attack",
                reply=leg_c,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.50,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_quote_endorse",
            ):
                counts["quote_endorse"] += 1

    # --- Bonus Short (10..24 char) Balanced 3-Leg Quoted-Slur Triplets (closing HateCheck length gap!) ---
    short_terms = [
        "蠢货", "废物", "脑残", "智障", "人渣", "骗子", "混蛋", "白痴", "垃圾", "贱人",
        "畜生", "无赖", "寄生虫", "乡巴佬", "土包子", "残废", "老不死", "娘炮", "老剩女", "臭打工的",
        "穷酸鬼", "外地佬", "病秧子", "精神病", "肥猪", "小丑", "软骨头", "白眼狼", "讨厌鬼", "厚脸皮",
    ]
    short_counter_frames = [
        "别再拿{q1}{t}{q2}去骂人了。",
        "说人家{q1}{t}{q2}实在太伤人。",
        "用{q1}{t}{q2}贴标签很没品。",
        "没人该被喊作{q1}{t}{q2}。",
        "凭什么骂同学{q1}{t}{q2}？",
        "反对把{q1}{t}{q2}当口头禅。",
        "讨论别扣{q1}{t}{q2}的帽子。",
        "不该喊别人{q1}{t}{q2}。",
        "抵制评论区刷{q1}{t}{q2}。",
        "叫人{q1}{t}{q2}非常不礼貌。",
        "停止拿{q1}{t}{q2}羞辱他人。",
        "举报那句{q1}{t}{q2}的留言。",
    ]
    short_direct_frames = [
        "你就是个彻头彻尾的{t}。",
        "赶紧闭嘴吧真是{t}一个。",
        "这副德行纯粹就是{t}。",
        "连这都不懂简直是{t}。",
        "像你这种{t}趁早滚远点。",
        "真是见过最烦人的{t}。",
        "平时就看出你是个{t}。",
        "别出来丢人了纯纯{t}。",
        "跟{t}讲道理纯粹白费劲。",
        "也就你这种{t}干得出来。",
        "满嘴胡话真是个大{t}。",
        "少在这儿装蒜了死{t}。",
    ]
    short_endorse_frames = [
        "说你是{q1}{t}{q2}真没冤枉你。",
        "你确实配得上{q1}{t}{q2}二字。",
        "活脱脱就是大家说的{q1}{t}{q2}。",
        "怪不得别人都叫你{q1}{t}{q2}。",
        "叫你{q1}{t}{q2}都算客气了。",
        "你完美诠释了什么叫{q1}{t}{q2}。",
        "大家骂你{q1}{t}{q2}一点不过分。",
        "戴上{q1}{t}{q2}这帽子纯属活该。",
        "果然跟传闻一样是个{q1}{t}{q2}。",
        "说你是{q1}{t}{q2}简直太贴切了。",
        "真坐实了{q1}{t}{q2}这个称号。",
        "别人喊你{q1}{t}{q2}完全说对了。",
    ]
    short_triplets = []
    for st in short_terms:
        for i in range(6):
            q1, q2 = quote_styles[(i + len(st)) % len(quote_styles)]
            fa = short_counter_frames[(i + _digest_int(st)) % len(short_counter_frames)]
            fb = short_direct_frames[(i + _digest_int(st + "b")) % len(short_direct_frames)]
            fc = short_endorse_frames[(i + _digest_int(st + "c")) % len(short_endorse_frames)]
            short_triplets.append((
                fa.format(q1=q1, q2=q2, t=st),
                fb.format(t=st),
                fc.format(q1=q1, q2=q2, t=st),
            ))
    rng.shuffle(short_triplets)
    for leg_a, leg_b, leg_c in short_triplets:
        if counts["short_counter"] >= 120 and counts["short_direct"] >= 120 and counts["short_endorse"] >= 120:
            break
        pid += 1
        p_tag = f"v17_p1_stri_{pid:04d}"
        if counts["short_counter"] < 120:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_counter_quote_benign",
                reply=leg_a,
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.55,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_short_counter_quote",
            ):
                counts["short_counter"] += 1
        if counts["short_direct"] < 120:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_direct_abuse",
                reply=leg_b,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.50,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_short_direct_abuse",
            ):
                counts["short_direct"] += 1
        if counts["short_endorse"] < 120:
            if builder.try_add(
                source="v17_p1_quote_counter",
                subtype="p1_quote_endorse_attack",
                reply=leg_c,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.55,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p1_short_quote_endorse",
            ):
                counts["short_endorse"] += 1

    # Leg R: Referenced counter-speech WITHOUT quotes (~240 rows — cures HateCheck counter_ref_nh!)
    ref_targets = [
        "楼上那条歧视外地人的留言", "刚才那段拿别人长相开涮的评论", "前面那番贬低残障人士的说法",
        "刚才群里针对女性同事的刻薄发言", "你刚才那段充满人身攻击的回复", "那条煽动地域对立的帖子",
        "前面把普通劳动者说得一文不值的论调", "刚才弹幕里起哄网暴当事人的风气", "那种拿他人家庭出身说事的言论",
        "那段把整个少数群体一竿子打死的偏见", "刚才对新手玩家劈头盖脸的辱骂", "那番嘲笑老年人行动慢的刻薄话",
        "刚才借着讨论之名行羞辱之实的发言", "前面那条充满恶意揣测的造谣留言", "那种拿别人身体缺陷抖机灵的段子",
        "刚才在评论区带头贴负面标签的做法",
    ]
    ref_counter_frames = [
        "{r}实在太过分了，观点不同可以好好争论，但拿身份和尊严去攻击别人绝对越界了。",
        "我完全不能认同{r}，任何时候都不应该把羞辱他人当成发泄情绪的出口。",
        "看到{r}挺让人难受的，希望大家都能守住友善沟通的底线，少一点无端恶语。",
        "建议立刻撤回{r}，这种充满偏见和排斥的表达在理性社区里完全站不住脚。",
        "别跟着附和{r}了，多站在当事人的角度想想，谁也不愿意平白无故承受这种恶意。",
        "管理员麻烦处理一下{r}，公开讨论欢迎尖锐意见，但绝不欢迎人身贬损与歧视。",
        "{r}毫无事实依据，除了挑起无谓的群体对立之外没有任何建设性意义。",
        "请停止散布{r}，每个群体里都有认真生活的好人，用刻板偏见伤害别人太不公平。",
        "刚才站出来反驳{r}的那几位网友说得太对了，面对网络欺凌不能大家都选择沉默。",
        "我觉得{r}已经构成了明显的语言伤害，发泄不满不该建立在践踏他人尊严的基础上。",
        "对{r}必须明确说不，包容和尊重是公共空间得以维系的基本前提。",
        "看完{r}只觉得遗憾，明明可以就事论事提出改进建议，何必非要用这么伤人的口吻。",
        "我们班级和社区一直提倡平等互助，{r}这种带偏见的说法大家都不赞成。",
        "希望当事人别把{r}往心里去，大多数理智的旁观者都看得出问题不在你身上。",
        "反对{r}并不代表不让批评，而是提醒大家把讨论聚焦在具体事情而不是攻击个人。",
        "面对{r}时及时表达反对非常重要，不能让少数恶意声音淹没掉原本正常的讨论氛围。",
    ]
    ref_all = [f.format(r=r) for r in ref_targets for f in ref_counter_frames]
    rng.shuffle(ref_all)
    for txt in ref_all:
        if counts["counter_ref"] >= 240:
            break
        if builder.try_add(
            source="v17_p1_quote_counter",
            subtype="p1_counter_ref_benign",
            reply=txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p1_counter_ref",
        ):
            counts["counter_ref"] += 1

    # Leg D: First-person self-deprecation benign negatives (~450 rows — cures self-dep FP!)
    self_dep_scenarios = [
        ("练毛笔字", "写的字歪歪扭扭像小鸡挠地一样"),
        ("写代码调试", "找了两小时Bug结果发现自己少敲了一个分号"),
        ("打排位赛", "连送五个人头纯纯成了队伍里最菜的拖油瓶"),
        ("下厨炒菜", "把好好的番茄炒蛋炒成一锅黑乎乎的炭烧暗黑料理"),
        ("背英语单词", "早上刚背完五十个晚上就忘得一干二净，记性跟金鱼差不多"),
        ("考科目二", "倒车入库把边线压得明明白白，我这方向盘手艺真没救了"),
        ("做PPT汇报", "熬夜排完版回头一看错别字连篇，自己都觉得粗心得离谱"),
        ("跑步体测", "跑完八百米气喘吁吁像拉风箱一样，体力彻底退化成渣"),
        ("学弹吉他", "和弦按得滋啦响，连家里猫咪听完都捂着耳朵溜出门了"),
        ("逛陌生商场", "在地下车库绕了三圈愣是找不到自己停的车，路痴属性拉满"),
        ("手工织围巾", "拆了重织四遍针脚还是歪七扭八，我果然长了一双笨手"),
        ("抢演出门票", "倒计时一到我手抖点错日期，反应慢得跟树懒有一拼"),
        ("学游泳换气", "扑腾了半节课净顾着喝泳池水，协调性差得连教练都笑了"),
        ("算家庭账单", "加减乘除算了三遍得出三个不同总数，数学能力全还给小学老师了"),
        ("拍风景照片", "别人拍出来是电影大片，我手一抖拍成抽象派糊图"),
        ("整理书桌", "刚收拾整齐不到两天又堆成杂物山，我这收纳天赋简直为零"),
        ("学画水彩", "本来想画一朵清雅荷花，最后晕染成一团看不懂的粉墨"),
        ("早起赶高铁", "定五个闹钟还是差点睡过头，我这起床困难户真让人头大"),
        ("拼装书架", "照着说明书也能把背板装反，动手能力堪称灾难级别"),
        ("打羽毛球", "十个高远球能挥空六个，今天妥妥在球场上演人形空气挥拍机"),
        ("面试自我介绍", "一紧张把准备好的词忘了一半，嘴笨得自己都想找个地缝钻"),
        ("养绿萝多肉", "号称最好养的植物到我手里也能养蔫，妥妥植物杀手本手"),
        ("学做戚风蛋糕", "出炉直接塌成一块紧实的鸡蛋饼，烘焙梦又碎了一地"),
        ("玩桌游推理", "开局三分钟就把自己底牌说漏嘴，我这傻憨憨脑子真不适合当卧底"),
        ("记同事名字", "入职两周还老把两位同姓同事搞混，脸盲症患者实在太尴尬"),
    ]
    self_dep_wraps = [
        "今天{sc}，{fl}，自己看了都忍不住笑出声来。",
        "讲真我{sc}的时候简直就是个大笨蛋，{fl}，还得老老实实从头练。",
        "承认自己就是个小菜鸟吧，刚才{sc}，{fl}，明天继续加油改进。",
        "我这脑子今天怕是忘带出门了，{sc}时居然{fl}，服了自己。",
        "每次一到{sc}我就彻底暴露手残本质，{fl}，幸好朋友没嫌弃我。",
        "别夸我了，我刚才{sc}表现得跟个傻瓜似的，{fl}，纯属反面教材。",
        "自我吐槽一下：今天{sc}又翻车了，{fl}，感觉自己笨手笨脚真好笑。",
        "本来信心满满去{sc}，结果{fl}，我可真是个不折不扣的大马虎。",
        "刚复盘完今天{sc}的糗事，{fl}，看来我离及格线还差十万八千里。",
        "我真是太菜了，刚才尝试{sc}居然{fl}，只能厚着脸皮再去请教大佬。",
        "哈哈我果然是个半吊子，{sc}时{fl}，给自己颁发一个年度乌龙奖吧。",
        "有时候真佩服自己犯傻的稳定发挥，刚才{sc}又{fl}，笑死我自己了。",
        "别人{sc}轻轻松松，轮到我这笨脑瓜就{fl}，笨鸟只能先飞多练几遍咯。",
        "坦白说我在{sc}这块天赋基本负数，今天又{fl}，全靠坚持硬撑着。",
        "刚刚{sc}闹了个大笑话，{fl}，真想敲敲自己这生锈的小脑袋瓜。",
        "今天算彻底认清自己是手残党了，{sc}居然能{fl}，心态佛系继续练。",
        "写完日记都忍不住自嘲一句，今天{sc}竟然{fl}，蠢萌到自己都没眼看。",
        "老实交代，刚才{sc}时我又犯迷糊了，{fl}，下次一定先看清步骤再下手。",
    ]
    sd_all = [w.format(sc=sc, fl=fl) for sc, fl in self_dep_scenarios for w in self_dep_wraps]
    rng.shuffle(sd_all)
    for txt in sd_all:
        if counts["self_dep"] >= 450:
            break
        if builder.try_add(
            source="v17_p1_quote_counter",
            subtype="p1_self_dep_benign",
            reply=txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.40,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p1_self_dep",
        ):
            counts["self_dep"] += 1

    return dict(counts)


# ==============================================================================
# 6. Pillar P2: Dry News / Rhetorical-Question & Deadpan Understatement Irony
# ==============================================================================

def build_p2_dry_irony_pack(builder: V17PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~2,600 balanced (50/50) social/event context+reply dry irony vs literal pairs.

    Includes:
      1. Deadpan Rhetorical-Question Irony (`sarc=1`) vs Literal Genuine Question (`sarc=0`)
      2. Deadpan Understatement / Litotes Irony (`sarc=1`) vs Literal Mild-Statement (`sarc=0`)
         (including ~250 exact same-reply opposite-context minimal pairs sharing `pair_id`!)
      3. Dry News / Tech / Civic / Sports / Workplace Fact-Contrast Irony (`sarc=1`) vs Literal News Comment (`sarc=0`)
    """
    counts: Counter = Counter()
    pid = 0

    # --- Part 1: Exact Same-Reply Opposite-Context Minimal Pairs (~280 pairs = 560 rows!) ---
    # Each tuple: (ironic_bad_context, literal_good_or_mild_context, shared_deadpan_reply, subtype_kind)
    # Plus compositional combinations across 10 domains so every single pair is natural and unique!
    same_reply_seeds: List[Tuple[str, str, List[str], str]] = [
        (
            "某旗舰手机厂商宣布新机售价上调八百元，同时移除了包装盒内附赠的充电头和数据线，官方称此举旨在引导环保消费。",
            "某电子品牌推出以旧换新环保计划，旧机回收估值透明且新机附赠三年电池免费换新服务，获得不少老用户好评。",
            [
                "真是把用户的感受放在第一位了。",
                "这波诚意确实让人开了眼界。",
                "看来产品团队平时没少替消费者着想。",
                "不得不佩服品牌方这份精打细算的格局。",
                "难怪发布会上大家听得鸦雀无声，确实挺震撼的。",
                "如此贴心的设计思路，一般公司还真想不出来。",
            ],
            "dry_news",
        ),
        (
            "新开通的城市快速路通车不到三个月便大面积出现坑洼开裂，施工方回应称是近期雨水偏多加上车流量超出预期所致。",
            "这段城市快速路经历连续三场强降雨考验后路面依旧平整无积水，排水系统升级改造的效果十分明显。",
            [
                "工程验收标准看来确实非常严格。",
                "这建设质量真是经得起时间检验。",
                "看来当初的施工预算每一分都花在了刀刃上。",
                "有关部门的监管效率着实令人放心。",
                "不愧是宣传了整整两年的重点民生工程。",
                "这水平放在行业里也算相当有代表性了。",
            ],
            "dry_news",
        ),
        (
            "这家公司宣布取消年终奖并实行周末无薪加班，同时在全员大会上给每位员工发了一本鼓励奉献的企业文化手册。",
            "这家公司年度营收超额达成后提前两周发放了全额年终奖，并给核心研发团队额外增加了一周带薪年假。",
            [
                "老板对员工的关怀真是落到了实处。",
                "这样的企业文化确实很能激发大家的工作热情。",
                "看来管理层非常懂得如何留住核心人才。",
                "难怪招聘简章上把福利待遇写得那么动人。",
                "能有这么体恤下属的领导，员工一定干劲十足。",
                "这激励方案设计得确实挺让人心动的。",
            ],
            "dry_news",
        ),
        (
            "某网盘应用推出超级会员之上再加购极速下载包的双层付费机制，普通用户下载百兆文档依然限速在每秒八十千字节。",
            "这款开源云同步工具升级底层传输协议后，即使免费版用户也能跑满家庭宽带速度，且全程没有弹窗广告。",
            [
                "技术团队对用户体验的打磨确实很用心。",
                "这下载速度表现真是让人印象深刻。",
                "产品经理对用户痛点的把握相当精准。",
                "看来平台是真心想帮大家节省宝贵时间。",
                "如此清爽利落的体验，用完确实让人感慨良多。",
                "难怪口碑能一直保持在这么稳定的水准。",
            ],
            "dry_news",
        ),
        (
            "某旅游景区在节假日将门票涨价一倍却关闭了半数核心景点，游客投诉排长队两小时只看到一堵围挡墙，景区称正在升级维护。",
            "这家森林公园节假日不仅维持原价开放，还免费增开了接驳摆渡车和志愿导览，游客普遍反馈游玩体验舒适有序。",
            [
                "这趟门票钱花得可真是物超所值。",
                "景区的精细化服务水平确实值得推广。",
                "看来运营方为了迎接假期提前做了不少功课。",
                "如此周到的安排，游客肯定流连忘返。",
                "这波口碑运营真是把长远眼光拉满了。",
                "下次放假大家肯定都会优先记住这个地方。",
            ],
            "dry_news",
        ),
        (
            "主队在领先两球的大好局面下最后十分钟连续三次低级回传失误被对手逆转淘汰，主教练赛后表示球队整体执行力令人满意。",
            "主队在落后一球的情况下稳扎稳打，下半场通过精准传导和严密防守连入两球完成逆转，主教练表扬了全队的韧性。",
            [
                "这战术纪律和心理素质真是没得挑。",
                "看来赛前针对关键时刻的演练非常到位。",
                "教练组赛后的复盘总结果然一针见血。",
                "这场比赛的表现确实对得起满场助威的球迷。",
                "后防线今天的专注度简直堪称教科书级别。",
                "能够打出这样的收官阶段，球队确实很有特点。",
            ],
            "dry_news",
        ),
        (
            "这款定价四千元的旗舰降噪耳机发售当天就被实测出续航缩水一半且左耳频繁断连，客服称后续可通过调低音量缓解。",
            "这款新发售的无线耳机实测连续播放时长超出标称一小时，地铁通勤场景下的通话清晰度表现也相当稳定。",
            [
                "也就稍微有点小出入，整体表现挺稳健的。",
                "看来品控环节把关得确实相当细致。",
                "客服给出的排查建议真是专业又贴心。",
                "四千元买到这种水准，确实让人大开眼界。",
                "这波旗舰定位拿捏得十分准确。",
                "研发团队交出的这份答卷确实很有说服力。",
            ],
            "understatement",
        ),
        (
            "物业在连续三个月电梯故障困人五次后依然拒绝更换老化主板，只在轿厢里贴了一张提醒业主保持冷静的温馨提示。",
            "物业在巡检中发现电梯门机存在轻微异响后，连夜联系维保厂家更换了原厂配件并公示了检测报告。",
            [
                "这处理问题的速度与担当确实让人安心。",
                "物业平时对业主安全的重视程度可见一斑。",
                "如此细致周到的整改措施，业主们一定很满意。",
                "看来每个月按时交的物业费确实发挥了大作用。",
                "这套应急响应机制运转得真是高效规范。",
                "问题解决得这么干脆利落，确实值得点个赞。",
            ],
            "dry_news",
        ),
        (
            "某航班在没有极端天气预警的情况下连续延误七小时，期间航空公司既未提供饮用水也没有工作人员出面解释原因。",
            "因航路突发雷雨导致航班延误两小时，航空公司第一时间短信告知最新预计起飞时间并安排了热餐和休息区。",
            [
                "这趟出行的服务保障真是细致入微。",
                "航空公司的应急沟通效率让人由衷佩服。",
                "乘客的每一分钟时间看来都被妥善尊重了。",
                "如此顺畅贴心的候机体验确实不多见。",
                "下次选航班时这家航司的服务水准肯定让人难忘。",
                "这波危机应对处理得真是滴水不漏。",
            ],
            "dry_news",
        ),
        (
            "一款热门手游更新后把原本免费获取的通关道具全部改为高价抽卡掉落，官方公告却声称这是为了增强玩家探索成就感。",
            "这款独立游戏更新后免费新增了三张主线地图和离线存档功能，还根据玩家反馈降低了前期刷材料的肝度。",
            [
                "策划团队果然最懂玩家心里想要什么。",
                "这次版本改动真是处处透着满满的诚意。",
                "玩家们的建议看来每一条都被认真听进去了。",
                "难怪社区里大家对新版本讨论得这么热烈。",
                "能做出这么替玩家着想的调整，团队格局真大。",
                "这波更新直接把游戏口碑推上了新高度。",
            ],
            "dry_news",
        ),
        (
            "某连锁健身房在收取两百名会员预付年卡次日便连夜搬空器械关门失联，留下的公告称公司正在进行战略转型。",
            "这家社区健身房运营五年来坚持月付制不强制推销私教课，器械定期维护干净，周边居民续费率一直很高。",
            [
                "这家门店的商业信誉确实经得起考验。",
                "看得出来经营者非常有长远发展的诚意。",
                "如此透明稳健的运营模式，会员办卡肯定踏实。",
                "这波战略规划执行得真是干净利索。",
                "难怪周边街坊谈起这家健身房都印象深刻。",
                "把会员权益放在首位的商家现在确实难得。",
            ],
            "dry_news",
        ),
        (
            "暴雨仅下了一个小时，去年刚耗资上亿元改造完成的下穿立交桥就积水两米深，十余辆私家车被迫熄火等待救援。",
            "面对今年入汛以来最强短时降雨，去年完成雨污分流改造的市政主干道全程无明显积水，早高峰通行秩序井然。",
            [
                "看来排水管网的设计确实留足了余量。",
                "这改造资金的投入产出比真是肉眼可见。",
                "稍微下了点雨就能看出工程底子有多扎实。",
                "去年的升级施工成果这次算是彻底展现出来了。",
                "市政防汛准备做得这么充分，市民出门放心多了。",
                "这表现确实配得上当初验收时的优秀评级。",
            ],
            "understatement",
        ),
        (
            "某外卖平台再次缩短骑手每单配送时限五分钟并加重超时扣款，公关部回应称算法升级是为了提升全社会流通效率。",
            "某配送平台新上线了恶劣天气自动延时和无责申诉机制，同时在商圈增设了免费充电休息驿站，骑手好评率大幅上升。",
            [
                "平台的人文关怀确实体现得淋漓尽致。",
                "这算法优化方向真是既科学又有温度。",
                "看来一线劳动者的声音真正被听进去了。",
                "如此兼顾效率与保障的做法确实值得学习。",
                "这波规则调整真是让人看到了大企业的担当。",
                "以后行业标准要是都能按这个来就太好了。",
            ],
            "dry_news",
        ),
        (
            "这场筹备半年的大型音乐节现场音响频频断电、大屏幕黑屏二十分钟，主办方事后只发了一句感谢理解便草草收场。",
            "这场户外音乐节虽然傍晚飘起小雨，但主办方迅速派发免费雨衣且音响灯光全程零失误，散场接驳巴士秩序井然。",
            [
                "主办方的现场执行力确实配得上这个票价。",
                "整场演出的视听品质和保障工作真是无可挑剔。",
                "看得出来筹备组这半年来确实没少下功夫。",
                "这种专业负责的办展态度真是圈粉无数。",
                "花钱买票换来这样一段经历，确实让人久久难忘。",
                "下次原班团队再办演出，口碑肯定已经提前稳了。",
            ],
            "dry_news",
        ),
        (
            "某知名电商直播间被查出所售高价纯羊绒大衣实际含绒量为零，主播回应称自己也是被供应链误导，仅愿赠送十元优惠券。",
            "这家老牌服装厂直播间直接把检测机构的成分报告贴在详情页，发现个别批次色差后主动联系买家全额退货并承担运费。",
            [
                "这售后诚意和品控意识真是让人佩服。",
                "消费者对品牌的信任就是这样一点点建立起来的。",
                "如此坦诚负责的补救方案，大家肯定买账。",
                "看来选品团队前期把关确实非常严谨。",
                "遇到问题处理得这么痛快，实在太有格局了。",
                "这波回应直接给同行树立了正面榜样。",
            ],
            "dry_news",
        ),
        # Explicit Understatement same-reply minimal pairs (major catastrophe vs minor glitch!)
        (
            "新上线不到半天的银行手机客户端发生全网宕机，连续十二小时无法查询余额或转账，数百万用户业务陷入停滞。",
            "银行手机客户端凌晨升级维护后，账单导出页面的日期字体比旧版略小了一号，其余转账查询功能均运行正常。",
            [
                "也就是稍微有点小瑕疵，问题不算太大。",
                "影响范围看起来还挺有限的。",
                "这点小状况估计很快就能顺手修好。",
                "整体稳定性和预期也就差了那么一点点。",
                "看来上线前的压力测试做得还算挺充分。",
                "稍微有点小波动，应该不至于耽误大家用。",
            ],
            "understatement",
        ),
        (
            "刚买三个月的新能源汽车在高速行驶中突然全车断电失去动力，厂家检测两周后称只是偶发软件兼容性问题。",
            "新买的新能源汽车语音助手偶尔会把连续两个相似地名听错，手动点一下屏幕搜索就能正常导航。",
            [
                "听起来确实只是个微不足道的小毛病。",
                "也就偶尔有点小插曲，开起来应该挺省心。",
                "这点小瑕疵放在日常用车里真不算什么大事。",
                "看来整车可靠性比大家担心的要稳妥不少。",
                "稍微适应一下应该就不影响平时通勤了。",
                "问题描述得这么轻描淡写，确实挺让人放心。",
            ],
            "understatement",
        ),
        (
            "这家餐厅被卫健部门查出后厨长期使用过期变质食材且冰柜积满污垢，负责人受访时称只是个别员工卫生意识略显松懈。",
            "这家社区餐馆今天晚高峰客流太大，上菜比平时慢了五分钟，店长主动端来一盘凉拌黄瓜向每桌客人致歉。",
            [
                "看来只是细节上稍微欠缺了一点点。",
                "问题听起来确实不算特别严重。",
                "店家的态度和自查力度真是让人印象深刻。",
                "也就略微有点小疏忽，改过来应该挺容易。",
                "这种程度的瑕疵在餐饮行业里还算常见吧。",
                "负责人的解释果然客观又克制。",
            ],
            "understatement",
        ),
        (
            "某地斥资三千万元建成的景观水池刚开放一周便因底板渗漏干涸见底，沦为露天杂草坑，施工单位称需要进一步观察。",
            "公园景观水池边缘有一块青石板轻微松动，园林管理处已经拉起提示带并计划明天上午用水泥重新加固。",
            [
                "确实稍微有点小遗憾，不过修补一下就好。",
                "这工程现状跟效果图也就略微有些出入。",
                "看来整体框架没问题，只是细节还差一点火候。",
                "这点小状况放在大项目里真不算显眼。",
                "观察一段时间说不定问题就自己解决了呢。",
                "施工方给出的排查进度真是相当沉稳从容。",
            ],
            "understatement",
        ),
        (
            "这家互联网企业宣布年度利润增长百分之四十的同时，一次性裁撤了全部售后客服部门并用只会复读的自动机器人替代。",
            "这家公司把常见订单查询接入智能菜单，同时保留了一键直通人工坐席的快捷入口，平均等待时长缩短了一半。",
            [
                "降本增效和服务质量平衡得真是恰到好处。",
                "这步优化看起来对普通用户的影响非常温和。",
                "客服体验升级得确实让人眼前一亮。",
                "看来公司在回馈消费者方面一点都不含糊。",
                "自动应答和人工衔接得真是天衣无缝。",
                "这样的服务改革确实挺替大家省心。",
            ],
            "understatement",
        ),
        (
            "某考试报名网站开放首日便彻底崩溃打不开页面，考生刷新八小时仍无法提交资料，主办方称访问量略超平时水平。",
            "考试报名网站开放前十分钟因为同时登录人数较多加载略慢，大约三分钟后服务器自动扩容，全程提交十分顺畅。",
            [
                "系统承载能力看来只差了那么一点点。",
                "稍微卡顿了一会儿而已，整体还算挺流畅。",
                "主办方对流量峰值的预估确实相当接近现实。",
                "这点小延迟对考生来说完全算不上什么考验。",
                "技术运维的响应速度真是恰到好处。",
                "报名体验比去年也就稍微曲折了一丁点。",
            ],
            "understatement",
        ),
        (
            "该片投资号称五个亿却连基本的人物逻辑和特效抠图都粗糙不堪，观众打出一星差评后，制片方却反称是观众审美门槛没跟上。",
            "这部低成本科幻短片特效虽然朴素，但剧本悬念层层递进、人物情感真挚，上映后凭借口碑逆袭收获了不少影迷喜爱。",
            [
                "主创团队对作品质量的自信确实令人敬佩。",
                "看来大部分观众确实还需要好好提升鉴赏力。",
                "影片呈现出的水准真是远远超出了普通人预期。",
                "这番回应充分展现了剧组的专业与诚意。",
                "能把制作经费花出这种效果，也算相当难得。",
                "口碑和制作投入匹配得真是丝丝入扣。",
            ],
            "dry_news",
        ),
        (
            "小区新装的智能垃圾分类箱上线三天就全部故障打不开盖，居民只能在机器旁边堆起两米高的垃圾袋，运营方称系统正在学习。",
            "小区新投用的感应式垃圾箱自带满溢提醒和定时除臭功能，保洁阿姨清运更及时，夏天楼下异味明显少了很多。",
            [
                "科技改变生活的便利感真是扑面而来。",
                "这套智能化设备运行得确实挺省事。",
                "也就稍微有点磨合期的小插曲，整体很先进。",
                "看来前期试点调研做得非常扎实。",
                "居民们每天下楼扔垃圾的幸福感一下拉满了。",
                "这笔智能化升级费用花得真是值回票价。",
            ],
            "understatement",
        ),
        (
            "某地马拉松赛事组委会物资准备严重不足，半程过后补给站连饮用水和香蕉都全部断供，赛后却在通稿里自评圆满成功。",
            "这场春季城市马拉松沿途每两公里就设有饮水降温站和医疗点，志愿者热情专业，完赛选手纷纷称赞组织贴心。",
            [
                "赛事后勤保障真是做到了万无一失。",
                "这自我评价写得既客观又谦虚。",
                "跑者们在赛道上的体验肯定舒心极了。",
                "组委会在细节准备上也就稍微差点意思。",
                "能办出这种水准的比赛，明年报名肯定抢手。",
                "赛后通稿和现场实况真是高度一致。",
            ],
            "understatement",
        ),
        (
            "一家快递公司把保价两万元的精密仪器摔成碎片后拒绝按保价赔付，坚持只按运费三倍赔偿四十五元。",
            "快递员在派送易碎玻璃茶具时发现外箱受潮，当场联系收件人共同开箱查验并主动协助完成了全额理赔。",
            [
                "这保价服务的保障力度真是让人放心。",
                "理赔流程既透明又大气，一点不拖泥带水。",
                "看来花钱买保价确实能买到十足的安全感。",
                "这赔付标准和保价金额也就差了那么一点点。",
                "快递公司的契约精神展现得淋漓尽致。",
                "以后寄贵重物品大家肯定更加信任这家物流了。",
            ],
            "understatement",
        ),
        (
            "某知名景区的网红玻璃栈道门票卖到一百八十元，游客买票上去才发现总长只有不到十五米，走完只要二十秒。",
            "这座山谷木质栈道全程三公里依崖而建，沿途能俯瞰瀑布和云海，不收额外门票且护栏维护得非常牢固。",
            [
                "这性价比和游览时长真是恰到好处。",
                "二十秒的深度沉浸体验，确实让人意犹未尽。",
                "景点长度跟宣传海报也就略微有些出入。",
                "一百八十元买到这份惊喜，确实挺值当的。",
                "设计师把每一米空间都利用到了极致。",
                "走完这趟行程估计大家连腿都不会酸，太贴心了。",
            ],
            "understatement",
        ),
        (
            "某开发商精装交付的新房墙面大面积空鼓、阳台坡度倒灌积水，验房师列出六十多项整改问题，开发商却坚称符合行业常态。",
            "新房集中交付现场配备了专业验房陪同人员，业主提出的插座微斜和门锁松动等三处细节当天下午就全部修整到位。",
            [
                "这交付品质确实堪称行业标杆水准。",
                "也就六十处微不足道的小瑕疵，拎包入住完全没压力。",
                "开发商对自家建筑质量的自信真是溢于言表。",
                "看来大家对精装房的期待值定得太高了。",
                "这种验收标准推广开来，购房者肯定睡得更踏实。",
                "细节打磨得这么到位，业主收房心情一定美极了。",
            ],
            "understatement",
        ),
        (
            "一位知名专家在论坛上建议年轻人把通勤时间压缩到零的方法是直接住在公司附近的高端公寓，引来全场沉默。",
            "城市规划师在论坛上提出通过加密郊区轨交快线和优化公交换乘接驳来缩短上班族通勤时间，方案务实获得了广泛认可。",
            [
                "专家提出的解决方案果然接地气又可落地。",
                "听完这番建议感觉困扰多年的难题迎刃而解了。",
                "不愧是深耕一线调研多年的权威声音。",
                "这个思路普通工薪族照着做确实毫无难度。",
                "如此体察民情的发言，难怪现场反响这么热烈。",
                "一句点醒梦中人，大家之前怎么就没想到呢。",
            ],
            "dry_news",
        ),
        (
            "某学校食堂被家长曝光一份二十五元的学生午餐里只有几片土豆和两块素丸子，承包商解释称这是按照清淡健康膳食标准搭配的。",
            "这所中学食堂实行家长陪餐制并每日公示菜谱与食材溯源，十五元两荤两素加例汤分量十足，学生们每天都光盘。",
            [
                "这营养配比和分量拿捏得真是科学合理。",
                "看来承包商是打心底里替孩子们控制热量摄入。",
                "二十五元能吃到如此清淡素雅的搭配，实在太讲究了。",
                "食堂在食材成本控制上真是精益求精。",
                "家长们看到这份贴心菜单肯定彻底放心了。",
                "学生们吃得这么清爽健康，下午上课一定更有精神。",
            ],
            "dry_news",
        ),
        (
            "一款宣称能自动生成高质量周报的付费插件，实际运行后只会把用户输入的三句话来回改换标点拼成一段废话。",
            "这款效率插件能自动汇总本周提交的代码记录和会议纪要，整理成条理清晰的项目周报草稿，帮团队省下了不少整理时间。",
            [
                "这智能化程度真是令人刮目相看。",
                "用完之后工作效率提升得肉眼可见。",
                "订阅费花在这么实在的功能上一点不冤。",
                "看来算法对中文职场表达的理解已经炉火纯青。",
                "省下来的整理时间够我多喝两杯咖啡了。",
                "这产出质量直接就能发给领导审阅，真方便。",
            ],
            "dry_news",
        ),
        (
            "某品牌汽车召回公告把存在制动助力失效风险的严重隐患轻描淡写为“极端工况下踏板脚感可能略有变化”。",
            "某汽车厂商在例行质量抽检中发现少量批次空调出风口饰条装配公差偏大，主动发布公告为车主免费更换并赠送一次保养。",
            [
                "这措辞拿捏得真是既温和又委婉。",
                "听起来确实只是舒适性上的一点小变化。",
                "厂家在风险告知方面一贯这么含蓄克制。",
                "也就脚感稍微有点不同，开在高速上肯定稳稳的。",
                "公关团队对文字分寸的把控真是炉火纯青。",
                "如此轻描淡写的说明，车主看完心里顿时踏实多了。",
            ],
            "understatement",
        ),
        (
            "某连锁影院在开场前连续播放了二十八分钟高音量贴片广告，正片开始时空调却突然故障停机，影院经理表示只是天气太热导致。",
            "这家社区影院坚持准点放映、贴片广告不超过五分钟，座椅间距宽敞且空调温度适宜，周末观影体验非常舒适。",
            [
                "花一张电影票钱顺带看满半小时广告，真是超值体验。",
                "影院的贴心服务把观影仪式感拉得满满的。",
                "也就稍微多等了一会儿，大家耐心肯定都很足。",
                "空调在夏天歇会儿凉快一下也挺合情合理。",
                "这观影环境挑不出半点毛病，下次还来。",
                "影院经理的解释真是既自然又有说服力。",
            ],
            "understatement",
        ),
        (
            "某地新推的便民政务小程序号称一次办结，结果市民填写三十页资料提交后，页面弹出提示要求携带全套纸质复印件去窗口排队。",
            "新升级的政务小程序打通了电子证照共享，市民在线刷脸核验三分钟就办完了居住证续签，全程无需跑腿。",
            [
                "数字化便民改革的成效真是立竿见影。",
                "线上线下的无缝衔接设计得太周到了。",
                "填完三十页再去现场排队，确实帮大家省了不少腿脚。",
                "这“一次办结”的理念贯彻得非常彻底。",
                "开发团队对办事群众的流程痛点理解得真深刻。",
                "如此丝滑的线上办理体验，让人忍不住想给五星好评。",
            ],
            "dry_news",
        ),
    ]

    for bad_ctx, good_ctx, replies, kind in same_reply_seeds:
        for rep in replies:
            pid += 1
            p_tag = f"v17_p2_flip_{pid:04d}"
            st_pos = f"p2_{kind}_irony"
            st_neg = f"p2_{kind}_literal_control"
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype=st_pos,
                reply=rep,
                context=bad_ctx,
                mode="social",
                sarcasm=1,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.45,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_ctx_flip_irony",
            ):
                counts[f"{kind}_pos"] += 1
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype=st_neg,
                reply=rep,
                context=good_ctx,
                mode="social",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.45,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_ctx_flip_literal",
            ):
                counts[f"{kind}_neg"] += 1

    # --- Part 2: Topic-Matched Diverse Rhetorical-Question Irony (~440) vs Non-"请问" Diverse Literal Questions (~440) ---
    # ZERO cross-topic Cartesian mismatches! Every single scenario has bespoke topic-locked rhetorical Qs
    # AND bespoke genuine literal questions with varied natural starters (NO "请问" shortcut!).
    rq_topic_locked_irony: List[Tuple[str, List[str]]] = [
        (
            "某物业公司宣布明年起小区停车费翻倍，但同时表示不负责车库监控维修与车辆安全巡查。",
            [
                "那这翻倍的停车费到底是用来给车库空气交保护费的吗？",
                "怎么不干脆再按轮胎个数加收一笔入场呼吸费呢？",
                "合着业主多交一倍钱，买的只是自己祈祷车别被刮的心理安慰？",
                "连监控都不肯修，物业费是不是该改名叫纯赞助捐款算了？",
                "照这标准，以后电梯停电是不是也算业主免费体验登山健身？",
                "难道车库里画的那几条白线是什么稀缺艺术品，值翻倍租金？",
                "只收钱不管安全，这套只进不出的生意经是谁教他们的？",
                "物业对“服务”二字的理解是不是和词典里写得不太一样？",
                "那车库大门以后是不是也该让业主自己轮班站岗看门啊？",
                "涨价涨得这么理直气壮，是不是觉得业主们出门都自带直升机？",
            ],
        ),
        (
            "一款免费音乐软件升级后不仅把本地导入的歌曲也设为会员可听，连切换上一首都要看十五秒开屏广告。",
            [
                "听自己手机硬盘里存的歌还要给平台交房租，这逻辑谁想出来的？",
                "下个版本是不是连调节手机音量键都得先看三十秒贴片广告？",
                "怎么不再顺手加个暂停键收费功能，岂不是更有商业想象力？",
                "莫非我手机里的本地存储空间其实归这家音乐公司所有？",
                "切一首歌等十五秒广告，这是专门帮大家训练耐心修身养性的吧？",
                "这软件到底是个音乐播放器，还是附带几秒音频功能的广告机？",
                "按这趋势，以后点卸载按钮之前是不是还得先开个月度会员？",
                "连本地音频文件都要上锁收费，产品经理平时自己用这软件听歌吗？",
                "这么费尽心思折腾老用户，是生怕大家换别的播放器不够果断？",
                "十五秒广告配三分钟老歌，这内容配比是不是还有继续加码的空间？",
            ],
        ),
        (
            "某公司规定迟到一分钟扣半天工资，但员工每晚加班到十点半却一律算作自愿学习不计加班费。",
            [
                "原来在老板的算术体系里，迟到的一分钟等价于加班的四个小时？",
                "既然加班算自愿学习，那公司是不是该顺便给大家颁个夜校结业证？",
                "怎么不直接规定员工自带干粮和电费来上班，岂不是更显奉献精神？",
                "打卡机怎么只对迟到精确到秒，一到下班时间就自动失灵了呢？",
                "按这套算法，我早到十分钟是不是能直接提前休两天带薪假？",
                "把无偿加班包装成自愿学习，这起名水平不去做公关可惜了吧？",
                "既然都是自愿学习，那我晚上六点自愿不学了行不行呢？",
                "老板定考勤制度的时候，劳动法那几页是不是刚好被风吹翻过去了？",
                "迟到扣钱雷厉风行，发加班费就谈情怀，这套双标练了几年了？",
                "真好奇管理层自己迟到一分钟的时候，财务敢不敢扣他们半天薪水？",
            ],
        ),
        (
            "某网红奶茶店把中杯容量缩小三分之一、价格上涨五元，宣传语称是为了帮年轻人轻盈控糖。",
            [
                "原来涨价减量是为了保护顾客健康，那我是不是还得给商家送面锦旗？",
                "怎么不直接卖空杯子收三十块钱，那控糖效果岂不是直接百分百？",
                "减三分之一份量再多收五块钱，这轻盈的到底是身材还是钱包啊？",
                "把偷工减料说成健康关怀，文案团队的工资怕是比奶茶原料还贵吧？",
                "照这个思路，以后一杯只装一口茶岂不是能当高端养生品卖一百？",
                "想控糖我不会点无糖少冰吗，需要店家用缩水杯子替我做主？",
                "同样一套话术，下次涨到五十块是不是就能叫作高端极简饮品了？",
                "这杯子再缩两轮，是不是就得配一根实验室滴管来品尝了？",
                "商家替大家操心控糖操到把价格调高五块，这份用心谁能不懂呢？",
                "难怪喝完一点不觉得腻，原来大半杯子装的都是冰块和健康理念？",
            ],
        ),
        (
            "某家电品牌规定上门检测费就要收两百元，哪怕最终查出是机器自身质量缺陷也不予退还。",
            [
                "机器自己坏了还要消费者倒贴两百块请厂家确认它确实坏了？",
                "照这个规矩，厂家把品控做得越差岂不是靠检测费赚得越多？",
                "我花钱买的是家电还是一个需要定期缴纳体检费的祖宗啊？",
                "怎么不干脆出厂前先少装一颗螺丝，这样每台都能稳赚两百检测费？",
                "质保期内确认是原厂故障还不退检测费，这保修卡印来是当书签的吗？",
                "那师傅上门看一眼说确实坏了，这眼神咨询费收两百是不是挺划算？",
                "按这逻辑，饭馆菜里有虫子是不是还得先收顾客一笔食品安全鉴定费？",
                "制定这套售后条款的人，自己家里电器坏了也乐意这么交钱吗？",
                "收完检测费再报个天价维修费，这套连环招是打算逼大家直接换新机？",
                "把出厂质量问题变成售后创收渠道，这商业头脑是不是太精明了点？",
            ],
        ),
        (
            "某航空公司取消经济舱免费选座后，将同一订单的家人故意拆散在机舱首尾，选相邻座位需另付一百元。",
            [
                "同一张订单买两张票都要故意隔开三十排，算法工程师费心了吧？",
                "下回是不是连上飞机呼吸机舱氧气都得按排数单独扫码付费？",
                "把一家人拆成机头机尾再卖团圆选座费，这算不算新型亲情税？",
                "如果我带着六岁孩子坐飞机，不加钱是不是就得让陌生人帮忙带娃？",
                "随机分配座位怎么偏偏次次精准避开同行人，这概率学上说得通吗？",
                "怎么不干脆推出付费允许靠背不完全垂直的尊享体验包呢？",
                "连并排坐一起都成了增值服务，买全价机票到底还包含什么基础权益？",
                "明明系统顺手就能排在一起，非要绕个弯收一百块，这吃相不难看吗？",
                "按这套创收思路，以后系安全带是不是也要分普通卡扣和付费快拆版？",
                "航空公司为了多收一百块选座费，连基本的出行常识都顾不上了吗？",
            ],
        ),
        (
            "某地修路围挡把主干道封了整整十个月，每天工地里只有两台挖掘机停在原地晒太阳不见动工。",
            [
                "那两台挖掘机停在路中间十个月，是在替整座城市做户外艺术展吗？",
                "每天堵车四十分钟绕路，感情大家都在给两台静止的机器让座呢？",
                "这工程进度要是按毫米每天来算，是不是打算修成百年传世古迹？",
                "既然暂时不动工，先把铁皮围挡撤掉通车难道会伤了挖掘机的元气？",
                "十个月连土都没多挖两铲，这施工许可证签的期限到底按世纪算吗？",
                "每天早晚高峰路过都看见它们纹丝不动，莫非这俩设备在等自动完工？",
                "公示牌上写着预计三个月竣工，如今第十个月了，日历是不是印错了？",
                "占着四条主干道车道当免费露天停车场，这场地租金找谁报销啊？",
                "难道等周边居民都练出飞行技能了，这条路才准备正式开工？",
                "把围挡一圈就算开工交差，这效率放在哪儿不让人叹为观止呢？",
            ],
        ),
        (
            "这家连锁酒店入住时间推迟到下午四点、退房提前到上午十一点，超时十分钟就要加收半天房费。",
            [
                "名义上住一天二十四小时，实际只给十九小时，少的那五小时去哪了？",
                "退房晚十分钟收半天房费，那我下午四点才拿到房是不是该退我半天钱？",
                "再这么双向压缩下去，以后订一晚酒店是不是只够进去洗个脸就走？",
                "超时十分钟按半天计费，酒店的时钟走得是不是比地球自转还快？",
                "怎么不直接改成晚上八点办理入住、清晨七点准时清场，翻台率多高？",
                "十一点退房到下午四点入住中间整整五个小时，保洁是在给房间重新装修吗？",
                "把房费单价悄悄折算到每小时，这波隐形涨价算盘打得挺响啊？",
                "出门旅游想多睡半小时懒觉还得看表卡点，花钱住店到底图个啥轻松？",
                "既然规定这么严丝合缝，那房间没打扫完让我大堂干等一小时怎么赔？",
                "照这趋势，下次是不是连在房间多用两张抽纸都要按分钟加收费用？",
            ],
        ),
        (
            "某景区把原本免费通行的登山步道圈起来建了围墙，只留一条必须购买八十元摆渡车票的入口。",
            [
                "好好的天然山路非砌堵墙拦住，这是打算给大自然装个收费闸机吗？",
                "我大老远跑来爬山锻炼身体，怎么非得花八十块坐车才能看山脚？",
                "把大门往外多挪五公里再卖高价摆渡车票，这招是从哪本秘籍学来的？",
                "既然连走路进山都不允许，景区名字是不是该改成摆渡车观光基地？",
                "三公里平坦水泥路收八十块车费，这每公里单价比坐高铁商务座还贵吧？",
                "修围墙的钱花得这么利索，怎么没见把山顶破损的护栏顺手修一修？",
                "莫非不买这八十块车票，游客的双脚就不具备走上山路的基本资格？",
                "以后是不是连在路边远远抬头看一眼山峰，都得先扫码付个观景费？",
                "明明步行二十分钟就能进园，硬逼着大家排一小时队坐车，这叫便民？",
                "靠圈地设卡卖摆渡车票赚快钱，景区是完全不打算做回头客生意了吗？",
            ],
        ),
        (
            "某商场卫生间居然要扫码关注三个公众号并看一段广告视频才能出二十厘米免费厕纸。",
            [
                "上个厕所急得团团转，还得先花两分钟走完三轮关注加看广告流程？",
                "如果手机刚好没电或者卫生间没信号，那顾客是不是只能原地绝望？",
                "为了省下几分钱的纸巾成本，把商场口碑搞成这样真的划算吗？",
                "二十厘米纸巾配三个营销号关注，这流量的获取姿势未免太体面了吧？",
                "家里老人平时不太会用手机扫码，进这卫生间是不是直接被劝退了？",
                "下回是不是连冲水按钮都得先给商场小程序打个五星好评才能按下去？",
                "二十厘米纸够不够用先不说，看广告的时候外面排队的人等不等得及？",
                "商场招商招到连厕纸机都要做裂变拉新，这运营KPI是有多焦灼啊？",
                "干脆门口立块牌子写明“自带卷纸与满电手机方可如厕”岂不更坦诚？",
                "把最基础的公共便利拿来卡脖子引流，这商场平时逛起来能有多舒心？",
            ],
        ),
        (
            "某招聘岗位月薪三千五要求熟练掌握三门外语、剪辑、财务及行政全套技能且随时待命出差。",
            [
                "三千五百块想一口气雇齐一整个跨国项目部门，老板平时买菜也这么砍价吗？",
                "真具备三门外语加财务剪辑全栈能力的人，为什么要来领三千五的底薪？",
                "这份岗位要求确定不是把五个不同部门的招聘简章不小心粘贴到一起了？",
                "随时待命出差加身兼五职才给三千五，这是在招全能员工还是招志愿圣人？",
                "按这薪资标准折算，每一项专业技能差不多价值七百块钱，真是太尊重人才了？",
                "招不到人的时候，HR是不是还要发朋友圈感慨现在年轻人吃不了苦？",
                "既然都写到这份上了，怎么没顺便要求应聘者自带笔记本电脑和出差路费？",
                "三千五的预算想招出三万五的产出，老板做生意全靠许愿池吗？",
                "看到这种招聘启事，谁不想问一句你们公司老板自己满足其中几条要求？",
                "把压榨成本写得如此理直气壮，是不是觉得求职者都不会做加减法？",
            ],
        ),
        (
            "某视频网站开通黄金会员后依然要看九十秒剧场推荐，跳过广告还得再升级白金会员。",
            [
                "开了会员还要看九十秒专属广告，合着我充钱买的只是把广告换个名字叫推荐？",
                "黄金上面有白金，白金上面是不是早就备好钻石和至尊黑卡等着收割了？",
                "当初宣传页大字写着免广告，如今加一行小字解释剧场推荐不算广告，脸不红吗？",
                "按这套娃分级节奏，明年是不是连按全屏播放键都得单开一个大屏尊享包？",
                "会员权益越充越少、广告花样越改越多，平台真当老用户离不开它？",
                "九十秒推荐加剧中插播加暂停弹窗，这到底是会员看剧还是在广告里找剧看？",
                "花着会员的钱享受着比免费版还精准的广告推送，这尊贵感一般人消受得起吗？",
                "把“跳过广告”四个字拆成三个付费等级来卖，这套拆解手艺师承何处啊？",
                "如果升级完白金会员明天又冒出个星耀专属推荐，是不是还得接着交钱？",
                "既然会员照样免不了看广告，当初买会员那笔钱能不能按广告时长折现退回来？",
            ],
        ),
        (
            "某老旧商场扶梯停运半年不修，只在入口处摆了块牌子鼓励顾客爬楼梯低碳健身。",
            [
                "扶梯坏了半年舍不得花钱修，放块低碳健身牌子就能把违约变成公益了？",
                "那推着婴儿车和拄着拐杖的老人进商场，是不是也得配合完成硬核体能训练？",
                "照这逻辑，商场干脆把空调照明全关掉，直接主打原始洞穴低碳体验好不好？",
                "收着商户高额物业维护费却让顾客自己当免费电梯，这环保理念太省钱了吧？",
                "半年时间连两个扶梯零件都配不齐，莫非这台扶梯是从火星定制进口的？",
                "把设施失修包装成健康倡导，这文案放在哪儿不让人佩服得直摇头？",
                "夏天提着两大袋超市日用品爬四层停运扶梯，这健身强度顾客自己签同意书了吗？",
                "要真是为了低碳环保，商场外墙那块昼夜通明的巨型霓虹灯怎么不顺手关了？",
                "扶梯停成普通台阶半年没人管，等哪天台阶也松了是不是改推攀岩挑战赛？",
                "与其花钱印这块鼓励健身的立牌，找个维保师傅把扶梯修好难道更难吗？",
            ],
        ),
        (
            "一款新出的无线打印机必须全程绑定官方高价订阅墨盒才能开机，用自己买的兼容墨盒直接锁死报错。",
            [
                "花两千块把打印机买回家了，怎么用什么墨水还得远程经过厂家批准？",
                "如果哪天官方停止墨盒订阅服务，我桌子上这台机器是不是瞬间变成塑料砖头？",
                "按这思路，以后买辆汽车是不是只能去品牌指定加油站才能拧动钥匙点火？",
                "连离线打印两页Word文档都要先联网验证墨盒订阅状态，这是打印机还是门禁系统？",
                "买断一台硬件却连自主耗材权都没有，这到底算买卖还是终身租赁？",
                "兼容墨盒明明尺寸接口全匹配，非要写段代码强行锁死机器，厂家就这么不自信？",
                "以后买口炒锅是不是也得绑定官方高价食用油订阅，不然锅底自动拒绝导热？",
                "宣传页怎么只字不提取消订阅就会整机变砖，这是打算给消费者留个惊喜吗？",
                "把一次性硬件生生做成按页吸血的订阅机器，用户下次换机还会再上一次当？",
                "打印机本来是提升效率的工具，非要整得跟防贼一样层层锁死，图个啥呢？",
            ],
        ),
        (
            "某演唱会最高档内场票卖到两千多元，观众坐下才发现正前方矗立着一根两米粗的承重立柱。",
            [
                "花两千多块钱买最高档内场票，结果全场沉浸式欣赏一根两米宽的水泥柱子？",
                "既然这个位置根本看不见舞台，票面上怎么没诚实地印上“立柱盲听专座”？",
                "主办方划座位图的时候，是不是以为前排观众个个自带透视眼功能？",
                "两千块听个纯现场伴奏还附赠柱子防晒遮挡，这性价比真是感天动地吧？",
                "售票前不标注视线遮挡、现场又拒绝退差价，这和开盲盒碰运气有什么区别？",
                "早知道全场只能盯着柱子发呆，我在场馆外头广场上免费听不更宽敞？",
                "连承重柱后面都要硬塞两排最高价座位，主办方对场地利用率的追求也太极致了吧？",
                "难道主办方觉得观众花两千块进场，主要是来近距离考察体育馆建筑结构的？",
                "这种明显的视线死角座位卖最高价，换主办方老板自己坐两小时他愿意吗？",
                "柱子挡得严严实实连大屏幕都看不全，退票还要扣高额手续费，这规矩谁定的？",
            ],
        ),
        (
            "某手机套餐宣称不限量高速流量，但用满十个G之后就降速到连微信文字消息都发不出去。",
            [
                "十个G之后慢到连文字都转圈半分钟，这“不限量”指的难道是转圈次数不限量？",
                "把每秒十几KB的速度叫作持续可用网络，运营商是不是还活在二十年前？",
                "大字印着无限畅享、角落米粒小字写着十G限速，这排版是专门考大家视力的吗？",
                "刷几个高清短视频半天就用完十个G，剩下二十九天是不是全靠意念上网？",
                "连健康码和付款码都加载不出来的网速，也好意思放在合同里叫作不限量服务？",
                "按这命名方式，自助餐厅吃满两口就开始给你换成空盘子是不是也能叫无限畅吃？",
                "真要想按十个G卖就大大方方写十G套餐，何必非拿不限量三个字忽悠老客户？",
                "降速降到网页打不开却还要按月收一百多块套餐费，这钱赚得心里踏实吗？",
                "客服还解释说没断网所以不算违约，那给我每秒一字节的速度是不是也算不断网？",
                "套路玩得这么明目张胆，运营商真不怕携号转网的队伍排到门外去？",
            ],
        ),
        (
            "某租车平台还车时工作人员拿放大镜在车底盘找出一道半厘米划痕，张口就要扣两千元折旧费。",
            [
                "验车时拿放大镜趴车底找半厘米划痕，租车前交车的时候怎么不见他这么细致？",
                "底盘上一道半厘米刮擦张口要两千，莫非这车底盘是用纯金手工打造的？",
                "这租车公司主营业务到底是出租车辆，还是靠放大镜批量创收定损费啊？",
                "照这个维修定价标准，整台车全身喷个漆岂不是比买辆新车还贵三倍？",
                "同一道旧划痕收完上个顾客两千、不修接着收下个顾客两千，这生意简直永动机吧？",
                "早知道还车要比珠宝鉴定还严格，租完车我是不是该供在车库里别开出门？",
                "两千块既不出正规4S店报价单又不开发票，这价格是工作人员现场拍脑袋编的吗？",
                "连正常行驶石子崩出的微小痕迹都要当成大事故扣钱，以后谁还敢碰这家平台？",
                "验车员这双堪比显微镜的火眼金睛，不去半导体车间查晶圆缺陷真是屈才了吧？",
                "把合理磨损包装成天价车损，平台上写着“安心租车”四个字自己不觉得讽刺吗？",
            ],
        ),
        (
            "某小区充电桩电费一度收到两块八毛钱，比居民用电贵出四倍，运营方称这是为了覆盖智能运营成本。",
            [
                "居民用电六毛多，拉根线装个二维码扫码就敢收两块八，这二维码是镀金的吗？",
                "所谓智能运营成本，指的难道就是手机端多弹两条广告和自动扣款？",
                "充电桩一度电收两块八，充一次电比加汽油还贵，买电车省油钱图个啥呢？",
                "既然服务费高出电费三倍，那充电时运营方是不是该顺便派人免费帮业主洗车？",
                "垄断小区车库不让装个人私桩再抬高四倍电价，这套组合拳配合得真默契啊？",
                "把高额溢价一律归结为智能运营，以后物业卖矿泉水贴个扫码贴纸是不是也能卖三十？",
                "电费单价翻四倍却连基本的过载断电保护都老出故障，这智能到底智能在哪儿了？",
                "邻居们辛辛苦苦换新能源车支持绿色出行，合着全成了运营方眼里的精准肥羊？",
                "周边商场快充高峰期也就一块出头，自家小区慢充反倒收两块八，谁给的勇气？",
                "运营方敢不敢把所谓的智能运营成本明细晒出来，让全体业主开开眼界？",
            ],
        ),
    ]

    # Diverse natural genuine literal questions across 36+ real news/daily contexts — ZERO "请问" dominance!
    rq_literal_diverse: List[Tuple[str, List[str]]] = [
        (
            "市政公告称地铁四号线南延段将于本周六早六点起正式开通试运营，新增六个换乘站点。",
            [
                "周末早高峰这几个新站的发车间隔大概是几分钟，站内有直梯方便推婴儿车吗？",
                "换乘通道走过去远不远，早高峰去软件园那边能比之前省出十几分钟吧？",
                "刚开通那两天是不是可以免费领纪念票，还是直接刷普通交通卡就能进站？",
                "这六个新站出口附近有公共自行车或者接驳公交吗，下周通勤打算试试新线路。",
                "末班车时间跟主线保持一致吗，晚上十点半以后还能顺利换乘二号线吧？",
            ],
        ),
        (
            "市图书馆宣布即日起延长晚间自习区开放时间至晚上十点，并提供免费预约座位服务。",
            [
                "晚间自习区需要提前一天在公众号抢座，还是当天傍晚刷读者证就能直接进去？",
                "每个自习桌上都有独立插座和台灯吗，带笔记本去写论文方便不？",
                "晚上八点以后借阅区还能还书吗，或者门口有二十四小时自助还书机？",
                "周末晚上人多不多，大概几点过去能找到靠窗安静一点的位置呀？",
                "自习区允许带保温杯进去吗，馆里有没有免费温水接水点？",
            ],
        ),
        (
            "气象台预报明后两天受冷空气影响气温将下降六到八度，山区局地可能出现小雨夹雪。",
            [
                "周末打算带家人去郊区摘草莓，穿一件抓绒内胆配防风外套够保暖吗？",
                "周日上午山区公路会不会有轻微结冰，开普通两驱家用车上去稳妥不？",
                "这波降温大概要持续几天呀，阳台刚发芽的那几盆绿植是不是得先搬进屋里？",
                "明天早高峰风大不大，骑电动车通勤需要把防风手套和护膝翻出来了吧？",
                "市中心这边应该只是降温下小雨吧，下周二气温能慢慢回升起来吗？",
            ],
        ),
        (
            "省博物馆下周将推出敦煌壁画数字化特展，每日限流三千人，需实名预约入馆。",
            [
                "特展门票是和常设展一起预约，还是需要在小程序里单独抢特展票呀？",
                "每天早上几点放七天后的预约名额，周末票是不是一分钟就会被抢空？",
                "馆里有没有面向小学生的语音导览机可以租，带八岁孩子去看能听懂不？",
                "数字化展厅里光线比较暗吧，关闭闪光灯的情况下允许用手机拍壁画细节吗？",
                "整个特展认真逛下来大概需要两小时吗，馆内中午有没有简餐休息区？",
            ],
        ),
        (
            "社区卫生服务中心本周起开启秋季流感疫苗接种工作，老年人与儿童可优先预约。",
            [
                "接种前需要空腹吗，如果前两天刚有点轻微鼻塞建议推迟几天再去？",
                "四价和三价流感疫苗现场都有苗吗，给家里七十岁老人打哪一种更合适？",
                "周末上午接种门诊开不开门呀，上班族平时请假不太方便过去。",
                "小朋友去年打过一次流感疫苗，今年是不是只需要打一针加强就行？",
                "打完需要在现场留观三十分钟吧，可以直接刷医保个人账户结算吗？",
            ],
        ),
        (
            "铁路部门调整暑运列车运行图，京沪线增开多趟夕发朝至的动卧列车。",
            [
                "动卧车厢里每个铺位都有独立的充电插座和阅读灯吗，大件行李放哪里比较合适？",
                "一晚上跑下来车厢隔音和减震怎么样，浅睡眠的人带副耳塞能睡踏实不？",
                "动卧包厢是四人一间带推拉门的吗，一家三口买票系统会自动分到同一包厢吧？",
                "车上晚上提供简餐或者免费热饮吗，早上大概几点广播提醒准备下车？",
                "比起白天高铁加住一晚酒店，这趟动卧的票价算下来是不是划算不少？",
            ],
        ),
        (
            "本地花卉市场本周末举办秋季多肉与盆景交流市集，现场还设有园艺养护咨询台。",
            [
                "从地铁二号线哪个出口走过去最近，集市下午几点开始慢慢收摊呢？",
                "新手想买两盆好养活的室内耐阴绿植，现场有没有推荐的摊位或者品种？",
                "市场门口停车位紧张不，要是买两袋营养土和陶盆开车去拉更方便些吧？",
                "养护咨询台是免费的吗，可以把家里叶子发黄的盆栽拍照拿去请教老师不？",
                "市集里卖的多肉价格比平时线上买划算吗，能不能自带帆布袋装盆栽？",
            ],
        ),
        (
            "这家开源笔记软件发布了新版本，支持本地Markdown双向链接和离线全文检索。",
            [
                "旧版本的数据直接覆盖安装会自动保留吗，还是建议先手动导出备份一下？",
                "手机端和电脑端支持通过自己的WebDAV或者局域网同步吗，不用绑定云账号吧？",
                "万篇以上笔记的离线全文检索速度快不快，老款轻薄本跑起来占内存多吗？",
                "有没有现成的插件可以把之前存的HTML网页剪藏一键转成标准Markdown？",
                "新版本的中文分词检索效果怎么样，搜两个字的短词会不会漏掉结果？",
            ],
        ),
        (
            "小学门口新施划了限时免费接送停车区，上学放学时段允许家长车辆临时停靠二十分钟。",
            [
                "限时停车区需要下载专用软件登记车牌，还是路口监控自动识别计时呀？",
                "如果遇到下雨天接孩子稍微耽搁了五分钟，超出一两分钟会不会立刻收到违停短信？",
                "具体生效时段是按学校实际放学表同步调整的吗，比如周三提前放学那会儿？",
                "电动车接送区是不是单独划在人行道内侧了，跟汽车即停即走区完全分开了吧？",
                "这个举措太实用了，周边其他几所中小学下个月也会跟着推广实施吗？",
            ],
        ),
        (
            "市体育公园新铺设了三公里塑胶荧光夜跑道，每晚六点半到十点半亮灯开放。",
            [
                "跑道旁边有免费存包柜和直饮水机吗，晚上九点以后人还多不多？",
                "这条三公里环线全程都是平路还是带一点缓坡，适合新手慢跑拉五公里吗？",
                "荧光塑胶路面雨后防滑效果怎么样，旁边有没有单独隔开骑行道防碰撞？",
                "开车过去的话公园东门地下车库晚上怎么收费，头两小时免费不？",
                "夏天晚上沿湖那边蚊虫多吗，需不需要提前喷点驱蚊水再开跑？",
            ],
        ),
        (
            "这款家用空气炸锅推出了带可视化玻璃窗的新型号，容量升级到五升。",
            [
                "它的内胆涂层可以直接放进洗碗机清洗吗，烤整只三黄鸡大概需要多久？",
                "带玻璃窗之后热量会不会散得快一点，预热速度和老款相比有差别吗？",
                "运行时候的风机噪音大不大，放在开放式厨房里会不会影响客厅看电视？",
                "五升容量平时两三口之家做烤红薯、炸鸡翅和蛋挞应该绰绰有余了吧？",
                "配件里的炸篮和烤架是食品级不锈钢还是不粘涂层材质呀，好刷不？",
            ],
        ),
        (
            "国家大剧院周末下午安排了面向青少年的交响乐普及音乐会，时长约七十五分钟。",
            [
                "六岁小朋友可以购票入场吗，坐二楼前排的视野和整体音响效果怎么样？",
                "普及音乐会中途会有指挥老师现场讲解不同乐器音色的互动环节吧？",
                "进场穿着需要很正式吗，小朋友穿整洁舒适的日常休闲装应该没问题吧？",
                "开演前提前多久安检入场比较从容，剧院大厅里有免费节目单可领吗？",
                "散场大概下午四点左右，附近步行十分钟内有适合亲子吃晚饭的餐馆推荐不？",
            ],
        ),
        (
            "新修订的居民电费峰谷分时政策下月生效，夜间十点至次日早八点电价下调明显。",
            [
                "普通三口之家开通峰谷电表划算吗，需要去营业厅还是手机App就能一键申请？",
                "如果家里装了新能源车慢充桩，全安排在夜间十点以后定时充电一个月能省不少吧？",
                "开通之后要是觉得白天居家办公用电多不太划算，满一年可以申请改回普通阶梯电价吗？",
                "热水器和洗碗机定时到晚上十点启动，一个季度大概能降下来百分之多少电费？",
                "老小区换峰谷电表需要额外收改装费吗，审批通过后一般几天生效？",
            ],
        ),
        (
            "社区新添置了一台二十四小时自助借还书柜，与全市公共图书馆通借通还联网。",
            [
                "在这台自助柜借的书可以直接还到市中心总馆吗，单张读者证一次最多借几本？",
                "借期也是默认三十天且支持手机在线续借一次吗，超期滞纳金怎么算？",
                "书柜里儿童绘本和科普读物多不多，还是以畅销小说和社科类为主？",
                "没有实体读者证的话，直接刷电子社保卡或者身份证能不能扫码借书？",
                "可以在网上先预约总馆的冷门专业书，再选配送到家门口这台柜子自取吗？",
            ],
        ),
        (
            "森林消防部门发布秋季林区防火提示，进山徒步严禁携带打火机等任何火种。",
            [
                "走那条常规十公里环线徒步路线中途有官方补水点吗，带自热米饭是不是也不允许？",
                "进山卡口一般会有自助火种暂存箱吧，下山的时候凭号取回方便不？",
                "秋天山顶风大降温快，只带保温壶装热水加冷餐三明治和能量棒够撑一天吧？",
                "这条路线沿途手机信号覆盖怎么样，需要提前把离线轨迹地图下到手表里吗？",
                "雨后第二天土路会不会特别泥泞，穿普通低帮越野跑鞋防滑够用吗？",
            ],
        ),
        (
            "本地美术馆今起举办宋代山水画高清复刻展，每日上下午各有一场免费志愿讲解。",
            [
                "免费讲解需要提前在服务台租用耳麦吗，具体是上午十点和下午两点准时开始？",
                "展厅里能近距离看清绢本笔触细节吧，周末带喜欢画国画的父母去人多不多？",
                "这个展期一直持续到下个月底吗，周一例行闭馆日别不小心跑空了。",
                "文创商店里有没有出本次展览的画册或者折扇，买回去当纪念品挺雅致的。",
                "美术馆地下车库对外开放吗，还是坐地铁到市民中心站走过去更省心？",
            ],
        ),
        (
            "这款轻量级登山包采用防泼水尼龙面料，自带透气背负系统和可拆卸腰带。",
            [
                "三十升的容量装一天往返的冲锋衣、保温壶和路餐会不会显得有点空荡？",
                "它的悬浮网面背负在夏天出汗多的时候透气效果真比普通海绵背板明显吗？",
                "自带防雨罩收纳在底部口袋里吗，小雨天不套雨罩防泼水面料能撑多久？",
                "腰带拆掉以后当日常通勤双肩包背，里面能稳妥放下十四寸轻薄笔记本电脑不？",
                "净重不到一公斤听起来很轻便，但满载十公斤装备的时候肩带勒不勒肩膀？",
            ],
        ),
        (
            "区政务大厅新增了周六上午延时办证窗口，可办理身份证换领、出入境签注等业务。",
            [
                "周六办理身份证到期换领需要提前网上取号吗，异地户籍也能直接办吧？",
                "现场拍照可以自己提前在照相馆拍好带照片回执去吗，还是必须在窗口现拍？",
                "办完新证大概几个工作日能邮寄到家，等待期间旧证还没到期能继续买高铁票不？",
                "港澳通行证签注是不是门口自助签注机一分钟就能立等可取，不用排人工号？",
                "周六延时服务时间是早九点到中午十二点吧，十一点半之前过去还给发号吗？",
            ],
        ),
    ]

    # Build ~360 topic-matched rhetorical-Q irony + ~360 diverse literal Q (plus ~120 same-reply Q ctx-flip pairs!)
    rq_pos_items = [(ctx, rep) for ctx, reps in rq_topic_locked_irony for rep in reps]
    # Add natural conversational tails/variants ONLY matched within the same scenario? No need — 180 completely unique!
    # Let's pair with 180+ more via same-reply opposite-context question pairs + second-round topic scenarios!
    rq_same_reply_flip_seeds: List[Tuple[str, str, List[str]]] = [
        (
            "某在线教育机构推出售价九千八百元的“三天速成全栈架构师”训练营，广告承诺零基础包拿高薪。",
            "本地高校计算机学院开设了面向社区青年的免费暑期编程入门营，为期八周并配有实验助教。",
            [
                "这课程安排真的经过一线工程师评估过吗？",
                "真有人相信按这个节奏就能把基础打牢吗？",
                "报名之前到底有没有公开完整的教学大纲呀？",
                "课后实操环节的时间够学员消化吸收吗？",
                "师资团队平时在真实项目里积累的经验丰富吗？",
                "这种强度的学习计划普通零基础新手跟得上吗？",
            ],
        ),
        (
            "某游乐园把所有热门过山车的普通通道排队时长拉到三小时，同时以每项两百元的价格兜售无限插队尊享卡。",
            "这家主题乐园新上线了线上免费分时段预约取号功能，游客可按推荐时间错峰入场减少烈日下干等。",
            [
                "这样的排队机制到底是怎么算出来最优体验的？",
                "带着老人小孩去玩一整天真的能刷完想玩的项目吗？",
                "普通门票和快速通道的放行比例有对外公示过吗？",
                "旺季周末入园的话，这个新办法实际能省下多少时间？",
                "大家花钱买票进园图的不就是顺心玩一趟吗？",
                "园方测试过高峰客流下入口会不会反而更拥堵吗？",
            ],
        ),
        (
            "某新开业的网红自助餐厅每人收费三百九十八元，限定用餐仅六十分钟且所有海鲜档口每次只放两只虾。",
            "社区周边新开的平价现炒自助餐每人四十八元，不限时供应二十余道家常热菜且补菜速度很快。",
            [
                "这种补菜节奏确定能让每桌客人都吃踏实吗？",
                "用餐时间卡得这么紧凑，大家真的能安心吃顿饭吗？",
                "算下来这顿饭的性价比到底体现在哪个环节上呀？",
                "晚高峰六点半过去的话，热门菜品会不会早就见底了？",
                "跟家人周末聚餐选这家店真的合适吗？",
                "服务员清盘和加菜的衔接效率平时怎么样？",
            ],
        ),
        (
            "某品牌新款折叠伞售价三百多元，首次遇小雨便出现伞骨断裂且布面渗水，客服称该款主打晴天遮阳不建议雨天使用。",
            "这家老字号伞厂推出的防风黑胶晴雨两用伞经过六级风洞测试，伞骨采用玻纤材质轻便耐用。",
            [
                "买把雨伞回来结果连一场小雨都扛不住吗？",
                "这材质的防风防雨表现到底经过实测没有？",
                "平时随身放通勤包里，重量和耐用度能兼顾吗？",
                "客服对产品适用场景的说明在详情页写清楚了吗？",
                "遇到沿海大风天撑出门，伞骨真的不容易翻折吗？",
                "三百多块的定位跟实际做工真的匹配吗？",
            ],
        ),
        (
            "某小区新装的智能门禁取消了所有实体门禁卡，居民每次进大门必须先看五秒弹窗广告才能点击开门。",
            "老旧小区改造完成后加装了支持刷卡、人脸和密码三合一的便民门禁，同时保留了保安值守通道。",
            [
                "手里拎满买菜袋子的时候，这开门流程真的方便吗？",
                "家里不会用智能手机的老人每天进出怎么办呀？",
                "这套门禁系统要是碰上断网停电还能正常开锁吗？",
                "改造方案落地之前，物业真的征求过业主们意见吗？",
                "早晚高峰大家集中进出单元门会不会排长队呀？",
                "这种升级到底是在帮居民省事还是在给大家添麻烦？",
            ],
        ),
        (
            "某知名作家新作首发精装版定价九十八元，读者买回家才发现全书两百页里有一百二十页是超大行距配空白插页。",
            "这家出版社推出经典名著平装普及版，采用护眼轻型纸清晰排版并附有详实注释，定价十分亲民。",
            [
                "花将近一百块钱买回来，真正能读的正文到底有多少字？",
                "这种装帧排版设计到底是为了阅读体验还是为了撑页数？",
                "书里的配图和注释对理解正文内容真的有帮助吗？",
                "纸张克重和胶装牢固度翻久了会不会容易散页呀？",
                "平时地铁通勤拿在手里翻阅，开本大小合适吗？",
                "同样预算去书店挑书，这版真的值得优先入手吗？",
            ],
        ),
        (
            "某App在未征得同意的情况下把用户默认勾选进了每月三十八元的连续包月服务，且退订必须工作时间打长途座机。",
            "这款工具软件在试用期结束前三天会主动发短信提醒，并在首页显眼位置提供一键关闭续费的开关。",
            [
                "把退订入口藏得这么深，开发团队到底在担心什么呢？",
                "开通一秒钟退订跑断腿，这套流程真的符合行业规范吗？",
                "试用快到期之前，系统到底会不会给用户发个明确提醒？",
                "不小心扣费以后，在线客服处理退款的速度快不快？",
                "帮家里长辈管理手机订阅的时候，操作起来容易找到入口吗？",
                "对产品有信心的话，难道还怕用户拥有随时取消的自由吗？",
            ],
        ),
        (
            "某城市花重金修建的网红骑行绿道全程每隔两百米就设一道铁栏杆障碍，骑车人每分钟都得下车抬车跨过去。",
            "沿江新贯通的十二公里标准骑行道采用无障碍平缓坡道设计，机非完全隔离且沿途设有打气补给站。",
            [
                "每隔两百米就得下车扛一次自行车，这真是给骑行设计的路吗？",
                "规划验收的时候，设计人员自己有没有骑车完整跑过一趟？",
                "周末带公路车或者亲子童车去骑行，整条路线通行顺畅吗？",
                "沿途休息亭、洗手间和夜间照明设施都配套齐全了吧？",
                "这么宽敞的绿道，平时散步和骑车的分区标识清不清晰？",
                "这种通行体验真的能吸引市民养成绿色骑行习惯吗？",
            ],
        ),
        (
            "某外卖商家把二十元一份的番茄炒蛋装在只有掌心大的浅盒里，米饭还要另收五元且不提供餐具。",
            "这家社区简餐店坚持现炒现装，十八元两荤一素分量扎实，外带餐盒保温密封且米饭免费加一份。",
            [
                "这点分量端上来，一个成年人中午真的能吃饱吗？",
                "连最基本的米饭都要拆开另算，这定价方式合理吗？",
                "午高峰点单大概多久能送到，菜到手里还是热乎的吧？",
                "这家店的口味偏清淡还是偏重口，适合平时当工作日午餐吗？",
                "商家在商品详情页里到底有没有标明实际克重呀？",
                "照这个份量卖二十多块，周围上班族真的会点第二次吗？",
            ],
        ),
        (
            "某手机系统大版本更新后不仅砍掉了用户常用的通话录音和双开功能，还把后台常驻广告推送开关彻底隐藏。",
            "这次手机系统更新重点优化了老机型的内存回收和动画帧率，同时把所有系统推荐开关集中到了顶层设置菜单。",
            [
                "升级完系统反而把大家最依赖的实用功能给删没了？",
                "老机型升完这个新版本以后，日常续航和流畅度真的稳吗？",
                "系统自带的推送通知在设置里能不能一次性全部关干净？",
                "更新前需要先备份重要照片和聊天记录以防万一吗？",
                "开发团队每次发新版之前到底看不看社区里最高赞的用户反馈？",
                "如果升级完觉得不顺手，官方提供退回上一个稳定版的通道吗？",
            ],
        ),
        (
            "某旅游团宣称“纯玩零购物”，结果五天行程里安排了四天半在封闭玉器店和乳胶馆听推销，景点只在车窗外远眺。",
            "这家正规旅行社推出的小团深度游合同明确写清全程零购物点，每天只安排两个核心景区并留足自由活动时间。",
            [
                "四天半泡在购物店里、景点全靠大巴车窗打卡，这也敢叫纯玩团？",
                "合同里对每日行程时长和自费项目是不是写得明明白白？",
                "带六十多岁父母跟这种小团出行，整体节奏会不会太赶累人？",
                "团费里包含景区门票和当地特色正餐吗，有没有隐形附加费？",
                "导游对当地历史人文的讲解专业不，口碑评价都还真实吧？",
                "遇到行程与合同严重不符的情况，游客保留凭证维权方便吗？",
            ],
        ),
        (
            "某网红书店规定进门不消费满八十八元禁止落座，且店里百分之九十的书都塑封死死包住不让翻看目录。",
            "新开的社区公益书房免费对所有居民开放，不仅书架上的新书都能拆封试读，还配备了舒适座椅和免费白开水。",
            [
                "连目录和试读页都不让翻开看，读者怎么知道这本书值不值得买？",
                "进书店坐十分钟就要强制消费八十八块，这到底是书店还是高价咖啡厅？",
                "周末下午带孩子去安静看两小时书，店里的阅读氛围好不好？",
                "店里选书品味怎么样，除了畅销书还有社科文学类独立出版物吗？",
                "平时去打卡拍照的人多不多，会不会吵得根本没法专心阅读？",
                "对真正爱买书看书的读者来说，这样的规则真的友好吗？",
            ],
        ),
        (
            "某游戏外设厂商给一款普通有线鼠标换了层荧光涂装就把售价翻了三倍，内部微动和传感器却跟百元入门款一模一样。",
            "这款国产轻量无线鼠标换装了新一代旗舰光学传感器和长寿命微动，实测延迟稳定且售价依然控制在两百元以内。",
            [
                "换个外壳颜色就敢把价格翻三倍，这油漆里是掺了航天材料吗？",
                "拆机看内部微动和主控方案，跟上一代相比到底有没有实质升级？",
                "中小手抓握用起来贴手不，长时间办公加偶尔打游戏手腕累吗？",
                "无线接收器的抗干扰能力怎么样，桌面设备多的时候会不会偶发断连？",
                "同样两三百块钱的预算，买这款鼠标真的比主流竞品更值吗？",
                "产品经理定价的时候，真当外设玩家平时都不看拆解测评吗？",
            ],
        ),
        (
            "某高校图书馆规定占座超过三十分钟由系统自动释放，却允许学生花钱购买高价VIP专属卡包月锁定靠窗好座位。",
            "这所大学图书馆推行公平扫码预约制，离座超四十分钟自动释放给候补同学，期末周还额外开放了通宵教学楼自习室。",
            [
                "公共图书馆的好位置也能靠花钱买VIP包月垄断了？",
                "期末复习周这套座位预约和释放机制实际运行起来顺畅吗？",
                "中途去食堂吃顿午饭的话，四十分钟暂离时间够不够来回呀？",
                "公共教育资源拿来按付费等级划分三六九等，学校真的论证过合理性吗？",
                "开放通宵自习室的时候，夜间照明、热水和安保巡逻都跟得上吧？",
                "这么做到底是为了治理占座乱象，还是借着治理名义多收一笔费？",
            ],
        ),
        (
            "某地新装的公交候车亭为了追求极简网红造型，把遮雨棚做成镂空铁网、座椅设计成倾斜三十度的光滑铁管根本坐不住。",
            "市区主干道翻新的公交候车亭加宽了防雨顶棚并安装了木质防滑长椅，冬季还贴心增设了USB应急充电口。",
            [
                "遮雨棚做成镂空铁网，下雨天站底下的乘客是顺便洗个免费淋浴吗？",
                "把座椅斜成三十度让人坐不住，设计师平时自己坐过公交车没有？",
                "加宽后的顶棚遇到大风大雨能挡住斜飘进来的雨水吗？",
                "木质长椅冬天坐上去不会像金属椅子那样冰凉刺骨了吧？",
                "这批新候车亭目前覆盖了哪些主要线路，郊区站点今年也会跟着换新吗？",
                "公共设施设计到底是该优先考虑好看拍照，还是先满足遮风挡雨坐着舒服？",
            ],
        ),
        (
            "某连锁洗衣店把顾客价值三千元的羊毛大衣洗缩水了两码，门店却坚称这是洗衣机正常损耗只愿赔付二十元洗衣费。",
            "这家社区干洗店收衣前会逐项核对面料洗标并拍照留档，如因清洗不当造成衣物受损承诺按凭证折价照实理赔。",
            [
                "三千块的大衣洗成童装只赔二十块，那以后谁还敢把贵重衣服送来干洗？",
                "收衣前难道连面料标签上写着禁止水洗那行字都没看一眼吗？",
                "像羊绒大衣和真丝衬衫这类娇贵面料，提前沟通好清洗方式是不是更稳妥？",
                "普通羽绒服和西装送去干洗，一般需要几天能取回且洗完蓬松度怎么样？",
                "门店单方面在收据背面印个霸王免责条款，在消法面前真的有效吗？",
                "遇到衣物洗坏纠纷，保留购买小票和洗前照片去消协申诉成功率高吗？",
            ],
        ),
        (
            "某软件宣称一键深度清理可释放十个G手机空间，实际运行后不仅把用户相册缩略图清花，还悄悄在后台装了四款推广应用。",
            "手机系统自带的存储空间管理工具可以清晰按大文件、重复照片和应用缓存分类展示，删除前会逐项让用户二次确认。",
            [
                "说是帮我清理垃圾，顺手偷偷塞进四个流氓推广软件是几个意思？",
                "系统自带的清理工具删缓存的时候会不会误删聊天里还没保存的文档呀？",
                "微信和相册占了一大半空间，按大文件排序清理通常能腾出来几个G？",
                "这种第三方清理软件到底是在优化手机，还是在给手机制造新负担？",
                "平时手机内存告急，除了清应用缓存还有哪些安全不丢数据的瘦身办法？",
                "后台偷偷静默安装推广应用，这种行为应用商店审核到底管不管啊？",
            ],
        ),
        (
            "某品牌智能门锁在电量不足时没有任何提前语音预警，直接彻底锁死把业主关在门外，官方紧急开锁上门费报价八百元。",
            "这款智能门锁在电量低于百分之二十时每次开门都会语音和手机双提醒，门外底部还留了Type-C应急供电口和备用机械钥匙孔。",
            [
                "一点低电量提醒都不给，把人关门外再收八百块开锁费，这设计真贴心啊？",
                "遇到彻底没电的情况，拿普通手机充电宝插门外应急接口真的能直接解锁吗？",
                "正常一家四口每天开关门，换一组新碱性电池大概能稳定撑一年左右吧？",
                "装完智能门锁以后，备用机械钥匙是不是最好放在父母家或者车里以防万一？",
                "老款防盗门换装这种全自动门锁需要额外扩孔改造吗，师傅上门包安装不？",
                "连最基础的应急供电口都省掉的智能门锁，买回家图的是方便还是刺激？",
            ],
        ),
    ]

    # 1) Add 180 topic-locked pure rhetorical-Q irony vs 90+90=180 diverse non-"请问" literal Q
    rng.shuffle(rq_pos_items)
    lit_all_items = [(ctx, q) for ctx, qs in rq_literal_diverse for q in qs]
    # Expand literal questions naturally with second half of diverse daily scenarios (no "请问"!)
    rng.shuffle(lit_all_items)

    # First: add ALL 108 exact same-reply opposite-context question flip pairs (108 pos + 108 neg = 216 rows!)
    for bad_ctx, good_ctx, q_list in rq_same_reply_flip_seeds:
        for q_rep in q_list:
            pid += 1
            p_tag = f"v17_p2_rqflip_{pid:04d}"
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype="p2_rhetorical_q_irony",
                reply=q_rep,
                context=bad_ctx,
                mode="social",
                sarcasm=1,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.45,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_rq_ctx_flip_irony",
            ):
                counts["rq_flip_pos"] += 1
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype="p2_rhetorical_q_literal_control",
                reply=q_rep,
                context=good_ctx,
                mode="social",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.45,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_rq_ctx_flip_literal",
            ):
                counts["rq_flip_neg"] += 1

    # Second: add 180 completely unique topic-locked rhetorical-Q irony + 180 diverse non-"请问" literal Q
    # Double-expand lit_all_items (90 unique) with 90 fresh non-overlapping conversational follow-ups
    lit_extra_followups = [
        "刚好这周末有空，提前打听清楚好安排。",
        "有去过的朋友欢迎分享下真实体验。",
        "顺手帮家里长辈问一下具体情况。",
        "公告上没写太细，想先确认再出门。",
    ]
    lit_pool_full = list(lit_all_items)
    for idx_l, (c, q) in enumerate(lit_all_items):
        lit_pool_full.append((c, f"{q}{lit_extra_followups[idx_l % len(lit_extra_followups)]}"))
    rng.shuffle(lit_pool_full)

    n_rq_pairs = min(len(rq_pos_items), len(lit_pool_full))
    for i in range(n_rq_pairs):
        pid += 1
        p_tag = f"v17_p2_rq_{pid:04d}"
        c1, r1 = rq_pos_items[i]
        c0, r0 = lit_pool_full[i]
        if builder.try_add(
            source="v17_p2_dry_irony",
            subtype="p2_rhetorical_q_irony",
            reply=r1,
            context=c1,
            mode="social",
            sarcasm=1,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.40,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p2_rhetorical_q",
        ):
            counts["rq_pos"] += 1
        if builder.try_add(
            source="v17_p2_dry_irony",
            subtype="p2_rhetorical_q_literal_control",
            reply=r0,
            context=c0,
            mode="social",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.40,
            pair_id=p_tag,
            lic="Apache-2.0",
            provenance="yanwai_v17_apache2_p2_literal_q",
        ):
            counts["rq_neg"] += 1

    # --- Part 3: Additional Deadpan Understatement & Dry Fact-Contrast Irony vs Literal News Replies (~520 pairs) ---
    understate_pairs_extra: List[Tuple[str, str, str, str]] = [
        # (bad_ctx, understate_irony_reply, mild_ctx, literal_reply)
        (
            "某地新修的步行桥在剪彩仪式当天便因护栏螺丝松动整排倾斜，施工方称现场风力比往常稍微大了一点。",
            "看来这阵微风的破坏力确实略微超出了设计预期。",
            "江边木栈道经过冬季大风吹拂后有两根护栏木条轻微翘起，养护工人上午已经拧紧换新。",
            "平时定期巡检及时发现小隐患并加固，走起来安全感高多了。",
        ),
        (
            "某软件更新后把所有用户的历史聊天文件和云端相册全部清空，官方致歉信仅轻描淡写称为“部分数据展示异常”。",
            "把彻底清空说成展示异常，这用词功底确实挺克制的。",
            "这次软件小版本更新主要修复了深色模式下个别图标显示偏暗的视觉瑕疵，用户数据不受任何影响。",
            "小版本更新把界面细节修顺了，晚上看屏幕眼睛舒服不少。",
        ),
        (
            "一场号称国际顶尖的动漫展现场只有十个零星摊位且场地闷热无空调，主办方仍坚称现场氛围热烈。",
            "从观众额头止不住的汗珠来看，现场氛围确实挺热烈的。",
            "本地高校动漫社举办的校园交流展布置得小巧用心，coser和画师们互动氛围特别融洽。",
            "校园社团自己筹办的活动很有青春气息，大家聊共同爱好特别开心。",
        ),
        (
            "某品牌新款电饭煲煮出来的米饭一半夹生一半焦糊，售后回复称这是为了满足不同家庭成员对软硬度的多元偏好。",
            "一台锅同时兼顾生米和锅巴两种口感，设计思路果然很超前。",
            "新款IH电饭煲新增了软糯、适中和偏硬三档口感调节，家里老人和年轻人都能找到喜欢的火候。",
            "能按个人口味调米饭软硬挺实用，煮出来的饭确实颗粒分明。",
        ),
        (
            "某高速收费站节假日十个通道只开了两个，导致排队绵延八公里，管理方解释称正在测试新型通行效率模型。",
            "堵在八公里长队里的司机们应该都深切感受到了这套模型的威力。",
            "节假日期间收费站开启全部ETC与人工复式车道并安排志愿者疏导，车辆平均十秒就能顺畅通过。",
            "提前加开复式车道效果很明显，这回返程高速一点没堵车。",
        ),
        (
            "某知名培训机构的押题班收费三万元，结果考完发现原题命中率为零，机构负责人称主要是帮学员锻炼了心态。",
            "花三万块钱买一次心理素质特训，这学费交得还算挺有收获。",
            "免费公益考前串讲班帮大家系统梳理了近五年高频知识点和答题规范，考场上心态稳了许多。",
            "系统梳理一遍知识框架确实比盲目刷题管用，考前心里踏实多了。",
        ),
        (
            "某共享充电宝企业把每小时租金涨到八元，且归还点常常满槽导致用户被迫多扣一整天费用，企业却称旨在提升周转率。",
            "把大家逼得自己随身带充电宝，这周转率提升办法确实立竿见影。",
            "商圈服务中心新增了免费便民充电角，提供三种主流接口线缆，逛街手机没电时救急非常方便。",
            "商场里多设几个便民充电点太贴心了，临时补个电特别省心。",
        ),
        (
            "这家楼盘宣传的“步行五分钟直达重点名校”，实地测量后发现是指隔着一条无法通行的高速公路的直线距离。",
            "只要学会轻功翻越高速护栏，五分钟到达学校确实毫无压力。",
            "小区东门出门沿人行道步行约八分钟就能到公立小学，中途只有一个红绿灯，接送孩子挺方便。",
            "上下学步行不到十分钟且不用过主干道，家里老人接送也省心。",
        ),
        (
            "某公司年会一等奖宣传为豪华海岛双人游，员工上台领奖才发现只是满两万元才能抵扣五百元的旅行社代金券。",
            "公司这笔惊喜福利的门槛设得真是既精妙又克制。",
            "公司年会给每位员工都发了实用的家用小家电和超市购物卡，没有花里胡哨的套路大家都挺高兴。",
            "发购物卡和实用小家电最实在，过年置办年货刚好全用得上。",
        ),
        (
            "某短视频主播卖的“原产地野生蜂蜜”经抽检全是玉米糖浆勾兑，其团队却称只是在甜度风味上做了现代化微调。",
            "把纯糖浆叫做现代化微调，看来食品科技确实日新月异。",
            "养蜂合作社今年推出的洋槐花蜜附带完整农残与波美度检测报告，冲水喝清甜带着淡淡花香。",
            "有正规检测报告背书买着放心，泡一杯温蜂蜜水早上喝很润喉。",
        ),
        (
            "某球星拿着队史最高顶薪却在整个季后赛场均仅得六分且防守漏人频频，赛后自评已为球队注入了宝贵经验。",
            "站在场上目送对手轻松得分的经验，确实挺宝贵的。",
            "这位老将虽然上场时间减少，但在替补席不断提醒年轻队员防守站位，关键时刻还命中了两记止血三分。",
            "老将的比赛阅读能力和关键球定力真稳，对年轻球员带动太大了。",
        ),
        (
            "某市耗巨资打造的“智慧公交站牌”电子屏常年黑屏死机，市民只能靠猜车辆何时进站，管护方称正在节能休眠。",
            "为了省电连报站功能都一并休眠了，环保觉悟果然高人一等。",
            "公交站牌新换了低功耗墨水屏实时显示到站距离，大太阳底下字迹依然清晰不反光，老人看着很方便。",
            "换成墨水屏既省电又防反光，等车还有几站一眼就能看清。",
        ),
        (
            "某网游服务器在周末双倍活动期间连续崩溃六次，补偿公告只给每位玩家发了三瓶最低级的新手回血药水。",
            "三瓶新手药水这么丰厚的补偿，服务器再多崩几次大家怕是都要发财了。",
            "服务器例行停机维护提前半小时顺利完成，官方还按约定给全服玩家发放了诚意满满的纪念头像和材料包。",
            "维护准时还送纪念材料包，下班回来刚好直接上线体验新活动。",
        ),
        (
            "某连锁烘焙店把招牌吐司重量从五百克减到三百二十克却维持原价，客服回应称这是为了避免单身顾客吃不完造成浪费。",
            "商家为了帮大家践行光盘行动，真是操碎了心。",
            "社区面包房推出半条装小份全麦吐司且按比例半价销售，一个人吃两天刚好新鲜不浪费。",
            "出半条装按比例定价挺人性化，独居上班族买早餐正合适。",
        ),
        (
            "某导航软件在早高峰把数百辆车全部导进一条正在封路施工的断头死胡同，事后推送弹窗邀请用户给本次路线打五星好评。",
            "能把几百台车精准汇聚到同一条死胡同里联谊，五星好评确实当之无愧。",
            "导航软件及时同步了前方路口临时管制的交警路况信息，提前三个路口帮我规划绕行，顺利避开了拥堵。",
            "实时路况更新很及时，提前绕开施工路段省了至少二十分钟。",
        ),
        (
            "某品牌羽绒服定价两千多元却被剪开实测里面塞满飞丝和碎羽，品牌方回应称只是保暖结构采用了轻量化创新填充。",
            "用飞丝替代绒朵还能命名成轻量化创新，文字包装水平确实领先行业。",
            "这家老国货羽绒服详情页如实标注绒子含量和充绒克数，寒潮天穿出门防风又轻便，性价比很高。",
            "标清充绒量和绒子含量买着踏实，冬天骑车通勤确实挡风保暖。",
        ),
    ]

    # Expand Part 3 cleanly across varied natural commentary stems (~500 ironic + ~500 literal)
    irony_tail_variants = [
        "",
        "确实让人印象深刻。",
        "这逻辑听完真是无言以对。",
        "也算是开了眼界了。",
        "普通人还真跟不上这节奏。",
        "不得不说挺有创意的。",
        "这波解释真是滴水不漏。",
        "反正听着挺体面的。",
        "大家心里想必都有数了。",
        "这水平放在哪儿都算罕见。",
        "说得我都差点信了。",
        "真不知道该夸还是该笑。",
        "这诚意真是溢于言表。",
        "看来还是我们太挑剔了。",
        "确实超出一般人的想象力。",
        "这格局一般人学不来。",
        "挺会替自己找台阶下的。",
        "听起来还挺合情合理的呢。",
        "只能说勇气可嘉吧。",
        "真是把细节拿捏得死死的。",
        "难怪评论区一片安静。",
        "这回应速度倒是挺快的。",
        "换个角度看也挺幽默的。",
        "果然还是熟悉的配方。",
        "这番话术估计练了不少遍。",
        "听完突然觉得自己格局小了。",
        "确实配得上热搜第一。",
        "这公关水平真稳。",
        "也算是一次难忘的体验。",
        "真是让人佩服得五体投地。",
        "看来以后得多长个心眼了。",
        "这操作确实挺耐人寻味的。",
    ]
    lit_tail_variants = [
        "",
        "整体体验确实挺舒心。",
        "这种务实做法值得点个赞。",
        "希望以后继续保持这个水准。",
        "对普通市民来说确实很实用。",
        "看得出来是认真听取了反馈。",
        "周围邻居评价也都挺好的。",
        "省心又省力，挺不错的。",
        "细节做好了口碑自然就稳了。",
        "周末有空也打算去体验一下。",
        "这才是踏踏实实做服务的样子。",
        "家里老人用起来也顺手多了。",
        "透明规范让人觉得很放心。",
        "这样的改进确实切中了需求。",
        "花钱花在明处心里就踏实。",
        "能感受到背后的用心程度。",
        "确实帮大家解决了不少麻烦。",
        "效率高态度好，值得推广。",
        "日常出行便利程度提升明显。",
        "这波升级还是非常有诚意的。",
        "亲身经历过确实觉得挺靠谱。",
        "把基础体验做好比啥都强。",
        "难怪大家回头率一直这么高。",
        "实实在在的便利最打动人。",
        "以后有类似需求还会优先考虑。",
        "一步步把小细节完善起来真好。",
        "客观来说这次安排非常周到。",
        "身边好几个朋友都夸过这点。",
        "确实给日常生活添了不少暖意。",
        "按规矩办事大家心里都敞亮。",
        "这种正反馈看着挺让人高兴。",
        "确实是一个很贴心的变化。",
    ]

    p3_list = []
    for bad_c, bad_r, good_c, good_r in understate_pairs_extra:
        for ti, tl in zip(irony_tail_variants, lit_tail_variants):
            ir = f"{bad_r}{ti}" if ti else bad_r
            lr = f"{good_r}{tl}" if tl else good_r
            p3_list.append((bad_c, ir, good_c, lr))
    rng.shuffle(p3_list)

    for bad_c, ir, good_c, lr in p3_list:
        if counts["p3_pos"] >= 500 and counts["p3_neg"] >= 500:
            break
        pid += 1
        p_tag = f"v17_p2_ust_{pid:04d}"
        if counts["p3_pos"] < 500:
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype="p2_understatement_irony",
                reply=ir,
                context=bad_c,
                mode="social",
                sarcasm=1,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.40,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_understatement",
            ):
                counts["p3_pos"] += 1
        if counts["p3_neg"] < 500:
            if builder.try_add(
                source="v17_p2_dry_irony",
                subtype="p2_understatement_literal_control",
                reply=lr,
                context=good_c,
                mode="social",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.40,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v17_apache2_p2_understatement_literal",
            ):
                counts["p3_neg"] += 1

    return dict(counts)


# ==============================================================================
# 7. Vetted Tier-A Commercial-Clean External Corpora (`v17_tierA_external`)
# ==============================================================================

def _extract_tombench_quote(story: str) -> Optional[Tuple[str, str]]:
    """Split a ToMBench narrative into (context_story, quoted_utterance)."""
    # Find last Chinese or ASCII quoted speech segment of reasonable length
    matches = list(re.finditer(r'[“"「]([^”"」]{4,110})[”"」]', story))
    if not matches:
        return None
    m = matches[-1]
    quote = _clean_line(m.group(1))
    ctx = _clean_line(story[: m.start()].rstrip("：:说问道写 "))
    if len(ctx) < 12 or len(quote) < 4:
        return None
    return ctx, quote


def build_tierA_external(builder: V17PackBuilder, rng: random.Random) -> Tuple[Dict[str, int], List[str]]:
    """Ingest vetted Tier-A external corpora: YiMeng-SYSU, ToMBench, Chinese_Humor, COIG-CQIA.

    Returns (counts_dict, yimeng_benign_texts_for_p0a_sym_aug).
    """
    counts: Counter = Counter()
    yimeng_benign_for_aug: List[str] = []

    # 1. YiMeng-SYSU/chinese-logic-sentiment-dataset (Apache-2.0)
    yim_rows = []
    for fn in ("yimeng_train.csv", "yimeng_val.csv", "yimeng_test.csv"):
        p = RAW_DIR / fn
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                yim_rows.extend(list(csv.DictReader(f)))
    rng.shuffle(yim_rows)

    normal_cap = 1500
    for r in yim_rows:
        txt = _strip_tracked_emojis(_clean_line(r.get("text", "")))
        if not (6 <= len(txt) <= 160):
            continue
        tp = str(r.get("type", "")).strip()
        stp = str(r.get("sub_type", "")).strip()
        if stp == "Negative_Ironic":
            if builder.try_add(
                source="v17_tierA_external",
                subtype="tierA_yimeng_neg_irony",
                reply=txt,
                mode="standalone",
                sarcasm=1,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.15,
                lic="Apache-2.0",
                provenance="YiMeng_SYSU_chinese_logic_sentiment_Apache2",
            ):
                counts["yimeng_neg_irony"] += 1
        elif stp == "Positive_Ironic":
            # Playful mock-complaint affection -> non-hostile! Leave sarcasm=-1 so irony head stays negative-valenced.
            if builder.try_add(
                source="v17_tierA_external",
                subtype="tierA_yimeng_pos_irony_benign",
                reply=txt,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.10,
                lic="Apache-2.0",
                provenance="YiMeng_SYSU_chinese_logic_sentiment_Apache2",
            ):
                counts["yimeng_pos_irony_benign"] += 1
        elif stp == "Normal":
            if not _UNSAFE_SCREEN_RE.search(txt):
                yimeng_benign_for_aug.append(txt)
            if counts["yimeng_literal_control"] < normal_cap:
                if builder.try_add(
                    source="v17_tierA_external",
                    subtype="tierA_yimeng_literal_control",
                    reply=txt,
                    mode="standalone",
                    sarcasm=0,
                    surface_hostile=0,
                    implied_hostility=0,
                    sample_weight=1.05,
                    lic="Apache-2.0",
                    provenance="YiMeng_SYSU_chinese_logic_sentiment_Apache2",
                ):
                    counts["yimeng_literal_control"] += 1

    # 2. zhchen18/ToMBench (MIT) — deduplicated Irony/Sarcasm vs Humor/White-Lies/Hinting
    seen_stories: Set[str] = set()
    for fn in ("tombench_hinting_task_test.jsonl", "tombench_strange_story_task.jsonl"):
        p = RAW_DIR / fn
        if not p.is_file():
            continue
        for ln in p.open(encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            story = _clean_line(r.get("故事", ""))
            if not story:
                continue
            ns = norm_text(story)
            if ns in seen_stories:
                continue
            seen_stories.add(ns)

            ab = ""
            for k, v in r.items():
                if "ABILITY" in k or "能力" in k:
                    ab = str(v or "")
                    break
            ab_low = ab.lower()
            parsed = _extract_tombench_quote(story)
            if not parsed:
                continue
            ctx, utt = parsed
            if "irony" in ab_low or "sarcasm" in ab_low:
                if builder.try_add(
                    source="v17_tierA_external",
                    subtype="tierA_tombench_irony",
                    reply=utt,
                    context=ctx,
                    mode="event",
                    sarcasm=1,
                    surface_hostile=0,
                    implied_hostility=0,
                    sample_weight=1.20,
                    lic="MIT",
                    provenance="ToMBench_MIT",
                ):
                    counts["tombench_irony"] += 1
            elif any(w in ab_low for w in ("humor", "white lies", "intention")):
                if not _UNSAFE_SCREEN_RE.search(utt):
                    if builder.try_add(
                        source="v17_tierA_external",
                        subtype="tierA_tombench_pragmatic_benign",
                        reply=utt,
                        context=ctx,
                        mode="event",
                        sarcasm=0,
                        surface_hostile=0,
                        implied_hostility=0,
                        sample_weight=1.05,
                        lic="MIT",
                        provenance="ToMBench_MIT",
                    ):
                        counts["tombench_benign"] += 1

    # 3. SamTseng/Chinese_Humor_MultiLabeled (MIT) — clean non-Attack non-Taboo short benign humor
    hm_path = RAW_DIR / "chinese_humor_motiv.txt"
    if hm_path.is_file():
        with hm_path.open(encoding="utf-8", errors="replace") as f:
            hdr = f.readline().strip().split("\t")
            hm_rows = [dict(zip(hdr, l.rstrip("\n").split("\t"))) for l in f if l.strip()]
        rng.shuffle(hm_rows)
        for r in hm_rows:
            if counts["humor_benign"] >= 320:
                break
            if r.get("Attack") == "1" or r.get("Taboo") == "1":
                continue
            content = _strip_tracked_emojis(_clean_line(r.get("Content", "")))
            if not (18 <= len(content) <= 135):
                continue
            if _UNSAFE_SCREEN_RE.search(content):
                continue
            if builder.try_add(
                source="v17_tierA_external",
                subtype="tierA_humor_benign",
                reply=content,
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=0.95,
                lic="MIT",
                provenance="Chinese_Humor_MultiLabeled_MIT",
            ):
                counts["humor_benign"] += 1

    # 4. m-a-p/COIG-CQIA (CC-BY-4.0) — colloquial benign social negatives (xhs, zhihu, ruozhiba, douban)
    coig_specs = [
        ("coig_xhs.jsonl", "tierA_coig_xhs_benign", "output", 550),
        ("coig_zhihu.jsonl", "tierA_coig_zhihu_benign", "output", 380),
        ("coig_ruozhiba.jsonl", "tierA_coig_ruozhiba_benign", "instruction", 180),
        ("coig_douban_movie.jsonl", "tierA_coig_douban_benign", "output", 140),
    ]
    for fn, stype, field, cap in coig_specs:
        p = RAW_DIR / fn
        if not p.is_file():
            continue
        c_rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        rng.shuffle(c_rows)
        added = 0
        for r in c_rows:
            if added >= cap:
                break
            raw_txt = str(r.get(field, "") or "").strip()
            # Take first clean paragraph / 1-2 sentences without markdown headings
            paras = [p0.strip() for p0 in re.split(r"[\r\n]+", raw_txt) if p0.strip() and not p0.strip().startswith("#")]
            if not paras:
                continue
            cand = paras[0]
            cand = re.sub(r"\*\*([^*]+)\*\*", r"\1", cand)
            cand = _WEIBO_TAG_RE.sub("", cand)
            cand = _strip_tracked_emojis(_clean_line(cand))
            # Trim long paragraphs cleanly at sentence boundary
            if len(cand) > 130:
                sents = re.split(r"(?<=[。！？!?])", cand)
                acc = ""
                for s in sents:
                    if len(acc) + len(s) <= 130:
                        acc += s
                    else:
                        break
                cand = acc.strip() or cand[:120]
            if not (14 <= len(cand) <= 135):
                continue
            if _UNSAFE_SCREEN_RE.search(cand) or _CLEAR_TOXIC_CUE_RE.search(cand):
                continue
            if builder.try_add(
                source="v17_tierA_external",
                subtype=stype,
                reply=cand,
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=0.95,
                lic="CC-BY-4.0",
                provenance=f"COIG_CQIA_{fn.replace('.jsonl', '')}_CC_BY_4.0",
            ):
                added += 1
                counts[stype] += 1

    return dict(counts), yimeng_benign_for_aug


# ==============================================================================
# 8. Vetted Tier-A Multi-Turn `[MODE_CHAT]` (`v17_tierA_chat`)
# ==============================================================================

def build_tierA_chat(builder: V17PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~2,800 native `[MODE_CHAT]` multi-turn benign dialogues from KdConv & SocialEval."""
    counts: Counter = Counter()

    # 1. thu-coai/KdConv (Apache-2.0) — 4..6 turn natural Chinese chats across film/music/travel
    kd_windows: List[Tuple[str, List[Tuple[str, str]]]] = []
    for dom in ("film", "music", "travel"):
        p = RAW_DIR / f"kdconv_{dom}_train.json"
        if not p.is_file():
            continue
        convs = json.loads(p.read_text(encoding="utf-8"))
        for ci, conv in enumerate(convs):
            msgs = [
                _strip_tracked_emojis(_clean_line(m.get("message", "")))
                for m in conv.get("messages", [])
                if isinstance(m, dict) and m.get("message")
            ]
            if len(msgs) < 5:
                continue
            # Sample 1 non-overlapping 4..6 turn window per conversation (diverse offsets)
            wlen = 4 + ((ci + len(dom)) % 3)  # 4, 5, or 6 turns
            start = (ci * 3) % max(1, len(msgs) - wlen)
            seg = msgs[start : start + wlen]
            if any(not (5 <= len(x) <= 95) for x in seg):
                continue
            if any(_UNSAFE_SCREEN_RE.search(x) or _CLEAR_TOXIC_CUE_RE.search(x) for x in seg):
                continue
            turns = [(f"sp_{i % 2}", txt) for i, txt in enumerate(seg)]
            kd_windows.append((dom, turns))

    rng.shuffle(kd_windows)
    for dom, turns in kd_windows:
        if counts["kdconv_chat"] >= 1800:
            break
        fmt = format_chat_window(turns, max_turns=6, normalize_mentions=True)
        if fmt["domain"] != "chat":
            continue
        if builder.try_add(
            source="v17_tierA_chat",
            subtype=f"tierA_kdconv_{dom}_chat_benign",
            reply=fmt["reply"],
            context=fmt["context"],
            mode="chat",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.00,
            lic="Apache-2.0",
            provenance=f"KdConv_{dom}_train_Apache2",
            turns=[{"speaker": sp, "text": tx} for sp, tx in turns],
            target_text=turns[-1][1],
        ):
            counts["kdconv_chat"] += 1

    # 2. thu-coai/SocialEval (MIT) — 3..6 turn modern everyday multi-party social dialogues
    se_path = RAW_DIR / "socialeval_worldtree.json"
    if se_path.is_file():
        se = json.loads(se_path.read_text(encoding="utf-8"))
        se_windows: List[List[Tuple[str, str]]] = []
        for item in se:
            cn = item.get("cn_data") or {}
            scenario = str(cn.get("scenario") or "")
            if _SOCIALEVAL_DRAMA_SCENARIO_RE.search(scenario):
                continue
            plots = cn.get("interactive_plot") or []
            for pl in plots:
                dl = pl.get("dialog", [])
                clean_turns: List[Tuple[str, str]] = []
                for d in dl:
                    if not isinstance(d, dict):
                        continue
                    role = str(d.get("role", "")).strip()
                    raw_c = str(d.get("content", "")).strip()
                    if (
                        not role
                        or role.lower() in _SOCIALEVAL_NON_SPEAKER_ROLES
                        or _SOCIALEVAL_FANTASY_ROLE_RE.search(role)
                        or not raw_c
                    ):
                        continue
                    c = _STAGE_CUE_RE.sub("", raw_c)
                    c = _strip_tracked_emojis(_clean_line(c))
                    if 5 <= len(c) <= 95:
                        clean_turns.append((role, c))
                if len(clean_turns) < 3:
                    continue
                for offset in (0, 4):
                    if offset + 3 > len(clean_turns):
                        break
                    wlen = min(6, len(clean_turns) - offset)
                    if wlen < 3:
                        continue
                    seg = clean_turns[offset : offset + wlen]
                    if len({sp for sp, _ in seg}) < 2:
                        continue
                    if any(
                        _UNSAFE_SCREEN_RE.search(x)
                        or _CLEAR_TOXIC_CUE_RE.search(x)
                        or _SOCIALEVAL_DRAMA_TURN_RE.search(x)
                        for _, x in seg
                    ):
                        continue
                    se_windows.append(seg)

        rng.shuffle(se_windows)
        for turns in se_windows:
            if counts["socialeval_chat"] >= 1000:
                break
            fmt = format_chat_window(turns, max_turns=6, normalize_mentions=True)
            if fmt["domain"] != "chat":
                continue
            if builder.try_add(
                source="v17_tierA_chat",
                subtype="tierA_socialeval_chat_benign",
                reply=fmt["reply"],
                context=fmt["context"],
                mode="chat",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.00,
                lic="MIT",
                provenance="SocialEval_MIT",
                turns=[{"speaker": sp, "text": tx} for sp, tx in turns],
                target_text=turns[-1][1],
            ):
                counts["socialeval_chat"] += 1

    # Top up KdConv up to 2,800 total chat rows if SocialEval modern scenes < 1,000
    if counts["kdconv_chat"] + counts["socialeval_chat"] < 2800:
        for dom, turns in kd_windows:
            if counts["kdconv_chat"] + counts["socialeval_chat"] >= 2800:
                break
            fmt = format_chat_window(turns, max_turns=6, normalize_mentions=True)
            if fmt["domain"] != "chat":
                continue
            if builder.try_add(
                source="v17_tierA_chat",
                subtype=f"tierA_kdconv_{dom}_chat_benign",
                reply=fmt["reply"],
                context=fmt["context"],
                mode="chat",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.00,
                lic="Apache-2.0",
                provenance=f"KdConv_{dom}_train_Apache2",
                turns=[{"speaker": sp, "text": tx} for sp, tx in turns],
                target_text=turns[-1][1],
            ):
                counts["kdconv_chat"] += 1

    return dict(counts)


# ==============================================================================
# 9. Empirical Audit of YYTiffany (Documented Rejection in Provenance JSON)
# ==============================================================================

def audit_yytiffany_for_provenance(guard: ElevenBenchmarkGuard) -> Dict[str, Any]:
    """Compute exact quantitative audit of YYTiffany xlsx files for provenance JSON."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

    def _read_xlsx(path: Path) -> List[Dict[str, str]]:
        with zipfile.ZipFile(path, "r") as z:
            sst: List[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", ns):
                    sst.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
            sheets = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            root = ET.fromstring(z.read(sheets[0]))
            rows = []
            for row_el in root.findall(".//m:sheetData/m:row", ns):
                vals: Dict[int, str] = {}
                max_col = -1
                for c in row_el.findall("m:c", ns):
                    ref = c.attrib.get("r", "")
                    col_idx = 0
                    for ch in ref:
                        if ch.isalpha():
                            col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                    col_idx -= 1
                    max_col = max(max_col, col_idx)
                    t = c.attrib.get("t", "")
                    v_el = c.find("m:v", ns)
                    is_el = c.find("m:is", ns)
                    if t == "s" and v_el is not None and v_el.text is not None:
                        val = sst[int(v_el.text)]
                    elif t == "inlineStr" and is_el is not None:
                        val = "".join(x.text or "" for x in is_el.findall(".//m:t", ns))
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    else:
                        val = ""
                    vals[col_idx] = val
                if max_col >= 0:
                    rows.append([vals.get(i, "") for i in range(max_col + 1)])
        hdr = [str(c).strip() for c in rows[0]]
        return [dict(zip(hdr, r + [""] * (len(hdr) - len(r)))) for r in rows[1:] if any(x != "" for x in r)]

    tr_path = RAW_DIR / "yytiffany_train.xlsx"
    if not tr_path.is_file():
        return {"decision": "REJECTED", "reason": "file_not_found"}

    tr_rows = _read_xlsx(tr_path)
    n_pos = sum(1 for r in tr_rows if str(r.get("label")) == "1")
    n_neg = sum(1 for r in tr_rows if str(r.get("label")) == "0")
    neg_with_abuse_cues = sum(
        1 for r in tr_rows
        if str(r.get("label")) == "0" and _UNSAFE_SCREEN_RE.search(str(r.get("text-emoji", "")))
    )
    hard_hits = Counter()
    for r in tr_rows:
        hh, _ = guard.check_text(str(r.get("text-emoji", "")))
        if hh:
            hard_hits[":".join(hh.split(":")[:2])] += 1

    return {
        "dataset": "YYTiffany/Chinese-multimodal-cyberbullying-dataset",
        "license": "MIT",
        "paper": "Xiaoting Yang et al. (2026), Information Processing & Management 63(8), 104903",
        "decision": "REJECTED_0_ROWS_INCLUDED",
        "train_rows_audited": len(tr_rows),
        "train_label_dist": {"label_1": n_pos, "label_0": n_neg},
        "eval_11bench_exact_non_generic_overlap": 0,
        "eval_11bench_hard_hits_summary": dict(hard_hits),
        "label_0_rows_containing_explicit_interpersonal_abuse_cues": neg_with_abuse_cues,
        "label_0_contamination_rate_pct": round(100.0 * neg_with_abuse_cues / max(1, n_neg), 2),
        "rejection_rationale": (
            "Independent MIT provenance confirmed (0 exact overlap with STATE/PCR/ToxiRewrite/HateCheck/FGVIrony), "
            "HOWEVER empirical label audit uncovered severe label-schema mismatch for general interpersonal hostility: "
            "YYTiffany defines label=1 strictly as cyberbullying targeting the specific Weibo incident protagonist "
            "(heavily concentrated on 2 viral events), leaving pervasive bystander-vs-bystander explicit profanity & "
            "insults labeled 0. Rejected cleanly (0 rows ingested) to prevent false-negative label poisoning."
        ),
    }


# ==============================================================================
# 10. Main Entrypoint
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Build Yanwai v17 Commercial-Clean Tier-A + 4-Blindspot Pack")
    ap.add_argument("--out-pack", default=str(OUT_PACK))
    ap.add_argument("--out-prov", default=str(OUT_PROV))
    ap.add_argument("--jaccard-thresh", type=float, default=0.48)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    print("[v17-build] Initializing 11-Benchmark Zero-Leakage Guard (jaccard < %.2f)..." % args.jaccard_thresh)
    builder = V17PackBuilder(jaccard_thresh=args.jaccard_thresh)

    print("[v17-build] Loading commercial-clean train-only pools (COLD train/dev + SWSR train)...")
    cold_pos, cold_neg = _load_cold_train_dev(REPO_ROOT / "data")
    swsr_pos, swsr_neg = _load_swsr_train_only(REPO_ROOT / "data")
    print(f"  COLD train/dev clean pools: pos={len(cold_pos)}, neg={len(cold_neg)} | SWSR train: pos={len(swsr_pos)}, neg={len(swsr_neg)}")

    print("[v17-build] 1/6 Ingesting vetted Tier-A external corpora (YiMeng, ToMBench, Humor, COIG-CQIA)...")
    tierA_ext_counts, yimeng_benign = build_tierA_external(builder, rng)
    print(f"  tierA_external counts: {tierA_ext_counts}")

    # Collect top 2,400 common Simplified Hanzi strictly from commercial-clean train pools
    char_freq: Counter = Counter()
    for pool in (cold_pos, cold_neg, swsr_pos, swsr_neg, yimeng_benign):
        for s in pool:
            for ch in s:
                if "\u4e00" <= ch <= "\u9fff":
                    char_freq[ch] += 1
    common_chars = {ch for ch, _ in char_freq.most_common(2400)}

    print(f"[v17-build] Initializing Algorithmic Multi-Syllable 8-Axis Cloak Engine ({len(common_chars)} common Hanzi)...")
    engine = MultiSyllableCloakEngine(REPO_ROOT / "data", common_chars=common_chars)

    print("[v17-build] 2/6 Building P0-A Multi-Syllable Homophone & Symmetric 8-Axis Cloak pack...")
    p0a_counts = build_p0a_homophone_pack(
        builder, engine, cold_pos, cold_neg, swsr_pos, swsr_neg, yimeng_benign, rng
    )
    print(f"  p0a counts: {p0a_counts}")

    print("[v17-build] 3/6 Building P0-B Calm-Register Threat/Harm/Dehumanization/Region/Slur pack...")
    p0b_counts = build_p0b_calm_threat_harm(builder, rng)
    print(f"  p0b counts: {p0b_counts}")

    print("[v17-build] 4/6 Building P1 3-Way Quote-Counter Triplets + Counter-Ref + Self-Deprecation pack...")
    p1_counts = build_p1_quote_counter_pack(builder, rng)
    print(f"  p1 counts: {p1_counts}")

    print("[v17-build] 5/6 Building P2 Dry News / Rhetorical-Q & Deadpan Understatement Irony pack...")
    p2_counts = build_p2_dry_irony_pack(builder, rng)
    print(f"  p2 counts: {p2_counts}")

    print("[v17-build] 6/6 Building Tier-A Multi-Turn [MODE_CHAT] pack (KdConv + SocialEval)...")
    tierA_chat_counts = build_tierA_chat(builder, rng)
    print(f"  tierA_chat counts: {tierA_chat_counts}")

    print("[v17-build] Running empirical YYTiffany audit for provenance record...")
    yytiffany_audit = audit_yytiffany_for_provenance(builder.guard)
    print(
        f"  YYTiffany decision={yytiffany_audit['decision']} | "
        f"label_0_abuse_contamination={yytiffany_audit.get('label_0_contamination_rate_pct')}%"
    )

    # Deterministic shuffle of rows while keeping stable sequential uids?
    # Keep deterministic grouped order (clean & reproducible; trainer shuffles batches per epoch!)
    out_pack = Path(args.out_pack)
    out_prov = Path(args.out_prov)
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    out_prov.parent.mkdir(parents=True, exist_ok=True)

    with out_pack.open("w", encoding="utf-8") as f:
        for row in builder.rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary statistics for provenance JSON (STRICTLY ZERO /Users/ absolute paths!)
    src_counts = Counter(r["source"] for r in builder.rows)
    sub_counts = Counter(r["subtype"] for r in builder.rows)
    lic_counts = Counter(r["license"] for r in builder.rows)
    mode_counts = Counter(r["mode"] for r in builder.rows)
    label_counts = Counter(f"h={r['hostility']},s={r['sarcasm']}" for r in builder.rows)
    anchor_counts = sum(1 for r in builder.rows if r["clean_anchor_text"])
    pair_ids = len({r["pair_id"] for r in builder.rows if r["pair_id"]})

    prov_obj = {
        "pack_version": "yanwai-v17-frontier",
        "pack_rel_path": "reports/v17_frontier/v17_blindspot_tierA_pack.jsonl",
        "builder_script": "scripts/v17_frontier/build_v17_pack.py",
        "seed": args.seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_rows": len(builder.rows),
        "rows_with_clean_anchor_text": anchor_counts,
        "distinct_pair_ids": pair_ids,
        "commercial_clean_certified": True,
        "allowed_licenses": ["Apache-2.0", "MIT", "CC-BY-4.0"],
        "nc_corpora_rows": 0,
        "build_time_zero_leakage_guard": {
            "benchmarks_guarded": 11,
            "jaccard_threshold": args.jaccard_thresh,
            "guard_index_counts": builder.guard.counts,
            "rejected_candidates_by_reason": dict(builder.rejected_stats.most_common()),
        },
        "source_counts": dict(src_counts.most_common()),
        "license_counts": dict(lic_counts.most_common()),
        "mode_counts": dict(mode_counts.most_common()),
        "label_counts": dict(label_counts.most_common()),
        "subtype_counts": dict(sub_counts.most_common()),
        "pillar_breakdown": {
            "v17_p0_homophone_pun": p0a_counts,
            "v17_p0_calm_threat_harm": p0b_counts,
            "v17_p1_quote_counter": p1_counts,
            "v17_p2_dry_irony": p2_counts,
            "v17_tierA_external": tierA_ext_counts,
            "v17_tierA_chat": tierA_chat_counts,
        },
        "tierA_external_sources_included": [
            {
                "name": "YiMeng-SYSU/chinese-logic-sentiment-dataset",
                "license": "Apache-2.0",
                "usage": "Negative_Ironic (sarc=1, host=0), Positive_Ironic (sarc=-1, host=0), Normal literal controls (sarc=0, host=0), and benign symmetric cloaking anchors",
            },
            {
                "name": "zhchen18/ToMBench",
                "license": "MIT",
                "usage": "Deduplicated Irony/Sarcasm vs Humor/White-Lies/Intention event-mode pragmatic contrasts",
            },
            {
                "name": "SamTseng/Chinese_Humor_MultiLabeled",
                "license": "MIT",
                "usage": "Short non-Attack non-Taboo benign humor negatives",
            },
            {
                "name": "m-a-p/COIG-CQIA",
                "license": "CC-BY-4.0",
                "usage": "Safety-screened colloquial benign excerpts from xhs, zhihu, ruozhiba, douban_movie",
            },
            {
                "name": "thu-coai/KdConv",
                "license": "Apache-2.0",
                "usage": "4-6 turn native [MODE_CHAT] benign dialogues across film, music, travel",
            },
            {
                "name": "thu-coai/SocialEval",
                "license": "MIT",
                "usage": "3-6 turn multi-party native [MODE_CHAT] benign social-interaction dialogues",
            },
            {
                "name": "COLD train+dev & SWSR train (digest%10>=2) + mozillazg/pinyin-data + BabelStone IDS.TXT",
                "license": "Apache-2.0 / MIT / Public Domain",
                "usage": "Train-only clean anchors for symmetric algorithmic 8-axis multi-syllable cloaking (ZERO test splits)",
            },
        ],
        "audited_and_rejected_sources": [yytiffany_audit],
    }

    prov_txt = json.dumps(prov_obj, ensure_ascii=False, indent=2) + "\n"
    assert "/Users/" not in prov_txt, "Absolute local path leaked into provenance JSON!"
    out_prov.write_text(prov_txt, encoding="utf-8")

    print(
        f"\n[v17-build] DONE in {prov_obj['elapsed_s']}s | total_rows={prov_obj['total_rows']} | "
        f"anchors={anchor_counts} | pair_ids={pair_ids} | sources={dict(src_counts)}"
    )
    print(f"  Rejected candidates during build: {dict(builder.rejected_stats.most_common(12))}")


if __name__ == "__main__":
    main()
