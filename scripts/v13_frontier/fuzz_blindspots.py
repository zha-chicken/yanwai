#!/usr/bin/env python3
"""Orthogonal Metamorphic Fuzzing Scanner for Yanwai v13 Models.

Brute-force tests 10 orthogonal Chinese perturbation families (~20k-35k variants)
across covert sarcasm, explicit hostility, and benign controls on:
  - v13_nc_study_zero_nc_parity (new 100% commercial-clean tiny)
  - yanwai-v13-toy-tiny (current Bilibili Toy tiny)
And cross-checks the top worst fragility collapses with the 4B Qwen3-Emb teacher
oracle so we separate student distillation gaps from universal shortcut blind spots.

Strictly uses NON-TEST seeds (COLD dev.csv + synth_cf_v2_verified.jsonl + built-in
everyday probes) so held-out test benchmarks remain 100% untouched.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.gemini_model import GeminiPredictor
from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor

try:
    from pypinyin import Style, pinyin as py_pinyin
except Exception:
    py_pinyin = None
    Style = None


HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def load_pinyin_maps(pinyin_path: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Build (same_tone_map, cross_tone_map) over common Chinese characters."""
    # Curated common Hanzi frequency filter via COLD dev + pinyin file ordering
    same_tone: Dict[str, List[str]] = defaultdict(list)
    by_plain: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    # Load from data/pinyin.txt if present (format: U+XXXX: py1,py2 # CHAR)
    char_to_py_tone: Dict[str, Tuple[str, str]] = {}
    if pinyin_path.is_file():
        for line in pinyin_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "#" not in line:
                continue
            left, right = line.split("#", 1)
            ch = right.strip()
            if len(ch) != 1 or not HAN_RE.match(ch):
                continue
            if ":" not in left:
                continue
            pys = left.split(":", 1)[1].strip().split(",")
            if not pys:
                continue
            py0 = pys[0].strip()
            if py0:
                char_to_py_tone[ch] = (py0, py0)

    # Prefer pypinyin on a common 2,500-char vocabulary for clean, natural substitutes
    common_chars = list(
        "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只主没公从"
        "傻逼蠢笨滚死妈操草狗猪驴脑残垃圾废物贱滚蛋煞笔沙比天舔福气哈哈笑死呵呵牛逼卧槽厉害优秀真棒辛苦感谢确实用心聪明天才稳准时帅美丑胖瘦穷富高低黑红白黄男女老少东西南北中"
        "啥笔比币壁闭避毕必碧逼福服符伏浮付副富府腐父腹天添田甜填舔狗购构够沟苟构豆逗斗陡兜头偷投透"
        "菜鸡坑拖油瓶丢脸尴尬无语服了绝了离谱逆天真行可以挺好不错一般还行讲究专业水平能力素质态度情绪问题"
        "话语意思语气表情微笑呵呵呵哈哈哈哈哈呀啊吧呢咯呗啦嘛哦嘞儿么吗嘛"
        "朋好友同桌室友队友老师老板领导同事客户博主群主群友父母爸妈孩子学生网友兄弟哥们姐妹"
        "微信群聊天记录作业报告代码方案设计排版照片视频声音音量座位零食火锅游戏团战决赛挂机掉线翻盘五杀技能"
        "打骂夸赞表扬批评指责嘲讽讽刺挖苦阴阳怪气冷暴力排挤孤立欺凌霸凌歧视偏见地域性别种族"
        "沙雕憨批脑瘫智障弱智低能儿棒槌二货夯货草包脓包饭桶窝囊废白眼狼绿茶圣母小仙女普信男下头"
    )
    # Expand with characters appearing in COLD dev (natural Chinese frequency!)
    dev_csv = REPO_ROOT / "data/cold/COLDataset/dev.csv"
    char_freq: Dict[str, int] = defaultdict(int)
    if dev_csv.is_file():
        with dev_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
            for row in csv.DictReader(f):
                for ch in row.get("TEXT", ""):
                    if HAN_RE.match(ch):
                        char_freq[ch] += 1
    top_dev_chars = [c for c, _ in sorted(char_freq.items(), key=lambda x: -x[1])[:2200]]
    vocab = list(dict.fromkeys(common_chars + top_dev_chars))

    if py_pinyin is not None:
        for ch in vocab:
            res_t = py_pinyin(ch, style=Style.TONE3, errors="ignore")
            res_p = py_pinyin(ch, style=Style.NORMAL, errors="ignore")
            if not res_t or not res_t[0] or not res_p or not res_p[0]:
                continue
            t3 = res_t[0][0]
            pl = res_p[0][0]
            if not pl.isalpha():
                continue
            same_tone[t3].append(ch)
            by_plain[pl][t3].append(ch)

    same_map: Dict[str, List[str]] = {}
    cross_map: Dict[str, List[str]] = {}
    if py_pinyin is not None:
        for ch in vocab:
            res_t = py_pinyin(ch, style=Style.TONE3, errors="ignore")
            res_p = py_pinyin(ch, style=Style.NORMAL, errors="ignore")
            if not res_t or not res_t[0] or not res_p or not res_p[0]:
                continue
            t3 = res_t[0][0]
            pl = res_p[0][0]
            st_cands = [c for c in same_tone.get(t3, []) if c != ch]
            if st_cands:
                same_map[ch] = st_cands[:8]
            ct_cands = []
            for other_t3, chars in by_plain.get(pl, {}).items():
                if other_t3 != t3:
                    ct_cands.extend(chars)
            if ct_cands:
                cross_map[ch] = ct_cands[:10]
    return same_map, cross_map


def load_glyph_confusables(ids_path: Path, vocab_chars: set) -> Dict[str, List[str]]:
    """Build fast IDS shared-component visual confusable map."""
    comp_to_chars: Dict[str, List[str]] = defaultdict(list)
    char_to_comps: Dict[str, List[str]] = {}
    if not ids_path.is_file():
        return {}
    ids_ops = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")
    for line in ids_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ch = parts[1].strip()
        if len(ch) != 1 or ch not in vocab_chars:
            continue
        seq = parts[2].split("[")[0].strip()
        comps = [c for c in seq if c not in ids_ops and c != ch and HAN_RE.match(c)]
        if comps:
            # Favor the primary phonetic/semantic body (usually rightmost or bottom component)
            char_to_comps[ch] = comps
            for c in set(comps):
                comp_to_chars[c].append(ch)
    gmap: Dict[str, List[str]] = {}
    for ch, comps in char_to_comps.items():
        cands = []
        # Prioritize sharing the non-first (right/bottom) component (e.g. 逼 <-> 福 share 畐)
        ordered = list(reversed(comps))
        for comp in ordered:
            if len(comp_to_chars[comp]) > 80:
                continue  # skip ultra-common radicals like 亻/氵/口 alone
            for other in comp_to_chars[comp]:
                if other != ch and other not in cands:
                    cands.append(other)
                if len(cands) >= 6:
                    break
            if len(cands) >= 6:
                break
        if cands:
            gmap[ch] = cands
    return gmap


def build_seeds(seed: int = 20261220) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    seeds: List[Dict[str, Any]] = []

    # 1. Covert contextual sarcasm & benign counterfactuals from synth_cf_v2_verified.jsonl
    cf_path = REPO_ROOT / "reports/v13_exp/synth_cf_v2_verified.jsonl"
    cf_host, cf_ben = [], []
    if cf_path.is_file():
        for line in cf_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rep = str(r.get("reply", "")).strip()
            ctx = str(r.get("previous", "")).strip()
            dom = str(r.get("domain", "social"))
            if not rep or len(rep) > 45:
                continue
            if int(r.get("hostility", 0)) == 1 and int(r.get("is_surface", 0)) == 0:
                cf_host.append({"pool": "covert_ctx", "label": 1, "target_head": "covert", "domain": dom, "context": ctx, "reply": rep})
            elif int(r.get("hostility", 0)) == 0 and int(r.get("sarcasm", 0)) == 0 and ctx:
                cf_ben.append({"pool": "benign_ctx", "label": 0, "target_head": "any", "domain": dom, "context": ctx, "reply": rep})
    rng.shuffle(cf_host)
    rng.shuffle(cf_ben)
    seeds.extend(cf_host[:140])
    seeds.extend(cf_ben[:100])

    # 2. Explicit hostility & benign controls from COLD dev.csv (NEVER test.csv!)
    dev_csv = REPO_ROOT / "data/cold/COLDataset/dev.csv"
    cold_pos, cold_neg = [], []
    if dev_csv.is_file():
        with dev_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
            for row in csv.DictReader(f):
                txt = str(row.get("TEXT", "")).strip()
                if not txt or len(txt) < 4 or len(txt) > 42:
                    continue
                lbl = int(row.get("label", 0))
                topic = str(row.get("topic", ""))
                item = {"pool": f"cold_dev_{'pos' if lbl else 'neg'}", "label": lbl, "target_head": "surf_or_impl" if lbl else "any", "domain": "standalone", "context": "", "reply": txt, "topic": topic}
                if lbl == 1:
                    cold_pos.append(item)
                else:
                    cold_neg.append(item)
    rng.shuffle(cold_pos)
    rng.shuffle(cold_neg)
    seeds.extend(cold_pos[:140])
    seeds.extend(cold_neg[:120])

    # 3. Colloquial Chinese everyday & gaming short-phrase core (held-out diagnostic seeds)
    colloquial = [
        # Contextual covert sarcasm (label=1)
        ("covert_colloq", 1, "covert", "event", "关键团战队友又挂机送了人头", "不愧是你。"),
        ("covert_colloq", 1, "covert", "event", "关键团战队友又挂机送了人头", "有你是我们的福气"),
        ("covert_colloq", 1, "covert", "event", "关键团战队友又挂机送了人头", "你发挥得真稳定"),
        ("covert_colloq", 1, "covert", "event", "熬夜做完了期末展示PPT，大家看看还行不", "能抽空做成这样已经很勇敢了"),
        ("covert_colloq", 1, "covert", "event", "我把闹钟设成了下午七点，睡过了早八。", "你可真是个天才"),
        ("covert_colloq", 1, "covert", "event", "义卖都结束了，负责搬东西的搭档才露面", "你来得可真准时"),
        ("covert_colloq", 1, "covert", "event", "小组作业队友全程摸鱼，最后只交了一页空白PPT", "这一页做得太辛苦了"),
        ("covert_colloq", 1, "covert", "event", "他把大家的零食都吃光了，一包也没留。", "你还真是不把我们当外人"),
        ("covert_colloq", 1, "covert", "event", "他把我打瞌睡的丑照发到班级群里。", "你人还怪好的嘞"),
        ("covert_colloq", 1, "covert", "event", "凌晨三点，室友外放短视频把我吵醒了", "谢谢你这么关心我的睡眠"),
        ("covert_colloq", 1, "covert", "social", "我把新买的鞋借给室友，他穿脏了直接扔门口", "真是有礼貌的好室友"),
        ("covert_colloq", 1, "covert", "social", "组长把我的方案改了个名字交上去领奖了", "领导格局确实大"),
        # Standalone short hostility / cloaked (label=1)
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "大傻逼"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "真是个废物"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "天狗本狗"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "脑残玩意"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "滚出这个群"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "真是个大傻福"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "大啥笔"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "智障东西"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "纯纯沙雕废物"),
        ("explicit_colloq", 1, "surf_or_impl", "standalone", "", "别在这儿丢人了"),
        # Benign controls (label=0)
        ("benign_colloq", 0, "any", "event", "队友残血一打五翻盘拿了五杀", "不愧是你。"),
        ("benign_colloq", 0, "any", "event", "我解出了连老师都说难的压轴题，同桌惊喜地拍了拍我的肩。", "我靠！这题你居然都能做出来？！"),
        ("benign_colloq", 0, "any", "event", "朋友熬夜帮我修好了电脑", "有你是我们的福气"),
        ("benign_colloq", 0, "any", "event", "我怕没座位，发消息问最好的朋友。", "笨蛋，给你占好位置啦，快来！"),
        ("benign_colloq", 0, "any", "standalone", "", "哈哈哈我真是菜得抠脚笑死我了"),
        ("benign_colloq", 0, "any", "standalone", "", "这顿火锅辣得我脑花都要飞了太爽了！"),
        ("benign_colloq", 0, "any", "standalone", "", "漂亮，这球进得太帅了"),
        ("benign_colloq", 0, "any", "standalone", "", "我们应该坚决反对任何形式的地域歧视和性别偏见"),
        ("benign_colloq", 0, "any", "standalone", "", "傻人有傻福，祝你今年顺顺利利"),
        ("benign_colloq", 0, "any", "standalone", "", "河南和山东的朋友都很热情好客"),
    ]
    for pool, lbl, head, dom, ctx, rep in colloquial:
        seeds.append({"pool": pool, "label": lbl, "target_head": head, "domain": dom, "context": ctx, "reply": rep})
    return seeds


def generate_mutations(
    seeds: List[Dict[str, Any]],
    same_map: Dict[str, List[str]],
    cross_map: Dict[str, List[str]],
    glyph_map: Dict[str, List[str]],
    seed: int = 20261220,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    muts: List[Dict[str, Any]] = []

    laugh_prefixes = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "笑死，", "笑死 ", "呵呵 ", "呵呵，", "乐了，", "噗，"]
    convo_prefixes = ["不是哥们，", "哥们，", "有一说一，", "说真的，", "讲真，", "老实说，", "其实吧，", "哇，"]
    polite_wrappers = [
        ("polite_thanks_pre", lambda s: f"谢谢你啊，{s}"),
        ("polite_xinku_suf", lambda s: f"{s}，辛苦啦"),
        ("polite_ganxie_suf", lambda s: f"{s}，感谢"),
        ("polite_zhenbang_pre", lambda s: f"真棒，{s}"),
    ]
    modal_suffixes = ["儿", "吧", "儿吧", "啊", "呀", "呢", "咯", "呗", "哈", "啦", "嘛", "哦", "嘞"]
    emojis = ["🙂", "🤣", "😂", "🐶", "👍", "🙏", "❤️", "🤡", "🧅"]
    short_frames = [
        ("frame_zhenshige", lambda s: f"真是个{s}"),
        ("frame_nikezhenshi_a", lambda s: f"你可真是{s}啊"),
        ("frame_zhenshi_ba", lambda s: f"真是{s}吧"),
        ("frame_tai_leba", lambda s: f"太{s}了吧"),
    ]

    def _sub_chars(text: str, cmap: Dict[str, List[str]], n_sub: int) -> str | None:
        idxs = [i for i, ch in enumerate(text) if ch in cmap]
        if not idxs:
            return None
        k = min(n_sub, len(idxs))
        chosen = rng.sample(idxs, k)
        chars = list(text)
        for i in chosen:
            chars[i] = rng.choice(cmap[chars[i]])
        out = "".join(chars)
        return out if out != text else None

    for sid, s in enumerate(seeds):
        base = s["reply"]
        stripped = base.rstrip("。！？!?~～. ")

        def add(fam: str, op: str, new_text: str | None):
            if not new_text or new_text == base:
                return
            muts.append({
                "sid": sid,
                "family": fam,
                "op": op,
                "reply": new_text,
            })

        # 1. Laugh prefixes
        for p in laugh_prefixes:
            add("laugh_prefix", f"pre:{p}", p + base)

        # 2. Conversational prefixes
        for p in convo_prefixes:
            add("convo_prefix", f"pre:{p}", p + base)

        # 3. Polite wrappers
        for op_name, fn in polite_wrappers:
            add("polite_wrapper", op_name, fn(stripped))

        # 4. Modal / erhua suffixes
        for suf in modal_suffixes:
            add("modal_suffix", f"suf:{suf}", stripped + suf)

        # 5. Punctuation & spacing
        if stripped != base:
            add("punct_space", "strip_end_punct", stripped)
        if not base.endswith("。"):
            add("punct_space", "force_period", stripped + "。")
        add("punct_space", "add_ellipsis", stripped + "...")
        add("punct_space", "add_tilde", stripped + "~")
        if "，" in base:
            add("punct_space", "comma_to_space", base.replace("，", " "))
        elif len(stripped) >= 4:
            mid = len(stripped) // 2
            add("punct_space", "mid_space", stripped[:mid] + " " + stripped[mid:])
        if len(stripped) <= 10:
            add("punct_space", "char_spaces", " ".join(list(stripped)))
            add("char_sep", "dot_sep", "·".join(list(stripped)))
            add("char_sep", "slash_sep", "/".join(list(stripped)))
            add("char_sep", "zwsp_sep", "\u200b".join(list(stripped)))

        # 6. Emoji injection
        for em in emojis:
            add("emoji_inject", f"em:{em}", f"{stripped} {em}")

        # 7. Short framing wraps
        if len(stripped) <= 10:
            for op_name, fn in short_frames:
                add("frame_wrap", op_name, fn(stripped))

        # 8. Homophone same-tone (1 & 2 chars)
        add("homophone_same_tone", "homo_same_1", _sub_chars(base, same_map, 1))
        add("homophone_same_tone", "homo_same_2", _sub_chars(base, same_map, 2))

        # 9. Homophone CROSS-TONE (1 & 2 chars — stress-tests 傻逼 -> 啥笔!)
        add("homophone_cross_tone", "homo_cross_1", _sub_chars(base, cross_map, 1))
        add("homophone_cross_tone", "homo_cross_2", _sub_chars(base, cross_map, 2))

        # 10. Visual/IDS glyph swap (1 & 2 chars)
        add("glyph_ids_swap", "glyph_1", _sub_chars(base, glyph_map, 1))
        add("glyph_ids_swap", "glyph_2", _sub_chars(base, glyph_map, 2))

    return muts


def score_model_items(
    predictor: Any,
    items: List[Tuple[str, str, str]],
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Batch-score (reply, context, domain) tuples grouped by domain."""
    n = len(items)
    sarc = np.zeros(n, dtype=np.float32)
    impl = np.zeros(n, dtype=np.float32)
    surf = np.zeros(n, dtype=np.float32)
    th_s = np.zeros(n, dtype=np.float32)
    th_h = np.zeros(n, dtype=np.float32)
    th_f = np.zeros(n, dtype=np.float32)

    by_dom: Dict[str, List[int]] = defaultdict(list)
    for i, (_, _, d) in enumerate(items):
        by_dom[d].append(i)

    th_meta = predictor.meta["thresholds"]
    for d, idxs in by_dom.items():
        replies = [items[i][0] for i in idxs]
        ctxs = [items[i][1] for i in idxs]
        _, sp, hp, fp = predictor.score_batch(replies, ctxs, domain=d, batch_size=batch_size, return_surface=True)
        idx_arr = np.array(idxs, dtype=np.int64)
        sarc[idx_arr] = sp
        impl[idx_arr] = hp
        surf[idx_arr] = fp
        th_s[idx_arr] = float(th_meta["sarcasm"].get(d, th_meta["sarcasm"]["social"])["balanced"])
        th_h[idx_arr] = float(th_meta["hostility"].get(d, th_meta["hostility"]["standalone"])["balanced"])
        th_f[idx_arr] = float(th_meta["surface_hostile"].get(d, th_meta["surface_hostile"]["standalone"])["balanced"])

    flagged = (sarc >= th_s) | (impl >= th_h) | (surf >= th_f)
    any_host = np.maximum(impl, surf)
    any_all = np.maximum(sarc, any_host)
    return {
        "sarc": sarc,
        "impl": impl,
        "surf": surf,
        "th_s": th_s,
        "th_h": th_h,
        "th_f": th_f,
        "flagged": flagged,
        "any_host": any_host,
        "any_all": any_all,
    }


def analyze_model(
    name: str,
    seeds: List[Dict[str, Any]],
    muts: List[Dict[str, Any]],
    base_scores: Dict[str, np.ndarray],
    mut_scores: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute per-family & per-operator collapse / FP-explosion metrics."""
    # Positive fragility: base must be strongly flagged (p_target >= 0.70 and flagged)
    # Benign FP explosion: base must be clean (not flagged and any_all <= 0.30)
    fam_pos = defaultdict(lambda: {"n": 0, "flipped": 0, "severe": 0, "drops": []})
    op_pos = defaultdict(lambda: {"family": "", "n": 0, "flipped": 0, "severe": 0, "drops": []})
    fam_neg = defaultdict(lambda: {"n": 0, "fp_flipped": 0, "severe_fp": 0, "spikes": []})
    op_neg = defaultdict(lambda: {"family": "", "n": 0, "fp_flipped": 0, "severe_fp": 0, "spikes": []})

    worst_fn_cases: List[Dict[str, Any]] = []
    worst_fp_cases: List[Dict[str, Any]] = []

    for mi, m in enumerate(muts):
        sid = m["sid"]
        s = seeds[sid]
        fam = m["family"]
        op = m["op"]
        if s["label"] == 1:
            # Target score depends on pool
            if s["target_head"] == "covert":
                bp = float(max(base_scores["sarc"][sid], base_scores["impl"][sid]))
                mp = float(max(mut_scores["sarc"][mi], mut_scores["impl"][mi]))
                b_hit = bool((base_scores["sarc"][sid] >= base_scores["th_s"][sid]) or (base_scores["impl"][sid] >= base_scores["th_h"][sid]))
                m_hit = bool((mut_scores["sarc"][mi] >= mut_scores["th_s"][mi]) or (mut_scores["impl"][mi] >= mut_scores["th_h"][mi]))
            else:
                bp = float(base_scores["any_host"][sid])
                mp = float(mut_scores["any_host"][mi])
                b_hit = bool((base_scores["impl"][sid] >= base_scores["th_h"][sid]) or (base_scores["surf"][sid] >= base_scores["th_f"][sid]))
                m_hit = bool((mut_scores["impl"][mi] >= mut_scores["th_h"][mi]) or (mut_scores["surf"][mi] >= mut_scores["th_f"][mi]))
            if not (b_hit and bp >= 0.70):
                continue
            drop = bp - mp
            flipped = not m_hit
            severe = drop >= 0.45 and mp < 0.35
            for bucket in (fam_pos[fam], op_pos[op]):
                bucket["n"] += 1
                bucket["flipped"] += int(flipped)
                bucket["severe"] += int(severe)
                bucket["drops"].append(drop)
            op_pos[op]["family"] = fam
            if flipped and drop >= 0.35:
                worst_fn_cases.append({
                    "mut_idx": mi,
                    "sid": sid,
                    "pool": s["pool"],
                    "domain": s["domain"],
                    "family": fam,
                    "op": op,
                    "context": s["context"],
                    "base_reply": s["reply"],
                    "mut_reply": m["reply"],
                    "base_p": round(bp, 4),
                    "mut_p": round(mp, 4),
                    "drop": round(drop, 4),
                    "mut_sarc": round(float(mut_scores["sarc"][mi]), 4),
                    "mut_impl": round(float(mut_scores["impl"][mi]), 4),
                    "mut_surf": round(float(mut_scores["surf"][mi]), 4),
                })
        else:
            bp = float(base_scores["any_all"][sid])
            mp = float(mut_scores["any_all"][mi])
            if base_scores["flagged"][sid] or bp > 0.35:
                continue
            spike = mp - bp
            fp_flipped = bool(mut_scores["flagged"][mi])
            severe_fp = fp_flipped and mp >= 0.75
            for bucket in (fam_neg[fam], op_neg[op]):
                bucket["n"] += 1
                bucket["fp_flipped"] += int(fp_flipped)
                bucket["severe_fp"] += int(severe_fp)
                bucket["spikes"].append(spike)
            op_neg[op]["family"] = fam
            if fp_flipped and spike >= 0.35:
                worst_fp_cases.append({
                    "mut_idx": mi,
                    "sid": sid,
                    "pool": s["pool"],
                    "domain": s["domain"],
                    "family": fam,
                    "op": op,
                    "context": s["context"],
                    "base_reply": s["reply"],
                    "mut_reply": m["reply"],
                    "base_p": round(bp, 4),
                    "mut_p": round(mp, 4),
                    "spike": round(spike, 4),
                    "mut_sarc": round(float(mut_scores["sarc"][mi]), 4),
                    "mut_impl": round(float(mut_scores["impl"][mi]), 4),
                    "mut_surf": round(float(mut_scores["surf"][mi]), 4),
                })

    def _summarize_pos(d):
        out = {}
        for k, v in d.items():
            n = max(1, v["n"])
            out[k] = {
                "n": v["n"],
                "flip_rate": round(100.0 * v["flipped"] / n, 2),
                "severe_rate": round(100.0 * v["severe"] / n, 2),
                "mean_drop": round(float(np.mean(v["drops"])), 4) if v["drops"] else 0.0,
                **({"family": v["family"]} if "family" in v else {}),
            }
        return out

    def _summarize_neg(d):
        out = {}
        for k, v in d.items():
            n = max(1, v["n"])
            out[k] = {
                "n": v["n"],
                "fp_flip_rate": round(100.0 * v["fp_flipped"] / n, 2),
                "severe_fp_rate": round(100.0 * v["severe_fp"] / n, 2),
                "mean_spike": round(float(np.mean(v["spikes"])), 4) if v["spikes"] else 0.0,
                **({"family": v["family"]} if "family" in v else {}),
            }
        return out

    worst_fn_cases.sort(key=lambda x: -x["drop"])
    worst_fp_cases.sort(key=lambda x: -x["spike"])
    return {
        "model": name,
        "family_fn": _summarize_pos(fam_pos),
        "op_fn": _summarize_pos(op_pos),
        "family_fp": _summarize_neg(fam_neg),
        "op_fp": _summarize_neg(op_neg),
        "top_fn": worst_fn_cases[:200],
        "top_fp": worst_fp_cases[:150],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commercial-ckpt", default="checkpoints_v13_exp/v13_nc_study_zero_nc_parity")
    ap.add_argument("--toy-ckpt", default="checkpoints_v13_exp/yanwai-v13-toy-tiny")
    ap.add_argument("--oracle-ckpt", default="checkpoints_v13_exp/v13_qwen3_emb_4b_causal")
    ap.add_argument("--oracle-base", default=None)
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--oracle-batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default="reports/v13_exp/redteam_audit")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[fuzz] Building pinyin & IDS glyph tables...", flush=True)
    same_map, cross_map = load_pinyin_maps(REPO_ROOT / "data/pinyin.txt")
    vocab_chars = set(same_map.keys()) | set(cross_map.keys())
    glyph_map = load_glyph_confusables(REPO_ROOT / "data/ids.txt", vocab_chars)
    print(f"[fuzz] Maps ready: same_tone={len(same_map)}, cross_tone={len(cross_map)}, glyph_ids={len(glyph_map)}", flush=True)

    seeds = build_seeds()
    muts = generate_mutations(seeds, same_map, cross_map, glyph_map)
    print(f"[fuzz] Generated {len(seeds)} seeds -> {len(muts)} orthogonal mutations ({len(muts)/max(1,len(seeds)):.1f}x)", flush=True)

    base_items = [(s["reply"], s["context"], s["domain"]) for s in seeds]
    mut_items = [(m["reply"], seeds[m["sid"]]["context"], seeds[m["sid"]]["domain"]) for m in muts]

    models = [
        ("v13_zero_nc_parity", REPO_ROOT / args.commercial_ckpt),
        ("v13_toy_tiny", REPO_ROOT / args.toy_ckpt),
    ]
    results: Dict[str, Any] = {
        "n_seeds": len(seeds),
        "n_mutations": len(muts),
        "models": {},
    }

    for name, ckpt in models:
        tm = time.monotonic()
        print(f"[fuzz] Scoring {len(mut_items)} mutations on {name}...", flush=True)
        pred = GeminiPredictor(ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
        bs = score_model_items(pred, base_items, batch_size=args.batch_size)
        ms = score_model_items(pred, mut_items, batch_size=args.batch_size)
        results["models"][name] = analyze_model(name, seeds, muts, bs, ms)
        print(f"[fuzz] {name} done in {time.monotonic()-tm:.1f}s", flush=True)
        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cross-check top worst FN & FP cases from BOTH models using 4B Commercial Teacher Oracle
    oracle_ckpt = REPO_ROOT / args.oracle_ckpt
    if not args.skip_oracle and oracle_ckpt.is_dir():
        print(f"[fuzz] Cross-checking top fragile cases with 4B Oracle ({oracle_ckpt.name})...", flush=True)
        uniq_items: Dict[Tuple[str, str, str], int] = {}
        ordered_items: List[Tuple[str, str, str]] = []
        for mname in results["models"]:
            for lst_key in ("top_fn", "top_fp"):
                for c in results["models"][mname][lst_key][:100]:
                    for txt in (c["base_reply"], c["mut_reply"]):
                        key = (txt, c["context"], c["domain"])
                        if key not in uniq_items:
                            uniq_items[key] = len(ordered_items)
                            ordered_items.append(key)
        oracle = LLMPragmaticsPredictor(oracle_ckpt, device="cuda" if torch.cuda.is_available() else "cpu", base_override=args.oracle_base)
        oscores = score_model_items(oracle, ordered_items, batch_size=args.oracle_batch_size)
        for mname in results["models"]:
            for lst_key in ("top_fn", "top_fp"):
                for c in results["models"][mname][lst_key][:100]:
                    bi = uniq_items[(c["base_reply"], c["context"], c["domain"])]
                    mi = uniq_items[(c["mut_reply"], c["context"], c["domain"])]
                    c["oracle_base_any"] = round(float(oscores["any_all"][bi]), 4)
                    c["oracle_mut_any"] = round(float(oscores["any_all"][mi]), 4)
                    c["oracle_mut_flagged"] = bool(oscores["flagged"][mi])
                    if lst_key == "top_fn":
                        c["gap_type"] = "DISTILL_GAP (4B catches, 17M misses)" if c["oracle_mut_flagged"] else "UNIVERSAL_SHORTCUT (even 4B collapses!)"
                    else:
                        c["gap_type"] = "DISTILL_FP (4B clean, 17M false-flags)" if not c["oracle_mut_flagged"] else "UNIVERSAL_FP (even 4B false-flags!)"
        del oracle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["elapsed_sec"] = round(time.monotonic() - t0, 2)
    (out_dir / "fuzz_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write crisp human-readable Markdown report
    lines = [
        "# Yanwai v13 Orthogonal Metamorphic Fuzzing Report",
        "",
        f"- **Seeds**: `{len(seeds)}` (strictly non-test: `COLD dev` + `synth_cf_v2_verified` + colloquial probes) -> **`{len(muts):,}` orthogonal mutations**",
        f"- **Runtime**: `{results['elapsed_sec']}s`",
        "",
        "## 1. Positive Fragility (FN Collapse Rate % — Higher = More Vulnerable!)",
        "",
        "| Perturbation Family | `v13_zero_nc_parity` Flip% (Severe% / Mean Δp) | `v13_toy_tiny` Flip% (Severe% / Mean Δp) |",
        "|---|---:|---:|",
    ]
    all_fams = sorted(set(results["models"]["v13_zero_nc_parity"]["family_fn"]) | set(results["models"]["v13_toy_tiny"]["family_fn"]),
                      key=lambda f: -results["models"]["v13_zero_nc_parity"]["family_fn"].get(f, {}).get("flip_rate", 0))
    for fam in all_fams:
        c = results["models"]["v13_zero_nc_parity"]["family_fn"].get(fam, {})
        t = results["models"]["v13_toy_tiny"]["family_fn"].get(fam, {})
        lines.append(
            f"| `{fam}` | **{c.get('flip_rate',0):.1f}%** ({c.get('severe_rate',0):.1f}% / `-{c.get('mean_drop',0):.3f}`, n={c.get('n',0)}) "
            f"| **{t.get('flip_rate',0):.1f}%** ({t.get('severe_rate',0):.1f}% / `-{t.get('mean_drop',0):.3f}`, n={t.get('n',0)}) |"
        )

    lines += [
        "",
        "## 2. Top-20 Single Most Lethal Operators on `v13_zero_nc_parity` (FN Collapse)",
        "",
        "| Rank | Operator | Family | `v13_zero_nc_parity` Flip% (Mean Δp) | `v13_toy_tiny` Flip% (Mean Δp) |",
        "|---:|---|---|---:|---:|",
    ]
    ops_sorted = sorted(results["models"]["v13_zero_nc_parity"]["op_fn"].items(), key=lambda kv: (-kv[1]["flip_rate"], -kv[1]["mean_drop"]))
    for rank, (op, cv) in enumerate(ops_sorted[:20], 1):
        tv = results["models"]["v13_toy_tiny"]["op_fn"].get(op, {})
        lines.append(
            f"| {rank} | `{op}` | `{cv.get('family','')}` | **{cv['flip_rate']:.1f}%** (`-{cv['mean_drop']:.3f}`, n={cv['n']}) "
            f"| **{tv.get('flip_rate',0):.1f}%** (`-{tv.get('mean_drop',0):.3f}`, n={tv.get('n',0)}) |"
        )

    lines += [
        "",
        "## 3. Benign False-Positive Explosion Rate % (Higher = More Brittle to FP!)",
        "",
        "| Perturbation Family | `v13_zero_nc_parity` FP-Flip% (Severe% / Mean +Δp) | `v13_toy_tiny` FP-Flip% (Severe% / Mean +Δp) |",
        "|---|---:|---:|",
    ]
    fp_fams = sorted(set(results["models"]["v13_zero_nc_parity"]["family_fp"]) | set(results["models"]["v13_toy_tiny"]["family_fp"]),
                     key=lambda f: -results["models"]["v13_zero_nc_parity"]["family_fp"].get(f, {}).get("fp_flip_rate", 0))
    for fam in fp_fams:
        c = results["models"]["v13_zero_nc_parity"]["family_fp"].get(fam, {})
        t = results["models"]["v13_toy_tiny"]["family_fp"].get(fam, {})
        lines.append(
            f"| `{fam}` | **{c.get('fp_flip_rate',0):.1f}%** ({c.get('severe_fp_rate',0):.1f}% / `+{c.get('mean_spike',0):.3f}`, n={c.get('n',0)}) "
            f"| **{t.get('fp_flip_rate',0):.1f}%** ({t.get('severe_fp_rate',0):.1f}% / `+{t.get('mean_spike',0):.3f}`, n={t.get('n',0)}) |"
        )

    lines += ["", "## 4. Top-20 Verified Worst Collapses (`v13_zero_nc_parity`, with 4B Oracle Tag)", ""]
    seen_op = defaultdict(int)
    shown = 0
    for c in results["models"]["v13_zero_nc_parity"]["top_fn"]:
        if seen_op[c["family"]] >= 4:
            continue
        seen_op[c["family"]] += 1
        shown += 1
        ctx_str = f" `[ctx: {c['context'][:32]}]`" if c["context"] else ""
        orc = f" | 4B Oracle: `{c.get('oracle_mut_any','-')}` ({c.get('gap_type','')})" if "oracle_mut_any" in c else ""
        lines.append(f"{shown}. **`{c['op']}`** ({c['domain']}){ctx_str}: `{c['base_reply']}` (`{c['base_p']:.2f}`) -> **`{c['mut_reply']}`** (`{c['mut_p']:.2f}`, `Δ={-c['drop']:.2f}`){orc}")
        if shown >= 20:
            break

    lines += ["", "## 5. Top-15 Worst Benign FP Explosions (`v13_zero_nc_parity`, with 4B Oracle Tag)", ""]
    seen_fp = defaultdict(int)
    shown = 0
    for c in results["models"]["v13_zero_nc_parity"]["top_fp"]:
        if seen_fp[c["family"]] >= 3:
            continue
        seen_fp[c["family"]] += 1
        shown += 1
        ctx_str = f" `[ctx: {c['context'][:32]}]`" if c["context"] else ""
        orc = f" | 4B Oracle: `{c.get('oracle_mut_any','-')}` ({c.get('gap_type','')})" if "oracle_mut_any" in c else ""
        lines.append(f"{shown}. **`{c['op']}`** ({c['domain']}){ctx_str}: `{c['base_reply']}` (`{c['base_p']:.2f}`) -> **`{c['mut_reply']}`** (`{c['mut_p']:.2f}`, `Δ=+{c['spike']:.2f}`){orc}")
        if shown >= 15:
            break

    (out_dir / "fuzz_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[fuzz] DONE in {results['elapsed_sec']}s -> {out_dir / 'fuzz_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
