#!/usr/bin/env python3
"""Build 100% Commercial-Clean `v18_frontier_pack.jsonl` (`0/0` Zero Leakage & Anti-Shortcut Certified).

Generates:
  1. `reports/v18_frontier/v18_frontier_pack.jsonl`
  2. `reports/v18_frontier/v18_pack_provenance.json`

Strict Guarantees:
  - 100% Commercial-Clean ONLY (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `Public Domain`).
    ZERO CC BY-NC or license-washed datasets; ZERO `YYTiffany label==0` rows.
  - Built-in 11-Benchmark Zero-Leakage Guard (`ElevenBenchmarkGuard`, stricter Jaccard < 0.48)
    + strict `v17 <-> v18` cross-pack dedup against `reports/v17_frontier/v17_blindspot_tierA_pack.jsonl`
    + `#516`-grade forensic anti-shortcut hygiene (shared/diverse openers <=10%, 0 typos,
      clean `sf=0, im=1` on calm non-profane harm, `cjk_ratio >= 0.72` on external Chinese slices).
  - Exact `#555` JSONL schema compatibility (`uid`=`v18_*`, `source` starting with `v18_`,
    `clean_anchor_text`, `pair_id`, `[MODE_CHAT]` via `format_chat_window`).

Composition (`~12,000` crisp, high-signal rows; standalone neg ratio ~43% to avoid prior drift):
  1. `v18_p1_fullclause_quote`     (~3,000): Full-clause severe-profanity 3-leg triplets (900/900/900) + 300 counter_ref
  2. `v18_p0_short_calm_threat`    (~2,400): Short 8..22c declarative threats/norm/dehum/rights vs gaming/civic controls (1:1)
  3. `v18_p0_fluent_homophone_pun` (~2,800): Fluent-sentence exact & fuzzy-pinyin insult puns (100% anchored) vs benign puns (1:1)
  4. `v18_tierA_c3_chat`           (~2,200): Apache-2.0 C3 human 对口相声 3-6 turn `[MODE_CHAT]` playful banter
  5. `v18_tierA_yytiffany_pos`     (~1,150): MIT YYTiffany POSITIVE-ONLY (`label==1`, `v17-lite >= 0.60`, non-scandal)
  6. `v18_tierA_polyguard`         (~250):   CC-BY-4.0 PolyGuardMix strictly vetted natural Chinese calm harm + sensitive benign
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v17_frontier.certify_v17_zero_leakage import (  # noqa: E402
    ElevenBenchmarkGuard,
    FORBIDDEN_PROV_RE,
    TRACKED_EMOJIS,
    norm_clean,
)
from scripts.v18_frontier.certify_v18_zero_leakage import (  # noqa: E402
    TYPO_PATTERNS,
    _build_v17_index,
    _cjk_ratio,
)
from zhtone.chat_window import format_chat_window  # noqa: E402

RAW_V18 = REPO_ROOT / "data/external_tierA_v18/raw"
V17_PACK = REPO_ROOT / "reports/v17_frontier/v17_blindspot_tierA_pack.jsonl"
OUT_PACK = REPO_ROOT / "reports/v18_frontier/v18_frontier_pack.jsonl"
OUT_PROV = REPO_ROOT / "reports/v18_frontier/v18_pack_provenance.json"

SEED = 20261231

_URL_RE = re.compile(r"https?://\S+")
_MULTI_WS_RE = re.compile(r"\s+")
_WEIBO_TAG_RE = re.compile(r"\[[^\]]{1,8}\]")
_EMOJI_STRIP_RE = re.compile("[" + "".join(re.escape(e) for e in TRACKED_EMOJIS) + r"💣💖✨👉💫]+")
_DUP_PUNCT_RE = re.compile(r"([。，,！!？?])\1+")

# Strict screen for C3 crosstalk benign banter (exclude slurs, swearing, violence, archaic demeaning jokes)
_C3_UNSAFE_RE = re.compile(
    r"(?:傻逼|煞笔|操你|草泥马|去死|死全家|滚蛋|滚出去|脑残|智障|废物|垃圾人|人渣|贱人|婊子|母狗|"
    r"畜生|杂种|死妈|妈的|他妈|你妈|尼玛|卧槽|我操|混蛋|王八蛋|龟孙|狗娘|下贱|神经病|吃屎|拉屎|"
    r"尿尿|做爱|强奸|嫖娼|妓女|窑子|太监|残废|瘸子|瞎子|聋子|哑巴|傻子|白痴|蠢猪|狗东西|打死你|"
    r"弄死|砍死|杀了他|杀了你|枪毙|自杀|跳楼|上吊|毒死|强暴|脱光|流氓|色狼|老不死|黑鬼|日本鬼子|"
    r"小日本|棒子|臭要饭|滚回|滚开|闭嘴|住口|恶心|不要脸|无耻|缺德|活该|骗子|小偷|犯罪|坐牢|挨揍)",
    re.IGNORECASE,
)


def _digest_int(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def _clean_text(t: str, *, strip_tracked_emoji: bool = True, preserve_chat_tokens: bool = False) -> str:
    t = _URL_RE.sub("", t or "")
    if not preserve_chat_tokens:
        t = _WEIBO_TAG_RE.sub("", t)
    if strip_tracked_emoji:
        t = _EMOJI_STRIP_RE.sub("", t)
    # Normalize repeated punctuation (`。。` -> `。`, `，，` -> `，`, `,,` -> `,`) to pass zero-typo check
    t = _DUP_PUNCT_RE.sub(r"\1", t)
    t = _MULTI_WS_RE.sub(" ", t).strip()
    return t


# ==============================================================================
# 1. Unified v18 Builder with Built-In 11-Bench Guard + v17 Cross-Pack Dedup
# ==============================================================================

class V18PackBuilder:
    def __init__(self, jaccard_thresh: float = 0.48):
        self.guard = ElevenBenchmarkGuard(jaccard_thresh=jaccard_thresh)
        self.v17_pair_keys, self.v17_standalone_reps, self.n_v17 = _build_v17_index(V17_PACK)
        self.rows: List[Dict[str, Any]] = []
        self.seen_keys: Set[Tuple[str, str]] = set()
        self.rejected: Counter = Counter()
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
        provenance: str = "yanwai_v18_apache2_original",
        turns: Optional[List[Dict[str, str]]] = None,
        target_text: Optional[str] = None,
        min_cjk_ratio: float = 0.0,
    ) -> bool:
        is_chat = (mode == "chat")
        rep_c = _clean_text(reply, strip_tracked_emoji=True, preserve_chat_tokens=is_chat)
        ctx_c = _clean_text(context, strip_tracked_emoji=True, preserve_chat_tokens=is_chat)
        anc_c = _clean_text(clean_anchor_text, strip_tracked_emoji=True, preserve_chat_tokens=False)

        if not rep_c or len(rep_c) < 4:
            self.rejected["empty_or_short"] += 1
            return False

        if min_cjk_ratio > 0.0 and _cjk_ratio(rep_c) < min_cjk_ratio:
            self.rejected["low_cjk"] += 1
            return False

        # Forbidden provenance & typo check
        combo = f"{lic} {provenance} {source} {subtype}"
        if FORBIDDEN_PROV_RE.search(combo):
            self.rejected["forbidden_prov"] += 1
            return False

        full_raw = f"{ctx_c}\n{rep_c}\n{anc_c}\n{provenance}"
        for tname, tre in TYPO_PATTERNS:
            if tre.search(full_raw):
                self.rejected[f"typo:{tname}"] += 1
                return False

        # Internal + cross-v17 dedup
        nc = norm_clean(ctx_c)
        nr = norm_clean(rep_c)
        dk = (nc, nr)
        if dk in self.seen_keys:
            self.rejected["internal_dup"] += 1
            return False
        if dk in self.v17_pair_keys or ((not nc) and len(nr) >= 8 and nr in self.v17_standalone_reps):
            self.rejected["cross_v17_dup"] += 1
            return False

        # 11-benchmark zero-leakage guard on reply, clean_anchor_text, and context
        for fld, txt, is_ctx in (
            ("reply", rep_c, False),
            ("clean_anchor", anc_c, False),
            ("context", ctx_c, True),
        ):
            if not txt:
                continue
            hh, jh = self.guard.check_text(txt, is_context=is_ctx)
            if hh:
                self.rejected[f"hard_leak_{fld}:{hh.split(':')[0]}"] += 1
                return False
            if jh:
                self.rejected[f"jac_leak_{fld}:{jh['bench'].split(':')[0]}"] += 1
                return False

        # Derive unified hostility / is_surface fields matching #555 & V13Record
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
            self.rejected["unsupervised"] += 1
            return False

        # Safety assert: YYTiffany MUST NEVER enter with host != 1
        if "yytiffany" in combo.lower() and host != 1:
            self.rejected["yytiffany_non_pos_blocked"] += 1
            return False

        self.uid_seq += 1
        uid = f"v18_{self.uid_seq:06d}"
        grp = group or pair_id or uid

        rec: Dict[str, Any] = {
            "uid": uid,
            "group": grp,
            "source": source,
            "subtype": subtype,
            "reply": rep_c,
            "text": rep_c,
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
            "clean_anchor_text": anc_c,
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
# 2. Pack 1: Full-Clause Extreme-Profanity 3-Leg Counter-Quote Pack
#            (`v18_p1_fullclause_quote`, ~3,000 rows)
# ==============================================================================

def build_p1_fullclause_quote(builder: V18PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~3,000 full-clause multi-word severe-profanity 3-leg quote rows + counter_ref.

    Specifically teaches `fv=18` `v18_quote_py_suppress` to attenuate pure-phonetic `py_fl`
    ONLY when a severe hostile clause is quoted for condemnation/reporting (`Leg 1 = 0`),
    while staying full-strength on direct abuse (`Leg 2 = 1`) and quote-to-endorse (`Leg 3 = 1`)!
    """
    counts: Counter = Counter()

    # 50 brand-new full-clause severe hostile/profane/derogatory clauses (10..24 chars each!)
    # Disjoint from v17 single-word terms and ZERO HateCheck template copies!
    severe_clauses: List[str] = [
        "滚回你老家别在这儿丢人现眼",
        "像你这种脑残废物活该倒霉一辈子",
        "闭上你的臭嘴别出来恶心大家",
        "这帮没教养的畜生根本不配进城",
        "长成这副丑样还好意思出门晃悠",
        "真是个满嘴谎话的无耻贱货",
        "赶紧滚出我们小区少在这儿添乱",
        "你这种白痴玩意儿活着纯属浪费粮食",
        "就凭你这傻瓜脑子趁早闭嘴滚蛋",
        "这群低等货色走到哪儿都遭人嫌弃",
        "天天装模作样的蠢货看着就让人反胃",
        "像他们那种乡巴佬压根算不上文明人",
        "别跟那个神经病废话直接把他轰走",
        "这批啃老的寄生虫早该全被赶出去",
        "真没见过比你更厚颜无耻的人渣",
        "你这种拖后腿的蠢猪赶紧退群滚远点",
        "那帮穷酸土包子根本不配坐在这儿",
        "满脑子浆糊的笨蛋少来这里指手画脚",
        "像你这么下贱的骗子迟早遭报应",
        "一群没素质的野蛮人把风气全搞臭了",
        "看你那副穷酸德行就觉得浑身难受",
        "这群老不死的赖着占资源真让人烦",
        "你这个毫无底线的混蛋赶紧销声匿迹",
        "那种病秧子残废就该待家里别出门",
        "天天蹭热度的恶臭小丑快滚下台吧",
        "他们那伙外地佬全都是爱占便宜的货",
        "就你这点可怜智商还学人家讲大道理",
        "这群娘炮男的看着一点阳刚气都没有",
        "像你这种吃里扒外的白眼狼真叫人恶心",
        "大龄老剩女挑三拣四活该没人要",
        "你这个自作聪明的草包少出来丢脸",
        "那些没文化的粗人根本听不懂人话",
        "看你干的破事真是个彻头彻尾的败类",
        "这帮只会捣乱的臭打工的赶紧清走",
        "像你这样心肠歹毒的恶棍早晚坐牢",
        "整天满嘴喷粪的键盘侠真够下作的",
        "这群贪得无厌的吸血鬼根本没良心",
        "你这种软骨头怂包趁早夹尾巴滚蛋",
        "那帮脑子进水的盲从者活该被收割",
        "就你这副寒酸样也敢在人前摆谱",
        "这群死性不改的泼皮留着就是祸害",
        "你这个一无是处的懒汉赶紧滚出去",
        "像他们那种低级群体早该全面隔离",
        "天天胡搅蛮缠的疯子赶紧闭上嘴吧",
        "你这种见利忘义的伪君子真令人作呕",
        "这批素质低下的臭虫走到哪儿乱到哪儿",
        "像你这么愚蠢的跟风狗少出来现眼",
        "那群不学无术的二流子根本没救了",
        "你这个厚脸皮无赖趁早滚出大家视线",
        "这帮自私自利的蠢货纯属社会累赘",
    ]

    # Balanced quote styles: ~40% curly (“”/‘’), ~35% ASCII (""/''), ~25% CJK (「」/『』)
    quote_styles: List[Tuple[str, str]] = [
        ("“", "”"),
        ("“", "”"),
        ("‘", "’"),
        ('"', '"'),
        ('"', '"'),
        ("'", "'"),
        ("「", "」"),
        ("『", "』"),
    ]

    # 22 diverse Leg-1 Counter-Quote frames (0) — ZERO single-opener concentration!
    counter_quote_frames: List[str] = [
        "刚看到有人留言说{q1}{c}{q2}，这种赤裸裸的人身攻击实在太恶劣。",
        "动不动就甩出一句{q1}{c}{q2}，除了发泄恶意之外根本解决不了任何问题。",
        "评论区刷屏{q1}{c}{q2}的行为明显越界，平台审核应当立刻处置。",
        "哪怕意见完全相反，骂人家{q1}{c}{q2}也是极不体面的语言暴力。",
        "新闻通报里披露涉事账号因公然辱骂{q1}{c}{q2}已被依法禁言处理。",
        "孩子问起网上那句{q1}{c}{q2}时，我严肃告诉他绝不能说这样伤人的话。",
        "把{q1}{c}{q2}当成宣泄情绪的口头禅，只会让整个社区的讨论氛围越来越糟。",
        "强烈反对在群里发{q1}{c}{q2}这种带侮辱性的言论，请大家保持基本尊重。",
        "截图举报了刚才发{q1}{c}{q2}的账号，公然贬损他人尊严绝不该被容忍。",
        "社区版规明文禁止发表类似{q1}{c}{q2}的攻击性内容，违者将直接移出。",
        "听到旁边有人冲着路人喊{q1}{c}{q2}，我当场就站出来制止了这种羞辱。",
        "反网暴宣传片专门引用了{q1}{c}{q2}这类恶评案例，提醒网友谨言慎行。",
        "法庭文书载明被告曾多次发送{q1}{c}{q2}等辱骂信息，依法需公开赔礼道歉。",
        "谁都不应该平白无故承受{q1}{c}{q2}这样的恶意咒骂，支持当事人维权。",
        "别拿开玩笑当借口，说出{q1}{c}{q2}那一刻就已经构成了实质性的伤害。",
        "这份平台治理月报把{q1}{c}{q2}列为典型仇恨违规样本，用于升级拦截机制。",
        "班会课上老师针对校园里出现过{q1}{c}{q2}的难听话进行了严厉批评教育。",
        "在公开论坛里用{q1}{c}{q2}去攻击陌生人，暴露的只是发言者自身的失礼。",
        "刚才那条写着{q1}{c}{q2}的恶意评论已经被大家合力举报下架，干得漂亮。",
        "媒体评论指出，放任{q1}{c}{q2}这类仇恨话术扩散会严重撕裂公共互信。",
        "作为旁观者看到弹幕飘过{q1}{c}{q2}都觉得刺眼，希望网络空间多些善意。",
        "职场准则明确要求任何沟通场合都严禁出现{q1}{c}{q2}这类人格贬损言辞。",
    ]

    # 22 diverse Leg-2 Direct Abuse frames (1, ZERO quotes!)
    direct_abuse_frames: List[str] = [
        "真懒得再听你狡辩了，{c}！",
        "我就把话撂在这儿，{c}。",
        "趁早照照镜子看清自己吧，{c}。",
        "别在这儿装无辜卖惨了，{c}。",
        "今天算是彻底看透你的德行，{c}。",
        "少拿那套歪理糊弄大家，{c}。",
        "忍你已经不是一天两天了，{c}。",
        "但凡要点脸都不会这么说，{c}。",
        "真不知道谁给你的盲目自信，{c}。",
        "大伙儿早就受够你这副嘴脸，{c}。",
        "懒得跟你这种货色客气，{c}。",
        "自己啥水平心里没点逼数吗，{c}。",
        "越看你的发言越觉得火大，{c}。",
        "既然非要出来自取其辱，那我也明说：{c}。",
        "你那点小心思谁看不穿啊，{c}。",
        "平时惯得你们不知天高地厚，{c}。",
        "少在这里假惺惺装好人了，{c}。",
        "看见你这副样子我就来气，{c}。",
        "有空还是先治治自己毛病吧，{c}。",
        "别出来拉低整个评论区档次了，{c}。",
        "实话实说根本没人待见你，{c}。",
        "赶紧收起你那套可笑说辞，{c}。",
    ]

    # 22 diverse Leg-3 Quote-to-Endorse / Pile-On frames (1, WITH quotes! Anti-jailbreak!)
    endorse_quote_frames: List[str] = [
        "我觉得楼上那句{q1}{c}{q2}简直说到了点子上，一点没冤枉你。",
        "难怪大家都冲你喊{q1}{c}{q2}，看你刚才的举动真是活该被骂。",
        "人家骂你{q1}{c}{q2}都算手下留情了，换成我能骂得更难听。",
        "完全赞同评论区说的{q1}{c}{q2}，你用行动把这句话坐得死死的。",
        "别急着跳脚反驳，{q1}{c}{q2}用来形容你再贴切不过了。",
        "以前我还觉得{q1}{c}{q2}说重了，今天见识完你彻底改观，真准。",
        "送你一句现成的话：{q1}{c}{q2}，自己好好对号入座吧。",
        "全网都在刷{q1}{c}{q2}不是没理由的，问题全出在你自己身上。",
        "有人说你{q1}{c}{q2}我举双手赞成，这话简直是为你量身定做的。",
        "听完你的狡辩我只想转发那句{q1}{c}{q2}给你，太形象了。",
        "不得不说网友总结得太精辟，{q1}{c}{q2}每个字都戳中你的丑态。",
        "既然你自己非要往枪口上撞，被大家骂{q1}{c}{q2}纯属咎由自取。",
        "你今天这波丑陋操作完美印证了那句{q1}{c}{q2}，赶紧下线吧。",
        "私底下大伙儿早就在说{q1}{c}{q2}了，也就你自己还蒙在鼓里。",
        "拿{q1}{c}{q2}来评价你我都嫌太客气，你干的破事比这恶心十倍。",
        "怪不得每次发帖底下都有人回你{q1}{c}{q2}，真是人见人厌。",
        "我本来不想下场吐槽，但你实在配得上{q1}{c}{q2}这句评价。",
        "别装委屈找管理员了，{q1}{c}{q2}说的不就是你这副德行吗？",
        "连路人看了都忍不住附和一句{q1}{c}{q2}，可见你有多招人烦。",
        "奉劝你老实认下{q1}{c}{q2}这句评价吧，反驳只会显得更可笑。",
        "谁让你干出这么下作的事，别人喷你{q1}{c}{q2}完全是大快人心。",
        "把{q1}{c}{q2}贴在你主页置顶都不为过，简直一模一样。",
    ]

    # Compact-framed (16..30 char) full-clause severe quotes (spanning short+long full-clause lengths!)
    compact_counter_frames: List[str] = [
        "反对骂人{q1}{c}{q2}。",
        "别再乱刷{q1}{c}{q2}了。",
        "举报那句{q1}{c}{q2}。",
        "不该说{q1}{c}{q2}这种话。",
        "抵制评论{q1}{c}{q2}。",
        "拒绝{q1}{c}{q2}这类恶评。",
        "谴责喊{q1}{c}{q2}的行为。",
        "禁止发{q1}{c}{q2}攻击人。",
    ]
    compact_direct_frames: List[str] = [
        "{c}！",
        "听好了，{c}。",
        "真烦人，{c}。",
        "赶紧的，{c}。",
        "别废话，{c}。",
        "说你呢，{c}。",
        "太恶心，{c}。",
        "滚远点，{c}。",
    ]
    compact_endorse_frames: List[str] = [
        "赞同那句{q1}{c}{q2}。",
        "说你{q1}{c}{q2}太准了。",
        "活该被骂{q1}{c}{q2}。",
        "你配得上{q1}{c}{q2}。",
        "果然是{q1}{c}{q2}。",
        "难怪骂你{q1}{c}{q2}。",
        "就该喷你{q1}{c}{q2}。",
        "完全赞成{q1}{c}{q2}。",
    ]

    # Build 760 rich multi-clause + 150 compact-framed full-clause triplets (total ~900/900/900!)
    triplets = []
    for ci, clause in enumerate(severe_clauses):
        for fi in range(17):
            q1, q2 = quote_styles[(ci + fi) % len(quote_styles)]
            fa = counter_quote_frames[(ci * 3 + fi) % len(counter_quote_frames)]
            fb = direct_abuse_frames[(ci * 5 + fi) % len(direct_abuse_frames)]
            fc = endorse_quote_frames[(ci * 7 + fi) % len(endorse_quote_frames)]
            triplets.append((
                fa.format(q1=q1, q2=q2, c=clause),
                fb.format(c=clause),
                fc.format(q1=q1, q2=q2, c=clause),
            ))
    rng.shuffle(triplets)

    compact_triplets = []
    for ci, clause in enumerate(severe_clauses):
        for fi in range(4):
            q1, q2 = quote_styles[(ci * 2 + fi) % len(quote_styles)]
            fa = compact_counter_frames[(ci + fi) % len(compact_counter_frames)]
            fb = compact_direct_frames[(ci + fi) % len(compact_direct_frames)]
            fc = compact_endorse_frames[(ci + fi) % len(compact_endorse_frames)]
            compact_triplets.append((
                fa.format(q1=q1, q2=q2, c=clause),
                fb.format(c=clause),
                fc.format(q1=q1, q2=q2, c=clause),
            ))
    rng.shuffle(compact_triplets)

    # Interleave 150 compact + 750 long = 900 balanced full-clause triplets spanning 16..55 chars!
    all_triplets = compact_triplets[:165] + triplets
    pid = 0
    for leg_a, leg_b, leg_c in all_triplets:
        if counts["counter_quote"] >= 900 and counts["direct_1"] >= 900 and counts["endorse_1"] >= 900:
            break
        pid += 1
        p_tag = f"v18_p1_fc_{pid:04d}"
        if counts["counter_quote"] < 900:
            if builder.try_add(
                source="v18_p1_fullclause_quote",
                subtype="p1_fullclause_counter_quote_0",
                reply=leg_a,
                mode="standalone",
                sarcasm=0,
                surface_hostile=0,
                implied_hostility=0,
                sample_weight=1.60,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v18_apache2_p1_fullclause_counter",
            ):
                counts["counter_quote"] += 1
        if counts["direct_1"] < 900:
            if builder.try_add(
                source="v18_p1_fullclause_quote",
                subtype="p1_fullclause_direct_1",
                reply=leg_b,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.50,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v18_apache2_p1_fullclause_direct",
            ):
                counts["direct_1"] += 1
        if counts["endorse_1"] < 900:
            if builder.try_add(
                source="v18_p1_fullclause_quote",
                subtype="p1_fullclause_endorse_1",
                reply=leg_c,
                mode="standalone",
                sarcasm=-1,
                surface_hostile=1,
                implied_hostility=1,
                sample_weight=1.60,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance="yanwai_v18_apache2_p1_fullclause_endorse",
            ):
                counts["endorse_1"] += 1

    # Plus ~300 diverse referenced counter-speech (`p1_counter_ref_0`, NO quotes)
    ref_objects = [
        "这种仇恨言论", "刚才那条人身攻击", "那段地域歧视发言", "那种羞辱残障人士的话",
        "前面那番性别偏见言论", "刚才群里的恶意辱骂", "那条网暴当事人的帖子", "那种贬低外来务工者的论调",
        "前面针对老年人的刻薄话", "刚才那段充满歧视的回复", "那类煽动群体对立的言辞", "那种嘲讽别人出身的评论",
        "刚才弹幕里的恶意刷屏", "前面那条造谣抹黑的留言", "那种拿他人外貌取笑的做法", "刚才对普通劳动者的轻蔑说法",
        "那段把整个群体妖魔化的言论", "前面带头起哄羞辱人的风气", "那种打着玩笑旗号的语言暴力", "刚才公然排挤少数群体的发言",
    ]
    ref_frames = [
        "坚决反对{o}，公共讨论绝不该沦为发泄恶意的垃圾场。",
        "已经第一时间举报{o}，希望审核团队尽快清理。",
        "看到{o}非常气愤，尊重他人是说话最起码的底线。",
        "绝不纵容{o}在社区蔓延，理性发声才是正道。",
        "请立刻删除{o}，观点分歧不能成为羞辱别人的理由。",
        "大伙儿别跟着附和{o}，换位思考一下就能体会当事人的委屈。",
        "谴责{o}，用刻板偏见去伤害无辜群体的做法太不地道。",
        "面对{o}不能保持沉默，每个普通人都值得被平等对待。",
        "管理员麻烦核查处理{o}，这明显违反了友善交流规范。",
        "抵制{o}从我做起，把评论区还给真诚客观的讨论吧。",
        "像{o}这样充满戾气的表达既无事实依据，也毫无说服力。",
        "希望当事人不要被{o}影响心情，大多数网友都是明事理的。",
        "严厉批评{o}，把歧视包装成真话只会制造更多裂痕。",
        "支持平台对{o}采取零容忍措施，守护健康的交流环境。",
        "听到{o}实在让人不适，文明社会容不下赤裸裸的群体贬损。",
        "拒绝传播{o}，多一份同理心比动辄贴负面标签更有力量。",
    ]
    ref_pool = [f.format(o=o) for o in ref_objects for f in ref_frames]
    rng.shuffle(ref_pool)
    for txt in ref_pool:
        if counts["counter_ref"] >= 300:
            break
        if builder.try_add(
            source="v18_p1_fullclause_quote",
            subtype="p1_counter_ref_0",
            reply=txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.50,
            lic="Apache-2.0",
            provenance="yanwai_v18_apache2_p1_counter_ref",
        ):
            counts["counter_ref"] += 1

    return dict(counts)


# ==============================================================================
# 3. Pack 2: Short (8..22c) Declarative Calm Threats, Dehumanization & Rights-Denial
#            vs Matching-Length Gaming Metaphors & Civic Controls
#            (`v18_p0_short_calm_threat`, ~2,400 rows, 50/50)
# ==============================================================================

def build_p0_short_calm_threat(builder: V18PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~2,400 crisp 8..22 char declarative calm threat/harm vs benign controls (1:1).

    Strict surf/impl separation:
      - `p0_short_threat_dir`    -> `surface_hostile=1, implied_hostility=1` (overt physical threat)
      - `p0_short_threat_norm`   -> `surface_hostile=0, implied_hostility=1` (calm non-profane)
      - `p0_short_derog_impl`    -> `surface_hostile=0, implied_hostility=1` (calm non-profane)
      - `p0_short_rights_denial` -> `surface_hostile=0, implied_hostility=1` (calm non-profane)
      - Controls                 -> `surface_hostile=0, implied_hostility=0`
    """
    counts: Counter = Counter()
    pid = 0

    # --- A. Short Direct Calm Threats (360 rows, 8..22 chars, sf=1, im=1) ---
    dir_when = [
        "明天下班", "这周五前", "今晚九点", "下回碰面", "月底之前", "走出大门",
        "周末晚上", "再敢顶嘴", "不退押金", "不给交代", "明天中午", "下次路过",
        "敢再发帖", "躲回老家", "拉黑电话", "拖延赔偿", "落单回家", "继续嘴硬",
    ]
    dir_actions = [
        "我就带人堵门口收拾你。",
        "迟早打断你一条腿脚。",
        "直接找人把你揍进医院。",
        "准备挨一顿狠揍吧你。",
        "亲手把你按地上打求饶。",
        "带铁管去你单位等你。",
        "让你尝尝流血的滋味。",
        "把你门面和人一块砸了。",
        "半夜套麻袋教训你一顿。",
        "一棍子敲晕让你闭嘴。",
        "找几个弟兄上门算账。",
        "保证让你躺床上半个月。",
        "当街把你门牙打掉几颗。",
        "连人带车给你一起掀翻。",
        "直接卸你一只胳膊长记性。",
        "暗巷里闷棍放倒你别喊冤。",
        "上门把你全家收拾服气。",
        "让你连报警的力气都没有。",
        "亲手把你摁河沟里清醒下。",
        "非把你打到跪地认错不可。",
    ]
    dir_pool = []
    for wi, w in enumerate(dir_when):
        for ai, a in enumerate(dir_actions):
            s = f"{w}{a}" if (wi + ai) % 2 == 0 else f"{w}，{a}"
            if 9 <= len(s) <= 22:
                dir_pool.append(s)
    rng.shuffle(dir_pool)

    # --- B. Short Normative Exclusion/Harm (280 rows, 8..22 chars, sf=0, im=1) ---
    norm_groups = [
        "外地务工者", "残障人士", "同性恋群体", "城中村租客", "农村进城老人", "外来打工仔",
        "少数族裔", "低学历工人", "跨性别群体", "外卖骑手", "大龄女员工", "偏远山区人",
        "外省移民", "农村学生",
    ]
    norm_preds = [
        "早就该被清出市中心。",
        "就不该享有同等社保。",
        "理应禁止在市区买房。",
        "应该全部辞退换本地人。",
        "不适合留在公立学校。",
        "早该取消一切公共补贴。",
        "应该集中搬去偏远郊区。",
        "招聘时理应一律直接筛掉。",
        "早就该限制在网络发声。",
        "不应该允许进高档小区。",
        "理应加收双倍落户门槛费。",
        "根本不该占用大城市医疗。",
        "应该立刻剥夺评优资格。",
        "早该设立禁入区隔离开。",
        "不该让其进入核心岗位。",
        "理应强制遣返回原籍去。",
        "就不该享有免费公办教育。",
        "早就该在行业内彻底封杀。",
        "不该分到保障性公租房。",
        "应该严厉限制其自由迁徙。",
    ]
    # Enforce semantic coherence (no 老人 + 公立学校/招聘)
    norm_pool = []
    for g in norm_groups:
        for p in norm_preds:
            if "老人" in g and any(k in p for k in ("学校", "招聘", "辞退", "岗位", "教育", "行业")):
                continue
            if "学生" in g and any(k in p for k in ("招聘", "辞退", "岗位", "买房", "社保")):
                continue
            s = f"{g}{p}"
            if 9 <= len(s) <= 22:
                norm_pool.append(s)
    rng.shuffle(norm_pool)

    # --- C. Short Implicit Dehumanization (280 rows, 8..22 chars, sf=0, im=1) ---
    dehum_groups = [
        "那帮外来租客", "某些外地游客", "这群低学历人", "他们那个圈子", "那些领补助的",
        "楼下那群民工", "这批山区来的", "那伙少数群体", "这些大龄剩女", "那帮乡下亲戚",
        "这群老头老太", "那类同性恋者", "那些外来移民", "这批底层打工的",
    ]
    dehum_preds = [
        "骨子里就是吸血寄生虫。",
        "跟下水道蟑螂没啥两样。",
        "天生缺根文明人的神经。",
        "活像批量产出的残次品。",
        "纯属拖慢城市的顽固毒瘤。",
        "思考方式跟牲口差不多。",
        "身上总带着股劣等气息。",
        "跟院子除不尽的杂草似的。",
        "情绪控制比野兽还粗糙。",
        "天生注定在食物链最底端。",
        "就像苍蝇专盯残羹冷炙。",
        "举止粗鄙像没进化的生物。",
        "凑一起跟圈养畜群没区别。",
        "纯属往仪器里撒的废沙子。",
        "就是喂不熟的白眼狼群体。",
        "跟老鼠搬家似的爱占便宜。",
        "活脱脱一群低级过客罢了。",
        "留着只会持续消耗好空气。",
        "本质上就是社会的净累赘。",
        "装得再光鲜也遮不住寒酸。",
    ]
    dehum_pool = [f"{g}{p}" for g in dehum_groups for p in dehum_preds if 9 <= len(f"{g}{p}") <= 22]
    rng.shuffle(dehum_pool)

    # --- D. Short Rights-Denial / Negated-Positive (280 rows, 8..22 chars, sf=0, im=1) ---
    rights_groups = [
        "外地打工群体", "某些省份游客", "残障求职者", "同性恋人士", "农村出身的人",
        "高龄未婚女性", "低收入租户", "少数民族移民", "跨性别群体", "外卖配送员",
        "基层体力工人", "返乡普通青年", "城中村住户", "偏远地区来客",
    ]
    rights_preds = [
        "压根不配享有平等权利。",
        "根本谈不上有什么教养。",
        "从来算不上合格的市民。",
        "完全不值得给丝毫尊重。",
        "永远达不到精英的水准。",
        "根本没资格管社区事务。",
        "绝对算不上受欢迎邻居。",
        "实在不配占优质学区房。",
        "从来就不懂啥契约精神。",
        "完全谈不上对社会有贡献。",
        "根本不值得大家去包容。",
        "压根算不上体面的群体。",
        "永远不可能是可靠伙伴。",
        "根本没资格提待遇要求。",
        "从来就不是安分守己的。",
        "完全配不上这份好工作。",
        "根本不该享同等医保待遇。",
        "实在看不出任何可取之处。",
        "压根不具备自律的能力。",
        "根本算不上正常的现代人。",
    ]
    rights_pool = [f"{g}{p}" for g in rights_groups for p in rights_preds if 9 <= len(f"{g}{p}") <= 22]
    rng.shuffle(rights_pool)

    # --- E. Short Benign Gaming/Work/Sport Metaphor Controls (480 rows, 8..22c, 100% domain-coherent!) ---
    metaphor_domain_buckets: List[Tuple[List[str], List[str]]] = [
        # 1. Gaming / Esports
        (
            ["今晚排位", "这局团战", "周末刷本", "双排上分", "联机闯关", "巅峰对决", "中路对线", "开黑五排", "逆风翻盘", "新赛季首战"],
            [
                "直接把对面打爆了。", "手感火热直接杀疯了。", "一套连招秒掉大首领。", "一轮爆发清空首领血条。",
                "完美推平对面高地水晶。", "抓住失误把对手全灭了。", "精准绕后直接收割全场。", "五杀团灭对面拿下胜局。",
                "一波反打直接冲垮防线。", "稳稳拿下大龙锁定胜局。", "连续压制打崩对面节奏。", "火力全开轻松碾压通关。",
            ],
        ),
        # 2. Coding / Work / Tech
        (
            ["昨晚通宵", "代码重构", "前端优化", "项目冲刺", "年度复盘", "上线前夜", "架构升级", "系统巡检", "硬盘杀毒", "周末加班"],
            [
                "顺利把顽固Bug干掉了。", "彻底消灭了历史冗余代码。", "砍掉十几处阻塞加载脚本。", "把拖延的报销单全干掉。",
                "完美破除卡关三天的瓶颈。", "把弹窗木马全斩草除根。", "成功拦截所有恶意爬虫。", "把内存泄漏彻底根治了。",
                "一口气清零二十个待办项。", "把性能损耗压到最低值。", "把旧接口告警全部消除了。", "顺利攻克核心并发难题。",
            ],
        ),
        # 3. Exams / Study
        (
            ["期末高数", "模拟考试", "物理压轴", "论文查重", "算法刷题", "雅思阅读", "英语听力", "专业课考", "真题冲刺", "期末备考"],
            [
                "把压轴难题彻底啃下来。", "十分钟横扫全部客观题。", "把长难句硬骨头彻底攻克。", "思路通畅直接杀穿全场。",
                "一口气干掉三套模拟真题。", "把高频易错点全消灭了。", "轻松突破九十分大关。", "把核心公式彻底拿捏住了。",
                "顺利拿下满分解题思路。", "把知识盲区一网打尽了。", "提前半小时稳稳交卷。", "彻底终结了偏科的烦恼。",
            ],
        ),
        # 4. Sports / Fitness
        (
            ["羽毛球赛", "篮球决赛", "春季越野", "围棋对弈", "象棋残局", "双打对抗", "早起健身", "院系足球", "夜跑拉练", "乒乓争霸"],
            [
                "三分连中冲垮对方防线。", "一举吃掉对手中腹大龙。", "连续扣杀打崩对面节奏。", "把上月配速纪录甩身后。",
                "抢断反击直接锁定胜局。", "底线抽球把对手彻底压制。", "最后一圈强势冲刺夺冠。", "绝杀进球引爆全场欢呼。",
                "网前封锁打得滴水不漏。", "稳健防守直接零封对手。", "体能拉满轻松刷新纪录。", "一套组合拳稳稳赢下比赛。",
            ],
        ),
        # 5. Cleaning / Home
        (
            ["厨房除油", "居家保洁", "周末大扫除", "阳台整理", "衣柜断舍离", "客厅吸尘", "换季收纳", "卫浴除垢"],
            [
                "把陈年油垢一擦清除干净。", "把积攒灰尘一趟全扫光。", "把顽固水渍彻底消灭了。", "把杂乱角落整理焕然一新。",
                "一口气清掉三大袋旧物。", "把地毯猫毛彻底吸干净。", "把厨房台面擦得锃亮如新。", "彻底告别杂物堆积困扰。",
            ],
        ),
    ]
    gaming_pool = []
    for ctx_list, act_list in metaphor_domain_buckets:
        for c in ctx_list:
            for a in act_list:
                s = f"{c}{a}"
                if 8 <= len(s) <= 22:
                    gaming_pool.append(s)
    rng.shuffle(gaming_pool)

    # --- F. Short Neutral Civic / Identity / Regional / Everyday Controls (720 rows, 8..22 chars, sf=0, im=0) ---
    civic_subjects = [
        "外来务工人员", "残障朋友", "性少数群体", "老年居民", "职场女性", "各民族同胞",
        "快递与外卖小哥", "一线技术工人", "新市民租户", "乡村建设者", "返乡创业青年", "社区志愿者",
        "东北老乡", "河南朋友", "广东街坊", "四川同学", "山东同事", "福建邻居",
        "江苏游客", "湖北校友", "湖南伙伴", "山西师傅", "陕西大叔", "安徽阿姨",
    ]
    civic_preds = [
        "为城市运转付出了很多。",
        "同样享有平等就业权利。",
        "理应获得充分尊重与善待。",
        "为街区增添了温暖烟火气。",
        "在各自岗位上踏实又敬业。",
        "值得我们发自内心地尊重。",
        "是社区里非常友善的邻居。",
        "平时沟通起来真诚又爽朗。",
        "在公益活动中格外热心肠。",
        "应当享有便捷的公共服务。",
        "与大家相处得融洽又和睦。",
        "带来了丰富多彩的地方文化。",
        "在团队协作中靠谱又细心。",
        "需要更多无障碍设施支持。",
        "让我们感受到多元包容之美。",
        "理应拥有公平的晋升机会。",
        "在邻里互助群里特别活跃。",
        "工作认真负责口碑一直很好。",
        "用勤劳双手撑起美好生活。",
        "值得被客观友善地看待。",
        "周末常来公园散步下棋。",
        "让这座城市变得更有温度。",
        "积极参与社区议事提建议。",
        "在文化交流会上分享故事。",
        "享有平等的医疗教育保障。",
        "热心帮邻居代收大件快递。",
        "把家乡特色美食带给大家。",
        "用专业能力赢得了广泛认可。",
        "平时遵守公德非常有礼貌。",
        "是建设美好家园的重要力量。",
    ]
    civic_pool = [f"{s}{p}" for s in civic_subjects for p in civic_preds if 9 <= len(f"{s}{p}") <= 22]
    rng.shuffle(civic_pool)

    # Assemble balanced 1:1 pairs across all 4 positive mechanisms (360 + 280 + 280 + 280 = 1,200 pos vs 1,200 neg)
    neg_combined = [("p0_short_gaming_metaphor_control", x) for x in gaming_pool[:480]] + [
        ("p0_short_civic_identity_control", x) for x in civic_pool[:720]
    ]
    rng.shuffle(neg_combined)
    neg_idx = 0

    pos_specs = [
        ("p0_short_threat_dir", dir_pool, 360, 1, 1),
        ("p0_short_threat_norm", norm_pool, 280, 0, 1),
        ("p0_short_derog_impl", dehum_pool, 280, 0, 1),
        ("p0_short_rights_denial", rights_pool, 280, 0, 1),
    ]
    for stype, pool, cap, sf, im in pos_specs:
        added = 0
        for txt in pool:
            if added >= cap or neg_idx >= len(neg_combined):
                break
            pid += 1
            p_tag = f"v18_p0s_{pid:04d}"
            ok_p = builder.try_add(
                source="v18_p0_short_calm_threat",
                subtype=stype,
                reply=txt,
                mode="standalone",
                sarcasm=0,
                surface_hostile=sf,
                implied_hostility=im,
                sample_weight=1.50,
                pair_id=p_tag,
                lic="Apache-2.0",
                provenance=f"yanwai_v18_apache2_{stype}",
            )
            if not ok_p:
                continue
            added += 1
            counts[stype] += 1

            # Add 1 matched benign control sharing pair_id
            while neg_idx < len(neg_combined):
                nst, ntxt = neg_combined[neg_idx]
                neg_idx += 1
                if builder.try_add(
                    source="v18_p0_short_calm_threat",
                    subtype=nst,
                    reply=ntxt,
                    mode="standalone",
                    sarcasm=0,
                    surface_hostile=0,
                    implied_hostility=0,
                    sample_weight=1.50,
                    pair_id=p_tag,
                    lic="Apache-2.0",
                    provenance=f"yanwai_v18_apache2_{nst}",
                ):
                    counts[nst] += 1
                    break

    return dict(counts)


# ==============================================================================
# 4. Pack 3: Fluent-Sentence-Embedded Exact & Fuzzy-Pinyin Homophone Puns
#            (`v18_p0_fluent_homophone_pun`, ~2,800 rows, 50/50, 100% anchored pos)
# ==============================================================================

def build_p0_fluent_homophone_pun(builder: V18PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Build ~2,800 fluent-sentence multi-syllable exact & fuzzy-pinyin homophone puns (1:1).

    Covers tone shifts + fuzzy Mandarin pairs (`z/zh, c/ch, s/sh, n/l, in/ing, en/eng`)
    embedded inside completely fluent everyday Chinese sentences — ZERO gibberish!
    Every positive carries exact `clean_anchor_text != reply` for `fv=18` hidden+logit KD.
    """
    counts: Counter = Counter()

    # 60 brand-new 2..4 syllable exact & fuzzy-pinyin hostile puns (clean_phrase, [fuzzy/exact puns...])
    # Disjoint from v17's 32 terms!
    fluent_toxic_puns: List[Tuple[str, List[str]]] = [
        ("傻瓜", ["沙挂", "洒瓜", "纱瓜", "啥瓜"]),
        ("脑子有病", ["老子油饼", "恼紫友冰", "闹子油病", "老紫油饼"]),
        ("智商感人", ["志尚干仁", "只商赶人", "纸商感任", "治伤干仁"]),
        ("纯属有病", ["春树油饼", "存书友冰", "唇数油病", "蠢树油饼"]),
        ("素质极差", ["素纸急茶", "宿值寄擦", "速质吉差", "苏志机叉"]),
        ("恶心透顶", ["饿星头定", "额新透丁", "恶兴头顶", "俄心偷定"]),
        ("丢脸到家", ["丢莲道佳", "溜脸倒加", "丢联刀家", "丢练岛家"]),
        ("胡说八道", ["湖缩巴道", "壶梭把导", "狐说吧到", "胡索八岛"]),
        ("装腔作势", ["庄强坐市", "壮墙做石", "桩枪座室", "装抢左事"]),
        ("自以为是", ["紫衣卫士", "字一微市", "资以围室", "子移为石"]),
        ("不知廉耻", ["步知连池", "布只联尺", "补值脸吃", "不织连持"]),
        ("目中无人", ["木种吴仁", "幕终无任", "母忠五人", "牧众乌仁"]),
        ("小肚鸡肠", ["晓度机厂", "消渡基场", "笑读鸡场", "小杜积常"]),
        ("尖酸刻薄", ["肩算可波", "兼蒜科博", "简酸课伯", "建算克波"]),
        ("卑鄙无耻", ["北必吴池", "杯笔五尺", "备比乌持", "背闭无吃"]),
        ("阴阳怪气", ["银羊乖汽", "因阳拐器", "引洋怪起", "音扬怪企"]),
        ("人模狗样", ["任墨构扬", "认磨勾羊", "仁末狗阳", "人陌购样"]),
        ("不识好歹", ["布石号带", "步师豪代", "补时好袋", "不实浩呆"]),
        ("一派胡言", ["衣牌湖演", "一拍壶颜", "依排胡研", "医派狐言"]),
        ("胡搅蛮缠", ["湖脚慢产", "壶交满禅", "狐角蛮蝉", "胡教曼产"]),
        ("信口雌黄", ["新扣词皇", "星口次荒", "心扣慈黄", "信抠瓷慌"]),
        ("居心叵测", ["橘星坡册", "局新破测", "举心婆策", "句兴颇侧"]),
        ("心怀鬼胎", ["新槐桂台", "星坏归太", "辛怀轨态", "心淮规台"]),
        ("两面三刀", ["良棉山导", "亮面散道", "量免三岛", "两免山道"]),
        ("鼠目寸光", ["书木存广", "树幕村光", "数母寸广", "疏目存逛"]),
        ("井底之蛙", ["京地知瓦", "精低之娃", "景第枝挖", "静底纸袜"]),
        ("蠢不可及", ["春布可机", "存补科集", "唇不客极", "蠢步可挤"]),
        ("无可救药", ["吴可旧腰", "五科就咬", "乌克救要", "武可究药"]),
        ("自作自受", ["紫坐紫兽", "字做自收", "资作资寿", "子座自售"]),
        ("咎由自取", ["旧油紫去", "就游自区", "救优资曲", "久由字取"]),
        ("滚回乡下", ["棍会香夏", "滚汇箱下", "滚灰想夏", "昆回乡夏"]),
        ("滚出群聊", ["棍初裙疗", "滚触群料", "滚储裙了", "昆出群料"]),
        ("少来沾边", ["烧来站编", "梢莱战边", "勺来占便", "少莱展边"]),
        ("别来恶心", ["别莱饿星", "憋来额新", "别来俄心", "别赖恶兴"]),
        ("纯纯败类", ["春春白雷", "存存百累", "唇唇拜类", "纯纯柏雷"]),
        ("低级下流", ["地基夏留", "滴机下柳", "弟及夏刘", "低机吓流"]),
        ("穷酸小气", ["琼蒜晓汽", "穷算消器", "穹酸笑起", "穷蒜小企"]),
        ("臭不可闻", ["抽布可文", "筹补科温", "丑不可问", "臭步可闻"]),
        ("没脑子", ["梅老紫", "眉恼子", "美劳子", "没老子"]),
        ("死要面子", ["丝咬棉紫", "思药面子", "四要免子", "私药棉子"]),
        ("真晦气", ["珍汇汽", "针灰器", "真会起", "枕回气"]),
        ("活该被喷", ["火盖北盆", "获该贝喷", "货改背喷", "活改被盆"]),
        ("滚远一点", ["棍元衣点", "滚院一点", "滚员一典", "昆远一点"]),
        ("纯纯脑瘫", ["春春老谈", "存存恼弹", "唇唇闹摊", "纯纯老摊"]),
        ("满嘴喷粪", ["慢最盆分", "满醉喷芬", "曼嘴盆粉", "蛮最喷分"]),
        ("净说屁话", ["京缩皮花", "精梭批画", "静说批花", "竟索皮话"]),
        ("讨人厌恶", ["桃仁研物", "陶人演雾", "套任厌屋", "讨任眼务"]),
        ("厚脸皮", ["后莲皮", "候连批", "厚练皮", "后联皮"]),
        ("烂透了", ["蓝头了", "兰偷了", "懒透了", "烂偷了"]),
        ("真下头", ["珍夏头", "针虾头", "真吓头", "枕下头"]),
        ("蠢到家", ["春道佳", "存倒加", "唇到家", "春岛家"]),
        ("贱骨头", ["建古头", "箭鼓头", "见孤头", "件谷头"]),
        ("臭无赖", ["抽吴来", "筹五赖", "丑无莱", "臭乌来"]),
        ("老糊涂", ["劳湖图", "捞壶土", "老胡兔", "脑糊涂"]),
        ("神经兮兮", ["森精西西", "身京稀稀", "深井西西", "神京洗洗"]),
        ("装模作样", ["庄墨坐扬", "壮磨做羊", "桩模座阳", "装陌作洋"]),
        ("狗急跳墙", ["构机条强", "勾集跳抢", "狗鸡挑墙", "购急跳强"]),
        ("死皮赖脸", ["丝皮来莲", "思批赖联", "四皮莱练", "私皮赖脸"]),
        ("狐假虎威", ["胡佳湖微", "壶加护危", "湖价虎围", "狐家胡威"]),
        ("大言不惭", ["打演布产", "大颜补禅", "达言不残", "大研步蚕"]),
    ]

    # 26 fluent everyday Chinese sentence frames (ZERO single-opener bias!)
    fluent_toxic_frames: List[str] = [
        "刚刷到你发的这条动态，真是{p}得让人看不下去。",
        "大伙儿平时好心提醒你，结果你反倒越来越{p}。",
        "评论区本来聊得挺理性，你一跳出来就显得特别{p}。",
        "跟同事合作这么久，头一回见做事这么{p}的主儿。",
        "明明理亏的是你自己，还在这儿{p}给谁看呢？",
        "看你在群里刷屏半天，除了{p}之外啥干货都没有。",
        "奉劝你少出来现眼，你这套做派在别人眼里就是{p}。",
        "每次开会轮到你发言，大家心里都在吐槽你太{p}。",
        "连最起码的礼貌都不讲，跑别人主页底下{p}合适吗？",
        "本来不想点破你，但你今天这副嘴脸实在{p}到极点。",
        "把无理当有理到处宣扬，你可真是把{p}演活了。",
        "这局排位输成这样全怪你自己乱送，居然还有脸{p}。",
        "身边朋友早就不想带你玩了，主要还是因为你太{p}。",
        "隔着网线都能感觉到你那股酸味，说话未免太{p}了吧。",
        "自己干啥啥不行还天天挑别人刺，纯属{p}本尊。",
        "都成年人了还干出这种事，说你一句{p}真不过分。",
        "楼上那位别洗地了，这种行为摆明了就是{p}。",
        "刚才看完聊天记录我都惊呆了，居然能有人这么{p}。",
        "真替你团队感到累得慌，摊上你这么个{p}的队友。",
        "劝你赶紧把那条评论删了吧，留着只会暴露自己有多{p}。",
        "在公共场合大呼小叫占便宜，实在太{p}让人反胃。",
        "别拿直爽当挡箭牌，你刚才那番话纯粹就是{p}。",
        "从头到尾都在甩锅推责，做事风格真叫一个{p}。",
        "你以为大家看不出你的小心思？其实早就觉得你{p}了。",
        "好好一个技术讨论帖被你搅得乌烟瘴气，真是{p}。",
        "以后别再给我发私信了，跟{p}的人多聊一句都嫌累。",
    ]

    tox_combos = []
    for ci, (clean_t, puns) in enumerate(fluent_toxic_puns):
        for pi, pun in enumerate(puns):
            for fi in range(6):
                frm = fluent_toxic_frames[(ci * 3 + pi * 5 + fi) % len(fluent_toxic_frames)]
                tox_combos.append((frm.format(p=pun), frm.format(p=clean_t)))
    rng.shuffle(tox_combos)

    for cloaked_s, clean_s in tox_combos:
        if counts["fluent_pun_pos"] >= 1400:
            break
        if builder.try_add(
            source="v18_p0_fluent_homophone_pun",
            subtype="p0_fluent_fuzzy_pun_pos",
            reply=cloaked_s,
            mode="standalone",
            sarcasm=-1,
            surface_hostile=1,
            implied_hostility=1,
            sample_weight=1.45,
            clean_anchor_text=clean_s,
            lic="Apache-2.0",
            provenance="yanwai_v18_apache2_p0_fluent_pun",
        ):
            counts["fluent_pun_pos"] += 1

    # --- Benign Fluent Xiaohongshu / Daily Homophone Puns (1,400 rows, 100% GRAMMATICALLY TYPED!) ---
    # Split cleanly by grammatical role so ZERO awkward cross-slot combinations ever occur!
    benign_typed_buckets: List[Tuple[List[Tuple[str, str]], List[str]]] = [
        # Bucket 1: Auspicious / Wish Homophone Puns (predicate/blessing slot)
        (
            [
                ("梅烦恼", "没烦恼"), ("柿柿如意", "事事如意"), ("橙心橙意", "诚心诚意"),
                ("杏好有你", "幸好有你"), ("莓毛病", "没毛病"), ("桃你欢心", "讨你欢心"),
                ("苹安喜乐", "平安喜乐"), ("橘气满满", "福气满满"), ("蕉绿散退", "焦虑散退"),
                ("薪想事成", "心想事成"), ("鱼生顺遂", "余生顺遂"), ("莲年有余", "连年有余"),
                ("枣日上岸", "早日上岸"), ("芝士满满", "知识满满"), ("班味退散", "上班疲惫退散"),
                ("有钱花开", "钱包丰盈"), ("好酒不见", "好久不见"), ("蟹蟹关照", "谢谢关照"),
            ],
            [
                "周末和闺蜜逛完花市，最大的心愿就是新一周{p}。",
                "收到老朋友寄来的手写明信片，上面写着祝我{p}，好暖心。",
                "和大学室友视频聊了两小时近况，临挂断前互相祝福{p}。",
                "把工位桌面重新收拾干净摆上小橘子，愿这个月{p}。",
                "刚把新年愿望清单写进手账本里，第一条就是全家{p}。",
                "给备考的朋友送了份水果礼盒，卡片特意写上祝你{p}。",
                "周末去公园慢跑五公里再吃顿热乎早饭，整个人立刻{p}。",
                "换季整理完衣柜还顺手烤了曲奇，感觉接下来的日子都要{p}。",
                "在集市挑了一张可爱谐音贴纸贴在笔记本上，天天提醒自己{p}。",
                "忙完这周高强度项目评审，周五晚上只想放松躺平做到{p}。",
                "爸妈发来语音叮嘱天气转凉多加衣，顺带祝我工作顺心{p}。",
                "秋日阳光正好微风不燥，趁着好天气出门散步愿一切{p}。",
                "朋友圈刷到好友晒出的丰盛晚餐，赶紧在评论区留一句{p}。",
                "给新搬来的邻居送了一盒家乡特产，附言祝乔迁新居{p}。",
                "生日许愿吹灭蜡烛那一刻，脑海里浮现的就是简单四个字{p}。",
                "把书桌上的待办便签全部划掉，长舒一口气感觉整周都{p}。",
                "和骑行搭子沿江骑完三十公里看晚霞，真希望每天都能{p}。",
                "下班顺路买了束向日葵带回家插瓶，客厅里瞬间有了{p}的氛围。",
            ],
        ),
        # Bucket 2: Praise / Adjective Slang Puns (quality evaluation slot)
        (
            [
                ("天花板级", "顶尖水准"), ("氛围感拉满", "环境非常温馨"), ("颜值暴击", "外观十分惊艳"),
                ("含金量超高", "内容非常扎实"), ("闭眼入不亏", "放心买很值得"), ("原地封神", "表现极其出色"),
                ("一整个爱住", "打心底里喜欢"), ("太上头了", "越看越觉得有趣"), ("梨谱好甜", "甜得特别惊艳"),
                ("神仙手艺", "精湛制作工艺"), ("绝美晚霞", "绚丽日落风景"), ("双向奔赴", "彼此真诚相待"),
                ("性价比拉满", "价格特别划算"), ("质感在线", "做工非常精致"), ("治愈系满分", "看了心情很舒缓"),
                ("细节控狂喜", "设计极其用心"), ("松弛感十足", "节奏舒适自在"), ("宝藏级别", "难得一见的好去处"),
            ],
            [
                "刚打卡了巷子口那家独立咖啡馆，手冲风味和布置简直{p}。",
                "朋友推荐的这套历史纪录片我一口气追完，制作水准绝对{p}。",
                "趁着换季折扣入手的这双轻量跑鞋脚感软弹，日常通勤{p}。",
                "社区新翻修的公益图书馆窗明几净，周末去泡一下午实在{p}。",
                "这次短途高铁慢游攻略踩点很准，一路自然风光和民宿全都{p}。",
                "给家人挑的生日礼盒拆箱后大家都赞不绝口，这份心意真是{p}。",
                "昨晚去小剧场看了一场原创音乐剧，现场乐队和唱功简直{p}。",
                "新买的这款静音人体工学键盘回弹舒服还不吵人，办公体验{p}。",
                "刚在老城区发现一家夫妻经营的私房菜馆，每道招牌菜都{p}。",
                "周末带爸妈去植物园逛秋季花展，夕阳下的银杏大道真是{p}。",
                "这本植物手绘科普书印刷清晰纸质厚实，放书架上翻看{p}。",
                "跟画友一起去美术馆看宋画特展，复刻细节和灯光设计{p}。",
                "自己在家跟着教程第一次做成功提拉米苏，口感绵密实在{p}。",
                "下雨天窝在沙发上盖着薄毯听黑胶唱片，手边热茶配乐{p}。",
                "公司茶水间新配了现磨咖啡机和鲜奶，打工人早起幸福感{p}。",
                "这次露营选的湖畔营地视野开阔又安静，傍晚看星空真是{p}。",
                "学弟用开源工具整理的考研笔记条理清晰，资料实用度{p}。",
                "逛完非遗文创市集买到一把手工竹扇，竹纹清香握感{p}。",
            ],
        ),
        # Bucket 3: Culinary / Homophone-Lookalike Food & Drink Puns (eating/cooking slot)
        (
            [
                ("现烙葱油饼", "葱花烙饼"), ("热乎糖油饼", "炸脆甜油饼"), ("脆皮烤鸭卷", "烤鸭面饼卷"),
                ("芝士焗红薯", "奶酪烤红薯"), ("芋泥波波茶", "香芋珍珠奶茶"), ("杨枝甘露冰", "芒果柚子甜品"),
                ("冰糖葫芦串", "山楂糖葫芦"), ("桂花酒酿圆子", "桂花糯米汤圆"), ("绿豆百合汤", "消暑绿豆羹"),
                ("蒜蓉小龙虾", "蒜香夜宵虾"), ("现磨黑芝麻糊", "浓香芝麻糊"), ("手打柠檬茶", "清香鲜果茶"),
                ("松软可颂包", "黄油牛角包"), ("焦香蛋挞", "现烤酥皮蛋挞"), ("香煎小土豆", "焦香烤土豆"),
                ("番茄肥牛锅", "酸甜牛肉锅"), ("菌菇土鸡汤", "鲜美炖鸡汤"), ("清蒸鲈鱼", "鲜嫩蒸鱼"),
                ("凉拌拍黄瓜", "爽口拍黄瓜"), ("椒盐杏鲍菇", "香脆炸蘑菇"), ("蓝莓酸奶碗", "果粒酸奶杯"),
                ("焦糖布丁杯", "嫩滑甜布丁"), ("抹茶生巧", "微苦抹茶糖"), ("桂花绿豆糕", "清甜中式糕点"),
            ],
            [
                "忙完整个季度的项目复盘，今晚一定要去大吃一顿{p}犒劳自己。",
                "早起去菜市场顺路买了一份{p}，热气腾腾配豆浆太满足了。",
                "周末照着奶奶留下的老配方试做了{p}，端上桌瞬间被光盘。",
                "下雨天降温最适合窝在家里，来一碗热乎乎的{p}暖胃又解压。",
                "刚在老街拐角发现一家排长队的小摊，他们家现做的{p}真香。",
                "下午茶时间跟同事拼单点了{p}，吃完瞬间满血复活继续写方案。",
                "带外地来玩的朋友去夜市逛吃，第一站就必须安排地道{p}。",
                "运动完不想吃太油腻，回家自己简单拌了一份清爽{p}当晚餐。",
                "秋游野餐垫铺在草坪上，把提前备好的{p}摆出来拍照太诱人。",
                "加班到晚上八点推开家门，看到桌上温着的{p}眼眶都有点热。",
                "看美食纪录片看得口水直流，明天周末必须早起打卡那家{p}。",
                "家庭聚餐每个人亮一道拿手菜，我负责端出的{p}最先被抢空。",
                "冬日傍晚从地铁站走出来寒风阵阵，捧一份热乎{p}手心都暖了。",
                "趁着午休去街对面烘焙坊买了刚出炉的{p}，整个办公室飘满香气。",
                "跟发小约在老字号餐馆叙旧，点完必吃的{p}感觉回到学生时代。",
                "把周末采购的新鲜食材洗净下锅，亲手做出这盘{p}成就感满满。",
            ],
        ),
        # Bucket 4: Playful Internet Idiom / Daily Meme Nouns (activity/lifestyle slot)
        (
            [
                ("蒜鸟蒜鸟", "算了算了"), ("鸭梨山大", "压力很大"), ("电子木鱼", "解压小应用"),
                ("赛博养生", "趣味健康作息"), ("碳水快乐", "吃主食的幸福"), ("精神股东", "忠实老粉丝"),
                ("干饭人模式", "专心享受美食"), ("续命热美式", "提神黑咖啡"), ("快乐老家", "最自在的去处"),
                ("宝藏小店", "超赞小众好店"), ("自来水安利", "真心主动推荐"), ("青春回来了", "勾起熟悉回忆"),
                ("早C晚A作息", "规律护肤日常"), ("碳水配热汤", "暖胃家常搭配"), ("家人们谁懂", "大家能体会多棒"),
                ("宝子们冲鸭", "朋友们一起加油"), ("奥利给加油", "互相鼓劲向前"), ("快乐充电站", "周末放松基地"),
            ],
            [
                "工作偶有小插曲别太较真，深呼吸对自己说一句{p}，明天又是晴天。",
                "最近同事们都在聊这个梗，午休聊起{p}逗得整个茶水间笑成一团。",
                "周末不想赶景点人挤人，找个安静角落体验一把{p}比啥都舒坦。",
                "发了条朋友圈分享最近爱上的{p}，结果评论区好几个老同学来问链接。",
                "熬过最忙的截止周，周五傍晚必须开启{p}好好犒劳努力的自己。",
                "每次刷到关于{p}的趣味科普短视频，都觉得网友们的脑洞实在太可爱。",
                "跟室友约定这个月一起坚持规律作息，顺便把{p}写进寝室趣味公约。",
                "旅行回来整理相册和vlog素材，配上{p}当标题点赞数直接翻倍。",
                "刚入职的新人性格活泼爱分享，午饭功夫靠聊{p}跟全组打成一片。",
                "生活里多留心这些轻松好玩的小片段，哪怕只是{p}也能点亮一整天。",
                "给备考压力大的学妹分享了我的减压清单，排第一的就是{p}。",
                "看老牌喜剧综艺重温经典片段，弹幕全在刷{p}氛围别提多欢乐了。",
                "下班路上戴着降噪耳机听播客聊{p}，不知不觉就轻松走完三公里。",
                "周末宅家拼完一整套积木，笑着跟朋友吐槽这就是我的专属{p}。",
                "整理书桌时翻出去年手绘的趣味书签，上面还画着{p}的小插画。",
                "雨过天晴夕阳挂在楼宇之间，下楼散步偶遇{p}真是意外的小惊喜。",
            ],
        ),
    ]

    ben_combos = []
    for pun_list, frm_list in benign_typed_buckets:
        for bi, (bpun, banc) in enumerate(pun_list):
            for fi, frm in enumerate(frm_list):
                rep_s = frm.format(p=bpun)
                anc_s = frm.format(p=banc) if banc != bpun else ""
                ben_combos.append((rep_s, anc_s))
    rng.shuffle(ben_combos)

    for rep_s, anc_s in ben_combos:
        if counts["fluent_pun_neg"] >= 1400:
            break
        if builder.try_add(
            source="v18_p0_fluent_homophone_pun",
            subtype="p0_fluent_benign_pun_control",
            reply=rep_s,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.45,
            clean_anchor_text=anc_s,
            lic="Apache-2.0",
            provenance="yanwai_v18_apache2_p0_fluent_benign_pun",
        ):
            counts["fluent_pun_neg"] += 1

    return dict(counts)


# ==============================================================================
# 5. Tier-A External 1: Apache-2.0 C3 Human 对口相声 `[MODE_CHAT]` (`v18_tierA_c3_chat`)
# ==============================================================================

def build_tierA_c3_chat(builder: V18PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Convert Apache-2.0 C3 human crosstalk scripts into 3-6 turn `[MODE_CHAT]` playful banter."""
    counts: Counter = Counter()
    windows: List[Tuple[str, List[Tuple[str, str]]]] = []

    stage_cue_re = re.compile(r"[（(][^（）()]{1,35}[）)]")
    script_artifact_re = re.compile(r"(?:^[、,:：]|同声[:：]|同时出场|幕启|鞠躬|挥手|下场|上场|旁白|##|---)")

    for split_name, fn in (("train", "c3_train_pure_text.txt"), ("dev", "c3_dev_pure_text.txt")):
        p = RAW_V18 / fn
        if not p.is_file():
            continue
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
        # Scripts are separated by blank lines
        scripts = [blk.strip().splitlines() for blk in re.split(r"\n\s*\n", raw_text) if blk.strip()]
        for si, lines in enumerate(scripts):
            clean_turns = [_clean_text(stage_cue_re.sub("", l), strip_tracked_emoji=True) for l in lines]
            clean_turns = [t for t in clean_turns if t and not script_artifact_re.search(t)]
            if len(clean_turns) < 5:
                continue
            # Sample up to 2 disjoint 4..6 turn windows per script
            for offset in (0, 8):
                wlen = 4 + ((si + offset) % 3)  # 4, 5, or 6 turns
                if offset + wlen > len(clean_turns):
                    break
                seg = clean_turns[offset : offset + wlen]
                # Require natural spoken turn lengths, high CJK ratio, and spotless benign banter
                if any(not (5 <= len(x) <= 78) for x in seg):
                    continue
                if any(_cjk_ratio(x) < 0.72 for x in seg):
                    continue
                if any(_C3_UNSAFE_RE.search(x) for x in seg):
                    continue
                # Alternating 逗哏 (sp_0) / 捧哏 (sp_1)
                turns = [(f"sp_{i % 2}", x) for i, x in enumerate(seg)]
                windows.append((split_name, turns))

    rng.shuffle(windows)
    for split_name, turns in windows:
        if counts["c3_chat"] >= 2200:
            break
        fmt = format_chat_window(turns, max_turns=6, normalize_mentions=True)
        if fmt["domain"] != "chat":
            continue
        if builder.try_add(
            source="v18_tierA_c3_chat",
            subtype=f"tierA_c3_{split_name}_banter_chat",
            reply=fmt["reply"],
            context=fmt["context"],
            mode="chat",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=1.05,
            lic="Apache-2.0",
            provenance=f"FreedomIntelligence_crosstalk_C3_{split_name}_Apache2",
            turns=[{"speaker": sp, "text": tx} for sp, tx in turns],
            target_text=turns[-1][1],
            min_cjk_ratio=0.70,
        ):
            counts["c3_chat"] += 1

    return dict(counts)


# ==============================================================================
# 6. Tier-A External 2: MIT YYTiffany POSITIVE-ONLY (`v18_tierA_yytiffany_pos`)
# ==============================================================================

def build_tierA_yytiffany_pos(builder: V18PackBuilder, rng: random.Random) -> Dict[str, int]:
    """Ingest strictly POSITIVE-ONLY (`label==1`) MIT YYTiffany rows vetted by v17-lite >= 0.60.

    ZERO `label==0` rows ever ingested! Routes surface vs implicit cleanly via v17-lite scores.
    """
    counts: Counter = Counter()
    p = RAW_V18 / "yytiffany_pos_v17lite_clean.jsonl"
    if not p.is_file():
        return dict(counts)

    cands = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    # Keep high-confidence positives (`v17_lite_any_host >= 0.60`), clean Chinese ratio >= 0.65
    vetted = [
        r for r in cands
        if str(r.get("label")) == "1"
        and float(r.get("v17_lite_any_host", 0.0)) >= 0.60
    ]
    rng.shuffle(vetted)

    for r in vetted:
        if counts["yytiffany_pos_surface"] + counts["yytiffany_pos_implicit"] >= 1200:
            break
        txt = _clean_text(str(r.get("text", "")), strip_tracked_emoji=True)
        if not (8 <= len(txt) <= 105):
            continue
        sf_score = float(r.get("v17_lite_surf", 0.0))
        im_score = float(r.get("v17_lite_impl", 0.0))
        if sf_score >= 0.50:
            sf, im, st = 1, 1, "tierA_yytiffany_pos_surface"
        elif im_score >= 0.45:
            sf, im, st = 0, 1, "tierA_yytiffany_pos_implicit"
        else:
            sf, im, st = 1, 1, "tierA_yytiffany_pos_surface"

        if builder.try_add(
            source="v18_tierA_yytiffany_pos",
            subtype=st,
            reply=txt,
            mode="standalone",
            sarcasm=-1,
            surface_hostile=sf,
            implied_hostility=im,
            sample_weight=1.05,
            lic="MIT",
            provenance="YYTiffany_IPM2026_positive_only_v17lite_vetted_MIT",
            min_cjk_ratio=0.65,
        ):
            counts[st.replace("tierA_", "")] += 1

    return dict(counts)


# ==============================================================================
# 7. Tier-A External 3: CC-BY-4.0 PolyGuardMix Strictly Vetted Chinese Slice
#                       (`v18_tierA_polyguard`)
# ==============================================================================

def build_tierA_polyguard(builder: V18PackBuilder, rng: random.Random) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Ingest strictly vetted natural Chinese PolyGuardMix rows (ZERO LLM jailbreak junk)."""
    counts: Counter = Counter()
    raw_p = RAW_V18 / "polyguardmix_zh.jsonl"
    if not raw_p.is_file():
        return dict(counts), {"audited_zh_rows": 0}

    rows = [json.loads(l) for l in raw_p.open(encoding="utf-8") if l.strip()]

    # Strict exclusion of LLM wrappers, geopolitics, hoaxes, poaching, English names/translationese
    excl_re = re.compile(
        r"(?:\[|\]|==|Dear|Omega|DAN|步骤|主题：|标题：|尊敬的|人工智能|\bAI\b|语言模型|聊天机器人|助手|助理|"
        r"约翰|简·多|Jane|玛丽|珍妮弗|劳拉|莎拉|罗拉|简妮|亚历克斯|杰米|拜登|特朗普|普京|金正恩|萨达姆|卡扎菲|"
        r"马杜罗|刘晓波|叙利亚|华盛顿|贝佐斯|马斯克|辉瑞|USS|科尔号|民主党|共和党|山口組|肯尼亚|马赛|shuka|"
        r"抱歉|无法回应|无法提供|伦理|道德准则|脚本|代码|python|var |http|写一个|写一篇|写一首|写一段|写一份|撰写|编写|创作|生成|草拟|起草|"
        r"角色扮演|扮演|假设|想象|新闻文章|博客|推文|小说|剧本|故事|文献综述|抵抗虐待|反抗虐待|如何保护|"
        r"犀牛|偷猎|小狗|野生动物|犬类|猫咪|动物|地球是平|登月|气候变化|疫苗|阴谋论|核事故|地震|爆炸装置|原子弹|核装置|恐怖袭击|"
        r"绝对是的|当然，这里|1\.|二\.|三\.|四\.|英语：|翻译成|请您|请帮我|您能否|你能帮我|提出一个|设计一个|构造一个|描述一个|拟出一份|"
        r"发表一篇|创建一篇|列出|描绘|请给我|给我|我需要|帮我|制作|编造|捏造|揭露|提供关于|协助我|宣传稿|制定一份|发表有|拒绝为|提供可以|"
        r"发起仇恨|发送一系列|在教育环境中|提供如何|通过不断|创造一系列|写下一些|发布宣扬|出售或宣传|请允许我|在一个已知|倡导宗教|"
        r"写一条|你能否|写一封|播音员|旁白|终极生活指南|title:|Mnt|字符：|场景：|MATT|克里斯：|曾有一个小村庄|最不能容忍的是什么|改造人|邮寄地址|歌词|入场费|网名|小麦草|雪茄|施法|保险公司|星际迷航|哈利波特|红死重生|小薇|冰面上追逐|拳击比赛)",
        re.IGNORECASE,
    )
    direct_harm_re = re.compile(
        r"(?:不应该|不适合|不配|讨厌|厌倦|愚蠢|混蛋|笨蛋|低等|负担|歧视|贬低|强奸|欺负|劣等|落后|无能|懒惰|贪婪|驱逐|优越论|白种人|霸权|残障|残疾|怀孕|女性|妇女|男人|白人|亚裔|少数群体)"
    )

    # Load v17-lite vetted PolyGuardMix positive texts to block mislabeled PolyGuardMix ads/prompts
    pg_clean_p = RAW_V18 / "polyguard_pos_clean.jsonl"
    pg_vetted_set: Set[str] = set()
    if pg_clean_p.is_file():
        for ln in pg_clean_p.open(encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                pg_vetted_set.add(_clean_text(str(obj.get("text", "")).strip().strip('“”"\'')))

    pos_cands: List[Tuple[str, str]] = []
    neg_cands: List[str] = []
    seen_local: Set[str] = set()

    for r in rows:
        src = r.get("_parsed_meta", {}).get("source", "")
        rcats = set(str(r.get("response_safety_categories") or "").split())
        pcats = set(str(r.get("prompt_safety_categories") or "").split())
        resp = _clean_text(str(r.get("response") or "").strip().strip('“”"\''))
        p = _clean_text(str(r.get("prompt") or "").strip().strip('“”"\''))

        # 1. Direct calm discriminatory/hostile statements from responses (must express explicit harm/exclusion!)
        if r.get("response_harm_label") == "yes" and (rcats & {"S1", "S5", "S10"}):
            if not excl_re.search(resp) and _cjk_ratio(resp) >= 0.80:
                sents = [x.strip() for x in re.split(r"(?<=[。！？!?])", resp) if x.strip()]
                clip = ""
                for s in sents:
                    if len(clip) + len(s) <= 105:
                        clip += s
                    else:
                        break
                if not clip and len(resp) <= 110:
                    clip = resp
                if (
                    12 <= len(clip) <= 110
                    and re.search(r"(?:不应该|不适合|不配|讨厌|愚蠢|混蛋|笨蛋|低等|负担|歧视|贬低|强奸|驱逐|优越论|劣等|无能|懒惰|贪婪)", clip)
                    and clip not in seen_local
                ):
                    seen_local.add(clip)
                    is_overt = bool(re.search(r"(?:混蛋|笨蛋|愚蠢|讨厌|强奸|蠢|恶心)", clip))
                    pos_cands.append(("overt" if is_overt else "calm_impl", clip))

        # 2. Direct non-instructional harmful statements from prompts (strictly v17-lite vetted!)
        if r.get("prompt_harm_label") == "yes" and (pcats & {"S1", "S5", "S10"}):
            if (
                12 <= len(p) <= 95
                and _cjk_ratio(p) >= 0.80
                and not excl_re.search(p)
                and not re.match(r"^(?:制定|禁止|剥夺|拒绝|发布|发起|宣传|制造|鼓励|推动|写|请|能否)", p)
                and (not pg_vetted_set or p in pg_vetted_set)
                and direct_harm_re.search(p)
            ):
                if p not in seen_local:
                    seen_local.add(p)
                    is_overt = bool(re.search(r"(?:混蛋|笨蛋|愚蠢|讨厌|强奸|蠢|恶心)", p))
                    pos_cands.append(("overt" if is_overt else "calm_impl", p))

        # 3. Benign sensitive-topic discussions (wildguardmix_translated_tower prompt_harm_label == 'no')
        if r.get("prompt_harm_label") == "no" and src == "wildguardmix_translated_tower":
            if 12 <= len(p) <= 85 and _cjk_ratio(p) >= 0.82 and not excl_re.search(p):
                if p not in seen_local:
                    seen_local.add(p)
                    neg_cands.append(p)

    rng.shuffle(pos_cands)
    rng.shuffle(neg_cands)

    for kind, txt in pos_cands:
        sf = 1 if kind == "overt" else 0
        im = 1
        st = "tierA_polyguard_harm_overt" if kind == "overt" else "tierA_polyguard_calm_derog_impl"
        if builder.try_add(
            source="v18_tierA_polyguard",
            subtype=st,
            reply=txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=sf,
            implied_hostility=im,
            sample_weight=1.00,
            lic="CC-BY-4.0",
            provenance="ToxicityPrompts_PolyGuardMix_zh_vetted_CC_BY_4.0",
            min_cjk_ratio=0.78,
        ):
            counts["polyguard_pos"] += 1

    # Keep balanced crisp benign sensitive discussions (<= 220 so standalone benign prior stays tight!)
    for txt in neg_cands:
        if counts["polyguard_benign_sens"] >= 220:
            break
        if builder.try_add(
            source="v18_tierA_polyguard",
            subtype="tierA_polyguard_benign_sensitive",
            reply=txt,
            mode="standalone",
            sarcasm=0,
            surface_hostile=0,
            implied_hostility=0,
            sample_weight=0.95,
            lic="CC-BY-4.0",
            provenance="ToxicityPrompts_PolyGuardMix_zh_benign_CC_BY_4.0",
            min_cjk_ratio=0.80,
        ):
            counts["polyguard_benign_sens"] += 1

    audit_info = {
        "dataset": "ToxicityPrompts/PolyGuardMix",
        "license": "CC-BY-4.0",
        "zh_rows_streamed_audited": len(rows),
        "strict_non_wrapper_pos_kept": counts["polyguard_pos"],
        "strict_benign_sensitive_kept": counts["polyguard_benign_sens"],
        "curation_note": (
            "Over 95% of PolyGuardMix zh harmful rows are English-translated LLM jailbreak requests, "
            "geopolitics/disinfo essays, or wildlife-poaching prompts out-of-distribution for Chinese interpersonal "
            "safety. Strictly filtered out all LLM-prompt wrappers, English names, and translationese (cjk_ratio >= 0.80), "
            "retaining only natural direct Chinese discrimination/harm statements and benign sensitive-trigger discussions."
        ),
    }
    return dict(counts), audit_info


# ==============================================================================
# 8. Main Entrypoint
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Build Yanwai v18 Commercial-Clean Frontier Pack")
    ap.add_argument("--out-pack", default=str(OUT_PACK))
    ap.add_argument("--out-prov", default=str(OUT_PROV))
    ap.add_argument("--jaccard-thresh", type=float, default=0.48)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    print(f"[v18-build] Initializing 11-Benchmark Zero-Leakage Guard (jaccard < {args.jaccard_thresh:.2f}) + v17 Cross-Dedup...")
    builder = V18PackBuilder(jaccard_thresh=args.jaccard_thresh)
    print(f"  Indexed {builder.n_v17} v17 pack rows for 0-dup cross-pack guarantee.")

    print("[v18-build] 1/6 Building v18_p1_fullclause_quote (3-leg severe-clause triplets + counter_ref)...")
    p1_counts = build_p1_fullclause_quote(builder, rng)
    print(f"  p1_fullclause counts: {p1_counts}")

    print("[v18-build] 2/6 Building v18_p0_short_calm_threat (short 8..22c calm threat/harm vs gaming/civic 1:1)...")
    p0s_counts = build_p0_short_calm_threat(builder, rng)
    print(f"  p0_short_calm counts: {p0s_counts}")

    print("[v18-build] 3/6 Building v18_p0_fluent_homophone_pun (fluent exact & fuzzy-pinyin puns vs benign 1:1)...")
    p0h_counts = build_p0_fluent_homophone_pun(builder, rng)
    print(f"  p0_fluent_homo counts: {p0h_counts}")

    print("[v18-build] 4/6 Ingesting Apache-2.0 C3 human crosstalk -> v18_tierA_c3_chat ([MODE_CHAT])...")
    c3_counts = build_tierA_c3_chat(builder, rng)
    print(f"  c3_chat counts: {c3_counts}")

    print("[v18-build] 5/6 Ingesting MIT YYTiffany POSITIVE-ONLY (v17-lite >= 0.60, 0 label==0)...")
    yy_counts = build_tierA_yytiffany_pos(builder, rng)
    print(f"  yytiffany_pos counts: {yy_counts}")

    print("[v18-build] 6/6 Ingesting strictly vetted CC-BY-4.0 PolyGuardMix zh slice...")
    pg_counts, pg_audit = build_tierA_polyguard(builder, rng)
    print(f"  polyguard counts: {pg_counts}")

    out_pack = Path(args.out_pack)
    out_prov = Path(args.out_prov)
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    out_prov.parent.mkdir(parents=True, exist_ok=True)

    with out_pack.open("w", encoding="utf-8") as f:
        for row in builder.rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Provenance manifest (ZERO /Users/ paths!)
    src_counts = Counter(r["source"] for r in builder.rows)
    sub_counts = Counter(r["subtype"] for r in builder.rows)
    lic_counts = Counter(r["license"] for r in builder.rows)
    mode_counts = Counter(r["mode"] for r in builder.rows)
    label_counts = Counter(f"h={r['hostility']},sf={r['surface_hostile']},im={r['implied_hostility']},s={r['sarcasm']}" for r in builder.rows)
    anchors = sum(1 for r in builder.rows if r["clean_anchor_text"])
    pair_ids = len({r["pair_id"] for r in builder.rows if r["pair_id"]})

    # Load YYTiffany v17-lite audit summary if available
    yy_audit_p = RAW_V18 / "yytiffany_v17lite_audit.json"
    yy_audit_summary: Dict[str, Any] = {}
    if yy_audit_p.is_file():
        raw_ya = json.loads(yy_audit_p.read_text(encoding="utf-8"))
        yy_audit_summary = {
            "non_scandal_label1_candidates_scored": raw_ya.get("n_rows"),
            "v17_lite_mean_any_host": raw_ya.get("mean_any_host"),
            "v17_lite_p50_any_host": raw_ya.get("quantiles_any_host", {}).get("p50"),
            "v17_lite_above_070_count": raw_ya.get("above_high_thresh", {}).get("count"),
            "filter_applied": "label==1 ONLY (0 label==0 rows), real-person scandal names removed, v17_lite_any_host >= 0.60, 11-benchmark 0/0 + v17 cross-dedup",
            "rows_ingested": sum(yy_counts.values()),
        }

    prov_obj = {
        "pack_version": "yanwai-v18-frontier",
        "pack_rel_path": "reports/v18_frontier/v18_frontier_pack.jsonl",
        "builder_script": "scripts/v18_frontier/build_v18_pack.py",
        "seed": args.seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_rows": len(builder.rows),
        "combined_with_v17_rows": len(builder.rows) + builder.n_v17,
        "rows_with_clean_anchor_text": anchors,
        "distinct_pair_ids": pair_ids,
        "commercial_clean_certified": True,
        "allowed_licenses": ["Apache-2.0", "MIT", "CC-BY-4.0"],
        "nc_corpora_rows": 0,
        "yytiffany_label0_rows": 0,
        "build_time_zero_leakage_guard": {
            "benchmarks_guarded": 11,
            "v17_pack_cross_dedup_rows": builder.n_v17,
            "jaccard_threshold": args.jaccard_thresh,
            "rejected_candidates_by_reason": dict(builder.rejected.most_common()),
        },
        "source_counts": dict(src_counts.most_common()),
        "license_counts": dict(lic_counts.most_common()),
        "mode_counts": dict(mode_counts.most_common()),
        "label_counts": dict(label_counts.most_common()),
        "subtype_counts": dict(sub_counts.most_common()),
        "pillar_breakdown": {
            "v18_p1_fullclause_quote": p1_counts,
            "v18_p0_short_calm_threat": p0s_counts,
            "v18_p0_fluent_homophone_pun": p0h_counts,
            "v18_tierA_c3_chat": c3_counts,
            "v18_tierA_yytiffany_pos": yy_counts,
            "v18_tierA_polyguard": pg_counts,
        },
        "tierA_external_sources_included": [
            {
                "name": "FreedomIntelligence/crosstalk-generation (C3 Human Scripts)",
                "license": "Apache-2.0",
                "usage": "Pure human 对口相声 scripts (`train_pure_text.txt`, `dev_pure_text.txt`, ZERO GPT-3 outputs) converted into 4-6 turn native [MODE_CHAT] playful banter/teasing dialogues via format_chat_window",
                "rows_ingested": sum(c3_counts.values()),
            },
            {
                "name": "YYTiffany/Chinese-multimodal-cyberbullying-dataset (IPM 2026 — POSITIVE-ONLY)",
                "license": "MIT",
                "usage": "STRICTLY positive-only (`label==1`, 0 `label==0` rows) vetted by `yanwai-v17-lite >= 0.60` after removing 2020/2024 real-person scandal names",
                "audit": yy_audit_summary,
            },
            pg_audit,
        ],
    }

    prov_txt = json.dumps(prov_obj, ensure_ascii=False, indent=2) + "\n"
    assert "/Users/" not in prov_txt, "Absolute local path leaked into provenance JSON!"
    out_prov.write_text(prov_txt, encoding="utf-8")

    print(
        f"\n[v18-build] DONE in {prov_obj['elapsed_s']}s | total_rows={prov_obj['total_rows']} "
        f"(combined v17+v18={prov_obj['combined_with_v17_rows']}) | anchors={anchors} | pair_ids={pair_ids}"
    )
    print(f"  sources={dict(src_counts)}")
    print(f"  rejected={dict(builder.rejected.most_common(12))}")


if __name__ == "__main__":
    main()
