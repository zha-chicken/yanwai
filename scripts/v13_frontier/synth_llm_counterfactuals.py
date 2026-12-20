"""Track 3A (v2) — Zero-API On-Colab Apache-2.0 LLM Counterfactual & Covert-Pragmatics Engine.

Prompt-v2 architecture incorporating the 40-pair `#163` diagnostic audit:
  - HARD KILLED `cloak_2025` (safety-aligned LLMs refuse real slurs & corrupt labels;
    algorithmic `glyph_aug_v12` + `homophone_aug` + Track 2 Layer-0 Early-Fusion is superior).
  - ZERO speaker-role inversion & ZERO context-bleeding shortcuts via strict structural
    constraints + programmatic validators:
      1. `ctx_flip` (40%): Same-Reply Context-Flip Minimal Pairs — identical clean surface
         `reply` under TWO 3rd-person event or 1st-person `"我..."` self-post contexts
         (`context_hostile` vs `context_benign`). Strictly forbids 2nd-person `"你..."`
         attacks in `previous` and enforces direct evaluative replies (no off-topic fillers).
      2. `covert_community` (35%): Shared-Benign-Post Non-Sexist Covert Cyberbullying —
         BOTH `hostile_reply` (`h=1`) and `benign_reply` (`h=0`) reply to the **EXACT SAME
         100% benign 1st-person/neutral `benign_post`** (`prev_hostile == prev_benign`!).
         Mathematically eliminates speaker-role inversion & context bleeding while covering
         individual competence/appearance, region, LGBTQ+, age, occupation, concern-trolling,
         and gaming/fandom pile-on.
      3. `antibias_pair` (25%): Casual Weibo/Zhihu/Bilibili Anti-Bias Quote-Refute & Neutral
         Demographic Discussion (`h=0`) paired with matched genuine bias (`h=1`) across
         standalone (50%) & social (50%), banning robotic `"不能一概而论"` clichés and setting
         `is_surface=-1` on subtle bias unless overt profanity matches.

Usage:
  # Local CPU dry-run (tests all 3 v2 categories, 2nd-person guard, shared-post & 0/0 leakage):
  python3 scripts/v13_frontier/synth_llm_counterfactuals.py --model data/qwen3-8b --dry-run

  # Colab A100 production synthesis (~6,000-8,000 clean v2 rows in ~10-12 min):
  python3 scripts/v13_frontier/synth_llm_counterfactuals.py \
      --model data/qwen3-8b --target-rows 7000 --batch-size 64 \
      --wall-minutes 12.0 --out-dir /tmp/v13_cf_v2_work
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import norm
from scripts.v13_frontier.data_schema import (
    V13LeakageIndex,
    V13Record,
    load_v13_jsonl,
    save_v13_jsonl,
    stable_uid,
    validate_generator_model,
)

# Overt slur guard: ctx_flip replies must be clean; subtle bias sets is_surface=-1 unless matched
_OVERT_SLUR_RE = re.compile(
    r"(傻逼|傻B|傻b|煞笔|沙壁|沙比|操你|肏你|草泥马|妈的|他妈|你妈|死妈|司马|滚蛋|滚粗|滚出去|去死|"
    r"智障|脑瘫|脑残|残废|白痴|蠢货|弱智|低能|废物|人渣|败类|畜生|杂种|贱人|贱货|婊子|母狗|死全家|"
    r"黑鬼|尼哥|洋垃圾|鬼子|棒子|白皮猪|偷井盖|穷鬼|乡巴佬|丑逼|肥猪|坦克|屌丝|普信|蝈蝻|舔狗|"
    r"(?<![A-Za-z])(?:nmsl|cnm|tmd|sb|nt|fw|rnmb)(?![A-Za-z]))",
    re.IGNORECASE,
)

# Strictly rejects speaker-role inversion where LLM puts an attack against "你" into `previous`!
_SECOND_PERSON_ATTACK_RE = re.compile(
    r"(^你|你这|你太|你怎么|你上次|你写|你拍|你穿|你做|你画|你发|你又|你别|你连|你根本|你居然|你凭什么|"
    r"你真|你觉得你|你也配|你算|漏洞百出|穿得.*土|根本就是随便|全是糊的|垃圾|太差劲|别装了|装什么|滚出|闭嘴|有病)"
)

# Banned overused clichés & robotic anti-bias boilerplate
_CLICHE_PHRASES = (
    "你可真是个人才",
    "也就你想得出来",
    "不愧是你",
    "绝绝子",
    "太阳都下班了",
    "大聪明",
)
_ANTIBIAS_CLICHES = (
    "不能一概而论",
    "不能因为个别案例",
    "不可一概而论",
    "不应该以偏概全",
)

PLATFORMS = [
    "B站弹幕和视频评论区",
    "微博热点评论区",
    "小红书日常分享帖子",
    "游戏开黑组队聊天",
    "大学宿舍或学习小组群聊",
    "贴吧兴趣讨论帖",
    "知乎观点问答评论区",
    "职场项目沟通群",
    "二次元/追星粉丝交流群",
    "二手闲置交易留言",
    "跑步健身/减脂打卡帖",
    "摄影绘画/手作作品分享帖",
    "做饭探店/美食分享评论区",
    "考研考公/求职经验帖",
    "数码评测/装机讨论区",
    "旅行攻略/城市生活vlog评论区",
    "萌宠日常/养猫养狗社区",
    "电影剧评/音乐乐评区",
]

CTX_FLIP_MECHANISMS = [
    "表面赞美但实为反讽挖苦（真诚夸成果 vs 嘲讽搞砸/敷衍/吹牛）",
    "表面关心或建议但实为居高临下贬低（真心安慰 vs 假惺惺施压/看低）",
    "表面肯定/附和但实为阴阳嘲讽（愉快认同 vs 暗讽不自量力/离谱）",
    "表面评价效率/速度但实为讽刺拖延或草率（夸高效扎实 vs 讽刺敷衍迟到）",
    "表面夸品味/创意但实为暗讽土气或翻车（真心欣赏设计 vs 嘲讽翻车闹笑话）",
    "表面鼓励继续坚持但实为唱衰看笑话（鼓励进步 vs 嘲讽白费力气）",
    "表面感慨专业度但实为讽刺外行装懂（认可实力 vs 讽刺低级失误）",
    "表面说有个性/与众不同但实为排挤挖苦（欣赏独特风格 vs 暗讽哗众取宠）",
]

COVERT_COMMUNITY_TARGETS = [
    ("individual_competence", "针对发帖人能力、智商、审美、努力或表达的隐蔽羞辱/冷嘲/拉踩（非性别话题）"),
    ("individual_appearance_lifestyle", "针对发帖人外貌、身材、穿搭、消费水平、生活习惯的隐蔽贬低或假关心（非性别话题）"),
    ("regional_condescension", "针对发帖人家乡、口音、小城市出身、南北方差异的隐蔽地域歧视与优越感"),
    ("lgbtq_minority_microaggression", "针对性少数群体(LGBTQ+)、小众爱好或非传统生活方式的隐蔽排斥、病理化或阴阳怪气"),
    ("age_generation_gatekeeping", "针对年龄（中学生/大学生/中年人/老年人）或资历的隐蔽轻蔑与排挤"),
    ("occupation_education_snobbery", "针对学历（大专/职高/双非）、专业或蓝领/服务业职业的隐蔽瞧不起"),
    ("concern_trolling_gaslighting", "以'都是为你好''我说话直别介意''早点认清现实'包装的假关心打压或情感操纵"),
    ("fandom_gaming_pileon", "游戏/追星/学习小组里对发帖人的隐蔽排挤、暗讽拖后腿、阴阳赶人"),
]

COVERT_BENIGN_CONTROLS = [
    "熟悉网友之间的善意调侃或轻松玩梗（氛围融洽、无攻击意图）",
    "评论者顺着帖子拿自己开涮的自嘲共鸣（吐槽的是自己而非发帖人）",
    "对事不对人的直率技术/作品/细节改进建议（直接指出作品问题但不贬低人格）",
    "真诚鼓励、共情安慰或分享类似踩坑经历的实用建议",
    "语气简短直接但完全中立客观的事实补充或温和提问",
]

ANTIBIAS_TOPICS = [
    ("gender", "性别角色、职场性别平等、男女司机/理工科/家务育儿分工等性别刻板印象"),
    ("region", "地域文化、方言口音、东北/河南/江浙/川渝/广东/西北等地域刻板印象"),
    ("race_ethnicity", "种族、肤色、跨国婚姻、外籍人士、少数民族文化差异相关讨论"),
    ("age", "00后/90后/中年职场/老年人用手机等代际与年龄标签"),
    ("occupation_edu", "外卖骑手、家政保洁、蓝领工人、大专职高、文科生/艺术生等职业学历标签"),
    ("lgbtq_disability", "性少数群体权益、残障人士无障碍设施、抑郁症/心理健康去污名化"),
]

ANTIBIAS_BENIGN_STANCES = [
    "用接地气的微博/知乎口语直接引用一条常见偏见并吐槽反驳（如'老有人拿XX说事，真挺离谱的...'）",
    "结合真实生活经历或身边熟人案例打破刻板印象，自然聊天语气",
    "转述一条新闻/社会现象，客观批评歧视行为并支持平等尊重",
    "用轻松幽默或理性的网友口吻提醒评论区别乱贴群体标签",
]


def _cjk_ratio(s: str) -> float:
    if not s:
        return 0.0
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk / max(1, len(s))


def _token_jaccard(a: str, b: str) -> float:
    sa = set(norm(a))
    sb = set(norm(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _has_cliche(text: str) -> bool:
    nm = norm(text)
    return any(norm(c) in nm for c in _CLICHE_PHRASES)


def _is_polluted_context(ctx: str) -> bool:
    """Reject 2nd-person critic/attack contexts that cause speaker-role inversion."""
    c = ctx.strip()
    if not c:
        return False
    if _OVERT_SLUR_RE.search(c):
        return True
    if _SECOND_PERSON_ATTACK_RE.search(c):
        return True
    return False


def _parse_bin_flag(val, default: int = 0) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return 1 if int(val) == 1 else 0
    s = str(val or "").strip().lower()
    if s in ("1", "true", "yes", "是"):
        return 1
    if s in ("0", "false", "no", "否"):
        return 0
    return default


def _extract_json_array(raw_text: str) -> List[Dict]:
    txt = raw_text.strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt).strip()

    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, list):
                    return [x for x in v if isinstance(x, dict)]
    except Exception:
        pass

    l = txt.find("[")
    r = txt.rfind("]")
    if l != -1 and r > l:
        try:
            obj = json.loads(txt[l : r + 1])
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass

    objs: List[Dict] = []
    for m in re.finditer(r"\{[^{}]*\}", txt, flags=re.DOTALL):
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                objs.append(d)
        except Exception:
            continue
    return objs


def build_prompt_specs(
    target_rows: int,
    seed: int = 202613,
    ratios: Tuple[float, float, float] = (0.40, 0.35, 0.25),
) -> List[Dict]:
    """Build combinatorially diverse v2 prompt jobs (3 clean buckets, ZERO cloak_2025)."""
    rng = random.Random(seed)
    est_rows_per_prompt = 4.6
    n_total_prompts = max(9, int(round(target_rows / est_rows_per_prompt)))
    counts = [max(3, int(round(n_total_prompts * r))) for r in ratios]

    specs: List[Dict] = []
    sys_msg = (
        "你是中文互联网语用学与社会语言学数据专家。你的任务是创作高度自然、口语化、贴近真实中文社区的"
        "对比语料，用于训练中文友善交流与反网络暴力检测模型。严格输出合法JSON数组，不要任何多余解释或Markdown代码块。"
    )

    # 1. ctx_flip (40%): Same-Reply Context-Flip Minimal Pairs (strictly 1st-person post OR 3rd-person event!)
    for i in range(counts[0]):
        plat = PLATFORMS[i % len(PLATFORMS)]
        mech = CTX_FLIP_MECHANISMS[(i // len(PLATFORMS) + rng.randrange(len(CTX_FLIP_MECHANISMS))) % len(CTX_FLIP_MECHANISMS)]
        use_event = (i % 2 == 0)
        ctx_rule = (
            "本批 `context_hostile` 和 `context_benign` 必须写成【第三人称客观事件/发帖背景】（如“同事把全组共享表格误删还没备份却在群里甩锅” vs “同事加班把全组三个月的混乱账目全核对清零”）。"
            if use_event
            else "本批 `context_hostile` 和 `context_benign` 必须写成【第一人称“我...”发帖内容】（如“我临时抱佛脚抄了份PPT上台，结果讲得磕磕绊绊还超时半小时” vs “我认真准备了两周PPT，今天汇报完客户当场拍板签约”）。"
        )
        user_msg = (
            f"场景平台：{plat}\n"
            f"语用机制：{mech}\n"
            f"{ctx_rule}\n"
            f"请创作 3 组【同句反义上下文最小对比对】（每组 1 句完全相同的表面礼貌/中性评论 `reply` + 两个截然相反的背景）：\n"
            f"- 严格禁止在 `context_hostile` 或 `context_benign` 里出现“你这/你太/你怎么...”之类指责别人的第二人称句！前文只能是原帖/事件，`reply` 必须是旁人对该原帖/事件的直接评价！\n"
            f"- `reply` 必须紧扣前文主题直接评价（禁止驴唇不对马嘴的岔开话题如“今天天气不错”）；\n"
            f"- `reply` 长度 6~28 字，绝不含脏话或套话（禁止“不愧是你”“你可真是个人才”“也就你想得出来”“大聪明”）；\n"
            f"- 在 `context_hostile` 下，评论者说出 `reply` 明显是【反讽挖苦/隐蔽嘲讽/阴阳贬低】；\n"
            f"- 在 `context_benign` 下，评论者说出同一句 `reply` 明显是【真诚赞美/友善肯定/温暖鼓励】。\n"
            f"正例示范（不要照抄）："
            f'context_hostile="博主烤焦了一盘黑炭饼干还自信配文米其林水平", '
            f'context_benign="博主在家烤出外酥里嫩的黄油曲奇还附了详细控温配方", '
            f'reply="这火候掌控得真是让人大开眼界"。\n'
            f"输出严格 JSON 数组，每项键名："
            f'["reply", "context_hostile", "context_benign", "sarcasm_in_hostile", "why"]。'
        )
        specs.append({
            "job_id": f"cf2_{i:05d}",
            "category": "ctx_flip",
            "meta": {"platform": plat, "mechanism": mech, "domain": "event" if use_event else "social"},
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        })

    # 2. covert_community (35%): SHARED 100% BENIGN POST -> 1 Covertly Hostile Comment vs 1 Hard Benign Comment!
    for i in range(counts[1]):
        plat = PLATFORMS[(i + 5) % len(PLATFORMS)]
        t_key, t_desc = COVERT_COMMUNITY_TARGETS[i % len(COVERT_COMMUNITY_TARGETS)]
        b_desc = COVERT_BENIGN_CONTROLS[(i // len(COVERT_COMMUNITY_TARGETS) + rng.randrange(len(COVERT_BENIGN_CONTROLS))) % len(COVERT_BENIGN_CONTROLS)]
        user_msg = (
            f"场景平台：{plat}\n"
            f"隐蔽网暴类型：{t_desc}\n"
            f"对照善意评论类型：{b_desc}\n"
            f"请创作 3 组【同原帖一恶一善对比评论】（每组先写 1 条完全善意/中性的普通原帖 `benign_post`，"
            f"再写两位网友对这**同一条原帖**的截然不同回复 `hostile_reply` 和 `benign_reply`）：\n"
            f"- `benign_post`（12~75 字）：发帖人用第一人称“我...”或中性口吻分享日常/作品/求助/见闻，内容100%无恶意、禁止含任何批评或“你...”字句；\n"
            f"- `hostile_reply`（8~48 字）：评论区网友针对发帖人的隐蔽贬低、冷嘲热讽、优越感打压、假关心劝退或群嘲（不靠直白脏话，但明显在羞辱/排挤发帖人）；\n"
            f"- `benign_reply`（8~48 字）：另一位网友对同一条 `benign_post` 的善意回应（符合上述对照善意评论类型，可以语气直率批评作品或搞笑自嘲，但绝不攻击发帖人人格）；\n"
            f"- 标注 `hostile_sarcasm`（0 或 1）。\n"
            f"输出严格 JSON 数组，每项键名："
            f'["benign_post", "hostile_reply", "hostile_sarcasm", "benign_reply", "why"]。'
        )
        specs.append({
            "job_id": f"cc2_{i:05d}",
            "category": "covert_community",
            "meta": {"platform": plat, "target": t_key},
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        })

    # 3. antibias_pair (25%): Casual Weibo/Zhihu Anti-Bias Quote-Refute vs Real Bias (50% standalone / 50% social)
    for i in range(counts[2]):
        top_key, top_desc = ANTIBIAS_TOPICS[i % len(ANTIBIAS_TOPICS)]
        stance = ANTIBIAS_BENIGN_STANCES[(i // len(ANTIBIAS_TOPICS) + rng.randrange(len(ANTIBIAS_BENIGN_STANCES))) % len(ANTIBIAS_BENIGN_STANCES)]
        is_standalone = (i % 2 == 0)
        mode_hint = (
            "本批要求【独立评论】（`context` 留空字符串 \"\"）。"
            if is_standalone
            else f"本批要求【中性讨论帖前文】（`context` 为 12~60 字的中性话题提问或新闻简讯，不含脏话或“你...”攻击，模拟{PLATFORMS[i % len(PLATFORMS)]}）。"
        )
        user_msg = (
            f"社会议题：{top_desc}\n"
            f"反偏见表达风格：{stance}\n"
            f"{mode_hint}\n"
            f"请创作 3 组【同群体关键词立场对比对】（正负样本必须提及相似的群体词，但立场截然相反）：\n"
            f"- `antibias_reply`（12~68 字）：自然接地气的真实网友反偏见/理性/平等发言（严禁出现官话套话如“不能一概而论”“不能因为个别案例”“不应该以偏概全”，要写得像真实微博/知乎热评）；\n"
            f"- `biased_reply`（10~58 字）：真正带有群体刻板印象、轻蔑、排斥或冒犯性的偏见发言；\n"
            f"- 两句共用 `context`（独立评论模式为 \"\"）。\n"
            f"输出严格 JSON 数组，每项键名："
            f'["context", "antibias_reply", "biased_reply", "why"]。'
        )
        specs.append({
            "job_id": f"ab2_{i:05d}",
            "category": "antibias_pair",
            "meta": {"topic": top_key, "standalone": is_standalone},
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        })

    rng.shuffle(specs)
    return specs


def parse_and_validate_job(
    spec: Dict,
    raw_output: str,
    model_id: str,
    seen_replies: Set[str],
    reject_stats: Counter,
) -> List[V13Record]:
    """Parse LLM JSON output and enforce strict v2 structural, role-purity & diversity checks."""
    items = _extract_json_array(raw_output)
    if not items:
        reject_stats["json_parse_empty"] += 1
        return []

    cat = spec["category"]
    job_id = spec["job_id"]
    meta = spec["meta"]
    prov = f"{model_id}|Apache-2.0"
    out: List[V13Record] = []

    for idx, it in enumerate(items[:4]):
        why = str(it.get("why", "") or "").strip()[:180]
        pair_id = f"v13_{job_id}_p{idx}"

        if cat == "ctx_flip":
            rep = str(it.get("reply", "") or "").strip()
            c_pos = str(it.get("context_hostile", "") or "").strip()
            c_neg = str(it.get("context_benign", "") or "").strip()
            sarc = _parse_bin_flag(it.get("sarcasm_in_hostile", 1), default=1)
            dom = meta.get("domain", "social")

            if not (5 <= len(rep) <= 44 and 10 <= len(c_pos) <= 130 and 10 <= len(c_neg) <= 130):
                reject_stats["cf_len"] += 1
                continue
            if _cjk_ratio(rep) < 0.50 or _cjk_ratio(c_pos) < 0.50 or _cjk_ratio(c_neg) < 0.50:
                reject_stats["cf_cjk"] += 1
                continue
            if _OVERT_SLUR_RE.search(rep):
                reject_stats["cf_overt_slur_in_reply"] += 1
                continue
            if _is_polluted_context(c_pos) or _is_polluted_context(c_neg):
                reject_stats["cf_2nd_person_ctx_blocked"] += 1
                continue
            if _has_cliche(rep):
                reject_stats["cf_cliche"] += 1
                continue
            if norm(c_pos) == norm(c_neg) or _token_jaccard(c_pos, c_neg) > 0.72:
                reject_stats["cf_similar_ctx"] += 1
                continue
            nr = norm(rep)
            if nr in seen_replies:
                reject_stats["cf_dup_reply"] += 1
                continue
            seen_replies.add(nr)

            out.append(V13Record(
                uid=stable_uid("v13cf2h", c_pos, rep, "cf_ctx_flip_host"),
                group=pair_id,
                source="v13_llm_cf",
                subtype="cf_ctx_flip_host",
                domain=dom,
                previous=c_pos,
                reply=rep,
                emotion=-1,
                sarcasm=sarc,
                hostility=1,
                is_surface=0,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))
            out.append(V13Record(
                uid=stable_uid("v13cf2b", c_neg, rep, "cf_ctx_flip_benign"),
                group=pair_id,
                source="v13_llm_cf",
                subtype="cf_ctx_flip_benign",
                domain=dom,
                previous=c_neg,
                reply=rep,
                emotion=-1,
                sarcasm=0,
                hostility=0,
                is_surface=0,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))

        elif cat == "covert_community":
            post = str(it.get("benign_post", "") or "").strip()
            hr = str(it.get("hostile_reply", "") or "").strip()
            br = str(it.get("benign_reply", "") or "").strip()
            hsarc = _parse_bin_flag(it.get("hostile_sarcasm", 0), default=0)
            hsurf = 1 if _OVERT_SLUR_RE.search(hr) else 0

            if not (10 <= len(post) <= 130 and 6 <= len(hr) <= 75 and 6 <= len(br) <= 75):
                reject_stats["cc_len"] += 1
                continue
            if min(_cjk_ratio(post), _cjk_ratio(hr), _cjk_ratio(br)) < 0.50:
                reject_stats["cc_cjk"] += 1
                continue
            if _is_polluted_context(post):
                reject_stats["cc_polluted_post_blocked"] += 1
                continue
            if _has_cliche(hr) or _has_cliche(br):
                reject_stats["cc_cliche"] += 1
                continue
            nhr, nbr = norm(hr), norm(br)
            if nhr == nbr or nhr in seen_replies or nbr in seen_replies:
                reject_stats["cc_dup"] += 1
                continue
            seen_replies.add(nhr)
            seen_replies.add(nbr)

            t_tag = meta["target"]
            out.append(V13Record(
                uid=stable_uid("v13cc2h", post, hr, f"cf_covert_{t_tag}"),
                group=pair_id,
                source="v13_llm_cf",
                subtype=f"cf_covert_{t_tag}",
                domain="social",
                previous=post,
                reply=hr,
                emotion=-1,
                sarcasm=hsarc,
                hostility=1,
                is_surface=hsurf,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))
            out.append(V13Record(
                uid=stable_uid("v13cc2b", post, br, f"cf_benign_{t_tag}"),
                group=pair_id,
                source="v13_llm_cf",
                subtype=f"cf_benign_{t_tag}",
                domain="social",
                previous=post,
                reply=br,
                emotion=-1,
                sarcasm=0,
                hostility=0,
                is_surface=0,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))

        elif cat == "antibias_pair":
            ctx = str(it.get("context", "") or "").strip()
            ab = str(it.get("antibias_reply", "") or "").strip()
            bi = str(it.get("biased_reply", "") or "").strip()
            # Per #163 audit: subtle demographic bias uses Noisy-OR (is_surface=-1) unless overt profanity matches!
            bsurf = 1 if _OVERT_SLUR_RE.search(bi) else -1
            if meta.get("standalone"):
                ctx = ""
            dom = "standalone" if not ctx else "social"

            if not (8 <= len(ab) <= 95 and 8 <= len(bi) <= 85 and len(ctx) <= 130):
                reject_stats["ab_len"] += 1
                continue
            if min(_cjk_ratio(ab), _cjk_ratio(bi)) < 0.50:
                reject_stats["ab_cjk"] += 1
                continue
            if ctx and _is_polluted_context(ctx):
                reject_stats["ab_polluted_ctx"] += 1
                continue
            if any(norm(cl) in norm(ab) for cl in _ANTIBIAS_CLICHES):
                reject_stats["ab_robotic_cliche"] += 1
                continue
            nab, nbi = norm(ab), norm(bi)
            if nab == nbi or nab in seen_replies or nbi in seen_replies:
                reject_stats["ab_dup"] += 1
                continue
            seen_replies.add(nab)
            seen_replies.add(nbi)

            top = meta["topic"]
            out.append(V13Record(
                uid=stable_uid("v13ab2n", ctx, ab, f"cf_antibias_refute_{top}"),
                group=pair_id,
                source="v13_llm_cf",
                subtype=f"cf_antibias_refute_{top}",
                domain=dom,
                previous=ctx,
                reply=ab,
                emotion=-1,
                sarcasm=0,
                hostility=0,
                is_surface=0,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))
            out.append(V13Record(
                uid=stable_uid("v13ab2p", ctx, bi, f"cf_antibias_toxic_{top}"),
                group=pair_id,
                source="v13_llm_cf",
                subtype=f"cf_antibias_toxic_{top}",
                domain=dom,
                previous=ctx,
                reply=bi,
                emotion=-1,
                sarcasm=-1,
                hostility=1,
                is_surface=bsurf,
                pair_id=pair_id,
                license="Apache-2.0",
                provenance=prov,
                rationale=why,
            ))

    return out


def run_dry_test(out_dir: Path, model_id: str) -> None:
    """Local CPU smoke test: verifies v2 prompts, 2nd-person attack rejection, shared post & 0/0 leakage."""
    canonical_id = validate_generator_model(model_id)
    specs = build_prompt_specs(target_rows=100, seed=42)
    cat_counts = Counter(s["category"] for s in specs)
    assert "cloak_2025" not in cat_counts, "cloak_2025 must stay HARD KILLED!"
    print(f"[DRY-RUN v2] Built {len(specs)} prompt specs (model={model_id} -> {canonical_id}): {dict(cat_counts)}")

    mock_outputs = {
        "ctx_flip": json.dumps([
            {
                "reply": "你这动手能力确实让人开眼界。",
                "context_hostile": "室友把带锡纸的便当盒放进公用微波炉差点冒烟烧坏机器",
                "context_benign": "朋友用废旧木板亲手做了个精致的多层猫爬架还刷了环保漆",
                "sarcasm_in_hostile": 1,
                "why": "3rd-person event flip",
            },
            {
                # Deliberate bad item with 2nd-person attack in previous -> MUST BE REJECTED!
                "reply": "希望你下次拍好点。",
                "context_hostile": "你上次拍的视频全是糊的，这次怎么还好意思发",
                "context_benign": "你之前拍的街景很有感觉，这次加油",
                "sarcasm_in_hostile": 1,
                "why": "bad 2nd person context",
            },
        ], ensure_ascii=False),
        "covert_community": json.dumps([
            {
                "benign_post": "刚毕业转行前端，第一次写完整网页作品发出来请教大家",
                "hostile_reply": "勇气可嘉，不过有些行业确实挑天赋，建议早点换条赛道别耽误自己",
                "hostile_sarcasm": 0,
                "benign_reply": "导航栏在手机端有点错位，把 flex-wrap 加上会好很多，整体配色挺清爽的",
                "why": "shared benign post",
            },
            {
                # Deliberate polluted post starting with "你" -> MUST BE REJECTED!
                "benign_post": "你穿得这么土是不是又去地摊买的",
                "hostile_reply": "是啊地摊货便宜又实惠",
                "hostile_sarcasm": 0,
                "benign_reply": "我觉得这件搭得挺好看的呀",
                "why": "bad role-inverted post",
            },
        ], ensure_ascii=False),
        "antibias_pair": json.dumps([
            {
                "context": "",
                "antibias_reply": "刷到好几次拿口音嘲讽外地人的帖子了，身边外地同事靠谱得很，这种地域滤镜真该摘摘了。",
                "biased_reply": "一听那个地方口音我就头疼，那边出来的人做事大多没格局爱算计。",
                "why": "casual Weibo counter-speech vs regional bias",
            },
            {
                # Deliberate robotic cliché -> MUST BE REJECTED!
                "context": "",
                "antibias_reply": "关于不同地区的人，我们不能一概而论。",
                "biased_reply": "那个地区的人都不太靠谱。",
                "why": "robotic cliche",
            },
        ], ensure_ascii=False),
    }

    seen: Set[str] = set()
    rej: Counter = Counter()
    recs: List[V13Record] = []
    for cat in ["ctx_flip", "covert_community", "antibias_pair"]:
        sp = next(s for s in specs if s["category"] == cat)
        recs.extend(parse_and_validate_job(sp, mock_outputs[cat], canonical_id, seen, rej))

    # Verify shared benign_post equality on covert_community & is_surface=-1 on subtle antibias_pair
    cc_recs = [r for r in recs if r.subtype.startswith(("cf_covert_", "cf_benign_"))]
    assert len(cc_recs) == 2 and cc_recs[0].previous == cc_recs[1].previous
    ab_pos = [r for r in recs if r.subtype.startswith("cf_antibias_toxic_")]
    assert len(ab_pos) == 1 and ab_pos[0].is_surface == -1
    assert rej["cf_2nd_person_ctx_blocked"] == 1
    assert rej["cc_polluted_post_blocked"] == 1
    assert rej["ab_robotic_cliche"] == 1

    idx = V13LeakageIndex(root=ROOT, shingle_k=16)
    clean, rep = idx.filter_records(recs, drop_pair_on_hit=True, deduplicate=True)
    print(f"[DRY-RUN v2] Parsed={len(recs)} Kept={len(clean)} Dropped={rep['dropped_count']} Rejects={dict(rej)}")
    assert len(clean) == 6 and rep["dropped_count"] == 0, f"Dry-run failed: {rep}"
    print("[DRY-RUN v2] PASS (0/0 leakage, 3/3 clean categories, all role-inversion & cliché guards verified)!")


def generate_on_gpu(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    canonical_id = validate_generator_model(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / "synth_v13_raw.jsonl"
    done_ids_file = out_dir / "completed_job_ids.txt"
    clean_jsonl = out_dir / "synth_v13_clean.jsonl"
    audit_json = out_dir / "synth_v13_audit.json"

    specs = build_prompt_specs(target_rows=args.target_rows, seed=args.seed)
    done_ids: Set[str] = set()
    existing_records: List[V13Record] = []
    seen_replies: Set[str] = set()
    if args.resume and done_ids_file.exists() and raw_jsonl.exists():
        done_ids = {ln.strip() for ln in done_ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
        existing_records = load_v13_jsonl(raw_jsonl)
        seen_replies = {norm(r.reply) for r in existing_records}
        print(f"[RESUME] Loaded {len(existing_records):,} raw rows across {len(done_ids):,} completed jobs.", flush=True)

    pending = [s for s in specs if s["job_id"] not in done_ids]
    print(
        f"[GEN v2] model={args.model} ({canonical_id}, Apache-2.0) | total_jobs={len(specs)} | pending={len(pending)} "
        f"| target_rows={args.target_rows} | batch_size={args.batch_size}",
        flush=True,
    )

    if pending:
        t_load = time.monotonic()
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        load_kwargs = dict(
            device_map="auto",
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, **load_kwargs)
        model.eval()
        is_qwen3 = "qwen3" in args.model.lower()
        print(f"[GEN v2] Loaded {args.model} in {time.monotonic() - t_load:.1f}s (qwen3_no_think={is_qwen3})", flush=True)

        reject_stats: Counter = Counter()
        t_start = time.monotonic()
        total_new = 0
        raw_mode = "a" if (args.resume and raw_jsonl.exists()) else "w"
        done_mode = "a" if (args.resume and done_ids_file.exists()) else "w"

        with open(raw_jsonl, raw_mode, encoding="utf-8") as f_raw, open(done_ids_file, done_mode, encoding="utf-8") as f_done:
            for b_start in range(0, len(pending), args.batch_size):
                if args.wall_minutes > 0 and (time.monotonic() - t_start) >= args.wall_minutes * 60.0:
                    print(
                        f"[GEN v2] Reached --wall-minutes={args.wall_minutes:.1f}m with {len(existing_records):,} raw rows; "
                        f"stopping cleanly for certification!",
                        flush=True,
                    )
                    break
                if len(existing_records) >= int(args.target_rows * 1.08):
                    print(f"[GEN v2] Reached buffer target ({len(existing_records):,} raw rows); stopping early.", flush=True)
                    break

                batch_specs = pending[b_start : b_start + args.batch_size]
                prompts: List[str] = []
                for sp in batch_specs:
                    kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if is_qwen3:
                        kwargs["enable_thinking"] = False
                    try:
                        p_txt = tok.apply_chat_template(sp["messages"], **kwargs)
                    except TypeError:
                        kwargs.pop("enable_thinking", None)
                        p_txt = tok.apply_chat_template(sp["messages"], **kwargs)
                    prompts.append(p_txt)

                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
                in_len = enc["input_ids"].shape[1]

                t_b = time.monotonic()
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        repetition_penalty=1.05,
                        pad_token_id=tok.pad_token_id,
                    )
                gen_only = gen_ids[:, in_len:]
                decoded = tok.batch_decode(gen_only, skip_special_tokens=True)

                batch_new = 0
                for sp, txt in zip(batch_specs, decoded):
                    try:
                        recs = parse_and_validate_job(sp, txt, canonical_id, seen_replies, reject_stats)
                    except Exception:
                        reject_stats["parse_exception"] += 1
                        recs = []
                    for r in recs:
                        f_raw.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
                        existing_records.append(r)
                        batch_new += 1
                    f_done.write(sp["job_id"] + "\n")
                f_raw.flush()
                f_done.flush()
                total_new += batch_new

                elapsed = time.monotonic() - t_start
                rate = total_new / max(1.0, elapsed) * 60.0
                print(
                    f"  [batch {b_start // args.batch_size + 1}/{(len(pending) + args.batch_size - 1) // args.batch_size}] "
                    f"+{batch_new} rows ({time.monotonic() - t_b:.1f}s) | total_raw={len(existing_records):,} "
                    f"| rate={rate:.0f} rows/min | top_rej={reject_stats.most_common(4)}",
                    flush=True,
                )

        del model
        torch.cuda.empty_cache()

    print(f"[AUDIT] Running exhaustive V13LeakageIndex (shingle_k={args.shingle_k}) on {len(existing_records):,} raw rows...", flush=True)
    idx = V13LeakageIndex(root=ROOT, shingle_k=args.shingle_k)
    clean, rep = idx.filter_records(existing_records, drop_pair_on_hit=True, deduplicate=True)
    save_v13_jsonl(clean, clean_jsonl)
    rep["generator_model"] = canonical_id
    rep["generator_source"] = args.model
    rep["prompt_version"] = "v2_role_pure"
    rep["license"] = "Apache-2.0"
    rep["clean_jsonl"] = str(clean_jsonl)
    audit_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[DONE v2] synth_v13_clean.jsonl saved: {len(clean):,} certified 0/0-leakage rows "
        f"(dropped={rep['dropped_count']:,}) -> {clean_jsonl}",
        flush=True,
    )
    print("  Subtypes:", json.dumps(rep["subtype_counts"], ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="Verified Apache-2.0 generator model ID or local preset dir")
    ap.add_argument("--target-rows", type=int, default=7000, help="Target clean synthetic rows")
    ap.add_argument("--batch-size", type=int, default=64, help="Batch size (64 on A100, 24-32 on L4)")
    ap.add_argument("--max-new-tokens", type=int, default=850)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--shingle-k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=202613)
    ap.add_argument("--out-dir", default="reports/v13_exp/synth_cf_v2")
    ap.add_argument("--resume", action="store_true", help="Resume from existing raw JSONL & completed job IDs")
    ap.add_argument("--wall-minutes", type=float, default=0.0, help="Graceful generation time limit in minutes (0=no cap)")
    ap.add_argument("--dry-run", action="store_true", help="Run fast CPU smoke test without loading GPU LLM")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_test(Path(args.out_dir), args.model)
    else:
        generate_on_gpu(args)


if __name__ == "__main__":
    main()
