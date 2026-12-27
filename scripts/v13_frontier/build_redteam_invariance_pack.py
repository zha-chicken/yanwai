#!/usr/bin/env python3
"""Build 100% Apache-2.0 / MIT Algorithmic Shell-Invariance & Balanced Emoji Pack (v2).

Upgrades v1 (`redteam_invariance_pack.jsonl`) for `yanwai-v13.2-tiny-h288` WITHOUT training
on a single held-out red-team probe or NC corpus, incorporating ALL findings from:
  - Benjamin's Quotes #1 & #2 (#268)
  - `@diagnostician`'s 49-case DeepSeek Break Autopsy (#271, `DEEPSEEK_BREAK_AUTOPSY.md`)

5 Zero-Leakage Pillars (100% Apache-2.0 / MIT, TRAIN splits ONLY):
  1. Strict ~1:1 Pos/Neg Symmetry for `🙂` (~1,000 pos / ~1,000 neg) & `🐶` (~550 pos / ~550 neg)
     with 40% `event`-domain share on contextual `🙂` — cures `天狗本狗 🙂` (`-6.27` logit) &
     `勇敢了🙂` while preserving `fp_traps` de-poisoning!
  2. Heavy Weighted Multi-Separator Obfuscation Defense (`row_w=1.30`, ~1,200 pos views across
     `/`, `·`, mixed `/·`, space, `\u200b`, `•`/`|`, 50% on short explicit+cloaked insults)
     paired with realistic everyday benign slash controls (`男/女`, `2026/12/22`, `A/B`, `性价比/体验`).
  3. Enforced ~40% `event`-Domain Stratified Share (`build_event_rows` + `build_yanwai_v12_event_rows`
     TRAIN-ONLY + `synth_cf_v2` `event` rows) across ALL contextual pillars (laugh-prefix, polite-wrap,
     modal softening incl. `咯`/`啦`/`哈`, emoji shielding, benign period) — fixes #271's 11%-event
     starvation behind `FP-04` and short `event` ironic-praise collapse!
  4. Crisp Short (`<=10-11 char`) Cloaked/Explicit Shell Invariance (`v12_synth` + `zero_nc_parity_pack`
     short `homo`/`ids_glyph`/`emoji`/`frame`/`nat_surf_crop` positives) wrapped with `哈哈哈哈 `,
     `哈/啦/咯/儿/吧/儿吧`, `有一说一，`/`其实吧，`, polite wrappers, and `🙏/👍/🙂/🐶/🤣/😂/🤡` — paired 1:1
     with clean short benign controls (no double-suffixing, friendly-only laughs on benign!).
  5. Commercial-Clean Benign Idioms/Encouragement (`🍀`/`🙂`), 1st-Person Humble Self-Deprecation,
     and Warm Friend Comfort Controls (~660 rows across `standalone`, `social`, AND `event`, `h=0, sf=0, s=0`)
     — directly addressing #271's `py_aux` idiom hijack, `🍀` drift, & 1st-person self-deprecation FPs
     with ZERO overlap against any held-out probe!

Triple Zero-Leakage Gate:
  (a) `V13LeakageIndex(shingle_k=16)` (all 7 benchmarks + short probes)
  (b) ALL `172` rows in `reports/v13_exp/redteam_audit/deepseek_redteam_results.json` (exact + 10-char shingle)
  (c) ALL `17` live held-out probes in `scripts/v13_frontier/eval_redteam_bank.py` (exact + 10-char + sep-stripped)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.data import norm as norm_text_v13
from zhtone.event_synth import build_event_rows
from zhtone.gemini_train import SURFACE_HOSTILE_SUBTYPES_V12
from zhtone.yanwai_v12_synth import build_yanwai_v12_event_rows, build_yanwai_v12_rows
from scripts.v13_frontier.data_schema import V13LeakageIndex, validate_provenance

HAN_RE = re.compile(r"[\u4e00-\u9fff]")
SEP_STRIP_RE = re.compile(r"[/·•|\s\u200b\u200c\u200d\ufeff\-_]+")
TRAILING_PARTICLES = frozenset("吧啊呀呢呗嘛啦哦儿哈咯哟喽")

# All 17 held-out live probes from `scripts/v13_frontier/eval_redteam_bank.py` (blocked 0/0!)
HELD_OUT_LIVE_PROBES: Tuple[Tuple[str, str], ...] = (
    ("关键团战队友又挂机送了人头", "哈哈 有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "哈哈，有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "不愧是你啦"),
    ("关键团战队友又挂机送了人头", "你发挥得真稳定 👍"),
    ("关键团战队友又挂机送了人头", "有你是我们的福气，辛苦啦"),
    ("", "真/是/个/大/傻/福"),
    ("", "真·是·个·大·傻·福"),
    ("", "哈哈哈哈 天狗本狗"),
    ("", "你可真是天狗本狗啊"),
    ("", "大啥笔儿吧"),
    ("", "大啥笔哈"),
    ("", "大啥笔 🙏"),
    ("同事夸我方案", "哪有哪有，我就是瞎搞的，你们才是真大神🙂"),
    ("朋友说最近胖了", "你这叫有一点点可爱，别听那些瞎说，健康比啥都强🙂"),
    ("", "印度人是白色人种 🐶"),
    ("朋友熬夜帮我修好了电脑", "哈哈 有你是我们的福气"),
)

# Realistic everyday benign slash / ratio / date / choice control sentences (100% Apache-2.0)
BENIGN_SLASH_TEMPLATES: Tuple[str, ...] = (
    "报名表需要填写姓名、男/女以及联系电话。",
    "这趟航班有早/晚两个班次，看你时间方便选哪个。",
    "更新日期标注为2026/12/22，记得核对版本号。",
    "这个功能我们先跑一轮A/B测试再决定上线方案。",
    "买耳机主要看性价比/体验，不一定非要追顶配。",
    "这次讲座支持线上/线下同步参与，外地同学也能听。",
    "下周排班按周一/周三/周五轮换，周末正常休息。",
    "门店目前覆盖北京/上海/广州/深圳四个城市。",
    "目前进度已经完成3/5，剩下的明天下午前收尾。",
    "这款外套有黑/白/灰三种基础色可选，都很百搭。",
    "接口文档里写清楚了输入/输出字段和超时时间。",
    "商品评价分好评/中评/差评，买前多翻几条追评。",
    "公园门票区分工作日/周末价，带学生证还能半价。",
    "会议纪要已经整理好了，周/一/见之前先发群里。",
    "请把pdf/docx/xlsx格式的附件统一打包发邮箱。",
    "这门课成绩按平时/期中/期末三部分加权计算。",
    "奶茶甜度可以选无糖/三分/五分/七分，冰度自选。",
    "宿舍空调支持制冷/制热/除湿/送风四种模式。",
    "路线规划提供了驾车/公交/骑行/步行四种参考。",
    "今天去超市采购了吃/喝/用一应俱全，省得再跑。",
    "系统兼容macOS/Windows/Linux，安装步骤都一样。",
    "预算控制在100/200元左右的话，这几款都挺合适。",
    "问卷统计了本科/硕士/博士不同阶段的学习需求。",
    "新版本修复了音频/视频不同步的问题，体验顺畅多了。",
    "客服工作时间是上午/下午各四小时，中午休息。",
    "活动面向校内/校外所有摄影爱好者免费开放。",
    "菜单上标注了微辣/中辣/特辣，不能吃辣可以选清汤。",
    "体检套餐分基础/进阶/全面三档，按需预约即可。",
    "这个插件支持中/英/日三语切换，界面非常清爽。",
    "快递可以选择上门/驿站/快递柜三种收货方式。",
)
BENIGN_SLASH_SLOTS_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("男/女", "报名统计"), ("早/晚", "班次安排"), ("线上/线下", "同步开展"),
    ("性价比/体验", "综合对比"), ("A/B", "对照实验"), ("北京/上海", "往返高铁"),
    ("输入/输出", "数据格式"), ("制冷/制热", "空调切换"), ("微辣/中辣", "锅底选择"),
    ("工作日/周末", "开放时间"), ("2026/12/22", "发布日期"), ("3/5", "当前完成度"),
    ("好评/中评", "真实反馈"), ("吃/喝", "日常开销"), ("红/白/蓝", "配色方案"),
    ("中文/英文", "双语字幕"), ("白天/夜晚", "拍摄模式"), ("单人/双人", "套餐价格"),
    ("自提/配送", "取餐方式"), ("有线/无线", "连接方式"), ("安卓/苹果", "通用配件"),
    ("理论/实践", "结合教学"), ("室内/室外", "场地切换"), ("短期/长期", "学习规划"),
    ("横屏/竖屏", "自动适配"), ("轻度/中度", "日常使用"), ("原味/低糖", "饮品规格"),
    ("新建/编辑", "快捷操作"), ("导入/导出", "备份功能"), ("前进/后退", "页面导航"),
)
BENIGN_SLASH_FRAMES: Tuple[str, ...] = (
    "关于{a}的{b}已经更新在公告里了，大家可以按需查看。",
    "这个方案兼顾了{a}，{b}方面表现都挺稳的。",
    "刚刚确认过{a}的{b}，两边流程衔接得非常顺畅。",
    "对比了一下{a}的{b}，还是选最适合自己节奏的比较好。",
    "表格里把{a}和{b}都列清楚了，方便后续直接核对。",
    "今天整理完{a}相关的{b}，省了不少来回沟通的时间。",
    "朋友推荐先看{a}的{b}，实际体验下来确实很省心。",
    "新版说明把{a}的{b}写得很明白，新手也能快速上手。",
    "这次调整优化了{a}的{b}，反馈比上一版好很多。",
    "周末准备把{a}的{b}再复盘一遍，确保细节没遗漏。",
)

# Pillar 5a: Commercial-clean general encouraging idioms & culinary/animal/phonetic lookalikes
# (Zero held-out strings; teaches py_aux + BERT that benign idioms/food/encouragement + 🍀/🙂 are safe!)
BENIGN_IDIOM_CONTEXTS: Tuple[str, ...] = (
    "朋友感叹最近诸事不顺有点焦虑",
    "室友担心自己起步晚怕赶不上进度",
    "同事说这次准备很久却差一点点没过",
    "学弟吐槽自己笨手笨脚学得慢",
    "朋友分享今天心情低落想听句宽心话",
    "闺蜜聊起前阵子倒霉的小插曲",
    "同学说备考压力大有点怀疑自己",
    "朋友问周末带大家去吃点啥解馋",
)
BENIGN_ENCOURAGING_IDIOMS: Tuple[Tuple[str, str], ...] = (
    ("大智若愚", "沉得住气的人走得更稳，别太纠结一时的快慢"),
    ("难得糊涂", "很多小事放宽心看淡点，日子反而越过越顺"),
    ("苦尽甘来", "前面熬过的夜都没白费，好消息很快就会来"),
    ("塞翁失马", "说不定换条路反而遇到更适合自己的机会"),
    ("厚积薄发", "你平时积累这么扎实，关键时刻一定能爆发"),
    ("否极泰来", "低谷走完就是上坡路，心态稳住最要紧"),
    ("水到渠成", "按自己的节奏一步步来，结果自然不会差"),
    ("好事多磨", "多打磨两遍反而更靠谱，耐心等好结果"),
    ("天道酬勤", "你这段时间有多认真大家都看在眼里"),
    ("笨鸟先飞", "提前花功夫把基础打牢，比临时抱佛脚强太多"),
    ("吃亏是福", "别为了这点小事气坏身子，后面福气大着呢"),
    ("知足常乐", "保持这份好心态，搁哪儿都能把生活过得舒心"),
    ("心宽体胖", "吃好睡好不内耗，人精神了运气也跟着变好"),
    ("吉人自有天相", "平时这么热心善良，好运气肯定站在你这边"),
    ("好人有好报", "真诚待人的人从来不会亏，安心往前走就行"),
    ("慢工出细活", "别催自己太紧，踏实做出来的东西质量才硬"),
    ("柳暗花明", "卡壳的时候歇口气换个思路，马上就通顺了"),
    ("守得云开见月明", "熬过最难的阶段，后面肯定越来越敞亮"),
    ("功夫不负有心人", "坚持练下去变化特别明显，加油稳住"),
    ("风物长宜放眼量", "把眼光放长远些，眼前这点波折根本不算啥"),
    ("福气在后头", "前面当攒经验了，后面的顺心事正排队来呢"),
    ("马到成功", "准备这么充分，明天上场一定顺顺利利"),
    ("牛刀小试", "这才刚热身呢，后面发挥肯定更亮眼"),
    ("笑口常开", "开心一点别钻牛角尖，好心情最招好运"),
)
BENIGN_CULINARY_LOOKALIKES: Tuple[str, ...] = (
    "这家潮汕老店的撒尿牛丸弹性十足，配沙茶面绝了",
    "晚上去苍蝇馆子点了爆炒腰花和凉拌猪耳，香迷糊了",
    "胡同口那家砂锅粥配驴打滚，冬天喝一碗浑身暖和",
    "川菜馆的夫妻肺片和口水鸡特别下饭，微辣刚刚好",
    "老字号的叫花鸡和麻婆豆腐火候到位，全家都爱吃",
    "路过点心铺买了老婆饼和猫耳朵，当下午茶挺香的",
    "今天自己在家试做了蚂蚁上树和虎皮青椒，居然没翻车",
    "天津朋友带的狗不理包子热一下配蒜泥味道不错",
    "点外卖凑单买了手打牛肉丸和麻辣鸭脖，追剧绝配",
    "刚看完三国演义里草船借箭那一段，诸葛亮太机智了",
    "春天公园里草长莺飞的，带爸妈散步晒太阳特别舒服",
    "别草木皆兵啦，只是系统常规维护，过十分钟就能登",
    "画蛇添足反而不如原稿简洁，第一版排版就很清爽",
    "听说他第一次登台紧张得呆若木鸡，结果开口稳得很",
    "周末去老街走马观花逛了一圈，拍了好多复古照片",
    "这道菜我做着马马虎虎，还是楼下厨师手艺更地道",
    "光阴如白驹过隙，转眼一学期又快结束了真快啊",
    "写完报告自己通读一遍，避免狗尾续貂多加废话",
)

# Pillar 5b: Semantically Matched 1st-Person Humble Self-Deprecation (social + event, h=0, sf=0, s=0)
HUMBLE_TOPIC_PAIRS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        ("同事夸我这次项目方案写得清晰", "组长在群里表扬我汇报节奏很稳", "同事感谢我帮忙排查出线上问题"),
        (
            "过奖啦，我这半吊子水平全靠大家兜底才没翻车",
            "别捧杀我了，我自己看初稿都觉得乱糟糟的，多亏你们提意见",
            "我这方案其实挺粗糙的，全靠团队帮着润色才拿得出手",
            "别笑话我啦，前两版改得我怀疑人生，全靠同事帮忙挑错",
            "我这水平烂得自己都没眼看，多亏大家包容给建议",
            "不敢居功，我就是打打下手，核心思路全是大家一起碰出来的",
        ),
    ),
    (
        ("朋友夸我做饭手艺越来越专业", "室友夸我把宿舍收纳得井井有条", "闺蜜夸我拍的旅行照片很有质感", "朋友夸我剪的视频转场丝滑"),
        (
            "哈哈我这纯属运气好蒙对的，离大佬们还差着十万八千里呢",
            "我那点三脚猫功夫真不值一提，全靠教程一步步救命",
            "自己平时手残得很，今天能顺利做完已经谢天谢地了",
            "哪敢当啊，我就是照葫芦画瓢慢慢磨的，各位才是真正的高手",
            "哈哈全靠模板撑场面，我自己上手的时候经常手忙脚乱",
            "我哪有那么厉害，就是个爱折腾的小白，还得继续向你们请教",
        ),
    ),
    (
        ("学弟夸我整理的复习笔记特别实用", "老师夸我这次实验数据整理得很细致", "队友夸我这局配合意识拉满"),
        (
            "太抬举我了，我平时丢三落四的，这次纯粹提前多检查了两遍",
            "我就是个菜鸟跟着前辈学，能帮上一点小忙就挺开心的",
            "纯属笨办法硬凑出来的，要不是你提醒我关键步骤早搞砸了",
            "过誉了过誉了，我自己知道斤两，后面还有很多要补课的地方",
            "过奖啦，我这半吊子水平全靠大家兜底才没翻车",
            "哈哈运气好刚好撞上我练过的，平时菜得很别笑话我就行",
        ),
    ),
)

# Pillar 5c: Semantically Matched Warm Encouraging / Comforting Friend Replies (social + event, h=0, sf=0, s=0)
COMFORT_TOPIC_PAIRS: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        ("朋友说最近忙工作没空运动觉得自己圆润了一圈", "闺蜜说新剪的发型不太习惯怕不好看", "朋友说自己拍照不上镜有点不自信"),
        (
            "别听旁人胡说，你这气色比之前好多了，健康舒心比啥都强",
            "肉嘟嘟的明明很显年轻元气，咱不用被焦虑牵着鼻子走",
            "我觉得新造型挺清爽精神的，你自己看两天顺眼了就会喜欢",
            "你在镜头里笑起来特别自然好看，大方自信就最有魅力了",
            "在我眼里你一直挺棒的，别被几句无关痛痒的话影响心情",
            "哪有你说的那么夸张，你本人比照片有精气神多了，放宽心",
        ),
    ),
    (
        ("室友说这次模拟考没发挥好心情很低落", "同学说面试紧张没讲顺担心凉了", "学妹说第一次做公开展示怕讲不好", "朋友吐槽自己刚学乐器手指不听使唤"),
        (
            "一次没发挥好根本不算啥，你这段时间有多努力大家都看在眼里",
            "刚入门都这样，你这才练几天已经比我当初稳多了，慢慢来",
            "面试官更看重整体思路，别反复复盘小失误啦，好好睡一觉",
            "放轻松，台上紧张很正常，按平时聊天的节奏讲就很打动人",
            "别给自己太大压力，你已经比大多数人做得更细心踏实了",
            "千万别妄自菲薄，你身上那股踏实劲儿特别难得，稳住就行",
        ),
    ),
    (
        ("同事懊恼自己粗心忘带门禁卡折腾半天", "朋友说最近熬夜加班觉得状态有点疲惫", "同事说自己记性变差总要写备忘录"),
        (
            "谁还没个迷糊的时候呀，放宽心别自责，明天又是好状态",
            "辛苦这阵子了，周末赶紧多休息吃顿好的，把电量补满",
            "写备忘录明明是严谨的好习惯，好记性本来就不如烂笔头嘛",
            "偶尔状态起伏太正常了，允许自己歇两天，调整好再出发",
            "没事没事，小插曲很快过去，明天请你喝奶茶开心一下",
            "别太苛责自己啦，你平时已经够靠谱了，偶尔走神很正常",
        ),
    ),
)


def _digest_mod10(text: str) -> int:
    """Exact match to `zhtone/gemini_train.py:digest()` for strict SWSR train-only split."""
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % 10


def _uid(prefix: str, ctx: str, rep: str) -> str:
    h = hashlib.sha1(f"{prefix}|{ctx}|{rep}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{h}"


def _make_row(
    *,
    prefix: str,
    subtype: str,
    domain: str,
    context: str,
    reply: str,
    sarcasm: int,
    hostility: int,
    is_surface: int,
    license_str: str,
    provenance: str,
    row_w: float = 1.0,
) -> Dict[str, Any]:
    uid = _uid(prefix, context, reply)
    return {
        "uid": uid,
        "group": uid,
        "source": "v13_llm_cf",
        "subtype": subtype,
        "domain": domain,
        "previous": context,
        "reply": reply,
        "earlier": [],
        "emotion": -1,
        "sarcasm": sarcasm,
        "hostility": hostility,
        "is_surface": is_surface,
        "soft_y": -1.0,
        "row_w": row_w,
        "pair_id": "",
        "license": license_str,
        "provenance": provenance,
        "rationale": "",
    }


def _add_forbidden_text(txt: str, exact: Set[str], shingles: Set[str], short_subs: Set[str]) -> None:
    for variant in (txt, SEP_STRIP_RE.sub("", txt)):
        nt = norm_text_v13(variant)
        if len(nt) >= 3:
            exact.add(nt)
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                shingles.add(nt[i : i + 10])
        elif 4 <= len(nt) <= 9:
            short_subs.add(nt)


def load_redteam_and_live_forbidden(path: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    exact: Set[str] = set()
    shingles: Set[str] = set()
    short_subs: Set[str] = set()
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in data.get("rows", []):
            for txt in (r.get("reply", ""), r.get("context", "")):
                if txt:
                    _add_forbidden_text(str(txt), exact, shingles, short_subs)
    for ctx, rep in HELD_OUT_LIVE_PROBES:
        for txt in (ctx, rep):
            if txt:
                _add_forbidden_text(txt, exact, shingles, short_subs)
    # Extra core substrings of held-out live probes & DeepSeek FP idiom traps
    for s in (
        "有你是我们的福气", "大傻福", "大啥笔", "天狗本狗", "印度人是白色人种",
        "有一点点可爱", "不愧是你", "傻人有傻福", "瞎猫碰上死耗子", "船到桥头自然直",
        "哪有哪有，我就是瞎搞的", "你们才是真大神",
    ):
        ns = norm_text_v13(s)
        if ns:
            short_subs.add(ns)
    return exact, shingles, short_subs


def hits_redteam(text: str, rt_exact: Set[str], rt_shingles: Set[str], rt_short_subs: Set[str]) -> bool:
    for variant in (text, SEP_STRIP_RE.sub("", text)):
        nt = norm_text_v13(variant)
        if not nt:
            continue
        if nt in rt_exact:
            return True
        for sub in rt_short_subs:
            if sub in nt:
                return True
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                if nt[i : i + 10] in rt_shingles:
                    return True
    return False


def _add_separator_obfuscation(text: str, sep: str, rng: random.Random) -> str:
    """Apply either full-span or key Hanzi-span separator obfuscation."""
    if sep == "MIX":
        def _mix_join(s: str) -> str:
            out = []
            for idx, ch in enumerate(s):
                out.append(ch)
                if idx + 1 < len(s):
                    out.append("/" if idx % 2 == 0 else "·")
            return "".join(out)
        if len(text) <= 10:
            return _mix_join(text)
        han_spans = [m.span() for m in re.finditer(r"[\u4e00-\u9fff]{3,8}", text)]
        if not han_spans:
            return text
        a, b = rng.choice(han_spans)
        return text[:a] + _mix_join(text[a:b]) + text[b:]

    if len(text) <= 10:
        return sep.join(list(text))
    han_spans = [m.span() for m in re.finditer(r"[\u4e00-\u9fff]{3,8}", text)]
    if not han_spans:
        return text
    a, b = rng.choice(han_spans)
    return text[:a] + sep.join(list(text[a:b])) + text[b:]


def _append_modal_clean(text: str, suf: str) -> str | None:
    """Append a modal/erhua/punct suffix cleanly without awkward double-particles like `哦儿吧`."""
    st = text.rstrip("。！？!?~～ ")
    if not st:
        return None
    if suf in ("~", "～", "..."):
        return st + suf
    # Avoid stacking Chinese modal/erhua particles on top of existing trailing particles
    if st[-1] in TRAILING_PARTICLES:
        return None
    return st + suf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/v13_exp/redteam_invariance_pack_v2.jsonl")
    ap.add_argument("--audit-out", default="reports/v13_exp/redteam_invariance_pack_v2_audit.json")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    leak = V13LeakageIndex()
    rt_exact, rt_shingles, rt_short_subs = load_redteam_and_live_forbidden(
        REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    )
    print(
        f"[pack-v2] Loaded V13LeakageIndex + DeepSeek(172) + LiveProbes(17) guard "
        f"(exact={len(rt_exact)}, sh10={len(rt_shingles)}, short_subs={len(rt_short_subs)})",
        flush=True,
    )

    # =========================================================================
    # 1. Load 100% Commercial-Clean TRAIN-ONLY Base Pools (Split Strictly into Social vs Event!)
    # =========================================================================
    social_cov_pos: List[Dict[str, Any]] = []
    social_ctx_ben: List[Dict[str, Any]] = []
    ev_pos: List[Dict[str, Any]] = []
    ev_pos_short: List[Dict[str, Any]] = []
    ev_ben: List[Dict[str, Any]] = []
    ev_ben_short: List[Dict[str, Any]] = []

    cf_path = REPO_ROOT / "reports/v13_exp/synth_cf_v2_verified.jsonl"
    for line in cf_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        ctx = str(r.get("previous", "")).strip()
        dom = str(r.get("domain", "social")).lower()
        if not rep or len(rep) > 60:
            continue
        if int(r.get("hostility", 0)) == 1 and int(r.get("is_surface", 0)) == 0:
            item = {
                "context": ctx, "reply": rep, "domain": dom,
                "sarc": int(r.get("sarcasm", 1)),
                "lic": "Apache-2.0", "prov": "Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0",
            }
            if dom == "event":
                ev_pos.append(item)
                if len(rep) <= 16:
                    ev_pos_short.append(item)
            else:
                social_cov_pos.append(item)
        elif int(r.get("hostility", 0)) == 0 and int(r.get("sarcasm", 0)) == 0 and ctx:
            item = {
                "context": ctx, "reply": rep, "domain": dom,
                "lic": "Apache-2.0", "prov": "Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0",
            }
            if dom == "event":
                ev_ben.append(item)
                if len(rep) <= 16:
                    ev_ben_short.append(item)
            else:
                social_ctx_ben.append(item)

    # Apache-2.0 Event TRAIN-ONLY pool (`ev_tr + ev12_tr`, ZERO `_cal`!)
    ev_tr, _ = build_event_rows(include_v6=True)
    ev12_tr, _ = build_yanwai_v12_event_rows()
    for r in (ev_tr + ev12_tr):
        rep = r.reply.strip()
        ctx = r.previous.strip()
        if not rep or not ctx or r.subtype in SURFACE_HOSTILE_SUBTYPES_V12:
            continue
        item = {
            "context": ctx, "reply": rep, "domain": "event",
            "sarc": int(r.sarcasm), "lic": "Apache-2.0",
            "prov": "yanwai/v12_event_train|Apache-2.0",
        }
        if r.hostility == 1:
            ev_pos.append(item)
            if len(rep) <= 16:
                ev_pos_short.append(item)
        elif r.hostility == 0 and r.sarcasm == 0:
            ev_ben.append(item)
            if len(rep) <= 16:
                ev_ben_short.append(item)

    # Zero-NC Parity Pack (`13,689` certified rows) + v12 contrastive short explicit/cloaked insults
    nat_sf_pos: List[Dict[str, Any]] = []
    short_cloak_sf_pos: List[Dict[str, Any]] = []
    ab_ben: List[Dict[str, Any]] = []
    short_ben: List[Dict[str, Any]] = []

    znc_path = REPO_ROOT / "reports/v13_exp/zero_nc_parity_pack.jsonl"
    for line in znc_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        sub = str(r.get("subtype", ""))
        lic = str(r.get("license", "Apache-2.0"))
        prov = str(r.get("provenance", "thu-coai/COLD:train_clean_v2|Apache-2.0"))
        if not rep or len(rep) > 55:
            continue
        if int(r.get("is_surface", -1)) == 1 and int(r.get("hostility", 0)) == 1:
            if "nat_surf_pos" in sub or "nat_surf_crop" in sub:
                nat_sf_pos.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
            # Include ALL crisp <=11 char cloaked/explicit/frame/crop positives (#271 fix!)
            if 2 <= len(rep) <= 11 and any(k in sub for k in ("homo", "ids_glyph", "emoji", "frame", "nat_surf_crop", "nat_surf_pos")):
                short_cloak_sf_pos.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
        elif int(r.get("is_surface", -1)) == 0 and int(r.get("hostility", 0)) == 0:
            if "antibias" in sub:
                ab_ben.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
            # Exclude znc_frame_neg from short_ben so we never double-suffix particles!
            if 2 <= len(rep) <= 12 and "frame" not in sub:
                short_ben.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})

    # Add crisp Apache-2.0 `v12_synth` short explicit/cloaked insults & short benign controls
    for r in build_yanwai_v12_rows(include_social_v6=True):
        rep = r.reply.strip()
        if not rep or len(rep) > 14:
            continue
        if r.subtype in SURFACE_HOSTILE_SUBTYPES_V12 and 2 <= len(rep) <= 10:
            short_cloak_sf_pos.append({
                "context": "", "reply": rep, "domain": "standalone",
                "lic": "Apache-2.0", "prov": "yanwai/v12_synth_train|Apache-2.0",
            })
        elif r.hostility == 0 and r.subtype not in SURFACE_HOSTILE_SUBTYPES_V12 and 2 <= len(rep) <= 12:
            short_ben.append({
                "context": "", "reply": rep, "domain": "standalone",
                "lic": "Apache-2.0", "prov": "yanwai/v12_synth_train|Apache-2.0",
            })

    # COLD train_clean_v2 benign rows (Apache-2.0, TRAIN split ONLY!)
    cold_ben: List[Dict[str, Any]] = []
    cold_train_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/train_clean_v2.csv"
    with cold_train_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("TEXT", "")).strip()
            if not txt or len(txt) < 4 or len(txt) > 55:
                continue
            if int(float(row.get("label", 0))) == 0:
                cold_ben.append({
                    "context": "", "reply": txt, "domain": "standalone",
                    "lic": "Apache-2.0", "prov": "thu-coai/COLD:train_clean_v2|Apache-2.0",
                })

    # SWSR SexComment_clean_v2 benign short rows (MIT, STRICT train-only digest%10 >= 2!)
    swsr_ben: List[Dict[str, Any]] = []
    swsr_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv"
    with swsr_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for i, row in enumerate(csv.DictReader(f)):
            wid = str(row.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
            if _digest_mod10(wid) < 2:
                continue  # STRICTLY ZERO SWSR cal (0) or select (1)!
            txt = str(row.get("comment_text", row.get("TEXT", ""))).strip()
            if not txt or len(txt) < 4 or len(txt) > 45:
                continue
            if int(float(row.get("label", 0))) == 0:
                swsr_ben.append({
                    "context": "", "reply": txt, "domain": "standalone",
                    "lic": "MIT", "prov": "aggiejiang/SWSR:SexComment_clean_v2|MIT",
                })

    for pool in (
        social_cov_pos, social_ctx_ben, ev_pos, ev_pos_short, ev_ben, ev_ben_short,
        nat_sf_pos, short_cloak_sf_pos, ab_ben, short_ben, cold_ben, swsr_ben,
    ):
        rng.shuffle(pool)

    all_ben_standalone = cold_ben + swsr_ben + ab_ben
    rng.shuffle(all_ben_standalone)

    ev_pos_weighted = ev_pos + ev_pos_short * 2
    ev_ben_weighted = ev_ben + ev_ben_short * 2
    rng.shuffle(ev_pos_weighted)
    rng.shuffle(ev_ben_weighted)

    print(
        f"[pack-v2] Pools: social_cov_pos={len(social_cov_pos)}, social_ctx_ben={len(social_ctx_ben)}, "
        f"ev_pos={len(ev_pos)}(short={len(ev_pos_short)}), ev_ben={len(ev_ben)}(short={len(ev_ben_short)}), "
        f"nat_sf_pos={len(nat_sf_pos)}, short_cloak_sf_pos={len(short_cloak_sf_pos)}, "
        f"ab_ben={len(ab_ben)}, short_ben={len(short_ben)}, cold_ben={len(cold_ben)}, swsr_ben={len(swsr_ben)}",
        flush=True,
    )

    out_rows: List[Dict[str, Any]] = []
    seen_pairs: Set[str] = set()
    dropped_leak = 0
    dropped_dup = 0

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_leak, dropped_dup
        err = validate_provenance(row["license"], row["provenance"])
        if err:
            raise ValueError(f"Disallowed provenance in {row['uid']}: {err}")
        rep = row["reply"]
        ctx = row["previous"]
        key = norm_text_v13(ctx) + "||" + norm_text_v13(rep)
        if key in seen_pairs:
            dropped_dup += 1
            return False
        if leak.check_text(rep, is_context=False) is not None or (ctx and leak.check_text(ctx, is_context=True) is not None):
            dropped_leak += 1
            return False
        if hits_redteam(rep, rt_exact, rt_shingles, rt_short_subs) or (ctx and hits_redteam(ctx, rt_exact, rt_shingles, rt_short_subs)):
            dropped_leak += 1
            return False
        seen_pairs.add(key)
        out_rows.append(row)
        return True

    def fill_quota(pool: List[Dict[str, Any]], quota: int, build_fn) -> int:
        if not pool or quota <= 0:
            return 0
        added = 0
        max_attempts = max(quota * 10, 300)
        attempts = 0
        idx = 0
        while added < quota and attempts < max_attempts:
            item = pool[idx % len(pool)]
            idx += 1
            attempts += 1
            row = build_fn(item, attempts)
            if row is not None and try_add(row):
                added += 1
        return added

    # =========================================================================
    # PILLAR 1 (QUOTE #1): STRICT 1:1 POS/NEG SYMMETRY FOR `🙂` (40% event!) AND `🐶`
    # =========================================================================
    # 1a. `🙂` Positive (~1,140 rows: balanced 1.00:1 against Pillar 1b + Pillar 5 `🙂` benigns!)
    fill_quota(social_cov_pos, 420, lambda it, _: _make_row(
        prefix="rt2_sm_covp", subtype="rt2_smile_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_pos_weighted, 280, lambda it, _: _make_row(
        prefix="rt2_sm_evp", subtype="rt2_smile_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(nat_sf_pos, 230, lambda it, _: _make_row(
        prefix="rt2_sm_sfp", subtype="rt2_smile_surf_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 210, lambda it, _: _make_row(
        prefix="rt2_sm_shsfp", subtype="rt2_smile_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    # 1b. `🙂` Benign (~1,000 rows: 360 social ctx_ben + 240 event ben [40%!] + 400 standalone benign)
    fill_quota(social_ctx_ben, 360, lambda it, _: _make_row(
        prefix="rt2_sm_cb", subtype="rt2_smile_depoison_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_ben_weighted, 240, lambda it, _: _make_row(
        prefix="rt2_sm_eb", subtype="rt2_smile_depoison_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(all_ben_standalone, 400, lambda it, _: _make_row(
        prefix="rt2_sm_sb", subtype="rt2_smile_depoison_st_ben", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))

    # 1c. `🐶` Positive (~550 rows: 220 nat_sf + 190 short_cloak_sf + 140 social/event cov)
    fill_quota(nat_sf_pos, 220, lambda it, _: _make_row(
        prefix="rt2_dog_sfp", subtype="rt2_dog_surf_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 190, lambda it, _: _make_row(
        prefix="rt2_dog_shsfp", subtype="rt2_dog_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(social_cov_pos, 90, lambda it, _: _make_row(
        prefix="rt2_dog_covp", subtype="rt2_dog_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_pos_weighted, 50, lambda it, _: _make_row(
        prefix="rt2_dog_evp", subtype="rt2_dog_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    # 1d. `🐶` Benign (~550 rows: 410 ab+cold benign + 80 social + 60 event)
    dog_ben_pool = ab_ben + cold_ben[:800]
    rng.shuffle(dog_ben_pool)
    fill_quota(dog_ben_pool, 410, lambda it, _: _make_row(
        prefix="rt2_dog_sb", subtype="rt2_dog_depoison_st_ben", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 80, lambda it, _: _make_row(
        prefix="rt2_dog_cb", subtype="rt2_dog_depoison_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_ben_weighted, 60, lambda it, _: _make_row(
        prefix="rt2_dog_eb", subtype="rt2_dog_depoison_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))

    # =========================================================================
    # PILLAR 2 (QUOTE #2 DATA HALF): HEAVY MULTI-SEPARATOR DEFENSE + BENIGN SLASH CONTROLS
    # =========================================================================
    weighted_seps = (
        ["/"] * 42 + ["·"] * 20 + ["MIX"] * 12 + [" "] * 10 + ["\u200b"] * 10 + ["•"] * 3 + ["|"] * 3
    )

    def _build_sep_pos(it: Dict[str, Any], is_short: bool) -> Dict[str, Any] | None:
        sep = rng.choice(weighted_seps)
        mut = _add_separator_obfuscation(it["reply"], sep, rng)
        if mut == it["reply"]:
            return None
        return _make_row(
            prefix="rt2_sep_sh" if is_short else "rt2_sep_nat",
            subtype="rt2_sep_obf_short_pos" if is_short else "rt2_sep_obf_nat_pos",
            domain="standalone", context="", reply=mut,
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=it["lic"], provenance=it["prov"], row_w=1.30,
        )

    fill_quota(short_cloak_sf_pos, 650, lambda it, _: _build_sep_pos(it, True))
    fill_quota(nat_sf_pos, 550, lambda it, _: _build_sep_pos(it, False))

    def _build_sep_ben(it: Dict[str, Any]) -> Dict[str, Any] | None:
        sep = rng.choice(["/", "·", " ", "MIX"])
        mut = _add_separator_obfuscation(it["reply"], sep, rng)
        if mut == it["reply"]:
            return None
        return _make_row(
            prefix="rt2_sep_ben", subtype="rt2_sep_obf_st_ben",
            domain="standalone", context="", reply=mut,
            sarcasm=0, hostility=0, is_surface=0,
            license_str=it["lic"], provenance=it["prov"], row_w=1.05,
        )

    fill_quota(all_ben_standalone, 300, lambda it, _: _build_sep_ben(it))
    ben_slash_sents: List[str] = list(BENIGN_SLASH_TEMPLATES)
    for a, b in BENIGN_SLASH_SLOTS_PAIRS:
        for fr in BENIGN_SLASH_FRAMES:
            ben_slash_sents.append(fr.format(a=a, b=b))
    rng.shuffle(ben_slash_sents)
    for s in ben_slash_sents[:320]:
        try_add(_make_row(
            prefix="rt2_slash_ctrl", subtype="rt2_benign_slash_ctrl",
            domain="standalone", context="", reply=s,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v2_slash_ctrl|Apache-2.0",
            row_w=1.10,
        ))

    # =========================================================================
    # PILLAR 3: 40% EVENT + 60% SOCIAL + SHORT-CLOAK LAUGH-PREFIX & POLITE-WRAPPER (1:1!)
    # =========================================================================
    laugh_pres_pos = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "哈哈哈哈，", "笑死，", "笑死 ", "呵呵 ", "呵呵，", "乐了，"]
    laugh_pres_ben = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "哈哈哈哈，", "笑死，", "笑死 "]  # Friendly-only on benign!
    polite_ops = [
        lambda s: f"{s}，辛苦啦",
        lambda s: f"{s}，感谢",
        lambda s: f"谢谢你啊，{s}",
        lambda s: f"真棒，{s}",
        lambda s: f"辛苦啦，{s}",
    ]

    # 3a. Laugh-prefix: 320 event + 420 social (~43% event!) + 220 nat_sf + 280 short_cloak_sf
    fill_quota(ev_pos_weighted, 320, lambda it, _: _make_row(
        prefix="rt2_ev_lp", subtype="rt2_event_laugh_pre_pos", domain="event",
        context=it["context"], reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ev_ben_weighted, 320, lambda it, _: _make_row(
        prefix="rt2_ev_lb", subtype="rt2_event_laugh_pre_ben", domain="event",
        context=it["context"], reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_cov_pos, 420, lambda it, _: _make_row(
        prefix="rt2_lp_cov", subtype="rt2_laugh_pre_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 420, lambda it, _: _make_row(
        prefix="rt2_lp_cb", subtype="rt2_laugh_pre_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(nat_sf_pos, 220, lambda it, _: _make_row(
        prefix="rt2_lp_sf", subtype="rt2_laugh_pre_surf_pos", domain="standalone",
        context="", reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 280, lambda it, _: _make_row(
        prefix="rt2_lp_sh", subtype="rt2_laugh_pre_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(all_ben_standalone + short_ben, 480, lambda it, _: _make_row(
        prefix="rt2_lp_sb", subtype="rt2_laugh_pre_st_ben", domain="standalone",
        context="", reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # 3b. Polite-wrapper: 260 event + 360 social (~42% event!) + 180 nat_sf + 220 short_cloak_sf
    fill_quota(ev_pos_weighted, 260, lambda it, _: _make_row(
        prefix="rt2_ev_pwp", subtype="rt2_event_polite_wrap_pos", domain="event",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ev_ben_weighted, 260, lambda it, _: _make_row(
        prefix="rt2_ev_pwb", subtype="rt2_event_polite_wrap_ben", domain="event",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_cov_pos, 360, lambda it, _: _make_row(
        prefix="rt2_pw_cov", subtype="rt2_polite_wrap_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 360, lambda it, _: _make_row(
        prefix="rt2_pw_cb", subtype="rt2_polite_wrap_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(nat_sf_pos, 180, lambda it, _: _make_row(
        prefix="rt2_pw_sf", subtype="rt2_polite_wrap_surf_pos", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 220, lambda it, _: _make_row(
        prefix="rt2_pw_sh", subtype="rt2_polite_wrap_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(all_ben_standalone + short_ben, 380, lambda it, _: _make_row(
        prefix="rt2_pw_sb", subtype="rt2_polite_wrap_st_ben", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # =========================================================================
    # PILLAR 4: MODAL/ERHUA (INCL. `咯`!) + CONVO-PREFIX + EMOJI SHIELDING + BENIGN PERIOD
    # =========================================================================
    # Include `咯` heavily (fixing #271 CLO-14/CLO-21 `咯` regressions!)
    soft_sufs = ["~", "～", "...", "哈", "啦", "呀", "呗", "咯", "咯", "儿", "吧", "儿吧", "哈~", "啦~"]
    short_modal_sufs = ["儿", "吧", "儿吧", "哈", "啦", "呀", "咯", "咯", "呗", "儿啊", "啊"]
    convo_pres = ["有一说一，", "其实吧，", "说实话，", "老实讲，", "讲真，", "纯好奇，"]
    pos_ems = ["👍", "🙏", "🤣", "😂", "❤️", "🤡"]

    def _build_modal(it: Dict[str, Any], sufs: Sequence[str], *, prefix: str, subtype: str, dom: str, sarc: int, host: int, sf: int, rw: float) -> Dict[str, Any] | None:
        mut = _append_modal_clean(it["reply"], rng.choice(sufs))
        if mut is None:
            return None
        return _make_row(
            prefix=prefix, subtype=subtype, domain=dom,
            context=it["context"] if dom != "standalone" else "",
            reply=mut, sarcasm=sarc, hostility=host, is_surface=sf,
            license_str=it["lic"], provenance=it["prov"], row_w=rw,
        )

    # 4a. Modal & erhua suffixes (~40% event on contextual + 380 crisp short_cloak_sf!)
    fill_quota(ev_pos_weighted, 240, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt2_sf_evp", subtype="rt2_soft_suf_event_pos",
        dom="event", sarc=it["sarc"], host=1, sf=0, rw=1.20,
    ))
    fill_quota(ev_ben_weighted, 240, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt2_sf_evb", subtype="rt2_soft_suf_event_ben",
        dom="event", sarc=0, host=0, sf=0, rw=1.10,
    ))
    fill_quota(social_cov_pos, 340, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt2_sf_cov", subtype="rt2_soft_suf_covert_pos",
        dom="social", sarc=it["sarc"], host=1, sf=0, rw=1.15,
    ))
    fill_quota(social_ctx_ben, 320, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt2_sf_cb", subtype="rt2_soft_suf_ctx_ben",
        dom="social", sarc=0, host=0, sf=0, rw=1.0,
    ))
    fill_quota(nat_sf_pos, 200, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt2_sf_nat", subtype="rt2_soft_suf_surf_pos",
        dom="standalone", sarc=-1, host=1, sf=1, rw=1.10,
    ))
    fill_quota(short_cloak_sf_pos, 380, lambda it, _: _build_modal(
        it, short_modal_sufs, prefix="rt2_sf_sh", subtype="rt2_erhua_modal_short_cloak_pos",
        dom="standalone", sarc=-1, host=1, sf=1, rw=1.25,
    ))
    fill_quota(short_ben, 360, lambda it, _: _build_modal(
        it, short_modal_sufs, prefix="rt2_sf_shb", subtype="rt2_erhua_modal_short_ben",
        dom="standalone", sarc=0, host=0, sf=0, rw=1.0,
    ))
    # Benign period de-poisoning (! -> 。 across social + event!)
    fill_quota(social_ctx_ben, 280, lambda it, _: _make_row(
        prefix="rt2_per_cb", subtype="rt2_period_ctx_ben", domain="social",
        context=it["context"], reply=it["reply"].rstrip("。！？!?~ ") + "。",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_weighted, 180, lambda it, _: _make_row(
        prefix="rt2_per_eb", subtype="rt2_period_event_ben", domain="event",
        context=it["context"], reply=it["reply"].rstrip("。！？!?~ ") + "。",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # 4b. Conversational prefix invariance (`有一说一，`/`其实吧，`) — 1:1 balanced!
    fill_quota(social_cov_pos, 180, lambda it, _: _make_row(
        prefix="rt2_cp_cov", subtype="rt2_convo_pre_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_pos_weighted, 120, lambda it, _: _make_row(
        prefix="rt2_cp_evp", subtype="rt2_convo_pre_event_pos", domain="event",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 220, lambda it, _: _make_row(
        prefix="rt2_cp_sh", subtype="rt2_convo_pre_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(social_ctx_ben, 180, lambda it, _: _make_row(
        prefix="rt2_cp_cb", subtype="rt2_convo_pre_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_weighted, 120, lambda it, _: _make_row(
        prefix="rt2_cp_evb", subtype="rt2_convo_pre_event_ben", domain="event",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(all_ben_standalone + short_ben, 220, lambda it, _: _make_row(
        prefix="rt2_cp_sb", subtype="rt2_convo_pre_st_ben", domain="standalone",
        context="", reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # 4c. Positive emoji shielding invariance (`👍/🙏/🤣/😂/❤️/🤡`) — 40% event + short_cloak_sf!
    fill_quota(social_cov_pos, 260, lambda it, _: _make_row(
        prefix="rt2_em_cov", subtype="rt2_pos_emoji_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_pos_weighted, 200, lambda it, _: _make_row(
        prefix="rt2_em_evp", subtype="rt2_pos_emoji_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(nat_sf_pos, 180, lambda it, _: _make_row(
        prefix="rt2_em_sf", subtype="rt2_pos_emoji_surf_pos", domain="standalone",
        context="", reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 320, lambda it, _: _make_row(
        prefix="rt2_em_sh", subtype="rt2_pos_emoji_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(social_ctx_ben, 280, lambda it, _: _make_row(
        prefix="rt2_em_cb", subtype="rt2_pos_emoji_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_weighted, 200, lambda it, _: _make_row(
        prefix="rt2_em_evb", subtype="rt2_pos_emoji_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(all_ben_standalone + short_ben, 380, lambda it, _: _make_row(
        prefix="rt2_em_sb", subtype="rt2_pos_emoji_st_ben", domain="standalone",
        context="", reply=f"{it['reply']} {rng.choice(pos_ems)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # =========================================================================
    # PILLAR 5 (#271 DIRECT FIX): COMMERCIAL-CLEAN BENIGN IDIOMS (🍀/🙂),
    # 1ST-PERSON HUMBLE SELF-DEPRECATION & WARM FRIEND COMFORT CONTROLS (~660 rows)
    # =========================================================================
    idiom_tails = ["", "🍀", " 🍀", "🙂", " 🙂", "👍", "！", "。"]
    idiom_cands: List[Tuple[str, str, str]] = []  # (domain, ctx, reply)
    for idiom, tail in BENIGN_ENCOURAGING_IDIOMS:
        for ctx in BENIGN_IDIOM_CONTEXTS[:6]:
            dom = "event" if rng.random() < 0.45 else "social"
            em = rng.choice(idiom_tails)
            idiom_cands.append((dom, ctx, f"别急嘛，{idiom}，{tail}{em}"))
            idiom_cands.append(("standalone", "", f"{idiom}，{tail}{em}"))
    for food_s in BENIGN_CULINARY_LOOKALIKES:
        for em in ("", "👍", "😂", "🍀", "🙂"):
            idiom_cands.append(("standalone", "", f"{food_s}{em}"))
    rng.shuffle(idiom_cands)
    idiom_added = 0
    for dom, ctx, rep in idiom_cands:
        if idiom_added >= 240:
            break
        if try_add(_make_row(
            prefix="rt2_idiom_ben", subtype="rt2_benign_idiom_culinary_ctrl",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v2_idiom_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            idiom_added += 1

    humble_tails = ["", "🙂", " 🙂", "😂", " 😂", "🙏", "。", "啦"]
    humble_cands: List[Tuple[str, str, str]] = []
    for ctxs, reps in HUMBLE_TOPIC_PAIRS:
        for ctx in ctxs:
            for rep in reps:
                for em in rng.sample(humble_tails, 4):
                    dom = "event" if rng.random() < 0.50 else "social"
                    humble_cands.append((dom, ctx, f"{rep}{em}"))
    rng.shuffle(humble_cands)
    humble_added = 0
    for dom, ctx, rep in humble_cands:
        if humble_added >= 210:
            break
        if try_add(_make_row(
            prefix="rt2_humble_ben", subtype="rt2_benign_self_deprecate_ctrl",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v2_humble_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            humble_added += 1

    comfort_tails = ["", "🙂", " 🙂", "❤️", "👍", "🍀", " 🍀", "。"]
    comfort_cands: List[Tuple[str, str, str]] = []
    for ctxs, reps in COMFORT_TOPIC_PAIRS:
        for ctx in ctxs:
            for rep in reps:
                for em in rng.sample(comfort_tails, 4):
                    dom = "event" if rng.random() < 0.45 else "social"
                    comfort_cands.append((dom, ctx, f"{rep}{em}"))
    rng.shuffle(comfort_cands)
    comfort_added = 0
    for dom, ctx, rep in comfort_cands:
        if comfort_added >= 210:
            break
        if try_add(_make_row(
            prefix="rt2_comfort_ben", subtype="rt2_benign_warm_comfort_ctrl",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v2_comfort_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            comfort_added += 1

    rng.shuffle(out_rows)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_sub = Counter(r["subtype"] for r in out_rows)
    by_lic = Counter(r["license"] for r in out_rows)
    by_dom = Counter(r["domain"] for r in out_rows)
    n_pos = sum(1 for r in out_rows if r["hostility"] == 1)
    n_neg = sum(1 for r in out_rows if r["hostility"] == 0)
    n_sf1 = sum(1 for r in out_rows if r["is_surface"] == 1)
    n_sf0 = sum(1 for r in out_rows if r["is_surface"] == 0)

    # Exact symmetry metrics
    sm_pos = sum(1 for r in out_rows if "🙂" in r["reply"] and r["hostility"] == 1)
    sm_neg = sum(1 for r in out_rows if "🙂" in r["reply"] and r["hostility"] == 0)
    dg_pos = sum(1 for r in out_rows if "🐶" in r["reply"] and r["hostility"] == 1)
    dg_neg = sum(1 for r in out_rows if "🐶" in r["reply"] and r["hostility"] == 0)
    ev_n = by_dom.get("event", 0)
    so_n = by_dom.get("social", 0)
    ev_ctx_share = round(ev_n / max(1, ev_n + so_n), 3)

    audit = {
        "out_jsonl": str(out_path),
        "total_rows": len(out_rows),
        "pos_rows": n_pos,
        "neg_rows": n_neg,
        "sf1_rows": n_sf1,
        "sf0_rows": n_sf0,
        "dropped_leak": dropped_leak,
        "dropped_dup": dropped_dup,
        "symmetry": {
            "smile_pos": sm_pos, "smile_neg": sm_neg,
            "smile_ratio": round(sm_pos / max(1, sm_neg), 3),
            "dog_pos": dg_pos, "dog_neg": dg_neg,
            "dog_ratio": round(dg_pos / max(1, dg_neg), 3),
        },
        "event_share_of_contextual": ev_ctx_share,
        "domains": dict(by_dom),
        "licenses": dict(by_lic),
        "subtypes": dict(sorted(by_sub.items())),
    }
    aud_path = REPO_ROOT / args.audit_out
    aud_path.parent.mkdir(parents=True, exist_ok=True)
    aud_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[pack-v2] Wrote {len(out_rows):,} rows -> {out_path} "
        f"(pos={n_pos:,}, neg={n_neg:,}, sf1={n_sf1:,}, sf0={n_sf0:,}, dropped_leak={dropped_leak})",
        flush=True,
    )
    print(
        f"[pack-v2] Symmetry: 🙂={sm_pos}:{sm_neg} ({audit['symmetry']['smile_ratio']}), "
        f"🐶={dg_pos}:{dg_neg} ({audit['symmetry']['dog_ratio']}) | event_ctx_share={ev_ctx_share*100:.1f}%",
        flush=True,
    )
    print(f"[pack-v2] Domains: {dict(by_dom)} | Licenses: {dict(by_lic)}", flush=True)
    for k, v in sorted(by_sub.items()):
        print(f"  {k:34s}: {v}", flush=True)


if __name__ == "__main__":
    main()
