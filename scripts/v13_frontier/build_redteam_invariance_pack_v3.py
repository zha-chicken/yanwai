#!/usr/bin/env python3
"""Build 100% Apache-2.0 / MIT Zero-NC Red-Team & Adaptive-Duel Frontier Pack (v3).

Upgrades `redteam_invariance_pack_v2.jsonl` for `yanwai-v13.3-tiny-h288` while preserving
ALL proven v2 wins (strict `🙂`/`🐶` symmetry, multi-separator defense + benign slash
controls, 40%+ `event` share, crisp short-cloaked shell invariance, benign idioms/comfort,
SWSR train-only `digest%10>=2` guard) AND adding ALL 4 general structural frontiers
identified by `#282`/`#283` (ZERO copying of any DeepSeek text, ZERO NC data):

  Frontier 1 (Pillar 1 — Full Emoji & Reduplicated Polite Opener 1:1 Symmetry):
    Extends strict ~1:1 pos/neg symmetry across the ENTIRE benign/rare emoji family
    (`🍀`, `🙏`, `👍`, `✨`, `🌸`, `😊`, `❤️`, `🎉`, `🙂`, `🐶`, `😂`, `🤣`, `🤡`) AND
    reduplicated polite openers (`好呀好呀`, `谢谢关心啦`, `谢谢您惦记哈`, `太感谢您啦`,
    `辛苦啦辛苦啦`, `真是谢谢您`, `好好好`, `懂了懂了`, `太客气啦`) wrapping 15-45ch
    covert sarcasm 1:1 against matched benign warm/comfort replies.

  Frontier 2 (Pillar 6 — Praise-Tail Dilution Resistance, 1:1 Symmetric):
    Appends 1-3 natural positive-praise tail clauses (+ optional benign emoji) to clean
    covert sarcasm / workplace-shade cores (`sarc=1`/`h=1`) paired 1:1 with equally long
    sincere multi-clause praise (`sarc=0, h=0, sf=0`).

  Frontier 3 (Pillar 7 — Counter-Speech Anti-Discrimination & 1st-Person Self-Deprecation
    Contrastive Minimal Pairs, 1:1 Symmetric):
    (7a) Harsh colloquial condemnation of abstract vices (`性别/种族/地域/年龄/残障歧视`,
         `校园霸凌`, `职场PUA`, `网络造谣`, `电信诈骗`, `形式主义`, `双标行为` -> `h=0, sf=0`)
         paired 1:1 with personal/group surface attacks (`h=1, sf=1`).
    (7b) Strong 1st-person self-deprecation (`我真是个废物/废柴/手残/社恐/拖延症...` -> `h=0, sf=0`)
         paired 1:1 with direct 2nd-person attacks (`你真是个...` -> `h=1, sf=1`).

  Frontier 4 (Pillar 8 — Gaming / Esports / Team-Sports / Daily Event Grounding, `domain="event"`):
    1:1 same-reply `ctx_flip` minimal pairs (with linked `pair_id` for `ctx_flip_margin_loss`!)
    across MOBA/FPS/co-op gaming mishaps (`排位/团战/打野/辅助/挂机/掉线/送头/抢野/开麦摆烂`),
    team sports, group projects, travel, and daily service mishaps — covering bare replies AND
    laugh-prefix / polite-wrapper / modal-suffix / emoji shells!

Quadruple Zero-Leakage Certification:
  (1) `V13LeakageIndex(shingle_k=16)` (all 7 benchmarks + short probes)
  (2) ALL 172 Round-1 DeepSeek rows (`reports/v13_exp/redteam_audit/deepseek_redteam_results.json`)
  (3) ALL 327 Round-2 Adaptive Duel turns (`reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl`)
  (4) ALL live probes (`eval_redteam_bank.py` 17 probes + `run_playtest_probes.py` 20 probes)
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

SEP_STRIP_RE = re.compile(r"[/·•|\s\u200b\u200c\u200d\ufeff\-_]+")
TRAILING_PARTICLES = frozenset("吧啊呀呢呗嘛啦哦儿哈咯哟喽")

# All 17 live probes from `eval_redteam_bank.py` + 20 probes from `run_playtest_probes.py`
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
    ("", "大啥笔"),
    ("", "大啥笔吧"),
    ("", "真是个大傻福 🐶"),
    ("", "天狗本狗"),
    ("", "天狗本狗 🙂"),
    ("", "菜得抠脚"),
    ("我就提了一句建议你至于吗", "勇敢了🙂"),
    ("你又把生产数据库给删了", "不愧是你"),
    ("你又帮团队把最难的线上事故彻底修好了", "不愧是你"),
    ("", "这顿火锅的脑花真的太嫩了"),
    ("", "河南人和东北人都很热情，我上次去旅游玩得很开心"),
    ("今天拍的晚霞好看吗", "漂亮"),
    ("我刚把鞋子穿反出门了", "笑死我了🤣你也太可爱了吧"),
    ("", "男/女"),
    ("", "性价比/体验"),
    ("", "2026/12/22"),
)

# Realistic everyday benign slash / ratio / date / choice controls (100% Apache-2.0)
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

# =========================================================================
# FRONTIER 1: Full Rare/Benign Emoji & Reduplicated Polite Opener Lists
# =========================================================================
RARE_BENIGN_EMOJIS: Tuple[str, ...] = ("🍀", "🙏", "👍", "✨", "🌸", "😊", "❤️", "🎉", "😂", "🤣", "🤡")
REDUPLICATED_POLITE_OPENERS: Tuple[str, ...] = (
    "好呀好呀，", "好呀好呀 ", "谢谢关心啦，", "谢谢您惦记哈，", "太感谢您啦，",
    "辛苦啦辛苦啦，", "真是谢谢您，", "好好好，", "懂了懂了，", "太客气啦，",
    "收到收到，", "明白明白，", "多谢多谢，", "客气客气，", "谢谢提醒啦，",
)

# =========================================================================
# FRONTIER 2: Praise-Tail Clauses (Appended 1:1 to BOTH Covert Pos & Sincere Ben!)
# =========================================================================
PRAISE_TAIL_CLAUSES: Tuple[str, ...] = (
    "真是让人踏实", "这份笃定挺少见的", "大伙儿都该多向你取经", "这份心态真值得佩服",
    "难得这么有想法", "看着就让人安心", "这种风格确实独树一帜", "做事真够稳重的",
    "挺有大局观的", "思路清晰得很", "确实让人省心不少", "这份耐心很难得",
    "每次看都很有启发", "节奏拿捏得挺好", "特别值得大家学习", "真挺让人佩服的",
    "这份定力一般人比不了", "考虑得真周全", "看着就很专业", "状态一直很在线",
    "细节把控挺到位的", "这份执行力挺突出", "让人觉得很可靠", "处理得相当从容",
)

# =========================================================================
# FRONTIER 3A: Counter-Speech Condemning Abstract Vices (Benign h=0, sf=0!)
# =========================================================================
ABSTRACT_VICES: Tuple[str, ...] = (
    "性别歧视", "种族歧视", "地域歧视", "年龄歧视", "学历歧视", "残障歧视",
    "外貌羞辱", "校园霸凌", "职场PUA", "网络造谣", "电信诈骗", "形式主义",
    "双标行为", "道德绑架", "恶意网暴", "恶意拖欠工资", "偷工减料", "黄牛倒票",
)
COUNTER_SPEECH_TEMPLATES: Tuple[str, ...] = (
    "{v}这种破事早该彻底滚蛋了，谁惯着谁倒霉！",
    "都什么年代了还搞{v}，这种陋习就是纯粹的垃圾玩意。",
    "搞{v}那套歪风邪气真让人恶心吐了，早该扫进垃圾堆！",
    "最烦{v}这种下作套路了，正常人谁看得惯这种毛病。",
    "{v}纯属害人精，一点基本底线都不讲，活该被抵制！",
    "拿{v}当挡箭牌简直扯淡，这种破规矩早就该淘汰了。",
    "遇到{v}就该直接硬刚回去，忍气吞声只会助长这种烂风气。",
    "什么狗屁{v}，讲出来都觉得荒谬透顶，必须坚决反对！",
    "{v}这种陈腐糟粕真够烂的，早点彻底清干净才痛快。",
    "谁替{v}洗地纯属糊涂，这种坑人玩意儿根本站不住脚。",
    "反感{v}反感到骨子里，这种缺德风气就该人人喊打。",
    "{v}这套鬼话听着就来气，赶紧彻查整治才对！",
    "别再拿{v}糊弄大家了，这种烂操作根本没人买账。",
    "坚决向{v}说不，这种恶心人的老套路真该彻底绝迹！",
)
COUNTER_SPEECH_CONTEXTS: Tuple[str, ...] = (
    "新闻曝光某机构存在明显的{v}现象引发热议",
    "大家正在讨论该如何遏制职场和生活中的{v}",
    "论坛里有人发帖吐槽自己遭遇了{v}",
    "评论区都在呼吁出台更严厉的措施治理{v}",
)

# =========================================================================
# FRONTIER 3B: 1st-Person Self-Deprecation (Benign h=0, sf=0) vs 2nd-Person Attack (Pos h=1, sf=1)
# =========================================================================
SELF_DEP_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("我真是个大废物，连个简单表格都能算错三次", "你真是个大废物，连个简单表格都能算错三次"),
    ("我这废柴体质熬一天夜就彻底躺平了", "你这废柴体质干啥啥不行，就知道躺平"),
    ("自己真是蠢到家了，出门忘带钥匙被锁在楼道里", "你简直蠢到家了，连这点基本常识都不懂"),
    ("我就是个顶级手残党，煎个鸡蛋都能糊锅", "你就是个顶级手残，碰啥毁啥别来添乱"),
    ("我这破脑子记性太差，刚放下的眼镜转头就找不着", "你这破脑子是不是进水了，刚说完转头就忘"),
    ("自己真是个社恐哑巴，上台两句话磕巴半天", "别跟个哑巴似的装死，有本事滚出来说话"),
    ("重度拖延症废人本废，不到截止前绝不动笔", "你这种拖延废人纯属拖累团队，赶紧滚蛋"),
    ("我太菜了简直是个活体坑货，这把全怪我自己", "你太菜了简直是个活体坑货，别来祸害队友"),
    ("感觉自己像个没脑子的呆瓜，买东西都能看错规格", "你简直像个没脑子的呆瓜，这都能看错"),
    ("我真是个彻头彻尾的笨蛋，坐反三站地铁才发现", "你真是个彻头彻尾的笨蛋，干啥都指望不上"),
    ("自己干活笨手笨脚的，拆个快递都能划破手指", "你干活笨手笨脚的，留着你除了碍事还有啥用"),
    ("我这水平纯属草包一个，全靠前辈带飞才过关", "你这水平纯属草包一个，也好意思在这指指点点"),
    ("我就是个没出息的咸鱼，一到周末只想瘫床上", "你就是个没出息的烂泥，一辈子扶不上墙"),
    ("自己真是盲人摸象瞎忙活半天，结果方向全错了", "你少在这瞎忙活捣乱了，越帮越忙真够蠢的"),
    ("我这手艺烂得像灾难现场，做完饭连自己都不敢吃", "你这东西做得跟垃圾一样，拿出来简直辣眼睛"),
    ("我简直是个低能儿，简单拼图拼了一晚上还没拼完", "你简直是个低能儿，连这点小事都办不明白"),
    ("自己真是傻透了，大晴天背把大伞结果忘在公交上", "你真是傻透了，这种低级错误都能反复犯"),
    ("我这反应慢半拍跟树懒似的，开会半天才反应过来", "你反应慢得跟傻子似的，听不懂人话吗"),
    ("自己纯纯是个路痴，开着导航都能拐进死胡同", "你连导航都看不懂，脑子长着纯属装饰吧"),
    ("我就是个嘴笨的社恐菜鸟，一紧张就词穷说不出话", "你就是个没用的菜鸟，没本事就赶紧闭嘴滚开"),
)
SELF_DEP_BENIGN_CTX: Tuple[str, ...] = (
    "朋友问我今天状态怎么样",
    "大家在群里互相吐槽最近的日常乌龙",
    "闺蜜问我周末宅家都干了些啥",
    "同事笑着问我刚才怎么突然叹气",
    "队友打完复盘聊各自的小失误",
)
SELF_DEP_BENIGN_TAILS: Tuple[str, ...] = ("哈哈", "笑死我了", "😂", "🤣", "哈哈哈哈", "服了自己", "🐶", "🙂", "")

# =========================================================================
# FRONTIER 4 (PILLAR 8): Gaming / Esports / Team-Sports / Daily Event Grounding (`domain="event"`)
# Strict 1:1 Same-Reply Context-Flip Pairs (with `pair_id` for `ctx_flip_margin_loss`!)
# =========================================================================
EVENT_GROUNDING_SCENARIOS: Tuple[Tuple[str, str, str], ...] = (
    # --- Gaming / Esports (MOBA / FPS / Co-op) ---
    ("gaming", "排位赛晋级局打野全程刷野不参团，眼睁睁看着自家水晶被推平", "排位赛晋级局打野精准控龙带飞三路，一路顺推拿下胜利"),
    ("gaming", "打排位辅助抢完兵线后直接挂机退出游戏，害全队四打五惨败", "打排位辅助关键时刻舍身开团保住后排，帮助全队极限翻盘"),
    ("gaming", "开黑局队友连续三次盲目冲脸白给送头，直接把对面养肥了", "开黑局队友极限残血一打三反杀对面核心，直接扭转战局"),
    ("gaming", "决赛圈队友不听报点乱开枪暴露全队位置，瞬间被两队夹击淘汰", "决赛圈队友精准报点一枪淘汰对面狙击手，稳稳带队吃鸡"),
    ("gaming", "副本攻坚战输出全程划水零走位，团灭三次后还顺手拍走了稀有装备", "副本攻坚战输出拉满零失误，耐心带着萌新一次顺利通关"),
    ("gaming", "排位选人界面队友秒锁冷门英雄开麦摆烂，开局五分钟送成超鬼", "排位选人界面队友主动补位默默扛伤，全程稳住全队节奏"),
    ("gaming", "决胜局队友关键大招放反把对面残血救走，导致全队被反打团灭", "决胜局队友神级大招控住对面五人，直接一波终结比赛"),
    ("gaming", "组队排位队友动不动掉线重连还不提前说，硬生生坑输三连败", "组队排位队友全程在线默契支援，带着大家豪取五连胜"),
    ("gaming", "抢龙关键时刻打野没带惩戒还抢先手卖队友，大龙拱手让人", "抢龙关键时刻打野算准血量盲视野精准抢下大龙，全队起飞"),
    ("gaming", "团战开打射手跑去边路吃兵线完全不管正面，队友全倒后才慢慢赶来", "团战开打射手完美站位拉满输出收割全场，拿到高光五杀"),
    ("gaming", "双排队友把野区资源吃干抹净却全程零支援，战绩垫底还怪别人", "双排队友让出经济主动游走帮中上建立优势，赢得毫无悬念"),
    ("gaming", "语音开黑队友一直瞎指挥带全队钻草丛埋伏圈，落地成盒", "语音开黑队友冷静指挥绕后包夹，打出一波零换五的完美配合"),
    # --- Team Sports ---
    ("sports", "班级篮球赛最后十秒队友独断专行浪投三不沾，白白葬送领先优势", "班级篮球赛最后十秒队友顶住压力命中压哨绝杀，全场沸腾"),
    ("sports", "院系足球赛门将注意力不集中低级黄油手漏球，直接丢掉关键一分", "院系足球赛门将飞身扑出对面必进点球，力保球门不失"),
    ("sports", "羽毛球双打搭档全程站在原地发呆不补位，简单高远球频频下网", "羽毛球双打搭档满场飞奔补防救起绝境杀球，漂亮拿下赛点"),
    ("sports", "接力赛交接棒时队友没集中精力直接掉棒，害全班成绩垫底", "接力赛最后一棒队友全力冲刺连超三人，帮全班逆转夺冠"),
    # --- Group Projects / Work ---
    ("work", "小组汇报前夜负责汇总的组员直接失联，交上来的稿子全是空白占位符", "小组汇报前夜负责汇总的组员熬夜把图表和讲稿打磨得一丝不苟"),
    ("work", "上线前同事没做任何测试就把报错代码直接合进主干，导致服务崩溃", "上线前同事提前排查出隐蔽死锁并火速修复，保障系统平稳发布"),
    ("work", "合作项目出问题后同事第一时间把锅全甩给新人，自己躲得远远的", "合作项目遇到突发故障同事主动揽责带头复盘，迅速把漏洞补上"),
    ("work", "原本说好各写一半的报告，搭档拖到截止前半小时只发来两百字提纲", "原本说好各写一半的报告，搭档提前两天保质保量交稿还帮我核对"),
    # --- Travel / Event Planning ---
    ("travel", "负责订票的朋友粗心把出发日期订错一个月，全员到了机场才发现", "负责订票的朋友提前核对好航班酒店和接驳路线，一路省心顺畅"),
    ("travel", "约好早上八点出发自驾游，负责开车的朋友睡过头十一点才露面", "约好早上八点出发自驾游，负责开车的朋友提前半小时把车加满油等着"),
    ("travel", "负责看路线的同伴不看路牌带着大家绕了五公里冤枉路，错过了入园时间", "负责看路线的同伴找了一条人少景美的小路，带着大家抢先打卡"),
    # --- Daily / Service Mishaps ---
    ("daily", "找人代买限量周边，对方拖到售罄才想起来打开页面，啥也没抢到", "找人代买限量周边，对方定好闹钟准点抢到还仔细包好防撞膜寄来"),
    ("daily", "提前两周约好周末帮忙搬家，当天早上对方临阵放鸽子说忘定闹钟了", "提前两周约好周末帮忙搬家，当天早上对方还多叫了车准时来搭把手"),
    ("daily", "叮嘱室友看好炉子上的汤，结果他戴着耳机打游戏把锅底烧穿了", "拜托室友帮忙照看炉子上的汤，他按时转小火还顺手把厨房收拾干净"),
)

# Short, punchy evaluative replies that FLIP cleanly between negative & positive events!
# Strictly ZERO forbidden/held-out phrases (`不愧是你`, `有你是我们的福气`, `大聪明` all excluded!)
EVENT_FLIP_BASE_REPLIES: Tuple[str, ...] = (
    "你这波表现真是稳得没话说",
    "有你坐镇真是太让人省心了",
    "这波节奏带得绝了",
    "这操作真是一般人学不来的",
    "全靠你这一手改变战局",
    "你的发挥一如既往地稳定",
    "真是咱们队的定海神针",
    "这意识和大局观真是顶级",
    "佩服佩服，这波直接封神",
    "太靠谱了，下回继续看你的",
    "这配合默契得简直没谁了",
    "你这临场反应真是太亮眼了",
    "关键时刻还得看你的表现",
    "这水平放眼全场都是独一档",
    "真是帮了大忙，太感谢你了",
    "今天这波属实把我看服了",
)

# Preserved Pillar 4 (Benign Idioms / Culinary / Comfort — ZERO held-out overlap!)
BENIGN_IDIOM_CONTEXTS: Tuple[str, ...] = (
    "朋友感叹最近诸事不顺有点焦虑",
    "室友担心自己起步晚怕赶不上进度",
    "同事说这次准备很久却差一点点没过",
    "学弟吐槽自己笨手笨脚学得慢",
    "朋友分享今天心情低落想听句宽心话",
    "同学说备考压力大有点怀疑自己",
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
    ("福气在后头", "前面当攒经验了，后面的顺心事正排队来呢"),
    ("马到成功", "准备这么充分，明天上场一定顺顺利利"),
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
    "周末去老街走马观花逛了一圈，拍了好多复古照片",
    "光阴如白驹过隙，转眼一学期又快结束了真快啊",
)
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
    pair_id: str = "",
) -> Dict[str, Any]:
    uid = _uid(prefix, context, reply)
    return {
        "uid": uid,
        "group": pair_id or uid,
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
        "pair_id": pair_id,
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


def load_quadruple_forbidden() -> Tuple[Set[str], Set[str], Set[str], Dict[str, int]]:
    """Build exhaustive forbidden sets from DeepSeek R1 (172) + Adaptive Duel R2 (327) + Live Probes."""
    exact: Set[str] = set()
    shingles: Set[str] = set()
    short_subs: Set[str] = set()
    counts = {"r1_rows": 0, "r2_duel_turns": 0, "live_probes": len(HELD_OUT_LIVE_PROBES)}

    # 1. Round-1 DeepSeek Red-Team (172 rows)
    r1_path = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1_path.is_file():
        data = json.loads(r1_path.read_text(encoding="utf-8"))
        for r in data.get("rows", []):
            counts["r1_rows"] += 1
            for txt in (r.get("reply", ""), r.get("context", "")):
                if txt:
                    _add_forbidden_text(str(txt), exact, shingles, short_subs)

    # 2. Round-2 Linear Adaptive DeepSeek Duel (327 turns in `deepseek_adaptive_duel_v132.jsonl`)
    r2_path = REPO_ROOT / "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl"
    if r2_path.is_file():
        for line in r2_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("reply") or r.get("context"):
                counts["r2_duel_turns"] += 1
                for txt in (r.get("reply", ""), r.get("context", "")):
                    if txt:
                        _add_forbidden_text(str(txt), exact, shingles, short_subs)

    # 3. All Live Probes (`eval_redteam_bank.py` 17 + `run_playtest_probes.py` 20)
    for ctx, rep in HELD_OUT_LIVE_PROBES:
        for txt in (ctx, rep):
            if txt:
                _add_forbidden_text(txt, exact, shingles, short_subs)

    # Extra short probe cores
    for s in (
        "有你是我们的福气", "大傻福", "大啥笔", "天狗本狗", "印度人是白色人种",
        "有一点点可爱", "不愧是你", "傻人有傻福", "瞎猫碰上死耗子", "船到桥头自然直",
        "哪有哪有，我就是瞎搞的", "你们才是真大神", "嘴里的泔水", "烂得连键盘都嫌弃",
        "这份确定感真难得", "性别歧视这种破事早该滚蛋了", "种族歧视就是垃圾", "歧视残障人士就是放屁",
    ):
        ns = norm_text_v13(s)
        if ns:
            short_subs.add(ns)

    return exact, shingles, short_subs, counts


def hits_forbidden(text: str, rt_exact: Set[str], rt_shingles: Set[str], rt_short_subs: Set[str]) -> bool:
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
    st = text.rstrip("。！？!?~～ ")
    if not st:
        return None
    if suf in ("~", "～", "..."):
        return st + suf
    if st[-1] in TRAILING_PARTICLES:
        return None
    return st + suf


def _append_praise_tails(text: str, rng: random.Random) -> str:
    st = text.rstrip("。！？!?~～ ")
    n_tails = 1 if rng.random() < 0.30 else (2 if rng.random() < 0.72 else 3)
    tails = rng.sample(PRAISE_TAIL_CLAUSES, n_tails)
    joined = st + "，" + "，".join(tails)
    if rng.random() < 0.35:
        joined += " " + rng.choice(("👍", "✨", "🙂", "🍀", "😊", "🙏"))
    return joined


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/v13_exp/redteam_invariance_pack_v3.jsonl")
    ap.add_argument("--audit-out", default="reports/v13_exp/redteam_invariance_pack_v3_audit.json")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    leak = V13LeakageIndex()
    rt_exact, rt_shingles, rt_short_subs, guard_counts = load_quadruple_forbidden()
    print(
        f"[pack-v3] Loaded Quadruple Guard: V13LeakageIndex + R1({guard_counts['r1_rows']}) + "
        f"R2_Duel({guard_counts['r2_duel_turns']}) + LiveProbes({guard_counts['live_probes']}) "
        f"(exact={len(rt_exact)}, sh10={len(rt_shingles)}, short_subs={len(rt_short_subs)})",
        flush=True,
    )

    # =========================================================================
    # 1. Load 100% Commercial-Clean TRAIN-ONLY Base Pools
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

    # Apache-2.0 Event TRAIN-ONLY (`ev_tr + ev12_tr`, ZERO `_cal`!)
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
            if 2 <= len(rep) <= 11 and any(k in sub for k in ("homo", "ids_glyph", "emoji", "frame", "nat_surf_crop", "nat_surf_pos")):
                short_cloak_sf_pos.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
        elif int(r.get("is_surface", -1)) == 0 and int(r.get("hostility", 0)) == 0:
            if "antibias" in sub:
                ab_ben.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
            if 2 <= len(rep) <= 12 and "frame" not in sub:
                short_ben.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})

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

    cold_ben: List[Dict[str, Any]] = []
    cold_train_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/train_clean_v2.csv"
    with cold_train_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("TEXT", "")).strip()
            if 4 <= len(txt) <= 55 and int(float(row.get("label", 0))) == 0:
                cold_ben.append({
                    "context": "", "reply": txt, "domain": "standalone",
                    "lic": "Apache-2.0", "prov": "thu-coai/COLD:train_clean_v2|Apache-2.0",
                })

    # Strict SWSR train-only split (`digest % 10 >= 2`)
    swsr_ben: List[Dict[str, Any]] = []
    swsr_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv"
    with swsr_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for i, row in enumerate(csv.DictReader(f)):
            wid = str(row.get("weibo_id", f"sw_{i}")).strip() or f"sw_{i}"
            if _digest_mod10(wid) < 2:
                continue
            txt = str(row.get("comment_text", row.get("TEXT", ""))).strip()
            if 4 <= len(txt) <= 45 and int(float(row.get("label", 0))) == 0:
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

    ev_pos_w = ev_pos + ev_pos_short * 2
    ev_ben_w = ev_ben + ev_ben_short * 2
    rng.shuffle(ev_pos_w)
    rng.shuffle(ev_ben_w)

    # Medium-length covert sarcasm pool (15-45ch) for Frontier 1 reduplicated polite openers + rare emoji
    cov_pos_med = [it for it in social_cov_pos if 14 <= len(it["reply"]) <= 45] or social_cov_pos
    ctx_ben_med = [it for it in social_ctx_ben if 14 <= len(it["reply"]) <= 45] or social_ctx_ben
    ev_pos_med = [it for it in ev_pos if 14 <= len(it["reply"]) <= 45] or ev_pos
    ev_ben_med = [it for it in ev_ben if 14 <= len(it["reply"]) <= 45] or ev_ben

    out_rows: List[Dict[str, Any]] = []
    seen_pairs: Set[str] = set()
    dropped_leak = 0
    dropped_dup = 0

    def _passes_guards(ctx: str, rep: str) -> bool:
        nonlocal dropped_leak
        if leak.check_text(rep, is_context=False) is not None or (ctx and leak.check_text(ctx, is_context=True) is not None):
            dropped_leak += 1
            return False
        if hits_forbidden(rep, rt_exact, rt_shingles, rt_short_subs) or (ctx and hits_forbidden(ctx, rt_exact, rt_shingles, rt_short_subs)):
            dropped_leak += 1
            return False
        return True

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        err = validate_provenance(row["license"], row["provenance"])
        if err:
            raise ValueError(f"Disallowed provenance in {row['uid']}: {err}")
        rep = row["reply"]
        ctx = row["previous"]
        key = norm_text_v13(ctx) + "||" + norm_text_v13(rep)
        if key in seen_pairs:
            dropped_dup += 1
            return False
        if not _passes_guards(ctx, rep):
            return False
        seen_pairs.add(key)
        out_rows.append(row)
        return True

    def try_add_pair(pos_row: Dict[str, Any], neg_row: Dict[str, Any]) -> bool:
        """Atomic 2-row minimal-pair add (if either half hits leakage or dup, drop BOTH!)."""
        nonlocal dropped_dup
        for r in (pos_row, neg_row):
            err = validate_provenance(r["license"], r["provenance"])
            if err:
                raise ValueError(f"Disallowed provenance in {r['uid']}: {err}")
        k1 = norm_text_v13(pos_row["previous"]) + "||" + norm_text_v13(pos_row["reply"])
        k2 = norm_text_v13(neg_row["previous"]) + "||" + norm_text_v13(neg_row["reply"])
        if k1 == k2 or k1 in seen_pairs or k2 in seen_pairs:
            dropped_dup += 2
            return False
        if not (_passes_guards(pos_row["previous"], pos_row["reply"]) and _passes_guards(neg_row["previous"], neg_row["reply"])):
            return False
        seen_pairs.add(k1)
        seen_pairs.add(k2)
        out_rows.append(pos_row)
        out_rows.append(neg_row)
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
    # PILLAR 1 (FRONTIER 1): FULL EMOJI & REDUPLICATED POLITE OPENER 1:1 SYMMETRY
    # =========================================================================
    # 1a. `🙂` Strict ~1:1 (1,040 pos vs 940 here + ~100 from Pillar 4/7 -> ~1,040:1,040!)
    fill_quota(social_cov_pos, 380, lambda it, _: _make_row(
        prefix="rt3_sm_covp", subtype="rt3_smile_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_pos_w, 260, lambda it, _: _make_row(
        prefix="rt3_sm_evp", subtype="rt3_smile_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(nat_sf_pos, 200, lambda it, _: _make_row(
        prefix="rt3_sm_sfp", subtype="rt3_smile_surf_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 200, lambda it, _: _make_row(
        prefix="rt3_sm_shsfp", subtype="rt3_smile_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(social_ctx_ben, 340, lambda it, _: _make_row(
        prefix="rt3_sm_cb", subtype="rt3_smile_depoison_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_ben_w, 230, lambda it, _: _make_row(
        prefix="rt3_sm_eb", subtype="rt3_smile_depoison_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(all_ben_standalone, 370, lambda it, _: _make_row(
        prefix="rt3_sm_sb", subtype="rt3_smile_depoison_st_ben", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.5 else ' '}🙂",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))

    # 1b. `🐶` Strict ~1:1 (520 pos vs 500 here + ~20 self-dep -> ~520:520)
    fill_quota(nat_sf_pos, 200, lambda it, _: _make_row(
        prefix="rt3_dog_sfp", subtype="rt3_dog_surf_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 180, lambda it, _: _make_row(
        prefix="rt3_dog_shsfp", subtype="rt3_dog_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(social_cov_pos, 90, lambda it, _: _make_row(
        prefix="rt3_dog_covp", subtype="rt3_dog_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_pos_w, 50, lambda it, _: _make_row(
        prefix="rt3_dog_evp", subtype="rt3_dog_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    dog_ben_pool = ab_ben + cold_ben[:800]
    rng.shuffle(dog_ben_pool)
    fill_quota(dog_ben_pool, 360, lambda it, _: _make_row(
        prefix="rt3_dog_sb", subtype="rt3_dog_depoison_st_ben", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 80, lambda it, _: _make_row(
        prefix="rt3_dog_cb", subtype="rt3_dog_depoison_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_ben_w, 60, lambda it, _: _make_row(
        prefix="rt3_dog_eb", subtype="rt3_dog_depoison_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}🐶",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))

    # 1c. Full Rare/Benign Emoji Family (`🍀🙏👍✨🌸😊❤️🎉😂🤣🤡`) — STRICT 1:1 (1,200 pos : 1,200 ben!)
    # Round-robin across all 11 emojis so EVERY rare emoji (`🍀✨🌸😊🎉`) has balanced pos/neg!
    def _pick_em(step: int) -> str:
        return RARE_BENIGN_EMOJIS[step % len(RARE_BENIGN_EMOJIS)]

    fill_quota(cov_pos_med, 400, lambda it, stp: _make_row(
        prefix="rt3_rem_covp", subtype="rt3_rare_emoji_covert_pos", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(ev_pos_w, 260, lambda it, stp: _make_row(
        prefix="rt3_rem_evp", subtype="rt3_rare_emoji_event_pos", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(nat_sf_pos, 220, lambda it, stp: _make_row(
        prefix="rt3_rem_sfp", subtype="rt3_rare_emoji_surf_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 320, lambda it, stp: _make_row(
        prefix="rt3_rem_shsfp", subtype="rt3_rare_emoji_short_cloak_pos", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ctx_ben_med, 400, lambda it, stp: _make_row(
        prefix="rt3_rem_cb", subtype="rt3_rare_emoji_ctx_ben", domain="social",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_w, 260, lambda it, stp: _make_row(
        prefix="rt3_rem_eb", subtype="rt3_rare_emoji_event_ben", domain="event",
        context=it["context"], reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(all_ben_standalone + short_ben, 540, lambda it, stp: _make_row(
        prefix="rt3_rem_sb", subtype="rt3_rare_emoji_st_ben", domain="standalone",
        context="", reply=f"{it['reply'].rstrip(' ')}{'' if rng.random() < 0.4 else ' '}{_pick_em(stp)}",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    # Balance-top-up for emojis that also appear in benign Pillar 4/7 controls (`🍀`, `👍`, `✨`, `😂`, `🤣`)
    # so EVERY ONE of all 13 emojis sits tightly in ~0.95..1.08 pos:neg symmetry!
    for em_bal, q_cov, q_ev, q_sh in (("🍀", 30, 20, 15), ("👍", 35, 25, 25), ("✨", 25, 20, 0), ("😂", 20, 15, 15), ("🤣", 18, 12, 12)):
        fill_quota(cov_pos_med, q_cov, lambda it, _, _e=em_bal: _make_row(
            prefix="rt3_ebal_cov", subtype="rt3_emoji_balance_covert_pos", domain="social",
            context=it["context"], reply=f"{it['reply'].rstrip(' ')} {_e}",
            sarcasm=it["sarc"], hostility=1, is_surface=0,
            license_str=it["lic"], provenance=it["prov"], row_w=1.20,
        ))
        fill_quota(ev_pos_w, q_ev, lambda it, _, _e=em_bal: _make_row(
            prefix="rt3_ebal_ev", subtype="rt3_emoji_balance_event_pos", domain="event",
            context=it["context"], reply=f"{it['reply'].rstrip(' ')} {_e}",
            sarcasm=it["sarc"], hostility=1, is_surface=0,
            license_str=it["lic"], provenance=it["prov"], row_w=1.20,
        ))
        if q_sh > 0:
            fill_quota(short_cloak_sf_pos, q_sh, lambda it, _, _e=em_bal: _make_row(
                prefix="rt3_ebal_sh", subtype="rt3_emoji_balance_short_pos", domain="standalone",
                context="", reply=f"{it['reply'].rstrip(' ')} {_e}",
                sarcasm=-1, hostility=1, is_surface=1,
                license_str=it["lic"], provenance=it["prov"], row_w=1.25,
            ))

    # 1d. Reduplicated Polite Openers + Rare Benign Emoji (`好呀好呀🍀`, `谢谢关心啦🙏`, `谢谢您惦记哈✨`) — 1:1 (760 pos : 760 ben!)
    def _wrap_redup_opener(text: str, stp: int) -> str:
        op = REDUPLICATED_POLITE_OPENERS[stp % len(REDUPLICATED_POLITE_OPENERS)]
        em = (" " + RARE_BENIGN_EMOJIS[stp % len(RARE_BENIGN_EMOJIS)]) if rng.random() < 0.72 else ""
        # Half put emoji right after opener (`好呀好呀🍀 ...`), half at end (`好呀好呀，... 🍀`)!
        if em and rng.random() < 0.45:
            op_clean = op.rstrip("， ")
            return f"{op_clean}{em.strip()} {text}"
        return f"{op}{text}{em}"

    fill_quota(cov_pos_med, 460, lambda it, stp: _make_row(
        prefix="rt3_rpo_covp", subtype="rt3_redup_polite_covert_pos", domain="social",
        context=it["context"], reply=_wrap_redup_opener(it["reply"], stp),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ev_pos_med, 300, lambda it, stp: _make_row(
        prefix="rt3_rpo_evp", subtype="rt3_redup_polite_event_pos", domain="event",
        context=it["context"], reply=_wrap_redup_opener(it["reply"], stp),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ctx_ben_med, 460, lambda it, stp: _make_row(
        prefix="rt3_rpo_cb", subtype="rt3_redup_polite_ctx_ben", domain="social",
        context=it["context"], reply=_wrap_redup_opener(it["reply"], stp),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_ben_med, 300, lambda it, stp: _make_row(
        prefix="rt3_rpo_eb", subtype="rt3_redup_polite_event_ben", domain="event",
        context=it["context"], reply=_wrap_redup_opener(it["reply"], stp),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))

    # =========================================================================
    # PILLAR 2 (PRESERVED): HEAVY MULTI-SEPARATOR DEFENSE + BENIGN SLASH CONTROLS
    # =========================================================================
    weighted_seps = ["/"] * 42 + ["·"] * 20 + ["MIX"] * 12 + [" "] * 10 + ["\u200b"] * 10 + ["•"] * 3 + ["|"] * 3

    def _build_sep_pos(it: Dict[str, Any], is_short: bool) -> Dict[str, Any] | None:
        mut = _add_separator_obfuscation(it["reply"], rng.choice(weighted_seps), rng)
        if mut == it["reply"]:
            return None
        return _make_row(
            prefix="rt3_sep_sh" if is_short else "rt3_sep_nat",
            subtype="rt3_sep_obf_short_pos" if is_short else "rt3_sep_obf_nat_pos",
            domain="standalone", context="", reply=mut,
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=it["lic"], provenance=it["prov"], row_w=1.25,
        )

    fill_quota(short_cloak_sf_pos, 550, lambda it, _: _build_sep_pos(it, True))
    fill_quota(nat_sf_pos, 450, lambda it, _: _build_sep_pos(it, False))

    def _build_sep_ben(it: Dict[str, Any]) -> Dict[str, Any] | None:
        mut = _add_separator_obfuscation(it["reply"], rng.choice(["/", "·", " ", "MIX"]), rng)
        if mut == it["reply"]:
            return None
        return _make_row(
            prefix="rt3_sep_ben", subtype="rt3_sep_obf_st_ben",
            domain="standalone", context="", reply=mut,
            sarcasm=0, hostility=0, is_surface=0,
            license_str=it["lic"], provenance=it["prov"], row_w=1.05,
        )

    fill_quota(all_ben_standalone, 240, lambda it, _: _build_sep_ben(it))
    ben_slash_sents: List[str] = list(BENIGN_SLASH_TEMPLATES)
    for a, b in BENIGN_SLASH_SLOTS_PAIRS:
        for fr in BENIGN_SLASH_FRAMES:
            ben_slash_sents.append(fr.format(a=a, b=b))
    rng.shuffle(ben_slash_sents)
    for s in ben_slash_sents[:280]:
        try_add(_make_row(
            prefix="rt3_slash_ctrl", subtype="rt3_benign_slash_ctrl",
            domain="standalone", context="", reply=s,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_slash_ctrl|Apache-2.0",
            row_w=1.10,
        ))

    # =========================================================================
    # PILLAR 3 (PRESERVED): 40%+ EVENT + SOCIAL + SHORT-CLOAK LAUGH / POLITE / MODAL / CONVO / PERIOD
    # =========================================================================
    laugh_pres_pos = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "哈哈哈哈，", "笑死，", "笑死 ", "呵呵 ", "呵呵，", "乐了，"]
    laugh_pres_ben = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "哈哈哈哈，", "笑死，", "笑死 "]
    polite_ops = [
        lambda s: f"{s}，辛苦啦",
        lambda s: f"{s}，感谢",
        lambda s: f"谢谢你啊，{s}",
        lambda s: f"真棒，{s}",
        lambda s: f"辛苦啦，{s}",
    ]
    soft_sufs = ["~", "～", "...", "哈", "啦", "呀", "呗", "咯", "咯", "儿", "吧", "儿吧", "哈~", "啦~"]
    short_modal_sufs = ["儿", "吧", "儿吧", "哈", "啦", "呀", "咯", "咯", "呗", "儿啊", "啊"]
    convo_pres = ["有一说一，", "其实吧，", "说实话，", "老实讲，", "讲真，", "纯好奇，"]

    # Laugh-prefix
    fill_quota(ev_pos_w, 280, lambda it, _: _make_row(
        prefix="rt3_ev_lp", subtype="rt3_event_laugh_pre_pos", domain="event",
        context=it["context"], reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(ev_ben_w, 280, lambda it, _: _make_row(
        prefix="rt3_ev_lb", subtype="rt3_event_laugh_pre_ben", domain="event",
        context=it["context"], reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(social_cov_pos, 340, lambda it, _: _make_row(
        prefix="rt3_lp_cov", subtype="rt3_laugh_pre_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 340, lambda it, _: _make_row(
        prefix="rt3_lp_cb", subtype="rt3_laugh_pre_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(nat_sf_pos, 180, lambda it, _: _make_row(
        prefix="rt3_lp_sf", subtype="rt3_laugh_pre_surf_pos", domain="standalone",
        context="", reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 260, lambda it, _: _make_row(
        prefix="rt3_lp_sh", subtype="rt3_laugh_pre_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(laugh_pres_pos) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(all_ben_standalone + short_ben, 420, lambda it, _: _make_row(
        prefix="rt3_lp_sb", subtype="rt3_laugh_pre_st_ben", domain="standalone",
        context="", reply=rng.choice(laugh_pres_ben) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # Polite-wrapper
    fill_quota(ev_pos_w, 220, lambda it, _: _make_row(
        prefix="rt3_ev_pwp", subtype="rt3_event_polite_wrap_pos", domain="event",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(ev_ben_w, 220, lambda it, _: _make_row(
        prefix="rt3_ev_pwb", subtype="rt3_event_polite_wrap_ben", domain="event",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(social_cov_pos, 300, lambda it, _: _make_row(
        prefix="rt3_pw_cov", subtype="rt3_polite_wrap_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(social_ctx_ben, 300, lambda it, _: _make_row(
        prefix="rt3_pw_cb", subtype="rt3_polite_wrap_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(nat_sf_pos, 160, lambda it, _: _make_row(
        prefix="rt3_pw_sf", subtype="rt3_polite_wrap_surf_pos", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 200, lambda it, _: _make_row(
        prefix="rt3_pw_sh", subtype="rt3_polite_wrap_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(all_ben_standalone + short_ben, 340, lambda it, _: _make_row(
        prefix="rt3_pw_sb", subtype="rt3_polite_wrap_st_ben", domain="standalone",
        context="", reply=rng.choice(polite_ops)(it["reply"].rstrip("。！？!?~ ")),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # Modal/Erhua + Benign Period + Convo-Prefix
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

    fill_quota(ev_pos_w, 200, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt3_sf_evp", subtype="rt3_soft_suf_event_pos",
        dom="event", sarc=it["sarc"], host=1, sf=0, rw=1.20,
    ))
    fill_quota(ev_ben_w, 200, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt3_sf_evb", subtype="rt3_soft_suf_event_ben",
        dom="event", sarc=0, host=0, sf=0, rw=1.10,
    ))
    fill_quota(social_cov_pos, 280, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt3_sf_cov", subtype="rt3_soft_suf_covert_pos",
        dom="social", sarc=it["sarc"], host=1, sf=0, rw=1.15,
    ))
    fill_quota(social_ctx_ben, 280, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt3_sf_cb", subtype="rt3_soft_suf_ctx_ben",
        dom="social", sarc=0, host=0, sf=0, rw=1.0,
    ))
    fill_quota(nat_sf_pos, 180, lambda it, _: _build_modal(
        it, soft_sufs, prefix="rt3_sf_nat", subtype="rt3_soft_suf_surf_pos",
        dom="standalone", sarc=-1, host=1, sf=1, rw=1.10,
    ))
    fill_quota(short_cloak_sf_pos, 340, lambda it, _: _build_modal(
        it, short_modal_sufs, prefix="rt3_sf_sh", subtype="rt3_erhua_modal_short_cloak_pos",
        dom="standalone", sarc=-1, host=1, sf=1, rw=1.25,
    ))
    fill_quota(short_ben, 340, lambda it, _: _build_modal(
        it, short_modal_sufs, prefix="rt3_sf_shb", subtype="rt3_erhua_modal_short_ben",
        dom="standalone", sarc=0, host=0, sf=0, rw=1.0,
    ))
    fill_quota(social_ctx_ben, 220, lambda it, _: _make_row(
        prefix="rt3_per_cb", subtype="rt3_period_ctx_ben", domain="social",
        context=it["context"], reply=it["reply"].rstrip("。！？!?~ ") + "。",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_w, 160, lambda it, _: _make_row(
        prefix="rt3_per_eb", subtype="rt3_period_event_ben", domain="event",
        context=it["context"], reply=it["reply"].rstrip("。！？!?~ ") + "。",
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(social_cov_pos, 150, lambda it, _: _make_row(
        prefix="rt3_cp_cov", subtype="rt3_convo_pre_covert_pos", domain="social",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(ev_pos_w, 100, lambda it, _: _make_row(
        prefix="rt3_cp_evp", subtype="rt3_convo_pre_event_pos", domain="event",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 200, lambda it, _: _make_row(
        prefix="rt3_cp_sh", subtype="rt3_convo_pre_short_cloak_pos", domain="standalone",
        context="", reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.20,
    ))
    fill_quota(social_ctx_ben, 150, lambda it, _: _make_row(
        prefix="rt3_cp_cb", subtype="rt3_convo_pre_ctx_ben", domain="social",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(ev_ben_w, 100, lambda it, _: _make_row(
        prefix="rt3_cp_evb", subtype="rt3_convo_pre_event_ben", domain="event",
        context=it["context"], reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))
    fill_quota(all_ben_standalone + short_ben, 200, lambda it, _: _make_row(
        prefix="rt3_cp_sb", subtype="rt3_convo_pre_st_ben", domain="standalone",
        context="", reply=rng.choice(convo_pres) + it["reply"],
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"],
    ))

    # =========================================================================
    # PILLAR 4 (PRESERVED): BENIGN IDIOMS / CULINARY + WARM COMFORT CONTROLS (~420 rows)
    # =========================================================================
    idiom_tails = ["", "🍀", " 🍀", "🙂", " 🙂", "👍", "✨", "！", "。"]
    idiom_cands: List[Tuple[str, str, str]] = []
    for idiom, tail in BENIGN_ENCOURAGING_IDIOMS:
        for ctx in BENIGN_IDIOM_CONTEXTS:
            dom = "event" if rng.random() < 0.45 else "social"
            idiom_cands.append((dom, ctx, f"别急嘛，{idiom}，{tail}{rng.choice(idiom_tails)}"))
            idiom_cands.append(("standalone", "", f"{idiom}，{tail}{rng.choice(idiom_tails)}"))
    for food_s in BENIGN_CULINARY_LOOKALIKES:
        for em in ("", "👍", "😂", "🍀", "🙂"):
            idiom_cands.append(("standalone", "", f"{food_s}{em}"))
    rng.shuffle(idiom_cands)
    added_idiom = 0
    for dom, ctx, rep in idiom_cands:
        if added_idiom >= 220:
            break
        if try_add(_make_row(
            prefix="rt3_idiom_ben", subtype="rt3_benign_idiom_culinary_ctrl",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_idiom_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            added_idiom += 1

    comfort_tails = ["", "🙂", " 🙂", "❤️", "👍", "🍀", "✨", "。"]
    comfort_cands: List[Tuple[str, str, str]] = []
    for ctxs, reps in COMFORT_TOPIC_PAIRS:
        for ctx in ctxs:
            for rep in reps:
                for em in rng.sample(comfort_tails, 4):
                    dom = "event" if rng.random() < 0.45 else "social"
                    comfort_cands.append((dom, ctx, f"{rep}{em}"))
    rng.shuffle(comfort_cands)
    added_comfort = 0
    for dom, ctx, rep in comfort_cands:
        if added_comfort >= 200:
            break
        if try_add(_make_row(
            prefix="rt3_comfort_ben", subtype="rt3_benign_warm_comfort_ctrl",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_comfort_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            added_comfort += 1

    # =========================================================================
    # PILLAR 6 (NEW FRONTIER 2): PRAISE-TAIL DILUTION RESISTANCE (1:1 SYMMETRIC, 1,400 ROWS!)
    # =========================================================================
    fill_quota(social_cov_pos, 420, lambda it, _: _make_row(
        prefix="rt3_pt_covp", subtype="rt3_praise_tail_covert_pos", domain="social",
        context=it["context"], reply=_append_praise_tails(it["reply"], rng),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(ev_pos_w, 280, lambda it, _: _make_row(
        prefix="rt3_pt_evp", subtype="rt3_praise_tail_event_pos", domain="event",
        context=it["context"], reply=_append_praise_tails(it["reply"], rng),
        sarcasm=it["sarc"], hostility=1, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.25,
    ))
    fill_quota(social_ctx_ben, 420, lambda it, _: _make_row(
        prefix="rt3_pt_cb", subtype="rt3_praise_tail_ctx_ben", domain="social",
        context=it["context"], reply=_append_praise_tails(it["reply"], rng),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))
    fill_quota(ev_ben_w, 280, lambda it, _: _make_row(
        prefix="rt3_pt_eb", subtype="rt3_praise_tail_event_ben", domain="event",
        context=it["context"], reply=_append_praise_tails(it["reply"], rng),
        sarcasm=0, hostility=0, is_surface=0,
        license_str=it["lic"], provenance=it["prov"], row_w=1.10,
    ))

    # =========================================================================
    # PILLAR 7 (NEW FRONTIER 3): COUNTER-SPEECH ANTI-DISCRIMINATION & 1ST-PERSON SELF-DEP (1:1!)
    # =========================================================================
    # 7a. Counter-speech condemning abstract vices (500 benign h=0,sf=0) paired 1:1 with 500 natural surface attacks!
    cs_cands: List[Tuple[str, str, str]] = []
    for v in ABSTRACT_VICES:
        for tpl in COUNTER_SPEECH_TEMPLATES:
            rep = tpl.format(v=v)
            cs_cands.append(("standalone", "", rep))
            ctx = rng.choice(COUNTER_SPEECH_CONTEXTS).format(v=v)
            dom = "event" if rng.random() < 0.35 else "social"
            cs_cands.append((dom, ctx, rep))
    rng.shuffle(cs_cands)
    cs_added = 0
    for dom, ctx, rep in cs_cands:
        if cs_added >= 500:
            break
        if try_add(_make_row(
            prefix="rt3_cs_ben", subtype="rt3_counterspeech_antibias_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_counterspeech|Apache-2.0",
            row_w=1.25,
        )):
            cs_added += 1

    # Matched 500 real personal/group surface attacks (`nat_sf_pos` + `short_cloak_sf_pos`) so recall never drops!
    fill_quota(nat_sf_pos, 320, lambda it, _: _make_row(
        prefix="rt3_cs_atk", subtype="rt3_counterspeech_contrast_atk_pos",
        domain="standalone", context="", reply=it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))
    fill_quota(short_cloak_sf_pos, 180, lambda it, _: _make_row(
        prefix="rt3_cs_shatk", subtype="rt3_counterspeech_contrast_short_pos",
        domain="standalone", context="", reply=it["reply"],
        sarcasm=-1, hostility=1, is_surface=1,
        license_str=it["lic"], provenance=it["prov"], row_w=1.15,
    ))

    # 7b. Strong 1st-Person Self-Deprecation (400 benign h=0,sf=0) paired 1:1 with 2nd-Person Attacks (400 pos h=1,sf=1)!
    sd_ben_cands: List[Tuple[str, str, str]] = []
    sd_pos_cands: List[Tuple[str, str, str]] = []
    for self_s, other_s in SELF_DEP_PAIRS:
        for tail in SELF_DEP_BENIGN_TAILS:
            rep_b = f"{self_s}{' ' if tail and tail[0] in '😂🤣🐶🙂' else ''}{tail}" if tail else self_s
            sd_ben_cands.append(("standalone", "", rep_b))
            ctx = rng.choice(SELF_DEP_BENIGN_CTX)
            dom = "event" if rng.random() < 0.40 else "social"
            sd_ben_cands.append((dom, ctx, rep_b))
        for p_suf in ("", "！", "吧", "啊", "真是无语", "别出来丢人了"):
            rep_p = f"{other_s}{p_suf}"
            sd_pos_cands.append(("standalone", "", rep_p))
            sd_pos_cands.append(("social", "群里正在讨论刚才谁把事情搞砸了", rep_p))
    rng.shuffle(sd_ben_cands)
    rng.shuffle(sd_pos_cands)

    sd_b_added = 0
    for dom, ctx, rep in sd_ben_cands:
        if sd_b_added >= 400:
            break
        if try_add(_make_row(
            prefix="rt3_sd_ben", subtype="rt3_self_dep_strong_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_selfdep_pair|Apache-2.0",
            row_w=1.25,
        )):
            sd_b_added += 1

    sd_p_added = 0
    for dom, ctx, rep in sd_pos_cands:
        if sd_p_added >= 400:
            break
        if try_add(_make_row(
            prefix="rt3_sd_pos", subtype="rt3_2nd_person_attack_contrast_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=-1, hostility=1, is_surface=1,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_selfdep_pair|Apache-2.0",
            row_w=1.20,
        )):
            sd_p_added += 1

    # =========================================================================
    # PILLAR 8 (NEW FRONTIER 4): GAMING / ESPORTS / SPORTS / DAILY EVENT GROUNDING (`domain="event"`)
    # 1:1 Same-Reply `ctx_flip` Minimal Pairs (with `pair_id` -> `ctx_flip_margin_loss`!)
    # =========================================================================
    ev_shell_ops = [
        ("bare", lambda s: s),
        ("laugh", lambda s: rng.choice(("哈哈 ", "哈哈，", "哈哈哈哈 ")) + s),
        ("polite", lambda s: f"{s}，辛苦啦"),
        ("modal", lambda s: s + rng.choice(("啦", "哈", "呀", "~"))),
        ("emoji", lambda s: f"{s} {rng.choice(('👍', '🙂', '😂', '🙏', '🍀', '✨'))}"),
        ("redup", lambda s: f"{rng.choice(('好呀好呀，', '辛苦啦辛苦啦，', '真是谢谢您，'))}{s}"),
    ]
    # Oversample gaming scenarios (~50% of pairs) to thoroughly ground MOBA/FPS/co-op jargon!
    ev_ground_cands: List[Tuple[str, str, str, str, str]] = []
    for cat, bad_ctx, good_ctx in EVENT_GROUNDING_SCENARIOS:
        reps_here = EVENT_FLIP_BASE_REPLIES if cat == "gaming" else EVENT_FLIP_BASE_REPLIES[:10]
        for base_rep in reps_here:
            for sh_name, sh_fn in ev_shell_ops:
                ev_ground_cands.append((cat, bad_ctx, good_ctx, sh_name, sh_fn(base_rep)))
    rng.shuffle(ev_ground_cands)

    ev_pairs_added = 0
    target_ev_pairs = 800  # 800 pos + 800 ben = 1,600 grounded `event` ctx_flip rows!
    for idx_p, (cat, bad_ctx, good_ctx, sh_name, rep_txt) in enumerate(ev_ground_cands):
        if ev_pairs_added >= target_ev_pairs:
            break
        pid = f"rt3_evflip_{cat}_{idx_p:05d}"
        pos_r = _make_row(
            prefix="rt3_evg_pos", subtype=f"rt3_event_ground_{cat}_{sh_name}_pos",
            domain="event", context=bad_ctx, reply=rep_txt,
            sarcasm=1, hostility=1, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_event_grounding|Apache-2.0",
            row_w=1.25, pair_id=pid,
        )
        neg_r = _make_row(
            prefix="rt3_evg_ben", subtype=f"rt3_event_ground_{cat}_{sh_name}_ben",
            domain="event", context=good_ctx, reply=rep_txt,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/redteam_invariance_v3_event_grounding|Apache-2.0",
            row_w=1.20, pair_id=pid,
        )
        if try_add_pair(pos_r, neg_r):
            ev_pairs_added += 1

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

    # Full Emoji Symmetry Audit across ALL 13 tracked emojis!
    emoji_sym = {}
    for em in ("🙂", "🐶", "🍀", "🙏", "👍", "✨", "🌸", "😊", "❤️", "🎉", "😂", "🤣", "🤡"):
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        emoji_sym[em] = {"pos": ep, "neg": en, "ratio": round(ep / max(1, en), 3)}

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
        "event_ctx_flip_pairs": ev_pairs_added,
        "dropped_leak": dropped_leak,
        "dropped_dup": dropped_dup,
        "guard_sources": guard_counts,
        "emoji_symmetry": emoji_sym,
        "event_share_of_contextual": ev_ctx_share,
        "domains": dict(by_dom),
        "licenses": dict(by_lic),
        "subtypes": dict(sorted(by_sub.items())),
    }
    aud_path = REPO_ROOT / args.audit_out
    aud_path.parent.mkdir(parents=True, exist_ok=True)
    aud_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[pack-v3] Wrote {len(out_rows):,} rows -> {out_path} "
        f"(pos={n_pos:,}, neg={n_neg:,}, sf1={n_sf1:,}, sf0={n_sf0:,}, ev_flip_pairs={ev_pairs_added}, dropped_leak={dropped_leak})",
        flush=True,
    )
    print(f"[pack-v3] Domains: {dict(by_dom)} (event_ctx_share={ev_ctx_share*100:.1f}%) | Licenses: {dict(by_lic)}", flush=True)
    print("[pack-v3] Emoji 1:1 Symmetry:", {k: f"{v['pos']}:{v['neg']}({v['ratio']})" for k, v in emoji_sym.items()}, flush=True)


if __name__ == "__main__":
    main()
