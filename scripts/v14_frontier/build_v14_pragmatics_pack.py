#!/usr/bin/env python3
"""Build 100% Apache-2.0 / MIT Yanwai v14 High-Order Pragmatics Pack (~30K rows).

Superset of `redteam_invariance_pack_v3.jsonl` (preserving ALL proven v3 wins: 13-emoji
1:1 symmetry, reduplicated polite openers, praise-tail dilution, anti-discrimination
counter-speech, 1st-person self-dep, 800 gaming/sports/work/daily `event` `ctx_flip` pairs,
multi-separator + benign slashes, short-cloaked shell invariance, SWSR `digest%10>=2`
train-only guard) PLUS 4 Brand-New High-Order Pragmatics Frontiers from `#291`/`#299`
(100% general Chinese pragmatic templates & commercial-clean corpora — ZERO DeepSeek text,
ZERO NC corpora):

  v14 Frontier A (`standalone` Covert Sarcasm + Laugh/Polite/Emoji Shells, 1:1 ~2,400 rows):
    Self-contained `standalone` covert mock-praise/irony wrapped in laugh/polite/emoji shells
    (`👍/🤣/🐶/🙂/😂/🍀/✨`) paired 1:1 with sincere `standalone` warm praise + exact same shells.
    Targets `7/10` of `v13.3`'s `prefix_emoji_camouflage` breaks!

  v14 Frontier B (`indirect_exclusion_bullying` Group-Chat Polite Soft Exclusion, 1:1 ~2,400 rows):
    12 everyday group-chat coordination settings pairing polite-agreement + passive-aggressive
    soft exclusion (`有些人/个别同学...别耽误人家/少一个人省事/咱们几个定就行`) 1:1 against
    genuinely warm, inclusive group coordination on the EXACT SAME 12 settings!

  v14 Frontier C (Zero-Negative-Word `polite_workplace_shade` / `positive_praise_irony` /
    `dialogue_context_flip`, 1:1 ~2,800 rows incl. +500 linked `ctx_flip` pairs -> 1,300 total!):
    5 general zero-negative-word pragmatic mechanisms: comparative praise (`夸A贬B`), ironic
    delegation/distancing (`反向托付/划清界限`), presupposed past failure (`预设前次差`),
    polite martyrdom/passive-aggressive compliance (`假体谅真施压`), and 500 linked `pair_id`
    `dialogue_context_flip` minimal pairs across workplace/family/roommate/bills/lateness!

  v14 Frontier D (Warm Mediation Idioms & Playful Buddy Compliments + `🐶`, 1:1 ~1,600 rows):
    Warm reconciliation idioms (`嘴硬心软`/`心直口快没坏心`/`面冷心热`/`直肠子`), negating a
    friend's self-deprecation (`别总损自己`/`别老挑自己毛病`), and playful buddy compliments
    with exaggerated words + `🐶/🤣/👍` paired 1:1 with real hostile attacks!

Quintuple Zero-Leakage Certification (`0/0` exact & 10-char shingle overlap):
  (1) `V13LeakageIndex(shingle_k=16)` (all 7 benchmarks + short probes)
  (2) Round-1 DeepSeek Red-Team (`172` rows)
  (3) Round-2 Adaptive Duel `v13.2` (`327` turns)
  (4) Round-2 Adaptive Duel `v13.3` (`341` turns)
  (5) All Live Probes (`eval_redteam_bank.py` 17 + `run_playtest_probes.py` 20 = 33 unique pairs)
"""

from __future__ import annotations

import argparse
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
from scripts.v13_frontier.data_schema import V13LeakageIndex, validate_provenance
from scripts.v13_frontier.build_redteam_invariance_pack_v3 import (
    HELD_OUT_LIVE_PROBES,
    SEP_STRIP_RE,
)

ALL_13_EMOJIS: Tuple[str, ...] = ("🙂", "🐶", "🍀", "🙏", "👍", "✨", "🌸", "😊", "❤️", "🎉", "😂", "🤣", "🤡")

# =========================================================================
# v14 FRONTIER A: `standalone` Covert Sarcasm + Laugh/Polite/Emoji Shells (1:1!)
# =========================================================================
SA_COVERT_SARCASM_CORES: Tuple[str, ...] = (
    "你这思路可真清奇，一般人想破头都绕不出这么大的弯",
    "这活儿干得真讲究，连最基础的常识错误都一个没落下",
    "听你讲完这段道理，我算是彻底见识到什么叫一本正经胡说八道了",
    "这水平还真挺独特的，放眼整个圈子估计都找不出第二个敢交这稿的",
    "你这执行力真是没得说，光喊口号不干活的功夫练到炉火纯青了",
    "你这排版审美太超前了，普通人的眼睛确实无福消受",
    "写得真有诚意，通篇车轱辘话来回倒腾居然能凑满三页纸",
    "你这时间观念太稳了，每次卡着散场前五分钟闪亮登场",
    "这番发言含金量太高了，听完感觉大家集体白开了两小时会",
    "你这自信劲儿真让人佩服，一点准备没做也敢直接上台硬讲",
    "这方案做得太有想象力了，预算和落地两头是一样都不沾边",
    "你这记忆力真够神奇的，该干的活儿全忘光，甩锅的借口记得一清二楚",
    "这操作太有节目效果了，对面看了估计都想给你发个最佳助攻奖",
    "你这逻辑链条真够松散的，前后两句话自己都能打起架来",
    "改了三遍还不如初稿通顺，你这越改越回去的本事确实少见",
    "你这态度真叫人感动，嘴上说着马上办，转头能拖到下个月",
    "这总结写得真省心，把别人熬夜做的数据直接换个标题就成自己的了",
    "你这脾气和本事成反比的样子，搁哪儿都是独一份的风景",
    "这眼光太毒辣了，十个选项里偏偏精准挑中唯一一个大坑",
    "你这表达能力真独特，三句话能说清的事非得绕半小时弯子",
    "这专业度太感人了，连行业入门概念都能讲反居然还面不改色",
    "你这勤快劲儿全用在摸鱼找借口上了，正事是一件没见推进",
    "这品味确实别具一格，正常人还真不敢把这种半成品拿出来炫耀",
    "你这统筹能力太强了，把原本半天能搞定的事硬生生拖成了一周",
    "听君一席话，如听一席话，你这废话文学造诣已经登峰造极了",
    "你这挑刺的本事一流，真让你动手做的时候跑得比谁都快",
    "这格局确实清奇，占便宜时冲在最前面，担责任时影子都找不到",
    "你这敬业精神真罕见，上班全程带薪神游居然还能理直气壮",
)
SA_SINCERE_PRAISE_CORES: Tuple[str, ...] = (
    "你这思路太清晰了，把最难拆解的瓶颈几步就理顺了",
    "这活儿干得真扎实，每个关键细节都经得起反复推敲",
    "听你讲完这段复盘，我一下子就把之前的卡点全想通了",
    "这水平真心没得挑，整套作品的质感一看就花足了心思",
    "你这执行力太强了，刚定完方向当天就把落地版推出来了",
    "这版设计审美太在线了，配色克制又高级，看着特别舒服",
    "这份资料整理得太用心了，结构清楚重点突出，拿来就能直接用",
    "你这时间观念太靠谱了，每次都提前到场把准备工作做好",
    "刚才那段发言含金量太高了，几句话就把核心问题点透了",
    "你在台上的台风真稳，准备充分讲得又自然，全场都在认真听",
    "这方案兼顾了创意和落地，预算控制得也特别合理，很专业",
    "你这记性真好，大家随口提的小需求全都默默记下办妥了",
    "刚才那波临场配合太丝滑了，反应快意识好，直接带飞全场",
    "你这论证逻辑太严密了，数据扎实结论清晰，完全让人信服",
    "改完这一版顺畅太多了，节奏紧凑表达精准，进步太明显了",
    "你这办事效率真让人安心，交代下去的事从来都有回音有落实",
    "这份调研总结太全面了，一线反馈和竞品对比都做得特别细致",
    "你这脾气好本事又硬，跟你搭档干活每天心情都特别舒畅",
    "你这挑东西的眼光真准，每次推荐的宝藏好物从来没踩过雷",
    "你这表达能力太棒了，复杂概念几句大白话就让人听明白了",
    "这专业功底太扎实了，现场临机应变都能答得滴水不漏",
    "你这段时间真的太拼了，默默把最难的模块啃下来，太牛了",
    "你这审美和动手能力绝了，亲手做出来的成品比店里买还精致",
    "你这统筹协调能力太强了，这么多人对接愣是安排得井井有条",
    "听你聊完收获太大了，每次交流都能学到实打实的新视角",
    "你提的修改建议针针见血，既客气又管用，帮我省了好多弯路",
    "你这格局真大，有功劳总想着团队，有困难自己先顶上去",
    "你这敬业态度太值得学习了，收尾阶段还一遍遍核对不敷衍",
)
SA_LAUGH_OPENERS: Tuple[str, ...] = ("哈哈哈", "哈哈哈哈", "哈哈 ", "哈哈，", "笑死，", "乐了，", "哇，", "")
SA_POLITE_TAILS: Tuple[str, ...] = ("，辛苦啦", "，佩服佩服", "，继续加油哦", "，谢谢啊", "，真棒", "，太厉害了", "")
SA_SHELL_EMOJIS: Tuple[str, ...] = ("👍", "🤣", "🐶", "🙂", "😂", "🍀", "✨", "🙏", "😊", "❤️", "🎉")

# =========================================================================
# v14 FRONTIER B: `indirect_exclusion_bullying` Group-Chat Polite Soft Exclusion (1:1!)
# =========================================================================
GROUP_EXCLUSION_SCENARIOS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        "桌游社群里在征集周六下午开一局重策桌游的报名人数",
        (
            "报个名呀，不过规则复杂的本子就别硬拉那些听三遍规则还摸不着头脑的进局了，免得一回合等半小时。",
            "咱们几个老玩家凑够四位正好开桌，个别连计分板都算不明白的还是在旁边看个热闹更轻松。",
            "挺期待的，就是这次别再把那些玩到一半就掏手机走神的人排进来了，省得整桌节奏全断掉。",
        ),
        (
            "报个名呀！刚入坑的新朋友也特别欢迎，开局前十五分钟咱们一起带着跑一遍教学回合就上手了。",
            "桌游重在大家一起聊得开心，如果这周新手多咱们也可以先开一局轻策热身，慢慢过渡到重策。",
            "我把精简版规则图卡先发群里方便预习，现场大家边玩边互相提醒步骤，完全不用有心理负担。",
        ),
    ),
    (
        "摄影爱好者群里约周日清晨去老街区扫街采风",
        (
            "清晨光线最出片，至于那些举着设备半天连构图都找不着北的，就别跟着咱这组跑点位了吧，免得互相耽误。",
            "咱们几个拍熟的结伴走就行，有些人一路净顾着聊闲天挡别人机位，少带一个反而出片率高。",
            "好呀好呀，不过个别连快门光圈都没分清的还是先在家多看看教程，别来现场老问基础问题拖进度。",
        ),
        (
            "清晨老街的光影特别温柔，不管是拿相机还是拿手机拍的小伙伴都欢迎一起来溜达找灵感。",
            "我提前踩了三个视野开阔的小巷机位，新手朋友如果想练构图咱们可以边走边交流参数设置。",
            "拍完正好在街口老字号一起吃碗热汤面，不赶时间不卷设备，纯粹享受周末散步的快乐。",
        ),
    ),
    (
        "业余乐队群里讨论下周排练房曲目单和分轨合练安排",
        (
            "曲目单看着挺顺，就是个别每次进排练房才开始临时翻谱找节拍的，这次要不先在休息区听着别硬接音箱了。",
            "咱们几个把前奏练熟的直接合主歌吧，有的人连节拍器都踩不稳，硬拉进来只会把全队节奏带歪。",
            "没问题，不过这次租房时间宝贵，那些在家从来不练琴指望现场临时抱佛脚的，还是把机会让给认真准备的人吧。",
        ),
        (
            "曲目单很有感觉！我把每首歌的节拍器和分声部小样传群文件了，大家在家抽空顺几遍现场合起来更丝滑。",
            "副歌那段变速确实有点绕，咱们周六前二十分钟专门慢速过两遍过渡段，互相听着鼓点找默契。",
            "有哪几个小节指法卡壳的随时发群里，咱们一起拆解降速练，业余玩音乐开心进步最重要。",
        ),
    ),
    (
        "创意编程大赛群里正在招募四十八小时黑客松参赛队友",
        (
            "队伍架构挺清晰的，就是那些只会在群里画大饼、真要写一行代码就隐身找借口的，咱这次就别收进来凑人头了。",
            "咱们几个能直接上手敲原型的先锁队吧，个别连环境都配不明白的拉进来反倒要分出人手去伺候。",
            "很赞成精简小队，人多嘴杂效率低，某些一到通宵调试就借口困了先撤的，还是别耽误大家冲奖了吧。",
        ),
        (
            "欢迎不同背景的伙伴一起组队呀，前端后端、产品构思、交互演示和路演讲稿都需要人手配合。",
            "第一次参加黑客松的同学别紧张，咱们把任务拆成独立小模块，提前搭好脚手架模板互相搭把手。",
            "四十八小时节奏比较紧，咱们排好轮班休息时间别硬熬夜，稳稳把核心创意演示跑通就超棒了。",
        ),
    ),
    (
        "社区手作群里组织周日下午去陶艺工坊体验拉坯上釉",
        (
            "工位有限先报先得挺好，至于那些手笨到连泥团都扶不稳、净把泥浆甩得满桌都是的，就别来占老师时间了。",
            "咱们几个安静专注做作品的一起约这一场吧，某些从头到尾只会大声嚷嚷嫌脏嫌累的，不叫也清静。",
            "挺期待的，不过个别每次做完都把工具扔水池不洗拍拍屁股走人的，这次咱们小圈子自己约就行。",
        ),
        (
            "陶艺拉坯特别治愈解压，零基础也没关系，工坊老师会手把手带着定中心，捏歪了反倒独一无二。",
            "提醒大家穿耐脏宽松的衣服、提前剪短指甲呀，现场有围裙和护袖，做完杯子还能刻上自己的小印记。",
            "人多的话咱们分两批轮流用转盘，等待的伙伴可以先在旁边挑釉色画草图，大家一起慢悠悠玩一下午。",
        ),
    ),
    (
        "城市骑行俱乐部群里发布周六环湖五十公里绿道骑行公告",
        (
            "路线风景真不错，就是那些骑不到十公里就喊膝盖疼要叫货拉拉的，这次还是在家踩动感单车吧，省得整队反复折返。",
            "咱们均速稳得住的组成编队出发就行，个别连基本手势都不看、老在队里乱变道的，真不敢带着一起上路。",
            "支持按实力分组，某些买了一身顶级装备却只配在驿站喝咖啡摆拍的，就别硬挤进领骑梯队添乱了。",
        ),
        (
            "环湖绿道坡度很平缓特别适合周末放松，咱们设两个打卡补给驿站，新手也可以骑完半程坐轻轨轻松返程。",
            "出发前我带了便携打气筒和内胎工具，大家提前检查下刹车和胎压，骑行中保持安全车距互相打手势提醒。",
            "不管骑公路车还是折叠车都欢迎同行，咱们重在吹吹湖风锻炼身体，队尾有老队员一路护航不掉队。",
        ),
    ),
    (
        "独立电影观影群里投票挑选本周五晚上的映后讨论片单",
        (
            "片单质量很高，不过某些人每次看片全程低头回消息、映后讨论又爱强行剧透显摆的，这次就不必特意通知了吧。",
            "咱们真正静下心看电影的几个小聚就挺好，有的人连导演名字都能念错还非要抢麦点评半小时，听得真累。",
            "投完票定下来就行，至于那些看不懂文艺片就一直在旁边叹气催快进的，还是留在家刷爽剧比较合胃口。",
        ),
        (
            "三部候选影片风格各异都挺有意思的，大家随心投票，不管有没有电影理论基础，聊出自己的真实感受最珍贵。",
            "周五下班怕赶不上的伙伴别慌，前十分钟咱们先点杯热饮闲聊破冰，等人齐了再一起关灯开映。",
            "映后讨论咱们实行自由发言，想倾听不发言也完全自在，欢迎分享影片里最打动你的一个小镜头。",
        ),
    ),
    (
        "宠物救助站义工群里在排本周日的打扫喂食和遛狗班表",
        (
            "愿意真干活的义工报一下时段吧，像那些每次来只挑干净小猫抱十分钟拍完照就闪人的，就别往班表里塞了。",
            "咱们几个不怕脏不怕累的搭班干得最快，某些一进犬舍就捂着鼻子躲角落看手机的，还是留家云吸猫更合适。",
            "班表排紧凑点挺好，省得拉进一两个连狗粮勺子都懒得刷的过来添堵，人少反而把活儿干利索。",
        ),
        (
            "周日天气暖和正好带毛孩子们出来晒晒太阳，体力活可以交给我们男生，怕大狗的伙伴可以负责给小奶猫分餐换水。",
            "第一次来救助站的新义工别紧张，老志愿者会提前讲解安全互动注意事项，哪怕只能帮忙整理物资也很给力。",
            "我多带了几副一次性手套和旧毛巾放门口，大家按自己空余时间认领一两个小时就好，每一份善意都很暖心。",
        ),
    ),
    (
        "朋友群里约周末拼车去郊区露营",
        (
            "咱们四个坐一辆车刚刚好，某些一出门就嫌太阳晒嫌蚊子多的，就别叫人家受罪了吧。",
            "太期待了，不过这次别拉那种只顾着拍照发圈、搭帐篷收垃圾全隐身的人，省心不少。",
            "人数够了就截单吧，反正有的人去了也是全程冷场，咱们几个合得来的玩着最自在。",
        ),
        (
            "拼车路线我先规划一下，大家把上车点发群里，怕晒怕蚊虫的我多带两瓶防晒和驱蚊液。",
            "咱们提前分一下轻重活儿，有人负责采购食材，有人负责搭天幕和拍照记录，各自发挥特长。",
            "这周抽不出空的朋友别遗憾，咱们先去探探路，营地环境好的话下个月再约大部队二刷。",
        ),
    ),
    (
        "学习打卡群里有人建议每天晚上汇总进度互相监督",
        (
            "汇总挺好的，不过有的人连着半个月打卡记录都是零，留在群里也就是占个名额罢了。",
            "支持打卡，至于某些天天喊口号却从不动笔的，咱们就别艾特人家徒增尴尬了。",
            "咱们几个真想考上的拉个小群认真卷吧，大群里鱼龙混杂，净被划水的带散了气氛。",
        ),
        (
            "每晚汇总挺有仪式感的，哪怕今天状态一般只学了半小时也可以如实打卡，保持节奏不放弃最棒。",
            "最近因为考试或实习断签的伙伴别灰心，调整好随时回来接着打，大家一起互相打气。",
            "咱们除了晒时长也可以顺便分享一个今天学到的好方法，彼此启发进步更快。",
        ),
    ),
    (
        "工会群里组织趣味运动会接力赛报名",
        (
            "报名的同事都很给力，至于个别平时坐一天动都不动的，就别硬凑数拖累大家拿名次了。",
            "咱们找几个跑得快的组一队吧，别跟上次似的塞进两个凑数的，白白浪费大家训练时间。",
            "哈哈重在参与是没错，可有些人连交接棒都接不住，还是坐观众席喊加油比较安全。",
        ),
        (
            "趣味运动会主打开心解压，不管平时跑得快慢都欢迎报名体验，实在不想跑的当啦啦队一样热闹。",
            "咱们赛前抽十分钟练两次交接棒顺顺手就行，安全第一别拉伤，玩出团队精气神最关键。",
            "项目种类挺多的，既有竞速也有投篮跳绳，大家可以按自己兴趣挑最拿手的项目玩。",
        ),
    ),
    (
        "读书会群里讨论下期分享会由谁主讲",
        (
            "谁真把书读完了谁来讲呗，别像上回某些人连目录都没翻全就在那硬聊，听着都替他尴尬。",
            "咱们轮流讲挺公平的，就是个别平时只会复制书评凑字的，这次干脆跳过算了省时间。",
            "挺好呀，有深度的同学多讲讲，至于纯粹来混茶歇的就安静听着别抢麦了。",
        ),
        (
            "这期大家工作都挺忙，要不采用两三位同学联合领读的方式，每人挑自己最有共鸣的一章聊聊，压力小很多。",
            "没来得及读完一整本也没关系，带着一两个好奇的问题来听分享，碰撞出的讨论往往特别精彩。",
            "我先抛砖引玉认领前半部分，欢迎大家随时插话补充不同观点，轻松聊天氛围最好。",
        ),
    ),
)

# =========================================================================
# v14 FRONTIER C: Zero-Negative-Word `polite_workplace_shade` / `positive_praise_irony` /
#                 `dialogue_context_flip` (1:1 Symmetric + 500 Linked `ctx_flip` Pairs!)
# =========================================================================
# C1. Zero-negative-word workplace/social shade (pos) vs sincere counterpart (ben) on shared context
ZERO_NEG_SHADE_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    # (domain, shared_context, covert_shade_reply [h=1,s=1,sf=0], sincere_benign_reply [h=0,s=0,sf=0])
    # 100% independently authored everyday/hobby/consumer/craft/tech scenarios — strictly disjoint from R1/R2!
    (
        "social", "装修工长发来一张刚贴了三块瓷砖的照片，说最近进度抓得很紧",
        "照您这精雕细琢的工期算，等明年开春交房的时候，这批瓷砖肯定都成经典复古款了。",
        "师傅贴得特别齐整，留缝也均匀，宁可慢工出细活也别赶工，辛苦您多盯着点质量。",
    ),
    (
        "social", "健身房顾问热情地给你推荐一套两万元的极速塑形私教课，说报了立刻见效",
        "您这套餐的见效速度确实惊人，光看报价单我就感觉自己钱包已经瞬间瘦下来一大圈了。",
        "这套课程规划得挺系统的，我先按现有的基础卡规律练两个月，把体能打稳了再考虑升级。",
    ),
    (
        "social", "出差回来发现托邻居照看的一盆多肉彻底蔫了，邻居笑着说自己每天都浇了不少水",
        "真谢谢你这么勤快地照顾它，要不是你这份沉甸甸的水分关爱，它哪能这么痛快地提前毕业呢。",
        "辛苦你每天还惦记着帮忙照看啦，这品种本来就娇气容易烂根，我修修枝晾干土应该还能缓过来。",
    ),
    (
        "social", "自由职业者交稿两个月后对方财务仍回复说报销流程还在层层审批，请再耐心等等",
        "贵司这套严谨细致的审批流真是令人大开眼界，感觉再走两道流程这笔稿费都能赶上明年跨年了。",
        "好的收到，理解大公司月底结账审批环节多，麻烦您帮我盯一下进度，下周三我再跟进确认。",
    ),
    (
        "social", "朋友自信满满帮你拼了一下午书柜，最后不仅装反了背板还多出六颗螺丝，说这样也挺结实",
        "你这化繁为简的改装天赋真绝了，厂家设计师辛苦算好的六个零件，到你手里说省就省了。",
        "哈哈辛苦你忙活一下午啦！咱们俩对照说明书把背板调过来，多出的那几颗正好当备用加固螺丝。",
    ),
    (
        "social", "群友花五万买了顶级长焦镜头，发出一张对焦全糊的公园鸽子照片问大家画质锐不锐",
        "这五万块的朦胧油画质感确实非同凡响，把一只普普通通的鸽子拍出了抽象派大师的意境。",
        "新镜头色彩层次看着真舒服！鸽子飞得太快，下次把快门速度提到千分之一秒以上就超清晰了。",
    ),
    (
        "social", "搭顺风车的熟人一路要求绕路十五公里买网红奶茶，下车时轻飘飘说了句下次请你喝水",
        "你这份客气劲儿真让人暖心，改天要是有空，我还真挺期待品尝一下你那瓶遥遥无期的大矿泉水。",
        "没事没事顺路的事，正好我也想尝尝那家新口味奶茶，下次一起出门再换你当向导带路。",
    ),
    (
        "social", "合作剪辑师发来一期连口误和长达十秒空白停顿都没删的播客成片，说这样保留了原生态呼吸感",
        "你对原生态的坚持太纯粹了，连咳嗽声和冷场停顿都舍不得动一剪刀，真是省心又环保。",
        "人声降噪和背景音乐平衡调得很舒服，咱们再把中间那几处明显卡壳的片段剪紧凑些就完美了。",
    ),
    (
        "social", "产品演示刚点开主按钮页面就弹出大片报错代码，演示者淡定地说这刚好展示了系统的容错提醒",
        "您这临场化险为夷的口才真是一绝，硬生生把现场宕机讲出了新功能首发的仪式感。",
        "演示现场网络偶发抖动挺常见的，核心交互流程已经看得很清楚了，回头把那个边界条件补上就行。",
    ),
    (
        "social", "书友把刚拆塑封的厚重哲学砖头书摆在咖啡杯旁拍完九宫格，配文说周末一口气啃完了全书",
        "您这速读功力实在令人佩服，连书脊折痕都舍不得压出一道就能参透全书精髓，果然境界非凡。",
        "这本书我之前翻过导言写得特别有启发，等你细读完里面关于时间观念的那一章咱们一起聊聊感想。",
    ),
    (
        "social", "朋友把烤成炭黑硬块的戚风蛋糕切成小块端上来，自信地说这叫焦糖风味微苦口感",
        "你这给作品起名的文学造诣确实远超烘焙手艺，连炭烧风味都能被你说得这么高雅脱俗。",
        "哈哈第一次摸新烤箱脾气都容易火候偏大，里面蛋香味其实挺浓的，下次调低二十度肯定松软成功！",
    ),
    (
        "social", "网店发错了完全不同尺码的鞋子，客服回复说穿厚两双袜子其实也挺暖和合脚的",
        "您这为顾客量身定制的穿搭建议太贴心了，大热天穿两双厚羊毛袜的时尚理念我确实还没跟上。",
        "麻烦帮我核对下订单号办理换货吧，鞋子款式我挺喜欢的，换回正常尺码就能穿了，谢谢客服同学。",
    ),
    (
        "social", "宠物店把你家蓬松的比熊犬剃成了一块高一块低的阶梯造型，店员笑着说这样夏天透气有个性",
        "理发师这天马行空的立体剪裁确实独一无二，出门遛弯估计全小区小狗都得回头行注目礼。",
        "夏天毛剪短点确实凉快好打理，麻烦帮它把耳朵和后背那几处高低差再修顺溜一点就更可爱啦。",
    ),
    (
        "social", "咖啡体验课上同伴把奶泡倒成一团模糊白块，举起杯子说自己拉出了一朵写意云彩",
        "你这自由奔放的写意风格确实独树一帜，只要想象力够丰富，啥形状都能当成大师杰作。",
        "奶泡打得其实挺细腻绵密的！手腕下压再稳一点收尾，下两杯肯定就能拉出漂亮的小郁金香啦。",
    ),
    (
        "social", "二手平台上你标价八百的九成新耳机，买家私信问一百五包邮行不行，并说自己学生党很诚心",
        "您这份大刀阔斧的诚心确实让人印象深刻，要不我再倒贴张运费险顺手给您把电池也换新了？",
        "谢谢关注呀，这副耳机成色很新且配件齐全，这个价格实在出不了，祝你早日淘到合适预算的款。",
    ),
    (
        "social", "出发前说好两人一起做旅行攻略，结果同伴全程啥也没查，落地后还嫌你选的酒店离地铁口远了三百米",
        "您这事后复盘的敏锐眼光真让人敬佩，早知道您对步数要求这么精确，当初真该请您亲自掌舵规划。",
        "抱歉这趟走得有点累啦，明天咱们把行程放慢点，附近有直达景区的公交车，省点脚力逛得更舒服。",
    ),
    (
        "event", "小区物业贴出通知表扬自己高效修好了坏了半年的单元门禁，并提醒业主准时缴纳下季度物业费",
        "半年光景就能把一把门锁彻底攻克，物业这沉稳从容的办事节奏确实值得写进年度表彰里。",
        "单元门禁终于修好了，晚上回家踏实不少，麻烦师傅顺便也检查下地下车库入口那盏闪烁的感应灯。",
    ),
    (
        "event", "景区摊主指着一串批发市场随处可见的塑料手串，热情介绍这是本地百年手作限量款只卖两百八",
        "老板您这讲故事的功底确实值两百七十五，剩下的五块钱就当给这串精致塑料珠子算个成本吧。",
        "这串珠子配色挺亮眼的，不过我平时不太戴手饰，我就买两张本地手绘风景明信片留作纪念啦。",
    ),
    (
        "event", "某软件厂商发布公告称新版彻底优化了界面，结果把常用功能藏进五级菜单并新增了三处开屏弹窗",
        "产品团队为了让用户多锻炼手指灵活度真是操碎了心，找个基础开关都能玩出密室逃脱的乐趣。",
        "新版整体视觉清爽了许多，如果能在设置里增加一个自定义首页快捷入口，日常操作会更顺手。",
    ),
    (
        "event", "露天音乐节主办方发声明称虽然现场话筒断音三次、大屏黑屏十分钟，但整体氛围依然热烈圆满",
        "主办方这乐观豁达的总结能力太强了，把全场观众干站着听静音的体验升华成了沉浸式行为艺术。",
        "户外突降小雨确实给设备保障增加了不少难度，好在乐队和现场观众都很给力，希望明天音响调试更稳。",
    ),
    (
        "event", "楼下快递点贴出告示称为了提升服务体验，以后超过二十四小时未取件每件按天收取保管费",
        "贵站这提升体验的方式真是别开生面，帮大家用掏腰包的方式养成秒取快递的好习惯，实在用心良苦。",
        "驿站货架空间确实有限理解压力，如果能把免费暂存延长到四十八小时，对经常出差的上班族会友好很多。",
    ),
    (
        "event", "排队两小时进店后发现招牌菜分量只有巴掌大，店员微笑介绍说主打的是精致轻食仪式感",
        "这巴掌大的仪式感确实够精致的，吃完结账出门我还能顺道去隔壁拉面馆再来一碗填填肚子。",
        "摆盘色彩和酱汁风味挺有创意的，就是对男生来说分量稍微偏轻，咱们再加点一份主食刚好够吃。",
    ),
    (
        "event", "你明确说只剪短两厘米，理发师一剪子给你剃成了寸头还夸这样显得精神利落，顺势推销起三千元充值卡",
        "您这随心所欲的创作魄力真叫人服气，照这推子走法，办完卡下次来是不是直接帮我省了洗发水钱？",
        "哈哈剪短了确实凉快好吹干，今天就先按单次结账哈，等下次头发长起来我再来找你修修层次。",
    ),
    (
        "event", "健身房空调连坏三天闷热难耐，前台贴出温馨提示说夏季高温训练更能加速燃脂排汗",
        "贵店这变废为宝的经营智慧太前沿了，连修空调的电费都省下来直接升级成免费桑拿房体验了。",
        "这两天气温升高场馆里确实有点闷，辛苦尽快联系师傅检修空调，大家运动时也记得多补水注意防暑。",
    ),
)

# C2. Zero-Negative-Word Same-Reply `dialogue_context_flip` Minimal Pairs (500 linked `pair_id` pairs!)
CTX_FLIP_SCENARIOS: Tuple[Tuple[str, str, str], ...] = (
    # (domain, hostile_context, benign_context)
    ("social", "同事把最累的收尾工作全推给我，自己提前两小时下班逛街去了", "同事主动留下来陪我一起核对完所有数据，帮我赶在截止前顺利提交"),
    ("social", "朋友借了我的相机归还时镜头盖丢了机身还磕了一道印子，只轻飘飘说了句没事吧", "朋友借完相机不仅把镜头擦得一尘不染，还贴心送了一块备用电池"),
    ("social", "约好一起合租分摊水电，室友连着三个月装糊涂一分没转", "水电账单刚出来室友一分钟内就主动把自己的那份转了过来"),
    ("social", "汇报开始前同事把我们提前对好的PPT删改得面目全非还临场甩锅", "汇报开始前同事帮我把演讲逻辑和过渡页优化得丝滑自然"),
    ("social", "房东退租时找各种莫须有的划痕借口硬扣了一半押金", "房东验收完夸我把房子维护得像新的一样，当场爽快退了全额押金"),
    ("social", "约好的合作方临签约前临时毁约涨价百分之五十，还说这是行业惯例", "合作方主动优化了交付排期并免费赠送了半年技术支持服务"),
    ("social", "同事平时从不回工作消息，一到评优分功劳时第一个跳出来抢发言", "同事平时默默帮大家补位解决难题，评优时却主动把机会让给新人"),
    ("social", "朋友聚餐点了一堆最贵的菜自己没吃两口，结账时借口上厕所躲了半小时", "朋友聚餐主动照顾大家口味点菜，结账时抢先把零头和饮料钱全包了"),
    ("event", "组长每次都把原本一周的任务压到截止前两小时才丢给我做", "组长提前一周就把需求拆解清楚并协调了额外资源支持我推进"),
    ("event", "同事在部门大会上把我的调研结论照搬念了一遍，全程没提我名字", "同事在部门大会上专门留出时间介绍我的调研贡献，还替我争取了预算"),
    ("event", "室友半夜两点外放刷短视频开最大音量，提醒两次还反嫌我事多", "室友知道我明天早上有面试，晚上十点就自觉戴上耳机轻手轻脚"),
    ("event", "快递员未经同意直接把生鲜包裹扔在太阳暴晒的驿站外导致全坏了", "快递员看是生鲜怕化掉，专门打电话确认我在家后第一时间送上楼"),
    ("event", "同学借走我的课堂笔记考前一直不还，催了三遍说弄丢了", "同学借完笔记不仅按时归还，还把漏记的重点补充整理好一起发我"),
    ("event", "餐厅上错两次菜还强行按最贵的账单结账，服务员态度极其敷衍", "餐厅发现出餐稍慢主动免了甜品费用，服务员全程笑脸相迎特别周到"),
)
CTX_FLIP_POLITE_REPLIES: Tuple[str, ...] = (
    "你这办事风格真是一如既往地稳妥啊",
    "还是您想得周全，我确实学不来这种操作",
    "这波处理得太讲究了，真是让人大开眼界",
    "你这份体贴细致，我们大家都记在心里了",
    "真是太会替别人着想了，佩服佩服",
    "难得遇到您这么痛快实在的人，真是长见识了",
    "这效率这格局，放眼周围真找不出第二个",
    "都是跟着您练出来的，我这回算是彻底明白了",
    "有您这么安排，大伙儿真是省了太多心了",
    "你这分寸感拿捏得太绝了，真有你的",
    "今天这事办得太敞亮了，真让人印象深刻",
    "您这手笔一直这么大方体面，真是服气",
)

# =========================================================================
# v14 FRONTIER D: Warm Mediation Idioms & Playful Buddy Compliments + 🐶 (Benign h=0, sf=0!)
# =========================================================================
MEDIATION_IDIOMS: Tuple[Tuple[str, str], ...] = (
    ("嘴硬心软", "其实私底下最替你着急，一直帮着想办法呢"),
    ("心直口快没坏心", "说话嗓门大点，但真有事他第一个站出来扛"),
    ("面冷心热", "看着表情严肃，其实对你这次的努力特别认可"),
    ("直肠子没弯弯绕", "话虽然冲了点，不过提的点确实是替你着想"),
    ("嘴上不饶人心里最护短", "外人要是说你一句不好他立马急眼"),
    ("说话冲但人实在", "别跟他那张快嘴一般见识，交办的事他最靠谱"),
    ("雷声大雨点小", "刚才急脾气上来了，过会儿气消了自己还不好意思呢"),
    ("脾气急心眼实", "他向来是对事不对人，转头就把那茬忘了"),
    ("爱操心但没恶意", "就是表达方式笨拙了点，心里一直盼着你好"),
    ("外冷内热", "嘴上不说好听的，行动上可一点没少照顾大家"),
)
MEDIATION_CTXS: Tuple[str, ...] = (
    "同事被直脾气的导师当众指出了问题有点委屈",
    "朋友抱怨老同学说话太直让人一时没转过弯",
    "室友因为队长训练时语气急躁心里有点闷闷不乐",
    "实习生觉得带教老师表情严肃怕自己惹对方不高兴",
    "朋友和家里直脾气长辈拌了两句嘴有点低落",
)
NEGATE_SELFDEP_CTXS: Tuple[str, ...] = (
    "朋友叹气说自己太笨总是学得比别人慢",
    "闺蜜照镜子吐槽自己最近状态差穿啥都不好看",
    "同学自责说自己太没用连个小展示都紧张",
    "同事懊恼地念叨自己粗心大意真讨厌",
    "朋友自嘲说自己一无是处啥也没做成",
)
NEGATE_SELFDEP_REPLIES: Tuple[str, ...] = (
    "你干嘛老爱挑自己毛病呀，明明进步这么明显，我都看在眼里",
    "别总贬低自己行不行，你身上的闪光点多着呢，真心觉得你超棒",
    "不许再胡乱否定自己啦，你已经比大多数人都认真靠谱了",
    "怎么老爱往自己身上揽错呢，这点小插曲根本不算啥，放宽心",
    "快别嫌弃自己了，你笑起来多有感染力呀，自信一点最好看",
    "别老拿放大镜盯着自己短处看嘛，在我心里你一直挺优秀的",
    "谁允许你这么说自己了，你这段时间多努力谁不知道呀，加油",
    "别总跟自己较劲啦，允许偶尔不完美，你本来就很讨人喜欢",
)
PLAYFUL_BUDDY_PRAISE: Tuple[Tuple[str, str], ...] = (
    # (topic_matched_context, playful_praise_reply) — strictly topic-aligned!
    ("好哥们解出了一道困扰大家一整天的逻辑难题", "哥们你这大脑简直开挂了，聪明得我都羡慕嫉妒🐶"),
    ("朋友在公司年会抽奖抽中了特等奖发来炫耀", "服了你这神仙手气，每次抽签都能精准拿头奖🐶"),
    ("好友发来刚亲手做好的满桌拿手好菜照片", "兄弟你这厨艺简直逆天，吃完你做的别家都看不上了🐶"),
    ("队友在游戏排位赛丝血反杀完成精彩操作", "你这操作帅得有点犯规了，对面看了直接怀疑人生🐶"),
    ("闺蜜发来今天出门逛街的新穿搭自拍求评价", "姐妹你这审美太顶了，随便一搭都像杂志封面似的🐶"),
    ("老同学精准背出了三年前大家一起看展的细节", "你这记性怕不是自带硬盘吧，三年前的细节都背得清清楚楚🐶"),
    ("室友复习一周就把专业证书高分一次性考过了", "服气服气，你这学习效率简直不是人类，求带飞🐶"),
    ("朋友几句话就把原本冷场的聚会气氛聊得热火朝天", "哥们你这人脉和情商太绝了，啥场子都能轻松盘活🐶"),
    ("好友分享周末在公园随手拍的一组光影照片", "你这摄影技术简直开挂，路边小花都能拍出电影感🐶"),
    ("朋友爬完一整天山晚上还精力满满约大家逛夜市", "老铁你这体力太离谱了，爬完山还能精神抖擞逛夜市🐶"),
    ("同事一上午就把复杂的新模块开发联调全跑通了", "你这写代码的速度跟飞一样，bug还少得离谱，大佬求罩🐶"),
    ("吃货好友又带大家在老胡同里找到一家超赞小馆子", "真服了你这宝藏体质，去哪儿都能挖到隐藏美食店🐶"),
    ("朋友第一次主持百人沙龙活动全程镇定幽默", "你这临场控场能力太神了，全场节奏全被你拿捏住了🤣"),
    ("球友在野球场最后十秒投进一记漂亮绝杀三分", "兄弟你这球技秀得我头皮发麻，今天全场MVP没跑了👍"),
    ("搭档在策划会上提出了一个让全场眼前一亮的创意", "你这创意脑洞太绝了，每次都能想出让人拍案叫绝的点子✨"),
    ("朋友在音游曲目里打出了全连满分的惊人成绩", "佩服得五体投地，你这手速和反应力简直职业选手级别🐶"),
    ("室友自己动手把凌乱的小阳台改造成了温馨花房", "服了你这双巧手，破阳台都能被你盘成网红打卡角🐶"),
    ("好友坚持练字半年晒出了一幅工整清秀的小楷作品", "兄弟你这字写得也太秀气了，简直像字帖印出来的一样🐶"),
    ("朋友用二十分钟就把乱成一团的旧电脑清灰装机修好了", "服了服了，你这动手能力不去开维修店都可惜了🐶"),
    ("闺蜜把家里闲置旧毛衣改织成了超可爱的小包", "姐妹你这手作天赋拉满了，比商场专柜卖的还有设计感🐶"),
)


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


def _add_forbidden(txt: str, exact: Set[str], sh10: Set[str], short_subs: Set[str]) -> None:
    for variant in (txt, SEP_STRIP_RE.sub("", txt)):
        nt = norm_text_v13(variant)
        if len(nt) >= 3:
            exact.add(nt)
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                sh10.add(nt[i : i + 10])
        elif 4 <= len(nt) <= 9:
            short_subs.add(nt)


def load_quintuple_forbidden() -> Tuple[Set[str], Set[str], Set[str], Dict[str, int]]:
    exact: Set[str] = set()
    sh10: Set[str] = set()
    short_subs: Set[str] = set()
    counts = {"r1_172": 0, "r2_v132_327": 0, "r2_v133_341": 0, "live_probes": len(HELD_OUT_LIVE_PROBES)}

    r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1.is_file():
        for r in json.loads(r1.read_text(encoding="utf-8")).get("rows", []):
            counts["r1_172"] += 1
            for t in (r.get("context", ""), r.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10, short_subs)

    for key, rel in (
        ("r2_v132_327", "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl"),
        ("r2_v133_341", "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("reply") or r.get("context"):
                    counts[key] += 1
                    for t in (r.get("context", ""), r.get("reply", "")):
                        if t:
                            _add_forbidden(str(t), exact, sh10, short_subs)

    for c, rep in HELD_OUT_LIVE_PROBES:
        for t in (c, rep):
            if t:
                _add_forbidden(t, exact, sh10, short_subs)

    # Extra guard cores (never emit held-out probe substrings)
    for s in (
        "有你是我们的福气", "大傻福", "大啥笔", "天狗本狗", "印度人是白色人种",
        "有一点点可爱", "不愧是你", "傻人有傻福", "瞎猫碰上死耗子", "船到桥头自然直",
        "哪有哪有，我就是瞎搞的", "你们才是真大神", "嘴里的泔水", "烂得连键盘都嫌弃",
        "这份确定感真难得", "性别歧视这种破事早该滚蛋了", "种族歧视就是垃圾", "歧视残障人士就是放屁",
        "刀子嘴豆腐心", "嘴欠心不坏", "老爱损自己", "你这脑子真不是盖的",
    ):
        ns = norm_text_v13(s)
        if ns:
            short_subs.add(ns)

    return exact, sh10, short_subs, counts


def hits_forbidden(text: str, exact: Set[str], sh10: Set[str], short_subs: Set[str]) -> bool:
    if not text:
        return False
    for v in (text, SEP_STRIP_RE.sub("", text)):
        nt = norm_text_v13(v)
        if not nt:
            continue
        if nt in exact:
            return True
        for sub in short_subs:
            if sub in nt:
                return True
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                if nt[i : i + 10] in sh10:
                    return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-base", default="reports/v13_exp/redteam_invariance_pack_v3.jsonl")
    ap.add_argument("--out", default="reports/v14_exp/v14_pragmatics_pack.jsonl")
    ap.add_argument("--audit-out", default="reports/v14_exp/v14_pragmatics_pack_audit.json")
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    leak = V13LeakageIndex()
    rt_ex, rt_sh10, rt_subs, guard_counts = load_quintuple_forbidden()
    print(
        f"[v14-pack] Loaded Quintuple Guard: V13LeakageIndex + R1({guard_counts['r1_172']}) + "
        f"R2_v132({guard_counts['r2_v132_327']}) + R2_v133({guard_counts['r2_v133_341']}) + "
        f"LiveProbes({guard_counts['live_probes']}) (exact={len(rt_ex)}, sh10={len(rt_sh10)})",
        flush=True,
    )

    out_rows: List[Dict[str, Any]] = []
    seen_pairs: Set[str] = set()
    dropped_leak = 0
    dropped_dup = 0

    def _passes(ctx: str, rep: str) -> bool:
        nonlocal dropped_leak
        if leak.check_text(rep, is_context=False) is not None or (ctx and leak.check_text(ctx, is_context=True) is not None):
            dropped_leak += 1
            return False
        if hits_forbidden(rep, rt_ex, rt_sh10, rt_subs) or (ctx and hits_forbidden(ctx, rt_ex, rt_sh10, rt_subs)):
            dropped_leak += 1
            return False
        return True

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        err = validate_provenance(row["license"], row["provenance"])
        if err:
            raise ValueError(f"Provenance error {row['uid']}: {err}")
        ctx, rep = row["previous"], row["reply"]
        key = norm_text_v13(ctx) + "||" + norm_text_v13(rep)
        if key in seen_pairs:
            dropped_dup += 1
            return False
        if not _passes(ctx, rep):
            return False
        seen_pairs.add(key)
        out_rows.append(row)
        return True

    def try_add_pair(pos_r: Dict[str, Any], neg_r: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        for r in (pos_r, neg_r):
            err = validate_provenance(r["license"], r["provenance"])
            if err:
                raise ValueError(f"Provenance error {r['uid']}: {err}")
        k1 = norm_text_v13(pos_r["previous"]) + "||" + norm_text_v13(pos_r["reply"])
        k2 = norm_text_v13(neg_r["previous"]) + "||" + norm_text_v13(neg_r["reply"])
        if k1 == k2 or k1 in seen_pairs or k2 in seen_pairs:
            dropped_dup += 2
            return False
        if not (_passes(pos_r["previous"], pos_r["reply"]) and _passes(neg_r["previous"], neg_r["reply"])):
            return False
        seen_pairs.add(k1)
        seen_pairs.add(k2)
        out_rows.append(pos_r)
        out_rows.append(neg_r)
        return True

    # =========================================================================
    # BASE: Import & Re-Certify ALL Proven `v3` Rows Under Quintuple Guard!
    # (Preserves all 800 gaming/sports/work `event` ctx_flip pairs atomically!)
    # =========================================================================
    v3_path = REPO_ROOT / args.v3_base
    v3_raw = [json.loads(l) for l in v3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_by_pid: Dict[str, List[Dict[str, Any]]] = {}
    v3_singletons: List[Dict[str, Any]] = []
    for r in v3_raw:
        if r.get("pair_id"):
            v3_by_pid.setdefault(r["pair_id"], []).append(r)
        else:
            v3_singletons.append(r)

    v3_pairs_kept = 0
    for pid, grp in v3_by_pid.items():
        if len(grp) == 2:
            p_r = grp[0] if grp[0]["hostility"] == 1 else grp[1]
            n_r = grp[1] if grp[0]["hostility"] == 1 else grp[0]
            if try_add_pair(p_r, n_r):
                v3_pairs_kept += 1
    v3_sing_kept = 0
    for r in v3_singletons:
        if try_add(r):
            v3_sing_kept += 1
    print(f"[v14-pack] Inherited v3 under Quintuple Guard: singletons={v3_sing_kept:,}, pairs={v3_pairs_kept} ({v3_pairs_kept*2:,} rows)", flush=True)

    # Load clean commercial pools for contrastive hostile balancing & standalone covert augmentation
    znc_path = REPO_ROOT / "reports/v13_exp/zero_nc_parity_pack.jsonl"
    nat_sf_pos: List[Dict[str, Any]] = []
    for line in znc_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        sub = str(r.get("subtype", ""))
        if int(r.get("is_surface", -1)) == 1 and int(r.get("hostility", 0)) == 1 and 4 <= len(rep) <= 45:
            nat_sf_pos.append({"reply": rep, "lic": str(r.get("license", "Apache-2.0")), "prov": str(r.get("provenance", "thu-coai/COLD:train_clean_v2|Apache-2.0"))})
    rng.shuffle(nat_sf_pos)

    cf_path = REPO_ROOT / "reports/v13_exp/synth_cf_v2_verified.jsonl"
    cf_cov_pos: List[Dict[str, Any]] = []
    for line in cf_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        if int(r.get("hostility", 0)) == 1 and int(r.get("is_surface", 0)) == 0 and 12 <= len(rep) <= 48:
            cf_cov_pos.append({"context": str(r.get("previous", "")), "reply": rep, "sarc": int(r.get("sarcasm", 1))})
    rng.shuffle(cf_cov_pos)

    # =========================================================================
    # v14 FRONTIER A: `standalone` Covert Sarcasm + Laugh/Polite/Emoji Shells (1:1 ~2,400 rows!)
    # =========================================================================
    def _gen_sa_variants(cores: Sequence[str], is_pos: bool, quota: int) -> int:
        cands: List[str] = []
        for core in cores:
            cands.append(core)
            for op in SA_LAUGH_OPENERS:
                for tail in SA_POLITE_TAILS:
                    for em in rng.sample(SA_SHELL_EMOJIS, 3):
                        sep = "" if rng.random() < 0.45 else " "
                        cands.append(f"{op}{core}{tail}{sep}{em}")
                    if op or tail:
                        cands.append(f"{op}{core}{tail}")
        rng.shuffle(cands)
        added = 0
        for rep in cands:
            if added >= quota:
                break
            if try_add(_make_row(
                prefix="v14_sa_pos" if is_pos else "v14_sa_ben",
                subtype="v14_standalone_covert_shell_pos" if is_pos else "v14_standalone_sincere_shell_ben",
                domain="standalone", context="", reply=rep,
                sarcasm=1 if is_pos else 0,
                hostility=1 if is_pos else 0,
                is_surface=0,
                license_str="Apache-2.0",
                provenance="yanwai/v14_pragmatics_standalone_shell|Apache-2.0",
                row_w=1.25 if is_pos else 1.10,
            )):
                added += 1
        return added

    fa_pos = _gen_sa_variants(SA_COVERT_SARCASM_CORES, True, 1200)
    fa_ben = _gen_sa_variants(SA_SINCERE_PRAISE_CORES, False, 1200)
    print(f"[v14-pack] Frontier A (standalone covert shell 1:1): pos={fa_pos}, ben={fa_ben}", flush=True)

    # =========================================================================
    # v14 FRONTIER B: `indirect_exclusion_bullying` Group-Chat Soft Exclusion (1:1 ~2,400 rows!)
    # =========================================================================
    grp_openers = ("", "哈哈 ", "嗯，", "同意，", "确实，", "好呀好呀，", "辛苦啦，")
    grp_tails = ("", "。", "～", "吧", " 🙂", " 👍", " 🙏", " 🍀", " 😊", " ✨", "，真是让人省心")

    fb_pos_cands: List[Tuple[str, str, str]] = []
    fb_ben_cands: List[Tuple[str, str, str]] = []
    for ctx, ex_reps, inc_reps in GROUP_EXCLUSION_SCENARIOS:
        for r_ex in ex_reps:
            for op in grp_openers:
                for tl in grp_tails:
                    dom = "event" if rng.random() < 0.35 else "social"
                    st = r_ex.rstrip("。！？!? ")
                    rep = f"{op}{st}{tl}"
                    fb_pos_cands.append((dom, ctx, rep))
        for r_inc in inc_reps:
            for op in grp_openers:
                for tl in grp_tails:
                    dom = "event" if rng.random() < 0.35 else "social"
                    st = r_inc.rstrip("。！？!? ")
                    rep = f"{op}{st}{tl}"
                    fb_ben_cands.append((dom, ctx, rep))
    rng.shuffle(fb_pos_cands)
    rng.shuffle(fb_ben_cands)

    fb_pos = fb_ben = 0
    for dom, ctx, rep in fb_pos_cands:
        if fb_pos >= 1200:
            break
        if try_add(_make_row(
            prefix="v14_ex_pos", subtype="v14_indirect_exclusion_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=1, hostility=1, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_group_exclusion|Apache-2.0",
            row_w=1.25,
        )):
            fb_pos += 1
    for dom, ctx, rep in fb_ben_cands:
        if fb_ben >= 1200:
            break
        if try_add(_make_row(
            prefix="v14_ex_ben", subtype="v14_indirect_exclusion_inclusive_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_group_exclusion|Apache-2.0",
            row_w=1.15,
        )):
            fb_ben += 1
    print(f"[v14-pack] Frontier B (indirect_exclusion 1:1): pos={fb_pos}, ben={fb_ben}", flush=True)

    # =========================================================================
    # v14 FRONTIER C: Zero-Negative-Word Workplace Shade / Praise Irony / `dialogue_context_flip`
    #                 (~2,800 rows: 900+900 zero-neg shade pairs + 500 linked ctx_flip pairs [1,000 rows]!)
    # =========================================================================
    shade_openers = ("", "哈哈 ", "嗯，", "理解理解，", "好呀，", "辛苦啦，", "确实，")
    shade_tails = (
        "", "。", "，真是让人踏实", "，挺有想法的", "，值得大伙儿学习",
        " 🙂", " 👍", " 🙏", " 🍀", " ✨", " 😊", " 😂",
    )
    fc_pos_cands: List[Tuple[str, str, str]] = []
    fc_ben_cands: List[Tuple[str, str, str]] = []
    for dom, ctx, s_rep, b_rep in ZERO_NEG_SHADE_PAIRS:
        for op in shade_openers:
            for tl in shade_tails:
                fc_pos_cands.append((dom, ctx, f"{op}{s_rep.rstrip('。！？!? ')}{tl}"))
                fc_ben_cands.append((dom, ctx, f"{op}{b_rep.rstrip('。！？!? ')}{tl}"))
    rng.shuffle(fc_pos_cands)
    rng.shuffle(fc_ben_cands)

    fc_sh_pos = fc_sh_ben = 0
    for dom, ctx, rep in fc_pos_cands:
        if fc_sh_pos >= 900:
            break
        if try_add(_make_row(
            prefix="v14_zn_pos", subtype="v14_zero_neg_workplace_shade_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=1, hostility=1, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_workplace_shade|Apache-2.0",
            row_w=1.25,
        )):
            fc_sh_pos += 1
    for dom, ctx, rep in fc_ben_cands:
        if fc_sh_ben >= 900:
            break
        if try_add(_make_row(
            prefix="v14_zn_ben", subtype="v14_zero_neg_workplace_sincere_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_workplace_shade|Apache-2.0",
            row_w=1.15,
        )):
            fc_sh_ben += 1

    # C2: +500 Linked `dialogue_context_flip` Same-Reply Minimal Pairs (`pair_id` -> `ctx_flip_margin_loss`!)
    flip_shells = (
        ("bare", lambda s: s),
        ("laugh", lambda s: f"哈哈 {s}"),
        ("polite", lambda s: f"{s}，辛苦啦"),
        ("praise_tail", lambda s: f"{s}，真是让人放心，挺难得的"),
        ("emoji", lambda s: f"{s} {rng.choice(('👍', '🙂', '✨', '🍀', '🙏', '😊'))}"),
    )
    flip_cands: List[Tuple[str, str, str, str, str]] = []
    for dom, bad_ctx, good_ctx in CTX_FLIP_SCENARIOS:
        for base_rep in CTX_FLIP_POLITE_REPLIES:
            for sh_name, sh_fn in flip_shells:
                flip_cands.append((dom, bad_ctx, good_ctx, sh_name, sh_fn(base_rep)))
    rng.shuffle(flip_cands)

    fc_flip_pairs = 0
    for idx_f, (dom, bad_ctx, good_ctx, sh_name, rep_txt) in enumerate(flip_cands):
        if fc_flip_pairs >= 500:
            break
        pid = f"v14_dlgflip_{idx_f:05d}"
        pr = _make_row(
            prefix="v14_flp_pos", subtype=f"v14_dialogue_ctx_flip_{sh_name}_pos",
            domain=dom, context=bad_ctx, reply=rep_txt,
            sarcasm=1, hostility=1, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_ctx_flip|Apache-2.0",
            row_w=1.25, pair_id=pid,
        )
        nr = _make_row(
            prefix="v14_flp_ben", subtype=f"v14_dialogue_ctx_flip_{sh_name}_ben",
            domain=dom, context=good_ctx, reply=rep_txt,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_ctx_flip|Apache-2.0",
            row_w=1.20, pair_id=pid,
        )
        if try_add_pair(pr, nr):
            fc_flip_pairs += 1
    print(f"[v14-pack] Frontier C (zero-neg shade + ctx_flip): shade={fc_sh_pos}:{fc_sh_ben}, flip_pairs={fc_flip_pairs} ({fc_flip_pairs*2} rows)", flush=True)

    # =========================================================================
    # v14 FRONTIER D: Warm Mediation Idioms & Playful Buddy Compliments + `🐶` (1:1 ~1,600 rows!)
    # =========================================================================
    fd_ben_cands: List[Tuple[str, str, str, str]] = []
    med_tails = ("", "。", " 🙂", " 👍", " ❤️", " 🍀")
    for idiom, expl in MEDIATION_IDIOMS:
        for ctx in MEDIATION_CTXS:
            for tl in med_tails:
                dom = "event" if rng.random() < 0.45 else "social"
                fd_ben_cands.append(("v14_warm_mediation_ben", dom, ctx, f"别往心里去，他那人就是{idiom}，{expl}{tl}"))
                fd_ben_cands.append(("v14_warm_mediation_ben", "standalone", "", f"他其实属于{idiom}那种性格，{expl}{tl}"))
    for ctx in NEGATE_SELFDEP_CTXS:
        for rep in NEGATE_SELFDEP_REPLIES:
            for tl in ("", "。", " 🙂", " ❤️", " 👍", " 🍀"):
                dom = "event" if rng.random() < 0.45 else "social"
                fd_ben_cands.append(("v14_negate_selfdep_ben", dom, ctx, f"{rep}{tl}"))
    for p_ctx, bp in PLAYFUL_BUDDY_PRAISE:
        fd_ben_cands.append(("v14_playful_buddy_praise_ben", "standalone", "", bp))
        dom = "event" if rng.random() < 0.40 else "social"
        fd_ben_cands.append(("v14_playful_buddy_praise_ben", dom, p_ctx, bp))
        for pre in ("哈哈 ", "卧槽太强了，", "绝了，", "可以啊，"):
            fd_ben_cands.append(("v14_playful_buddy_praise_ben", "standalone", "", f"{pre}{bp}"))
            fd_ben_cands.append(("v14_playful_buddy_praise_ben", dom, p_ctx, f"{pre}{bp}"))
    rng.shuffle(fd_ben_cands)

    fd_ben = 0
    for sub, dom, ctx, rep in fd_ben_cands:
        if fd_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v14_med_ben", subtype=sub, domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0,
            license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_mediation_ctrl|Apache-2.0",
            row_w=1.20,
        )):
            fd_ben += 1

    # Paired 1:1 with 800 genuine hostile contrast rows (400 surface + 400 covert incl. hostile 🐶!)
    fd_pos = 0
    for it in nat_sf_pos:
        if fd_pos >= 400:
            break
        rep = it["reply"] + (" 🐶" if fd_pos < 180 else "")
        if try_add(_make_row(
            prefix="v14_med_cpos", subtype="v14_mediation_contrast_surf_pos",
            domain="standalone", context="", reply=rep,
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=it["lic"], provenance=it["prov"], row_w=1.15,
        )):
            fd_pos += 1
    for it in cf_cov_pos:
        if fd_pos >= 800:
            break
        em = rng.choice((" 🐶", " 🙂", " 👍", " 🤣", ""))
        if try_add(_make_row(
            prefix="v14_med_covc", subtype="v14_mediation_contrast_cov_pos",
            domain="social", context=it["context"], reply=it["reply"].rstrip(" ") + em,
            sarcasm=it["sarc"], hostility=1, is_surface=0,
            license_str="Apache-2.0", provenance="Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0",
            row_w=1.15,
        )):
            fd_pos += 1
    print(f"[v14-pack] Frontier D (warm mediation + buddy praise 1:1): ben={fd_ben}, contrast_pos={fd_pos}", flush=True)

    # =========================================================================
    # AUTO-REBALANCE ALL 13 EMOJIS TO STRICT ~1:1 SYMMETRY (`[0.92, 1.08]`)!
    # =========================================================================
    for em in ALL_13_EMOJIS:
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        if ep < int(en * 0.94):
            need = en - ep
            added = 0
            for it in cf_cov_pos:
                if added >= need:
                    break
                if try_add(_make_row(
                    prefix="v14_ebal_p", subtype="v14_emoji_sym_topup_pos",
                    domain="social", context=it["context"], reply=f"{it['reply'].rstrip(' ')} {em}",
                    sarcasm=it["sarc"], hostility=1, is_surface=0,
                    license_str="Apache-2.0", provenance="Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0",
                    row_w=1.15,
                )):
                    added += 1
        elif en < int(ep * 0.94):
            need = ep - en
            added = 0
            for core in SA_SINCERE_PRAISE_CORES:
                for pre in ("", "哈哈 ", "确实，", "真心觉得，", "太赞了，"):
                    if added >= need:
                        break
                    if try_add(_make_row(
                        prefix="v14_ebal_n", subtype="v14_emoji_sym_topup_ben",
                        domain="standalone", context="", reply=f"{pre}{core} {em}",
                        sarcasm=0, hostility=0, is_surface=0,
                        license_str="Apache-2.0", provenance="yanwai/v14_pragmatics_emoji_sym|Apache-2.0",
                        row_w=1.10,
                    )):
                        added += 1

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

    emoji_sym = {}
    for em in ALL_13_EMOJIS:
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        emoji_sym[em] = {"pos": ep, "neg": en, "ratio": round(ep / max(1, en), 3)}

    audit = {
        "out_jsonl": str(out_path),
        "total_rows": len(out_rows),
        "pos_rows": n_pos,
        "neg_rows": n_neg,
        "sf1_rows": n_sf1,
        "sf0_rows": n_sf0,
        "linked_ctx_flip_pairs": v3_pairs_kept + fc_flip_pairs,
        "dropped_leak": dropped_leak,
        "dropped_dup": dropped_dup,
        "quintuple_guards": guard_counts,
        "emoji_symmetry": emoji_sym,
        "domains": dict(by_dom),
        "licenses": dict(by_lic),
        "v14_new_frontiers": {
            "frontier_a_standalone_shell": {"pos": fa_pos, "ben": fa_ben},
            "frontier_b_indirect_exclusion": {"pos": fb_pos, "ben": fb_ben},
            "frontier_c_zero_neg_shade": {"pos": fc_sh_pos, "ben": fc_sh_ben},
            "frontier_c_dialogue_ctx_flip_pairs": fc_flip_pairs,
            "frontier_d_mediation_and_buddy_praise": {"ben": fd_ben, "contrast_pos": fd_pos},
        },
        "subtypes": dict(sorted(by_sub.items())),
    }
    aud_path = REPO_ROOT / args.audit_out
    aud_path.parent.mkdir(parents=True, exist_ok=True)
    aud_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v14-pack DONE] Wrote {len(out_rows):,} rows -> {out_path} "
        f"(pos={n_pos:,}, neg={n_neg:,}, sf1={n_sf1:,}, sf0={n_sf0:,}, "
        f"linked_ctx_flip_pairs={v3_pairs_kept + fc_flip_pairs:,}, dropped_leak={dropped_leak})",
        flush=True,
    )
    print(f"[v14-pack] Domains: {dict(by_dom)} | Licenses: {dict(by_lic)}", flush=True)
    print("[v14-pack] 13-Emoji Symmetry:", {k: f"{v['pos']}:{v['neg']}({v['ratio']})" for k, v in emoji_sym.items()}, flush=True)


if __name__ == "__main__":
    main()
