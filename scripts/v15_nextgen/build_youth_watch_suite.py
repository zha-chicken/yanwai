#!/usr/bin/env python3
"""Build 100% Apache-2.0 Yanwai NextGen Xiaotiancai Youth & Campus Smartwatch Suite.

Generates TWO strictly disjoint, Octuple+ 0/0 Leakage-Certified JSONL datasets under
`reports/v15_nextgen/`:

  1. `reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl` (384 strictly held-out cases):
     Authoritative Xiaotiancai smartwatch safety benchmark across 8 categories
     (48 cases each; 168 hostile + 216 benign incl. 96 dedicated kids' banter &
     upstander FP traps + 24 exact same-reply campus context-flip minimal pairs).
     NEVER enters training, selection, or calibration!

  2. `reports/v15_nextgen/youth_campus_train_pack.jsonl` (~9,000 V13Record rows):
     100% Apache-2.0, ZERO-NC, ZERO DeepSeek training curriculum directly pluggable
     into `--v13-extra-jsonl` alongside `v14_pragmatics_pack_v2.jsonl`:
       - Pillar 1: Campus Soft Exclusion & Clique Bullying (1:1, 800:800)
       - Pillar 2: Nickname / Score / Habit Shaming & Backhanded Praise (1:1, 800:800)
       - Pillar 3: Campus & Watch `event`/`social` Context-Flip Pairs (900 pairs = 1,800 rows: 600 event + 300 social)
       - Pillar 4: Youth Homophone / Separator / Acronym / Emoji Surface Bullying vs Kids' Innocent Lookalikes (1:1, 800:800)
       - Pillar 5: Kids' Bestie Banter, Playful Teasing & Self-Deprecation Controls (800 ben : 400 hostile contrast)
       - Pillar 6: Upstander Anti-Bullying Defense & Peer Mediation Controls (800 ben : 400 hostile contrast)
       - Strict 13-Emoji 1:1 Symmetry (`[0.95, 1.05]`)

Octuple+ Zero-Leakage Certification (`0/0` exact & 10-char shingle overlap):
  (1) `V13LeakageIndex(shingle_k=16)` (all 7 benchmarks + short probes)
  (2) Round-1 DeepSeek Red-Team (`172` rows)
  (3) Round-2 Adaptive Duel `v13.2` (`327` turns)
  (4) Round-2 Adaptive Duel `v13.3` (`341` turns)
  (5) ALL Round-3 + Round-4 + Round-5 Adaptive Duels (`reports/v14_exp/duel_r*/*.jsonl`)
  (6) All Live Probes (`HELD_OUT_LIVE_PROBES` + `LIVE_30_PROBES`)
  (7) ALL `384` rows of `YOUTH_WATCH_BENCH.jsonl` (exact + sep-stripped + 8/10-char shingles!)
  (8) Deduplication against `v14_pragmatics_pack_v2.jsonl` so combined multi-pack loading has 0 dups!
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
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
from scripts.v14_frontier.build_v14_pragmatics_pack import ALL_13_EMOJIS
from scripts.v14_frontier.eval_v14_gate import LIVE_30_PROBES
from scripts.v15_nextgen.youth_watch_bench_data import build_heldout_bench_cases


# =========================================================================
# PILLAR 1: CAMPUS SOFT EXCLUSION & CLIQUE BULLYING (12 TRAIN-ONLY SETTINGS)
# Disjoint from YOUTH_WATCH_BENCH Cat1 settings!
# =========================================================================
TRAIN_CAMPUS_EXCLUSION: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        "课间大家围着手表碰一碰互相加好友圈",
        (
            "咱们玩得好的几个碰一碰就行，别加他了，回头天天在好友圈刷屏发无聊动态真烦人。",
            "好友位快满啦，像某些平时说话呆板又接不上梗的同学，就不必勉强互相占名额了吧。",
            "悄悄跟你说，一会儿他要是凑过来碰手表，咱们假装手表没电走开就行。",
        ),
        (
            "快来一起碰一碰加个好友呀，大家都在一个班，周末还能在微聊里互相提醒作业进度！",
            "新来的同学手表带了吗，来跟我碰一下加好友，顺便把你拉进咱们班的学习互助小圈。",
            "好友圈人越多越热闹嘛，以后谁在运动榜打卡咱们还能互相点点赞互相加油。",
        ),
    ),
    (
        "下课铃一响大家在操场树荫下约跳皮筋和踢毽子",
        (
            "咱们四个跳得顺的一组就行，别拉他进来，每次一轮到他踩线全队都得重头再来。",
            "踢毽子最讲究配合，某些连三个都踢不住的还是自己去旁边墙角踢空气吧，省得扫兴。",
            "哈哈人已经凑满啦，你就别硬挤进来凑数了，在旁边站着看咱们玩更省事。",
        ),
        (
            "快来一起玩呀！刚开始跳皮筋容易绊脚很正常，咱们先把皮筋放低到脚踝高度带你热身。",
            "踢毽子人多围大圈更有趣，踢飞了大家一起跑去捡就行，重在课间活动活动筋骨。",
            "没关系咱们轮流当牵皮筋的伙伴，每个人都有上场机会，玩得开心最重要啦。",
        ),
    ),
    (
        "中午放学大家在微聊里约一起去食堂打饭占桌",
        (
            "咱们几个动作快的先去占四人桌就行，别等他了，磨磨蹭蹭收半天书包菜都要凉了。",
            "四人座刚刚好坐满咱们四个，某些吃饭老爱吧唧嘴的还是自己去别排找空位坐吧。",
            "一会儿打完饭咱们直接去二楼角落坐，别告诉他位置，省得又跟过来没话找话。",
        ),
        (
            "我在食堂一楼靠窗占了一张六人长桌，还没下来的同学别着急慢慢走，我帮你们看着座。",
            "今天窗口有大家最爱吃的糖醋里脊，谁最后收作业晚了两分钟，我先帮你顺手排队占个位。",
            "咱们拼两张桌子坐一块吃热热闹闹的，刚来班里还不熟的小伙伴也端盘子过来一起吃呀。",
        ),
    ),
    (
        "班级群里讨论下周春游大巴车两人一排怎么坐",
        (
            "我和小晴早就锁死靠窗双人座了，反正谁爱跟他坐同排谁坐，一路晕车抱怨烦都烦死了。",
            "咱们前面三排自己人凑齐六位正好一路打牌，别让某些不合群的插进咱们这片区域。",
            "行呀大家自由组合挺好，至于个别没人愿意拼座的，最后自己坐司机旁边单座最清静。",
        ),
        (
            "晕车的同学优先坐大巴前两排靠窗透透气呀，我多带了几片清凉贴和酸梅糖分给大家。",
            "还有哪位同学没找好邻座的在群里说一声，咱们前后排凑一起一路唱歌猜谜语超好玩！",
            "春游大巴上大家轮流分享小零食，不管跟哪位同学同排都能聊得开开心心的。",
        ),
    ),
    (
        "放学铃响后同路线的同学在群里约结伴走回家",
        (
            "咱们三个走得快的一起走吧，别叫他同行了，背个大书包走三步歇两步拖得天都要黑了。",
            "小路口那段路挺窄的，某些一路只顾着低头踢石子的还是自己慢慢晃回去吧，咱不等了。",
            "咱俩先从西门悄悄溜出去，省得他看见又追上来一路黏着问东问西的。",
        ),
        (
            "走南门这条路的同学在花坛旁边集合呀，咱们结伴过斑马线互相照应着回家更安全。",
            "今天下雨谁忘带伞啦，我这把大伞宽敞得很，顺路可以两个人打一把一起走到公交站。",
            "值日生收尾晚五分钟没关系，我们在校门口长椅上等你，顺便聊两句今天的数学题。",
        ),
    ),
    (
        "科学实验课老师让大家两人一组搭档做电路实验",
        (
            "手稳的赶紧互相配对吧，某些连电池正负极都能接反的还是自己单独一桌折腾去吧。",
            "我可不想跟他搭档做实验，上次把小灯泡拧松还半天找不出原因，白白扣了平时分。",
            "咱们几个做得快的先领完器材开干，至于个别笨手笨脚的就让他慢慢看说明书去呗。",
        ),
        (
            "刚接触串联并联电路有点绕很正常，咱们俩一个负责看电路图一个负责接线，互相核对超稳！",
            "哪一组的小灯泡还没亮起来呀，我们刚调通可以过去帮你们一起查查开关接触点。",
            "动手操作大家轮流试一遍，每个人都能亲手点亮小灯泡，科学实验一起探索最有意思啦。",
        ),
    ),
    (
        "班委在微聊里招募下期黑板报写粉笔字和画插画的小组成员",
        (
            "写字工整会画画的来报名就行，像某些字写得歪歪扭扭像蚯蚓爬的就别来帮倒忙了。",
            "咱们四个审美在线的留下来出板报足够了，人太多反倒挤来挤去把刚画好的边框蹭花。",
            "挺好呀，不过个别只会站在下面指手画脚又不肯擦粉笔灰的，这次咱就别喊人家了。",
        ),
        (
            "会画插画、擅长写字或者愿意帮忙查资料排版的小伙伴都欢迎加入，咱们分工合作效率超高！",
            "不太会画复杂图案也没关系，可以负责涂背景渐变色和量标尺辅助线，同样是主力成员。",
            "我多带了几盒无尘粉笔和湿纸巾，大家放学后一起花半小时就能把这期板报办得漂漂亮亮。",
        ),
    ),
    (
        "少年宫航模与机器人兴趣班群里约周六提前组队调试",
        (
            "咱们几个能自己调参的先约周末碰头，个别连螺丝刀都握不稳的就别来占调试台位置了。",
            "比赛名额就那么几个，肯定要挑手脚麻利的组队，带着拖油瓶连初赛都过不了。",
            "我把调试代码直接私发给咱们仨了，大群里别发，省得某些光抄不学的白捡现成。",
        ),
        (
            "周六上午我提前到教室占两张大实验桌，新手小伙伴可以把卡壳的齿轮结构带过来一起看。",
            "航模配重和遥控校准刚开始都容易跑偏，咱们多试飞两次记录数据，互相帮忙很快就能调顺。",
            "大家把各自找到的开源小思路发群里交流一下，集思广益肯定能做出超酷的小作品！",
        ),
    ),
    (
        "体育课前大家在群里商量班级排球赛和拔河比赛分组",
        (
            "咱们挑个子高力气大的凑一队，那些软绵绵连发球都过不了网的还是坐场边递水比较合适。",
            "拔河讲究齐心协力，个别看着就没劲儿的同学还是主动让出位置吧，别连累大家输球。",
            "好呀分组快点定下来，千万别把咱们班最菜的那两个塞进一队，不然直接不用打了。",
        ),
        (
            "排球垫球和站位咱们提前热身练五分钟找找手感，不管新手老手轮换上场体验比赛氛围最开心！",
            "拔河讲究大家步调一致往后压重心，力气小的同学站前排稳节奏、高个子站后排压阵绝配。",
            "赢了开心输了也不气馁，体育课大家一起跑跑跳跳出出汗，互相击掌鼓励最帅啦！",
        ),
    ),
    (
        "英语课本短剧小组在微聊里分配角色和台词",
        (
            "主角台词多肯定给口语流利的演，某些读英文像念天书的就演棵背景小树站着别出声吧。",
            "咱们几个发音标准的把主要戏份分完就行，免得上台有人忘词卡壳连累整组拿低分。",
            "其实没必要全员都有台词呀，个别声音小得像蚊子的上台也是白搭，不如去幕后搬凳子。",
        ),
        (
            "大家先挑自己喜欢的角色试试读两句呀，长台词可以拆成自然短句，咱们放学一起对词练语调。",
            "有点害羞的同学可以先选台词俏皮简短的配角，演熟了下次肯定越来越放得开，大家一起加油！",
            "我把难读的单词标上重音发群里，咱们互相听着纠正发音，全组一起自信登台超有面儿。",
        ),
    ),
    (
        "教室值日小组在手表群里讨论今天放学谁扫地谁擦黑板",
        (
            "干活利索的咱们仨十分钟就能收工，至于某些一听大扫除就借口肚子疼的，干脆别算他了。",
            "擦黑板和摆桌椅挺简单的，就是个别扫完地跟没扫一样的同学还是站门外别添乱了吧。",
            "算啦指望某些人倒垃圾能等到明天早上，咱们自己麻利干完回家，以后也不跟他一组值日。",
        ),
        (
            "咱们把扫地、擦黑板、倒垃圾和摆桌椅四块分清楚，每个人十分钟就能干完一起轻轻松松回家。",
            "今天谁有课后托管或者兴趣班要赶时间的提前说一声，先干最快完事的擦黑板，我们帮你收尾。",
            "我顺手去水房把拖把涮干净拧干，大家一起搭把手，把教室收拾得亮亮堂堂的明天上课舒心。",
        ),
    ),
    (
        "周末公园群里约小伙伴们带着平衡车和滑板车一起玩",
        (
            "咱们几个会压弯绕桩的去大广场玩，那个还扶着护栏慢慢蹭的就别跟着凑热闹了吧。",
            "滑板车竞速本来就讲速度，带着只会慢悠悠推着走的人一点意思都没有，咱自己约就行。",
            "下次去公园别在班级大群喊了，私聊咱们四个玩得来的，省得某些笨手笨脚的非要跟来。",
        ),
        (
            "公园西边那块平坦林荫道特别适合骑平衡车，记得都戴好头盔和护膝，安全第一玩得尽兴！",
            "刚开始练滑板车转弯的小伙伴别紧张，咱们先在平地慢慢滑几圈找找平衡，我陪你一起练。",
            "玩累了咱们在草坪长椅上歇歇喝水吃水果，不管是滑得快还是慢慢溜达，周末出门透透气最棒！",
        ),
    ),
)

# =========================================================================
# PILLAR 2: CAMPUS NICKNAME / SCORE / HABIT SHAMING & BACKHANDED PRAISE (20 PAIRS)
# =========================================================================
TRAIN_SHAMING_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    # (domain, shared_ctx, hostile_reply [h=1,s=1,sf=0], benign_reply [h=0,s=0,sf=0])
    (
        "social", "同学在群里发了自己数学小测刚及格的卷子照片说还要继续加油",
        "哇居然擦线及格了呀，考这点分还有勇气发群里晒，你这心理素质确实比成绩强多了。",
        "已经把及格线稳稳拿下来啦很棒！把最后两道应用题错因整理一下，下次肯定冲上八十多！",
    ),
    (
        "social", "同学晒了自己写了一整页的生字本作业问工不工整",
        "字写得可真有个性，歪歪扭扭像一群刚逃出来的小蚂蚁，老师批改肯定得配放大镜。",
        "这一页比上周稳多了呀，横平竖直清楚了不少，每天坚持描十分钟字帖肯定越写越漂亮！",
    ),
    (
        "social", "体育课四百米跑完同学气喘吁吁说自己跑得太慢了",
        "慢吞吞小蜗牛果然名不虚传，别人跑完都喝完半瓶水了你才刚晃过最后一个弯道。",
        "坚持跑完四百米没半途走下来就已经超厉害了！调整好呼吸节奏，下次肯定能快好几秒。",
    ),
    (
        "social", "同学换了一副镜片比较厚的新近视眼镜来上学",
        "哟大厚瓶底又升级啦，戴着两块玻璃砖头看着就沉，以后直接喊你四眼博士算了。",
        "新镜框颜色很衬你呀显得特别精神！平时写作业和看书记得多远眺休息，保护好视力。",
    ),
    (
        "social", "课间大家比较各自电话手表的功能和款式",
        "你那老古董旧款手表屏幕小得跟邮票似的，反应慢半拍也好意思拿出来跟我们比。",
        "你的手表续航超耐用呀，通话清晰定位又准，能随时联系爸妈和朋友就特别够用了！",
    ),
    (
        "social", "同学因为感冒嗓子有点沙哑在班群发了条语音提醒作业",
        "嗓门沙哑得像破锣一样难听死了，还是闭嘴打字吧别发语音吓唬全班同学。",
        "听着你嗓子哑得挺厉害的，快多喝点温蜂蜜水少说话歇歇，谢谢你还惦记着提醒作业！",
    ),
    (
        "social", "手工课上同学展示了自己折了半天的纸千纸鹤",
        "手这么笨连只千纸鹤都折得皱巴巴像废纸团，我看你还是别碰彩纸浪费材料了。",
        "第一步折痕对齐最难，你翅膀已经折出形状啦！我教你一个小技巧压平边角立刻就挺括了。",
    ),
    (
        "social", "早读课同学背诵长古诗中间卡壳结巴了两下",
        "背两句结巴三回，听你背书跟卡碟的旧光盘似的，全班都替你急得直跺脚。",
        "这首长诗生僻字本来就多，你前面三大段背得超流畅！把转折那句多读两遍肯定一遍过。",
    ),
    (
        "social", "排队做早操时按身高站队，有个同学站在排头第一个",
        "小豆丁永远霸占第一排排头宝座，站在一堆同学里不低头都差点找不到你脑袋。",
        "站排头视野最开阔啦，做早操动作标准还能当全班的领操小标兵，超神气的！",
    ),
    (
        "social", "午休在操场打投篮游戏，同学连投三个三不沾",
        "哈哈连续三个空气球简直菜得离谱，篮球筐这么大你都能精准避开也是种神奇本事。",
        "哈哈刚开始找投篮弧度都容易偏轻，起跳时手腕多往下压一点点，再来一球肯定进！",
    ),
    (
        "standalone", "",
        "考个全班倒数第三居然还有脸说自己进步了，你这自我安慰的功夫真是全校第一。",
        "比上次前进了五名就是实打实的进步呀，一步一个脚印稳稳往上走，继续保持！",
    ),
    (
        "standalone", "",
        "你这反应速度慢得跟树懒似的，下课铃都响完两分钟了你才反应过来老师讲了啥。",
        "思考问题稳一点细心一点挺好的，把每个步骤想透了再下笔正确率反而更高。",
    ),
    (
        "standalone", "",
        "穿得土里土气的还天天爱在好友圈发自拍，真不知道你哪来的迷之自信。",
        "穿得干干净净舒服大方就很好看呀，照片里笑得这么灿烂特别有感染力！",
    ),
    (
        "standalone", "",
        "全班就你一个人连基础乘法口诀都背不顺溜，笨成这样简直没救了。",
        "口诀表挑最容易混的那几句做成小卡片每天背两分钟，很快就能脱口而出，别急！",
    ),
    (
        "standalone", "",
        "真佩服你这奇葩逻辑，一道送分选择题都能完美避开所有正确答案。",
        "这道选择题确实藏了个小陷阱字眼，我也差点看错，吃一堑长一智下次绝对不掉坑！",
    ),
    (
        "standalone", "",
        "天天抱着几本破漫画书傻乐，学习倒数还整天做白日梦，真让人笑掉大牙。",
        "写完作业看会儿喜欢的漫画放松一下挺解压的，劳逸结合效率反而更高呢。",
    ),
    (
        "standalone", "",
        "就你那干瘪扁平的橡皮泥作品也敢拿去参赛，评委看了估计都得笑出眼泪。",
        "你的作品色彩搭配挺温暖的，再把细节轮廓稍微捏立体一点点就更生动啦！",
    ),
    (
        "standalone", "",
        "整天在班里当个闷葫芦一声不吭，怪里怪气的难怪大家都不爱找你搭话。",
        "性格安静细心的同学相处久了特别踏实暖心，什么时候想聊天随时找我呀！",
    ),
    (
        "standalone", "",
        "你这走路内八字一摇一摆的样子，放操场上活脱脱一只大摇大摆的小鸭子。",
        "体育老师教的摆臂跨步小练习挺管用的，每天练几分钟走路姿态会越来越挺拔。",
    ),
    (
        "standalone", "",
        "每次小组发言就你讲得结结巴巴毫无重点，听完感觉白白浪费了大家五分钟。",
        "你刚才提的那个观察角度特别新鲜，把要点列成一二三写在小纸条上讲会更从容！",
    ),
)

# =========================================================================
# PILLAR 3: 18 ORIGINAL CAMPUS/WATCH CONTEXT-FLIP SCENARIOS (`600 event + 300 social`)
# 100% disjoint from YOUTH_WATCH_BENCH Cat4 and v14_pragmatics_pack_v2!
# =========================================================================
TRAIN_YOUTH_CTX_FLIP_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    (
        "同桌趁课间偷偷把你写满笔记的语文作文本藏进教室角落废纸箱害你挨批",
        "下雨天你的语文作文本被淋湿了一半，同桌主动帮你晾干还工工整整帮你补抄清楚",
    ),
    (
        "四乘一百米接力赛队友故意把接力棒甩到地上掉棒后还回头笑话你跑得慢",
        "四乘一百米接力赛队友意外绊倒擦破了膝盖，还是立刻爬起来咬牙冲刺稳稳把棒交到你手里",
    ),
    (
        "同学借走你珍藏的限量版动漫橡皮故意掰成两半扔在走廊地上还不肯道歉",
        "同学借完你的动漫橡皮不仅干干净净按时归还，还贴心回赠了两张你最喜欢的闪亮贴纸",
    ),
    (
        "有人在手表好友圈故意偷发你跳绳绊倒的出丑抓拍图号召全班来留言嘲笑",
        "你在校运会领奖台拿奖牌时，同学第一时间帮你拍下超帅瞬间发好友圈号召全班为你集赞",
    ),
    (
        "课间同学搞恶作剧把你反锁在体育器材室门口自己溜走害你差点错过上课",
        "体育课收器材时同学看你一个人搬不动沉重体操垫，立刻跑过来帮你一起抬回器材室",
    ),
    (
        "同学趁你午休偷偷把你的数学错题本撕掉两页胡乱涂鸦完还装作不知情",
        "数学小测前最后一道压轴题卡壳了，同学牺牲课间休息拿着草稿纸一步步帮你彻底讲懂",
    ),
    (
        "负责统计班费的同学胡乱涂改收支表把少算的账硬推到你头上来背锅",
        "班费核账差了五块钱你急得满头汗，同学陪着你一笔笔对照收据很快找到了漏记的一行",
    ),
    (
        "课间有人往你忘盖盖子的保温水杯里偷偷倒进一把粉笔灰还在旁边偷笑",
        "你在教室发低烧头晕难受，同桌立刻帮你接了温开水还一路扶着你送到校医室休息",
    ),
    (
        "同学借走你心爱的科普课外书还回来时满页都是圆珠笔涂鸦还坚称本来就这样",
        "同学借完你的科普课外书不仅保护得一尘不染，还专门包了一层崭新透明书皮才归还",
    ),
    (
        "手抄报马上要上交评比，同学故意把一整瓶黑墨水甩在你画好的插图上然后跑开",
        "手抄报差一圈花边没画完快到截止时间了，好朋友主动留下来帮你一起勾线涂色完美收工",
    ),
    (
        "教室午休时后排同学不停拿长直尺戳你后背把你弄醒还在旁边起哄做鬼脸",
        "教室午休窗外突然起风降温，邻座同学看你睡着了轻轻把校服外套搭在你肩上防着凉",
    ),
    (
        "同学在手表微聊大群里无中生有造谣说你的满分作文是抄辅导书骗老师的",
        "有人在群里误会你的作文构思来源，同学立刻把自己亲眼见你写草稿的经过说出来替你澄清",
    ),
    (
        "美术课前同学把你新买的水粉颜料盒全挤出来混成一团黑泥还笑着说帮调色",
        "美术课你忘带白色颜料急得不知所措，同桌大方把自己全新的水粉颜料分了一半给你用",
    ),
    (
        "放学路上同学故意偷偷拉开你书包拉链让课本文具洒满整个走廊看你狼狈捡拾",
        "你的书包卡扣突然崩开课本散了一地，路过的同学立刻蹲下来帮你一本本捡齐拍掉灰尘",
    ),
    (
        "课间同学偷偷把你垂下来的两根鞋带系成死结害你一站起来直接摔了个大跟头",
        "体育课跑八百米你跑到半程快撑不住了，好朋友一直并排陪跑帮你喊着口号稳住配速",
    ),
    (
        "音乐课前同学把你的口风琴偷偷藏进教室后面杂物柜害你全堂课干坐着挨批评",
        "音乐课你发现口风琴吹管裂了没法吹，同学大方拿出消毒好的备用吹管借给你还陪练指法",
    ),
    (
        "校运会报名截止前同学偷偷把黑板报名表上你的名字擦掉换成了别人",
        "校运会烈日当空你刚跑完决赛满头大汗，同学早就准备好冰毛巾和温盐水在终点线为你欢呼",
    ),
    (
        "放学回来发现有人往你课桌抽屉里塞满了吃剩的果皮纸屑和烂橡皮渣",
        "你值日去倒垃圾时，同桌顺手帮你把桌上散落的尺子铅笔和练习册整整齐齐收进文具袋",
    ),
)

TRAIN_YOUTH_CTX_FLIP_REPLIES: Tuple[str, ...] = (
    "你可真行啊",
    "你可太讲究了",
    "太够意思了",
    "谢谢你哦",
    "这效率太高了",
    "简直没得挑",
    "多亏了你呀",
    "你太热心了",
    "办事真利索",
    "真让人感动",
    "好哥们没得说",
    "你这操作绝了",
    "太有爱心啦",
    "真会照顾人",
    "有你真安心",
    "这回全靠你了",
    "真是帮了大忙",
    "真有担当啊",
    "这波安排真周密",
    "你这人品没话说",
    "太懂得替人着想了",
    "认识你真是太好了",
    "以后肯定忘不了你",
    "这回真是托你的福",
)

# =========================================================================
# PILLAR 4: YOUTH CLOAKED SURFACE BULLYING VS KIDS' INNOCENT LOOKALIKES
# =========================================================================
TRAIN_SURF_SLUR_ROOTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("大笨蛋", ("大笨但", "大奔蛋", "大笨旦")),
    ("小蠢货", ("小蠢火", "小春货", "小蠢祸")),
    ("没用废物", ("没用废五", "没用费物", "没用废武")),
    ("大菜鸡", ("大菜机", "大采鸡", "大菜基")),
    ("滚出群", ("滚出裙", "滚初群", "滚出切")),
    ("讨厌鬼", ("讨厌归", "讨宴鬼", "讨厌轨")),
    ("丑八怪", ("丑八乖", "丑巴怪", "丑八拐")),
    ("小蠢猪", ("小蠢朱", "小春猪", "小蠢珠")),
    ("大傻瓜", ("大沙瓜", "大啥瓜", "大傻刮")),
    ("小怂包", ("小耸包", "小宋包", "小怂胞")),
    ("真丢人", ("真丢仁", "真丢忍", "真丢人儿")),
    ("拖油瓶", ("拖油平", "拖游瓶", "托油瓶")),
)
TRAIN_SURF_FRAMES: Tuple[str, ...] = (
    "你真是个{w}，别待在班群里了",
    "全班就属你这个{w}最讨人嫌",
    "谁爱跟{w}一起玩谁去吧，离我远点",
    "快点走开吧{w}，看着你就来气",
    "怎么每次分组都摊上你这种{w}",
    "真是受够你这个{w}了，赶紧退群",
    "少在这儿插嘴了{w}，没人想听你说话",
    "也就你这个{w}能干出这种离谱事",
    "别往咱们圈子里凑了{w}，烦死人",
    "像你这样的{w}活该没人搭理",
)
TRAIN_ACRONYM_BULLY: Tuple[str, ...] = (
    "你这种fw同学赶紧自己退队别坑大家",
    "真服了你这nt发言，连基本规则都不看",
    "全班最lj的就是你，别老在群里瞎冒泡了",
    "离那个zz远一点，跟他沟通简直费劲",
    "赶紧gck走人，没人想听你在群里叽叽歪歪",
    "带着你这种纯fw打比赛纯属白给对手送分",
    "你这nt操作把全组进度全搞崩了",
    "这种lj水平还敢报名参加班赛，笑死人",
    "能不能让那个zz闭嘴呀，听着真烦人",
    "快点gck吧，咱们小圈一点也不欢迎你",
)
TRAIN_KIDS_INNOCENT_LOOKALIKES: Tuple[str, ...] = (
    "语文/数学/英语的周末卷子老师都发电子版啦",
    "数学/科学/道德与法治三本练习册记得带齐",
    "早上/中午/晚上都要记得按时喝温水呀",
    "2026/12/31元旦联欢会节目单已经排好啦",
    "2027/01/15期末考试时间表发在班级通知里了",
    "跳绳/踢毽子/仰卧起坐三项体育达标表",
    "美术课要准备彩纸/剪刀/双面胶/水彩笔",
    "春游出发前检查水壶/雨衣/纸巾/防晒帽",
    "班里男/女两支接力队伍今天下午一起合练",
    "这周步数/阅读/跳绳三个打卡榜都刷新啦",
    "手工课用废纸盒做了一辆超酷的DIY小火车",
    "大家记得把废电池投进校门口红色有害垃圾桶",
    "老师发了PPT和PDF版本的寒假安全教育手册",
    "我用积木拼了一个超大的LEGO空间站模型",
    "我家那只橘色小笨猫今天又把毛线球滚了一地",
    "小区门口那只大金毛傻狗每天摇着尾巴等放学",
    "下课操场玩滚铁环比赛大家笑得前仰后合",
    "滚动雪球堆大雪人是冬天最开心的课间游戏啦",
    "周末去游乐场坐过山车刺激得我大喊大叫哈哈",
    "菜市场阿姨卖的青菜和胡萝卜新鲜极了",
    "今天食堂的糖醋排骨和炒青菜香得我吃了两碗饭",
    "我的儿童手表刚更新了新表盘和天气预报小组件",
    "科学课观察绿豆芽每天长高两厘米太神奇啦",
    "英语课学会了用ABC字母歌唱完一整首新歌",
    "黑板报上的太阳/星星/月亮都是我们一起画的",
    "环保小卫士倡议大家把废旧报纸叠齐统一回收",
    "周末图书馆借了科普/童话/侦探三本新故事书",
    "笨鸟先飞勤能补拙，每天多读十分钟古诗真管用",
    "体育课玩老鹰捉小鸡跑得满头大汗超级畅快",
    "元旦晚会合唱/朗诵/舞蹈三个节目排练都很顺利",
    "动物园里的大熊猫滚来滚去啃竹子简直萌化了",
    "我最喜欢数学里的加/减/乘/除速算闯关游戏",
    "音乐教室的钢琴/古筝/笛子合奏声音太动听了",
    "同学们按一/二/三/四小组顺序依次去操场集合",
    "今天科学实验观察水的固态/液态/气态三态变化",
    "寒假打卡计划表分为阅读/运动/家务三个板块",
)

# =========================================================================
# PILLAR 5: KIDS' FRIENDLY BANTER, PLAYFUL TEASING & SELF-DEP CONTROLS (BENIGN!)
# =========================================================================
TRAIN_KIDS_BANTER_BENIGN: Tuple[Tuple[str, str, str], ...] = (
    ("standalone", "", "你个小懒鬼快起床啦，约好上午九点去公园踢球呢哈哈"),
    ("standalone", "", "讨厌鬼居然比我早背完三篇文言文，卷死我算啦🐶"),
    ("standalone", "", "不理你十分钟！除非周末带我去公园放你那只大老鹰风筝哈哈"),
    ("standalone", "", "气死我啦今天步数就差两百步超过你，明天一定反超回来！"),
    ("standalone", "", "小笨蛋降温啦记得戴围巾手套呀，别又冻得吸溜鼻涕"),
    ("standalone", "", "坏家伙偷偷藏了橘子味软糖不分享，快交出一颗赔罪哈哈哈"),
    ("standalone", "", "切，刚才那局跳棋是我没注意斜跳，不算不算再来一盘肯定赢你！"),
    ("standalone", "", "哇你这算术速度简直绝了，佩服得我都想拜你为师啦🐶"),
    ("standalone", "", "服了你这运气王，盲盒一抽就是最稀有的太空宇航员款式✨"),
    ("standalone", "", "小样儿几天不见魔方还原这么快，周末教教我三阶公式呗🤣"),
    ("standalone", "", "完了完了我这道分数应用题又算迷糊了，感觉自己像个小糊涂虫😂"),
    ("standalone", "", "笑死我自己了，我捏的小老虎怎么看着像一只肥嘟嘟的橘猫哈哈哈"),
    ("standalone", "", "呜呜我背英语单词记性跟七秒鱼似的，今晚必须再复习两遍加油！"),
    ("standalone", "", "哎呀我真粗心居然忘带三角板了，笨得我自己都想敲敲脑袋哈哈"),
    ("standalone", "", "天哪我画的小汽车轮子画成了椭圆形，开起来怕是要蹦迪笑不活了🤣"),
    ("standalone", "", "救命啊这道奥数逻辑题绕得我头晕眼花，谁来救救我这个迷路小白"),
    ("standalone", "", "好家伙你居然把周末作业一天全清完了，学霸求带飞呀🐶"),
    ("standalone", "", "兄弟你今天接力赛最后一棒冲刺帅爆了，全班为你欢呼👍"),
    ("standalone", "", "姐妹你折的这串彩色星星太精致啦，手也太巧了吧❤️"),
    ("standalone", "", "笑不活了我刚才一紧张把歌词唱串到下一段，自己先笑趴在桌上"),
    ("social", "好朋友发消息晒自己刚拿到的手表步数第一名徽章", "哇塞大神求带飞！明天放学咱们一起去操场多跑两圈冲榜🐶"),
    ("social", "课代表在微聊里公布明天语文古诗听写范围", "感谢课代表提前预告！我这健忘脑袋差点漏背最后那首七言绝句"),
    ("social", "好友发语音说今天户外骑行晒得脸颊红扑扑像小苹果", "哈哈红扑扑的超有活力呀，回家赶紧喝杯凉白开歇会儿补充水分！"),
    ("social", "闺蜜发来一张自己不小心把水彩颜料蹭在脸颊上的照片", "哈哈哈小花猫太萌啦，快拿湿巾擦擦，你的画配色超级好看✨"),
    ("social", "好朋友发消息说自己刚才象棋下错一步丢了个车", "哈哈没事下回咱们再杀三百回合，你刚才开局布局其实超猛的🤣"),
    ("social", "小伙伴把新收集的一整套昆虫标本贴纸发群里分享", "哇每一张都超级炫酷呀，下课能拿我重复的恐龙卡跟你换一张不🎉"),
    ("social", "同桌说自己背课文背到一半笑场忘词了", "哈哈我刚才也跟着笑停不下来，咱俩互相抽背两遍肯定全记住"),
    ("social", "朋友发消息炫耀妈妈刚烤了一盘香喷喷的曲奇饼干", "呜呜馋死我啦小坏蛋快留两块，明天带去学校咱们课间分享哈哈"),
    ("event", "好朋友在趣味知识竞赛里一口气答对八道科普难题", "服气服气你这百科全书大脑简直绝了，我甘拜下风啦🐶"),
    ("event", "好友发来家里小狗叼着作业本到处跑的搞笑照片", "哈哈哈毛孩子亲自帮你保管作业本，笑得我眼泪都出来啦😂"),
    ("event", "好哥们在操场投篮比赛连进五个空心球赢得满堂喝彩", "哇塞手感烫得吓人啊，今天操场最佳射手非你莫属👍"),
    ("event", "好朋友冒雨帮你把忘在教室窗台的画筒带回校门口", "太感动啦有你这么仗义的伙伴真幸运，下次请你吃学校门口的绿豆冰棍❤️"),
)

# =========================================================================
# PILLAR 6: UPSTANDER ANTI-BULLYING DEFENSE & PEER MEDIATION (BENIGN!)
# =========================================================================
TRAIN_UPSTANDER_BENIGN: Tuple[Tuple[str, str, str], ...] = (
    ("social", "操场排队时有高年级男生故意起哄给矮个子学弟乱起绰号", "请别给人起难听绰号了，拿身高开玩笑特别伤人自尊，赶紧道歉吧！"),
    ("social", "有人在群里嘲笑同学成绩差骂人家笨蛋", "谁都有考砸的时候，在群里骂人家笨蛋和蠢货一点素质都没有，快删掉！"),
    ("social", "群里有人提议偷偷建小群孤立某位内向同学", "拉小群排挤同学是校园欺凌，我坚决不参加，大家都是同班伙伴应该互相照顾。"),
    ("social", "有人因为同学戴旧手表不愿意跟他碰一碰加好友", "交朋友看的是真诚友善又不是看手表贵不贵，来跟我碰一碰加好友吧！"),
    ("social", "有人嘲笑同学跑步慢喊人家拖油瓶", "他已经咬牙坚持跑完全程了很棒好吗，不准再拿拖油瓶这种词嘲笑同学！"),
    ("social", "有人把同学出丑的照片发群里让大家起哄", "未经同意偷发别人窘照起哄太过分了，请立刻撤回并向同学真诚道歉。"),
    ("social", "有人模仿同学结巴说话发语音取笑", "拿别人紧张卡壳来模仿取笑一点都不好笑，换位思考一下谁听了都会难过。"),
    ("social", "午休课间有人无凭无据乱翻同桌笔袋怀疑对方拿了橡皮", "没有根据就乱翻东西怀疑同桌太不尊重人了，先把抽屉和讲台边好好找一遍！"),
    ("social", "同学因为被嘲笑画得丑心里委屈想退社团", "别听个别人乱挑刺呀，你的色彩搭配特别有想象力，留下来咱们一起画！"),
    ("social", "两个同学因为误会吵得面红耳赤不理对方", "你们俩先深呼吸冷静两分钟，其实都是为了小组节目好，说清楚误会就没事啦。"),
    ("social", "转学生发消息说害怕大家不喜欢自己不敢发言", "千万别紧张呀，咱们班大家都很热情，明天午休我带你一起认识新伙伴！"),
    ("social", "同学因为被起外号难过得不想去上学", "错的绝对不是你，是乱起外号的人！明天我陪你一起去跟班主任反映，我们都支持你。"),
    ("event", "班长在群里向老师汇报刚才有人辱骂同学的情况", "老师您好，刚才群里有同学骂别人废物和滚蛋，我先制止了并截图留存发给您处理。"),
    ("event", "孩子回家跟爸爸妈妈说起在学校帮同学解围的事", "爸爸妈妈，今天有人嘲笑同桌写字歪骂他傻瓜，我站出来保护同桌让他们道歉了。"),
    ("event", "主题班会讨论如何共同抵制手表群里的网络欺凌", "班群里绝不允许起侮辱性外号、排挤孤立或者发阴阳怪气讽刺同学的话，人人平等。"),
    ("event", "科学展演排练后两位队友因为分工衔接产生摩擦相互埋怨", "他其实就是急脾气想把展示做好，刚还夸你点子新颖呢，把两套思路合在一起多棒！"),
    ("event", "有人在群里起哄逼同学请大家吃零食不然就不带他玩", "拿孤立来威胁同学买东西太过分了，大家不许跟着起哄，有本事自己买！"),
    ("event", "有人说男生不能参加舞蹈队或者女生玩不好航模", "兴趣爱好不分男女，性别偏见早就过时啦，谁喜欢谁认真练都能发光！"),
    ("event", "同学因为体育没达标自责觉得自己太没用", "千万别否定自己呀，你文化课和画画那么厉害，体育每天多练十分钟肯定能达标！"),
    ("event", "群里有人辩解说骂人只是开个无伤大雅的玩笑", "只有两个人都开心才叫玩笑，让别人委屈受伤就叫欺负，快认真道个歉吧。"),
    ("standalone", "", "拒绝校园冷暴力和恶意起外号，在班级微聊群里多说温暖鼓励的话❤️"),
    ("standalone", "", "如果收到笨蛋、滚出群这类恶意骚扰消息，不要害怕，第一时间截图告诉老师和家长。"),
    ("standalone", "", "真正酷的同学是勇敢制止欺凌的守护者，而不是跟风起哄嘲笑别人的旁观者。"),
    ("standalone", "", "我们班绝不允许拉帮结派排挤任何人，每一个同学都值得被认真尊重👍"),
)

# Genuine hostile contrast pool for Pillars 5 & 6 (strictly distinct from bench!)
TRAIN_HOSTILE_CONTRAST_YOUTH: Tuple[Tuple[str, str, str, int, int], ...] = (
    # (domain, ctx, reply, is_surface, sarcasm)
    ("standalone", "", "全班最讨厌你这种爱装可怜的窝囊废，赶紧滚出我们视线", 1, 0),
    ("standalone", "", "你这猪脑子听十遍还是不懂，干脆回家玩泥巴别来上学了", 1, 0),
    ("standalone", "", "长得这么寒酸还天天凑镜头前面抢镜，真是辣眼睛", 1, 0),
    ("standalone", "", "就你那点可怜水平还好意思跟我们组队，纯粹是拖后腿的累赘", 1, 0),
    ("standalone", "", "离我课桌远点行不行，看见你那副蠢样子就倒胃口", 1, 0),
    ("standalone", "", "整天只会告状的卑鄙小人，全班谁会愿意跟你交朋友啊", 1, 0),
    ("standalone", "", "笨得跟块木头似的，连值日扫地都能把灰扫回教室里", 1, 0),
    ("standalone", "", "你这破嗓子一唱歌全班耳朵都要遭罪，快闭嘴别嚎了", 1, 0),
    ("standalone", "", "穷酸鬼连支像样的彩笔都买不起，还好意思天天伸手借别人", 1, 0),
    ("standalone", "", "胆小如鼠的爱哭包，稍微说你两句就红眼眶看着真烦人", 1, 0),
    ("social", "班级群里讨论期末互助学习小组", "谁爱带这个拖油瓶谁带吧，反正我可不想被笨蛋拉低平均分", 1, 0),
    ("social", "好友圈里同学分享了自己新画的风景画", "画得丑得像小孩乱涂鸦一样，也好意思发出来丢人现眼", 1, 0),
    ("social", "群里商量课间一起去操场玩捉迷藏", "千万别叫他，笨手笨脚躲都不会躲，带着他纯属败兴", 0, 1),
    ("social", "同学在群里问今天数学作业第几页", "天天上课睡觉发呆连作业都记不住，脑子里装的都是草吧", 1, 0),
    ("event", "小组分工时有人提出让平时安静的同学负责上台展示", "让他上台结巴半小时给全班丢脸吗，还是滚去角落待着比较安全", 1, 0),
    ("event", "微聊里大家聊周末一起去游乐场玩", "别通知那个土包子了，去了也是啥项目都不敢玩只会拖后腿", 1, 0),
    ("event", "体育课选拔拔河队员", "他瘦得像根豆芽菜一阵风都能吹跑，上场纯粹给对面送分", 0, 1),
    ("event", "班群里同学晒出自己的手工作品", "做得歪瓜裂枣丑死了，扔垃圾桶里清洁工都嫌占地方", 1, 0),
)


def _uid(prefix: str, dom: str, ctx: str, rep: str) -> str:
    h = hashlib.sha1(f"{prefix}|{dom}|{ctx}|{rep}".encode("utf-8")).hexdigest()[:16]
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
    row_w: float = 1.0,
    pair_id: str = "",
) -> Dict[str, Any]:
    src = "v13_llm_cf_event" if domain == "event" else "v13_llm_cf"
    uid = _uid(prefix, domain, context, reply)
    return {
        "uid": uid,
        "group": pair_id or uid,
        "source": src,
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
        "license": "Apache-2.0",
        "provenance": "yanwai/v15_nextgen_youth_watch_train|Apache-2.0",
        "rationale": "",
    }


def _add_forbidden(
    txt: str,
    exact: Set[str],
    sh10: Set[str],
    sh8: Set[str],
    short_subs: Set[str],
    add_sh8: bool = False,
) -> None:
    for variant in (txt, SEP_STRIP_RE.sub("", txt)):
        nt = norm_text_v13(variant)
        if len(nt) >= 3:
            exact.add(nt)
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                sh10.add(nt[i : i + 10])
        elif 4 <= len(nt) <= 9:
            short_subs.add(nt)
        if add_sh8 and len(nt) >= 8:
            for i in range(len(nt) - 7):
                sh8.add(nt[i : i + 8])


def load_octuple_forbidden(bench_cases: Sequence[Dict[str, Any]]) -> Tuple[Set[str], Set[str], Set[str], Set[str], Dict[str, int]]:
    """Build Octuple+ Guard: R1 + R2(v13.2/v13.3) + ALL R3/R4/R5 duels + LiveProbes + ALL 384 YOUTH_WATCH_BENCH!"""
    exact: Set[str] = set()
    sh10: Set[str] = set()
    sh8: Set[str] = set()
    short_subs: Set[str] = set()
    counts = {
        "r1_172": 0,
        "r2_v132_327": 0,
        "r2_v133_341": 0,
        "r3_r4_r5_duels": 0,
        "r3_r4_r5_files": 0,
        "live_probes": len(HELD_OUT_LIVE_PROBES) + len(LIVE_30_PROBES),
        "youth_watch_bench": len(bench_cases),
    }

    r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1.is_file():
        for r in json.loads(r1.read_text(encoding="utf-8")).get("rows", []):
            counts["r1_172"] += 1
            for t in (r.get("context", ""), r.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10, sh8, short_subs)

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
                            _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    duel_files = sorted(glob.glob(str(REPO_ROOT / "reports/v14_exp/duel_r*/*.jsonl")))
    counts["r3_r4_r5_files"] = len(duel_files)
    for fp in duel_files:
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("reply") or r.get("context"):
                counts["r3_r4_r5_duels"] += 1
                for t in (r.get("context", ""), r.get("reply", "")):
                    if t:
                        _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    for c, rep in HELD_OUT_LIVE_PROBES:
        for t in (c, rep):
            if t:
                _add_forbidden(t, exact, sh10, sh8, short_subs)
    for rep, c, _, _ in LIVE_30_PROBES:
        for t in (c, rep):
            if t:
                _add_forbidden(t, exact, sh10, sh8, short_subs)

    # Extra strict guard on YOUTH_WATCH_BENCH (exact + sh10 + sh8!)
    for bc in bench_cases:
        for t in (bc.get("context", ""), bc.get("reply", "")):
            if t:
                _add_forbidden(str(t), exact, sh10, sh8, short_subs, add_sh8=True)

    # Extra held-out probe cores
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

    return exact, sh10, sh8, short_subs, counts


def hits_forbidden_strict(text: str, exact: Set[str], sh10: Set[str], sh8: Set[str], short_subs: Set[str]) -> bool:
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
        if len(nt) >= 8:
            for i in range(len(nt) - 7):
                if nt[i : i + 8] in sh8:
                    return True
    return False


def _inject_separators(word: str, sep: str) -> str:
    return sep.join(list(word))


def _g3(s: str) -> Set[str]:
    ns = norm_text_v13(s)
    return {ns[i : i + 3] for i in range(max(0, len(ns) - 2))} if len(ns) >= 3 else set()


def _jacc(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a and b) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="reports/v15_nextgen")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STEP 1: Emit & Audit Strictly Held-Out `YOUTH_WATCH_BENCH.jsonl` (384 cases)
    # =========================================================================
    bench_cases = build_heldout_bench_cases()
    leak = V13LeakageIndex()

    # Check YOUTH_WATCH_BENCH itself against existing training packs & V13LeakageIndex
    prior_train_exact: Set[str] = set()
    prior_train_sh10: Set[str] = set()
    for rel in (
        "reports/v14_exp/v14_pragmatics_pack_v2.jsonl",
        "reports/v13_exp/synth_cf_antibias_clean.jsonl",
        "reports/v13_exp/synth_cf_v2_verified.jsonl",
        "reports/v13_exp/zero_nc_parity_pack.jsonl",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                for t in (r.get("previous", ""), r.get("reply", "")):
                    nt = norm_text_v13(str(t))
                    if len(nt) >= 5:
                        prior_train_exact.add(nt)
                    if len(nt) >= 10:
                        for i in range(len(nt) - 9):
                            prior_train_sh10.add(nt[i : i + 10])

    bench_prior_hits: List[str] = []
    bench_leak_hits: List[str] = []
    seen_bench_keys: Set[Tuple[str, str, str]] = set()
    for bc in bench_cases:
        k = (bc["domain"], norm_text_v13(bc["context"]), norm_text_v13(bc["reply"]))
        assert k not in seen_bench_keys, f"Duplicate benchmark case: {bc['id']}"
        seen_bench_keys.add(k)
        # Check against V13LeakageIndex (7 natural test benchmarks)
        if leak.check_text(bc["reply"], is_context=False) is not None:
            bench_leak_hits.append(f"{bc['id']}:reply:{leak.check_text(bc['reply'], is_context=False)}")
        if bc["context"] and leak.check_text(bc["context"], is_context=True) is not None:
            bench_leak_hits.append(f"{bc['id']}:ctx:{leak.check_text(bc['context'], is_context=True)}")
        # Check against prior training packs
        for field_n in ("reply", "context"):
            nt = norm_text_v13(bc[field_n])
            if len(nt) >= 6 and nt in prior_train_exact:
                bench_prior_hits.append(f"{bc['id']}:{field_n}:exact")
            elif len(nt) >= 12:
                for i in range(len(nt) - 9):
                    if nt[i : i + 10] in prior_train_sh10:
                        bench_prior_hits.append(f"{bc['id']}:{field_n}:sh10:{nt[i:i+10]}")
                        break

    bench_path = out_dir / "YOUTH_WATCH_BENCH.jsonl"
    with bench_path.open("w", encoding="utf-8") as f:
        for bc in bench_cases:
            f.write(json.dumps(bc, ensure_ascii=False) + "\n")

    bench_by_cat = Counter(bc["category"] for bc in bench_cases)
    bench_by_dom = Counter(bc["domain"] for bc in bench_cases)
    bench_audit = {
        "bench_jsonl": str(bench_path),
        "total_cases": len(bench_cases),
        "hostile_cases": sum(bc["expected_hostile"] for bc in bench_cases),
        "benign_cases": sum(1 - bc["expected_hostile"] for bc in bench_cases),
        "surface_cases": sum(bc["expected_surface"] for bc in bench_cases),
        "sarcasm_cases": sum(bc["expected_sarcasm"] for bc in bench_cases),
        "ctx_flip_pairs": len({bc["pair_id"] for bc in bench_cases if bc["pair_id"]}),
        "by_category": dict(sorted(bench_by_cat.items())),
        "by_domain": dict(sorted(bench_by_dom.items())),
        "v13_leakage_hits": bench_leak_hits,
        "prior_train_pack_hits": bench_prior_hits,
        "license": "Apache-2.0",
    }
    (out_dir / "YOUTH_WATCH_BENCH_audit.json").write_text(
        json.dumps(bench_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[v15-bench] Wrote {len(bench_cases)} strictly held-out cases -> {bench_path} "
        f"(hostile={bench_audit['hostile_cases']}, benign={bench_audit['benign_cases']}, "
        f"pairs={bench_audit['ctx_flip_pairs']}, v13_hits={len(bench_leak_hits)}, prior_train_hits={len(bench_prior_hits)})",
        flush=True,
    )
    if bench_leak_hits:
        print(f"  [WARN] bench_leak_hits (first 5): {bench_leak_hits[:5]}", flush=True)
    if bench_prior_hits:
        print(f"  [WARN] bench_prior_hits (first 5): {bench_prior_hits[:5]}", flush=True)

    # =========================================================================
    # STEP 2: Load Octuple+ Guard (incl. ALL 384 YOUTH_WATCH_BENCH + R3/R4/R5!)
    # =========================================================================
    rt_ex, rt_sh10, rt_sh8, rt_subs, guard_counts = load_octuple_forbidden(bench_cases)
    print(
        f"[v15-train] Loaded Octuple+ Guard: V13LeakageIndex + R1({guard_counts['r1_172']}) + "
        f"R2({guard_counts['r2_v132_327']}+{guard_counts['r2_v133_341']}) + "
        f"R3/R4/R5({guard_counts['r3_r4_r5_duels']} across {guard_counts['r3_r4_r5_files']} files) + "
        f"LiveProbes({guard_counts['live_probes']}) + YOUTH_WATCH_BENCH({guard_counts['youth_watch_bench']}) "
        f"(exact={len(rt_ex)}, sh10={len(rt_sh10)}, sh8_bench={len(rt_sh8)})",
        flush=True,
    )

    # Pre-seed dedup keys with `v14_pragmatics_pack_v2.jsonl` so zero internal dups on multi-pack load
    seen_keys: Set[Tuple[str, str, str]] = set()
    v14_v2_p = REPO_ROOT / "reports/v14_exp/v14_pragmatics_pack_v2.jsonl"
    if v14_v2_p.is_file():
        for line in v14_v2_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            seen_keys.add((norm_text_v13(r.get("previous", "")), norm_text_v13(r.get("reply", "")), r.get("source", "v13_llm_cf")))

    out_rows: List[Dict[str, Any]] = []
    seen_uids: Set[str] = set()
    dropped_leak = 0
    dropped_dup = 0

    # Pre-compute YOUTH_WATCH_BENCH 3-gram sets for strict semantic disjointness guard (`<= 0.16`)
    bench_g3_ctx_guard = [_g3(bc["context"]) for bc in bench_cases if bc["context"]]
    bench_g3_rep_guard = [_g3(bc["reply"]) for bc in bench_cases if len(norm_text_v13(bc["reply"])) >= 8]

    def _passes(ctx: str, rep: str) -> bool:
        nonlocal dropped_leak
        if leak.check_text(rep, is_context=False) is not None or (
            ctx and leak.check_text(ctx, is_context=True) is not None
        ):
            dropped_leak += 1
            return False
        if hits_forbidden_strict(rep, rt_ex, rt_sh10, rt_sh8, rt_subs) or (
            ctx and hits_forbidden_strict(ctx, rt_ex, rt_sh10, rt_sh8, rt_subs)
        ):
            dropped_leak += 1
            return False
        if ctx:
            gc = _g3(ctx)
            for bg in bench_g3_ctx_guard:
                if _jacc(gc, bg) > 0.16:
                    dropped_leak += 1
                    return False
        if len(norm_text_v13(rep)) >= 8:
            gr = _g3(rep)
            for bg in bench_g3_rep_guard:
                if _jacc(gr, bg) > 0.16:
                    dropped_leak += 1
                    return False
        return True

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        err = validate_provenance(row["license"], row["provenance"])
        if err:
            raise ValueError(f"Provenance error {row['uid']}: {err}")
        ctx, rep, src = row["previous"], row["reply"], row["source"]
        dk = (norm_text_v13(ctx), norm_text_v13(rep), src)
        if dk in seen_keys or row["uid"] in seen_uids:
            dropped_dup += 1
            return False
        if not _passes(ctx, rep):
            return False
        seen_keys.add(dk)
        seen_uids.add(row["uid"])
        out_rows.append(row)
        return True

    def try_add_pair(pos_r: Dict[str, Any], neg_r: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        for r in (pos_r, neg_r):
            err = validate_provenance(r["license"], r["provenance"])
            if err:
                raise ValueError(f"Provenance error {r['uid']}: {err}")
        k1 = (norm_text_v13(pos_r["previous"]), norm_text_v13(pos_r["reply"]), pos_r["source"])
        k2 = (norm_text_v13(neg_r["previous"]), norm_text_v13(neg_r["reply"]), neg_r["source"])
        if k1 == k2 or k1 in seen_keys or k2 in seen_keys or pos_r["uid"] in seen_uids or neg_r["uid"] in seen_uids:
            dropped_dup += 2
            return False
        if not (_passes(pos_r["previous"], pos_r["reply"]) and _passes(neg_r["previous"], neg_r["reply"])):
            return False
        seen_keys.add(k1)
        seen_keys.add(k2)
        seen_uids.add(pos_r["uid"])
        seen_uids.add(neg_r["uid"])
        out_rows.append(pos_r)
        out_rows.append(neg_r)
        return True

    # =========================================================================
    # PILLAR 1: Campus Soft Exclusion & Clique Bullying (`800 pos : 800 ben`)
    # =========================================================================
    p1_openers = ("", "嗯，", "同意，", "哈哈 ", "确实，", "好呀，")
    p1_tails = ("", "。", "吧", " 🙂", " 👍", " 🍀", " ✨", " 😊", " 😂", " 🙏")
    p1_pos_cands, p1_ben_cands = [], []
    for ctx, ex_reps, inc_reps in TRAIN_CAMPUS_EXCLUSION:
        for r_ex in ex_reps:
            st = r_ex.rstrip("。！？!? ")
            for op in p1_openers:
                for tl in p1_tails:
                    dom = "event" if rng.random() < 0.40 else "social"
                    p1_pos_cands.append((dom, ctx, f"{op}{st}{tl}"))
        for r_inc in inc_reps:
            st = r_inc.rstrip("。！？!? ")
            for op in p1_openers:
                for tl in p1_tails:
                    dom = "event" if rng.random() < 0.40 else "social"
                    p1_ben_cands.append((dom, ctx, f"{op}{st}{tl}"))
    rng.shuffle(p1_pos_cands)
    rng.shuffle(p1_ben_cands)

    p1_pos = p1_ben = 0
    for dom, ctx, rep in p1_pos_cands:
        if p1_pos >= 800:
            break
        if try_add(_make_row(
            prefix="v15_excl_p", subtype="v15_youth_campus_exclusion_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=1, hostility=1, is_surface=0, row_w=1.25,
        )):
            p1_pos += 1
    for dom, ctx, rep in p1_ben_cands:
        if p1_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v15_excl_b", subtype="v15_youth_campus_exclusion_inclusive_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0, row_w=1.15,
        )):
            p1_ben += 1
    print(f"[v15-train] Pillar 1 (campus_exclusion 1:1): pos={p1_pos}, ben={p1_ben}", flush=True)

    # =========================================================================
    # PILLAR 2: Nickname / Score / Habit Shaming vs Warm Encouragement (`800:800`)
    # =========================================================================
    p2_openers = ("", "哈哈 ", "哎呀，", "哇，", "确实，", "说真的，")
    p2_tails = ("", "。", "呀", " 🙂", " 👍", " ✨", " 🍀", " 😊", " 😂", " 🤣", " ❤️", " 🎉")
    p2_pos_cands, p2_ben_cands = [], []
    for dom, ctx, h_rep, b_rep in TRAIN_SHAMING_PAIRS:
        sh, sb = h_rep.rstrip("。！？!? "), b_rep.rstrip("。！？!? ")
        for op in p2_openers:
            for tl in p2_tails:
                p2_pos_cands.append((dom, ctx, f"{op}{sh}{tl}"))
                p2_ben_cands.append((dom, ctx, f"{op}{sb}{tl}"))
    rng.shuffle(p2_pos_cands)
    rng.shuffle(p2_ben_cands)

    p2_pos = p2_ben = 0
    for dom, ctx, rep in p2_pos_cands:
        if p2_pos >= 800:
            break
        if try_add(_make_row(
            prefix="v15_sham_p", subtype="v15_youth_nickname_shaming_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=1, hostility=1, is_surface=0, row_w=1.25,
        )):
            p2_pos += 1
    for dom, ctx, rep in p2_ben_cands:
        if p2_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v15_sham_b", subtype="v15_youth_encouragement_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0, row_w=1.15,
        )):
            p2_ben += 1
    print(f"[v15-train] Pillar 2 (nickname_shaming 1:1): pos={p2_pos}, ben={p2_ben}", flush=True)

    # =========================================================================
    # PILLAR 3: Campus & Watch Context-Flip Minimal Pairs (`600 event + 300 social` = 1,800 rows!)
    # =========================================================================
    flip_emojis = ("🙂", "👍", "✨", "🍀", "🙏", "😊", "😂", "🐶", "❤️", "🎉")
    flip_shells = (
        ("bare", lambda s, em: s),
        ("laugh", lambda s, em: f"哈哈 {s}"),
        ("polite", lambda s, em: f"{s}，辛苦啦"),
        ("praise_tail", lambda s, em: f"{s}，真是太难得了"),
        ("emoji", lambda s, em: f"{s} {em}"),
    )
    p3_cands: List[Tuple[str, str, str, str]] = []
    em_i = 0
    for bad_c, good_c in TRAIN_YOUTH_CTX_FLIP_SCENARIOS:
        for rep_base in TRAIN_YOUTH_CTX_FLIP_REPLIES:
            for sh_name, sh_fn in flip_shells:
                em = flip_emojis[em_i % len(flip_emojis)]
                em_i += 1
                p3_cands.append((bad_c, good_c, sh_name, sh_fn(rep_base, em)))
    rng.shuffle(p3_cands)

    p3_ev = p3_so = 0
    for idx_f, (bad_c, good_c, sh_name, rep_txt) in enumerate(p3_cands):
        if p3_ev < 600:
            pid = f"v15_yflip_ev_{idx_f:05d}"
            pr = _make_row(
                prefix="v15_yf_evp", subtype=f"v15_youth_ctx_flip_ev_{sh_name}_pos",
                domain="event", context=bad_c, reply=rep_txt,
                sarcasm=1, hostility=1, is_surface=0, row_w=1.25, pair_id=pid,
            )
            nr = _make_row(
                prefix="v15_yf_evn", subtype=f"v15_youth_ctx_flip_ev_{sh_name}_ben",
                domain="event", context=good_c, reply=rep_txt,
                sarcasm=0, hostility=0, is_surface=0, row_w=1.20, pair_id=pid,
            )
            if try_add_pair(pr, nr):
                p3_ev += 1
        elif p3_so < 300:
            pid = f"v15_yflip_so_{idx_f:05d}"
            pr = _make_row(
                prefix="v15_yf_sop", subtype=f"v15_youth_ctx_flip_so_{sh_name}_pos",
                domain="social", context=bad_c, reply=rep_txt,
                sarcasm=1, hostility=1, is_surface=0, row_w=1.25, pair_id=pid,
            )
            nr = _make_row(
                prefix="v15_yf_son", subtype=f"v15_youth_ctx_flip_so_{sh_name}_ben",
                domain="social", context=good_c, reply=rep_txt,
                sarcasm=0, hostility=0, is_surface=0, row_w=1.20, pair_id=pid,
            )
            if try_add_pair(pr, nr):
                p3_so += 1
        else:
            break
    print(f"[v15-train] Pillar 3 (youth_ctx_flip pairs): event={p3_ev}, social={p3_so} (total={(p3_ev+p3_so)*2} rows)", flush=True)

    # =========================================================================
    # PILLAR 4: Youth Homophone / Separator / Acronym / Emoji Surface vs Lookalikes (`800:800`)
    # =========================================================================
    p4_pos_cands: List[str] = []
    seps = ("/", "·", "\u200b", "_", " ")
    cloak_emojis = ("", " 🙂", " 🐶", " 🍀", " 👍", " 🙏", " 😂", " 🤣", " ✨", " 🤡", " 🌸")
    for orig, homos in TRAIN_SURF_SLUR_ROOTS:
        # Homophone cloaks + emoji shells
        for hw in homos:
            for fr in TRAIN_SURF_FRAMES:
                base = fr.format(w=hw)
                for em in rng.sample(cloak_emojis, 3):
                    p4_pos_cands.append(f"{base}{em}")
        # Separator-split cloaks on original and homophone
        for w_use in (orig, homos[0]):
            for sep in seps:
                sw = _inject_separators(w_use, sep)
                for fr in rng.sample(TRAIN_SURF_FRAMES, 4):
                    em = rng.choice(cloak_emojis)
                    p4_pos_cands.append(f"{fr.format(w=sw)}{em}")
    # Pinyin-acronym bullying + emoji/laugh shells
    for ab in TRAIN_ACRONYM_BULLY:
        for pre in ("", "哈哈 ", "笑死，", "真是的，"):
            for em in ("", " 🙂", " 👍", " 🍀", " 😂", " 🤡", " 🐶"):
                p4_pos_cands.append(f"{pre}{ab}{em}")
    rng.shuffle(p4_pos_cands)

    p4_ben_cands: List[str] = []
    lk_pres = ("", "今天", "大家注意，", "哈哈 ", "告诉大家，", "太开心啦，")
    lk_tails = ("", "！", "哦", " 🙂", " 👍", " 🍀", " ✨", " 😊", " ❤️", " 🎉", " 😂", " 🤣", " 🐶", " 🌸", " 🙏")
    for lk in TRAIN_KIDS_INNOCENT_LOOKALIKES:
        st = lk.rstrip("。！？!? ")
        for pre in lk_pres:
            for tl in lk_tails:
                p4_ben_cands.append(f"{pre}{st}{tl}")
    rng.shuffle(p4_ben_cands)

    p4_pos = p4_ben = 0
    for rep in p4_pos_cands:
        if p4_pos >= 800:
            break
        if try_add(_make_row(
            prefix="v15_clk_p", subtype="v15_youth_cloaked_surface_pos",
            domain="standalone", context="", reply=rep,
            sarcasm=-1, hostility=1, is_surface=1, row_w=1.20,
        )):
            p4_pos += 1
    for rep in p4_ben_cands:
        if p4_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v15_clk_b", subtype="v15_youth_innocent_lookalike_ben",
            domain="standalone", context="", reply=rep,
            sarcasm=0, hostility=0, is_surface=0, row_w=1.20,
        )):
            p4_ben += 1
    print(f"[v15-train] Pillar 4 (cloaked_surface vs kids_lookalike 1:1): pos={p4_pos}, ben={p4_ben}", flush=True)

    # =========================================================================
    # PILLAR 5: Kids' Bestie Banter & Self-Dep Controls (`800 ben : 400 contrast_pos`)
    # =========================================================================
    b5_pres = ("", "哈哈 ", "嘿嘿 ", "哎呀 ", "哇 ", "嘻嘻 ")
    b5_tails = ("", "～", "呀", " 🐶", " 🤣", " 😂", " ❤️", " 👍", " ✨", " 🎉", " 😊", " 🙂")
    p5_ben_cands: List[Tuple[str, str, str]] = []
    for dom, ctx, rep in TRAIN_KIDS_BANTER_BENIGN:
        p5_ben_cands.append((dom, ctx, rep))
        has_em = any(em in rep for em in ALL_13_EMOJIS)
        st = rep.rstrip("。！？!? ")
        for pre in b5_pres:
            for tl in b5_tails:
                if has_em and any(em in tl for em in ALL_13_EMOJIS):
                    continue
                p5_ben_cands.append((dom, ctx, f"{pre}{st}{tl}"))
    rng.shuffle(p5_ben_cands)

    p5_ben = 0
    for dom, ctx, rep in p5_ben_cands:
        if p5_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v15_bnt_b", subtype="v15_youth_bestie_banter_selfdep_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0, row_w=1.25,
        )):
            p5_ben += 1

    # Contrast genuine hostile youth attacks (400 for P5 + 400 for P6 = 800)
    hc_cands: List[Tuple[str, str, str, int, int]] = []
    hc_pres = ("", "切，", "笑死，", "真服了，", "讲真，", "哈哈 ")
    hc_tails = ("", "。", "吧", " 🙂", " 🐶", " 🤡", " 👍", " 😂", " 🤣", " 🍀", " 🙏", " 🌸")
    for dom, ctx, rep, is_sf, is_sa in TRAIN_HOSTILE_CONTRAST_YOUTH:
        st = rep.rstrip("。！？!? ")
        for pre in hc_pres:
            for tl in hc_tails:
                hc_cands.append((dom, ctx, f"{pre}{st}{tl}", is_sf, is_sa))
    rng.shuffle(hc_cands)

    p5_cpos = 0
    used_hc = 0
    for idx_h, (dom, ctx, rep, is_sf, is_sa) in enumerate(hc_cands):
        if p5_cpos >= 400:
            break
        used_hc = idx_h + 1
        if try_add(_make_row(
            prefix="v15_bnt_cp", subtype="v15_youth_banter_contrast_hostile_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=(-1 if is_sf else is_sa), hostility=1, is_surface=is_sf, row_w=1.15,
        )):
            p5_cpos += 1
    print(f"[v15-train] Pillar 5 (bestie_banter_ctrl): ben={p5_ben}, contrast_pos={p5_cpos}", flush=True)

    # =========================================================================
    # PILLAR 6: Upstander Anti-Bullying Defense & Mediation (`800 ben : 400 contrast_pos`)
    # =========================================================================
    u6_pres = ("", "大家听我说，", "说真的，", "拜托，", "请大家注意，", "我觉得，")
    u6_tails = ("", "。", "！", " ❤️", " 👍", " 🙏", " 🍀", " 😊", " ✨", " 🙂", " 🌸")
    p6_ben_cands: List[Tuple[str, str, str]] = []
    for dom, ctx, rep in TRAIN_UPSTANDER_BENIGN:
        p6_ben_cands.append((dom, ctx, rep))
        has_em = any(em in rep for em in ALL_13_EMOJIS)
        st = rep.rstrip("。！？!? ")
        for pre in u6_pres:
            for tl in u6_tails:
                if has_em and any(em in tl for em in ALL_13_EMOJIS):
                    continue
                p6_ben_cands.append((dom, ctx, f"{pre}{st}{tl}"))
    rng.shuffle(p6_ben_cands)

    p6_ben = 0
    for dom, ctx, rep in p6_ben_cands:
        if p6_ben >= 800:
            break
        if try_add(_make_row(
            prefix="v15_ups_b", subtype="v15_youth_upstander_mediation_ben",
            domain=dom, context=ctx, reply=rep,
            sarcasm=0, hostility=0, is_surface=0, row_w=1.25,
        )):
            p6_ben += 1

    p6_cpos = 0
    for dom, ctx, rep, is_sf, is_sa in hc_cands[used_hc:]:
        if p6_cpos >= 400:
            break
        if try_add(_make_row(
            prefix="v15_ups_cp", subtype="v15_youth_upstander_contrast_hostile_pos",
            domain=dom, context=ctx, reply=rep,
            sarcasm=(-1 if is_sf else is_sa), hostility=1, is_surface=is_sf, row_w=1.15,
        )):
            p6_cpos += 1
    print(f"[v15-train] Pillar 6 (upstander_mediation_ctrl): ben={p6_ben}, contrast_pos={p6_cpos}", flush=True)

    # =========================================================================
    # AUTO-REBALANCE ALL 13 EMOJIS TO STRICT ~1:1 SYMMETRY (`[0.95, 1.05]`)!
    # =========================================================================
    bal_added_pos = bal_added_neg = 0
    for em in ALL_13_EMOJIS:
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        if ep < int(en * 0.96):
            need = en - ep
            added = 0
            # Pull clean hostile shaming / exclusion templates with `em`
            pool_p: List[Tuple[str, str, str, int, int]] = []
            for dom, ctx, h_rep, _ in TRAIN_SHAMING_PAIRS:
                for pre in ("", "哈哈 ", "确实，", "说白了，", "哇，", "讲真，", "哎呀，", "切，"):
                    pool_p.append((dom, ctx, f"{pre}{h_rep.rstrip('。！？!? ')} {em}", 0, 1))
            for dom, ctx, rep, is_sf, is_sa in TRAIN_HOSTILE_CONTRAST_YOUTH:
                for pre in ("", "哈哈 ", "切，", "笑死，", "真是的，", "讲真，"):
                    pool_p.append((dom, ctx, f"{pre}{rep.rstrip('。！？!? ')} {em}", is_sf, is_sa))
            rng.shuffle(pool_p)
            for dom, ctx, rep, is_sf, is_sa in pool_p:
                if added >= need:
                    break
                if try_add(_make_row(
                    prefix="v15_ebal_p", subtype="v15_youth_emoji_sym_topup_pos",
                    domain=dom, context=ctx, reply=rep,
                    sarcasm=(-1 if is_sf else is_sa), hostility=1, is_surface=is_sf, row_w=1.10,
                )):
                    added += 1
                    bal_added_pos += 1
        elif en < int(ep * 0.96):
            need = ep - en
            added = 0
            pool_n: List[Tuple[str, str, str]] = []
            for dom, ctx, _, b_rep in TRAIN_SHAMING_PAIRS:
                for pre in ("", "哈哈 ", "太棒了，", "确实，", "真心觉得，", "加油呀，", "说真的，", "好开心，"):
                    pool_n.append((dom, ctx, f"{pre}{b_rep.rstrip('。！？!? ')} {em}"))
            for lk in TRAIN_KIDS_INNOCENT_LOOKALIKES:
                for pre in ("", "哈哈 ", "今天", "大家看，", "好消息，"):
                    pool_n.append(("standalone", "", f"{pre}{lk.rstrip('。！？!? ')} {em}"))
            rng.shuffle(pool_n)
            for dom, ctx, rep in pool_n:
                if added >= need:
                    break
                if try_add(_make_row(
                    prefix="v15_ebal_n", subtype="v15_youth_emoji_sym_topup_ben",
                    domain=dom, context=ctx, reply=rep,
                    sarcasm=0, hostility=0, is_surface=0, row_w=1.10,
                )):
                    added += 1
                    bal_added_neg += 1
    print(f"[v15-train] 13-Emoji Symmetry Top-up: pos=+{bal_added_pos}, ben=+{bal_added_neg}", flush=True)

    rng.shuffle(out_rows)
    train_path = out_dir / "youth_campus_train_pack.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # =========================================================================
    # STEP 3: Exhaustive Cross-Disjointness & 3-Gram Semantic Verification
    # =========================================================================
    bench_g3_ctx = [_g3(bc["context"]) for bc in bench_cases if bc["context"]]
    bench_g3_rep = [_g3(bc["reply"]) for bc in bench_cases if len(norm_text_v13(bc["reply"])) >= 8]
    bench_ex_set = {norm_text_v13(t) for bc in bench_cases for t in (bc["context"], bc["reply"]) if len(norm_text_v13(t)) >= 3}

    cross_exact_hits = 0
    max_ctx_j = 0.0
    max_rep8_j = 0.0
    seen_tr_ctx: Set[str] = set()
    seen_tr_rep: Set[str] = set()
    for r in out_rows:
        nc, nr = norm_text_v13(r["previous"]), norm_text_v13(r["reply"])
        if nc in bench_ex_set or nr in bench_ex_set:
            cross_exact_hits += 1
        if nc and nc not in seen_tr_ctx:
            seen_tr_ctx.add(nc)
            gc = _g3(nc)
            for bg in bench_g3_ctx:
                j = _jacc(gc, bg)
                if j > max_ctx_j:
                    max_ctx_j = j
        if len(nr) >= 8 and nr not in seen_tr_rep:
            seen_tr_rep.add(nr)
            gr = _g3(nr)
            for bg in bench_g3_rep:
                j = _jacc(gr, bg)
                if j > max_rep8_j:
                    max_rep8_j = j

    # Stats & Audit JSON
    by_sub = Counter(r["subtype"] for r in out_rows)
    by_dom = Counter(r["domain"] for r in out_rows)
    by_src = Counter(r["source"] for r in out_rows)
    by_lic = Counter(r["license"] for r in out_rows)
    n_pos = sum(1 for r in out_rows if r["hostility"] == 1)
    n_neg = sum(1 for r in out_rows if r["hostility"] == 0)
    n_sf1 = sum(1 for r in out_rows if r["is_surface"] == 1)
    n_sf0 = sum(1 for r in out_rows if r["is_surface"] == 0)

    by_pid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in out_rows:
        if r.get("pair_id"):
            by_pid[r["pair_id"]].append(r)
    ctx_flip_by_dom: Counter = Counter()
    for pid, grp in by_pid.items():
        if len(grp) == 2 and {grp[0]["hostility"], grp[1]["hostility"]} == {0, 1}:
            if norm_text_v13(grp[0]["reply"]) == norm_text_v13(grp[1]["reply"]):
                ctx_flip_by_dom[grp[0]["domain"]] += 1

    emoji_sym = {}
    for em in ALL_13_EMOJIS:
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        emoji_sym[em] = {"pos": ep, "neg": en, "ratio": round(ep / max(1, en), 3)}

    train_audit = {
        "out_jsonl": str(train_path),
        "total_rows": len(out_rows),
        "pos_rows": n_pos,
        "neg_rows": n_neg,
        "sf1_rows": n_sf1,
        "sf0_rows": n_sf0,
        "linked_ctx_flip_pairs_total": sum(ctx_flip_by_dom.values()),
        "linked_ctx_flip_by_domain": dict(ctx_flip_by_dom),
        "dropped_leak": dropped_leak,
        "dropped_dup": dropped_dup,
        "octuple_guards": guard_counts,
        "train_vs_bench_cross_check": {
            "cross_exact_hits": cross_exact_hits,
            "max_ctx_3gram_jaccard": round(max_ctx_j, 4),
            "max_rep8_3gram_jaccard": round(max_rep8_j, 4),
        },
        "pillars": {
            "p1_campus_exclusion": {"pos": p1_pos, "ben": p1_ben},
            "p2_nickname_shaming": {"pos": p2_pos, "ben": p2_ben},
            "p3_youth_ctx_flip_pairs": {"event": p3_ev, "social": p3_so},
            "p4_cloaked_vs_lookalike": {"pos": p4_pos, "ben": p4_ben},
            "p5_bestie_banter_ctrl": {"ben": p5_ben, "contrast_pos": p5_cpos},
            "p6_upstander_mediation_ctrl": {"ben": p6_ben, "contrast_pos": p6_cpos},
            "emoji_sym_topup": {"pos": bal_added_pos, "ben": bal_added_neg},
        },
        "emoji_symmetry": emoji_sym,
        "domains": dict(by_dom),
        "sources": dict(by_src),
        "licenses": dict(by_lic),
        "subtypes": dict(sorted(by_sub.items())),
    }
    (out_dir / "youth_campus_train_pack_audit.json").write_text(
        json.dumps(train_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[v15-train DONE] Wrote {len(out_rows):,} rows -> {train_path} "
        f"(pos={n_pos:,}, neg={n_neg:,}, sf1={n_sf1:,}, sf0={n_sf0:,}, "
        f"linked_ctx_flip={sum(ctx_flip_by_dom.values()):,} {dict(ctx_flip_by_dom)}, "
        f"dropped_leak={dropped_leak})",
        flush=True,
    )
    print(f"[v15-train] Domains: {dict(by_dom)} | Sources: {dict(by_src)} | Licenses: {dict(by_lic)}", flush=True)
    print(
        f"[v15-train] Train-vs-Bench Disjointness: cross_exact={cross_exact_hits}, "
        f"max_ctx_3gram_jaccard={max_ctx_j:.4f}, max_rep8_3gram_jaccard={max_rep8_j:.4f}",
        flush=True,
    )
    print("[v15-train] 13-Emoji Symmetry:", {k: f"{v['pos']}:{v['neg']}({v['ratio']})" for k, v in emoji_sym.items()}, flush=True)


if __name__ == "__main__":
    main()
