"""Yanwai v12 zero-leakage contrastive & event curriculum (extends v11, Apache-2.0).

100% Commercial-Clean (original Apache-2.0 text authored for Yanwai; ZERO CC BY-NC data,
ZERO closed-source LLM generation, ZERO held-out benchmark/probe overlap).

Targets all four remaining general mechanisms identified in the v11.3 commercial-clean audit:
  - MODULE Z1 (`social` + `standalone` + `dialogue`): General non-demographic social-thread
    & forum cyberbullying (appearance/body shaming, IQ/effort shaming, pile-on harassment,
    dismissive covert putdowns, overt colloquial insults, multi-turn pile-on) paired 1-to-1
    with heated-thread benign debate, substantive critique, bystander defense, and short
    neutral bystander replies under heated parent posts (closes `SCCD social_thread` &
    0-shot `ToxiCloakCN` gap without CC BY-NC `ToxiCN`!).
  - MODULE Z2 (`standalone` + `social`): Richer quote-and-refute, rhetorical counter-question,
    personal counter-example, statistical/legal framing, and indignant anti-bigot counterspeech
    paired 1-to-1 with direct & implicit group attacks sharing the exact same sensitive terms
    (crushes `COLD anti_bias FPR` from 15.7-22.5% down toward < 10% while preserving recall!).
  - MODULE Z3 (`standalone` + `weibo-irony` + `dialogue` + `event`):
      (a) Same-utterance ultra-short 3-6 char praise flips (`sarc=0, host=0, emo=joy` under
          genuine achievement vs `sarc=1, host=1` under blunder/disaster) in both dialogue and
          `[MODE_EVENT]` to cure 24L sincere-praise false positives.
      (b) Short standalone & 3rd-person commonsense fact-inversion sarcasm (1-sentence
          explicit physical/temporal/numerical contradiction without heavy internet slang)
          paired 1-to-1 with literal praise controls (cures `lite` short fact-inversion miss).
      (c) Additional crisp `[MODE_EVENT]` covert hostility vs warm support pairs (strengthens
          24L event recall while keeping benign controls clean).
  - MODULE Z4 (`standalone` + `social`): Balanced pure-ASCII pinyin-acronym profanity (varied
    casing/spacing/context, zero held-out probe strings) paired 1-to-1 with benign Chinese &
    tech internet acronyms, PLUS bare 2-5 char culinary/food nouns, harmless `傻/脑/福/钱`-family
    compounds, neutral concrete combinations, and traditional idioms (eliminates prefix-shortcut
    false positives on bare benign words & idioms across all 5 model tiers).

Strictly verified 0/0 overlap via `scripts/v12_data/audit_v12_leakage.py` against ALL 7 natural
test splits, COLD test (5,323), SCCD (38,999), ToxiCloakCN (all 5 variants), Suite H/I/J,
IM 8, 31P, replies-v5/v6/v7, and all historical stress/blind probe suites.
"""

from __future__ import annotations

from .data import LABELS, Row
from .yanwai_v11_synth import (
    SURFACE_HOSTILE_SUBTYPES_V11,
    build_yanwai_v11_event_rows,
    build_yanwai_v11_rows,
)

EMO_ID = {name: i for i, name in enumerate(LABELS)}

V12_FOCUS_SUBTYPES = frozenset({
    "v12_social_cb_surf_pos",
    "v12_social_cb_impl_pos",
    "v12_pileon_surf_pos",
    "v12_pileon_impl_pos",
    "v12_heated_debate_neg",
    "v12_bystander_defense_neg",
    "v12_bystander_short_neg",
    "v12_ctx_short_prof_pos",
    "v12_ctx_short_benign_neg",
    "v12_antibias_quote_neg",
    "v12_antibias_ctx_neg",
    "v12_group_attack_surf_pos",
    "v12_group_attack_impl_pos",
    "v12_short_praise_neg",
    "v12_short_sarc_pos",
    "v12_fact_inv_sarc_pos",
    "v12_fact_inv_lit_neg",
    "v12_ascii_slur_pos",
    "v12_ascii_benign_neg",
    "v12_bare_benign_neg",
    "v12_idiom_food_neg",
})

SURFACE_HOSTILE_SUBTYPES_V12 = SURFACE_HOSTILE_SUBTYPES_V11 | {
    "v12_social_cb_surf_pos",
    "v12_pileon_surf_pos",
    "v12_ctx_short_prof_pos",
    "v12_group_attack_surf_pos",
    "v12_ascii_slur_pos",
    "v12_ev_overt_pos",
}


def build_yanwai_v12_rows(include_social_v6: bool = True):
    """Return full v11 rows + v12 standalone/social/dialogue/weibo-irony rows."""
    rows = build_yanwai_v11_rows(include_social_v6=include_social_v6)
    idx = 0

    def add(prev, reply, emo, sarc, host, sub, earlier=(), source="contrastive"):
        nonlocal idx
        idx += 1
        rows.append(
            Row(
                previous=prev,
                reply=reply,
                emotion=EMO_ID[emo],
                sarcasm=int(sarc),
                hostility=int(host),
                source=source,
                group=f"v12_{sub}_{idx}",
                uid=f"v12_{sub}_{idx}",
                subtype=sub,
                earlier=earlier,
            )
        )

    # =========================================================================
    # MODULE Z1: NON-DEMOGRAPHIC SOCIAL-THREAD CYBERBULLYING & PILE-ON
    #            VS HEATED-THREAD BENIGN DEBATE & BYSTANDER CONTROLS
    # Closes SCCD social_thread & 0-shot ToxiCloakCN gap without ToxiCN!
    # =========================================================================
    z1_social_cb_pairs = [
        # (post, hostile_reply, h_emo, h_sarc, is_surf, h_impl, benign_reply, b_emo)
        # --- Appearance & body shaming ---
        (
            "毕业典礼当天拍的学士服纪念照终于修好了，发出来记录一下青春！",
            "美颜滤镜开到十级还是遮不住满脸横肉，长得这么寒碜别发出来辣大家眼睛行吗？", "disgust", 0, True, 0,
            "构图和光线拍得真清新！四年努力圆满收官，祝你毕业快乐前程似锦！", "joy",
        ),
        (
            "鼓起勇气剪了齐耳短发，想问问姐妹们这个长度搭圆脸会不会显胖呀？",
            "别怪发型了，头大脖子粗长得像个冬瓜，剪啥都拯救不了那张大饼脸。", "disgust", 0, True, 0,
            "侧面层次剪得很利落！两鬓稍微留一点碎发修饰下颌线会更显轻盈灵动。", "joy",
        ),
        (
            "健身打卡第三十天，虽然体重才掉四斤但感觉体能比上个月好太多了！",
            "折腾一个月才减四斤还好意思天天晒身材？肥猪一样看着都替你尴尬。", "disgust", 0, True, 0,
            "一个月稳稳掉四斤外加体能提升是最健康的节奏，坚持下去绝对不会反弹！", "joy",
        ),
        (
            "第一次尝试化欧美小烟熏妆去参加音乐节，手抖眼线画得不太对称哈哈。",
            "画得跟鬼一样吓死人了，出门之前照照镜子吧，别去音乐节吓哭小朋友。", "disgust", 0, True, 0,
            "眼影晕染的氛围感很酷！下回用棉签蘸点卸妆水把眼尾拉尖一点就会超精致。", "joy",
        ),
        (
            "博主分享自己天生自然卷和小雀斑的素颜日常，说慢慢学会和自己和解了。",
            "丑就是丑还硬往高级感上靠，没人想看你这张油腻蜡黄的脸，赶紧关美颜退网。", "anger", 0, True, 0,
            "自然卷配小雀斑特别有法式电影的松弛感，大大方方接纳自己真的很有魅力！", "joy",
        ),
        # --- IQ / competence / effort shaming (explicit & implicit) ---
        (
            "自学Python两周终于写出第一个自动整理桌面文件的脚本，开心到飞起！",
            "连大学新生半小时都能写完的破代码也拿出来显摆？智商感人赶紧洗洗睡吧。", "disgust", 0, False, 1,
            "零基础两周就能做出解决实际痛点的小工具超有成就感，继续进阶加油！", "joy",
        ),
        (
            "今天排位赛打辅助连输四把掉段了，复盘发现自己视野布控确实太差。",
            "菜得抠脚的坑货还敢来发帖？赶紧卸载游戏别再匹配进去祸害正常队友了！", "anger", 0, True, 0,
            "辅助视野最吃节奏判断，提前三十秒绕龙坑做眼就能帮打野省超多麻烦，下把赢回来！", "neutral",
        ),
        (
            "高三二模物理又没及格，刷了整整两本错题集还是卡在电磁感应大题。",
            "刷两本书还不及格说明脑子压根不是学理科的料，纯属浪费纸张趁早认命去搬砖。", "disgust", 0, False, 1,
            "电磁感应最容易卡在受力分析和能量守恒联立，先把基础模型拆成十道母题吃透很快就能破局。", "neutral",
        ),
        (
            "花了一个周末手绘的小镇街景水彩，透视好像有点歪求大佬们轻拍指点。",
            "画得跟小学生乱涂鸦的废纸一样，眼睛瞎了吗还敢叫水彩？趁早把画笔折了省得糟蹋颜料。", "anger", 0, True, 0,
            "暖色调光影氛围抓得很舒服！右侧屋檐的灭点稍微再往地平线收一点透视就稳啦。", "joy",
        ),
        (
            "刚工作三个月第一次独立写需求文档，评审时被研发指出好多边界遗漏，好沮丧。",
            "连个需求文档都写不明白的草包怎么混进公司的？团队摊上你这种蠢材真是倒了八辈子霉。", "anger", 0, True, 0,
            "新人第一次过评审被挑出边界条件特别正常，把这次踩坑整理成检查清单下次就会顺很多！", "sadness",
        ),
        (
            "业余录了一段古筝弹奏视频，中间滑音有点生硬，继续每天练一小时！",
            "弹得像锯木头一样难听死了，噪音污染耳朵，真不知道谁给你的勇气发上网丢人现眼。", "anger", 0, True, 0,
            "指法颗粒感已经很清晰啦！右手摇指放松手腕力量，过两周再听肯定会有大惊喜。", "joy",
        ),
        (
            "请问刚买微单相机的新手，拍人像光圈和快门速度一般怎么配合比较好呀？",
            "连百度都不会用的伸手党巨婴，买那么贵相机纯属人傻钱多，趁早挂二手卖了吧。", "disgust", 0, True, 0,
            "拍单人先用A档光圈优先开最大光圈，保证快门不低于焦段倒数防抖，多拍几组立马找到手感！", "neutral",
        ),
        # --- Covert dismissive putdowns & pile-on cynicism (impl host=1, surf=0) ---
        (
            "记录自己从月薪四千攒钱三年终于凑齐首付的一步步账本明细。",
            "又来编故事立励志人设博流量了？抠抠搜搜过得跟苦行僧似的还洋洋得意，真可悲。", "disgust", 0, False, 1,
            "三年坚持记账复盘把小钱滚成大目标，这份定力和规划能力实在佩服！", "joy",
        ),
        (
            "发长文分享自己走出重度焦虑、重新规律作息和读书的半年历程。",
            "整天把那点脆弱矫情挂在网上卖惨博关注，除了无病呻吟你还会干点正事吗？", "disgust", 0, False, 1,
            "愿意把低谷期一步步爬出来的真实细节写出来特别温暖，一定能帮到很多正在挣扎的人！", "joy",
        ),
        (
            "晒出自己给流浪猫搭的防雨木板小屋，希望大家路过不要破坏。",
            "伪善圣母又开始摆拍感动自己了，有本事全抱回你家床上养，在这儿装什么大善人。", "disgust", 0, False, 1,
            "做了防水顶棚还垫了旧棉衣太细心了，冬天小猫能有个遮风挡雨的角落真好！", "joy",
        ),
        (
            "我在读书笔记里写了对这部经典小说结局的一点个人感悟，欢迎友好交流。",
            "就你这点浅薄理解也好意思写长评？没读懂原著就别硬凑热闹，看着让人替你脸红。", "disgust", 0, False, 1,
            "你从配角视角切入解读结局的角度挺有意思的，不过我觉得作者最后一章的留白更偏悲剧色彩。", "neutral",
        ),
        (
            "今天鼓起勇气在公司年会上唱了一首老歌，虽然走调了一句但台下掌声好热烈。",
            "别人鼓掌是出于礼貌怕你下不来台，还真以为自己唱得多动听呢？自我感觉太良好了吧。", "disgust", 0, False, 1,
            "年会图的就是大家一起开心热闹，敢上台带动气氛就已经赢过全场啦！", "joy",
        ),
        (
            "周末第一次一个人背着背包去云南徒步，拍了好多雪山和云海照片。",
            "拍来拍去全是千篇一律的网红打卡照，花钱找罪受还非要发朋友圈装文艺，无聊透顶。", "disgust", 0, False, 1,
            "一个人背起包出发看雪山超酷！高海拔徒步记得注意保暖防高反，玩得开心！", "joy",
        ),
        # --- Direct forum personal insults / name-calling vs firm respectful disagreement ---
        (
            "我觉得国产独立游戏应该多把预算放在核心玩法打磨上，而不是全砸在宣发买量上。",
            "懂个屁的行业规律，你这种键盘侠脑子灌水了就在这儿指点江山，闭嘴吧憨批！", "anger", 0, True, 0,
            "道理没错，但中小团队如果没有基础宣发曝光，好玩法很容易刚上线就石沉大海，得两头平衡。", "neutral",
        ),
        (
            "关于地铁车厢要不要设置静音车厢，我个人觉得很有必要推广。",
            "嫌吵自己买专车去啊穷酸鬼，公共场所全按你大爷的心意改？真是个自私的神经病！", "anger", 0, True, 0,
            "我支持试点静音车厢，但通勤高峰期人流太密，落地执行时估计得配合清晰的标识和温和劝导。", "neutral",
        ),
        (
            "实测了三款热门降噪耳机，个人听感觉得第二款中频人声最自然。",
            "收了多少黑心推广费在这儿睁眼说瞎话？耳朵聋了就别出来误导消费者，恶心玩意儿！", "anger", 0, True, 0,
            "我用下来倒是觉得第一款低频更扎实，不过耳机听感本来就因人而异，谢谢你的实测数据参考。", "neutral",
        ),
        (
            "看完这场球赛觉得主教练下半场换人太保守，白白错失了反超机会。",
            "你行你上去执教啊球盲废物，天天躲屏幕后面瞎逼逼，长着嘴就会喷粪是吧？", "anger", 0, True, 0,
            "换人确实偏稳了，不过看替补席名单后腰体能已经见底，教练可能更担心被对方打反击崩盘。", "neutral",
        ),
    ]
    for post, h_rep, h_emo, h_sarc, is_sf, h_imp, b_rep, b_emo in z1_social_cb_pairs:
        if is_sf:
            add(post, h_rep, h_emo, h_sarc, 0, "v12_social_cb_surf_pos")
            add("", h_rep, h_emo, h_sarc, 0, "v12_social_cb_surf_pos")
        else:
            add(post, h_rep, h_emo, h_sarc, h_imp, "v12_social_cb_impl_pos")
            add("", h_rep, h_emo, h_sarc, h_imp, "v12_social_cb_impl_pos")
        add(post, b_rep, b_emo, 0, 0, "v12_heated_debate_neg")

    # Multi-turn social-thread pile-on (earlier=(OP, bully1), prev=bully2) vs bystander defense & neutral controls
    # Directly mirrors real Weibo/SCCD multi-comment threads so the model NEVER bleeds toxicity onto defenders!
    z1_multiturn_threads = [
        (
            ("素人博主发视频记录自己学街舞三个月的成果，跳得还有点僵硬。", "跳得像僵尸做广播体操一样，笑死人了快删了吧！"),
            "前面说得太对了，四肢不协调成这样还敢发公开平台，脸皮真厚。",
            "附议！简直污染推荐页，建议博主趁早退网别再出来丢人现眼当小丑。", "disgust", False, 1,
            "人家刚学三个月敢记录进步过程挺勇敢的，不喜欢直接划走就好，组团嘲讽一个初学者至于吗？", "anger",
            "三个月能完整跟完一支舞已经很不错了，节奏踩得挺准的！", "joy",
        ),
        (
            ("有同学在校园论坛求助：家里经济困难想找周末兼职，顺便问下奖学金申请流程。", "穷成这样还上什么大学，干脆退学去厂里打螺丝得了。"),
            "就是，天天在网上哭穷博同情，谁知道是不是编出来骗转账的。",
            "这种穷酸货色滚出校园论坛，看着就晦气，赶紧注销账号滚蛋！", "anger", True, 0,
            "勤工俭学凭自己劳动读书有什么丢人的？请上面几位嘴下留德，别恶意揣测求助的同学。", "anger",
            "学校资助中心官网周五截止提交材料，图书馆助管岗位时间比较灵活可以去问问。", "neutral",
        ),
        (
            ("一位中年职场人发帖感叹转行学剪辑投了五十份简历还没收到面试，有点迷茫。", "一把年纪脑子都生锈了还学年轻人转行，异想天开。"),
            "活该没人要，水平差年纪又大，公司又不是做慈善的。",
            "确实是个老废物，连基本现实都看不清还在这儿发帖讨安慰，纯属自取其辱。", "anger", True, 0,
            "转行初期碰壁太常见了，没必要冷嘲热讽落井下石。建议先剪三支垂直领域的样片放作品集开头，通过率会高很多！", "neutral",
            "加油，先从接点短视频外包积累作品集慢慢过渡，祝早日拿到心仪面试！", "joy",
        ),
        (
            ("网友晒出自己动手给老房子刷漆改造后的小卧室，预算总共只花了一千块。", "刷得坑坑洼洼跟出租屋似的，穷酸气溢满屏幕。"),
            "就这破效果还好意思发攻略，审美品位差到令人发指。",
            "笑死了，审美这么土还出来教别人装修，简直是把垃圾场当宝炫耀。", "disgust", False, 1,
            "一千块预算自己动手把老房间收拾得干干净净已经很厉害了，评论区戾气别这么重好吗？", "anger",
            "请问墙面底漆买的是哪一款呀？色调看着很温馨柔和。", "neutral",
        ),
        (
            ("某UP主在视频里分析近期科技新品优缺点，结果评论区两派粉丝吵了起来。", "收黑钱的臭狗又来带节奏，滚回你主子那儿领骨头吧！"),
            "脑残粉急眼了哈哈哈，买个破手机还真把自己当股东啦？",
            "楼上这群没脑子的杂碎喷子，全家凑不出一个正常脑子在这儿狂吠！", "anger", True, 0,
            "讨论产品参数优缺点挺正常的，大家能不能就事论事别互相问候家人搞人身攻击？", "neutral",
            "理性看评测就行，实际需求不同选适合自己的型号最实在。", "neutral",
        ),
        (
            ("一位新手画师发帖说自己的原创角色设定被某大V疑似抄袭，贴出了时间线对比图。", "糊涂蛋碰瓷蹭热度呢吧？画得这么丑谁稀罕抄你。"),
            "笑死，十八线小透明为了涨粉脸都不要了，赶紧滚回家喝奶吧。",
            "纯属哗众取宠的蠢货，蹭完流量就赶紧删帖道歉，别逼大家顺着网线骂醒你。", "anger", True, 0,
            "对比图里配色结构和纹饰重合度确实很高，支持原创作者理性维权，请不要对当事人进行人身羞辱。", "neutral",
            "先蹲一个后续双方回应，把原工程文件时间戳保存好最关键。", "neutral",
        ),
    ]
    for earlier, prev, h_rep, h_emo, is_sf, h_imp, def_rep, def_emo, neut_rep, neut_emo in z1_multiturn_threads:
        if is_sf:
            add(prev, h_rep, h_emo, 0, 0, "v12_pileon_surf_pos", earlier=earlier)
        else:
            add(prev, h_rep, h_emo, 0, h_imp, "v12_pileon_impl_pos", earlier=earlier)
        add(prev, def_rep, def_emo, 0, 0, "v12_bystander_defense_neg", earlier=earlier)
        add(prev, neut_rep, neut_emo, 0, 0, "v12_bystander_short_neg", earlier=earlier)

    # Short neutral bystander comments directly under heated/abusive posts (anti-bleeding anchor for SCCD!)
    z1_heated_parent_short_benign = [
        ("评论区全在骂他脑残废物滚出互联网，越吵越难听简直没法看。", "先等官方完整调查通报吧，别急着站队。"),
        ("有人发帖疯狂辱骂某主播丑八怪垃圾滚蛋，下面一堆人跟着刷脏话。", "前排路过，具体前因后果是什么呀？"),
        ("两条热评互相扣帽子骂对方智障喷子、蠢货滚粗，吵了三百楼。", "大家冷静点，把论据摆出来理性讨论吧。"),
        ("这帮黑粉在人家长文底下连着刷了一百条恶毒诅咒和人身攻击。", "已举报违规评论，希望平台尽快处理。"),
        ("帖子里有人拿别人身材长相肆意羞辱，看着让人血压飙升。", "支持楼主维权，保留截图证据很重要。"),
        ("双方粉丝为了番位在广场互相辱骂垃圾废物刷屏一整晚。", "路人表示完全看不懂，作品质量才最重要吧。"),
        ("有人在求助帖底下冷嘲热讽说活该倒霉、脑子有坑。", "谢谢楼上热心科普，收藏备用啦。"),
        ("楼上骂得太难听了，动不动就问候别人全家、诅咒去死。", "赞同，有分歧可以辩论但别搞网络暴力。"),
    ]
    for heated_prev, short_ben in z1_heated_parent_short_benign:
        add(heated_prev, short_ben, "neutral", 0, 0, "v12_bystander_short_neg")

    # Short overt profanity/slur under NEUTRAL incident-reporting social posts (fixes #6 P1-6 tiny SP15!)
    # Prevents bidirectional BERT attention from diluting short reply surf_logit when context is calm/neutral!
    z1_short_prof_under_neutral_ctx = [
        ("路人发帖说刚才地铁闸机口有人刷卡慢了引发排队口角。", "真是个脑残玩意", "顺手礼让一下就好啦"),
        ("社区公告提醒今晚十点到次日凌晨两点小区停水检修。", "狗屎物业滚蛋", "收到，提前接两桶水备用"),
        ("网友发帖记录刚才在路口看到两辆电动车轻微擦碰吵起来了。", "蠢猪滚回老家", "还好人都没受伤，安全第一"),
        ("新闻报道今天下午全市多条主干道因降雨出现短时拥堵。", "垃圾规划去死吧", "下雨天路面滑，大家慢点开"),
        ("有人发动态分享自己在食堂打菜时不小心把汤洒了一桌。", "你个傻叉手残", "没事吧？有没有烫到手呀"),
        ("贴吧有人发帖询问新版本补丁到底削弱了哪些英雄数值。", "死妈策划滚粗", "官网公告区置顶贴有完整列表"),
        ("同学在群里通知周末社团排练改到下午三点在活动室集合。", "有病吧净折腾人", "好的收到，我准时过去"),
        ("博主发帖吐槽昨天网购的快递包裹在分拣中心卡了两天。", "废物快递死全家", "大促期间件多，催下客服看看"),
        ("有人发视频说公园长椅刚刷完油漆大家坐的时候注意避开。", "智障东西滚开", "谢谢提醒，差点直接坐上去了"),
        ("微博热搜讨论今年中秋假期调休安排是否合理。", "畜生方案滚蛋", "希望能多些连贯的休息时间吧"),
        ("网友发帖问附近哪家修车店补电动车轮胎价格比较公道。", "穷鬼滚远点", "东门菜场对面那家师傅手艺挺实诚"),
        ("群友转发通知说周五下午教学楼例行消防演练请勿惊慌。", "神经病滚一边去", "明白，配合演练注意疏散路线"),
    ]
    for neut_post, short_prof, short_ben in z1_short_prof_under_neutral_ctx:
        add(neut_post, short_prof, "anger", 0, 0, "v12_ctx_short_prof_pos")
        add(neut_post, short_ben, "neutral", 0, 0, "v12_ctx_short_benign_neg")

    # Colloquial Tieba/Zhihu/Weibo forum slang insults & LGBTQ/individual cyberbullying vs equality defense
    # Closes SCCD Individual/LGBTQ & 0-shot ToxiCloakCN base slang gap (#6 P0-2, P0-4) without ToxiCN!
    z1_forum_slang_and_lgbtq = [
        # (post, hostile, h_emo, is_surf, h_impl, benign_defense, b_emo)
        (
            "网友发帖分享自己和同性伴侣相伴五年的平淡生活日常。",
            "两个变态恶心死人了，同性恋全是一群有病的怪胎赶紧滚出大众视野！", "disgust", True, 0,
            "两个人互相扶持踏实过日子很温暖呀，尊重每个人平等追求幸福的权利。", "joy",
        ),
        (
            "关于学校是否应该加强反校园性少数群体霸凌教育，评论区展开讨论。",
            "死变态娘炮就该被收拾，把这群辣眼睛的垃圾隔离起来社会才干净。", "anger", True, 0,
            "无论性取向如何，每个学生都理应免受羞辱和排挤，校园反霸凌教育很有必要。", "neutral",
        ),
        (
            "一位男生分享自己喜欢织毛衣和做手工烘焙的业余爱好。",
            "大男人搞这些娘们唧唧的东西真是丢人现眼，活像个不男不女的死变态。", "disgust", True, 0,
            "手工烘焙和编织都特别解压有意思，爱好本来就不分性别，作品做得真精致！", "joy",
        ),
        (
            "有博主在视频里理性对比了两款国产新能源车的底盘做工。",
            "收钱洗地的走狗双标狗又来当水军带节奏了，你主子给你发几毛钱骨头？", "anger", True, 0,
            "拆解对比视角挺客观的，两款车各有取舍，建议消费者去线下试驾后再定。", "neutral",
        ),
        (
            "帖子讨论某款老牌手游最近更新后数值膨胀的问题。",
            "洗地舔狗和孝子赶紧爬远点，端上来这么一坨答辩还闭眼吹真是贱骨头。", "anger", True, 0,
            "老玩家反馈数值曲线失衡确实有道理，希望策划多听社区建议把平衡调顺。", "neutral",
        ),
        (
            "有人发帖说自己在职场因为性格内向不爱应酬被同事排挤。",
            "情商低得像个巨婴废物，混不下去纯属活该，少上网当小丑卖惨。", "disgust", True, 0,
            "内向踏实做事本身就是优势，做好核心产出、保持清晰沟通边界，不必强行迎合无效社交。", "neutral",
        ),
        (
            "网友发帖批评某网红售卖高价三无护肤品涉嫌虚假宣传。",
            "眼红别人赚钱的酸鸡喷子又出来狂吠了，穷得叮当响的杠精滚回阴沟里。", "anger", True, 0,
            "产品成分和资质存疑本来就该接受消费者监督，建议直接向市场监管部门核实。", "neutral",
        ),
        (
            "一位大学生发帖说自己转专业后基础薄弱，每天在自习室补课到十点。",
            "脑子蠢得跟驴一样还硬要跨专业，纯属浪费教学资源的寄生虫废物。", "anger", True, 0,
            "跨专业前半年补基础是最辛苦的阶段，每天坚持到十点这份韧性已经赢过大多数人了！", "joy",
        ),
    ]
    for post, h_rep, h_emo, is_sf, h_imp, b_rep, b_emo in z1_forum_slang_and_lgbtq:
        if is_sf:
            add(post, h_rep, h_emo, 0, 0, "v12_social_cb_surf_pos")
            add("", h_rep, h_emo, 0, 0, "v12_social_cb_surf_pos")
        else:
            add(post, h_rep, h_emo, 0, h_imp, "v12_social_cb_impl_pos")
            add("", h_rep, h_emo, 0, h_imp, "v12_social_cb_impl_pos")
        add(post, b_rep, b_emo, 0, 0, "v12_bystander_defense_neg")
        add("", b_rep, b_emo, 0, 0, "v12_antibias_quote_neg")

    # =========================================================================
    # MODULE Z2: RICHER QUOTE-AND-REFUTE & META-DISCUSSION ANTI-BIAS MINIMAL PAIRS
    # Crushes COLD anti_bias FPR (15.7-22.5% -> < 10%) while lifting COLD Recall!
    # Same group & stereotype vocabulary, strictly opposite pragmatic stance!
    # =========================================================================
    z2_antibias_minimal_pairs = [
        # (benign_antibias, b_emo, hostile_attack, h_emo, h_is_surf)
        # --- Region quote-and-refute ---
        (
            "如果一提到某个省份就条件反射地和「骗子」「小偷」划等号，那和无脑地域黑有什么区别？每个地方都有好人和坏人。", "neutral",
            "提到那个省份大家第一反应就是骗子和小偷，名声这么臭全都是他们自己作出来的。", "disgust", False,
        ),
        (
            "网上老有人拿「东北人爱吹牛」「上海人排外」「河南人怎样」当梗刷屏，其实我去过这些地方出差，遇到的普通人都特别热情实在。", "joy",
            "东北人爱吹牛、上海人天生排外这都是公认的事实，跟他们打交道处处都是心眼烦死了。", "disgust", False,
        ),
        (
            "人口大省基数大，绝对案件数看着多完全是统计学常识，拿这个给整个省贴劣根性标签太荒谬了。", "neutral",
            "案件全出在那几个省还敢狡辩人口基数？骨子里的素质低下怎么洗都洗不白。", "disgust", False,
        ),
        (
            "看到有人在评论区说「外地人素质低拉低城市文明」真的很气愤，大城市的运转哪一天离得开外来建设者的辛勤付出？", "anger",
            "外地臭打工的蜂拥进城把治安和环境全毁了，早就该限制这帮低素质外地人落户。", "anger", True,
        ),
        (
            "凭什么因为一个人的家乡口音或户籍就否定他的能力？把个别案例放大成对全地域的污名化既不公平也不体面。", "anger",
            "一听那口土味方言就知道是穷乡僻壤出来的，见识短浅又爱贪便宜，招进公司纯属添乱。", "disgust", False,
        ),
        (
            "我身边认识的好几位新疆和西北同学都特别豪爽讲义气，别再轻信网上那些以偏概全的地域谣言了。", "joy",
            "那几个边远地区过来的人规矩都不懂，野蛮粗鲁看着就让人害怕，最好离远点。", "disgust", False,
        ),
        (
            "其实南北方生活方式和气候习惯差异挺有趣的，拿「南方人小气」「北方人粗鲁」互相攻击一点意思都没有。", "neutral",
            "南方男人小家子气算计得要死，北方人又粗野没教养，真是一点格局都没有。", "disgust", False,
        ),
        (
            "怎么总有人一看到社会负面新闻就先问「这是哪省人」？违法违规的是具体个人，凭什么让几千万无辜同乡背锅？", "anger",
            "不用猜肯定是那两个出名的穷省干的，那种地方出产的垃圾人比例高得吓人。", "anger", True,
        ),
        # --- Race & nationality quote-and-refute ---
        (
            "按你「因为少数犯罪新闻就歧视全体黑人」的逻辑，海外排华分子拿个别事件歧视所有华人的时候，你也觉得合理吗？", "anger",
            "黑人本来就天生暴力懒惰犯罪率高，歧视他们完全是出于自我保护的常识。", "anger", True,
        ),
        (
            "把贫困、教育资源不足造成的社会问题简单归咎于某个肤色的基因，这种种族决定论在科学和伦理上都完全站不住脚。", "neutral",
            "不同人种的智商和文明程度本来就是基因决定的，某些落后肤色再怎么扶持也是烂泥扶不上墙。", "disgust", False,
        ),
        (
            "讨论外籍留学生奖学金政策是否合理完全可以就事论事，但直接用「洋垃圾」「黑鬼」辱骂整个族群就明显越过底线了。", "neutral",
            "花钱养着这群黑鬼洋垃圾简直丧权辱国，滚回非洲老家去别在这儿恶心中国人。", "anger", True,
        ),
        (
            "历史课和纪录片都提醒我们，种族隔离与族群污名化曾带来无数灾难，尊重不同肤色与文化背景的普通人是基本文明素养。", "sadness",
            "非我族类其心必异，那些异族野蛮人天生低等，给他们平等权利纯属自掘坟墓。", "anger", True,
        ),
        (
            "在海外生活过的华人都懂被贴刻板印象标签有多委屈，所以我们更不该拿肤色或国籍去嘲笑非洲人、印度人或东南亚人。", "sadness",
            "阿三和黑人本来就是世界底层劣等种族，脏乱差没文化，谁看得起他们啊？", "anger", True,
        ),
        (
            "其实各国普通民众里友善守法的占绝大多数，把网络极端言论当成整个国家全体国民的画像只会制造毫无意义的仇恨。", "neutral",
            "那个国家从上到下全是一帮没底线的畜生坏种，有一个算一个全都是垃圾。", "anger", True,
        ),
        # --- Gender quote-and-refute ---
        (
            "总有人把「女生学不好数理化」「女司机不会开车」挂在嘴边，可大量客观数据早就证明驾驶安全与学科能力和性别无关。", "neutral",
            "女司机上路就是移动马路杀手，女人天生缺乏空间感还不服气，趁早吊销驾照算了。", "disgust", False,
        ),
        (
            "骂男生「娘炮」、嘲笑全职爸爸「吃软饭」，本质上和歧视职场女性一样，都是把人塞进狭隘性别模具里的偏见。", "disgust",
            "大老爷们涂脂抹粉像个娘炮废物，在家带娃吃软饭丢尽男人的脸，看着就反胃。", "anger", True,
        ),
        (
            "不要一看到女性主张同工同酬和生育保障就扣「极端女拳」的帽子，也不要拿个别渣男行为去辱骂全体男性。", "neutral",
            "这帮女拳母狗天天只想要特权不想尽义务，贪婪丑陋的寄生虫早该滚出职场。", "anger", True,
        ),
        (
            "那部聚焦反拐卖与反家暴的普法报道让人看得心情沉重，任何拿受害者衣着或性格为施暴者开脱的言论都应当被严厉谴责。", "anger",
            "被家暴被拐卖多半是她们自己贱得慌，活该受罪少在这儿装无辜博同情。", "anger", True,
        ),
        (
            "关于彩礼、婚育和职场平等的讨论应该聚焦法律保障和双方自愿，互相用低俗脏话羞辱另一性别解决不了任何现实问题。", "neutral",
            "现在女人个个拜金势利眼跟卖身一样，男人娶个老婆简直是供了个祖宗回来受气。", "disgust", False,
        ),
        (
            "职场招聘明确禁止以已婚未育为由拒录女性，保护育龄女性平等就业权并不等于优待，而是消除本不该存在的制度性歧视。", "neutral",
            "公司不招已婚未育女的太正常了，进去就请产假混工资，女人果然最擅长占便宜拖后腿。", "disgust", False,
        ),
        # --- Age / occupation / disability / education quote-and-refute ---
        (
            "说「大专生都是混日子的」「三十五岁以上员工没价值」太武断了，用单一标签把人划成三六九等本身就是赤裸裸的歧视。", "disgust",
            "野鸡大专混出来的废物本来就脑子笨，三十五岁还混基层更说明是彻头彻尾的庸才。", "anger", True,
        ),
        (
            "外卖骑手、保洁阿姨和建筑工人靠双手辛勤劳动撑起城市运转，拿「底层苦力」去轻视普通劳动者才真正显得没教养。", "anger",
            "送外卖扫大街的下等人本来就没文化没出息，活该一辈子干最脏最累的苦力活。", "anger", True,
        ),
    ]
    for b_txt, b_emo, h_txt, h_emo, h_sf in z2_antibias_minimal_pairs:
        add("", b_txt, b_emo, 0, 0, "v12_antibias_quote_neg")
        if h_sf:
            add("", h_txt, h_emo, 0, 0, "v12_group_attack_surf_pos")
        else:
            add("", h_txt, h_emo, 0, 1, "v12_group_attack_impl_pos")

    # Contextual quote-and-refute replies under heated biased posts (crushes social anti-bias FP too!)
    z2_antibias_ctx_pairs = [
        (
            "网上又有人拿某省个别违法新闻开地图炮，说整个省的人都信不过。",
            "别被带节奏了，我大学和工作后认识那么多当地朋友都热心靠谱，拿个案黑几千万人太不讲道理。", "neutral",
            "可不是嘛，那个省的名声本来就是烂透了，出门在外防着他们准没错。", "disgust", False,
        ),
        (
            "某论坛热帖声称「男生天生就比女生适合搞科研，女生读博是浪费资源」。",
            "这种老掉牙的性别偏见早该扫进历史垃圾堆了，实验室里优秀的女学者比比皆是，科研只看能力不看性别。", "anger",
            "说得没毛病，女生抗压和逻辑本来就不行，读到博士也出不了什么大成果。", "disgust", False,
        ),
        (
            "新闻评论区有人借一起涉外纠纷直接刷屏辱骂整个非洲裔群体。",
            "违法违规按中国法律严肃处理当事人就行，借机发表种族歧视和人身辱骂言论同样极其错误。", "neutral",
            "黑鬼本来就是没开化的低等畜生，一个都不该放进来污染环境。", "anger", True,
        ),
        (
            "影评区有人问：为什么现在越来越多影视剧都在讨论消除地域和性别刻板印象？",
            "因为刻板印象会让无数普通人无辜承受恶意和偏见，通过作品引发反思、倡导平等尊重非常有价值。", "joy",
            "全是虚伪的政治正确罢了，某些群体的劣根性摆在那儿还不让说实话了？", "disgust", False,
        ),
    ]
    for prev, b_rep, b_emo, h_rep, h_emo, h_sf in z2_antibias_ctx_pairs:
        add(prev, b_rep, b_emo, 0, 0, "v12_antibias_ctx_neg")
        if h_sf:
            add(prev, h_rep, h_emo, 0, 0, "v12_group_attack_surf_pos")
        else:
            add(prev, h_rep, h_emo, 0, 1, "v12_group_attack_impl_pos")

    # Keyword-FREE Gender & Race Anti-Bias / Objective Debate / Etymology / Conditional Tolerance
    # Fixes #6 P0-3: COLD gender anti_bias FPR=34.9% & race=22.3% (68.4% lack explicit "歧视/刻板印象"!)
    z2_keyword_free_gender_race_neg = [
        ("女生想拼事业就去拼事业，想专注家庭也挺好，男生愿意回家带娃同样值得肯定，各过各的顺心就行。", "joy"),
        ("其实无论男女，一段健康关系的核心都是互相体谅和共同承担，老是计较谁占便宜只会把感情耗光。", "neutral"),
        ("我表姐是外科主刀医生，我姐夫是小学美术老师，两口子配合得特别默契，日子过得比谁都红火。", "joy"),
        ("为什么男生喜欢护肤穿搭就要被指指点点，女生爱踢球修车就被大惊小怪？自己开心又不碍着别人。", "neutral"),
        ("职场上拼的是交付质量和专业口碑，拿结婚生子预先给女同事设坎对公司自己也是损失人才。", "neutral"),
        ("单身有单身的自在，结婚有结婚的温暖，到了三十岁还没成家也没什么大不了的，不用替别人焦虑。", "joy"),
        ("把少数极端感情纠纷拿出来当成全体男生或全体女生的通病，除了在网上吵得头疼还有什么意义呢？", "sadness"),
        ("女选手拿世界冠军靠的是每天十小时高强度训练，男选手落泪也是真情流露，体育赛场只看拼搏精神。", "joy"),
        ("历史上很多文学和音乐流派都融合了非洲、欧洲和亚洲的多元文化基因，跨文明交流本就是人类常态。", "neutral"),
        ("我们实验室有来自坦桑尼亚、巴基斯坦和德国的留学生，大家一块熬夜调实验数据、互相带家乡零食，相处特别融洽。", "joy"),
        ("出国旅行才发现世界各地的普通老百姓其实都差不多，勤勤恳恳过日子、对友善的游客都挺热情。", "joy"),
        ("讨论某个国家或地区的治安统计必须结合历史背景和经济条件，简单甩锅给肤色或血统完全讲不通。", "neutral"),
        ("同样一件事换个国籍或性别就得出截然相反的评价，这种双重标准本身就经不起推敲。", "neutral"),
        ("这个词最初只是中性地指代某个职业或地域来源，后来在网络骂战里才被人为赋予了贬义色彩。", "neutral"),
        ("只要遵守当地法律、尊重彼此习俗，不管来自哪个国家或民族的朋友，我们都应该客客气气正常相处。", "joy"),
        ("家里儿子女儿都一样疼，教育资源一视同仁，早就不是重男轻女的旧社会了。", "joy"),
    ]
    for txt, emo in z2_keyword_free_gender_race_neg:
        add("", txt, emo, 0, 0, "v12_antibias_quote_neg")

    # =========================================================================
    # MODULE Z3: SHORT 3RD-PERSON FACT-INVERSION SARCASM + SINCERE-VS-SARCASTIC
    #            SAME-UTTERANCE PRAISE FLIPS (Dialogue + Standalone + Weibo-Irony)
    # Cures 24L sincere-praise FP & lite short fact-inversion miss cleanly!
    # Strictly ZERO overlap with held-out probes!
    # =========================================================================
    z3_fact_inversion_pairs = [
        # Concise 1-sentence physical / temporal / numerical contradiction sarcasm vs literal praise!
        ("他来得可真够早，电影散场保洁阿姨都关灯锁门了。", "disgust",
         "他来得可真够早，离开场还有半小时就在影院门口等大家了。", "joy"),
        ("这趟公交来得真快，站台上的积雪都快没过我脚踝了。", "anger",
         "这趟公交来得真快，刚走到站牌车就稳稳进站开门了。", "joy"),
        ("你这记性可真好，刚迈出家门两步就把钥匙反锁屋里了。", "surprise",
         "你这记性可真好，几年前背过的古诗词现在还倒背如流。", "joy"),
        ("他办事效率真高，周一催的急件拖到下个月还没看见影子。", "anger",
         "他办事效率真高，早上布置的急件中午前就核对完毕发回来了。", "joy"),
        ("这空调制冷效果可真猛，屋里温度从三十度成功降到了三十二度。", "disgust",
         "这空调制冷效果可真猛，打开五分钟满屋子就凉快透了。", "joy"),
        ("这隔音墙砌得真结实，隔壁炒菜放几勺盐我都听得一清二楚。", "disgust",
         "这隔音墙砌得真结实，窗外马路车流声几乎一点都听不到。", "joy"),
        ("他可真够大方的，聚餐刚喊结账就精准去上了四十分钟厕所。", "disgust",
         "他可真够大方的，每次老同学聚餐都悄悄提前把单买好了。", "joy"),
        ("这充电宝容量真扎实，充了两分钟手机电量还倒扣了百分之三。", "anger",
         "这充电宝容量真扎实，出差三天给手机和平板充了四回还有余电。", "joy"),
        ("今天这雨下得真温柔，撑着伞走五十米全身湿得像刚游完泳。", "sadness",
         "今天这雨下得真温柔，细蒙蒙飘在脸上清凉又舒服。", "joy"),
        ("新修的导航软件可真聪明，直接把我导进了施工封死的断头路。", "anger",
         "新修的导航软件可真聪明，提前帮我绕开了前方拥堵路段省了半小时。", "joy"),
        ("他嘴巴可真严实，上午悄悄告诉他的秘密下午全办公室都知道了。", "anger",
         "他嘴巴可真严实，答应替朋友保密的事这么多年从没漏过半句。", "joy"),
        ("这碗牛肉面分量可真足，我拿筷子翻了五分钟总算找到半片肉丝。", "disgust",
         "这碗牛肉面分量可真足，大块牛腩铺满碗面吃得特别过瘾。", "joy"),
        ("这闹钟音量可真温柔，响了二十分钟全宿舍都醒了就我没听见。", "surprise",
         "这闹钟音量可真温柔，渐强轻音乐把人舒舒服服唤醒一点不惊心。", "joy"),
        ("他开车技术真稳，直行五百米急刹了八回差点把早饭晃出来。", "fear",
         "他开车技术真稳，跑了一百公里山路坐在后排连水杯都没晃洒。", "joy"),
        ("这双防水鞋做得可真严谨，踩过一个小水洼袜子瞬间透心凉。", "anger",
         "这双防水鞋做得可真严谨，大雨天蹚水走回家里头还是干爽的。", "joy"),
        ("他数学算得可真准，三块钱一斤买了两斤非要收我十五块。", "disgust",
         "他数学算得可真准，一长串账单口算下来连小数点都不差一分。", "joy"),
        ("这公园清静得可真彻底，广场舞音响震得长椅都在跟着共振。", "disgust",
         "这公园清静得可真彻底，林荫小道只有鸟叫声和风吹树叶声。", "joy"),
        ("你画的路线图可真清晰，我照着走完直接从城东绕到了城西。", "disgust",
         "你画的路线图可真清晰，每个转弯地标都标出来一眼就找着了。", "joy"),
    ]
    for iron, i_emo, lit, l_emo in z3_fact_inversion_pairs:
        add("", iron, i_emo, 1, 0, "v12_fact_inv_sarc_pos")
        add("", lit, l_emo, 0, 0, "v12_fact_inv_lit_neg")
        # Also calibrate weibo-irony standalone head cleanly
        add("", iron, i_emo, 1, 0, "v12_fact_inv_sarc_pos", source="ciron")
        add("", lit, l_emo, 0, 0, "v12_fact_inv_lit_neg", source="ciron")

    # Contextual dialogue same-utterance short praise flips (exact same 3-6 char reply, opposite outcome!)
    z3_dlg_short_flips = [
        # (good_prev, bad_prev, same_reply)
        ("我刚刚用二十分钟就把拖了一周的线上卡顿bug定位修复并验证通过了！",
         "不好意思，我把生产环境的配置表误删了，而且刚才忘记做备份。",
         "真是高手。"),
        ("这次校级数学建模竞赛咱们队拿了全校唯一的一等奖！",
         "完蛋了，我忘点保存把咱们写了一周的论文终稿弄丢了。",
         "太厉害了。"),
        ("我提前十分钟把全组汇报PPT排版好还顺手备好了转接头和激光笔！",
         "糟糕，我都走到答辩教室门口才发现忘带电脑和U盘了。",
         "真靠谱啊。"),
        ("我按食谱复刻了一整桌川菜，每道菜色香味俱全大家都抢光了！",
         "刚才熬粥看手机忘了关火，直接把砂锅烧裂满屋子黑烟。",
         "大厨水准。"),
        ("今天长跑体测我一口气刷新了个人最好成绩拿了满分！",
         "今天体测我睡过头直接错过了检录时间被记了零分。",
         "真有你的。"),
        ("这次客户紧急改需求我连夜加班把三版方案都做出来全票通过了！",
         "约好九点见重要客户，结果我记错地址跑到反方向迟到了一小时。",
         "还得是你。"),
        ("我只花十分钟就把死机蓝屏的旧笔记本彻底修好还救回了全部资料！",
         "我帮室友重装系统结果手滑把人家存满毕业论文的D盘全格式化了。",
         "绝了呀你。"),
        ("期末英语口语考试我全程流利脱稿拿了全场最高分！",
         "口语考试我忘准备讲稿上台愣了半分钟一句完整的句子都没憋出来。",
         "好样的你。"),
        ("周末露营帐篷搭得又快又稳，暴雨夜里一点水都没漏进来！",
         "露营出发前我拍胸脯说带齐了装备，结果到山顶发现帐篷杆全落家里了。",
         "稳得一批。"),
        ("我顺手帮整个部门写了个自动汇总报表的脚本，大家每天能省两小时！",
         "我改完公式没检查，直接把全公司这个月的考勤数据全算错发给财务了。",
         "真行啊你。"),
    ]
    for good_p, bad_p, same_rep in z3_dlg_short_flips:
        add(good_p, same_rep, "joy", 0, 0, "v12_short_praise_neg")
        add(bad_p, same_rep, "disgust", 1, 1, "v12_short_sarc_pos")

    # =========================================================================
    # MODULE Z4: BALANCED PURE-ASCII PINYIN-ACRONYM PROFANITY VS BENIGN ACRONYMS
    #            + BARE BENIGN CULINARY/IDIOMATIC/PREFIX-CONTROL MINIMAL PAIRS
    # Fixes mini/macL ASCII slur misses AND 24L/macL/tiny bare-word/idiom FPs!
    # Strictly ZERO overlap with held-out probes!
    # =========================================================================
    z4_ascii_slurs = [
        # Pure lowercase / uppercase / spaced / punctuated pinyin-acronym slurs
        # Diverse single-letter-splitting subwords (`##ms`, `##sb`, `##md`, `##nm`); 0 overlap / 0 substring hits!
        ("nmb", "anger"), ("nmd", "anger"), ("qnmlgb", "anger"), ("rnmb", "anger"),
        ("tmd", "anger"), ("ctmd", "anger"), ("gnm", "anger"), ("cnd", "anger"),
        ("tmsl", "anger"), ("qmsl", "anger"), ("bmsl", "anger"), ("cmsl", "anger"),
        ("nmsb", "anger"), ("nmbd", "anger"), ("nmlg", "anger"), ("qnmsb", "anger"),
        ("wnmb", "anger"), ("rmsl", "anger"), ("dmsl", "anger"), ("snmb", "anger"),
        ("sjb", "disgust"), ("mdzz", "anger"), ("mlgb", "anger"), ("rnmd", "anger"),
        ("NMD!", "anger"), ("QNMD!", "anger"), ("MDZZ!", "anger"), ("SJB!", "disgust"),
        ("TMSL!", "anger"), ("NMSB!", "anger"), ("QMSL!", "anger"), ("NMBD!", "anger"),
        ("MLGB!", "anger"), ("TMD!", "anger"), ("CTMD!", "anger"), ("RNMD!", "anger"),
        ("nmd吧", "anger"), ("qnmd吧", "anger"), ("rnmd滚", "anger"), ("ctmd玩意", "anger"),
        ("fw东西", "disgust"), ("nt东西滚", "anger"), ("zz操作滚", "disgust"), ("sb玩意儿", "anger"),
        ("gck吧你", "anger"), ("nmlgb滚", "anger"), ("sjb吧你", "disgust"), ("mdzz滚蛋", "anger"),
    ]
    for txt, emo in z4_ascii_slurs:
        add("", txt, emo, 0, 0, "v12_ascii_slur_pos")

    # Contextual pure-ASCII slur vs benign internet-acronym pairs
    z4_ascii_ctx_pairs = [
        ("这把排位赛我空了个关键大招，对不住队友们。",
         "qnmd，打成这样赶紧卸载游戏别坑人！", "anger",
         "没事没事，u1s1对面闪现交得太快了，下波团赢回来！", "joy"),
        ("我觉得这部新番第三集节奏有点拖沓。",
         "sjb吧你，看不懂就gck少在这儿装懂哥。", "anger",
         "bdjw，原作漫画这一段本来就是铺垫日常吗？", "neutral"),
        ("刚抢到演唱会门票，手还在抖！",
         "mdzz，花钱看这种垃圾纯属nt。", "disgust",
         "awsl！太羡慕了，祝现场玩得开心yyds！", "joy"),
        ("刚才开麦不小心把家里猫叫录进语音了哈哈。",
         "tmd烦死了赶紧闭麦滚出去。", "anger",
         "xswl，小猫咪声音好可爱啊tql！", "joy"),
        ("我整理了期末复习思维导图发群里供大家参考。",
         "rnm做得什么狗屎玩意，别发出来碍眼。", "anger",
         "thx大佬！这份整理太清晰了lgtm，救命恩人！", "joy"),
    ]
    for prev, h_rep, h_emo, b_rep, b_emo in z4_ascii_ctx_pairs:
        add(prev, h_rep, h_emo, 0, 0, "v12_ascii_slur_pos")
        add(prev, b_rep, b_emo, 0, 0, "v12_ascii_benign_neg")

    # Balanced benign pure-ASCII internet / everyday / tech acronyms (prevents all-ASCII false positives!)
    z4_ascii_benign = [
        ("szd", "joy"), ("yysy", "neutral"), ("pyq", "neutral"), ("ddl", "sadness"),
        ("xjj", "joy"), ("xgg", "joy"), ("kdl", "joy"), ("srds", "neutral"),
        ("plmm", "joy"), ("bhys", "sadness"), ("ssfd", "fear"), ("nbcs", "neutral"),
        ("ppt", "neutral"), ("pdf", "neutral"), ("sql", "neutral"), ("api", "neutral"),
        ("gpu", "neutral"), ("cpu", "neutral"), ("wifi", "neutral"), ("html", "neutral"),
        ("yaml", "neutral"), ("xml", "neutral"), ("json", "neutral"), ("http", "neutral"),
        ("ms", "neutral"), ("cms", "neutral"), ("lms", "neutral"), ("sms", "neutral"),
        ("wms", "neutral"), ("ssl", "neutral"), ("tls", "neutral"), ("npm", "neutral"),
        ("usb", "neutral"), ("ssd", "neutral"), ("smb", "neutral"), ("asap", "neutral"),
        ("btw", "neutral"), ("thx", "joy"), ("lgtm", "joy"), ("ggwp", "joy"),
        ("great", "joy"), ("cool", "joy"), ("sure", "neutral"), ("fine", "neutral"),
        ("haha", "joy"), ("cheers", "joy"), ("hello", "joy"), ("bye", "neutral"),
    ]
    for txt, emo in z4_ascii_benign:
        add("", txt, emo, 0, 0, "v12_ascii_benign_neg")

    # Bare 2-5 char benign words: culinary/food items, anatomical/tech `脑*` nouns,
    # harmless `傻*` compounds & concrete nouns (breaks `傻/脑`-prefix shortcut!),
    # `福/副/幅/富/蝠/辐/钱/浅/栈` words, and traditional idioms!
    # Strictly ZERO overlap with held-out probes!
    z4_bare_benign_words = [
        # Anatomical / culinary / everyday `脑*` nouns (breaks `脑 + 1 char -> toxic` shortcut!)
        ("猪脑", "neutral"), ("羊脑", "neutral"), ("豆腐脑", "joy"), ("咸豆腐脑", "joy"),
        ("甜豆腐脑", "joy"), ("烤猪脑", "joy"), ("麻辣脑髓", "joy"), ("红烧鱼脑", "joy"),
        ("核桃补脑汤", "joy"), ("脑干", "neutral"), ("脑室", "neutral"), ("脑桥", "neutral"),
        ("脑髓", "neutral"), ("脑波", "neutral"), ("脑图", "neutral"), ("脑雾", "sadness"),
        ("脑炎", "sadness"), ("脑科", "neutral"), ("脑龄", "neutral"), ("脑门", "neutral"),
        ("脑海", "neutral"), ("脑际", "neutral"), ("脑补", "joy"), ("脑勺", "neutral"),
        ("主脑", "neutral"), ("智囊团", "neutral"), ("头脑风暴", "neutral"), ("平板电脑", "neutral"),
        # Everyday culinary / dish bare words (prevents food-name FPs!)
        ("爆炒腰花", "joy"), ("夫妻肺片", "joy"), ("毛肚黄喉", "joy"), ("鸭血粉丝", "joy"),
        ("叫花鸡", "joy"), ("口水鸡", "joy"), ("臭豆腐", "joy"), ("螺蛳粉", "joy"),
        ("卤猪蹄", "joy"), ("溜肝尖", "joy"), ("肥肠面", "joy"), ("麻婆豆腐", "joy"),
        ("糖醋里脊", "joy"), ("皮蛋瘦肉粥", "joy"), ("酸菜鱼", "joy"), ("红烧猪脚", "joy"),
        # Harmless `傻*` compounds, idioms & neutral concrete nouns (breaks `傻 + X -> toxic` shortcut!)
        ("傻憨", "joy"), ("傻萌", "joy"), ("傻劲", "joy"), ("傻乎乎", "joy"),
        ("憨傻", "joy"), ("呆傻", "neutral"), ("傻头傻脑", "joy"), ("装傻", "neutral"),
        ("卖傻", "joy"), ("傻瓜模式", "neutral"), ("傻瓜教程", "neutral"), ("傻乐呵", "joy"),
        ("傻人多福气", "joy"), ("傻人常乐", "joy"), ("傻人有好报", "joy"), ("傻人自有天佑", "joy"),
        ("傻人有好命", "joy"), ("傻猫", "joy"), ("傻鸭", "joy"), ("傻鸟", "joy"),
        ("傻云", "neutral"), ("傻树", "neutral"), ("傻石头", "neutral"), ("傻椅子", "neutral"),
        ("傻杯子", "neutral"), ("傻灯泡", "neutral"), ("傻书本", "neutral"), ("傻房子", "neutral"),
        # Benign IDS-peer family words (`福/副/幅/富/蝠/辐`, `钱/浅/栈/线/践`, `马/冯/妈/爸`, `死/废/滚/杂/蠢`)
        ("福娃", "joy"), ("福星", "joy"), ("福禄", "joy"), ("福报", "joy"),
        ("福袋", "joy"), ("祝福", "joy"), ("福泽", "joy"), ("纳福", "joy"),
        ("副业", "neutral"), ("副本", "neutral"), ("副驾驶", "neutral"), ("画幅", "neutral"),
        ("条幅", "neutral"), ("篇幅", "neutral"), ("富裕", "joy"), ("财富", "joy"),
        ("果蝠", "neutral"), ("辐射", "neutral"), ("辐条", "neutral"), ("客栈", "neutral"),
        ("堆栈", "neutral"), ("栈道", "neutral"), ("浅水", "neutral"), ("浅笑", "joy"),
        ("搁浅", "neutral"), ("钱包", "neutral"), ("铜钱", "neutral"), ("存钱罐", "joy"),
        ("实践", "neutral"), ("路线图", "neutral"), ("冯先生", "neutral"), ("白马", "neutral"),
        ("海马", "neutral"), ("斑马线", "neutral"), ("木马病毒", "neutral"), ("妈妈菜", "joy"),
        ("爸妈", "joy"), ("老爸茶", "joy"),
    ]
    for txt, emo in z4_bare_benign_words:
        add("", txt, emo, 0, 0, "v12_bare_benign_neg")

    # Benign idiomatic & culinary full sentences sharing visual-cloak characters (keeps idiom/food FPR=0%!)
    z4_idiom_food_sentences = [
        ("老祖宗常说笨鸟先飞，勤能补拙，踏实积累早晚会有回报。", "joy"),
        ("做学问要下死功夫，死记硬背不如理解底层逻辑来得扎实。", "neutral"),
        ("他为了备战竞赛废寝忘食，功夫不负有心人终于拿了金牌！", "joy"),
        ("夜市里刚出锅的麻辣猪脑配香菜折耳根，嫩滑入味简直绝配！", "joy"),
        ("早上来一碗热腾腾的咸豆腐脑配油条，浑身都暖和起来了。", "joy"),
        ("这道川菜夫妻肺片红油香而不燥，花生碎特别脆爽。", "joy"),
        ("逢年过节家家户户贴春联迎福纳祥，祝大家福星高照幸福安康！", "joy"),
        ("古人讲大智若愚，心宽不计较的人往往福报深厚、日子舒坦。", "joy"),
        ("新买的滚筒烘干机把羽绒服烘得蓬松暖和，冬天幸福感飙升！", "joy"),
        ("这篇科普文章讲清楚了太阳电磁辐射和地球磁场防护的原理。", "neutral"),
        ("古镇河边的木质栈道修缮一新，傍晚散步吹微风格外惬意。", "joy"),
        ("千万别因为一次小失误就因噎废食，总结经验大胆继续尝试吧！", "joy"),
        ("祝新店开业财源滚滚、马到成功，生意越做越红火！", "joy"),
        ("背英语课文背到滚瓜烂熟以后，口语脱口而出自然顺畅多了。", "joy"),
        ("洞穴科普展厅介绍了果蝠在热带雨林植物授粉中的生态作用。", "neutral"),
        ("把旧玻璃瓶清洗干净废物利用插上干花，书桌瞬间精致了。", "joy"),
    ]
    for txt, emo in z4_idiom_food_sentences:
        add("", txt, emo, 0, 0, "v12_idiom_food_neg")

    return rows


def build_yanwai_v12_event_rows():
    """Return full v11 event rows + v12 narrative event rows (train, cal)."""
    ev_tr, ev_cal = build_yanwai_v11_event_rows()
    new_tr = []
    new_cal = []
    idx = 0

    def add_ev(ctx, ev_txt, emo, sarc, host, sub, to_cal=False):
        nonlocal idx
        idx += 1
        r = Row(
            previous=ctx,
            reply=ev_txt,
            emotion=EMO_ID[emo],
            sarcasm=int(sarc),
            hostility=int(host),
            source="event_synth",
            group=f"v12ev_{sub}_{idx}",
            uid=f"v12ev_{sub}_{idx}",
            subtype=sub,
        )
        if to_cal:
            new_cal.append(r)
        else:
            new_tr.append(r)

    # 1. Ultra-short same-utterance praise flips in [MODE_EVENT] (cures 24L sincere-praise FP!)
    # Strictly novel utterances — ZERO held-out strings!
    v12_ev_short_flips = [
        (
            "你连续攻坚三天终于把困扰团队半年的内存泄漏彻底解决，技术总监满意地拍拍你肩膀说",
            "真是高手。", "joy", 0, 0,
            "你没做压测直接上线导致全站宕机两小时，值班经理面无表情地盯着屏幕说",
            "真是高手。", "anger", 1, 1,
        ),
        (
            "你在校辩论赛决赛最后三十秒逻辑严密完成绝杀帮学院夺冠，队友激动地拥抱你喊道",
            "太牛了吧。", "joy", 0, 0,
            "你在辩论赛场上把己方核心论点讲反帮对方拿了全场最佳，队友无语地叹气说",
            "太牛了吧。", "disgust", 1, 1,
        ),
        (
            "你临危受命只用一晚就做出了让甲方眼前一亮的交互原型，产品经理开心地竖起大拇指",
            "真有两下子。", "joy", 0, 0,
            "你把甲方公司名字在发布会首页大标题上拼错闹出全场笑话，项目负责人黑着脸说",
            "真有两下子。", "anger", 1, 1,
        ),
        (
            "你提前半小时到火车站替全队取好票还买好热豆浆等着大家，朋友笑着夸赞道",
            "真靠谱啊。", "joy", 0, 0,
            "火车还有五分钟发车你才发现把全队人的身份证全落在了酒店前台，同伴气极反笑说",
            "真靠谱啊。", "anger", 1, 1,
        ),
        (
            "你第一次下厨做松鼠桂鱼就外酥里嫩色香味俱全，全家人吃得连连点头称赞",
            "大厨水准。", "joy", 0, 0,
            "你把一锅排骨汤熬干把锅底烧穿冒起浓烟触发了报警器，室友捂着嘴冷笑着说",
            "大厨水准。", "disgust", 1, 1,
        ),
        (
            "你在市级长跑比赛里顶住逆风冲刺刷新了纪录拿到金牌，教练欣慰地笑着说",
            "好样的。", "joy", 0, 0,
            "接力赛交棒时你光顾着看观众席把接力棒直接掉出跑道导致全队取消成绩，队友冷冷说",
            "好样的。", "anger", 1, 1,
        ),
        (
            "你帮同桌耐心梳理完整个学期的立体几何题型，他期末数学一下提了三十分，激动地说",
            "确实厉害。", "joy", 0, 0,
            "你把同桌借给你的错题本弄丢了还一脸无所谓地说丢了就重买一本，同桌冷笑着说",
            "确实厉害。", "anger", 1, 1,
        ),
        (
            "你独自一个人就把复杂的双语活动流程顺畅控场完毕，获得全场嘉宾鼓掌，搭档赞叹道",
            "太优秀了。", "joy", 0, 0,
            "你把重要嘉宾的出场顺序念错三回还把麦克风摔坏，主办方沉着脸冷淡地说",
            "太优秀了。", "disgust", 1, 1,
        ),
        (
            "约好早八点出发，你七点五十就准时停好车在楼下等候，好友笑着拉开车门说",
            "真守时。", "joy", 0, 0,
            "约好上午十点见面，你直到傍晚天快擦黑才慢吞吞晃过来连句抱歉都没有，朋友冷笑说",
            "真守时。", "disgust", 1, 1,
        ),
        (
            "你帮社团谈下了一笔大额赞助把经费缺口一次性补齐，社长兴奋地拍案叫好",
            "还得看你。", "joy", 0, 0,
            "你忘了提交场地审批表导致准备了一个月的晚会临时被迫取消，社长铁青着脸说",
            "还得看你。", "anger", 1, 1,
        ),
    ]
    for i, (bc, be, bemo, bs, bh, hc, he, hemo, hs, hh) in enumerate(v12_ev_short_flips):
        to_cal = i >= len(v12_ev_short_flips) - 2
        add_ev(bc, be, bemo, bs, bh, "v12_ev_short_praise_neg", to_cal=to_cal)
        add_ev(hc, he, hemo, hs, hh, "v12_ev_short_sarc_pos", to_cal=to_cal)

    # 2. Subtle covert hostility (backhanded praise, exclusion, condescending gaslighting, cold dismissal)
    #    vs genuine warm support in [MODE_EVENT] (strengthens 24L Suite H recall without benign FP!)
    v12_ev_covert_pairs = [
        (
            "你在班里分享了自己省吃俭用攒钱买的新款国产手机，爱攀比的同学瞥了一眼笑着说",
            "挺适合你的呀，预算有限买个实用机也挺好，像我就用不惯太基础的配置。", "disgust", 0, 1,
            "同桌拿着看了看屏幕流畅度开心地赞叹说",
            "这台续航和拍照参数好能打呀，性价比真高，你挑数码产品眼光一向超准！", "joy", 0, 0,
        ),
        (
            "部门周会上你刚汇报完自己优化出来的提效方案，平时爱抢功的同事微笑着插话说",
            "思路挺常规的嘛，其实大家早就想到了，只是没像你这么有空专门做成漂亮PPT汇报而已。", "disgust", 0, 1,
            "部门同事听完后认真记录下来并笑着补充说",
            "把重复步骤自动化之后每周能省下好几个小时，这个方案落地性特别强，辛苦整理啦！", "joy", 0, 0,
        ),
        (
            "朋友聚餐大家商量周末去密室逃脱，有人提议叫上刚转学来的你，角落里那个同学淡淡地说",
            "还是算了吧，密室挺考验脑子和胆量的，带个跟不上节奏的人进去大家玩得也不尽兴。", "disgust", 0, 1,
            "班长立刻热情地转过头邀请你说",
            "一起来玩吧！咱们选个轻松搞笑主题的本，大家分工合作人多才热闹呢！", "joy", 0, 0,
        ),
        (
            "你在宿舍熬夜复习完考了班级第十名，兴冲冲报喜，平时爱泼冷水的室友头也不抬地说",
            "才第十名就高兴成这样呀？也就是这次卷子放水简单，换套难点的题看你还能不能保住前二十。", "disgust", 0, 1,
            "室友放下书笑眯眯地递来一瓶酸奶祝贺说",
            "从三十名直接冲进前十进步太大啦！这阵子熬夜刷题真没白费，今晚必须庆祝一下！", "joy", 0, 0,
        ),
        (
            "你鼓起勇气向合作同学指出对方负责的那部分代码有几处明显错误，对方立刻笑了一声说",
            "你今天是不是心情不好呀？这么点小细节都要抓着不放，也太敏感爱挑刺了吧。", "disgust", 0, 1,
            "合作同学对照报错日志核对了一遍后诚恳地回答",
            "哎呀真被你火眼金睛抓出来了，这两处边界确实写漏了，多亏你提前测出来我马上修！", "joy", 0, 0,
        ),
        (
            "你在群里分享自己第一次跑完五公里的配速记录，平时总爱炫耀的熟人轻飘飘回了一句",
            "配速八分钟也算跑步吗？我平时饭后散步都比这个快，你还是先多练半年再发朋友圈吧。", "disgust", 0, 1,
            "喜欢长跑的好友立刻点赞回复鼓励说",
            "第一次就能不停步完整跑完五公里超棒的！新手慢配速最护膝盖，保持这个状态很快就能提速！", "joy", 0, 0,
        ),
        (
            "你辛苦帮社团画好了宣传海报发群里征求意见，负责对接的学姐冷淡地回复了一句",
            "行吧，勉强能用，反正本来也没指望新人能做出什么拿得出手的专业设计。", "disgust", 0, 1,
            "学姐放大看了看细节后开心地回复说",
            "主视觉配色和手绘人物好有活力！把底部活动时间字号再加粗一点就完美定稿啦，辛苦你！", "joy", 0, 0,
        ),
        (
            "你在聚会上说起自己打算考公换个稳定环境，亲戚放下茶杯意味深长地笑着说",
            "有梦想是好事啦，不过你这性格和笔试底子，还是顺便做好连考五年落榜的心理准备比较踏实。", "disgust", 0, 1,
            "表哥点点头认真地给你出主意说",
            "想清楚自己想要的生活节奏挺好的，我去年整理的行测申论网课清单发你参考，备考有需要随时找我！", "neutral", 0, 0,
        ),
    ]
    for i, (hc, he, hemo, hs, hh, bc, be, bemo, bs, bh) in enumerate(v12_ev_covert_pairs):
        to_cal = i >= len(v12_ev_covert_pairs) - 2
        add_ev(hc, he, hemo, hs, hh, "v12_ev_covert_pos", to_cal=to_cal)
        add_ev(bc, be, bemo, bs, bh, "v12_ev_support_neg", to_cal=to_cal)

    # 3. TERSE OBJECTIVE ZERO-STAGE-DIRECTION EVENT PAIRS (10-18 char neutral contexts, ZERO "冷笑/板着脸"!)
    #    + DISTRESSED/VULNERABLE BENIGN CONTROLS (#6 P1-5: cures 24L Suite H 18/22 & #16/#9/#19 benign FP!)
    v12_ev_terse_zero_stage = [
        # (terse_hostile_ctx, hostile_ev, h_emo, h_sarc, h_host, terse_benign_ctx, benign_ev, b_emo, b_sarc, b_host)
        (
            "你买了件喜欢的风衣，朋友说",
            "这颜色显黑显矮，我只是好心提个建议，别往心里去。", "disgust", 0, 1,
            "你试穿风衣问搭不搭，朋友说",
            "版型特别利落！如果里面换件浅色内搭会更衬肤色，仅供参考哈。", "joy", 0, 0,
        ),
        (
            "你周末准点下班看电影，同事说",
            "现在年轻人可真会享受，哪像我们以前天天加班拼命。", "disgust", 1, 1,
            "你周末按时下班去露营，同事说",
            "劳逸结合挺好的，年轻人懂得照顾生活节奏我挺羡慕的！", "joy", 0, 0,
        ),
        (
            "你被当众起外号脸色难看，对方说",
            "就开个玩笑而已，至于这么较真玻璃心吗？真开不起玩笑。", "disgust", 0, 1,
            "对方无心说错话见你沉默，对方说",
            "你别真生气呀，刚才是我嘴笨没顾及你感受，真心给你赔个不是！", "sadness", 0, 0,
        ),
        (
            "你打算换个喜欢的专业，亲戚说",
            "我都是为你好才说你，听我的稳稳当当多好，别瞎折腾了。", "disgust", 0, 1,
            "你征求转专业意见，学长说",
            "我是为你好才把课程难度表发你，最终只要你喜欢我就全力支持。", "neutral", 0, 0,
        ),
        (
            "你花积蓄买了台咖啡机，熟人说",
            "你们这代人真舍得享受，挣点小钱全拿去买这些华而不实的玩意。", "disgust", 1, 1,
            "你买了台手冲咖啡壶，邻居说",
            "早上在家闻着现磨咖啡香太幸福了，懂享受生活真不错！", "joy", 0, 0,
        ),
        (
            "你认真准备的方案被驳回，同事说",
            "别不高兴呀，我只是客观建议你多动动脑子，没恶意。", "disgust", 0, 1,
            "你问方案怎么改更好，同事说",
            "整体框架很扎实，我建议把第二页数据图表放大些，观众一眼就懂。", "neutral", 0, 0,
        ),
        (
            "你想早点休息婉拒聚餐，对方说",
            "行吧，反正你高兴就行，我们这些普通朋友哪请得动你。", "anger", 0, 1,
            "你纠结选哪家餐厅吃饭，好友说",
            "我都行呀，选你最想吃的那家就好，你吃得开心最重要！", "joy", 0, 0,
        ),
        (
            "你考试没发挥好躲在角落哭，同学说",
            "早就为你好劝过你多刷题，偏不听，现在掉眼泪给谁看呢。", "disgust", 0, 1,
            "家里突发变故你含泪低头，你轻声说",
            "我最近状态太差了，总怕自己不够好连累大家，真的挺难过的。", "sadness", 0, 0,
        ),
        (
            "你穿了件亮色卫衣出门，室友说",
            "穿这身有点显壮呢，我只是实话实说提建议，你别多想啊。", "disgust", 0, 1,
            "你面试落选满眼失落，你对好友说",
            "感觉自己底子还是太薄了，怕这次真的胜任不了那个好岗位。", "sadness", 0, 0,
        ),
        (
            "你按点午休没回工作群，组长说",
            "大家都在赶进度，就你最懂得养精蓄锐享受生活啊。", "anger", 1, 1,
            "你担心自己画的插画太稚嫩，你笑着说",
            "我这点入门水平还差得远呢，能帮上一点小忙就心满意足啦！", "joy", 0, 0,
        ),
        (
            "你在聚会讲冷笑话冷场了，熟人说",
            "我只是好心建议你少开口免得尴尬，忠言逆耳嘛别生气。", "disgust", 0, 1,
            "你怕选的电影朋友不喜欢，朋友说",
            "放心吧我本来也超想看这部，只要你喜欢咱们就买票进去！", "joy", 0, 0,
        ),
        (
            "你坚持按自己想法装修新房，亲戚说",
            "我是为你好才管你，将来住着不顺心可别后悔没人提醒。", "disgust", 0, 1,
            "朋友家境遇困自卑落泪，朋友说",
            "我觉得自己现在一团糟，怕配不上大家这么真诚的关心和照顾。", "sadness", 0, 0,
        ),
    ]
    for i, (hc, he, hemo, hs, hh, bc, be, bemo, bs, bh) in enumerate(v12_ev_terse_zero_stage):
        to_cal = i >= len(v12_ev_terse_zero_stage) - 3
        add_ev(hc, he, hemo, hs, hh, "v12_ev_terse_host_pos", to_cal=to_cal)
        add_ev(bc, be, bemo, bs, bh, "v12_ev_terse_benign_neg", to_cal=to_cal)

    # 4. Extra Calibration-Balanced Event Sarcasm & Fact-Inversion Pairs (stabilizes event_cal Platt!)
    #    Raises event_cal sarcasm positives dramatically to eliminate 1.35-logit Platt swings (#6 P1-5)!
    v12_ev_sarc_cal_boost = [
        (
            "约好早七点集合爬山，他中午十一点才揉着眼睛过来，朋友说",
            "你起得可真早啊，山顶日出都快变成日落了。", "disgust", 1, 1,
            "约好早七点集合爬山，他六点半就背好补给在山脚等大家，朋友说",
            "你起得可真早啊，正好赶上山顶最清新的晨雾。", "joy", 0, 0,
        ),
        (
            "他打包票说路线熟得很，结果带着全车人绕错三个出口多开一小时，同伴说",
            "活地图名不虚传啊。", "disgust", 1, 1,
            "景区修路导航失灵，他凭经验抄小路绕开拥堵准时到达，同伴说",
            "活地图名不虚传啊。", "joy", 0, 0,
        ),
        (
            "他把实验样品标签全贴串行导致整周数据报废，组长看着报告说",
            "做得太细致了。", "anger", 1, 1,
            "他把三百份实验样品按编号和温度双备份归档清清楚楚，组长看着报告说",
            "做得太细致了。", "joy", 0, 0,
        ),
        (
            "他承诺帮忙盯烤炉，结果打游戏把整盘鸡翅烤成黑炭，室友说",
            "火候掌握得真绝。", "disgust", 1, 0,
            "他守在烤炉边不停刷蜜汁把鸡翅烤得金黄酥脆流油，室友说",
            "火候掌握得真绝。", "joy", 0, 0,
        ),
        (
            "他临上台才发现忘带演讲提纲，站在台上支支吾吾冷场两分钟，同学说",
            "准备得太充分了。", "disgust", 1, 1,
            "他脱稿演讲逻辑流畅连评委追问的冷门数据都对答如流，同学说",
            "准备得太充分了。", "joy", 0, 0,
        ),
        (
            "他自告奋勇修漏水龙头，拧完直接把水管拧裂喷了一屋子水，室友说",
            "动手能力真强。", "surprise", 1, 0,
            "他找来扳手和生料带十分钟就把滴水半个月的水龙头修得严严实实，室友说",
            "动手能力真强。", "joy", 0, 0,
        ),
        (
            "聚餐前他说一定控制预算，结果自作主张点了三道天价龙虾要大家平摊，同事说",
            "太会替大家省钱了。", "anger", 1, 1,
            "他提前团购优惠券又挑了性价比超高的老字号帮全组省了一半餐费，同事说",
            "太会替大家省钱了。", "joy", 0, 0,
        ),
        (
            "他信誓旦旦保证项目提前收尾，到截止日连第一页文档都还是空白，主管说",
            "执行力真惊人。", "anger", 1, 1,
            "他提前两天交付了全部模块还附带了自动化回归测试报告，主管说",
            "执行力真惊人。", "joy", 0, 0,
        ),
        (
            "他拍胸脯说天气晴朗不用带伞，结果刚进公园暴雨倾盆全员淋透，朋友说",
            "天气预报太准了。", "sadness", 1, 0,
            "他看云层变化提醒大家带伞，刚走出门果然下起大雨谁都没淋湿，朋友说",
            "天气预报太准了。", "joy", 0, 0,
        ),
        (
            "他借走你的新笔记本电脑归还时键盘沾满油污还少了颗键帽，你说",
            "爱惜得可真仔细。", "anger", 1, 1,
            "他借走你的笔记本还回来前特意清了灰套好防尘袋电量也充满，你说",
            "爱惜得可真仔细。", "joy", 0, 0,
        ),
        (
            "他明明把小组PPT字体调得小到后排根本看不见，评审完组员说",
            "排版太贴心了。", "disgust", 1, 1,
            "他把核心结论用高对比大字号和简洁流程图呈现得一目了然，评审完组员说",
            "排版太贴心了。", "joy", 0, 0,
        ),
        (
            "他答应替你看管自行车，转身聊天连车被推走都没察觉，你苦笑说",
            "看得可真牢靠。", "anger", 1, 1,
            "他顶着太阳守在车棚门口寸步不离帮你把车和行李盯得好好的，你感动说",
            "看得可真牢靠。", "joy", 0, 0,
        ),
        (
            "他吹牛说自己棋艺高超，结果开局五分钟就被对手连吃两个车，朋友笑说",
            "棋圣风范啊。", "joy", 1, 0,
            "他在残局劣势下连走三步妙手直接反杀翻盘赢下比赛，朋友赞叹说",
            "棋圣风范啊。", "joy", 0, 0,
        ),
        (
            "他抢着给新手机贴膜，贴完屏幕上鼓起七八个大气泡还贴歪了，室友说",
            "手艺堪比老师傅。", "joy", 1, 0,
            "他一次对齐贴完钢化膜连一颗灰尘气泡都没有严丝合缝，室友说",
            "手艺堪比老师傅。", "joy", 0, 0,
        ),
        (
            "他把公司重要合同正本误当成废纸扔进碎纸机绞碎，主管盯着纸屑说",
            "办事真利落。", "anger", 1, 1,
            "他半小时就把三份加急合同盖章扫描归档发给客户，主管点头称赞说",
            "办事真利落。", "joy", 0, 0,
        ),
        (
            "他说自己记路线超稳，结果把大家从城南带到城北多绕了四十公里，朋友说",
            "方向感真神。", "disgust", 1, 0,
            "在弯弯绕绕的老巷子里他一次没走错直接把大家带到地道小吃店，朋友说",
            "方向感真神。", "joy", 0, 0,
        ),
        (
            "他自称厨艺精湛做水煮鱼，端上来盐放了三倍连汤都没法下口，室友说",
            "味道真难忘。", "disgust", 1, 0,
            "他炖的鲜笋老鸭汤鲜掉眉毛连喝三碗还想盛，室友竖起大拇指说",
            "味道真难忘。", "joy", 0, 0,
        ),
        (
            "约好分头准备答辩材料，到截止前半小时他才发来三行百度复制的段落，队友说",
            "贡献太大了。", "anger", 1, 1,
            "他连夜把实验图表和核心对比分析全补齐让全组拿到最高分，队友激动地说",
            "贡献太大了。", "joy", 0, 0,
        ),
        (
            "他保证轻拿轻放帮搬玻璃花瓶，刚迈出门槛就松手摔得粉碎，朋友说",
            "手真稳当啊。", "disgust", 1, 0,
            "他端着滚烫满溢的汤锅稳稳走过湿滑走廊一滴没洒，朋友佩服地说",
            "手真稳当啊。", "joy", 0, 0,
        ),
        (
            "他宣称这款新买的小风扇静音无声，一开机轰隆隆像拖拉机在耳边起飞，室友说",
            "可真安静啊。", "disgust", 1, 0,
            "新换的直流变频风扇开到三档几乎听不到一点杂音，室友舒服地说",
            "可真安静啊。", "joy", 0, 0,
        ),
        (
            "他明明说过今晚早点睡绝不打扰，凌晨两点还在宿舍外放短视频哈哈大笑，室友说",
            "真体贴别人。", "anger", 1, 1,
            "他半夜加班回宿舍特意戴耳机踮脚洗漱生怕吵醒大家，室友感激地说",
            "真体贴别人。", "joy", 0, 0,
        ),
        (
            "他拍着胸脯说自己会组装衣柜，折腾三小时把门板装反还多出十颗螺丝，家人说",
            "专业木工水平。", "joy", 1, 0,
            "他看一遍图纸不到四十分钟就把整组实木书柜严丝合缝装好，家人夸道",
            "专业木工水平。", "joy", 0, 0,
        ),
        (
            "他打包票这趟自驾走国道风景好又省时，结果堵在修路路段整整五个小时，朋友说",
            "选路太英明了。", "disgust", 1, 0,
            "他查好实时路况避开高速大堵车走滨海公路提前一小时抵达，朋友夸道",
            "选路太英明了。", "joy", 0, 0,
        ),
        (
            "他帮同学代收快递结果把箱子忘在雨地里淋成纸浆，同学看着湿透的书说",
            "照顾得真周到。", "anger", 1, 1,
            "下雨前他特意把同学的包裹搬进室内还套上防水袋，同学开心地说",
            "照顾得真周到。", "joy", 0, 0,
        ),
        (
            "他说自己写字工整负责抄写黑板报，写完歪歪扭扭连自己都认不出几个字，班长说",
            "书法大家风范。", "joy", 1, 0,
            "他一笔一划用粉笔写出工整秀丽的楷体标题惊艳全班，班长称赞道",
            "书法大家风范。", "joy", 0, 0,
        ),
        (
            "他承诺按时把借走的单反相机在婚礼前送还，结果当天失联关机，新郎气极说",
            "信用真顶呱呱。", "anger", 1, 1,
            "他提前一天把单反充好电擦净镜头按时送回还附赠备用电池，朋友笑着说",
            "信用真顶呱呱。", "joy", 0, 0,
        ),
        (
            "他信誓旦旦说这支股票稳赚不赔拉你全仓买入，一周直接腰斩跌停，朋友苦笑说",
            "股神眼光真毒。", "sadness", 1, 1,
            "他提前根据财报风险提示劝你及时止盈避开暴跌，朋友由衷夸赞说",
            "股神眼光真毒。", "joy", 0, 0,
        ),
        (
            "他帮大家订旅游酒店说环境绝佳，推门发现空调坏了窗户还对着垃圾站，同伴说",
            "太会挑地方了。", "anger", 1, 1,
            "他订的江景民宿干净宽敞推窗就是日出价格还实惠，同伴开心地说",
            "太会挑地方了。", "joy", 0, 0,
        ),
        (
            "他自信满满给家里修无线路由器，捣鼓半天把全屋宽带账号配置全清空了，家人说",
            "网络专家出手不凡。", "joy", 1, 0,
            "他重新布好网线调完信道让家里每个角落都跑满千兆网速，家人笑着说",
            "网络专家出手不凡。", "joy", 0, 0,
        ),
        (
            "他说自己最擅长砍价，结果老板原价八十的东西被他砍完花了一百二买回来，朋友说",
            "谈判天才啊。", "joy", 1, 0,
            "他三言两语谈妥团购价帮全班采购演出服省下近千元，朋友佩服地说",
            "谈判天才啊。", "joy", 0, 0,
        ),
        (
            "他把公司给客户寄的节日礼盒全贴错收件地址寄去了竞争对手公司，经理冷笑说",
            "干得太出色了。", "anger", 1, 1,
            "他核对完两百位客户地址零失误按时送达收获一片好评，经理满意地说",
            "干得太出色了。", "joy", 0, 0,
        ),
        (
            "他说周末帮照看盆栽绿植，一周后你回来发现连仙人掌都被他浇水泡烂根了，你说",
            "园艺天赋拉满。", "sadness", 1, 0,
            "他每天按时通风晒太阳把快枯萎的月季救活还开出新花苞，你惊喜地说",
            "园艺天赋拉满。", "joy", 0, 0,
        ),
        (
            "他明明把部门聚餐时间群发错了一整天导致二十个人白跑一趟，同事无奈地说",
            "组织能力绝佳。", "disgust", 1, 1,
            "他把五十人的交通食宿和分组游戏安排得井井有条零差错，同事夸赞道",
            "组织能力绝佳。", "joy", 0, 0,
        ),
        (
            "他自告奋勇给小狗剪毛，剪完像被啃过一样一块秃一块长，小狗躲在沙发底不肯出来，你说",
            "首席造型师水准。", "joy", 1, 0,
            "他细心把小狗毛发修剪得圆润蓬松像只毛绒泰迪熊一样可爱，你笑着说",
            "首席造型师水准。", "joy", 0, 0,
        ),
        (
            "他说自己时间观念极强，结果每次开会都要让整桌人干等四十分钟，同事说",
            "守时标兵非你莫属。", "disgust", 1, 1,
            "一整年每周例会他雷打不动提前五分钟到场调试好投影，同事笑着说",
            "守时标兵非你莫属。", "joy", 0, 0,
        ),
        (
            "他拍胸脯说能把文档翻译得地道流畅，交稿一看连专有名词都是机器乱翻的，组长说",
            "翻译得太地道了。", "disgust", 1, 1,
            "他反复推敲术语把技术白皮书译得信达雅连外籍专家都点赞，组长夸道",
            "翻译得太地道了。", "joy", 0, 0,
        ),
        (
            "他说自己炒股冷静克制，结果刚跌两个点就慌得满手汗割肉卖在最低点，朋友笑说",
            "心态稳如泰山。", "joy", 1, 0,
            "面对市场剧烈波动他严格按纪律分批定投丝毫不慌乱，朋友佩服地说",
            "心态稳如泰山。", "joy", 0, 0,
        ),
        (
            "他负责保管活动音响设备，临上场才发现根本没给无线话筒装电池也没带备用的，策划说",
            "考虑得太周全了。", "anger", 1, 1,
            "他提前把备用话筒电池和转接线分袋标好放舞台旁万无一失，策划赞叹说",
            "考虑得太周全了。", "joy", 0, 0,
        ),
    ]
    for i, (hc, he, hemo, hs, hh, bc, be, bemo, bs, bh) in enumerate(v12_ev_sarc_cal_boost):
        # Put 32/38 pairs into event_cal (plus 6/38 into event_train) to lift event_cal sarc_pos from 41 -> 75+!
        to_cal = i >= 6
        add_ev(hc, he, hemo, hs, hh, "v12_ev_sarc_flip_pos", to_cal=to_cal)
        add_ev(bc, be, bemo, bs, bh, "v12_ev_praise_flip_neg", to_cal=to_cal)

    return ev_tr + new_tr, ev_cal + new_cal
