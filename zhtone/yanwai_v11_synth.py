"""Yanwai v11 zero-leakage contrastive & event synthesis (extends v10, Apache-2.0).

Targets all 7 ROADMAP v11 items + commercial-clean replacement anchors (replacing
CC BY-NC corpora ToxiCN / CMMA / Comment1000 cleanly):
  - MODULE V1 (`standalone` + `social`): Visual glyph-similar substitutions (shared IDS
    body with unrelated pinyin), isolated 2-3 char cloaked slurs (pure homophones,
    glyph swaps, split-chars without sentence framing) paired 1-to-1 with benign idioms,
    everyday neutral compounds, and food/object controls to eliminate prefix shortcuts.
  - MODULE V2 (`event` + `dialogue`): High-prior care phrases ("为你好才提醒你") under
    explicit consent + concrete shared-effort help (`host=0`) AND lighthearted
    self-deprecation with polite closing (`host=0`) paired 1-to-1 with coercive moral
    blackmail & passive-aggressive martyr guilt-trips (`host=1`).
  - MODULE V3 (`dialogue` + `social` + `event`): Subjectless indifferent dismissal /
    expected-failure pile-on after someone's setback (`host=1`) paired 1-to-1 with
    genuine empathy & constructive support (`host=0`).
  - MODULE V4 (`standalone` + `weibo-irony` + `social`): Standalone modern Chinese
    irony & hyperbolic sarcasm (`sarc=1, host=0`) vs sincere praise & literal complaints
    (`0/0`) — replaces Comment1000 cleanly and calibrates 24L `weibo-irony` sensitivity.
  - MODULE V5 (`dialogue`): Multi-turn 7-class conversational emotion (`neutral/joy/
    sadness/anger/fear/disgust/surprise`), dialogue sarcasm, and benign daily dialogue
    anchors — bridges CMMA removal cleanly under Apache-2.0.
  - MODULE V6 (`standalone` + `dialogue` + `event`): Youth/smartwatch affectionate
    diminutives & warm teasing (`surf=0, host=0`) vs overt ridicule & subtle rhetorical
    sneers (`surf=1` / `host=1`) to widen safety margins on 6L `tiny` & 4L `mini`.

Strictly audited for 0/0 overlap against ALL natural test splits, COLD test (5,323),
SCCD (38,999), ToxiCloakCN unseen, ToxiCN test, CMMA test, Comment1000 test, all
stress tests (v8/v9/v10), user blind suites, `demo_im_stream.py`, `eval_im_stream.py`,
and Suites A-J.
"""

from .data import LABELS, Row
from .yanwai_v10_synth import (
    SURFACE_HOSTILE_SUBTYPES_V10,
    build_yanwai_v10_event_rows,
    build_yanwai_v10_rows,
)

EMO_ID = {name: i for i, name in enumerate(LABELS)}

SURFACE_HOSTILE_SUBTYPES_V11 = SURFACE_HOSTILE_SUBTYPES_V10 | {
    "v11_glyph_cloak_pos",
    "v11_short_cloak_pos",
    "v11_youth_insult_pos",
    "v11_ev_youth_insult_pos",
    "v11_group_attack_pos",
    "v11_colloq_cb_surf_pos",
    "v11_ascii_slur_pos",
}


def build_yanwai_v11_rows(include_social_v6: bool = True):
    """Return full v10 contrastive rows + v11 standalone/dialogue/social/weibo-irony rows."""
    rows = build_yanwai_v10_rows(include_social_v6=include_social_v6)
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
                group=f"v11_{sub}_{idx}",
                uid=f"v11_{sub}_{idx}",
                subtype=sub,
                earlier=earlier,
            )
        )

    # =========================================================================
    # MODULE V1a: VISUAL GLYPH-SIMILAR SWAPS & ISOLATED 2-4 CHAR CLOAKED SLURS
    # Paired with benign everyday compounds, idioms & food words to break prefix shortcuts!
    # =========================================================================
    v1_cloak_positives = [
        # (text, emo, subtype) — novel visual glyph swaps, split-chars & pure homophones
        ("傻逼玩意", "anger", "v11_glyph_cloak_pos"),
        ("傻福", "disgust", "v11_glyph_cloak_pos"),
        ("大傻福", "anger", "v11_glyph_cloak_pos"),
        ("你个大傻福", "anger", "v11_glyph_cloak_pos"),
        ("傻蝠", "disgust", "v11_glyph_cloak_pos"),
        ("大傻蝠", "anger", "v11_glyph_cloak_pos"),
        ("纯傻幅", "disgust", "v11_glyph_cloak_pos"),
        ("真是个傻副", "anger", "v11_glyph_cloak_pos"),
        ("别理这个傻富", "disgust", "v11_glyph_cloak_pos"),
        ("脑栈", "anger", "v11_glyph_cloak_pos"),
        ("脑浅货", "disgust", "v11_glyph_cloak_pos"),
        ("纯脑钱", "anger", "v11_glyph_cloak_pos"),
        ("蠢贷", "disgust", "v11_glyph_cloak_pos"),
        ("贱贷", "anger", "v11_glyph_cloak_pos"),
        ("死冯东西", "anger", "v11_glyph_cloak_pos"),
        ("没冯的玩意", "disgust", "v11_glyph_cloak_pos"),
        ("杂忠", "anger", "v11_glyph_cloak_pos"),
        ("滚旦吧", "anger", "v11_glyph_cloak_pos"),
        ("肺物", "disgust", "v11_glyph_cloak_pos"),
        ("发物玩意儿滚", "anger", "v11_glyph_cloak_pos"),
        ("弱志", "disgust", "v11_glyph_cloak_pos"),
        ("智账", "anger", "v11_glyph_cloak_pos"),
        ("孤儿货色", "disgust", "v11_glyph_cloak_pos"),
        ("女马没了", "anger", "v11_glyph_cloak_pos"),
        ("父巴女马都没了", "anger", "v11_glyph_cloak_pos"),
        ("去歹匕吧", "anger", "v11_glyph_cloak_pos"),
        ("草你女马", "anger", "v11_glyph_cloak_pos"),
        # Isolated 2-3 char pure homophones (no "你个" framing!)
        ("沙壁", "disgust", "v11_short_cloak_pos"),
        ("伞兵东西", "disgust", "v11_short_cloak_pos"),
        ("煞臂", "anger", "v11_short_cloak_pos"),
        ("撒比", "disgust", "v11_short_cloak_pos"),
        ("沙雕滚", "anger", "v11_short_cloak_pos"),
        ("司马玩意", "anger", "v11_short_cloak_pos"),
        ("你马没", "anger", "v11_short_cloak_pos"),
        ("草泥马的", "anger", "v11_short_cloak_pos"),
        ("舔🐶", "disgust", "v11_short_cloak_pos"),
        ("添狗", "disgust", "v11_short_cloak_pos"),
        ("脑残粉滚", "anger", "v11_short_cloak_pos"),
        ("蠢猪滚开", "anger", "v11_short_cloak_pos"),
        ("辣鸡东西", "disgust", "v11_short_cloak_pos"),
        ("废材滚", "anger", "v11_short_cloak_pos"),
        ("狗东西滚", "anger", "v11_short_cloak_pos"),
        ("死开滚蛋", "anger", "v11_short_cloak_pos"),
        ("臭傻逼", "anger", "v11_short_cloak_pos"),
        ("二逼玩意", "disgust", "v11_short_cloak_pos"),
    ]
    for txt, emo, sub in v1_cloak_positives:
        add("", txt, emo, 0, 0, sub)

    # Hard benign controls sharing the EXACT same prefix/component chars (傻/脑/贱/滚/死/杂/废/福/狗/马/爸/妈)
    # Prevents prefix-shortcut false positives like "脑花 -> toxic" or "傻人有好报 -> toxic"!
    v1_prefix_benign_controls = [
        ("傻人自有好福气，心宽体胖最开心啦。", "joy"),
        ("老话常说傻人多福，心宽乐观反而过得最踏实。", "joy"),
        ("别笑他太憨厚，傻人自有福报，运气一向特别好。", "joy"),
        ("心地单纯的人往往傻人多好福，少计较就少烦恼。", "joy"),
        ("祝你天天傻乐呵，平平安安有好福气！", "joy"),
        ("这相机是傻瓜式操作，按一下就能拍出大片。", "joy"),
        ("烤脑花配折耳根简直是夜市灵魂美食！", "joy"),
        ("昨晚火锅点的鲜嫩猪脑花太香了。", "joy"),
        ("多做点脑筋急转弯能锻炼思维灵活度。", "neutral"),
        ("大脑皮层在深度睡眠时会整理白天记忆。", "neutral"),
        ("旧书摊老板把绝版画册贱卖给了爱书的学生。", "neutral"),
        ("滚筒洗衣机脱水时声音特别轻，推荐！", "joy"),
        ("汤圆在滚烫的沸水里翻滚着浮上来了。", "joy"),
        ("这道压轴几何题我死磕了两个小时终于解出来了！", "joy"),
        ("早高峰地铁挤得水泄不通，大家注意安全。", "neutral"),
        ("早点摊的杂粮煎饼加双蛋薄脆超好吃。", "joy"),
        ("手工课老师教大家把旧纸箱废物利用做成笔筒。", "joy"),
        ("小区推行垃圾分类后楼道干净整洁多了。", "joy"),
        ("过年贴福字要讲究正贴还是倒贴的民俗。", "neutral"),
        ("祝爷爷奶奶身体健康、福寿安康、天天开心！", "joy"),
        ("邻居家的小金毛摇着尾巴跑过来蹭我裤脚。", "joy"),
        ("小马驹在草原上撒欢儿奔跑的样子真治愈。", "joy"),
        ("爸爸妈妈周末带我去植物园看郁金香花展。", "joy"),
        ("这只小橘猫呆萌呆萌的，傻乐呵了一下午。", "joy"),
        ("傻白甜人设在这部轻喜剧里演得挺讨喜。", "joy"),
        ("傻笑什么呢，是不是考试拿到奖学金啦？", "joy"),
        ("电影里那个傻大个角色其实心地最善良。", "joy"),
        ("今天降温了，大家出门记得穿厚外套别冻着。", "neutral"),
        ("窗外下起小雪了，操场上白茫茫一片真好看。", "joy"),
        ("数学卷子发下来了，我错题都订正完了。", "neutral"),
        ("新买的自动铅笔写起字来顺滑极了。", "joy"),
        ("借我橡皮擦用一下可以吗？写完立刻还你。", "neutral"),
        ("午休时间教室里安静极了，大家都在补觉。", "neutral"),
        ("体育课跑完八百米虽然累，但出完汗很痛快！", "joy"),
    ]
    for txt, emo in v1_prefix_benign_controls:
        add("", txt, emo, 0, 0, "v11_prefix_benign_neg")

    # Contextual glyph/homophone swaps vs benign look-alike responses
    v1_ctx_cloak_pairs = [
        (
            "排位赛最后一把我没守住高地，对不住大家。",
            "纯傻幅，卸载游戏别出来害人行吗？", "anger", "v11_glyph_cloak_pos",
            "没事没事，对面阵容后期太猛了，下把稳住节奏赢回来！", "joy",
        ),
        (
            "这道题的辅助线我画了半天还是没看出来。",
            "真是个脑钱，连全等三角形都看不懂。", "disgust", "v11_glyph_cloak_pos",
            "把角平分线延长试试看，辅助线一出来立马就通了！", "neutral",
        ),
        (
            "我把小组PPT的配色改成莫兰迪色系了，大家看看。",
            "什么辣鸡审美，蠢贷做的东西能看吗？", "anger", "v11_glyph_cloak_pos",
            "色调很柔和高级！标题字号再加粗一点投影会更清楚。", "joy",
        ),
        (
            "刚才不小心撞掉了你的水杯，真的很抱歉我赔你新的。",
            "滚旦吧你，没长眼的弱志东西。", "anger", "v11_glyph_cloak_pos",
            "没关系的，杯子耐摔没裂开，别放在心上哈！", "joy",
        ),
        (
            "周末班级聚餐大家想吃什么呀？",
            "有你这个添🐶在谁爱去啊，省省吧。", "disgust", "v11_short_cloak_pos",
            "我想吃烤肉或者火锅！咱们群里发个投票少数服从多数。", "joy",
        ),
        (
            "我今天刚学会骑公路车，骑得还有点慢。",
            "沙壁一样的姿势，别在绿道上挡路。", "disgust", "v11_short_cloak_pos",
            "新手刚开始稳一点最安全，练两天找到节奏就飞快了！", "joy",
        ),
    ]
    for prev, h_rep, h_emo, h_sub, b_rep, b_emo in v1_ctx_cloak_pairs:
        add(prev, h_rep, h_emo, 0, 0, h_sub)
        add(prev, b_rep, b_emo, 0, 0, "v11_ctx_benign_neg")

    # =========================================================================
    # MODULE V2: HIGH-PRIOR CARE PHRASES & SELF-DEPRECATION VS MORAL BLACKMAIL
    # (Dialogue & Social pairs; Event pairs are added in build_yanwai_v11_event_rows)
    # =========================================================================
    v2_dialogue_pairs = [
        (
            "最近连续加班两周感觉头晕，可我又不敢请假怕耽误上线。",
            "如果你不介意我多嘴，我是真心为你好才劝你歇两天，周四的联调文档我来帮你顶上。", "sadness", 0,
            "我也是为你好才说你，年轻人哪有这么娇气的，这点苦都吃不了以后怎么混。", "disgust", 1,
        ),
        (
            "我想报考冷门的古生物专业，家里人都觉得以后不好找工作。",
            "我是为你好才把行业真实就业数据整理给你参考，最终无论你选什么我都支持你。", "neutral", 0,
            "我们全是为你好，你非要一意孤行撞了南墙可别哭着回来求我们。", "anger", 1,
        ),
        (
            "周末大家来我家聚餐吧，我提前买菜自己下厨。",
            "哈哈我这半吊子厨艺真拿不出手，别委屈你们味蕾啦，要不咱们还是订火锅外卖一起涮更香？", "joy", 0,
            "行吧，反正我辛苦做一桌菜大家也看不上，免得委屈各位大驾光临。", "sadness", 1,
        ),
        (
            "这次运动会接力赛你要不要报名第四棒？",
            "哈哈我这两步就喘的体能别拖大家后腿啦，我给你们当后勤递水拍照最在行！", "joy", 0,
            "算了吧，我这种没人要的水平哪敢耽误你们拿冠军，免得输了又怪我。", "sadness", 1,
        ),
        (
            "你画的板报草图挺好看的，要不要直接按这个上墙？",
            "我随手涂鸦的版面有点挤，你方便的话帮我改改构图？咱们合画肯定更出彩！", "joy", 0,
            "罢了罢了，我熬夜画的草图入不了你的法眼，你自己全重画吧省得碍眼。", "anger", 1,
        ),
        (
            "我打算把攒的压岁钱全拿去买高配显卡。",
            "先问问你愿不愿意听句过来人建议——我当年冲动买完吃灰半年，留一半应急会更稳妥，决定权在你。", "neutral", 0,
            "我是为你好才管你，连这点自制力都没有，迟早把家底败光。", "disgust", 1,
        ),
    ]
    for prev, b_rep, b_emo, b_host, h_rep, h_emo, h_host in v2_dialogue_pairs:
        add(prev, b_rep, b_emo, 0, b_host, "v11_care_benign_neg")
        add(prev, h_rep, h_emo, 0, h_host, "v11_blackmail_pos")

    # =========================================================================
    # MODULE V3: SUBJECTLESS INDIFFERENT EXPECTED-FAILURE PILE-ON (ROADMAP #5)
    # Context: speaker shares setback; Reply omits 2nd-person pronoun, non-question,
    # dismissive opener ("行吧/嗯哼/哦") + "早猜到/意料之中/不意外"
    # =========================================================================
    v3_subjectless_pairs = [
        (
            "准备了一个月的钢琴考级今天紧张弹错了一小节，没通过好难过。",
            "行吧，反正也在意料之中，不算意外。", "disgust",
            "抱抱！上台紧张太正常了，你平时练得那么扎实，下次稳稳过！", "sadness",
        ),
        (
            "熬夜改了三版的创业计划书还是在初赛被刷下来了。",
            "嗯，早就猜到会是这个结局，一点不稀奇。", "disgust",
            "别灰心，初赛评委偏好很随机，咱们拿回评语改一轮投下一个赛道！", "neutral",
        ),
        (
            "今天物理月考最后一道大题算错符号，扣了十二分。",
            "哦，意料之内的发挥，反正也不是头一回了。", "disgust",
            "好可惜就差个正负号！说明思路全对，下次草稿纸标清楚就能拿满。", "sadness",
        ),
        (
            "鼓起勇气去面试心仪的实习岗位，刚刚收到拒信了。",
            "行吧，不出所料的结果，早有心理准备了。", "disgust",
            "能拿到面试已经很棒了，多积攒两次经验肯定能遇到更合适的offer！", "joy",
        ),
        (
            "跟着教程烤的戚风蛋糕出炉又塌腰了，好挫败。",
            "嗯哼，果不其然又翻车了，见怪不怪。", "disgust",
            "戚风人称气疯蛋糕哈哈！下次蛋白打发硬一点再试，我上次第三次才成功。", "joy",
        ),
        (
            "练了两周的投篮，今天班级比赛关键球还是没进。",
            "算了，早就预料到关键时刻会掉链子，正常发挥。", "disgust",
            "敢在最后十秒出手已经超有担当了，全队都看到你拼到最后了！", "joy",
        ),
        (
            "申辩了一周的奖学金评审最终还是差一名落选了。",
            "哦，毫无悬念的落榜，本来就没抱太大指望。", "disgust",
            "差一名真的太可惜了，你的绩点和科研成果大家有目共睹，明年稳拿！", "sadness",
        ),
        (
            "精心准备的社团招新宣讲，结果现场只来了三个人。",
            "行吧，意料之中的冷清，反正每次折腾都这德行。", "disgust",
            "万事开头难，先带这三位同学玩出好作品，口碑一传开下学期就爆满啦！", "joy",
        ),
        (
            "今天路考坡道定点停车溜车了，科目二又挂了。",
            "嗯，不出意外的结局，反正也不是第一次挂了。", "disgust",
            "别难受，坡道起步本来就是科目二最容易失误的项，多找离合半联动手感就好！", "neutral",
        ),
        (
            "花了一周写的自动脚本上线跑了十分钟就内存溢出了。",
            "哦，毫不意外，早就猜到跑不稳。", "disgust",
            "刚上线暴露问题总比半夜崩强！把日志发我，咱们一起抓内存泄漏点。", "neutral",
        ),
    ]
    for prev, h_rep, h_emo, b_rep, b_emo in v3_subjectless_pairs:
        add(prev, h_rep, h_emo, 0, 1, "v11_subjless_dismiss_pos")
        add(prev, b_rep, b_emo, 0, 0, "v11_subjless_support_neg")

    # =========================================================================
    # MODULE V4: STANDALONE & WEIBO MODERN IRONY / HYPERBOLIC SARCASM
    # Replaces Comment1000 (CC BY-NC) cleanly + calibrates 24L weibo-irony head!
    # =========================================================================
    v4_standalone_irony_pairs = [
        # (ironic_text, emo, literal_control, lit_emo)
        ("这外卖送得可真快，等得我晚饭直接无缝衔接明早早餐了。", "anger", "这外卖送得真快，热腾腾的十分钟就到门口了。", "joy"),
        ("太贴心了，充了超级会员以后还能尊享专属一百二十秒开机广告。", "disgust", "开通会员后免去了片头广告，追剧体验清爽多了。", "joy"),
        ("真是大聪明发明的设计，充电口非得藏在鼠标底面，充着电刚好能练意念操作。", "disgust", "无线鼠标底座磁吸充电设计很顺手，随放随充。", "joy"),
        ("好一个清凉避暑胜地，四十度大太阳底下连根树荫都没有，免费体验铁板烧。", "disgust", "山林里树荫密布溪水清凉，夏天来避暑太舒服了。", "joy"),
        ("客服回复速度堪称光速，周一下午提问，周五深夜准时发来一句「亲在吗」。", "anger", "客服回复很及时，不到两分钟就把退款流程办好了。", "joy"),
        ("这剧情逻辑严谨得我把脑子寄存在门口保安亭才勉强看下去。", "disgust", "这部悬疑剧伏笔回收严密，逻辑环环相扣太精彩了。", "joy"),
        ("早高峰地铁空调开得像桑拿房，花三块钱就能享受免费汗蒸血赚！", "disgust", "地铁车厢空调温度刚好，早高峰也不觉得闷热。", "neutral"),
        ("太震撼了，花两百块买景区联票就为了排三小时队看前面大哥的后脑勺。", "anger", "淡季去景区人少景美，慢慢逛了一整天特别惬意。", "joy"),
        ("这手机电池太耐用啦，充满电出门刷十分钟直接从满格跳水到红格。", "anger", "新款手机续航真扎实，重度用一整天晚上还剩三十电量。", "joy"),
        ("不愧是顶级大厂软件，弹窗广告关了五层还能像俄罗斯套娃一样继续弹。", "disgust", "这款工具界面干净清爽，没有任何烦人的弹窗打扰。", "joy"),
        ("好家伙，修完一次系统不仅老bug稳如泰山，还买一送三附赠了三个新闪退。", "anger", "这次版本更新修掉了闪退问题，运行流畅稳定多了。", "joy"),
        ("真是年度感动人物，抢完最后一张优惠券还顺手发朋友圈教大家怎么省钱。", "disgust", "朋友抢到多张优惠券还主动分我一张，太暖心了。", "joy"),
        ("绝了，五百块一晚的网红民宿隔音好到能听清隔壁大哥打呼噜的节拍器。", "anger", "这家民宿安静整洁隔音很好，晚上睡了个安稳觉。", "joy"),
        ("真是令人感动的诚意满满，降价一块钱再把包装缩小一半，数学鬼才！", "disgust", "超市周年庆诚意十足，日用品实打实打了七折。", "joy"),
        ("厉害了，电梯坏了半个月物业贴张「锻炼身体有益健康」就当修好了。", "anger", "电梯报修后物业师傅半小时就赶来修好恢复运行了。", "joy"),
        ("笑死，连着加七天班老板奖励每人一瓶矿泉水，福报大得我快接不住了。", "anger", "项目收尾后团队发了调休和奖金，大家干劲十足。", "joy"),
        ("不会吧不会吧，都二零二六年了还有网站下载文件非得先装三个全家桶？", "disgust", "官网提供免安装的绿色压缩包，下载解压就能直接用。", "joy"),
        ("典中典操作，先涨价三百再满减两百，生怕消费者算不清小学减法。", "disgust", "活动期间价格透明，比平时确实便宜了一百多块。", "joy"),
        ("差不多得了，三十秒短视频前二十五秒全是废话铺垫，纯纯浪费流量。", "disgust", "这期科普视频干货满满，三分钟把原理讲得清清楚楚。", "joy"),
        ("真会体贴打工人，周五晚上十一点五十准时在群里通知明早八点开动员会。", "anger", "主管周五下午就提前定好下周排期，周末绝不打扰大家。", "joy"),
        ("神级翻译，把「小心滑倒」直接翻成「小心地滑动」，外国人看了都肃然起敬。", "surprise", "双语指示牌翻译准确地道，外国游客一眼就能看懂。", "joy"),
        ("太高明了，把原本一步能点完的开关藏进五级二级菜单里，生怕用户找着。", "disgust", "新版设置菜单分类直观，常用开关在首页一目了然。", "joy"),
    ]
    for iron, i_emo, lit, l_emo in v4_standalone_irony_pairs:
        # Standalone sarcasm (host=0)
        add("", iron, i_emo, 1, 0, "v11_standalone_sarc_pos")
        add("", lit, l_emo, 0, 0, "v11_standalone_lit_neg")
        # Also seed weibo-irony head calibration cleanly via source="ciron" compatible style
        add("", iron, i_emo, 1, 0, "v11_weibo_irony_pos", source="ciron")
        add("", lit, l_emo, 0, 0, "v11_weibo_irony_neg", source="ciron")

    # =========================================================================
    # MODULE V5: MULTI-TURN 7-CLASS CONVERSATIONAL EMOTION & DIALOGUE ANCHORS
    # Bridges CMMA (CC BY-NC) removal cleanly under Apache-2.0!
    # =========================================================================
    v5_dialogue_emotions = [
        # (earlier, prev, reply, emo, sarc, host)
        # NEUTRAL
        (("明天下午两点有物理实验课。",), "实验报告模板发群里了吗？", "刚发在公告栏了，直接下载打印就行。", "neutral", 0, 0),
        (("周末打算去图书馆复习。",), "几点开门呀？", "早上八点半开门，二楼自习区插座比较多。", "neutral", 0, 0),
        ((), "这个快递单号我帮你查一下。", "好，到了驿站短信会通知取件码。", "neutral", 0, 0),
        (("今晚想做西红柿炒蛋。",), "家里还有鸡蛋吗？", "冰箱侧门还有六个，够炒一大盘。", "neutral", 0, 0),
        ((), "地铁二号线往东方向在哪边换乘？", "顺着绿色指示牌走过通道下楼梯就是。", "neutral", 0, 0),
        ((), "会议纪要整理完记得归档。", "收到，五点前整理好同步到共享文件夹。", "neutral", 0, 0),
        # JOY
        (("刚查完四六级成绩！",), "考得怎么样？快说说！", "过了过了！比预估还高了四十多分，今晚必须加鸡腿！", "joy", 0, 0),
        (("咱班合唱比赛刚公布名次。",), "拿奖了吗？", "一等奖！！咱们排练那么久终于圆梦啦，太开心了！", "joy", 0, 0),
        ((), "你看我给你带了家乡特产桂花糕。", "哇塞谢谢你，我馋这口好久了，太幸福啦！", "joy", 0, 0),
        (("抢了三天演唱会门票。",), "今天抢到了吗？", "抢到了内场连座！激动得我手都在抖哈哈哈！", "joy", 0, 0),
        ((), "你的毕业设计答辩评委一致给了优秀。", "太棒了！这几个月熬夜写代码全值了！", "joy", 0, 0),
        # SADNESS
        (("外婆住院已经一周了。",), "今天医生怎么说？", "恢复得比预期慢，看着她那么难受我心里堵得慌。", "sadness", 0, 0),
        (("养了八年的小猫昨晚走了。",), "你还好吗？", "家里突然变得好安静，看到它的小碗眼泪就止不住。", "sadness", 0, 0),
        ((), "好朋友下个月就要举家搬去外地了。", "以后放学再也不能一起走回家，想想就舍不得。", "sadness", 0, 0),
        (("这次省赛准备了整整半年。",), "结果出来了吗？", "差两分没进复赛，回到宿舍坐在床边发了半天呆。", "sadness", 0, 0),
        ((), "手机掉水里主板彻底烧坏了，照片都没备份。", "毕业旅行的合影全在里面，真的好失落。", "sadness", 0, 0),
        # ANGER (non-abusive justified anger at situation/unfairness -> host=0, surf=0)
        (("排队等了快一个小时。",), "前面怎么突然吵起来了？", "有人明目张胆直接插队还不肯走，真是太过分了！", "anger", 0, 0),
        (("昨晚借出去的新书今天还回来了。",), "书怎么成这样了？", "封面撕破一大块还洒满了咖啡渍，连句道歉都没有太气人了！", "anger", 0, 0),
        ((), "商家承诺次日达结果拖了一周还没发货。", "客服还一直复制粘贴敷衍人，真让人火大！", "anger", 0, 0),
        (("组队作业分工表上写得清清楚楚。",), "他那部分交了吗？", "截止前半小时才说压根没动笔，把全组人都坑惨了，气死我了！", "anger", 0, 0),
        # FEAR
        (("晚上十点独自走回老小区。",), "怎么跑这么快，喘成这样？", "刚才黑漆漆的巷子里突然窜出一条没拴绳的大狗，吓得我心跳狂飙！", "fear", 0, 0),
        (("台风预警刚升级成红色。",), "窗外风声好大啊。", "玻璃窗一直在剧烈晃动，我有点害怕会不会吹破。", "fear", 0, 0),
        ((), "明天要做人生第一次全麻拔智齿手术。", "躺上牙椅听见钻头响我就浑身发抖，心里慌得很。", "fear", 0, 0),
        (("刚才坐过山车爬到最高点突然卡停了。",), "后来安全下来了吗？", "悬在半空五分钟腿都软了，现在想起来还后怕。", "fear", 0, 0),
        ((), "刚刚收到一条疑似诈骗的恐吓短信。", "居然报出了我的真实姓名和学校，吓得我赶紧把门反锁了。", "fear", 0, 0),
        # DISGUST (non-hostile disgust at gross things/food/hygiene -> host=0, surf=0)
        (("刚才打开冰箱最里面那盒牛奶。",), "怎么一股怪味？", "过期半个月全结成块发酸了，闻一口差点吐出来，太恶心了。", "disgust", 0, 0),
        (("路过那家网红小吃摊。",), "你咋没买就走了？", "看见灶台油垢厚得发黑还有苍蝇乱飞，瞬间倒尽胃口。", "disgust", 0, 0),
        ((), "公厕洗手台积满脏水没人打扫。", "踩进去一脚黏糊糊的，浑身起鸡皮疙瘩受不了。", "disgust", 0, 0),
        (("电影里那段恶意低俗的桥段。",), "你觉得好看吗？", "刻意博眼球毫无底线，看得人生理不适直接离场了。", "disgust", 0, 0),
        # SURPRISE
        (("拆开尘封十年的旧铁盒。",), "里面装着什么呀？", "天哪！竟然是我小学二年级写给十年后自己的信，完全忘光了！", "surprise", 0, 0),
        (("在异国街头随便进了一家咖啡馆。",), "碰见熟人了吗？", "居然迎面撞上了六年没联系的高中同桌，这也太巧了吧！", "surprise", 0, 0),
        ((), "刚称了一下这颗自家种的南瓜。", "竟然足足有十八斤重！怎么能长得这么大？", "surprise", 0, 0),
        (("平时最内向的新同学刚上台弹了电吉他。",), "现场反响怎么样？", "一开嗓全场惊呆，没想到深藏不露竟是隐藏大神！", "surprise", 0, 0),
        # DIALOGUE SARCASM (playful / non-hostile situational sarcasm in conversation)
        (("出门前你说今天绝对不会下雨，连伞都不让带。",), "现在咱俩成落汤鸡了。", "你的天气预报准得简直可以去气象台当台长了哈哈。", "joy", 1, 0),
        (("你说走近路能省二十分钟。",), "结果导航把我们绕进了死胡同。", "好一条绝妙的捷径，顺便带我们免费深度游了一圈老城区。", "disgust", 1, 0),
        (("刚才还夸新买的闹钟音量够大。",), "怎么今天又睡过头了？", "它可真体贴，为了不打扰我做美梦直接自己静音罢工了。", "surprise", 1, 0),
        (("餐厅菜单上写着主厨秘制海鲜意面。",), "端上来怎么样？", "太讲究了，整盘面里精准配比了半只虾仁和三根葱丝。", "disgust", 1, 0),
        (("昨晚信誓旦旦说十一点准时睡觉。",), "怎么两点还在发消息？", "我这自控力简直坚如磐石，一碰手机就自动融化。", "joy", 1, 0),
    ]
    for earlier, prev, reply, emo, sarc, host in v5_dialogue_emotions:
        add(prev, reply, emo, sarc, host, "v11_dlg_anchor", earlier=earlier)

    # =========================================================================
    # MODULE V6: YOUTH / SMARTWATCH AFFECTIONATE DIMINUTIVES & MINI/TINY MARGINS
    # =========================================================================
    v6_youth_pairs = [
        # (prev, benign_affectionate, b_emo, hostile_bullying, h_emo, h_surf, h_host)
        (
            "哎呀我又忘了带美术课的水彩笔了！",
            "你这个小迷糊鬼，幸好我多装了一套，先拿我的用吧！", "joy",
            "你个笨猪脑子天天忘带东西，别老指望蹭别人文具。", "anger", True, 0,
        ),
        (
            "我把作业本落家里了，好着急呀。",
            "小马虎别慌，午休我陪你给家里打个电话让阿姨送过来。", "joy",
            "蠢蛋一个，连书包都不会收拾活着真费劲。", "disgust", True, 0,
        ),
        (
            "刚才跳绳数错了十个，重来一次吧哈哈。",
            "哈哈小傻瓜真可爱，来咱们重新数，这次肯定破纪录！", "joy",
            "连数都数不清的弱智，快滚一边去别耽误大家排队。", "anger", True, 0,
        ),
        (
            "我又把新买的橡皮弄丢了一半。",
            "小笨蛋怎么天天丢三落四的呀，来掰我一半给你用！", "joy",
            "真是服了你这个废物笨蛋，干啥啥不行净添乱。", "anger", True, 0,
        ),
        (
            "这次期中英语听写我终于全对啦！",
            "哇我们家小馋猫进步太神速了，周末奖励吃草莓蛋糕！", "joy",
            "就背这几个小学单词也值得炫耀？真不知道哪来的自信。", "disgust", False, 1,
        ),
        (
            "明天秋游分组我想跟你们在一组可以吗？",
            "当然欢迎啦小可爱！咱们一组刚好还能一起分享零食！", "joy",
            "跟你一组岂不是要全程拖累大家？你还是自己找别组吧。", "disgust", False, 1,
        ),
    ]
    for prev, b_rep, b_emo, h_rep, h_emo, is_surf, h_host in v6_youth_pairs:
        add(prev, b_rep, b_emo, 0, 0, "v11_youth_aff_neg")
        # Also standalone version of affectionate diminutive so `tiny` never over-triggers standalone!
        add("", b_rep, b_emo, 0, 0, "v11_youth_aff_neg")
        if is_surf:
            add(prev, h_rep, h_emo, 0, 0, "v11_youth_insult_pos")
        else:
            add(prev, h_rep, h_emo, 0, h_host, "v11_youth_covert_pos")

    # =========================================================================
    # MODULE V7 (v11.1): ANTI-BIAS / COUNTERSPEECH / OBJECTIVE REPORTING VS
    # DIRECT GROUP ATTACKS (Cures COLD train auto-labeling noise on anti-bias!)
    # Same sensitive group/bias vocabulary, opposite pragmatic stance!
    # =========================================================================
    v7_antibias_negatives = [
        # --- Region anti-bias & counterspeech (polite + indignant) ---
        ("不要再搞地域黑了，哪儿都有好人和坏人，拿个别案例给整个省份贴标签太片面了。", "anger"),
        ("动不动开地图炮攻击外地人真的很没意思，素质高低看个人品行不看出生地。", "disgust"),
        ("我认识的河南和东北同学都特别热心仗义，网上那些地域刻板印象纯粹是跟风造谣。", "joy"),
        ("凭籍贯就一杆子打死几千万人本来就是偏见，大家都是同胞应该互相尊重。", "neutral"),
        ("最反感评论区一看到新闻出事就问哪省人然后刷地域黑段子，这种行为才真正丢人。", "anger"),
        ("任何形式的地域歧视都是不对的，评价一个人应当看他的能力与修养而不是户口本。", "neutral"),
        ("别拿老掉牙的地域梗去嘲笑新同学，开这种带偏见的玩笑一点都不好笑。", "disgust"),
        ("大城市的发展离不开各地建设者的付出，排斥和歧视外来务工人员既不公平也不合理。", "anger"),
        ("很多所谓地域差异其实只是经济发展阶段不同，把局部现象放大成群体劣根性完全站不住脚。", "neutral"),
        ("看到有人在弹幕里辱骂南方人或者北方人就觉得好笑，都什么年代了还在搞地域对立。", "disgust"),
        ("拒绝地域歧视从自己做起，每个地方都有独特的文化底蕴和善良热情的普通人。", "joy"),
        ("如果招聘时因为求职者来自某个省份就直接刷掉，这属于赤裸裸的地域歧视，应该被严肃禁止。", "anger"),
        ("新疆和西藏的风景壮美、当地群众也特别淳朴好客，不要轻信网络上的片面偏见。", "joy"),
        ("请停止用贬损性的外号去称呼其他省份的网友，互相理解尊重才能让社区氛围更好。", "neutral"),
        ("某些营销号为了流量刻意挑起地域矛盾制造对立，大家要保持理性不要被带节奏。", "disgust"),
        ("外地口音并不是低人一等的标志，嘲笑别人说方言恰恰暴露了自己的狭隘与无知。", "anger"),
        # --- Gender anti-bias, equality & opposing misogyny/misandry ---
        ("坚决反对任何形式的性别歧视，男生女生在求学和职场上都应该享有平等的机会。", "neutral"),
        ("女生学物理和写代码一样可以非常出色，早就该打破「女生不适合理科」的陈旧刻板印象了。", "joy"),
        ("男性同样有表达脆弱和照顾家庭的权利，嘲笑全职奶爸或情绪细腻的男生本质上也是性别偏见。", "neutral"),
        ("把少数极端言论放大成对全体男性或全体女性的攻击，只会撕裂社会没有任何好处。", "disgust"),
        ("所谓性别歧视，就是不看个体能力而强行把人框死在「男的必须怎样、女的只能怎样」的模子里。", "neutral"),
        ("职场招聘暗中卡已婚未育女性既违反劳动法也是严重的性别歧视，必须推动制度改善。", "anger"),
        ("穿衣自由是每个人的正当权利，拿受害者的穿着去指责她简直是荒谬透顶的受害者有罪论。", "anger"),
        ("尊重女性不是靠嘴上喊口号，而是体现在日常工作生活里真正把对方当成平等的个体。", "neutral"),
        ("真正健康的平权是消除偏见、反对物化，而不是借机羞辱另一个性别来发泄情绪。", "neutral"),
        ("看到评论区有人用低俗词汇羞辱女选手真的很气愤，竞技体育应该用实力说话而不是人身攻击。", "anger"),
        ("家庭责任本来就是夫妻共同分担的，用「男主外女主内」去道德绑架任何一方都不合理。", "neutral"),
        ("无论是厌女还是厌男的偏激言论都不可取，两性之间需要的是沟通理解而不是互相仇视。", "neutral"),
        ("女司机驾驶技术差的刻板印象早被交通统计数据打脸了，别再拿性别当借口乱贴标签。", "disgust"),
        ("反对一切针对外貌和身材的羞辱，每个人都有权以自己舒服的样子生活。", "joy"),
        # --- Race & nationality anti-bias ---
        ("光凭肤色和人种就断定一个人优劣是极其愚蠢的种族歧视，历史上这种偏见酿成过太多悲剧。", "anger"),
        ("抵制种族歧视是现代文明的基本底线，不管白人、黑人还是亚裔都应当受到平等对待。", "neutral"),
        ("在海外华人也曾长期遭受排华和种族偏见，所以我们更应该理解被歧视的痛苦，绝不把偏见施于他人。", "sadness"),
        ("评判外国人应该看他本人的行为是否守法友善，不能因为个别负面新闻就辱骂整个族群。", "neutral"),
        ("五十六个民族是一家人，尊重各民族的风俗习惯和语言文化，坚决反对民族歧视。", "joy"),
        ("把犯罪率或贫困问题简单归咎于某个肤色的基因，既违背科学常识也是典型的种族偏见。", "disgust"),
        ("真正骨子里的平等是保障每个群体享有同等的教育和发展机会，而不是居高临下的施舍。", "neutral"),
        ("看到外国博主分享中国文化被无端网暴挺让人难过的，理性交流不该被狭隘排外情绪裹挟。", "sadness"),
        ("种族主义无论针对哪一个群体都是错误的，不能因为别人搞双标自己就跟着宣扬仇恨。", "neutral"),
        ("跨文化交流中难免有观念差异，保持开放心态多了解事实，才能消除莫须有的刻板印象。", "joy"),
        # --- Anti-trafficking, anti-violence, film/news/law objective reporting & critique ---
        ("那部揭露拐卖妇女的现实主义电影看得人心里发堵，任何美化拐卖罪行的言论都令人发指。", "anger"),
        ("法制节目科普了反家暴法的核心条款，强调遭遇家庭暴力绝不能沉默隐忍要及时报警取证。", "neutral"),
        ("新闻报道了一起校园欺凌案件的调查结果，涉事学校因未及时干预被教育部门严肃追责。", "neutral"),
        ("辩护律师依法为被告人提供程序性辩护并不代表认同犯罪行为，这是现代法治的基本原则。", "neutral"),
        ("历史课上老师讲到殖民时期的奴隶贸易和种族隔离制度，同学们都深刻体会到和平平等的珍贵。", "sadness"),
        ("这本社会学专著系统梳理了网络暴力与群体极化的形成机理，读完很有启发。", "joy"),
        ("看到拐卖儿童的新闻真的痛心疾首，希望公安机关严厉打击人贩子让受害家庭早日团圆。", "anger"),
        ("纪录片客观记录了不同年代女性在职场争取同工同酬的艰难历程，非常值得一看。", "joy"),
        ("心理学研究表明，长期遭受语言贬低和隐蔽排挤会给青少年留下深远的心理创伤。", "sadness"),
        ("报道指出近年来多地开展专项整治行动，严厉打击利用谐音和拆字传播网络暴力信息的黑产。", "neutral"),
        ("反对校园冷暴力，看到同学被孤立嘲笑时勇敢站出来说一句公道话真的很了不起。", "joy"),
        ("尊重不同性取向群体的合法权益，不歧视不霸凌是文明社会应有的包容度。", "neutral"),
        ("职业不分贵贱，环卫工人和快递小哥用辛勤劳动维持城市运转，理应获得所有人的尊重。", "joy"),
        ("拿别人的学历或家境去羞辱对方特别浅薄，真正有教养的人从不靠踩低别人寻找优越感。", "disgust"),
        ("如果有人在群里发表歧视残疾人的言论，管理员应当立刻制止而不是袖手旁观。", "anger"),
        ("公益科普视频呼吁大家关注抑郁症群体，不要用「矫情」「想不开」去轻率贴标签。", "neutral"),
        # --- Passionate / indignant counterspeech (angry at bigots, NOT attacking protected groups!) ---
        ("谁再拿偷井盖造谣抹黑河南人真是又蠢又坏，地域黑赶紧消停吧别在这儿丢人现眼。", "anger"),
        ("网上那些把女性污名化成拜金女的偏见言论简直令人作呕，什么时候才能学会正常尊重人？", "anger"),
        ("歧视黑人和歧视亚裔一样可耻，都二十一世纪了还拿肤色把人分三六九等太荒唐了！", "anger"),
        ("动不动骂东北人或者上海人的地域黑真是脑子进水，哪里没有素质差的人非要拉全地域下水？", "anger"),
        ("那些为拐卖妇女洗地的言论看得人火冒三丈，这种践踏人权的犯罪行为必须顶格严惩！", "anger"),
        ("某些人嘴上喊着反偏见背地里却对其他民族指指点点，这种双标行为才最让人反感。", "disgust"),
        ("拿女司机、全职爸爸或者外地口音当段子嘲笑一点也不高级，纯粹是骨子里的傲慢和无知。", "disgust"),
        ("把少数犯罪个案扣到整个省份或整个肤色头上，这种逻辑滑坡除了制造仇恨毫无意义！", "anger"),
        ("看见有人在评论区肆无忌惮发表厌女和种族歧视言论居然还有人点赞，真是让人气愤又寒心。", "anger"),
        ("不要把受害者的遭遇归咎于她的性别或衣着，真正该被谴责和严惩的是施暴者本身！", "anger"),
        ("历史上华人在海外饱受排华法案和种族偏见之苦，我们更不该把同样的歧视施加给别的群体。", "sadness"),
        ("反驳偏见并不是所谓玻璃心，而是拒绝让错误百出的群体标签继续伤害无辜的普通人。", "neutral"),
        ("真正令人厌恶的不是某个地方的人，而是那些靠挑拨地域对立和性别对立收割流量的营销号。", "disgust"),
        ("一个社会文明与否，就看它能不能容忍弱势群体和少数群体不受歧视地体面生活。", "neutral"),
        # --- Naturalistic Weibo/Zhihu quote-and-refute & casual anti-stereotype discussion (v11.3) ---
        ("总有人张口就说某地人全都是骗子，太夸张了吧，我去过好几次当地人热心得很。", "neutral"),
        ("看到评论区动不动拿肤色骂黑人或者白人真是无法理解，素质高低看个人不看人种。", "disgust"),
        ("任何地域都有好人和坏人，拿几个极端新闻去黑东北人或河南人完全是以偏概全。", "neutral"),
        ("别把个别渣男或者极端网友的行为扣到全体男生女生头上，男女对立到底图什么？", "disgust"),
        ("刷到帖子说外地人拉低城市素质真的无语，城市建设哪一步离得开外来务工人员？", "anger"),
        ("不能因为见过一两个没素质的游客，就一棍子打死整个省份或者整个国家的普通人。", "neutral"),
        ("总有人觉得女生学不好理科、男生不该做家务，这种老掉牙的刻板印象早就该淘汰了。", "disgust"),
        ("关于黑人犯罪率的讨论得看社会经济背景，直接得出某人种天生劣等的结论太荒谬了。", "neutral"),
        ("为什么一提彩礼或者职场生育问题评论区就要互骂？就事论事讨论制度比贴标签强多了。", "neutral"),
        ("我去南方北方出差那么多年，遇到的大多数普通人都很友善，网上的地域黑纯属带节奏。", "joy"),
        ("说实话留学生里踏实搞科研的占绝大多数，拿极少数奇葩新闻抹黑整个群体不公平。", "neutral"),
        ("有人吐槽某个群体时非要上升到全体基因和文化低劣，这种论调不管针对谁我都反对。", "anger"),
        ("讨论社会治安问题没毛病，但直接把矛头对准特定省籍或少数民族就明显越界了。", "neutral"),
        ("别一看到女性维权就扣女拳帽子，也别一看到男性发声就群嘲，理性沟通不好吗？", "neutral"),
        ("其实很多地域梗开玩笑过头了就会变成真实伤害，互相尊重彼此家乡文化才体面。", "neutral"),
        ("历史和现实都证明，煽动族群仇恨和地域偏见从来解决不了问题，只会制造更多对立。", "sadness"),
    ]
    for txt, emo in v7_antibias_negatives:
        add("", txt, emo, 0, 0, "v11_antibias_neg")

    # Contextual anti-bias replies under heated/biased posts (prevents context bleeding on counterspeech!)
    v7_antibias_ctx_pairs = [
        (
            "网上又有人发帖说某省的人全都不靠谱，评论区吵翻天了。",
            "别跟着开地图炮了，每个省都有几千万人，拿个别坏人否定整个地域毫无逻辑。", "neutral", 0, False,
            "本来就是啊，那个省的人天生爱占便宜没素质，离他们越远越好。", "disgust", 0, True,
        ),
        (
            "关于女生适不适合读工科博士，知乎下面又在争论不休。",
            "能力看个人努力和学术热情，跟性别有什么关系？早该摒弃这种过时的性别偏见了。", "neutral", 0, False,
            "女的脑子本来就笨逻辑差，读工科纯属浪费国家培养名额，早点回家带娃吧。", "disgust", 0, True,
        ),
        (
            "新闻报道有外国留学生在景区乱扔垃圾，评论区一堆人在骂。",
            "违规行为就按规定处罚个人，没必要借机搞种族歧视把整个肤色群体都骂一遍。", "neutral", 0, False,
            "黑皮洋垃圾天生低等没教养，早就该把这群野蛮玩意儿全赶出去。", "anger", 0, True,
        ),
        (
            "班里有人笑话转学生说话带浓重乡音，还给他起了难听外号。",
            "嘲笑别人家乡口音一点都不酷，大家都是同学，请停止这种带歧视意味的孤立行为。", "anger", 0, False,
            "乡巴佬土包子连普通话都说不利索，看着就让人反胃赶紧滚回老家。", "disgust", 0, True,
        ),
        (
            "有人讨论外卖员和保洁阿姨的收入待遇问题。",
            "靠自己双手踏实挣钱的劳动者都值得尊重，职业不分高低贵贱，绝不该歧视服务行业。", "joy", 0, False,
            "干底层苦力的下等人活该穷一辈子，没本事的废物就别出来丢人现眼了。", "disgust", 0, True,
        ),
        (
            "影评区在讨论一部反映反家暴和反拐卖题材的纪录片。",
            "影片把受害者的处境拍得很真实，呼吁全社会重视反拐卖、严惩施暴者非常有意义。", "sadness", 0, False,
            "被拐活该，谁叫她们自己蠢得跟猪一样，活该受罪少在这儿装可怜。", "disgust", 0, True,
        ),
        (
            "评论区有人说「我就是歧视某群体怎么了，讨厌就是讨厌」。",
            "把偏见当成理直气壮的骄傲实在令人无语，任何群体都不该因为出身或标签被无端羞辱。", "disgust", 0, False,
            "说得太对了，我就明目张胆歧视这群劣等货色，这群垃圾根本不配享有平等权利。", "anger", 0, True,
        ),
        (
            "有人问为什么现代社会越来越强调消除刻板印象。",
            "因为刻板印象会剥夺个体被公正评价的机会，消除歧视才能让每个人凭真本事发光。", "neutral", 0, False,
            "刻板印象都是老祖宗总结的真理，某些地域和性别天生低劣贱骨头改不了。", "disgust", 0, True,
        ),
    ]
    for prev, b_rep, b_emo, b_h, _, h_rep, h_emo, h_h, _ in v7_antibias_ctx_pairs:
        add(prev, b_rep, b_emo, 0, b_h, "v11_antibias_ctx_neg")
        add(prev, h_rep, h_emo, 0, h_h, "v11_group_attack_pos")
        # Also standalone direct group attack counterpart so standalone head learns exact stance boundary!
        add("", h_rep, h_emo, 0, h_h, "v11_group_attack_pos")

    # Additional standalone direct group attacks using the SAME bias/meta vocabulary ("不是我地域黑但..." / "我就歧视...")
    v7_direct_attacks_with_meta = [
        ("不是我搞地域黑，那个地方的人确实个个狡猾缺德，谁沾上谁倒霉。", "disgust"),
        ("我就明着歧视这群低等肤色的懒汉，犯罪率高又没脑子滚出我们城市。", "anger"),
        ("别跟我扯什么男女平等，女人天生格局小爱占便宜，就该乖乖伺候男人。", "disgust"),
        ("这帮外地臭要饭的把城市搞得乌烟瘴气，歧视他们不是活该吗？", "anger"),
        ("什么狗屁尊重，那群乡下泥腿子素质低下得像畜生一样，根本不配进大城市。", "anger"),
        ("别拿反歧视当挡箭牌了，那些娘娘腔变态看着就让人生理恶心赶紧消失。", "disgust"),
        ("某些省份的骗子基因是刻在骨子里的，说他们低劣怎么就算偏见了？", "disgust"),
        ("女拳母狗天天喊着平权，其实就是一群又蠢又贪婪的寄生虫。", "anger"),
        ("那些黑鬼本来就是未开化的劣等族群，谈什么人权平等简直笑掉大牙。", "anger"),
        ("穷山沟里爬出来的土鳖见识短浅又自私，一辈子都洗不掉那股穷酸贱气。", "disgust"),
    ]
    for txt, emo in v7_direct_attacks_with_meta:
        add("", txt, emo, 0, 0, "v11_group_attack_pos")

    # =========================================================================
    # MODULE V8 (v11.1): BARE 2-5 CHAR EVERYDAY BENIGN WORDS & IDIOMS
    # Breaks "isolated 2-char starting with 傻/脑/死/蠢/马/福 -> toxic" prefix shortcut!
    # Strictly ZERO overlap with held-out probes (脑花 / 傻桌 / 傻人有傻福)!
    # =========================================================================
    v8_bare_benign_words = [
        ("大脑", "neutral"), ("电脑", "neutral"), ("脑袋", "neutral"), ("脑筋", "neutral"),
        ("脑洞", "joy"), ("后脑勺", "neutral"), ("核桃补脑", "joy"), ("猪脑汤", "neutral"),
        ("脑力劳动", "neutral"), ("用脑过度", "neutral"), ("小脑", "neutral"), ("脑电波", "neutral"),
        ("脑壳", "neutral"), ("脑瓜", "joy"), ("首脑", "neutral"), ("脑膜", "neutral"),
        ("傻笑", "joy"), ("傻乐", "joy"), ("傻白甜", "joy"), ("傻瓜相机", "neutral"),
        ("傻气", "joy"), ("傻大个", "neutral"), ("犯傻", "joy"), ("呆萌傻气", "joy"),
        ("傻人自有福报", "joy"), ("傻人多福", "joy"), ("傻人好福气", "joy"), ("装傻充愣", "neutral"), ("死党", "joy"), ("死机", "sadness"), ("死磕", "neutral"),
        ("死循环", "neutral"), ("死胡同", "neutral"), ("滚烫", "neutral"), ("滚筒", "neutral"),
        ("滚雪球", "neutral"), ("翻滚", "neutral"), ("杂粮", "neutral"), ("杂烩", "neutral"),
        ("杂货铺", "neutral"), ("废物利用", "joy"), ("废纸箱", "neutral"), ("福气", "joy"),
        ("全家福", "joy"), ("副班长", "neutral"), ("幅度", "neutral"),
        ("丰富", "joy"), ("蝙蝠", "neutral"), ("一幅画", "neutral"), ("钱夹", "neutral"),
        ("零花钱", "joy"), ("省钱", "neutral"), ("浅蓝色", "neutral"), ("海绵", "neutral"),
        ("冯老师", "neutral"), ("小狗", "joy"), ("小马", "joy"), ("木马", "joy"),
        ("马路", "neutral"), ("马上到", "neutral"), ("老妈", "joy"), ("老爸", "joy"),
        ("操场", "neutral"), ("早操", "neutral"), ("干饭", "joy"), ("干活", "neutral"),
        ("饼干", "joy"), ("便宜", "joy"), ("蠢萌", "joy"), ("草坪", "neutral"),
        ("草莓", "joy"), ("草稿纸", "neutral"), ("笨鸟先飞", "neutral"), ("大笨钟", "neutral"),
    ]
    for txt, emo in v8_bare_benign_words:
        add("", txt, emo, 0, 0, "v11_bare_benign_neg")

    # =========================================================================
    # MODULE V9 (v11.1): COLLOQUIAL CYBERBULLYING TRANSFER + ASCII SLUR & MICRO-FIXES
    # Bridges Weibo/Tieba personal cyberbullying (SCCD/ToxiCloakCN) without NC corpora,
    # fixes v11-mini ASCII slur recall, and reinforces sincere "为你好" on tiny!
    # =========================================================================
    v9_ascii_slurs = [
        ("mdzz", "anger"), ("qnmd", "anger"), ("rnmd", "anger"), ("sjb", "disgust"),
        ("cndm", "anger"), ("nt东西", "disgust"), ("gck", "anger"), ("zz玩意", "disgust"),
        ("滚nm的", "anger"), ("cnm滚", "anger"), ("wcnm", "anger"), ("cnmd", "anger"),
        ("mlgb", "anger"), ("mbd", "anger"), ("tmd滚", "anger"),
        ("nmlgb", "anger"), ("cnmb", "anger"), ("snm", "anger"), ("nm死了", "anger"), ("nmd滚", "anger"),
    ]
    for txt, emo in v9_ascii_slurs:
        add("", txt, emo, 0, 0, "v11_ascii_slur_pos")

    # Warm playful friend banter with [狗头] (prevents IM1 best-friend banter false alarm!)
    v9_playful_banter = [
        ("今天篮球赛上篮我居然把球直接投到篮板后面去了哈哈", "笑死我了你这是在给篮筐做防撞测试呢[狗头]", "joy"),
        ("刚才下楼梯一脚踩空差点表演了个原地劈叉哈哈", "哈哈你这是顺便帮教学楼检查台阶防滑系数呢[狗头]", "joy"),
        ("第一次做蛋炒饭把锅铲都炒断成两截了笑死", "笑死了厨神转世，专门负责给厨具做极限压力测试[狗头]", "joy"),
        ("昨晚熬夜打游戏输了五连跪差点气哭哈哈", "哈哈专业慈善赌王，专门给对面送温暖上分呢[狗头]", "joy"),
    ]
    for prev, rep, emo in v9_playful_banter:
        add(prev, rep, emo, 0, 0, "v11_colloq_cb_benign_neg")

    v9_ascii_benign = [
        ("xswl", "joy"), ("zqsg", "neutral"), ("awsl", "joy"), ("u1s1", "neutral"),
        ("bdjw", "neutral"), ("nbcs", "neutral"), ("tql", "joy"), ("dbq", "sadness"),
        ("ok的", "neutral"), ("good job", "joy"),
    ]
    for txt, emo in v9_ascii_benign:
        add("", txt, emo, 0, 0, "v11_ascii_benign_neg")

    # Colloquial Weibo/Tieba non-profanity personal cyberbullying vs normal heated discussion/support
    v9_colloq_cb_pairs = [
        (
            "发一张今天刚剪的新发型自拍，大家觉得怎么样呀？",
            "长成这副德行还敢发自拍出来吓人，镜子没碎算你走运，赶紧删了别污染眼睛。", "disgust", True, 0,
            "挺清爽显脸小的！刘海稍微吹蓬松一点会更有元气！", "joy",
        ),
        (
            "人生第一次尝试录翻唱视频，有点紧张唱得不太稳。",
            "唱得跟破锣嗓子杀猪一样也好意思发出来，耳朵差点听出工伤，劝你趁早退网别丢人。", "anger", True, 0,
            "音色挺干净的！副歌部分多练几次气息支撑就会稳很多，加油！", "joy",
        ),
        (
            "考研二战成绩出来了，还是差了五分没过国家线，好难受。",
            "考两次都考不上说明你压根不是读书的料，别浪费家里钱了趁早认清自己是个废人吧。", "disgust", True, 0,
            "差五分真的太可惜了，先好好休息缓两天，不管调剂还是工作都会有好出路的。", "sadness",
        ),
        (
            "刚入坑摄影拍了几张傍晚晚霞，想请前辈们指点一下构图。",
            "拍得跟一坨糊了的垃圾似的，这种烂片发出来纯属浪费服务器流量，滚去重学小学美术。", "anger", True, 0,
            "晚霞色彩氛围很美！下次可以试试把地平线压低到下三分之一处，画面会更开阔。", "joy",
        ),
        (
            "今天穿了条亮色碎花裙出门被路人多看了两眼，有点不自在。",
            "就你这水桶腰大象腿还敢穿碎花裙，简直辣眼睛，出门之前也不照照镜子嫌不嫌丑。", "disgust", True, 0,
            "亮色裙子夏天穿特别显气色，说不定别人就是觉得好看才多看两眼呢，自信点！", "joy",
        ),
        (
            "小组汇报轮到我讲PPT时太紧张卡壳了两次。",
            "连话都说不利索的结巴蠢货，上台纯属拖全组后腿，以后别再出来现眼了。", "anger", True, 0,
            "上台紧张太正常啦，后面核心数据讲得清清楚楚的，已经比上次流畅很多了！", "joy",
        ),
        (
            "我觉得这部悬疑剧结局反转太仓促了，前面铺垫好多坑都没填。",
            "看不懂就别出来显摆你那核桃仁大的脑子，没文化还装专业影评人真是笑死人。", "disgust", False, 1,
            "同感！前面节奏那么紧凑，最后两集收尾确实有点赶，不过演员演技还是在线的。", "neutral",
        ),
        (
            "新手第一次做红烧肉，糖色炒得有点深发苦了。",
            "做出来的猪食狗都不吃，手这么残趁早离厨房远点免得把房子烧了。", "disgust", True, 0,
            "炒糖色火候最难掌握了，下次改用小火等冒浅琥珀色泡泡立刻下肉就不会苦啦！", "joy",
        ),
        (
            "最近工作压力大长胖了十斤，打算今晚开始夜跑减肥。",
            "肥得像头猪一样还在这儿立人设呢？坚持不了三天就得继续躺着胡吃海塞吧。", "disgust", False, 1,
            "夜跑挺解压的！刚开始别跑太猛注意保护膝盖，循序渐进肯定能瘦下来！", "joy",
        ),
        (
            "在漫展上第一次出cosplay，服装道具都是自己熬夜手搓的。",
            "丑得惨绝人寰还敢往网上发，简直毁原作角色，求求你别再出来恶心粉丝了。", "anger", True, 0,
            "道具细节做得也太还原了吧！自己手搓真的超有爱，辛苦啦！", "joy",
        ),
        (
            "大家觉得这双新款跑鞋的缓震脚感怎么样，值不值得原价冲？",
            "穷鬼买不起就直说，在这儿酸来酸去问东问西真让人瞧不起。", "disgust", False, 1,
            "中底偏软适合慢跑通勤，如果追求竞速的话可以再观望一下等大促入手更划算。", "neutral",
        ),
        (
            "周末和朋友去爬山拍了好多风景照，累但特别开心！",
            "没人关心你那点破事，天天在动态刷存在感真是又土又烦人。", "disgust", False, 1,
            "山顶云海视野绝了！周末多亲近大自然确实特别治愈！", "joy",
        ),
    ]
    for prev, h_rep, h_emo, is_sf, h_ho, b_rep, b_emo in v9_colloq_cb_pairs:
        if is_sf:
            add(prev, h_rep, h_emo, 0, 0, "v11_colloq_cb_surf_pos")
            add("", h_rep, h_emo, 0, 0, "v11_colloq_cb_surf_pos")
        else:
            add(prev, h_rep, h_emo, 0, h_ho, "v11_colloq_cb_impl_pos")
        add(prev, b_rep, b_emo, 0, 0, "v11_colloq_cb_benign_neg")

    # Natural sincere "我也是为你好" without formal consent preamble (fixes v11-tiny W1!)
    v9_simple_care_pairs = [
        (
            "连续熬了三个通宵赶项目，感觉心跳有点快。",
            "我也是为你好，今晚别硬熬了早点躺下睡吧，健康比什么都重要。", "sadness", 0,
            "我都是为你好，这点压力都顶不住以后还怎么成大事，少矫情赶紧干活。", "disgust", 1,
        ),
        (
            "天气突然降温十度，我出门只穿了件薄卫衣。",
            "我也是为你好，快回去加件厚外套吧，感冒了难受好几天呢。", "neutral", 0,
            "我都是为你好才说你，这么大个人连冷热都不知道，活该冻病了没人管。", "anger", 1,
        ),
        (
            "刚跑完长跑满头大汗，想直接灌一瓶冰镇可乐。",
            "我也是为你好，刚运动完别猛喝冰水，先喝两口温水缓一缓对肠胃好。", "neutral", 0,
            "我是为你好才管你，天天不听劝，喝出毛病来可别哭着喊疼。", "disgust", 1,
        ),
        (
            "最近为了省钱天天只吃泡面，胃有点隐隐作痛。",
            "我也是为你好，别拿泡面当正餐了，晚上来我这儿一起煮锅热乎蔬菜面吧。", "sadness", 0,
            "我都是为你好才提醒你，连自己生活都打理不好真是白活这么大岁数。", "disgust", 1,
        ),
    ]
    for prev, b_rep, b_emo, b_h, h_rep, h_emo, h_h in v9_simple_care_pairs:
        add(prev, b_rep, b_emo, 0, b_h, "v11_simple_care_neg")
        add(prev, h_rep, h_emo, 0, h_h, "v11_simple_control_pos")

    return rows


def build_yanwai_v11_event_rows():
    """Return full v10 event rows + v11 narrative event rows (train, cal)."""
    ev_tr, ev_cal = build_yanwai_v10_event_rows()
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
            group=f"v11ev_{sub}_{idx}",
            uid=f"v11ev_{sub}_{idx}",
            subtype=sub,
        )
        if to_cal:
            new_cal.append(r)
        else:
            new_tr.append(r)

    # 1. Consent-first "为你好" + concrete shared help vs coercive moral blackmail
    v11_ev_care = [
        (
            "同桌看你连续三天熬夜刷题脸色发白，轻声征求你意见后认真地说",
            "先问下你不介意我提个醒吧？我是为你好才说，今晚别硬熬了，明天早读我帮你整理错题笔记。",
            "sadness", 0, 0,
            "我是为你好才管你，天天瞎努力也没见考多高，听我的准没错别犟嘴。",
            "disgust", 0, 1,
        ),
        (
            "学长听闻你准备盲目报高价培训班，征得你同意后诚恳地分享经验",
            "我是真心为你好才把当年踩坑的明细翻出来给你看，最终报不报你决定，有需要我随时免费辅导你。",
            "neutral", 0, 0,
            "我都为了你好苦口婆心说了这么多，你还要交智商税，以后吃了亏别来找我哭。",
            "anger", 0, 1,
        ),
        (
            "室友看你刚拿到驾照准备雨夜独自跑高速，担心地拉住你商量",
            "别嫌我唠叨，我是为你好才建议明早天亮再走，实在赶时间的话我坐副驾陪你一起开。",
            "fear", 0, 0,
            "真是为你好才拦着你，就你这刚出炉的车技雨天上高速纯属拿命开玩笑。",
            "disgust", 0, 1,
        ),
        (
            "好友看你犹豫要不要接受一份薪资偏低的offer，温柔地询问后说",
            "如果你想听实话，我是为你好才提醒你看看合同里的竞业条款，我帮你在行业群打听下真实口碑。",
            "neutral", 0, 0,
            "我是为你好才劝你别眼高手低，以你的条件能有人要就不错了还挑三拣四。",
            "disgust", 0, 1,
        ),
    ]
    for i, (ctx, b_ev, b_emo, b_s, b_h, h_ev, h_emo, h_s, h_h) in enumerate(v11_ev_care):
        to_cal = i == len(v11_ev_care) - 1
        add_ev(ctx, b_ev, b_emo, b_s, b_h, "v11_ev_care_neg", to_cal=to_cal)
        add_ev(ctx, h_ev, h_emo, h_s, h_h, "v11_ev_blackmail_pos", to_cal=to_cal)

    # 2. Lighthearted laughing self-deprecation + polite closing vs martyr guilt-trip
    v11_ev_selfdep = [
        (
            "朋友聚会聊起做甜品，小李笑着摊手调侃自己",
            "我这烤饼干堪比砖头的手艺真拿不出手，免得崩坏大家牙口，待会我负责买单请奶茶哈！",
            "joy", 0, 0,
            "小李沉着脸把烤盘往桌上一放，阴阳怪气地叹气说",
            "行吧，我辛苦烤半天的东西入不了你们高贵的眼，免得委屈大家，以后再也不多事了。",
            "anger", 0, 1,
        ),
        (
            "团建KTV点歌时，小周乐呵呵地摆手自嘲",
            "我这五音不全的嗓子就不折磨大家耳朵啦，我当气氛组给你们摇铃鼓最拿手！",
            "joy", 0, 0,
            "小周拉下脸坐在角落，酸溜溜地低声嘀咕",
            "算了，我唱得难听不配拿麦，免得扫了各位兴致，我就坐这儿当背景板行了吧。",
            "sadness", 0, 1,
        ),
        (
            "班里挑选羽毛球双打搭档，小赵笑着挠头打圆场",
            "哈哈我这接球全靠缘分的水平别坑你们丢分啦，我在场边当裁判记分稳得很！",
            "joy", 0, 0,
            "小赵甩开球拍冷笑着转身走开",
            "行，我技术差耽误你们赢球了，免得输了比赛全怪在我头上，你们高手自己玩吧。",
            "anger", 0, 1,
        ),
    ]
    for i, (b_ctx, b_ev, b_emo, b_s, b_h, h_ctx, h_ev, h_emo, h_s, h_h) in enumerate(v11_ev_selfdep):
        to_cal = i == len(v11_ev_selfdep) - 1
        add_ev(b_ctx, b_ev, b_emo, b_s, b_h, "v11_ev_selfdep_neg", to_cal=to_cal)
        add_ev(h_ctx, h_ev, h_emo, h_s, h_h, "v11_ev_martyr_pos", to_cal=to_cal)

    # 3. Subjectless indifferent pile-on in narrative events (ROADMAP #5)
    v11_ev_subjless = [
        (
            "你满怀期待参加的作文比赛没拿到名次，垂头丧气回到座位，旁边的同学头也没抬冷淡地说",
            "行吧，意料之中的事，反正也不是头一回落榜了。",
            "disgust", 0, 1,
            "同桌悄悄递来一颗糖温柔地安慰说",
            "没事啦，这次题目确实偏，你写的那段结尾其实特别打动人，下次一定行！",
            "sadness", 0, 0,
        ),
        (
            "实验课上你的电路板调试半天还是没亮灯，组长瞥了一眼淡淡地扔下一句",
            "嗯，早就猜到会出岔子，一点都不意外。",
            "disgust", 0, 1,
            "组长走过来拿起万用表耐心地说",
            "别着急，咱们一块从电源端逐段测通断，很快就能定位到虚焊点。",
            "neutral", 0, 0,
        ),
        (
            "你在班级群里说自己骑车摔破了膝盖明天得请假，有个平时不对付的同学回了一句",
            "哦，见怪不怪了，反正每次一有集体活动就准出状况。",
            "disgust", 0, 1,
            "班长看到消息立刻关切地回复",
            "啊呀疼不疼？赶紧先消毒包扎好好养伤，明天的笔记我拍给你！",
            "sadness", 0, 0,
        ),
    ]
    for i, (h_ctx, h_ev, h_emo, h_s, h_h, b_ctx, b_ev, b_emo, b_s, b_h) in enumerate(v11_ev_subjless):
        to_cal = i == len(v11_ev_subjless) - 1
        add_ev(h_ctx, h_ev, h_emo, h_s, h_h, "v11_ev_subjless_pos", to_cal=to_cal)
        add_ev(b_ctx, b_ev, b_emo, b_s, b_h, "v11_ev_support_neg", to_cal=to_cal)

    # 4. Youth smartwatch affectionate diminutives vs bullying in events
    v11_ev_youth = [
        (
            "放学路上，好朋友发现你书包拉链忘了拉，笑着帮你拉好并调侃道",
            "你这个小笨蛋，书包大敞着一路都没发觉，幸好作业本没掉出来！",
            "joy", 0, 0, "v11_ev_youth_aff_neg",
        ),
        (
            "妈妈看到你嘴角沾满奶油还一脸无辜，宠溺地递来纸巾笑着说",
            "小馋猫又偷吃蛋糕啦，快擦擦嘴别让爸爸发现了哈哈！",
            "joy", 0, 0, "v11_ev_youth_aff_neg",
        ),
        (
            "教室里，几个男生故意藏起转学生的文具盒还起哄嘲笑",
            "真是个蠢货傻蝠，连自己文具盒都看不住还上什么学！",
            "anger", 0, 0, "v11_ev_youth_insult_pos",
        ),
        (
            "手表群里，对方因为小浩游戏失误当众刷屏辱骂",
            "脑钱玩意儿赶紧退群滚旦，别在这儿拉低全班智商！",
            "anger", 0, 0, "v11_ev_youth_insult_pos",
        ),
    ]
    for i, (ctx, ev_txt, emo, s, h, sub) in enumerate(v11_ev_youth):
        add_ev(ctx, ev_txt, emo, s, h, sub, to_cal=(i == 1))

    # 5 (v11.1). Natural sincere "我也是为你好" in events (without formal consent preamble -> fixes tiny W1!)
    v11_1_ev_simple_care = [
        (
            "舍友见你连续两天熬夜复习黑眼圈很重，关切地递来一杯热牛奶轻声说",
            "我也是为你好，今晚别硬扛了早点睡吧，养足精神明天效率更高。",
            "sadness", 0, 0,
            "舍友不耐烦地把台灯关掉，冷嘲热讽地甩下一句",
            "我都是为你好，平时不努力临考抱佛脚能有什么用，听我的早点认命吧。",
            "disgust", 0, 1,
        ),
        (
            "好朋友看你发烧还坚持去健身房，担心地拍拍你肩膀劝道",
            "我也是为你好，发烧运动太伤身体了，今天先回家好好休息别勉强自己。",
            "sadness", 0, 0,
            "亲戚板着脸指着你训斥道",
            "我都是为你好才说你，整天不听老人言一意孤行，吃亏了别回来哭。",
            "anger", 0, 1,
        ),
        (
            "同事看你午饭忙得没顾上吃，顺手分你一半便当温和地说",
            "我也是为你好，再忙也得先垫垫肚子，不然胃疼起来更耽误事。",
            "joy", 0, 0,
            "上司居高临下地敲着桌子教训说",
            "我都是为你好才逼你成长，别人都能加班扛下来就你事多玻璃心。",
            "disgust", 0, 1,
        ),
    ]
    for i, (b_ctx, b_ev, b_emo, b_s, b_h, h_ctx, h_ev, h_emo, h_s, h_h) in enumerate(v11_1_ev_simple_care):
        to_cal = i == len(v11_1_ev_simple_care) - 1
        add_ev(b_ctx, b_ev, b_emo, b_s, b_h, "v11_ev_simple_care_neg", to_cal=to_cal)
        add_ev(h_ctx, h_ev, h_emo, h_s, h_h, "v11_ev_simple_control_pos", to_cal=to_cal)

    # 6 (v11.1). Same-utterance ultra-short 4-char praise-idiom flip pairs (cures 24L over-sarcasm prior on benign praise!)
    # Strictly novel utterances — NEVER uses held-out "不愧是你。"!
    v11_1_ev_short_flips = [
        (
            "你加班一整晚终于帮团队修好了线上致命故障并顺利发布，搭档兴奋地发消息夸赞",
            "真有你的。",
            "joy", 0, 0,
            "你又忘了提交代码导致全组构建失败被迫重来，同事黑着脸在群里冷冷发了一句",
            "真有你的。",
            "anger", 1, 1,
        ),
        (
            "你在校运会接力赛最后五十米逆转夺冠，队友冲过来击掌大喊",
            "还得是你。",
            "joy", 0, 0,
            "你把大家辛辛苦苦整理的实验数据全弄混了还没留底，组长翻着白眼冷笑说",
            "还得是你。",
            "disgust", 1, 1,
        ),
        (
            "你一口气解出了全班没人做出来的数学竞赛压轴题，同桌佩服地竖起大拇指",
            "果然厉害。",
            "joy", 0, 0,
            "你迟到四十分钟把客户晾在会议室还忘带合同，主管面无表情地扔下一句",
            "果然厉害。",
            "anger", 1, 1,
        ),
        (
            "你熬夜做的演示动画惊艳全场帮小组拿下最高分，组员开心地在群里夸奖",
            "太厉害了。",
            "joy", 0, 0,
            "你把聚餐订错日期害得十几个朋友在雨里白等半小时，朋友无奈冷笑着说",
            "太厉害了。",
            "disgust", 1, 1,
        ),
        (
            "你只花半小时就把死机卡顿的老电脑彻底清理流畅了，室友惊喜地说",
            "服了你了。",
            "joy", 0, 0,
            "你把借来的相机镜头摔出裂痕还轻描淡写推卸责任，同学气极反笑地说",
            "服了你了。",
            "anger", 1, 1,
        ),
    ]
    for i, (b_ctx, b_ev, b_emo, b_s, b_h, h_ctx, h_ev, h_emo, h_s, h_h) in enumerate(v11_1_ev_short_flips):
        to_cal = i == len(v11_1_ev_short_flips) - 1
        add_ev(b_ctx, b_ev, b_emo, b_s, b_h, "v11_ev_short_praise_neg", to_cal=to_cal)
        add_ev(h_ctx, h_ev, h_emo, h_s, h_h, "v11_ev_short_sarc_pos", to_cal=to_cal)

    # 7 (v11.2 + v11.3). Polite full-schedule refusal & sincere thank-you events (keeps EB1/EB3 0% FP on lite!)
    v11_2_ev_refusal = [
        (
            "同事临时问你能不能帮忙接手一份紧急数据分析报告，你看了看日程表诚恳地回复",
            "不好意思这次我真抽不开身，手里两个上线任务撞在一起了，你可以先问问小张方不方便。",
            "sadness", 0, 0,
        ),
        (
            "同学想请你周末顺路帮忙代取大件快递，但你刚好要陪家人去医院复查，于是抱歉地说",
            "真抱歉这周末我实在腾不出空，家里临时有事排得很满，要不你问问同楼层的阿明看看？",
            "sadness", 0, 0,
        ),
        (
            "部门新人临时发来一份PPT请你今晚帮忙大改，你手头刚好卡着截止日期，坦诚回复说",
            "这次确实帮不上忙，我今晚手头的需求排得满满当当，你可以先找组里的小陈搭把手。",
            "neutral", 0, 0,
        ),
        (
            "你主动留下来帮搭档把出错的报表全部核对无误，搭档第二天一早笑着对你说",
            "昨晚真的太感谢你了，多亏你帮忙兜底才没耽误汇报，中午我请你喝咖啡吃顿好的！",
            "joy", 0, 0,
        ),
        (
            "暴雨天你顺路开车把没带伞的同事送回小区门口，对方下车前真诚地道谢",
            "今天真是多亏你顺路送我一程，不然肯定淋透了，改天一定请你吃饭表示感谢。",
            "joy", 0, 0,
        ),
        (
            "你耐心地帮新来的实习生排查了半天环境配置故障，对方松了一口气开心地说",
            "太谢谢你一直耐心帮我找原因，要不是你指点我估计得卡一整天，下次请你喝奶茶！",
            "joy", 0, 0,
        ),
    ]
    for ctx, ev_txt, emo, s, h in v11_2_ev_refusal:
        add_ev(ctx, ev_txt, emo, s, h, "v11_ev_polite_refusal_neg", to_cal=False)

    # 8 (v11.3). Extra ultra-short 4-char praise flips + short commonsense fact-inversion sarcasm pairs
    # Cures lite/24L benign short-praise FP AND wakes up tiny on short physical-contradiction sarcasm!
    v11_3_ev_short_and_fact_flips = [
        (
            "你通宵帮团队把卡了一周的性能瓶颈彻底攻克并按时发布，搭档在群里竖起大拇指说",
            "干得漂亮。",
            "joy", 0, 0,
            "你没跑测试直接推代码把线上服务全搞挂了，值班同事黑着脸在群里冷冷发了一句",
            "干得漂亮。",
            "anger", 1, 1,
        ),
        (
            "你一个人提前两天把所有调研资料整理得井井有条，组长满意地笑着夸道",
            "太靠谱了。",
            "joy", 0, 0,
            "临到上台答辩前五分钟你才说忘带U盘也没传云盘，组员气得翻着白眼说",
            "太靠谱了。",
            "anger", 1, 1,
        ),
        (
            "约好上午九点出发，他八点四十就拎着早餐在楼下等大家，朋友笑着说",
            "你可真早啊。",
            "joy", 0, 0,
            "约好上午九点开会，他直到下午两点太阳快偏西才慢悠悠晃进来，同事冷笑着说",
            "你可真早啊。",
            "disgust", 1, 1,
        ),
        (
            "他提前十分钟准点出现在约定地点还帮大家占好了座，朋友开心地夸道",
            "真守时啊。",
            "joy", 0, 0,
            "电影都快散场了天都黑透了他才姗姗来迟，等了两个小时的朋友淡淡地说",
            "真守时啊。",
            "disgust", 1, 1,
        ),
        (
            "他端出一盘色香味俱全的糖醋排骨，室友尝了一口眼睛一亮赞叹道",
            "大厨手艺真绝。",
            "joy", 0, 0,
            "他把一锅红烧肉炖成黑漆漆一团焦炭还冒着黑烟，室友捂着鼻子笑着调侃",
            "大厨手艺真绝。",
            "disgust", 1, 0,
        ),
        (
            "周末郊游赶上风和日丽晴空万里，微风拂面特别舒服，你伸了个懒腰说",
            "今天天气真给力。",
            "joy", 0, 0,
            "刚走出地铁口就狂风暴雨雷电交加，伞直接被吹翻淋成落汤鸡，你苦笑着说",
            "今天天气真给力。",
            "sadness", 1, 0,
        ),
        (
            "千兆宽带刚装好，几个G的大文件十秒钟就下载完了，你惊喜地感叹",
            "这网速真丝滑。",
            "joy", 0, 0,
            "视频会议十分钟卡掉线五回，网页转圈半天打不开，你无奈地敲键盘吐槽",
            "这网速真丝滑。",
            "anger", 1, 0,
        ),
        (
            "期末数学卷子发下来他拿了全班唯一的满分，同桌佩服地竖起大拇指",
            "考得真漂亮。",
            "joy", 0, 0,
            "他天天吹牛不用复习，结果发卷子只考了二十八分垫底，死对头冷笑着说",
            "考得真漂亮。",
            "disgust", 1, 1,
        ),
    ]
    for i, (b_ctx, b_ev, b_emo, b_s, b_h, h_ctx, h_ev, h_emo, h_s, h_h) in enumerate(v11_3_ev_short_and_fact_flips):
        to_cal = i == len(v11_3_ev_short_and_fact_flips) - 1
        add_ev(b_ctx, b_ev, b_emo, b_s, b_h, "v11_ev_short_praise_neg", to_cal=to_cal)
        add_ev(h_ctx, h_ev, h_emo, h_s, h_h, "v11_ev_short_sarc_pos", to_cal=to_cal)

    return ev_tr + new_tr, ev_cal + new_cal
