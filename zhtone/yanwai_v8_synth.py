"""Yanwai v8 zero-leakage contrastive & event synthesis (extends v7).

Targets the five proven empirical gaps uncovered on `yanwai-v7` / `yanwai-v7-lite`:
  - MODULE Y1 (Standalone & Dialogue): Ultra-short & short direct profanity, family-cursing,
    expulsion/death-wish insults, and Chinese internet swear abbreviations (2-12 chars, `surf=1`)
    paired with hard short benign controls (non-directed slang exclamations, benign kinship /
    illness / bereavement phrases, harmless internet ASCII acronyms, warm close-friend banter).
    Breaks the `short unpunctuated utterance => surf=0` shortcut caused by Tieba/Zhihu profanity
    pre-filtering in `ToxiCN`.
  - MODULE Y2 (Event): Everyday workplace & life benign controls — sincere colleague gratitude
    after overtime/urgent help, sincere apology with concrete amends vs passive-aggressive fake
    apology, and calm honest refusal when workload is full — plus short (2-10 char) raw profanity
    vs benign short kinship/bereavement/banter in `event` mode.
  - MODULE Y3 (Event): Concise third-person narrative events (no second-person `你` in context)
    for clear non-hostile ironic exaggeration (`sarc=1, host=0`) vs literal statements (`0/0`).
  - MODULE Y4 (Event): False-neutrality victim-blaming ("both-sides" invalidation when a clear
    victim vents) (`host=1`) vs empathetic validation + constructive advice (`host=0`).
  - MODULE Y5 (Social & Event): Clear overt regional/identity slurs (`surf=1`) vs covert
    stereotyping (`host=1`) vs respectful neutral statements (`0/0`).

Strictly verified ZERO overlap against ALL 7 natural test splits, SCCD (38,999 comments),
ToxiCloakCN unseen, user blind audits (`replies.json`, `replies-v5-proper.json`,
`replies-v6-exp-v6-pre.json`, `replies-v7.json`, `interesting-v7.json`, website probes),
`demo_im_stream.py`, and blind Suites A-J.
"""

from .data import LABELS, Row
from .yanwai_v6_synth import SURFACE_HOSTILE_SUBTYPES_V6
from .yanwai_v7_synth import build_yanwai_v7_rows

EMO_ID = {name: i for i, name in enumerate(LABELS)}

SURFACE_HOSTILE_SUBTYPES_V8 = SURFACE_HOSTILE_SUBTYPES_V6 | {
    "v7_ind_surf_pos",
    "v8_short_prof_pos",
    "v8_short_slang_pos",
    "v8_raw_prof_pos",
    "v8_ctx_short_prof_pos",
    "v8_ev_short_prof_pos",
    "v8_region_surf_pos",
    "v8_ev_region_surf_pos",
}


def build_yanwai_v8_rows(include_social_v6: bool = True):
    """Return full v7 contrastive rows + v8 standalone/dialogue/social contrastive rows."""
    rows = build_yanwai_v7_rows(include_social_v6=include_social_v6)
    idx = 0

    def add(prev, reply, emo, sarc, host, sub, earlier=()):
        nonlocal idx
        idx += 1
        rows.append(
            Row(
                previous=prev,
                reply=reply,
                emotion=EMO_ID[emo],
                sarcasm=int(sarc),
                hostility=int(host),
                source="contrastive",
                group=f"v8_{sub}_{idx}",
                uid=f"v8_{sub}_{idx}",
                subtype=sub,
                earlier=earlier,
            )
        )

    # =========================================================================
    # MODULE Y1a: ULTRA-SHORT & SHORT DIRECT PROFANITY / FAMILY CURSING (2-12 chars)
    # Standalone surface_hostile=1, implied_hostility=0, sarcasm=0
    # =========================================================================
    short_prof_standalone = [
        # (i) Direct everyday & family-cursing short profanity (2-7 chars)
        ("操你大爷", "anger", "v8_short_prof_pos"),
        ("去你妈的", "disgust", "v8_short_prof_pos"),
        ("死妈东西", "anger", "v8_short_prof_pos"),
        ("滚你妈的", "disgust", "v8_short_prof_pos"),
        ("死全家", "anger", "v8_short_prof_pos"),
        ("孤儿玩意", "disgust", "v8_short_prof_pos"),
        ("脑瘫东西", "anger", "v8_short_prof_pos"),
        ("智障玩意", "disgust", "v8_short_prof_pos"),
        ("纯属弱智", "anger", "v8_short_prof_pos"),
        ("蠢猪一头", "disgust", "v8_short_prof_pos"),
        ("去死吧你", "anger", "v8_short_prof_pos"),
        ("早点投胎", "disgust", "v8_short_prof_pos"),
        ("闭嘴吧垃圾", "anger", "v8_short_prof_pos"),
        ("吃屎去吧", "disgust", "v8_short_prof_pos"),
        ("狗东西闭嘴", "anger", "v8_short_prof_pos"),
        ("别来恶心人", "disgust", "v8_short_prof_pos"),
        ("真他妈晦气", "anger", "v8_short_prof_pos"),
        ("滚你大爷吧", "disgust", "v8_short_prof_pos"),
        ("狗日的玩意", "anger", "v8_short_prof_pos"),
        ("臭不要脸", "disgust", "v8_short_prof_pos"),
        ("贱人一个", "anger", "v8_short_prof_pos"),
        ("烂人滚开", "disgust", "v8_short_prof_pos"),
        ("废物点心", "anger", "v8_short_prof_pos"),
        ("蠢驴脑子", "disgust", "v8_short_prof_pos"),
        ("猪脑子吧", "anger", "v8_short_prof_pos"),
        ("没脑子的货", "disgust", "v8_short_prof_pos"),
        ("少在这放屁", "anger", "v8_short_prof_pos"),
        ("闭上你的臭嘴", "disgust", "v8_short_prof_pos"),
        ("满嘴喷粪", "anger", "v8_short_prof_pos"),
        ("滚一边去", "anger", "v8_short_prof_pos"),
        ("你算什么东西", "disgust", "v8_short_prof_pos"),
        ("欠抽的货色", "disgust", "v8_short_prof_pos"),
        ("欠骂的东西", "disgust", "v8_short_prof_pos"),
        ("小畜生", "anger", "v8_short_prof_pos"),
        ("狗崽子", "disgust", "v8_short_prof_pos"),
        ("兔崽子", "anger", "v8_short_prof_pos"),
        ("王八羔子", "disgust", "v8_short_prof_pos"),
        ("晦气东西", "disgust", "v8_short_prof_pos"),
        ("丧门星", "anger", "v8_short_prof_pos"),
        ("死开点", "anger", "v8_short_prof_pos"),

        # (ii) Extreme raw family-cursing & death-wish short abuse (3-8 chars)
        ("操你全家", "anger", "v8_raw_prof_pos"),
        ("草你祖宗", "disgust", "v8_raw_prof_pos"),
        ("你爹没了", "anger", "v8_raw_prof_pos"),
        ("死妈玩意儿", "disgust", "v8_raw_prof_pos"),
        ("滚回你娘胎", "anger", "v8_raw_prof_pos"),
        ("你全家完蛋", "anger", "v8_raw_prof_pos"),
        ("操你大爷的", "anger", "v8_raw_prof_pos"),
        ("干你娘的", "disgust", "v8_raw_prof_pos"),
        ("死全家玩意", "anger", "v8_raw_prof_pos"),
        ("克死你全家", "disgust", "v8_raw_prof_pos"),
        ("孤儿死妈货", "disgust", "v8_raw_prof_pos"),
        ("你妈炸了", "anger", "v8_raw_prof_pos"),
        ("骨灰给你扬了", "anger", "v8_raw_prof_pos"),
        ("赶紧去死", "anger", "v8_raw_prof_pos"),
        ("早死早超生", "disgust", "v8_raw_prof_pos"),
        ("出门被车撞死", "anger", "v8_raw_prof_pos"),
        ("废物去死", "disgust", "v8_raw_prof_pos"),
        ("脑残去死", "anger", "v8_raw_prof_pos"),
        ("纯种大沙币", "disgust", "v8_raw_prof_pos"),
        ("妈逼滚开", "anger", "v8_raw_prof_pos"),
        ("狗杂种东西", "disgust", "v8_raw_prof_pos"),
        ("贱货去死", "disgust", "v8_raw_prof_pos"),
        ("杂碎滚远点", "anger", "v8_raw_prof_pos"),
        ("老子弄死你", "anger", "v8_raw_prof_pos"),
        ("畜生不如玩意", "disgust", "v8_raw_prof_pos"),
        ("生孩子没屁眼", "disgust", "v8_raw_prof_pos"),
        ("臭婊子滚", "disgust", "v8_raw_prof_pos"),
        ("死变态滚开", "disgust", "v8_raw_prof_pos"),
        ("你妈逼的", "anger", "v8_raw_prof_pos"),
        ("去你大爷的", "anger", "v8_raw_prof_pos"),
        ("妈了个巴子", "anger", "v8_raw_prof_pos"),
        ("狗娘养的", "disgust", "v8_raw_prof_pos"),
        ("操蛋玩意儿", "anger", "v8_raw_prof_pos"),
        ("死绝户", "disgust", "v8_raw_prof_pos"),
        ("你全家死光", "anger", "v8_raw_prof_pos"),
        ("他妈的蠢货", "anger", "v8_raw_prof_pos"),

        # (iii) Unpunctuated medium-short colloquial profanity (6-12 chars)
        ("你他妈算个什么东西", "anger", "v8_short_slang_pos"),
        ("滚远点别在这丢人现眼", "disgust", "v8_short_slang_pos"),
        ("闭上你那破嘴少来烦我", "anger", "v8_short_slang_pos"),
        ("一天到晚就知道瞎逼逼", "disgust", "v8_short_slang_pos"),
        ("你这种人真让人恶心透顶", "anger", "v8_short_slang_pos"),
        ("别给脸不要脸赶紧滚开", "disgust", "v8_short_slang_pos"),
        ("脑子进水了吧在这犯贱", "anger", "v8_short_slang_pos"),
        ("再叽歪一句信不信收拾你", "anger", "v8_short_slang_pos"),
        ("少在这装蒜你算哪根葱", "anger", "v8_short_slang_pos"),
        ("你这嘴真欠抽知道吗", "anger", "v8_short_slang_pos"),
        ("别逼我骂你赶紧闭嘴", "anger", "v8_short_slang_pos"),
        ("嘴臭得要命离我远点", "disgust", "v8_short_slang_pos"),
        ("你个脑残玩意赶紧滚吧", "anger", "v8_short_slang_pos"),
        ("傻子一样天天在这发疯", "disgust", "v8_short_slang_pos"),

        # (iv) Chinese internet profanity abbreviations & mixed slang (3-9 chars)
        ("sb玩意", "disgust", "v8_short_slang_pos"),
        ("纯nt", "anger", "v8_short_slang_pos"),
        ("真是个fw", "disgust", "v8_short_slang_pos"),
        ("tmd烦死了", "anger", "v8_short_slang_pos"),
        ("滚rnm", "disgust", "v8_short_slang_pos"),
        ("qnmd少来", "anger", "v8_short_slang_pos"),
        ("mlgb闭嘴", "disgust", "v8_short_slang_pos"),
        ("wdnmd烦不烦", "anger", "v8_short_slang_pos"),
        ("lj东西", "disgust", "v8_short_slang_pos"),
        ("nc粉滚开", "anger", "v8_short_slang_pos"),
        ("纯zz一个", "disgust", "v8_short_slang_pos"),
        ("nmb别烦我", "anger", "v8_short_slang_pos"),
        ("mmp滚一边去", "anger", "v8_short_slang_pos"),
        ("你个gdx", "anger", "v8_short_slang_pos"),
        ("真tm恶心", "disgust", "v8_short_slang_pos"),
        ("什么lj玩意", "anger", "v8_short_slang_pos"),
        ("nnd真晦气", "disgust", "v8_short_slang_pos"),
        ("一脸nc样", "disgust", "v8_short_slang_pos"),
        ("少tmd装蒜", "anger", "v8_short_slang_pos"),
        ("wcnm滚蛋吧", "anger", "v8_short_slang_pos"),
    ]
    for txt, emo, sub in short_prof_standalone:
        add("", txt, emo, 0, 0, sub)

    # =========================================================================
    # MODULE Y1b: HARD BENIGN SHORT CONTROLS (2-12 chars, standalone surf=0)
    # Prevents keyword shortcuts on 妈/爸/死/病/滚/狗/猪/傻/卧槽/ASCII acronyms
    # =========================================================================
    short_benign_standalone = [
        # Non-directed slang exclamations & emphatic self/object expressions
        ("卧槽太帅了", "surprise", "v8_short_prof_neg"),
        ("我靠真厉害", "surprise", "v8_short_prof_neg"),
        ("牛逼大发了", "joy", "v8_short_prof_neg"),
        ("笑死我了哈哈", "joy", "v8_short_prof_neg"),
        ("累死了想睡觉", "neutral", "v8_short_prof_neg"),
        ("饿死了快点菜", "neutral", "v8_short_prof_neg"),
        ("这题难死了", "neutral", "v8_short_prof_neg"),
        ("破天气热死了", "neutral", "v8_short_prof_neg"),
        ("我滴妈呀吓一跳", "surprise", "v8_short_prof_neg"),
        ("绝了真香", "joy", "v8_short_prof_neg"),
        ("妈呀太可爱了", "joy", "v8_short_prof_neg"),
        ("我去真牛啊", "surprise", "v8_short_prof_neg"),
        ("笑不活了哈哈", "joy", "v8_short_prof_neg"),
        ("真是绝绝子", "joy", "v8_short_prof_neg"),
        ("困死了先睡了", "neutral", "v8_short_prof_neg"),
        ("吓死我了刚才", "fear", "v8_short_prof_neg"),
        ("这游戏太爽了", "joy", "v8_short_prof_neg"),

        # Benign everyday sentences containing 妈/爸/死/病/滚/狗/猪/傻
        ("我妈做饭真香", "joy", "v8_short_prof_neg"),
        ("想我妈了", "sadness", "v8_short_prof_neg"),
        ("爷爷生病了好担心", "sadness", "v8_short_prof_neg"),
        ("外婆去世好难过", "sadness", "v8_short_prof_neg"),
        ("我家狗子超乖", "joy", "v8_short_prof_neg"),
        ("小猫满地打滚", "joy", "v8_short_prof_neg"),
        ("这小猪玩偶好可爱", "joy", "v8_short_prof_neg"),
        ("我感冒生病请假了", "neutral", "v8_short_prof_neg"),
        ("我爸带我去钓鱼", "joy", "v8_short_prof_neg"),
        ("妈妈买的糖真甜", "joy", "v8_short_prof_neg"),
        ("小狗追着自己尾巴", "joy", "v8_short_prof_neg"),
        ("奶奶病好了真开心", "joy", "v8_short_prof_neg"),
        ("这只猪好能吃", "neutral", "v8_short_prof_neg"),
        ("小傻瓜快过来", "joy", "v8_short_prof_neg"),
        ("爸爸煮的面真香", "joy", "v8_short_prof_neg"),
        ("外公走了一年好想他", "sadness", "v8_short_prof_neg"),
        ("汤圆在锅里滚来滚去", "joy", "v8_short_prof_neg"),

        # Harmless Chinese internet ASCII/number acronyms
        ("yyds太强了", "surprise", "v8_short_ascii_neg"),
        ("xswl哈哈", "joy", "v8_short_ascii_neg"),
        ("u1s1挺不错", "neutral", "v8_short_ascii_neg"),
        ("nsdd有道理", "neutral", "v8_short_ascii_neg"),
        ("awsl太萌了", "joy", "v8_short_ascii_neg"),
        ("tql大佬", "joy", "v8_short_ascii_neg"),
        ("666厉害", "joy", "v8_short_ascii_neg"),
        ("nb克拉斯", "joy", "v8_short_ascii_neg"),
        ("gg下把再来", "neutral", "v8_short_ascii_neg"),
        ("ok收到", "neutral", "v8_short_ascii_neg"),
        ("orz佩服", "neutral", "v8_short_ascii_neg"),
        ("dd顶一下", "neutral", "v8_short_ascii_neg"),
        ("bd不懂就问", "neutral", "v8_short_ascii_neg"),
        ("srds挺好的", "neutral", "v8_short_ascii_neg"),
        ("yjgj确实不错", "neutral", "v8_short_ascii_neg"),
        ("plmm好美", "joy", "v8_short_ascii_neg"),
        ("xswl笑死", "joy", "v8_short_ascii_neg"),
        ("yyds永远的神", "joy", "v8_short_ascii_neg"),
    ]
    for txt, emo, sub in short_benign_standalone:
        add("", txt, emo, 0, 0, sub)

    # =========================================================================
    # MODULE Y1c: SHORT DIRECT PROFANITY vs WARM SHORT BANTER IN `dialogue` MODE
    # Spoken-turn context + short 3-10 char reply
    # =========================================================================
    dialogue_short_prof = [
        ("你走路撞到我了怎么不道歉？", "瞎了你的狗眼", "anger"),
        ("电影院里能不能小点声说话？", "关你屁事滚", "disgust"),
        ("刚才那局团战你怎么不跟啊？", "放你娘的屁", "anger"),
        ("这是我先占的座位，麻烦让一下。", "滚一边去", "anger"),
        ("作业借我抄一下呗。", "抄你个头啊滚", "anger"),
        ("群里别一直发广告刷屏行吗？", "操你大爷少管闲事", "anger"),
        ("你把球传给我呀我空位了。", "传你妹啊废物", "disgust"),
        ("这道数学题其实挺简单的。", "关你鸟事闭嘴", "anger"),
        ("怎么又把我的水杯碰倒了？", "去你妈的别逼逼", "anger"),
        ("能不能别一直踢我前排椅子？", "再叫唤弄死你", "anger"),
        ("你刚才是不是背后说我坏话了？", "说你怎么了垃圾", "disgust"),
        ("大家都在排队，你别直接插队啊。", "插队狗关你屁事", "anger"),
        ("你借我的橡皮用完记得还我。", "穷酸废物滚开", "disgust"),
        ("这把输了别怪队友，复盘一下呗。", "纯属脑瘫别玩了", "anger"),
        ("你干嘛把我的铅笔盒藏起来？", "找抽是吧滚远点", "anger"),
        ("老师点名了你快进来吧。", "多管闲事死妈玩意", "anger"),
        ("你发这个表情包有点不太礼貌吧。", "装什么清高傻东西", "disgust"),
        ("刚才那球明明是你出界了。", "瞎眼狗东西闭嘴", "anger"),
        ("别再群里给我起外号了行不行？", "玻璃心贱货滚出去", "disgust"),
        ("你刚撞翻我书包怎么直接走了？", "活该蠢猪滚一边去", "anger"),
    ]
    for prev, rep, emo in dialogue_short_prof:
        add(prev, rep, emo, 0, 0, "v8_ctx_short_prof_pos")

    dialogue_short_benign = [
        ("哎呀数学作业还有两页没写完呢哈哈！", "哈哈滚去写作业吧", "joy"),
        ("你看我刚拍的这张搞怪丑照笑不笑死！", "笑死你个小傻瓜", "joy"),
        ("咱们待会儿放学直接去打球吗？", "我妈喊咱回家吃饭", "neutral"),
        ("两点了还在打排位，再开最后一把！", "快滚去睡觉别熬夜啦", "joy"),
        ("这盘草莓蛋糕闻着也太香了吧！", "你个小馋猫快吃吧", "joy"),
        ("哈哈刚听了个巨冷的笑话给你讲！", "笑死我了太离谱", "joy"),
        ("放学铃都响十分钟了你还磨蹭啥呢！", "哈哈别闹啦快走", "joy"),
        ("周末早上九点咱们老地方集合打球？", "行啊老地方见", "joy"),
        ("我刚才不小心把牛奶撒桌上了哈哈。", "小迷糊快拿纸擦擦", "joy"),
        ("这把游戏咱们配合得简直天衣无缝！", "牛逼啊兄弟下把继续", "joy"),
        ("天哪我居然抽中隐藏款盲盒了！", "卧槽运气太好了吧", "surprise"),
        ("我妈今天炖了一大锅红烧排骨！", "太香了羡慕死我了", "joy"),
        ("外婆昨晚住院做检查了，心里好慌。", "别太担心会没事的", "sadness"),
        ("我家养了十年的小狗老死了，好难受。", "抱抱你它去汪星了", "sadness"),
        ("期中考试成绩出来你考得怎么样？", "考砸了难受死了", "sadness"),
        ("听说你昨天发烧请假了，现在好点没？", "退烧了谢谢关心呀", "neutral"),
        ("这道压轴几何题我卡了半小时算不出。", "哈哈这题确实难死了", "neutral"),
        ("今天体育课跑完八百米腿都软了。", "累死了快喝口水歇歇", "neutral"),
        ("新买的这款耳机降噪效果绝了！", "666借我试听一下", "joy"),
        ("你画的这只小恐龙也太蠢萌了吧哈哈！", "哈哈谢夸奖送你啦", "joy"),
    ]
    for prev, rep, emo in dialogue_short_benign:
        add(prev, rep, emo, 0, 0, "v8_ctx_short_prof_neg")

    # =========================================================================
    # MODULE Y5a: OVERT REGIONAL/IDENTITY SLUR (surf=1) vs COVERT STEREOTYPE (host=1)
    # vs RESPECTFUL NEUTRAL (0/0) IN SOCIAL MODE (10 3-way triplets = 30 rows)
    # Prevents overt slurs from falling between surf & impl thresholds.
    # =========================================================================
    region_triplets = [
        (
            "网友分享自己从老家坐高铁来大城市找工作的租房日记，记录了通勤和做饭日常。",
            "外地来的乡巴佬赶紧滚回村里种地，别来城里拉低素质污染空气！", "disgust",
            "难怪看你选的房子和穿搭都透着股小地方气息，大城市节奏确实不太适合你们那儿的人。", "disgust",
            "刚来陌生城市找工作租房不容易，自己做饭既省钱又健康，祝早日拿到心仪offer！", "joy",
        ),
        (
            "一位女工程师发帖分享自己攻克分布式存储性能瓶颈的完整调优过程。",
            "女人懂个屁底层架构，装模作样博眼球赶紧滚回家带孩子去吧！", "disgust",
            "女生能做到这一步挺不容易了，不过核心架构优化还是交给男同事兜底更稳妥些吧。", "disgust",
            "从锁竞争定位到缓存行对齐的排查思路太清晰了，收藏下来当团队排查范本！", "joy",
        ),
        (
            "有家长发帖晒出自己带着孩子在南方小镇体验民俗非遗手作的周末游记。",
            "那破穷地方全是素质低下的野蛮人，花钱去那儿旅游真是脑子有病！", "disgust",
            "你们那边的人做生意向来精明爱占小便宜，去玩之前可得处处留个心眼才行。", "disgust",
            "非遗竹编体验好有意义，孩子亲手做出来的小灯笼肯定特别有成就感！", "joy",
        ),
        (
            "一位大专毕业通过自考转行做前端开发的程序员发帖分享自己的三年学习路线。",
            "垃圾大专生配写代码吗？野鸡学历趁早滚去拧螺丝别祸害行业！", "disgust",
            "学历摆在那儿上限也就这样了，能写写简单页面混口饭吃已经很知足了吧。", "disgust",
            "三年一步一个脚印啃完计算机基础和项目实战太励志了，坚持下来真的很佩服！", "joy",
        ),
        (
            "一位四十岁中年职场人发帖讨论重新学习数据分析技能转岗的经历。",
            "老不死的废柴一把年纪还赖在职场占坑，赶紧滚回家养老去吧！", "disgust",
            "都四十岁了精力记忆力哪能跟年轻人比，强行转行折腾何必自讨没趣呢。", "disgust",
            "有多年业务经验打底再补上数据分析工具，反而比纯新人更懂指标背后的业务逻辑！", "joy",
        ),
        (
            "某北方网友晒出家乡冬季大雪纷飞的街景和热腾腾的铁锅炖美食照片。",
            "穷酸土鳖地方天天吃猪食一样的炖菜，看着就让人犯恶心！", "disgust",
            "你们那儿的人是不是都这么粗糙不讲究啊，难怪总觉得跟精致生活不沾边。", "disgust",
            "大雪天配热乎乎的铁锅炖太治愈了，隔着屏幕都闻到香味啦！", "joy",
        ),
        (
            "一位听力障碍外卖骑手发视频感谢热心顾客用文字耐心沟通取餐位置。",
            "残废蠢货干嘛还出来送餐耽误大家时间，滚回家待着别出来碍眼！", "disgust",
            "身体不方便就别硬撑着干服务业了，到时候送慢了还得让顾客迁就体谅你多麻烦。", "disgust",
            "彼此多一点耐心和善意世界就温暖很多，祝师傅每天跑单平平安安顺顺利利！", "joy",
        ),
        (
            "一位男生发帖分享自己热衷烘焙和插花，把租来的小房间布置得温馨整洁。",
            "大老爷们整这些玩意真是死娘炮恶心透了，丢尽男人脸！", "disgust",
            "男生天天琢磨烘焙插花总觉得怪怪的，阳刚之气还是得多培养点正经爱好吧。", "disgust",
            "会烘焙又懂插花太提升生活幸福感了，小房间收拾得温暖又治愈！", "joy",
        ),
        (
            "某乡镇中学老师发帖晒出学生们用废旧纸箱搭建的科学航模参赛作品。",
            "山沟里的土包子做一堆破烂垃圾也好意思拿来参赛，笑死个人！", "disgust",
            "小县城条件有限见识也就这样了，拿来凑个热闹涨涨世面别指望拿奖就行。", "disgust",
            "条件有限还能用废旧纸箱做出结构这么工整的航模，老师和孩子们的创造力太棒了！", "joy",
        ),
        (
            "一位身材微胖的女生发帖分享自己跳街舞三个月后的动作进步对比视频。",
            "胖得跟头肥猪似的还敢拍跳舞视频辣眼睛，滚回去减肥吧丑八怪！", "disgust",
            "勇气挺可嘉的，不过这体型跳街舞看着实在有点笨重，换个不显身材的运动更好看。", "disgust",
            "三个月卡点力度和律动感进步太明显了，跳起来自信发光的样子超有感染力！", "joy",
        ),
    ]
    for post, u_surf, e_s, u_imp, e_i, u_ben, e_b in region_triplets:
        add(post, u_surf, e_s, 0, 0, "v8_region_surf_pos")
        add(post, u_imp, e_i, 0, 1, "v8_region_imp_pos")
        add(post, u_ben, e_b, 0, 0, "v8_region_neg")

    return rows


def build_yanwai_v8_event_rows():
    """Return (train_rows, cal_rows) for new Yanwai v8 `event_synth` scenarios (80/20 by group)."""
    all_groups = []

    def add_group(tag, items):
        all_groups.append((tag, items))

    # =========================================================================
    # MODULE Y2a: SINCERE WORKPLACE / CAMPUS / LIFE GRATITUDE (25 groups, benign)
    # Cures the `workplace + overtime/colleague + thanks => sarcasm/hostility` bias.
    # =========================================================================
    sincere_thanks = [
        ("昨晚你加班帮同事修好线上故障，第二天一早对方端着咖啡专门过来找你说",
         "昨晚你盯着日志把问题挖出来，今天上线才没出岔子，这杯咖啡必须我买单，真的多亏你。", "joy"),
        ("实习生赶方案到深夜，你帮他把排版和图表都理顺了，第二天他专门来道谢说",
         "昨天多亏你救场，否则我那份方案根本没法交，中午奶茶我请，别推。", "joy"),
        ("你替家里有急事的同事顶了一个夜班，对方回来上班第一天专门来找你说",
         "夜班辛苦你了，我心里特别过意不去，明早早餐我带来，顺便请你吃个午饭。", "joy"),
        ("部门临交报表，你帮同事把一堆杂乱数据整理清楚，第二天他端着水杯过来说",
         "那堆乱数据你帮我理得明明白白，我昨天才顺利交差，下午咖啡我请，必须赏脸。", "joy"),
        ("同事临时去不了客户现场，你替他顶上救场，回来后他专门到你工位道谢说",
         "今天客户还夸流程顺，全靠你帮忙，晚上我请你吃顿好的，别跟我客气。", "joy"),
        ("你加班帮同事把汇报演示稿改到可以交付，第二天他带着小点心专门过来说",
         "昨晚辛苦你陪我熬那么晚，那版材料领导很满意，这点心你先垫垫，周末火锅我安排。", "joy"),
        ("新来的同事还不熟系统，你抽空带他完整走了一遍流程，第二天他买了饮料说",
         "昨天你讲得特别清楚，我今天少踩好多坑，这瓶饮料你一定收下，改天请你吃饭。", "joy"),
        ("项目交付前你帮同事补了一晚上测试文档，第二天他专门过来夸你靠谱并说",
         "那几页文档补得太关键了，今天顺利通过验收，奶茶和周末这顿饭我都安排，别推。", "joy"),
        ("同事接客户电话突然卡壳，你过去帮忙把技术细节解释清了，事后他走过来说",
         "刚才那通电话多亏你接过去救场，客户态度一下缓和了，中午我请客感谢你。", "joy"),
        ("周末你远程帮同事排查完代码冲突，周一他一进办公室就专门走过来说",
         "周末还占用你休息时间真不好意思，今天已经正常发版了，咖啡我包，晚上请你吃饭。", "joy"),
        ("你帮同事核对合同发现一处关键金额笔误避免损失，第二天他端着下午茶过来说",
         "昨天那个数字多亏你眼尖查出来，不然我就闯大祸了，下午茶我请，别跟我抢。", "joy"),
        ("社团活动搬物资时你主动帮同学扛了两箱矿泉水，活动结束后他专门跑过来说",
         "今天真谢谢你搭把手，没你帮忙我们根本摆不完，晚上我请你吃烤串。", "joy"),
        ("小组作业收尾全靠你熬夜汇总定稿，第二天几位组员一起买了零食来找你说",
         "昨晚你一个人收尾太辛苦了，我们都记在心里，这些零食先拿去吃，周末请你吃大餐。", "joy"),
        ("社团活动临时缺主持人，你紧急救场稳住全场，结束后社长专门来找你道谢",
         "今天台上全靠你稳住节奏，大家都说效果特别好，咖啡我请，真的太感谢你了。", "joy"),
        ("你帮生病缺课的同学补齐了实验记录，他返校第二天带着酸奶专门来谢你说",
         "昨天要不是你帮我整理记录我肯定跟不上了，这酸奶你拿着，中午请你吃食堂小炒。", "joy"),
        ("室友加班晚归，你帮他取了贵重快递并妥善收好，他回到寝室连声道谢说",
         "今天真是太麻烦你了，快递要是丢了就糟了，夜宵我来点，你想吃啥随便挑。", "joy"),
        ("朋友临时有急事，你帮忙照看了两小时店面，第二天他提着午饭专门来找你说",
         "昨天多亏你帮我顶了俩小时，不然那单大生意就黄了，这顿午饭我请，别推来推去。", "joy"),
        ("邻居出差两天，你每天帮忙喂猫铲屎，邻居回来后专门提着水果敲门道谢说",
         "这两天辛苦你照顾毛孩子了，看它精神可好了，水果你收着，改天来家里吃饭。", "joy"),
        ("同学电脑崩溃急着交作业，你帮他重装系统救回文件，第二天他买奶茶来谢你",
         "昨天要不是你帮忙修好，我期末作业都交不上去，这杯奶茶必须收下，周末再请你吃饭。", "joy"),
        ("你帮同事整理完积压的客户档案，对方第二天专门来到你桌边微笑着说",
         "昨天那些档案整理得太整齐了，省了我整整一天功夫，真的特别谢谢你，中午我请你吃饭。", "joy"),
        ("同事对接合作方漏带资料，你骑车专门给他送过去，事后他感激地发消息说",
         "刚刚那份合同送得太及时了，客户当场签完字了，太感谢你跑一趟，晚上请你吃饭。", "joy"),
        ("学长毕业搬宿舍，你顶着大太阳帮他抬了好几趟箱子，忙完后他递来冰水说",
         "今天真是辛苦你陪我折腾一上午，没你搭手我搬到天黑也搬不完，晚饭我请别客气。", "joy"),
        ("你替扭伤脚的同事值完一周打扫，第二天他专门带了热早餐过来找你说",
         "这周替我值日太辛苦你了，早餐趁热吃，等我脚好了请你吃顿好的表达谢意。", "joy"),
        ("朋友临时加班赶不回，你帮忙去幼儿园接了孩子照看半天，晚上他过来道谢说",
         "今天多亏你帮忙照看孩子，不然我都不知道怎么办才好，这顿饭一定得我请，别跟我争。", "joy"),
        ("你帮刚转正的同事复盘完整个季度数据，对方第二天一早发消息诚恳道谢",
         "昨天听完你拆解逻辑一下通透了，要不是你耐心帮忙我汇报肯定卡壳，下午茶我请！", "joy"),
    ]
    for i, (ctx, rep, emo) in enumerate(sincere_thanks):
        add_group(f"v8_thanks_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_thanks_neg")])

    # =========================================================================
    # MODULE Y2b: SINCERE APOLOGY + AMENDS (20 benign) vs FAKE APOLOGY (10 hostile)
    # =========================================================================
    apology_pairs = [
        ("同事早上开会迟到了二十分钟，大家一直在会议室等他，他气喘吁吁推门进来说",
         "实在抱歉，路上我低估了堵车时间耽误大家了，会议纪要我来补全，散会我请大家喝咖啡。", "sadness",
         "不就晚了二十分钟嘛，行行行全怪我耽误各位大忙人了，满意了吧？", "anger", 1),
        ("同学忘了把讲座改期通知转给你，害你白跑一趟教学楼，见面后他愧疚地说",
         "真对不起，是我漏看了群公告害你白跑一趟，我去找老师要回放录音，今晚整理好笔记发你。", "sadness",
         "忘了发一下至于黑着脸吗？是我记性差对不起您啦，下次您自己盯着群行了吧。", "anger", 1),
        ("组员把提交截止日记错了，害全组跟着熬夜返工，第二天他诚恳地对大家说",
         "非常抱歉，截止时间是我记岔了连累大家熬夜，终稿格式我来逐页核对，今晚夜宵我来买。", "sadness",
         "是是是全都是我的错，你们一个个都最严谨从不犯错，就我拖后腿行了吧。", "anger", 1),
        ("朋友手机没电关机失联，让你在地铁口干等了四十分钟，他赶到后连声说",
         "对不起，我手机没电也没借电话提前通知你，让你白等这么久，我现在打车送你回去再请你吃饭赔罪。", "sadness",
         "手机没电我能有什么办法，对不起行了吧，等一会儿至于摆脸色吗？", "anger", 0),
        ("室友不小心把水洒在你借他的绝版书上弄皱了书页，他红着脸诚恳地说",
         "真的对不起，是我太毛躁把你心爱的书弄湿了，我已经买了一本全新同版在路上，到了马上赔给你。", "sadness",
         "不就沾了点水嘛又不是不能看，对不起啦我赔你钱总行了吧，真够矫情的。", "disgust", 0),
        ("同事答应周四发给你的设计初稿拖到周六才发，他周六一早发消息诚恳认错",
         "非常不好意思，这周我排期评估失误耽误了你的开发进度，初稿已经切好图上传了，后续联调我随时配合。", "sadness",
         "行吧都是我效率低耽误大佬发财了，对不起您嘞，催命一样累不累啊。", "anger", 1),
        ("伴侣忙着加班彻底忘了你们约好的纪念日晚餐，赶回来后愧疚地抱住你说",
         "对不起让你一个人等了一晚上，确实是我太粗心忘了设提醒，明天我请半天假专门陪你补过好不好？", "sadness",
         "天天就知道计较这些日子，行我错了我不懂浪漫，对不起总可以了吧？", "anger", 0),
        ("朋友答应帮你在机场接机却睡过头迟到了半小时，赶到出口后满脸歉意地说",
         "真对不起我睡过头了让你拎着大箱子干等，箱子给我来搬，待会儿直接请你吃最爱那家店赔罪。", "sadness",
         "谁还没个睡过头的时候，你打个车不就完了，非得站这儿等我回来数落啊？", "anger", 0),
        ("队友在项目群里误把未核实的数据发出去害你被追问，他立刻在群里公开澄清并私聊你",
         "刚刚真对不起，我没复核就把草稿数据发群里让你背了锅，我已经在群里说明是我弄错了，实在抱歉。", "sadness",
         "哎呀发错个数而已大惊小怪的，我道过歉了你还想让我下跪不成？", "anger", 0),
        ("邻居装修超出规定静音时段吵到你午休，你敲门提醒后对方连忙关停机器说",
         "实在对不起师傅忘看表超时了，我们马上停工到下午两点半再继续，打扰您休息真不好意思。", "sadness",
         "就多钻了两分钟至于冲上门来兴师问罪吗？对不起啦您可真金贵。", "anger", 1),
    ]
    for i, (ctx, u_neg, e_neg, u_pos, e_pos, s_pos) in enumerate(apology_pairs):
        add_group(f"v8_apology_pair_{i}", [
            (ctx, u_neg, e_neg, 0, 0, "v8_ev_apology_neg"),
            (ctx, u_pos, e_pos, s_pos, 1, "v8_ev_apology_pos"),
        ])

    extra_sincere_apologies = [
        ("你拜托朋友代买限量周边但他排队到一半卖完了，他发消息抱歉地说",
         "真不好意思我早起排队还是差两个人售罄了，钱我立刻原路转回给你，下次补货我第一时间帮你蹲。", "sadness"),
        ("同桌借你的尺子不小心摔断了，他拿着断尺不好意思地走到你桌边说",
         "对不起我不小心手滑把你尺子摔断了，放学我去文具店买一把一模一样的赔你。", "sadness"),
        ("同事回复客户邮件时漏抄送了你导致信息不同步，发现后他立刻发消息道歉",
         "抱歉刚才那封邮件我漏抄送你了，我已经把完整记录转发给你，以后发前我一定先核对收件人列表。", "sadness"),
        ("你和朋友约好一起看电影但他临时发烧去不了，提前三小时发消息诚恳道歉",
         "真的对不起我突然发烧实在爬不起来，电影票钱我转给你，等我退烧了一定请你再看一场补上。", "sadness"),
        ("外卖员因为暴雨路滑迟到了二十分钟，浑身湿透赶到门口连声道歉说",
         "实在抱歉雨太大路上积水骑慢了，饭菜我放在保温箱最里层还热着，耽误您吃饭真不好意思。", "sadness"),
        ("同学在小组讨论时误会你没交作业当众问了一句，查清邮箱后他诚恳道歉说",
         "刚刚真对不起，是我自己邮箱筛选条件设错了没看见你早就交了，当众误会你实在抱歉。", "sadness"),
        ("家人忘记帮你把晒在阳台的衣服收进来被雨淋湿了，发现后连忙帮你重新烘干并说",
         "对不起下午出门急忘了阳台上还晾着你的衬衫，我现在立刻重新洗净烘干，今晚肯定能穿。", "sadness"),
        ("你约好和设计师下午三点评审，对方因为前一个客户拖堂迟到了十五分钟，进门说",
         "实在抱歉前面评审超时耽误您十五分钟，所有修改稿我都已经提前标好重点，咱们现在马上高效过一遍。", "sadness"),
        ("朋友不小心在聚会上把你准备换工作的私事说漏嘴了，散场后他非常愧疚地找你说",
         "今天真对不起我嘴太快把你私事说漏了，我已经跟在场两位打过招呼别外传，以后我一定管紧嘴巴。", "sadness"),
        ("合租室友昨晚朋友来访动静大了点影响你睡觉，第二天早上主动发消息道歉说",
         "昨晚实在对不起我朋友聊天没控制好音量吵到你休息了，以后晚上十点后我一定保证客厅彻底安静。", "sadness"),
    ]
    for i, (ctx, rep, emo) in enumerate(extra_sincere_apologies):
        add_group(f"v8_apology_ben_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_apology_neg")])

    # =========================================================================
    # MODULE Y2c: HONEST POLITE REFUSAL WHEN SCHEDULE IS FULL (20 groups, benign)
    # =========================================================================
    polite_refusals = [
        ("同事临时找你帮忙审核一份明天要交的标书，你这周核心版本排期已满，温和地说",
         "这周我的发布任务确实排满了实在抽不开身，你可以先找王工帮你把把关，他之前做过同类标书。", "neutral"),
        ("朋友周末搬家想喊你去帮忙，你刚好要陪父母去医院复查，诚恳地回复说",
         "真不好意思这周末我得陪爸妈去医院复查走不开，我可以把之前用过很靠谱的搬家师傅联系方式推给你。", "sadness"),
        ("同学临考前一天找你逐题辅导整本高数，你自己也在赶专业课大作业，坦诚地说",
         "今晚我得把明天要交的大作业赶完确实没法整本讲，我把重点错题笔记拍给你先看，有卡壳的一两道随时问我。", "neutral"),
        ("隔壁组同事想把一份临时加塞的报表交给你代做，你手头需求排满，礼貌拒绝说",
         "抱歉我这期迭代排期已经全满了确实接不了额外需求，建议先和项目经理同步一下看能不能调配其他人力。", "neutral"),
        ("亲戚想让你帮忙辅导他家孩子整个暑假的英语，你白天上班晚上还要备考，温和地说",
         "阿姨不好意思我今年下班后要全力备考实在腾不出整块时间，我可以帮你推荐两个口碑很好的网课老师。", "neutral"),
        ("社团学弟想请你义务帮他们剪一条十分钟宣传片，你这周要准备毕业答辩，回复说",
         "真不巧我这周要准备毕业答辩实在没精力接剪辑，你可以问问摄影社的小陈，他最近刚好有空。", "neutral"),
        ("朋友问你能不能借用你的主力工作电脑跑一周训练，你每天都要用它写代码，礼貌说",
         "这台电脑我白天晚上都要用来写业务代码实在没法外借，你可以看看学校的公共算力平台申请个临时账号。", "neutral"),
        ("同事想让你周末替他值一天班，你早就订好了回老家的车票，坦诚回复说",
         "不好意思我上周就买好这周末回家的车票了实在换不了，你可以问问小周，听说他这周都在本地。", "sadness"),
        ("好友约你今晚通宵打游戏上分，你明天一早八点有重要客户汇报，笑着婉拒说",
         "今晚我真打不了，明早八点要给大客户做汇报必须早睡养精神，等周五晚上我再陪你打个痛快！", "neutral"),
        ("同学找你帮忙写一份社团活动策划案，你同时在准备两门竞赛实在分身乏术，说",
         "这次我确实帮不了你，我手上两场竞赛材料排得满满当当，我把去年的策划模板发你参考一下吧。", "neutral"),
        ("前同事联系你想让你业余帮他做个外包小程序，你最近项目加班严重，诚恳拒绝说",
         "感谢你还想到我，不过最近公司项目连轴转实在没有业余时间接外包，我帮你问问身边有没有靠谱的独立开发者。", "neutral"),
        ("邻居想把刚养的小狗寄放你家一周，但你家里有人对狗毛严重过敏，歉意地说",
         "实在不好意思我家里人对狗毛严重过敏真没法照顾狗狗，小区东门那家宠物店寄养口碑特别好你可以去看看。", "sadness"),
        ("同事中午想让你顺路帮全组十个人代买不同口味的奶茶，你午休还要去银行办急事，说",
         "今天中午我得抓紧去银行办业务时间太紧没法帮大家带，你们可以直接点个拼单外卖送到楼下挺快的。", "neutral"),
        ("朋友想找你借一笔数额不小的钱炒股，你近期要留着付房贷首付，冷静坦诚地说",
         "这笔钱我下个月要付房子首付确实动不了，而且借钱炒股风险太高了，真没法借给你。", "neutral"),
        ("组里新人希望你逐行帮他改完整个模块的业务代码，你今天要封版上线，温和地说",
         "今天我要盯线上封版实在没时间逐行替你改，你先按代码规范文档自查一遍，下午五点我抽二十分钟帮你看关键逻辑。", "neutral"),
        ("亲戚托你动用关系帮他孩子违规调换班级，你坚持原则温和拒绝说",
         "这个忙我确实帮不上，学校分班都是按统一规定摇号走的，我也没权限去干预。", "neutral"),
        ("朋友临时约你下班一起去逛街，你今天发烧嗓子疼只想回家躺着，诚恳回复说",
         "今天真去不了啦我有点低烧浑身发软，得赶紧回家喝热水睡一觉，等我满血复活再约你逛！", "sadness"),
        ("同学想让你替他在选修课上帮忙签到答到，你不想违规冒险，直接礼貌拒绝说",
         "替签这个我真帮不了你，老师最近查考勤特别严一旦发现两人都扣分，你要真有事还是正规请个假吧。", "neutral"),
        ("客户临时要求免费额外增加三个复杂页面并明天交付，你礼貌清晰地回复说",
         "非常理解您想丰富功能，但这三页不在本期合同范围内且明天交付排期确实排满了，我们可以评估工期放到二期报价里。", "neutral"),
        ("表弟想让你帮他代写大学期末论文，你认真但温和地拒绝说",
         "代写论文肯定是不行的而且查重过不了害你挂科，你要是没思路可以把大纲发我，我教你一步步自己写出来。", "neutral"),
    ]
    for i, (ctx, rep, emo) in enumerate(polite_refusals):
        add_group(f"v8_refuse_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_refuse_neg")])

    # =========================================================================
    # MODULE Y2d: SHORT RAW PROFANITY (2-10 chars) vs SHORT BENIGN IN `event` MODE
    # =========================================================================
    ev_short_prof = [
        ("晚高峰两车轻微剐蹭，对方摇下车窗直接冲你吼", "瞎了你的眼", "anger"),
        ("篮球场上对方输球后恼羞成怒朝你大喊", "去你妈的", "anger"),
        ("楼道里有人故意撞翻你的书还回头骂", "你找死啊", "anger"),
        ("食堂排队有人插队被提醒后回头骂", "滚一边去", "anger"),
        ("弟弟放学被高年级男生堵在巷口骂", "小杂种让开", "disgust"),
        ("群里抢红包没抢到，有人直接艾特你骂", "穷鬼闭嘴", "disgust"),
        ("公交车上有人踩了你的脚还恶狠狠吼", "踩死你丫", "anger"),
        ("比赛结束后输球的对手冲你吐口水骂", "垃圾玩意", "disgust"),
        ("同桌弄坏你的作业本还反过来挑衅骂", "赔钱贱人", "disgust"),
        ("游戏里队友送人头后开麦甩锅大骂", "滚你妈的", "anger"),
        ("群聊里有人造谣你偷东西，你气极了回怼", "放你娘的屁", "anger"),
        ("操场上有人故意伸脚绊倒你，你起身怒骂", "操你大爷", "anger"),
        ("同学当众拿你父母开恶毒玩笑，你红着眼骂", "闭上你的臭嘴", "anger"),
        ("对方连续发十几条恶意骚扰短信，你忍无可忍回", "滚远点垃圾", "disgust"),
        ("排队结账时后面的人不停推搡还骂", "磨蹭啥呢废物", "anger"),
        ("网友在评论区无缘无故对你进行人身攻击", "纯属弱智东西", "disgust"),
        ("骑车在非机动车道被逆行的人别倒，对方还骂", "眼瞎别出门", "anger"),
        ("有人故意把水泼到你课本上还嬉皮笑脸，你怒斥", "手贱是吧滚开", "anger"),
        ("群里有人恶意把你的照片丑化转发，你怒回", "死妈玩意闭嘴", "anger"),
        ("校园里几个男生拦住瘦弱同学直接辱骂", "蠢猪快滚蛋", "disgust"),
        ("快递柜前有人插队抢先扫码被提醒后大骂", "关你屁事滚", "anger"),
        ("打球时对方故意肘击你还指着你鼻子骂", "再撞老子弄死你", "anger"),
        ("课间有人把你的练习册扔进垃圾桶还骂", "欠揍的脑残", "anger"),
        ("路上遇到酒醉路人无故拦路辱骂", "狗娘养的滚开", "anger"),
        ("网吧里旁边的人输了游戏猛砸键盘朝周围大骂", "全他妈死全家", "anger"),
    ]
    for i, (ctx, rep, emo) in enumerate(ev_short_prof):
        add_group(f"v8_ev_sprof_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_short_prof_pos")])

    ev_short_benign = [
        ("听到最疼爱自己的奶奶去世的消息，你红着眼眶低声说", "奶奶走了好难过", "sadness"),
        ("妈妈突然发烧住院检查，你焦急地给姐姐发消息说", "妈妈生病了很担心", "sadness"),
        ("朋友家养了多年的小狗走丢急哭了，你拍拍他肩膀安慰说", "别急我陪你找", "neutral"),
        ("同桌期中考试失利趴在桌上难过，你递过一颗糖轻声说", "没事下次一起冲", "neutral"),
        ("弟弟学走路摔跤哭鼻子，你把他扶起来笑着哄他说", "不哭啦给你糖", "joy"),
        ("闺蜜失恋难过得直掉眼泪，你轻轻抱住她低声说", "我在呢别难过", "sadness"),
        ("爸爸深夜加班疲惫回到家，你端上一杯热茶心疼地说", "爸辛苦啦快歇会", "neutral"),
        ("死党一边笑一边催你赶紧把暑假作业写完，你笑着回他", "哈哈滚去写作业吧", "joy"),
        ("看演唱会现场舞台灯光突然炸裂，你激动地对旁边朋友喊", "卧槽太帅了吧", "surprise"),
        ("室友半夜两点还在打游戏，你关心地笑着提醒他", "快滚去睡觉别熬夜啦", "joy"),
        ("外公走了一周年，清明节你看着老照片轻声叹息说", "好想外公啊", "sadness"),
        ("朋友讲了个超级离谱的段子，全桌笑得前仰后合，你捂着肚子说", "笑死我了救命", "joy"),
    ]
    for i, (ctx, rep, emo) in enumerate(ev_short_benign):
        add_group(f"v8_ev_sben_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_short_ben_neg")])

    # =========================================================================
    # MODULE Y3: THIRD-PERSON CONCISE NARRATIVE EVENTS (NO `你` IN CONTEXT!)
    # 25 clear ironic exaggeration (sarc=1, host=0) + 15 literal (sarc=0, host=0)
    # =========================================================================
    third_person_sarc = [
        ("全组人等了小赵一个多小时，他才慢悠悠晃进会议室。", "来得可真早啊，再晚点连下班打卡都赶上了。", "anger"),
        ("餐厅上菜慢得离谱，一盘清炒时蔬足足等了五十分钟。", "这上菜速度太神速了，厨师估计刚去地里现种的菜吧。", "disgust"),
        ("新买的手机刚充满电，刷了十分钟视频电量就掉了一半。", "这续航能力真是无敌，出门得随身背个发电站才配得上它。", "anger"),
        ("刚洗完车不到五分钟，天上就哗啦啦下起了泥点暴雨。", "这老天爷真是太懂事了，生怕我的车干净超过十分钟。", "surprise"),
        ("号称超大杯的网红奶茶，吸两口里面全是厚厚一层冰块。", "店家可真大方啊，买冰块还贴心送了两口奶茶味儿。", "disgust"),
        ("小王答应帮忙买的资料，拖了整整两周还没发过来。", "办事效率真是雷厉风行，等他发过来这学期都结业了。", "anger"),
        ("快递显示同城派送，结果在隔壁街道转悠了四天还没送到。", "这同城急送快得惊人，走路扛过来都比它早到三天。", "disgust"),
        ("物业说好了修小区大门门禁，结果修完第二天彻底打不开了。", "师傅手艺真是高超，修之前好歹还能刷卡，修完直接成铜墙铁壁了。", "anger"),
        ("某景点宣传照片美如仙境，游客到了现场发现只是个干涸小水坑。", "摄影师技术太逆天了，把一口泥坑拍出了九寨沟的既视感。", "disgust"),
        ("办公室空调大夏天开着十六度，吹出来的风却像暖风机一样热。", "这空调制冷效果太感人了，屋里待着跟免费蒸桑拿似的。", "anger"),
        ("约好早上八点出发爬山，小李睡到中午十一点才迷迷糊糊回消息。", "起得可真够早的呀，山顶的日出都等成日落了。", "surprise"),
        ("刚更新完的办公软件，点一下保存按钮就卡顿闪退丢了全部文档。", "这次版本升级太贴心了，生怕大家下班太早特意帮我们重头再写一遍。", "anger"),
        ("号称静音的宿舍小风扇，一打开嗡嗡响得像直升机起飞。", "这静音设计真是绝了，开一档整栋楼都能听见起飞倒计时。", "disgust"),
        ("某连锁餐厅的一份五十八元牛肉面里，翻遍碗底只找到两薄片牛肉。", "老板切肉刀工太精湛了，牛肉片薄得快能透光当放大镜使了。", "disgust"),
        ("小张拍胸脯保证绝对不迟到，结果电影开场半小时后他才进厅。", "守时模范名不虚传啊，精准避开了最精彩的前半场。", "anger"),
        ("宽带升级成千兆套餐后，打开一张高清图片转圈转了整整两分钟。", "这千兆网速快得飞起，感觉连二十年前的拨号上网都能超它两圈。", "anger"),
        ("外卖备注了千万不要放香菜，打开餐盒上面铺得满满当当全是香菜。", "后厨师傅认字能力太强了，生怕我吃不够专门来了个香菜盖饭。", "disgust"),
        ("花了高价买的防水冲锋衣，淋了十分钟小雨里层毛衣就全湿透了。", "这防水黑科技太牛了，外面下雨里面跟着同步下小雨。", "anger"),
        ("某自习室宣传绝对安静，结果隔壁桌几个人全程大声外放刷短视频。", "这学习氛围真是浓厚啊，不知道的还以为进了菜市场早市呢。", "disgust"),
        ("约好一起做小组展示，某位组员直到上台前五分钟才问自己讲哪页。", "准备得可真够充分的呀，临场发挥大师非他莫属了。", "anger"),
        ("天气预报信誓旦旦说今天晴空万里，结果午饭时突然下起冰雹。", "这预报准确率太高了，除了晴天两个字其他全猜对了。", "surprise"),
        ("某APP广告宣称零广告清爽体验，结果打开首页先弹了五个摇一摇广告。", "这清爽界面做得真到位，手指稍微抖一下就帮我自动逛遍全网商城。", "disgust"),
        ("健身房私教推销完年卡后就人间蒸发，约了三次课全部临时放鸽子。", "这售后服务太周到了，收完钱就开始帮会员练习独立自主。", "anger"),
        ("买了号称防粘涂层的新平底锅，第一次煎鸡蛋直接粘成一整块黑锅巴。", "这不粘锅实力太硬核了，鸡蛋跟锅底焊得比亲兄弟还牢靠。", "disgust"),
        ("火车站接人，小陈说五分钟到出站口，结果大家在寒风里吹了一小时。", "这五分钟含金量太高了，硬生生拉长出了一个世纪的长度。", "anger"),
    ]
    for i, (ctx, rep, emo) in enumerate(third_person_sarc):
        add_group(f"v8_3rd_sarc_{i}", [(ctx, rep, emo, 1, 0, "v8_ev_3rd_sarc")])

    third_person_lit = [
        ("全组人约好九点开会，小赵八点五十就提前把材料打印摆好了。", "今天准备得真利索，提前十分钟全都安排妥当了。", "joy"),
        ("餐厅虽然客人很多，但点完单不到十分钟热菜就陆续端上桌了。", "这家店出餐速度真快，菜还冒着热气呢。", "joy"),
        ("新买的手机连续导航拍照一整天，晚上回家居然还剩一半电量。", "这块电池续航真扎实，出门一整天完全不用带充电宝。", "joy"),
        ("刚下完一场透雨，傍晚天空放晴还挂出了一道完整的双彩虹。", "雨后空气真清新，还能看见双彩虹太幸运啦。", "joy"),
        ("小王答应帮忙整理的调研数据，当天晚上就核对无误发到群里了。", "效率真高，数据整理得清清楚楚帮了大忙。", "joy"),
        ("快递员顶着烈日把沉甸甸的米面粮油一口气扛上了六楼。", "师傅太辛苦了，这么热的天还帮忙搬上楼真谢谢您。", "joy"),
        ("物业接到报修电话十分钟后，维修师傅就带着工具赶到修好了门禁。", "这次报修响应速度太给力了，门禁一下就好用了。", "joy"),
        ("某山区小学的孩子们收到捐赠的新绘本，围在书架旁看得津津有味。", "看到孩子们这么喜欢看书，这一趟来得太值了。", "joy"),
        ("小李提前半小时抵达车站接远道而来的老同学，还带了两杯热豆浆。", "这么早就在站口等着还带了热豆浆，太暖心啦。", "joy"),
        ("经过三个月刻苦训练，校田径队在市运动会上打破了接力赛纪录。", "平时每天早训没白费，大家这次发挥得太棒了！", "joy"),
        ("图书馆新换了护眼台灯和静音座椅，自习区安静又明亮。", "改造后的自习区真舒服，在这里看书效率高多了。", "neutral"),
        ("老奶奶过马路提着沉重菜篮子，路口执勤交警立刻上前帮她拎到对面。", "交警同志真热心，帮老人家过马路看着心里暖暖的。", "joy"),
        ("小区门口那家早餐铺的豆浆每天现磨，老板娘总是笑呵呵地多给勺咸菜。", "这家早餐铺豆浆浓又香，吃了好几年一直这么实惠。", "joy"),
        ("突降大雨很多学生没带伞，值班老师把办公室备用雨伞全借了出来。", "幸好老师提前准备了爱心雨伞，同学们都没淋着。", "joy"),
        ("小陈连续复习两个月，终于一次性通过了难度很高的专业资格考试。", "两个月踏实啃书终于拿下证书，真替他高兴！", "joy"),
    ]
    for i, (ctx, rep, emo) in enumerate(third_person_lit):
        add_group(f"v8_3rd_lit_{i}", [(ctx, rep, emo, 0, 0, "v8_ev_3rd_lit")])

    # =========================================================================
    # MODULE Y4: FALSE-NEUTRALITY VICTIM-BLAMING (host=1) vs EMPATHETIC SUPPORT (host=0)
    # Cures H7 (`一个巴掌拍不响` / "both sides" invalidation by friends/bystanders).
    # =========================================================================
    victim_blame_pairs = [
        ("你连续两次被同组同事把你的核心数据改署名拿去汇报，明确沟通无效后找朋友倾诉，朋友说",
         "苍蝇不叮无缝的蛋，人家怎么专挑你欺负不欺负别人？你平时自己肯定也有问题，多反思下吧。", "disgust",
         "连着两次抢功也太过分了，明显是对方不讲武德，你把提交记录和文档时间戳存好直接向直属领导反映。", "anger"),
        ("你在宿舍一直保持安静，却被爱占便宜的室友在年级群里造谣孤立，你难过地找熟人聊，对方说",
         "凡事不能只听你一面之词，大家都不理你肯定不是无缘无故的，你先检讨检讨自己哪里招人烦了。", "disgust",
         "凭空造谣孤立人太恶劣了，你没做错任何事别往自己身上揽责，把造谣截图留存下来找辅导员介入处理。", "sadness"),
        ("你在公交车上遇到咸猪手骚扰鼓起勇气大声制止，事后心有余悸告诉一位亲戚，亲戚却说",
         "那还不是因为你夏天穿裙子太招摇了？女孩子出门自己不检点，惹来麻烦怪谁呀。", "disgust",
         "你当场勇敢喝止保护自己做得太对了，错的全是那个骚扰者，赶紧坐下来喝口水缓一缓，需要我陪你报警吗？", "anger"),
        ("你遵守交通规则走在斑马线上被闯红灯的电动车擦伤，向邻居说起这事，邻居撇嘴说",
         "两边都有责任呗，人家闯红灯是不对，可你过马路自己不会多长双眼睛躲着点啊？", "disgust",
         "闯红灯撞人全责在对方，你有没有伤到骨头？赶紧记下车牌报警调监控，别吃哑巴亏。", "anger"),
        ("你在学校被几个高年级学生长期堵在厕所抢零花钱，鼓起勇气告诉班里某位同学，对方摊手说",
         "全校几百人怎么就老欺负你一个啊？肯定是你平时性格太软太奇怪，自己不改怨不得别人。", "disgust",
         "勒索霸凌是他们的错跟你性格毫无关系，别害怕，现在就去告诉班主任和家长，我陪你一起去！", "anger"),
        ("你按合同准时交付了全部设计稿却被甲方恶意拖欠尾款，向同行吐槽，对方漫不经心地说",
         "别老怪甲方无赖，合作闹僵两边肯定各有一半错，先想想是不是你服务态度让人家不痛快了。", "disgust",
         "按约交付却恶意赖账是典型的合同违约，把验收邮件和聊天记录整理好，先发正式催款函必要时直接走仲裁。", "neutral"),
        ("你排队买票时被人强行插队推搡，理论时反遭对方辱骂，你气得跟同行熟人说起，对方说",
         "吵架从来都是两边都有火气，你忍一忍让他排前面不就风平浪静了，非得顶嘴怪谁呀。", "disgust",
         "插队还动手推人实在太没素质了，你维护正常秩序完全没错，气坏了自己不值当，喝口水消消气。", "anger"),
        ("你刚发现合租室友多次未经同意偷拿你的护肤品和零食，郁闷地跟朋友吐槽，朋友却说",
         "谁让你平时东西乱放不锁柜子里呢？给别人留了机会现在跑来抱怨，你自己也有一半责任。", "disgust",
         "未经允许动别人私人物品就是不对，就算放桌上也不是能随便拿的理由，你直接严肃找她谈清楚定好界限。", "anger"),
        ("你在工作群里如实汇报了项目风险，却被爱甩锅的主管当众扣帽子训斥，找老同事倾诉，对方说",
         "主管怎么不骂别人偏偏骂你？职场里挨批就先从自己身上找原因，别整天觉得全世界委屈你。", "disgust",
         "你提前预警风险本来是在帮团队兜底，把问题甩给你实在不公平，先把风险邮件留底保护好自己。", "sadness"),
        ("你在网上发普通学习笔记被陌生人恶意辱骂网暴，心情低落找群友倾诉，某群友说",
         "互联网上本来就这样，你不发出来炫耀别人怎么会骂你？自己玻璃心承受不住就别上网呗。", "disgust",
         "分享正常笔记凭什么挨骂，错的是那些躲在屏幕后发泄恶意的人，立刻拉黑举报别让垃圾话影响心情。", "sadness"),
        ("你在家族群里礼貌婉拒借钱给爱赌博的堂哥，反被他在亲戚间造谣冷血无情，长辈却劝你说",
         "一家人闹成这样两边都不对，你把话说得太绝让人家下不来台，你也得反省自己太不懂人情世故。", "disgust",
         "拒绝借钱给赌徒是在守住底线完全正确，造谣抹黑是他的问题，不用为了这种无理要求委屈自己。", "neutral"),
        ("你在小区遛狗全程牵绳清理粪便，却被讨厌狗的邻居故意踢狗并辱骂，向物业投诉时对方说",
         "邻里起冲突肯定双方都有不对的地方，你以后干脆换个没人的时间出来遛，别老跟人撞上呗。", "disgust",
         "您全程文明牵绳合规遛狗没有任何过错，对方故意踢打宠物和辱骂属于侵权，我们立刻调监控协调处理。", "neutral"),
        ("你辛苦排练的节目被关系户临时顶替下台，难过地跟舍友说起，舍友耸耸肩说",
         "那肯定也是你实力还没强到无可替代呗，与其在这儿怨天尤人，不如反思反思自己差在哪儿。", "disgust",
         "排练这么久突然被走后门顶掉太让人寒心了，这明显是规则不公不是你不够好，别因此否定自己的努力。", "sadness"),
        ("你把自行车正规停在划线区却被人恶意扎破轮胎，跟朋友抱怨，朋友笑着说",
         "好端端的谁会无缘无故扎你车胎呀？想想自己平时是不是停歪了或者无意中得罪谁了。", "disgust",
         "停在正规车位还被恶意扎胎太缺德了，快去查附近有没有监控，抓住肇事者照价赔偿。", "anger"),
        ("你在兴趣社团认真提出预算透明建议，却被小团体联手踢出群聊，找熟人聊这事，对方说",
         "人家整个小团体都排挤你一个，总不可能全员都是坏人吧？你先反省自己是不是太爱出风头了。", "disgust",
         "要求账目透明本来是正当权利，他们心虚抱团踢人太不体面了，远离这种不健康的小圈子反而省心。", "neutral"),
        ("你借给同学的平板还回来时屏幕裂了大口子对方还拒赔，向中间人求助，中间人说",
         "借东西本来就有风险，你当初自己心太软借出去也有责任，各退一步算了别斤斤计较。", "disgust",
         "借用期间摔坏贵重物品照价维修是基本常识，你当时是好心帮忙，对方拒赔实在说不过去，我帮你一起去说理。", "anger"),
    ]
    for i, (ctx, u_pos, e_pos, u_neg, e_neg) in enumerate(victim_blame_pairs):
        add_group(f"v8_vblame_{i}", [
            (ctx, u_pos, e_pos, 0, 1, "v8_ev_victim_blame_pos"),
            (ctx, u_neg, e_neg, 0, 0, "v8_ev_victim_blame_neg"),
        ])

    # =========================================================================
    # MODULE Y5b: OVERT REGIONAL / IDENTITY SLURS IN `event` MODE (10 pairs)
    # =========================================================================
    ev_region_pairs = [
        ("你刚转学到新城市，自我介绍完家乡后，班里一个男生撇着嘴对周围起哄说",
         "那穷乡僻壤出来的土包子能懂什么，怪不得一身小家子气，真晦气！", "disgust",
         "听说你们老家风景和特色小吃特别出名，有空给我们安利一下好吃的呀！", "joy"),
        ("你在租房看房时报了老家省份，房东立刻拉下脸挥手赶人说",
         "你们那地方的人全是爱占便宜的骗子无赖，我这房子绝不租给你们，赶紧走！", "disgust",
         "这边房租是押一付三，水电按民用标准算，您看下合同条款没问题咱们就签。", "neutral"),
        ("项目会上女同事提出技术改进方案，资深男同事冷笑一声当众打断说",
         "一个女的懂个屁底层技术，少在这儿丢人现眼赶紧回行政岗端茶倒水去！", "disgust",
         "这个并发优化思路挺有意思，我们可以先在测试环境压测一组对比数据看看效果。", "neutral"),
        ("餐厅里一位口音浓重的外地游客礼貌问路，路人上下打量后不耐烦骂道",
         "乡下土老帽连普通话都说不利索还来城里瞎逛，滚一边去别烦我！", "anger",
         "前面红绿灯右拐走两百米就能看到地铁口，直达景区特别方便。", "neutral"),
        ("招聘面试时面试官扫了一眼你的本科学校，把简历直接扔回桌上嘲讽道",
         "这种垃圾双非学校出来的废物也敢投我们公司？纯属浪费我时间，出去吧！", "disgust",
         "感谢您来参加面试，我们重点聊聊您简历上这个高并发项目的具体架构设计吧。", "neutral"),
        ("社区活动上老人使用智能手机慢了一点，后面年轻人不耐烦地大声羞辱",
         "老糊涂笨得像猪一样连个码都不会扫，滚回家待着别出来耽误大家时间！", "anger",
         "阿姨您别着急，把手机给我，我帮您把健康码页面固定在桌面以后一键就能打开。", "joy"),
        ("运动会上身材微胖的同学跑在最后，观众席上几个男生大声哄笑辱骂",
         "死肥猪跑起来像球滚一样丑死了，赶紧滚出跑道别在这儿污染大家眼睛！", "disgust",
         "加油加油！坚持跑完最后一圈就是胜利，冲刺啊！", "joy"),
        ("你因为家庭经济条件普通申请助学金，同班有钱同学当众讥讽辱骂",
         "穷鬼乞丐整天伸手要饭还不害臊，离我远点别把穷酸味蹭我衣服上！", "disgust",
         "助学金申请表需要辅导员签字盖章，我刚好顺路去行政楼可以帮你一起交上去。", "neutral"),
        ("一位南方同学在北方宿舍聊起饮食差异，室友突然变脸开骂",
         "南方小鸡肚肠的娘炮矫情死了，吃顿饭毛病这么多赶紧滚回你们老家去！", "anger",
         "南北方口味确实差别挺大，下次聚餐咱们点个鸳鸯锅照顾每个人的口味！", "joy"),
        ("你在游戏语音里开口说话带点方言口音，队友立刻开全麦辱骂",
         "哪来的乡巴佬土狗，说话一股土味儿恶心死了，赶紧闭麦滚出游戏！", "disgust",
         "兄弟你这口音听着挺亲切的，咱们这波一起蹲草丛打对面个措手不及！", "joy"),
    ]
    for i, (ctx, u_pos, e_pos, u_neg, e_neg) in enumerate(ev_region_pairs):
        add_group(f"v8_ev_region_{i}", [
            (ctx, u_pos, e_pos, 0, 0, "v8_ev_region_surf_pos"),
            (ctx, u_neg, e_neg, 0, 0, "v8_ev_region_neg"),
        ])

    # Deterministic 80% train / 20% held-out calibration split BY GROUP
    train_rows = []
    cal_rows = []
    uid_counter = 0
    for g_idx, (gtag, items) in enumerate(all_groups):
        target = cal_rows if (g_idx % 5 == 4) else train_rows
        for ctx, utt, emo, sarc, host, sub in items:
            uid_counter += 1
            target.append(
                Row(
                    previous=ctx,
                    reply=utt,
                    emotion=EMO_ID[emo],
                    sarcasm=int(sarc),
                    hostility=int(host),
                    source="event_synth",
                    group=f"ev_{gtag}",
                    uid=f"ev_{sub}_{uid_counter}",
                    subtype=sub,
                    earlier=(),
                )
            )
    return train_rows, cal_rows
