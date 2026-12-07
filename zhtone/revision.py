"""v0.2 preprocessing and learned residual heads. Legacy releases keep their own pipeline."""

import re

import numpy as np
from scipy.special import expit, logit, softmax

from .data import norm
from .phrases import QUOTE
from .sarcasm import lexical

MARKS = {
    "smile": ("含蓄微笑", ("🙂", "[微笑]")),
    "happy": ("开心笑", ("😊", "😄", "😃", "😁", "🥰", "[开心]", "[嘻嘻]")),
    "celebrate": ("庆祝", ("🎉", "🎊", "🥳", "[庆祝]", "[撒花]")),
    "joke": ("玩笑", ("🙃", "🐶", "[狗头]", "[doge]", "[二哈]")),
    "anger": ("生气", ("😡", "😠", "🤬", "[怒]", "[愤怒]")),
    "disgust": ("嫌恶", ("🤢", "🤮", "[吐]", "[恶心]")),
    "sad": ("难过", ("😢", "😭", "😞", "[泪]", "[悲伤]")),
    "fear": ("害怕", ("😨", "😱", "[害怕]")),
    "eye": ("白眼", ("🙄", "[白眼]")),
    "surprise": ("吃惊", ("😲", "😮", "[吃惊]")),
}
TO_MARK = {s: k for k, (_, symbols) in MARKS.items() for s in symbols}
SYMBOLS = re.compile(
    "|".join(re.escape(k) for k in sorted(TO_MARK, key=len, reverse=True)),
    re.IGNORECASE,
)


def bounded(t):
    return t if len(t) <= 12000 else t[:6000] + " " + t[-6000:]


def clean(t):
    """Isolate recognized affective symbols. Do not feed a spurious UNK to the old binary heads."""
    t = bounded(t)
    markers = []

    def take(m):
        markers.append(TO_MARK[m.group().lower()])
        return ""

    text = SYMBOLS.sub(take, t)
    # All supplementary CJK ideographs are OOV in the pinned vocabulary. Preserve other scripts.
    text = "".join(
        c
        for c in text
        if not (0x20000 <= ord(c) <= 0x323AF) and c not in "\ufe0e\ufe0f"
    ).strip()
    if not text and t.strip():
        text = " ".join(MARKS[m][0] for m in dict.fromkeys(markers)) or "。"
    return text, markers


def clip(ids, n):
    if len(ids) <= n:
        return ids
    head = n // 3
    return ids[:head] + ids[-(n - head) :] if n else []


def pack(tok, replies, previous, earlier, max_len=128):
    """Reserve distinct budgets, prefer immediate context, retain both ends of long turns."""
    if len(replies) != len(previous) or len(replies) != len(earlier) or max_len < 12:
        raise ValueError("Invalid input batch")
    if any(not isinstance(t, str) or not t.strip() for t in replies):
        raise ValueError("A nonempty reply is required")

    def pieces(ts):
        return tok(list(ts), add_special_tokens=False, verbose=False)["input_ids"]

    rs, ps = pieces(replies), pieces(previous)
    # Earlier evidence belongs to segment 1 like the immediate message; separators preserve boundaries.
    h1 = pieces([t[-1] if t else "" for t in earlier])
    h2 = pieces([t[-2] if len(t) > 1 else "" for t in earlier])
    out = []
    for r, p, h, g in zip(rs, ps, h1, h2):
        budget = max_len - 3
        rn = min(
            len(r),
            budget - min(len(p), budget // 3) - min(len(h) + len(g), budget // 6),
        )
        r = clip(r, rn)
        rem = budget - len(r)
        hist_budget = min(rem // 2, len(h) + len(g) + 2) if h else 0
        p = clip(p, rem - hist_budget)
        free = rem - len(p)
        hist = []
        for hh, alloc in ((h, (free * 2 // 3 if g else free)), (g, free)):
            take = min(alloc, free - len(hist)) - 1
            if hh and take > 0:
                hist = [*clip(hh, take), tok.sep_token_id, *hist]
        tail = hist + p
        ids = [tok.cls_token_id] + r + [tok.sep_token_id] + tail + [tok.sep_token_id]
        out.append((ids, [0] * (len(r) + 2) + [1] * (len(tail) + 1)))
    return out


def pat(words):
    return re.compile(words)


# Shared semantic features. Training determines which tasks they support and their weights.
ANGER = pat(
    r"愤怒|气愤|气炸|发火|生气|恼火|火大|火冒|怒火|冒火|暴怒|气[得死到坏疯]|气不过|咽不下这口气|受不了|受够|忍无可忍|忍不了|烦[死透]|欺人太甚|岂有此理|滚[!！。出去开远]|火气|火都上来"
)
DISG = pat(
    r"恶心|作呕|反胃|厌恶|嫌恶|恶臭|发臭|馊味|馊了|臭虫|令人不齿|看不下去|想吐|干呕|倒胃口|油腻腻|虫卵|发霉|蛆|黏糊糊|鄙夷|令人厌烦"
)
FEAR = pat(
    r"害怕|怕得|恐怖|恐惧|吓|心慌|好慌|担心|提心吊胆|发抖|不安|忐忑|紧张|后背发凉|心惊|心跳得|发怵"
)
PRAISE = pat(
    r"厉害|了不起|专业|敬业|周到|可靠|靠谱|棒|漂亮|细心|高明|真好|真行|好极|绝了|感谢|谢谢|多亏|高效|效率.{0,3}高|体贴|佩服|真是.{0,5}(?:快|强|准)|帮.{0,2}大忙|勇敢|高见|真有|有本事"
)
AGREE = pat(
    r"随(?:便|你)|你.{0,2}(?:开心|高兴|满意)就好|你.{0,4}慢用|你.{0,2}忙你的|呵呵|[您你]说.{0,4}对|都.{0,2}听你的|听[您你]的|那你来|你来.{0,2}好|习惯了|指望|行[吧呗]|对[，,、]?对|都是我.{0,3}(?:错|问题)|您请便|依你|你定[吧呗]"
)
HARM = pat(
    r"弄[坏丢错]|搞[砸错坏]|删.{0,5}(?:光|掉|干净|没|丢|了)|忘.{0,7}(?:交|带|备份|约|生日)|泡汤|作废|没赶上|迟到|停运|停摆|不还|失约|爽约|鸽了|报废|错过|赶不上|通宵|宕机|断网|没.{0,3}(?:解决|修好|响应|完成|处理|更新|消息|回复|备份|喝上)|摸鱼|白跑|白等|(?:等|拖|卡|磨蹭)了?.{0,7}(?:小时|个月|礼拜|天)|连.{0,8}都没|又得.{0,2}重|全丢|全没|发错|摔碎|付诸东流"
)
CONFLICT = pat(
    r"怪你|赖你|你.{0,4}(?:太敏感|玻璃心|想太多|提醒.{0,3}晚|负责|承担|不懂)|都怨|你应该|听我的|按我说|懒得改|没商量|重[做来写]|推[倒翻]|不许|就这么定|自己看着办|我说了算|别解释|没带钱|先帮我|临时.{0,7}(?:改|换|取消)|谁让你|算你的|不关我|不是我的错|少管|别矫情|甩锅|反正你"
)
CHOICE = pat(
    r"想吃|都可以|都行|选.{0,4}(?:哪|一个)|还是.{0,15}[?？]|你想|你喜欢|按你.{0,2}喜好|随你挑|你决定|一起|喜欢哪|听听.{0,3}意见"
)
REPAIR = pat(
    r"修好|找回|恢复|解决了|成功|及时|赶上了|帮.{0,3}好了|按时|如期|顺利|准时|不过.{0,12}(?:快|好)|后来.{0,8}(?:好|快)|已经.{0,5}好"
)
JAB = pat(
    r"盲目.{0,4}自信|(?:你|这|那).{0,6}(?:水平|年纪|岁数|学历|智商|认知|脑子).{0,12}(?:竟|也能|还敢|不容易|难得|不高|不需要|小众)|(?:不用|不太需要|不必|没带).{0,2}脑|替.{0,8}(?:老师|父母|同事).{0,6}(?:尴尬|难过|羞愧)|(?:开口|说话).{0,8}(?:暴露|露馅)|(?:浪费|糟蹋).{0,6}(?:人生|生命|时间)|(?:凑|堆|数).{0,4}(?:字数|字了)|滤镜.{0,8}(?:认不|没认)|(?:没文化|没常识).{0,3}(?:可怕|可悲)|(?:至少|唯一).{0,8}(?:胆量|勇气|字数|自信)|审美.{0,5}小众|(?:脑子|脑袋).{0,8}(?:捐|摆设|装饰)|难为你|才华.{0,7}(?:保密|隐藏)|(?:字|篇幅).{0,4}(?:确实|倒是).{0,3}(?:够|长|多)"
)
MEME = pat(
    r"建议.{0,7}(?:别|不要)建议|听君一席|真是.{0,8}(?:废话|笑话)|好一个|真不愧|大聪明|搁这.{0,3}搁这|如听一席|学废了|说了.{0,5}等于没说"
)
OFFER = pat(
    r"建议.{0,10}(?:补|加|改|调整)|可以.{0,6}(?:试|补|换|再|调整)|我们.{0,4}(?:一起|再)|感谢.{0,5}提醒|辛苦了|不同意|不赞成"
)
ABUSE = pat(r"傻[逼屄]|煞笔|他妈|去死|滚(?:开|蛋|远)|废物东西|畜生|脑残")
SELF = pat(r"我是|我真|我自己|怪我|我太|是我|我们俩")
DIRECT_ANGER = pat(
    r"(?:我|让人|简直|实在|真是|真的|真|已经|都|太|快|够|彻底|再也|[!！。]|^).{0,3}(?:忍无可忍|受够|气疯|气炸|气死|气得|气不过|气坏|火大|火冒三丈|烦透|烦死|恼火|咽不下这口气)|^(?:给我)?滚[!！。]*$"
)
DIRECT_DISG = pat(
    r"(?:看(?:着|了|见)|闻(?:着|到|了)|一闻|光看|光闻|瞧着).{0,5}(?:想吐|反胃|恶心|作呕|倒胃口)|(?:简直|太|真|直|实在|令人|让我|使人|好|极其).{0,2}(?:恶心|反胃|作呕|想吐|嫌恶)"
)
MEDICAL = pat(r"病历|症状|体检|检验|检查表|副作用|有无|是否出现|晕车|怀孕|肠胃炎")
NEGATED = pat(
    r"(?:没(?:有)?|并不|才不|一点也不|不再|从不|别再|不会|不要|别)(?:觉得|感到|那么|这么|再)?(?:生气|发火|恶心|反胃|害怕|紧张|想吐|担心)"
)


def indicators(reply, previous, older, marks):
    s = QUOTE.sub("", norm(reply))
    p = norm(previous)
    hist = " ".join(older)
    anger, disg, fear, pr, ag, hr, rep, jab, meme, off, abuse, selfref = [
        bool(rx.search(s))
        for rx in (
            ANGER,
            DISG,
            FEAR,
            PRAISE,
            AGREE,
            HARM,
            REPAIR,
            JAB,
            MEME,
            OFFER,
            ABUSE,
            SELF,
        )
    ]
    affect_text = NEGATED.sub("", s)
    medical = bool(MEDICAL.search(s))
    anger, disg, fear = (bool(rx.search(affect_text)) for rx in (ANGER, DISG, FEAR))
    if medical:
        disg = False
    if re.search("浪费.{0,6}(?:时间|生命|人生)", s) and not re.search(
        "你|您|人家|跟他|和他", s
    ):
        jab = False
    neg = lambda z: bool(HARM.search(z) or CONFLICT.search(z))
    prevbad = neg(p)
    prevgood = bool(REPAIR.search(p) or CHOICE.search(p))
    if prevbad and CONFLICT.search(p):
        prevgood = False
    histbad = neg(hist)
    # Only interpret conflict, failures or symbols as sarcasm evidence in combination with the reply.
    return np.array(
        [
            anger,
            disg,
            fear,
            pr,
            ag,
            hr,
            rep,
            jab,
            meme,
            off,
            abuse,
            selfref,
            pr and hr and not rep,
            ag and prevbad,
            ag and prevgood,
            pr and prevbad,
            pr and prevgood,
            ag and histbad,
            pr and histbad,
            jab and not off,
            pr and jab,
            off and not jab,
            abuse and not jab,
            ("joke" in marks or "eye" in marks) and (pr or ag or meme),
            bool(p),
            *[(k in marks) for k in MARKS],
            bool(DIRECT_ANGER.search(affect_text)),
            bool(DIRECT_DISG.search(affect_text)) and not medical,
            medical,
            bool(NEGATED.search(s)),
        ],
        dtype=np.float64,
    )


def pragmatic_X(C):
    # Sparse change to existing binary scores. Common ordinary text has no active update.
    return C[:, [7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]]


class Revision:
    def __init__(self, folder, meta):
        with np.load(folder / "revision.npz", allow_pickle=False) as z:
            self.w = dict(z)
        self.meta = meta

    def apply(
        self,
        F,
        replies,
        prev,
        older,
        marks,
        e,
        s,
        h,
        domain,
        social_replies=None,
        pragmatics=None,
    ):
        original_marks = marks
        if pragmatics is not None and domain != "weibo-irony":
            from .pragmatics import irony_mark

            # Ambiguous smiles in exaggerated praise should not inject literal joy.
            marks = [
                [k for k in m if k not in {"smile", "joke", "eye"}]
                if irony_mark(t, m)
                else m
                for t, m in zip(replies, marks)
            ]
        C = np.stack([indicators(*v) for v in zip(replies, prev, older, marks)])
        P = pragmatic_X(C)

        def updated(p, k):
            return expit(logit(np.clip(p, 1e-8, 1 - 1e-8)) + np.dot(P, self.w[k]))

        if domain != "weibo-irony":
            s = updated(s, "s")
        h = updated(h, "h")
        if domain == "weibo-irony":
            # A standalone irony scale does not supply a calibrated sarcasm covariate.
            sp = np.zeros_like(s)
        else:
            sp = s
        dense = np.column_stack(
            [F, C, sp, h, sp * C[:, 12], sp * C[:, 13], sp * C[:, 15], sp * C[:, 7]]
        )
        raw = (
            np.dot((dense - self.w["mean"]) / self.w["scale"], self.w["dense"])
            + lexical(replies, prev) @ self.w["lex"]
            + self.w["bias"]
        )
        # Residual blend chosen on development data. Original emotion scores provide a backstop.
        blend = self.meta["emotion_blend"][domain]
        e = softmax(
            (1 - blend) * np.log(np.maximum(e, 1e-12))
            + blend * raw / self.meta["temperature"],
            axis=1,
        )
        if social_replies is not None and domain == "social":
            s = social_replies.probabilities(F, replies, prev, s, C)
        if pragmatics is not None and domain != "weibo-irony":
            e, s, h = pragmatics.apply(replies, prev, original_marks, e, s, h)
        return e, s, h
