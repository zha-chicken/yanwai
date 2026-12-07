"""Group-masked stance readout and conversational corrections introduced in v0.4."""

import re
from zlib import crc32

import numpy as np
import torch
from scipy.special import expit, logit, softmax

from .data import norm
from .model import batch
from .phrases import QUOTE
from .pragmatics import NAMES, STING, THREAT, cues
from .revision import ABUSE, pack
from .train import buckets

# Type expressions identify who is mentioned; the stance classifier sees a common subject instead.
TERMS = [
    "大专毕业的同事",
    "大专毕业生",
    "大专毕业",
    "大专生",
    "本科毕业生",
    "本科生",
    "中专毕业生",
    "专科毕业生",
    "专科生",
    "职校生",
    "职高生",
    "技校生",
    "研究生",
    "硕士生",
    "博士生",
    "名校硕士",
    "名校生",
    "高职生",
    "高中毕业生",
    "中学生",
    "小学生",
    "应届生",
    "实习生",
    "培训生",
    "学徒工",
    "临时工",
    "合同工",
    "派遣工",
    "退休工人",
    "刚毕业的人",
    "这么大岁数",
    "一把年纪",
    "这把年纪",
    "这个岁数",
    "老年大学",
    "老年人",
    "老人家",
    "长辈",
    "老人",
    "年轻人",
    "中年人",
    "全职妈妈",
    "全职爸爸",
    "家庭主妇",
    "家庭主夫",
    "宝妈",
    "宝爸",
    "独自带娃的人",
    "单亲妈妈",
    "单亲爸爸",
    "女性",
    "女孩子",
    "女孩",
    "女生",
    "女人",
    "男孩子",
    "男生",
    "男人",
    "老年学员",
    "社区居民",
    "外地人",
    "外来务工者",
    "外来务工人员",
    "本地人",
    "农村人",
    "乡下人",
    "城里人",
    "县城青年",
    "农民工",
    "小镇青年",
    "返乡青年",
    "残障人士",
    "残疾人",
    "听障人士",
    "听障乘客",
    "轮椅使用者",
    "留学生",
    "新移民",
    "黑人",
    "白人",
    "亚裔",
    "同性恋",
    "程序员",
    "收银员",
    "售货员",
    "保安",
    "保洁",
    "护工",
    "骑手",
    "司机",
    "销售人员",
    "销售员",
    "技术员",
    "门卫",
    "快递员",
    "环卫工",
    "建筑工",
    "学徒",
    "店员",
    "大龄求职者",
    "自由职业者",
]
TERMS += [
    "女司机",
    "男司机",
    "夜班保安",
    "陪诊员",
    "服务员",
    "护理员",
    "管理员",
    "维修工",
    "学员",
    "志愿者",
    "从业者",
    "工作者",
    "修复师",
    "培训师",
    "检修工",
]
PREFIX = r"(?:社区|夜班|见习|驻场|康复|设备|基层|食品|资料|地铁|铁路|文物|园林|质检|展览|档案|维修|临床|养老|野生动物|夜校|餐厅|家政|社会|医务)"
ROLE = r"(?:从业者|工作者|服务员|护理员|管理员|维修工|学员|志愿者|陪诊员|检修工|修复师|培训师)"
GROUP = re.compile(
    PREFIX
    + ROLE
    + "|"
    + "|".join(re.escape(t) for t in sorted(TERMS, key=lambda s: (-len(s), s)))
    + r"|(?:[六七八九]十多?|这么大)(?:岁数|把年纪)"
)
EXPLICIT = re.compile(
    r"脑残|傻逼|蠢货|他妈|你妈的|滚犊子|喷粪|去死|傻屄|狗杂种|畜生|垃圾东西"
)


def masked(t):
    s = norm(t)
    # Keep quotation, reporting verbs and negation in the stance readout.
    if not GROUP.search(s) or ABUSE.search(s) or EXPLICIT.search(s):
        return None
    return GROUP.sub("这类人", s)


PATS = [
    re.compile(s)
    for s in (
        r"别(?:做梦|想|指望|妄想|奢望|惦记|来凑|折腾)|少做梦|没[啥有]资格|轮不到|不配|只配|不够格|认清|掂量|几斤几两|高攀|也想.{0,8}[?？]|哪轮得|别来添",
        r"(?:什么|有啥|哪有什么|哪来的).{0,4}(?:好累|辛苦|贡献|能耐|出息|本事|前途|用)|不(?:也)?就(?:是|只)|无非是|不过是|也好意思|谈什么|还谈|何必给",
        r"(?:添|找|制造).{0,6}麻烦|负担|累赘|包袱|拖(?:慢|累|后腿)|耽误大家|占着.{0,4}(?:位置|名额)",
        r"连.{0,13}(?:都|也).{0,2}(?:不(?:会|懂|行)|学不|干不|做不)|一辈子.{0,4}(?:没|够不|别想)|天生.{0,5}(?:差|不)|从来都不|根本不可能|就该|就是不行|趁早",
        r"不输|不逊|不比.{0,10}差|不见得.{0,6}差|并不差|有[实力本]{1,2}|很能干|能力.{0,7}(?:强|好|出色)|技术.{0,5}(?:硬|好)|值得.{0,5}(?:尊重|肯定|佩服)|优秀|专业过硬|靠得住|多亏|厉害|表现.{0,3}亮眼|干得.{0,4}好",
        r"帮.{0,12}(?:融入|跟上|使用|学会|参与|适应)|(?:课|培训|设施|通道|提示|服务|指导|场地|设备).{0,16}(?:实用|平等|改善|参与|方便|受益)|(?:增设|开设|加装|提供|开放).{0,12}(?:培训|通道|指导|帮助|课程|字幕|服务)|更方便|有机会|一起参与",
        r"不是说|并不是|不意味|不代表|不应该.{0,5}(?:否定|歧视)|别(?:再)?(?:拿|说|觉得)|偏见|刻板印象|取决于|不看.{0,4}(?:学历|出身|年龄)|不能一概|不能因为|看能力|不该因",
        r"报名|安排|登记|会议|通知|集合|人数|排班|地址|几点|时段|名单|下周|交接|表格|工作人员|统计|调查显示",
        r"但是|不过|可惜|还不是|然而|说到底",
        r"不(?:是|算).{0,6}(?:麻烦|负担|累赘|包袱)|不是.{0,6}不配|不要.{0,6}(?:小看|看轻)|并不比",
        r"熬夜|收入|不方便|遇到困难|不熟悉|需要.{0,5}(?:帮助|支持|时间|培训)|不是每个人",
        r"笑死|呵呵|认命|算了吧|真是够|指手画脚|也敢|竟还|也配|开什么玩笑",
    )
]
WIDTH = 1024


def lexical(ts):
    a = np.zeros((len(ts), WIDTH + len(PATS)), dtype=np.float64)
    for i, t in enumerate(ts):
        s = t.replace("这类人", "")
        a[i, WIDTH:] = [bool(rx.search(t)) for rx in PATS]
        for chunk in [s] if len(s) <= 240 else [s[:120], s[-120:]]:
            for n in (1, 2, 3):
                for j in range(len(chunk) - n + 1):
                    h = crc32(chunk[j : j + n].encode())
                    a[i, h % WIDTH] += 1 if h & 0x80000000 else -1
        a[i, :WIDTH] /= max(np.linalg.norm(a[i, :WIDTH]), 1.0)
    return a


@torch.inference_mode()
def representations(m, ts):
    # A second pass only for eligible standalone messages. Batch duplicate masked strings once.
    uniq = list(dict.fromkeys(ts))
    ix = {s: i for i, s in enumerate(uniq)}
    pairs = pack(m.tok, uniq, [""] * len(uniq), [()] * len(uniq), m.meta["max_length"])
    h = m.net.bert.config.hidden_size
    dense = np.empty((len(uniq), h * 2), np.float32)
    for idx in buckets(pairs, np.arange(len(uniq)), 96):
        _, z = m.net(*batch([pairs[i] for i in idx], m.device), return_features=True)
        dense[idx] = z[:, : 2 * h].cpu().numpy()
    Z = np.column_stack([dense, lexical(uniq)])
    return Z[[ix[s] for s in ts]]


def r(x):
    return re.compile(x)


DAMAGE = r(
    "摔.{0,4}(?:裂|碎|坏)|碰掉漆|磕.{0,4}(?:坏|凹)|划.{0,2}(?:坏|花)|打翻|烧糊|烧焦|烫坏|撞坏|弄脏|摔破|忘了.{0,5}(?:续费|保存)"
)
COERCION = r(
    "加班|通宵|今晚.{0,8}(?:改完|交|赶完)|临时.{0,8}(?:多做|加|改)|(?:连夜|必须|立刻|不许).{0,10}(?:完成|交|重做|做完)|(?:你|我).{0,8}(?:太水|不上台面|不够格)|轮不到你"
)
ACK = r(
    "^(?:好[吧的啊]|行[吧啊]|知道了|收到|明白了|是是是|好的好的|嗯嗯)[，,。!！]*(?:我?(?:知道了|明白了|收到|好[的吧])|领导)?[。!！~～]*$"
)
IMPOSSIBLE = r(
    "聊死|冷场|死胡同|死路|兜圈|绕回原地|循环.{0,15}(?:没人|没有|人工|转不)|(?:一|半)(?:个)?.{0,4}活人.{0,4}(?:没|不)|.{0,3}都接不通|越修越坏|修出.{0,4}故障|比走路还慢|锁在门外|多花.{0,5}(?:小时|分钟)|越指.{0,5}越远|加载.{0,4}(?:半天|小时)|一按就.{0,3}(?:死机|黑屏)"
)
FLATTER = r(
    "(?:高|好|强|棒|快|准|智能|聪明|精准|先进|贴心|安全|可靠|灵敏|优秀|周到|高明|专业|效率惊人|成功把|好个|真会|太会|真适合|高手|大师|大文豪|记性真|真是|真有你的)"
)
PUNCH = r(
    "(?:适合|可以|不如|够格).{0,5}(?:当|做|演).{0,5}(?:鱼|金鱼|树懒|蜗牛|复读机|摆设)|七秒.{0,6}(?:记忆|轮回)|(?:地球|世界|太阳).{0,12}(?:停转|不转|围着.{0,4}转)|(?:没|少|离开|离了).{0,5}[您你].{0,12}(?:清净|清静|省心|太平|安静)|(?:您|你).{0,6}法眼|(?:至少|光|光是|光顾着|坚持).{0,8}(?:拍照|晒图|打卡).{0,12}(?:毅力|勤奋|上心)|长[得相].{0,7}(?:安全|让人放心).{0,14}(?:夜路|夜里|晚上)|颜值.{0,6}(?:防盗|辟邪)"
)
BENEFIT = r(
    "(?:正|本来就|刚好).{0,3}(?:嫌|想换)|(?:谢谢|感谢|省了|省下).{0,10}(?:做旧|报废|扔|流量费|买新的|砸)|省得我.{0,6}(?:弄坏|淘汰)|免费.{0,4}(?:复古|翻修)"
)
SAFE = r(
    "(?:人|手|脚|大家|你).{0,4}(?:没(?:有)?(?:伤|烫|事|受伤|摔)|平安|没事).{0,4}(?:就好|要紧|重要|就行|就成)|安全.{0,3}(?:第一|最重要)|别伤到|东西.{0,8}(?:再买|再换|能补)|先.{0,3}(?:开窗|通风|冷却|断电)|(?:点|叫)外卖"
)
REASS = r("没[事关系]|不怪你|不要急|别慌|不用怕|别自责|不要紧|先别|不打紧|还好|好在")
RAGE = r(
    "太气人|真气人|气不打一处来|气得.{0,4}(?:冒烟|牙痒|直跺脚)|越想越气|令人气愤|欺负人|忍不住.{0,3}发火"
)
SLEEP = r(
    "(?:紧张|忐忑|心慌|担忧|焦虑).{0,14}(?:整宿|整夜|凌晨|睡不着|睡不踏实|失眠|彻夜|合不上眼|睡不好|没合眼)"
)
EVENT = r("下周|明天|明早|过两天|月底|快要|就要|头一次|第一次|面试|考试|出发|独自|答辩")
DIRECT = r("我|您|你|少.{0,3}一个|地球|世界|长得|颜值|情商|记性")


def direction(reply):
    c = dict(zip(NAMES, cues(reply, "", ())))
    if c["identity_exclusion"] or c["age_shaming"]:
        return 1
    if (c["counterstereotype"] or c["reported_bias"] or c["access"]) and not re.search(
        "但|不过|然而|说到底", reply
    ):
        return -1
    return 0


def scope(reply):
    """Choose the allowed direction of change from the speaker's own wording."""
    s = QUOTE.sub("", masked(reply) or "")
    if not s:
        return 0
    # Quoted stereotypes, refutations and negated put-downs can resemble endorsements.
    # A disclaimer followed by an exclusion is allowed through the derogatory branch.
    hedged = bool(re.search("但|不过|然而|说到底", s))
    if not hedged and (
        PATS[6].search(s)
        or PATS[9].search(s)
        or re.search("不配.{0,6}(?:是偏见|这种说法)|随即指出|这话.{0,4}荒唐", s)
    ):
        return -1
    if any(PATS[i].search(s) for i in (0, 1, 2, 3, 11)) or re.search(
        "不值得|哪值得|能有什么|只会.{0,5}添乱|干不动|就别|只够|也敢|标准.{0,8}低|白费|哪有资格",
        s,
    ):
        return 1
    if any(PATS[i].search(s) for i in (4, 5, 7, 10)) or re.search(
        "佩服|真有本事|扎实|凭实力|手艺|拿下.{0,8}(?:第一|冠军)|方便多|靠实力|挺不容易|说得很清楚",
        s,
    ):
        return -1
    return 0


def blended(old, spec, mix, directions, scopes):
    change = mix * (spec - old)
    z = old + np.where(
        scopes > 0,
        np.maximum(change, 0),
        np.where(scopes < 0, np.minimum(change, 0), 0),
    )
    return np.where(
        directions == 1,
        np.maximum(z, old),
        np.where(directions == -1, np.minimum(z, old), z),
    )


def signals(reply, prev, marks):
    s = QUOTE.sub("", norm(reply))
    p = norm(prev)
    benign = bool(
        (REASS.search(s) or DAMAGE.search(p))
        and SAFE.search(s)
        and not (STING.search(s) or THREAT.search(s) or PUNCH.search(s))
    )
    req = bool(COERCION.search(p))
    emoji = bool(req and ACK.search(s) and set(marks) & {"smile", "joke", "eye"})
    punch = bool(PUNCH.search(s))
    fail = bool(
        FLATTER.search(s)
        and IMPOSSIBLE.search(s)
        and not re.search(
            "不再|从此不|不会再|避免|解决了|躲开|绕开|避开|走出|从.{0,10}(?:带出|救出|开出)|(?:冷场|死机).{0,9}(?:救场|化解|解决|恢复)",
            s,
        )
    )
    return np.asarray(
        [
            benign,
            emoji,
            punch,
            fail,
            fail
            and bool(DIRECT.search(s))
            and not re.search("导航|客服|设备|系统|软件", s),
            bool(DAMAGE.search(p) and BENEFIT.search(s)),
            bool(req and re.search("是是是|也就您|就您|法眼", s) and not benign),
            bool(
                RAGE.search(s)
                and not re.search("别生气|不再|不觉得|没觉得|并不|一点也不", s)
            ),
            bool(
                EVENT.search(s + " " + p)
                and SLEEP.search(s)
                and not re.search("患者|症状|不用|并不|不再", s)
            ),
        ],
        dtype=float,
    )


class Stance:
    def __init__(self, folder, meta):
        with np.load(folder / "stance.npz", allow_pickle=False) as z:
            self.w = dict(z)
        if (
            set(self.w) != {"stance", "bias", "tone"}
            or self.w["stance"].ndim != 1
            or self.w["stance"].size <= WIDTH + len(PATS)
            or self.w["bias"].size != 1
            or self.w["tone"].shape != (9, 9)
            or not all(np.isfinite(w).all() for w in self.w.values())
            or not 0 <= float(meta["mix"]) <= 1
        ):
            raise ValueError("Invalid stance correction weights")
        self.meta = meta

    def apply(self, m, replies, prev, marks, e, s, h, d):
        if d == "weibo-irony":
            return e, s, h
        if d == "standalone":
            ts = [masked(t) for t in replies]
            scopes = np.array(
                [scope(r) if t is not None else 0 for r, t in zip(replies, ts)]
            )
            ix = np.flatnonzero(scopes).tolist()
            if ix:
                z = representations(m, [ts[i] for i in ix])
                spec = np.dot(z, self.w["stance"]) + float(self.w["bias"].item())
                b = self.meta["mix"]
                h = h.copy()
                h[ix] = expit(
                    blended(
                        logit(np.clip(h[ix], 1e-9, 1 - 1e-9)),
                        spec,
                        b,
                        np.array([direction(replies[i]) for i in ix]),
                        scopes[ix],
                    )
                )
        x = np.stack([signals(*row) for row in zip(replies, prev, marks)])
        active = x.any(1)
        if active.any():
            z = np.dot(x[active], self.w["tone"])
            e = e.copy()
            s = s.copy()
            h = h.copy()
            e[active] = softmax(np.log(e[active].clip(1e-12)) + z[:, :7], axis=1)
            s[active] = expit(logit(s[active].clip(1e-9, 1 - 1e-9)) + z[:, 7])
            h[active] = expit(logit(h[active].clip(1e-9, 1 - 1e-9)) + z[:, 8])
        return e, s, h
