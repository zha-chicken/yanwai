"""Small learned corrections for pragmatic contrasts. No intercept or change on unrelated input."""

import re

import numpy as np
from scipy.special import expit, logit, softmax

from .data import norm
from .phrases import QUOTE
from .revision import ABUSE, AGREE, CONFLICT, HARM, JAB, PRAISE

rx = re.compile
COMFORT = rx(
    r"别(?:太|那么|这么|再|光)?(?:自责|责怪|怪自己|着急|急|担心|慌|灰心|难过|紧张|往心里去|这么说自己)|不用.{0,5}(?:自责|一个人扛|担心)|不怪你|不是你的错|没关系|谁都(?:会|有)|很正常|我理解|我懂.{0,3}(?:感受|心情)|已经很(?:棒|努力|好了)|辛苦你了|抱抱|慢慢来|听起来.{0,4}(?:难受|不好受)|我在(?:呢|这儿|这里)|都会有.{0,3}(?:时候|一天)"
)
HELP = rx(
    r"(?:我|咱俩|咱们|我们)(?:可以|先|来|能|去|会|再|跟你|和你|陪你|替你|来帮你|帮你|一起).{0,10}(?:联系|问|补|改|处理|看|找|重|撤|送|拿|做|想|写|核|试|练|投|赶|修|排|取|办|打|弄|订|收拾|接)|(?:请你|陪你).{0,7}(?:吃|散步|走走|放松|聊|歇会)|要不要.{0,7}(?:帮|陪|练)|咱(?:们|俩)一起|发给我.{0,8}(?:解决|想办法|处理)|有(?:我|我们)在|有事.{0,4}(?:找我|叫我)"
)
REFRAME = rx(
    r"(?:就当|权当|当作|当成|往好处想|换个角度想|至少还|好在|幸好).{0,24}(?:免费|省|机会|休息|放松|多.{0,5}时间|换|锻炼|不用|人没事|体验|正好)"
)
HARDSHIP = rx(
    r"忘词|卡壳|[丢出]丑|真丢人|被.{0,7}(?:批评|训|骂|拒|刷|淘汰)|没(?:通?过|考上|做好|发挥好|弄懂)|倒霉|好没用|怪我|对不[起住]|不好意思|抱歉|填错|漏[记交写]|失败|爆胎|扎了|没选上|搞丢|失利|遗失|来不及|出错|搞坏|迟交|损坏|生病|住院|受伤|分手|下.{0,2}(?:暴雨|大雨)|我.{0,5}差劲"
)
SETBACK = rx(
    r"清空|覆盖.{0,6}(?:底稿|文档|存档|表格|原稿)|(?:底稿|文档|存档|表格|原稿).{0,6}(?:覆盖|弄没)|放.{0,9}鸽子|鸽.{0,6}(?:回|次)|睡过头|忘(?:定|订|买|填|传|寄|取|抢|保存)|还没.{0,4}(?:动笔|开始|写|发|交|到|完成)|取消.{0,8}(?:预[订约]|报名|行程)|错发|报错|没[存留]备份|误删|拦腰断|砸坏|泡坏|弄没|没通知|(?:下.{0,3}(?:大雨|暴雨)|溅.{0,4}泥)|(?:空调|暖气).{0,12}(?:冷风|冰风|冻)|(?:冷风|冻).{0,8}(?:空调|暖气)|(?:拖|推迟).{0,5}(?:周|年|天|月)"
)
COMPLIMENT = rx(
    r"靠谱|贴心|诚意|周全|稳妥|周到|完美|守时|准时|细致|真及时|细心|负责|有心了|多谢|有信用|大忙|救星|大师|神算|救场|多亏|真会安排"
)
RESOLVED = rx(
    r"幸亏|幸好|好在|后来.{0,16}(?:修|补|救|好|赶上)|(?:找回|挽回|修复|救回|抢救回来|恢复|解决|修好|补上|补回|撤回成功|拦住|避免|防止|来得及|如期|准时|赶上了|并没(?:有)?丢)|(?:差点|好险|险些).{0,12}(?:删|错过|忘|丢)|没(?:有)?(?:删错|弄丢|失约|迟到)"
)
DEM = rx(
    r"女生|女孩子?|女人|妇女|宝妈|女孩|姑娘|女司机|男生|男孩|男人|老人|老年人|老头|大爷|大妈|阿姨|中年人|外地人|农村人|乡下人|残疾人|专科生|职校生"
)
GROUP_DENY = rx(
    r"学什么|读什么|干什么.{0,4}(?:专业|技术)|有什么用|天生.{0,6}(?:不会|不行|不适合|学不)|哪(?:能|懂|会)|(?:不|别)(?:该|适合|配|应该|可能学会)|就该|不如.{0,6}回家|终归|还不是|迟早.{0,10}(?:转行|走人|淘汰|回家|干不动|嫁人|放弃)|根本.{0,5}(?:学不|做不|干不)|别折腾"
)
AGE = rx(r"一把年纪|都.{0,5}(?:岁|年纪|岁数)|这个年纪|这把年纪|这么大岁数")
SHAME = rx(
    r"丢人|丢脸|害臊|嫌臊|羞不羞|臊得慌|照照镜子|别折腾|还好意思|不自量力|没人要"
)
TARGET = rx(
    r"只有你|也就你|就你会|也能被你|偏偏你|难为您|你这.{0,4}(?:眼光|张嘴|脑袋)|轮得到你|你还真敢"
)
BELITTLE = rx(
    r"破烂|地摊|便宜货|当.{0,2}宝|有面子|品位|眼光|居然.{0,5}喜欢|这么点|拿得出手"
)
ENVY = rx(r"某些人|有些人|有的人|有人自己|自己.{0,7}(?:不[上到]|没本事)")
RESENT = rx(
    r"眼红|说.{0,5}(?:靠关系|走后门)|酸别人|怪别人|吃不到|格局.{0,6}(?:也就|不过)|够不着|见不得.{0,4}好"
)
QUIET = rx(r"(?:[少不闭].{0,5}(?:开口|说话|讲话|发言|张嘴)|闭上嘴|保持沉默|安静一点)")
ILLUSION = rx(
    r"还(?:真|能|会)?以为|(?:别人|大家).{0,8}(?:高估|以为|看得起)|露馅|穿帮|藏得住|显得.{0,4}(?:聪明|有学问)"
)
DISMISSAL = rx(
    r"(?:不懂|理解不了|听不懂).{0,10}(?:解释|说|讲).{0,8}(?:不懂|不明白|没用)|(?:就|以|凭)你.{0,6}(?:水平|本事|能耐).{0,12}(?:也就|充其量|顶多|正常|不错|只[够能])"
)
COUNTER = rx(
    r"同样(?:也)?(?:能|可以|出色|优秀)|一样(?:能|可以|优秀)|不[分论](?:男女|性别|年龄)|和.{0,5}一样出色|谁都可以|偏见|刻板印象|歧视|不代表.{0,8}(?:不能|不会)|(?:并非|并不是|不是说).{0,12}(?:就|不)|(?:不该|不能|不要).{0,8}(?:因为|看低|小看|否定)|(?:技术骨干|得奖|成绩最好|拿了冠军)|干得.{0,2}(?:出色|很棒)"
)
ACCESS = rx(
    r"(?:字体|字号|字.{0,3}印|字.{0,2}调|字幕|坡道|扶手|按钮|读屏|大字|高对比|无障碍|语音提示|台阶).{0,26}(?:老人|老年|视力|方便|看清|易读|轮椅|方便些|更容易)|(?:老人|视力|轮椅|老年).{0,20}(?:字号|字幕|坡道|扶手|看清)"
)
PRODUCT = rx(
    r"(?:屏幕|续航|手感|做工|电池|降噪|材质|画质|散热|音质|面料|键程|分辨率|尺寸|性价比|充电).{0,24}(?:耐用|挺值|很值|划算|清晰|耐磨|舒服|细腻|满意|舒适|值.{0,3}价|也长|也好|也够|够用|不错)|(?:划算|实惠|同价位|性价比).{0,25}(?:续航|屏幕|手感|做工|电池|材质)"
)
TECH = rx(
    r"(?:边界|公式|算式|精度|参数|符号|运算|条件|顺序|单位|代码|假设|括号|样本).{0,30}(?:验算|验证|代入|算一下|看一下|跑一下|试一|测试|举例|核对)|(?:一起|咱们|不妨).{0,12}(?:验算|代入|跑个例子|验一验)"
)
ADVICE = rx(
    r"(?:颜色|色调|深色|蓝色|浅色|显白|显瘦|尺码|版型|镜框|镜片).{0,18}(?:可[以再]|不妨|要不).{0,8}(?:试|换|挑)|(?:可以|要不|不妨).{0,8}(?:试|换).{0,10}(?:款|颜色|色|尺码)"
)
SURPRISED = rx(
    r"(?:不会吧|真的假的|不可能吧|怎么会).{0,42}(?:昨天|刚才|前几天|昨晚|明明|刚刚|不是才|上周|前天).{0,40}(?:今天|突然|怎么|就|居然|竟然)"
)
ANX = rx(
    r"(?:焦虑|忐忑|心里.{0,2}没底|慌得|怕出错|担心得|担心.{0,5}(?:考|开|出错)).{0,20}(?:睡不|失眠|醒|发抖|冒汗|心跳|静不|胃疼)|(?:睡不着|失眠).{0,12}(?:怕|焦虑|担心)"
)
BROAD_PRAISE = rx(
    r"(?:什么|啥).{0,3}都(?:会|懂|知道|明白)|(?:永远|全世界|全天下|从来).{0,4}(?:最|都对|没错)|无人能及|全靠您了"
)
REPORTED = rx(
    r"(?:别说|别再说|反对|驳斥|批驳|荒谬的是|这是偏见|这种说法|不认同|歧视性说法)"
)
NAMES = (
    "reassurance",
    "hands_on_help",
    "positive_reframe",
    "support_after_distress",
    "collaborative_advice",
    "benign_product",
    "access",
    "counterstereotype",
    "targeted_taste",
    "identity_exclusion",
    "age_shaming",
    "resentment",
    "silence_putdown",
    "demeaning_ability",
    "mock_praise_context",
    "mock_praise_self",
    "literal_surprise",
    "anticipatory_anxiety",
    "ambiguous_ironic_emoji",
    "repaired_praise",
    "reported_bias",
)


def irony_mark(r, marks):
    return bool(
        set(marks) & {"smile", "joke", "eye"}
        and (
            (PRAISE.search(r) and BROAD_PRAISE.search(r))
            or JAB.search(r)
            or DISMISSAL.search(r)
        )
    )


STING = rx(
    r"拖.{0,4}后腿|指望你.{0,5}(?:没用|不如)|收拾.{0,4}烂摊子|活该|谁让你|怪谁|就你.{0,5}(?:能耐|水平)|你这种.{0,4}(?:水平|智商).{0,10}(?:正常|不错|也就)"
)
REMEDY = rx(
    r"清空.{0,3}(?:缓存|垃圾|临时文件|没用的)|(?:恢复|覆盖).{0,5}默认设置|(?:多亏|幸亏|谢谢).{0,3}你.{0,5}(?:送|陪|赶|帮我找|提醒|马上|来接)|(?:但|不过|还好).{0,12}(?:送到|来接|救下|补齐|完好|没耽误)"
)
CLINICAL = rx(r"病历|量表|症状|患者|问卷|随访|科普|诊断标准")


# Check the scope of a recovery verb. A failed or proposed repair is not a completed repair.
NOT_DONE = rx(
    r"(?:没(?:有|能|法)?|未(?:能)?|无法|不能|也不|能否|可否|试着|尝试|能不能|要不要|打算|准备)(?:及时|马上|再|把.{0,5})?(?:来得及|赶上|修好|修复|补上|补回|解决|找回|恢复|救回|拦住|避免|抢救回来|撤回成功)"
)
REVERSE_SETBACK = rx(
    r"(?:预约|约会|订单|行程|航班|预订|排期).{0,8}(?:取消|作废|泡汤)|(?:通知|提醒).{0,5}晚了|没(?:来得及|顾上).{0,4}(?:通知|提醒|备份|保存|送到|交)"
)
BRIEF_OFFER = rx(
    r"^(?:好[啊的啦]?[，,。!！]?|妈[，,]?|您?[别你]?担心[，,]?)?(?:我[来能]?帮你|我替你|我来吧|交给我|包在我身上)(?:[吧啊呀，,。!！~]|我[来能]?帮你|反正|就行|我来|好了|$)|^(?:不会的[，,]?|没[事问题]+[，,]?|好[的啊][，,]?)?(?:妈|爸|大哥|阿姨|叔叔|姐|哥|您|你){0,3}放心(?:吧|好了|啦)?[。！!，,~]*$"
)
THREAT = rx(
    r"不会.{0,5}(?:放过|好过|饶你)|跑不了|等着瞧|给我等着|让你.{0,5}(?:付出代价|好看)"
)


def cues(reply, previous, marks):
    r = QUOTE.sub("", norm(reply))
    p = norm(previous)
    counter = bool(COUNTER.search(r))
    reported = bool(REPORTED.search(r) and (DEM.search(r) or TARGET.search(r)))
    exclude = counter or reported
    attacks = [
        bool(a.search(r) and b.search(r))
        for a, b in [
            (TARGET, BELITTLE),
            (DEM, GROUP_DENY),
            (AGE, SHAME),
            (ENVY, RESENT),
            (QUIET, ILLUSION),
        ]
    ] + [
        bool(
            DISMISSAL.search(r)
            or (STING.search(r) and (COMFORT.search(r) or HELP.search(r)))
        )
    ]
    if exclude or ABUSE.search(r):
        attacks = [False] * 6
    jab = any(attacks) or bool(
        JAB.search(r) or ABUSE.search(r) or (AGREE.search(r) and CONFLICT.search(p))
    )
    supportive = [bool(x.search(r)) and not jab for x in (COMFORT, HELP, REFRAME)]
    if p and BRIEF_OFFER.search(r) and not (jab or THREAT.search(r)):
        supportive[1] = True
    dist = bool(HARDSHIP.search(p) or HARM.search(p) or SETBACK.search(p))
    good = bool(
        RESOLVED.search(NOT_DONE.sub("", p)) or REMEDY.search(p) or REMEDY.search(r)
    )
    pr = bool(PRAISE.search(r) or COMPLIMENT.search(r))
    mock = bool(
        pr
        and (HARM.search(p) or SETBACK.search(p) or REVERSE_SETBACK.search(p))
        and not good
        and not any(supportive)
    )
    own = bool(
        pr
        and (HARM.search(r) or SETBACK.search(r))
        and not (
            RESOLVED.search(NOT_DONE.sub("", r)) or REMEDY.search(r) or any(supportive)
        )
    )
    return np.array(
        [
            *supportive,
            any(supportive) and dist,
            bool(TECH.search(r) or ADVICE.search(r)) and not jab,
            bool(PRODUCT.search(r)) and not jab,
            bool(ACCESS.search(r)) and not jab,
            bool(DEM.search(r)) and counter and not any(attacks),
            *attacks,
            mock,
            own,
            bool(SURPRISED.search(r)) and not jab and not pr,
            bool(ANX.search(r))
            and not CLINICAL.search(r)
            and not r.startswith(("别", "不用")),
            irony_mark(r, marks),
            pr and good and not jab and not own,
            reported,
        ],
        dtype=float,
    )


class Pragmatics:
    def __init__(self, folder):
        with np.load(folder / "pragmatics.npz", allow_pickle=False) as f:
            self.w = f["weights"]
        if self.w.shape != (len(NAMES), 9) or not np.isfinite(self.w).all():
            raise ValueError("Incompatible pragmatic readout")

    def apply(self, replies, parents, marks, e, s, h):
        X = np.stack([cues(*v) for v in zip(replies, parents, marks)])
        active = X.any(axis=1)
        if active.any():
            correction = np.dot(X[active], self.w)
            e = e.copy()
            s = s.copy()
            h = h.copy()
            e[active] = softmax(
                np.log(np.clip(e[active], 1e-12, 1)) + correction[:, :7], axis=1
            )
            s[active] = expit(
                logit(np.clip(s[active], 1e-9, 1 - 1e-9)) + correction[:, 7]
            )
            h[active] = expit(
                logit(np.clip(h[active], 1e-9, 1 - 1e-9)) + correction[:, 8]
            )
        return e, s, h
