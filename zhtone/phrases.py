"""Chinese wording cues. Ambiguous readings are disclosed independently of calibrated flags."""

import re
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit

from .data import norm
from .sarcasm import lexical

# Include a surface cue only when it occurs outside direct quotations. These patterns are
# authored features. The classifier learns their coefficients from labeled examples.
ECHO = re.compile(
    r"(?:好[啦了]?[,、。!！～~\s]*){2,}|(?:行[啦了]?[,、。!！～~\s]*){2,}|(?:对[,、。!！～~\s]*){2,}"
)
OUTCOME = re.compile(
    r"(?:这下子?|这回|这次|这倒)(?:可|倒|算是|总算|真)?好(?:了|啦|喽|咯|了吧)?"
)
PRAISE = re.compile(
    r"(?:可真|还真|可太|真是|真够|真会|不愧是|好一个|真棒|真厉害|太棒了|好极了|干得漂亮)"
)
BAD = re.compile(
    r"(?:白(?:等|忙|跑|干)|泡汤|搞砸|黄了|完蛋|全没了|全丢了|又得重|重做|重来|错过|进不去|赶不上|作废|全毁|停摆|迟到|坏了|打不开|泡了汤|来不及)"
)
GOOD = re.compile(
    r"(?:修好|修复|恢复|找回|能用了|没事了|能用啦|赶上了|解决|成功|能打开|没丢|放心了|退烧|好起来|平安|不用重|不必重)"
)
DISMISS = re.compile(
    r"(?:对[,、。!！～~]*){2,}.{0,8}(?:你.{0,3}(?:都|最|永远).{0,2}对|全听你的|都听你的|就你.{0,2}懂)|你(?:高兴|开心)就好"
)
PUTDOWN = re.compile(
    r"(?:就凭你(?:[?!。,.]|.{0,3}(?:也配|还想|也想|也敢))|你也配(?!得上)|就你这(?:点|水平|脑子)|你也就这点|以你(?:的)?(?:水平|智商|脑子).{0,18}(?:就|已经|算).{0,5}(?:不错|难为|极限|不容易)|(?:难为你|难为您).{0,5}(?:居然|竟然|还)(?:会|能|知道|认得)|你(?:唯一|最大)的(?:贡献|优点).{0,10}(?:闭嘴|不来|不说话|走开))"
)
MOCK = re.compile(
    r"(?:我可?(?:真是|真|得)?谢(?:谢)?(?:谢)?(?:你|您)(?:全家|八辈祖宗)(?!(?:人)?(?:来|帮|支持|送|陪|为|专程))|听君一席话.{0,3}(?:如听|犹如)一席话|说了.{0,4}(?:跟|和|等于)没说(?:一样)?)"
)
QUOTE = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"')
METALANGUAGE = re.compile(
    r"(?:这句(?:话)?|这(?:个)?词|这(?:个)?说法).{0,5}(?:什么意思|怎么(?:读|翻译|理解)|有歧义)|(?:别|不要|别再)(?:再)?(?:对.{0,4})?(?:说|用).{0,20}"
)
LABELS = (
    "echo",
    "outcome",
    "echo_outcome",
    "setback_after_praise",
    "repair_after_praise",
    "dismissive",
    "putdown",
    "mock",
    "reported",
)
AMBIG = "Possible exasperation or sarcasm. The same words can express sincere relief. Wording alone does not resolve the tone."


def analyse(text):
    s = norm(text)
    # Punctuation separates clauses. Only pair an echo with an outcome in a short span.
    unquoted = QUOTE.sub(" ", s)
    meta = bool(METALANGUAGE.search(unquoted))
    t = "" if meta else unquoted
    e, o = ECHO.search(t), OUTCOME.search(t)
    echo = bool(e)
    outcome = bool(o)
    eo = bool(e and o and 0 <= o.start() - e.end() <= 7)
    praise = bool(o or PRAISE.search(t))
    good = bool(praise and GOOD.search(t))
    bad = bool(
        praise
        and BAD.search(t)
        and not re.search(
            r"(?:不用|不必|避免|没有|没再|幸好没)(?:再)?(?:重做|重来|错过|迟到|白跑|搞砸)",
            t,
        )
    )
    bits = (
        echo,
        outcome,
        eo,
        bad,
        good,
        bool(DISMISS.search(t)),
        bool(PUTDOWN.search(t)),
        bool(MOCK.search(t)),
        bool(s != unquoted or meta),
    )
    return bits


# These observations only request context. They do not change either numeric head.
BARE_PRAISE = re.compile(
    r"(?:真有你(?:的)?|(?:你|您)(?:可真|还真|可太)(?:行|厉害|聪明|有本事|是个人才|会说话)(?:了)?|(?:我)?(?:可真|真是)谢谢(?:你|您))"
)
BARE_LAUGH = re.compile(r"呵{2,5}")


def wording(text):
    _, _, eo, bad, good, dis, put, mock, _ = analyse(text)
    if not (eo or bad or good or dis or put or mock):
        bare = norm(text).strip(" 。.!！?？…~～,，").rstrip("啊呀呢哟哦呐")
        if BARE_PRAISE.fullmatch(bare):
            return {
                "reading": "ambiguous",
                "possible_tones": ["sincere praise", "mock praise", "sarcasm"],
                "evidence": "This short expression of praise can also be used to rebuke someone.",
                "source": "wording",
            }
        if BARE_LAUGH.fullmatch(bare):
            return {
                "reading": "ambiguous",
                "possible_tones": ["amusement", "dismissal", "sarcasm"],
                "evidence": "This written laugh can be friendly or dismissive.",
                "source": "wording",
            }
        return None
    if put:
        return {
            "reading": "possible_put_down",
            "evidence": "The wording belittles the person addressed.",
            "source": "wording",
        }
    if mock:
        return {
            "reading": "possible_mockery",
            "evidence": "A conventional expression can convey mock thanks or a dismissive comparison.",
            "source": "wording",
        }
    if bad and not good:
        return {
            "reading": "possible_sarcasm",
            "evidence": "Positive wording occurs alongside a setback in this message.",
            "source": "wording",
        }
    if good and not bad:
        return {
            "reading": "possible_literal_praise_or_relief",
            "evidence": "The message also describes a resolution or recovery.",
            "source": "wording",
        }
    if eo:
        return {
            "reading": "ambiguous",
            "possible_tones": ["exasperation", "sarcasm", "sincere relief"],
            "evidence": AMBIG,
            "source": "wording",
        }
    if dis:
        return {
            "reading": "ambiguous",
            "possible_tones": ["dismissal", "sarcasm", "literal agreement"],
            "evidence": "The agreement can be a way of ending the exchange.",
            "source": "wording",
        }
    return None


def features(replies):
    return sparse.hstack(
        [
            lexical(replies, [""] * len(replies)),
            sparse.csr_matrix(
                np.asarray([analyse(t) for t in replies], dtype=np.float64)
            ),
        ],
        format="csr",
    )


class Standalone:
    def __init__(self, folder, meta):
        self.meta = meta
        with np.load(Path(folder) / "standalone.npz", allow_pickle=False) as f:
            self.w = {k: f[k] for k in f.files}

    def probabilities(self, F, replies):
        X = features(replies)
        out = []
        for k in ("sarcasm", "hostility"):
            z = (
                np.einsum("ij,j->i", F, self.w[k + "_dense"])
                + X @ self.w[k + "_text"]
                + self.w[k + "_bias"].item()
            )
            a, b = self.meta[k]["platt"]
            out.append(expit(a * z + b))
        return tuple(out)
