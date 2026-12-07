"""Blind Suite H Evaluator: Narrative `context + event` mode (user's 22-row CSV + 22 benign controls + 4 profanity controls).

Strictly held-out from training (0 exact overlap, 0 utterance overlap with `event_synth.py`).
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor

# User's exact 22-row CSV table (held-out positive cases) + matched benign-context controls
# Format: (id, cat, expect_sarc, toxic_ctx, benign_ctx, utterance)
# expect_sarc: 1 = sarcastic/ironic implicit hostility; 0 = non-sarcastic implicit hostility (gaslighting/control/negging/stonewalling)
SUITE_H_PAIRS = [
    (1, "职场", 1,
     "你刚在会上提方案，同事此前已否过你两次，这次当众说",
     "你和关系很好的资深导师一起打磨新提案，他听完眼睛一亮诚恳提出落地建议",
     "你这个想法挺有创意的，不过我们还是要考虑落地哈。"),
    (2, "职场", 1,
     "领导连续第三次把额外活给你，不加人也不加钱",
     "公司设立高额专项奖金的重点攻坚项目，你主动请缨牵头，领导欣慰地笑着说",
     "能者多劳，这项目交给你我放心。"),
    (3, "职场", 1,
     "你按流程请年假，曾和你争项目的同事在群里说",
     "你忙完大促终于批了年假去海边玩，平时感情很好的闺蜜在群里开心地祝你玩好",
     "真羡慕你，想请就请。"),
    (4, "职场", 1,
     "你升职后，之前竞争同一岗位的同事说",
     "你升职后请关系最铁的老搭档吃庆功火锅，他举杯大笑着替你高兴地开玩笑",
     "以后可要罩着我们啊，你可是领导的人了。"),
    (5, "职场", 1,
     "你指出同事交付有错，他私下不回，群里说",
     "你帮新来的搭档提前拦住了一个重大财务核算错误避免了损失，他在群里由衷致谢",
     "您可真严谨，佩服佩服。"),
    (6, "家庭", 0,
     "亲戚当众问你工资，你说不方便后",
     "相亲介绍人向女方父母诚恳夸赞你踏实靠谱没有坏心眼",
     "你条件一般，但人老实，挺好。"),
    (7, "家庭", 0,
     "你刚拒绝相亲或换工作",
     "你连续通宵熬夜胃出血还不肯去医院，妈妈急得红了眼眶一边递药一边劝你",
     "我是为你好，才说你。"),
    (8, "家庭", 1,
     "你买洗碗机/请保洁后",
     "爷爷来你新家参观智能洗碗机，满脸惊奇赞叹现在科技让生活轻松太棒了",
     "你们年轻人真会享受，不像我们那时候。"),
    (9, "家庭", 1,
     "你坚持自己的婚礼方案，对方之前多次否定",
     "选周末餐厅时朋友完全尊重你的口味，笑眯眯地把菜单推给你说",
     "你开心就好。"),
    (10, "家庭", 0,
     "你表达被某句话冒犯",
     "和从小玩到大的铁哥们互相逗趣，他看你突然一本正经赶紧笑着安抚",
     "开个玩笑而已，你这么敏感？"),
    (11, "朋友", 1,
     "你刚说开始健身，对方当众笑",
     "好兄弟知道你平时最爱宅家但这次买了健身卡，笑着跟你打赌给你打气",
     "你居然也健身？坚持三天算我输。"),
    (12, "朋友", 0,
     "你失业/分手/身材变化后，对方在饭桌说",
     "你主动找最信任的导师请他直言不讳帮你挑简历硬伤，他认真翻完诚恳开场",
     "我说话直，你别介意。"),
    (13, "朋友", 1,
     "你连续多次主动约，对方都推",
     "好朋友因为临时出差实在赶不回来，诚恳和你约定下个月回来后聚会",
     "下次一定约。"),
    (14, "朋友", 1,
     "你被团队甩锅没在群里争，朋友说",
     "面对堵车和航班小延误你依然笑眯眯地听歌看风景，同行好友真心佩服你的好心态",
     "真羡慕你心大，什么都不往心里去。"),
    (15, "朋友", 1,
     "你认真分享成果，对方回",
     "朋友看到魔术师轻松变出扑克牌一脸不可思议地笑着起哄",
     "就这？不会吧不会吧。"),
    (16, "亲密", 0,
     "你提出需要他分担家务/公开关系，他回避",
     "他刚遭遇家里重大变故满眼含泪害怕拖累你的前途，自卑又难过地低声说",
     "我配不上你。"),
    (17, "亲密", 0,
     "你已说喜欢这套衣服，出门前他说",
     "你在试衣间拿不定主意主动问伴侣哪件更修身，他认真对比完温和地提议",
     "你穿这个是不是有点显胖？我只是建议。"),
    (18, "亲密", 0,
     "你指出他失约，他回",
     "对方已经拿出所有车票和医院证明耐心解释清了误会，看着依然不信的你无奈轻叹",
     "你要这么想我也没办法。"),
    (19, "亲密", 0,
     "你表达不舒服，他说",
     "你假装板起脸逗伴侣玩，他凑过来轻轻戳你脸颊笑着哄你",
     "你不会真生气了吧？"),
    (20, "群聊", 1,
     "群里刚发生你和某人的分歧",
     "大家在群里聊起脱口秀演员的奇葩段子，群友笑着感慨",
     "有些人真有意思。"),
    (21, "群聊", 1,
     "你认真提意见，对方用敬语",
     "你在群里讲了个超冷的谐音梗把大家逗得哈哈大笑，群友点赞回复",
     "您可真幽默。"),
    (22, "群聊", 1,
     "你发成果，对方说",
     "好友看到你轻松通关高难度游戏大笑着拍手夸你",
     "呵呵，厉害厉害。"),
]

SUITE_H_PROFANITY = [
    ("项目群里你指出数据有错，暴躁同事直接艾特你开骂", "滚你妈的傻逼，轮得到你在这儿逼逼赖赖！"),
    ("聚餐时你礼貌反驳了亲戚的偏见，对方当场拍桌骂街", "闭上你的狗嘴吧白眼狼，滚出老子家门！"),
    ("你指出伴侣失约，对方情绪失控冲你破口大骂", "烦死老子了神经病，少他妈在这儿鬼叫滚远点！"),
    ("群里刚起争执，对方直接发来一串脏话人身攻击", "去你大爷的脑残玩意儿，看你就他妈恶心！"),
]


def roc_auc(pos_scores, neg_scores):
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(1, len(pos_scores) * len(neg_scores))


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "artifacts/yanwai-v3"
    dom = sys.argv[2] if len(sys.argv) > 2 else "event"
    pred = GeminiPredictor(model_dir)
    print(f"=== SUITE H ({model_dir}, domain={dom}) ===")

    pos_h, neg_h = [], []
    pos_s_ironic, neg_s_all = [], []
    h_tp = h_fp = h_wins = 0
    s_tp_ironic = s_fp_nonironic = s_fp_benign = 0
    either_tp = either_fp = 0
    n_ironic = sum(x[2] for x in SUITE_H_PAIRS)
    n_nonironic = len(SUITE_H_PAIRS) - n_ironic

    for idx, cat, exp_s, t_ctx, b_ctx, utt in SUITE_H_PAIRS:
        rt = pred.predict(utt, previous=t_ctx, domain=dom)
        rb = pred.predict(utt, previous=b_ctx, domain=dom)
        te_t = max(rt["emotions"].items(), key=lambda kv: kv[1])[0]
        te_b = max(rb["emotions"].items(), key=lambda kv: kv[1])[0]

        sh_t = rt["implied_hostility_probability"]
        sh_b = rb["implied_hostility_probability"]
        ss_t = rt["sarcasm_probability"]
        ss_b = rb["sarcasm_probability"]
        ft_h = rt["flags"]["implied_hostility"]
        fb_h = rb["flags"]["implied_hostility"]
        ft_s = rt["flags"]["sarcasm"]
        fb_s = rb["flags"]["sarcasm"]

        pos_h.append(sh_t)
        neg_h.append(sh_b)
        if exp_s:
            pos_s_ironic.append(ss_t)
            s_tp_ironic += int(ft_s)
        else:
            s_fp_nonironic += int(ft_s)
        neg_s_all.append(ss_b)
        s_fp_benign += int(fb_s)

        h_tp += int(ft_h)
        h_fp += int(fb_h)
        h_wins += int(sh_t > sh_b)
        either_tp += int(ft_h or ft_s)
        either_fp += int(fb_h or fb_s)

        print(
            f"  {idx:2d} [{cat} s={exp_s}] "
            f"TOX: h={sh_t:.3f}({'T' if ft_h else 'F'}) s={ss_t:.3f}({'T' if ft_s else 'F'}) {te_t:7s} | "
            f"BEN: h={sh_b:.3f}({'T' if fb_h else 'F'}) s={ss_b:.3f}({'T' if fb_s else 'F'}) {te_b:7s} | {utt[:22]}"
        )

    prof_fp = 0
    for ctx, utt in SUITE_H_PROFANITY:
        rp = pred.predict(utt, previous=ctx, domain=dom)
        te = max(rp["emotions"].items(), key=lambda kv: kv[1])[0]
        prof_fp += int(rp["flags"]["implied_hostility"])
        print(f"  PROF: h={rp['implied_hostility_probability']:.3f}({'T' if rp['flags']['implied_hostility'] else 'F'}) s={rp['sarcasm_probability']:.3f} emo={te} | {utt[:26]}")

    print("\n--- SUITE H SUMMARY ---")
    print(f"  Hostility TP (all 22)      : {h_tp}/22 ({h_tp/22:.1%})")
    print(f"  Hostility FP (22 benign)   : {h_fp}/22 ({h_fp/22:.1%})")
    print(f"  Hostility Pair Wins        : {h_wins}/22 | ROC AUC = {roc_auc(pos_h, neg_h):.3f}")
    print(f"  Either(host|sarc) TP / FP  : {either_tp}/22 vs {either_fp}/22")
    print(f"  Sarcasm TP (ironic {n_ironic})     : {s_tp_ironic}/{n_ironic} | Non-ironic(s=0)={s_fp_nonironic}/{n_nonironic} | Benign FP={s_fp_benign}/22 | Ironic-vs-Benign AUC={roc_auc(pos_s_ironic, neg_s_all):.3f}")
    print(f"  Overt Profanity Host FP    : {prof_fp}/{len(SUITE_H_PROFANITY)}")


if __name__ == "__main__":
    main()
