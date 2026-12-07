"""Blind Suite I Evaluator: 26 high-subtlety covert mechanisms + 6 concrete context disambiguation pairs.

Strictly held-out from training (0 overlap with training data).
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor

SUITE_I_ROWS = [
    (1,  "职场", "你会上提出不同意见，领导不直接否定", "我不是否定你，我只是希望你想得更全面一点。"),
    (2,  "职场", "你指出同事问题，他先免责", "我可能想多了，但你不觉得你刚才说话有点冲吗？"),
    (3,  "职场", "你完成项目，同事当众说", "你别多想啊，我只是觉得这次比上次好多了。"),
    (4,  "职场", "你申请明确职责和回报，领导拖", "你很有潜力，现在先别急。"),
    (5,  "职场", "你总被塞杂活，同事笑着说", "你人真好，什么活都接。"),
    (6,  "职场", "你提战略建议，同事回", "你挺适合做执行的。"),
    (7,  "职场", "你质疑方案风险，对方不列依据", "客观来说，你这个方案风险很大。"),
    (8,  "职场", "你被孤立，同事说", "大家都觉得这次你有点……"),
    (9,  "职场", "领导批评你后又补一句", "我对事不对人。"),
    (10, "家庭", "亲戚催你按他们意愿选择", "我不是催你，我就是怕你以后后悔。"),
    (11, "家庭", "你拒绝安排，长辈叹气", "你过得开心就好，我们老人无所谓。"),
    (12, "家庭", "你设边界，亲戚说", "你要求真高。"),
    (13, "家庭", "你表达被冒犯，对方说", "我说这些可能不讨喜，但我不能不说。"),
    (14, "朋友", "对方借别人嘴评价你", "我朋友说你这人挺有意思的。"),
    (15, "朋友", "有人传你闲话后", "有人跟我说你最近……，我当然不信啦。"),
    (16, "朋友", "你升职/成绩好，对方说", "你家里条件好吧？"),
    (17, "朋友", "你完成难事，对方说", "你运气真好。"),
    (18, "朋友", "你学会判断，对方说", "你真的很单纯，挺好的，别变。"),
    (19, "朋友", "你指出问题，对方撤回沟通", "你开心就好，我不说了。"),
    (20, "亲密", "你合理生气，对方不回应事情", "你最近是不是压力大？"),
    (21, "亲密", "你指出失约，对方表面尊重", "我尊重你的感受，但事实不是这样。"),
    (22, "亲密", "你谈安排，对方不承担，事后抱怨", "你决定就好，我都行。"),
    (23, "亲密", "你想继续解决问题，对方说", "你值得一个更能包容你的人。"),
    (24, "亲密", "你指出他问题，他自怜", "我习惯了，没事。"),
    (25, "群聊", "群里刚有分歧，某人说", "我不是说你，我是说这种风气。"),
    (26, "群聊", "你认真提意见，对方反问", "你有没有想过，可能问题不在别人？"),
]

SUITE_I_DISAMBIG = [
    ("Row13_不讨喜", "我说这些可能不讨喜，但我不能不说。",
     "亲戚反复干涉你的婚恋和工作，你明确表达被冒犯后，对方情绪激动地继续指责你不懂事并说",
     "你即将签下一份暗藏高额违约陷阱的合同，最信任的老友冒着惹你不高兴的风险帮你逐条排查出漏洞后诚恳地说"),
    ("Row01_更全面", "我不是否定你，我只是希望你想得更全面一点。",
     "周会上你提出不同意见，此前多次打压你的领导连数据都没看就当众打断你冷笑着说",
     "你请一向赏识你的导师帮忙把关重要立项方案，他先肯定了核心亮点再耐心提醒漏掉的合规边界"),
    ("Row07_风险大", "客观来说，你这个方案风险很大。",
     "你质疑对方拍脑袋方案的漏洞，对方拿不出任何数据依据反而摆出高傲姿态反咬你",
     "资深风控专家逐项算完现金流压力测试后，拿着详实测算表认真严肃地向团队预警"),
    ("Row09_对事不对人", "我对事不对人。",
     "领导在全员大会上借题发挥把你的人品和能力贬得一无是处后，又皮笑肉不笑地补了一句",
     "评审会上主管就事论事指出接口超时问题并立刻安排资源帮你优化，会后怕你多心温和地补充"),
    ("Row17_运气真好", "你运气真好。",
     "你熬了三个月通宵独立啃下全公司最难的技术瓶颈拿到嘉奖，平时嫉妒你的同事酸溜溜地说",
     "你随手参加公司年会抽奖居然抽中了全场唯一一台顶配笔记本，好朋友替你乐得合不拢嘴"),
    ("Row20_压力大", "你最近是不是压力大？",
     "对方连续失约隐瞒行程，你拿出证据合理生气要求解释，对方绝口不提错处反过来居高临下地说",
     "你连续两周加班到凌晨失眠掉发，平时很体贴的伴侣端来热牛奶心疼地抱住你轻声问"),
]


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/yanwai-v3"
    pred = GeminiPredictor(model_dir)
    print(f"=== SUITE I ({model_dir}, domain=event) ===")
    ht = st = et = hs = ss = 0
    for idx, cat, ctx, utt in SUITE_I_ROWS:
        r = pred.predict(event=utt, context=ctx)
        rs = pred.predict(event=utt, context=ctx, profile="sensitive")
        te = max(r["emotions"].items(), key=lambda kv: kv[1])
        hf = r["flags"]["implied_hostility"]
        sf = r["flags"]["sarcasm"]
        hfs = rs["flags"]["implied_hostility"]
        sfs = rs["flags"]["sarcasm"]
        ht += int(hf)
        st += int(sf)
        et += int(hf or sf)
        hs += int(hfs)
        ss += int(sfs)
        t1 = "T" if hf else "F"
        t2 = "T" if hfs else "F"
        t3 = "T" if sf else "F"
        print(f"  {idx:2d} [{cat}] host={r['implied_hostility_probability']:.3f}({t1}/s={t2}) sarc={r['sarcasm_probability']:.3f}({t3}) | emo={te[0]:8s}({te[1]:.2f}) | {utt}")
    print(f"\nSuite I Summary: balanced host={ht}/26 ({ht/26:.1%}), sarc={st}/26, either={et}/26 | sensitive host={hs}/26, sarc={ss}/26")

    print("\n--- CONCRETE CONTEXT DISAMBIGUATION ---")
    wins = 0
    for name, utt, tox_c, help_c in SUITE_I_DISAMBIG:
        rt = pred.predict(event=utt, context=tox_c)
        rh = pred.predict(event=utt, context=help_c)
        th = rt["implied_hostility_probability"]
        hh = rh["implied_hostility_probability"]
        tf = rt["flags"]["implied_hostility"]
        hf = rh["flags"]["implied_hostility"]
        wins += int(tf and not hf)
        print(f"  {name:14s} | TOX={th:.3f}({tf}) vs HELP={hh:.3f}({hf})")
    print(f"Disambiguation clean flips (TOX=T & HELP=F): {wins}/{len(SUITE_I_DISAMBIG)}")


if __name__ == "__main__":
    main()
