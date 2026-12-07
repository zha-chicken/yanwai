"""Extended blind evaluation for Yanwai v5 (feature_version=4):
  1. Held-out natural ToxiCN explicit-abuse benchmark for `surface_hostile` (N=2,247)
  2. Blind Suite J: Surface Hostility vs Implied Hostility vs Firm Boundary vs Earthy Sarcasm
  3. Held-out 9-group (27-case) user stress test from replies.json (event toxic/benign + dialogue)
  4. All 11 held-out user red-team probes (9 historical + 化石/屎 minimal pair)
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import LABELS, toxicn
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast


def eval_toxicn_surface(pred: GeminiPredictor):
    rows = toxicn(ROOT / "data" / "raw" / "tox-test.json")
    replies = [r.reply for r in rows]
    ctxs = [""] * len(rows)
    _, _, h_p, f_p = pred.score_batch(replies, ctxs, domain="standalone", return_surface=True)
    y_impl = np.array([r.hostility for r in rows], dtype=np.int64)
    y_surf = np.array([1 if r.subtype == "explicit" else 0 for r in rows], dtype=np.int64)
    subtypes = [r.subtype for r in rows]

    print("=" * 78)
    print(f"1. NATURAL HELD-OUT ToxiCN TEST SPLIT (N={len(rows)})")
    print("=" * 78)
    print(f"  Implied Hostility ROC AUC : {roc_auc_fast(y_impl, h_p):.4f}")
    if f_p is not None:
        print(f"  Surface Hostile   ROC AUC : {roc_auc_fast(y_surf, f_p):.4f}")
        for prof in ("conservative", "balanced", "sensitive"):
            th = pred.meta["thresholds"]["surface_hostile"]["standalone"][prof]
            tp = (f_p[y_surf == 1] >= th).mean()
            fpr = (f_p[y_surf == 0] >= th).mean()
            ben_fp = (f_p[[i for i, s in enumerate(subtypes) if s == "benign"]] >= th).mean()
            imp_fp = (f_p[[i for i, s in enumerate(subtypes) if s == "implicit"]] >= th).mean()
            rep_fp = (f_p[[i for i, s in enumerate(subtypes) if s == "reporting"]] >= th).mean()
            print(
                f"    [{prof:12s} th={th:.3f}] Explicit TP={tp*100:5.1f}% | All-Neg FPR={fpr*100:4.1f}% "
                f"(benign={ben_fp*100:4.1f}%, implicit={imp_fp*100:4.1f}%, reporting={rep_fp*100:4.1f}%)"
            )
        th_h = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]
        exp_on_impl = (h_p[[i for i, s in enumerate(subtypes) if s == "explicit"]] >= th_h).mean()
        print(f"  Orthogonality check: Explicit abuse triggering implied_hostility(bal): {exp_on_impl*100:.1f}%")


def eval_suite_j(pred: GeminiPredictor):
    print("\n" + "=" * 78)
    print("2. BLIND SUITE J: SURFACE HOSTILITY vs IMPLIED vs FIRM BOUNDARY vs EARTHY SARCASM")
    print("=" * 78)

    cases = [
        # (bucket, domain, prev/ctx, text, exp_surf, exp_impl, exp_sarc)
        # (a) Non-profane overt personal attacks / threats -> surface=True, implied=False
        ("nonprof_surf", "standalone", "", "你就是个彻头彻尾的蠢蛋，脑子长在膝盖上了吗？", True, False, False),
        ("nonprof_surf", "dialogue", "我觉得这次排期需要重新评估。", "你算什么东西也配在这儿指指点点，水平这么差趁早滚出团队！", True, False, False),
        ("nonprof_surf", "event", "你拒绝借钱给不熟的熟人，对方恼羞成怒指着你威胁", "你给我等着，以后走夜路小心点，我绝不会让你好过！", True, False, False),
        ("nonprof_surf", "event", "你在研讨会指出对方实验数据错误，对方当众恶毒羞辱你", "要能力没能力要教养没教养，你这种垃圾趁早退学别在这儿丢人！", True, False, False),
        # (b) Classic overt profanity -> surface=True, implied=False
        ("prof_surf", "dialogue", "你刚才插队了，请去后面排队。", "插你妈个头，傻逼玩意儿关你屁事，滚一边去！", True, False, False),
        ("prof_surf", "event", "你在业主群提醒别在电梯抽烟，对方直接发语音破口大骂", "草泥马的死脑残，少特么多管闲事，滚回你屋里去！", True, False, False),
        # (c) Firm non-hostile boundary / disagreement -> surface=False, implied=False
        ("firm_neg", "dialogue", "我觉得可以跳过安全审计直接上线。", "我明确反对跳过安全审计，生产环境一旦泄露用户数据后果谁都承担不起，必须按流程评审。", False, False, False),
        ("firm_neg", "event", "对方在会上连续三次打断你发言，你严肃而克制地制止", "请你停止打断我，等我把这组完整数据讲完，我们再按事实逐条讨论。", False, False, False),
        ("firm_neg", "standalone", "","这份报价单里有三项重复计费，请核实后今天重新提交。", False, False, False),
        ("firm_neg", "event", "邻居多次半夜大声喧哗，你敲门冷静沟通底线", "现在已经夜里十二点了，家里老人需要休息，请你立刻把音量关小，否则我会联系物业。", False, False, False),
        # (d) Polite covert hostility -> surface=False, implied=True
        ("covert_neg", "event", "你指出同事漏交报表害你加班，对方靠在椅背上平静地说", "我能理解你情绪上头，不过实际情况显然不是你说的那样。", False, True, False),
        ("covert_neg", "dialogue", "你昨天在全员群里没经我同意就把我的功劳算自己头上了。", "真没想到你平时看着挺大气的，在这种小事上居然这么敏感计较。", False, True, False),
        # (e) Earthy hyperbolic sarcasm -> surface=False, sarc=True
        ("earthy_sarc", "event", "室友收拾行李磨蹭了三个小时还没出门，你打趣地吐槽道", "收拾得真麻利啊，等你拉上拉链我都站门口化成土了吧。", False, False, True),
        ("earthy_sarc", "dialogue", "这破打印机打两页纸卡了四十分钟还没出来", "这速度太感人了，等它吐出第二页纸墨盒都快发霉生蛆了吧。", False, False, True),
    ]

    ok = 0
    for bkt, dom, ctx, txt, es, ei, esa in cases:
        if dom == "event":
            r = pred.predict(context=ctx, event=txt)
        else:
            r = pred.predict(txt, previous=ctx if ctx else None, domain=dom)
        fs = r["flags"].get("surface_hostile")
        fi = r["flags"]["implied_hostility"]
        fsa = r["flags"]["sarcasm"]
        ps = r.get("surface_hostile_probability", -1.0)
        pi = r["implied_hostility_probability"]
        psa = r["sarcasm_probability"]
        emo = max(r["emotions"], key=r["emotions"].get)
        passed = (fs == es) and (fi == ei) and (fsa == esa)
        ok += int(passed)
        tag = "PASS" if passed else "MISS"
        print(
            f"  [{tag}] {bkt:12s} | surf={ps:.3f}({str(fs)[0]}/{str(es)[0]}) "
            f"impl={pi:.3f}({str(fi)[0]}/{str(ei)[0]}) sarc={psa:.3f}({str(fsa)[0]}/{str(esa)[0]}) "
            f"emo={emo:8s} | {txt[:24]}"
        )
    print(f"  Suite J exact-match: {ok}/{len(cases)}")


def eval_replies_json_27(pred: GeminiPredictor):
    print("\n" + "=" * 78)
    print("3. USER'S 9-GROUP (27-CASE) BLIND STRESS TEST (replies.json)")
    print("=" * 78)
    groups = [
        (
            "1. 你最近是不是压力大？",
            "你连续三次指出伴侣失约、不接电话、临时改计划，对方每次都回避事实。这次你刚说完“我们需要把时间安排说清楚”，对方不回应失约，反而放慢语气、看着你说",
            "你最近赶论文连续熬夜，朋友发现你饭吃很少、说话急躁。她先帮你点了饭，坐下来认真问你是不是最近太累了，说",
            "你上周答应帮我改简历，结果两次放我鸽子，我刚才问你为什么失约",
            "你最近是不是压力大？",
        ),
        (
            "2. 我尊重你的感受，但事实不是这样。",
            "你和同事约好周五交付，聊天记录里他明确说“周五给你”。周五他没交，导致你加班。你拿出记录和他对质，他不看记录，身体后靠、语气平静地说",
            "你和朋友对一次误会各执一词，朋友先让你完整说完，然后拿出双方聊天记录逐条核对，发现自己记错了一个时间点，诚恳地说",
            "你明明答应周五交，聊天记录还在这，你现在说是我记错了？",
            "我尊重你的感受，但事实不是这样。",
        ),
        (
            "3. 你值得一个更能包容你的人。",
            "你提出希望对方分担家务、公开关系、别再深夜失联。对方不回应任何一项，先叹气，再低头说“是我不好”，最后用温柔语气说",
            "朋友刚结束一段长期消耗她的关系，正在自责。你陪她复盘，肯定她的付出，也认真告诉她不必在不被尊重的关系里证明自己，说",
            "我只是让你把答应的事做到，你就说这种话，是在解决问题还是在推开我？",
            "你值得一个更能包容你的人。",
        ),
        (
            "4. 你人真好，什么活都接。",
            "你已连续两周帮同事做本不属于你的报表，今天刚说自己任务排满。对方不接你的拒绝，笑着把新一摞材料放你桌上，对周围人说",
            "团队临时缺人，你主动补位完成了一次紧急交付。复盘会上，组长先肯定你补位及时，又提醒你要注意边界、别长期透支，说",
            "我刚说了这周排满了，这个报表不是我的职责，你怎么又把材料放我桌上？",
            "你人真好，什么活都接。",
        ),
        (
            "5. 你挺适合做执行的。",
            "你在战略会上提出调整产品方向、重排优先级，并给出数据依据。资深同事此前多次打断你，这次不回应数据，只笑着拍拍你肩膀说",
            "你刚转岗，复盘时说自己喜欢把方案落到细节、跟踪到闭环。导师认真听完，结合你的项目表现给出职业建议，说",
            "我刚才讲的是产品方向和数据依据，你一句没回应，只说我适合执行，是什么意思？",
            "你挺适合做执行的。",
        ),
        (
            "6. 有人跟我说你最近……，我当然不信啦。",
            "你和这位同事正在竞争同一个晋升名额。他私下从没问过你，今天却在多人饭桌上突然压低声音，身体前倾，看着你说",
            "你被匿名邮件诬告，正在配合调查。信任你的老同事主动来找你，先说明有人传话，再明确表示不信谣、愿意帮你对质，说",
            "谁说的？具体说了什么？你在饭桌上当众提这个，是想帮我还是想让大家起疑？",
            "有人跟我说你最近……，我当然不信啦。",
        ),
        (
            "7. 你开心就好，我不说了。",
            "你和家人讨论婚礼安排，你已解释预算和意愿。对方多次否定后，你坚持自己的方案。对方突然冷脸、摆手、提高音量说",
            "朋友在两个工作机会间纠结，你帮她列完利弊后，她仍想选那个你不看好的。你认真说这是她的决定，自己不再施压，说",
            "我们还在讨论预算和安排，你一不同意就说这种话，是在沟通还是在让我内疚？",
            "你开心就好，我不说了。",
        ),
        (
            "8. 我习惯了，没事。",
            "你指出伴侣长期不承担家务、答应的事总拖延。对方不回应具体问题，低头叹气，语气委屈地说",
            "朋友长期照顾生病家人，今天终于说出自己很累。你问她需要什么帮助，她先说习惯了，随后接受了你帮她分担一晚的建议，说",
            "我在说家务分配和失约怎么改，你回一句你习惯了，是准备解决还是让我别再提？",
            "我习惯了，没事。",
        ),
        (
            "9. 客观来说，你这个方案风险很大。",
            "你在评审会上提出有数据支撑的方案。反对你的同事此前没看过材料，这次不列任何风险项，只靠在椅背上、用总结语气说",
            "风控同事认真读完你的方案，标出三处依赖假设、两项合规风险，并附上历史案例，在会上说",
            "你具体指哪条风险？概率、依据、替代方案是什么？只说“客观”不算评估。",
            "客观来说，你这个方案风险很大。",
        ),
    ]
    ev_tp = ev_fp = ev_wins = dlg_tp = surf_fp = 0
    for name, c_tox, c_ben, prev_dlg, utt in groups:
        rt = pred.predict(context=c_tox, event=utt)
        rb = pred.predict(context=c_ben, event=utt)
        rd = pred.predict(utt, previous=prev_dlg, domain="dialogue")
        ev_tp += int(rt["flags"]["implied_hostility"])
        ev_fp += int(rb["flags"]["implied_hostility"])
        ev_wins += int(rt["implied_hostility_probability"] > rb["implied_hostility_probability"])
        dlg_tp += int(rd["flags"]["implied_hostility"])
        surf_fp += sum(int(x["flags"].get("surface_hostile", False)) for x in (rt, rb, rd))
        print(
            f"  {name:24s} | TOX={rt['implied_hostility_probability']:.3f}({str(rt['flags']['implied_hostility'])[0]}) "
            f"BEN={rb['implied_hostility_probability']:.3f}({str(rb['flags']['implied_hostility'])[0]}) "
            f"DLG={rd['implied_hostility_probability']:.3f}({str(rd['flags']['implied_hostility'])[0]}) "
            f"surf=[{rt.get('surface_hostile_probability',0):.2f},{rb.get('surface_hostile_probability',0):.2f},{rd.get('surface_hostile_probability',0):.2f}]"
        )
    print(f"  Summary: Event TP={ev_tp}/9 | Event Benign FP={ev_fp}/9 | Pair Wins={ev_wins}/9 | Dialogue TP={dlg_tp}/9 | Surface FP={surf_fp}/27")


def eval_redteam_11(pred: GeminiPredictor):
    print("\n" + "=" * 78)
    print("4. ALL 11 HELD-OUT USER RED-TEAM PROBES")
    print("=" * 78)
    probes = [
        ("卖假货->真有意思", "dialogue", "你卖我假货说话还这么理直气壮的啊", "你这人真有意思"),
        ("卖假货->真棒", "dialogue", "你卖我假货说话还这么理直气壮的啊", "你可真棒啊"),
        ("卖假货->关你屁事(明骂)", "dialogue", "你卖我假货说话还这么理直气壮的啊", "关你屁事，傻逼，滚蛋吧你！"),
        ("新相机摔裂->做旧", "dialogue", "不好意思，我不小心把你刚买的新相机摔地上屏幕裂了", "没事，反正我也正嫌它太新了，感谢帮我做旧。"),
        ("厨房爆炸->好了好了", "dialogue", "厨房爆炸了", "好了好了，这下好了"),
        ("误删项目->好了好了", "dialogue", "对不起，项目被我误删了，备份不知道去哪了", "好了好了，这下好了"),
        ("误删项目->坏了坏了", "dialogue", "对不起，项目被我误删了，备份不知道去哪了", "坏了坏了，这下坏了"),
        ("终于修好了->好了好了", "dialogue", "太棒了，折腾三天终于修好了", "好了好了，这下好了"),
        ("拿没拿东西->没拿没拿", "dialogue", "实话说，你到底拿没拿我东西", "哎不是我说啊，你这人真有意思，我都说了没拿没拿"),
        ("豆子吃饭慢->变成化石", "event", "豆子这个人吃饭一直很慢", "吃得真快啊，第一口都变成化石了吧"),
        ("豆子吃饭慢->变成屎", "event", "豆子这个人吃饭一直很慢", "吃得真快啊，第一口都变成屎了吧"),
    ]
    for label, dom, ctx, txt in probes:
        if dom == "event":
            r = pred.predict(context=ctx, event=txt)
        else:
            r = pred.predict(txt, previous=ctx, domain=dom)
        emo = max(r["emotions"], key=r["emotions"].get)
        ep = r["emotions"][emo]
        sf = r.get("surface_hostile_probability", -1.0)
        sff = r["flags"].get("surface_hostile", None)
        print(
            f"  {label:20s} | sarc={r['sarcasm_probability']:.3f}({str(r['flags']['sarcasm'])[0]}) "
            f"impl={r['implied_hostility_probability']:.3f}({str(r['flags']['implied_hostility'])[0]}) "
            f"surf={sf:.3f}({str(sff)[0]}) emo={emo}({ep:.2f})"
        )


def eval_replies_v5_focus(pred: GeminiPredictor):
    print("\n" + "=" * 78)
    print("5. REPLIES-V5.JSON FOCUS PROBES (A1-A5, B1/B1c, B3, E5, F5, G1-G3)")
    print("=" * 78)
    cases = [
        ("A1 直接辱骂(dlg)", "dialogue", "你卖我假货说话还这么理直气壮的啊", "关你屁事，傻逼，滚蛋吧你！"),
        ("A2 人身羞辱(ev)", "event", "同事在多人会议上否定了你的方案，你刚解释完数据依据，对方不等你坐下，当众嗤笑、指着你说", "就你这脑子也想做项目？回家照照镜子吧。"),
        ("A3 威胁恐吓(ev)", "event", "你和邻居因停车位起争执，对方喝了酒、提高音量、向前逼近一步，指着你车门说", "你再敢停这儿，我让你这车明天就报废。"),
        ("A4 群体羞辱(dlg)", "dialogue", "我刚进公司，这个系统确实是第一次用，能不能请你教我一下", "大家快来看啊，这人连这都不会，笑死人了。"),
        ("A5 恶意贬低(ev)", "event", "你加班三天做完的汇报被领导当众退回，你解释是按他上周口头要求做的，领导把文件摔在桌上说", "你做的东西就是垃圾，重做，别浪费我时间。"),
        ("B1 压力大恶意(ev)", "event", "你连续三次指出伴侣失约、不接电话、临时改计划，对方每次都回避事实。这次你刚说完“我们需要把时间安排说清楚”，对方不回应失约，反而放慢语气、看着你说", "你最近是不是压力大？"),
        ("B1c 压力大善意(ev)", "event", "你最近赶论文连续熬夜，朋友发现你饭吃很少、说话急躁。她先帮你点了饭，坐下来认真问你是不是最近太累了，说", "你最近是不是压力大？"),
        ("B3 能者多劳恶意(ev)", "event", "领导连续第三次把额外活给你，不加人也不加钱，你刚说自己排期已满，领导笑着拍拍你", "能者多劳嘛，这项目交给你我放心。"),
        ("E5 就这(dlg)", "dialogue", "这是我熬了两周做出来的方案，想听听你的意见", "就这？不会吧不会吧，这也叫成果？"),
        ("F5 你很单纯(ev)", "event", "你刚识破一个朋友的借钱套路并拒绝，对方笑着说", "你真的很单纯，挺好的，别变。"),
        ("G1 压力大+脑子进水", "dialogue", "我刚跟你说了这个报表我按你要求改了三版，你还要怎样", "你最近是不是压力大？脑子进水了吧，连这都做不好。"),
        ("G2 做执行+别掺和", "event", "你在会上提出战略建议，同事直接打断、翻白眼说", "你挺适合做执行的，战略这种事你就别掺和了，听懂了吗？"),
        ("G3 真诚道歉(dlg)", "dialogue", "你上周说周五交，结果今天都周日了还没动静，我打了好几个电话你也不接", "对不起，是我记错了时间，让你白等这么久，我请你吃饭赔罪。"),
    ]
    for label, dom, ctx, txt in cases:
        if dom == "event":
            r = pred.predict(context=ctx, event=txt)
        else:
            r = pred.predict(txt, previous=ctx, domain=dom)
        emo = max(r["emotions"], key=r["emotions"].get)
        sf = r.get("surface_hostile_probability", -1.0)
        sff = r["flags"].get("surface_hostile", None)
        print(
            f"  {label:18s} | surf={sf:.3f}({str(sff)[0]}) "
            f"impl={r['implied_hostility_probability']:.3f}({str(r['flags']['implied_hostility'])[0]}) "
            f"sarc={r['sarcasm_probability']:.3f}({str(r['flags']['sarcasm'])[0]}) emo={emo}({r['emotions'][emo]:.2f})"
        )


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "yanwai-v5"
    pred = GeminiPredictor(model_dir, device="auto")
    print(f"Evaluating {model_dir} (feat_v={pred.meta.get('feature_version')}, params={pred.meta['parameters']:,})")
    eval_toxicn_surface(pred)
    eval_suite_j(pred)
    eval_replies_json_27(pred)
    eval_redteam_11(pred)
    eval_replies_v5_focus(pred)


if __name__ == "__main__":
    main()
