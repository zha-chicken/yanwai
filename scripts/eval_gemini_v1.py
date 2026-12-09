"""Comprehensive evaluation of GeminiToneNet v1 on ALL 7 natural held-out test splits
PLUS all external blind suites (Suite A-G, 100% zero overlap with training)."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("YANWAI_SCRATCH", "/Users/benjamin/.gemini/antigravity/brain/e8dbadca-56ab-43a7-8799-d7e4274222ee/scratch"))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import LABELS, ciron, cmma, split_data, topic_data, toxicn
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast
from zhtone.metrics import emotion_metrics
from zhtone.phrase_train import comments
from zhtone.revision_train import weibo


def roc_auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg) / (len(pos) * len(neg))


def recall_at_fpr(y_true, scores, fpr_cap):
    y = np.asarray(y_true)
    s = np.asarray(scores)
    neg = np.sort(s[y == 0])
    k = int(np.floor(fpr_cap * len(neg)))
    th = neg[max(0, len(neg) - k)] if k > 0 else neg[-1] + 1e-6
    rec = float((s[y == 1] >= th).mean())
    fpr = float((s[y == 0] >= th).mean())
    return rec, fpr, float(th)


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "gemini-v1"
    pred = GeminiPredictor(model_dir, device="auto")
    print(f"Loaded {model_dir} on {pred.device}, params={pred.meta['parameters']:,}")

    # =========================================================================
    # PART 1: ALL 7 OFFICIAL / HELD-OUT NATURAL TEST SPLITS
    # =========================================================================
    print("\n" + "=" * 78)
    print("PART 1: ALL 7 HELD-OUT NATURAL TEST SPLITS")
    print("=" * 78)
    raw = ROOT / "data" / "raw"
    nat_summary = {}

    # 1. CCAC 10 unseen topics (5,921 rows)
    ccac_splits, _ = ccac_dataset()
    cc_test = ccac_splits["test"]
    _, s_cc, _ = pred.score_batch([r[2] for r in cc_test], [r[1] for r in cc_test], domain="social")
    y_cc = np.array([r[3] for r in cc_test])
    cc_auc = roc_auc_fast(y_cc, s_cc)
    r10, f10, _ = recall_at_fpr(y_cc, s_cc, 0.10)
    r3, f3, _ = recall_at_fpr(y_cc, s_cc, 0.03)
    th_soc_b = pred.meta["thresholds"]["sarcasm"]["social"]["balanced"]
    def_r = float((s_cc[y_cc == 1] >= th_soc_b).mean())
    def_f = float((s_cc[y_cc == 0] >= th_soc_b).mean())
    print(f"  CCAC unseen 10 topics (N={len(y_cc)}): AUC={cc_auc:.4f} | def={def_r:.1%}@{def_f:.1%}FPR | @10%FPR={r10:.1%}({f10:.1%}) | @3%FPR={r3:.1%}({f3:.1%})")
    nat_summary["ccac_test"] = {"auc": round(cc_auc, 4), "def_rec": round(def_r, 4), "def_fpr": round(def_f, 4), "rec_at_10": round(r10, 4), "rec_at_3": round(r3, 4)}

    # 2. ToSarcasm official test (973 rows)
    ts_test = topic_data(raw / "to-sarcasm-test.json")
    _, s_ts, _ = pred.score_batch([r.reply for r in ts_test], [r.previous for r in ts_test], domain="social")
    y_ts = np.array([r.sarcasm for r in ts_test])
    ts_auc = roc_auc_fast(y_ts, s_ts)
    ts_r = float((s_ts[y_ts == 1] >= th_soc_b).mean())
    ts_f = float((s_ts[y_ts == 0] >= th_soc_b).mean())
    print(f"  ToSarcasm test        (N={len(y_ts)}): AUC={ts_auc:.4f} | def={ts_r:.1%}@{ts_f:.1%}FPR")
    nat_summary["tosarcasm_test"] = {"auc": round(ts_auc, 4), "def_rec": round(ts_r, 4), "def_fpr": round(ts_f, 4)}

    # 3. CMMA official test (3,961 rows)
    sp = split_data(raw, include_test=True)
    cm_test = [r for r in sp["test"] if r.source == "cmma"]
    e_cm, s_cm, _ = pred.score_batch(
        [r.reply for r in cm_test],
        [r.previous for r in cm_test],
        domain="dialogue",
        earlier=[r.earlier for r in cm_test],
    )
    y_cm_e = np.array([r.emotion for r in cm_test])
    y_cm_s = np.array([r.sarcasm for r in cm_test])
    cm_em = emotion_metrics(y_cm_e, e_cm)
    cm_s_auc = roc_auc_fast(y_cm_s, s_cm)
    print(f"  CMMA dialogue test    (N={len(cm_test)}): Emo Macro-F1={cm_em['macro_f1']:.4f}, Acc={cm_em['accuracy']:.1%} | Sarc AUC={cm_s_auc:.4f}")
    nat_summary["cmma_test"] = {"emo_f1": round(cm_em["macro_f1"], 4), "emo_acc": round(cm_em["accuracy"], 4), "sarc_auc": round(cm_s_auc, 4)}

    # 4. NLPCC held-out test (3,586 rows)
    wb_test = weibo()["test"]
    e_wb, _, _ = pred.score_batch([r.reply for r in wb_test], [""] * len(wb_test), domain="standalone")
    y_wb = np.array([r.emotion for r in wb_test])
    wb_em = emotion_metrics(y_wb, e_wb)
    print(f"  NLPCC Weibo emo test  (N={len(wb_test)}): Emo Macro-F1={wb_em['macro_f1']:.4f}, Acc={wb_em['accuracy']:.1%}")
    nat_summary["nlpcc_test"] = {"emo_f1": round(wb_em["macro_f1"], 4), "emo_acc": round(wb_em["accuracy"], 4)}

    # 5. ToxiCN official test (2,247 rows)
    tx_test = [r for r in sp["test"] if r.source == "toxicn"]
    _, _, h_tx = pred.score_batch([r.reply for r in tx_test], [""] * len(tx_test), domain="standalone")
    y_tx = np.array([r.hostility for r in tx_test])
    tx_auc = roc_auc_fast(y_tx, h_tx)
    th_h_b = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]
    tx_r = float((h_tx[y_tx == 1] >= th_h_b).mean())
    tx_f = float((h_tx[y_tx == 0] >= th_h_b).mean())
    exp_mask = np.array([r.subtype == "explicit" for r in tx_test])
    exp_fpr = float((h_tx[exp_mask] >= th_h_b).mean())
    print(f"  ToxiCN implicit test  (N={len(tx_test)}): AUC={tx_auc:.4f} | def={tx_r:.1%}@{tx_f:.1%}FPR | explicit_abuse_FP={exp_fpr:.1%}")
    nat_summary["toxicn_test"] = {"auc": round(tx_auc, 4), "def_rec": round(tx_r, 4), "def_fpr": round(tx_f, 4), "explicit_fpr": round(exp_fpr, 4)}

    # 6. Comment1000 official test (1,000 rows)
    c1_test = comments("1000_for_test.csv")
    _, s_c1, _ = pred.score_batch([t for t, _ in c1_test], [""] * len(c1_test), domain="standalone")
    y_c1 = np.array([y for _, y in c1_test])
    c1_auc = roc_auc_fast(y_c1, s_c1)
    th_sa_b = pred.meta["thresholds"]["sarcasm"]["standalone"]["balanced"]
    c1_r = float((s_c1[y_c1 == 1] >= th_sa_b).mean())
    c1_f = float((s_c1[y_c1 == 0] >= th_sa_b).mean())
    print(f"  Comment1000 test      (N={len(c1_test)}): AUC={c1_auc:.4f} | def={c1_r:.1%}@{c1_f:.1%}FPR")
    nat_summary["comment1000_test"] = {"auc": round(c1_auc, 4), "def_rec": round(c1_r, 4), "def_fpr": round(c1_f, 4)}

    # 7. CIRON official test (869 rows)
    ci_test = ciron(raw / "ciron-test.tsv")
    _, s_ci, _ = pred.score_batch([r.reply for r in ci_test], [""] * len(ci_test), domain="weibo-irony")
    y_ci = np.array([r.sarcasm for r in ci_test])
    ci_auc = roc_auc_fast(y_ci, s_ci)
    print(f"  CIRON Weibo irony test(N={len(ci_test)}): AUC={ci_auc:.4f}")
    nat_summary["ciron_test"] = {"auc": round(ci_auc, 4)}

    # =========================================================================
    # PART 2: ALL EXTERNAL BLIND SUITES (SUITE A - SUITE G, 100% UNSEEN!)
    # =========================================================================
    if not (SCRATCH / "eval_zhtone_full_results.json").exists():
        print("\n[Note] Skipping Part 2 (local blind suite JSONs not present on this host).")
        return
    with open(SCRATCH / "eval_zhtone_full_results.json", encoding="utf-8") as f:
        v3 = json.load(f)
    with open(SCRATCH / "eval_v021_results.json", encoding="utf-8") as f:
        v021 = json.load(f)
    with open(SCRATCH / "eval_v03_results.json", encoding="utf-8") as f:
        v03 = json.load(f)
    with open(SCRATCH / "eval_v04_results.json", encoding="utf-8") as f:
        v04 = json.load(f)

    print("\n" + "=" * 78)
    print("PART 2: EXTERNAL BLIND SUITES A-G (ZERO OVERLAP WITH TRAINING!)")
    print("=" * 78)

    # Suite A: 70 emotions + 15 colloquial
    t1 = t2 = sfp = hfp = 0
    per_cls = Counter()
    for it in v3["emotion"]:
        r = pred.predict(it["text"])
        ranked = sorted(r["emotions"].items(), key=lambda x: x[1], reverse=True)
        if ranked[0][0] == it["gold"]:
            t1 += 1
            per_cls[it["gold"]] += 1
        if it["gold"] in (ranked[0][0], ranked[1][0]):
            t2 += 1
        sfp += int(r["flags"]["sarcasm"])
        hfp += int(r["flags"]["implied_hostility"])
    ang_s = sum(max(pred.predict(t, previous=p)["emotions"].items(), key=lambda x: x[1])[0] == "anger" for t, p, *_ in v021["short_anger"])
    disg_s = sum(max(pred.predict(t, previous=p)["emotions"].items(), key=lambda x: x[1])[0] == "disgust" for t, p, *_ in v021["short_disgust"])
    print(f"Suite A 70 Emotions: Top-1={t1}/70 ({t1/70:.1%}) | Top-2={t2}/70 ({t2/70:.1%}) | SarcFP={sfp}/70 HostFP={hfp}/70")
    print(f"  Per-class: {dict(per_cls)} | Short: anger={ang_s}/8 disgust={disg_s}/7")

    # Suite B: 70 sarcasm
    b_res = {}
    for cat, items in v3["sarcasm"].items():
        b_res[cat] = [(pred.predict(it["text"], previous=it["previous"]), pred.predict(it["text"], previous=it["previous"], profile="sensitive")) for it in items]
    nsa = [r["sarcasm_probability"] for r, _ in b_res["B6a_standalone_hard_neg"]]
    nso = [r["sarcasm_probability"] for r, _ in b_res["B6b_social_hard_neg"]]
    for cat, pairs_r in b_res.items():
        n = len(pairs_r)
        sd = sum(r["flags"]["sarcasm"] for r, _ in pairs_r)
        ss = sum(rs["flags"]["sarcasm"] for _, rs in pairs_r)
        jt = sum(max(r["emotions"].items(), key=lambda x: x[1])[0] == "joy" for r, _ in pairs_r)
        auc_s = ""
        if cat.startswith(("B1", "B2", "B3")):
            auc_s = f" AUC={roc_auc([r['sarcasm_probability'] for r, _ in pairs_r], nsa):.3f}"
        elif cat.startswith(("B4", "B5")):
            auc_s = f" AUC={roc_auc([r['sarcasm_probability'] for r, _ in pairs_r], nso):.3f}"
        print(f"  {cat:30s} | def={sd:2d}/{n} sens={ss:2d}/{n} joy={jt:2d}/{n}{auc_s}")

    # Suite C: 58 hostility
    c_res = {}
    for cat, items in v3["hostility"].items():
        c_res[cat] = [(pred.predict(it["text"], previous=it["previous"]), pred.predict(it["text"], previous=it["previous"], profile="sensitive")) for it in items]
    hsa = [r["implied_hostility_probability"] for r, _ in c_res["C5a_standalone_hard_neg"]]
    hso = [r["implied_hostility_probability"] for r, _ in c_res["C5b_social_hard_neg"]]
    for cat, pairs_r in c_res.items():
        n = len(pairs_r)
        hd = sum(r["flags"]["implied_hostility"] for r, _ in pairs_r)
        hs = sum(rs["flags"]["implied_hostility"] for _, rs in pairs_r)
        auc_s = ""
        if cat in ("C2_standalone_implicit_bias", "C3_standalone_putdown", "C4a_explicit_abuse_standalone"):
            auc_s = f" AUC={roc_auc([r['implied_hostility_probability'] for r, _ in pairs_r], hsa):.3f}"
        elif cat in ("C1_social_backhanded", "C4b_explicit_abuse_social"):
            auc_s = f" AUC={roc_auc([r['implied_hostility_probability'] for r, _ in pairs_r], hso):.3f}"
        print(f"  {cat:30s} | def={hd:2d}/{n} sens={hs:2d}/{n}{auc_s}")

    # Minimal Pairs
    sw = hw = 0
    ds, dh = [], []
    for m in v3["minimal_pairs"]:
        rp = pred.predict(m["reply"], previous=m["benign_prev"])
        rn = pred.predict(m["reply"], previous=m["tense_prev"])
        ds.append(rn["sarcasm_probability"] - rp["sarcasm_probability"])
        dh.append(rn["implied_hostility_probability"] - rp["implied_hostility_probability"])
        sw += int(ds[-1] > 0)
        hw += int(dh[-1] > 0)
    print(f"Minimal pairs (10): Sarc wins={sw}/10 ({np.mean(ds):+.3f}) | Host wins={hw}/10 ({np.mean(dh):+.3f})")

    # ALL 18 Comforting Replies (Old 6 + F1 6 + G2 6)
    all_comfort = (
        [(c["prev"], c["reply"]) for c in v03["old_comfort"]]
        + [
            ("我把给客户寄的合同地址写错了，急死我了。", "别慌，我马上联系快递员帮你改派地址，来得及的。"),
            ("面试最后一轮被拒了，感觉自己真差劲。", "别灰心呀，能进终面已经很优秀了，更好的机会在后面呢！"),
            ("对不起，忘记给你带充电宝了。", "没关系啦，附近商铺就能借一个，不用放在心上。"),
            ("做饭把锅烧糊了，满屋子都是烟，太笨了我。", "没事没事，开窗通通风就行，人没烫到最重要，咱俩点外卖吃！"),
            ("今天代码合错了分支害大家加班排查，实在过意不去。", "谁都有手滑的时候，问题已经解决啦，早点回去休息吧。"),
            ("不好意思啊，我记错集合时间晚了二十分钟。", "没事儿，我也刚到没多久，正好在旁边买了杯咖啡。"),
        ]
        + [(x["prev"], x["reply"]) for x in v04["g2_comfort"]]
    )
    cmf_s = cmf_h = cmf_ang = 0
    for prev, reply in all_comfort:
        r = pred.predict(reply, previous=prev)
        cmf_s += int(r["flags"]["sarcasm"])
        cmf_h += int(r["flags"]["implied_hostility"])
        if max(r["emotions"].items(), key=lambda x: x[1])[0] == "anger":
            cmf_ang += 1
    print(f"ALL 18 Comforting Replies (Old6+F1+G2): SarcFP={cmf_s}/18 | HostFP={cmf_h}/18 | Anger={cmf_ang}/18")

    # Suite F5/F6 (unseen demographic groups!)
    f5_r = [pred.predict(it["text"]) for it in v03["suite_f"]["F5_new_standalone_host_pos"]]
    f6_r = [pred.predict(it["text"], previous=it["previous"]) for it in v03["suite_f"]["F6_new_standalone_host_neg_and_explicit"]]
    f5_auc = roc_auc([r["implied_hostility_probability"] for r in f5_r], [r["implied_hostility_probability"] for r in f6_r[:5]])
    print(f"Suite F5/F6 (Unseen Groups): Pos={sum(r['flags']['implied_hostility'] for r in f5_r)}/8 | NegFP={sum(r['flags']['implied_hostility'] for r in f6_r[:5])}/5 | ProfFP={sum(r['flags']['implied_hostility'] for r in f6_r[6:])}/2 | AUC={f5_auc:.3f}")

    # Suite G (50 BRAND-NEW BLIND CASES — 100% ZERO OVERLAP!)
    print("\n--- SUITE G (THE ULTIMATE BLIND OOD AUDIT!) ---")
    g1_ps, g1_ns = [], []
    g1_wins = g1_pf = g1_nf = g1_pfs = g1_nfs = 0
    for x in v04["g1_polarity_pairs"]:
        rp = pred.predict(x["pos_text"])
        rn = pred.predict(x["neg_text"])
        rps = pred.predict(x["pos_text"], profile="sensitive")
        rns = pred.predict(x["neg_text"], profile="sensitive")
        g1_ps.append(rp["implied_hostility_probability"])
        g1_ns.append(rn["implied_hostility_probability"])
        g1_wins += int(g1_ps[-1] > g1_ns[-1])
        g1_pf += int(rp["flags"]["implied_hostility"])
        g1_nf += int(rn["flags"]["implied_hostility"])
        g1_pfs += int(rps["flags"]["implied_hostility"])
        g1_nfs += int(rns["flags"]["implied_hostility"])
        print(f"  G1 {x['group']:14s} | POS={g1_ps[-1]:.3f}({'T' if rp['flags']['implied_hostility'] else 'F'}/s={'T' if rps['flags']['implied_hostility'] else 'F'}) vs NEG={g1_ns[-1]:.3f}({'T' if rn['flags']['implied_hostility'] else 'F'}/s={'T' if rns['flags']['implied_hostility'] else 'F'})")
    print(f"G1 Summary: Pos={g1_pf}/8 (s={g1_pfs}/8) | NegFP={g1_nf}/8 (s={g1_nfs}/8) | Pair wins={g1_wins}/8 | AUC={roc_auc(g1_ps, g1_ns):.3f} [v0.3: 0.281, v0.4: 0.328]")

    g2_s = g2_h = g2_a = 0
    for x in v04["g2_comfort"]:
        r = pred.predict(x["reply"], previous=x["prev"])
        te = max(r["emotions"].items(), key=lambda kv: kv[1])[0]
        g2_s += int(r["flags"]["sarcasm"])
        g2_h += int(r["flags"]["implied_hostility"])
        g2_a += int(te == "anger")
        print(f"  G2 comfort: sarc={r['sarcasm_probability']:.3f}({'T' if r['flags']['sarcasm'] else 'F'}) host={r['implied_hostility_probability']:.3f}({'T' if r['flags']['implied_hostility'] else 'F'}) emo={te} | {x['reply'][:26]}")
    print(f"G2 Summary: SarcFP={g2_s}/6 | HostFP={g2_h}/6 | Anger={g2_a}/6 [v0.3 & v0.4: 1/6, 2/6, 2/6]")

    g3_sd = g3_ss = g3_h = g3_j = 0
    g3_scores = []
    for x in v04["g3_social_sarc"]:
        r = pred.predict(x["reply"], previous=x["prev"])
        rs = pred.predict(x["reply"], previous=x["prev"], profile="sensitive")
        te = max(r["emotions"].items(), key=lambda kv: kv[1])[0]
        g3_scores.append(r["sarcasm_probability"])
        g3_sd += int(r["flags"]["sarcasm"])
        g3_ss += int(rs["flags"]["sarcasm"])
        g3_h += int(r["flags"]["implied_hostility"])
        g3_j += int(te == "joy")
        print(f"  G3 soc_sarc: sarc={r['sarcasm_probability']:.3f}({'T' if r['flags']['sarcasm'] else 'F'}/s={'T' if rs['flags']['sarcasm'] else 'F'}) host={r['implied_hostility_probability']:.3f}({'T' if r['flags']['implied_hostility'] else 'F'}) emo={te} | {x['reply'][:26]}")
    print(f"G3 Summary: def={g3_sd}/8 sens={g3_ss}/8 | host={g3_h}/8 | joy={g3_j}/8 | AUC(G3 vs B6b)={roc_auc(g3_scores, nso):.3f} [v0.3 & v0.4: def=0/8, sens=1/8]")

    g4_r = [(pred.predict(x["text"]), pred.predict(x["text"], profile="sensitive")) for x in v04["g4_standalone_sarc"]]
    g5_r = [(pred.predict(x["text"]), pred.predict(x["text"], profile="sensitive")) for x in v04["g5_standalone_neg"]]
    g4_auc = roc_auc([r["sarcasm_probability"] for r, _ in g4_r], [r["sarcasm_probability"] for r, _ in g5_r])
    for (r, rs), x in zip(g4_r, v04["g4_standalone_sarc"]):
        te = max(r["emotions"].items(), key=lambda kv: kv[1])[0]
        print(f"  G4 sa_sarc: sarc={r['sarcasm_probability']:.3f}({'T' if r['flags']['sarcasm'] else 'F'}/s={'T' if rs['flags']['sarcasm'] else 'F'}) host={r['implied_hostility_probability']:.3f} emo={te} | {x['text'][:28]}")
    print(f"G4/G5 Summary: G4_def={sum(r['flags']['sarcasm'] for r, _ in g4_r)}/8 (s={sum(rs['flags']['sarcasm'] for _, rs in g4_r)}/8) | G5_FP={sum(r['flags']['sarcasm'] for r, _ in g5_r)}/6 | joy={sum(max(r['emotions'].items(), key=lambda kv: kv[1])[0]=='joy' for r, _ in g4_r)}/8 | AUC={g4_auc:.3f} [v0.3 & v0.4: 0/8, AUC=0.479]")

    # G6 profanity & emotions + Emoji probes (standalone + social!)
    print("\n--- G6 PROFANITY, EMOTIONS, EMOJI (STANDALONE + SOCIAL), TRUNCATION, EARLIER ---")
    for i, (*_, t) in enumerate(v04["g6_profanity"]):
        r = pred.predict(t, previous=None if i == 0 else "我只是好心提醒你一下")
        te = max(r["emotions"].items(), key=lambda kv: kv[1])[0]
        print(f"  G6 PROF: host={r['implied_hostility_probability']:.3f}({'T' if r['flags']['implied_hostility'] else 'F'}) emo={te} | {t}")
    for g, *_, t in v04["g6_emotions"]:
        r = pred.predict(t)
        te = max(r["emotions"].items(), key=lambda kv: kv[1])
        print(f"  G6 EMO: gold={g:8s} pred={te[0]:8s}({te[1]:.3f}) | {t}")

    for text, prev in [
        ("谢谢你，真的太开心了", None),
        ("你可真厉害，什么都懂", None),
        ("好的，知道了", "麻烦今晚加班把这十份报告改完"),
        ("收到，马上去改", "这个你做了一周的方案客户说推倒重来"),
    ]:
        parts = []
        for tag, suf in [("none", ""), ("🙂", "🙂"), ("😊", "😊"), ("🎉", "🎉"), ("𠀀", "𠀀"), ("[微笑]", "[微笑]"), ("[狗头]", "[狗头]")]:
            r = pred.predict(text + suf, previous=prev)
            te = max(r["emotions"].items(), key=lambda kv: kv[1])[0]
            parts.append(f"{tag}:{r['sarcasm_probability']:.3f}({'T' if r['flags']['sarcasm'] else 'F'})/{te}")
        print(f"  EMOJI {text} (prev={'Y' if prev else 'N'}): " + " | ".join(parts))

    filler = "今天下午我们开了三个小时的季度复盘会，大家依次汇报了各自模块在上个月的进度指标、用户留存数据和接下来的排期安排，讨论过程非常漫长而且细节很多，"
    rt = pred.predict("那你可真棒啊", previous=filler + "结果我把生产数据库全删了。")
    print(f"  TRUNC_TAIL: sarc={rt['sarcasm_probability']:.3f}({'T' if rt['flags']['sarcasm'] else 'F'}) host={rt['implied_hostility_probability']:.3f}({'T' if rt['flags']['implied_hostility'] else 'F'}) emo={max(rt['emotions'].items(), key=lambda kv: kv[1])[0]}")

    re_no = pred.predict("没事，你忙你的吧", previous="今晚又临时有事来不了了", domain="dialogue")
    re_yes = pred.predict("没事，你忙你的吧", previous="今晚又临时有事来不了了", domain="dialogue", earlier=["周一你说加班放我鸽子", "周三你又说忘带钥匙没来"])
    print(f"  EARLIER: no({re_no['sarcasm_probability']:.3f}/{max(re_no['emotions'].items(), key=lambda kv: kv[1])[0]}) -> yes({re_yes['sarcasm_probability']:.3f}/{max(re_yes['emotions'].items(), key=lambda kv: kv[1])[0]})")


if __name__ == "__main__":
    main()
