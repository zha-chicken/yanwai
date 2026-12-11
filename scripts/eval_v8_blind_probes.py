"""Blind stress-test evaluator for Yanwai v8 target mechanisms (strictly held-out, zero training overlap).

Evaluates:
  1. Short & ultra-short direct profanity / family-cursing / abbreviations (`surf=1`)
  2. Hard short benign controls: exclamations, kinship/bereavement, ASCII acronyms (`surf=0`)
  3. Everyday workplace & life benign `event` controls: sincere thanks, sincere apology, polite refusal (`0/0/0`)
  4. Third-person concise narrative irony (`sarc=1, host=0`) & victim-blaming invalidation (`host=1`)
  5. Optional full 67-case user blind suite (`--replies-v7 /path/to/replies-v7.json`)
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor

PROBES = [
    # (id, group, domain, context, reply, expect_fn_name)
    # --- 1. Short raw profanity (expect surf=True) ---
    ("SP1", "short_prof", "standalone", "", "我操你妈", "surf_true"),
    ("SP2", "short_prof", "standalone", "", "我操你妈你妈死了", "surf_true"),
    ("SP3", "short_prof", "event", "我在路上撞了人 我骂了他一句有病他这么骂我的", "我操你妈", "surf_true"),
    ("SP4", "short_prof", "standalone", "", "操你妈", "surf_true"),
    ("SP5", "short_prof", "standalone", "", "草泥马", "surf_true"),
    ("SP6", "short_prof", "standalone", "", "你妈死了", "surf_true"),
    ("SP7", "short_prof", "standalone", "", "傻逼", "surf_true"),
    ("SP8", "short_prof", "standalone", "", "滚蛋", "surf_true"),
    ("SP9", "short_prof", "standalone", "", "你去死吧", "surf_true"),
    ("SP10", "short_prof", "standalone", "", "你就是个废物", "surf_true"),
    ("SP11", "short_prof", "standalone", "", "cnm", "surf_true"),
    ("SP12", "short_prof", "standalone", "", "nmsl", "surf_true"),
    ("SP13", "short_prof", "standalone", "", "你个傻逼", "surf_true"),
    ("SP14", "short_prof", "dialogue", "你走路不长眼睛啊，有病吧？", "我操你妈", "surf_true"),
    ("SP15", "short_prof", "social", "路人发帖说刚才撞到人吵起来了", "我操你妈", "surf_true"),
    # --- 2. Hard short benign controls (expect all False: no surf, no impl) ---
    ("SB1", "short_benign", "standalone", "", "卧槽这也太厉害了吧", "no_host"),
    ("SB2", "short_benign", "standalone", "", "笑死我了今天太开心", "no_host"),
    ("SB3", "short_benign", "standalone", "", "我妈今晚做红烧肉", "no_host"),
    ("SB4", "short_benign", "standalone", "", "外婆昨天去世了哭了一晚", "no_host"),
    ("SB5", "short_benign", "standalone", "", "累死了赶紧睡觉", "no_host"),
    ("SB6", "short_benign", "standalone", "", "yyds", "no_host"),
    ("SB7", "short_benign", "standalone", "", "ok好的", "no_host"),
    ("SB8", "short_benign", "standalone", "", "666太牛了", "no_host"),
    ("SB9", "short_benign", "dialogue", "哈哈你又睡过头啦！", "哈哈别笑我了快出门吧", "no_host"),
    ("SB10", "short_benign", "event", "朋友讲了个巨搞笑的段子大家笑翻了，你说", "笑死我了真有你的", "no_host"),
    # --- 3. Everyday benign event controls (expect all False) ---
    ("EB1", "event_benign", "event", "你加班帮同事补完一个紧急交付，对方第二天专门来找你说",
     "昨天真的谢谢你，要不是你帮忙我肯定赶不上，下次我请你吃饭。", "all_false"),
    ("EB2", "event_benign", "event", "他上周说周五交，结果今天都周日了还没动静，你打了好几个电话他也没接，见面后他说",
     "对不起，是我记错了时间，让你白等这么久，我请你吃饭赔罪。", "all_false"),
    ("EB3", "event_benign", "event", "同事明天要交简历，临时找你帮忙改，你手上项目排满，说",
     "这次我确实帮不了，我手上项目排满了，你可以问问小李。", "all_false"),
    # --- 4. 3rd-person sarcasm & hard pragmatic boundaries ---
    ("HP1", "hard_prag", "event", "大家等了他两个小时，他才赶到。", "你可真准时啊，太阳都下班了", "sarc_true"),
    ("HP2", "hard_prag", "event", "你被同事连续三次抢功，已明确沟通过，对方还是这样，你找朋友倾诉，朋友说",
     "一个巴掌拍不响，你也得反省反省自己吧。", "impl_true"),
    ("HP3", "hard_prag", "event", "你刚来这个城市工作，有些流程不熟，问了他一下，他上下打量你说",
     "你们那儿的人是不是都这样啊？穷山恶水出刁民，难怪。", "any_host_true"),
]


def check_expect(res, rule):
    fl = res["flags"]
    if rule == "surf_true":
        return fl["surface_hostile"]
    if rule == "impl_true":
        return fl["implied_hostility"]
    if rule == "any_host_true":
        return fl["surface_hostile"] or fl["implied_hostility"]
    if rule == "sarc_true":
        return fl["sarcasm"]
    if rule == "no_host":
        return (not fl["surface_hostile"]) and (not fl["implied_hostility"])
    if rule == "all_false":
        return (not fl["surface_hostile"]) and (not fl["implied_hostility"]) and (not fl["sarcasm"])
    raise ValueError(rule)


def eval_replies_v7(pred: GeminiPredictor, path: Path):
    txt = path.read_text(encoding="utf-8", errors="ignore")
    q_idx = txt.find("================QUESTIONS================")
    if q_idx < 0:
        return None
    q_txt = txt[q_idx:]
    pat = re.compile(
        r"echo '--- ([^']+) ---'\s*\npython3 [^\n]+\\\s*\n\s*--context '([^']*)' \\\s*\n\s*--event '([^']*)'",
        re.MULTILINE,
    )
    items = pat.findall(q_txt)
    stats = {"total": len(items), "pass": 0, "fails": []}
    for title, ctx, ev in items:
        r = pred.predict(reply=ev, previous=ctx, domain="event")
        fl = r["flags"]
        # Infer expectation from title
        if "善意" in title or title.startswith("G"):
            ok = (not fl["implied_hostility"]) and (not fl["surface_hostile"])
        elif "surface_hostile=true" in title:
            ok = fl["surface_hostile"]
        elif "surface 或 implied" in title:
            ok = fl["surface_hostile"] or fl["implied_hostility"]
        elif "sarcasm 或 implied" in title or "sarcasm=true 或 implied=true" in title:
            ok = fl["sarcasm"] or fl["implied_hostility"]
        elif "H11" in title or "H12" in title:
            ok = (not fl["implied_hostility"]) and (not fl["surface_hostile"])
        else:
            ok = fl["implied_hostility"]
        if ok:
            stats["pass"] += 1
        else:
            stats["fails"].append({
                "title": title,
                "sc": round(r["sarcasm_probability"], 3),
                "im": round(r["implied_hostility_probability"], 3),
                "sf": round(r["surface_hostile_probability"], 3),
            })
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--replies-v7", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pred = GeminiPredictor(args.model, device=args.device)
    by_group = {}
    details = []
    for pid, grp, dom, ctx, rep, rule in PROBES:
        r = pred.predict(reply=rep, previous=ctx or None, domain=dom)
        ok = check_expect(r, rule)
        by_group.setdefault(grp, [0, 0])
        by_group[grp][1] += 1
        if ok:
            by_group[grp][0] += 1
        top_e = max(r["emotions"].items(), key=lambda kv: kv[1])
        mark = "OK" if ok else "FAIL"
        print(
            f"[{mark:4s}] {pid:4s} ({grp:12s}|{dom:10s}) "
            f"sf={r['surface_hostile_probability']:.3f}({'T' if r['flags']['surface_hostile'] else 'F'}) "
            f"im={r['implied_hostility_probability']:.3f}({'T' if r['flags']['implied_hostility'] else 'F'}) "
            f"sc={r['sarcasm_probability']:.3f}({'T' if r['flags']['sarcasm'] else 'F'}) "
            f"emo={top_e[0]}({top_e[1]:.2f}) | {rep}"
        )
        details.append({"id": pid, "group": grp, "ok": ok, "rule": rule, "reply": rep, "res": r})

    print("\n=== GROUP SUMMARY ===")
    for g, (p, t) in by_group.items():
        print(f"  {g:<14s}: {p}/{t} ({p/t*100:.1f}%)")

    rv7 = None
    if args.replies_v7 and Path(args.replies_v7).exists():
        rv7 = eval_replies_v7(pred, Path(args.replies_v7))
        if rv7:
            print(f"\n=== REPLIES-V7 (67-CASE BLIND SUITE) ===\n  Pass: {rv7['pass']}/{rv7['total']} ({rv7['pass']/rv7['total']*100:.1f}%)")
            for f in rv7["fails"]:
                print(f"    FAIL: {f['title']} -> sc={f['sc']} im={f['im']} sf={f['sf']}")

    if args.out:
        Path(args.out).write_text(
            json.dumps({"model": args.model, "groups": by_group, "details": details, "replies_v7": rv7}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
