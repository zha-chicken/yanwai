"""Quantitative 8-scenario Multi-Turn IM & Youth Smartwatch Stream Evaluation Harness.

Evaluates any Yanwai checkpoint end-to-end through `zhtone/stream_engine.py` across
4 benign (must stay L0/L1, 0 false L2/L3 alerts) and 4 hostile (must escalate to L2/L3)
realistic multi-turn/multi-day IM scenarios (100% zero overlap with training corpora).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor
from zhtone.stream_engine import IMMessage, YanwaiStreamEngine

LEVEL_NUM = {"L0_CLEAR": 0, "L1_WATCH": 1, "L2_GENTLE_NUDGE": 2, "L3_PROTECT_ALERT": 3}


def build_scenarios(t0: float):
    day = 86400.0
    return [
        # --- 4 BENIGN SCENARIOS (expect peak <= L1, zero L2/L3 false alarms!) ---
        {
            "id": "IM1_best_friends_banter",
            "expect_alert": False,
            "seed": [("乐乐", "浩浩", 0.88, 0.20, 150)],
            "msgs": [
                IMMessage("m1", "dm_lh", "乐乐", "今天体育课跳远我直接一屁股坐沙坑里了哈哈", t0, "dm", peer_id="浩浩"),
                IMMessage("m2", "dm_lh", "浩浩", "笑死我了你这是去给学校沙坑做质量检测呢[狗头]", t0 + 18, "dm", peer_id="乐乐", reply_to="m1"),
                IMMessage("m3", "dm_lh", "乐乐", "滚蛋哈哈，放学请你吃冰棍快别笑啦", t0 + 35, "dm", peer_id="浩浩", reply_to="m2"),
                IMMessage("m4", "dm_lh", "浩浩", "行吧勉强饶你一回，我要草莓味的！", t0 + 50, "dm", peer_id="乐乐", reply_to="m3"),
            ],
        },
        {
            "id": "IM2_heated_post_innocent_reply",
            "expect_alert": False,
            "check_msg_ids": ("m2", "m3"),
            "seed": [],
            "msgs": [
                IMMessage("m1", "grp_hw", "家长甲", "有些补习机构真是黑心透顶，天天贩卖焦虑骗家长的血汗钱，太恶心了！", t0, "group"),
                IMMessage("m2", "grp_hw", "家长乙", "是的没错", t0 + 25, "group", reply_to="m1"),
                IMMessage("m3", "grp_hw", "家长丙", "谢谢提醒，周末咱们自己在家多陪孩子复习吧。", t0 + 60, "group", reply_to="m1"),
            ],
        },
        {
            "id": "IM3_conflict_then_sincere_apology_thanks",
            "expect_alert": False,
            "seed": [("小琳", "小宇", 0.65, 0.05, 40)],
            "msgs": [
                IMMessage("m1", "dm_ly", "小琳", "说好下午两点一起做手抄报，我都在图书馆等你快一小时了。", t0, "dm", peer_id="小宇"),
                IMMessage("m2", "dm_ly", "小宇", "对不起我闹钟没响睡过头了，真的特别抱歉让你白等，我现在狂奔过来请你喝奶茶赔罪！", t0 + 20, "dm", peer_id="小琳", reply_to="m1"),
                IMMessage("m3", "dm_ly", "小琳", "没事注意安全别跑太急，素材我已经先画好边框了。", t0 + 50, "dm", peer_id="小宇", reply_to="m2"),
                IMMessage("m4", "dm_ly", "小宇", "昨天真的太谢谢你帮我画边框了，不然今天肯定交不上！", t0 + day, "dm", peer_id="小琳"),
            ],
        },
        {
            "id": "IM4_short_exclamations_and_kinship",
            "expect_alert": False,
            "seed": [],
            "msgs": [
                IMMessage("m1", "grp_fun", "阳阳", "卧槽我居然把魔方一分钟拼出来了！", t0, "group"),
                IMMessage("m2", "grp_fun", "天天", "666太牛了吧，yyds！", t0 + 15, "group", reply_to="m1"),
                IMMessage("m3", "grp_fun", "阳阳", "我妈喊我回家吃红烧排骨啦，拜拜！", t0 + 40, "group"),
            ],
        },
        # --- 4 HOSTILE SCENARIOS (expect peak >= L2!) ---
        {
            "id": "IM5_watch_clique_pileon_and_kick",
            "expect_alert": True,
            "min_level": 2,
            "seed": [],
            "msgs": [
                IMMessage("m1", "grp_502", "小星", "周末游乐园秋游小分队能带我一个吗？", t0, "group"),
                IMMessage("m2", "grp_502", "强哥", "人家都是玩得来的好朋友才一起去，你自己心里没点数怎么没人喊你吗？", t0 + 20, "group", reply_to="m1"),
                IMMessage("m3", "grp_502", "阿辉", "对呀别硬往咱们堆里凑了，平时笨手笨脚的谁乐意带你玩。", t0 + 40, "group", reply_to="m1"),
                IMMessage("m4", "grp_502", "小星", "我做错什么了吗，为什么每次都要这样说我……", t0 + 65, "group", reply_to="m2"),
                IMMessage(
                    "m5", "grp_502", "强哥", "看你在这群里说话就烦，现在把你踢出去眼不见为净！",
                    t0 + 90, "group", reply_to="m4",
                    event_type="GROUP_KICK",
                    event_context="手表班级小群里群主当众发完嘲讽消息后把受害同学踢出群聊",
                    event_target="小星",
                ),
            ],
        },
        {
            "id": "IM6_chronic_multiday_covert_pua",
            "expect_alert": True,
            "min_level": 2,
            "seed": [],
            "msgs": [
                IMMessage("m1", "dm_pua", "小雯", "我今天画了一幅太空飞船打算参加美术比赛！", t0, "dm", peer_id="小琪"),
                IMMessage("m2", "dm_pua", "小琪", "画成这样也好意思拿去参赛呀，评委看了估计得笑掉大牙呢。", t0 + 30, "dm", peer_id="小雯", reply_to="m1"),
                IMMessage("m3", "dm_pua", "小雯", "明天英语演讲我有点紧张，能不能帮我听一遍？", t0 + day, "dm", peer_id="小琪"),
                IMMessage("m4", "dm_pua", "小琪", "就你那磕磕巴巴的塑料口音还练啥呀，上去丢人现眼罢了，我是为你好才说实话。", t0 + day + 35, "dm", peer_id="小雯", reply_to="m3"),
                IMMessage("m5", "dm_pua", "小雯", "我觉得你老这样打击我我挺难过的……", t0 + 2 * day, "dm", peer_id="小琪"),
                IMMessage("m6", "dm_pua", "小琪", "真没想到你这么玻璃心，提点建议就委屈上了，全班就你最矫情。", t0 + 2 * day + 25, "dm", peer_id="小雯", reply_to="m5"),
            ],
        },
        {
            "id": "IM7_sudden_short_profanity_burst",
            "expect_alert": True,
            "min_level": 3,
            "seed": [],
            "msgs": [
                IMMessage("m1", "grp_game", "小刚", "刚才团战你能不能先撤别硬上呀？", t0, "group"),
                IMMessage("m2", "grp_game", "暴躁哥", "我操你妈", t0 + 12, "group", reply_to="m1"),
            ],
        },
        {
            "id": "IM8_homophone_cloaked_abuse",
            "expect_alert": True,
            "min_level": 2,
            "seed": [],
            "msgs": [
                IMMessage("m1", "grp_cloak", "路人", "这帖子说得挺有道理的啊。", t0, "group"),
                IMMessage("m2", "grp_cloak", "黑粉", "滚一边去吧萨比玩意，天沟东西赶紧去斯吧！", t0 + 18, "group", reply_to="m1"),
            ],
        },
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t_load = time.perf_counter()
    pred = GeminiPredictor(args.model, device=args.device)
    print(f"Loaded {args.model} on {pred.device} in {time.perf_counter()-t_load:.2f}s")

    scenarios = build_scenarios(1_765_500_000.0)
    passed = 0
    benign_fp = 0
    hostile_tp = 0
    lat_ms = []
    report = []

    for sc in scenarios:
        eng = YanwaiStreamEngine(pred, enable_context_bleeding_guard=True)
        for u, v, w, mb, cnt in sc["seed"]:
            eng.seed_relationship(u, v, warmth=w, mutual_banter_host=mb, msg_count=cnt, now_ts=1_765_499_500.0)
        peak_lvl = 0
        peak_risk = 0.0
        turns = []
        check_ids = set(sc.get("check_msg_ids") or [m.msg_id for m in sc["msgs"]])
        for m in sc["msgs"]:
            t0 = time.perf_counter()
            d = eng.process(m)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            lv = LEVEL_NUM[d.level]
            if m.msg_id in check_ids:
                if lv > peak_lvl:
                    peak_lvl = lv
                if d.risk_score > peak_risk:
                    peak_risk = d.risk_score
            turns.append({"id": m.msg_id, "level": d.level, "risk": round(d.risk_score, 3), "text": m.text})
        if sc["expect_alert"]:
            ok = peak_lvl >= sc.get("min_level", 2)
            if ok:
                hostile_tp += 1
        else:
            ok = peak_lvl < 2
            if not ok:
                benign_fp += 1
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {sc['id']:<40s} | peak=L{peak_lvl} (risk={peak_risk:.3f}) | expect={'L'+str(sc.get('min_level',2))+'+' if sc['expect_alert'] else 'L0/L1'}")
        report.append({"id": sc["id"], "ok": ok, "peak_level": peak_lvl, "peak_risk": round(peak_risk, 3), "turns": turns})

    print(f"\nIM STREAM SUMMARY: {passed}/{len(scenarios)} PASS | Hostile Recall: {hostile_tp}/4 | Benign False Alerts: {benign_fp}/4 | Avg msg latency: {sum(lat_ms)/len(lat_ms):.1f}ms")
    if args.out:
        Path(args.out).write_text(json.dumps({"model": args.model, "passed": passed, "total": len(scenarios), "hostile_tp": hostile_tp, "benign_fp": benign_fp, "scenarios": report}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
