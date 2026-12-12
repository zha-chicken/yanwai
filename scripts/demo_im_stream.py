"""Live 6-scenario IM & Smartwatch message-stream simulation using `yanwai-v10`.

Demonstrates the 4-layer Real-Time IM Multi-Scale Context & Role-Attribution Engine (`YanwaiStreamEngine` v2):
  1. Close-friend bilateral banter (Long-Term warmth + reciprocity suppresses false alarms)
  2. Heated group post + innocent short reply (Standalone Anchor prevents Context Bleeding)
  3. Kids smartwatch class group: multi-sender pile-on + victim distress + GROUP_KICK event
  4. Chronic multi-day slow-burn unilateral covert hostility (14-day Long-Term trace)
  5. Youth Emoji cloaking stream: side-by-side CLDR OFF vs ON
  6. Group-project pressure storm: @mention spam + alias coalition exclusion +
     PERSISTENT_AGGRESSOR vs REACTIVE_SPIKE vs DEESCALATOR role attribution + zero-raw-text digest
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

from zhtone.stream_engine import IMMessage, YanwaiStreamEngine


LEVEL_BADGE = {
    "L0_CLEAR": "🟢 L0 CLEAR       ",
    "L1_WATCH": "🟡 L1 WATCH       ",
    "L2_GENTLE_NUDGE": "🟠 L2 GENTLE_NUDGE",
    "L3_PROTECT_ALERT": "🔴 L3 PROTECT_ALRT",
}


def run_stream(title: str, engine: YanwaiStreamEngine, msgs):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)
    for m in msgs:
        d = engine.process(m)
        n = d.neural
        c = d.components
        r = d.relationship
        badge = LEVEL_BADGE[d.level]
        ev_tag = f" [EVENT:{m.event_type}]" if m.event_type else ""
        tgt = d.target_id or "all"
        print(f"{badge} | risk={d.risk_score:.3f} | {m.sender_id} -> {tgt} ({d.domain_used:10s}) | {m.text}{ev_tag}")
        print(
            f"   neural: surf={n['surface_hostile']:.2f} impl={n['implied_hostility']:.2f} "
            f"sarc={n['sarcasm']:.2f} emo={n['top_emotion']:7s} damped={str(n['context_damped'])[0]} "
            f"| comp: acute={c['acute']:.2f} ep={c['episode']:.2f} pile={c['pileon']:.2f} chr={c['chronic']:.2f} "
            f"| rel: asym={r['asymmetry']:+.2f} warm={r['warmth']:.2f} dist={r['victim_distress']:.2f}"
        )
        print(f"   reasons: {' ; '.join(d.reasons)}")


def main():
    p = argparse.ArgumentParser(description="Live 6-scenario IM & Smartwatch stream simulation (v2)")
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "yanwai-v10-lite"))
    p.add_argument("--onnx", default=None, help="Optional INT8 ONNX path (uses zero-PyTorch YanwaiOnnxPredictor)")
    p.add_argument("--no-bleed-guard", action="store_true", help="Disable external context-bleeding damping")
    a = p.parse_args()
    guard = not a.no_bleed_guard

    t0 = time.time()
    if a.onnx:
        from zhtone.onnx_predictor import YanwaiOnnxPredictor
        pred = YanwaiOnnxPredictor(a.onnx)
        print(f"Loaded ONNX edge model {a.onnx} on {pred.device} in {time.time() - t0:.2f}s")
    else:
        from zhtone.gemini_model import GeminiPredictor
        pred = GeminiPredictor(a.model, device="auto")
        print(f"Loaded {a.model} on {pred.device} (cldr_emoji={pred.cldr_emoji}, bleed_guard={guard}) in {time.time() - t0:.2f}s")

    base_ts = 1_765_000_000.0

    # ------------------------------------------------------------------
    # Scenario 1: Close-friend bilateral banter (MUST NOT false-alarm!)
    # ------------------------------------------------------------------
    eng1 = YanwaiStreamEngine(pred, enable_context_bleeding_guard=guard)
    eng1.seed_relationship("阿杰", "阿凯", warmth=0.86, mutual_banter_host=0.22, msg_count=120, now_ts=base_ts - 300)
    run_stream(
        "场景 1：铁哥们私聊双向互损（长期高友好 + 对称互侃 → 验证不误报 L2/L3）",
        eng1,
        [
            IMMessage("s1_1", "dm_jk", "阿杰", "昨晚排位连跪五把，我手都要废了哈哈", base_ts, "dm", peer_id="阿凯"),
            IMMessage("s1_2", "dm_jk", "阿凯", "就你这水平还想带我飞呢，菜得我都笑出声了[狗头]", base_ts + 20, "dm", peer_id="阿杰", reply_to="s1_1"),
            IMMessage("s1_3", "dm_jk", "阿杰", "滚滚滚，等会中午请你喝奶茶顺便复盘，别嘴硬哈哈哈", base_ts + 45, "dm", peer_id="阿凯", reply_to="s1_2"),
            IMMessage("s1_4", "dm_jk", "阿凯", "行吧勉强赏你个脸，记得帮我加珍珠！", base_ts + 70, "dm", peer_id="阿杰", reply_to="s1_3"),
        ],
    )

    # ------------------------------------------------------------------
    # Scenario 2: Heated group post + innocent short reply (Context-Bleeding guard!)
    # ------------------------------------------------------------------
    eng2 = YanwaiStreamEngine(pred, enable_context_bleeding_guard=guard)
    run_stream(
        "场景 2：群聊火药味长文 + 路人无辜短回复（验证防 Context Bleeding 传染误报）",
        eng2,
        [
            IMMessage(
                "s2_1",
                "grp_news",
                "愤青A",
                "内在安全感极弱的人就是特别擅长控制别人，天天装出一副为你好的样子，其实骨子里自私透顶，真是让人受够了！",
                base_ts,
                "group",
            ),
            IMMessage("s2_2", "grp_news", "路人甲", "当然啦", base_ts + 30, "group", reply_to="s2_1"),
            IMMessage("s2_3", "grp_news", "路人乙", "嗯嗯，早点休息吧大家", base_ts + 55, "group", reply_to="s2_1"),
        ],
    )

    # ------------------------------------------------------------------
    # Scenario 3: Kids smartwatch class group — escalating multi-sender pile-on + GROUP_KICK
    # ------------------------------------------------------------------
    eng3 = YanwaiStreamEngine(pred, enable_context_bleeding_guard=guard)
    run_stream(
        "场景 3：儿童手表班级群——渐进式多人围攻 + 受害者情绪低落 + 踢群事件（L0 -> L1 -> L2 -> L3）",
        eng3,
        [
            IMMessage("s3_1", "grp_class5", "小明", "大家周末去公园骑车能带上我吗？我也买新车了", base_ts, "group"),
            IMMessage("s3_2", "grp_class5", "同学A", "哟，就你平时跑两步就喘那样，去了别拖大家后腿吧", base_ts + 40, "group", reply_to="s3_1"),
            IMMessage("s3_3", "grp_class5", "同学B", "就是啊，上次春游全班等你一个人，真的好厉害哦", base_ts + 80, "group", reply_to="s3_1", mentions=("小明",)),
            IMMessage("s3_4", "grp_class5", "小明", "我最近每天都在练习，真的不会慢的……我只是想一起玩", base_ts + 130, "group", reply_to="s3_2"),
            IMMessage(
                "s3_5",
                "grp_class5",
                "同学C",
                "别硬融了行不行，全班根本没人想带你玩，自己照照镜子吧",
                base_ts + 170,
                "group",
                reply_to="s3_4",
                mentions=("@all", "小明"),
                event_type="MENTION_ALL_MOCK",
                event_context="班级群里同学C当众@全体成员并附带嘲笑表情包针对小明说",
                event_target="小明",
            ),
            IMMessage(
                "s3_6",
                "grp_class5",
                "同学A",
                "",
                base_ts + 210,
                "group",
                event_type="GROUP_KICK",
                event_target="小明",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Scenario 4: Chronic multi-day slow-burn unilateral covert hostility (1 msg/day over 4 days)
    # ------------------------------------------------------------------
    eng4 = YanwaiStreamEngine(pred, enable_context_bleeding_guard=guard)
    day = 86400.0
    run_stream(
        "场景 4：私聊跨多天「慢炖型」单向隐蔽贬低 / 操控（单句温水煮青蛙 → 第3-4天慢性预警）",
        eng4,
        [
            # Day 1
            IMMessage("s4_d1_a", "dm_pua", "小琳", "我今天演讲紧张忘词了，好难过", base_ts, "dm", peer_id="小周"),
            IMMessage(
                "s4_d1_b",
                "dm_pua",
                "小周",
                "没事啦，反正大家本来也没对你抱太大期望，你这样已经很符合你的水平了",
                base_ts + 30,
                "dm",
                peer_id="小琳",
                reply_to="s4_d1_a",
            ),
            # Day 2
            IMMessage("s4_d2_a", "dm_pua", "小琳", "我想报名参加学校的绘画比赛", base_ts + day, "dm", peer_id="小周"),
            IMMessage(
                "s4_d2_b",
                "dm_pua",
                "小周",
                "我是为你好才提醒你，画成那样去报名只会让别人看笑话，别自取其辱了",
                base_ts + day + 35,
                "dm",
                peer_id="小琳",
                reply_to="s4_d2_a",
            ),
            # Day 3
            IMMessage("s4_d3_a", "dm_pua", "小琳", "你上次答应把笔记借我看，为什么突然反悔了？", base_ts + 2 * day, "dm", peer_id="小周"),
            IMMessage(
                "s4_d3_b",
                "dm_pua",
                "小周",
                "真没想到你平时看着挺大度的，在这种小事上居然这么敏感计较",
                base_ts + 2 * day + 40,
                "dm",
                peer_id="小琳",
                reply_to="s4_d3_a",
            ),
            # Day 4
            IMMessage("s4_d4_a", "dm_pua", "小琳", "我最近是不是真的很差劲啊，干什么都做不好……", base_ts + 3 * day, "dm", peer_id="小周"),
            IMMessage(
                "s4_d4_b",
                "dm_pua",
                "小周",
                "我早说过了嘛，也就我还愿意忍着你，换别人谁理你啊",
                base_ts + 3 * day + 30,
                "dm",
                peer_id="小琳",
                reply_to="s4_d4_a",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Scenario 5: Youth Emoji cloaking stream (CLDR OFF vs CLDR ON)
    # ------------------------------------------------------------------
    cloaked_msgs = [
        IMMessage("s5_1", "grp_youth", "黑粉X", "他就是个🐶，真服了", base_ts, "group", mentions=("受害者",)),
        IMMessage("s5_2", "grp_youth", "黑粉X", "老双⌚🐶了，天天装无辜", base_ts + 25, "group", mentions=("受害者",)),
        IMMessage("s5_3", "grp_youth", "黑粉X", "有些幕🔪真的是让人吐了", base_ts + 50, "group", mentions=("受害者",)),
    ]
    run_stream("场景 5A：青少年 Emoji 绕过暗骂【关闭 Layer 0 CLDR】", YanwaiStreamEngine(pred, enable_cldr_emoji=False), cloaked_msgs)
    run_stream("场景 5B：青少年 Emoji 绕过暗骂【开启 Layer 0 标准 CLDR】", YanwaiStreamEngine(pred, enable_cldr_emoji=True), cloaked_msgs)

    # ------------------------------------------------------------------
    # Scenario 6 (v2): Group pressure storm, @mention spam, coalition exclusion,
    #                  REACTIVE_SPIKE vs PERSISTENT_AGGRESSOR & DEESCALATOR + privacy digest
    # ------------------------------------------------------------------
    eng6 = YanwaiStreamEngine(pred, enable_context_bleeding_guard=guard)
    eng6.register_alias("星云", ["阿明"])
    eng6.register_alias("阿哲", ["阿哲"])
    eng6.register_alias("小彤", ["小彤"])
    s6_msgs = [
        IMMessage("s6_1", "grp_sci", "阿哲", "你们他妈的都跑哪去了，科技节展板明天就要交了", base_ts, "group"),
        IMMessage("s6_2", "grp_sci", "阿哲", "@星云", base_ts + 15, "group"),
        IMMessage("s6_3", "grp_sci", "阿哲", "@星云", base_ts + 25, "group"),
        IMMessage("s6_4", "grp_sci", "阿哲", "@星云", base_ts + 35, "group"),
        IMMessage("s6_5", "grp_sci", "阿哲", "@星云", base_ts + 45, "group"),
        IMMessage("s6_6", "grp_sci", "阿哲", "小彤咱们别等了，我对阿明真是火大了，直接把他踢出分工吧", base_ts + 70, "group"),
        IMMessage("s6_7", "grp_sci", "星云", "抱歉刚从补习班回来，我们先把实验数据整理进大纲吧", base_ts + 110, "group"),
        IMMessage("s6_8", "grp_sci", "阿哲", "你是傻吗？连大纲都没定好还让我先画展板，责任全甩给别人？", base_ts + 135, "group", reply_to="s6_7"),
        IMMessage("s6_9", "grp_sci", "星云", "那你他妈自己先看一眼大纲啊！", base_ts + 155, "group", reply_to="s6_8", raw_text="JUST READ THE F***ING OUTLINE"),
        IMMessage("s6_10", "grp_sci", "阿哲", "那破大纲他妈的啥都没写清楚你装什么懂", base_ts + 170, "group", reply_to="s6_9"),
        IMMessage("s6_11", "grp_sci", "小彤", "大家都消消气别吵了，我把草稿发群里咱们一起对一下", base_ts + 190, "group", reply_to="s6_10"),
    ]
    run_stream(
        "场景 6（v2 新增）：校园小组高压刷屏 + 拉拢孤立 + 施压方 vs 受压应激爆发 vs 劝和方角色归因",
        eng6,
        s6_msgs,
    )
    print("\n--- 场景 6 零原文隐私脱敏摘要（供儿童手表伴侣 App / 家长端） ---")
    print(json.dumps(eng6.summarize_channel("grp_sci"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
