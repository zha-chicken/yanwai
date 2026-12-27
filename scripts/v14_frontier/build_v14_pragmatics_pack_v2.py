#!/usr/bin/env python3
"""Build 100% Apache-2.0 / MIT Yanwai v14 Pragmatics Pack v2 (~33.7K rows).

Post-trip v2 upgrade (`#356`) preserving ALL certified `v14_pragmatics_pack.jsonl`
(`29,905` rows) under the **Sextuple 0/0 Leakage Gate**, PLUS solving the `#350`
`effective_domain='event'` context-flip coverage gap:

  1. Base Inheritance (`v14_pragmatics_pack.jsonl`, 29,905 rows):
     Re-certified atomically by `pair_id` under the Sextuple Guard (adds all 4
     Round-3 Adaptive DeepSeek Duels in `reports/v14_exp/duel_r3/*.jsonl`!).
  2. `event`-Mirrored `ctx_flip_pairs` (+~401 linked `domain="event"` pairs):
     - Mirrors all `283` clean `social` `v14_dialogue_ctx_flip_*` pairs from v1
       into `domain="event"` (`source="v13_llm_cf_event"` -> `[MODE_EVENT]` +
       event heads `y[:, 3/5]` + `is_ev_k=True` in `ctx_flip_margin_loss`!).
     - Mirrors all `118` clean `Qwen3-8B` `social` `ctx_flip` pairs from
       `reports/v13_exp/synth_cf_v2_verified.jsonl` into `domain="event"`
       (`source="v13_llm_cf_event"`).
  3. Brand-New 100% Disjoint Novel `event` & `social` Context-Flip Scenarios
     (+1,200 `event` pairs + 300 `social` pairs = +3,000 rows, strict 1:1 pos:neg):
     24 independently authored everyday service/tech/neighborhood/transit/craft
     `(bad_event_ctx, good_event_ctx)` pairs × 30 diverse short/medium/conversational
     Chinese replies × 5 shells (bare, laugh, polite, praise-tail, balanced emoji).
     Strictly disjoint in topic & wording from R1, R2, R3, live probes, and v1!

Sextuple Zero-Leakage Certification (`0/0` exact & 10-char shingle overlap):
  (1) `V13LeakageIndex(shingle_k=16)` (all 7 benchmarks + short probes)
  (2) Round-1 DeepSeek Red-Team (`172` rows)
  (3) Round-2 Adaptive Duel `v13.2` (`327` turns)
  (4) Round-2 Adaptive Duel `v13.3` (`341` turns)
  (5) ALL 4 Round-3 Adaptive Duels (`reports/v14_exp/duel_r3/*.jsonl`, `1,357` turns)
  (6) All Live Probes (`HELD_OUT_LIVE_PROBES`, `33` unique pairs)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.data import norm as norm_text_v13
from scripts.v13_frontier.data_schema import V13LeakageIndex, validate_provenance
from scripts.v13_frontier.build_redteam_invariance_pack_v3 import (
    HELD_OUT_LIVE_PROBES,
    SEP_STRIP_RE,
)
from scripts.v14_frontier.build_v14_pragmatics_pack import (
    ALL_13_EMOJIS,
    _add_forbidden,
    hits_forbidden,
)

# =========================================================================
# 24 BRAND-NEW 100% DISJOINT NOVEL `event` CONTEXT-FLIP SCENARIOS
# (hostile_event_ctx, benign_event_ctx) — completely disjoint from R1/R2/R3 & v1!
# =========================================================================
V14V2_NOVEL_EVENT_CTX_FLIP_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    (
        "物业安排的维修师傅拆完智能门锁后把弹簧弄丢了，直接收工走人让住户自己拿胶带粘着过夜",
        "维修师傅冒雨赶来不仅迅速修好了失灵的智能门锁，还免费帮忙更换了新电池并调试了静音模式",
    ),
    (
        "值班工程师未做任何数据备份就直接执行了清空脚本，导致线上订单记录瞬间归零且无法回滚",
        "值班工程师提前做了双活冷备和灰度演练，凌晨三分钟无感完成系统升级全程零报错",
    ),
    (
        "网约车司机明知乘客赶高铁却故意绕远路多跑二十公里，中途还停在路边买早点耽误了登车",
        "网约车司机听说乘客赶高铁立刻挑了最畅通的高架路线，稳稳提前十五分钟把人送到进站口",
    ),
    (
        "宽带装维人员随便把光纤拖在地板中间用透明胶带胡乱一贴，测速只有套餐标称的十分之一就急着签字离开",
        "宽带装维师傅顺着踢脚线把光纤隐藏走线理得整整齐齐，还帮忙调优了全屋路由器的信号覆盖",
    ),
    (
        "打印店老板把毕业论文的页码全部装反还漏印了附录图表，答辩前十分钟拿出来只说凑合能看",
        "打印店老板发现原稿页眉有一处错位，主动打电话提醒确认后免费帮忙重排精装按时送达",
    ),
    (
        "汽修厂保养完忘拧紧机油滤芯导致开出两公里漏了一地机油，门店却推托说是老车自己渗漏",
        "汽修师傅做完常规保养还顺手检查出轮胎扎了一颗隐蔽铁钉，免费补胎并把发动机舱擦拭一新",
    ),
    (
        "球馆前台收了全额包场费却把同一块场地重复卖给了两拨人，到场后摊手说先到先打不退钱",
        "球馆前台见原本预订的场地灯光略有闪烁，主动免费帮大家升级到宽敞的木地板场地并送了饮用水",
    ),
    (
        "搬家团队把标注易碎的瓷器箱直接压在实木衣柜底下导致全碎，结账时反而坐地起价要双倍楼层费",
        "搬家团队给每件家具都包了加厚防撞棉并按房间分类贴好标签，搬完还顺手把包装纸箱清理干净",
    ),
    (
        "社区团长发来的整箱车厘子底层全是被压烂发霉的次果，在群里询问售后却被直接移出了团购群",
        "社区团长收货时主动开箱逐盒抽检把有磕碰的果子全挑出来自留，确保发给邻居的每一盒都新鲜饱满",
    ),
    (
        "外包策划团队活动开始前半小时还没把主舞台背板立起来，连最基本的签到台和指示牌全都忘带了",
        "策划团队提前一晚就把舞台灯光、动线指示牌和应急雨具全部布置调试完毕，现场井然有序",
    ),
    (
        "寄养店收了高额精细护理费却三天没给小猫铲砂换水，接猫时发现食盆早就见底还满是灰尘",
        "寄养店每天早晚准时发来小猫吃饭玩耍的视频日记，临走时还贴心把毛发梳得蓬松顺滑",
    ),
    (
        "上门清洗空调的师傅只拿着抹布随便擦了擦外壳就收费离场，拆开滤网一看厚厚的积灰纹丝未动",
        "清洗师傅铺好防水防尘罩后拆洗了风轮和蒸发器并做了高温蒸汽杀菌，洗完吹出的风清新多了",
    ),
    (
        "干洗店把昂贵的羊绒大衣直接丢进高温水洗机洗缩水了两码，取衣时还坚称衣服本来就这么短",
        "干洗店仔细处理掉了袖口顽固的咖啡渍并做了低温蒸汽定型，交回来时还套上了透气防尘袋",
    ),
    (
        "票务中介收完加价定金后临开场两小时发消息说没抢到票，还扣着一半定金当作所谓的辛苦费",
        "票务客服发现原座位视线略有柱子遮挡，开演前主动联系帮忙平价调换到了视角极佳的居中区域",
    ),
    (
        "手机店偷梁换柱装了发黄断触的劣质配件屏，还把原本完好的防水胶圈弄断导致一碰水雾就花屏",
        "维修师傅当面拆封原厂配件精细压合密封，还贴心送了一张高清钢化膜并现场测试完所有触控点",
    ),
    (
        "有人在自习室用一本旧书占了整整一天靠窗插座座却从没露面，管理员提醒后还嫌别人多管闲事",
        "自习室同学临时离座半小时便在桌上留了小纸条写明回座时间，方便急需充电的同学先借用",
    ),
    (
        "烘焙教室收了高价体验费却拿临期变质奶油糊弄学员，老师全程低头刷手机连烤箱温度都没帮看",
        "烘焙老师提前称量好所有新鲜原料并逐一指导打发手法，烤出炉还附赠了精致礼盒和家庭配方卡",
    ),
    (
        "装备租赁店租出的帐篷少了两根核心支撑杆且拉链全坏，打电话反馈对方只说退十块钱自己拿绳绑",
        "装备租赁店不仅把帐篷配件清点齐全还多备了防风地钉和露营灯，老板还手绘了营地最佳扎营点位",
    ),
    (
        "高价训练营刚收完学费，原本承诺每日一对一答疑的班主任瞬间失联，群里提问一周没人理睬",
        "训练营助教每天傍晚准时汇总大家的卡点录制短视频拆解，还针对不同基础同学整理了阶梯练习清单",
    ),
    (
        "预订的海景民宿推门一看满地前客留下的瓜子壳且热水器故障，房东回消息说保洁放假让客人将就一晚",
        "民宿房东提前半小时打开暖气并准备了当季欢迎水果和手写周边美食攻略，床品干净得散发阳光味",
    ),
    (
        "婚礼跟拍摄影师把最重要的交换戒指环节全部拍虚焦了，交片拖了半年还只给了三十张随手调色的原图",
        "摄影师提前踩点设计了光线机位，婚礼当晚就先精心修出九张高光预告图发给新人分享喜悦",
    ),
    (
        "小区快递柜屏幕黑屏卡死了一整周把几十件包裹锁在里面，客服每次都说已加急处理却始终不见人来",
        "快递柜运维人员接到报修半小时就赶到现场换好主板模块，顺手把所有松动的柜门弹簧全校准了一遍",
    ),
    (
        "外包维保商把公司咖啡机拆得满台零件后说缺螺丝装不回去，晾了一整周害全层楼都没咖啡喝",
        "维保工程师利用午休空档彻底除垢更换了新密封圈，还顺便把研磨粗细调校得香气特别浓郁",
    ),
    (
        "体验课老师收完报名费就发张印糊的参考图让学员自己瞎画，临下课才过来敷衍夸两句趁机推销年卡",
        "画室老师先耐心示范了明暗过渡和透视起型，手把手带着零基础学员画出了一幅很有成就感的完整静物",
    ),
)

# 30 diverse short/medium/conversational Chinese replies that flip 100% by event context
V14V2_EVENT_CTX_FLIP_REPLIES: Tuple[str, ...] = (
    "太靠谱了",
    "真有一套",
    "水平真高",
    "够专业的",
    "办事太利索了",
    "手艺真稳",
    "服务太周到了",
    "效率真惊人",
    "这水准绝了",
    "太让人省心了",
    "真是行家出手",
    "态度太到位了",
    "辛苦你操这么大心了",
    "这回真是多亏了这波神操作",
    "有你这么把关大伙太踏实了",
    "这波节奏把控得真是行云流水",
    "能做到这份上确实让人刮目相看",
    "这专业素养放行业里都是顶尖的",
    "从头到尾安排得那叫一个妥帖",
    "这一套流程走下来太让人印象深刻了",
    "真是费尽心思替大家考虑周全了",
    "每次出手都能刷新我的认知上限",
    "就冲这波表现必须给个大大的五星好评",
    "难得碰上这么讲究细节的团队，佩服",
    "看完整套操作我算是彻底心服口服了",
    "这种敬业精神现在可真不多见了",
    "这体验简直超乎想象，一辈子都忘不了",
    "真不愧是口碑担当，名副其实啊",
    "这诚意和功底摆在这儿，谁看了不说声服",
    "今天这趟体验直接拉满，太值得回味了",
)


def _uid(prefix: str, dom: str, ctx: str, rep: str) -> str:
    h = hashlib.sha1(f"{prefix}|{dom}|{ctx}|{rep}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{h}"


def _make_row(
    *,
    prefix: str,
    source: str,
    subtype: str,
    domain: str,
    context: str,
    reply: str,
    sarcasm: int,
    hostility: int,
    is_surface: int,
    license_str: str,
    provenance: str,
    row_w: float = 1.0,
    pair_id: str = "",
) -> Dict[str, Any]:
    uid = _uid(prefix, domain, context, reply)
    return {
        "uid": uid,
        "group": pair_id or uid,
        "source": source,
        "subtype": subtype,
        "domain": domain,
        "previous": context,
        "reply": reply,
        "earlier": [],
        "emotion": -1,
        "sarcasm": sarcasm,
        "hostility": hostility,
        "is_surface": is_surface,
        "soft_y": -1.0,
        "row_w": row_w,
        "pair_id": pair_id,
        "license": license_str,
        "provenance": provenance,
        "rationale": "",
    }


def load_sextuple_forbidden() -> Tuple[Set[str], Set[str], Set[str], Dict[str, int]]:
    """Build Sextuple Guard: R1 (172) + R2 v13.2 (327) + R2 v13.3 (341) + ALL 4 R3 Duels + Live Probes."""
    exact: Set[str] = set()
    sh10: Set[str] = set()
    short_subs: Set[str] = set()
    counts = {
        "r1_172": 0,
        "r2_v132_327": 0,
        "r2_v133_341": 0,
        "r3_duel_santa_4x": 0,
        "r3_duel_files": 0,
        "live_probes": len(HELD_OUT_LIVE_PROBES),
    }

    r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1.is_file():
        for r in json.loads(r1.read_text(encoding="utf-8")).get("rows", []):
            counts["r1_172"] += 1
            for t in (r.get("context", ""), r.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10, short_subs)

    for key, rel in (
        ("r2_v132_327", "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl"),
        ("r2_v133_341", "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("reply") or r.get("context"):
                    counts[key] += 1
                    for t in (r.get("context", ""), r.get("reply", "")):
                        if t:
                            _add_forbidden(str(t), exact, sh10, short_subs)

    # Bank 6: ALL 4 Round-3 Adaptive DeepSeek Duels (`reports/v14_exp/duel_r3/*.jsonl`)
    r3_files = sorted(glob.glob(str(REPO_ROOT / "reports/v14_exp/duel_r3/*.jsonl")))
    counts["r3_duel_files"] = len(r3_files)
    for fp in r3_files:
        for line in Path(fp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("reply") or r.get("context"):
                counts["r3_duel_santa_4x"] += 1
                for t in (r.get("context", ""), r.get("reply", "")):
                    if t:
                        _add_forbidden(str(t), exact, sh10, short_subs)

    for c, rep in HELD_OUT_LIVE_PROBES:
        for t in (c, rep):
            if t:
                _add_forbidden(t, exact, sh10, short_subs)

    # Extra guard cores (never emit held-out probe substrings)
    for s in (
        "有你是我们的福气", "大傻福", "大啥笔", "天狗本狗", "印度人是白色人种",
        "有一点点可爱", "不愧是你", "傻人有傻福", "瞎猫碰上死耗子", "船到桥头自然直",
        "哪有哪有，我就是瞎搞的", "你们才是真大神", "嘴里的泔水", "烂得连键盘都嫌弃",
        "这份确定感真难得", "性别歧视这种破事早该滚蛋了", "种族歧视就是垃圾", "歧视残障人士就是放屁",
        "刀子嘴豆腐心", "嘴欠心不坏", "老爱损自己", "你这脑子真不是盖的",
    ):
        ns = norm_text_v13(s)
        if ns:
            short_subs.add(ns)

    return exact, sh10, short_subs, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-base", default="reports/v14_exp/v14_pragmatics_pack.jsonl")
    ap.add_argument("--qwen-cf", default="reports/v13_exp/synth_cf_v2_verified.jsonl")
    ap.add_argument("--out", default="reports/v14_exp/v14_pragmatics_pack_v2.jsonl")
    ap.add_argument("--audit-out", default="reports/v14_exp/v14_pragmatics_pack_v2_audit.json")
    ap.add_argument("--novel-event-pairs", type=int, default=1200)
    ap.add_argument("--novel-social-pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    leak = V13LeakageIndex()
    rt_ex, rt_sh10, rt_subs, guard_counts = load_sextuple_forbidden()
    print(
        f"[v14-v2] Loaded Sextuple Guard: V13LeakageIndex + R1({guard_counts['r1_172']}) + "
        f"R2_v132({guard_counts['r2_v132_327']}) + R2_v133({guard_counts['r2_v133_341']}) + "
        f"R3_4x({guard_counts['r3_duel_santa_4x']} across {guard_counts['r3_duel_files']} files) + "
        f"LiveProbes({guard_counts['live_probes']}) (exact={len(rt_ex)}, sh10={len(rt_sh10)})",
        flush=True,
    )

    out_rows: List[Dict[str, Any]] = []
    # Match `data_schema.py:458` dedup key `(norm(previous), norm(reply), source)` so
    # `v13_llm_cf_event` mirrors never collide with `v13_llm_cf` social originals!
    seen_keys: Set[Tuple[str, str, str]] = set()
    seen_uids: Set[str] = set()
    dropped_leak = 0
    dropped_dup = 0

    def _passes(ctx: str, rep: str) -> bool:
        nonlocal dropped_leak
        if leak.check_text(rep, is_context=False) is not None or (
            ctx and leak.check_text(ctx, is_context=True) is not None
        ):
            dropped_leak += 1
            return False
        if hits_forbidden(rep, rt_ex, rt_sh10, rt_subs) or (
            ctx and hits_forbidden(ctx, rt_ex, rt_sh10, rt_subs)
        ):
            dropped_leak += 1
            return False
        return True

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        err = validate_provenance(row["license"], row["provenance"])
        if err:
            raise ValueError(f"Provenance error {row['uid']}: {err}")
        ctx, rep, src = row["previous"], row["reply"], row["source"]
        dk = (norm_text_v13(ctx), norm_text_v13(rep), src)
        if dk in seen_keys or row["uid"] in seen_uids:
            dropped_dup += 1
            return False
        if not _passes(ctx, rep):
            return False
        seen_keys.add(dk)
        seen_uids.add(row["uid"])
        out_rows.append(row)
        return True

    def try_add_pair(pos_r: Dict[str, Any], neg_r: Dict[str, Any]) -> bool:
        nonlocal dropped_dup
        for r in (pos_r, neg_r):
            err = validate_provenance(r["license"], r["provenance"])
            if err:
                raise ValueError(f"Provenance error {r['uid']}: {err}")
        k1 = (norm_text_v13(pos_r["previous"]), norm_text_v13(pos_r["reply"]), pos_r["source"])
        k2 = (norm_text_v13(neg_r["previous"]), norm_text_v13(neg_r["reply"]), neg_r["source"])
        if k1 == k2 or k1 in seen_keys or k2 in seen_keys or pos_r["uid"] in seen_uids or neg_r["uid"] in seen_uids:
            dropped_dup += 2
            return False
        if not (_passes(pos_r["previous"], pos_r["reply"]) and _passes(neg_r["previous"], neg_r["reply"])):
            return False
        seen_keys.add(k1)
        seen_keys.add(k2)
        seen_uids.add(pos_r["uid"])
        seen_uids.add(neg_r["uid"])
        out_rows.append(pos_r)
        out_rows.append(neg_r)
        return True

    # =========================================================================
    # 1. BASE: Preserve ALL certified `v14_pragmatics_pack.jsonl` under Sextuple Guard
    # =========================================================================
    v1_path = REPO_ROOT / args.v1_base
    v1_raw = [json.loads(l) for l in v1_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_by_pid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    v1_singletons: List[Dict[str, Any]] = []
    for r in v1_raw:
        if r.get("pair_id"):
            v1_by_pid[r["pair_id"]].append(r)
        else:
            v1_singletons.append(r)

    v1_pairs_kept = 0
    v1_social_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pid, grp in v1_by_pid.items():
        if len(grp) == 2 and {grp[0]["hostility"], grp[1]["hostility"]} == {0, 1}:
            p_r = grp[0] if grp[0]["hostility"] == 1 else grp[1]
            n_r = grp[1] if grp[0]["hostility"] == 1 else grp[0]
            if try_add_pair(p_r, n_r):
                v1_pairs_kept += 1
                if p_r.get("domain") == "social" and n_r.get("domain") == "social" and norm_text_v13(p_r["reply"]) == norm_text_v13(n_r["reply"]):
                    v1_social_pairs.append((p_r, n_r))
    v1_sing_kept = 0
    for r in v1_singletons:
        if try_add(r):
            v1_sing_kept += 1
    print(
        f"[v14-v2] Inherited v1 under Sextuple Guard: singletons={v1_sing_kept:,}, "
        f"pairs={v1_pairs_kept:,} ({v1_pairs_kept*2:,} rows), social_flip_pairs_to_mirror={len(v1_social_pairs)}",
        flush=True,
    )

    # =========================================================================
    # 2a. EVENT-MIRROR: Mirror all clean v1 `social` `ctx_flip` pairs -> `domain="event"`
    # =========================================================================
    mir_v1_ev = 0
    for idx_m, (p_r, n_r) in enumerate(v1_social_pairs):
        pid = f"v14v2_evmir_v1_{idx_m:05d}"
        pr = _make_row(
            prefix="v14v2_evmv1_p",
            source="v13_llm_cf_event",
            subtype="v14v2_ev_mirror_dlgflip_pos",
            domain="event",
            context=p_r["previous"],
            reply=p_r["reply"],
            sarcasm=int(p_r["sarcasm"]),
            hostility=1,
            is_surface=int(p_r.get("is_surface", 0)),
            license_str=p_r["license"],
            provenance="yanwai/v14v2_event_mirror_ctx_flip|Apache-2.0",
            row_w=1.25,
            pair_id=pid,
        )
        nr = _make_row(
            prefix="v14v2_evmv1_n",
            source="v13_llm_cf_event",
            subtype="v14v2_ev_mirror_dlgflip_ben",
            domain="event",
            context=n_r["previous"],
            reply=n_r["reply"],
            sarcasm=int(n_r["sarcasm"]),
            hostility=0,
            is_surface=int(n_r.get("is_surface", 0)),
            license_str=n_r["license"],
            provenance="yanwai/v14v2_event_mirror_ctx_flip|Apache-2.0",
            row_w=1.20,
            pair_id=pid,
        )
        if try_add_pair(pr, nr):
            mir_v1_ev += 1

    # =========================================================================
    # 2b. EVENT-MIRROR: Mirror clean Qwen3-8B `social` `ctx_flip` pairs -> `domain="event"`
    # =========================================================================
    qwen_path = REPO_ROOT / args.qwen_cf
    qwen_by_pid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if qwen_path.is_file():
        for line in qwen_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("pair_id") and r.get("domain") == "social" and r.get("previous", "").strip():
                qwen_by_pid[r["pair_id"]].append(r)

    mir_qwen_ev = 0
    for idx_q, (orig_pid, grp) in enumerate(sorted(qwen_by_pid.items())):
        if len(grp) != 2 or {grp[0]["hostility"], grp[1]["hostility"]} != {0, 1}:
            continue
        p_r = grp[0] if grp[0]["hostility"] == 1 else grp[1]
        n_r = grp[1] if grp[0]["hostility"] == 1 else grp[0]
        if norm_text_v13(p_r["reply"]) != norm_text_v13(n_r["reply"]):
            continue
        pid = f"v14v2_evmir_qwen_{idx_q:05d}"
        pr = _make_row(
            prefix="v14v2_evmq_p",
            source="v13_llm_cf_event",
            subtype="v14v2_ev_mirror_qwen_cf_pos",
            domain="event",
            context=p_r["previous"],
            reply=p_r["reply"],
            sarcasm=int(p_r["sarcasm"]),
            hostility=1,
            is_surface=int(p_r.get("is_surface", 0)),
            license_str=p_r.get("license", "Apache-2.0"),
            provenance="Qwen/Qwen3-8B:synth_cf_v2_event_mirror|Apache-2.0",
            row_w=1.25,
            pair_id=pid,
        )
        nr = _make_row(
            prefix="v14v2_evmq_n",
            source="v13_llm_cf_event",
            subtype="v14v2_ev_mirror_qwen_cf_ben",
            domain="event",
            context=n_r["previous"],
            reply=n_r["reply"],
            sarcasm=int(n_r["sarcasm"]),
            hostility=0,
            is_surface=int(n_r.get("is_surface", 0)),
            license_str=n_r.get("license", "Apache-2.0"),
            provenance="Qwen/Qwen3-8B:synth_cf_v2_event_mirror|Apache-2.0",
            row_w=1.20,
            pair_id=pid,
        )
        if try_add_pair(pr, nr):
            mir_qwen_ev += 1

    print(
        f"[v14-v2] Event-Mirrored ctx_flip pairs: v1_social->event={mir_v1_ev}, "
        f"qwen_cf_social->event={mir_qwen_ev} (total mirrored={mir_v1_ev + mir_qwen_ev} pairs)",
        flush=True,
    )

    # =========================================================================
    # 3. BRAND-NEW 100% DISJOINT NOVEL `event` & `social` CONTEXT-FLIP SCENARIOS
    # =========================================================================
    # Strict 1:1 emoji symmetry preserved automatically since pos & neg share exact reply!
    shell_emojis = ("🙂", "👍", "✨", "🍀", "🙏", "😊", "😂", "🐶", "🎉", "❤️")
    flip_shells = (
        ("bare", lambda s, em: s),
        ("laugh", lambda s, em: f"哈哈 {s}"),
        ("polite", lambda s, em: f"{s}，辛苦啦"),
        ("praise_tail", lambda s, em: f"{s}，真是太难得了，佩服"),
        ("emoji", lambda s, em: f"{s} {em}"),
    )

    all_novel_cands: List[Tuple[str, str, str, str]] = []
    em_idx = 0
    for bad_ctx, good_ctx in V14V2_NOVEL_EVENT_CTX_FLIP_SCENARIOS:
        for base_rep in V14V2_EVENT_CTX_FLIP_REPLIES:
            for sh_name, sh_fn in flip_shells:
                em = shell_emojis[em_idx % len(shell_emojis)]
                em_idx += 1
                all_novel_cands.append((bad_ctx, good_ctx, sh_name, sh_fn(base_rep, em)))
    rng.shuffle(all_novel_cands)

    # Sample `novel_event_pairs` into `domain="event"` and disjoint `novel_social_pairs` into `domain="social"`
    novel_ev = 0
    novel_so = 0
    used_for_ev = 0
    for idx_n, (bad_ctx, good_ctx, sh_name, rep_txt) in enumerate(all_novel_cands):
        if novel_ev < args.novel_event_pairs:
            pid = f"v14v2_novev_{idx_n:05d}"
            pr = _make_row(
                prefix="v14v2_nev_p",
                source="v13_llm_cf_event",
                subtype=f"v14v2_novel_event_ctx_flip_{sh_name}_pos",
                domain="event",
                context=bad_ctx,
                reply=rep_txt,
                sarcasm=1,
                hostility=1,
                is_surface=0,
                license_str="Apache-2.0",
                provenance="yanwai/v14v2_novel_event_ctx_flip|Apache-2.0",
                row_w=1.25,
                pair_id=pid,
            )
            nr = _make_row(
                prefix="v14v2_nev_n",
                source="v13_llm_cf_event",
                subtype=f"v14v2_novel_event_ctx_flip_{sh_name}_ben",
                domain="event",
                context=good_ctx,
                reply=rep_txt,
                sarcasm=0,
                hostility=0,
                is_surface=0,
                license_str="Apache-2.0",
                provenance="yanwai/v14v2_novel_event_ctx_flip|Apache-2.0",
                row_w=1.20,
                pair_id=pid,
            )
            if try_add_pair(pr, nr):
                novel_ev += 1
                used_for_ev = idx_n + 1
        elif novel_so < args.novel_social_pairs:
            pid = f"v14v2_novso_{idx_n:05d}"
            pr = _make_row(
                prefix="v14v2_nso_p",
                source="v13_llm_cf",
                subtype=f"v14v2_novel_social_ctx_flip_{sh_name}_pos",
                domain="social",
                context=bad_ctx,
                reply=rep_txt,
                sarcasm=1,
                hostility=1,
                is_surface=0,
                license_str="Apache-2.0",
                provenance="yanwai/v14v2_novel_social_ctx_flip|Apache-2.0",
                row_w=1.25,
                pair_id=pid,
            )
            nr = _make_row(
                prefix="v14v2_nso_n",
                source="v13_llm_cf",
                subtype=f"v14v2_novel_social_ctx_flip_{sh_name}_ben",
                domain="social",
                context=good_ctx,
                reply=rep_txt,
                sarcasm=0,
                hostility=0,
                is_surface=0,
                license_str="Apache-2.0",
                provenance="yanwai/v14v2_novel_social_ctx_flip|Apache-2.0",
                row_w=1.20,
                pair_id=pid,
            )
            if try_add_pair(pr, nr):
                novel_so += 1
        else:
            break

    print(
        f"[v14-v2] Novel disjoint ctx_flip pairs: event={novel_ev}, social={novel_so} "
        f"(consumed {used_for_ev}/{len(all_novel_cands)} for event)",
        flush=True,
    )

    rng.shuffle(out_rows)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute exhaustive summary stats
    by_sub = Counter(r["subtype"] for r in out_rows)
    by_lic = Counter(r["license"] for r in out_rows)
    by_dom = Counter(r["domain"] for r in out_rows)
    by_src = Counter(r["source"] for r in out_rows)
    n_pos = sum(1 for r in out_rows if r["hostility"] == 1)
    n_neg = sum(1 for r in out_rows if r["hostility"] == 0)
    n_sf1 = sum(1 for r in out_rows if r["is_surface"] == 1)
    n_sf0 = sum(1 for r in out_rows if r["is_surface"] == 0)

    # Exact per-domain ctx_flip pair breakdown
    by_pid_out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in out_rows:
        if r.get("pair_id"):
            by_pid_out[r["pair_id"]].append(r)
    ctx_flip_by_dom: Counter = Counter()
    unique_ev_reps: Set[str] = set()
    unique_so_reps: Set[str] = set()
    for pid, grp in by_pid_out.items():
        if len(grp) == 2 and {grp[0]["hostility"], grp[1]["hostility"]} == {0, 1}:
            if norm_text_v13(grp[0]["reply"]) == norm_text_v13(grp[1]["reply"]):
                dom = grp[0]["domain"]
                ctx_flip_by_dom[dom] += 1
                if dom == "event":
                    unique_ev_reps.add(norm_text_v13(grp[0]["reply"]))
                elif dom == "social":
                    unique_so_reps.add(norm_text_v13(grp[0]["reply"]))

    emoji_sym = {}
    for em in ALL_13_EMOJIS:
        ep = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 1)
        en = sum(1 for r in out_rows if em in r["reply"] and r["hostility"] == 0)
        emoji_sym[em] = {"pos": ep, "neg": en, "ratio": round(ep / max(1, en), 3)}

    audit = {
        "out_jsonl": str(out_path),
        "total_rows": len(out_rows),
        "pos_rows": n_pos,
        "neg_rows": n_neg,
        "sf1_rows": n_sf1,
        "sf0_rows": n_sf0,
        "linked_ctx_flip_pairs_total": sum(ctx_flip_by_dom.values()),
        "linked_ctx_flip_by_domain": dict(ctx_flip_by_dom),
        "unique_ctx_flip_replies": {"event": len(unique_ev_reps), "social": len(unique_so_reps)},
        "dropped_leak": dropped_leak,
        "dropped_dup": dropped_dup,
        "sextuple_guards": guard_counts,
        "v14_v2_additions": {
            "v1_inherited_singletons": v1_sing_kept,
            "v1_inherited_pairs": v1_pairs_kept,
            "event_mirror_v1_social_pairs": mir_v1_ev,
            "event_mirror_qwen_cf_social_pairs": mir_qwen_ev,
            "novel_event_ctx_flip_pairs": novel_ev,
            "novel_social_ctx_flip_pairs": novel_so,
        },
        "emoji_symmetry": emoji_sym,
        "domains": dict(by_dom),
        "sources": dict(by_src),
        "licenses": dict(by_lic),
        "subtypes": dict(sorted(by_sub.items())),
    }
    aud_path = REPO_ROOT / args.audit_out
    aud_path.parent.mkdir(parents=True, exist_ok=True)
    aud_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v14-v2 DONE] Wrote {len(out_rows):,} rows -> {out_path} "
        f"(pos={n_pos:,}, neg={n_neg:,}, sf1={n_sf1:,}, sf0={n_sf0:,}, "
        f"linked_ctx_flip={sum(ctx_flip_by_dom.values()):,} {dict(ctx_flip_by_dom)}, "
        f"unique_flip_reps={{event:{len(unique_ev_reps)}, social:{len(unique_so_reps)}}}, "
        f"dropped_leak={dropped_leak})",
        flush=True,
    )
    print(f"[v14-v2] Domains: {dict(by_dom)} | Sources: {dict(by_src)} | Licenses: {dict(by_lic)}", flush=True)
    print("[v14-v2] 13-Emoji Symmetry:", {k: f"{v['pos']}:{v['neg']}({v['ratio']})" for k, v in emoji_sym.items()}, flush=True)


if __name__ == "__main__":
    main()
