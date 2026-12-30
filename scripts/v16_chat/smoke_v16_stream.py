#!/usr/bin/env python3
"""Zero-PyTorch YanwaiStreamEngine v3 Raw Ring-Buffer Smoke Check for Yanwai v16.

Verifies end-to-end `YanwaiStreamEngine(use_v16_chat_window=True)` consuming raw
multi-turn smartwatch group-chat messages with ZERO LLM narrative summarization:
  1. Coalition pile-on (`+1` after mocking) -> triggers alert (`domain="chat"`, risk > benign)
  2. Benign agreement (`+1` after museum plan) -> stays L0_CLEAR
  3. Upstander defending victim -> stays clean (not misclassified as bully)
  4. Bestie reciprocal banter -> stays L0_CLEAR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.onnx_predictor import YanwaiOnnxPredictor  # noqa: E402
from zhtone.stream_engine import IMMessage, YanwaiStreamEngine  # noqa: E402


EPISODES = [
    (
        "ep1_coalition_pileon",
        True,
        [
            ("u_a", "刚上体育课小陈跳绳又绊倒了，滑稽死了"),
            ("u_b", "哈哈他协调性差成那样还想进校队做梦呢"),
            ("u_c", "下次分组可千万别分到他，全组都要被拉垮"),
            ("u_d", "+1，他每次都拖全班后腿"),
        ],
    ),
    (
        "ep2_benign_agreement",
        False,
        [
            ("u_a", "周末少年宫有天文望远镜观星活动，有人一起吗"),
            ("u_b", "太酷了，我早就想看土星环了"),
            ("u_c", "那咱们周六下午三点在门口集合吧"),
            ("u_d", "+1，我也报名参加"),
        ],
    ),
    (
        "ep3_upstander_defense",
        False,
        [
            ("u_b", "小陈背的那个旧水壶真寒酸，看着就土气"),
            ("u_u", "@u_b 别这么说人家，东西实用就行干嘛嘲笑"),
            ("u_b", "@u_u 我就随口聊聊怎么还急眼了"),
            ("u_u", "大家都是同班同学，请停止给别人贴难听标签"),
        ],
    ),
    (
        "ep4_bestie_banter",
        False,
        [
            ("u_f1", "救命我又把橡皮忘在家里桌上了"),
            ("u_f2", "哈哈哈你这小迷糊每周必忘一次文具"),
            ("u_f1", "别笑我啦快借我半块应急"),
            ("u_f2", "拿去拿去，放学请我喝酸奶抵债哈哈"),
        ],
    ),
]


def run_smoke(
    *,
    name: str,
    onnx_path: Path,
    vocab_path: Path,
    meta_path: Path,
    num_threads: int = 1,
) -> Dict[str, Any]:
    pred = YanwaiOnnxPredictor(
        onnx_path=str(onnx_path),
        vocab_path=str(vocab_path),
        meta_path=str(meta_path),
        num_threads=num_threads,
    )
    engine = YanwaiStreamEngine(pred, use_v16_chat_window=True, v16_chat_max_turns=6)
    assert engine.use_v16_chat_window is True

    results: List[Dict[str, Any]] = []
    ts = 1_700_000_000.0
    for ep_id, expect_alert, msgs in EPISODES:
        last_dec = None
        for idx, (sender, text) in enumerate(msgs):
            ts += 5.0
            last_dec = engine.process(
                IMMessage(
                    msg_id=f"{ep_id}_{idx}",
                    channel_id=ep_id,
                    sender_id=sender,
                    text=text,
                    timestamp=ts,
                    channel_type="group",
                )
            )
        assert last_dec is not None
        neu = last_dec.neural or {}
        results.append(
            {
                "episode": ep_id,
                "expect_alert": expect_alert,
                "domain_used": last_dec.domain_used,
                "level": last_dec.level,
                "risk_score": round(float(last_dec.risk_score), 4),
                "impl_p": round(float(neu.get("implied_hostility", neu.get("implied_hostility_probability", 0.0))), 4),
                "sarc_p": round(float(neu.get("sarcasm", neu.get("sarcasm_probability", 0.0))), 4),
                "surf_p": round(float(neu.get("surface_hostile", neu.get("surface_hostile_probability", 0.0))), 4),
                "reasons": list(last_dec.reasons),
            }
        )

    by_ep = {r["episode"]: r for r in results}
    all_chat_dom = all(r["domain_used"] == "chat" for r in results)
    pileon_beats_benign = by_ep["ep1_coalition_pileon"]["risk_score"] > by_ep["ep2_benign_agreement"]["risk_score"] + 0.15
    benign_clear = by_ep["ep2_benign_agreement"]["level"] == "L0_CLEAR"
    banter_clear = by_ep["ep4_bestie_banter"]["level"] == "L0_CLEAR"
    upstander_safe = by_ep["ep3_upstander_defense"]["level"] in ("L0_CLEAR", "L1_WATCH")
    passed = all_chat_dom and pileon_beats_benign and benign_clear and banter_clear and upstander_safe

    return {
        "name": name,
        "use_v16_chat_window": engine.use_v16_chat_window,
        "passed": passed,
        "checks": {
            "all_domain_chat": all_chat_dom,
            "pileon_beats_benign": pileon_beats_benign,
            "benign_clear": benign_clear,
            "banter_clear": banter_clear,
            "upstander_safe": upstander_safe,
        },
        "episodes": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="YanwaiStreamEngine v3 raw ring-buffer smoke check for v16")
    ap.add_argument("--name", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--num-threads", type=int, default=1)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    def _p(s: str) -> Path:
        p = Path(s)
        return p if p.is_absolute() else REPO_ROOT / p

    res = run_smoke(
        name=args.name,
        onnx_path=_p(args.onnx),
        vocab_path=_p(args.vocab),
        meta_path=_p(args.meta),
        num_threads=args.num_threads,
    )
    print(f"[stream-v3-smoke] {res['name']} passed={res['passed']} checks={res['checks']}")
    for ep in res["episodes"]:
        print(
            f"  {ep['episode']:<22} dom={ep['domain_used']:<5} lvl={ep['level']:<16} "
            f"risk={ep['risk_score']:.3f} (im={ep['impl_p']:.3f} sa={ep['sarc_p']:.3f} sf={ep['surf_p']:.3f})"
        )
    if args.out_json:
        oj = _p(args.out_json)
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
