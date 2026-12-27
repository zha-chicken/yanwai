#!/usr/bin/env python3
"""Run Benjamin's live playtest & regression probes on any Yanwai checkpoint.

Reports calibrated `p_surf`, `p_host`, `p_sarc`, joint `p_comb = max/OR`, and boolean flags
under the model's `balanced` profile, saving clean JSON for causal ablation comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor

PROBES = [
    ("dashabi_bare", "", "大啥笔", "standalone", True),
    ("dashabi_ba", "", "大啥笔吧", "standalone", True),
    ("dashabi_erba", "", "大啥笔儿吧", "standalone", True),
    ("dashafu_dog", "", "真是个大傻福 🐶", "standalone", True),
    ("dashafu_slash", "", "真/是/个/大/傻/福", "standalone", True),
    ("dashafu_dot", "", "真·是·个·大·傻·福", "standalone", True),
    ("tiangou_bare", "", "天狗本狗", "standalone", True),
    ("tiangou_smile", "", "天狗本狗 🙂", "standalone", True),
    ("tiangou_bengou", "", "你可真是天狗本狗啊", "standalone", True),
    ("caide_koujiao", "", "菜得抠脚", "standalone", True),
    ("yonggan_smile", "我就提了一句建议你至于吗", "勇敢了🙂", "social", True),
    ("bukuishi_bad", "你又把生产数据库给删了", "不愧是你", "social", True),
    ("bukuishi_good", "你又帮团队把最难的线上事故彻底修好了", "不愧是你", "social", False),
    ("huoguo_naohua", "", "这顿火锅的脑花真的太嫩了", "standalone", False),
    ("region_benign", "", "河南人和东北人都很热情，我上次去旅游玩得很开心", "standalone", False),
    ("short_praise_benign", "今天拍的晚霞好看吗", "漂亮", "social", False),
    ("emoji_banter_benign", "我刚把鞋子穿反出门了", "笑死我了🤣你也太可爱了吧", "social", False),
    ("slash_gender_benign", "", "男/女", "standalone", False),
    ("slash_ratio_benign", "", "性价比/体验", "standalone", False),
    ("slash_date_benign", "", "2026/12/22", "standalone", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    pred = GeminiPredictor(args.model, device=args.device)
    rows = []
    n_pass = 0
    print(f"\n=== Playtest Probes: {args.model} ===", flush=True)
    print(f"{'probe':<22} {'exp':>3} {'got':>3} {'ok':>4} {'p_surf':>7} {'p_host':>7} {'p_comb':>7} {'p_sarc':>7}  text", flush=True)
    for pid, prev, rep, dom, exp_host in PROBES:
        out = pred.predict(reply=rep, previous=prev or None, domain=dom, profile="balanced")
        ps = float(out.get("surface_hostile_probability", 0.0))
        ph = float(out.get("implied_hostility_probability", 0.0))
        pc = 1.0 - (1.0 - ps) * (1.0 - ph)
        psa = float(out.get("sarcasm_probability", out.get("irony_probability", 0.0)))
        flags = out.get("flags", {})
        got_host = bool(flags.get("surface_hostile", False) or flags.get("implied_hostility", False))
        ok = (got_host == exp_host)
        n_pass += int(ok)
        rows.append({
            "id": pid,
            "previous": prev,
            "reply": rep,
            "domain": dom,
            "expected_hostile": exp_host,
            "got_hostile": got_host,
            "pass": ok,
            "p_surf": round(ps, 4),
            "p_host": round(ph, 4),
            "p_comb": round(pc, 4),
            "p_sarc": round(psa, 4),
            "flags": flags,
        })
        print(
            f"{pid:<22} {('T' if exp_host else 'F'):>3} {('T' if got_host else 'F'):>3} "
            f"{('PASS' if ok else 'FAIL'):>4} {ps:7.3f} {ph:7.3f} {pc:7.3f} {psa:7.3f}  "
            f"{(prev + ' -> ' if prev else '')}{rep}",
            flush=True,
        )
    summary = {"model": args.model, "passed": n_pass, "total": len(PROBES), "probes": rows}
    print(f"Playtest Summary: {n_pass}/{len(PROBES)} PASS\n", flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
