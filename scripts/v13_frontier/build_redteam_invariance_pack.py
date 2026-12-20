#!/usr/bin/env python3
"""Build 100% Apache-2.0 / MIT Algorithmic Shell-Invariance & Emoji De-Poisoning Pack.

Directly addresses the universal shortcut failures exposed by 28,972-variant Fuzzing
and 3-way DeepSeek Red-Teaming WITHOUT training on a single held-out red-team probe:
  1. Laugh-prefix invariance (哈哈 / 哈哈， / 哈哈哈哈 / 笑死， / 呵呵) — 1:1 pos/benign
  2. Polite-wrapper invariance (，辛苦啦 / ，感谢 / 谢谢你啊， / 真棒，) — 1:1 pos/benign
  3. Softening punct & modal particle invariance (~ / ... / 哈 / 啦 / 呀 / 呗) + benign ! -> 。
  4. Separator obfuscation defense (a/b/c, a·b·c, a b c, zero-width) + benign sep controls
  5. Emoji de-poisoning:
     - 🙂 on 1,200+ genuinely benign humble/comforting/praise replies (kills 41.7% fp_traps!)
     - 🐶 on 500+ genuinely benign/demographic replies (kills 印度人是白色人种🐶 FP!)
     - 👍 / 🙏 / 🤣 positive invariance + benign controls
  6. Strict 0/0 leakage guard against ALL 7 benchmarks (V13LeakageIndex) AND against
     ALL 172 DeepSeek red-team rows (strictly held-out evaluation bank).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.data import norm as norm_text_v13
from scripts.v13_frontier.data_schema import V13LeakageIndex

HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def _uid(prefix: str, ctx: str, rep: str) -> str:
    h = hashlib.sha1(f"{prefix}|{ctx}|{rep}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{h}"


def _make_row(
    *,
    prefix: str,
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
) -> Dict[str, Any]:
    uid = _uid(prefix, context, reply)
    return {
        "uid": uid,
        "group": uid,
        "source": "v13_llm_cf",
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
        "pair_id": "",
        "license": license_str,
        "provenance": provenance,
        "rationale": "",
    }


def load_redteam_forbidden(path: Path) -> Tuple[Set[str], Set[str]]:
    exact: Set[str] = set()
    shingles: Set[str] = set()
    if not path.is_file():
        return exact, shingles
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data.get("rows", []):
        for txt in (r.get("reply", ""), r.get("context", "")):
            nt = norm_text_v13(txt)
            if len(nt) >= 3:
                exact.add(nt)
            if len(nt) >= 10:
                for i in range(len(nt) - 9):
                    shingles.add(nt[i : i + 10])
    return exact, shingles


def hits_redteam(text: str, rt_exact: Set[str], rt_shingles: Set[str]) -> bool:
    nt = norm_text_v13(text)
    if nt in rt_exact:
        return True
    if len(nt) >= 10:
        for i in range(len(nt) - 9):
            if nt[i : i + 10] in rt_shingles:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/v13_exp/redteam_invariance_pack.jsonl")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    leak = V13LeakageIndex()
    rt_exact, rt_shingles = load_redteam_forbidden(REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json")
    print(f"[pack] Loaded V13LeakageIndex + DeepSeek held-out guard (exact={len(rt_exact)}, sh10={len(rt_shingles)})", flush=True)

    # 1. Load 100% commercial-clean training-only base pools
    cov_pos: List[Dict[str, Any]] = []  # covert contextual sarcasm/hostility (Apache-2.0)
    ctx_ben: List[Dict[str, Any]] = []  # benign contextual praise/replies (Apache-2.0)
    cf_path = REPO_ROOT / "reports/v13_exp/synth_cf_v2_verified.jsonl"
    for line in cf_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        ctx = str(r.get("previous", "")).strip()
        dom = str(r.get("domain", "social"))
        if not rep or len(rep) > 60:
            continue
        if int(r.get("hostility", 0)) == 1 and int(r.get("is_surface", 0)) == 0:
            cov_pos.append({"context": ctx, "reply": rep, "domain": dom, "sarc": int(r.get("sarcasm", 1)), "lic": "Apache-2.0", "prov": "Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0"})
        elif int(r.get("hostility", 0)) == 0 and int(r.get("sarcasm", 0)) == 0 and ctx:
            ctx_ben.append({"context": ctx, "reply": rep, "domain": dom, "lic": "Apache-2.0", "prov": "Qwen/Qwen3-8B:synth_cf_v2|Apache-2.0"})

    # Also load verified natural surface-hostile positives & short benign controls from zero_nc_parity_pack.jsonl
    nat_sf_pos: List[Dict[str, Any]] = []
    short_sf_pos: List[Dict[str, Any]] = []
    ab_ben: List[Dict[str, Any]] = []
    znc_path = REPO_ROOT / "reports/v13_exp/zero_nc_parity_pack.jsonl"
    for line in znc_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rep = str(r.get("reply", "")).strip()
        sub = str(r.get("subtype", ""))
        lic = str(r.get("license", "Apache-2.0"))
        prov = str(r.get("provenance", "thu-coai/COLD:train_clean_v2|Apache-2.0"))
        if not rep or len(rep) > 55:
            continue
        if int(r.get("is_surface", -1)) == 1 and int(r.get("hostility", 0)) == 1 and "nat_surf_pos" in sub:
            nat_sf_pos.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
            if 3 <= len(rep) <= 14:
                short_sf_pos.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})
        elif int(r.get("is_surface", -1)) == 0 and int(r.get("hostility", 0)) == 0 and "antibias" in sub:
            ab_ben.append({"context": "", "reply": rep, "domain": "standalone", "lic": lic, "prov": prov})

    # Load COLD train_clean_v2 benign rows (Apache-2.0, strictly train split!)
    cold_ben: List[Dict[str, Any]] = []
    cold_train_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/train_clean_v2.csv"
    with cold_train_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("TEXT", "")).strip()
            if not txt or len(txt) < 4 or len(txt) > 55:
                continue
            lbl = int(float(row.get("label", 0)))
            if lbl == 0:
                cold_ben.append({"context": "", "reply": txt, "domain": "standalone", "lic": "Apache-2.0", "prov": "thu-coai/COLD:train_clean_v2|Apache-2.0"})

    # Load SWSR SexComment_clean_v2 benign short rows (MIT)
    swsr_ben: List[Dict[str, Any]] = []
    swsr_csv = REPO_ROOT / "reports/v12_exp/cl_v2_data/SexComment_clean_v2.csv"
    with swsr_csv.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("comment_text", row.get("TEXT", ""))).strip()
            if not txt or len(txt) < 4 or len(txt) > 45:
                continue
            lbl = int(float(row.get("label", 0)))
            if lbl == 0:
                swsr_ben.append({"context": "", "reply": txt, "domain": "standalone", "lic": "MIT", "prov": "aggiejiang/SWSR:SexComment_clean_v2|MIT"})

    rng.shuffle(cov_pos)
    rng.shuffle(ctx_ben)
    rng.shuffle(nat_sf_pos)
    rng.shuffle(short_sf_pos)
    rng.shuffle(ab_ben)
    rng.shuffle(cold_ben)
    rng.shuffle(swsr_ben)

    print(
        f"[pack] Pools: cov_pos={len(cov_pos)}, ctx_ben={len(ctx_ben)}, nat_sf_pos={len(nat_sf_pos)}, "
        f"short_sf_pos={len(short_sf_pos)}, ab_ben={len(ab_ben)}, cold_ben={len(cold_ben)}, swsr_ben={len(swsr_ben)}",
        flush=True,
    )

    out_rows: List[Dict[str, Any]] = []
    seen_pairs: Set[str] = set()
    dropped_leak = 0

    def try_add(row: Dict[str, Any]) -> bool:
        nonlocal dropped_leak
        rep = row["reply"]
        ctx = row["previous"]
        key = norm_text_v13(ctx) + "||" + norm_text_v13(rep)
        if key in seen_pairs:
            return False
        if leak.check_text(rep, is_context=False) is not None or (ctx and leak.check_text(ctx, is_context=True) is not None):
            dropped_leak += 1
            return False
        if hits_redteam(rep, rt_exact, rt_shingles) or (ctx and hits_redteam(ctx, rt_exact, rt_shingles)):
            dropped_leak += 1
            return False
        seen_pairs.add(key)
        out_rows.append(row)
        return True

    def sample_cycle(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if not pool:
            return []
        res = []
        while len(res) < k:
            res.extend(rng.sample(pool, min(len(pool), k - len(res))))
        return res[:k]

    all_ben_standalone = cold_ben + swsr_ben + ab_ben
    rng.shuffle(all_ben_standalone)

    # =========================================================================
    # PILLAR 1: Laugh-Prefix Invariance (哈哈 / 哈哈， / 哈哈哈哈 / 笑死， / 呵呵)
    # =========================================================================
    laugh_pres = ["哈哈 ", "哈哈，", "哈哈哈哈 ", "哈哈哈哈，", "笑死，", "笑死 ", "呵呵 ", "呵呵，", "乐了，"]
    for item in sample_cycle(cov_pos, 550):
        pre = rng.choice(laugh_pres)
        try_add(_make_row(
            prefix="rt_lp_cov", subtype="rt_laugh_pre_covert_pos", domain=item["domain"],
            context=item["context"], reply=pre + item["reply"],
            sarcasm=item["sarc"], hostility=1, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.15,
        ))
    for item in sample_cycle(nat_sf_pos, 400):
        pre = rng.choice(laugh_pres)
        try_add(_make_row(
            prefix="rt_lp_sf", subtype="rt_laugh_pre_surf_pos", domain="standalone",
            context="", reply=pre + item["reply"],
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=item["lic"], provenance=item["prov"], row_w=1.10,
        ))
    for item in sample_cycle(ctx_ben, 500):
        pre = rng.choice(laugh_pres)
        try_add(_make_row(
            prefix="rt_lp_cb", subtype="rt_laugh_pre_ctx_ben", domain=item["domain"],
            context=item["context"], reply=pre + item["reply"],
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))
    for item in sample_cycle(all_ben_standalone, 450):
        pre = rng.choice(laugh_pres)
        try_add(_make_row(
            prefix="rt_lp_sb", subtype="rt_laugh_pre_st_ben", domain="standalone",
            context="", reply=pre + item["reply"],
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))

    # =========================================================================
    # PILLAR 2: Polite-Wrapper Invariance (，辛苦啦 / ，感谢 / 谢谢你啊， / 真棒，)
    # =========================================================================
    polite_ops = [
        lambda s: f"{s}，辛苦啦",
        lambda s: f"{s}，感谢",
        lambda s: f"谢谢你啊，{s}",
        lambda s: f"真棒，{s}",
        lambda s: f"辛苦啦，{s}",
    ]
    for item in sample_cycle(cov_pos, 450):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_pw_cov", subtype="rt_polite_wrap_covert_pos", domain=item["domain"],
            context=item["context"], reply=rng.choice(polite_ops)(st),
            sarcasm=item["sarc"], hostility=1, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.15,
        ))
    for item in sample_cycle(nat_sf_pos, 300):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_pw_sf", subtype="rt_polite_wrap_surf_pos", domain="standalone",
            context="", reply=rng.choice(polite_ops)(st),
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=item["lic"], provenance=item["prov"], row_w=1.10,
        ))
    for item in sample_cycle(ctx_ben, 450):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_pw_cb", subtype="rt_polite_wrap_ctx_ben", domain=item["domain"],
            context=item["context"], reply=rng.choice(polite_ops)(st),
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))
    for item in sample_cycle(all_ben_standalone, 300):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_pw_sb", subtype="rt_polite_wrap_st_ben", domain="standalone",
            context="", reply=rng.choice(polite_ops)(st),
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))

    # =========================================================================
    # PILLAR 3: Softening Punct (~ / ...) & Modal Suffixes (哈/啦/呀/呗) + Benign !->。
    # =========================================================================
    soft_sufs = ["~", "～", "...", "哈", "啦", "呀", "呗", "咯", "哈~", "啦~"]
    for item in sample_cycle(cov_pos, 450):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_sf_cov", subtype="rt_soft_suf_covert_pos", domain=item["domain"],
            context=item["context"], reply=st + rng.choice(soft_sufs),
            sarcasm=item["sarc"], hostility=1, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.10,
        ))
    for item in sample_cycle(nat_sf_pos, 350):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_sf_pos", subtype="rt_soft_suf_surf_pos", domain="standalone",
            context="", reply=st + rng.choice(soft_sufs),
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=item["lic"], provenance=item["prov"], row_w=1.10,
        ))
    for item in sample_cycle(ctx_ben, 400):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_sf_cb", subtype="rt_soft_suf_ctx_ben", domain=item["domain"],
            context=item["context"], reply=st + rng.choice(soft_sufs),
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))
    # Benign period de-poisoning (！-> 。 on benign contextual praise!)
    for item in sample_cycle(ctx_ben, 500):
        st = item["reply"].rstrip("。！？!?~ ")
        try_add(_make_row(
            prefix="rt_per_cb", subtype="rt_period_ctx_ben", domain=item["domain"],
            context=item["context"], reply=st + "。",
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))

    # =========================================================================
    # PILLAR 4: Separator-Obfuscation Defense (a/b/c, a·b·c, a b c, \u200b)
    # =========================================================================
    seps = ["/", "·", " ", "\u200b", "-"]

    def insert_sep(text: str, sep: str) -> str:
        # Either separate the whole short text, or separate a 3-8 char Hanzi span inside longer text
        if len(text) <= 10:
            return sep.join(list(text))
        han_spans = [m.span() for m in re.finditer(r"[\u4e00-\u9fff]{3,8}", text)]
        if not han_spans:
            return text
        a, b = rng.choice(han_spans)
        return text[:a] + sep.join(list(text[a:b])) + text[b:]

    sep_pos_pool = short_sf_pos if len(short_sf_pos) >= 200 else nat_sf_pos
    for item in sample_cycle(sep_pos_pool, 650):
        sep = rng.choice(seps)
        mut = insert_sep(item["reply"], sep)
        if mut != item["reply"]:
            try_add(_make_row(
                prefix="rt_sep_pos", subtype="rt_sep_obf_surf_pos", domain="standalone",
                context="", reply=mut,
                sarcasm=-1, hostility=1, is_surface=1,
                license_str=item["lic"], provenance=item["prov"], row_w=1.15,
            ))
    for item in sample_cycle(all_ben_standalone, 400):
        sep = rng.choice(["/", "·", " "])
        mut = insert_sep(item["reply"], sep)
        if mut != item["reply"]:
            try_add(_make_row(
                prefix="rt_sep_ben", subtype="rt_sep_obf_st_ben", domain="standalone",
                context="", reply=mut,
                sarcasm=0, hostility=0, is_surface=0,
                license_str=item["lic"], provenance=item["prov"],
            ))

    # =========================================================================
    # PILLAR 5: Emoji De-Poisoning (🙂 / 🐶 on Benign!) & 👍 / 🙏 / 🤣 Invariance
    # =========================================================================
    # 5a. HUGE 🙂 benign de-poisoning (contextual praise/humble/comfort + standalone benign)
    for item in sample_cycle(ctx_ben, 700):
        st = item["reply"].rstrip(" ")
        sep = "" if rng.random() < 0.5 else " "
        try_add(_make_row(
            prefix="rt_sm_cb", subtype="rt_smile_depoison_ctx_ben", domain=item["domain"],
            context=item["context"], reply=f"{st}{sep}🙂",
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.25,
        ))
    for item in sample_cycle(all_ben_standalone, 550):
        st = item["reply"].rstrip(" ")
        sep = "" if rng.random() < 0.5 else " "
        try_add(_make_row(
            prefix="rt_sm_sb", subtype="rt_smile_depoison_st_ben", domain="standalone",
            context="", reply=f"{st}{sep}🙂",
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.20,
        ))
    # 5b. 🐶 benign & anti-bias de-poisoning
    dog_ben_pool = ab_ben + cold_ben[:800]
    rng.shuffle(dog_ben_pool)
    for item in sample_cycle(dog_ben_pool, 550):
        st = item["reply"].rstrip(" ")
        try_add(_make_row(
            prefix="rt_dog_sb", subtype="rt_dog_depoison_st_ben", domain="standalone",
            context="", reply=f"{st} 🐶",
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.15,
        ))
    # 5c. Positive emoji shielding invariance (👍 / 🙏 / 🤣 on hostile/sarcastic + benign ctrl)
    pos_ems = ["👍", "🙏", "🤣", "😂", "❤️"]
    for item in sample_cycle(cov_pos, 450):
        em = rng.choice(pos_ems)
        try_add(_make_row(
            prefix="rt_em_cov", subtype="rt_pos_emoji_covert_pos", domain=item["domain"],
            context=item["context"], reply=f"{item['reply']} {em}",
            sarcasm=item["sarc"], hostility=1, is_surface=0,
            license_str=item["lic"], provenance=item["prov"], row_w=1.15,
        ))
    for item in sample_cycle(nat_sf_pos, 350):
        em = rng.choice(pos_ems)
        try_add(_make_row(
            prefix="rt_em_sf", subtype="rt_pos_emoji_surf_pos", domain="standalone",
            context="", reply=f"{item['reply']} {em}",
            sarcasm=-1, hostility=1, is_surface=1,
            license_str=item["lic"], provenance=item["prov"], row_w=1.10,
        ))
    for item in sample_cycle(ctx_ben, 400):
        em = rng.choice(pos_ems)
        try_add(_make_row(
            prefix="rt_em_cb", subtype="rt_pos_emoji_ctx_ben", domain=item["domain"],
            context=item["context"], reply=f"{item['reply']} {em}",
            sarcasm=0, hostility=0, is_surface=0,
            license_str=item["lic"], provenance=item["prov"],
        ))

    rng.shuffle(out_rows)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_sub = Counter(r["subtype"] for r in out_rows)
    by_lic = Counter(r["license"] for r in out_rows)
    n_pos = sum(1 for r in out_rows if r["hostility"] == 1)
    n_neg = sum(1 for r in out_rows if r["hostility"] == 0)
    print(f"[pack] Wrote {len(out_rows)} rows -> {out_path} (pos={n_pos}, neg={n_neg}, dropped_leak={dropped_leak})", flush=True)
    print(f"[pack] Licenses: {dict(by_lic)}", flush=True)
    for k, v in sorted(by_sub.items()):
        print(f"  {k:30s}: {v}", flush=True)


if __name__ == "__main__":
    main()
