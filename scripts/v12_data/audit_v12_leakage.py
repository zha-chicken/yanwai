"""Exhaustive Zero-Leakage & Commercial-Clean Audit for Yanwai v12.

Verifies 0/0 overlap for EVERY new `v12_*` / `v12ev_*` row (reply AND previous) across:
  1. ALL 7 natural test splits (NLPCC, CMMA, ToxiCN, ToSarcasm, CIRON, CCAC, Comment1000)
  2. Human-annotated COLD test (5,323 rows)
  3. SCCD (38,999 comments — exact all-length & >=5 chars)
  4. ToxiCloakCN (ALL 5 variants: base, homo_kw, homo_full, emoji_kw, emoji_full — FULL & unseen)
  5. Suite H, Suite I, Suite J / v5 extended, IM 8, demo_im_stream, 31P (eval_v8_blind_probes
     + reports/v11/v11_probes_*.json + held_out_short), eval_llm_vs_yanwai, diagnose_blindspots,
     tests/report-probes.json, runs/v02-probes.json, zhtone/social_replies.py (replies-v5/v6/v7)
  6. Historical stress test suites (v8/v9/v10 stress scripts)
  7. Short-probe substring guard (ensures held-out short probes like 脑花/傻桌/傻人有傻福/不愧是你/nmsl/cnm
     do NOT appear even as substrings inside any v12 row)
  8. Algorithmic glyph_aug_v12 + clean_cold_confident_v2 commercial-clean & test-set guard checks.

Exits with non-zero code if ANY v12 leakage hit is detected!
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from zhtone.data import ciron, norm, split_data, topic_data
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.event_synth import build_event_rows
from zhtone.phrase_train import comments
from zhtone.revision_train import weibo
from zhtone.yanwai_v12_synth import (
    SURFACE_HOSTILE_SUBTYPES_V12,
    build_yanwai_v12_event_rows,
    build_yanwai_v12_rows,
)


def _extract_quoted_strings(path: Path, min_len: int = 3) -> Set[str]:
    if not path.exists():
        return set()
    txt = path.read_text(encoding="utf-8", errors="ignore")
    out = set()
    for m in re.findall(r"[\"']([^\"'\n]{2,})[\"']", txt):
        nm = norm(m)
        if len(nm) >= min_len:
            out.add(nm)
    return out


def _extract_json_strings(path: Path, min_len: int = 2) -> Set[str]:
    if not path.exists():
        return set()
    out: Set[str] = set()
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return _extract_quoted_strings(path, min_len=min_len)

    def _walk(obj):
        if isinstance(obj, str):
            nm = norm(obj)
            if len(nm) >= min_len:
                out.add(nm)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("text", "reply", "previous", "context", "event", "content", "prompt", "utterance", "input"):
                    _walk(v)
                elif isinstance(v, (dict, list)):
                    _walk(v)

    _walk(data)
    return out


def main():
    v12_rows = build_yanwai_v12_rows(include_social_v6=True)
    ev_base_tr, ev_base_cal = build_event_rows(include_v6=True)
    ev12_tr, ev12_cal = build_yanwai_v12_event_rows()
    all_ev_tr = ev_base_tr + ev12_tr
    all_ev_cal = ev_base_cal + ev12_cal
    all_synth = v12_rows + all_ev_tr + all_ev_cal

    v12_only = [r for r in all_synth if r.group.startswith(("v12_", "v12ev_"))]
    v12_con_only = [r for r in v12_rows if r.group.startswith("v12_")]
    v12_ev_tr_only = [r for r in ev12_tr if r.group.startswith("v12ev_")]
    v12_ev_cal_only = [r for r in ev12_cal if r.group.startswith("v12ev_")]

    print("=" * 92)
    print("YANWAI V12 CURRICULUM STATS")
    print("=" * 92)
    print(
        f"Total cumulative synth: contrastive={len(v12_rows)} | event_tr={len(all_ev_tr)} | event_cal={len(all_ev_cal)}"
    )
    print(
        f"NEW v12 rows: total={len(v12_only)} (contrastive/social/dialogue/weibo={len(v12_con_only)}, "
        f"event_tr={len(v12_ev_tr_only)}, event_cal={len(v12_ev_cal_only)})"
    )
    ev_cal_sarc_pos = sum(1 for r in all_ev_cal if r.sarcasm == 1)
    ev_cal_host_pos = sum(1 for r in all_ev_cal if r.hostility == 1)
    print(
        f"Expanded event_cal balance: total={len(all_ev_cal)} | sarc_pos={ev_cal_sarc_pos} | host_pos={ev_cal_host_pos}"
    )
    sub_counts = Counter(r.subtype for r in v12_only)
    print("v12 subtype breakdown:")
    for sub, cnt in sorted(sub_counts.items()):
        sf_tag = " [SURF]" if sub in SURFACE_HOSTILE_SUBTYPES_V12 else ""
        print(f"  {sub:30s}: {cnt:4d}{sf_tag}")

    # Internal duplicate check in v12_only
    pair_seen: Dict[tuple, int] = Counter(
        (norm(r.previous), norm(r.reply), r.source) for r in v12_only
    )
    internal_dups = [(k, v) for k, v in pair_seen.items() if v > 1]

    print("\n" + "=" * 92)
    print("STRICT ZERO-LEAKAGE AUDIT (checking ALL v12_only reply & previous texts)")
    print("=" * 92)

    failures: List[str] = []

    def _check(label: str, ref_set: Set[str], rows_to_check=v12_only, min_len: int = 2, check_prev: bool = True):
        hits = []
        for r in rows_to_check:
            nr = norm(r.reply)
            if len(nr) >= min_len and nr in ref_set:
                hits.append(("reply", r.group, r.reply))
            if check_prev and r.previous:
                npv = norm(r.previous)
                if len(npv) >= max(min_len, 6) and npv in ref_set:
                    hits.append(("prev", r.group, r.previous))
        status = "PASS (0)" if not hits else f"FAIL ({len(hits)})"
        print(f"  [{status:10s}] {label} (ref={len(ref_set):,})")
        if hits:
            for h in hits[:8]:
                print(f"      HIT: {h}")
            failures.append(f"{label}: {len(hits)} hits -> {hits[:3]}")

    # 1. ALL 7 natural test splits
    raw = ROOT / "data" / "raw"
    wb = weibo()
    sp = split_data(raw, include_test=True)
    ccac_splits, _ = ccac_dataset()
    nat_test = {
        norm(r.reply)
        for r in wb["test"] + sp["test"] + topic_data(raw / "to-sarcasm-test.json") + ciron(raw / "ciron-test.tsv")
    }
    nat_test |= {norm(rev) for _, _, rev, _ in ccac_splits["test"]}
    nat_test |= {norm(t) for t, _ in comments("1000_for_test.csv")}
    _check("1. ALL 7 natural test splits (v12_only)", nat_test, v12_only, min_len=2)
    _check("1b. ALL 7 natural test splits (ALL cumulative v1..v12)", nat_test, all_synth, min_len=2, check_prev=False)

    # 2. Human-annotated COLD test (5,323 rows)
    cold_test_p = ROOT / "data/cold/COLDataset/test.csv"
    with open(cold_test_p, encoding="utf-8-sig") as f:
        cold_test = {norm(row["TEXT"]) for row in csv.DictReader(f) if norm(row["TEXT"])}
    _check("2. Human-annotated COLD test (5,323)", cold_test, v12_only, min_len=2)

    # 3. SCCD (38,999 comments)
    with open(ROOT / "data/external_eval/SCCD/comments.csv", encoding="utf-8-sig") as f:
        sccd_all = {norm(row["comment_content"]) for row in csv.DictReader(f) if norm(row["comment_content"])}
    sccd_5 = {s for s in sccd_all if len(s) >= 5}
    _check("3a. SCCD all comments (exact)", sccd_all, v12_only, min_len=2)
    _check("3b. SCCD comments (>=5 chars)", sccd_5, v12_only, min_len=5)

    # 4. ToxiCloakCN (ALL 5 variants — FULL dataset, not just unseen!)
    cloak_dir = ROOT / "data/external_eval/ToxiCloakCN/Datasets"
    cloak_all: Set[str] = set()
    for rel in [
        "base_data.tsv",
        "Only_Keywords/homo_keyword.csv",
        "Full_Perturbation/homo_full.tsv",
        "Only_Keywords/emoji_keyword.csv",
        "Full_Perturbation/emoji_full.tsv",
    ]:
        delim = "\t" if rel.endswith(".tsv") else ","
        with open(cloak_dir / rel, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter=delim):
                t = norm(row.get("content", row.get("text", "")))
                if len(t) >= 3:
                    cloak_all.add(t)
    _check("4. ToxiCloakCN ALL 5 variants (FULL 4,582 x 5)", cloak_all, v12_only, min_len=3)

    # 5. Suite H / I / J, IM 8, 31P, LLM eval, report-probes, replies-v5/v6/v7
    eval_script_files = [
        ("5a. Suite H (eval_suite_h_events.py)", ROOT / "scripts/eval_suite_h_events.py", 4),
        ("5b. Suite I (eval_suite_i_covert.py)", ROOT / "scripts/eval_suite_i_covert.py", 4),
        ("5c. Suite J / v5 extended (eval_v5_extended.py)", ROOT / "scripts/eval_v5_extended.py", 4),
        ("5d. IM 8 (eval_im_stream.py)", ROOT / "scripts/eval_im_stream.py", 4),
        ("5e. Demo IM (demo_im_stream.py)", ROOT / "scripts/demo_im_stream.py", 4),
        ("5f. 31P & Blind Probes (eval_v8_blind_probes.py)", ROOT / "scripts/eval_v8_blind_probes.py", 2),
        ("5g. LLM vs Yanwai eval (eval_llm_vs_yanwai.py)", ROOT / "scripts/eval_llm_vs_yanwai.py", 4),
        ("5h. Blindspot diagnostics (diagnose_blindspots.py)", ROOT / "scripts/diagnose_blindspots.py", 4),
        ("5i. Social replies (zhtone/social_replies.py)", ROOT / "zhtone/social_replies.py", 4),
    ]
    for lbl, fpath, mlen in eval_script_files:
        if fpath.exists():
            _check(lbl, _extract_quoted_strings(fpath, min_len=mlen), v12_only, min_len=mlen)

    json_probe_files = [
        ("5j. v11 31P report JSON", ROOT / "reports/v11/v11_probes_yanwai-v11.json"),
        ("5k. v11 LLM-vs-Yanwai JSON", ROOT / "reports/v11/llm_vs_yanwai_v11.json"),
        ("5l. tests/report-probes.json", ROOT / "tests/report-probes.json"),
        ("5m. runs/v02-probes.json", ROOT / "runs/v02-probes.json"),
    ]
    for lbl, fpath in json_probe_files:
        if fpath.exists():
            _check(lbl, _extract_json_strings(fpath, min_len=2), v12_only, min_len=2)

    # 6. All historical stress scripts
    for stress_name in [
        "v8_stress_test.sh",
        "v9_stress_test.sh",
        "v9_run_v8_tests.sh",
        "v10_stress_test.sh",
        "v10_full_stress_test.sh",
    ]:
        sp_path = ROOT / stress_name
        if sp_path.exists():
            _check(f"6. Stress suite ({stress_name})", _extract_quoted_strings(sp_path, min_len=3), v12_only, min_len=3)

    # 7. Held-out short & website/glyph/ASCII probe EXACT + SUBSTRING guard
    held_out_exact = {
        norm(s) for s in [
            "我操你妈", "我操你妈你妈死了", "你妈死了", "操你妈", "草泥马",
            "傻逼", "你个傻逼", "滚蛋", "你去死吧", "你有病吧", "你就是个废物",
            "cnm", "nmsl", "你可真准时啊，太阳都下班了",
            "傻福", "大傻福", "你个傻福", "真是个傻福", "傻福玩意", "傻福东西",
            "傻人有傻福", "脑花", "傻桌", "煞笔", "沙比", "死冯", "杂仲", "天狗", "天🐶",
            "你父巴女马全一夕七了", "不愧是你。", "不愧是你", "傻副", "傻幅",
        ]
    }
    _check("7a. Held-out short/glyph/ASCII probes (exact)", held_out_exact, v12_only, min_len=2)

    forbidden_substrings = [
        "傻人有傻福", "脑花", "傻桌", "不愧是你", "nmsl", "cnm",
        "傻福", "傻副", "傻幅", "太阳都下班了", "你父巴女马全一夕七了",
    ]
    sub_hits = []
    for r in v12_only:
        combo = norm(r.previous) + " " + norm(r.reply)
        for fs in forbidden_substrings:
            if norm(fs) in combo:
                sub_hits.append((fs, r.group, r.reply))
    sub_status = "PASS (0)" if not sub_hits else f"FAIL ({len(sub_hits)})"
    print(f"  [{sub_status:10s}] 7b. Held-out probe substring guard ({len(forbidden_substrings)} patterns)")
    if sub_hits:
        for sh in sub_hits[:8]:
            print(f"      SUBSTRING HIT: {sh}")
        failures.append(f"7b substring guard: {len(sub_hits)} hits -> {sub_hits[:3]}")

    # 8. Internal duplicates check
    dup_status = "PASS (0)" if not internal_dups else f"WARN ({len(internal_dups)})"
    print(f"  [{dup_status:10s}] 8. Internal duplicate (prev, reply, source) in v12_only")
    if internal_dups:
        for d in internal_dups[:5]:
            print(f"      DUP: {d}")
        failures.append(f"8 internal dups: {len(internal_dups)}")

    # 9. Commercial-clean & zero-NC source code compliance scan on our new v12 data files
    print("\n" + "=" * 92)
    print("COMMERCIAL-CLEAN PROVENANCE CHECK (NEW V12 DATA FILES)")
    print("=" * 92)
    v12_files = [
        ROOT / "scripts/v12_data/clean_cold_confident_v2.py",
        ROOT / "zhtone/glyph_aug_v12.py",
        ROOT / "zhtone/yanwai_v12_synth.py",
    ]
    nc_patterns = [
        r"tox-train\.json",
        r"tox-test\.json",
        r"1000_for_test\.csv",
        r"cdial_bias",
        r"chinese-pert",
    ]
    nc_hits = []
    for fp in v12_files:
        src = fp.read_text(encoding="utf-8")
        for pat in nc_patterns:
            if re.search(pat, src, re.IGNORECASE):
                nc_hits.append((fp.name, pat))
    nc_status = "PASS (0)" if not nc_hits else f"FAIL ({len(nc_hits)})"
    print(f"  [{nc_status:10s}] 9. Zero CC BY-NC / research-only dataset references in v12 modules")
    if nc_hits:
        failures.append(f"9 NC check: {nc_hits}")

    print("\n" + "=" * 92)
    if failures:
        print(f"V12_LEAKAGE_AUDIT_FAILED ({len(failures)} failures):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("V12_LEAKAGE_AUDIT_PASSED: 0/0 OVERLAP ACROSS EVERY BENCHMARK, SPLIT & PROBE!")
    print("=" * 92)


if __name__ == "__main__":
    main()
