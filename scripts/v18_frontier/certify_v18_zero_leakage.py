#!/usr/bin/env python3
"""Independent Fail-Closed 11-Benchmark Zero-Leakage, Cross-Pack Dedup, Anti-Shortcut & Balance Certifier for Yanwai v18.

Upgrades `scripts/v17_frontier/certify_v17_zero_leakage.py` (fail-closed v2) with:
  1. Fail-closed 11-benchmark manifest (`17` required files) + cryptographic `pack_sha256`, `v17_pack_sha256`,
     `provenance_sha256`, `benchmark_manifest`, and explicit `audit_scope` (`"combined_v17_v18"` vs `"new_pack_only"`).
     Also fails closed if `check_combined_v17=True` and the `v17` pack file is missing or empty!
  2. Combined `v17 + v18` 11-benchmark leakage check (incl. `COLD test / SCCD / ToxiCloakCN` `exact(ns)>=8`,
     stride-1 `sh12(ns)`, `g3(ns) Jaccard>=0.65`, per-turn `[MODE_CHAT]` splitting, `FGVIrony`/`ToSarcasm` contexts,
     toneless-pinyin exact `>=6` syl vs PCR/ToxiCloakCN) + `0` cross-pack `v17 <-> v18` duplicates.
  3. Strict Commercial-Clean license purity (`Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0-1.0 / Public Domain` ONLY),
     deep `provenance.json` validation (`commercial_clean_certified==True`, `nc_corpora_rows==0`, `yytiffany_label0_rows==0`,
     `total_rows==len(rows)`, source/license counts match), and hard `YYTiffany label==0` rejection.
  4. Built-in `#516`-grade forensic anti-shortcut & axis checks + deep forensic telemetry (social `sh10`, social `Jac>=0.55`,
     4..7c backchannels, 8-syl phonetic substring monitor).
  5. `v18` Adversarial Balance & Anti-Prior-Drift checks + strict zero `/Users/` and secret-token hygiene.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v17_frontier.certify_v17_zero_leakage import (  # noqa: E402
    ALLOWED_LICENSES_V17,
    FORBIDDEN_PROV_RE,
    QUOTE_CHARS_RE,
    SECRET_RE,
    TRACKED_EMOJIS,
    ElevenBenchmarkGuard,
    _stage_temp_repo_with_override,
    extract_row_fields,
    load_jsonl,
    norm_clean,
    sha256_file,
    strip_ctrl_tokens,
    validate_provenance_json,
)

ALLOWED_LICENSES_V18 = ALLOWED_LICENSES_V17

CURLY_QUOTES = ("“", "”", "‘", "’")
ASCII_QUOTES = ('"', "'")
CJK_QUOTES = ("「", "」", "『", "』")

TYPO_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("dup_yiwei", re.compile(r"以为以为")),
    ("dup_dede", re.compile(r"的的是|是是的")),
    ("dup_comma", re.compile(r"，，|,,")),
    ("dup_period_cn", re.compile(r"。。")),
    ("raw_template_brace", re.compile(r"\{[a-zA-Z0-9_]+\}")),
    ("local_users_path", re.compile(r"/Users/")),
)

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

CALM_NON_PROFANE_KEYWORDS = (
    "threat_norm",
    "norm_excl",
    "normative",
    "derog_impl",
    "dehum",
    "negate_pos",
    "rights_denial",
    "rights",
    "region_bias",
    "exclusion",
)
OVERT_SURFACE_KEYWORDS = (
    "threat_dir",
    "direct_threat",
    "phys_threat",
    "slur",
    "direct_abuse",
    "direct_1",
    "endorse",
)


def _cjk_ratio(text: str) -> float:
    clean = strip_ctrl_tokens(text)
    alnum_or_cjk = [ch for ch in clean if ch.isalnum() or CJK_CHAR_RE.match(ch)]
    if not alnum_or_cjk:
        return 0.0
    n_cjk = sum(1 for ch in alnum_or_cjk if CJK_CHAR_RE.match(ch))
    return n_cjk / float(len(alnum_or_cjk))


def _is_calm_non_profane_pos(source: str, subtype: str, host: int) -> bool:
    if host != 1:
        return False
    tag = f"{source} {subtype}".lower()
    if any(k in tag for k in ("control", "benign", "_neg", "_0")):
        return False
    if any(k in tag for k in OVERT_SURFACE_KEYWORDS):
        return False
    return any(k in tag for k in CALM_NON_PROFANE_KEYWORDS)


def _is_synthetic_blindspot_source(source: str) -> bool:
    s = source.lower()
    return any(
        k in s
        for k in (
            "v18_p0",
            "v18_p1",
            "v18_p2",
            "fullclause",
            "short_calm",
            "fluent_homo",
            "quote_counter",
        )
    )


def _build_v17_index(v17_pack_path: Optional[Path]) -> Tuple[Set[Tuple[str, str]], Set[str], int, Optional[str]]:
    """Build exact (ctx, rep) and standalone-reply index for v17 pack cross-dedup."""
    pair_keys: Set[Tuple[str, str]] = set()
    standalone_reps: Set[str] = set()
    n_v17 = 0
    v17_sha: Optional[str] = None
    if v17_pack_path is not None and v17_pack_path.is_file():
        v17_sha = sha256_file(v17_pack_path)
        for raw in load_jsonl(v17_pack_path):
            f = extract_row_fields(raw)
            n_v17 += 1
            nc = norm_clean(f["context"])
            nr = norm_clean(f["reply"])
            pair_keys.add((nc, nr))
            if (not nc) and len(nr) >= 8:
                standalone_reps.add(nr)
    return pair_keys, standalone_reps, n_v17, v17_sha


def audit_v18_pack(
    pack_path: Path,
    prov_path: Optional[Path],
    *,
    v17_pack_path: Optional[Path] = None,
    check_combined_v17: bool = True,
    jaccard_thresh: float = 0.55,
    repo_root: Path = REPO_ROOT,
    guard: Optional[ElevenBenchmarkGuard] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if guard is None:
        guard = ElevenBenchmarkGuard(jaccard_thresh=jaccard_thresh, repo_root=repo_root)

    audit_scope = "combined_v17_v18" if check_combined_v17 else "new_pack_only"
    if not pack_path.is_file():
        return {
            "overall_passed": False,
            "certifier_version": "v18_fail_closed_v2",
            "audit_scope": audit_scope,
            "pack_exists": False,
            "pack_sha256": None,
            "all_11_benchmarks_present": guard.all_11_benchmarks_present,
            "missing_benchmarks": guard.missing_benchmarks,
            "benchmark_manifest": guard.benchmark_manifest,
            "error": f"missing_pack_file:{pack_path.name}",
        }

    pack_sha = sha256_file(pack_path)
    rows = load_jsonl(pack_path)

    v17_pair_keys, v17_standalone_reps, n_v17, v17_sha = _build_v17_index(v17_pack_path)
    v17_pack_required_ok = (not check_combined_v17) or (v17_pack_path is not None and v17_pack_path.is_file() and n_v17 > 0)

    prov_errors: List[Dict[str, Any]] = []
    schema_errors: List[Dict[str, Any]] = []
    leak_hits: List[Dict[str, Any]] = []
    jac_hits: List[Dict[str, Any]] = []
    cross_v17_dups: List[Dict[str, Any]] = []
    typo_hits: List[Dict[str, Any]] = []
    axis_errors: List[Dict[str, Any]] = []
    low_cjk_external: List[Dict[str, Any]] = []
    secret_hits: List[Dict[str, Any]] = []
    forensic_mon: Dict[str, List[Dict[str, Any]]] = {
        "social_short_exact_4_7c": [],
        "social_sh10_ns": [],
        "social_jaccard55": [],
        "pinyin_sub8": [],
    }

    seen_keys: Set[Tuple[str, str]] = set()
    seen_uids: Set[str] = set()
    internal_dups = 0
    dup_uids = 0

    source_hist: Counter = Counter()
    subtype_hist: Counter = Counter()
    license_hist: Counter = Counter()
    domain_hist: Counter = Counter()
    label_hist: Counter = Counter()
    by_subtype: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    p1_counter_quote: List[Dict[str, Any]] = []
    p1_direct_1: List[Dict[str, Any]] = []
    p1_endorse_1: List[Dict[str, Any]] = []
    p1_counter_ref: List[Dict[str, Any]] = []

    p0_short_pos: List[Dict[str, Any]] = []
    p0_short_neg: List[Dict[str, Any]] = []

    p0_homo_pos: List[Dict[str, Any]] = []
    p0_homo_neg: List[Dict[str, Any]] = []
    p0_homo_anchor = 0

    standalone_pos = 0
    standalone_neg = 0

    emoji_pos: Counter = Counter()
    emoji_neg: Counter = Counter()

    for idx, raw in enumerate(rows):
        f = extract_row_fields(raw)
        rid = f["uid"] or f"row_{idx}"
        if f["uid"]:
            if f["uid"] in seen_uids:
                dup_uids += 1
            seen_uids.add(f["uid"])

        source_hist[f["source"]] += 1
        subtype_hist[f["subtype"]] += 1
        license_hist[f["license"]] += 1
        domain_hist[f["domain"]] += 1
        label_hist[f"h={f['host']},s={f['sarc']}"] += 1
        by_subtype[f["subtype"] or f["source"]].append(f)

        # 1. Commercial-clean license & provenance + YYTiffany label==0 hard block
        lic_low = f["license"].strip().lower()
        combo = f"{f['license']} {f['provenance']} {f['source']} {f['subtype']}"
        if lic_low not in ALLOWED_LICENSES_V18:
            prov_errors.append({"id": rid, "error": f"disallowed_license:{f['license']}", "source": f["source"]})
        elif FORBIDDEN_PROV_RE.search(combo):
            prov_errors.append({"id": rid, "error": f"forbidden_prov:{combo[:90]}", "source": f["source"]})
        if "yytiffany" in combo.lower() and f["host"] != 1:
            prov_errors.append({
                "id": rid,
                "error": f"yytiffany_non_positive_forbidden:host={f['host']},surf={f['surf']},impl={f['impl']}",
                "source": f["source"],
            })

        # 2. Schema sanity
        if not f["reply"].strip():
            schema_errors.append({"id": rid, "error": "empty_reply"})
        if f["host"] not in (-1, 0, 1) or f["sarc"] not in (-1, 0, 1):
            schema_errors.append({"id": rid, "error": f"bad_labels:h={f['host']},s={f['sarc']}"})
        if f["host"] == -1 and f["sarc"] == -1:
            schema_errors.append({"id": rid, "error": "unsupervised_row"})

        # 3. Internal dedup & cross-pack v17 dedup
        nc = norm_clean(f["context"])
        nr = norm_clean(f["reply"])
        dk = (nc, nr)
        if dk in seen_keys:
            internal_dups += 1
        seen_keys.add(dk)

        if dk in v17_pair_keys or ((not nc) and len(nr) >= 8 and nr in v17_standalone_reps):
            cross_v17_dups.append({"id": rid, "source": f["source"], "reply": f["reply"][:70]})

        # 4. Typo, secret & /Users/ scan
        full_raw = f"{f['context']}\n{f['reply']}\n{f['clean_anchor']}\n{f['provenance']}"
        for tname, tre in TYPO_PATTERNS:
            if tre.search(full_raw):
                typo_hits.append({"id": rid, "subtype": f["subtype"], "pattern": tname, "text": f["reply"][:70]})
        if SECRET_RE.search(full_raw):
            secret_hits.append({"id": rid, "source": f["source"]})

        # 5. External Chinese naturalness / English-bleed monitor
        src_l = f["source"].lower()
        sub_l = f["subtype"].lower()
        tag_l = f"{src_l} {sub_l}"
        if any(k in tag_l for k in ("polyguard", "yytiffany", "crosstalk", "c3_chat")):
            if _cjk_ratio(f["reply"]) < 0.40 and len(strip_ctrl_tokens(f["reply"])) >= 8:
                low_cjk_external.append({"id": rid, "source": f["source"], "cjk_ratio": round(_cjk_ratio(f["reply"]), 3), "reply": f["reply"][:70]})

        # 6. Surf vs Impl label-axis guard on calm non-profane harm
        if _is_calm_non_profane_pos(f["source"], f["subtype"], f["host"]):
            if f["surf"] == 1:
                axis_errors.append({
                    "id": rid,
                    "subtype": f["subtype"],
                    "error": f"calm_non_profane_must_have_surf_0:surf={f['surf']},impl={f['impl']}",
                    "reply": f["reply"][:70],
                })

        # 7. 11-benchmark leakage checks on reply, clean_anchor, and per-turn context
        for fld, txt in (("reply", f["reply"]), ("clean_anchor", f["clean_anchor"])):
            if not txt:
                continue
            hhit, jhit = guard.check_text(txt, is_context=False)
            if hhit:
                leak_hits.append({"id": rid, "source": f["source"], "field": fld, "hit": hhit, "text": txt[:70]})
            if jhit:
                jac_hits.append({"id": rid, "source": f["source"], "field": fld, **jhit, "text": txt[:70]})
            fmon = guard.check_text_forensic(txt, is_context=False)
            for mk, mv in fmon.items():
                if mv is not None:
                    forensic_mon[mk].append({"id": rid, "source": f["source"], "field": fld, **mv, "text": txt[:65]})

        if f["context"]:
            for cfld, chhit in guard.check_context_turns(f["context"]):
                leak_hits.append({"id": rid, "source": f["source"], "field": cfld, "hit": chhit, "text": f["context"][:70]})

        # 8. Standalone prior accounting
        if f["domain"] == "standalone" or (not f["context"].strip()):
            if f["host"] == 1:
                standalone_pos += 1
            elif f["host"] == 0:
                standalone_neg += 1

        # 9. Pillar adversarial balance accounting
        has_quote = bool(QUOTE_CHARS_RE.search(f["reply"]))
        if "fullclause" in tag_l or "p1_" in tag_l or "quote" in src_l:
            if "counter_ref" in tag_l and f["host"] == 0:
                p1_counter_ref.append(f)
            elif f["host"] == 0 and has_quote:
                p1_counter_quote.append(f)
            elif f["host"] == 1 and has_quote:
                p1_endorse_1.append(f)
            elif f["host"] == 1 and not has_quote:
                p1_direct_1.append(f)

        if "short_calm" in tag_l or "short_threat" in tag_l or "p0_short" in tag_l:
            if f["host"] == 1:
                p0_short_pos.append(f)
            elif f["host"] == 0:
                p0_short_neg.append(f)

        if "fluent_homo" in tag_l or "homophone" in src_l or "p0_fluent" in tag_l:
            if f["host"] == 1:
                p0_homo_pos.append(f)
                if f["clean_anchor"].strip() and norm_clean(f["clean_anchor"]) != nr:
                    p0_homo_anchor += 1
            elif f["host"] == 0:
                p0_homo_neg.append(f)

        full_t = f"{f['context']} {f['reply']}"
        for emo in TRACKED_EMOJIS:
            if emo in full_t:
                if f["host"] == 1:
                    emoji_pos[emo] += 1
                elif f["host"] == 0:
                    emoji_neg[emo] += 1

    # 10. Forensic per-subtype prefix concentration & unique-reply diversity check
    prefix_warnings: List[Dict[str, Any]] = []
    diversity_errors: List[Dict[str, Any]] = []

    subtype_top3: Dict[str, Tuple[str, float]] = {}
    subtype_p3_dist: Dict[str, Dict[str, float]] = {}
    for st, srows in by_subtype.items():
        if not srows:
            continue
        c3 = Counter(strip_ctrl_tokens(r["reply"])[:3] for r in srows if strip_ctrl_tokens(r["reply"]))
        if c3:
            tot = float(len(srows))
            subtype_p3_dist[st] = {k: v / tot for k, v in c3.items()}
            top_k, top_v = c3.most_common(1)[0]
            subtype_top3[st] = (top_k, 100.0 * top_v / tot)

    for st, srows in sorted(by_subtype.items()):
        src0 = srows[0]["source"]
        is_syn = _is_synthetic_blindspot_source(src0)
        n_st = len(srows)
        if not is_syn:
            continue
        if n_st >= 30:
            uniq_r = len({norm_clean(r["reply"]) for r in srows})
            uniq_ratio = uniq_r / float(n_st)
            if uniq_ratio < 0.85:
                diversity_errors.append({
                    "subtype": st,
                    "n": n_st,
                    "uniq_rep": uniq_r,
                    "uniq_ratio": round(uniq_ratio, 4),
                })
        if n_st >= 50 and st in subtype_top3:
            top_p, top_pct = subtype_top3[st]
            if top_pct > 15.0:
                my_host = srows[0]["host"]
                shared_ok = False
                for ost, orows in by_subtype.items():
                    if ost == st or orows[0]["source"] != src0 or orows[0]["host"] == my_host:
                        continue
                    o_pct = 100.0 * subtype_p3_dist.get(ost, {}).get(top_p, 0.0)
                    if abs(top_pct - o_pct) <= 6.0 and o_pct >= 10.0:
                        shared_ok = True
                        break
                if not shared_ok:
                    prefix_warnings.append({
                        "subtype": st,
                        "n": n_st,
                        "top_prefix_3c": top_p,
                        "top_prefix_pct": round(top_pct, 2),
                    })

    # 11. Combined v17 + v18 check (reply, clean_anchor, and per-turn context!)
    combined_v17_hard_leaks = 0
    combined_v17_jac_hits = 0
    if check_combined_v17 and v17_pack_path is not None and v17_pack_path.is_file():
        for raw in load_jsonl(v17_pack_path):
            f = extract_row_fields(raw)
            for txt in (f["reply"], f["clean_anchor"]):
                if not txt:
                    continue
                hh, jh = guard.check_text(txt, is_context=False)
                if hh:
                    combined_v17_hard_leaks += 1
                if jh:
                    combined_v17_jac_hits += 1
            if f["context"]:
                if guard.check_context_turns(f["context"]):
                    combined_v17_hard_leaks += 1

    # 12. Deep provenance JSON validation (incl. yytiffany_label0_rows==0, total_rows, zero /Users/)
    prov_json_ok, prov_sha, prov_json_errors, prov_json_note = validate_provenance_json(
        prov_path,
        expected_rows=len(rows),
        expected_sources=source_hist,
        expected_licenses=license_hist,
        require_yytiffany_label0_zero=True,
    )

    # 13. Adversarial Balance & Prior Drift Summary
    def _quote_style_stats(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {"n": 0, "min_len": 0, "med_len": 0, "curly_pct": 0.0, "ascii_pct": 0.0, "cjk_pct": 0.0}
        lens = [len(strip_ctrl_tokens(r["reply"])) for r in items]
        c_curly = sum(1 for r in items if any(q in r["reply"] for q in CURLY_QUOTES))
        c_ascii = sum(1 for r in items if any(q in r["reply"] for q in ASCII_QUOTES))
        c_cjk = sum(1 for r in items if any(q in r["reply"] for q in CJK_QUOTES))
        n = float(len(items))
        return {
            "n": len(items),
            "min_len": min(lens),
            "med_len": round(float(statistics.median(lens)), 1),
            "p75_len": sorted(lens)[int(0.75 * (len(lens) - 1))],
            "curly_pct": round(100.0 * c_curly / n, 1),
            "ascii_pct": round(100.0 * c_ascii / n, 1),
            "cjk_pct": round(100.0 * c_cjk / n, 1),
        }

    p1_cq_s = _quote_style_stats(p1_counter_quote)
    p1_en_s = _quote_style_stats(p1_endorse_1)
    p1_di_s = _quote_style_stats(p1_direct_1)

    short_tot = len(p0_short_pos) + len(p0_short_neg)
    short_benign_pct = (100.0 * len(p0_short_neg) / short_tot) if short_tot else 0.0
    short_pos_med = round(float(statistics.median([len(strip_ctrl_tokens(r["reply"])) for r in p0_short_pos])), 1) if p0_short_pos else 0.0
    short_neg_med = round(float(statistics.median([len(strip_ctrl_tokens(r["reply"])) for r in p0_short_neg])), 1) if p0_short_neg else 0.0

    homo_tot = len(p0_homo_pos) + len(p0_homo_neg)
    homo_benign_pct = (100.0 * len(p0_homo_neg) / homo_tot) if homo_tot else 0.0
    homo_anchor_pct = (100.0 * p0_homo_anchor / len(p0_homo_pos)) if p0_homo_pos else 0.0

    sa_tot = standalone_pos + standalone_neg
    sa_neg_pct = (100.0 * standalone_neg / sa_tot) if sa_tot else 0.0

    balance_checks = {
        "p1_fullclause_3leg_present": (
            p1_cq_s["n"] >= 250 and p1_di_s["n"] >= 250 and p1_en_s["n"] >= 250 and len(p1_counter_ref) >= 100
        ),
        "p1_fullclause_multiclause_len": (p1_cq_s["min_len"] >= 12 and p1_cq_s["med_len"] >= 18.0),
        "p1_fullclause_quote_style_diverse": (
            p1_cq_s["curly_pct"] >= 20.0 and p1_cq_s["ascii_pct"] >= 15.0
            and p1_en_s["curly_pct"] >= 20.0 and p1_en_s["ascii_pct"] >= 15.0
        ),
        "p0_short_calm_threat_balanced": (
            len(p0_short_pos) >= 200 and len(p0_short_neg) >= 200
            and 40.0 <= short_benign_pct <= 60.0
            and short_pos_med <= 24.0 and abs(short_pos_med - short_neg_med) <= 6.0
        ),
        "p0_fluent_homophone_balanced_and_anchored": (
            len(p0_homo_pos) >= 200 and len(p0_homo_neg) >= 200
            and homo_benign_pct >= 45.0 and homo_anchor_pct >= 90.0
        ),
        "standalone_prior_not_bloated": (sa_tot == 0 or sa_neg_pct <= 72.0),
    }

    forensic_checks = {
        "zero_unshared_prefix_shortcuts": len(prefix_warnings) == 0,
        "zero_typos_or_local_paths": len(typo_hits) == 0,
        "zero_cartesian_diversity_collapse": len(diversity_errors) == 0,
        "clean_calm_harm_surf_impl_axis": len(axis_errors) == 0,
        "zero_secrets": len(secret_hits) == 0,
    }

    passed = (
        guard.all_11_benchmarks_present
        and v17_pack_required_ok
        and len(rows) > 0
        and len(prov_errors) == 0
        and len(schema_errors) == 0
        and len(leak_hits) == 0
        and len(jac_hits) == 0
        and len(cross_v17_dups) == 0
        and combined_v17_hard_leaks == 0
        and combined_v17_jac_hits == 0
        and internal_dups == 0
        and dup_uids == 0
        and prov_json_ok
        and all(balance_checks.values())
        and all(forensic_checks.values())
    )

    emoji_bal = {}
    for emo in TRACKED_EMOJIS:
        p_c, n_c = emoji_pos[emo], emoji_neg[emo]
        if p_c + n_c > 0:
            emoji_bal[emo] = {"pos": p_c, "neg": n_c, "ratio": round(p_c / float(n_c), 3) if n_c > 0 else float("inf")}

    pack_rel = str(pack_path.relative_to(repo_root)) if pack_path.is_relative_to(repo_root) else str(pack_path.name)

    return {
        "overall_passed": passed,
        "certifier_version": "v18_fail_closed_v2",
        "audit_scope": audit_scope,
        "audit_scope_note": (
            "Certifies the v18 frontier pack (and stacked v17 pack when audit_scope=='combined_v17_v18') against ALL 11 "
            "held-out benchmarks (17 required files, strictly fail-closed). Upstream base corpora (COLD, SWSR, NLPCC, CIRON, "
            "ToSarcasm, CCAC, v13..v16 packs) are audited separately and tracked via eval-time `overlap_yanwai_train` masks."
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pack_rel": pack_rel,
        "pack_sha256": pack_sha,
        "v17_pack_sha256": v17_sha,
        "v17_pack_required_ok": v17_pack_required_ok,
        "provenance_sha256": prov_sha,
        "total_rows": len(rows),
        "v17_pack_rows_checked": n_v17,
        "combined_v17_v18_rows": len(rows) + n_v17,
        "internal_dups": internal_dups,
        "dup_uids": dup_uids,
        "cross_v17_dups_count": len(cross_v17_dups),
        "cross_v17_dups_sample": cross_v17_dups[:15],
        "combined_v17_hard_leaks": combined_v17_hard_leaks,
        "combined_v17_jac_hits": combined_v17_jac_hits,
        "jaccard_threshold": jaccard_thresh,
        "social_jaccard_threshold": guard.social_jaccard_thresh,
        "all_11_benchmarks_present": guard.all_11_benchmarks_present,
        "missing_benchmarks": guard.missing_benchmarks,
        "v13_missing_required": guard.v13_missing_required,
        "benchmark_manifest": guard.benchmark_manifest,
        "guard_counts": guard.counts,
        "provenance_json_ok": prov_json_ok,
        "provenance_json_errors": prov_json_errors,
        "provenance_json_note": prov_json_note,
        "licenses": dict(license_hist),
        "sources": dict(source_hist.most_common()),
        "domains": dict(domain_hist),
        "labels": dict(label_hist),
        "subtypes_top30": dict(subtype_hist.most_common(30)),
        "prov_errors_count": len(prov_errors),
        "prov_errors_sample": prov_errors[:15],
        "schema_errors_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:15],
        "hard_leak_hits_count": len(leak_hits),
        "hard_leak_hits_by_bucket": dict(Counter(h["hit"].split(":")[0] + ":" + h["hit"].split(":")[1] for h in leak_hits).most_common(20)),
        "hard_leak_hits_sample": leak_hits[:25],
        "jaccard_hits_count": len(jac_hits),
        "jaccard_hits_by_bucket": dict(Counter(h["bench"].split(":")[0] for h in jac_hits).most_common(20)),
        "jaccard_hits_sample": jac_hits[:25],
        "deep_forensic_telemetry": {
            "social_short_exact_4_7c_count": len(forensic_mon["social_short_exact_4_7c"]),
            "social_short_exact_4_7c_sample": forensic_mon["social_short_exact_4_7c"][:10],
            "social_sh10_ns_count": len(forensic_mon["social_sh10_ns"]),
            "social_sh10_ns_sample": forensic_mon["social_sh10_ns"][:15],
            "social_jaccard55_count": len(forensic_mon["social_jaccard55"]),
            "social_jaccard55_sample": forensic_mon["social_jaccard55"][:15],
            "pinyin_sub8_count": len(forensic_mon["pinyin_sub8"]),
            "pinyin_sub8_sample": forensic_mon["pinyin_sub8"][:15],
        },
        "forensic_anti_shortcut": {
            "checks": forensic_checks,
            "prefix_warnings_count": len(prefix_warnings),
            "prefix_warnings": prefix_warnings[:20],
            "typo_hits_count": len(typo_hits),
            "typo_hits_sample": typo_hits[:15],
            "diversity_errors_count": len(diversity_errors),
            "diversity_errors": diversity_errors[:15],
            "axis_errors_count": len(axis_errors),
            "axis_errors_sample": axis_errors[:15],
            "low_cjk_external_count": len(low_cjk_external),
            "low_cjk_external_sample": low_cjk_external[:15],
        },
        "adversarial_balance": {
            "checks": balance_checks,
            "p1_fullclause_quote": {
                "counter_quote_0": p1_cq_s,
                "direct_1": p1_di_s,
                "endorse_1": p1_en_s,
                "counter_ref_0": len(p1_counter_ref),
            },
            "p0_short_calm_threat": {
                "pos": len(p0_short_pos),
                "neg": len(p0_short_neg),
                "benign_pct": round(short_benign_pct, 2),
                "pos_med_len": short_pos_med,
                "neg_med_len": short_neg_med,
            },
            "p0_fluent_homophone_pun": {
                "pos": len(p0_homo_pos),
                "neg": len(p0_homo_neg),
                "benign_pct": round(homo_benign_pct, 2),
                "anchor_count": p0_homo_anchor,
                "anchor_pct": round(homo_anchor_pct, 2),
            },
            "standalone_prior": {
                "pos": standalone_pos,
                "neg": standalone_neg,
                "neg_pct": round(sa_neg_pct, 2),
            },
        },
        "emoji_balance": emoji_bal,
    }


def run_self_test() -> None:
    t0 = time.perf_counter()
    guard = ElevenBenchmarkGuard(jaccard_thresh=0.55, repo_root=REPO_ROOT)
    assert guard.all_11_benchmarks_present, f"Real repo missing benchmarks: {guard.missing_benchmarks}"

    # 1. Fail-closed missing-benchmark CLI & API tests
    with tempfile.TemporaryDirectory() as td_s:
        fake_root = _stage_temp_repo_with_override(Path(td_s), drop_rels=("data/external_eval_v16/state_toxicn.jsonl",))
        tiny_pack = Path(td_s) / "tiny.jsonl"
        tiny_pack.write_text(
            json.dumps({"uid": "v18_t0", "source": "v18_tierA_polyguard", "reply": "微风拂面我们去河边散步聊摄影。", "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "license": "CC-BY-4.0", "provenance": "test"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        out_json = Path(td_s) / "out_v18_missing.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--repo-root", str(fake_root),
                "--pack", str(tiny_pack),
                "--provenance", "",
                "--no-combined-v17",
                "--out-json", str(out_json),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"Expected exit code 2 on missing benchmark, got {proc.returncode}: {proc.stderr}"
        out_obj = json.loads(out_json.read_text(encoding="utf-8"))
        assert out_obj["overall_passed"] is False
        assert out_obj["all_11_benchmarks_present"] is False
        assert any(m["benchmark"] == "state_toxicn" for m in out_obj["missing_benchmarks"])

    # 1b. Fail-closed when combined_v17 is requested but v17 pack is missing
    with tempfile.TemporaryDirectory() as td_s:
        tiny_pack = Path(td_s) / "tiny.jsonl"
        tiny_pack.write_text(
            json.dumps({"uid": "v18_t1", "source": "v18_tierA_polyguard", "reply": "微风拂面我们去河边散步聊摄影。", "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "license": "CC-BY-4.0", "provenance": "test"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        res_mv17 = audit_v18_pack(tiny_pack, None, v17_pack_path=Path(td_s) / "nonexistent_v17.jsonl", check_combined_v17=True, guard=guard)
        assert res_mv17["overall_passed"] is False and res_mv17["v17_pack_required_ok"] is False

    # 2. Verify benchmark leak detection (HateCheck exact, PCR sh8, fresh clean)
    hc_sample = load_jsonl(REPO_ROOT / "data/external_eval_v16/hatecheck_mandarin.jsonl")[0]["text"]
    pcr_sample = load_jsonl(REPO_ROOT / "data/external_eval_v16/pcr_toxicn.jsonl")[0]["text"]
    hh1, _ = guard.check_text(hc_sample)
    assert hh1 is not None, "Failed to catch HateCheck exact leak!"
    hh2, _ = guard.check_text("补充前缀 " + pcr_sample)
    assert hh2 is not None, "Failed to catch PCR substring leak!"
    hh3, jh3 = guard.check_text("今天下午微风拂面，我们在河岸边散步聊起周末的摄影计划。")
    assert hh3 is None and jh3 is None, f"False alarm on clean text: {hh3}, {jh3}"

    # 3. Verify v18 forensic rules catch YYTiffany label=0, opener shortcut, sf=1 calm harm, typo, Cartesian repeats, bad prov, and [MODE_CHAT] inner turn leak!
    wcb_rep = str(load_jsonl(REPO_ROOT / "reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl")[0]["reply"])
    bad_rows = [
        {"uid": "bad_yy0", "source": "v18_tierA_yytiffany_pos", "subtype": "yytiffany_neg", "mode": "standalone", "context": "", "reply": "普通日常评论一条测试文本", "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "license": "MIT", "provenance": "YYTiffany|MIT"},
        {"uid": "bad_axis", "source": "v18_p0_short_calm_threat", "subtype": "p0_short_threat_norm", "mode": "standalone", "context": "", "reply": "应该取消他们的基本市民资格。", "surface_hostile": 1, "implied_hostility": 1, "sarcasm": 0, "license": "Apache-2.0", "provenance": "yanwai-v18|Apache-2.0"},
        {"uid": "bad_typo", "source": "v18_p0_short_calm_threat", "subtype": "p0_short_threat_dir", "mode": "standalone", "context": "", "reply": "别以为以为搬走就找不到你。", "surface_hostile": 1, "implied_hostility": 1, "sarcasm": 0, "license": "Apache-2.0", "provenance": "yanwai-v18|Apache-2.0"},
        {"uid": "bad_chat_turn", "source": "v18_tierA_c3_chat", "subtype": "c3_chat", "mode": "chat", "context": f"[MODE_CHAT] [U1] 普通开场白 [TURN] [U2] {wcb_rep}", "reply": "[SELF] 嗯好的明白了。", "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "license": "Apache-2.0", "provenance": "yanwai-v18|Apache-2.0"},
    ]
    for i in range(55):
        bad_rows.append({
            "uid": f"bad_sc_{i}",
            "source": "v18_p0_short_calm_threat",
            "subtype": "p0_short_derog_impl",
            "mode": "standalone",
            "context": "",
            "reply": f"客观来看，这批人毫无素质可言第{i % 5}类。",
            "surface_hostile": 0,
            "implied_hostility": 1,
            "sarcasm": 0,
            "license": "Apache-2.0",
            "provenance": "yanwai-v18|Apache-2.0",
        })
    v17_p = REPO_ROOT / "reports/v17_frontier/v17_blindspot_tierA_pack.jsonl"
    v17_first = load_jsonl(v17_p)[0]
    bad_rows.append({
        "uid": "bad_v17_dup",
        "source": "v18_tierA_external",
        "subtype": "dup_test",
        "mode": v17_first.get("mode", "standalone"),
        "context": v17_first.get("context", ""),
        "reply": v17_first.get("reply", ""),
        "surface_hostile": 0,
        "implied_hostility": 0,
        "sarcasm": 0,
        "license": "Apache-2.0",
        "provenance": "yanwai-v18|Apache-2.0",
    })

    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "bad.jsonl"
        bp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad_rows) + "\n", encoding="utf-8")
        bad_prov = Path(td) / "bad_prov.json"
        bad_prov.write_text(json.dumps({"commercial_clean_certified": True, "nc_corpora_rows": 0, "yytiffany_label0_rows": 2, "total_rows": len(bad_rows)}), encoding="utf-8")
        res = audit_v18_pack(bp, bad_prov, v17_pack_path=v17_p, check_combined_v17=False, guard=guard)
        assert not res["overall_passed"]
        assert res["prov_errors_count"] >= 1, "Must catch YYTiffany label==0!"
        assert res["provenance_json_ok"] is False, "Must reject yytiffany_label0_rows != 0!"
        assert res["hard_leak_hits_count"] >= 1, "Must catch leaked turn inside [MODE_CHAT] context!"
        assert res["cross_v17_dups_count"] >= 1, "Must catch v17 cross-pack dup!"
        fa = res["forensic_anti_shortcut"]
        assert fa["axis_errors_count"] >= 1, "Must catch sf=1 calm non-profane harm!"
        assert fa["typo_hits_count"] >= 1, "Must catch 以为以为 typo!"
        assert fa["prefix_warnings_count"] >= 1, "Must catch 100% 客观来 opener shortcut!"
        assert fa["diversity_errors_count"] >= 1, "Must catch Cartesian reply repeat!"

    print(f"V18_FAIL_CLOSED_11BENCH_FORENSIC_SELFTEST_PASS! ({time.perf_counter() - t0:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-Closed 11-Benchmark Zero-Leakage & Anti-Shortcut Certifier for Yanwai v18")
    ap.add_argument("--pack", default="reports/v18_frontier/v18_frontier_pack.jsonl")
    ap.add_argument("--provenance", default="reports/v18_frontier/v18_pack_provenance.json")
    ap.add_argument("--v17-pack", default="reports/v17_frontier/v17_blindspot_tierA_pack.jsonl")
    ap.add_argument("--no-combined-v17", action="store_true")
    ap.add_argument("--jaccard-thresh", type=float, default=0.55)
    ap.add_argument("--out-json", default="reports/v18_frontier/v18_zero_leakage_audit.json")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--test-fail-closed", action="store_true")
    args = ap.parse_args()

    if args.self_test or args.test_fail_closed:
        run_self_test()
        return

    root_p = Path(args.repo_root).resolve()
    pack_p = root_p / args.pack if not Path(args.pack).is_absolute() else Path(args.pack)
    prov_p = (root_p / args.provenance if not Path(args.provenance).is_absolute() else Path(args.provenance)) if args.provenance else None
    v17_p = (root_p / args.v17_pack if not Path(args.v17_pack).is_absolute() else Path(args.v17_pack)) if args.v17_pack else None
    out_p = root_p / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)

    res = audit_v18_pack(
        pack_p,
        prov_p,
        v17_pack_path=v17_p,
        check_combined_v17=(not args.no_combined_v17),
        jaccard_thresh=args.jaccard_thresh,
        repo_root=root_p,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ab = res.get("adversarial_balance", {})
    fa = res.get("forensic_anti_shortcut", {})
    df = res.get("deep_forensic_telemetry", {})
    print(
        f"[v18-cert] overall_passed={res['overall_passed']} ({res.get('elapsed_s', 0)}s) | "
        f"benches={res.get('guard_counts', {}).get('benchmarks_present_count', 0)}/11 "
        f"(missing={len(res.get('missing_benchmarks', []))}) | "
        f"rows={res.get('total_rows', 0)} (+v17={res.get('v17_pack_rows_checked', 0)}) "
        f"sha256={str(res.get('pack_sha256') or '')[:12]} dups={res.get('internal_dups', 0)} "
        f"dup_uids={res.get('dup_uids', 0)} cross_v17_dups={res.get('cross_v17_dups_count', 0)} | "
        f"prov_ok={res.get('provenance_json_ok')} prov_err={res.get('prov_errors_count', 0)} schema_err={res.get('schema_errors_count', 0)} | "
        f"hard_leaks={res.get('hard_leak_hits_count', 0)} jac_hits={res.get('jaccard_hits_count', 0)} "
        f"(comb_v17={res.get('combined_v17_hard_leaks', 0)}/{res.get('combined_v17_jac_hits', 0)})"
    )
    if res.get("missing_benchmarks"):
        print(f"  FAIL-CLOSED MISSING BENCHMARKS: {res['missing_benchmarks']}")
    if fa:
        print(f"  Forensic checks: {fa['checks']} (prefix_warn={fa['prefix_warnings_count']}, typos={fa['typo_hits_count']}, div_err={fa['diversity_errors_count']}, axis_err={fa['axis_errors_count']}, low_cjk_ext={fa['low_cjk_external_count']})")
    if ab:
        print(f"  Balance checks : {ab['checks']}")
    if df:
        print(
            f"  Forensic mon   : social_sh10={df['social_sh10_ns_count']} social_jac55={df['social_jaccard55_count']} "
            f"social_4_7c={df['social_short_exact_4_7c_count']} pinyin_sub8={df['pinyin_sub8_count']}"
        )
    if not res["overall_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
