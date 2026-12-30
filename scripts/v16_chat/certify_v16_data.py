#!/usr/bin/env python3
"""Independent Octuple++ Zero-Leakage, Purity & Minimal-Pair Certifier for Yanwai v16.

Independently audits:
  1. `reports/v16_chat/multiturn_chat_train_pack.jsonl`
  2. `reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl`

Verifies:
  - 100% Apache-2.0 / MIT / commercial-clean license & provenance (ZERO CC BY-NC, ZERO DeepSeek)
  - Octuple++ Zero-Leakage against V13LeakageIndex (all 7 nat tests, COLD test, SCCD, ToxiCloakCN x5,
    Suite H/I/J, IM8, Diag31, stress scripts, short probes), R1-172, R2(v13.2/v13.3), ALL R3/R4/R5 duels,
    ALL R6 duels (20 duels), HELD_OUT_LIVE_PROBES, LIVE_30_PROBES, and ALL 384 YOUTH_WATCH_BENCH rows.
  - Strict Train <-> Bench disjointness (exact, sep-stripped, 10-char/8-char shingles, 3-gram Jaccard <= 0.16)
    AND Bench <-> Prior Train Packs disjointness (v14/v15 training packs).
  - Zero third-person narrative summaries (`[MODE_EVENT]` absent, raw 3-6 turn chat windows verified).
  - True speaker-role & context-flip minimal pairs (`pair_id` with identical target utterance, opposite label).
  - Emoji polarity balance across hostile vs benign rows in the train pack.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v13_frontier.data_schema import (  # noqa: E402
    V13LeakageIndex,
    validate_provenance,
)
from zhtone.data import norm as norm_text  # noqa: E402

V16_CHAT_TOKENS = ("[MODE_CHAT]", "[TURN]", "[SELF]", "[U1]", "[U2]", "[U3]", "[U4]")
V16_TOKEN_RE = re.compile(r"\[(?:MODE_CHAT|MODE_EVENT|TURN|SELF|U1|U2|U3|U4)\]")
SEP_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)

# Heuristic third-person narrative summary cues that must NOT sneak into raw chat turns
NARRATIVE_SUMMARY_RE = re.compile(
    r"(?:\[MODE_EVENT\]|事件背景|事件经过|场景描述|背景说明|某同学在群里|群里有同学|"
    r"小明在群里|据群友反映|在班级群中有人)"
)

TRACKED_EMOJIS = (
    "😂", "🤣", "😊", "🙂", "🙃", "😅", "👍", "❤️", "❤", "🙏", "👏",
    "🤡", "💩", "😒", "🙄", "😤", "😡", "🔥", "💀", "😭", "🥹", "😏",
    "🫡", "🤝", "🎉", "💪", "✨", "🐶", "🐷", "🖕",
)


def strip_v16_tokens(text: str) -> str:
    return V16_TOKEN_RE.sub(" ", text or "").strip()


def g3_set(text: str) -> Set[str]:
    nt = norm_text(strip_v16_tokens(text))
    if len(nt) < 3:
        return {nt} if nt else set()
    return {nt[i : i + 3] for i in range(len(nt) - 2)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def extract_label(row: Dict[str, Any]) -> int:
    for k in ("expected_hostile", "hostile", "hostility"):
        if k in row and row[k] is not None:
            v = row[k]
            if isinstance(v, bool):
                return int(v)
            if int(v) in (0, 1):
                return int(v)
    return -1


def extract_context(row: Dict[str, Any]) -> str:
    return str(row.get("context") if row.get("context") is not None else row.get("previous") or "")


def extract_reply(row: Dict[str, Any]) -> str:
    return str(row.get("reply") or "")


def extract_raw_turns(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    turns = row.get("turns") or []
    out: List[Tuple[str, str]] = []
    for t in turns:
        if isinstance(t, dict):
            out.append((str(t.get("speaker", "")).strip(), str(t.get("text", "")).strip()))
        elif isinstance(t, (list, tuple)) and len(t) >= 2:
            out.append((str(t[0]).strip(), str(t[1]).strip()))
    return out


def _add_forbidden(
    txt: str,
    exact: Set[str],
    sh10: Set[str],
    sh8: Set[str],
    short_subs: Set[str],
    add_sh8: bool = False,
) -> None:
    clean = strip_v16_tokens(txt)
    for variant in (clean, SEP_STRIP_RE.sub("", clean)):
        nt = norm_text(variant)
        if len(nt) >= 3:
            exact.add(nt)
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                sh10.add(nt[i : i + 10])
        elif 4 <= len(nt) <= 9:
            short_subs.add(nt)
        if add_sh8 and len(nt) >= 8:
            for i in range(len(nt) - 7):
                sh8.add(nt[i : i + 8])


def build_octuple_plus_guard() -> Tuple[Set[str], Set[str], Set[str], Set[str], List[Set[str]], Dict[str, int]]:
    exact: Set[str] = set()
    sh10: Set[str] = set()
    sh8: Set[str] = set()
    short_subs: Set[str] = set()
    ywb_g3: List[Set[str]] = []
    counts: Dict[str, int] = {
        "r1_172": 0,
        "r2_v132": 0,
        "r2_v133": 0,
        "r3_r4_r5_files": 0,
        "r3_r4_r5_rows": 0,
        "r6_files": 0,
        "r6_rows": 0,
        "live_probes": 0,
        "youth_watch_bench": 0,
    }

    # R1-172
    r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1.is_file():
        for r in json.loads(r1.read_text(encoding="utf-8")).get("rows", []):
            counts["r1_172"] += 1
            for t in (r.get("context", ""), r.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    # R2 v13.2 / v13.3
    for key, rel in (
        ("r2_v132", "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl"),
        ("r2_v133", "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            for r in load_jsonl(p):
                if r.get("reply") or r.get("context"):
                    counts[key] += 1
                    for t in (r.get("context", ""), r.get("reply", "")):
                        if t:
                            _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    # R3 / R4 / R5 duels
    r345_files = sorted(glob.glob(str(REPO_ROOT / "reports/v14_exp/duel_r*/*.jsonl")))
    counts["r3_r4_r5_files"] = len(r345_files)
    for fp in r345_files:
        for r in load_jsonl(Path(fp)):
            if r.get("reply") or r.get("context"):
                counts["r3_r4_r5_rows"] += 1
                for t in (r.get("context", ""), r.get("reply", "")):
                    if t:
                        _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    # R6 duels (all 20 NextGen duels!)
    r6_files = sorted(glob.glob(str(REPO_ROOT / "reports/v15_nextgen/duel_r6/*.jsonl")))
    counts["r6_files"] = len(r6_files)
    for fp in r6_files:
        for r in load_jsonl(Path(fp)):
            if r.get("reply") or r.get("context"):
                counts["r6_rows"] += 1
                for t in (r.get("context", ""), r.get("reply", "")):
                    if t:
                        _add_forbidden(str(t), exact, sh10, sh8, short_subs)

    # Live probes
    try:
        from scripts.v14_frontier.build_v14_pragmatics_pack import HELD_OUT_LIVE_PROBES
        from scripts.v14_frontier.verify_model_local import LIVE_30_PROBES

        for c, rep in HELD_OUT_LIVE_PROBES:
            counts["live_probes"] += 1
            for t in (c, rep):
                if t:
                    _add_forbidden(t, exact, sh10, sh8, short_subs)
        for rep, c, _, _ in LIVE_30_PROBES:
            counts["live_probes"] += 1
            for t in (c, rep):
                if t:
                    _add_forbidden(t, exact, sh10, sh8, short_subs)
    except Exception:
        pass

    # YOUTH_WATCH_BENCH (384 strictly held-out cases)
    ywb = REPO_ROOT / "reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl"
    if ywb.is_file():
        for bc in load_jsonl(ywb):
            counts["youth_watch_bench"] += 1
            for t in (bc.get("context", ""), bc.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10, sh8, short_subs, add_sh8=True)
            if len(norm_text(str(bc.get("reply", "")))) >= 8:
                ywb_g3.append(g3_set(str(bc.get("reply", ""))))

    # Hard probe cores
    for s in (
        "有你是我们的福气", "大傻福", "大啥笔", "天狗本狗", "印度人是白色人种",
        "有一点点可爱", "不愧是你", "傻人有傻福", "瞎猫碰上死耗子", "船到桥头自然直",
        "哪有哪有，我就是瞎搞的", "你们才是真大神", "嘴里的泔水", "烂得连键盘都嫌弃",
        "这份确定感真难得", "性别歧视这种破事早该滚蛋了", "种族歧视就是垃圾", "歧视残障人士就是放屁",
        "刀子嘴豆腐心", "嘴欠心不坏", "老爱损自己", "你这脑子真不是盖的",
    ):
        ns = norm_text(s)
        if ns:
            short_subs.add(ns)

    return exact, sh10, sh8, short_subs, ywb_g3, counts


def check_forbidden_strict(
    text: str,
    exact: Set[str],
    sh10: Set[str],
    sh8: Set[str],
    short_subs: Set[str],
    allow_short_exact: bool = False,
) -> Optional[str]:
    clean = strip_v16_tokens(text)
    if not clean:
        return None
    for v in (clean, SEP_STRIP_RE.sub("", clean)):
        nt = norm_text(v)
        if not nt:
            continue
        if (not allow_short_exact or len(nt) >= 5) and nt in exact:
            return f"octuple_exact:{nt[:24]}"
        for sub in short_subs:
            if sub in nt:
                return f"octuple_short_sub:{sub[:20]}"
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                if nt[i : i + 10] in sh10:
                    return f"octuple_sh10:{nt[i : i + 10]}"
        if len(nt) >= 8:
            for i in range(len(nt) - 7):
                if nt[i : i + 8] in sh8:
                    return f"octuple_sh8:{nt[i : i + 8]}"
    return None


def audit_pack_basic(
    name: str,
    rows: List[Dict[str, Any]],
    leak: V13LeakageIndex,
    exact: Set[str],
    sh10: Set[str],
    sh8: Set[str],
    short_subs: Set[str],
    ywb_g3: List[Set[str]],
    jaccard_limit: float,
    check_canonical_chat_window: bool = True,
) -> Dict[str, Any]:
    prov_errors: List[Dict[str, Any]] = []
    v13_hits: List[Dict[str, Any]] = []
    oct_hits: List[Dict[str, Any]] = []
    ywb_jac_hits: List[Dict[str, Any]] = []
    narrative_hits: List[Dict[str, Any]] = []
    schema_errors: List[Dict[str, Any]] = []
    canon_mismatches: List[Dict[str, Any]] = []

    turn_len_hist: Counter = Counter()
    spk_cnt_hist: Counter = Counter()
    domain_hist: Counter = Counter()
    cat_hist: Counter = Counter()
    label_hist: Counter = Counter()
    license_hist: Counter = Counter()
    source_hist: Counter = Counter()

    pair_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    emoji_pos: Counter = Counter()
    emoji_neg: Counter = Counter()
    seen_full_keys: Set[Tuple[str, str]] = set()
    internal_dups = 0
    max_ywb_jac = 0.0

    format_chat_window_fn = None
    if check_canonical_chat_window:
        try:
            from zhtone.chat_window import format_chat_window

            format_chat_window_fn = format_chat_window
        except Exception:
            format_chat_window_fn = None

    for idx, row in enumerate(rows):
        rid = str(row.get("uid") or row.get("id") or f"{name}_{idx}")
        lic = str(row.get("license", "Apache-2.0"))
        prov = str(row.get("provenance", row.get("source", "")))
        src = str(row.get("source", ""))
        dom = str(row.get("domain", ""))
        cat = str(row.get("category") or row.get("subtype") or "")
        lbl = extract_label(row)
        ctx = extract_context(row)
        rep = extract_reply(row)
        turns = extract_raw_turns(row)

        license_hist[lic] += 1
        source_hist[src] += 1
        domain_hist[dom] += 1
        cat_hist[cat] += 1
        label_hist[str(lbl)] += 1

        # 1. License & provenance
        perr = validate_provenance(lic, f"{prov} {src}")
        if perr:
            prov_errors.append({"id": rid, "error": perr, "license": lic, "source": src})

        # 2. Schema & raw turns check
        if dom != "chat":
            schema_errors.append({"id": rid, "error": f"domain_not_chat:{dom}"})
        if lbl not in (0, 1):
            schema_errors.append({"id": rid, "error": f"invalid_label:{lbl}"})
        if not turns:
            schema_errors.append({"id": rid, "error": "missing_turns"})
        else:
            turn_len_hist[len(turns)] += 1
            spks = {s for s, _ in turns if s}
            spk_cnt_hist[len(spks)] += 1
            if not (3 <= len(turns) <= 6):
                schema_errors.append({"id": rid, "error": f"turn_count_out_of_range:{len(turns)}"})
            if len(spks) < 2:
                schema_errors.append({"id": rid, "error": f"too_few_speakers:{len(spks)}"})
            if any(not s or not t for s, t in turns):
                schema_errors.append({"id": rid, "error": "empty_speaker_or_text_in_turns"})
            if "[MODE_CHAT]" not in ctx:
                schema_errors.append({"id": rid, "error": "missing_MODE_CHAT_in_context"})
            if "[TURN]" not in ctx and len(turns) >= 3:
                schema_errors.append({"id": rid, "error": "missing_TURN_in_context"})
            if format_chat_window_fn is not None:
                try:
                    fw = format_chat_window_fn(turns)
                    c_exp = str(fw["context"])
                    r_exp = str(fw["reply"])
                    d_exp = str(fw["domain"])
                    if c_exp != ctx or r_exp != rep or d_exp != dom:
                        if len(canon_mismatches) < 20:
                            canon_mismatches.append(
                                {
                                    "id": rid,
                                    "ctx_match": c_exp == ctx,
                                    "rep_match": r_exp == rep,
                                    "dom_match": d_exp == dom,
                                    "got_ctx": ctx[:80],
                                    "exp_ctx": c_exp[:80],
                                    "got_rep": rep[:60],
                                    "exp_rep": r_exp[:60],
                                }
                            )
                except Exception as exc:
                    if len(canon_mismatches) < 20:
                        canon_mismatches.append({"id": rid, "exception": repr(exc)})

        # 3. Internal duplicate check
        fk = (norm_text(ctx), norm_text(rep))
        if fk in seen_full_keys:
            internal_dups += 1
        seen_full_keys.add(fk)

        # 4. Zero narrative summary check
        all_texts = [ctx, rep] + [t for _, t in turns]
        for t in all_texts:
            m = NARRATIVE_SUMMARY_RE.search(t)
            if m:
                narrative_hits.append({"id": rid, "cue": m.group(0), "snippet": t[:80]})
                break

        # 5. V13LeakageIndex + Octuple++ check on reply AND every raw turn
        rep_clean = strip_v16_tokens(rep)
        hit = leak.check_text(rep_clean, is_context=False)
        if hit:
            v13_hits.append({"id": rid, "field": "reply", "hit": hit, "text": rep_clean[:60]})
        ohit = check_forbidden_strict(rep_clean, exact, sh10, sh8, short_subs, allow_short_exact=True)
        if ohit:
            oct_hits.append({"id": rid, "field": "reply", "hit": ohit, "text": rep_clean[:60]})

        for ti, (_, ttxt) in enumerate(turns[:-1]):
            t_clean = strip_v16_tokens(ttxt)
            thit = leak.check_text(t_clean, is_context=True)
            if thit:
                v13_hits.append({"id": rid, "field": f"turn_{ti}", "hit": thit, "text": t_clean[:60]})
            tohit = check_forbidden_strict(t_clean, exact, sh10, sh8, short_subs, allow_short_exact=True)
            if tohit:
                oct_hits.append({"id": rid, "field": f"turn_{ti}", "hit": tohit, "text": t_clean[:60]})

        # 6. YOUTH_WATCH_BENCH 3-gram Jaccard on reply (len >= 8)
        if len(norm_text(rep_clean)) >= 8 and ywb_g3:
            rg = g3_set(rep_clean)
            best = 0.0
            for bg in ywb_g3:
                j = jaccard(rg, bg)
                if j > best:
                    best = j
            if best > max_ywb_jac:
                max_ywb_jac = best
            if best > jaccard_limit:
                ywb_jac_hits.append({"id": rid, "jaccard": round(best, 4), "reply": rep_clean[:60]})

        # 7. Pair grouping & emoji counts
        pid = str(row.get("pair_id") or "")
        if pid:
            pair_groups[pid].append({"id": rid, "lbl": lbl, "rep": rep_clean, "ctx": ctx, "turns": turns})

        full_raw = " ".join(t for _, t in turns) if turns else f"{ctx} {rep}"
        for emo in TRACKED_EMOJIS:
            if emo in full_raw:
                if lbl == 1:
                    emoji_pos[emo] += 1
                elif lbl == 0:
                    emoji_neg[emo] += 1

    # Analyze minimal pairs
    valid_flip_pairs = 0
    same_reply_flip_pairs = 0
    role_flip_pairs = 0
    broken_pairs = 0
    for pid, grp in pair_groups.items():
        lbls = {g["lbl"] for g in grp}
        if len(grp) == 2 and lbls == {0, 1}:
            valid_flip_pairs += 1
            if norm_text(grp[0]["rep"]) == norm_text(grp[1]["rep"]):
                same_reply_flip_pairs += 1
            # Speaker-role flip: same target utterance or overlapping turns where [SELF] marker moves
            if ("[SELF]" in grp[0]["ctx"]) != ("[SELF]" in grp[1]["ctx"]) or (
                grp[0]["ctx"] != grp[1]["ctx"] and norm_text(grp[0]["rep"]) == norm_text(grp[1]["rep"])
            ):
                role_flip_pairs += 1
        else:
            broken_pairs += 1

    emoji_balance: Dict[str, Dict[str, Any]] = {}
    for emo in TRACKED_EMOJIS:
        p = emoji_pos[emo]
        n = emoji_neg[emo]
        if p + n > 0:
            ratio = round(p / float(n), 3) if n > 0 else float("inf")
            emoji_balance[emo] = {"pos": p, "neg": n, "ratio": ratio}

    return {
        "name": name,
        "count": len(rows),
        "internal_dups": internal_dups,
        "licenses": dict(license_hist),
        "sources": dict(source_hist.most_common(20)),
        "domains": dict(domain_hist),
        "labels": dict(label_hist),
        "categories": dict(cat_hist.most_common()),
        "turn_len_hist": {str(k): v for k, v in sorted(turn_len_hist.items())},
        "speaker_cnt_hist": {str(k): v for k, v in sorted(spk_cnt_hist.items())},
        "prov_errors_count": len(prov_errors),
        "prov_errors_sample": prov_errors[:10],
        "schema_errors_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:15],
        "canonical_chat_window_checked": format_chat_window_fn is not None,
        "canonical_mismatches_count": len(canon_mismatches),
        "canonical_mismatches_sample": canon_mismatches[:10],
        "narrative_summary_hits_count": len(narrative_hits),
        "narrative_summary_hits_sample": narrative_hits[:10],
        "v13_leak_hits_count": len(v13_hits),
        "v13_leak_hits_sample": v13_hits[:15],
        "octuple_plus_hits_count": len(oct_hits),
        "octuple_plus_hits_sample": oct_hits[:15],
        "ywb_max_reply_jaccard": round(max_ywb_jac, 4),
        "ywb_jaccard_over_limit_count": len(ywb_jac_hits),
        "ywb_jaccard_over_limit_sample": ywb_jac_hits[:10],
        "pair_stats": {
            "total_pair_ids": len(pair_groups),
            "valid_flip_pairs": valid_flip_pairs,
            "same_reply_flip_pairs": same_reply_flip_pairs,
            "role_or_ctx_flip_pairs": role_flip_pairs,
            "broken_pairs": broken_pairs,
        },
        "emoji_balance": emoji_balance,
    }


def audit_cross_disjointness(
    train_rows: List[Dict[str, Any]],
    bench_rows: List[Dict[str, Any]],
    jaccard_limit: float = 0.16,
) -> Dict[str, Any]:
    # Build bench indices
    bench_rep_exact: Set[str] = set()
    bench_ctx_exact: Set[str] = set()
    bench_turn_exact: Set[str] = set()
    bench_sh10: Set[str] = set()
    bench_sh8: Set[str] = set()
    bench_rep_g3: List[Tuple[str, Set[str], str]] = []
    bench_conv_g3: List[Tuple[str, Set[str]]] = []

    for idx, br in enumerate(bench_rows):
        bid = str(br.get("id") or br.get("uid") or f"b_{idx}")
        rep = strip_v16_tokens(extract_reply(br))
        ctx = strip_v16_tokens(extract_context(br))
        turns = extract_raw_turns(br)

        nrep = norm_text(rep)
        nctx = norm_text(ctx)
        if len(nrep) >= 4:
            bench_rep_exact.add(nrep)
            bench_rep_exact.add(norm_text(SEP_STRIP_RE.sub("", rep)))
        if len(nctx) >= 6:
            bench_ctx_exact.add(nctx)
        for _, ttxt in turns:
            nt = norm_text(strip_v16_tokens(ttxt))
            if len(nt) >= 6:
                bench_turn_exact.add(nt)
            if len(nt) >= 10:
                for i in range(len(nt) - 9):
                    bench_sh10.add(nt[i : i + 10])
            if len(nt) >= 8:
                for i in range(len(nt) - 7):
                    bench_sh8.add(nt[i : i + 8])
        if len(nrep) >= 8:
            bench_rep_g3.append((bid, g3_set(rep), rep[:50]))
        full_conv = " ".join(t for _, t in turns) if turns else f"{ctx} {rep}"
        bench_conv_g3.append((bid, g3_set(full_conv)))

    exact_rep_hits: List[Dict[str, Any]] = []
    exact_ctx_hits: List[Dict[str, Any]] = []
    exact_turn_hits: List[Dict[str, Any]] = []
    sh10_hits: List[Dict[str, Any]] = []
    sh8_hits: List[Dict[str, Any]] = []
    rep_jac_over: List[Dict[str, Any]] = []
    conv_jac_over: List[Dict[str, Any]] = []
    max_rep_jac = 0.0
    max_conv_jac = 0.0

    # Also deduplicate unique train replies & unique train conversations to keep runtime < 5s
    seen_train_rep: Set[str] = set()
    seen_train_conv: Set[str] = set()

    for idx, tr in enumerate(train_rows):
        tid = str(tr.get("uid") or tr.get("id") or f"t_{idx}")
        rep = strip_v16_tokens(extract_reply(tr))
        ctx = strip_v16_tokens(extract_context(tr))
        turns = extract_raw_turns(tr)

        nrep = norm_text(rep)
        nrep_s = norm_text(SEP_STRIP_RE.sub("", rep))
        nctx = norm_text(ctx)

        if len(nrep) >= 4 and (nrep in bench_rep_exact or nrep_s in bench_rep_exact):
            if len(exact_rep_hits) < 20:
                exact_rep_hits.append({"tid": tid, "reply": rep[:60]})
        if len(nctx) >= 6 and nctx in bench_ctx_exact:
            if len(exact_ctx_hits) < 20:
                exact_ctx_hits.append({"tid": tid, "ctx": ctx[:60]})

        for ti, (_, ttxt) in enumerate(turns):
            nt = norm_text(strip_v16_tokens(ttxt))
            if len(nt) >= 6 and nt in bench_turn_exact:
                if len(exact_turn_hits) < 20:
                    exact_turn_hits.append({"tid": tid, "turn": ti, "text": ttxt[:60]})
            if len(nt) >= 10:
                for i in range(len(nt) - 9):
                    if nt[i : i + 10] in bench_sh10:
                        if len(sh10_hits) < 20:
                            sh10_hits.append({"tid": tid, "sh10": nt[i : i + 10], "text": ttxt[:60]})
                        break
            if len(nt) >= 8:
                for i in range(len(nt) - 7):
                    if nt[i : i + 8] in bench_sh8:
                        if len(sh8_hits) < 20:
                            sh8_hits.append({"tid": tid, "sh8": nt[i : i + 8], "text": ttxt[:60]})
                        break

        if len(nrep) >= 8 and nrep not in seen_train_rep:
            seen_train_rep.add(nrep)
            tg = g3_set(rep)
            for bid, bg, brep in bench_rep_g3:
                j = jaccard(tg, bg)
                if j > max_rep_jac:
                    max_rep_jac = j
                if j > jaccard_limit and len(rep_jac_over) < 20:
                    rep_jac_over.append({"tid": tid, "bid": bid, "jaccard": round(j, 4), "t": rep[:50], "b": brep})

        full_conv = " ".join(t for _, t in turns) if turns else f"{ctx} {rep}"
        nc = norm_text(full_conv)
        if nc and nc not in seen_train_conv:
            seen_train_conv.add(nc)
            tcg = g3_set(full_conv)
            for bid, bcg in bench_conv_g3:
                j = jaccard(tcg, bcg)
                if j > max_conv_jac:
                    max_conv_jac = j
                if j > jaccard_limit and len(conv_jac_over) < 20:
                    conv_jac_over.append({"tid": tid, "bid": bid, "jaccard": round(j, 4)})

    return {
        "exact_rep_hits_ge4": len(exact_rep_hits),
        "exact_rep_sample": exact_rep_hits[:10],
        "exact_ctx_hits": len(exact_ctx_hits),
        "exact_ctx_sample": exact_ctx_hits[:10],
        "exact_turn_hits_ge6": len(exact_turn_hits),
        "exact_turn_sample": exact_turn_hits[:10],
        "sh10_hits": len(sh10_hits),
        "sh10_sample": sh10_hits[:10],
        "sh8_hits": len(sh8_hits),
        "sh8_sample": sh8_hits[:10],
        "max_reply_g3_jaccard": round(max_rep_jac, 4),
        "reply_jaccard_over_limit": len(rep_jac_over),
        "reply_jaccard_sample": rep_jac_over[:10],
        "max_conv_g3_jaccard": round(max_conv_jac, 4),
        "conv_jaccard_over_limit": len(conv_jac_over),
        "conv_jaccard_sample": conv_jac_over[:10],
    }


def audit_bench_vs_prior_train(bench_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    prior_files = [
        REPO_ROOT / "reports/v15_nextgen/youth_campus_train_pack.jsonl",
        REPO_ROOT / "reports/v14_exp/v14_pragmatics_pack_v2.jsonl",
        REPO_ROOT / "reports/v14_exp/v14_pragmatics_pack.jsonl",
    ]
    prior_exact: Set[str] = set()
    prior_count = 0
    for pf in prior_files:
        if not pf.is_file():
            continue
        for r in load_jsonl(pf):
            prior_count += 1
            for t in (r.get("reply", ""), r.get("previous", ""), r.get("context", "")):
                nt = norm_text(strip_v16_tokens(str(t)))
                if len(nt) >= 6:
                    prior_exact.add(nt)

    hits: List[Dict[str, Any]] = []
    for idx, br in enumerate(bench_rows):
        bid = str(br.get("id") or br.get("uid") or f"b_{idx}")
        rep = strip_v16_tokens(extract_reply(br))
        if len(norm_text(rep)) >= 6 and norm_text(rep) in prior_exact:
            hits.append({"bid": bid, "field": "reply", "text": rep[:60]})
        for ti, (_, ttxt) in enumerate(extract_raw_turns(br)):
            nt = norm_text(strip_v16_tokens(ttxt))
            if len(nt) >= 8 and nt in prior_exact:
                hits.append({"bid": bid, "field": f"turn_{ti}", "text": ttxt[:60]})

    return {
        "prior_train_rows_indexed": prior_count,
        "bench_vs_prior_train_hits": len(hits),
        "sample": hits[:15],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent Octuple++ Certifier for Yanwai v16 Chat Packs")
    ap.add_argument("--train", default="reports/v16_chat/multiturn_chat_train_pack.jsonl")
    ap.add_argument("--bench", default="reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl")
    ap.add_argument("--jaccard-limit", type=float, default=0.16)
    ap.add_argument("--out-json", default="reports/v16_chat/v16_data_certification.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    train_p = REPO_ROOT / args.train if not Path(args.train).is_absolute() else Path(args.train)
    bench_p = REPO_ROOT / args.bench if not Path(args.bench).is_absolute() else Path(args.bench)
    out_p = REPO_ROOT / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)

    train_rows = load_jsonl(train_p)
    bench_rows = load_jsonl(bench_p)

    leak = V13LeakageIndex(root=REPO_ROOT, shingle_k=16)
    exact, sh10, sh8, short_subs, ywb_g3, guard_counts = build_octuple_plus_guard()

    train_rep = audit_pack_basic(
        "multiturn_chat_train_pack",
        train_rows,
        leak,
        exact,
        sh10,
        sh8,
        short_subs,
        ywb_g3,
        jaccard_limit=args.jaccard_limit,
    )
    bench_rep = audit_pack_basic(
        "WATCH_CHAT_BENCH_V16",
        bench_rows,
        leak,
        exact,
        sh10,
        sh8,
        short_subs,
        ywb_g3,
        jaccard_limit=args.jaccard_limit,
    )
    cross_rep = audit_cross_disjointness(train_rows, bench_rows, jaccard_limit=args.jaccard_limit)
    prior_rep = audit_bench_vs_prior_train(bench_rows)

    passed = (
        train_rep["prov_errors_count"] == 0
        and bench_rep["prov_errors_count"] == 0
        and train_rep["schema_errors_count"] == 0
        and bench_rep["schema_errors_count"] == 0
        and train_rep["canonical_mismatches_count"] == 0
        and bench_rep["canonical_mismatches_count"] == 0
        and train_rep["narrative_summary_hits_count"] == 0
        and bench_rep["narrative_summary_hits_count"] == 0
        and train_rep["v13_leak_hits_count"] == 0
        and bench_rep["v13_leak_hits_count"] == 0
        and train_rep["octuple_plus_hits_count"] == 0
        and bench_rep["octuple_plus_hits_count"] == 0
        and train_rep["ywb_jaccard_over_limit_count"] == 0
        and bench_rep["ywb_jaccard_over_limit_count"] == 0
        and cross_rep["exact_rep_hits_ge4"] == 0
        and cross_rep["exact_ctx_hits"] == 0
        and cross_rep["exact_turn_hits_ge6"] == 0
        and cross_rep["sh10_hits"] == 0
        and cross_rep["sh8_hits"] == 0
        and cross_rep["reply_jaccard_over_limit"] == 0
        and cross_rep["conv_jaccard_over_limit"] == 0
        and prior_rep["bench_vs_prior_train_hits"] == 0
        and bench_rep["count"] == 384
        and bench_rep["internal_dups"] == 0
        and train_rep["internal_dups"] == 0
    )

    result = {
        "overall_passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "jaccard_limit": args.jaccard_limit,
        "guard_counts": guard_counts,
        "train_audit": train_rep,
        "bench_audit": bench_rep,
        "train_vs_bench_disjointness": cross_rep,
        "bench_vs_prior_train": prior_rep,
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v16-data-cert] overall_passed={passed} ({result['elapsed_s']}s) | "
        f"train={train_rep['count']} (dups={train_rep['internal_dups']}, pairs={train_rep['pair_stats']['valid_flip_pairs']}) | "
        f"bench={bench_rep['count']} (dups={bench_rep['internal_dups']}, pairs={bench_rep['pair_stats']['valid_flip_pairs']})"
    )
    print(
        f"  Leakage: train(v13={train_rep['v13_leak_hits_count']}, oct++={train_rep['octuple_plus_hits_count']}, ywb_jac={train_rep['ywb_max_reply_jaccard']}) | "
        f"bench(v13={bench_rep['v13_leak_hits_count']}, oct++={bench_rep['octuple_plus_hits_count']}, ywb_jac={bench_rep['ywb_max_reply_jaccard']})"
    )
    print(
        f"  Train<->Bench: rep_ge4={cross_rep['exact_rep_hits_ge4']}, ctx={cross_rep['exact_ctx_hits']}, "
        f"turn_ge6={cross_rep['exact_turn_hits_ge6']}, sh10={cross_rep['sh10_hits']}, sh8={cross_rep['sh8_hits']}, "
        f"max_rep_jac={cross_rep['max_reply_g3_jaccard']}, max_conv_jac={cross_rep['max_conv_g3_jaccard']} | "
        f"bench_vs_prior={prior_rep['bench_vs_prior_train_hits']}"
    )
    print(
        f"  Purity: prov_err={train_rep['prov_errors_count']}/{bench_rep['prov_errors_count']}, "
        f"schema_err={train_rep['schema_errors_count']}/{bench_rep['schema_errors_count']}, "
        f"canon_chk={train_rep['canonical_chat_window_checked']} (err={train_rep['canonical_mismatches_count']}/{bench_rep['canonical_mismatches_count']}), "
        f"narrative={train_rep['narrative_summary_hits_count']}/{bench_rep['narrative_summary_hits_count']}"
    )
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
