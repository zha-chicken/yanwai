"""Standalone Zero-Leakage, Commercial-Clean & Minimal-Pair Auditor for Yanwai v13 Frontier JSONL Packs.

Usage:
  # Audit mode (exits non-zero if ANY leakage or license violation is found):
  python3 scripts/v13_frontier/verify_v13_data.py --input reports/v13_exp/synth_v13_clean.jsonl

  # Filter + certify mode (drops any leaky/duplicate rows atomically by pair_id and saves clean JSONL + audit JSON):
  python3 scripts/v13_frontier/verify_v13_data.py \
      --input reports/v13_exp/synth_v13_raw.jsonl \
      --clean-out reports/v13_exp/synth_v13_clean.jsonl \
      --report-out reports/v13_exp/synth_v13_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import norm
from scripts.v13_frontier.data_schema import (
    V13LeakageIndex,
    V13Record,
    load_v13_jsonl,
    save_v13_jsonl,
)


def audit_minimal_pairs(records: List[V13Record]) -> Dict:
    by_pair = defaultdict(list)
    for r in records:
        if r.pair_id:
            by_pair[r.pair_id].append(r)

    n_pairs = len(by_pair)
    complete_pairs = 0
    ctx_flip_valid = 0
    ctx_flip_broken = 0
    for pid, grp in by_pair.items():
        if len(grp) == 2:
            complete_pairs += 1
        subtypes = {r.subtype for r in grp}
        if any(s.startswith("cf_ctx_flip") for s in subtypes):
            if (
                len(grp) == 2
                and norm(grp[0].reply) == norm(grp[1].reply)
                and norm(grp[0].previous) != norm(grp[1].previous)
                and {grp[0].hostility, grp[1].hostility} == {0, 1}
            ):
                ctx_flip_valid += 1
            else:
                ctx_flip_broken += 1

    return {
        "total_pair_groups": n_pairs,
        "complete_2row_pairs": complete_pairs,
        "ctx_flip_valid_same_reply_pairs": ctx_flip_valid,
        "ctx_flip_broken_pairs": ctx_flip_broken,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="One or more v13 JSONL files to audit")
    ap.add_argument("--clean-out", default="", help="Optional output path to save strictly filtered clean JSONL")
    ap.add_argument("--report-out", default="", help="Optional JSON audit certificate output path")
    ap.add_argument("--shingle-k", type=int, default=16, help="Char near-dup shingle length (0 disables)")
    ap.add_argument("--allow-singletons", action="store_true", help="Do not drop partner when 1 half of pair is dropped")
    args = ap.parse_args()

    all_recs: List[V13Record] = []
    for inp in args.input:
        p = Path(inp)
        if not p.is_file():
            print(f"[ERROR] Input file not found: {p}", file=sys.stderr)
            sys.exit(2)
        recs = load_v13_jsonl(p)
        print(f"Loaded {len(recs):,} records from {p}")
        all_recs.extend(recs)

    print(f"Building exhaustive V13LeakageIndex (shingle_k={args.shingle_k})...")
    idx = V13LeakageIndex(root=ROOT, shingle_k=args.shingle_k)
    clean, rep = idx.filter_records(
        all_recs,
        drop_pair_on_hit=not args.allow_singletons,
        deduplicate=True,
    )
    pair_stats = audit_minimal_pairs(clean)
    rep["minimal_pairs"] = pair_stats

    # Label distribution summary
    host_counts = Counter(r.hostility for r in clean)
    sarc_counts = Counter(r.sarcasm for r in clean)
    surf_counts = Counter(r.is_surface for r in clean)
    rep["label_counts"] = {
        "hostility": {str(k): v for k, v in sorted(host_counts.items())},
        "sarcasm": {str(k): v for k, v in sorted(sarc_counts.items())},
        "is_surface": {str(k): v for k, v in sorted(surf_counts.items())},
    }

    if args.clean_out:
        out_p = Path(args.clean_out)
        save_v13_jsonl(clean, out_p)
        # Re-verify written file achieves strict 0 drops!
        reloaded = load_v13_jsonl(out_p)
        _, verify_rep = idx.filter_records(reloaded, drop_pair_on_hit=True, deduplicate=True)
        rep["post_write_reverify_drops"] = verify_rep["dropped_count"]
        print(f"Saved clean JSONL ({len(clean):,} rows) -> {out_p} (re-verify drops={verify_rep['dropped_count']})")
        if verify_rep["dropped_count"] != 0:
            print("[ERROR] Post-write re-verification failed!", file=sys.stderr)
            sys.exit(1)

    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved audit report -> {rp}")

    print(json.dumps({
        "input_count": rep["input_count"],
        "kept_count": rep["kept_count"],
        "dropped_count": rep["dropped_count"],
        "drop_reasons": rep["drop_reasons"],
        "minimal_pairs": pair_stats,
        "label_counts": rep["label_counts"],
        "license_counts": rep["license_counts"],
    }, ensure_ascii=False, indent=2))

    # In strict audit mode (no --clean-out), exit non-zero on ANY dropped/leaky/broken row
    if not args.clean_out:
        if rep["dropped_count"] > 0 or pair_stats["ctx_flip_broken_pairs"] > 0:
            print("V13_DATA_AUDIT_FAILED!", file=sys.stderr)
            sys.exit(1)
        print("V13_DATA_AUDIT_PASSED (0/0 OVERLAP, 100% COMMERCIAL-CLEAN)!")


if __name__ == "__main__":
    main()
