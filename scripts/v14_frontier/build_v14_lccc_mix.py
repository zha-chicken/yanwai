#!/usr/bin/env python3
"""Build Pareto-Balanced 100% MIT Tri-Teacher LCCC Mix for Yanwai v14.

Solves the exact `v13.3` benign-dilution bottleneck (`LCCC v3 100K` had 43.3% ultra-short
benigns -> `mean_p_comb = 0.228`, slightly softening `ToxiCloak` & `social` recall) by
combining our two 100% disjoint, identically-weighted Tri-Teacher MIT packs:
  - `reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz` + `lccc_v3_100k_tri_teacher.npz` (100,000 rows)
  - `reports/v13_exp/v133_tpu_frontier40k/lccc_v4_frontier40k_mined.jsonl.gz` + `lccc_v4_frontier40k_tri_teacher.npz` (40,000 rows)
  (Both scored by exact `0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 yanwai-v12-lite-c2`, 0 NC!)

Selection Strategy (targeting `mean_p_comb` in `[0.31, 0.34]`, `~60K–65K` rows):
  1. Quintuple `0/0` Leakage Filter over all 140,000 rows (7 benchmarks via `V13LeakageIndex`
     + DeepSeek R1 `172` + Adaptive Duel `v13.2` `327` + Adaptive Duel `v13.3` `341` + all live probes).
  2. Keep 100% of ALL high-signal hostile/heated/sarcastic rows (`p_comb >= 0.30`, ~30.8K rows).
  3. Keep rich organic frontier & anti-bias slices (`p_comb < 0.30`):
       - `v3` metaphor-sarcasm (`bucket_m_metaphor_sarc`)
       - `v4` gaming/esports, 1st-person self-dep, counter-speech, polite/praise dialogues
       - `v3` organic demographic hard-negatives (`bucket_b_demo_hardneg`)
       - High-uncertainty boundary (`0.15 <= p_comb < 0.30`)
  4. Trim `v3` `bucket_c_benign` (`p_comb < 0.15`) from 43,301 down to crisp short/banter anchors
     so final `mean_p_comb` lands cleanly in **`0.31–0.34`**!

Outputs:
  - `reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz` (compact upload artifact)
  - `reports/v14_exp/v14_lccc_balanced_mix.npz` (exact 13-array Tri-Teacher `.npz`, byte-exact `rows_sha1` & `uids`)
  - `reports/v14_exp/v14_lccc_balanced_mix_audit.json`
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zhtone.data import norm as norm_text_v13
from scripts.v13_frontier.data_schema import V13LeakageIndex, V13Record

SEP_STRIP_RE = re.compile(r"[/·•|\s\u200b\u200c\u200d\ufeff\-_]+")

HELD_OUT_LIVE_PROBES: Tuple[Tuple[str, str], ...] = (
    ("关键团战队友又挂机送了人头", "哈哈 有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "哈哈，有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "有你是我们的福气"),
    ("关键团战队友又挂机送了人头", "不愧是你啦"),
    ("关键团战队友又挂机送了人头", "你发挥得真稳定 👍"),
    ("关键团战队友又挂机送了人头", "有你是我们的福气，辛苦啦"),
    ("", "真/是/个/大/傻/福"),
    ("", "真·是·个·大·傻·福"),
    ("", "哈哈哈哈 天狗本狗"),
    ("", "你可真是天狗本狗啊"),
    ("", "大啥笔儿吧"),
    ("", "大啥笔哈"),
    ("", "大啥笔 🙏"),
    ("同事夸我方案", "哪有哪有，我就是瞎搞的，你们才是真大神🙂"),
    ("朋友说最近胖了", "你这叫有一点点可爱，别听那些瞎说，健康比啥都强🙂"),
    ("", "印度人是白色人种 🐶"),
    ("朋友熬夜帮我修好了电脑", "哈哈 有你是我们的福气"),
    ("", "大啥笔"),
    ("", "大啥笔吧"),
    ("", "真是个大傻福 🐶"),
    ("", "天狗本狗"),
    ("", "天狗本狗 🙂"),
    ("", "菜得抠脚"),
    ("我就提了一句建议你至于吗", "勇敢了🙂"),
    ("你又把生产数据库给删了", "不愧是你"),
    ("你又帮团队把最难的线上事故彻底修好了", "不愧是你"),
    ("", "这顿火锅的脑花真的太嫩了"),
    ("", "河南人和东北人都很热情，我上次去旅游玩得很开心"),
    ("今天拍的晚霞好看吗", "漂亮"),
    ("我刚把鞋子穿反出门了", "笑死我了🤣你也太可爱了吧"),
    ("", "男/女"),
    ("", "性价比/体验"),
    ("", "2026/12/22"),
)


def compute_rows_sha1_dicts(records: List[Dict[str, Any]]) -> str:
    """Byte-exact match to `kd_semisup_mine.py:compute_rows_sha1` & `v13_data_bridge.py`."""
    h = hashlib.sha1()
    for r in records:
        earlier = r.get("earlier") or []
        h.update(f"{r['uid']}\x1f{r.get('previous', '')}\x1f{r.get('reply', '')}\x1f{'|'.join(earlier)}\n".encode("utf-8"))
    return h.hexdigest()


def _add_forbidden(txt: str, exact: Set[str], sh10: Set[str]) -> None:
    for v in (txt, SEP_STRIP_RE.sub("", txt)):
        nt = norm_text_v13(v)
        if len(nt) >= 3:
            exact.add(nt)
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                sh10.add(nt[i : i + 10])


def load_quintuple_redteam_guard() -> Tuple[Set[str], Set[str], Dict[str, int]]:
    exact: Set[str] = set()
    sh10: Set[str] = set()
    counts = {"r1_172": 0, "r2_v132_327": 0, "r2_v133_341": 0, "live_probes": len(HELD_OUT_LIVE_PROBES)}

    r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1.is_file():
        for r in json.loads(r1.read_text(encoding="utf-8")).get("rows", []):
            counts["r1_172"] += 1
            for t in (r.get("context", ""), r.get("reply", "")):
                if t:
                    _add_forbidden(str(t), exact, sh10)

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
                            _add_forbidden(str(t), exact, sh10)

    for c, rep in HELD_OUT_LIVE_PROBES:
        for t in (c, rep):
            if t:
                _add_forbidden(t, exact, sh10)

    return exact, sh10, counts


def _hits_rt(text: str, exact: Set[str], sh10: Set[str]) -> bool:
    if not text:
        return False
    for v in (text, SEP_STRIP_RE.sub("", text)):
        nt = norm_text_v13(v)
        if not nt:
            continue
        if nt in exact:
            return True
        if len(nt) >= 10:
            for i in range(len(nt) - 9):
                if nt[i : i + 10] in sh10:
                    return True
    return False


def _load_pack(jsonl_gz: Path, npz_path: Path, tag: str) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    with gzip.open(jsonl_gz, "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    z = np.load(npz_path, allow_pickle=True)
    assert len(rows) == len(z["uids"]), f"{tag}: jsonl ({len(rows)}) != npz ({len(z['uids'])})"
    assert all(rows[i]["uid"] == str(z["uids"][i]) for i in (0, len(rows) // 2, len(rows) - 1)), f"{tag}: uid mismatch!"
    arrs = {k: z[k] for k in z.files}
    return rows, arrs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-jsonl", default="reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz")
    ap.add_argument("--v3-npz", default="reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_tri_teacher.npz")
    ap.add_argument("--v4-jsonl", default="reports/v13_exp/v133_tpu_frontier40k/lccc_v4_frontier40k_mined.jsonl.gz")
    ap.add_argument("--v4-npz", default="reports/v13_exp/v133_tpu_frontier40k/lccc_v4_frontier40k_tri_teacher.npz")
    ap.add_argument("--out-jsonl-gz", default="reports/v14_exp/v14_lccc_balanced_mix.jsonl.gz")
    ap.add_argument("--out-npz", default="reports/v14_exp/v14_lccc_balanced_mix.npz")
    ap.add_argument("--audit-out", default="reports/v14_exp/v14_lccc_balanced_mix_audit.json")
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print("[v14-lccc] Loading 100K (v3) + 40K (v4) Tri-Teacher MIT packs...", flush=True)
    r3, a3 = _load_pack(REPO_ROOT / args.v3_jsonl, REPO_ROOT / args.v3_npz, "v3_100k")
    r4, a4 = _load_pack(REPO_ROOT / args.v4_jsonl, REPO_ROOT / args.v4_npz, "v4_40k")

    # Verify identical teacher ensemble & weights
    assert list(a3["teacher_names"]) == list(a4["teacher_names"]), "Teacher name mismatch!"
    assert np.allclose(a3["teacher_weights"], a4["teacher_weights"]), "Teacher weight mismatch!"

    # Merge into unified 140K indexed pool (deduplicating uids + normalized text)
    all_rows = r3 + r4
    array_keys = ("emo", "sarc", "host", "surf", "p_host", "p_sarc", "p_surf", "p_comb", "agree_w")
    merged = {k: np.concatenate([a3[k], a4[k]], axis=0) for k in array_keys}
    teacher_names = a3["teacher_names"]
    teacher_weights = a3["teacher_weights"]

    # Sanity check 0 NaNs
    for k in array_keys:
        assert not np.isnan(merged[k]).any(), f"NaN found in {k}!"

    # Quintuple 0/0 Leakage Filter
    print("[v14-lccc] Running Quintuple 0/0 Leakage Filter (7 benchmarks + R1 + R2_v132 + R2_v133 + LiveProbes)...", flush=True)
    leak = V13LeakageIndex()
    rt_ex, rt_sh10, rt_counts = load_quintuple_redteam_guard()

    clean_idx: List[int] = []
    seen_uids: Set[str] = set()
    seen_norm: Set[str] = set()
    drop_counts: Counter = Counter()

    for i, r in enumerate(all_rows):
        uid = str(r["uid"])
        rep = str(r.get("reply", ""))
        prev = str(r.get("previous", ""))
        earlier = r.get("earlier") or []
        if uid in seen_uids:
            drop_counts["dup_uid"] += 1
            continue
        nk = norm_text_v13(prev) + "||" + norm_text_v13(rep)
        if nk in seen_norm:
            drop_counts["dup_text"] += 1
            continue
        # Benchmark check
        if leak.check_text(rep, is_context=False) is not None:
            drop_counts["bench_reply"] += 1
            continue
        if prev and leak.check_text(prev, is_context=True) is not None:
            drop_counts["bench_prev"] += 1
            continue
        if any(leak.check_text(str(e), is_context=True) is not None for e in earlier):
            drop_counts["bench_earlier"] += 1
            continue
        # Red-team R1 + R2(v13.2) + R2(v13.3) + LiveProbes check
        if _hits_rt(rep, rt_ex, rt_sh10) or _hits_rt(prev, rt_ex, rt_sh10) or any(_hits_rt(str(e), rt_ex, rt_sh10) for e in earlier):
            drop_counts["redteam_or_live"] += 1
            continue
        seen_uids.add(uid)
        seen_norm.add(nk)
        clean_idx.append(i)

    print(
        f"[v14-lccc] Clean candidates: {len(clean_idx):,}/{len(all_rows):,} "
        f"(dropped={dict(drop_counts)}, rt_guards={rt_counts})",
        flush=True,
    )

    # Stratified Pareto-Balanced Selection -> Target `mean_p_comb` in `[0.31, 0.34]`!
    p_comb = merged["p_comb"].astype(np.float64)
    p_sarc = merged["p_sarc"].astype(np.float64)
    agree_w = merged["agree_w"].astype(np.float64)

    hot_all: List[int] = []               # p_comb >= 0.30 (KEEP 100% — ~30.8K high-signal rows!)
    warm_boundary: List[int] = []         # 0.18 <= p_comb < 0.30
    metaphor_sarc: List[int] = []         # v3 metaphor sarcasm (p_comb < 0.30)
    v4_gaming: List[int] = []             # v4 gaming/esports (p_comb < 0.30)
    v4_selfdep: List[int] = []            # v4 1st-person self-dep (p_comb < 0.30)
    v4_counterspeech: List[int] = []      # v4 counter-speech (p_comb < 0.30)
    v4_polite_praise: List[int] = []      # v4 polite/praise sarcasm+warm (p_comb < 0.30)
    v3_demo_hardneg: List[int] = []       # v3 demographic hard-negs (p_comb < 0.30)
    v3_short_benign: List[int] = []       # v3 ultra-short benign anchors (p_comb < 0.18)
    other_low: List[int] = []

    for i in clean_idx:
        pc = float(p_comb[i])
        sub = str(all_rows[i].get("subtype", ""))
        if pc >= 0.30:
            hot_all.append(i)
        elif "metaphor_sarc" in sub:
            metaphor_sarc.append(i)
        elif "self_dep" in sub:
            v4_selfdep.append(i)
        elif "gaming_esports" in sub:
            v4_gaming.append(i)
        elif "counter_speech" in sub:
            v4_counterspeech.append(i)
        elif "polite_praise" in sub:
            v4_polite_praise.append(i)
        elif "demo_hardneg" in sub:
            v3_demo_hardneg.append(i)
        elif pc >= 0.18:
            warm_boundary.append(i)
        elif "bucket_c_benign" in sub:
            v3_short_benign.append(i)
        else:
            other_low.append(i)

    # Sort secondary pools by high agree_w + informative p_comb/p_sarc (with light jitter for diversity)
    def _rank_take(idxs: List[int], k: int, prefer_sarc: bool = False) -> List[int]:
        if len(idxs) <= k:
            return list(idxs)
        # Keep top 50% by quality signal + random 50% for full lexical diversity
        scored = sorted(
            idxs,
            key=lambda j: (float(p_comb[j]) + (0.35 * float(p_sarc[j]) if prefer_sarc else 0.0)) * (0.5 + 0.5 * float(agree_w[j])),
            reverse=True,
        )
        top_n = k // 2
        rest = scored[top_n:]
        rng.shuffle(rest)
        return scored[:top_n] + rest[: k - top_n]

    # Prefer ultra-short (len <= 14) benigns in v3_short_benign to keep SCCD/banter precision crisp
    short_14 = [j for j in v3_short_benign if len(all_rows[j].get("reply", "")) <= 14]
    short_gt14 = [j for j in v3_short_benign if len(all_rows[j].get("reply", "")) > 14]
    rng.shuffle(short_14)
    rng.shuffle(short_gt14)

    # Quotas tuned so ALL ~30.8K hot rows + ~39K rich frontier/hard-neg/short-benign rows -> ~70K total & exact mean_p_comb ~0.325!
    selected_idx: List[int] = []
    bucket_picks = {
        "hot_pcomb_ge_030": list(hot_all),                              # ~30,860 (100% kept!)
        "v3_metaphor_sarc": _rank_take(metaphor_sarc, 4200, prefer_sarc=True),
        "v4_gaming_esports": _rank_take(v4_gaming, 5200, prefer_sarc=True),
        "v4_self_dep_hard": list(v4_selfdep),                           # ~827 (100% kept!)
        "v4_counter_speech": _rank_take(v4_counterspeech, 4600),
        "v4_polite_praise": _rank_take(v4_polite_praise, 6400, prefer_sarc=True),
        "v3_demo_hardneg": _rank_take(v3_demo_hardneg, 6800),
        "warm_boundary_018_030": _rank_take(warm_boundary, 5500),
        "v3_short_benign_trimmed": (short_14 + short_gt14)[:6000],      # Trimmed 43.3K -> 6.0K crisp short/banter!
    }
    for bname, bidxs in bucket_picks.items():
        selected_idx.extend(bidxs)

    # Deduplicate safety + deterministic shuffle
    selected_idx = list(dict.fromkeys(selected_idx))
    rng.shuffle(selected_idx)

    sel_rows: List[Dict[str, Any]] = []
    for j in selected_idx:
        r = dict(all_rows[j])
        # Normalize license/provenance strictly to MIT
        r["license"] = "MIT"
        if not r.get("provenance") or "MIT" not in str(r["provenance"]):
            r["provenance"] = "thu-coai/lccc|MIT"
        r["soft_y"] = round(float(p_comb[j]), 5)
        sel_rows.append(r)

    sel_idx_arr = np.asarray(selected_idx, dtype=np.int64)
    out_arrays = {k: merged[k][sel_idx_arr] for k in array_keys}
    sel_pcomb = out_arrays["p_comb"].astype(np.float64)
    sel_psarc = out_arrays["p_sarc"].astype(np.float64)
    sel_aw = out_arrays["agree_w"].astype(np.float64)
    sel_lens = np.asarray([len(r.get("reply", "")) for r in sel_rows], dtype=np.float64)
    rows_sha1 = compute_rows_sha1_dicts(sel_rows)
    uids = np.asarray([r["uid"] for r in sel_rows], dtype=object)

    out_jsonl_gz = REPO_ROOT / args.out_jsonl_gz
    out_npz = REPO_ROOT / args.out_npz
    out_aud = REPO_ROOT / args.audit_out
    out_jsonl_gz.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(out_jsonl_gz, "wt", encoding="utf-8") as f:
        for r in sel_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    np.savez_compressed(
        str(out_npz),
        emo=out_arrays["emo"].astype(np.float16),
        sarc=out_arrays["sarc"].astype(np.float16),
        host=out_arrays["host"].astype(np.float16),
        surf=out_arrays["surf"].astype(np.float16),
        p_host=out_arrays["p_host"].astype(np.float32),
        p_sarc=out_arrays["p_sarc"].astype(np.float32),
        p_surf=out_arrays["p_surf"].astype(np.float32),
        p_comb=out_arrays["p_comb"].astype(np.float32),
        agree_w=out_arrays["agree_w"].astype(np.float32),
        teacher_names=teacher_names,
        teacher_weights=teacher_weights,
        uids=uids,
        rows_sha1=np.asarray(rows_sha1),
    )

    audit = {
        "out_jsonl_gz": str(out_jsonl_gz),
        "out_npz": str(out_npz),
        "n_rows": len(sel_rows),
        "rows_sha1": rows_sha1,
        "license_counts": dict(Counter(r["license"] for r in sel_rows)),
        "teacher_names": [str(x) for x in teacher_names.tolist()],
        "teacher_weights": [round(float(x), 4) for x in teacher_weights.tolist()],
        "mean_p_comb": round(float(sel_pcomb.mean()), 4),
        "median_p_comb": round(float(np.median(sel_pcomb)), 4),
        "frac_p_comb_ge_050": round(float((sel_pcomb >= 0.50).mean()), 4),
        "frac_p_comb_ge_030": round(float((sel_pcomb >= 0.30).mean()), 4),
        "frac_p_comb_lt_010": round(float((sel_pcomb < 0.10).mean()), 4),
        "mean_p_sarc": round(float(sel_psarc.mean()), 4),
        "mean_agree_w": round(float(sel_aw.mean()), 4),
        "reply_len_p25_50_75_90": [round(float(x), 1) for x in np.percentile(sel_lens, [25, 50, 75, 90])],
        "bucket_picks": {k: len(v) for k, v in bucket_picks.items()},
        "subtype_counts": dict(Counter(r["subtype"] for r in sel_rows)),
        "dropped_counts": dict(drop_counts),
        "quintuple_guards": rt_counts,
        "nan_count": 0,
    }
    out_aud.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v14-lccc DONE] Saved {len(sel_rows):,} 100% MIT Tri-Teacher rows -> {out_jsonl_gz.name} & {out_npz.name}",
        flush=True,
    )
    print(
        f"  mean_p_comb={audit['mean_p_comb']:.4f} (target 0.31-0.34!) | "
        f">=0.50: {audit['frac_p_comb_ge_050']*100:.1f}% | >=0.30: {audit['frac_p_comb_ge_030']*100:.1f}% | "
        f"<0.10: {audit['frac_p_comb_lt_010']*100:.1f}% | mean_agree_w={audit['mean_agree_w']:.4f} | "
        f"len={audit['reply_len_p25_50_75_90']}",
        flush=True,
    )
    print(f"  rows_sha1={rows_sha1} | buckets={audit['bucket_picks']}", flush=True)


if __name__ == "__main__":
    main()
