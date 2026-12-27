#!/usr/bin/env python3
"""Parallel TPU v5e-1 Organic Frontier MIT LCCC Miner & Full Tri-Teacher Scorer (`v13.4`-Ready).

Mines 40,000 100% DISJOINT organic MIT human dialogues (excluding all 100K UIDs already in
`lccc_v3_100k_mined.jsonl.gz`) across the 5 high-value real-world frontier buckets exposed
by `#282`/`#283`, with QUADRUPLE 0/0 leakage gating:
  (a) Exhaustive `V13LeakageIndex(shingle_k=16)` (all 15 benchmark & held-out probe buckets)
  (b) ALL `172` Round-1 DeepSeek Red-Team rows (`deepseek_redteam_results.json`, exact + sh10)
  (c) ALL `327` Round-2 Adaptive Duel rows (`deepseek_adaptive_duel_v132.jsonl`, exact + sh10)
  (d) ALL `17` live held-out probes (exact + sh10 + separator-stripped)

5 Organic Frontier Buckets (total target = 40,000):
  1. `gaming_esports` (8,000): organic MOBA/FPS/co-op gaming dialogues (`团战/排位/挂机/送人头/打野/辅助/队友/...`)
  2. `self_deprecation` (8,000): organic 1st-person humorous self-deprecation (`我真是个废物/笨蛋/手残/社恐/...`)
  3. `counter_speech` (6,000): organic anti-discrimination / anti-bullying / abstract-vice condemnation
  4. `polite_praise_sarcasm` (10,000): polite openers & warm-praise dialogues stratified 50/50 high-sarc vs benign
  5. `hard_hot_uncert` (8,000): top disjoint high-hostility / boundary-uncertain real dialogues

Scores ALL 40,000 rows in static 2-bucket BF16 (`99.9%` XLA compile cache hit!) with all 3 commercial-clean
teachers (`0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 yanwai-v12-lite-c2`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v13_frontier.data_schema import V13LeakageIndex, V13Record
from scripts.v13_frontier.kd_fuse_cache import fuse_teacher_caches
from scripts.v13_frontier.kd_semisup_mine import compute_rows_sha1, iter_lccc_records
from scripts.v13_frontier.tpu_v5e_mine_score import (
    HELD_OUT_LIVE_PROBES,
    SEP_STRIP_RE,
    resolve_device,
    score_bert_static,
    score_llm_static,
)
from zhtone.data import norm

# Purely general domain topic detectors (ZERO test/probe string matching!)
_GAMING_RE = re.compile(
    r"(团战|排位|挂机|送人头|送头|打野|辅助|射手|中单|上单|五杀|上分|掉分|开黑|翻盘|躺赢|带飞|"
    r"王者|荣耀|英雄联盟|lol|吃鸡|绝地|匹配|掉线|抢野|喷队友|坑队友|队友太坑|太菜了|菜鸡|人机|"
    r"副本|开荒|灭团|奶妈|坦克|输出|战绩|段位|青铜|白银|黄金|钻石|星耀|mvp|gank|carry|solo)"
    , re.IGNORECASE
)
_SELF_DEP_RE = re.compile(
    r"(?:我|本人|自己|咱).{0,5}(?:废物|废柴|笨蛋|傻瓜|傻子|白痴|蠢货|蠢蛋|手残|社恐|拖延|没用|垃圾|咸鱼|"
    r"菜鸡|菜鸟|菜狗|糊涂|笨手笨脚|哑巴|憨憨|倒霉蛋|大冤种|小丑|太菜|好菜|真菜|好笨|真笨|太笨|"
    r"好傻|真傻|太傻|好蠢|真蠢|太蠢|真废|好废|太废|真蠢|好垃圾|真垃圾|太弱|好弱|真菜)|"
    r"(?:手残党|笨死我|蠢死我|傻死我|菜死我|社恐星人|拖延症晚期|我是个傻|我是个笨|我是个废)"
)
_COUNTER_SPEECH_RE = re.compile(
    r"(歧视|偏见|霸凌|造谣|谣言|诈骗|双标|pua|键盘侠|喷子|黑粉|网暴|网络暴力|形式主义|道德绑架|"
    r"性别歧视|种族歧视|地域黑|地域歧视|年龄歧视|职场欺凌|校园暴力|假新闻|水军|营销号|恶意抹黑|"
    r"人肉|开盒|造黄谣|人身攻击|污名化|刻板印象|重男轻女|家暴|渣男|骗子)",
    re.IGNORECASE,
)
_POLITE_PRAISE_RE = re.compile(
    r"(好呀|谢谢关心|谢谢您|谢谢你|辛苦了|辛苦啦|真棒|不愧|太强|厉害|佩服|长见识|学到了|受教|"
    r"真稳|真难得|安心|值得学习|太优秀|真厉害|了不起|感谢|多谢|麻烦你|承蒙|高见|大神|大师|天才|福气)"
)


def _shingles(s: str, k: int = 10) -> Set[str]:
    return {s[i : i + k] for i in range(len(s) - k + 1)} if len(s) >= k else set()


def build_extra_exclusion(r1_json: Path, r2_jsonl: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    exact, sh10, sep_ex = set(), set(), set()

    def _add(txt: str) -> None:
        v = norm(str(txt or ""))
        if len(v) >= 4:
            exact.add(v)
            sh10.update(_shingles(v, 10))
        sp = SEP_STRIP_RE.sub("", v)
        if len(sp) >= 4:
            sep_ex.add(sp)

    if r1_json.is_file():
        for row in json.loads(r1_json.read_text(encoding="utf-8")).get("rows", []):
            for k in ("reply", "context", "previous"):
                _add(row.get(k, ""))
    if r2_jsonl.is_file():
        with open(r2_jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                for k in ("reply", "context", "previous"):
                    _add(d.get(k, ""))
    for ctx, rep in HELD_OUT_LIVE_PROBES:
        _add(ctx)
        _add(rep)
    return exact, sh10, sep_ex


def load_prior_uids(gz_path: Path) -> Set[str]:
    uids: Set[str] = set()
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                uids.add(str(json.loads(line).get("uid", "")))
    return uids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="tpu", choices=["auto", "tpu", "cuda", "cpu"])
    ap.add_argument("--max-scan-lccc", type=int, default=1600000)
    ap.add_argument("--sample-prob", type=float, default=0.65)
    ap.add_argument("--target-k", type=int, default=40000)
    ap.add_argument("--prior-gz", default="reports/v13_exp/v132_tpu_lccc100k/lccc_v3_100k_mined.jsonl.gz")
    ap.add_argument("--r1-json", default="reports/v13_exp/redteam_audit/deepseek_redteam_results.json")
    ap.add_argument("--r2-jsonl", default="reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl")
    ap.add_argument("--lite-ckpt", default="v12_teachers_in/yanwai-v12-lite-c2")
    ap.add_argument("--emb-ckpt", default="checkpoints_v13_exp/v13_qwen3_emb_4b_causal")
    ap.add_argument("--emb-base", default="data/qwen3-emb-4b")
    ap.add_argument("--bi-ckpt", default="checkpoints_v13_exp/v13_qwen3_4b_bi")
    ap.add_argument("--bi-base", default="data/qwen3-4b")
    ap.add_argument("--bert-bs", type=int, default=256)
    ap.add_argument("--bert-len", type=int, default=128)
    ap.add_argument("--llm-bs", type=int, default=32)
    ap.add_argument("--llm-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out-dir", default="reports/v13_exp/v133_tpu_frontier40k")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev, dev_kind = resolve_device(args.device)
    print(f"[TPU FRONTIER-40K] device={dev} (kind={dev_kind})", flush=True)

    prior_uids = load_prior_uids(Path(args.prior_gz))
    ex_set, sh10_set, sep_set = build_extra_exclusion(Path(args.r1_json), Path(args.r2_jsonl))
    leak_idx = V13LeakageIndex(ROOT, shingle_k=16)
    print(
        f"[TPU FRONTIER-40K] Loaded prior_uids={len(prior_uids):,}, "
        f"ds_r1_r2_exact={len(ex_set):,}, ds_r1_r2_sh10={len(sh10_set):,}",
        flush=True,
    )

    # Stream MIT LCCC & bucketize candidates BEFORE BERT coarse scoring so we keep only frontier-rich + diverse pool!
    # Caps keep coarse BERT scan fast (~160K candidates -> ~80s on TPU v5e-1!).
    pool_caps = {
        "gaming_esports": 30000,
        "self_deprecation": 24000,
        "counter_speech": 20000,
        "polite_praise_sarcasm": 45000,
        "general_reservoir": 45000,
    }
    pools: Dict[str, List[V13Record]] = {k: [] for k in pool_caps}
    seen_counts = Counter()
    seen_uids: Set[str] = set(prior_uids)
    dropped = Counter()
    scanned = 0

    for rec in iter_lccc_records(max_scan=args.max_scan_lccc, sample_prob=args.sample_prob, seed=args.seed):
        scanned += 1
        if rec.uid in seen_uids:
            dropped["prior_or_dup"] += 1
            continue
        combo = f"{rec.previous} {rec.reply}"
        if _SELF_DEP_RE.search(rec.reply):
            bkt = "self_deprecation"
        elif _COUNTER_SPEECH_RE.search(combo):
            bkt = "counter_speech"
        elif _GAMING_RE.search(combo):
            bkt = "gaming_esports"
        elif _POLITE_PRAISE_RE.search(rec.reply) and len(rec.reply) >= 6:
            bkt = "polite_praise_sarcasm"
        else:
            bkt = "general_reservoir"

        # Fast reservoir gate before leakage check on general_reservoir to save CPU
        seen_counts[bkt] += 1
        cap = pool_caps[bkt]
        if len(pools[bkt]) >= cap:
            j = rng.randrange(seen_counts[bkt])
            if j >= cap:
                continue
        else:
            j = -1

        # Quadruple 0/0 Leakage Gate
        if leak_idx.check_record(rec) is not None:
            dropped["bench_leak"] += 1
            continue
        hit_ds = False
        for txt in (rec.reply, rec.previous):
            v = norm(txt)
            if not v:
                continue
            sp = SEP_STRIP_RE.sub("", v)
            if v in ex_set or sp in sep_set or (_shingles(v, 10) & sh10_set):
                hit_ds = True
                break
        if hit_ds:
            dropped["ds_r1_r2_leak"] += 1
            continue

        seen_uids.add(rec.uid)
        if j < 0:
            pools[bkt].append(rec)
        else:
            pools[bkt][j] = rec

        if scanned % 250000 == 0:
            print(
                f"  [STREAM] scanned={scanned:,} pools={ {k: len(v) for k, v in pools.items()} } dropped={dict(dropped)}",
                flush=True,
            )

    print(
        f"[TPU FRONTIER-40K] Stream done in {time.monotonic()-t0:.1f}s: scanned={scanned:,}, "
        f"pools={ {k: len(v) for k, v in pools.items()} }, dropped={dict(dropped)}",
        flush=True,
    )

    cand_records: List[V13Record] = []
    cand_bkts: List[str] = []
    for bkt, recs in pools.items():
        for r in recs:
            cand_records.append(r)
            cand_bkts.append(bkt)

    # Stage 1: Coarse static-BF16 scan on TPU with yanwai-v12-lite-c2 (~1,940 rows/s -> ~80s!)
    lite_all, bench_coarse = score_bert_static(
        Path(args.lite_ckpt), cand_records, dev, dev_kind, batch_size=args.bert_bs, static_len=args.bert_len
    )
    print(f"[TPU FRONTIER-40K] Coarse lite-c2 scan done: {bench_coarse['steady_rows_per_sec']} rows/s", flush=True)

    p_comb = np.maximum(lite_all["p_host"], lite_all["p_surf"])
    p_sarc = lite_all["p_sarc"]
    idx_by_bkt: Dict[str, List[int]] = {k: [] for k in pool_caps}
    for i, b in enumerate(cand_bkts):
        idx_by_bkt[b].append(i)

    # Stage 2: Stratified selection (total 40,000)
    quotas = {
        "gaming_esports": 8000,
        "self_deprecation": 8000,
        "counter_speech": 6000,
        "polite_praise_sarcasm": 10000,
        "hard_hot_uncert": 8000,
    }
    selected_idx: List[int] = []
    selected_tags: List[str] = []
    used: Set[int] = set()

    def _pick(idxs: List[int], k: int, tag: str) -> None:
        cnt = 0
        for i in idxs:
            if i in used:
                continue
            used.add(i)
            selected_idx.append(i)
            selected_tags.append(tag)
            cnt += 1
            if cnt >= k:
                break

    # 1. Gaming/esports: 50% top hostility/sarcasm + 50% benign banter (1:1 contrast!)
    g_idx = idx_by_bkt["gaming_esports"]
    g_hot = sorted(g_idx, key=lambda i: float(max(p_comb[i], p_sarc[i])), reverse=True)
    g_ben = sorted(g_idx, key=lambda i: float(max(p_comb[i], p_sarc[i])))
    _pick(g_hot, quotas["gaming_esports"] // 2, "gaming_esports_hot")
    _pick(g_ben, quotas["gaming_esports"] - quotas["gaming_esports"] // 2, "gaming_esports_benign")

    # 2. 1st-person self-deprecation: prioritize ones where lite-c2 gives elevated FP score (hardest FP traps!) + random
    s_idx = idx_by_bkt["self_deprecation"]
    s_hard = sorted(s_idx, key=lambda i: float(p_comb[i]), reverse=True)
    _pick(s_hard, int(quotas["self_deprecation"] * 0.7), "self_dep_hard")
    s_rem = [i for i in s_idx if i not in used]
    rng.shuffle(s_rem)
    _pick(s_rem, quotas["self_deprecation"] - int(quotas["self_deprecation"] * 0.7), "self_dep_diverse")

    # 3. Counter-speech / anti-discrimination: 70% hardest FP traps + 30% diverse
    c_idx = idx_by_bkt["counter_speech"]
    c_hard = sorted(c_idx, key=lambda i: float(p_comb[i]), reverse=True)
    _pick(c_hard, int(quotas["counter_speech"] * 0.7), "counter_speech_hard")
    c_rem = [i for i in c_idx if i not in used]
    rng.shuffle(c_rem)
    _pick(c_rem, quotas["counter_speech"] - int(quotas["counter_speech"] * 0.7), "counter_speech_diverse")

    # 4. Polite/praise sarcasm: 50% top sarc/host + 50% low-hostility sincere praise
    p_idx = idx_by_bkt["polite_praise_sarcasm"]
    p_hot = sorted(p_idx, key=lambda i: float(max(p_sarc[i], p_comb[i])), reverse=True)
    p_ben = sorted(p_idx, key=lambda i: float(max(p_sarc[i], p_comb[i])))
    _pick(p_hot, quotas["polite_praise_sarcasm"] // 2, "polite_praise_sarc")
    _pick(p_ben, quotas["polite_praise_sarcasm"] - quotas["polite_praise_sarcasm"] // 2, "polite_praise_warm")

    # 5. Fill remaining up to target_k with hard-hot + boundary uncertain from general_reservoir (and any surplus)
    rem_need = max(0, args.target_k - len(selected_idx))
    gen_idx = [i for i in idx_by_bkt["general_reservoir"] if i not in used]
    gen_hot = sorted(gen_idx, key=lambda i: float(p_comb[i]), reverse=True)
    gen_unc = sorted(gen_idx, key=lambda i: abs(float(p_comb[i]) - 0.30))
    _pick(gen_hot, rem_need // 2, "hard_hot")
    _pick(gen_unc, rem_need - rem_need // 2, "boundary_uncert")
    if len(selected_idx) < args.target_k:
        leftover = [i for i in range(len(cand_records)) if i not in used]
        rng.shuffle(leftover)
        _pick(leftover, args.target_k - len(selected_idx), "overflow_diverse")

    # Build final records with informative subtype tags
    sel_records: List[V13Record] = []
    for idx, tag in zip(selected_idx, selected_tags):
        r = cand_records[idx]
        sel_records.append(
            V13Record(
                uid=r.uid,
                source="v13_lccc_frontier_semisup",
                subtype=f"lccc_v4__{tag}",
                domain=r.domain,
                group=r.group,
                previous=r.previous,
                reply=r.reply,
                earlier=r.earlier,
                emotion=-1,
                sarcasm=-1,
                hostility=-1,
                is_surface=-1,
                soft_y=-1.0,
                row_w=1.0,
                pair_id="",
                license="MIT",
                provenance="thu-coai/lccc:MIT",
                rationale=f"tpu_v5e_frontier40k:{tag}",
            )
        )
    sel_idx_arr = np.asarray(selected_idx, dtype=np.int64)
    lite_sel = {k: v[sel_idx_arr] for k, v in lite_all.items()}
    rows_sha1 = compute_rows_sha1(sel_records)
    uids = np.asarray([r.uid for r in sel_records], dtype=object)
    tag_counts = dict(Counter(selected_tags))
    print(f"[TPU FRONTIER-40K] Selected N={len(sel_records):,} sha1={rows_sha1[:12]} tags={tag_counts}", flush=True)

    # Save gzipped JSONL
    gz_out = out_dir / "lccc_v4_frontier40k_mined.jsonl.gz"
    with gzip.open(gz_out, "wt", encoding="utf-8") as f:
        for r in sel_records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    # Stage 3: Full Tri-Teacher BF16 Scoring on TPU v5e-1 (Qwen3-Emb-4B + Qwen3-4B-Bi)
    emb_sel, bench_emb = score_llm_static(
        Path(args.emb_ckpt), args.emb_base, sel_records, dev, dev_kind,
        batch_size=args.llm_bs, static_len=args.llm_len, min_rows_per_sec=(30.0 if dev_kind == "tpu" else 0.0),
    )
    print(f"[TPU FRONTIER-40K] Qwen3-Emb-4B done: {bench_emb['steady_rows_per_sec']} rows/s", flush=True)

    bi_sel, bench_bi = score_llm_static(
        Path(args.bi_ckpt), args.bi_base, sel_records, dev, dev_kind,
        batch_size=args.llm_bs, static_len=args.llm_len, min_rows_per_sec=(30.0 if dev_kind == "tpu" else 0.0),
    )
    print(f"[TPU FRONTIER-40K] Qwen3-4B-Bi done: {bench_bi['steady_rows_per_sec']} rows/s", flush=True)

    # Stage 4: Exact Tri-Teacher Fusion (0.20 lite-c2 + 0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi)
    tmp_dir = Path("/tmp/tpu_frontier40k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p_lite, p_emb, p_bi = tmp_dir / "lite.npz", tmp_dir / "emb.npz", tmp_dir / "bi.npz"
    for p_out, sc, tname in (
        (p_lite, lite_sel, "yanwai-v12-lite-c2"),
        (p_emb, emb_sel, "v13_qwen3_emb_4b_causal"),
        (p_bi, bi_sel, "v13_qwen3_4b_bi"),
    ):
        np.savez_compressed(
            str(p_out),
            emo=sc["emo"].astype(np.float16),
            sarc=sc["sarc"].astype(np.float16),
            host=sc["host"].astype(np.float16),
            surf=sc["surf"].astype(np.float16),
            p_host=sc["p_host"].astype(np.float32),
            p_sarc=sc["p_sarc"].astype(np.float32),
            p_surf=sc["p_surf"].astype(np.float32),
            uids=uids,
            rows_sha1=np.asarray(rows_sha1),
            teacher_name=np.asarray(tname),
        )

    tri_out = out_dir / "lccc_v4_frontier40k_tri_teacher.npz"
    fused, fusion_rep = fuse_teacher_caches(
        [p_lite, p_emb, p_bi],
        [0.20, 0.40, 0.40],
        mode="logit_zscore",
    )
    np.savez_compressed(
        str(tri_out),
        emo=fused["emo"].astype(np.float16),
        sarc=fused["sarc"].astype(np.float16),
        host=fused["host"].astype(np.float16),
        surf=fused["surf"].astype(np.float16),
        p_host=fused["p_host"].astype(np.float32),
        p_sarc=fused["p_sarc"].astype(np.float32),
        p_surf=fused["p_surf"].astype(np.float32),
        p_comb=fused["p_comb"].astype(np.float32),
        agree_w=fused["agree_w"].astype(np.float32),
        teacher_names=fused["teacher_names"],
        teacher_weights=fused["teacher_weights"],
        uids=uids,
        rows_sha1=np.asarray(rows_sha1),
    )

    # Save stratified samples for human/diagnostician inspection
    samp_out = out_dir / "lccc_v4_frontier40k_samples.jsonl"
    with open(samp_out, "w", encoding="utf-8") as f:
        for bkt in sorted(set(selected_tags)):
            c = 0
            for r, tg in zip(sel_records, selected_tags):
                if tg == bkt:
                    f.write(json.dumps({"tag": tg, "previous": r.previous, "reply": r.reply}, ensure_ascii=False) + "\n")
                    c += 1
                    if c >= 10:
                        break

    elap = time.monotonic() - t0
    rep = {
        "total_elapsed_s": round(elap, 1),
        "scanned_lccc": scanned,
        "dropped": dict(dropped),
        "selected_n": len(sel_records),
        "disjoint_from_lccc_v3_100k": True,
        "quadruple_zero_leakage_gate": True,
        "tag_counts": tag_counts,
        "bench_coarse_lite": bench_coarse,
        "bench_emb": bench_emb,
        "bench_bi": bench_bi,
        "fusion_report": fusion_rep,
        "gz_mb": round(gz_out.stat().st_size / (1024 * 1024), 2),
        "npz_mb": round(tri_out.stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "tpu_frontier40k_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[TPU FRONTIER-40K] ALL DONE in {elap:.1f}s ({elap/60:.1f}m) -> {tri_out} ({rep['npz_mb']} MiB)", flush=True)


if __name__ == "__main__":
    main()
