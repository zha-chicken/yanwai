#!/usr/bin/env python3
"""Fast single-load rebuild of Track 1 4B-LLM KD caches for base N=120,415 train + MIT LCCC (20K/40K).

Supports BOTH A100/L4 (BF16) and T4 (native FP16 Tensor Cores, ~8.2 GB VRAM, bs=24 length-sorted dynamic pad).
Pass `--single-emb-only` + `--lccc-max-n 20000` on T4 to score our #1 Generational Champion
(`v13_qwen3_emb_4b_causal`) over 120K train + top 20K stratified MIT LCCC in ~28-35 min!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.v13_frontier.data_schema import load_v13_jsonl, save_v13_jsonl
from scripts.v13_frontier.kd_fuse_cache import fuse_teacher_caches
from scripts.v13_frontier.kd_semisup_mine import _apply_domain_platt, compute_rows_sha1
from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor, pack_llm_inputs, pack_llm_rows
from zhtone.data import Row
from zhtone.gemini_train import load_all_corpora


def _load_base_teacher_rows(cold_clean_v2: str, swsr_clean: str, seed: int = 42, toy_hybrid_nc: bool = False):
    base_vocab = None
    for cand in (
        Path("data/minirbt-h288/vocab.txt"),
        Path("data/lert-base/vocab.txt"),
        Path("checkpoints/yanwai-v10-tiny/vocab.txt"),
        Path("data/macbert-base/vocab.txt"),
    ):
        if cand.exists() and cand.stat().st_size >= 1000:
            base_vocab = cand
            break
    corpora = load_all_corpora(
        use_synth_v3=True,
        use_synth_v4=True,
        use_synth_v5=True,
        use_synth_v6=True,
        use_synth_v7=True,
        use_synth_v8=True,
        use_synth_v9=True,
        use_synth_v10=True,
        use_synth_v11=True,
        use_synth_v12=True,
        no_nc_corpora=(not toy_hybrid_nc),
        toy_hybrid_nc=toy_hybrid_nc,
        cold_clean_v2_dir=cold_clean_v2,
        swsr_clean_csv=swsr_clean,
        glyph_aug=False,
        glyph_aug_v12=True,
        vocab_file=base_vocab,
        with_event=True,
        ctx_invariance=True,
        homophone_aug=True,
        social_boost=True,
        phonetic_boost=True,
        seed=seed,
    )
    all_train: list[Row] = []
    for rs in corpora["train"].values():
        all_train.extend(rs)
    clean_map = corpora.get("clean_reply_map") or {}
    teacher_rows: list[Row] = []
    for r in all_train:
        cre = clean_map.get(r.uid)
        if cre is not None:
            teacher_rows.append(
                Row(
                    previous=r.previous,
                    reply=cre,
                    emotion=r.emotion,
                    sarcasm=r.sarcasm,
                    hostility=r.hostility,
                    source=r.source,
                    group=r.group,
                    uid=r.uid,
                    subtype=r.subtype,
                    earlier=r.earlier,
                )
            )
        else:
            teacher_rows.append(r)
    h = hashlib.sha1()
    for r in teacher_rows:
        h.update(
            f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
            f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
        )
    return teacher_rows, h.hexdigest()


def _score_one_llm(
    ckpt_dir: Path,
    base_override: str,
    train_rows: list[Row],
    train_sha1: str,
    lccc_recs,
    lccc_sha1: str,
    cache_dir: Path,
    batch_size: int,
):
    t0 = time.monotonic()
    name = ckpt_dir.name
    train_out = cache_dir / f"{name}_train_{train_sha1[:12]}.npz"
    lccc_out = cache_dir / f"{name}_lccc_{lccc_sha1[:12]}.npz"
    if train_out.exists() and lccc_out.exists():
        print(f"[rebuild_llm_kd] Cache hit for {name}: {train_out.name} & {lccc_out.name}", flush=True)
        return train_out, lccc_out

    print(f"[rebuild_llm_kd] Loading {ckpt_dir} (base={base_override}, bs={batch_size})...", flush=True)
    pred = LLMPragmaticsPredictor(ckpt_dir, device="cuda" if torch.cuda.is_available() else "cpu", base_override=base_override)

    if not train_out.exists():
        t1 = time.monotonic()
        pk_tr = pack_llm_rows(pred.tok, train_rows, max_len=pred.max_length, cldr_emoji=pred.cldr_emoji)
        el, sl, hl, fl = pred.eval_logits_packed(pk_tr, batch_size=batch_size, return_hints=False)
        tmp = train_out.with_suffix(".tmp.npz")
        np.savez(
            str(tmp),
            emo=el.astype(np.float32),
            sarc=sl.astype(np.float32),
            host=hl.astype(np.float32),
            surf=fl.astype(np.float32),
            rows_sha1=np.asarray(train_sha1),
            teacher_name=np.asarray(name),
            clean_view_kd=np.asarray(True),
        )
        os.replace(str(tmp), str(train_out))
        print(
            f"  [{name}] Train KD saved -> {train_out} ({train_out.stat().st_size / (1024 ** 2):.1f} MB, N={len(train_rows)}, sha1={train_sha1[:12]}) in {time.monotonic() - t1:.1f}s",
            flush=True,
        )

    if not lccc_out.exists():
        t2 = time.monotonic()
        replies = [r.reply for r in lccc_recs]
        contexts = [r.previous for r in lccc_recs]
        earlier = [tuple(r.earlier) for r in lccc_recs]
        domains = [r.domain or ("social" if (r.previous or r.earlier) else "standalone") for r in lccc_recs]
        pk_lc = pack_llm_inputs(pred.tok, replies, contexts, earlier, domains=domains, max_len=pred.max_length, cldr_emoji=pred.cldr_emoji)
        el, sl, hl, fl = pred.eval_logits_packed(pk_lc, batch_size=batch_size, return_hints=False)
        p_h, p_s, p_f, p_c = _apply_domain_platt(sl, hl, fl, domains, pred.meta.get("calibration") or {})
        uids = np.asarray([r.uid for r in lccc_recs], dtype=object)
        tmp = lccc_out.with_suffix(".tmp.npz")
        np.savez(
            str(tmp),
            emo=el.astype(np.float32),
            sarc=sl.astype(np.float32),
            host=hl.astype(np.float32),
            surf=fl.astype(np.float32),
            p_host=p_h,
            p_sarc=p_s,
            p_surf=p_f,
            p_comb=p_c,
            agree_w=np.ones((len(lccc_recs),), dtype=np.float32),
            uids=uids,
            rows_sha1=np.asarray(lccc_sha1),
            teacher_name=np.asarray(name),
        )
        os.replace(str(tmp), str(lccc_out))
        print(
            f"  [{name}] LCCC KD saved -> {lccc_out} ({lccc_out.stat().st_size / (1024 ** 2):.1f} MB, N={len(lccc_recs)}, "
            f"mean_p_comb={float(p_c.mean()):.4f}, mean_p_sarc={float(p_s.mean()):.4f}) in {time.monotonic() - t2:.1f}s",
            flush=True,
        )

    del pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[rebuild_llm_kd] Finished {name} total={time.monotonic() - t0:.1f}s", flush=True)
    return train_out, lccc_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-clean-v2", default="cl_v2_in")
    ap.add_argument("--swsr-clean", default="cl_v2_in/SexComment_clean_v2.csv")
    ap.add_argument("--lccc-jsonl", default="reports/v13_exp/semisup_lccc_40k_mined.jsonl")
    ap.add_argument("--lccc-max-n", type=int, default=0, help="Optional cap on stratified LCCC rows (e.g. 20000 for fast T4 FP16)")
    ap.add_argument("--lccc-out-jsonl", default="", help="Optional path to save sliced LCCC JSONL matching --lccc-max-n")
    ap.add_argument("--emb-ckpt", default="checkpoints_v13_exp/v13_qwen3_emb_4b_causal")
    ap.add_argument("--emb-base", default="data/qwen3-emb-4b")
    ap.add_argument("--bi-ckpt", default="checkpoints_v13_exp/v13_qwen3_4b_bi")
    ap.add_argument("--bi-base", default="data/qwen3-4b")
    ap.add_argument("--single-emb-only", action="store_true", help="Score ONLY v13_qwen3_emb_4b_causal (2x faster for T4/L4)")
    ap.add_argument("--toy-hybrid-nc", action="store_true", help="Match train_gemini_v1.py --toy-hybrid-nc exact base row order & rows_sha1")
    ap.add_argument("--cache-dir", default="/tmp/kd_cache_v13")
    ap.add_argument("--lccc-fused-out", default="/tmp/kd_cache_v13/lccc_llm_fused.npz")
    ap.add_argument("--batch-size", type=int, default=0, help="0=auto (24 on T4 16GB, 48 on L4 24GB, 128 on A100 80GB)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bs = args.batch_size
    if bs <= 0:
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            bs = 128 if vram_gb >= 40 else (48 if vram_gb >= 20 else 24)
        else:
            bs = 16

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_rows, train_sha1 = _load_base_teacher_rows(args.cold_clean_v2, args.swsr_clean, seed=args.seed, toy_hybrid_nc=args.toy_hybrid_nc)
    lccc_recs = load_v13_jsonl(Path(args.lccc_jsonl))
    # LCCC mined JSONL was already randomly shuffled across Buckets A/B/C; slicing [:max_n] preserves exact stratification!
    if args.lccc_max_n > 0 and len(lccc_recs) > args.lccc_max_n:
        lccc_recs = lccc_recs[: args.lccc_max_n]
    if args.lccc_out_jsonl:
        save_v13_jsonl(lccc_recs, Path(args.lccc_out_jsonl))
    lccc_sha1 = compute_rows_sha1(lccc_recs)
    print(
        f"[rebuild_llm_kd] Base train N={len(train_rows)} (sha1={train_sha1[:12]}) | "
        f"LCCC N={len(lccc_recs)} (sha1={lccc_sha1[:12]}) | bs={bs} single_emb={args.single_emb_only}",
        flush=True,
    )

    _, emb_lccc = _score_one_llm(Path(args.emb_ckpt), args.emb_base, train_rows, train_sha1, lccc_recs, lccc_sha1, cache_dir, bs)
    out_p = Path(args.lccc_fused_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.single_emb_only:
        import shutil

        shutil.copy2(str(emb_lccc), str(out_p))
        print(f"[rebuild_llm_kd] Single-Emb LCCC ready -> {out_p} ({out_p.stat().st_size / (1024 ** 2):.1f} MB)", flush=True)
    else:
        _, bi_lccc = _score_one_llm(Path(args.bi_ckpt), args.bi_base, train_rows, train_sha1, lccc_recs, lccc_sha1, cache_dir, bs)
        fused, rep = fuse_teacher_caches([emb_lccc, bi_lccc], weights=[0.60, 0.40], mode="logit_zscore")
        tmp_p = out_p.with_suffix(".tmp.npz")
        np.savez(str(tmp_p), **fused)
        os.replace(str(tmp_p), str(out_p))
        print(f"[rebuild_llm_kd] Fused LCCC -> {out_p} ({out_p.stat().st_size / (1024 ** 2):.1f} MB): {json.dumps(rep, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
