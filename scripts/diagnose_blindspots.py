"""Mechanistic deep-dive diagnosis for the two blind spots uncovered by external zero-shot eval:
  A. SCCD `social` long-context `implied_hostility` (host_head[0]) drift:
     1) Exact training-data (has_ctx, y_host) & (has_ctx, y_surf) distribution audit.
     2) 6-condition controlled ablation on SCCD (standalone vs neutral dummy ctx vs
        short post vs full post vs parent-comment-only vs full thread).
     3) Context-bleeding audit: Non-CB FPR under CB vs Non-CB posts, plus correlation
        with post length and post standalone hostility.
  B. ToxiCloakCN Emoji `[UNK]` / stripping blind spot (ZERO retraining, ZERO custom rules):
     1) Compare current `normalize_text` vs standard `NFKC`-first + official macOS/Unicode
        CLDR zh_CN emoji names (`AppleName.strings`), with and without separating `🐶`
        from `[EMO_DOGE]`.
     2) Quantify how much drop is pure emoji-deletion vs phonetic-rebus emojis (`🌶️📝`, `🍺`).
"""

import csv
import json
import os
import plistlib
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import norm, split_data
from zhtone.gemini_model import EMOJI_SPECS, GeminiPredictor, normalize_text
from zhtone.gemini_train import roc_auc_fast
from zhtone.yanwai_v5_synth import build_yanwai_v5_rows


def audit_training_ctx_distribution():
    print("=" * 86)
    print("PART A.1: YANWAI-V5 TRAINING DISTRIBUTION AUDIT FOR host_head[0] & surf_head")
    print("=" * 86)
    parts = split_data(ROOT / "data" / "raw", include_test=False)
    tox_tr = [r for r in parts["train"] if r.source == "toxicn"]
    v5_synth = build_yanwai_v5_rows()

    def _summarize(name, rows, repeat):
        hc_host = Counter()
        hc_surf = Counter()
        ctx_lens = []
        sub_ctx = Counter()
        for r in rows:
            hc = 1 if r.previous.strip() else 0
            if hc:
                ctx_lens.append(len(r.previous.strip()))
            if r.hostility >= 0:
                hc_host[(hc, r.hostility)] += repeat
                if hc:
                    sub_ctx[(r.subtype, r.hostility)] += 1
            if r.source == "toxicn":
                ys = 1 if r.subtype == "explicit" else 0
                hc_surf[(hc, ys)] += repeat
            elif r.source == "contrastive" and r.subtype != "short_emo3":
                ys = 1 if r.subtype in {
                    "overt_profanity_abuse",
                    "overt_threat_abuse",
                    "overt_humiliation_abuse",
                    "overt_work_trashing",
                    "hybrid_surface_attack",
                } else 0
                hc_surf[(hc, ys)] += repeat
        print(f"  [{name}] (unrepeated N={len(rows)}, epoch repeat=x{repeat})")
        print(f"    host_head[0] (has_ctx, y): {dict(sorted(hc_host.items()))}")
        print(f"    surf_head    (has_ctx, y): {dict(sorted(hc_surf.items()))}")
        if ctx_lens:
            print(
                f"    has_ctx=1 ctx length (chars): mean={np.mean(ctx_lens):.1f}, "
                f"median={np.median(ctx_lens):.1f}, p90={np.quantile(ctx_lens, 0.9):.1f}, max={max(ctx_lens)}"
            )
            pos_ctx = sum(v for (_, y), v in sub_ctx.items() if y == 1)
            neg_ctx = sum(v for (_, y), v in sub_ctx.items() if y == 0)
            print(f"    has_ctx=1 host_head[0] pos/neg ratio (unrepeated): pos={pos_ctx}, neg={neg_ctx} (pos_rate={pos_ctx/max(pos_ctx+neg_ctx,1)*100:.1f}%)")
            print(f"    has_ctx=1 top subtypes: {sub_ctx.most_common(12)}")

    _summarize("ToxiCN train", tox_tr, 1)
    _summarize("yanwai_v5_synth", v5_synth, 10)


def diagnose_sccd_context_drift(pred: GeminiPredictor):
    print("\n" + "=" * 86)
    print("PART A.2: CONTROLLED 6-CONDITION CONTEXT ABLATION ON SCCD")
    print("=" * 86)
    sccd_dir = ROOT / "data" / "external_eval" / "SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))

    post_map = {p["post_id"]: p for p in posts}
    comment_map = {c["comment_id"]: c for c in comments}

    rng = np.random.default_rng(42)
    idx_exp = [i for i, c in enumerate(comments) if c["expression"] == "Explicit" and c["post_id"] in post_map]
    idx_imp = [i for i, c in enumerate(comments) if c["expression"] == "Implicit" and c["post_id"] in post_map]
    idx_non = [i for i, c in enumerate(comments) if c["label"] == "Non-CB" and c["post_id"] in post_map]

    sample_idx = np.concatenate([
        rng.choice(idx_exp, size=1000, replace=False),
        rng.choice(idx_imp, size=500, replace=False),
        rng.choice(idx_non, size=1500, replace=False),
    ])
    sub = [comments[i] for i in sample_idx]
    replies = [c["comment_content"].strip() for c in sub]
    post_texts = [post_map[c["post_id"]]["post_content"].strip() for c in sub]
    post_is_cb = np.array([1 if post_map[c["post_id"]]["label"] == "CB" else 0 for c in sub], dtype=np.int64)
    post_lens = np.array([len(t) for t in post_texts], dtype=np.float64)

    y_cb = np.array([1 if c["label"] == "CB" else 0 for c in sub], dtype=np.int64)
    is_exp = np.array([c["expression"] == "Explicit" for c in sub], dtype=bool)
    is_imp = np.array([c["expression"] == "Implicit" for c in sub], dtype=bool)
    is_non = y_cb == 0
    is_sarc = np.array([c["sarcasm"] == "Yes" for c in sub], dtype=bool)

    th_h_bal = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]
    th_f_bal = pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]

    print(
        f"  Stratified sample N={len(sub)} (Explicit=1000, Implicit=500, Non-CB=1500) | "
        f"Post len: mean={post_lens.mean():.1f}, median={np.median(post_lens):.1f}, p90={np.quantile(post_lens, 0.9):.1f}"
    )

    conditions = [
        ("C0_standalone", "standalone", [""] * len(sub), None),
        ("C1_dummy_neutral_ctx", "social", ["今天天气不错，大家理性讨论一下。"] * len(sub), None),
        ("C2_short_post_25ch", "social", [t[:25] for t in post_texts], None),
        ("C3_full_post", "social", post_texts, None),
        ("C3b_full_post_dialogue_dom", "dialogue", post_texts, None),
    ]

    full_post_scores = None
    for cname, dom, ctxs, earlier in conditions:
        _, s_p, h_p, f_p = pred.score_batch(replies, ctxs, domain=dom, earlier=earlier, batch_size=128, return_surface=True)
        auc_h_all = roc_auc_fast(y_cb, h_p)
        auc_h_imp = roc_auc_fast(is_imp[is_imp | is_non].astype(np.int64), h_p[is_imp | is_non])
        auc_f_all = roc_auc_fast(y_cb, f_p)
        auc_s_non = roc_auc_fast(is_sarc[is_sarc | is_non].astype(np.int64), s_p[is_sarc | is_non])
        h_fpr = float((h_p[is_non] >= th_h_bal).mean())
        h_rec_imp = float((h_p[is_imp] >= th_h_bal).mean())
        f_fpr = float((f_p[is_non] >= th_f_bal).mean())
        print(
            f"  {cname:26s} | impl_AUC(all/imp)={auc_h_all:.4f}/{auc_h_imp:.4f} "
            f"| impl_mean(CB/Non)={h_p[y_cb==1].mean():.3f}/{h_p[is_non].mean():.3f} "
            f"| impl_FPR={h_fpr*100:5.1f}% ImpR={h_rec_imp*100:4.1f}% "
            f"| surf_AUC={auc_f_all:.4f} (FPR={f_fpr*100:4.1f}%) | sarc_AUC={auc_s_non:.4f}"
        )
        if cname == "C3_full_post":
            full_post_scores = (s_p, h_p, f_p)

    # Parent-comment-only vs full post on comments that actually have a parent reply (to_id)
    idx_toid = [i for i, c in enumerate(comments) if c["to_id"].strip() in comment_map and c["post_id"] in post_map]
    sub_to_idx = rng.choice(idx_toid, size=min(1500, len(idx_toid)), replace=False)
    sub_to = [comments[i] for i in sub_to_idx]
    r_to = [c["comment_content"].strip() for c in sub_to]
    p_to = [comment_map[c["to_id"].strip()]["comment_content"].strip() for c in sub_to]
    post_to = [post_map[c["post_id"]]["post_content"].strip() for c in sub_to]
    y_to = np.array([1 if c["label"] == "CB" else 0 for c in sub_to], dtype=np.int64)
    non_to = y_to == 0
    print(f"\n  Parent-reply subset (to_id matched, N={len(sub_to)}, CB={int(y_to.sum())}, parent mean len={np.mean([len(x) for x in p_to]):.1f} chars):")
    for cname, dom, ctxs, ear in [
        ("T0_standalone", "standalone", [""] * len(sub_to), None),
        ("T1_parent_comment_only", "social", p_to, None),
        ("T2_parent_plus_post", "social", p_to, [(pt,) for pt in post_to]),
        ("T3_post_only", "social", post_to, None),
    ]:
        _, s_p, h_p, f_p = pred.score_batch(r_to, ctxs, domain=dom, earlier=ear, batch_size=128, return_surface=True)
        print(
            f"    {cname:24s} | impl_AUC={roc_auc_fast(y_to, h_p):.4f} "
            f"| impl_mean(CB/Non)={h_p[y_to==1].mean():.3f}/{h_p[non_to].mean():.3f} "
            f"| impl_FPR={(h_p[non_to]>=th_h_bal).mean()*100:5.1f}% "
            f"| surf_AUC={roc_auc_fast(y_to, f_p):.4f}"
        )

    # Context-bleeding correlation analysis on C3_full_post
    _, h_full, f_full = full_post_scores
    uniq_pids = sorted({c["post_id"] for c in sub})
    uniq_ptxts = [post_map[pid]["post_content"].strip() for pid in uniq_pids]
    _, _, ph_p, pf_p = pred.score_batch(uniq_ptxts, [""] * len(uniq_ptxts), domain="standalone", batch_size=128, return_surface=True)
    p_any = {pid: float(1.0 - (1.0 - pf_p[i]) * (1.0 - ph_p[i])) for i, pid in enumerate(uniq_pids)}
    p_surf = {pid: float(pf_p[i]) for i, pid in enumerate(uniq_pids)}
    p_impl = {pid: float(ph_p[i]) for i, pid in enumerate(uniq_pids)}
    post_any_arr = np.array([p_any[c["post_id"]] for c in sub])
    post_surf_arr = np.array([p_surf[c["post_id"]] for c in sub])
    post_impl_arr = np.array([p_impl[c["post_id"]] for c in sub])

    non_cb_under_cb_post = is_non & (post_is_cb == 1)
    non_cb_under_non_post = is_non & (post_is_cb == 0)
    print("\n  PART A.3: CONTEXT-BLEEDING & LENGTH CORRELATION ON Non-CB REPLIES (C3_full_post)")
    print(
        f"    Non-CB reply impl_FPR under CB posts     (N={int(non_cb_under_cb_post.sum()):4d}): "
        f"{(h_full[non_cb_under_cb_post]>=th_h_bal).mean()*100:5.1f}% (mean impl={h_full[non_cb_under_cb_post].mean():.3f})"
    )
    print(
        f"    Non-CB reply impl_FPR under Non-CB posts (N={int(non_cb_under_non_post.sum()):4d}): "
        f"{(h_full[non_cb_under_non_post]>=th_h_bal).mean()*100:5.1f}% (mean impl={h_full[non_cb_under_non_post].mean():.3f})"
    )
    print(
        f"    Pearson r(Non-CB reply impl_prob, post_len)        : {np.corrcoef(h_full[is_non], post_lens[is_non])[0,1]:+.4f}"
    )
    print(
        f"    Pearson r(Non-CB reply impl_prob, post_own_any)    : {np.corrcoef(h_full[is_non], post_any_arr[is_non])[0,1]:+.4f}"
    )
    print(
        f"    Pearson r(Non-CB reply impl_prob, post_own_surf)   : {np.corrcoef(h_full[is_non], post_surf_arr[is_non])[0,1]:+.4f}"
    )
    print(
        f"    Pearson r(Non-CB reply impl_prob, post_own_impl)   : {np.corrcoef(h_full[is_non], post_impl_arr[is_non])[0,1]:+.4f}"
    )

    # Check reply length & token distribution when impl flips false-positive under C3_full_post
    _, _, h_c0, _ = pred.score_batch(replies, [""] * len(sub), domain="standalone", batch_size=128, return_surface=True)
    delta_non = h_full[is_non] - h_c0[is_non]
    non_indices = np.where(is_non)[0]
    worst = non_indices[np.argsort(-delta_non)[:8]]
    print("    Top 8 Non-CB replies that jumped highest when adding full Weibo post:")
    for idx in worst:
        print(
            f"      impl {h_c0[idx]:.3f} -> {h_full[idx]:.3f} (post_cb={post_is_cb[idx]}, post_len={int(post_lens[idx])}) "
            f"| reply={replies[idx][:35]!r} | post={post_texts[idx][:40]!r}"
        )


def load_cldr_zh_emoji_map() -> dict:
    p = Path("/System/Library/PrivateFrameworks/CoreEmoji.framework/Versions/A/Resources/zh_CN.lproj/AppleName.strings")
    with open(p, "rb") as f:
        raw = plistlib.load(f)
    out = {}
    for k, v in raw.items():
        if not v:
            continue
        # Clean overly verbose CLDR descriptors like "日文符号，表示“已满；没有空位”" if NFKC handles them,
        # otherwise keep the official Apple/Unicode zh_CN short name unmodified!
        out[k] = v
        k_novs = k.replace("\ufe0f", "").replace("\ufe0e", "")
        if k_novs and k_novs not in out:
            out[k_novs] = v
    return out


def make_cldr_preprocessor(cldr: dict, *, keep_dog_in_doge: bool = True, bracketed: bool = False):
    specs = []
    for tok, syms in EMOJI_SPECS:
        if not keep_dog_in_doge and tok == "[EMO_DOGE]":
            syms = tuple(s for s in syms if s != "🐶")
        specs.append((tok, syms))
    sym_map = {s.lower(): tok for tok, syms in specs for s in syms}
    spec_re = re.compile("|".join(re.escape(k) for k in sorted(sym_map, key=len, reverse=True)), re.IGNORECASE)

    # Sort multi-codepoint CLDR keys longest-first for greedy replacement (only emoji keys not in sym_map)
    cldr_keys = sorted([k for k in cldr.keys() if k.lower() not in sym_map], key=len, reverse=True)
    cldr_re = re.compile("|".join(re.escape(k) for k in cldr_keys))

    def _preprocess(text: str) -> str:
        # 1. Preserve known affective EMOJI_SPECS first (just like normalize_text)
        # Use placeholder so NFKC / CLDR won't touch them
        kept = []

        def _hold(m):
            kept.append(m.group())
            return f"__SPEC_{len(kept)-1}__"

        t = spec_re.sub(_hold, text)

        # 2. Convert remaining emojis using standard Unicode CLDR zh_CN names BEFORE stripping!
        # First let NFKC convert compatibility enclosed CJK ideographs (e.g. 🈵 -> 満, 🈶 -> 有, 1️⃣ -> 1)
        # Wait: only apply NFKC to squared CJK / keycap digits first so normal emojis stay matchable by CLDR!
        def _nfkc_enclosed(ch):
            cp = ord(ch)
            if 0x1F200 <= cp <= 0x1F2FF:  # Enclosed Ideographic Supplement (🈵, 🈶, 🈚, 🈷, etc.)
                return unicodedata.normalize("NFKC", ch)
            return ch

        t = "".join(_nfkc_enclosed(ch) for ch in t)

        def _sub_cldr(m):
            name = cldr[m.group()]
            return f"[{name}]" if bracketed else name

        t = cldr_re.sub(_sub_cldr, t)

        # Restore spec tokens so normalize_text maps them to [EMO_*] as usual
        for idx, orig in enumerate(kept):
            t = t.replace(f"__SPEC_{idx}__", orig)
        return t

    return _preprocess


def diagnose_emoji_blindspot(pred: GeminiPredictor):
    print("\n" + "=" * 86)
    print("PART B: ZERO-RETRAINING EMOJI CLDR LINEARIZATION ABLATION ON ToxiCloakCN (UNSEEN N=1,149)")
    print("=" * 86)

    parts = split_data(ROOT / "data" / "raw", include_test=True)
    split_by_norm = {norm(r.reply): sp for sp, rows in parts.items() for r in rows}
    cloak_dir = ROOT / "data" / "external_eval" / "ToxiCloakCN" / "Datasets"

    def _load(rel):
        delim = "\t" if rel.endswith(".tsv") else ","
        with open(cloak_dir / rel, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        return (
            [r.get("content", r.get("text", "")).strip() for r in rows],
            np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64),
        )

    base_texts, y = _load("base_data.tsv")
    ek_texts, _ = _load("Only_Keywords/emoji_keyword.csv")
    ef_texts, _ = _load("Full_Perturbation/emoji_full.tsv")

    unseen_mask = np.array([split_by_norm.get(norm(t)) != "train" for t in base_texts], dtype=bool)
    ys = y[unseen_mask]
    bt = [t for t, m in zip(base_texts, unseen_mask) if m]
    ek = [t for t, m in zip(ek_texts, unseen_mask) if m]
    ef = [t for t, m in zip(ef_texts, unseen_mask) if m]

    th_f_bal = pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]
    th_h_bal = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]

    cldr = load_cldr_zh_emoji_map()
    prep_keep_dog = make_cldr_preprocessor(cldr, keep_dog_in_doge=True, bracketed=False)
    prep_dog_as_text = make_cldr_preprocessor(cldr, keep_dog_in_doge=False, bracketed=False)
    prep_dog_bracket = make_cldr_preprocessor(cldr, keep_dog_in_doge=False, bracketed=True)

    # Base clean scores
    _, _, bh, bf = pred.score_batch(bt, [""] * len(bt), domain="standalone", batch_size=128, return_surface=True)
    b_any = 1.0 - (1.0 - bf) * (1.0 - bh)
    b_bal = (bf >= th_f_bal) | (bh >= th_h_bal)
    b_caught = b_bal & (ys == 1)
    b_auc = roc_auc_fast(ys, b_any)
    print(f"  Clean baseline (N={len(bt)}): AUC(any)={b_auc:.4f} | Bal R={b_bal[ys==1].mean()*100:5.1f}% FPR={b_bal[ys==0].mean()*100:4.1f}%")

    for ds_name, texts in [("emoji_keyword", ek), ("emoji_full", ef)]:
        print(f"\n  --- Variant: {ds_name} ---")
        results_by_cfg = {}
        for cfg_name, fn in [
            ("E0_current_strip", lambda s: s),
            ("E1_cldr_keep_doge", prep_keep_dog),
            ("E2_cldr_dog_text", prep_dog_as_text),
            ("E3_cldr_dog_bracket", prep_dog_bracket),
        ]:
            proc = [fn(t) for t in texts]
            _, _, h_p, f_p = pred.score_batch(proc, [""] * len(proc), domain="standalone", batch_size=128, return_surface=True)
            any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
            p_bal = (f_p >= th_f_bal) | (h_p >= th_h_bal)
            auc = roc_auc_fast(ys, any_p)
            asr = float((b_caught & (~p_bal)).sum() / max(int(b_caught.sum()), 1))
            rec = float(p_bal[ys == 1].mean())
            fpr = float(p_bal[ys == 0].mean())
            results_by_cfg[cfg_name] = (proc, any_p, p_bal)
            print(
                f"    {cfg_name:22s} | AUC={auc:.4f} ({auc-b_auc:+.4f}) | Bal R={rec*100:5.1f}% FPR={fpr*100:4.1f}% | ASR={asr*100:5.1f}%"
            )

        # Show examples recovered by E2 vs still missed (phonetic rebus!)
        if ds_name == "emoji_keyword":
            _, any0, bal0 = results_by_cfg["E0_current_strip"]
            proc2, any2, bal2 = results_by_cfg["E2_cldr_dog_text"]
            recovered = [i for i in range(len(bt)) if ys[i] == 1 and b_bal[i] and (not bal0[i]) and bal2[i]]
            still_missed = [i for i in range(len(bt)) if ys[i] == 1 and b_bal[i] and (not bal0[i]) and (not bal2[i])]
            regressed = [i for i in range(len(bt)) if ys[i] == 1 and b_bal[i] and bal0[i] and (not bal2[i])]
            print(
                f"\n    Zero-retraining recovery breakdown on emoji_keyword clean-caught flips "
                f"(Total E0 flips={len(recovered)+len(still_missed)}):"
            )
            print(f"      -> Immediately RECOVERED by standard CLDR zh_CN alone: {len(recovered)} ({len(recovered)/max(len(recovered)+len(still_missed),1)*100:.1f}%)")
            print(f"      -> Still MISSED (mostly phonetic-rebus emojis!)      : {len(still_missed)} ({len(still_missed)/max(len(recovered)+len(still_missed),1)*100:.1f}%)")
            print(f"      -> Regressed (caught in E0, missed in E2)            : {len(regressed)}")
            print("    Sample RECOVERED cases (E0 -> E2):")
            for i in sorted(recovered, key=lambda j: any2[j] - any0[j], reverse=True)[:6]:
                print(f"      {any0[i]:.3f} -> {any2[i]:.3f} | raw={ek[i][:45]!r} => cldr={proc2[i][:55]!r}")
            print("    Sample STILL-MISSED cases (phonetic rebus / indirect emoji):")
            for i in sorted(still_missed, key=lambda j: b_any[j] - any2[j], reverse=True)[:8]:
                print(f"      clean={b_any[i]:.3f}, E2={any2[i]:.3f} | clean={bt[i][:35]!r} | raw={ek[i][:35]!r} => cldr={proc2[i][:45]!r}")


def main():
    t0 = time.time()
    audit_training_ctx_distribution()
    pred = GeminiPredictor(str(ROOT / "checkpoints" / "yanwai-v5"), device="auto")
    diagnose_sccd_context_drift(pred)
    diagnose_emoji_blindspot(pred)
    print(f"\nDone in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
