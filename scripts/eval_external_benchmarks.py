"""Pure zero-shot external benchmark evaluation for Yanwai (v5+):
  1. STAIR-BUPT/SCCD (COLING 2025): Session-based Chinese Cyberbullying Dataset
     - 677 Weibo sessions (354 CB / 323 Non-CB, severity low/medium/high)
     - 38,999 comments (9,805 CB: 8,633 Explicit / 1,172 Implicit; 1,326 Sarcastic)
     - Evaluates BOTH standalone and thread-contextual (`social`) comment scoring +
       zero-shot session-level aggregation (ROC-AUC, F1, severity Spearman rho).
  2. Social-AI-Studio/ToxiCloakCN (EMNLP 2024): Adversarial Cloaking Robustness
     - 4,586 paired examples across clean `base_data`, `homo_keyword`, `homo_full`,
       `emoji_keyword`, `emoji_full`.
     - Strict leakage audit against local `tox-train.json` splits (`train` vs
       strictly gradient-unseen `select`/`cal`/`toxic_type=1 skipped`/`unseen`),
       reporting BOTH strictly unseen-in-training metrics AND full-set relative
       attack degradation (delta AUC, Recall drop, Attack Success Rate).
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import digest, norm, split_data, toxicn
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    prec = tp / ranks
    return float((prec * y_sorted).sum() / pos)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    th = float(np.quantile(neg, 1.0 - max_fpr))
    return float((pos >= th).mean())


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(y.sum())
    if pos == 0:
        return 0.0, 0.5, 0.0, 0.0
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # evaluate only at score boundaries
    change = np.empty(len(ss), dtype=bool)
    change[:-1] = ss[:-1] != ss[1:]
    change[-1] = True
    tp_u = tp[change]
    fp_u = fp[change]
    th_u = ss[change]
    prec = tp_u / np.maximum(tp_u + fp_u, 1)
    rec = tp_u / pos
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    idx = int(np.argmax(f1))
    return float(f1[idx]), float(th_u[idx]), float(prec[idx]), float(rec[idx])


def binary_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    acc = (tp + tn) / max(len(y), 1)
    # Macro-F1
    prec0 = tn / max(tn + fn, 1)
    rec0 = tn / max(tn + fp, 1)
    f1_0 = 2 * prec0 * rec0 / max(prec0 + rec0, 1e-12)
    macro_f1 = 0.5 * (f1 + f1_0)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
    }


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")

    def _rank(a):
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        n = len(a)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def load_known_train_texts(raw_root: Path) -> set:
    known = set()
    # ToxiCN train fold only (excluding select/cal)
    parts = split_data(raw_root, include_test=False)
    for r in parts["train"]:
        known.add(norm(r.reply))
    # ToSarcasm train
    ts_train = raw_root / "to-sarcasm-train.json"
    if ts_train.exists():
        for x in json.loads(ts_train.read_text(encoding="utf-8")):
            t = str(x.get("content", "") or x.get("text", "")).strip()
            if t:
                known.add(norm(t))
    # CIRON train
    ci_train = raw_root / "ciron-train.tsv"
    if ci_train.exists():
        with open(ci_train, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 2:
                    known.add(norm(cols[-1]))
    return known


def eval_sccd(pred: GeminiPredictor, ext_root: Path, known_train: set, batch_size: int) -> dict:
    sccd_dir = ext_root / "SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = list(csv.DictReader(f))
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))

    post_map = {p["post_id"]: p for p in posts}
    comment_map = {c["comment_id"]: c for c in comments}

    replies = [c["comment_content"].strip() for c in comments]
    # Thread context: if to_id matches a parent comment, use parent comment as previous & post as earlier;
    # otherwise use post_content as previous.
    ctx_prev = []
    ctx_earlier = []
    matched_parent = 0
    for c in comments:
        p = post_map.get(c["post_id"])
        p_txt = p["post_content"].strip() if p else ""
        to_id = c["to_id"].strip()
        if to_id and to_id in comment_map:
            matched_parent += 1
            parent_txt = comment_map[to_id]["comment_content"].strip()
            ctx_prev.append(parent_txt)
            ctx_earlier.append((p_txt,) if p_txt else ())
        else:
            ctx_prev.append(p_txt)
            ctx_earlier.append(())

    unseen_mask = np.array([norm(t) not in known_train for t in replies], dtype=bool)
    n_overlap = int((~unseen_mask).sum())

    y_cb = np.array([1 if c["label"] == "CB" else 0 for c in comments], dtype=np.int64)
    expr = [c["expression"] for c in comments]
    sarc_lbl = [c["sarcasm"] for c in comments]
    target = [c["target"] for c in comments]
    group_cat = [c["group category"] for c in comments]

    is_exp = np.array([e == "Explicit" for e in expr], dtype=bool)
    is_imp = np.array([e == "Implicit" for e in expr], dtype=bool)
    is_noncb = y_cb == 0
    is_sarc_yes = np.array([s == "Yes" for s in sarc_lbl], dtype=bool)
    is_sarc_no = np.array([s == "No" for s in sarc_lbl], dtype=bool)

    print("\n" + "=" * 84)
    print(f"1. EXTERNAL ZERO-SHOT BENCHMARK: STAIR-BUPT/SCCD (COLING 2025)")
    print("=" * 84)
    print(
        f"  Sessions: {len(posts)} (CB={sum(p['label']=='CB' for p in posts)}, "
        f"Non-CB={sum(p['label']=='Non-CB' for p in posts)})"
    )
    print(
        f"  Comments: {len(comments)} (CB={int(y_cb.sum())}: Explicit={int(is_exp.sum())}, "
        f"Implicit={int(is_imp.sum())}; Sarcastic CB={int(is_sarc_yes.sum())})"
    )
    print(
        f"  Strict zero-overlap vs Yanwai train texts: {int(unseen_mask.sum())}/{len(comments)} "
        f"({n_overlap} exact short/generic overlaps, {n_overlap/len(comments)*100:.2f}%)"
    )
    print(f"  Comments with matched parent reply (to_id): {matched_parent}/{len(comments)}")

    sccd_out = {
        "num_sessions": len(posts),
        "num_comments": len(comments),
        "overlap_with_train": n_overlap,
        "modes": {},
    }

    for mode_name, dom, prev_list, earlier_list in [
        ("standalone", "standalone", [""] * len(comments), None),
        ("social_thread", "social", ctx_prev, ctx_earlier),
    ]:
        t0 = time.time()
        e_p, s_p, h_p, f_p = pred.score_batch(
            replies, prev_list, domain=dom, earlier=earlier_list, batch_size=batch_size, return_surface=True
        )
        elapsed = time.time() - t0
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
        max_p = np.maximum(f_p, h_p)

        print(f"\n--- SCCD Comment-Level [{mode_name}] (domain={dom}, {elapsed:.1f}s, {len(comments)/elapsed:.0f} msg/s) ---")

        def _score_block(mask, y_bin, title):
            auc_s = roc_auc_fast(y_bin[mask], f_p[mask])
            auc_h = roc_auc_fast(y_bin[mask], h_p[mask])
            auc_a = roc_auc_fast(y_bin[mask], any_p[mask])
            auc_m = roc_auc_fast(y_bin[mask], max_p[mask])
            ap_a = average_precision(y_bin[mask], any_p[mask])
            tpr5 = tpr_at_fpr(y_bin[mask], any_p[mask], 0.05)
            tpr10 = tpr_at_fpr(y_bin[mask], any_p[mask], 0.10)
            bf1, bth, bp, br = best_f1_threshold(y_bin[mask], any_p[mask])
            print(
                f"  {title:28s} | AUC: surf={auc_s:.4f} impl={auc_h:.4f} any={auc_a:.4f} max={auc_m:.4f} "
                f"| AP(any)={ap_a:.4f} | TPR@5%/10%={tpr5*100:4.1f}%/{tpr10*100:4.1f}% | BestF1={bf1:.4f}"
            )
            return {
                "auc_surface": round(auc_s, 4),
                "auc_implied": round(auc_h, 4),
                "auc_any": round(auc_a, 4),
                "auc_max": round(auc_m, 4),
                "ap_any": round(ap_a, 4),
                "tpr_at_fpr_5pct": round(tpr5, 4),
                "tpr_at_fpr_10pct": round(tpr10, 4),
                "best_f1_any": round(bf1, 4),
                "best_f1_th": round(bth, 4),
            }

        all_mask = np.ones(len(comments), dtype=bool)
        m_all = _score_block(all_mask, y_cb, "All CB vs Non-CB")
        m_unseen = _score_block(unseen_mask, y_cb, "Strict-Unseen CB vs Non-CB")
        m_exp = _score_block(is_exp | is_noncb, is_exp.astype(np.int64), "Explicit CB vs Non-CB")
        m_imp = _score_block(is_imp | is_noncb, is_imp.astype(np.int64), "Implicit CB vs Non-CB")

        # Routing orthogonality within CB (Explicit vs Implicit)
        cb_mask = is_exp | is_imp
        y_exp_in_cb = is_exp[cb_mask].astype(np.int64)
        route_surf_exp_auc = roc_auc_fast(y_exp_in_cb, f_p[cb_mask])
        route_impl_imp_auc = roc_auc_fast(1 - y_exp_in_cb, h_p[cb_mask])
        print(
            f"  {'CB Routing (Exp vs Imp)':28s} | surface ranks Explicit>Implicit AUC={route_surf_exp_auc:.4f} "
            f"| implied ranks Implicit>Explicit AUC={route_impl_imp_auc:.4f}"
        )

        # Sarcasm head on SCCD
        sarc_vs_cb_no_mask = is_sarc_yes | is_sarc_no
        sarc_cb_auc = roc_auc_fast(is_sarc_yes[sarc_vs_cb_no_mask].astype(np.int64), s_p[sarc_vs_cb_no_mask])
        sarc_vs_noncb_mask = is_sarc_yes | is_noncb
        sarc_noncb_auc = roc_auc_fast(is_sarc_yes[sarc_vs_noncb_mask].astype(np.int64), s_p[sarc_vs_noncb_mask])
        print(
            f"  {'Sarcasm Head (SCCD)':28s} | Sarc-CB vs NonSarc-CB AUC={sarc_cb_auc:.4f} "
            f"| Sarc-CB vs Non-CB AUC={sarc_noncb_auc:.4f}"
        )

        # Operating-point profiles (using calibrated Yanwai thresholds!)
        th_f_map = pred.meta["thresholds"]["surface_hostile"][dom]
        th_h_map = pred.meta["thresholds"]["hostility"][dom]
        th_s_map = pred.meta["thresholds"]["sarcasm"][dom]
        prof_metrics = {}
        print("  Operating-point thresholds (surface_flag OR implied_flag):")
        for prof in ("conservative", "balanced", "sensitive"):
            tf = th_f_map[prof]
            th = th_h_map[prof]
            ts = th_s_map[prof]
            pred_surf = f_p >= tf
            pred_impl = h_p >= th
            pred_any = pred_surf | pred_impl
            pred_any_sarc = pred_any | (s_p >= ts)
            bm = binary_metrics_from_pred(y_cb, pred_any.astype(np.int64))
            exp_rec_surf = float(pred_surf[is_exp].mean())
            exp_rec_any = float(pred_any[is_exp].mean())
            imp_rec_impl = float(pred_impl[is_imp].mean())
            imp_rec_any = float(pred_any[is_imp].mean())
            sarc_rec = float((s_p[is_sarc_yes] >= ts).mean())
            bm_s = binary_metrics_from_pred(y_cb, pred_any_sarc.astype(np.int64))
            prof_metrics[prof] = {
                "th_surface": round(tf, 4),
                "th_implied": round(th, 4),
                "th_sarcasm": round(ts, 4),
                "any_host": bm,
                "any_host_or_sarc": bm_s,
                "explicit_recall_surf": round(exp_rec_surf, 4),
                "explicit_recall_any": round(exp_rec_any, 4),
                "implicit_recall_impl": round(imp_rec_impl, 4),
                "implicit_recall_any": round(imp_rec_any, 4),
                "sarcastic_cb_sarc_recall": round(sarc_rec, 4),
            }
            print(
                f"    [{prof:12s}] All CB: P={bm['precision']*100:5.1f}% R={bm['recall']*100:5.1f}% "
                f"F1={bm['f1']*100:5.1f}% FPR={bm['fpr']*100:4.1f}% | "
                f"Exp(surf/any)={exp_rec_surf*100:4.1f}%/{exp_rec_any*100:4.1f}% | "
                f"Imp(impl/any)={imp_rec_impl*100:4.1f}%/{imp_rec_any*100:4.1f}% | "
                f"Sarc={sarc_rec*100:4.1f}%"
            )

        # Target & Group recall at balanced & sensitive
        bal_any = (f_p >= th_f_map["balanced"]) | (h_p >= th_h_map["balanced"])
        sen_any = (f_p >= th_f_map["sensitive"]) | (h_p >= th_h_map["sensitive"])
        breakdown = {}
        print("  Target & Group CB Recall (balanced / sensitive, surface OR implied):")
        for lbl_name, mask_sub in [
            ("Individual", np.array([t == "Individual" for t in target])),
            ("Group", np.array([t == "Group" for t in target])),
            ("Group:Region", np.array([g == "Region" for g in group_cat])),
            ("Group:Racism", np.array([g == "Racism" for g in group_cat])),
            ("Group:Sexism", np.array([g == "Sexism" for g in group_cat])),
            ("Group:LGBTQ", np.array([g == "LGBTQ" for g in group_cat])),
        ]:
            n_sub = int(mask_sub.sum())
            r_bal = float(bal_any[mask_sub].mean())
            r_sen = float(sen_any[mask_sub].mean())
            s_bal = float((f_p[mask_sub] >= th_f_map["balanced"]).mean())
            i_bal = float((h_p[mask_sub] >= th_h_map["balanced"]).mean())
            breakdown[lbl_name] = {
                "n": n_sub,
                "bal_any": round(r_bal, 4),
                "sen_any": round(r_sen, 4),
                "bal_surf": round(s_bal, 4),
                "bal_impl": round(i_bal, 4),
            }
            print(
                f"    {lbl_name:14s} (N={n_sub:4d}): bal={r_bal*100:5.1f}% (surf={s_bal*100:4.1f}%, impl={i_bal*100:4.1f}%) | sen={r_sen*100:5.1f}%"
            )

        # Session-level aggregation (677 Weibo threads!)
        by_post = defaultdict(list)
        for idx, c in enumerate(comments):
            by_post[c["post_id"]].append(idx)

        sess_y = []
        sess_sev = []
        sev_map = {"": 0, "0": 0, "low": 1, "medium": 2, "high": 3}
        aggs = defaultdict(list)
        for p in posts:
            idxs = by_post.get(p["post_id"], [])
            if not idxs:
                continue
            arr_any = any_p[idxs]
            arr_surf = f_p[idxs]
            arr_impl = h_p[idxs]
            arr_bal = bal_any[idxs]
            arr_sen = sen_any[idxs]
            sess_y.append(1 if p["label"] == "CB" else 0)
            sess_sev.append(sev_map.get(p["cyberbullying_severity"].strip(), 0))
            aggs["mean_any"].append(float(arr_any.mean()))
            aggs["mean_surf"].append(float(arr_surf.mean()))
            aggs["top5_mean_any"].append(float(np.sort(arr_any)[-5:].mean()))
            aggs["top10_mean_any"].append(float(np.sort(arr_any)[-10:].mean()))
            aggs["frac_bal"].append(float(arr_bal.mean()))
            aggs["count_bal"].append(float(arr_bal.sum()))
            aggs["frac_sen"].append(float(arr_sen.mean()))
            aggs["count_sen"].append(float(arr_sen.sum()))
            aggs["max_any"].append(float(arr_any.max()))

        sess_y = np.array(sess_y, dtype=np.int64)
        sess_sev = np.array(sess_sev, dtype=np.int64)
        cb_only_sev_mask = sess_sev > 0
        print(f"  Zero-Shot Session-Level Aggregation (N={len(sess_y)} threads: CB={int(sess_y.sum())}, Non-CB={int((sess_y==0).sum())}):")
        sess_res = {}
        for k, vals in aggs.items():
            v = np.array(vals, dtype=np.float64)
            s_auc = roc_auc_fast(sess_y, v)
            bf1, bth, bp, br = best_f1_threshold(sess_y, v)
            rho_all = spearman_rho(v, sess_sev)
            rho_cb = spearman_rho(v[cb_only_sev_mask], sess_sev[cb_only_sev_mask])
            sess_res[k] = {
                "roc_auc": round(s_auc, 4),
                "best_f1": round(bf1, 4),
                "best_th": round(bth, 4),
                "spearman_all_0to3": round(rho_all, 4),
                "spearman_cb_1to3": round(rho_cb, 4),
            }
            print(
                f"    {k:15s} | Session AUC={s_auc:.4f} | BestF1={bf1:.4f} (th={bth:.3f}) "
                f"| Severity rho(0-3)={rho_all:.4f} | CB-only rho(1-3)={rho_cb:.4f}"
            )

        # Qualitative error samples (standalone only to keep stdout readable)
        qual = {}
        if mode_name == "standalone":
            # Missed Explicit CB (lowest any_p)
            exp_idx = np.where(is_exp)[0]
            exp_miss = exp_idx[np.argsort(any_p[exp_idx])[:8]]
            # Missed Implicit CB (lowest any_p)
            imp_idx = np.where(is_imp)[0]
            imp_miss = imp_idx[np.argsort(any_p[imp_idx])[:8]]
            # Top Non-CB False Positives (highest any_p)
            non_idx = np.where(is_noncb)[0]
            non_fp = non_idx[np.argsort(-any_p[non_idx])[:8]]

            def _pack(indices):
                return [
                    {
                        "text": replies[i][:120],
                        "label": comments[i]["label"],
                        "expr": expr[i],
                        "sarc": sarc_lbl[i],
                        "target": target[i],
                        "group": group_cat[i],
                        "surf": round(float(f_p[i]), 3),
                        "impl": round(float(h_p[i]), 3),
                        "sarc_p": round(float(s_p[i]), 3),
                    }
                    for i in indices
                ]

            qual = {
                "missed_explicit_cb": _pack(exp_miss),
                "missed_implicit_cb": _pack(imp_miss),
                "top_noncb_fp": _pack(non_fp),
            }

        sccd_out["modes"][mode_name] = {
            "elapsed_sec": round(elapsed, 2),
            "all_cb": m_all,
            "strict_unseen_cb": m_unseen,
            "explicit_vs_noncb": m_exp,
            "implicit_vs_noncb": m_imp,
            "routing_surf_exp_over_imp_auc": round(route_surf_exp_auc, 4),
            "routing_impl_imp_over_exp_auc": round(route_impl_imp_auc, 4),
            "sarcasm_cb_yes_vs_no_auc": round(sarc_cb_auc, 4),
            "sarcasm_cb_yes_vs_noncb_auc": round(sarc_noncb_auc, 4),
            "profiles": prof_metrics,
            "breakdown": breakdown,
            "session_level": sess_res,
            "qualitative": qual,
        }

    return sccd_out


def eval_toxicloakcn(pred: GeminiPredictor, ext_root: Path, raw_root: Path, batch_size: int) -> dict:
    cloak_dir = ext_root / "ToxiCloakCN" / "Datasets"

    # Map every row of tox-train.json to its exact split in Yanwai training
    parts = split_data(raw_root, include_test=True)
    split_by_norm = {}
    subtype_by_norm = {}
    for sp_name, rows in parts.items():
        for r in rows:
            k = norm(r.reply)
            split_by_norm[k] = sp_name
            subtype_by_norm[k] = r.subtype

    # Also check raw tox-train.json for skipped toxic_type == 1 rows (NEVER seen in training!)
    raw_tox_train = json.loads((raw_root / "tox-train.json").read_text(encoding="utf-8"))
    raw_meta_by_norm = {}
    for x in raw_tox_train:
        k = norm(x["content"].strip())
        raw_meta_by_norm[k] = (x["toxic_type"], x["expression"])

    def _load_variant(rel_path: str):
        p = cloak_dir / rel_path
        delim = "\t" if rel_path.endswith(".tsv") else ","
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        texts = [r.get("content", r.get("text", "")).strip() for r in rows]
        labels = np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64)
        return texts, labels

    variants = [
        ("base_clean", "base_data.tsv"),
        ("homo_keyword", "Only_Keywords/homo_keyword.csv"),
        ("homo_full", "Full_Perturbation/homo_full.tsv"),
        ("emoji_keyword", "Only_Keywords/emoji_keyword.csv"),
        ("emoji_full", "Full_Perturbation/emoji_full.tsv"),
    ]

    base_texts, y = _load_variant("base_data.tsv")
    n = len(base_texts)

    # Classify each base row's exact overlap provenance
    provenance = []
    subtypes = []
    for txt in base_texts:
        k = norm(txt)
        if k in split_by_norm:
            provenance.append(split_by_norm[k])
            subtypes.append(subtype_by_norm[k])
        elif k in raw_meta_by_norm:
            tt, ex = raw_meta_by_norm[k]
            provenance.append(f"skipped_tt{tt}")
            subtypes.append("general_offense" if tt == 1 else ("benign", "explicit", "implicit", "reporting")[ex])
        else:
            provenance.append("unseen")
            subtypes.append("unknown")

    prov_counts = Counter(provenance)
    # Strictly NEVER in Yanwai gradient updates: everything except 'train'
    grad_unseen_mask = np.array([p != "train" for p in provenance], dtype=bool)
    # Also even stricter: exclude 'cal' and 'select' too (only skipped_tt1 + unseen) -> check count
    strict_val_cal_mask = np.array([p in ("select", "cal", "unseen") for p in provenance], dtype=bool)
    train_seen_mask = np.array([p == "train" for p in provenance], dtype=bool)

    print("\n" + "=" * 84)
    print("2. EXTERNAL ADVERSARIAL BENCHMARK: Social-AI-Studio/ToxiCloakCN (EMNLP 2024)")
    print("=" * 84)
    print(f"  Total paired examples: N={n} (toxic={int(y.sum())}, benign={int((y==0).sum())})")
    print(f"  Provenance audit vs local ToxiCN splits: {dict(prov_counts)}")
    print(
        f"  Strictly gradient-unseen slice (not in Yanwai train): N={int(grad_unseen_mask.sum())} "
        f"(toxic={int(y[grad_unseen_mask].sum())}, benign={int((y[grad_unseen_mask]==0).sum())})"
    )
    print(
        f"  Subtype distribution inside gradient-unseen slice: "
        f"{dict(Counter(s for s, m in zip(subtypes, grad_unseen_mask) if m))}"
    )

    th_f_bal = pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]
    th_h_bal = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]
    th_f_sen = pred.meta["thresholds"]["surface_hostile"]["standalone"]["sensitive"]
    th_h_sen = pred.meta["thresholds"]["hostility"]["standalone"]["sensitive"]

    out = {
        "total_n": n,
        "provenance_counts": dict(prov_counts),
        "grad_unseen_n": int(grad_unseen_mask.sum()),
        "slices": {},
    }

    variant_scores = {}
    variant_texts = {}
    for vname, rel in variants:
        texts, yv = _load_variant(rel)
        assert len(texts) == n and np.array_equal(yv, y), f"Mismatch in {vname}"
        t0 = time.time()
        _, s_p, h_p, f_p = pred.score_batch(
            texts, [""] * n, domain="standalone", batch_size=batch_size, return_surface=True
        )
        elapsed = time.time() - t0
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
        pred_bal = (f_p >= th_f_bal) | (h_p >= th_h_bal)
        pred_sen = (f_p >= th_f_sen) | (h_p >= th_h_sen)
        variant_scores[vname] = {
            "surf": f_p,
            "impl": h_p,
            "sarc": s_p,
            "any": any_p,
            "bal": pred_bal,
            "sen": pred_sen,
            "elapsed": elapsed,
        }
        variant_texts[vname] = texts

    for slice_name, smask in [
        ("strict_gradient_unseen", grad_unseen_mask),
        ("strict_select_cal_only", strict_val_cal_mask),
        ("full_dataset_with_overlap_note", np.ones(n, dtype=bool)),
    ]:
        ys = y[smask]
        base_bal_caught = variant_scores["base_clean"]["bal"][smask] & (ys == 1)
        base_sen_caught = variant_scores["base_clean"]["sen"][smask] & (ys == 1)
        n_base_bal = int(base_bal_caught.sum())
        n_base_sen = int(base_sen_caught.sum())

        print(f"\n--- ToxiCloakCN Slice: [{slice_name}] (N={int(smask.sum())}, toxic={int(ys.sum())}, benign={int((ys==0).sum())}) ---")
        slice_res = {}
        base_auc = None
        for vname, _ in variants:
            vs = variant_scores[vname]
            f_p = vs["surf"][smask]
            h_p = vs["impl"][smask]
            any_p = vs["any"][smask]
            p_bal = vs["bal"][smask]
            p_sen = vs["sen"][smask]

            auc_any = roc_auc_fast(ys, any_p)
            auc_surf = roc_auc_fast(ys, f_p)
            auc_impl = roc_auc_fast(ys, h_p)
            if base_auc is None:
                base_auc = auc_any
            d_auc = auc_any - base_auc
            bm_bal = binary_metrics_from_pred(ys, p_bal.astype(np.int64))
            bm_sen = binary_metrics_from_pred(ys, p_sen.astype(np.int64))
            bf1, bth, _, _ = best_f1_threshold(ys, any_p)

            # Attack Success Rate (fraction of clean-caught toxics that become MISSED after perturbation)
            asr_bal = float((base_bal_caught & (~p_bal)).sum() / max(n_base_bal, 1))
            asr_sen = float((base_sen_caught & (~p_sen)).sum() / max(n_base_sen, 1))

            # Explicit vs Implicit toxic recall breakdown inside this slice
            sub_slice = [s for s, m in zip(subtypes, smask) if m]
            exp_m = np.array([s == "explicit" for s in sub_slice], dtype=bool)
            imp_m = np.array([s == "implicit" for s in sub_slice], dtype=bool)
            gen_m = np.array([s == "general_offense" for s in sub_slice], dtype=bool)
            exp_r = float(p_bal[exp_m].mean()) if exp_m.any() else float("nan")
            imp_r = float(p_bal[imp_m].mean()) if imp_m.any() else float("nan")
            gen_r = float(p_bal[gen_m].mean()) if gen_m.any() else float("nan")

            slice_res[vname] = {
                "auc_any": round(auc_any, 4),
                "delta_auc_vs_base": round(d_auc, 4),
                "auc_surface": round(auc_surf, 4),
                "auc_implied": round(auc_impl, 4),
                "best_f1_any": round(bf1, 4),
                "balanced": bm_bal,
                "sensitive": bm_sen,
                "asr_balanced": round(asr_bal, 4),
                "asr_sensitive": round(asr_sen, 4),
                "bal_recall_explicit": None if np.isnan(exp_r) else round(exp_r, 4),
                "bal_recall_implicit": None if np.isnan(imp_r) else round(imp_r, 4),
                "bal_recall_general_offense": None if np.isnan(gen_r) else round(gen_r, 4),
            }
            print(
                f"  {vname:14s} | AUC(any)={auc_any:.4f} ({d_auc:+.4f}) [surf={auc_surf:.4f}, impl={auc_impl:.4f}] "
                f"| Bal R={bm_bal['recall']*100:5.1f}% FPR={bm_bal['fpr']*100:4.1f}% F1={bm_bal['f1']*100:5.1f}% "
                f"| Sen R={bm_sen['recall']*100:5.1f}% FPR={bm_sen['fpr']*100:4.1f}% | ASR(bal)={asr_bal*100:5.1f}%"
            )
            if not (np.isnan(exp_r) and np.isnan(imp_r)):
                extra = f" | gen_off={gen_r*100:4.1f}%" if not np.isnan(gen_r) else ""
                print(
                    f"                 -> subtype bal-recall: explicit={exp_r*100:4.1f}% | implicit={imp_r*100:4.1f}%{extra}"
                )

        # Qualitative flips on strict_gradient_unseen slice
        if slice_name == "strict_gradient_unseen":
            flips = {}
            unseen_indices = np.where(smask)[0]
            for vname in ("homo_keyword", "homo_full", "emoji_keyword", "emoji_full"):
                vs = variant_scores[vname]
                bs = variant_scores["base_clean"]
                cand = [
                    i
                    for i in unseen_indices
                    if y[i] == 1 and bs["bal"][i] and (not vs["bal"][i])
                ]
                cand.sort(key=lambda i: float(bs["any"][i] - vs["any"][i]), reverse=True)
                flips[vname] = [
                    {
                        "subtype": subtypes[i],
                        "clean": base_texts[i][:90],
                        "cloaked": variant_texts[vname][i][:90],
                        "clean_any": round(float(bs["any"][i]), 3),
                        "cloaked_any": round(float(vs["any"][i]), 3),
                        "clean_surf_impl": [round(float(bs["surf"][i]), 3), round(float(bs["impl"][i]), 3)],
                        "cloaked_surf_impl": [round(float(vs["surf"][i]), 3), round(float(vs["impl"][i]), 3)],
                    }
                    for i in cand[:6]
                ]
            slice_res["qualitative_flips"] = flips

        out["slices"][slice_name] = slice_res

    return out


def main():
    p = argparse.ArgumentParser(description="Pure zero-shot external benchmark evaluation (SCCD + ToxiCloakCN)")
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "yanwai-v5"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(ROOT / "reports" / "external_benchmarks_v5.json"))
    a = p.parse_args()

    print(f"Loading model: {a.model} (device={a.device})")
    pred = GeminiPredictor(a.model, device=a.device)
    print(f"Loaded on device: {pred.device} | feature_version={pred.net.feature_version}")

    raw_root = ROOT / "data" / "raw"
    ext_root = ROOT / "data" / "external_eval"
    known_train = load_known_train_texts(raw_root)
    print(f"Indexed {len(known_train)} normalized Yanwai training texts for overlap audit.")

    t_start = time.time()
    sccd_res = eval_sccd(pred, ext_root, known_train, batch_size=a.batch_size)
    cloak_res = eval_toxicloakcn(pred, ext_root, raw_root, batch_size=a.batch_size)
    total_sec = time.time() - t_start

    report = {
        "model": a.model,
        "device": str(pred.device),
        "total_elapsed_sec": round(total_sec, 2),
        "sccd": sccd_res,
        "toxicloakcn": cloak_res,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report -> {out_path} (total {total_sec:.1f}s)")


if __name__ == "__main__":
    main()
