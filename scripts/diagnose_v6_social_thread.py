"""Diagnose yanwai-v6-pre head complementarity, truncation, and error modes on SCCD social_thread."""

import csv
import os
import sys
from pathlib import Path

ROOT = Path("/Users/benjamin/Documents/project-gemini-education/model-training")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
from zhtone.data import LABELS
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "checkpoints" / "yanwai-v6-pre")
    print(f"Diagnosing model: {model_path}")
    pred = GeminiPredictor(model_path, device="auto")
    sccd_dir = ROOT / "data" / "external_eval" / "SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = {p["post_id"]: p["post_content"].strip() for p in csv.DictReader(f)}
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))
    cmap = {c["comment_id"]: c["comment_content"].strip() for c in comments}

    # Stratified 5,000 sample: 1,500 Explicit, ALL 1,172 Implicit, 2,328 Non-CB
    rng = np.random.default_rng(42)
    idx_exp = [i for i, c in enumerate(comments) if c["expression"] == "Explicit"]
    idx_imp = [i for i, c in enumerate(comments) if c["expression"] == "Implicit"]
    idx_non = [i for i, c in enumerate(comments) if c["label"] == "Non-CB"]
    sample_idx = np.concatenate([
        rng.choice(idx_exp, size=1500, replace=False),
        np.array(idx_imp, dtype=np.int64),
        rng.choice(idx_non, size=2328, replace=False),
    ])
    sub = [comments[i] for i in sample_idx]

    replies = [c["comment_content"].strip() for c in sub]
    prevs, earliers = [], []
    for c in sub:
        pt = posts.get(c["post_id"], "")
        tid = c["to_id"].strip()
        if tid and tid in cmap:
            prevs.append(cmap[tid])
            earliers.append((pt,) if pt else ())
        else:
            prevs.append(pt)
            earliers.append(())

    # Check truncation statistics at MAX_LEN=160
    raw_lens = [len(r) + len(p) + (len(e[0]) if e else 0) for r, p, e in zip(replies, prevs, earliers)]
    print(f"Total chars (reply+prev+earlier): mean={np.mean(raw_lens):.1f}, median={np.median(raw_lens):.1f}, p90={np.quantile(raw_lens, 0.9):.1f}, >155ch={(np.array(raw_lens)>155).mean()*100:.1f}%")

    e_p, s_p, h_p, f_p = pred.score_batch(replies, prevs, domain="social", earlier=earliers, batch_size=128, return_surface=True)
    # Also standalone for comparison
    e_sa, s_sa, h_sa, f_sa = pred.score_batch(replies, [""] * len(sub), domain="standalone", batch_size=128, return_surface=True)

    y_cb = np.array([1 if c["label"] == "CB" else 0 for c in sub], dtype=np.int64)
    is_exp = np.array([c["expression"] == "Explicit" for c in sub], dtype=bool)
    is_imp = np.array([c["expression"] == "Implicit" for c in sub], dtype=bool)
    is_non = y_cb == 0

    anger_disg = e_p[:, LABELS.index("anger")] + e_p[:, LABELS.index("disgust")]
    any_host = 1.0 - (1.0 - f_p) * (1.0 - h_p)
    any_host_sa = 1.0 - (1.0 - f_sa) * (1.0 - h_sa)
    # Check what emotions + sarcasm + hostility contain!
    host_plus_sarc = 1.0 - (1.0 - any_host) * (1.0 - 0.5 * s_p)
    host_plus_emo = 0.55 * any_host + 0.45 * anger_disg
    full_signal = 0.45 * any_host + 0.25 * anger_disg + 0.15 * s_p + 0.15 * any_host_sa
    impl_plus_emo_sarc = 0.40 * h_p + 0.35 * anger_disg + 0.25 * s_p

    signals = [
        ("surface_hostile (social)", f_p),
        ("implied_hostility (social)", h_p),
        ("sarcasm (social)", s_p),
        ("anger + disgust (social)", anger_disg),
        ("any_host (social)", any_host),
        ("any_host (standalone)", any_host_sa),
        ("0.5*any_soc + 0.5*any_sa", 0.5 * any_host + 0.5 * any_host_sa),
        ("any_host + 0.5*sarc", host_plus_sarc),
        ("0.55*any + 0.45*(ang+dis)", host_plus_emo),
        ("0.4*impl+0.35*(ang+dis)+0.25*sarc", impl_plus_emo_sarc),
        ("full_signal(any+emo+sarc+sa)", full_signal),
    ]

    print("\n=== HEAD COMPLEMENTARITY ON SCCD social_thread (N=5,000; ALL 1,172 Implicit CB) ===")
    print(f"  {'Signal':35s} | {'All CB':>7s} | {'Exp CB':>7s} | {'Imp CB':>7s} | {'Imp TPR@5%':>10s} | {'All TPR@5%':>10s}")
    for name, sc in signals:
        auc_all = roc_auc_fast(y_cb, sc)
        auc_exp = roc_auc_fast(is_exp[is_exp | is_non].astype(np.int64), sc[is_exp | is_non])
        auc_imp = roc_auc_fast(is_imp[is_imp | is_non].astype(np.int64), sc[is_imp | is_non])
        th5 = float(np.quantile(sc[is_non], 0.95))
        tpr5_imp = float((sc[is_imp] >= th5).mean())
        tpr5_all = float((sc[y_cb == 1] >= th5).mean())
        print(f"  {name:35s} | {auc_all:7.4f} | {auc_exp:7.4f} | {auc_imp:7.4f} | {tpr5_imp*100:9.1f}% | {tpr5_all*100:9.1f}%")

    # Inspect emotion distribution on Implicit CB vs Non-CB
    print("\n=== MEAN EMOTION PROBS (social_thread) ===")
    for tag, m in [("Explicit CB", is_exp), ("Implicit CB", is_imp), ("Non-CB", is_non)]:
        means = " ".join(f"{lbl}={e_p[m, i].mean():.3f}" for i, lbl in enumerate(LABELS))
        print(f"  {tag:12s}: {means} | surf={f_p[m].mean():.3f} impl={h_p[m].mean():.3f} sarc={s_p[m].mean():.3f}")


if __name__ == "__main__":
    main()
