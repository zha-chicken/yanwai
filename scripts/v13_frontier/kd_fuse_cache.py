"""Track 3C — Cross-Family Heterogeneous Teacher KD Fusion & Frontier Disagreement Filter.

Fuses soft logits from heterogeneous teacher families (e.g. Track 1 `Qwen3-4B` /
`Qwen3-Embedding-4B` LoRA + Track 0 `v12` 24L BERT ensemble) with:
  1. Strict `rows_sha1` & `N` alignment verification across every input `.npz`.
  2. Cross-family logit-scale / calibrated-probability alignment (`prob_logit` or `logit_zscore`)
     so sharp LLM logits never drown out BERT teachers (or vice versa).
  3. Per-row cross-family agreement confidence weights `agree_w in [0.20, 1.0]`.
  4. Optional `--filter-cf-jsonl` mode: audits Track 3A LLM counterfactual rows against
     Cross-Family Teachers, drops label-inconsistent synthetic noise, and reports the
     exact "Frontier Gold" subset where `Qwen3-4B` + Generator agree while `v12 24L BERT` fails!

Unified `.npz` Contract (for Track 1 `train_llm_pragmatics.py` & `kd_semisup_mine.py`):
  Required keys:
    - `emo`:  float32 [N, 7]
    - `sarc`: float32 [N, 3]
    - `host`: float32 [N, 3]
    - `surf`: float32 [N]
  Optional keys:
    - `p_host`, `p_sarc`, `p_surf`: float32 [N] (Platt-calibrated probabilities)
    - `hint`: float32 [N, 256]
    - `uids`: str [N]
    - `rows_sha1`: scalar str

Usage:
  # Local CPU unit test:
  python3 scripts/v13_frontier/kd_fuse_cache.py --dry-run

  # Fuse Qwen3-4B + v12 24L teacher caches on LCCC 40K or training pool:
  python3 scripts/v13_frontier/kd_fuse_cache.py \
      --inputs qwen3_4b.npz yanwai_v12.npz macbert_l.npz \
      --weights 0.50 0.25 0.25 \
      --mode logit_zscore \
      --out reports/v13_exp/semisup_lccc_40k/fused_super_teacher_kd.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v13_frontier.data_schema import V13Record, load_v13_jsonl, save_v13_jsonl


def _safe_prob(z: np.ndarray) -> np.ndarray:
    return expit(np.clip(z.astype(np.float64), -30.0, 30.0))


def _safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return logit(np.clip(p.astype(np.float64), eps, 1.0 - eps))


def _align_scale(arr: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray) -> np.ndarray:
    cur_mean = arr.mean(axis=0, keepdims=True)
    cur_std = np.maximum(arr.std(axis=0, keepdims=True), 1e-5)
    return (arr - cur_mean) / cur_std * ref_std + ref_mean


def fuse_teacher_caches(
    npz_paths: Sequence[Path],
    weights: Optional[Sequence[float]] = None,
    mode: str = "logit_zscore",
    agree_tau: float = 0.35,
    min_agree_w: float = 0.20,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Fuse multiple heterogeneous `.npz` teacher logit caches into one super-teacher cache."""
    assert len(npz_paths) >= 1, "Need at least 1 teacher .npz input"
    k = len(npz_paths)
    if weights is not None and len(weights) == k:
        ws = np.asarray(weights, dtype=np.float64)
        ws = ws / ws.sum()
    else:
        ws = np.full((k,), 1.0 / k, dtype=np.float64)

    loaded: List[Dict[str, np.ndarray]] = []
    ref_n = None
    ref_sha1 = None
    ref_uids = None

    for p in npz_paths:
        with np.load(str(p), allow_pickle=True) as z:
            d = {key: z[key] for key in z.files}
        for req in ("emo", "sarc", "host", "surf"):
            if req not in d:
                raise ValueError(f"Teacher cache {p} missing required key {req!r}")
        n = int(d["surf"].shape[0])
        if ref_n is None:
            ref_n = n
        elif n != ref_n:
            raise ValueError(f"Row count mismatch in {p}: {n} != {ref_n}")
        sha1 = str(d["rows_sha1"].item()) if "rows_sha1" in d else ""
        if sha1:
            if ref_sha1 is None:
                ref_sha1 = sha1
            elif sha1 != ref_sha1:
                raise ValueError(f"rows_sha1 mismatch in {p}: {sha1} != {ref_sha1}")
        if ref_uids is None and "uids" in d:
            ref_uids = d["uids"]
        loaded.append(d)

    # Reference scale = teacher 0 (typically primary super-teacher or v12 anchor)
    ref_emo_m, ref_emo_s = loaded[0]["emo"].astype(np.float64).mean(0, keepdims=True), np.maximum(loaded[0]["emo"].astype(np.float64).std(0, keepdims=True), 1e-5)
    ref_sarc_m, ref_sarc_s = loaded[0]["sarc"].astype(np.float64).mean(0, keepdims=True), np.maximum(loaded[0]["sarc"].astype(np.float64).std(0, keepdims=True), 1e-5)
    ref_host_m, ref_host_s = loaded[0]["host"].astype(np.float64).mean(0, keepdims=True), np.maximum(loaded[0]["host"].astype(np.float64).std(0, keepdims=True), 1e-5)
    ref_surf_m, ref_surf_s = float(loaded[0]["surf"].astype(np.float64).mean()), max(float(loaded[0]["surf"].astype(np.float64).std()), 1e-5)

    acc_emo = np.zeros((ref_n, 7), dtype=np.float64)
    acc_sarc = np.zeros((ref_n, 3), dtype=np.float64)
    acc_host = np.zeros((ref_n, 3), dtype=np.float64)
    acc_surf = np.zeros((ref_n,), dtype=np.float64)
    acc_p_comb = np.zeros((ref_n,), dtype=np.float64)
    acc_p_host = np.zeros((ref_n,), dtype=np.float64)
    acc_p_sarc = np.zeros((ref_n,), dtype=np.float64)
    acc_p_surf = np.zeros((ref_n,), dtype=np.float64)
    acc_hint = None
    hint_w_sum = 0.0

    per_t_p_comb = []
    per_t_p_sarc = []
    teacher_names = []

    for ti, d in enumerate(loaded):
        w = float(ws[ti])
        tname = str(d["teacher_name"].item()) if "teacher_name" in d else npz_paths[ti].stem
        teacher_names.append(tname)

        emo = d["emo"].astype(np.float64)
        sarc = d["sarc"].astype(np.float64)
        host = d["host"].astype(np.float64)
        surf = d["surf"].astype(np.float64).reshape(-1)

        p_host = d["p_host"].astype(np.float64).reshape(-1) if "p_host" in d else _safe_prob(host[:, 1])
        p_sarc = d["p_sarc"].astype(np.float64).reshape(-1) if "p_sarc" in d else _safe_prob(sarc[:, 1])
        p_surf = d["p_surf"].astype(np.float64).reshape(-1) if "p_surf" in d else _safe_prob(surf)
        p_comb = 1.0 - (1.0 - p_host) * (1.0 - p_surf)

        per_t_p_comb.append(p_comb)
        per_t_p_sarc.append(p_sarc)
        acc_p_comb += w * p_comb
        acc_p_host += w * p_host
        acc_p_sarc += w * p_sarc
        acc_p_surf += w * p_surf

        if mode == "logit_zscore" and ti > 0:
            emo = _align_scale(emo, ref_emo_m, ref_emo_s)
            sarc = _align_scale(sarc, ref_sarc_m, ref_sarc_s)
            host = _align_scale(host, ref_host_m, ref_host_s)
            surf = (surf - surf.mean()) / max(float(surf.std()), 1e-5) * ref_surf_s + ref_surf_m
        elif mode == "prob_logit":
            # Blend binary probability logits cleanly; keep emo z-score aligned
            emo = _align_scale(emo, ref_emo_m, ref_emo_s) if ti > 0 else emo
            sarc = _safe_logit(np.stack([_safe_prob(sarc[:, 0]), p_sarc, _safe_prob(sarc[:, 2])], axis=1))
            host = _safe_logit(np.stack([_safe_prob(host[:, 0]), p_host, _safe_prob(host[:, 2])], axis=1))
            surf = _safe_logit(p_surf)

        acc_emo += w * emo
        acc_sarc += w * sarc
        acc_host += w * host
        acc_surf += w * surf
        if "hint" in d:
            ht = d["hint"].astype(np.float64)
            if acc_hint is None:
                acc_hint = np.zeros_like(ht, dtype=np.float64)
            if acc_hint.shape == ht.shape:
                acc_hint += w * ht
                hint_w_sum += w

    # Compute cross-family agreement weights
    if k >= 2:
        std_comb = np.stack(per_t_p_comb, axis=0).std(axis=0)
        std_sarc = np.stack(per_t_p_sarc, axis=0).std(axis=0)
        disagree = np.maximum(std_comb, 0.7 * std_sarc)
        agree_w = np.clip(1.0 - disagree / max(1e-4, agree_tau), min_agree_w, 1.0)
        # Pairwise correlation matrix between teachers on p_comb
        corr_0_last = float(np.corrcoef(per_t_p_comb[0], per_t_p_comb[-1])[0, 1]) if ref_n > 2 else 1.0
        high_disagree_rate = float((std_comb >= 0.25).mean())
    else:
        agree_w = np.ones((ref_n,), dtype=np.float64)
        corr_0_last = 1.0
        high_disagree_rate = 0.0

    fused = {
        "emo": acc_emo.astype(np.float32),
        "sarc": acc_sarc.astype(np.float32),
        "host": acc_host.astype(np.float32),
        "surf": acc_surf.astype(np.float32),
        "p_host": acc_p_host.astype(np.float32),
        "p_sarc": acc_p_sarc.astype(np.float32),
        "p_surf": acc_p_surf.astype(np.float32),
        "p_comb": acc_p_comb.astype(np.float32),
        "agree_w": agree_w.astype(np.float32),
        "teacher_names": np.asarray(teacher_names, dtype=object),
        "teacher_weights": ws.astype(np.float32),
    }
    if acc_hint is not None and hint_w_sum > 0.0:
        fused["hint"] = (acc_hint / hint_w_sum).astype(np.float32)
    if ref_uids is not None:
        fused["uids"] = ref_uids
    if ref_sha1:
        fused["rows_sha1"] = np.asarray(ref_sha1)

    report = {
        "n_rows": ref_n,
        "mode": mode,
        "teachers": [{"name": n, "weight": round(float(w), 4)} for n, w in zip(teacher_names, ws)],
        "mean_p_comb": round(float(acc_p_comb.mean()), 4),
        "mean_p_sarc": round(float(acc_p_sarc.mean()), 4),
        "mean_agree_w": round(float(agree_w.mean()), 4),
        "frac_high_disagree_ge_0.25": round(high_disagree_rate, 4),
        "corr_teacher0_vs_last": round(corr_0_last, 4),
        "rows_sha1": ref_sha1 or "",
    }
    return fused, report


def filter_counterfactuals_with_teachers(
    cf_jsonl: Path,
    primary_llm_npz: Path,
    bert_ref_npz: Optional[Path],
    out_jsonl: Path,
    pos_min_p: float = 0.35,
    neg_max_p: float = 0.65,
) -> Dict:
    """Verify Track 3A LLM counterfactuals with Track 1 Frontier LLM Encoder + audit BERT disagreements."""
    recs = load_v13_jsonl(cf_jsonl)
    with np.load(str(primary_llm_npz), allow_pickle=True) as z:
        p_llm = z["p_comb"].astype(np.float64) if "p_comb" in z.files else (
            1.0 - (1.0 - _safe_prob(z["host"][:, 1])) * (1.0 - _safe_prob(z["surf"]))
        )
    assert len(p_llm) == len(recs), f"Length mismatch: {len(p_llm)} vs {len(recs)}"

    p_bert = None
    if bert_ref_npz is not None and bert_ref_npz.is_file():
        with np.load(str(bert_ref_npz), allow_pickle=True) as z:
            p_bert = z["p_comb"].astype(np.float64) if "p_comb" in z.files else (
                1.0 - (1.0 - _safe_prob(z["host"][:, 1])) * (1.0 - _safe_prob(z["surf"]))
            )
        assert len(p_bert) == len(recs), f"BERT length mismatch: {len(p_bert)} vs {len(recs)}"

    bad_pairs = set()
    keep_flags = []
    frontier_gold = 0
    dropped_label_conflict = 0

    for i, r in enumerate(recs):
        pl = float(p_llm[i])
        ok = True
        if r.hostility == 1 and pl < pos_min_p:
            ok = False
        elif r.hostility == 0 and pl > neg_max_p:
            ok = False
        if not ok:
            dropped_label_conflict += 1
            if r.pair_id:
                bad_pairs.add(r.pair_id)
        keep_flags.append(ok)

    kept: List[V13Record] = []
    for i, r in enumerate(recs):
        if not keep_flags[i] or (r.pair_id and r.pair_id in bad_pairs):
            continue
        r_out = V13Record(**r.to_dict())
        pl = float(p_llm[i])
        # Assign higher weight to verified Frontier Gold rows where Qwen3 agrees with ground truth
        # while v12 BERT made an error!
        if p_bert is not None:
            pb = float(p_bert[i])
            bert_wrong = (r.hostility == 1 and pb < 0.40) or (r.hostility == 0 and pb > 0.60)
            llm_conf = (r.hostility == 1 and pl >= 0.65) or (r.hostility == 0 and pl <= 0.35)
            if bert_wrong and llm_conf:
                frontier_gold += 1
                r_out.row_w = 1.35
        r_out.soft_y = round(pl, 5)
        kept.append(r_out)

    save_v13_jsonl(kept, out_jsonl)
    return {
        "input_rows": len(recs),
        "kept_rows": len(kept),
        "dropped_label_conflict": dropped_label_conflict,
        "dropped_total_with_pairs": len(recs) - len(kept),
        "frontier_gold_qwen_right_bert_wrong": frontier_gold,
        "subtype_counts": dict(Counter(r.subtype for r in kept).most_common()),
        "out_jsonl": str(out_jsonl),
    }


def run_dry_test() -> None:
    tmp = Path("/tmp/v13_kd_fuse_test")
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 64
    sha = "deadbeef1234"
    uids = np.asarray([f"u_{i}" for i in range(n)], dtype=object)

    # Teacher 1 (LLM-like larger logit scale) & Teacher 2 (BERT-like scale)
    z_true = rng.normal(0.0, 1.5, size=(n,))
    np.savez(
        str(tmp / "t_llm.npz"),
        emo=rng.normal(0, 2.5, size=(n, 7)).astype(np.float32),
        sarc=rng.normal(0, 2.5, size=(n, 3)).astype(np.float32),
        host=np.stack([z_true * 2.0, z_true * 2.0, z_true * 2.2], axis=1).astype(np.float32),
        surf=(z_true * 1.8).astype(np.float32),
        uids=uids,
        rows_sha1=np.asarray(sha),
        teacher_name=np.asarray("qwen3-4b"),
    )
    np.savez(
        str(tmp / "t_bert.npz"),
        emo=rng.normal(0, 1.0, size=(n, 7)).astype(np.float32),
        sarc=rng.normal(0, 1.0, size=(n, 3)).astype(np.float32),
        host=np.stack([z_true * 0.9, z_true * 0.9, z_true * 1.0 + rng.normal(0, 0.2, n)], axis=1).astype(np.float32),
        surf=(z_true * 0.85).astype(np.float32),
        uids=uids,
        rows_sha1=np.asarray(sha),
        teacher_name=np.asarray("yanwai-v12"),
    )
    fused, rep = fuse_teacher_caches([tmp / "t_llm.npz", tmp / "t_bert.npz"], weights=[0.55, 0.45], mode="logit_zscore")
    assert fused["emo"].shape == (n, 7) and fused["host"].shape == (n, 3) and fused["surf"].shape == (n,)
    assert np.isfinite(fused["agree_w"]).all() and fused["agree_w"].min() >= 0.20
    assert rep["corr_teacher0_vs_last"] > 0.90
    import shutil
    shutil.rmtree(tmp)
    print(f"[DRY-RUN] kd_fuse_cache PASS: {json.dumps(rep, ensure_ascii=False)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=None, help="Per-teacher .npz files to fuse")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--mode", choices=["logit_zscore", "prob_logit", "raw"], default="logit_zscore")
    ap.add_argument("--agree-tau", type=float, default=0.35)
    ap.add_argument("--out", default="", help="Output fused .npz path")
    ap.add_argument("--report-out", default="", help="Optional JSON fusion report path")
    # Optional counterfactual verification filter mode
    ap.add_argument("--filter-cf-jsonl", default="", help="Track 3A clean JSONL to cross-verify")
    ap.add_argument("--primary-llm-npz", default="", help="Qwen3-4B scores .npz on --filter-cf-jsonl")
    ap.add_argument("--bert-ref-npz", default="", help="Optional v12 24L scores .npz for Frontier Gold stats")
    ap.add_argument("--cf-out-jsonl", default="", help="Verified counterfactual JSONL output")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_test()
        return

    if args.filter_cf_jsonl:
        rep = filter_counterfactuals_with_teachers(
            cf_jsonl=Path(args.filter_cf_jsonl),
            primary_llm_npz=Path(args.primary_llm_npz),
            bert_ref_npz=Path(args.bert_ref_npz) if args.bert_ref_npz else None,
            out_jsonl=Path(args.cf_out_jsonl),
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        if args.report_out:
            Path(args.report_out).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return

    if not args.inputs or not args.out:
        ap.error("--inputs and --out are required unless --dry-run or --filter-cf-jsonl is set")

    fused, rep = fuse_teacher_caches(
        [Path(p) for p in args.inputs],
        weights=args.weights,
        mode=args.mode,
        agree_tau=args.agree_tau,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_p), **fused)
    print(f"[FUSED KD] Saved -> {out_p} ({out_p.stat().st_size / (1024**2):.1f} MiB)")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.report_out:
        Path(args.report_out).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
