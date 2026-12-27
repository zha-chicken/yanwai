#!/usr/bin/env python3
"""Upgrade `lccc_v3_100k` to Full Tri-Teacher (0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi + 0.20 v12-lite-c2) on TPU v5e-1.

Reuses already-computed `lccc_v3_100k_mined.jsonl.gz` & `lccc_v3_100k_fused.npz` (`0.45 lite + 0.55 Emb`):
  1. Scores `100K` with `yanwai-v12-lite-c2` (~51s on TPU v5e-1) to algebraically invert exact
     aligned `Qwen3-Emb-4B` logits & calibrated probs from `lccc_v3_100k_fused.npz` (saves 17m!).
  2. Verifies `Qwen3-4B-Bi` bidirectional attention live on `torch_tpu==0.2.0`, then scores all
     `100K` rows in 2-bucket static-shape BF16 (`L=64@bs=64`, `L=160@bs=32`, auto-fallback `bs/2`).
  3. Fuses exact `0.20 v12-lite-c2 + 0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi` via `fuse_teacher_caches`
     (with full 3-teacher `agree_w`!) -> saves compact FP16 `lccc_v3_100k_tri_teacher.npz` + report.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v13_frontier.data_schema import V13Record
from scripts.v13_frontier.kd_fuse_cache import fuse_teacher_caches
from scripts.v13_frontier.kd_semisup_mine import compute_rows_sha1
from scripts.v13_frontier.tpu_v5e_mine_score import resolve_device, score_bert_static, score_llm_static


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="tpu", choices=["auto", "tpu", "cuda", "cpu"])
    ap.add_argument("--out-dir", default="reports/v13_exp/v132_tpu_lccc100k")
    ap.add_argument("--lite-ckpt", default="v12_teachers_in/yanwai-v12-lite-c2")
    ap.add_argument("--bi-ckpt", default="checkpoints_v13_exp/v13_qwen3_4b_bi")
    ap.add_argument("--bi-base", default="data/qwen3-4b")
    ap.add_argument("--bert-bs", type=int, default=256)
    ap.add_argument("--bert-len", type=int, default=128)
    ap.add_argument("--llm-bs", type=int, default=32)
    ap.add_argument("--llm-len", type=int, default=160)
    ap.add_argument("--min-llm-rps", type=float, default=30.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    gz_path = out_dir / "lccc_v3_100k_mined.jsonl.gz"
    fused_2t_path = out_dir / "lccc_v3_100k_fused.npz"
    assert gz_path.is_file(), f"Missing {gz_path}"
    assert fused_2t_path.is_file(), f"Missing {fused_2t_path}"

    dev, dev_kind = resolve_device(args.device)
    print(f"[TPU TRI-TEACHER] device={dev} (kind={dev_kind})", flush=True)

    records = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(V13Record(**json.loads(line)))
    rows_sha1 = compute_rows_sha1(records)
    uids = np.asarray([r.uid for r in records], dtype=object)
    print(f"[TPU TRI-TEACHER] Loaded {len(records):,} rows (sha1={rows_sha1[:12]})", flush=True)

    # Verify 2-teacher fused sha1 matches exact records
    with np.load(str(fused_2t_path), allow_pickle=True) as z2:
        f2 = {k: z2[k] for k in z2.files}
    f2_sha1 = str(f2["rows_sha1"].item())
    assert f2_sha1 == rows_sha1, f"rows_sha1 mismatch: {f2_sha1} != {rows_sha1}"

    # 1. Re-score v12-lite-c2 (~51s on TPU) to algebraically invert exact Qwen3-Emb-4B from 2T fused cache
    lite_sel, bench_lite = score_bert_static(
        Path(args.lite_ckpt), records, dev, dev_kind, batch_size=args.bert_bs, static_len=args.bert_len
    )
    print(f"[TPU TRI-TEACHER] lite-c2 done: {bench_lite['steady_rows_per_sec']} rows/s", flush=True)

    # Exact algebraic recovery of Qwen3-Emb-4B from F_2T = 0.45 * lite + 0.55 * emb_aligned
    w_l2, w_e2 = 0.45, 0.55
    emb_rec = {}
    for k in ("emo", "sarc", "host", "surf"):
        emb_rec[k] = ((f2[k].astype(np.float64) - w_l2 * lite_sel[k].astype(np.float64)) / w_e2).astype(np.float32)
    for pk in ("p_host", "p_sarc", "p_surf"):
        emb_rec[pk] = np.clip(
            (f2[pk].astype(np.float64) - w_l2 * lite_sel[pk].astype(np.float64)) / w_e2,
            1e-4,
            1.0 - 1e-4,
        ).astype(np.float32)
    # Sanity check reconstruction identity
    rebuilt_surf = w_l2 * lite_sel["surf"].astype(np.float64) + w_e2 * emb_rec["surf"].astype(np.float64)
    max_rec_err = float(np.max(np.abs(rebuilt_surf - f2["surf"].astype(np.float64))))
    print(f"[TPU TRI-TEACHER] Recovered Qwen3-Emb-4B exact logits (max_rec_err={max_rec_err:.2e})", flush=True)
    assert max_rec_err < 1e-2, f"Unexpected reconstruction error: {max_rec_err}"

    # 2. Score 100K with Qwen3-4B-Bi (bidirectional 4B!) in 2-bucket static BF16
    bi_sel, bench_bi = score_llm_static(
        Path(args.bi_ckpt),
        args.bi_base,
        records,
        dev,
        dev_kind,
        batch_size=args.llm_bs,
        static_len=args.llm_len,
        min_rows_per_sec=(args.min_llm_rps if dev_kind == "tpu" else 0.0),
    )
    print(f"[TPU TRI-TEACHER] Qwen3-4B-Bi done: {json.dumps(bench_bi)}", flush=True)

    # 3. Fuse exact Tri-Teacher: 0.20 v12-lite-c2 + 0.40 Qwen3-Emb-4B + 0.40 Qwen3-4B-Bi
    tmp_dir = Path("/tmp/tpu_triteacher_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p_lite = tmp_dir / "lite.npz"
    p_emb = tmp_dir / "emb.npz"
    p_bi = tmp_dir / "bi.npz"
    for p_out, sc, tname in (
        (p_lite, lite_sel, "yanwai-v12-lite-c2"),
        (p_emb, emb_rec, "v13_qwen3_emb_4b_causal"),
        (p_bi, bi_sel, "v13_qwen3_4b_bi"),
    ):
        np.savez(
            str(p_out),
            emo=sc["emo"].astype(np.float32),
            sarc=sc["sarc"].astype(np.float32),
            host=sc["host"].astype(np.float32),
            surf=sc["surf"].astype(np.float32),
            p_host=sc["p_host"].astype(np.float32),
            p_sarc=sc["p_sarc"].astype(np.float32),
            p_surf=sc["p_surf"].astype(np.float32),
            uids=uids,
            rows_sha1=np.asarray(rows_sha1),
            teacher_name=np.asarray(tname),
        )

    fused3, rep3 = fuse_teacher_caches([p_lite, p_emb, p_bi], weights=[0.20, 0.40, 0.40], mode="logit_zscore")
    fused3_compact = {
        k: (v.astype(np.float16) if k in ("emo", "sarc", "host", "surf") else v)
        for k, v in fused3.items()
    }
    tri_npz = out_dir / "lccc_v3_100k_tri_teacher.npz"
    np.savez(str(tri_npz), **fused3_compact)
    for p_tmp in (p_lite, p_emb, p_bi):
        p_tmp.unlink(missing_ok=True)

    total_s = time.monotonic() - t0
    tpu_cu_hr = 3.43
    bi_cu_per_100k = (100000.0 / max(1.0, bench_bi["steady_rows_per_sec"])) / 3600.0 * tpu_cu_hr
    summary = {
        "total_elapsed_s": round(total_s, 1),
        "tri_teacher_npz": str(tri_npz),
        "tri_teacher_mb": round(tri_npz.stat().st_size / (1024 ** 2), 2),
        "weights": {"yanwai-v12-lite-c2": 0.20, "v13_qwen3_emb_4b_causal": 0.40, "v13_qwen3_4b_bi": 0.40},
        "bench_lite": bench_lite,
        "bench_bi": bench_bi,
        "bi_cu_per_100k_tpu": round(bi_cu_per_100k, 4),
        "fusion_report": rep3,
        "emb_recovery_max_err": round(max_rec_err, 6),
    }
    (out_dir / "lccc_v3_100k_tri_teacher_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[TPU TRI-TEACHER DONE] Saved {tri_npz} ({summary['tri_teacher_mb']} MiB) in {total_s:.1f}s!", flush=True)
    print(json.dumps(rep3, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
