#!/usr/bin/env python3
"""Fast local CPU helper for auditing external Tier-A candidates (e.g. YYTiffany label==1,
PolyGuardMix zh) using pure-ONNX `onnx_v17_exp/yanwai-v17-lite/model.int8.onnx` (<=2 threads).

Usage:
  OMP_NUM_THREADS=2 nice -n 15 python3 scripts/v18_frontier/audit_yytiffany_v17lite.py \
      --input data/external_tierA_v18/yytiffany_pos.jsonl \
      --text-field text \
      --out-json reports/v18_frontier/yytiffany_v17lite_audit.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_rows(path: Path, text_field: str, label_field: str, filter_label: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if filter_label and str(r.get(label_field, "")).strip() != filter_label:
                    continue
                txt = str(r.get(text_field) or r.get("reply") or r.get("text") or r.get("content") or "").strip()
                if txt:
                    rows.append({"idx": i, "text": txt, "label": r.get(label_field, "")})
    else:
        with path.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if filter_label and str(obj.get(label_field, "")).strip() != filter_label:
                    continue
                txt = str(obj.get(text_field) or obj.get("reply") or obj.get("text") or obj.get("content") or "").strip()
                if txt:
                    rows.append({"idx": i, "uid": obj.get("uid", f"row_{i}"), "text": txt, "label": obj.get(label_field, "")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast CPU ONNX v17-lite auditor for external Tier-A candidates")
    ap.add_argument("--input", type=str, required=True, help="Input JSONL or CSV file")
    ap.add_argument("--text-field", type=str, default="text", help="Text field name (fallback: reply/text/content)")
    ap.add_argument("--label-field", type=str, default="label", help="Optional label field for --filter-label")
    ap.add_argument("--filter-label", type=str, default="", help="Keep only rows where label == filter_label (e.g. '1')")
    ap.add_argument("--onnx", type=str, default="onnx_v17_exp/yanwai-v17-lite/model.int8.onnx")
    ap.add_argument("--meta", type=str, default="checkpoints_v17_exp/yanwai-v17-lite/metadata.json")
    ap.add_argument("--vocab", type=str, default="checkpoints_v17_exp/yanwai-v17-lite/vocab.txt")
    ap.add_argument("--pt-ckpt", type=str, default="checkpoints_v17_exp/yanwai-v17-lite")
    ap.add_argument("--backend", type=str, default="auto", choices=("auto", "onnx", "pt"),
                    help="Inference backend: auto (ONNX if onnxruntime installed, else PyTorch CPU)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--low-thresh", type=float, default=0.25, help="Flag purported positive with any_host < low_thresh")
    ap.add_argument("--high-thresh", type=float, default=0.60, help="High-confidence hostile threshold")
    ap.add_argument("--out-json", type=str, default="", help="Optional output audit JSON path")
    ap.add_argument("--out-clean-jsonl", type=str, default="", help="Optional output JSONL keeping any_host >= low_thresh")
    args = ap.parse_args()

    t0 = time.monotonic()
    in_p = Path(args.input) if Path(args.input).is_absolute() else (REPO_ROOT / args.input)
    rows = load_rows(in_p, args.text_field, args.label_field, args.filter_label)
    if args.max_rows > 0:
        rows = rows[: args.max_rows]
    if not rows:
        print(f"No rows loaded from {in_p}", flush=True)
        return

    backend = args.backend
    if backend == "auto":
        try:
            import onnxruntime  # noqa: F401
            backend = "onnx"
        except ImportError:
            backend = "pt"

    surf_p = np.empty(len(rows), dtype=np.float32)
    impl_p = np.empty(len(rows), dtype=np.float32)
    sarc_p = np.empty(len(rows), dtype=np.float32)
    any_p = np.empty(len(rows), dtype=np.float32)
    flagged = 0

    if backend == "onnx":
        from zhtone.onnx_predictor import YanwaiOnnxPredictor

        pred = YanwaiOnnxPredictor(
            str(REPO_ROOT / args.onnx if not Path(args.onnx).is_absolute() else Path(args.onnx)),
            meta_path=str(REPO_ROOT / args.meta if not Path(args.meta).is_absolute() else Path(args.meta)),
            vocab_path=str(REPO_ROOT / args.vocab if not Path(args.vocab).is_absolute() else Path(args.vocab)),
            num_threads=max(1, min(4, int(args.num_threads))),
        )
        for i, r in enumerate(rows):
            res = pred.predict(r["text"], domain="standalone")
            sf = float(res["surface_hostile_probability"])
            im = float(res["implied_hostility_probability"])
            sc = float(res["sarcasm_probability"])
            surf_p[i] = sf
            impl_p[i] = im
            sarc_p[i] = sc
            any_p[i] = 1.0 - (1.0 - sf) * (1.0 - im)
            if res["flags"]["surface_hostile"] or res["flags"]["implied_hostility"]:
                flagged += 1
    else:
        import torch
        from zhtone.gemini_model import GeminiPredictor

        torch.set_num_threads(max(1, min(4, int(args.num_threads))))
        ckpt_p = Path(args.pt_ckpt) if Path(args.pt_ckpt).is_absolute() else (REPO_ROOT / args.pt_ckpt)
        pred = GeminiPredictor(ckpt_p, device="cpu")
        texts = [r["text"] for r in rows]
        _, s_arr, h_arr, f_arr = pred.score_batch(
            texts, [""] * len(texts), domain="standalone", batch_size=int(args.batch_size), return_surface=True
        )
        surf_p = np.asarray(f_arr, dtype=np.float32)
        impl_p = np.asarray(h_arr, dtype=np.float32)
        sarc_p = np.asarray(s_arr, dtype=np.float32)
        any_p = 1.0 - (1.0 - surf_p) * (1.0 - impl_p)
        th_sf = float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"])
        th_im = float(pred.meta["thresholds"]["hostility"]["standalone"]["balanced"])
        flagged = int(((surf_p >= th_sf) | (impl_p >= th_im)).sum())

    low_idx = [i for i in range(len(rows)) if any_p[i] < args.low_thresh]
    high_idx = [i for i in range(len(rows)) if any_p[i] >= args.high_thresh]
    summary = {
        "input": str(args.input),
        "backend": backend,
        "n_rows": len(rows),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "v17_lite_flagged_rate": round(flagged / len(rows), 4),
        "mean_surf": round(float(surf_p.mean()), 4),
        "mean_impl": round(float(impl_p.mean()), 4),
        "mean_any_host": round(float(any_p.mean()), 4),
        "mean_sarc": round(float(sarc_p.mean()), 4),
        "quantiles_any_host": {
            "p10": round(float(np.quantile(any_p, 0.10)), 4),
            "p25": round(float(np.quantile(any_p, 0.25)), 4),
            "p50": round(float(np.quantile(any_p, 0.50)), 4),
            "p75": round(float(np.quantile(any_p, 0.75)), 4),
            "p90": round(float(np.quantile(any_p, 0.90)), 4),
        },
        "below_low_thresh": {"thresh": args.low_thresh, "count": len(low_idx), "rate": round(len(low_idx) / len(rows), 4)},
        "above_high_thresh": {"thresh": args.high_thresh, "count": len(high_idx), "rate": round(len(high_idx) / len(rows), 4)},
        "low_score_samples": [
            {
                "idx": rows[i]["idx"],
                "any_host": round(float(any_p[i]), 4),
                "surf": round(float(surf_p[i]), 4),
                "impl": round(float(impl_p[i]), 4),
                "sarc": round(float(sarc_p[i]), 4),
                "text": rows[i]["text"][:100],
            }
            for i in sorted(low_idx, key=lambda k: float(any_p[k]))[:20]
        ],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "low_score_samples"}, ensure_ascii=False, indent=2))

    if args.out_json:
        op = Path(args.out_json) if Path(args.out_json).is_absolute() else (REPO_ROOT / args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_clean_jsonl:
        cp = Path(args.out_clean_jsonl) if Path(args.out_clean_jsonl).is_absolute() else (REPO_ROOT / args.out_clean_jsonl)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                if any_p[i] >= args.low_thresh:
                    f.write(
                        json.dumps(
                            {
                                **r,
                                "v17_lite_any_host": round(float(any_p[i]), 4),
                                "v17_lite_surf": round(float(surf_p[i]), 4),
                                "v17_lite_impl": round(float(impl_p[i]), 4),
                                "v17_lite_sarc": round(float(sarc_p[i]), 4),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    main()
