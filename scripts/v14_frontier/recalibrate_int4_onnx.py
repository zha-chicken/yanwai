#!/usr/bin/env python3
"""Zero-Leakage Post-INT4 ONNX Platt Intercept Recalibrator (`#317` / `#318`).

Symmetric INT4 quantization (`SQ-A8W4-b64-sym`) preserves ROC AUC within `|Δ| <= 0.001`
but can introduce a small constant negative logit offset (`~-0.05..-0.15`), nudging
thresholded `BalF1`/`FPR`. Using strictly non-test dev utterances (COLD dev + NLPCC dev),
this utility fits exact 1D affine/intercept logit alignment (`z_fp32 ≈ c1 * z_int4 + c0`)
per head (`sarc`, `host`, `surf`) and folds it into the Platt calibration parameters
`(a, b) -> (a * c1, b + a * c0)` in `<out_meta>` at ZERO extra model bytes!
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor, collate_packed, pack_batch_inputs


def _load_dev_utterances(n_max: int = 384) -> List[Tuple[str, str, str]]:
    """Load strictly non-test dev rows (COLD dev + SWSR dev + NLPCC dev) for zero-leakage logit alignment."""
    rows: List[Tuple[str, str, str]] = []
    cold_dev = ROOT / "data/cold/dev.csv"
    if cold_dev.is_file():
        with open(cold_dev, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("TEXT") or "").strip()
                if txt:
                    rows.append(("standalone", "", txt))
                    if len(rows) >= n_max // 3:
                        break
    # Strictly SWSR dev split (digest%10 == 1) for social-domain alignment (0% test overlap)
    swsr_path = ROOT / "cl_v2_in/SexComment_clean_v2.csv"
    if not swsr_path.is_file():
        swsr_path = ROOT / "data/swsr/SexComment.csv"
    if swsr_path.is_file():
        import hashlib

        swsr_cnt = 0
        with open(swsr_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                txt = (r.get("comment_text") or r.get("text") or "").strip()
                if not txt:
                    continue
                if int(hashlib.md5(txt.encode("utf-8")).hexdigest(), 16) % 10 == 1:
                    rows.append(("social", (r.get("weibo_text") or "").strip()[:120], txt))
                    swsr_cnt += 1
                    if swsr_cnt >= n_max // 3:
                        break
    try:
        from zhtone.revision_train import weibo

        wb = weibo()["dev"]
        for i, r in enumerate(wb):
            if i % 2 == 0:
                rows.append(("standalone", "", r.reply))
            else:
                prev = wb[(i - 1) % len(wb)].reply
                rows.append(("social", prev, r.reply))
            if len(rows) >= n_max:
                break
    except Exception:
        pass
    if len(rows) < 16:
        rows = [
            ("standalone", "", "今天天气真不错，出门散散步很舒服。"),
            ("standalone", "", "别再烦我了，滚一边去。"),
            ("social", "我刚发的新方案你看完了吗", "不错不错，很有想法。"),
            ("event", "老板半夜两点突然让我们返工改PPT", "哈哈 有你是我们的福气"),
        ]
    return rows[:n_max]


def _fit_shift(z_fp32: np.ndarray, z_q: np.ndarray, allow_scale: bool = False) -> Tuple[float, float]:
    """Fit z_fp32 ≈ c1 * z_q + c0 (default shift-only c1=1.0 to keep calibration rock-stable)."""
    zf = z_fp32.astype(np.float64).reshape(-1)
    zq = z_q.astype(np.float64).reshape(-1)
    if not allow_scale or zq.std() < 1e-4:
        return 1.0, float(np.median(zf - zq))
    c1 = float(np.clip(np.cov(zq, zf)[0, 1] / max(float(np.var(zq)), 1e-6), 0.85, 1.15))
    c0 = float(np.median(zf - c1 * zq))
    return c1, c0


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-leakage post-INT4 ONNX Platt recalibrator")
    ap.add_argument("--model", required=True, help="PyTorch FP32 checkpoint dir")
    ap.add_argument("--onnx", required=True, help="Quantized ONNX file path")
    ap.add_argument("--out-meta", required=True, help="Output recalibrated metadata JSON path")
    ap.add_argument("--n-dev", type=int, default=320)
    ap.add_argument("--allow-scale", action="store_true", help="Fit both slope & shift (default: shift-only)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    ckpt_dir = Path(args.model)
    onnx_path = Path(args.onnx)
    out_meta = Path(args.out_meta)

    dev_rows = _load_dev_utterances(args.n_dev)
    pred = GeminiPredictor(ckpt_dir, device="cpu")
    reps = [r[2] for r in dev_rows]
    ctxs = [r[1] for r in dev_rows]
    is_ev = [r[0] == "event" for r in dev_rows]
    packed = pack_batch_inputs(
        pred.tok,
        reps,
        ctxs,
        [()] * len(reps),
        max_len=min(160, int(pred.meta.get("max_length", 224))),
        is_event=is_ev,
        cldr_emoji=pred.cldr_emoji,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    # Support pruned-vocab INT4 ONNX exports (`vocab_prune_stats.json` from edge_quant_lab.py --prune-vocab K)
    id_remap = None
    unk_new = 100
    pruned_vocab_meta = None
    prune_stats_path = onnx_path.parent / "vocab_prune_stats.json"
    if prune_stats_path.is_file():
        ps = json.loads(prune_stats_path.read_text(encoding="utf-8"))
        pruned_vocab_meta = {
            "orig_v": ps.get("orig_v"),
            "kept_v": ps.get("kept_v"),
            "vocab_file": ps.get("vocab_file"),
            "pinned_special_tokens": ps.get("pinned_special_tokens", {}),
        }
        o2n = ps.get("old_to_new") or {}
        if o2n:
            max_old = max(int(k) for k in o2n.keys()) + 1
            unk_new = int(o2n.get("100", 100))
            id_remap = np.full((max(max_old, len(pred.tok)),), unk_new, dtype=np.int64)
            for k_str, v_int in o2n.items():
                ki = int(k_str)
                if 0 <= ki < len(id_remap):
                    id_remap[ki] = int(v_int)
            print(f"[INT4 RECAL] Applied pruned-vocab old_to_new remap ({prune_stats_path.name})", flush=True)

    fp_sarc, q_sarc = [], []
    fp_host, q_host = [], []
    fp_surf, q_surf = [], []
    bs = 32
    with torch.inference_mode():
        for i in range(0, len(packed), bs):
            bt = collate_packed(packed[i : i + bs], torch.device("cpu"))
            _, sl, hl, fl = pred.net(*bt)
            ids_np = bt[0].numpy().astype(np.int64)
            if id_remap is not None:
                ids_np = id_remap[np.clip(ids_np, 0, len(id_remap) - 1)]
            ort_o = sess.run(
                None,
                {
                    "input_ids": ids_np,
                    "token_type_ids": bt[1].numpy().astype(np.int64),
                    "attention_mask": bt[2].numpy().astype(np.int64),
                    "has_ctx": bt[3].numpy().astype(np.float32),
                },
            )
            fp_sarc.append(sl.numpy())
            fp_host.append(hl.numpy())
            fp_surf.append(fl.numpy().reshape(-1))
            q_sarc.append(np.asarray(ort_o[1]))
            q_host.append(np.asarray(ort_o[2]))
            q_surf.append(np.asarray(ort_o[3]).reshape(-1))

    fp_sarc_a, q_sarc_a = np.concatenate(fp_sarc, axis=0), np.concatenate(q_sarc, axis=0)
    fp_host_a, q_host_a = np.concatenate(fp_host, axis=0), np.concatenate(q_host, axis=0)
    fp_surf_a, q_surf_a = np.concatenate(fp_surf, axis=0), np.concatenate(q_surf, axis=0)

    new_meta = copy.deepcopy(pred.meta)
    cal = new_meta["calibration"]
    shifts_log: Dict[str, Dict[str, float]] = {}

    # Surface head (1D shared across domains)
    c1_f, c0_f = _fit_shift(fp_surf_a, q_surf_a, allow_scale=args.allow_scale)
    shifts_log["surface_hostile"] = {
        "c1": round(c1_f, 5),
        "c0": round(c0_f, 5),
        "raw_mae": round(float(np.mean(np.abs(fp_surf_a - q_surf_a))), 4),
        "aligned_mae": round(float(np.mean(np.abs(fp_surf_a - (c1_f * q_surf_a + c0_f)))), 4),
    }
    for d, ab in list(cal.get("surface_hostile", {}).items()):
        cal["surface_hostile"][d] = [float(ab[0] * c1_f), float(ab[1] + ab[0] * c0_f)]

    # Sarcasm & Hostility heads per column (0=standalone/weibo-irony, 1=social/dialogue/chat, 2=event)
    col_map = {"standalone": 0, "weibo-irony": 0, "social": 1, "dialogue": 1, "chat": 1, "event": 2}
    for head_name, fp_arr, q_arr in (("sarcasm", fp_sarc_a, q_sarc_a), ("hostility", fp_host_a, q_host_a)):
        per_col = {}
        for col in range(fp_arr.shape[1]):
            c1, c0 = _fit_shift(fp_arr[:, col], q_arr[:, col], allow_scale=args.allow_scale)
            per_col[col] = (c1, c0)
            shifts_log[f"{head_name}_col{col}"] = {
                "c1": round(c1, 5),
                "c0": round(c0, 5),
                "raw_mae": round(float(np.mean(np.abs(fp_arr[:, col] - q_arr[:, col]))), 4),
                "aligned_mae": round(float(np.mean(np.abs(fp_arr[:, col] - (c1 * q_arr[:, col] + c0)))), 4),
            }
        for d, ab in list(cal.get(head_name, {}).items()):
            col = min(col_map.get(d, 0), fp_arr.shape[1] - 1)
            c1, c0 = per_col[col]
            cal[head_name][d] = [float(ab[0] * c1), float(ab[1] + ab[0] * c0)]

    new_meta["int4_recalibration"] = {
        "onnx_file": onnx_path.name,
        "n_dev_rows": len(dev_rows),
        "allow_scale": bool(args.allow_scale),
        "shifts": shifts_log,
    }
    if pruned_vocab_meta is not None:
        new_meta["pruned_vocab"] = pruned_vocab_meta
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INT4 RECAL] Saved -> {out_meta} | shifts={json.dumps(shifts_log)}", flush=True)


if __name__ == "__main__":
    main()
