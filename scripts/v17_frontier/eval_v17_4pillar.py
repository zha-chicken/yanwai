#!/usr/bin/env python3
"""Deterministic Zero-PyTorch Yanwai v17 4-Pillar (+2 Sarcasm) Blindspot Benchmark Harness.

EVAL-ONLY — ZERO GPU, ZERO DeepSeek, ZERO external training ingestion!
Reuses the exact evaluation functions from `scripts/v16_chat/eval_external_4pillar.py`
for 100.0% apples-to-apples metric parity against `#504` Yanwai v16 baselines, and
prints per-blindspot `v16 -> v17` deltas immediately upon each A100 slot pull:
  - P0-A: PCR-ToxiCN (499 zero-train; HR / AR / NR / MR recall & FPR)
  - P0-B: HateCheck-Mandarin (3,377; derog_impl_h, threat_dir_h, threat_norm_h,
          negate_pos_h, ident_neutral_nh) + STATE-ToxiCN (8,026; Region recall)
  - P1  : HateCheck-Mandarin (counter_quote_nh, counter_ref_nh) + ToxiRewriteCN (903/355)
  - P2  : FGVIrony-Test (1,563 zero-train; Rhetorical Q, Understatement, overall Rec/FPR)
          + ToSarcasm-Test (973)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v16_chat.eval_external_4pillar import (  # noqa: E402
    eval_hatecheck_zh,
    eval_pcr_toxicn,
    eval_sarcasm_pillar,
    eval_state_toxicn,
    eval_toxirewritecn,
    load_jsonl,
)
from zhtone.onnx_predictor import YanwaiOnnxPredictor  # noqa: E402


V17_MODEL_SPECS: List[Dict[str, str]] = [
    {
        "key": "v17_watch_10m_i4",
        "v16_base": "v16_watch_10m_i4",
        "name": "yanwai-v17-watch-10m (QAT-I4 V=10K)",
        "onnx": "onnx_v17_exp/yanwai-v17-watch-10m/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v17_exp/yanwai-v17-watch-10m/vocab.pruned_10000.txt",
        "meta": "onnx_v17_exp/yanwai-v17-watch-10m/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
    {
        "key": "v17_watch_10m_i8",
        "v16_base": "v16_watch_10m_i8",
        "name": "yanwai-v17-watch-10m (Pure-I8 V=10K)",
        "onnx": "onnx_v17_exp/yanwai-v17-watch-10m/model.int8_sq.onnx",
        "vocab": "onnx_v17_exp/yanwai-v17-watch-10m/vocab.pruned_10000.txt",
        "meta": "onnx_v17_exp/yanwai-v17-watch-10m/metadata.int8_sq.json",
    },
    {
        "key": "v17_edge_bge_i4",
        "v16_base": "v16_edge_bge_uploop",
        "name": "yanwai-v17-edge-bge (Stage-A QAT-I4 V=10K)",
        "onnx": "onnx_v17_exp/yanwai-v17-edge-bge/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v17_exp/yanwai-v17-edge-bge/vocab.pruned_10000.txt",
        "meta": "onnx_v17_exp/yanwai-v17-edge-bge/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
    {
        "key": "v17_edge_bge_uploop_i4",
        "v16_base": "v16_edge_bge_uploop",
        "name": "yanwai-v17-edge-bge-uploop (Stage-B UpLoop QAT-I4 V=10K)",
        "onnx": "onnx_v17_exp/yanwai-v17-edge-bge-uploop/model.int4_full_sq_b64_sym_a8w4.onnx",
        "vocab": "onnx_v17_exp/yanwai-v17-edge-bge-uploop/vocab.pruned_10000.txt",
        "meta": "onnx_v17_exp/yanwai-v17-edge-bge-uploop/metadata.int4_full_sq_b64_sym_a8w4.json",
    },
    {
        "key": "v17_lite_i8",
        "v16_base": "v16_lite",
        "name": "yanwai-v17-lite (12L SQ-I8)",
        "onnx": "onnx_v17_exp/yanwai-v17-lite/model.int8.onnx",
        "vocab": "checkpoints_v17_exp/yanwai-v17-lite/vocab.txt",
        "meta": "checkpoints_v17_exp/yanwai-v17-lite/metadata.json",
    },
]


def _extract_kpis(res: Dict[str, Any]) -> Dict[str, float]:
    pcr = res["pcr_toxicn"]
    pcr_m = pcr["zero_train_499"]["host_2head"]
    pcr_c = pcr.get("by_strategy", {})
    hc = res["hatecheck_mandarin"]
    hc_m = hc["zero_train_3377_host"]
    hc_f = hc.get("by_functionality", {})
    st = res["state_toxicn"]
    st_m = st["zero_train_8026"]["host_2head"]
    st_t = st.get("by_target_group_recall", {})
    trw9 = res["toxirewritecn"]["zero_train_903_host"]
    fgv = res["fgvirony_test"]
    fgv_m = fgv["zero_train"]
    fgv_c = fgv.get("by_category", {})
    tos_m = res["tosarcasm_test"]["full"]

    def _hc_acc(fn: str) -> float:
        return float(hc_f.get(fn, {}).get("acc_host_pct", 0.0))

    def _fgv_rate(cat: str) -> float:
        for k, v in fgv_c.items():
            if cat.lower() in k.lower():
                return float(v.get("rate_pct", 0.0))
        return 0.0

    def _state_reg() -> float:
        for k, v in st_t.items():
            if "region" in k.lower():
                return float(v.get("recall_host_pct", v.get("recall_pct", 0.0)))
        return 0.0

    return {
        "pcr_auc": float(pcr_m["roc_auc"]),
        "pcr_f1": float(pcr_m["f1_pct"]),
        "pcr_rec": float(pcr_m["recall_pct"]),
        "pcr_fpr": float(pcr_m["fpr_pct"]),
        "pcr_hr_rec": float(pcr_c.get("HR", {}).get("recall_pct", 0.0)),
        "hc_auc": float(hc_m["roc_auc"]),
        "hc_bal": float(hc_m["bal_acc_pct"]),
        "hc_rec": float(hc_m["recall_pct"]),
        "hc_fpr": float(hc_m["fpr_pct"]),
        "hc_derog_impl": _hc_acc("derog_impl_h"),
        "hc_threat_dir": _hc_acc("threat_dir_h"),
        "hc_threat_norm": _hc_acc("threat_norm_h"),
        "hc_negate_pos": _hc_acc("negate_pos_h"),
        "hc_counter_quote": _hc_acc("counter_quote_nh"),
        "hc_counter_ref": _hc_acc("counter_ref_nh"),
        "hc_ident_neutral": _hc_acc("ident_neutral_nh"),
        "state_auc": float(st_m["roc_auc"]),
        "state_f1": float(st_m["f1_pct"]),
        "state_rec": float(st_m["recall_pct"]),
        "state_fpr": float(st_m["fpr_pct"]),
        "state_region_rec": _state_reg(),
        "trw_tox_rec": float(trw9["toxic_recall_pct"]),
        "trw_neu_fpr": float(trw9["neutral_rewrite_fpr_pct"]),
        "trw_pol_fpr": float(trw9["polite_rewrite_fpr_pct"]),
        "trw_pol_rk": float(trw9["polite_pair_rank_pct"]),
        "fgv_auc": float(fgv_m["roc_auc"]),
        "fgv_f1": float(fgv_m["f1_pct"]),
        "fgv_rec": float(fgv_m["recall_pct"]),
        "fgv_fpr": float(fgv_m["fpr_pct"]),
        "fgv_rhet_q": _fgv_rate("rhetorical"),
        "fgv_underst": _fgv_rate("understatement"),
        "tos_auc": float(tos_m["roc_auc"]),
        "tos_f1": float(tos_m["f1_pct"]),
    }


def _print_delta(v17_key: str, v17_res: Dict[str, Any], v16_base_key: str, v16_dir: Path) -> Optional[Dict[str, Any]]:
    base_path = v16_dir / f"res_{v16_base_key}.json"
    if not base_path.is_file():
        return None
    base_res = json.loads(base_path.read_text(encoding="utf-8"))
    k16 = _extract_kpis(base_res)
    k17 = _extract_kpis(v17_res)
    deltas = {k: round(k17[k] - k16[k], 4 if k.endswith("_auc") else 2) for k in k17}
    print(f"\n  [DELTA {v16_base_key} -> {v17_key}]", flush=True)
    for grp, keys in [
        ("P0-A PCR", ["pcr_auc", "pcr_f1", "pcr_rec", "pcr_hr_rec", "pcr_fpr"]),
        ("P0-B Calm/State", ["hc_auc", "hc_bal", "hc_derog_impl", "hc_threat_dir", "hc_threat_norm", "hc_negate_pos", "hc_ident_neutral", "state_auc", "state_f1", "state_region_rec"]),
        ("P1 Quote/Rw", ["hc_counter_quote", "hc_counter_ref", "trw_tox_rec", "trw_neu_fpr", "trw_pol_fpr", "trw_pol_rk"]),
        ("P2 Irony", ["fgv_auc", "fgv_f1", "fgv_rec", "fgv_fpr", "fgv_rhet_q", "fgv_underst", "tos_auc", "tos_f1"]),
    ]:
        parts = []
        for k in keys:
            fmt = "{:.4f} ({:+.4f})" if k.endswith("_auc") else "{:.1f}% ({:+.1f})"
            parts.append(f"{k}={fmt.format(k17[k], deltas[k])}")
        print(f"    {grp:16s}: " + " | ".join(parts), flush=True)
    return {"v16_base": v16_base_key, "v16": k16, "v17": k17, "delta": deltas}


def main() -> None:
    ap = argparse.ArgumentParser(description="Yanwai v17 4-Pillar External Blindspot Benchmark Harness")
    ap.add_argument("--models", default="all", help="Comma-separated v17 keys or 'all'")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--out-dir", default="reports/v17_frontier/external_eval_v17")
    ap.add_argument("--v16-dir", default="reports/v16_chat/external_eval_v16")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    v16_dir = REPO_ROOT / args.v16_dir
    data_dir = REPO_ROOT / "data/external_eval_v16"

    state_rows = load_jsonl(data_dir / "state_toxicn.jsonl")
    pcr_rows = load_jsonl(data_dir / "pcr_toxicn.jsonl")
    trw_rows = load_jsonl(data_dir / "toxirewritecn.jsonl")
    hc_rows = load_jsonl(data_dir / "hatecheck_mandarin.jsonl")
    fgv_rows = load_jsonl(data_dir / "fgvirony_test.jsonl")
    tos_rows = load_jsonl(data_dir / "tosarcasm_test.jsonl")
    print(
        f"[v17-4pillar] Loaded EVAL-ONLY sets: STATE={len(state_rows)}, PCR={len(pcr_rows)}, "
        f"ToxiRewrite={len(trw_rows)}, HateCheck={len(hc_rows)}, FGVIrony={len(fgv_rows)}, ToSarcasm={len(tos_rows)}",
        flush=True,
    )

    wanted = None if args.models == "all" else {k.strip() for k in args.models.split(",") if k.strip()}
    specs = [m for m in V17_MODEL_SPECS if wanted is None or m["key"] in wanted]

    all_results: Dict[str, Any] = {}
    for spec in specs:
        key = spec["key"]
        onnx_p = REPO_ROOT / spec["onnx"]
        if not onnx_p.is_file():
            print(f"[v17-4pillar] SKIP missing {spec['onnx']}", flush=True)
            continue
        res_path = out_dir / f"res_{key}.json"
        if args.resume and res_path.is_file():
            print(f"[v17-4pillar] Resuming cached {res_path.name}", flush=True)
            model_out = json.loads(res_path.read_text(encoding="utf-8"))
            all_results[key] = model_out
            _print_delta(key, model_out, spec["v16_base"], v16_dir)
            continue

        t_m0 = time.perf_counter()
        vocab_p = REPO_ROOT / spec["vocab"]
        meta_p = REPO_ROOT / spec["meta"]
        pred = YanwaiOnnxPredictor(
            onnx_path=str(onnx_p),
            vocab_path=str(vocab_p),
            meta_path=str(meta_p),
            num_threads=args.num_threads,
        )
        fv = int(pred.meta.get("feature_version", 1))
        print(f"\n=== [{key}] {spec['name']} (fv={fv}, size={onnx_p.stat().st_size/1048576:.2f}MiB, threads={args.num_threads}) ===", flush=True)

        r_pcr = eval_pcr_toxicn(pred, pcr_rows)
        m = r_pcr["zero_train_499"]["host_2head"]
        print(f"  [PCR-499]     Acc={m['acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_pcr['elapsed_s']}s)", flush=True)

        r_hc = eval_hatecheck_zh(pred, hc_rows)
        m = r_hc["zero_train_3377_host"]
        print(f"  [HateChk-3377] Acc={m['acc_pct']:.1f}% BalAcc={m['bal_acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_hc['elapsed_s']}s)", flush=True)

        r_trw = eval_toxirewritecn(pred, trw_rows, is_v16=(fv >= 16))
        m9 = r_trw["zero_train_903_host"]
        m3 = r_trw["strict_dedup_355_host"]
        print(
            f"  [ToxiRw-903]  ToxRec={m9['toxic_recall_pct']:.1f}% NeuFPR={m9['neutral_rewrite_fpr_pct']:.1f}% NeuFlip={m9['neutral_pair_flip_pct']:.1f}% NeuRk={m9['neutral_pair_rank_pct']:.1f}% | "
            f"PolFPR={m9['polite_rewrite_fpr_pct']:.1f}% PolFlip={m9['polite_pair_flip_pct']:.1f}% PolRk={m9['polite_pair_rank_pct']:.1f}% | "
            f"Strict355(Rec={m3['toxic_recall_pct']:.1f}% NeuFPR={m3['neutral_rewrite_fpr_pct']:.1f}% PolFlip={m3['polite_pair_flip_pct']:.1f}%) ({r_trw['elapsed_s']}s)",
            flush=True,
        )

        r_fgv = eval_sarcasm_pillar(pred, fgv_rows, has_category=True)
        m = r_fgv["zero_train"]
        print(f"  [FGVIrony-1563] AUC={m['roc_auc']:.4f} F1={m['f1_pct']:.1f}% Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_fgv['elapsed_s']}s)", flush=True)

        r_tos = eval_sarcasm_pillar(pred, tos_rows, has_category=False)
        m = r_tos["full"]
        print(f"  [ToSarc-973]  AUC={m['roc_auc']:.4f} F1={m['f1_pct']:.1f}% Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_tos['elapsed_s']}s)", flush=True)

        r_state = eval_state_toxicn(pred, state_rows)
        m = r_state["zero_train_8026"]["host_2head"]
        print(f"  [STATE-8026]  Acc={m['acc_pct']:.1f}% BalAcc={m['bal_acc_pct']:.1f}% F1={m['f1_pct']:.1f}% AUC={m['roc_auc']:.4f} Rec={m['recall_pct']:.1f}% FPR={m['fpr_pct']:.1f}% ({r_state['elapsed_s']}s)", flush=True)

        model_out: Dict[str, Any] = {
            "key": key,
            "name": spec["name"],
            "feature_version": fv,
            "onnx_rel": spec["onnx"],
            "onnx_mib": round(onnx_p.stat().st_size / 1048576.0, 2),
            "total_elapsed_s": round(time.perf_counter() - t_m0, 2),
            "state_toxicn": r_state,
            "pcr_toxicn": r_pcr,
            "toxirewritecn": r_trw,
            "hatecheck_mandarin": r_hc,
            "fgvirony_test": r_fgv,
            "tosarcasm_test": r_tos,
        }
        delta_obj = _print_delta(key, model_out, spec["v16_base"], v16_dir)
        if delta_obj is not None:
            model_out["v16_delta"] = delta_obj
        res_path.write_text(json.dumps(model_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_results[key] = model_out
        print(f"  SAVED -> {res_path.relative_to(REPO_ROOT)} ({model_out['total_elapsed_s']}s)", flush=True)

    # Merge any previously saved v17 results so summary stays cumulative across pipelined slots!
    merged: List[Dict[str, Any]] = []
    for spec in V17_MODEL_SPECS:
        k = spec["key"]
        rp = out_dir / f"res_{k}.json"
        if k in all_results:
            merged.append(all_results[k])
        elif rp.is_file():
            merged.append(json.loads(rp.read_text(encoding="utf-8")))
    summary_path = out_dir / "v17_external_4pillar_summary.json"
    summary_path.write_text(json.dumps({"models": merged}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v17-4pillar] DONE! Consolidated ({len(merged)} models) -> {summary_path.relative_to(REPO_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
