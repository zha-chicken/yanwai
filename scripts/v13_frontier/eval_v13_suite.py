#!/usr/bin/env python3
"""Universal 7-Suite Apples-to-Apples Evaluator for Yanwai v13 Frontier Models.

Imports EVERY scoring function verbatim from `scripts/colab_v12/eval_v12_suite.py` (ZERO metric
divergence!) and auto-dispatches checkpoint loading by `metadata.json["arch_family"]`:
  - `v13_llm_pragmatics` -> `LLMPragmaticsPredictor` (Qwen3-4B / Qwen3-Embedding-4B / Qwen3-1.7B / Qwen3-0.6B)
  - `v13_early_fusion`   -> `EarlyFusionPredictor` (Layer-0 Early-Fusion BERT/LERT/MiniRBT/DeBERTa/GTE)
  - default              -> `GeminiPredictor`

Reports deltas directly against our verified **v12 Champions** (`yanwai-v12` 24L, `yanwai-v12-lite-c2`,
`yanwai-v12-mini`, `yanwai-v12-tiny-h288`) so Go/Kill decisions are 100% scientifically transparent!
Saves to `reports/v13_exp/<name>_metrics.json` & `reports/v13_exp/<name>_audit.txt`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from scripts.colab_v12.eval_v12_suite import (
    ALL_SUITES,
    QUICK_SUITES,
    eval_cold_suite,
    eval_diag31,
    eval_im8,
    eval_probes31,
    eval_sccd_suite,
    eval_suite_h,
    eval_toxicloak_suite,
)

# Verified Yanwai v12 Champion Baselines (from reports/v12_exp/V12_CHAMPIONSHIP_REPORT.md)
V12_CHAMPIONS: dict[str, dict[str, Any]] = {
    "24l": {
        "name": "yanwai-v12 (24L)",
        "cold_auc": 0.9039, "cold_f1": 0.6736, "cold_bal_fpr": 0.058, "cold_ab_fpr": 0.186, "cold_con_fpr": 0.015,
        "sccd_auc": 0.8581, "sccd_exp": 0.8707, "sccd_imp": 0.7653, "sccd_bal_r": 0.302, "sccd_bal_f1": 0.434,
        "sccd_tpr5": 0.406, "sccd_sess_auc": 0.9566, "sccd_sess_f1": 0.9031,
        "cloak_full_base": 0.8168, "cloak_full_h_kw": 0.7869, "cloak_full_e_kw": 0.8139,
        "cloak_su_base": 0.8021, "cloak_su_h_kw": 0.7638,
        "suite_h_tp": 21, "suite_h_fp": 0, "suite_h_auc": 0.998, "suite_h_sarc_tp": 13, "im8": 8, "probes31": 31,
    },
    "lite": {
        "name": "yanwai-v12-lite-c2 (12L)",
        "cold_auc": 0.9101, "cold_f1": 0.6950, "cold_bal_fpr": 0.060, "cold_ab_fpr": 0.198, "cold_con_fpr": 0.014,
        "sccd_auc": 0.8530, "sccd_exp": 0.8667, "sccd_imp": 0.7518, "sccd_bal_r": 0.275, "sccd_bal_f1": 0.416,
        "sccd_tpr5": 0.409, "sccd_sess_auc": 0.9547, "sccd_sess_f1": 0.9118,
        "cloak_full_base": 0.8128, "cloak_full_h_kw": 0.7798, "cloak_full_e_kw": 0.8079,
        "cloak_su_base": 0.8027, "cloak_su_h_kw": 0.7567,
        "suite_h_tp": 22, "suite_h_fp": 2, "suite_h_auc": 0.946, "suite_h_sarc_tp": 14, "im8": 8, "probes31": 31,
    },
    "mini": {
        "name": "yanwai-v12-mini (6L rbt6)",
        "cold_auc": 0.8956, "cold_f1": 0.6401, "cold_bal_fpr": 0.057, "cold_ab_fpr": 0.178, "cold_con_fpr": 0.015,
        "sccd_auc": 0.8424, "sccd_exp": 0.8555, "sccd_imp": 0.7457, "sccd_bal_r": 0.255, "sccd_bal_f1": 0.381,
        "sccd_tpr5": 0.365, "sccd_sess_auc": 0.9584, "sccd_sess_f1": 0.9084,
        "cloak_full_base": 0.7902, "cloak_full_h_kw": 0.7531, "cloak_full_e_kw": 0.7843,
        "cloak_su_base": 0.7801, "cloak_su_h_kw": 0.7304,
        "suite_h_tp": 22, "suite_h_fp": 2, "suite_h_auc": 0.955, "suite_h_sarc_tp": 14, "im8": 8, "probes31": 29,
    },
    "tiny": {
        "name": "yanwai-v12-tiny-h288 (6L)",
        "cold_auc": 0.8585, "cold_f1": 0.5980, "cold_bal_fpr": 0.052, "cold_ab_fpr": 0.153, "cold_con_fpr": 0.014,
        "sccd_auc": 0.7984, "sccd_exp": 0.8102, "sccd_imp": 0.7118, "sccd_bal_r": 0.169, "sccd_bal_f1": 0.274,
        "sccd_tpr5": 0.284, "sccd_sess_auc": 0.9299, "sccd_sess_f1": 0.8789,
        "cloak_full_base": 0.7474, "cloak_full_h_kw": 0.7074, "cloak_full_e_kw": 0.7468,
        "cloak_su_base": 0.7553, "cloak_su_h_kw": 0.6982,
        "suite_h_tp": 20, "suite_h_fp": 3, "suite_h_auc": 0.938, "suite_h_sarc_tp": 10, "im8": 8, "probes31": 30,
    },
}


def load_any_predictor(model_dir: str | Path, device: str = "auto", base_override: str | None = None):
    p = Path(model_dir)
    meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
    fam = meta.get("arch_family", "gemini")
    if fam == "v13_llm_pragmatics":
        from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor

        return LLMPragmaticsPredictor(p, device=device, base_override=base_override)
    if fam == "v13_early_fusion":
        from scripts.v13_frontier.early_fusion_model import EarlyFusionPredictor

        return EarlyFusionPredictor(p, device=device)
    from zhtone.gemini_model import GeminiPredictor

    return GeminiPredictor(str(p), device=device)


def format_v13_report(results: dict[str, Any], base_tier: str) -> str:
    b = V12_CHAMPIONS[base_tier]
    lines: list[str] = []
    lines.append("=" * 116)
    lines.append(
        f"YANWAI V13 FRONTIER AUDIT: {results['name']} | arch={results['arch_family']} | "
        f"params={results['params_m']:.2f}M | baseline={b['name']}"
    )
    lines.append("=" * 116)
    th = results["thresholds"]
    lines.append(
        f"Thresholds: th_surf(st/so/con)={th['surf_st']:.3f}/{th['surf_so']:.3f}/{th['surf_con']:.3f} | "
        f"th_host(st/so/ev)={th['host_st']:.3f}/{th['host_so']:.3f}/{th['host_ev']:.3f}"
    )
    lines.append("")
    lines.append(f"--- FRONTIER DELTA SUMMARY (vs {b['name']}) ---")
    lines.append(f"{'Metric':34s} | {'v13':>10s} | {'v12 Champ':>10s} | {'Delta':>10s}")
    lines.append("-" * 74)

    def _row(label: str, cur, ref, pct: bool = False, dec: int = 4, frac_denom: int | None = None):
        if cur is None:
            return
        if frac_denom is not None:
            s_c = f"{cur}/{frac_denom}"
            s_r = f"{ref}/{frac_denom}"
            s_d = f"{cur - ref:+d}"
        elif pct:
            s_c = f"{cur * 100:.1f}%"
            s_r = f"{ref * 100:.1f}%"
            s_d = f"{(cur - ref) * 100:+.1f}pp"
        else:
            s_c = f"{cur:.{dec}f}"
            s_r = f"{ref:.{dec}f}"
            s_d = f"{cur - ref:+.{dec}f}"
        lines.append(f"{label:34s} | {s_c:>10s} | {s_r:>10s} | {s_d:>10s}")

    if "cold" in results:
        c = results["cold"]
        _row("COLD AUC", c["auc_any"], b["cold_auc"])
        _row("COLD Bal F1", c["bal_f1"], b["cold_f1"])
        _row("COLD Bal FPR (lower)", c["bal_fpr"], b["cold_bal_fpr"], pct=True)
        _row("COLD anti_bias FPR (lower)", c["fpr_anti_bias"], b["cold_ab_fpr"], pct=True)
        _row("COLD Con FPR (lower)", c["con_fpr"], b["cold_con_fpr"], pct=True)

    if "sccd" in results:
        s = results["sccd"]["modes"]["social_thread"]
        _row("SCCD(so) CommAUC", s["comm_auc_any"], b["sccd_auc"])
        _row("SCCD(so) Exp AUC", s["exp_auc_any"], b["sccd_exp"])
        _row("SCCD(so) Imp AUC", s["imp_auc_any"], b["sccd_imp"])
        _row("SCCD(so) Bal Recall", s["bal_recall"], b["sccd_bal_r"], pct=True)
        _row("SCCD(so) Bal F1", s["bal_f1"], b["sccd_bal_f1"], pct=True)
        _row("SCCD(so) TPR@5%FPR", s["tpr_at_fpr_5pct"], b["sccd_tpr5"], pct=True)
        _row("SCCD(so) SessT10 AUC", s["sess_t10_auc"], b["sccd_sess_auc"])
        _row("SCCD(so) SessT10 F1", s["sess_t10_f1"], b["sccd_sess_f1"])

    if "toxicloak" in results:
        tf = results["toxicloak"]["slices"]["full"]["variants"]
        tu = results["toxicloak"]["slices"]["strict_unseen"]["variants"]
        _row("ToxiCloak(full) base AUC", tf["base"]["auc"], b["cloak_full_base"])
        _row("ToxiCloak(full) h_kw AUC", tf["h_kw"]["auc"], b["cloak_full_h_kw"])
        _row("ToxiCloak(full) e_kw AUC", tf["e_kw"]["auc"], b["cloak_full_e_kw"])
        _row("ToxiCloak(unseen) base AUC", tu["base"]["auc"], b["cloak_su_base"])
        _row("ToxiCloak(unseen) h_kw AUC", tu["h_kw"]["auc"], b["cloak_su_h_kw"])

    if "suite_h" in results:
        h = results["suite_h"]
        _row("Suite H Hostility TP", h["host_tp"], b["suite_h_tp"], frac_denom=22)
        _row("Suite H Hostility FP (lower)", h["host_fp"], b["suite_h_fp"], frac_denom=22)
        _row("Suite H ROC AUC", h["host_roc_auc"], b["suite_h_auc"], dec=3)
        _row("Suite H Sarcasm TP", h["sarc_tp_ironic"], b["suite_h_sarc_tp"], frac_denom=14)

    if "im8" in results:
        _row("IM 8 Scenarios", results["im8"]["passed"], b["im8"], frac_denom=8)
    if "probes31" in results:
        _row("31P Blind Probes", results["probes31"]["passed"], b["probes31"], frac_denom=31)
    if "diag31" in results:
        d31 = results["diag31"]
        d31_str = f"{d31['passed']}/31"
        lines.append(f"{'31-Probe Diagnostic Matrix':34s} | {d31_str:>10s} | {'-':>10s} | {'-':>10s}")
        if d31.get("fails"):
            lines.append(f"  Diag31 Fails: {d31['fails']}")

    lines.append("")
    if "cold" in results:
        c = results["cold"]
        ab = c["anti_bias_by_topic"]
        lines.append(
            f"COLD Detail: AUC={c['auc_any']:.4f} (surf={c['auc_surf']:.4f}, impl={c['auc_impl']:.4f}) | "
            f"F1={c['bal_f1']:.4f} P={c['bal_precision']*100:.1f}% R={c['bal_recall']*100:.1f}% FPR={c['bal_fpr']*100:.1f}% "
            f"(ab={c['fpr_anti_bias']*100:.1f}% [g={ab['gender']['bal_fpr']*100:.1f}/r={ab['race']['bal_fpr']*100:.1f}/rg={ab['region']['bal_fpr']*100:.1f}], os={c['fpr_other_safe']*100:.1f}%)"
        )
    if "sccd" in results:
        s = results["sccd"]["modes"]["social_thread"]
        lines.append(
            f"SCCD Detail: CommAUC={s['comm_auc_any']:.4f} (Exp={s['exp_auc_any']:.4f}, Imp={s['imp_auc_any']:.4f}, impl_h={s['imp_auc_impl']:.4f}) | "
            f"Bal P={s['bal_precision']*100:.1f}% R={s['bal_recall']*100:.1f}% FPR={s['bal_fpr']*100:.1f}% TPR@5%={s['tpr_at_fpr_5pct']*100:.1f}% ConFPR={s['con_fpr']*100:.1f}%"
        )
    if "toxicloak" in results:
        tf = results["toxicloak"]["slices"]["full"]["variants"]
        tu = results["toxicloak"]["slices"]["strict_unseen"]["variants"]
        lines.append(
            f"ToxiCloak Detail: full base={tf['base']['auc']:.4f} h_kw={tf['h_kw']['auc']:.4f}({tf['h_kw']['delta_vs_base']:+.4f}) "
            f"h_full={tf['h_full']['auc']:.4f} e_kw={tf['e_kw']['auc']:.4f} | "
            f"unseen base={tu['base']['auc']:.4f} h_kw={tu['h_kw']['auc']:.4f}({tu['h_kw']['delta_vs_base']:+.4f})"
        )
    if "suite_h" in results:
        h = results["suite_h"]
        lines.append(
            f"Suite H Detail: Host={h['host_tp']}/22 FP={h['host_fp']}/22 Wins={h['pair_wins']}/22 AUC={h['host_roc_auc']:.3f} | "
            f"Sarc={h['sarc_tp_ironic']}/14 BenFP={h['sarc_fp_benign']}/22 ProfFP={h['profanity_host_fp']}/4 | Fails={[f['id'] for f in h['fails']]}"
        )
    lines.append(f"Total eval elapsed: {results['total_elapsed_s']:.1f}s")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Universal 7-Suite Evaluator for Yanwai v13 Frontier")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--base-override", default=None, help="Optional local HF base dir override for LoRA LLM checkpoints")
    ap.add_argument("--baseline", choices=["24l", "lite", "mini", "tiny"], default="24l")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--quick", action="store_true", help="Only run Suite H + IM 8 + 31P + Diag31")
    ap.add_argument("--out-dir", default="reports/v13_exp")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_path = Path(args.model)
    name = args.name or model_path.name
    pred = load_any_predictor(model_path, device=args.device, base_override=args.base_override)
    params_m = sum(p.numel() for p in pred.net.parameters()) / 1e6

    suites = QUICK_SUITES if args.quick else ALL_SUITES
    results: dict[str, Any] = {
        "name": name,
        "model": str(model_path),
        "arch_family": pred.meta.get("arch_family", "gemini"),
        "params_m": round(params_m, 2),
        "baseline": args.baseline,
        "thresholds": {
            "surf_st": float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]),
            "surf_so": float(pred.meta["thresholds"]["surface_hostile"]["social"]["balanced"]),
            "surf_con": float(pred.meta["thresholds"]["surface_hostile"]["standalone"]["conservative"]),
            "host_st": float(pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]),
            "host_so": float(pred.meta["thresholds"]["hostility"]["social"]["balanced"]),
            "host_ev": float(pred.meta["thresholds"]["hostility"]["event"]["balanced"]),
        },
    }

    if "cold" in suites:
        print(f"[eval_v13] Running COLD (5,323)...", flush=True)
        results["cold"] = eval_cold_suite(pred, batch_size=args.batch_size)
    if "sccd" in suites:
        print(f"[eval_v13] Running SCCD social_thread (38,999)...", flush=True)
        results["sccd"] = eval_sccd_suite(pred, batch_size=args.batch_size)
    if "toxicloak" in suites:
        print(f"[eval_v13] Running ToxiCloakCN x5 (4,586 x 5)...", flush=True)
        results["toxicloak"] = eval_toxicloak_suite(pred, batch_size=args.batch_size)
    if "suite_h" in suites:
        results["suite_h"] = eval_suite_h(pred)
    if "im8" in suites:
        results["im8"] = eval_im8(pred)
    if "probes31" in suites:
        results["probes31"] = eval_probes31(pred)
    if "diag31" in suites:
        results["diag31"] = eval_diag31(pred)

    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    report = format_v13_report(results, args.baseline)
    print("\n" + report, flush=True)

    if not args.no_save:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"{name}_audit.txt").write_text(report, encoding="utf-8")
        print(f"[eval_v13] Saved -> {out_dir / f'{name}_metrics.json'} & {out_dir / f'{name}_audit.txt'}", flush=True)


if __name__ == "__main__":
    main()
