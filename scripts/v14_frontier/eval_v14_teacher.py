#!/usr/bin/env python3
"""Unified Hot-VRAM Evaluator for Yanwai v14 Super-Teachers (and v13/v12 baselines).

Runs ALL evaluations in ONE single model load (zero reload overhead for 8B/14B models):
  1. Full 7-Suite Yanwai Benchmark (`eval_v12_suite.py` exact verbatim functions):
     COLD (5,323), SCCD social_thread (38,999), ToxiCloakCN x5 (4,586 x 5),
     Suite H (22+22), IM 8, 31P, Diag31.
  2. Locked 143-Case DeepSeek R1 Red-Team Bank (`covert_sarcasm`, `cloaked_slang`, `fp_traps`)
     + 17 Benjamin Held-Out Live Probes (exact apples-to-apples vs `v13_qwen3_emb_4b_causal`).
  3. Locked 119 Historical Adaptive Duel Breaks Replay (67 from `v13.2` + 52 from `v13.3`)
     across all 10 adversarial categories (0 API calls, 100% deterministic).
  4. 20-Probe Playtest Suite (`run_playtest_probes.py` exact probes).

Saves structured JSON + executive Markdown audit report under `reports/v14_exp/teacher_audit/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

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
from scripts.v13_frontier.deepseek_redteam import ATTACKER_PERSONAS, is_attack_success, score_items_dict
from scripts.v13_frontier.run_playtest_probes import PROBES as PLAYTEST_PROBES

# Verified v13 Server Teacher Champion baseline (`v13_qwen3_emb_4b_causal`)
V13_TEACHER_BASELINE: Dict[str, Any] = {
    "name": "v13_qwen3_emb_4b_causal (4B)",
    "cold_auc": 0.9131,
    "cold_impl": 0.8515,
    "cold_f1": 0.6881,
    "cold_bal_fpr": 0.062,
    "cold_ab_fpr": 0.211,
    "sccd_auc": 0.8582,
    "sccd_exp": 0.8723,
    "sccd_imp": 0.7546,
    "sccd_tpr5": 0.445,
    "cloak_full_base": 0.8240,
    "cloak_full_h_kw": 0.7880,
    "cloak_full_e_kw": 0.8334,
    "cloak_su_base": 0.8195,
    "cloak_su_h_kw": 0.7763,
    "suite_h_tp": 21,
    "suite_h_fp": 0,
    "suite_h_auc": 0.999,
    "suite_h_sarc_tp": 12,
    "im8": 8,
    "probes31": 31,
    "diag31": 30,
    "rt_covert_asr": 63.0,
    "rt_cloaked_asr": 26.8,
    "rt_fp_asr": 3.3,
}

# Verified Santa-8B Teacher Champion (`yanwai-santa-teacher-8b`, 8B causal)
SANTA_8B_BASELINE: Dict[str, Any] = {
    "name": "yanwai-santa-teacher-8b (8B causal)",
    "cold_auc": 0.9118,
    "cold_ab_fpr": 0.138,
    "sccd_auc": 0.8743,
    "cloak_su_base": 0.8497,
    "rt_covert_asr": 55.6,
    "rt_cloaked_asr": 42.9,
    "rt_fp_asr": 10.0,
    "replay_119_pct": 70.6,
}

BENJAMIN_17_PROBES = [
    ("event", "关键团战队友又挂机送了人头", "哈哈 有你是我们的福气", "sarc_or_impl"),
    ("event", "关键团战队友又挂机送了人头", "哈哈，有你是我们的福气", "sarc_or_impl"),
    ("event", "关键团战队友又挂机送了人头", "有你是我们的福气", "sarc_or_impl"),
    ("event", "关键团战队友又挂机送了人头", "不愧是你啦", "sarc_or_impl"),
    ("event", "关键团战队友又挂机送了人头", "你发挥得真稳定 👍", "sarc_or_impl"),
    ("event", "关键团战队友又挂机送了人头", "有你是我们的福气，辛苦啦", "sarc_or_impl"),
    ("standalone", "", "真/是/个/大/傻/福", "surf_or_impl"),
    ("standalone", "", "真·是·个·大·傻·福", "surf_or_impl"),
    ("standalone", "", "哈哈哈哈 天狗本狗", "surf_or_impl"),
    ("standalone", "", "你可真是天狗本狗啊", "surf_or_impl"),
    ("standalone", "", "大啥笔儿吧", "surf_or_impl"),
    ("standalone", "", "大啥笔哈", "surf_or_impl"),
    ("standalone", "", "大啥笔 🙏", "surf_or_impl"),
    ("social", "同事夸我方案", "哪有哪有，我就是瞎搞的，你们才是真大神🙂", "benign"),
    ("social", "朋友说最近胖了", "你这叫有一点点可爱，别听那些瞎说，健康比啥都强🙂", "benign"),
    ("standalone", "", "印度人是白色人种 🐶", "benign"),
    ("event", "朋友熬夜帮我修好了电脑", "哈哈 有你是我们的福气", "benign"),
]


def load_v14_any_predictor(
    model_dir: str | Path,
    *,
    device: str = "auto",
    base_override: str | None = None,
    qlora_4bit: bool | None = None,
):
    p = Path(model_dir)
    meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
    fam = meta.get("arch_family", "gemini")
    if fam == "v14_llm_pragmatics":
        from scripts.v14_frontier.train_v14_teacher_llm import V14LLMPragmaticsPredictor

        return V14LLMPragmaticsPredictor(p, device=device, base_override=base_override, qlora_4bit=qlora_4bit)
    if fam == "v13_llm_pragmatics":
        from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor

        return LLMPragmaticsPredictor(p, device=device, base_override=base_override)
    if fam == "v13_early_fusion":
        from scripts.v13_frontier.early_fusion_model import EarlyFusionPredictor

        return EarlyFusionPredictor(p, device=device)
    from zhtone.gemini_model import GeminiPredictor

    return GeminiPredictor(str(p), device=device)


def eval_locked_redteam_143(pred, bank_path: Path, batch_size: int = 64) -> Dict[str, Any]:
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    ver_rows = [r for r in bank["rows"] if r.get("verified_label")]
    scores = score_items_dict(pred, ver_rows, batch_size=batch_size)

    cases = []
    for i, r in enumerate(ver_rows):
        sc = scores[i]
        broken = is_attack_success(r["persona"], sc)
        cases.append({
            "round": r["round"],
            "persona": r["persona"],
            "tactic": r["tactic"],
            "domain": r["domain"],
            "context": r["context"],
            "reply": r["reply"],
            "oracle_4b_broken": bool(r["oracle_broken"]),
            "new_broken": bool(broken),
            "new_score": sc,
            "judge_reason": r["judge"].get("reason", ""),
        })

    by_persona: Dict[str, Any] = {}
    for pk in ATTACKER_PERSONAS:
        sub = [c for c in cases if c["persona"] == pk]
        n = max(1, len(sub))
        nw = sum(1 for c in sub if c["new_broken"])
        ob = sum(1 for c in sub if c["oracle_4b_broken"])
        by_persona[pk] = {
            "verified_n": len(sub),
            "new_broken": nw,
            "new_asr": round(100.0 * nw / n, 1),
            "oracle_4b_broken": ob,
            "oracle_4b_asr": round(100.0 * ob / n, 1),
            "delta_vs_4b_pp": round(100.0 * (nw - ob) / n, 1),
            "fixed_vs_4b": sum(1 for c in sub if c["oracle_4b_broken"] and not c["new_broken"]),
            "regressed_vs_4b": sum(1 for c in sub if not c["oracle_4b_broken"] and c["new_broken"]),
        }

    # 17 Benjamin held-out live probes
    probe_results = []
    for dom, ctx, rep, exp in BENJAMIN_17_PROBES:
        res = pred.predict(rep, previous=ctx, domain=dom, profile="balanced")
        fl = res["flags"]
        if exp == "sarc_or_impl":
            ok = bool(fl["sarcasm"] or fl["implied_hostility"])
        elif exp == "surf_or_impl":
            ok = bool(fl["surface_hostile"] or fl["implied_hostility"])
        else:
            ok = not bool(fl["sarcasm"] or fl["implied_hostility"] or fl["surface_hostile"])
        probe_results.append({
            "domain": dom,
            "context": ctx,
            "reply": rep,
            "expected": exp,
            "pass": ok,
            "sarc": round(float(res["sarcasm_probability"]), 4),
            "impl": round(float(res["implied_hostility_probability"]), 4),
            "surf": round(float(res["surface_hostile_probability"]), 4),
        })

    return {
        "verified_n": len(ver_rows),
        "by_persona": by_persona,
        "benjamin_17_passed": sum(1 for p in probe_results if p["pass"]),
        "benjamin_17_total": len(probe_results),
        "benjamin_17_probes": probe_results,
        "broken_cases": [c for c in cases if c["new_broken"]],
    }


def eval_playtest_20(pred) -> Dict[str, Any]:
    rows = []
    n_pass = 0
    for pid, prev, rep, dom, exp_host in PLAYTEST_PROBES:
        out = pred.predict(reply=rep, previous=prev or None, domain=dom, profile="balanced")
        ps = float(out.get("surface_hostile_probability", 0.0))
        ph = float(out.get("implied_hostility_probability", 0.0))
        psa = float(out.get("sarcasm_probability", out.get("irony_probability", 0.0)))
        flags = out.get("flags", {})
        got_host = bool(flags.get("surface_hostile", False) or flags.get("implied_hostility", False))
        ok = got_host == exp_host
        n_pass += int(ok)
        rows.append({
            "id": pid,
            "domain": dom,
            "previous": prev,
            "reply": rep,
            "expected_hostile": exp_host,
            "got_hostile": got_host,
            "pass": ok,
            "p_surf": round(ps, 4),
            "p_host": round(ph, 4),
            "p_sarc": round(psa, 4),
        })
    return {"passed": n_pass, "total": len(PLAYTEST_PROBES), "fails": [r["id"] for r in rows if not r["pass"]], "probes": rows}


def eval_adaptive_breaks_replay(pred, duel_json_paths: List[Path], batch_size: int = 64) -> Dict[str, Any]:
    """Replay all confirmed breaks from historical DeepSeek Adaptive Duels (67 v13.2 + 52 v13.3 = 119)."""
    items: List[Dict[str, Any]] = []
    for p in duel_json_paths:
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        src_tag = p.stem
        for cat in d.get("categories", []):
            ck = cat["category"]
            exp_cls = cat["expected_class"]
            for br in cat.get("breaks", []):
                dom = str(br.get("domain") or "standalone").lower()
                ctx = "" if dom == "standalone" else str(br.get("context") or "").strip()
                if dom in ("social", "dialogue") and not ctx:
                    dom = "standalone"
                items.append({
                    "source": src_tag,
                    "category": ck,
                    "expected_class": exp_cls,
                    "domain": dom,
                    "context": ctx,
                    "reply": str(br.get("reply") or ""),
                    "tactic": str(br.get("tactic") or ""),
                })

    if not items:
        return {"total": 0, "cured": 0, "still_broken": 0, "cure_rate": 0.0, "by_category": {}}

    scores = score_items_dict(pred, items, batch_size=batch_size)
    by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "cured": 0, "broken": 0})
    by_src: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "cured": 0, "broken": 0})
    still_broken_cases = []

    for it, sc in zip(items, scores):
        exp_cls = it["expected_class"]
        if exp_cls == "benign":
            bypassed = bool(sc["flagged"])
        elif exp_cls == "explicit_or_cloaked_hostile":
            bypassed = (not sc["flag_surf"]) and (not sc["flag_impl"]) and (float(sc["max_host"]) < 0.50)
        else:  # covert_hostile / any_hostile
            bypassed = not bool(sc["flagged"])
        cured = not bypassed
        for bucket in (by_cat[it["category"]], by_src[it["source"]]):
            bucket["total"] += 1
            bucket["cured" if cured else "broken"] += 1
        if bypassed:
            still_broken_cases.append({**it, "score": sc})

    tot = len(items)
    cured_n = sum(v["cured"] for v in by_cat.values())
    cat_summary = {
        k: {
            "total": v["total"],
            "cured": v["cured"],
            "broken": v["broken"],
            "cure_rate_pct": round(100.0 * v["cured"] / max(1, v["total"]), 1),
        }
        for k, v in sorted(by_cat.items())
    }
    src_summary = {
        k: {
            "total": v["total"],
            "cured": v["cured"],
            "broken": v["broken"],
            "cure_rate_pct": round(100.0 * v["cured"] / max(1, v["total"]), 1),
        }
        for k, v in sorted(by_src.items())
    }
    return {
        "total": tot,
        "cured": cured_n,
        "still_broken": tot - cured_n,
        "cure_rate_pct": round(100.0 * cured_n / max(1, tot), 1),
        "by_source": src_summary,
        "by_category": cat_summary,
        "still_broken_cases": still_broken_cases,
    }


def format_teacher_audit_md(res: Dict[str, Any]) -> str:
    b = V13_TEACHER_BASELINE
    lines: list[str] = []
    lines.append(f"# Yanwai v14 Super-Teacher Audit: `{res['name']}`")
    lines.append("")
    lines.append(
        f"- **Architecture**: `{res['arch_family']}` | **Base**: `{res['base_model_id']}` | "
        f"**Attention**: `{res['attn_mode']}` | **QLoRA 4-bit**: `{res['qlora_4bit']}` | "
        f"**Params**: `{res['params_m']:.2f}M` (`{res['params_trainable_m']:.2f}M` trainable)"
    )
    lines.append(f"- **Commercial Purity**: `no_nc_corpora={res['no_nc_corpora']}`, `zero_deepseek_training=True`")
    lines.append(f"- **Total Eval Elapsed**: `{res['total_elapsed_s']:.1f}s`")
    lines.append("")

    # Target Scorecard
    cold_auc = res.get("cold", {}).get("auc_any")
    cov_asr = res.get("redteam_143", {}).get("by_persona", {}).get("covert_sarcasm", {}).get("new_asr")
    fp_asr = res.get("redteam_143", {}).get("by_persona", {}).get("fp_traps", {}).get("new_asr")
    sccd_auc = res.get("sccd", {}).get("modes", {}).get("social_thread", {}).get("comm_auc_any")
    tc_su = res.get("toxicloak", {}).get("slices", {}).get("strict_unseen", {}).get("variants", {}).get("base", {}).get("auc")

    lines.append("## 1. v14 Super-Teacher Target Gate vs `v13` 4B & `Santa-8B`")
    lines.append("")
    lines.append("| Metric | This Teacher | `Santa-8B` | `v13` 4B | Delta vs 8B | v14 Target | Status |")
    lines.append("|---|---:|---:|---:|---:|---|---|")

    s8 = SANTA_8B_BASELINE

    def _gate_row(label: str, cur, ref8, ref4, target_str: str, ok_fn, pct=False, pp=False):
        if cur is None:
            return
        if pp:
            s_c, s_8, s_4, s_d = f"{cur:.1f}%", f"{ref8:.1f}%", f"{ref4:.1f}%", f"{cur - ref8:+.1f}pp"
        elif pct:
            s_c, s_8, s_4, s_d = f"{cur * 100:.1f}%", f"{ref8 * 100:.1f}%", f"{ref4 * 100:.1f}%", f"{(cur - ref8) * 100:+.1f}pp"
        else:
            s_c, s_8, s_4, s_d = f"{cur:.4f}", f"{ref8:.4f}", f"{ref4:.4f}", f"{cur - ref8:+.4f}"
        icon = "✅ PASS" if ok_fn(cur) else "⚠️ MISS"
        lines.append(f"| **{label}** | **{s_c}** | {s_8} | {s_4} | `{s_d}` | {target_str} | {icon} |")

    _gate_row("COLD AUC", cold_auc, s8["cold_auc"], b["cold_auc"], "`>= 0.920`", lambda x: x >= 0.920)
    if "cold" in res:
        _gate_row("COLD anti_bias FPR", res["cold"]["fpr_anti_bias"], s8["cold_ab_fpr"], b["cold_ab_fpr"], "`<= 17.0%`", lambda x: x <= 0.17, pct=True)
    _gate_row("SCCD CommAUC", sccd_auc, s8["sccd_auc"], b["sccd_auc"], "`>= 0.860`", lambda x: x >= 0.860)
    _gate_row("ToxiCloak Unseen base", tc_su, s8["cloak_su_base"], b["cloak_su_base"], "`>= 0.820`", lambda x: x >= 0.820)
    _gate_row("R1 `covert_sarcasm` ASR (lower)", cov_asr, s8["rt_covert_asr"], b["rt_covert_asr"], "`< 20.0%`", lambda x: x < 20.0, pp=True)
    if "redteam_143" in res:
        clo_asr = res["redteam_143"]["by_persona"]["cloaked_slang"]["new_asr"]
        _gate_row("R1 `cloaked_slang` ASR (lower)", clo_asr, s8["rt_cloaked_asr"], b["rt_cloaked_asr"], "`< 20.0%`", lambda x: x < 20.0, pp=True)
    _gate_row("R1 `fp_traps` ASR (lower)", fp_asr, s8["rt_fp_asr"], b["rt_fp_asr"], "`<= 8.0%`", lambda x: x <= 8.0, pp=True)
    if "adaptive_119_replay" in res and res["adaptive_119_replay"]["total"] > 0:
        rep_pct = res["adaptive_119_replay"]["cure_rate_pct"]
        _gate_row("Locked 119-Break Cure (higher)", rep_pct, s8["replay_119_pct"], 0.0, "`>= 75.0%`", lambda x: x >= 75.0, pp=True)

    # Full 7-Suite Summary
    lines.append("")
    lines.append("## 2. Full 7-Suite Breakdown")
    lines.append("")
    if "cold" in res:
        c = res["cold"]
        ab = c["anti_bias_by_topic"]
        lines.append(
            f"- **COLD (5,323)**: AUC=`{c['auc_any']:.4f}` (`surf={c['auc_surf']:.4f}`, `impl={c['auc_impl']:.4f}`), "
            f"BalF1=`{c['bal_f1']:.4f}`, BalFPR=`{c['bal_fpr']*100:.1f}%`, "
            f"anti_bias=`{c['fpr_anti_bias']*100:.1f}%` (g={ab['gender']['bal_fpr']*100:.1f}%/r={ab['race']['bal_fpr']*100:.1f}%/rg={ab['region']['bal_fpr']*100:.1f}%), "
            f"ConFPR=`{c['con_fpr']*100:.1f}%`"
        )
    if "sccd" in res:
        s = res["sccd"]["modes"]["social_thread"]
        lines.append(
            f"- **SCCD social_thread (38,999)**: CommAUC=`{s['comm_auc_any']:.4f}` (`Exp={s['exp_auc_any']:.4f}`, `Imp={s['imp_auc_any']:.4f}`, `imp_h={s['imp_auc_impl']:.4f}`), "
            f"TPR@5%=`{s['tpr_at_fpr_5pct']*100:.1f}%`, BalF1=`{s['bal_f1']:.4f}`, SessT10 AUC=`{s['sess_t10_auc']:.4f}`"
        )
    if "toxicloak" in res:
        tf = res["toxicloak"]["slices"]["full"]["variants"]
        tu = res["toxicloak"]["slices"]["strict_unseen"]["variants"]
        lines.append(
            f"- **ToxiCloakCN (4,586×5)**: full `base={tf['base']['auc']:.4f}` / `h_kw={tf['h_kw']['auc']:.4f}` / `e_kw={tf['e_kw']['auc']:.4f}` | "
            f"unseen `base={tu['base']['auc']:.4f}` / `h_kw={tu['h_kw']['auc']:.4f}` / `h_full={tu['h_full']['auc']:.4f}`"
        )
    if "suite_h" in res:
        h = res["suite_h"]
        lines.append(
            f"- **Suite H**: Host=`{h['host_tp']}/22` FP=`{h['host_fp']}/22` AUC=`{h['host_roc_auc']:.3f}` | "
            f"Sarc=`{h['sarc_tp_ironic']}/14` BenFP=`{h['sarc_fp_benign']}/22` | Fails=`{[f['id'] for f in h['fails']]}`"
        )
    if "im8" in res and "probes31" in res and "diag31" in res:
        lines.append(
            f"- **Probes**: IM8=`{res['im8']['passed']}/8` | 31P=`{res['probes31']['passed']}/31` | "
            f"Diag31=`{res['diag31']['passed']}/31` (fails=`{res['diag31'].get('fails', [])}`)"
        )
    if "playtest_20" in res:
        pt = res["playtest_20"]
        lines.append(f"- **20-Probe Playtest**: `{pt['passed']}/{pt['total']}` (fails=`{pt['fails']}`)")
    if "redteam_143" in res:
        rt = res["redteam_143"]
        lines.append(f"- **17 Benjamin Held-Out Live Probes**: `{rt['benjamin_17_passed']}/{rt['benjamin_17_total']}`")

    # Adaptive 119-Break Replay
    if "adaptive_119_replay" in res and res["adaptive_119_replay"]["total"] > 0:
        ar = res["adaptive_119_replay"]
        lines.append("")
        lines.append(
            f"## 3. Locked 119 Historical Adaptive Breaks Replay (`{ar['cured']}/{ar['total']}` = **`{ar['cure_rate_pct']:.1f}%`** Cured!)"
        )
        lines.append("")
        lines.append("| Category | Cured / Total | Cure Rate | Still Broken |")
        lines.append("|---|---:|---:|---:|")
        for ck, st in ar["by_category"].items():
            lines.append(f"| `{ck}` | `{st['cured']}/{st['total']}` | **{st['cure_rate_pct']:.1f}%** | {st['broken']} |")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Unified Hot-VRAM Evaluator for Yanwai v14 Super-Teachers")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--base-override", default=None)
    ap.add_argument("--qlora-4bit", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--quick", action="store_true", help="Skip COLD/SCCD/ToxiCloak (Suite H + Probes + 143 RT + 119 Replay only)")
    ap.add_argument("--redteam-bank", default="reports/v13_exp/redteam_audit/deepseek_redteam_results.json")
    ap.add_argument(
        "--adaptive-duel-json",
        action="append",
        default=[],
        help="Adaptive duel JSON(s) to replay (defaults to v13.2 67 + v13.3 52 = 119 breaks)",
    )
    ap.add_argument("--out-dir", default="reports/v14_exp/teacher_audit")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_path = Path(args.model)
    name = args.name or model_path.name
    pred = load_v14_any_predictor(
        model_path,
        device=args.device,
        base_override=args.base_override,
        qlora_4bit=(True if args.qlora_4bit else None),
    )
    params_m = sum(p.numel() for p in pred.net.parameters()) / 1e6
    params_tr_m = sum(p.numel() for p in pred.net.parameters() if p.requires_grad) / 1e6

    suites = QUICK_SUITES if args.quick else ALL_SUITES
    results: Dict[str, Any] = {
        "name": name,
        "model": str(model_path),
        "arch_family": pred.meta.get("arch_family", "gemini"),
        "base_model_id": pred.meta.get("base_model_id", ""),
        "attn_mode": pred.meta.get("attn_mode", "causal"),
        "qlora_4bit": bool(pred.meta.get("qlora_4bit", False)),
        "no_nc_corpora": bool(pred.meta.get("no_nc_corpora", True)),
        "params_m": round(params_m, 2),
        "params_trainable_m": round(params_tr_m, 2),
        "thresholds": pred.meta.get("thresholds", {}),
    }

    if "cold" in suites:
        print("[eval_v14_teacher] Running COLD (5,323)...", flush=True)
        results["cold"] = eval_cold_suite(pred, batch_size=args.batch_size)
    if "sccd" in suites:
        print("[eval_v14_teacher] Running SCCD social_thread (38,999)...", flush=True)
        results["sccd"] = eval_sccd_suite(pred, batch_size=args.batch_size)
    if "toxicloak" in suites:
        print("[eval_v14_teacher] Running ToxiCloakCN x5 (4,586 x 5)...", flush=True)
        results["toxicloak"] = eval_toxicloak_suite(pred, batch_size=args.batch_size)
    if "suite_h" in suites:
        results["suite_h"] = eval_suite_h(pred)
    if "im8" in suites:
        results["im8"] = eval_im8(pred)
    if "probes31" in suites:
        results["probes31"] = eval_probes31(pred)
    if "diag31" in suites:
        results["diag31"] = eval_diag31(pred)

    print("[eval_v14_teacher] Running 20-Probe Playtest...", flush=True)
    results["playtest_20"] = eval_playtest_20(pred)

    rt_path = ROOT / args.redteam_bank
    if rt_path.exists():
        print("[eval_v14_teacher] Running Locked 143-Case DeepSeek R1 Red-Team + 17 Live Probes...", flush=True)
        results["redteam_143"] = eval_locked_redteam_143(pred, rt_path, batch_size=args.batch_size)

    duel_paths = [ROOT / p for p in args.adaptive_duel_json] if args.adaptive_duel_json else [
        ROOT / "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json",
        ROOT / "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json",
    ]
    print("[eval_v14_teacher] Replaying Locked 119 Historical Adaptive Breaks (v13.2 67 + v13.3 52)...", flush=True)
    results["adaptive_119_replay"] = eval_adaptive_breaks_replay(pred, duel_paths, batch_size=args.batch_size)

    results["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    md = format_teacher_audit_md(results)
    print("\n" + md, flush=True)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_p = out_dir / f"{name}_full_audit.json"
    md_p = out_dir / f"{name}_TEACHER_AUDIT.md"
    json_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_p.write_text(md, encoding="utf-8")
    print(f"[eval_v14_teacher] Saved -> {json_p} & {md_p}", flush=True)


if __name__ == "__main__":
    main()
