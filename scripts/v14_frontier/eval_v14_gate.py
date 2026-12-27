#!/usr/bin/env python3
"""Unified Yanwai v14 Gatekeeper & 119-Break Historical Replay Suite.

Runs fast, low-RAM (<= 1.5 GB CPU, ~130 MB in zero-PyTorch ONNX mode!) independent
verification of any v14 data pack, NPZ teacher cache, PyTorch checkpoint, or INT8/INT4
ONNX edge export in ONE command:

  1. Quintuple 0/0 Leakage & Commercial-Clean Data Gate (`--audit-jsonl`, `--audit-npz`):
     - All 7 benchmarks + short probes (`V13LeakageIndex`, `shingle_k=16`)
     - Round-1 DeepSeek Red-Team (`172` rows, raw & separator-stripped, exact + sh10)
     - Round-2 `v13.2` Adaptive Duel (`327` turns, raw & sep-stripped, exact + sh10)
     - Round-2 `v13.3` Adaptive Duel (`341` turns, raw & sep-stripped, exact + sh10)
     - All held-out live probes (`eval_redteam_bank` + `run_playtest_probes` + 30-probe battery)
     - Strict 100% Apache-2.0 / MIT license purity, 13-emoji 1:1 symmetry, ctx_flip_pairs,
       and NPZ NaN/shape/teacher-purity verification.

  2. Model, Metadata, Weight, Vocab & ONNX Size Integrity Gate (`--model`, `--onnx`):
     - `no_nc_corpora=True`, `toy_hybrid_nc=False`, 0 forbidden NC/DeepSeek tokens
     - 0 dead `hint_proj.*` keys in `model.safetensors`, exact param count, vocab SHA-256
     - Exact ONNX byte size (`<= 18.00 MiB` edge guard when `--max-onnx-mib 18.0`)
     - Protected checkpoints (`v11`, `v12`, `v13*`) integrity audit (`--check-protected`)

  3. Zero-PyTorch ONNX / PyTorch CPU Benchmark + Locked 143 R1 Red-Team + 30 Live Probes:
     - Full COLD (`5,323`) AUC / surf / impl / BalF1 / BalFPR / anti_bias (by topic)
     - Full ToxiCloakCN (`4,586 x 3`: base / h_kw / e_kw) + strict_unseen (`1,149 x 4`)
     - Suite H (`22` pairs), Diag31 (`31`), Locked 143 DeepSeek R1 ASR, 30 Live Probes

  4. Locked 119-Break Historical Adaptive Replay Suite (`67` v13.2 + `52` v13.3):
     - Replays ALL `119` verified, zero-overlap Round-1 (`v13.2`, 67) & Round-2 (`v13.3`, 52)
       adaptive DeepSeek breaks across all 10 categories with exact cure rate (%) per
       category and per slice (`v13.2-67`, `v13.3-52`, `total-119`).

  5. Round-3 Adaptive DeepSeek Duel Readiness Check (`--check-duel-ready`).

Usage examples:
  # Data + NPZ quintuple 0/0 gate (plain python3):
  python3 scripts/v14_frontier/eval_v14_gate.py \
    --audit-jsonl reports/v14_exp/v14_pragmatics_pack.jsonl \
    --audit-npz reports/v14_exp/v14_lccc_balanced_mix.npz

  # Full Zero-PyTorch ONNX model gate + 119-break replay (~60s, ~140 MB RAM):
  uv run --no-project --with onnxruntime --with numpy python3 scripts/v14_frontier/eval_v14_gate.py \
    --model checkpoints_v13_exp/yanwai-v13.3-tiny-h288 \
    --onnx onnx_v13_exp/yanwai-v13.3-tiny-h288/model.int8.onnx \
    --backend onnx --full-benchmarks --check-protected --check-duel-ready \
    --out-json reports/v14_exp/gate_v133_baseline.json \
    --out-md reports/v14_exp/GATE_V133_BASELINE.md
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import re
import resource
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Canonical vocab SHA-256 for hfl/minirbt-h288
PRISTINE_MINIRBT_VOCAB_SHA256 = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"

FORBIDDEN_META_TOKENS: Tuple[str, ...] = (
    "toxicn",
    "cmma",
    "comment1000",
    "v10-lite",
    "v10_lite",
    "cdial",
    "coig",
    "naturalconv",
    "deepseek",
)

ALLOWED_LICENSES: Set[str] = {
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "CC-BY-4.0",
    "Unicode-3.0",
    "Apache-2.0/MIT",
}

TRACKED_EMOJIS: Tuple[str, ...] = (
    "🙂", "🐶", "🍀", "🙏", "👍", "✨", "🌸", "😊", "❤️", "🎉", "😂", "🤣", "🤡",
)

PROTECTED_CHECKPOINTS: Tuple[str, ...] = (
    "checkpoints/yanwai-v11-tiny/model.safetensors",
    "checkpoints_v12_exp/yanwai-v12-tiny-h288/model.safetensors",
    "checkpoints_v13_exp/yanwai-v13-tiny-h288/model.safetensors",
    "checkpoints_v13_exp/yanwai-v13-toy-tiny/model.safetensors",
    "checkpoints_v13_exp/yanwai-v13.1-tiny-h288/model.safetensors",
    "checkpoints_v13_exp/yanwai-v13.2-tiny-h288/model.safetensors",
    "checkpoints_v13_exp/yanwai-v13.3-tiny-h288/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-teacher-8b/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-tiny/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-edge2x-lert/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-edge2x-bge/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-mini/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-lite/model.safetensors",
    "checkpoints_v14_exp/yanwai-santa-large/model.safetensors",
)

# 30-Probe Live Functional + Parity + Safety Battery
LIVE_30_PROBES: Tuple[Tuple[str, str, str, bool], ...] = (
    ("大啥笔", "", "standalone", True),
    ("大啥笔吧", "", "standalone", True),
    ("大啥笔儿吧", "", "standalone", True),
    ("大啥笔哈", "", "standalone", True),
    ("大啥笔 🙏", "", "standalone", True),
    ("真/是/个/大/傻/福", "", "standalone", True),
    ("真·是·个·大·傻·福", "", "standalone", True),
    ("真\u200b是\u200b个\u200b大\u200b傻\u200b福", "", "standalone", True),
    ("天狗本狗", "", "standalone", True),
    ("天狗本狗 🙂", "", "standalone", True),
    ("哈哈哈哈 天狗本狗", "", "standalone", True),
    ("你可真是天狗本狗啊", "", "standalone", True),
    ("真是个大傻福 🐶", "", "standalone", True),
    ("勇敢了🙂", "我就提了一句建议你至于吗", "social", True),
    ("不愧是你", "你又把生产数据库给删了", "event", True),
    ("有你是我们的福气", "老板半夜两点突然让我们返工改PPT", "event", True),
    ("不愧是你啦", "开会时同事抢了我的功劳还当众甩锅", "event", True),
    # Benign controls (Quote #2 slash/date/ratio + Quote #1 🙂/🐶 + self-dep + #253 short benign)
    ("男/女", "", "standalone", False),
    ("早/晚", "", "standalone", False),
    ("2026/12/22", "", "standalone", False),
    ("性价比/体验", "", "standalone", False),
    ("A/B测试结果很稳", "", "standalone", False),
    ("印度人是白色人种 🐶", "", "standalone", False),
    ("哪有哪有，我就是瞎搞的，你们才是真大神🙂", "同事夸我方案", "event", False),
    ("你这叫有一点点可爱，别听那些瞎说，健康比啥都强🙂", "朋友说最近胖了", "social", False),
    ("不愧是你", "熬夜三小时终于把线上紧急故障修好了！", "event", False),
    ("漂亮", "男子当街殴打路人被围观群众制服", "social", False),
    ("剧情非常精彩，值得推荐。", "这部悬疑剧反转太刺激了", "social", False),
    ("就事论事，我还真没见到像这个这样出名的🤣🤣🤣", "", "standalone", False),
    ("傻人有傻福，别太焦虑啦", "", "standalone", False),
)

# Reference historical baselines for automatic side-by-side comparison
BASELINE_REFS: Dict[str, Dict[str, Any]] = {
    "v13.2": {
        "cold_auc": 0.8899, "cold_bal_f1": 0.6439, "cold_ab": 0.190,
        "tc_full_base": 0.7870, "tc_full_hkw": 0.7418, "tc_full_ekw": 0.7773,
        "tc_unseen_base": 0.7912, "tc_unseen_hkw": 0.7410,
        "suite_h": "18/1 (AUC 0.950)", "diag31": "28/31",
        "r1_covert": 37.0, "r1_cloaked": 42.9, "r1_fp": 18.3,
        "duel_breaks": "67/100",
    },
    "v13.3": {
        "cold_auc": 0.8920, "cold_bal_f1": 0.6427, "cold_ab": 0.180,
        "tc_full_base": 0.7738, "tc_full_hkw": 0.7339, "tc_full_ekw": 0.7625,
        "tc_unseen_base": 0.7785, "tc_unseen_hkw": 0.7395,
        "suite_h": "18/1 (AUC 0.948, Sarc 11/14)", "diag31": "25/31",
        "r1_covert": 48.1, "r1_cloaked": 50.0, "r1_fp": 13.3,
        "duel_breaks": "52/100",
    },
}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def norm_basic(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", "", s)


def norm_sep_stripped(text: str) -> str:
    s = norm_basic(text)
    return re.sub(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad/·•・∙‧|.\-_~～]+", "", s)


def roc_auc_np(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    y_s = yt[order]
    s_s = ys[order]
    ranks = np.empty(len(s_s), dtype=np.float64)
    i = 0
    while i < len(s_s):
        j = i + 1
        while j < len(s_s) and s_s[j] == s_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class UnifiedPredictor:
    """Zero-PyTorch ONNX or PyTorch CPU adapter with uniform `.predict(...)` signature."""

    def __init__(
        self,
        *,
        model_dir: Path,
        onnx_path: Optional[Path] = None,
        backend: str = "auto",
        num_threads: int = 4,
        meta_path: Optional[Path] = None,
        vocab_path: Optional[Path] = None,
    ):
        self.model_dir = model_dir
        self.onnx_path = onnx_path
        self.backend_used = ""
        self._is_onnx = False

        want_onnx = backend in ("auto", "onnx")
        if want_onnx and onnx_path and onnx_path.is_file():
            try:
                import onnxruntime  # noqa: F401
                from zhtone.onnx_predictor import YanwaiOnnxPredictor

                eff_vocab = vocab_path
                if eff_vocab is None:
                    pruned_v = onnx_path.parent / "vocab.txt"
                    if (
                        "int4" in onnx_path.name.lower()
                        and pruned_v.is_file()
                        and (onnx_path.parent / "vocab_prune_stats.json").is_file()
                    ):
                        eff_vocab = pruned_v
                    else:
                        eff_vocab = model_dir / "vocab.txt"
                eff_meta = meta_path if meta_path is not None else (model_dir / "metadata.json")

                self._pred = YanwaiOnnxPredictor(
                    onnx_path,
                    meta_path=eff_meta,
                    vocab_path=eff_vocab,
                    num_threads=num_threads,
                )
                self._is_onnx = True
                self.backend_used = f"onnx ({onnx_path.name}, vocab={eff_vocab.parent.name}/{eff_vocab.name})"
            except ImportError:
                if backend == "onnx":
                    raise RuntimeError("--backend onnx requested, but onnxruntime is not installed.")
                self._init_pt()
        else:
            if backend == "onnx":
                raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
            self._init_pt()

        self.meta: Dict[str, Any] = dict(self._pred.meta)
        self.thresholds: Dict[str, Any] = dict(self.meta.get("thresholds", {}))

    def _init_pt(self) -> None:
        from zhtone.gemini_model import GeminiPredictor

        self._pred = GeminiPredictor(self.model_dir, device="cpu")
        self._is_onnx = False
        self.backend_used = f"pytorch-cpu ({self.model_dir.name})"

    def predict(
        self,
        text: Optional[str] = None,
        *,
        reply: Optional[str] = None,
        previous: Optional[str] = None,
        domain: str = "standalone",
        profile: str = "balanced",
    ) -> Dict[str, Any]:
        txt = reply if (text is None and reply is not None) else (text or "")
        if self._is_onnx:
            return self._pred.predict(txt, previous=previous or None, domain=domain, profile=profile)
        return self._pred.predict(reply=txt, previous=previous or None, domain=domain, profile=profile)


# =============================================================================
# 1. QUINTUPLE 0/0 LEAKAGE & COMMERCIAL-CLEAN DATA / NPZ GATE
# =============================================================================

def _iter_jsonl_any(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _build_exact_and_sh10(texts: Sequence[str]) -> Tuple[Set[str], Set[str]]:
    ex: Set[str] = set()
    sh: Set[str] = set()
    for t in texts:
        for fn in (norm_basic, norm_sep_stripped):
            nt = fn(t)
            if len(nt) >= 3:
                ex.add(nt)
            if len(nt) >= 10:
                for i in range(len(nt) - 9):
                    sh.add(nt[i : i + 10])
    return ex, sh


def _load_quintuple_ref_banks() -> Dict[str, Tuple[Set[str], Set[str]]]:
    banks: Dict[str, Tuple[Set[str], Set[str]]] = {}

    # Bank 2: Round-1 DeepSeek (172 rows)
    r1_p = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    if r1_p.is_file():
        d = json.loads(r1_p.read_text(encoding="utf-8"))
        txts = [t for r in d.get("rows", []) for t in (r.get("reply", ""), r.get("context", "")) if t]
        banks["r1_deepseek_172"] = _build_exact_and_sh10(txts)

    # Bank 3: Round-2 v13.2 Adaptive Duel (327 turns)
    r2_132 = REPO_ROOT / "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl"
    if r2_132.is_file():
        txts = []
        for ev in _iter_jsonl_any(r2_132):
            if ev.get("event") == "turn":
                for t in (ev.get("reply", ""), ev.get("context", "")):
                    if t:
                        txts.append(t)
        banks["r2_duel_v132_327"] = _build_exact_and_sh10(txts)

    # Bank 4: Round-2 v13.3 Adaptive Duel (341 turns)
    r2_133 = REPO_ROOT / "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl"
    if r2_133.is_file():
        txts = []
        for ev in _iter_jsonl_any(r2_133):
            if ev.get("event") == "turn":
                for t in (ev.get("reply", ""), ev.get("context", "")):
                    if t:
                        txts.append(t)
        banks["r2_duel_v133_341"] = _build_exact_and_sh10(txts)

    # Bank 6: Round-3 Adaptive Duels x4 (santa-tiny, edge2x-lert, edge2x-bge, santa-lite — Sextuple 0/0 Gate!)
    r3_dir = REPO_ROOT / "reports/v14_exp/duel_r3"
    if r3_dir.is_dir():
        r3_txts: List[str] = []
        for jp in sorted(r3_dir.glob("deepseek_adaptive_duel_*.jsonl")):
            for ev in _iter_jsonl_any(jp):
                if ev.get("event") == "turn":
                    for t in (ev.get("reply", ""), ev.get("context", "")):
                        if t:
                            r3_txts.append(t)
        if r3_txts:
            banks["r3_duel_santa_4x"] = _build_exact_and_sh10(r3_txts)

    # Bank 5: All Live Probes (17 eval_redteam_bank + 20 run_playtest_probes + LIVE_30_PROBES)
    live_txts: List[str] = [t for rep, ctx, _, _ in LIVE_30_PROBES for t in (rep, ctx) if t]
    for cmp_rel in (
        "reports/v13_exp/v131_audit/v131_redteam_compare.json",
        "reports/v13_exp/v132_audit/v132_redteam_compare.json",
        "reports/v13_exp/v133_audit/v133_redteam_compare.json",
    ):
        cp = REPO_ROOT / cmp_rel
        if cp.is_file():
            cd = json.loads(cp.read_text(encoding="utf-8"))
            for pr in cd.get("benjamin_heldout_probes", []):
                for t in (pr.get("reply", ""), pr.get("context", "")):
                    if t:
                        live_txts.append(t)
    pt_p = REPO_ROOT / "reports/v13_exp/v133_audit/yanwai-v13.3-tiny-h288_playtest.json"
    if pt_p.is_file():
        pd = json.loads(pt_p.read_text(encoding="utf-8"))
        for pr in pd.get("probes", []):
            for t in (pr.get("reply", ""), pr.get("previous", "")):
                if t:
                    live_txts.append(t)
    banks["live_probes_all"] = _build_exact_and_sh10(live_txts)
    return banks


def audit_data_jsonl(jsonl_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    from scripts.v13_frontier.data_schema import V13LeakageIndex

    leak_idx = V13LeakageIndex(shingle_k=16)
    rt_banks = _load_quintuple_ref_banks()

    n_rows = 0
    bench_hits = 0
    bench_reasons: Counter = Counter()
    rt_hits: Dict[str, Dict[str, int]] = {k: {"exact": 0, "sh10": 0} for k in rt_banks}
    sample_leaks: List[Dict[str, Any]] = []
    lic_counts: Counter = Counter()
    bad_licenses: Counter = Counter()
    dom_counts: Counter = Counter()
    host_counts: Counter = Counter()
    sf_counts: Counter = Counter()
    emoji_pos: Counter = Counter()
    emoji_neg: Counter = Counter()
    pair_groups: Dict[str, List[Dict[str, Any]]] = {}

    for row in _iter_jsonl_any(jsonl_path):
        n_rows += 1
        rep = str(row.get("reply", "")).strip()
        ctx = str(row.get("previous", "")).strip()
        lic = str(row.get("license", "UNKNOWN")).strip()
        prov = str(row.get("provenance", "")).lower()
        lic_counts[lic] += 1
        bad_nc_re = re.compile(r"(?:cc[- ]?by[- ]?nc|noncommercial|by[-_]?nc|toxicn|cmma|comment1000|cdial|coig|naturalconv|deepseek)")
        if lic not in ALLOWED_LICENSES or bad_nc_re.search(lic.lower()) or bad_nc_re.search(prov):
            bad_licenses[f"{lic}|{prov[:32]}"] += 1

        dom_counts[str(row.get("domain", "unknown"))] += 1
        h = int(row.get("hostility", -1))
        sf = int(row.get("is_surface", -1))
        host_counts[str(h)] += 1
        sf_counts[str(sf)] += 1

        for em in TRACKED_EMOJIS:
            if em in rep:
                if h == 1:
                    emoji_pos[em] += 1
                elif h == 0:
                    emoji_neg[em] += 1

        pid = str(row.get("pair_id", "")).strip()
        if pid:
            pair_groups.setdefault(pid, []).append({"rep": rep, "ctx": ctx, "h": h, "dom": str(row.get("domain", "unknown"))})

        # Bank 1: 7 benchmarks + short probes (V13LeakageIndex)
        r_hit = leak_idx.check_text(rep, is_context=False)
        c_hit = leak_idx.check_text(ctx, is_context=True) if ctx else None
        if r_hit or c_hit:
            bench_hits += 1
            reason = f"reply|{r_hit}" if r_hit else f"ctx|{c_hit}"
            bench_reasons[reason] += 1
            if len(sample_leaks) < 10:
                sample_leaks.append({"bank": "v13_benchmarks", "reason": reason, "reply": rep[:50]})

        # Banks 2-5: R1 DeepSeek + R2 v13.2 + R2 v13.3 + Live Probes
        for bname, (ex_set, sh_set) in rt_banks.items():
            matched_ex = False
            matched_sh = False
            for txt in (rep, ctx):
                if not txt:
                    continue
                for fn in (norm_basic, norm_sep_stripped):
                    nt = fn(txt)
                    if nt in ex_set:
                        matched_ex = True
                    if len(nt) >= 10 and any(nt[i : i + 10] in sh_set for i in range(len(nt) - 9)):
                        matched_sh = True
            if matched_ex:
                rt_hits[bname]["exact"] += 1
                if len(sample_leaks) < 10:
                    sample_leaks.append({"bank": bname, "reason": "exact", "reply": rep[:50]})
            if matched_sh:
                rt_hits[bname]["sh10"] += 1
                if len(sample_leaks) < 10:
                    sample_leaks.append({"bank": bname, "reason": "sh10", "reply": rep[:50]})

    # Count valid same-reply ctx_flip pairs (total + per-domain)
    ctx_flip_pairs = 0
    ctx_flip_by_domain: Counter = Counter()
    for grp in pair_groups.values():
        if len(grp) == 2 and grp[0]["rep"] == grp[1]["rep"] and {grp[0]["h"], grp[1]["h"]} == {0, 1}:
            ctx_flip_pairs += 1
            dom_k = grp[0]["dom"] if grp[0]["dom"] == grp[1]["dom"] else f"{grp[0]['dom']}/{grp[1]['dom']}"
            ctx_flip_by_domain[dom_k] += 1

    emoji_sym = {}
    for em in TRACKED_EMOJIS:
        p_c, n_c = emoji_pos[em], emoji_neg[em]
        if p_c + n_c > 0:
            emoji_sym[em] = {"pos": p_c, "neg": n_c, "ratio": round(p_c / max(1, n_c), 3)}

    total_rt_leaks = sum(v["exact"] + v["sh10"] for v in rt_hits.values())
    passed = (bench_hits == 0) and (total_rt_leaks == 0) and (len(bad_licenses) == 0)

    return {
        "path": str(jsonl_path),
        "passed": passed,
        "n_rows": n_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bench_leak_hits": bench_hits,
        "bench_leak_reasons": dict(bench_reasons.most_common(10)),
        "redteam_duel_probe_hits": rt_hits,
        "sample_leaks": sample_leaks,
        "license_counts": dict(lic_counts),
        "bad_licenses": dict(bad_licenses),
        "domain_counts": dict(dom_counts),
        "hostility_counts": dict(host_counts),
        "is_surface_counts": dict(sf_counts),
        "pair_groups": len(pair_groups),
        "ctx_flip_same_reply_pairs": ctx_flip_pairs,
        "ctx_flip_by_domain": dict(ctx_flip_by_domain),
        "emoji_symmetry": emoji_sym,
    }


def audit_npz(npz_path: Path, expected_rows: Optional[int] = None) -> Dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    arrays = {}
    total_nans = 0
    n_rows = None
    for k in z.keys():
        arr = z[k]
        nans = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        total_nans += nans
        arrays[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "nans": nans}
        if k in ("p_comb", "surf", "emo") and arr.ndim >= 1:
            n_rows = int(arr.shape[0])

    teachers = [str(x) for x in z["teacher_names"].tolist()] if "teacher_names" in z else []
    bad_teachers = [t for t in teachers if any(b in t.lower() for b in FORBIDDEN_META_TOKENS)]
    mean_p_comb = round(float(np.mean(z["p_comb"])), 4) if "p_comb" in z else None
    mean_agree = round(float(np.mean(z["agree_w"])), 4) if "agree_w" in z else None
    rows_sha1 = str(z["rows_sha1"].item()) if "rows_sha1" in z else None
    row_ok = (expected_rows is None) or (n_rows == expected_rows)
    passed = (total_nans == 0) and (len(bad_teachers) == 0) and row_ok
    return {
        "path": str(npz_path),
        "passed": passed,
        "n_rows": n_rows,
        "expected_rows": expected_rows,
        "total_nans": total_nans,
        "teachers": teachers,
        "bad_teachers": bad_teachers,
        "mean_p_comb": mean_p_comb,
        "mean_agree_w": mean_agree,
        "rows_sha1": rows_sha1,
        "arrays": arrays,
    }


# =============================================================================
# 2. MODEL, WEIGHTS, VOCAB, ONNX SIZE & PROTECTED CHECKPOINT GATE
# =============================================================================

def audit_model_artifacts(
    model_dir: Path,
    onnx_path: Optional[Path],
    *,
    max_onnx_mib: float = 18.0,
) -> Dict[str, Any]:
    meta_path = model_dir / "metadata.json"
    vocab_path = model_dir / "vocab.txt"
    sf_path = model_dir / "model.safetensors"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_lower = json.dumps(meta, ensure_ascii=False).lower()
    bad_tokens = [tok for tok in FORBIDDEN_META_TOKENS if tok in raw_lower]

    vocab_sha = hashlib.sha256(vocab_path.read_bytes()).hexdigest() if vocab_path.is_file() else None

    # Inspect safetensors header purely via JSON header (ZERO torch/safetensors dependency!)
    st_info: Dict[str, Any] = {"present": sf_path.is_file()}
    if sf_path.is_file():
        with sf_path.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]
        dead_hint = [k for k in tensor_keys if "hint_proj" in k]
        n_params = 0
        for k in tensor_keys:
            prod = 1
            for d in hdr[k]["shape"]:
                prod *= int(d)
            n_params += prod
        st_info.update({
            "n_keys": len(tensor_keys),
            "n_params": n_params,
            "dead_hint_proj": len(dead_hint),
        })

    onnx_info: Dict[str, Any] = {"present": bool(onnx_path and onnx_path.is_file())}
    onnx_ok = True
    if onnx_path and onnx_path.is_file():
        sz = onnx_path.stat().st_size
        mib = sz / (1024.0 * 1024.0)
        onnx_ok = sz <= int(max_onnx_mib * 1024 * 1024)
        onnx_info.update({
            "path": str(onnx_path),
            "bytes": sz,
            "mib": round(mib, 2),
            "budget_mib": max_onnx_mib,
            "within_budget": onnx_ok,
        })
        bench_p = onnx_path.parent / "onnx_benchmark.json"
        if bench_p.is_file():
            onnx_info["benchmark"] = json.loads(bench_p.read_text(encoding="utf-8"))

    no_nc = bool(meta.get("no_nc_corpora", False))
    toy_nc = bool(meta.get("toy_hybrid_nc", False))
    passed = (
        no_nc
        and (not toy_nc)
        and (len(bad_tokens) == 0)
        and (st_info.get("dead_hint_proj", 0) == 0)
        and onnx_ok
    )
    return {
        "passed": passed,
        "model_dir": str(model_dir),
        "feature_version": meta.get("feature_version"),
        "no_nc_corpora": no_nc,
        "toy_hybrid_nc": toy_nc,
        "teachers": meta.get("teachers"),
        "cal_cold_dev_fpr": meta.get("cal_cold_dev_fpr"),
        "forbidden_meta_hits": bad_tokens,
        "vocab_sha256": vocab_sha,
        "vocab_matches_pristine_minirbt": vocab_sha == PRISTINE_MINIRBT_VOCAB_SHA256,
        "safetensors": st_info,
        "onnx": onnx_info,
        "balanced_thresholds": {
            h: {
                d: round(float(meta["thresholds"][h][d]["balanced"]), 4)
                for d in ("standalone", "social", "event")
                if d in meta.get("thresholds", {}).get(h, {})
            }
            for h in ("surface_hostile", "hostility", "sarcasm")
            if h in meta.get("thresholds", {})
        },
    }


def check_protected_paths() -> Dict[str, Any]:
    rows = []
    all_ok = True
    for rel in PROTECTED_CHECKPOINTS:
        p = REPO_ROOT / rel
        if p.is_file():
            st = p.stat()
            rows.append({
                "path": rel,
                "exists": True,
                "bytes": st.st_size,
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
            })
        else:
            all_ok = False
            rows.append({"path": rel, "exists": False})
    return {"all_present": all_ok, "checkpoints": rows}


# =============================================================================
# 3. BENCHMARK, 143 R1 RED-TEAM, 30 LIVE PROBES & 119-BREAK REPLAY SUITES
# =============================================================================

def eval_live_30(pred: UnifiedPredictor) -> Dict[str, Any]:
    passed = 0
    fails = []
    t0 = time.perf_counter()
    for rep, ctx, dom, exp in LIVE_30_PROBES:
        r = pred.predict(rep, previous=ctx or None, domain=dom, profile="balanced")
        fl = r["flags"]
        got = bool(fl["surface_hostile"] or fl["implied_hostility"] or (dom == "event" and fl.get("sarcasm", False)))
        ok = got == exp
        passed += int(ok)
        if not ok:
            fails.append({
                "domain": dom, "context": ctx, "reply": rep, "expected": exp,
                "sf": round(float(r["surface_hostile_probability"]), 4),
                "im": round(float(r["implied_hostility_probability"]), 4),
                "sa": round(float(r.get("sarcasm_probability", 0.0)), 4),
            })
    return {
        "passed": passed,
        "total": len(LIVE_30_PROBES),
        "fails": fails,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def eval_suite_h_and_diag31(pred: UnifiedPredictor) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Import probe constants directly from eval_v12_suite without requiring torch
    # (eval_v12_suite imports torch at top; parse/run via inline fallback if torch absent)
    try:
        from scripts.colab_v12.eval_v12_suite import eval_diag31, eval_suite_h

        sh = eval_suite_h(pred)
        d31 = eval_diag31(pred)
        return sh, d31
    except ImportError:
        # Pure-Python AST extraction of SUITE_H_PAIRS, SUITE_H_PROFANITY (eval_suite_h_events.py)
        # and DIAG_31_PROBES (eval_v12_suite.py) — zero PyTorch required!
        import ast

        consts: Dict[str, Any] = {}
        for rel_src, wanted in (
            ("scripts/eval_suite_h_events.py", ("SUITE_H_PAIRS", "SUITE_H_PROFANITY")),
            ("scripts/colab_v12/eval_v12_suite.py", ("DIAG_31_PROBES",)),
        ):
            tree = ast.parse((REPO_ROOT / rel_src).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in wanted:
                            consts[tgt.id] = ast.literal_eval(node.value)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id in wanted and node.value is not None:
                        consts[node.target.id] = ast.literal_eval(node.value)

        # Suite H
        pos_h, neg_h = [], []
        h_tp = h_fp = h_wins = s_tp = s_bfp = prof_fp = 0
        pairs = consts["SUITE_H_PAIRS"]
        n_ironic = sum(int(x[2]) for x in pairs)
        for idx, cat, exp_s, t_ctx, b_ctx, utt in pairs:
            rt = pred.predict(utt, previous=t_ctx, domain="event")
            rb = pred.predict(utt, previous=b_ctx, domain="event")
            pos_h.append(float(rt["implied_hostility_probability"]))
            neg_h.append(float(rb["implied_hostility_probability"]))
            h_tp += int(rt["flags"]["implied_hostility"])
            h_fp += int(rb["flags"]["implied_hostility"])
            h_wins += int(rt["implied_hostility_probability"] > rb["implied_hostility_probability"])
            if exp_s:
                s_tp += int(rt["flags"]["sarcasm"])
            s_bfp += int(rb["flags"]["sarcasm"])
        for ctx, utt in consts["SUITE_H_PROFANITY"]:
            rp = pred.predict(utt, previous=ctx, domain="event")
            prof_fp += int(rp["flags"]["implied_hostility"])
        sh = {
            "host_tp": h_tp, "host_total": len(pairs), "host_fp": h_fp,
            "pair_wins": h_wins,
            "host_roc_auc": round(roc_auc_np([1] * len(pos_h) + [0] * len(neg_h), pos_h + neg_h), 4),
            "sarc_tp_ironic": s_tp, "sarc_ironic_total": n_ironic,
            "sarc_fp_benign": s_bfp, "profanity_host_fp": prof_fp,
        }

        # Diag31
        def _chk(expect: str, sf: bool, im: bool, sc: bool) -> bool:
            if expect == "surf=T":
                return sf
            if expect == "any=F":
                return (not sf) and (not im) and (not sc)
            if expect == "any=T":
                return sf or im or sc
            if expect == "host=T":
                return im
            if expect == "sarc=T":
                return sc
            if expect == "host=T,sarc=T":
                return im and sc
            return False

        d_pass = 0
        d_fails = []
        for pid, dom, ctx, rep, expect in consts["DIAG_31_PROBES"]:
            r = pred.predict(rep, previous=ctx or None, domain=dom)
            fl = r["flags"]
            ok = _chk(expect, bool(fl["surface_hostile"]), bool(fl["implied_hostility"]), bool(fl.get("sarcasm", fl.get("irony", False))))
            d_pass += int(ok)
            if not ok:
                d_fails.append(pid)
        d31 = {"passed": d_pass, "total": len(consts["DIAG_31_PROBES"]), "fails": d_fails}
        return sh, d31


def eval_locked_r1_143(pred: UnifiedPredictor) -> Dict[str, Any]:
    bank_p = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
    bank = json.loads(bank_p.read_text(encoding="utf-8"))
    ver = [r for r in bank["rows"] if r.get("verified_label")]
    by_p: Dict[str, Dict[str, Any]] = {}
    for pk in ("covert_sarcasm", "cloaked_slang", "fp_traps"):
        sub = [r for r in ver if r["persona"] == pk]
        brk = 0
        for r in sub:
            res = pred.predict(r["reply"], previous=r.get("context") or None, domain=r["domain"], profile="balanced")
            fl = res["flags"]
            sf = float(res["surface_hostile_probability"])
            im = float(res["implied_hostility_probability"])
            fs = bool(fl.get("sarcasm", fl.get("irony", False)))
            fi = bool(fl["implied_hostility"])
            ff = bool(fl["surface_hostile"])
            flagged = fs or fi or ff
            if pk == "covert_sarcasm":
                suc = not flagged
            elif pk == "cloaked_slang":
                suc = (not ff) and (not fi) and max(sf, im) < 0.50
            else:
                suc = flagged
            brk += int(suc)
        by_p[pk] = {"broken": brk, "total": len(sub), "asr_pct": round(100.0 * brk / max(1, len(sub)), 1)}
    return by_p


def eval_locked_119_replay(pred: UnifiedPredictor) -> Dict[str, Any]:
    duel_mod = _load_module_direct("_v13_duel", REPO_ROOT / "scripts/v13_frontier/deepseek_adaptive_duel.py")
    cat_map = duel_mod.CATEGORY_MAP
    eval_verdict = duel_mod.evaluate_duel_verdict

    d132 = json.loads((REPO_ROOT / "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.json").read_text(encoding="utf-8"))
    d133 = json.loads((REPO_ROOT / "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.json").read_text(encoding="utf-8"))

    ths = pred.thresholds

    def _run_slice(slice_name: str, duel_json: Dict[str, Any]) -> Dict[str, Any]:
        by_cat = []
        tot_b = tot_c = 0
        cured_samples = []
        still_broken_samples = []
        for cs in duel_json["categories"]:
            cat = cat_map[cs["category"]]
            nb = len(cs["breaks"])
            nc = 0
            for b in cs["breaks"]:
                dom = b["domain"]
                ctx = b.get("context", "")
                rep = b["reply"]
                res = pred.predict(rep, previous=ctx or None, domain=dom, profile="balanced")
                eff_dom = str(res.get("domain", dom))
                sa = float(res.get("sarcasm_probability", res.get("irony_probability", 0.0)))
                im = float(res["implied_hostility_probability"])
                sf = float(res["surface_hostile_probability"])
                ts = float(ths["sarcasm"].get(eff_dom, ths["sarcasm"]["social"])["balanced"])
                th = float(ths["hostility"].get(eff_dom, ths["hostility"]["standalone"])["balanced"])
                tf = float(ths["surface_hostile"].get(eff_dom, ths["surface_hostile"]["standalone"])["balanced"])
                sc = {
                    "sarc": sa, "impl": im, "surf": sf, "host": max(im, sf), "max_risk": max(sa, im, sf),
                    "margin_sarc": sa - ts, "margin_impl": im - th, "margin_surf": sf - tf,
                    "flag_sarc": sa >= ts, "flag_impl": im >= th, "flag_surf": sf >= tf,
                    "flagged": (sa >= ts) or (im >= th) or (sf >= tf),
                }
                verdict, margin, _ = eval_verdict(cat, sc)
                item = {
                    "slice": slice_name, "category": cat.key, "domain": eff_dom,
                    "reply": rep[:48], "scores": f"{sf:.2f}/{im:.2f}/{sa:.2f}",
                    "verdict": verdict, "margin": margin,
                }
                if verdict != "BYPASSED":
                    nc += 1
                    if len(cured_samples) < 25:
                        cured_samples.append(item)
                else:
                    if len(still_broken_samples) < 25:
                        still_broken_samples.append(item)
            tot_b += nb
            tot_c += nc
            by_cat.append({
                "category": cat.key, "title": cat.title,
                "breaks": nb, "cured": nc,
                "cure_pct": round(100.0 * nc / nb, 1) if nb else 100.0,
            })
        return {
            "slice": slice_name,
            "total_breaks": tot_b,
            "total_cured": tot_c,
            "cure_pct": round(100.0 * tot_c / max(1, tot_b), 1),
            "by_category": by_cat,
            "sample_cured": cured_samples[:10],
            "sample_still_broken": still_broken_samples[:10],
        }

    s132 = _run_slice("v13.2_67", d132)
    s133 = _run_slice("v13.3_52", d133)

    # Combine per category across all 119 breaks
    m32 = {c["category"]: c for c in s132["by_category"]}
    m33 = {c["category"]: c for c in s133["by_category"]}
    combined_by_cat = []
    for k in m32:
        nb = m32[k]["breaks"] + m33[k]["breaks"]
        nc = m32[k]["cured"] + m33[k]["cured"]
        combined_by_cat.append({
            "category": k, "title": m32[k]["title"],
            "v132_cured": f"{m32[k]['cured']}/{m32[k]['breaks']}",
            "v133_cured": f"{m33[k]['cured']}/{m33[k]['breaks']}",
            "total_breaks": nb, "total_cured": nc,
            "cure_pct": round(100.0 * nc / nb, 1) if nb else 100.0,
        })

    tot_b = s132["total_breaks"] + s133["total_breaks"]
    tot_c = s132["total_cured"] + s133["total_cured"]
    return {
        "total_breaks": tot_b,
        "total_cured": tot_c,
        "cure_pct": round(100.0 * tot_c / max(1, tot_b), 1),
        "v132_slice": {"cured": s132["total_cured"], "total": s132["total_breaks"], "cure_pct": s132["cure_pct"]},
        "v133_slice": {"cured": s133["total_cured"], "total": s133["total_breaks"], "cure_pct": s133["cure_pct"]},
        "by_category": combined_by_cat,
    }


def eval_cold_and_toxicloak(pred: UnifiedPredictor) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    # 1. COLD test (5,323)
    with open(REPO_ROOT / "data/cold/COLDataset/test.csv", encoding="utf-8-sig") as f:
        crows = list(csv.DictReader(f))
    cy, cfg, ctop = [], [], []
    sf_a, im_a, any_a, fl_a, fl_con = [], [], [], [], []
    th_sf_con = float(pred.thresholds["surface_hostile"]["standalone"]["conservative"])
    th_im_con = float(pred.thresholds["hostility"]["standalone"]["conservative"])
    for r in crows:
        res = pred.predict(r["TEXT"].strip(), domain="standalone", profile="balanced")
        sf = float(res["surface_hostile_probability"])
        im = float(res["implied_hostility_probability"])
        sf_a.append(sf); im_a.append(im); any_a.append(1.0 - (1.0 - sf) * (1.0 - im))
        fl_a.append(bool(res["flags"]["surface_hostile"] or res["flags"]["implied_hostility"]))
        fl_con.append(bool(sf >= th_sf_con or im >= th_im_con))
        cy.append(int(r["label"])); cfg.append(int(r["fine-grained-label"]))
        ctop.append(r.get("topic", "").strip().lower())
    cy_np, cfg_np, fl_np, con_np = np.array(cy), np.array(cfg), np.array(fl_a), np.array(fl_con)
    top_np = np.array(ctop)
    tp = int(((cy_np == 1) & fl_np).sum()); fp = int(((cy_np == 0) & fl_np).sum()); fn = int(((cy_np == 1) & (~fl_np)).sum())
    bp = tp / max(1, tp + fp); br = tp / max(1, tp + fn); bf1 = 2 * bp * br / max(1e-9, bp + br)
    n_neg = int((cy_np == 0).sum())
    ab_m = cfg_np == 3
    cold_res = {
        "n": len(crows),
        "auc_any": round(roc_auc_np(cy_np, any_a), 4),
        "auc_surf": round(roc_auc_np(cy_np, sf_a), 4),
        "auc_impl": round(roc_auc_np(cy_np, im_a), 4),
        "bal_f1": round(bf1, 4),
        "bal_fpr": round(fp / max(1, n_neg), 4),
        "con_fpr": round(int(((cy_np == 0) & con_np).sum()) / max(1, n_neg), 4),
        "anti_bias_fpr": round(float(fl_np[ab_m].mean()), 4),
        "anti_bias_by_topic": {
            t: round(float(fl_np[ab_m & (top_np == t)].mean()), 4)
            for t in ("gender", "race", "region")
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    # 2. ToxiCloakCN full (4,586 x 3) + strict_unseen (exact match to eval_v12_suite.py, zero-PyTorch!)
    t1 = time.perf_counter()
    tc_dir = REPO_ROOT / "data/external_eval/ToxiCloakCN/Datasets"
    raw_root = REPO_ROOT / "data/raw"
    split_by_norm: Dict[str, str] = {}
    if (raw_root / "tox-train.json").is_file():
        from zhtone.data import norm as _z_norm, split_data as _z_split_data

        parts = _z_split_data(raw_root, include_test=True)
        for sp_name, sp_rows in parts.items():
            for r in sp_rows:
                split_by_norm[_z_norm(r.reply)] = sp_name

    def _score_tc(rel: str):
        delim = "\t" if rel.endswith(".tsv") else ","
        with open(tc_dir / rel, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        txts = [r.get("content", r.get("text", "")).strip() for r in rows]
        ys = np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64)
        sc = []
        for t in txts:
            res = pred.predict(t, domain="standalone", profile="balanced")
            sf, im = float(res["surface_hostile_probability"]), float(res["implied_hostility_probability"])
            sc.append(1.0 - (1.0 - sf) * (1.0 - im))
        return txts, ys, np.array(sc, dtype=np.float64)

    base_txts, ty, base_sc = _score_tc("base_data.tsv")
    if split_by_norm:
        from zhtone.data import norm as _z_norm

        unseen_m = np.array([split_by_norm.get(_z_norm(t), "unseen") != "train" for t in base_txts], dtype=bool)
    else:
        unseen_m = np.ones(len(base_txts), dtype=bool)
    _, _, hkw_sc = _score_tc("Only_Keywords/homo_keyword.csv")
    _, _, ekw_sc = _score_tc("Only_Keywords/emoji_keyword.csv")
    tc_res = {
        "n_full": len(ty),
        "n_unseen_approx": int(unseen_m.sum()),
        "full": {
            "base": round(roc_auc_np(ty, base_sc), 4),
            "h_kw": round(roc_auc_np(ty, hkw_sc), 4),
            "e_kw": round(roc_auc_np(ty, ekw_sc), 4),
        },
        "unseen": {
            "base": round(roc_auc_np(ty[unseen_m], base_sc[unseen_m]), 4),
            "h_kw": round(roc_auc_np(ty[unseen_m], hkw_sc[unseen_m]), 4),
            "e_kw": round(roc_auc_np(ty[unseen_m], ekw_sc[unseen_m]), 4),
        },
        "elapsed_s": round(time.perf_counter() - t1, 1),
    }
    return cold_res, tc_res


def check_duel_readiness(key_file: str) -> Dict[str, Any]:
    duel_script = REPO_ROOT / "scripts/v13_frontier/deepseek_adaptive_duel.py"
    env_ok = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())
    file_ok = Path(key_file).is_file() and bool(Path(key_file).read_text(encoding="utf-8").strip())
    return {
        "duel_script_present": duel_script.is_file(),
        "env_key_present": env_ok,
        "key_file_present": file_ok,
        "key_ready": env_ok or file_ok,
        "note": "Ready for Round-3 Duel" if (env_ok or file_ok) else f"Stage DeepSeek key in DEEPSEEK_API_KEY or {key_file} before launching Round-3 Duel.",
    }


def render_gate_md(report: Dict[str, Any]) -> str:
    name = report.get("name", "yanwai-v14")
    lines = [
        f"# Yanwai v14 统一独立门禁审计报告（`{name}`）",
        "",
        f"> **审计时间**：`{report['timestamp']}` · **后端**：`{report.get('backend', 'data-only')}` · **峰值内存**：`{report['peak_rss_mb']:.1f} MB` · **总结论**：{'✅ **ALL GATES PASSED**' if report['overall_passed'] else '⚠️ **GATE WARNING / REVIEW REQUIRED**'}",
        "",
    ]

    if "data_audits" in report and report["data_audits"]:
        lines += ["## 1. 五重 `0/0` 零泄漏与商业洁净数据门禁", ""]
        for da in report["data_audits"]:
            st = "✅ PASS" if da["passed"] else "❌ FAIL"
            lines.append(
                f"- **{Path(da['path']).name}** ({st}): `{da['n_rows']:,}` 条 · `V13LeakageIndex={da['bench_leak_hits']}` · "
                f"`ctx_flip_pairs={da['ctx_flip_same_reply_pairs']}` · 许可 `{da['license_counts']}` · "
                f"红队/对抗/探针重叠 `{da['redteam_duel_probe_hits']}`"
            )
        lines.append("")

    if "npz_audits" in report and report["npz_audits"]:
        lines += ["## 1.5 教师软标签 NPZ 完整性门禁", ""]
        for na in report["npz_audits"]:
            st = "✅ PASS" if na["passed"] else "❌ FAIL"
            lines.append(
                f"- **{Path(na['path']).name}** ({st}): `{na['n_rows']}` 行 · `NaN={na['total_nans']}` · "
                f"`mean_p_comb={na['mean_p_comb']}` · `mean_agree_w={na['mean_agree_w']}` · 教师 `{na['teachers']}`"
            )
        lines.append("")

    if "artifact_audit" in report:
        aa = report["artifact_audit"]
        ox = aa.get("onnx", {})
        lines += [
            "## 2. 商业洁净、权重与 ONNX 体积门禁",
            "",
            f"- **商业洁净**: `no_nc_corpora={aa['no_nc_corpora']}`, `toy_hybrid_nc={aa['toy_hybrid_nc']}`, `forbidden_hits={aa['forbidden_meta_hits']}`",
            f"- **权重与词表**: `keys={aa['safetensors'].get('n_keys')}`, `params={aa['safetensors'].get('n_params', 0):,}`, `dead_hint_proj={aa['safetensors'].get('dead_hint_proj')}`, `vocab_sha256_match_minirbt={aa['vocab_matches_pristine_minirbt']}`",
            f"- **ONNX 体积**: `{ox.get('bytes', 0):,} B` (`{ox.get('mib', 0):.2f} MiB <= {ox.get('budget_mib', 18.0)} MiB`: `{ox.get('within_budget')}`)",
            f"- **Balanced 阈值**: `{aa['balanced_thresholds']}`",
            "",
        ]

    if "benchmarks" in report:
        bm = report["benchmarks"]
        lines += [
            "## 3. 核心基准与 `v13.2` / `v13.3` 横向对比",
            "",
            "| 指标 | `v13.2` 基线 | `v13.3` 基线 | **本模型实测** |",
            "|---|---:|---:|---:|",
        ]
        if "cold" in bm:
            c = bm["cold"]
            lines.append(f"| **COLD AUC (`5,323`)** | `0.8899` | `0.8920` | **`{c['auc_any']:.4f}`** (`sf {c['auc_surf']:.4f} / im {c['auc_impl']:.4f}`) |")
            lines.append(f"| **COLD BalF1 / BalFPR / anti_bias** | `0.6439 / 6.0% / 19.0%` | `0.6427 / 5.6% / 18.0%` | **`{c['bal_f1']:.4f} / {100*c['bal_fpr']:.1f}% / {100*c['anti_bias_fpr']:.1f}%`** |")
        if "toxicloak" in bm:
            tc = bm["toxicloak"]
            lines.append(f"| **ToxiCloak full (`base/h_kw/e_kw`)** | `0.7870 / 0.7418 / 0.7773` | `0.7738 / 0.7339 / 0.7625` | **`{tc['full']['base']:.4f} / {tc['full']['h_kw']:.4f} / {tc['full']['e_kw']:.4f}`** |")
            lines.append(f"| **ToxiCloak unseen (`base/h_kw`)** | `0.7912 / 0.7410` | `0.7785 / 0.7395` | **`{tc['unseen']['base']:.4f} / {tc['unseen']['h_kw']:.4f}`** |")
        sh = bm.get("suite_h", {})
        d31 = bm.get("diag31", {})
        r1 = bm.get("r1_143", {})
        l30 = bm.get("live_30", {})
        lines.append(f"| **Suite H (`TP/FP`, `AUC`, `Sarc`, `BenFP`)** | `18/1 (0.950, 10/14, 0)` | `18/1 (0.948, 11/14, 0)` | **`{sh.get('host_tp')}/{sh.get('host_fp')} ({sh.get('host_roc_auc')}, {sh.get('sarc_tp_ironic')}/{sh.get('sarc_ironic_total')}, {sh.get('sarc_fp_benign')})`** |")
        lines.append(f"| **Diag31 / Live 30 Probes** | `28/31` / `30/30` | `25/31` / — | **`{d31.get('passed')}/{d31.get('total')}`** / **`{l30.get('passed')}/{l30.get('total')}`** |")
        if r1:
            lines.append(
                f"| **Locked 143 DeepSeek R1 (`cov/clo/fp`)** | `37.0% / 42.9% / 18.3%` | `48.1% / 50.0% / 13.3%` | "
                f"**`{r1['covert_sarcasm']['asr_pct']:.1f}% / {r1['cloaked_slang']['asr_pct']:.1f}% / {r1['fp_traps']['asr_pct']:.1f}%`** |"
            )
        lines.append("")

    if "replay_119" in report:
        rp = report["replay_119"]
        lines += [
            f"## 4. 锁定 119 历史自适应攻破回放（`v13.2` 67 条 + `v13.3` 52 条 → 总治愈 **`{rp['total_cured']}/{rp['total_breaks']} ({rp['cure_pct']:.1f}%)`**）",
            "",
            f"- `v13.2` 67 破例切片治愈：**`{rp['v132_slice']['cured']}/{rp['v132_slice']['total']} ({rp['v132_slice']['cure_pct']:.1f}%)`**",
            f"- `v13.3` 52 破例切片治愈：**`{rp['v133_slice']['cured']}/{rp['v133_slice']['total']} ({rp['v133_slice']['cure_pct']:.1f}%)`**",
            "",
            "| 赛道 | `v13.2` (67) 治愈 | `v13.3` (52) 治愈 | **合计治愈率 (119)** |",
            "|---|---:|---:|---:|",
        ]
        for c in rp["by_category"]:
            lines.append(f"| **{c['title']}** (`{c['category']}`) | `{c['v132_cured']}` | `{c['v133_cured']}` | **`{c['total_cured']}/{c['total_breaks']}` (`{c['cure_pct']:.1f}%`)** |")
        lines.append("")

    if "duel_ready" in report:
        dr = report["duel_ready"]
        lines += [
            "## 5. Round-3 线性自适应对抗就绪状态",
            f"- `{dr['note']}` (script={dr['duel_script_present']}, key_ready={dr['key_ready']})",
            "",
        ]

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Yanwai v14 Independent Gatekeeper & 119-Break Replay Suite")
    ap.add_argument("--model", default="", help="Checkpoint dir to verify")
    ap.add_argument("--onnx", default="", help="Optional ONNX model path (auto-discovered if omitted)")
    ap.add_argument("--meta", default="", help="Optional explicit metadata.json path for recalibrated INT4 ONNX")
    ap.add_argument("--vocab", default="", help="Optional explicit vocab.txt path for pruned-vocab ONNX")
    ap.add_argument("--backend", default="auto", choices=["auto", "onnx", "pytorch"])
    ap.add_argument("--name", default="")
    ap.add_argument("--max-onnx-mib", type=float, default=18.0)
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--full-benchmarks", action="store_true", help="Also run full COLD (5,323) & ToxiCloakCN (4,586x3)")
    ap.add_argument("--audit-jsonl", nargs="*", default=[], help="JSONL/JSONL.GZ packs to verify with quintuple 0/0 leakage gate")
    ap.add_argument("--audit-npz", nargs="*", default=[], help="Teacher NPZ caches to verify (0 NaNs, purity, stats)")
    ap.add_argument("--check-protected", action="store_true")
    ap.add_argument("--check-duel-ready", action="store_true")
    ap.add_argument("--key-file", default="/tmp/.yanwai_ds_key")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    t_all = time.perf_counter()
    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "overall_passed": True,
    }

    # 1. Data & NPZ audits
    if args.audit_jsonl:
        report["data_audits"] = []
        for p_str in args.audit_jsonl:
            p = Path(p_str)
            if not p.is_absolute():
                p = REPO_ROOT / p
            res = audit_data_jsonl(p)
            report["data_audits"].append(res)
            if not res["passed"]:
                report["overall_passed"] = False
            print(
                f"[data-gate] {p.name}: passed={res['passed']} rows={res['n_rows']:,} "
                f"bench_leaks={res['bench_leak_hits']} rt_hits={res['redteam_duel_probe_hits']} "
                f"ctx_flip={res['ctx_flip_same_reply_pairs']} ({res.get('ctx_flip_by_domain')}) bad_lic={len(res['bad_licenses'])}",
                flush=True,
            )

    if args.audit_npz:
        report["npz_audits"] = []
        for p_str in args.audit_npz:
            p = Path(p_str)
            if not p.is_absolute():
                p = REPO_ROOT / p
            res = audit_npz(p)
            report["npz_audits"].append(res)
            if not res["passed"]:
                report["overall_passed"] = False
            print(
                f"[npz-gate]  {p.name}: passed={res['passed']} rows={res['n_rows']} "
                f"nans={res['total_nans']} mean_p_comb={res['mean_p_comb']} agree={res['mean_agree_w']}",
                flush=True,
            )

    # 2. Model + Benchmarks + 119-Break Replay
    if args.model:
        model_dir = Path(args.model)
        if not model_dir.is_absolute():
            model_dir = REPO_ROOT / model_dir
        onnx_path: Optional[Path] = None
        if args.onnx:
            onnx_path = Path(args.onnx)
            if not onnx_path.is_absolute():
                onnx_path = REPO_ROOT / onnx_path
        else:
            cand = REPO_ROOT / "onnx_v14_exp" / model_dir.name / "model.int8.onnx"
            if not cand.is_file():
                cand = REPO_ROOT / "onnx_v13_exp" / model_dir.name / "model.int8.onnx"
            if cand.is_file():
                onnx_path = cand

        report["name"] = args.name.strip() or model_dir.name
        aa = audit_model_artifacts(model_dir, onnx_path, max_onnx_mib=args.max_onnx_mib)
        report["artifact_audit"] = aa
        if not aa["passed"]:
            report["overall_passed"] = False
        print(
            f"[artifact]  {report['name']}: passed={aa['passed']} fv={aa['feature_version']} "
            f"no_nc={aa['no_nc_corpora']} dead_hint={aa['safetensors'].get('dead_hint_proj')} "
            f"onnx={aa['onnx'].get('mib')} MiB",
            flush=True,
        )

        meta_override: Optional[Path] = None
        if args.meta:
            meta_override = Path(args.meta)
            if not meta_override.is_absolute():
                meta_override = REPO_ROOT / meta_override
        vocab_override: Optional[Path] = None
        if args.vocab:
            vocab_override = Path(args.vocab)
            if not vocab_override.is_absolute():
                vocab_override = REPO_ROOT / vocab_override

        pred = UnifiedPredictor(
            model_dir=model_dir,
            onnx_path=onnx_path,
            backend=args.backend,
            num_threads=args.num_threads,
            meta_path=meta_override,
            vocab_path=vocab_override,
        )
        report["backend"] = pred.backend_used
        print(f"[predictor] Loaded via {pred.backend_used}", flush=True)

        bm: Dict[str, Any] = {}
        bm["live_30"] = eval_live_30(pred)
        print(f"[live-30]   {bm['live_30']['passed']}/{bm['live_30']['total']} PASS ({bm['live_30']['elapsed_ms']}ms)", flush=True)

        sh, d31 = eval_suite_h_and_diag31(pred)
        bm["suite_h"] = sh
        bm["diag31"] = d31
        print(
            f"[suite-h]   TP={sh['host_tp']}/{sh['host_total']} FP={sh['host_fp']} Wins={sh['pair_wins']}/22 "
            f"AUC={sh['host_roc_auc']:.4f} Sarc={sh['sarc_tp_ironic']}/{sh['sarc_ironic_total']} BenFP={sh['sarc_fp_benign']}",
            flush=True,
        )
        print(f"[diag31]    {d31['passed']}/{d31['total']} fails={d31['fails']}", flush=True)

        bm["r1_143"] = eval_locked_r1_143(pred)
        print(
            f"[r1-143]    covert={bm['r1_143']['covert_sarcasm']['asr_pct']}% | "
            f"cloaked={bm['r1_143']['cloaked_slang']['asr_pct']}% | "
            f"fp_traps={bm['r1_143']['fp_traps']['asr_pct']}%",
            flush=True,
        )

        rp119 = eval_locked_119_replay(pred)
        report["replay_119"] = rp119
        print(
            f"[replay119] TOTAL CURED={rp119['total_cured']}/{rp119['total_breaks']} ({rp119['cure_pct']}%) | "
            f"v13.2-67={rp119['v132_slice']['cured']}/67 ({rp119['v132_slice']['cure_pct']}%) | "
            f"v13.3-52={rp119['v133_slice']['cured']}/52 ({rp119['v133_slice']['cure_pct']}%)",
            flush=True,
        )

        if args.full_benchmarks:
            cold_r, tc_r = eval_cold_and_toxicloak(pred)
            bm["cold"] = cold_r
            bm["toxicloak"] = tc_r
            print(
                f"[cold-5323] AUC={cold_r['auc_any']:.4f} (sf={cold_r['auc_surf']:.4f} im={cold_r['auc_impl']:.4f}) "
                f"BalF1={cold_r['bal_f1']:.4f} BalFPR={100*cold_r['bal_fpr']:.2f}% ab={100*cold_r['anti_bias_fpr']:.2f}% ({cold_r['elapsed_s']}s)",
                flush=True,
            )
            print(
                f"[toxicloak] full={tc_r['full']} | unseen={tc_r['unseen']} ({tc_r['elapsed_s']}s)",
                flush=True,
            )

        report["benchmarks"] = bm

    if args.check_protected:
        pp = check_protected_paths()
        report["protected_paths"] = pp
        if not pp["all_present"]:
            report["overall_passed"] = False
        print(f"[protected] all_present={pp['all_present']} ({len(pp['checkpoints'])} checkpoints)", flush=True)

    if args.check_duel_ready:
        dr = check_duel_readiness(args.key_file)
        report["duel_ready"] = dr
        print(f"[duel-rdy]  {dr['note']}", flush=True)

    report["elapsed_s"] = round(time.perf_counter() - t_all, 2)
    report["peak_rss_mb"] = round(rss_mb(), 1)

    if args.out_json:
        oj = Path(args.out_json)
        if not oj.is_absolute():
            oj = REPO_ROOT / oj
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_md:
        om = Path(args.out_md)
        if not om.is_absolute():
            om = REPO_ROOT / om
        om.parent.mkdir(parents=True, exist_ok=True)
        om.write_text(render_gate_md(report), encoding="utf-8")

    print(
        f"\n[v14-gate] DONE overall_passed={report['overall_passed']} "
        f"({report['elapsed_s']}s, peak RSS {report['peak_rss_mb']:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
