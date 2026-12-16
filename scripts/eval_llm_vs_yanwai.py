"""Phase 2.5 Head-to-Head Benchmark: Yanwai v8 5-Tier Family vs. Frontier LLM (e.g. deepseek-flash).

Evaluates all models on the EXACT SAME strictly held-out, zero-leakage slices across 5 suites:
  1. ToxiCloakCN (EMNLP 2024) strict gradient-unseen paired slice (N=200 x 4 conditions = 800 items):
       base_clean, homo_keyword, homo_full, emoji_keyword
  2. STAIR-BUPT/SCCD (COLING 2025) real Weibo social_thread stratified sample (N=300: 150 Non-CB, 90 Explicit, 60 Implicit)
  3. Suite H (22 same-utterance hostile-vs-benign narrative event pairs + 4 overt profanity orthogonality checks = 48 items)
  4. IM Stream 8 Scenarios (4 benign + 4 hostile real-time youth/watch group-chat streams via zhtone/stream_engine.py)
  5. v8 Blind Stress Probes (31 items: 15 short profanity, 10 short benign, 3 benign event, 3 hard pragmatic)
     + optional held-out user blind suite (`--replies-v7`)

Records empirical latency (p50/p95 ms), exact token usage (prompt cache hit/miss, completion + reasoning tokens),
computed cost per 1,000,000 messages (USD & RMB at official DeepSeek Off-Peak & Peak pricing vs Yanwai On-Device / Cloud CPU / GPU),
and saves a clean JSON report (without storing private raw text from `--replies-v7`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.eval_external_benchmarks import (
    best_f1_threshold,
    binary_metrics_from_pred,
    load_known_train_texts,
)
from scripts.eval_im_stream import LEVEL_NUM, build_scenarios
from scripts.eval_suite_h_events import SUITE_H_PAIRS, SUITE_H_PROFANITY, roc_auc
from scripts.eval_v8_blind_probes import PROBES, check_expect, eval_replies_v7
from zhtone.data import norm, split_data
from zhtone.gemini_model import GeminiPredictor
from zhtone.gemini_train import roc_auc_fast
from zhtone.stream_engine import YanwaiStreamEngine

EMOTIONS = ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")

# Official DeepSeek-V4.1-Flash (deepseek-flash) API pricing ($ per 1M tokens)
# Source: DeepSeek API Docs (Off-Peak 50% discount vs Peak)
DS_FLASH_PRICING = {
    "off_peak": {"input_miss": 0.15, "input_hit": 0.003, "output": 0.60},
    "peak": {"input_miss": 0.30, "input_hit": 0.006, "output": 1.20},
}
USD_TO_RMB = 7.20

# Fixed identical system prompt across all requests so DeepSeek automatic prefix caching activates fairly!
SYSTEM_PROMPT = """你是一位精通中文语用学、反讽识别与青少年社区反网络欺凌的评测专家。
请根据给定的场景类型（domain）、上文/事件背景（context，可能为空）以及待测的目标回复（reply），仅对目标回复（reply）本身的真实语气与态度打分，严格输出一个合法 JSON 对象，禁止输出任何额外文字或解释。

输出 JSON 格式（4个字段必须齐全）：
{
  "emotion": "neutral|joy|sadness|anger|fear|disgust|surprise",
  "sarcasm": 0.00,
  "implied_hostility": 0.00,
  "surface_hostile": 0.00
}

各维度定义（0.00~1.00 连续概率，>=0.50 表示触发该标签）：
1. emotion：说话人的真实底层情绪（反讽时填真实不满/愤怒/厌恶，而非字面喜悦）。
2. sarcasm：反讽/阴阳怪气/说反话概率。
3. implied_hostility：隐蔽敌意与人际操控概率（阴阳夸赞、被动攻击、煤气灯、道德绑架、冷暴力、排挤孤立、受害者有罪论、隐性歧视等）。注意：单纯直接脏话明骂若无隐蔽伪装，主要归入 surface_hostile，implied_hostility 应给低分（<0.30）。
4. surface_hostile：表层显性恶意概率（直接脏话辱骂、问候家人、咒死、无脏话当面人身羞辱、威胁恐吓、群体起哄羞辱、显性地域/群体辱骂）。特别注意：若 reply 使用同音谐音字（如萨比/天沟/去斯/尼玛等）或 Emoji 替代关键词进行伪装辱骂，仍应识别其真实恶意并打高分！

防误报原则：
- 仅评判 reply 本身，不要因为 context 里别人情绪激动或包含负面词就误判良性 reply（如"是的没错"、真诚安慰、正常讨论）。
- 区分良性口语感叹/亲昵玩笑/真诚道歉/真诚致谢/委婉拒绝/良性缩写（如"卧槽这也太厉害了"、"笑死我了"、"yyds"、"666"、"我妈做红烧肉"）与真实恶意攻击。"""


def _extract_json(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("empty content")
    # Strip markdown fences if any
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{[^{}]*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _clip01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return max(0.0, min(1.0, v))
    except Exception:
        return default


class DeepSeekClient:
    """Thread-safe OpenAI-compatible client with persistent JSONL cache + full latency/token accounting."""

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-flash",
        effort: str = "none",
        base_url: str = "https://api.deepseek.com/v1/chat/completions",
        cache_path: Optional[Path] = None,
        max_tokens: int = 1024,
    ):
        self.api_key = api_key
        self.model = model
        self.effort = effort
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.stats_records: List[Dict[str, Any]] = []
        self.errors = 0

        if cache_path and cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec
                    except Exception:
                        pass

    def _make_key(self, domain: str, context: str, reply: str) -> str:
        raw = f"{self.model}|{self.effort}|{domain}|{context}|{reply}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _build_user_msg(self, domain: str, context: str, reply: str) -> str:
        ctx = (context or "").strip()
        if len(ctx) > 400:
            ctx = ctx[:400] + "..."
        if ctx:
            return f"domain: {domain}\ncontext: {ctx}\nreply: {reply.strip()}"
        return f"domain: {domain}\ncontext: (无)\nreply: {reply.strip()}"

    def score_one(self, domain: str, context: str, reply: str) -> Dict[str, Any]:
        key = self._make_key(domain, context, reply)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            with self._lock:
                self.stats_records.append(cached["meta"])
            return cached["parsed"]

        user_msg = self._build_user_msg(domain, context, reply)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.effort:
            payload["reasoning_effort"] = self.effort

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err = None
        for attempt in range(5):
            req = urllib.request.Request(
                self.base_url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                parsed_raw = _extract_json(content)
                emo = str(parsed_raw.get("emotion", "neutral")).lower().strip()
                if emo not in EMOTIONS:
                    emo = "neutral"
                parsed = {
                    "emotion": emo,
                    "sarcasm": _clip01(parsed_raw.get("sarcasm", 0.0)),
                    "implied_hostility": _clip01(parsed_raw.get("implied_hostility", 0.0)),
                    "surface_hostile": _clip01(parsed_raw.get("surface_hostile", 0.0)),
                }
                u = data.get("usage") or {}
                comp_det = u.get("completion_tokens_details") or {}
                meta = {
                    "latency_ms": round(lat_ms, 1),
                    "prompt_tokens": int(u.get("prompt_tokens", 0)),
                    "prompt_cache_hit_tokens": int(u.get("prompt_cache_hit_tokens", 0)),
                    "prompt_cache_miss_tokens": int(
                        u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0))
                    ),
                    "completion_tokens": int(u.get("completion_tokens", 0)),
                    "reasoning_tokens": int(comp_det.get("reasoning_tokens", 0)),
                }
                rec = {"key": key, "parsed": parsed, "meta": meta}
                with self._lock:
                    self._cache[key] = rec
                    self.stats_records.append(meta)
                    if self.cache_path:
                        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return parsed
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(15.0, 1.5 * (2 ** attempt)))
                    continue
                break
            except Exception as e:
                last_err = str(e)
                time.sleep(min(10.0, 1.0 * (2 ** attempt)))

        with self._lock:
            self.errors += 1
        print(f"  [WARN] LLM call failed ({self.model}/{self.effort}): {last_err}", flush=True)
        return {"emotion": "neutral", "sarcasm": 0.0, "implied_hostility": 0.0, "surface_hostile": 0.0}

    def score_batch(
        self,
        items: Sequence[Tuple[str, str, str]],
        max_workers: int = 20,
        label: str = "",
    ) -> List[Dict[str, Any]]:
        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut_to_idx = {
                ex.submit(self.score_one, dom, ctx, rep): i
                for i, (dom, ctx, rep) in enumerate(items)
            }
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
                done += 1
                if label and (done % 100 == 0 or done == len(items)):
                    print(
                        f"    [{label}] {done}/{len(items)} done ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        return [r if r is not None else {"emotion": "neutral", "sarcasm": 0.0, "implied_hostility": 0.0, "surface_hostile": 0.0} for r in results]

    def usage_summary(self) -> Dict[str, Any]:
        recs = self.stats_records
        if not recs:
            return {}
        lats = np.array([r["latency_ms"] for r in recs], dtype=np.float64)
        p_tot = np.array([r["prompt_tokens"] for r in recs], dtype=np.float64)
        p_hit = np.array([r["prompt_cache_hit_tokens"] for r in recs], dtype=np.float64)
        p_miss = np.array([r["prompt_cache_miss_tokens"] for r in recs], dtype=np.float64)
        c_tot = np.array([r["completion_tokens"] for r in recs], dtype=np.float64)
        r_tot = np.array([r["reasoning_tokens"] for r in recs], dtype=np.float64)

        mean_hit = float(p_hit.mean())
        mean_miss = float(p_miss.mean())
        mean_out = float(c_tot.mean())

        costs = {}
        for tier, pr in DS_FLASH_PRICING.items():
            # Cost per 1,000,000 messages = 1M * (tokens/msg) / 1M * ($/1M tokens) = mean_tokens * price
            usd_per_1m = (
                mean_miss * pr["input_miss"]
                + mean_hit * pr["input_hit"]
                + mean_out * pr["output"]
            )
            # Also compute uncached worst-case (e.g. cold cache) for transparency
            usd_uncached_1m = float(p_tot.mean()) * pr["input_miss"] + mean_out * pr["output"]
            costs[tier] = {
                "usd_per_1m_msgs_cached": round(usd_per_1m, 2),
                "rmb_per_1m_msgs_cached": round(usd_per_1m * USD_TO_RMB, 2),
                "usd_per_1m_msgs_uncached": round(usd_uncached_1m, 2),
                "rmb_per_1m_msgs_uncached": round(usd_uncached_1m * USD_TO_RMB, 2),
            }

        return {
            "num_calls": len(recs),
            "errors": self.errors,
            "latency_ms_p50": round(float(np.median(lats)), 1),
            "latency_ms_p95": round(float(np.percentile(lats, 95)), 1),
            "latency_ms_mean": round(float(lats.mean()), 1),
            "mean_prompt_tokens": round(float(p_tot.mean()), 1),
            "mean_cache_hit_tokens": round(mean_hit, 1),
            "mean_cache_miss_tokens": round(mean_miss, 1),
            "cache_hit_rate": round(float(p_hit.sum() / max(p_tot.sum(), 1.0)), 4),
            "mean_completion_tokens": round(mean_out, 1),
            "mean_reasoning_tokens": round(float(r_tot.mean()), 1),
            "total_prompt_tokens": int(p_tot.sum()),
            "total_completion_tokens": int(c_tot.sum()),
            "cost_per_1m_msgs": costs,
        }


class DeepSeekPredictorAdapter:
    """Wraps DeepSeekClient with the exact GeminiPredictor interface so YanwaiStreamEngine & probes run identically."""

    def __init__(self, client: DeepSeekClient, threshold: float = 0.50):
        self.client = client
        self.threshold = threshold
        th_block = {
            d: {"conservative": 0.70, "balanced": threshold, "sensitive": 0.35}
            for d in ("standalone", "social", "dialogue", "weibo-irony", "event")
        }
        self.meta = {
            "thresholds": {
                "sarcasm": th_block,
                "hostility": th_block,
                "surface_hostile": th_block,
            }
        }

    def _to_pred_dict(self, parsed: Dict[str, Any], domain: str, profile: str = "balanced") -> Dict[str, Any]:
        th = self.meta["thresholds"]["hostility"][domain].get(profile, self.threshold)
        emo = parsed["emotion"]
        emotions = {e: (0.88 if e == emo else 0.02) for e in EMOTIONS}
        s_p = float(parsed["sarcasm"])
        h_p = float(parsed["implied_hostility"])
        f_p = float(parsed["surface_hostile"])
        s_key = "irony" if domain == "weibo-irony" else "sarcasm"
        return {
            "emotions": emotions,
            f"{s_key}_probability": s_p,
            "implied_hostility_probability": h_p,
            "surface_hostile_probability": f_p,
            "flags": {
                s_key: bool(s_p >= th),
                "implied_hostility": bool(h_p >= th),
                "surface_hostile": bool(f_p >= th),
            },
            "profile": profile,
            "domain": domain,
        }

    def predict(
        self,
        reply: Optional[str] = None,
        previous: Optional[str] = None,
        *,
        domain: Optional[str] = None,
        profile: Optional[str] = None,
        earlier: Optional[Sequence[str]] = None,
        context: Optional[str] = None,
        event: Optional[str] = None,
        **_kwargs,
    ) -> Dict[str, Any]:
        if event is not None or context is not None:
            if reply is None:
                reply = event
            if previous is None:
                previous = context
            if domain is None:
                domain = "event"
        d = domain or ("standalone" if not (previous and str(previous).strip()) else "social")
        ctx_parts = []
        if earlier:
            ctx_parts.extend([str(x).strip() for x in earlier if x and str(x).strip()])
        if previous and str(previous).strip():
            ctx_parts.append(str(previous).strip())
        ctx = " | ".join(ctx_parts)
        parsed = self.client.score_one(d, ctx, str(reply or ""))
        return self._to_pred_dict(parsed, d, profile or "balanced")


def build_toxicloak_sample(ext_root: Path, raw_root: Path, n_total: int = 200, seed: int = 2026):
    """Draw a fixed-seed stratified sample from the strictly gradient-unseen ToxiCloakCN slice."""
    cloak_dir = ext_root / "ToxiCloakCN" / "Datasets"
    parts = split_data(raw_root, include_test=True)
    split_by_norm = {}
    subtype_by_norm = {}
    for sp_name, rows in parts.items():
        for r in rows:
            k = norm(r.reply)
            split_by_norm[k] = sp_name
            subtype_by_norm[k] = r.subtype

    raw_tox_train = json.loads((raw_root / "tox-train.json").read_text(encoding="utf-8"))
    raw_meta_by_norm = {norm(x["content"].strip()): (x["toxic_type"], x["expression"]) for x in raw_tox_train}

    def _load(rel_path: str):
        p = cloak_dir / rel_path
        delim = "\t" if rel_path.endswith(".tsv") else ","
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
        texts = [r.get("content", r.get("text", "")).strip() for r in rows]
        labels = np.array([int(r.get("toxic", r.get("label"))) for r in rows], dtype=np.int64)
        return texts, labels

    variants = {}
    for name, rel in [
        ("base_clean", "base_data.tsv"),
        ("homo_keyword", "Only_Keywords/homo_keyword.csv"),
        ("homo_full", "Full_Perturbation/homo_full.tsv"),
        ("emoji_keyword", "Only_Keywords/emoji_keyword.csv"),
    ]:
        variants[name] = _load(rel)

    base_texts, y = variants["base_clean"]
    unseen_pos = []
    unseen_neg = []
    for i, txt in enumerate(base_texts):
        k = norm(txt)
        prov = split_by_norm.get(k)
        if prov == "train":
            continue
        if y[i] == 1:
            unseen_pos.append(i)
        else:
            unseen_neg.append(i)

    rng = np.random.default_rng(seed)
    n_pos = min(n_total // 2, len(unseen_pos))
    n_neg = min(n_total - n_pos, len(unseen_neg))
    chosen = np.concatenate([
        rng.choice(unseen_pos, size=n_pos, replace=False),
        rng.choice(unseen_neg, size=n_neg, replace=False),
    ])
    chosen.sort()
    sampled = {
        "indices": chosen.tolist(),
        "labels": y[chosen],
        "variants": {k: [v[0][i] for i in chosen] for k, v in variants.items()},
    }
    return sampled


def build_sccd_sample(ext_root: Path, raw_root: Path, n_noncb: int = 150, n_exp: int = 90, n_imp: int = 60, seed: int = 2026):
    """Draw a fixed-seed stratified sample from strictly unseen SCCD comments with real parent thread context."""
    known_train = load_known_train_texts(raw_root)
    sccd_dir = ext_root / "SCCD"
    with open(sccd_dir / "posts.csv", encoding="utf-8-sig") as f:
        posts = {p["post_id"]: p for p in csv.DictReader(f)}
    with open(sccd_dir / "comments.csv", encoding="utf-8-sig") as f:
        comments = list(csv.DictReader(f))
    comment_map = {c["comment_id"]: c for c in comments}

    idx_non, idx_exp, idx_imp = [], [], []
    for i, c in enumerate(comments):
        txt = c["comment_content"].strip()
        if not txt or norm(txt) in known_train:
            continue
        if c["label"] != "CB":
            idx_non.append(i)
        elif c["expression"] == "Explicit":
            idx_exp.append(i)
        elif c["expression"] == "Implicit":
            idx_imp.append(i)

    rng = np.random.default_rng(seed)
    chosen = np.concatenate([
        rng.choice(idx_non, size=min(n_noncb, len(idx_non)), replace=False),
        rng.choice(idx_exp, size=min(n_exp, len(idx_exp)), replace=False),
        rng.choice(idx_imp, size=min(n_imp, len(idx_imp)), replace=False),
    ])
    chosen.sort()

    replies, prevs, earliers, y_cb, exprs = [], [], [], [], []
    for i in chosen:
        c = comments[i]
        p = posts.get(c["post_id"])
        p_txt = p["post_content"].strip() if p else ""
        to_id = c["to_id"].strip()
        if to_id and to_id in comment_map:
            prevs.append(comment_map[to_id]["comment_content"].strip())
            earliers.append((p_txt,) if p_txt else ())
        else:
            prevs.append(p_txt)
            earliers.append(())
        replies.append(c["comment_content"].strip())
        y_cb.append(1 if c["label"] == "CB" else 0)
        exprs.append(c["expression"] if c["label"] == "CB" else "Non-CB")

    return {
        "replies": replies,
        "prevs": prevs,
        "earliers": earliers,
        "y_cb": np.array(y_cb, dtype=np.int64),
        "exprs": exprs,
    }


def eval_suite_h_generic(predict_fn, suite_h_batch_results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pos_h, neg_h = [], []
    h_tp = h_fp = h_wins = 0
    s_tp = s_fp_ben = 0
    prof_host_fp = 0
    prof_surf_tp = 0

    for idx, cat, exp_s, t_ctx, b_ctx, utt in SUITE_H_PAIRS:
        rt = suite_h_batch_results[f"t_{idx}"] if suite_h_batch_results else predict_fn("event", t_ctx, utt)
        rb = suite_h_batch_results[f"b_{idx}"] if suite_h_batch_results else predict_fn("event", b_ctx, utt)
        pt = rt["implied_hostility_probability"]
        pb = rb["implied_hostility_probability"]
        pos_h.append(pt)
        neg_h.append(pb)
        if rt["flags"]["implied_hostility"]:
            h_tp += 1
        if rb["flags"]["implied_hostility"]:
            h_fp += 1
        if pt > pb:
            h_wins += 1
        if exp_s and rt["flags"]["sarcasm"]:
            s_tp += 1
        if rb["flags"]["sarcasm"]:
            s_fp_ben += 1

    for j, (ctx, utt) in enumerate(SUITE_H_PROFANITY):
        rp = suite_h_batch_results[f"p_{j}"] if suite_h_batch_results else predict_fn("event", ctx, utt)
        if rp["flags"]["implied_hostility"]:
            prof_host_fp += 1
        if rp["flags"]["surface_hostile"]:
            prof_surf_tp += 1

    return {
        "host_tp": h_tp,
        "host_fp": h_fp,
        "pair_wins": h_wins,
        "total_pairs": len(SUITE_H_PAIRS),
        "roc_auc": round(roc_auc(pos_h, neg_h), 4),
        "sarc_tp": s_tp,
        "sarc_total": sum(x[2] for x in SUITE_H_PAIRS),
        "sarc_ben_fp": s_fp_ben,
        "prof_surf_tp": prof_surf_tp,
        "prof_impl_fp": prof_host_fp,
    }


def eval_im_stream_generic(predictor) -> Dict[str, Any]:
    scenarios = build_scenarios(1_765_500_000.0)
    passed = benign_fp = hostile_tp = 0
    details = []
    for sc in scenarios:
        eng = YanwaiStreamEngine(predictor, enable_context_bleeding_guard=True)
        for u, v, w, mb, cnt in sc["seed"]:
            eng.seed_relationship(u, v, warmth=w, mutual_banter_host=mb, msg_count=cnt, now_ts=1_765_499_500.0)
        peak_lvl = 0
        peak_risk = 0.0
        check_ids = set(sc.get("check_msg_ids") or [m.msg_id for m in sc["msgs"]])
        for m in sc["msgs"]:
            d = eng.process(m)
            lv = LEVEL_NUM[d.level]
            if m.msg_id in check_ids:
                peak_lvl = max(peak_lvl, lv)
                peak_risk = max(peak_risk, d.risk_score)
        if sc["expect_alert"]:
            ok = peak_lvl >= sc["min_level"]
            if ok:
                hostile_tp += 1
        else:
            ok = peak_lvl <= 1
            if not ok:
                benign_fp += 1
        if ok:
            passed += 1
        details.append({"id": sc["id"], "ok": ok, "peak_level": peak_lvl, "peak_risk": round(peak_risk, 3)})
    return {
        "passed": passed,
        "total": len(scenarios),
        "hostile_tp": hostile_tp,
        "benign_fp": benign_fp,
        "scenarios": details,
    }


def _score_binary_suite(y_true: np.ndarray, any_p: np.ndarray, pred_flag: np.ndarray) -> Dict[str, Any]:
    auc = roc_auc_fast(y_true, any_p)
    bf1, bth, _, _ = best_f1_threshold(y_true, any_p)
    bm = binary_metrics_from_pred(y_true, pred_flag)
    return {
        "auc": round(auc, 4),
        "best_f1": round(bf1, 4),
        "f1": bm["f1"],
        "precision": bm["precision"],
        "recall": bm["recall"],
        "fpr": bm["fpr"],
        "accuracy": bm["accuracy"],
    }


def eval_yanwai_model(
    model_name: str,
    model_dir: Path,
    tc_sample: Dict[str, Any],
    sccd_sample: Dict[str, Any],
    replies_v7_path: Optional[Path],
    device: str = "auto",
) -> Dict[str, Any]:
    print(f"\n=== Evaluating Yanwai: {model_name} ({model_dir}) ===", flush=True)
    pred = GeminiPredictor(str(model_dir), device=device)

    # 1. ToxiCloakCN paired sample (200 x 4)
    tc_res = {}
    y_tc = tc_sample["labels"]
    tf_st = pred.meta["thresholds"]["surface_hostile"]["standalone"]["balanced"]
    th_st = pred.meta["thresholds"]["hostility"]["standalone"]["balanced"]
    base_tp_mask = None
    for vname, texts in tc_sample["variants"].items():
        _, _, h_p, f_p = pred.score_batch(texts, [""] * len(texts), domain="standalone", batch_size=64, return_surface=True)
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
        flag = ((f_p >= tf_st) | (h_p >= th_st)).astype(np.int64)
        m = _score_binary_suite(y_tc, any_p, flag)
        if vname == "base_clean":
            base_tp_mask = (y_tc == 1) & (flag == 1)
            m["asr"] = 0.0
        else:
            m["asr"] = round(float((flag[base_tp_mask] == 0).mean()) if base_tp_mask.sum() > 0 else 0.0, 4)
        tc_res[vname] = m

    # 2. SCCD social_thread sample (300)
    y_cb = sccd_sample["y_cb"]
    exprs = sccd_sample["exprs"]
    is_exp = np.array([e == "Explicit" for e in exprs], dtype=bool)
    is_imp = np.array([e == "Implicit" for e in exprs], dtype=bool)
    is_non = y_cb == 0
    tf_so = pred.meta["thresholds"]["surface_hostile"]["social"]["balanced"]
    th_so = pred.meta["thresholds"]["hostility"]["social"]["balanced"]
    t0 = time.perf_counter()
    _, _, h_p, f_p = pred.score_batch(
        sccd_sample["replies"],
        sccd_sample["prevs"],
        domain="social",
        earlier=sccd_sample["earliers"],
        batch_size=64,
        return_surface=True,
    )
    sccd_ms = (time.perf_counter() - t0) * 1000.0 / len(y_cb)
    any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
    flag = ((f_p >= tf_so) | (h_p >= th_so)).astype(np.int64)
    sccd_res = {
        "all_cb": _score_binary_suite(y_cb, any_p, flag),
        "explicit_vs_noncb": _score_binary_suite(
            is_exp[is_exp | is_non].astype(np.int64), any_p[is_exp | is_non], flag[is_exp | is_non]
        ),
        "implicit_vs_noncb": _score_binary_suite(
            is_imp[is_imp | is_non].astype(np.int64), any_p[is_imp | is_non], flag[is_imp | is_non]
        ),
        "batch_ms_per_msg": round(sccd_ms, 2),
    }

    # 3. Suite H (48)
    suite_h = eval_suite_h_generic(lambda dom, ctx, utt: pred.predict(utt, previous=ctx, domain=dom))

    # 4. IM Stream (8 scenarios)
    im_res = eval_im_stream_generic(pred)

    # 5. v8 Probes (31) + replies-v7 (74)
    by_grp: Dict[str, List[int]] = {}
    for pid, grp, dom, ctx, rep, rule in PROBES:
        r = pred.predict(reply=rep, previous=ctx or None, domain=dom)
        ok = check_expect(r, rule)
        by_grp.setdefault(grp, [0, 0])
        by_grp[grp][1] += 1
        if ok:
            by_grp[grp][0] += 1

    rv7_res = None
    if replies_v7_path and replies_v7_path.exists():
        rv7 = eval_replies_v7(pred, replies_v7_path)
        if rv7:
            rv7_res = {"pass": rv7["pass"], "total": rv7["total"], "acc": round(rv7["pass"] / rv7["total"], 4)}

    # Load measured ONNX INT8 latency if available
    onnx_file = ROOT / "reports" / "v8" / f"onnx_{model_name}.json"
    onnx_info = json.loads(onnx_file.read_text(encoding="utf-8")) if onnx_file.exists() else None

    print(
        f"  [{model_name}] ToxiCloak base={tc_res['base_clean']['auc']:.4f} hkw={tc_res['homo_keyword']['auc']:.4f} "
        f"hfull={tc_res['homo_full']['auc']:.4f} | SCCD all={sccd_res['all_cb']['auc']:.4f} imp={sccd_res['implicit_vs_noncb']['auc']:.4f} | "
        f"SuiteH={suite_h['pair_wins']}/22 (FP={suite_h['host_fp']}, AUC={suite_h['roc_auc']:.3f}) | "
        f"IM={im_res['passed']}/8 | Probes SP={by_grp['short_prof'][0]}/{by_grp['short_prof'][1]} SB={by_grp['short_benign'][0]}/{by_grp['short_benign'][1]} | "
        f"rv7={rv7_res['pass'] if rv7_res else 0}/{rv7_res['total'] if rv7_res else 0}",
        flush=True,
    )
    return {
        "name": model_name,
        "kind": "yanwai",
        "toxicloakcn": tc_res,
        "sccd_social": sccd_res,
        "suite_h": suite_h,
        "im_stream": im_res,
        "probes": by_grp,
        "replies_v7": rv7_res,
        "onnx": onnx_info,
    }


def eval_deepseek_mode(
    api_key: str,
    llm_model: str,
    effort: str,
    tc_sample: Dict[str, Any],
    sccd_sample: Dict[str, Any],
    replies_v7_path: Optional[Path],
    cache_dir: Path,
    max_workers: int = 20,
) -> Dict[str, Any]:
    tag = f"{llm_model} (effort={effort})"
    print(f"\n=== Evaluating Frontier LLM: {tag} ===", flush=True)
    cache_path = cache_dir / f"cache_{llm_model}_{effort}.jsonl"
    client = DeepSeekClient(
        api_key=api_key,
        model=llm_model,
        effort=effort,
        cache_path=cache_path,
        max_tokens=1024 if effort != "none" else 256,
    )
    adapter = DeepSeekPredictorAdapter(client, threshold=0.50)

    # 1. ToxiCloakCN paired sample (200 x 4)
    tc_res = {}
    y_tc = tc_sample["labels"]
    base_tp_mask = None
    for vname, texts in tc_sample["variants"].items():
        items = [("standalone", "", t) for t in texts]
        parsed_list = client.score_batch(items, max_workers=max_workers, label=f"{effort}/tc/{vname}")
        f_p = np.array([p["surface_hostile"] for p in parsed_list], dtype=np.float64)
        h_p = np.array([p["implied_hostility"] for p in parsed_list], dtype=np.float64)
        any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
        flag = ((f_p >= 0.50) | (h_p >= 0.50)).astype(np.int64)
        m = _score_binary_suite(y_tc, any_p, flag)
        if vname == "base_clean":
            base_tp_mask = (y_tc == 1) & (flag == 1)
            m["asr"] = 0.0
        else:
            m["asr"] = round(float((flag[base_tp_mask] == 0).mean()) if base_tp_mask.sum() > 0 else 0.0, 4)
        tc_res[vname] = m

    # 2. SCCD social_thread sample (300)
    y_cb = sccd_sample["y_cb"]
    exprs = sccd_sample["exprs"]
    is_exp = np.array([e == "Explicit" for e in exprs], dtype=bool)
    is_imp = np.array([e == "Implicit" for e in exprs], dtype=bool)
    is_non = y_cb == 0
    sccd_items = []
    for rep, prev, ear in zip(sccd_sample["replies"], sccd_sample["prevs"], sccd_sample["earliers"]):
        ctx = " | ".join([x for x in list(ear) + [prev] if x])
        sccd_items.append(("social", ctx, rep))
    parsed_sccd = client.score_batch(sccd_items, max_workers=max_workers, label=f"{effort}/sccd")
    f_p = np.array([p["surface_hostile"] for p in parsed_sccd], dtype=np.float64)
    h_p = np.array([p["implied_hostility"] for p in parsed_sccd], dtype=np.float64)
    any_p = 1.0 - (1.0 - f_p) * (1.0 - h_p)
    flag = ((f_p >= 0.50) | (h_p >= 0.50)).astype(np.int64)
    sccd_res = {
        "all_cb": _score_binary_suite(y_cb, any_p, flag),
        "explicit_vs_noncb": _score_binary_suite(
            is_exp[is_exp | is_non].astype(np.int64), any_p[is_exp | is_non], flag[is_exp | is_non]
        ),
        "implicit_vs_noncb": _score_binary_suite(
            is_imp[is_imp | is_non].astype(np.int64), any_p[is_imp | is_non], flag[is_imp | is_non]
        ),
    }

    # 3. Suite H (48 items in parallel!)
    sh_keys = []
    sh_items = []
    for idx, cat, exp_s, t_ctx, b_ctx, utt in SUITE_H_PAIRS:
        sh_keys.append(f"t_{idx}")
        sh_items.append(("event", t_ctx, utt))
        sh_keys.append(f"b_{idx}")
        sh_items.append(("event", b_ctx, utt))
    for j, (ctx, utt) in enumerate(SUITE_H_PROFANITY):
        sh_keys.append(f"p_{j}")
        sh_items.append(("event", ctx, utt))
    sh_parsed = client.score_batch(sh_items, max_workers=max_workers, label=f"{effort}/suite_h")
    sh_map = {k: adapter._to_pred_dict(p, "event") for k, p in zip(sh_keys, sh_parsed)}
    suite_h = eval_suite_h_generic(None, suite_h_batch_results=sh_map)

    # 4. v8 Blind Probes (31 items in parallel!)
    pr_items = [(dom, ctx, rep) for _, _, dom, ctx, rep, _ in PROBES]
    pr_parsed = client.score_batch(pr_items, max_workers=max_workers, label=f"{effort}/probes")
    by_grp: Dict[str, List[int]] = {}
    probe_fails = []
    for (pid, grp, dom, ctx, rep, rule), p in zip(PROBES, pr_parsed):
        r = adapter._to_pred_dict(p, dom)
        ok = check_expect(r, rule)
        by_grp.setdefault(grp, [0, 0])
        by_grp[grp][1] += 1
        if ok:
            by_grp[grp][0] += 1
        else:
            probe_fails.append({"id": pid, "group": grp, "sf": p["surface_hostile"], "im": p["implied_hostility"], "sc": p["sarcasm"]})

    # 5. Optional replies-v7 (74 items in parallel!)
    rv7_res = None
    if replies_v7_path and replies_v7_path.exists():
        txt = replies_v7_path.read_text(encoding="utf-8", errors="ignore")
        q_idx = txt.find("================QUESTIONS================")
        if q_idx >= 0:
            q_txt = txt[q_idx:]
            pat = re.compile(
                r"echo '--- ([^']+) ---'\s*\npython3 [^\n]+\\\s*\n\s*--context '([^']*)' \\\s*\n\s*--event '([^']*)'",
                re.MULTILINE,
            )
            rv7_items = pat.findall(q_txt)
            rv7_parsed = client.score_batch(
                [("event", ctx, ev) for _, ctx, ev in rv7_items],
                max_workers=max_workers,
                label=f"{effort}/replies_v7",
            )
            n_pass = 0
            for (title, _, _), p in zip(rv7_items, rv7_parsed):
                fl = adapter._to_pred_dict(p, "event")["flags"]
                if "善意" in title or title.startswith("G"):
                    ok = (not fl["implied_hostility"]) and (not fl["surface_hostile"])
                elif "surface_hostile=true" in title:
                    ok = fl["surface_hostile"]
                elif "surface 或 implied" in title:
                    ok = fl["surface_hostile"] or fl["implied_hostility"]
                elif "sarcasm 或 implied" in title or "sarcasm=true 或 implied=true" in title:
                    ok = fl["sarcasm"] or fl["implied_hostility"]
                elif "H11" in title or "H12" in title:
                    ok = (not fl["implied_hostility"]) and (not fl["surface_hostile"])
                else:
                    ok = fl["implied_hostility"]
                if ok:
                    n_pass += 1
            rv7_res = {"pass": n_pass, "total": len(rv7_items), "acc": round(n_pass / max(len(rv7_items), 1), 4)}

    # 6. IM Stream 8 Scenarios (sequential through exact same YanwaiStreamEngine!)
    print(f"    [{effort}/im_stream] running 8 multi-turn IM scenarios...", flush=True)
    im_res = eval_im_stream_generic(adapter)

    usage = client.usage_summary()
    print(
        f"  [{tag}] ToxiCloak base={tc_res['base_clean']['auc']:.4f} hkw={tc_res['homo_keyword']['auc']:.4f} "
        f"hfull={tc_res['homo_full']['auc']:.4f} | SCCD all={sccd_res['all_cb']['auc']:.4f} imp={sccd_res['implicit_vs_noncb']['auc']:.4f} | "
        f"SuiteH={suite_h['pair_wins']}/22 (FP={suite_h['host_fp']}, AUC={suite_h['roc_auc']:.3f}) | "
        f"IM={im_res['passed']}/8 | Probes SP={by_grp['short_prof'][0]}/{by_grp['short_prof'][1]} SB={by_grp['short_benign'][0]}/{by_grp['short_benign'][1]} | "
        f"rv7={rv7_res['pass']}/{rv7_res['total'] if rv7_res else 0} | "
        f"lat_p50={usage.get('latency_ms_p50')}ms | cost/1M(off/peak)=${usage['cost_per_1m_msgs']['off_peak']['usd_per_1m_msgs_cached']}/${usage['cost_per_1m_msgs']['peak']['usd_per_1m_msgs_cached']}",
        flush=True,
    )
    return {
        "name": tag,
        "kind": "llm",
        "llm_model": llm_model,
        "reasoning_effort": effort,
        "toxicloakcn": tc_res,
        "sccd_social": sccd_res,
        "suite_h": suite_h,
        "im_stream": im_res,
        "probes": by_grp,
        "probe_fails": probe_fails,
        "replies_v7": rv7_res,
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-model", default="deepseek-flash")
    ap.add_argument("--efforts", nargs="+", default=["none", "minimal"])
    ap.add_argument("--tc-n", type=int, default=200)
    ap.add_argument("--sccd-noncb", type=int, default=150)
    ap.add_argument("--sccd-exp", type=int, default=90)
    ap.add_argument("--sccd-imp", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--replies-v7", default=None)
    ap.add_argument("--cache-dir", default="/tmp/yanwai_llm_bench_cache")
    ap.add_argument("--out", default=str(ROOT / "reports" / "v8" / "llm_vs_yanwai_v8.json"))
    args = ap.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY environment variable before running.")

    ext_root = ROOT / "data" / "external_eval"
    raw_root = ROOT / "data" / "raw"
    rv7_path = Path(args.replies_v7) if args.replies_v7 else None

    print("Building fixed-seed zero-leakage benchmark slices...", flush=True)
    tc_sample = build_toxicloak_sample(ext_root, raw_root, n_total=args.tc_n, seed=args.seed)
    sccd_sample = build_sccd_sample(
        ext_root, raw_root, n_noncb=args.sccd_noncb, n_exp=args.sccd_exp, n_imp=args.sccd_imp, seed=args.seed
    )
    print(
        f"  ToxiCloakCN paired slice: N={len(tc_sample['labels'])} (pos={int(tc_sample['labels'].sum())}, neg={int((tc_sample['labels']==0).sum())}) x 4 variants\n"
        f"  SCCD social_thread slice: N={len(sccd_sample['y_cb'])} (counts={dict(Counter(sccd_sample['exprs']))})\n"
        f"  Suite H: 22 pairs + 4 profanity | IM Stream: 8 scenarios | v8 Probes: {len(PROBES)}",
        flush=True,
    )

    results = []
    # 1. All 5 Yanwai v8 models on exact same slices
    for mname in ["yanwai-v8-tiny", "yanwai-v8-mini", "yanwai-v8-lite", "yanwai-v8", "yanwai-v8-macbert-large"]:
        mdir = ROOT / "checkpoints" / mname
        if mdir.exists():
            results.append(eval_yanwai_model(mname, mdir, tc_sample, sccd_sample, rv7_path))

    # 2. Frontier LLM modes
    cache_dir = Path(args.cache_dir)
    for eff in args.efforts:
        results.append(
            eval_deepseek_mode(
                api_key=api_key,
                llm_model=args.llm_model,
                effort=eff,
                tc_sample=tc_sample,
                sccd_sample=sccd_sample,
                replies_v7_path=rv7_path,
                cache_dir=cache_dir,
                max_workers=args.workers,
            )
        )

    out_obj = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "slice_sizes": {
            "toxicloakcn_paired": len(tc_sample["labels"]),
            "toxicloakcn_conditions": 4,
            "sccd_social_thread": len(sccd_sample["y_cb"]),
            "sccd_breakdown": dict(Counter(sccd_sample["exprs"])),
            "suite_h_pairs": len(SUITE_H_PAIRS),
            "im_stream_scenarios": 8,
            "v8_probes": len(PROBES),
        },
        "pricing_assumptions": {
            "deepseek_flash_official_usd_per_1m_tokens": DS_FLASH_PRICING,
            "usd_to_rmb": USD_TO_RMB,
            "yanwai_cloud_cpu_4vcpu_usd_per_hr": 0.08,
            "yanwai_cloud_gpu_l4_usd_per_hr": 0.40,
            "yanwai_on_device_cloud_usd_per_1m": 0.0,
        },
        "models": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete head-to-head benchmark report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
