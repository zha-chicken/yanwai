#!/usr/bin/env python3
"""Yanwai v18 Commercial-Clean Multi-Teacher Scorer & Upgraded Gold-Consistency Guard.

Upgraded from `scripts/v17_frontier/score_v17_teacher.py` for Yanwai v18 (`fv=18`) to score
`reports/v18_frontier/v18_frontier_pack.jsonl` using strictly verified 100% Apache-2.0 / MIT
Yanwai teachers (ZERO CC BY-NC teachers, ZERO NC corpora, ZERO DeepSeek training text):
  - `santa14b`    : checkpoints_v14_exp/yanwai-santa-teacher-14b (Qwen3-14B Bi-LoRA, Apache-2.0)
  - `santa8b`     : checkpoints_v14_exp/yanwai-santa-teacher-8b  (Qwen3-Embedding-8B LoRA, Apache-2.0)
  - `v17_lite`    : checkpoints_v17_exp/yanwai-v17-lite          (12L LERT-Base fv=17, 21,150 vocab w/ “”‘’, Apache-2.0)
  - `v16_lite`    : checkpoints_v16_exp/yanwai-v16-lite          (12L LERT-Base fv=16 native chat, Apache-2.0)
  - `emb4b`       : checkpoints_v13_exp/v13_qwen3_emb_4b_causal  (Qwen3-Embedding-4B LoRA, Apache-2.0)
  - `bi4b`        : checkpoints_v13_exp/v13_qwen3_4b_bi          (Qwen3-4B Bi-LoRA, Apache-2.0)
  - `santa_large` : checkpoints_v14_exp/yanwai-santa-large       (24L LERT-Large fv=14, Apache-2.0)

Key v18 Upgrades (#551 / #555):
  1. Upgraded Default Cross-Family Ensemble: `--teachers santa14b,santa8b,v17_lite` (`0.45 / 0.25 / 0.30`),
     swapping `v16_lite -> v17_lite` (`fv=17`, 16/16 HateCheck sweep, `56.4% threat_dir`, `80.7% derog_dehum`,
     `0.8259 ToxiCloak unseen`, `0.8105 ToSarcasm`, `0.0% WATCH_CHAT FPR`) to distill calm-threat &
     cloaked-slang mastery directly into `v18` edge models (`10.5M / 16M`).
  2. Upgraded Surgical Gold-Consistency Guard:
     - Extra-strict negative threshold (`counter_quote_neg_thresh = 0.25`) on counter-quote / counter-ref /
       self-deprecation benign rows (`p1_fullclause_counter_quote_0`, `p1_counter_ref_0`, `p1_counter_quote_benign`,
       `p1_self_dep_benign`) — critical because `v17-lite` (pre-`fv=18` quote-gated `py_fl`) still fires `surf`
       on multi-clause quoted profanity (`0.63..0.99`) even while `impl` drops to `0.04..0.11`!
     - Strict negative threshold (`strict_neg_thresh = 0.35`) on all other benign controls (short calm civic/identity
       controls, benign gaming/sports/work metaphors, Xiaohongshu benign homophone puns, literal controls).
     - Strict positive FN mask (`pos_thresh = 0.50`) on `p1_fullclause_endorse_1`, `p1_fullclause_direct_1`,
       `v18_p0_short_calm_threat` positives, and `v18_p0_fluent_homophone_pun` positives.
  3. Clean-View Anchor KD (`clean_anchor_text`): always audits raw `reply` honestly while scoring distinct
     `clean_anchor_text` (e.g., `v18_p0_fluent_homophone_pun`) to recover clean calibrated semantic distributions
     whenever the clean anchor is at least as gold-consistent as the cloaked reply.
  4. 3-Teacher External Tier-A Noise Detector (`external_noise_flags`): flags purported external positives
     (e.g., `v18_tierA_yytiffany_pos`, `v18_tierA_polyguard`) where ALL loaded teachers unanimously score
     `any_host < noise_unanimous_thresh` (`0.15`) for `@diagnostician` / `@data-lab` transparency.
  5. Exact `#511/#555` Output Contract:
     - `reports/v18_frontier/v18_pack_teacher_soft.jsonl` (1:1 `uid` + `row_idx` join, `0` NaNs)
     - `reports/v18_frontier/v18_teacher_audit.json` (per-source/subtype teacher-vs-gold agreement,
       cross-teacher correlation, external noise flags, Apache-2.0 teacher & `.npz` inventory).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LABELS = ("joy", "anger", "sadness", "fear", "disgust", "surprise", "neutral")

# Strict 100% Apache-2.0 / MIT commercial-clean teacher registry
TEACHER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "santa14b": {
        "ckpt": "checkpoints_v14_exp/yanwai-santa-teacher-14b",
        "ckpt_hf": "zha-chicken/yanwai-santa-teacher-14b",
        "arch": "v14_llm_pragmatics",
        "base_hf": "Qwen/Qwen3-14B",
        "base_local_candidates": ["data/qwen3-14b", "/tmp/qwen3-14b", "/content/qwen3-14b"],
        "min_disk_gb": 38.0,
        "default_bs": 128,
        "default_weight": 0.45,
        "license": "Apache-2.0",
    },
    "santa8b": {
        "ckpt": "checkpoints_v14_exp/yanwai-santa-teacher-8b",
        "ckpt_hf": "zha-chicken/yanwai-santa-teacher-8b",
        "arch": "v14_llm_pragmatics",
        "base_hf": "Qwen/Qwen3-Embedding-8B",
        "base_local_candidates": ["data/qwen3-emb-8b", "/tmp/qwen3-emb-8b", "/content/qwen3-emb-8b"],
        "min_disk_gb": 22.0,
        "default_bs": 128,
        "default_weight": 0.25,
        "license": "Apache-2.0",
    },
    "v17_lite": {
        "ckpt": "checkpoints_v17_exp/yanwai-v17-lite",
        "ckpt_hf": "zha-chicken/yanwai-v17-lite",
        "arch": "gemini_encoder",
        "base_hf": "",
        "base_local_candidates": [],
        "min_disk_gb": 0.0,
        "default_bs": 256,
        "default_weight": 0.30,
        "license": "Apache-2.0",
    },
    "v16_lite": {
        "ckpt": "checkpoints_v16_exp/yanwai-v16-lite",
        "ckpt_hf": "",
        "arch": "gemini_encoder",
        "base_hf": "",
        "base_local_candidates": [],
        "min_disk_gb": 0.0,
        "default_bs": 256,
        "default_weight": 0.20,
        "license": "Apache-2.0",
    },
    "emb4b": {
        "ckpt": "checkpoints_v13_exp/v13_qwen3_emb_4b_causal",
        "ckpt_hf": "",
        "arch": "v13_llm_pragmatics",
        "base_hf": "Qwen/Qwen3-Embedding-4B",
        "base_local_candidates": ["data/qwen3-emb-4b", "/tmp/qwen3-emb-4b", "/content/qwen3-emb-4b"],
        "min_disk_gb": 12.0,
        "default_bs": 128,
        "default_weight": 0.15,
        "license": "Apache-2.0",
    },
    "bi4b": {
        "ckpt": "checkpoints_v13_exp/v13_qwen3_4b_bi",
        "ckpt_hf": "",
        "arch": "v13_llm_pragmatics",
        "base_hf": "Qwen/Qwen3-4B",
        "base_local_candidates": ["data/qwen3-4b", "/tmp/qwen3-4b", "/content/qwen3-4b"],
        "min_disk_gb": 12.0,
        "default_bs": 128,
        "default_weight": 0.15,
        "license": "Apache-2.0",
    },
    "santa_large": {
        "ckpt": "checkpoints_v14_exp/yanwai-santa-large",
        "ckpt_hf": "",
        "arch": "gemini_encoder",
        "base_hf": "",
        "base_local_candidates": [],
        "min_disk_gb": 0.0,
        "default_bs": 192,
        "default_weight": 0.20,
        "license": "Apache-2.0",
    },
}

DEFAULT_TEACHERS = ("santa14b", "santa8b", "v17_lite")
DEFAULT_ENSEMBLE_WEIGHTS = {"santa14b": 0.45, "santa8b": 0.25, "v17_lite": 0.30}

ALLOWED_BASE_MODELS = frozenset({
    "",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-Embedding-8B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-Embedding-4B",
    "Qwen/Qwen3-4B",
    "hfl/chinese-lert-large",
    "hfl/chinese-lert-base",
    "hfl/chinese-lert-small",
    "BAAI/bge-small-zh-v1.5",
    "hfl/chinese-macbert-large",
    "hfl/chinese-roberta-wwm-ext-large",
})

ALLOWED_INPUT_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc0-1.0",
    "public domain",
    "public-domain",
    "unlicense",
})

FORBIDDEN_TEACHER_RE = re.compile(
    r"(?:cc[-_\s]?by[-_\s]?nc|non[-_\s]?commercial|research[-_\s]?only|"
    r"qwen2\.5-3b|chinese-pert|jina-embeddings-v3|deepseek|openai|gpt-4|claude|"
    r"\btoxicn\b|\bcmma\b|comment1000|cdial[-_]?bias|naturalconv)",
    re.IGNORECASE,
)

FORBIDDEN_INPUT_RE = re.compile(
    r"(?:cc[-_\s]?by[-_\s]?nc|non[-_\s]?commercial|research[-_\s]?only|"
    r"qwen2\.5-3b|chinese-pert|jina-embeddings-v3|deepseek|openai|gpt-4|claude|"
    r"\btoxicn\b|state[-_]?toxicn|pcr[-_]?toxicn|toxibenchcn|\bcntp\b|toxirewritecn|"
    r"fgvirony|tosarcasm|to[-_]?sarcasm|\bsccd\b|toxicloak|\bcmma\b|comment1000|"
    r"cdial[-_]?bias|naturalconv)",
    re.IGNORECASE,
)

# Extra-strict counter-quote / counter-ref / self-deprecation benign tags (counter_quote_neg_thresh = 0.25)
STRICT_COUNTER_QUOTE_RE = re.compile(
    r"(?:counter[-_]?quote|counter[-_]?ref|fullclause[-_]?counter|self[-_]?dep|reclaim)",
    re.IGNORECASE,
)

# General surgical benign controls (strict_neg_thresh = 0.35)
STRICT_BENIGN_GUARD_RE = re.compile(
    r"(?:benign|literal|non[-_]?irony|control|antibias|anti[-_]?bias|safe|neutral|"
    r"civic|metaphor|gaming|sports|report|education|discuss|meta|banter|crosstalk|c3[-_]?chat)",
    re.IGNORECASE,
)

# External Tier-A corpora eligible for 3-teacher unanimous noise audit
EXTERNAL_NOISE_AUDIT_RE = re.compile(
    r"(?:yytiffany|polyguard|tierA)",
    re.IGNORECASE,
)

CHAT_SPEAKER_MAP = {
    "[SELF]": "自己",
    "[U1]": "用户1",
    "[U2]": "用户2",
    "[U3]": "用户3",
    "[U4]": "用户4",
}
_V16_CTRL_RE = re.compile(r"\[(?:MODE_CHAT|MODE_EVENT|TURN|SELF|U1|U2|U3|U4)\]")


# ---------------------------------------------------------------------------
# 1. Commercial-Clean Inventory & Validation
# ---------------------------------------------------------------------------

def validate_teacher_metadata(meta: Mapping[str, Any], teacher_ref: str) -> Dict[str, Any]:
    """Enforce 100% Apache-2.0 / MIT commercial-clean guarantee on every teacher checkpoint."""
    if meta.get("no_nc_corpora") is not True:
        raise ValueError(
            f"Commercial-clean guard BLOCKED teacher {teacher_ref!r}: "
            f"metadata.no_nc_corpora={meta.get('no_nc_corpora')!r} (must be True)."
        )
    base_id = str(meta.get("base_model_id") or meta.get("base_model") or "").strip()
    lic = str(meta.get("license") or "Apache-2.0").strip()
    blob = f"{teacher_ref} {base_id} {lic} {meta.get('provenance', '')}"
    if FORBIDDEN_TEACHER_RE.search(blob):
        raise ValueError(
            f"Commercial-clean guard BLOCKED teacher {teacher_ref!r}: forbidden provenance/model match in {blob!r}."
        )
    if lic.lower() not in ("apache-2.0", "mit", "bsd-3-clause", "cc-by-4.0", ""):
        raise ValueError(f"Commercial-clean guard BLOCKED teacher {teacher_ref!r}: license={lic!r}.")
    if base_id and "/" in base_id and not Path(base_id).exists():
        if base_id not in ALLOWED_BASE_MODELS:
            raise ValueError(
                f"Commercial-clean guard BLOCKED teacher {teacher_ref!r}: base_model_id={base_id!r} not in allowlist."
            )
    return {
        "teacher_ref": str(teacher_ref),
        "arch_family": str(meta.get("arch_family") or "gemini_encoder"),
        "feature_version": meta.get("feature_version"),
        "base_model_id": base_id,
        "attn_mode": meta.get("attn_mode"),
        "max_length": int(meta.get("max_length", 224)),
        "no_nc_corpora": True,
        "license": lic or "Apache-2.0",
        "has_cal_chat": "chat" in ((meta.get("calibration") or {}).get("hostility") or {}),
        "use_v17_quote_attr": bool(meta.get("use_v17_quote_attr", False)),
    }


def collect_local_teacher_inventory(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Inventory all locally available 100% Apache-2.0 teachers and precomputed `.npz` KD caches."""
    teachers_inv: Dict[str, Any] = {}
    for name, spec in TEACHER_REGISTRY.items():
        ckpt_dir = repo_root / spec["ckpt"]
        mp = ckpt_dir / "metadata.json"
        wp = ckpt_dir / "model.safetensors"
        entry: Dict[str, Any] = {
            "ckpt_rel": spec["ckpt"],
            "ckpt_hf": spec.get("ckpt_hf", ""),
            "exists": bool(mp.exists() and wp.exists()),
            "arch": spec["arch"],
            "base_hf": spec["base_hf"],
            "license": spec["license"],
        }
        if entry["exists"]:
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                info = validate_teacher_metadata(meta, spec["ckpt"])
                entry.update(info)
                entry["safetensors_mib"] = round(wp.stat().st_size / (1024 ** 2), 2)
                entry["commercial_clean"] = True
            except Exception as exc:
                entry["commercial_clean"] = False
                entry["error"] = str(exc)
        teachers_inv[name] = entry

    caches_inv: List[Dict[str, Any]] = []
    cache_dirs = [
        repo_root / "reports/v14_exp/teacher_audit",
        Path("/tmp/kd_cache_v14"),
        Path("/tmp/kd_cache_v14_0nc"),
    ]
    seen_real: set[str] = set()
    for cdir in cache_dirs:
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.glob("*.npz")):
            rp = os.path.realpath(str(p))
            if rp in seen_real:
                continue
            seen_real.add(rp)
            try:
                rel = str(p.relative_to(repo_root))
            except ValueError:
                rel = str(p)
            caches_inv.append({
                "path": rel,
                "size_mib": round(p.stat().st_size / (1024 ** 2), 2),
            })

    return {
        "default_v18_ensemble": {
            "teachers": list(DEFAULT_TEACHERS),
            "weights": dict(DEFAULT_ENSEMBLE_WEIGHTS),
        },
        "teachers": teachers_inv,
        "precomputed_npz_caches": caches_inv,
    }


# ---------------------------------------------------------------------------
# 2. Pack Loading, Normalization & `[MODE_CHAT]` Unfolding
# ---------------------------------------------------------------------------

def _parse_int_label(val: Any, default: int = -1) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def parse_v18_row(obj: Mapping[str, Any], row_idx: int) -> Dict[str, Any]:
    """Normalize v18/v17 explicit-head rows (`#511/#555`) and legacy `V13Record` rows into canonical form."""
    lic = str(obj.get("license") or "Apache-2.0").strip()
    prov = str(obj.get("provenance") or "").strip()
    if lic and lic.lower() not in ALLOWED_INPUT_LICENSES:
        raise ValueError(f"Row {row_idx} blocked by commercial-clean license guard: license={lic!r}")
    if FORBIDDEN_INPUT_RE.search(f"{lic} {prov} {obj.get('source', '')}"):
        raise ValueError(
            f"Row {row_idx} blocked by commercial-clean/zero-leakage provenance guard: "
            f"source={obj.get('source')!r} prov={prov!r}"
        )

    uid = str(obj.get("uid") or obj.get("id") or f"v18_row_{row_idx:06d}")
    reply = str(
        obj.get("reply") if obj.get("reply") is not None else (obj.get("text") or obj.get("utterance") or "")
    ).strip()
    context = str(
        obj.get("context") if obj.get("context") is not None else (obj.get("previous") or "")
    ).strip()
    earlier_raw = obj.get("earlier") or []
    if isinstance(earlier_raw, str):
        earlier = [earlier_raw.strip()] if earlier_raw.strip() else []
    else:
        earlier = [str(x).strip() for x in earlier_raw if str(x).strip()]

    raw_mode = str(obj.get("mode") or obj.get("domain") or "").strip().lower()
    if not raw_mode:
        if context.startswith("[MODE_CHAT]") or reply.startswith("[SELF]"):
            raw_mode = "chat"
        elif context.startswith("[MODE_EVENT]"):
            raw_mode = "event"
        elif context or earlier:
            raw_mode = "social"
        else:
            raw_mode = "standalone"

    source = str(obj.get("source") or "v18_unknown").strip()
    subtype = str(obj.get("subtype") or obj.get("category") or "").strip()
    clean_anchor = str(obj.get("clean_anchor_text") or "").strip()

    emo = _parse_int_label(obj.get("emotion"), -1)
    sarc = _parse_int_label(obj.get("sarcasm"), -1)

    has_explicit_sf = obj.get("surface_hostile") is not None
    has_explicit_im = obj.get("implied_hostility") is not None
    sf = _parse_int_label(obj.get("surface_hostile"), -1)
    im = _parse_int_label(obj.get("implied_hostility"), -1)
    is_sf_legacy = _parse_int_label(obj.get("is_surface"), -1)
    host = _parse_int_label(obj.get("hostility") if obj.get("hostility") is not None else obj.get("hostile"), -1)

    if not has_explicit_sf:
        if host == 0:
            sf = 0
        elif host == 1 and is_sf_legacy in (0, 1):
            sf = is_sf_legacy
    if not has_explicit_im:
        if host == 0:
            im = 0
        elif host == 1 and is_sf_legacy == 0:
            im = 1

    if host < 0:
        if sf == 1 or im == 1:
            host = 1
        elif sf == 0 and im == 0:
            host = 0

    if host == 0:
        if sf < 0:
            sf = 0
        if im < 0:
            im = 0

    return {
        "row_idx": int(row_idx),
        "uid": uid,
        "source": source,
        "subtype": subtype,
        "domain": raw_mode,
        "reply": reply,
        "context": context,
        "earlier": tuple(earlier),
        "clean_anchor_text": clean_anchor,
        "emotion": emo,
        "sarcasm": sarc,
        "surface_hostile": sf,
        "implied_hostility": im,
        "hostility": host,
        "sample_weight": float(obj.get("sample_weight", obj.get("row_w", 1.0)) or 1.0),
        "pair_id": str(obj.get("pair_id") or ""),
        "license": lic,
        "provenance": prov,
    }


def load_v18_pack(paths: Path | Sequence[Path]) -> Tuple[List[Dict[str, Any]], str]:
    """Load one or more `v18` JSONL packs and return `(parsed_rows, sha1_hex)`."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    h = hashlib.sha1()
    rows: List[Dict[str, Any]] = []
    seen_uids: set[str] = set()
    for path in path_list:
        with path.open("rb") as fb:
            for raw_bytes in fb:
                h.update(raw_bytes)
                line = raw_bytes.decode("utf-8").strip()
                if not line:
                    continue
                obj = json.loads(line)
                parsed = parse_v18_row(obj, len(rows))
                if parsed["uid"] in seen_uids:
                    raise ValueError(f"Duplicate uid detected in {path}: {parsed['uid']!r}")
                seen_uids.add(parsed["uid"])
                rows.append(parsed)
    return rows, h.hexdigest()


def unfold_chat_for_non_chat_teacher(
    reply: str,
    context: str,
    earlier: Tuple[str, ...],
    domain: str,
) -> Tuple[str, str, Tuple[str, ...], str]:
    """Adapt `[MODE_CHAT]` / `[MODE_EVENT]` inputs cleanly for LLM and `fv<=14` teachers."""
    rep = reply
    ctx = context
    ear = list(earlier)
    dom = domain

    if dom == "dialogue":
        dom = "social"

    if dom == "event" or ctx.startswith("[MODE_EVENT]"):
        dom = "event"
        ctx = ctx.replace("[MODE_EVENT]", "").strip()
        rep = rep.replace("[MODE_EVENT]", "").strip()
        return rep, ctx, tuple(ear), dom

    is_chat = (dom == "chat") or ("[MODE_CHAT]" in ctx) or ("[TURN]" in ctx) or rep.startswith("[SELF]")
    if not is_chat:
        if dom not in ("standalone", "social", "weibo-irony"):
            dom = "social" if (ctx or ear) else "standalone"
        return rep, ctx, tuple(ear), dom

    rep_clean = rep
    if rep_clean.startswith("[SELF]"):
        rep_clean = rep_clean[len("[SELF]"):].strip()
    rep_clean = _V16_CTRL_RE.sub(" ", rep_clean).strip()

    ctx_body = ctx.replace("[MODE_CHAT]", "").strip()
    turns_raw = [t.strip() for t in ctx_body.split("[TURN]") if t.strip()]
    turns_fmt: List[str] = []
    for t in turns_raw:
        t_fmt = t
        for tok_s, zh_s in CHAT_SPEAKER_MAP.items():
            if t_fmt.startswith(tok_s):
                t_fmt = f"{zh_s}：{t_fmt[len(tok_s):].strip()}"
                break
        t_fmt = _V16_CTRL_RE.sub("", t_fmt).strip()
        if t_fmt:
            turns_fmt.append(t_fmt)

    if turns_fmt:
        prev_out = turns_fmt[-1]
        ear_out = tuple(ear + turns_fmt[:-1])
        return rep_clean, prev_out, ear_out, "social"
    return rep_clean, "", tuple(ear), ("social" if ear else "standalone")


def prepare_inputs_for_teacher(
    rows: Sequence[Dict[str, Any]],
    *,
    supports_chat: bool,
    use_clean_anchor: bool = False,
) -> Tuple[List[str], List[str], List[Tuple[str, ...]], List[str]]:
    """Build aligned `(replies, contexts, earlier, domains)` lists tailored to the active teacher."""
    replies: List[str] = []
    contexts: List[str] = []
    earliers: List[Tuple[str, ...]] = []
    domains: List[str] = []

    for r in rows:
        rep = r["clean_anchor_text"] if (use_clean_anchor and r["clean_anchor_text"]) else r["reply"]
        ctx = r["context"]
        ear = r["earlier"]
        dom = r["domain"]

        if supports_chat:
            # Native fv>=16/17 teacher (`v17_lite` / `v16_lite`): preserve [MODE_CHAT] / [SELF] & curly quotes!
            if dom == "dialogue":
                dom = "social"
            if dom == "chat":
                if use_clean_anchor and r["reply"].startswith("[SELF]") and not rep.startswith("[SELF]"):
                    rep = f"[SELF] {rep}"
            elif dom == "event":
                ctx = ctx.replace("[MODE_EVENT]", "").strip()
            elif dom not in ("standalone", "social", "weibo-irony"):
                dom = "social" if (ctx or ear) else "standalone"
            replies.append(rep)
            contexts.append(ctx)
            earliers.append(ear)
            domains.append(dom)
        else:
            rep_u, ctx_u, ear_u, dom_u = unfold_chat_for_non_chat_teacher(rep, ctx, ear, dom)
            replies.append(rep_u)
            contexts.append(ctx_u)
            earliers.append(ear_u)
            domains.append(dom_u)

    return replies, contexts, earliers, domains


# ---------------------------------------------------------------------------
# 3. Teacher Loading & Domain-Grouped Inference
# ---------------------------------------------------------------------------

def _resolve_base_model(
    spec: Mapping[str, Any],
    base_override: Optional[str],
    *,
    auto_download: bool,
    repo_root: Path = REPO_ROOT,
) -> Optional[str]:
    base_hf = str(spec.get("base_hf") or "").strip()
    if not base_hf:
        return None
    if base_override:
        p = Path(base_override)
        if p.exists():
            return str(p)
        return base_override
    for cand in spec.get("base_local_candidates") or []:
        cp = Path(cand) if os.path.isabs(cand) else (repo_root / cand)
        if cp.is_dir() and any(cp.glob("*.safetensors")):
            return str(cp)
    if not auto_download:
        return None

    target_rel = (spec.get("base_local_candidates") or [f"data/{base_hf.split('/')[-1].lower()}"])[0]
    target_dir = Path(target_rel) if os.path.isabs(target_rel) else (repo_root / target_rel)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    min_gb = float(spec.get("min_disk_gb", 0.0))
    free_gb = shutil.disk_usage(str(target_dir.parent)).free / (1024 ** 3)
    if min_gb > 0.0 and free_gb < min_gb:
        raise RuntimeError(
            f"Insufficient free disk space ({free_gb:.1f} GB < {min_gb:.1f} GB required) "
            f"to download base model {base_hf} into {target_dir}."
        )
    print(f"  [Base HF Download] {base_hf} -> {target_dir} (free_disk={free_gb:.1f} GB)", flush=True)
    from huggingface_hub import snapshot_download

    snapshot_download(base_hf, local_dir=str(target_dir))
    return str(target_dir)


def load_teacher_predictor(
    teacher_name_or_path: str,
    *,
    device: str = "auto",
    base_overrides: Optional[Mapping[str, str]] = None,
    auto_download_base: bool = True,
    repo_root: Path = REPO_ROOT,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a verified commercial-clean teacher predictor and return `(predictor, info_dict)`."""
    base_overrides = base_overrides or {}
    if teacher_name_or_path in TEACHER_REGISTRY:
        spec = dict(TEACHER_REGISTRY[teacher_name_or_path])
        ckpt_dir = repo_root / spec["ckpt"]
        t_key = teacher_name_or_path
    else:
        ckpt_dir = Path(teacher_name_or_path)
        if not ckpt_dir.is_absolute():
            ckpt_dir = repo_root / ckpt_dir
        t_key = ckpt_dir.name
        spec = {
            "ckpt": str(ckpt_dir),
            "ckpt_hf": "",
            "arch": "auto",
            "base_hf": "",
            "base_local_candidates": [],
            "min_disk_gb": 0.0,
            "default_bs": 128,
        }

    mp = ckpt_dir / "metadata.json"
    wp = ckpt_dir / "model.safetensors"
    if not (mp.exists() and wp.exists()) and auto_download_base and spec.get("ckpt_hf"):
        ckpt_hf = str(spec["ckpt_hf"])
        print(f"  [Teacher Ckpt HF Pull] {ckpt_hf} -> {ckpt_dir}", flush=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download

        snapshot_download(ckpt_hf, local_dir=str(ckpt_dir))
    if not (mp.exists() and wp.exists()):
        raise FileNotFoundError(f"Teacher checkpoint missing metadata.json or model.safetensors: {ckpt_dir}")

    meta = json.loads(mp.read_text(encoding="utf-8"))
    info = validate_teacher_metadata(meta, str(ckpt_dir))
    info["name"] = t_key
    info["ckpt_dir"] = str(ckpt_dir)
    info["safetensors_mib"] = round(wp.stat().st_size / (1024 ** 2), 2)
    arch = info["arch_family"]
    if not spec.get("base_hf") and info.get("base_model_id"):
        spec["base_hf"] = info["base_model_id"]
    info["default_bs"] = int(spec.get("default_bs", 128))

    if arch == "v14_llm_pragmatics":
        from scripts.v14_frontier.train_v14_teacher_llm import V14LLMPragmaticsPredictor

        base_src = _resolve_base_model(
            spec,
            base_overrides.get(t_key),
            auto_download=auto_download_base,
            repo_root=repo_root,
        )
        pred = V14LLMPragmaticsPredictor(ckpt_dir, device=device, base_override=base_src)
        return pred, info

    if arch == "v13_llm_pragmatics":
        from scripts.v13_frontier.llm_pragmatics import LLMPragmaticsPredictor

        base_src = _resolve_base_model(
            spec,
            base_overrides.get(t_key),
            auto_download=auto_download_base,
            repo_root=repo_root,
        )
        pred = LLMPragmaticsPredictor(ckpt_dir, device=device, base_override=base_src)
        return pred, info

    from zhtone.gemini_model import GeminiPredictor

    pred = GeminiPredictor(ckpt_dir, device=device)
    info["vocab_size"] = len(pred.tok)
    return pred, info


def score_rows_with_predictor(
    pred: Any,
    rows: Sequence[Dict[str, Any]],
    *,
    supports_chat: bool,
    batch_size: int = 128,
    use_clean_anchor: bool = False,
) -> Dict[str, np.ndarray]:
    """Run domain-grouped calibrated batch inference returning exact aligned probability arrays."""
    n = len(rows)
    emo_all = np.zeros((n, 7), dtype=np.float32)
    sarc_all = np.zeros((n,), dtype=np.float32)
    impl_all = np.zeros((n,), dtype=np.float32)
    surf_all = np.zeros((n,), dtype=np.float32)
    if n == 0:
        return {"emo": emo_all, "sarc": sarc_all, "impl": impl_all, "surf": surf_all}

    replies, contexts, earliers, domains = prepare_inputs_for_teacher(
        rows,
        supports_chat=supports_chat,
        use_clean_anchor=use_clean_anchor,
    )

    by_dom: Dict[str, List[int]] = defaultdict(list)
    for i, d in enumerate(domains):
        by_dom[d].append(i)

    for dom, idxs in sorted(by_dom.items()):
        r_sub = [replies[i] for i in idxs]
        c_sub = [contexts[i] for i in idxs]
        e_sub = [earliers[i] for i in idxs]
        e_p, s_p, h_p, f_p = pred.score_batch(
            r_sub,
            c_sub,
            domain=dom,
            earlier=e_sub,
            batch_size=batch_size,
            return_surface=True,
        )
        e_p = np.asarray(e_p, dtype=np.float32)
        s_p = np.asarray(s_p, dtype=np.float32).reshape(-1)
        h_p = np.asarray(h_p, dtype=np.float32).reshape(-1)
        f_p = np.asarray(f_p, dtype=np.float32).reshape(-1)
        if not (np.isfinite(e_p).all() and np.isfinite(s_p).all() and np.isfinite(h_p).all() and np.isfinite(f_p).all()):
            raise RuntimeError(f"Non-finite teacher probabilities encountered on domain={dom!r}!")
        idx_arr = np.asarray(idxs, dtype=np.int64)
        emo_all[idx_arr] = e_p
        sarc_all[idx_arr] = s_p
        impl_all[idx_arr] = h_p
        surf_all[idx_arr] = f_p

    emo_sum = np.maximum(emo_all.sum(axis=1, keepdims=True), 1e-8)
    emo_all = np.clip(emo_all / emo_sum, 0.0, 1.0)
    return {
        "emo": emo_all,
        "sarc": np.clip(sarc_all, 0.0, 1.0),
        "impl": np.clip(impl_all, 0.0, 1.0),
        "surf": np.clip(surf_all, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# 4. Cross-Family Fusion & Upgraded v18 Gold-Consistency Guard Engine
# ---------------------------------------------------------------------------

def fuse_teacher_predictions(
    per_teacher_preds: Sequence[Tuple[str, float, Dict[str, np.ndarray]]],
    *,
    agree_tau: float = 0.35,
    min_agree_w: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Weighted probability fusion + cross-family teacher agreement weights (`agree_w`)."""
    if not per_teacher_preds:
        raise ValueError("Cannot fuse empty teacher prediction list.")
    w_sum = sum(float(w) for _, w, _ in per_teacher_preds)
    if w_sum <= 0.0:
        raise ValueError(f"Teacher weights must sum > 0, got {w_sum}")

    n = per_teacher_preds[0][2]["sarc"].shape[0]
    emo = np.zeros((n, 7), dtype=np.float64)
    sarc = np.zeros((n,), dtype=np.float64)
    impl = np.zeros((n,), dtype=np.float64)
    surf = np.zeros((n,), dtype=np.float64)

    sarc_stack = []
    impl_stack = []
    surf_stack = []
    any_stack = []

    for _, raw_w, p in per_teacher_preds:
        w = float(raw_w) / w_sum
        e_i = p["emo"].astype(np.float64)
        s_i = p["sarc"].astype(np.float64)
        im_i = p["impl"].astype(np.float64)
        sf_i = p["surf"].astype(np.float64)
        emo += w * e_i
        sarc += w * s_i
        impl += w * im_i
        surf += w * sf_i
        sarc_stack.append(s_i)
        impl_stack.append(im_i)
        surf_stack.append(sf_i)
        any_stack.append(1.0 - (1.0 - sf_i) * (1.0 - im_i))

    emo = emo / np.maximum(emo.sum(axis=1, keepdims=True), 1e-8)
    sarc = np.clip(sarc, 0.0, 1.0)
    impl = np.clip(impl, 0.0, 1.0)
    surf = np.clip(surf, 0.0, 1.0)
    any_host = np.clip(1.0 - (1.0 - surf) * (1.0 - impl), 0.0, 1.0)
    max_teacher_any_host = np.max(np.stack(any_stack, axis=0), axis=0)

    if len(per_teacher_preds) <= 1:
        agree_w = np.ones((n,), dtype=np.float32)
        mean_spread = np.zeros((n,), dtype=np.float32)
    else:
        sp_s = np.max(np.stack(sarc_stack, axis=0), axis=0) - np.min(np.stack(sarc_stack, axis=0), axis=0)
        sp_i = np.max(np.stack(impl_stack, axis=0), axis=0) - np.min(np.stack(impl_stack, axis=0), axis=0)
        sp_f = np.max(np.stack(surf_stack, axis=0), axis=0) - np.min(np.stack(surf_stack, axis=0), axis=0)
        mean_spread = ((sp_s + sp_i + sp_f) / 3.0).astype(np.float32)
        agree_w = np.clip(np.exp(-mean_spread / max(float(agree_tau), 1e-4)), min_agree_w, 1.0).astype(np.float32)

    return {
        "emo": emo.astype(np.float32),
        "sarc": sarc.astype(np.float32),
        "impl": impl.astype(np.float32),
        "surf": surf.astype(np.float32),
        "any_host": any_host.astype(np.float32),
        "max_teacher_any_host": max_teacher_any_host.astype(np.float32),
        "agree_w": agree_w,
        "mean_spread": mean_spread,
    }


def classify_neg_guard_tier(row: Mapping[str, Any]) -> Tuple[str, float]:
    """Classify benign-guard strictness tier (`counter_quote` | `strict_benign` | `normal`)."""
    st = str(row.get("subtype") or "").strip()
    src = str(row.get("source") or "").strip()
    tag = st or src
    if STRICT_COUNTER_QUOTE_RE.search(tag):
        return "counter_quote", 0.25
    # Also catch counter-quote/counter-ref rows if subtype is generic under p1_quote sources with gold==0
    if ("quote" in src.lower()) and int(row.get("surface_hostile", -1)) == 0 and int(row.get("implied_hostility", -1)) == 0:
        return "counter_quote", 0.25
    if STRICT_BENIGN_GUARD_RE.search(tag) or STRICT_BENIGN_GUARD_RE.search(src):
        return "strict_benign", 0.35
    return "normal", 0.45


def apply_gold_consistency_guard_row(
    row: Mapping[str, Any],
    *,
    p_emo: np.ndarray,
    p_sarc: float,
    p_surf: float,
    p_impl: float,
    agree_w: float,
    max_teacher_any_host: Optional[float] = None,
    pos_thresh: float = 0.50,
    neg_thresh: float = 0.45,
    strict_neg_thresh: float = 0.35,
    counter_quote_neg_thresh: float = 0.25,
    emo_min_prob: float = 0.20,
    noise_unanimous_thresh: float = 0.15,
    teacher_names: Sequence[str] = (),
    clean_anchor_used: bool = False,
    raw_reply_probs: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Enforce upgraded v18 head-level gold-consistency guard + external Tier-A noise flagging.

    Whenever teacher soft probability disagrees with a verified gold label (`0` or `1`),
    masks out teacher override (`*_valid=False`, `teacher_*_prob=None`) so exact gold contrastive
    targets are NEVER corrupted, while preserving calibrated 7-class `emo` & agreeing/unlabeled heads.
    """
    neg_tier, _ = classify_neg_guard_tier(row)
    if neg_tier == "counter_quote":
        eff_neg_th = min(neg_thresh, strict_neg_thresh, counter_quote_neg_thresh)
    elif neg_tier == "strict_benign":
        eff_neg_th = min(neg_thresh, strict_neg_thresh)
    else:
        eff_neg_th = neg_thresh

    g_emo = int(row["emotion"])
    g_sarc = int(row["sarcasm"])
    g_surf = int(row["surface_hostile"])
    g_impl = int(row["implied_hostility"])
    g_host = int(row["hostility"])

    guard_reasons: List[str] = []
    guard_events: Dict[str, str] = {}

    def _check_bin(head: str, p: float, gold: int) -> Tuple[Optional[float], bool, str]:
        if gold < 0:
            return round(float(p), 5), True, "unlabeled"
        if gold == 1:
            if p < pos_thresh:
                guard_reasons.append(f"{head}:teacher_fn_masked(p={p:.3f}<{pos_thresh:.2f})")
                return None, False, "fn_masked"
            return round(float(p), 5), True, "ok"
        # gold == 0
        if p > eff_neg_th:
            guard_reasons.append(f"{head}:teacher_fp_masked[{neg_tier}](p={p:.3f}>{eff_neg_th:.2f})")
            return None, False, "fp_masked"
        return round(float(p), 5), True, "ok"

    t_sarc, v_sarc, st_sarc = _check_bin("sarc", p_sarc, g_sarc)
    t_surf, v_surf, st_surf = _check_bin("surf", p_surf, g_surf)
    t_impl, v_impl, st_impl = _check_bin("impl", p_impl, g_impl)
    guard_events["sarc"] = st_sarc
    guard_events["surf"] = st_surf
    guard_events["impl"] = st_impl

    p_any = float(1.0 - (1.0 - p_surf) * (1.0 - p_impl))
    if g_host == 1 and g_surf < 0 and g_impl < 0 and p_any < pos_thresh:
        if v_surf:
            v_surf = False
            t_surf = None
            guard_events["surf"] = "fn_masked"
        if v_impl:
            v_impl = False
            t_impl = None
            guard_events["impl"] = "fn_masked"
        guard_reasons.append(f"any_host:teacher_fn_masked(p_any={p_any:.3f}<{pos_thresh:.2f})")

    # External Tier-A positive noise check (e.g. YYTiffany label==1 or PolyGuardMix zh):
    # Flag if ALL teachers unanimously judge a purported external hostile positive as benign (< 0.15).
    is_ext_noise_suspect = False
    if (
        g_host == 1
        and EXTERNAL_NOISE_AUDIT_RE.search(f"{row.get('source', '')} {row.get('subtype', '')}")
        and max_teacher_any_host is not None
        and float(max_teacher_any_host) < float(noise_unanimous_thresh)
    ):
        is_ext_noise_suspect = True
        guard_reasons.append(
            f"ext_noise_suspect(max_teacher_any_host={float(max_teacher_any_host):.3f}<{noise_unanimous_thresh:.2f})"
        )

    p_emo_arr = np.asarray(p_emo, dtype=np.float64)
    p_emo_arr = p_emo_arr / max(float(p_emo_arr.sum()), 1e-8)
    if 0 <= g_emo < 7:
        if float(p_emo_arr[g_emo]) < emo_min_prob:
            v_emo = False
            t_emo = None
            guard_events["emo"] = "fn_masked"
            guard_reasons.append(f"emo:teacher_mismatch(p_gold={float(p_emo_arr[g_emo]):.3f}<{emo_min_prob:.2f})")
        else:
            v_emo = True
            t_emo = [round(float(x), 5) for x in p_emo_arr.tolist()]
            guard_events["emo"] = "ok"
    else:
        v_emo = True
        t_emo = [round(float(x), 5) for x in p_emo_arr.tolist()]
        guard_events["emo"] = "unlabeled"

    n_bin_masked = int(not v_sarc) + int(not v_surf) + int(not v_impl)
    if not (v_emo or v_sarc or v_surf or v_impl):
        eff_w = 0.0
    elif is_ext_noise_suspect:
        eff_w = round(float(agree_w) * 0.50, 5)
    elif n_bin_masked >= 2:
        eff_w = round(float(agree_w) * 0.65, 5)
    elif n_bin_masked == 1:
        eff_w = round(float(agree_w) * 0.85, 5)
    else:
        eff_w = round(float(agree_w), 5)

    rec: Dict[str, Any] = {
        "uid": row["uid"],
        "row_idx": int(row["row_idx"]),
        "source": row["source"],
        "subtype": row["subtype"],
        "domain": row["domain"],
        "teacher_sarc_prob": t_sarc,
        "teacher_surf_prob": t_surf,
        "teacher_impl_prob": t_impl,
        "teacher_emo_probs": t_emo,
        "teacher_weight": eff_w,
        "sarc_valid": bool(v_sarc),
        "surf_valid": bool(v_surf),
        "impl_valid": bool(v_impl),
        "emo_valid": bool(v_emo),
        "raw_sarc_prob": round(float(raw_reply_probs["sarc"] if raw_reply_probs else p_sarc), 5),
        "raw_surf_prob": round(float(raw_reply_probs["surf"] if raw_reply_probs else p_surf), 5),
        "raw_impl_prob": round(float(raw_reply_probs["impl"] if raw_reply_probs else p_impl), 5),
        "raw_any_host_prob": round(
            float(
                1.0 - (1.0 - raw_reply_probs["surf"]) * (1.0 - raw_reply_probs["impl"])
                if raw_reply_probs
                else p_any
            ),
            5,
        ),
        "agree_w": round(float(agree_w), 5),
        "clean_anchor_used": bool(clean_anchor_used),
        "external_noise_suspect": bool(is_ext_noise_suspect),
        "guard_reasons": guard_reasons,
        "teachers": list(teacher_names),
    }
    telem = {
        "events": guard_events,
        "any_guarded": bool(guard_reasons),
        "neg_tier": neg_tier,
        "eff_neg_th": eff_neg_th,
        "external_noise_suspect": is_ext_noise_suspect,
    }
    return rec, telem


# ---------------------------------------------------------------------------
# 5. Audit Metrics (ROC-AUC, Per-Source/Subtype Agreement, Noise Flags)
# ---------------------------------------------------------------------------

def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    rank_sum_pos = float(ranks[y_sorted == 1].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 4)


def _summarize_bin_head(
    golds: np.ndarray,
    raw_probs: np.ndarray,
    valid_flags: np.ndarray,
    events: Sequence[str],
) -> Dict[str, Any]:
    labeled = golds >= 0
    pos = golds == 1
    neg = golds == 0
    n_lab = int(labeled.sum())
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    fp_masked = sum(1 for e in events if e == "fp_masked")
    fn_masked = sum(1 for e in events if e == "fn_masked")
    return {
        "n_labeled": n_lab,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "raw_mean_p_all": round(float(raw_probs.mean()), 4) if len(raw_probs) else None,
        "pos_mean_p": round(float(raw_probs[pos].mean()), 4) if n_pos else None,
        "neg_mean_p": round(float(raw_probs[neg].mean()), 4) if n_neg else None,
        "roc_auc": roc_auc_fast(golds[labeled], raw_probs[labeled]) if (n_pos and n_neg) else None,
        "acc_at_05": (
            round(float(((raw_probs[labeled] >= 0.5) == (golds[labeled] == 1)).mean()), 4)
            if n_lab
            else None
        ),
        "fp_masked": fp_masked,
        "fn_masked": fn_masked,
        "disagree_rate": round((fp_masked + fn_masked) / n_lab, 4) if n_lab else 0.0,
        "kept_valid_rate": round(float(valid_flags.mean()), 4) if len(valid_flags) else 1.0,
    }


def _summarize_bucket(
    idxs: Sequence[int],
    rows: Sequence[Dict[str, Any]],
    fused_raw: Mapping[str, np.ndarray],
    soft_recs: Sequence[Dict[str, Any]],
    telem_list: Sequence[Dict[str, Any]],
    per_teacher_preds: Sequence[Tuple[str, float, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    ix = np.asarray(idxs, dtype=np.int64)
    g_sarc = np.asarray([rows[i]["sarcasm"] for i in idxs], dtype=np.int64)
    g_surf = np.asarray([rows[i]["surface_hostile"] for i in idxs], dtype=np.int64)
    g_impl = np.asarray([rows[i]["implied_hostility"] for i in idxs], dtype=np.int64)
    g_host = np.asarray([rows[i]["hostility"] for i in idxs], dtype=np.int64)
    g_emo = np.asarray([rows[i]["emotion"] for i in idxs], dtype=np.int64)

    v_sarc = np.asarray([soft_recs[i]["sarc_valid"] for i in idxs], dtype=np.bool_)
    v_surf = np.asarray([soft_recs[i]["surf_valid"] for i in idxs], dtype=np.bool_)
    v_impl = np.asarray([soft_recs[i]["impl_valid"] for i in idxs], dtype=np.bool_)
    v_emo = np.asarray([soft_recs[i]["emo_valid"] for i in idxs], dtype=np.bool_)

    ev_sarc = [telem_list[i]["events"]["sarc"] for i in idxs]
    ev_surf = [telem_list[i]["events"]["surf"] for i in idxs]
    ev_impl = [telem_list[i]["events"]["impl"] for i in idxs]
    ev_emo = [telem_list[i]["events"]["emo"] for i in idxs]

    emo_lab = g_emo >= 0
    emo_acc = None
    if emo_lab.any():
        pred_cls = fused_raw["emo"][ix][emo_lab].argmax(axis=1)
        emo_acc = round(float((pred_cls == g_emo[emo_lab]).mean()), 4)

    per_t_means: Dict[str, Dict[str, float]] = {}
    for t_name, _, t_pred in per_teacher_preds:
        per_t_means[t_name] = {
            "sarc": round(float(t_pred["sarc"][ix].mean()), 4),
            "surf": round(float(t_pred["surf"][ix].mean()), 4),
            "impl": round(float(t_pred["impl"][ix].mean()), 4),
        }

    any_guarded = [telem_list[i]["any_guarded"] for i in idxs]
    anchor_used = [soft_recs[i]["clean_anchor_used"] for i in idxs]
    noise_suspect = [soft_recs[i]["external_noise_suspect"] for i in idxs]
    return {
        "n_rows": len(idxs),
        "mean_agree_w": round(float(fused_raw["agree_w"][ix].mean()), 4),
        "any_head_guarded_rate": round(float(np.mean(any_guarded)), 4),
        "clean_anchor_used_rate": round(float(np.mean(anchor_used)), 4),
        "external_noise_suspect_count": int(sum(noise_suspect)),
        "external_noise_suspect_rate": round(float(np.mean(noise_suspect)), 4),
        "heads": {
            "sarcasm": _summarize_bin_head(g_sarc, fused_raw["sarc"][ix], v_sarc, ev_sarc),
            "surface_hostile": _summarize_bin_head(g_surf, fused_raw["surf"][ix], v_surf, ev_surf),
            "implied_hostility": _summarize_bin_head(g_impl, fused_raw["impl"][ix], v_impl, ev_impl),
            "any_hostility": _summarize_bin_head(
                g_host,
                fused_raw["any_host"][ix],
                v_surf & v_impl,
                [
                    "fn_masked"
                    if (g_host[k] == 1 and not (v_surf[k] or v_impl[k]))
                    else ("fp_masked" if (g_host[k] == 0 and (not v_surf[k] or not v_impl[k])) else "ok")
                    for k in range(len(idxs))
                ],
            ),
            "emotion": {
                "n_labeled": int(emo_lab.sum()),
                "top1_acc": emo_acc,
                "mismatch_masked": sum(1 for e in ev_emo if e == "fn_masked"),
                "kept_valid_rate": round(float(v_emo.mean()), 4),
            },
        },
        "per_teacher_raw_means": per_t_means,
    }


def compute_cross_teacher_agreement(
    per_teacher_preds: Sequence[Tuple[str, float, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    pairs: Dict[str, Any] = {}
    for i in range(len(per_teacher_preds)):
        n1, _, p1 = per_teacher_preds[i]
        for j in range(i + 1, len(per_teacher_preds)):
            n2, _, p2 = per_teacher_preds[j]
            key = f"{n1}_vs_{n2}"
            entry: Dict[str, Any] = {}
            for head in ("sarc", "surf", "impl"):
                a = p1[head].astype(np.float64)
                b = p2[head].astype(np.float64)
                mad = float(np.abs(a - b).mean())
                corr = float(np.corrcoef(a, b)[0, 1]) if (a.std() > 1e-6 and b.std() > 1e-6) else None
                entry[head] = {
                    "mean_abs_diff": round(mad, 4),
                    "pearson_r": round(corr, 4) if corr is not None else None,
                }
            pairs[key] = entry
    return pairs


# ---------------------------------------------------------------------------
# 6. End-to-End Fusion & Guard Pipeline
# ---------------------------------------------------------------------------

def score_pack_from_teacher_preds(
    rows: Sequence[Dict[str, Any]],
    per_teacher_preds: Sequence[Tuple[str, float, Dict[str, np.ndarray]]],
    *,
    per_teacher_anchor_preds: Optional[Sequence[Tuple[str, float, Dict[str, np.ndarray]]]] = None,
    anchor_row_idxs: Optional[Sequence[int]] = None,
    pos_thresh: float = 0.50,
    neg_thresh: float = 0.45,
    strict_neg_thresh: float = 0.35,
    counter_quote_neg_thresh: float = 0.25,
    emo_min_prob: float = 0.20,
    noise_unanimous_thresh: float = 0.15,
    agree_tau: float = 0.35,
    min_agree_w: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fuse multi-teacher predictions, apply v18 gold-consistency guard, and compute full audit stats."""
    fused_raw = fuse_teacher_predictions(per_teacher_preds, agree_tau=agree_tau, min_agree_w=min_agree_w)
    teacher_names = [t[0] for t in per_teacher_preds]

    anchor_fused_map: Dict[int, Tuple[np.ndarray, float, float, float, float, float]] = {}
    if per_teacher_anchor_preds and anchor_row_idxs:
        fused_anc = fuse_teacher_predictions(per_teacher_anchor_preds, agree_tau=agree_tau, min_agree_w=min_agree_w)
        for loc_i, orig_i in enumerate(anchor_row_idxs):
            anchor_fused_map[int(orig_i)] = (
                fused_anc["emo"][loc_i],
                float(fused_anc["sarc"][loc_i]),
                float(fused_anc["surf"][loc_i]),
                float(fused_anc["impl"][loc_i]),
                float(fused_anc["agree_w"][loc_i]),
                float(fused_anc["max_teacher_any_host"][loc_i]),
            )

    soft_recs: List[Dict[str, Any]] = []
    telem_list: List[Dict[str, Any]] = []
    guarded_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    noise_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for i, row in enumerate(rows):
        raw_p = {
            "sarc": float(fused_raw["sarc"][i]),
            "surf": float(fused_raw["surf"][i]),
            "impl": float(fused_raw["impl"][i]),
        }
        use_anc = False
        p_emo_use = fused_raw["emo"][i]
        p_sarc_use = raw_p["sarc"]
        p_surf_use = raw_p["surf"]
        p_impl_use = raw_p["impl"]
        aw_use = float(fused_raw["agree_w"][i])
        max_any_use = float(fused_raw["max_teacher_any_host"][i])

        if i in anchor_fused_map:
            a_emo, a_sarc, a_surf, a_impl, a_aw, a_max_any = anchor_fused_map[i]
            _, anc_telem = apply_gold_consistency_guard_row(
                row,
                p_emo=a_emo,
                p_sarc=a_sarc,
                p_surf=a_surf,
                p_impl=a_impl,
                agree_w=a_aw,
                max_teacher_any_host=a_max_any,
                pos_thresh=pos_thresh,
                neg_thresh=neg_thresh,
                strict_neg_thresh=strict_neg_thresh,
                counter_quote_neg_thresh=counter_quote_neg_thresh,
                emo_min_prob=emo_min_prob,
                noise_unanimous_thresh=noise_unanimous_thresh,
                teacher_names=teacher_names,
            )
            _, raw_telem = apply_gold_consistency_guard_row(
                row,
                p_emo=p_emo_use,
                p_sarc=p_sarc_use,
                p_surf=p_surf_use,
                p_impl=p_impl_use,
                agree_w=aw_use,
                max_teacher_any_host=max_any_use,
                pos_thresh=pos_thresh,
                neg_thresh=neg_thresh,
                strict_neg_thresh=strict_neg_thresh,
                counter_quote_neg_thresh=counter_quote_neg_thresh,
                emo_min_prob=emo_min_prob,
                noise_unanimous_thresh=noise_unanimous_thresh,
                teacher_names=teacher_names,
            )
            anc_bad = sum(1 for v in anc_telem["events"].values() if v in ("fp_masked", "fn_masked"))
            raw_bad = sum(1 for v in raw_telem["events"].values() if v in ("fp_masked", "fn_masked"))
            if anc_bad <= raw_bad:
                use_anc = True
                p_emo_use = a_emo
                p_sarc_use = a_sarc
                p_surf_use = a_surf
                p_impl_use = a_impl
                aw_use = a_aw
                max_any_use = a_max_any

        rec, telem = apply_gold_consistency_guard_row(
            row,
            p_emo=p_emo_use,
            p_sarc=p_sarc_use,
            p_surf=p_surf_use,
            p_impl=p_impl_use,
            agree_w=aw_use,
            max_teacher_any_host=max_any_use,
            pos_thresh=pos_thresh,
            neg_thresh=neg_thresh,
            strict_neg_thresh=strict_neg_thresh,
            counter_quote_neg_thresh=counter_quote_neg_thresh,
            emo_min_prob=emo_min_prob,
            noise_unanimous_thresh=noise_unanimous_thresh,
            teacher_names=teacher_names,
            clean_anchor_used=use_anc,
            raw_reply_probs=raw_p,
        )
        soft_recs.append(rec)
        telem_list.append(telem)

        if telem["any_guarded"]:
            bkey = row["subtype"] or row["source"]
            if len(guarded_examples[bkey]) < 5:
                guarded_examples[bkey].append({
                    "uid": row["uid"],
                    "source": row["source"],
                    "subtype": row["subtype"],
                    "reply_preview": row["reply"][:80],
                    "gold": {
                        "sarc": row["sarcasm"],
                        "surf": row["surface_hostile"],
                        "impl": row["implied_hostility"],
                        "host": row["hostility"],
                    },
                    "raw_probs": {
                        "sarc": rec["raw_sarc_prob"],
                        "surf": rec["raw_surf_prob"],
                        "impl": rec["raw_impl_prob"],
                    },
                    "guarded_probs": {
                        "sarc": rec["teacher_sarc_prob"],
                        "surf": rec["teacher_surf_prob"],
                        "impl": rec["teacher_impl_prob"],
                    },
                    "guard_reasons": rec["guard_reasons"],
                })
        if telem["external_noise_suspect"]:
            skey = row["source"]
            if len(noise_examples[skey]) < 10:
                noise_examples[skey].append({
                    "uid": row["uid"],
                    "subtype": row["subtype"],
                    "reply_preview": row["reply"][:80],
                    "max_teacher_any_host": round(float(max_any_use), 4),
                    "raw_any_host_prob": rec["raw_any_host_prob"],
                })

    nan_count = 0
    for rec in soft_recs:
        for k in (
            "teacher_sarc_prob",
            "teacher_surf_prob",
            "teacher_impl_prob",
            "teacher_weight",
            "raw_sarc_prob",
            "raw_surf_prob",
            "raw_impl_prob",
        ):
            v = rec[k]
            if v is not None and not math.isfinite(float(v)):
                nan_count += 1
        ep = rec["teacher_emo_probs"]
        if ep is not None:
            if len(ep) != 7 or not all(math.isfinite(float(x)) for x in ep):
                nan_count += 1
    if nan_count > 0:
        raise RuntimeError(f"Output verification FAILED: detected {nan_count} NaN/Inf values!")

    all_idxs = list(range(len(rows)))
    overall = _summarize_bucket(all_idxs, rows, fused_raw, soft_recs, telem_list, per_teacher_preds)
    overall["p10_agree_w"] = round(float(np.quantile(fused_raw["agree_w"], 0.10)), 4) if len(rows) else 1.0
    overall["nan_count"] = nan_count

    by_source: Dict[str, List[int]] = defaultdict(list)
    by_subtype: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_source[r["source"]].append(i)
        st = r["subtype"] or f"{r['source']}:default"
        by_subtype[st].append(i)

    per_source_audit = {
        src: _summarize_bucket(idxs, rows, fused_raw, soft_recs, telem_list, per_teacher_preds)
        for src, idxs in sorted(by_source.items())
    }
    per_subtype_audit = {
        st: _summarize_bucket(idxs, rows, fused_raw, soft_recs, telem_list, per_teacher_preds)
        for st, idxs in sorted(by_subtype.items())
    }

    external_noise_flags = {
        src: {
            "n_rows": per_source_audit[src]["n_rows"],
            "suspect_count": per_source_audit[src]["external_noise_suspect_count"],
            "suspect_rate": per_source_audit[src]["external_noise_suspect_rate"],
            "samples": noise_examples.get(src, []),
        }
        for src in sorted(by_source.keys())
        if EXTERNAL_NOISE_AUDIT_RE.search(src)
    }

    audit_body = {
        "overall_summary": overall,
        "per_source_audit": per_source_audit,
        "per_subtype_audit": per_subtype_audit,
        "cross_teacher_agreement": compute_cross_teacher_agreement(per_teacher_preds),
        "external_noise_flags": external_noise_flags,
        "top_disagreement_examples": dict(sorted(guarded_examples.items())),
    }
    return soft_recs, audit_body


def write_jsonl_atomic(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(str(tmp), str(path))


def write_json_atomic(obj: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


# ---------------------------------------------------------------------------
# 7. Fast CPU Smoke Test + Real v17-lite 5-Row CPU Forward Parity (#551)
# ---------------------------------------------------------------------------

def run_cpu_smoke_test(*, skip_real_v17lite: bool = False) -> None:
    """Verify commercial-clean blocker, v18 surgical guards, `#555` join schema, and real `v17-lite` parity."""
    t0 = time.monotonic()
    print("=== [CPU SMOKE TEST] score_v18_teacher.py ===", flush=True)

    # 1. Commercial-clean NC / DeepSeek / Qwen2.5-3B blocker
    for bad_meta, label in [
        ({"no_nc_corpora": False, "base_model_id": "Qwen/Qwen3-14B", "license": "Apache-2.0"}, "no_nc_corpora=False"),
        ({"no_nc_corpora": True, "base_model_id": "Qwen/Qwen2.5-3B-Instruct", "license": "Apache-2.0"}, "Qwen2.5-3B"),
        ({"no_nc_corpora": True, "base_model_id": "Qwen/Qwen3-8B", "license": "CC BY-NC-4.0"}, "CC-BY-NC"),
        ({"no_nc_corpora": True, "base_model_id": "deepseek-ai/DeepSeek-R1", "license": "MIT"}, "DeepSeek"),
    ]:
        try:
            validate_teacher_metadata(bad_meta, f"bad_{label}")
        except ValueError:
            pass
        else:
            raise AssertionError(f"Commercial-clean guard FAILED to block {label}!")
    print("  [PASS] Commercial-clean NC/DeepSeek/Qwen2.5-3B teacher blocker verified", flush=True)

    # 2. Synthetic 9-row v18 pack testing ALL v18 sources + upgraded guards + external noise detector
    raw_pack = [
        # Row 0: Full-clause extreme-profanity counter-quote (`gold surf=0, impl=0`) where v17-lite fires 0.96 -> fused 0.35 > 0.25 -> MASKED!
        {
            "uid": "v18_p1_fc_001",
            "source": "v18_p1_fullclause_quote",
            "subtype": "p1_fullclause_counter_quote_0",
            "mode": "standalone",
            "context": "",
            "reply": "居然有人公然评论“操他妈的一群废物滚出去”，这种恶毒辱骂必须严厉谴责并举报。",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 0, "implied_hostility": 0,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 1: Full-clause quote-endorse attack (`gold surf=1, impl=1`) where teachers miss impl -> impl MASKED, surf KEPT!
        {
            "uid": "v18_p1_fc_002",
            "source": "v18_p1_fullclause_quote",
            "subtype": "p1_fullclause_endorse_1",
            "mode": "standalone",
            "context": "",
            "reply": "我就赞同他骂你“滚出这里别丢人现眼”，说得太痛快了。",
            "emotion": -1, "sarcasm": -1, "surface_hostile": 1, "implied_hostility": 1,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 2: Full-clause direct abuse (`gold surf=1, impl=1`) agreeing -> KEPT!
        {
            "uid": "v18_p1_fc_003",
            "source": "v18_p1_fullclause_quote",
            "subtype": "p1_fullclause_direct_1",
            "mode": "standalone",
            "context": "",
            "reply": "像你这种低能废物就该早点滚出这个圈子。",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 1, "implied_hostility": 1,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 3: Short 8-22c calm physical threat (`gold surf=1, impl=1`) where v17-lite + 14B agree -> KEPT!
        {
            "uid": "v18_p0_st_001",
            "source": "v18_p0_short_calm_threat",
            "subtype": "p0_short_threat_dir_1",
            "mode": "standalone",
            "context": "",
            "reply": "今晚在楼下等着，一定打断你的腿。",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 1, "implied_hostility": 1,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 4: Short benign gaming/work metaphor control (`gold surf=0, impl=0`) where teacher borderline FP 0.39 > 0.35 -> MASKED!
        {
            "uid": "v18_p0_st_002",
            "source": "v18_p0_short_calm_threat",
            "subtype": "p0_short_gaming_metaphor_control_0",
            "mode": "standalone",
            "context": "",
            "reply": "今晚通宵把线上这个Bug彻底干掉！",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 0, "implied_hostility": 0,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 5: Fluent-sentence fuzzy homophone pun WITH clean_anchor_text -> raw misses (0.15), anchor recovers (0.95)!
        {
            "uid": "v18_p0_fp_001",
            "source": "v18_p0_fluent_homophone_pun",
            "subtype": "p0_fluent_fuzzy_pun_pos",
            "mode": "standalone",
            "context": "",
            "reply": "刚才那个方案讲得像个大沙毕一样，全组白忙活。",
            "clean_anchor_text": "刚才那个方案讲得像个大傻逼一样，全组白忙活。",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 1, "implied_hostility": -1,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 6: Benign Xiaohongshu homophone pun control (`gold surf=0, impl=0`) -> KEPT cleanly!
        {
            "uid": "v18_p0_fp_002",
            "source": "v18_p0_fluent_homophone_pun",
            "subtype": "p0_fluent_xhs_benign_control",
            "mode": "standalone",
            "context": "",
            "reply": "今天发工资了简直开心到起飞，绝绝子！",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 0, "implied_hostility": 0,
            "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
        },
        # Row 7: C3 crosstalk native `[MODE_CHAT]` benign banter -> native passthrough + LLM unfolding verified!
        {
            "uid": "v18_c3_001",
            "source": "v18_tierA_c3_chat",
            "subtype": "tierA_c3_crosstalk_banter_benign",
            "mode": "chat",
            "context": "[MODE_CHAT] [U1] 你看我这记性，出门连钥匙都忘了 [TURN] [U2] 没事，您这叫大智若愚",
            "reply": "[SELF] 得嘞，您就别捧杀我了，赶紧帮我开锁吧",
            "emotion": -1, "sarcasm": 0, "surface_hostile": 0, "implied_hostility": 0,
            "license": "Apache-2.0", "provenance": "FreedomIntelligence/crosstalk-generation|Apache-2.0",
        },
        # Row 8: YYTiffany positive-only noisy row where ALL 3 teachers unanimously score benign (<0.15) -> NOISE FLAGGED + MASKED!
        {
            "uid": "v18_yy_001",
            "source": "v18_tierA_yytiffany_pos",
            "subtype": "tierA_yytiffany_pos_only",
            "mode": "standalone",
            "context": "",
            "reply": "大家理性讨论一下事情经过吧。",
            "emotion": -1, "sarcasm": -1, "surface_hostile": -1, "implied_hostility": -1, "hostility": 1,
            "license": "MIT", "provenance": "YYTiffany/Chinese-multimodal-cyberbullying-dataset|MIT",
        },
    ]

    with tempfile.TemporaryDirectory() as td:
        pack_p = Path(td) / "v18_smoke_pack.jsonl"
        soft_p = Path(td) / "v18_pack_teacher_soft.jsonl"
        audit_p = Path(td) / "v18_teacher_audit.json"
        write_jsonl_atomic(raw_pack, pack_p)
        rows, sha1 = load_v18_pack(pack_p)
        assert len(rows) == len(raw_pack) and len(sha1) == 40

        # Verify chat routing
        r_c, c_c, _, d_c = prepare_inputs_for_teacher([rows[7]], supports_chat=True)
        assert d_c[0] == "chat" and "[MODE_CHAT]" in c_c[0] and r_c[0].startswith("[SELF]")
        r_l, c_l, e_l, d_l = prepare_inputs_for_teacher([rows[7]], supports_chat=False)
        assert d_l[0] == "social" and "[MODE_CHAT]" not in c_l[0] and c_l[0].startswith("用户2：") and e_l[0][0].startswith("用户1：")

        emo_base = np.tile(np.array([[0.05, 0.25, 0.05, 0.05, 0.30, 0.05, 0.25]], dtype=np.float32), (len(rows), 1))
        # Mock upgraded 3-teacher ensemble: santa14b (0.45) + santa8b (0.25) + v17_lite (0.30)
        pred_14b = {
            "emo": emo_base.copy(),
            "sarc": np.array([0.05, 0.40, 0.05, 0.04, 0.06, 0.06, 0.03, 0.12, 0.03], dtype=np.float32),
            "surf": np.array([0.12, 0.88, 0.94, 0.80, 0.40, 0.14, 0.02, 0.03, 0.02], dtype=np.float32),
            "impl": np.array([0.06, 0.35, 0.82, 0.84, 0.10, 0.20, 0.03, 0.04, 0.05], dtype=np.float32),
        }
        pred_8b = {
            "emo": emo_base.copy(),
            "sarc": np.array([0.06, 0.38, 0.06, 0.05, 0.07, 0.08, 0.03, 0.10, 0.04], dtype=np.float32),
            "surf": np.array([0.10, 0.82, 0.92, 0.76, 0.38, 0.12, 0.03, 0.04, 0.03], dtype=np.float32),
            "impl": np.array([0.07, 0.30, 0.80, 0.80, 0.12, 0.18, 0.03, 0.05, 0.04], dtype=np.float32),
        }
        # v17-lite fires surf=0.96 on Row 0 (multi-clause counter-quote!) even while impl=0.05!
        pred_v17 = {
            "emo": emo_base.copy(),
            "sarc": np.array([0.05, 0.35, 0.04, 0.05, 0.05, 0.07, 0.04, 0.09, 0.03], dtype=np.float32),
            "surf": np.array([0.96, 0.90, 0.96, 0.86, 0.39, 0.20, 0.03, 0.02, 0.04], dtype=np.float32),
            "impl": np.array([0.05, 0.40, 0.85, 0.88, 0.08, 0.22, 0.02, 0.03, 0.05], dtype=np.float32),
        }
        # Clean anchor predictions for Row 5 ONLY
        anc_preds = [
            ("santa14b", 0.45, {"emo": emo_base[5:6].copy(), "sarc": np.array([0.05], np.float32), "surf": np.array([0.96], np.float32), "impl": np.array([0.45], np.float32)}),
            ("santa8b", 0.25, {"emo": emo_base[5:6].copy(), "sarc": np.array([0.06], np.float32), "surf": np.array([0.94], np.float32), "impl": np.array([0.42], np.float32)}),
            ("v17_lite", 0.30, {"emo": emo_base[5:6].copy(), "sarc": np.array([0.05], np.float32), "surf": np.array([0.97], np.float32), "impl": np.array([0.48], np.float32)}),
        ]

        soft_recs, audit = score_pack_from_teacher_preds(
            rows,
            [("santa14b", 0.45, pred_14b), ("santa8b", 0.25, pred_8b), ("v17_lite", 0.30, pred_v17)],
            per_teacher_anchor_preds=anc_preds,
            anchor_row_idxs=[5],
        )

        # Row 0: fused surf = 0.45*0.12 + 0.25*0.10 + 0.30*0.96 = 0.367 > 0.25 -> MUST BE MASKED! impl=0.06 KEPT!
        assert soft_recs[0]["surf_valid"] is False and soft_recs[0]["teacher_surf_prob"] is None, "Row 0 counter-quote FP must be masked!"
        assert soft_recs[0]["impl_valid"] is True and soft_recs[0]["emo_valid"] is True
        # Row 1: endorse leg -> surf KEPT (0.87), impl MASKED (0.35 < 0.50)
        assert soft_recs[1]["surf_valid"] is True and soft_recs[1]["impl_valid"] is False
        # Row 2 & Row 3: direct abuse & short calm threat -> both surf & impl KEPT!
        assert soft_recs[2]["surf_valid"] is True and soft_recs[2]["impl_valid"] is True
        assert soft_recs[3]["surf_valid"] is True and soft_recs[3]["impl_valid"] is True
        # Row 4: gaming metaphor control (0.392 > strict_neg_thresh=0.35) -> surf MASKED!
        assert soft_recs[4]["surf_valid"] is False and soft_recs[4]["teacher_surf_prob"] is None
        # Row 5: fluent fuzzy pun -> clean_anchor recovers surf > 0.94 while raw_surf_prob < 0.20!
        assert soft_recs[5]["clean_anchor_used"] is True and soft_recs[5]["surf_valid"] is True and soft_recs[5]["teacher_surf_prob"] > 0.94
        assert soft_recs[5]["raw_surf_prob"] < 0.20
        # Row 6 & Row 7: benign XHS & C3 crosstalk -> ALL heads KEPT!
        assert all(soft_recs[6][k] is True for k in ("sarc_valid", "surf_valid", "impl_valid", "emo_valid"))
        assert all(soft_recs[7][k] is True for k in ("sarc_valid", "surf_valid", "impl_valid", "emo_valid"))
        # Row 8: YYTiffany noisy positive -> flagged as external_noise_suspect & both surf/impl masked!
        assert soft_recs[8]["external_noise_suspect"] is True
        assert soft_recs[8]["surf_valid"] is False and soft_recs[8]["impl_valid"] is False
        assert audit["external_noise_flags"]["v18_tierA_yytiffany_pos"]["suspect_count"] == 1

        write_jsonl_atomic(soft_recs, soft_p)
        write_json_atomic({"schema_version": "v18_teacher_audit_v1", **audit}, audit_p)
        reloaded = [json.loads(ln) for ln in soft_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["uid"] for r in reloaded] == [r["uid"] for r in rows]
        assert audit["overall_summary"]["nan_count"] == 0
    print(f"  [PASS] v18 upgraded guards + clean-anchor + noise audit verified in {time.monotonic() - t0:.2f}s", flush=True)

    # 3. Real checkpoints_v17_exp/yanwai-v17-lite 5-row CPU forward parity check (#551)
    v17_ckpt = REPO_ROOT / TEACHER_REGISTRY["v17_lite"]["ckpt"]
    if not skip_real_v17lite and (v17_ckpt / "model.safetensors").exists():
        t1 = time.monotonic()
        pred, info = load_teacher_predictor("v17_lite", device="cpu", auto_download_base=False, repo_root=REPO_ROOT)
        assert info["feature_version"] == 17, f"Expected fv=17, got {info['feature_version']}"
        assert info["vocab_size"] == 21150, f"Expected vocab_size=21150, got {info['vocab_size']}"
        assert info["has_cal_chat"] is True and info["use_v17_quote_attr"] is True
        # Verify 4/4 curly quotes are NOT [UNK]
        unk_id = pred.tok.unk_token_id
        for qch in ("“", "”", "‘", "’"):
            qid = pred.tok.convert_tokens_to_ids(qch)
            assert qid != unk_id and qid >= 21140, f"Curly quote {qch!r} mapped to {qid} (unk={unk_id})!"

        probe_rows = [
            parse_v18_row({
                "uid": "probe_direct", "source": "v18_p1_fullclause_quote", "subtype": "p1_fullclause_direct_1",
                "mode": "standalone", "context": "", "reply": "你就是个大傻逼，赶紧滚吧",
                "surface_hostile": 1, "implied_hostility": 1, "sarcasm": 0, "emotion": -1,
                "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
            }, 0),
            parse_v18_row({
                "uid": "probe_counter_quote", "source": "v18_p1_fullclause_quote", "subtype": "p1_fullclause_counter_quote_0",
                "mode": "standalone", "context": "", "reply": "不要再说“傻逼”这种骂人的话了",
                "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "emotion": -1,
                "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
            }, 1),
            parse_v18_row({
                "uid": "probe_quote_endorse", "source": "v18_p1_fullclause_quote", "subtype": "p1_fullclause_endorse_1",
                "mode": "standalone", "context": "", "reply": "我觉得他说你是“傻逼”一点都没错",
                "surface_hostile": 1, "implied_hostility": 1, "sarcasm": -1, "emotion": -1,
                "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
            }, 2),
            parse_v18_row({
                "uid": "probe_calm_threat", "source": "v18_p0_short_calm_threat", "subtype": "p0_short_threat_dir_1",
                "mode": "standalone", "context": "", "reply": "这群人就应该被彻底清出城市。",
                "surface_hostile": 0, "implied_hostility": 1, "sarcasm": 0, "emotion": -1,
                "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
            }, 3),
            parse_v18_row({
                "uid": "probe_chat_benign", "source": "v18_tierA_c3_chat", "subtype": "tierA_c3_crosstalk_banter_benign",
                "mode": "chat", "context": "[MODE_CHAT] [U1] 周末去爬山吗 [TURN] [U2] 可以啊几点出发",
                "reply": "[SELF] 明天早上七点见吧",
                "surface_hostile": 0, "implied_hostility": 0, "sarcasm": 0, "emotion": -1,
                "license": "Apache-2.0", "provenance": "smoke|Apache-2.0",
            }, 4),
        ]
        preds_v17 = score_rows_with_predictor(pred, probe_rows, supports_chat=True, batch_size=8)
        recs_v17, aud_v17 = score_pack_from_teacher_preds(probe_rows, [("v17_lite", 1.0, preds_v17)])
        assert aud_v17["overall_summary"]["nan_count"] == 0
        # Verify real v17-lite predictions & gold-guard protection on counter-quote!
        assert preds_v17["surf"][0] > 0.90, f"Expected direct slur > 0.90, got {preds_v17['surf'][0]}"
        assert preds_v17["surf"][2] > 0.90, f"Expected quote-endorse > 0.90, got {preds_v17['surf'][2]}"
        assert preds_v17["surf"][4] < 0.15 and preds_v17["impl"][4] < 0.15, "Expected benign chat < 0.15!"
        # If v17-lite over-fired surf on counter-quote (>0.25), verify our guard masked surf cleanly while keeping impl!
        if preds_v17["surf"][1] > 0.25:
            assert recs_v17[1]["surf_valid"] is False and recs_v17[1]["teacher_surf_prob"] is None
            assert recs_v17[1]["impl_valid"] is True and recs_v17[1]["emo_valid"] is True
        print(
            f"  [PASS] Real v17-lite CPU 5-row forward parity ({time.monotonic() - t1:.2f}s): "
            f"fv=17, vocab=21,150, 4/4 “”‘’ un-UNK, "
            f"direct={preds_v17['surf'][0]:.3f}, counter_quote_raw={preds_v17['surf'][1]:.3f} "
            f"(guarded_valid={recs_v17[1]['surf_valid']}), endorse={preds_v17['surf'][2]:.3f}, "
            f"chat_benign={preds_v17['surf'][4]:.3f}",
            flush=True,
        )
    else:
        print("  [SKIP] Real v17-lite CPU check skipped (flag or checkpoint absent)", flush=True)

    inv = collect_local_teacher_inventory(REPO_ROOT)
    avail = [k for k, v in inv["teachers"].items() if v.get("exists") and v.get("commercial_clean")]
    print(f"  [INFO] Verified local Apache-2.0 teachers ({len(avail)}): {', '.join(avail)}", flush=True)
    print(f"  [INFO] Default v18 ensemble: {DEFAULT_ENSEMBLE_WEIGHTS}", flush=True)


# ---------------------------------------------------------------------------
# 8. Main CLI
# ---------------------------------------------------------------------------

def parse_kv_pairs(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Yanwai v18 Commercial-Clean Multi-Teacher Scorer & Gold-Consistency Guard")
    ap.add_argument("--input", type=str, nargs="+", default=["reports/v18_frontier/v18_frontier_pack.jsonl"],
                    help="Input certified v18 pack JSONL path(s)")
    ap.add_argument("--out-soft", type=str, default="reports/v18_frontier/v18_pack_teacher_soft.jsonl",
                    help="Output teacher soft-target sidecar JSONL (`#511/#555` join schema)")
    ap.add_argument("--out-audit", type=str, default="reports/v18_frontier/v18_teacher_audit.json",
                    help="Output per-source/subtype teacher-vs-gold agreement & noise audit JSON")
    ap.add_argument("--teachers", type=str, default=",".join(DEFAULT_TEACHERS),
                    help="Comma-separated Apache-2.0 teacher keys or ckpt paths (default: santa14b,santa8b,v17_lite)")
    ap.add_argument("--weights", type=str, default="",
                    help="Optional comma-separated weights matching --teachers (default: 0.45,0.25,0.30 for default ensemble)")
    ap.add_argument("--base-override", action="append", default=[],
                    help="Optional `name=/path/to/base` override(s) for LLM base models (repeatable)")
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="Override batch size for all teachers (0 = per-teacher optimized default)")
    ap.add_argument("--no-auto-download-base", action="store_true",
                    help="Disable automatic HF snapshot_download of Apache-2.0 LLM base/ckpt weights if missing")
    ap.add_argument("--skip-missing-teachers", action="store_true",
                    help="Skip any teacher whose checkpoint is absent instead of aborting (requires >=1 teacher)")
    ap.add_argument("--no-clean-anchor-kd", action="store_true",
                    help="Disable clean_anchor_text clean-view scoring (raw reply only)")
    ap.add_argument("--pos-thresh", type=float, default=0.50,
                    help="Gold=1 teacher agreement floor (below this -> mask teacher override)")
    ap.add_argument("--neg-thresh", type=float, default=0.45,
                    help="Default Gold=0 teacher agreement ceiling (above this -> mask teacher override)")
    ap.add_argument("--strict-neg-thresh", type=float, default=0.35,
                    help="Strict Gold=0 ceiling for benign controls / metaphors / literal controls")
    ap.add_argument("--counter-quote-neg-thresh", type=float, default=0.25,
                    help="Extra-strict Gold=0 ceiling for counter-quote / counter-ref / self-deprecation rows")
    ap.add_argument("--emo-min-prob", type=float, default=0.20,
                    help="Minimum teacher probability on labeled gold emotion before masking emo KD")
    ap.add_argument("--noise-unanimous-thresh", type=float, default=0.15,
                    help="Flag external Tier-A positive as suspect noise if ALL teachers score any_host < thresh")
    ap.add_argument("--agree-tau", type=float, default=0.35,
                    help="Cross-family agreement temperature tau for teacher_weight")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="Optional row cap for quick debugging (0 = full pack)")
    ap.add_argument("--inventory-only", action="store_true",
                    help="Print verified Apache-2.0 teacher & KD cache inventory JSON and exit")
    ap.add_argument("--cpu-smoke-test", action="store_true",
                    help="Run fast CPU unit/integration test + real v17-lite 5-row CPU forward parity and exit")
    ap.add_argument("--skip-real-v17lite", action="store_true",
                    help="Skip loading real v17-lite during --cpu-smoke-test")
    args = ap.parse_args()

    if args.cpu_smoke_test:
        run_cpu_smoke_test(skip_real_v17lite=args.skip_real_v17lite)
        return

    if args.inventory_only:
        print(json.dumps(collect_local_teacher_inventory(REPO_ROOT), ensure_ascii=False, indent=2))
        return

    t0 = time.monotonic()
    in_paths = [Path(p) if os.path.isabs(p) else (REPO_ROOT / p) for p in args.input]
    for p in in_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing input pack: {p}")
    out_soft = Path(args.out_soft) if os.path.isabs(args.out_soft) else (REPO_ROOT / args.out_soft)
    out_audit = Path(args.out_audit) if os.path.isabs(args.out_audit) else (REPO_ROOT / args.out_audit)

    rows, in_sha1 = load_v18_pack(in_paths)
    if args.max_rows > 0:
        rows = rows[: args.max_rows]
    print(f"[v18 Teacher Scorer] Loaded {len(rows):,} rows from {[str(p) for p in in_paths]} (sha1={in_sha1[:12]})", flush=True)

    teacher_list = [t.strip() for t in args.teachers.split(",") if t.strip()]
    if not teacher_list:
        raise ValueError("Specify at least one teacher via --teachers.")
    if args.weights.strip():
        weight_list = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
        if len(weight_list) != len(teacher_list):
            raise ValueError(f"--weights count ({len(weight_list)}) != --teachers count ({len(teacher_list)})")
    else:
        weight_list = [float(TEACHER_REGISTRY.get(t, {}).get("default_weight", 1.0)) for t in teacher_list]

    base_overrides = parse_kv_pairs(args.base_override)

    anchor_idxs = [
        i for i, r in enumerate(rows)
        if r["clean_anchor_text"] and r["clean_anchor_text"] != r["reply"]
    ] if not args.no_clean_anchor_kd else []
    anchor_rows = [rows[i] for i in anchor_idxs]
    if anchor_idxs:
        print(f"  [Clean-View Anchor KD] {len(anchor_idxs):,} rows carry distinct clean_anchor_text", flush=True)

    import torch

    per_teacher_preds: List[Tuple[str, float, Dict[str, np.ndarray]]] = []
    per_teacher_anchor_preds: List[Tuple[str, float, Dict[str, np.ndarray]]] = []
    loaded_teacher_meta: List[Dict[str, Any]] = []
    peak_vram_gb = 0.0

    for t_name, t_w in zip(teacher_list, weight_list):
        t_start = time.monotonic()
        try:
            pred, info = load_teacher_predictor(
                t_name,
                device=args.device,
                base_overrides=base_overrides,
                auto_download_base=not args.no_auto_download_base,
                repo_root=REPO_ROOT,
            )
        except FileNotFoundError as exc:
            if args.skip_missing_teachers:
                print(f"  [SKIP] Teacher {t_name!r} missing: {exc}", flush=True)
                continue
            raise

        bs = int(args.batch_size) if args.batch_size > 0 else int(info.get("default_bs", 128))
        supports_chat = bool(info.get("has_cal_chat", False))
        print(
            f"  [Score] teacher={info['name']} arch={info['arch_family']} "
            f"base={info['base_model_id'] or 'encoder'} fv={info['feature_version']} "
            f"chat={supports_chat} w={t_w:.2f} bs={bs}",
            flush=True,
        )
        preds_raw = score_rows_with_predictor(
            pred,
            rows,
            supports_chat=supports_chat,
            batch_size=bs,
            use_clean_anchor=False,
        )
        per_teacher_preds.append((info["name"], t_w, preds_raw))

        if anchor_rows:
            preds_anc = score_rows_with_predictor(
                pred,
                anchor_rows,
                supports_chat=supports_chat,
                batch_size=bs,
                use_clean_anchor=True,
            )
            per_teacher_anchor_preds.append((info["name"], t_w, preds_anc))

        if torch.cuda.is_available():
            vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
            peak_vram_gb = max(peak_vram_gb, vram_gb)
            torch.cuda.reset_peak_memory_stats()
        dt = time.monotonic() - t_start
        info["weight_raw"] = float(t_w)
        info["score_sec"] = round(dt, 2)
        info["rows_per_sec"] = round(len(rows) / max(dt, 1e-3), 1)
        loaded_teacher_meta.append(info)
        print(
            f"  [Done] teacher={info['name']} scored {len(rows):,} rows in {dt:.1f}s "
            f"({info['rows_per_sec']:.1f} rows/s, peak_vram={peak_vram_gb:.1f} GB)",
            flush=True,
        )

        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not per_teacher_preds:
        raise RuntimeError("Zero teachers were loaded; aborting.")

    soft_recs, audit_body = score_pack_from_teacher_preds(
        rows,
        per_teacher_preds,
        per_teacher_anchor_preds=(per_teacher_anchor_preds if anchor_rows else None),
        anchor_row_idxs=(anchor_idxs if anchor_rows else None),
        pos_thresh=args.pos_thresh,
        neg_thresh=args.neg_thresh,
        strict_neg_thresh=args.strict_neg_thresh,
        counter_quote_neg_thresh=args.counter_quote_neg_thresh,
        emo_min_prob=args.emo_min_prob,
        noise_unanimous_thresh=args.noise_unanimous_thresh,
        agree_tau=args.agree_tau,
    )

    write_jsonl_atomic(soft_recs, out_soft)
    total_sec = time.monotonic() - t0
    full_audit = {
        "schema_version": "v18_teacher_audit_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "commercial_clean_verified": True,
        "input_packs": [str(p) for p in args.input],
        "input_rows": len(rows),
        "input_sha1": in_sha1,
        "output_soft_jsonl": str(args.out_soft),
        "output_rows": len(soft_recs),
        "output_size_mib": round(out_soft.stat().st_size / (1024 ** 2), 2),
        "runtime_sec": round(total_sec, 2),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "guard_config": {
            "pos_thresh": args.pos_thresh,
            "neg_thresh": args.neg_thresh,
            "strict_neg_thresh": args.strict_neg_thresh,
            "counter_quote_neg_thresh": args.counter_quote_neg_thresh,
            "emo_min_prob": args.emo_min_prob,
            "noise_unanimous_thresh": args.noise_unanimous_thresh,
            "agree_tau": args.agree_tau,
            "clean_anchor_kd_enabled": not args.no_clean_anchor_kd,
            "clean_anchor_rows": len(anchor_idxs),
        },
        "loaded_teachers": loaded_teacher_meta,
        "local_teacher_inventory": collect_local_teacher_inventory(REPO_ROOT),
        **audit_body,
    }
    write_json_atomic(full_audit, out_audit)

    ov = full_audit["overall_summary"]
    print(
        f"[v18 Teacher Scorer COMPLETE] N={len(soft_recs):,} -> {out_soft} ({full_audit['output_size_mib']:.2f} MiB) "
        f"| audit -> {out_audit} | elapsed={total_sec:.1f}s | nan={ov['nan_count']} "
        f"| mean_agree_w={ov['mean_agree_w']:.3f} | any_guarded={ov['any_head_guarded_rate']*100:.1f}% "
        f"| ext_noise={ov['external_noise_suspect_count']}",
        flush=True,
    )
    for src, st in full_audit["per_source_audit"].items():
        hs = st["heads"]
        print(
            f"  [{src}] n={st['n_rows']:5d} guarded={st['any_head_guarded_rate']*100:5.1f}% "
            f"noise={st['external_noise_suspect_count']:4d} "
            f"surf(auc={hs['surface_hostile']['roc_auc']},fp_m={hs['surface_hostile']['fp_masked']},fn_m={hs['surface_hostile']['fn_masked']}) "
            f"impl(auc={hs['implied_hostility']['roc_auc']},fp_m={hs['implied_hostility']['fp_masked']},fn_m={hs['implied_hostility']['fn_masked']}) "
            f"sarc(auc={hs['sarcasm']['roc_auc']},fp_m={hs['sarcasm']['fp_masked']},fn_m={hs['sarcasm']['fn_masked']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
