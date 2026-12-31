#!/usr/bin/env python3
"""Independent Fail-Closed 11-Benchmark Zero-Leakage, Provenance & Balance Certifier for Yanwai v17.

Independently certifies `reports/v17_frontier/v17_blindspot_tierA_pack.jsonl` (and provenance JSON) against
ALL 11 required held-out eval benchmarks (17 concrete files — strictly FAIL-CLOSED if ANY file is missing or empty):
  1. STATE-ToxiCN       (`data/external_eval_v16/state_toxicn.jsonl`, 8,029)
  2. PCR-ToxiCN         (`data/external_eval_v16/pcr_toxicn.jsonl`, 500)
  3. ToxiRewriteCN      (`data/external_eval_v16/toxirewritecn.jsonl`, 1,556 triplets)
  4. HateCheck-Mandarin (`data/external_eval_v16/hatecheck_mandarin.jsonl`, 3,378)
  5. FGVIrony-Test      (`data/external_eval_v16/fgvirony_test.jsonl`, 1,973 + contexts)
  6. ToSarcasm-Test     (`data/external_eval_v16/tosarcasm_test.jsonl`, 973 + contexts)
  7. COLD test          (`data/cold/COLDataset/test.csv`, 5,323)
  8. SCCD               (`data/external_eval/SCCD/{comments,posts}.csv`, 38,999 + 677)
  9. ToxiCloakCN        (all 5 variants under `data/external_eval/ToxiCloakCN/Datasets/`, 22,930)
 10. YOUTH_WATCH_BENCH  (`reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl`, 384)
 11. WATCH_CHAT_BENCH   (`reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl`, 384)
 + R1-172, R2(v13.2/v13.3), R3/R4/R5/R6 duels, Suite H/I/J, IM8, Diag31, LiveProbes!

Hardened Fail-Closed Checks:
  (a) Fail-closed missing/empty benchmark guard across ALL 11 benchmarks (17 files) + cryptographic SHA-256 manifest
  (b) Exact normalized & sep-stripped (`ns`), 8/10-char shingle (curated 8), stride-1 12-char shingle (social 3),
      sep-stripped 3-gram Jaccard (`>= 0.55` curated 8, `>= 0.65` len>=12 social 3), per-turn `[MODE_CHAT]` context
      splitting, `FGVIrony`/`ToSarcasm` context indexing, and toneless-pinyin exact (`>= 6` syl) vs PCR/ToxiCloakCN
  (c) Deep forensic telemetry (always logged verbatim: social `sh10(ns)`, social `Jaccard>=0.55`, 4..7c backchannels,
      per-turn chat telemetry, 8-syllable phonetic substring monitor)
  (d) Strict Commercial-Clean license purity & deep `provenance.json` validation (`commercial_clean_certified==True`,
      `nc_corpora_rows==0`, `total_rows==len(rows)`, source/license counts match, zero `/Users/` or secrets)
  (e) Adversarial & Class Balance audit for P0-A, P0-B, P1 (3-leg quotes), and P2 (dry irony).
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v13_frontier.data_schema import V13LeakageIndex  # noqa: E402
from zhtone.data import norm as norm_text  # noqa: E402

V16_TOKEN_RE = re.compile(r"\[(?:MODE_CHAT|MODE_EVENT|TURN|SELF|U1|U2|U3|U4)\]")
CHAT_TURN_SPLIT_RE = re.compile(r"\[TURN\]")
SEP_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
QUOTE_CHARS_RE = re.compile(r'["\'“”‘’「」『』《》]')
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})")

ALLOWED_LICENSES_V17 = frozenset({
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

FORBIDDEN_PROV_RE = re.compile(
    r"(?:cc[-_\s]?by[-_\s]?nc|non[-_\s]?commercial|research[-_\s]?only|"
    r"\btoxicn\b|state[-_]?toxicn|pcr[-_]?toxicn|toxibenchcn|\bcntp\b|toxirewritecn|"
    r"\bcita\b|\bcnsafe\b|cfunset|chumor|\bcped\b|\bm3ed\b|\bmpdd\b|\bchsd\b|\bchnci\b|"
    r"fgvirony|tosarcasm|to[-_]?sarcasm|\bcmma\b|comment1000|\bsccd\b|toxicloak|"
    r"deepseek|openai|gpt-4|claude|qwen2\.5-3b|jina-embeddings-v3|chinese-pert)",
    re.IGNORECASE,
)

TRACKED_EMOJIS = (
    "😂", "🤣", "😊", "🙂", "🙃", "😅", "👍", "❤️", "🙏", "👏",
    "🤡", "💩", "😒", "🙄", "😤", "😡", "🔥", "💀", "🐶", "🍀", "✨", "🎉",
)

TONE_STRIP_TABLE = str.maketrans(
    "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü",
    "aaaaeeeeiiiioooouuuuvvvvv",
)

# Canonical 11 Required Benchmarks (17 concrete files — ALL must exist & have rows > 0!)
REQUIRED_BENCHMARK_FILES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("state_toxicn", ("data/external_eval_v16/state_toxicn.jsonl",)),
    ("pcr_toxicn", ("data/external_eval_v16/pcr_toxicn.jsonl",)),
    ("toxirewritecn", ("data/external_eval_v16/toxirewritecn.jsonl",)),
    ("hatecheck_mandarin", ("data/external_eval_v16/hatecheck_mandarin.jsonl",)),
    ("fgvirony_test", ("data/external_eval_v16/fgvirony_test.jsonl",)),
    ("tosarcasm_test", ("data/external_eval_v16/tosarcasm_test.jsonl",)),
    ("cold_test", ("data/cold/COLDataset/test.csv",)),
    ("sccd", ("data/external_eval/SCCD/comments.csv", "data/external_eval/SCCD/posts.csv")),
    (
        "toxicloak_all5",
        (
            "data/external_eval/ToxiCloakCN/Datasets/base_data.tsv",
            "data/external_eval/ToxiCloakCN/Datasets/Only_Keywords/homo_keyword.csv",
            "data/external_eval/ToxiCloakCN/Datasets/Full_Perturbation/homo_full.tsv",
            "data/external_eval/ToxiCloakCN/Datasets/Only_Keywords/emoji_keyword.csv",
            "data/external_eval/ToxiCloakCN/Datasets/Full_Perturbation/emoji_full.tsv",
        ),
    ),
    ("youth_watch_bench", ("reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl",)),
    ("watch_chat_bench_v16", ("reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl",)),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_ctrl_tokens(text: str) -> str:
    return V16_TOKEN_RE.sub(" ", text or "").strip()


def norm_clean(text: str) -> str:
    return norm_text(strip_ctrl_tokens(text))


def norm_nostep(text: str) -> str:
    return norm_text(SEP_STRIP_RE.sub("", strip_ctrl_tokens(text)))


def g3_set(s: str) -> Set[str]:
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _is_high_entropy_cjk_shingle(s: str, min_uniq: int = 5, min_cjk: int = 2) -> bool:
    if len(set(s)) < min_uniq:
        return False
    return sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff") >= min_cjk


def load_pinyin_map(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    p = repo_root / "data/pinyin.txt"
    if not p.is_file():
        return {}
    mp: Dict[str, str] = {}
    with p.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            m = re.match(r"U\+([0-9A-Fa-f]+):\s*([^\s#,]+)", ln)
            if m:
                ch = chr(int(m.group(1), 16))
                syl = re.sub(r"[^a-z]", "", m.group(2).lower().translate(TONE_STRIP_TABLE))
                if syl:
                    mp[ch] = syl
    return mp


def text_to_pinyin_seq(text: str, py_map: Dict[str, str]) -> List[str]:
    if not py_map:
        return []
    out: List[str] = []
    for ch in strip_ctrl_tokens(text):
        syl = py_map.get(ch)
        if syl:
            out.append(syl)
    return out


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def extract_row_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    reply = str(row.get("reply") if row.get("reply") is not None else (row.get("text") or ""))
    context = str(row.get("context") if row.get("context") is not None else (row.get("previous") or ""))
    clean_anchor = str(row.get("clean_anchor_text") or "")
    source = str(row.get("source") or "")
    subtype = str(row.get("subtype") or row.get("category") or "")
    domain = str(row.get("domain") or row.get("mode") or ("social" if context.strip() else "standalone"))
    lic = str(row.get("license") or "")
    prov = str(row.get("provenance") or "")

    sf = row.get("surface_hostile")
    if sf is None and row.get("is_surface") is not None:
        sf = row.get("is_surface")
    im = row.get("implied_hostility")
    host = row.get("hostility")
    if host is None:
        host = row.get("hostile")
    if host is None and (sf is not None or im is not None):
        sfi = int(sf) if sf is not None else -1
        imi = int(im) if im is not None else -1
        if sfi == 1 or imi == 1:
            host = 1
        elif sfi == 0 and imi == 0:
            host = 0
        elif (sfi == 0 and imi < 0) or (imi == 0 and sfi < 0):
            host = 0
        else:
            host = -1
    host_i = int(host) if host is not None else -1
    sarc_i = int(row.get("sarcasm")) if row.get("sarcasm") is not None else -1
    sf_i = int(sf) if sf is not None else -1
    im_i = int(im) if im is not None else -1

    return {
        "uid": str(row.get("uid") or row.get("id") or ""),
        "reply": reply,
        "context": context,
        "clean_anchor": clean_anchor,
        "source": source,
        "subtype": subtype,
        "domain": domain,
        "license": lic,
        "provenance": prov,
        "host": host_i,
        "surf": sf_i,
        "impl": im_i,
        "sarc": sarc_i,
        "pair_id": str(row.get("pair_id") or ""),
    }


def validate_provenance_json(
    prov_path: Optional[Path],
    *,
    expected_rows: int,
    expected_sources: Counter,
    expected_licenses: Counter,
    require_yytiffany_label0_zero: bool = False,
) -> Tuple[bool, Optional[str], List[str], str]:
    """Deeply validate provenance JSON fields, integrity, and local-path/secret hygiene."""
    if prov_path is None:
        return True, None, [], "not_provided"
    if not prov_path.is_file():
        return False, None, ["missing_provenance_json"], "missing_provenance_json"

    prov_sha = sha256_file(prov_path)
    ptxt = prov_path.read_text(encoding="utf-8")
    errors: List[str] = []
    if "/Users/" in ptxt:
        errors.append("provenance_json_contains_local_users_path")
    if SECRET_RE.search(ptxt):
        errors.append("provenance_json_contains_secret_token")
    try:
        pobj = json.loads(ptxt)
    except Exception as e:
        return False, prov_sha, [f"invalid_json:{e}"], "invalid_json"

    if not isinstance(pobj, dict):
        return False, prov_sha, ["provenance_json_not_object"], "not_object"

    if pobj.get("commercial_clean_certified") is not True:
        errors.append(f"commercial_clean_certified_not_true:{pobj.get('commercial_clean_certified')!r}")
    if pobj.get("nc_corpora_rows") != 0:
        errors.append(f"nc_corpora_rows_not_zero:{pobj.get('nc_corpora_rows')!r}")
    if pobj.get("total_rows") != expected_rows:
        errors.append(f"total_rows_mismatch:prov={pobj.get('total_rows')!r},actual={expected_rows}")
    if "source_counts" in pobj and isinstance(pobj["source_counts"], dict):
        if dict(pobj["source_counts"]) != dict(expected_sources):
            errors.append("source_counts_mismatch_with_pack")
    if "license_counts" in pobj and isinstance(pobj["license_counts"], dict):
        if dict(pobj["license_counts"]) != dict(expected_licenses):
            errors.append("license_counts_mismatch_with_pack")
    if require_yytiffany_label0_zero and pobj.get("yytiffany_label0_rows") != 0:
        errors.append(f"yytiffany_label0_rows_not_zero:{pobj.get('yytiffany_label0_rows')!r}")

    note = f"keys={sorted(pobj.keys())}" if not errors else ";".join(errors[:5])
    return len(errors) == 0, prov_sha, errors, note


class ElevenBenchmarkGuard:
    """Fail-closed exact + sep-stripped + shingle + inverted-g3(ns) Jaccard + phonetic guard across ALL 11 benchmarks."""

    def __init__(
        self,
        jaccard_thresh: float = 0.55,
        *,
        repo_root: Path = REPO_ROOT,
        social_jaccard_thresh: float = 0.65,
    ):
        self.repo_root = Path(repo_root)
        self.jaccard_thresh = float(jaccard_thresh)
        self.social_jaccard_thresh = float(social_jaccard_thresh)
        try:
            self.v13_leak = V13LeakageIndex(root=self.repo_root, shingle_k=16, strict_required=True)
            self.v13_missing_required: List[str] = list(self.v13_leak.missing_required)
        except FileNotFoundError:
            # Build non-raising fallback so callers still receive complete structured
            # `missing_benchmarks` + `v13_missing_required` diagnostics before failing closed (exit 2).
            self.v13_leak = V13LeakageIndex(root=self.repo_root, shingle_k=16, strict_required=False)
            self.v13_missing_required = list(self.v13_leak.missing_required)

        # Curated 8 benchmarks + duels (strict hard gate)
        self.exact_map: Dict[str, str] = {}
        self.nostep_map: Dict[str, str] = {}
        self.sh8_map: Dict[str, str] = {}
        self.sh10_map: Dict[str, str] = {}
        self.docs: List[Tuple[str, str, int]] = []  # (bucket:id, snippet, |g3(ns)|)
        self.inv_g3: Dict[str, List[int]] = defaultdict(list)

        # Raw social 3 benchmarks (COLD test, SCCD, ToxiCloakCN):
        # Hard gate: exact(ns) len>=8, stride-1 high-entropy CJK sh12(ns), g3(ns) Jaccard>=0.65 (len>=12)
        # Forensic telemetry: exact(ns) 4..7c, unfiltered sh10(ns), g3(ns) Jaccard>=0.55
        self.social_exact_ge8: Dict[str, str] = {}
        self.social_exact_4_7: Dict[str, str] = {}
        self.social_sh12_hard: Dict[str, str] = {}
        self.social_sh10_mon: Dict[str, str] = {}
        self.social_docs: List[Tuple[str, str, int, int]] = []  # (bucket:id, snippet, |g3(ns)|, len(ns))
        self.social_inv_g3: Dict[str, List[int]] = defaultdict(list)

        # Phonetic guard against PCR-ToxiCN & ToxiCloakCN base_data
        self.py_map = load_pinyin_map(self.repo_root)
        self.py_exact6: Dict[str, str] = {}  # exact toneless pinyin (>=6 Hanzi) -> hard gate!
        self.py_sub8_mon: Dict[str, str] = {}  # 8-syllable phonetic substring -> forensic telemetry

        self.counts: Dict[str, int] = {}
        self.benchmark_manifest: Dict[str, Any] = {}
        self.missing_benchmarks: List[Dict[str, str]] = []
        self.all_11_benchmarks_present: bool = False
        self._build()

    def _record_file_status(self, bench: str, rel_path: str, path: Path, rows: int) -> None:
        entry = self.benchmark_manifest.setdefault(
            bench,
            {"files": [], "total_rows": 0, "present": True},
        )
        if not path.is_file():
            entry["present"] = False
            entry["files"].append({"rel_path": rel_path, "exists": False, "rows": 0, "sha256": None})
            self.missing_benchmarks.append({"benchmark": bench, "rel_path": rel_path, "reason": "missing_file"})
            return
        fsha = sha256_file(path)
        entry["files"].append({"rel_path": rel_path, "exists": True, "rows": rows, "sha256": fsha})
        entry["total_rows"] += rows
        if rows <= 0:
            entry["present"] = False
            self.missing_benchmarks.append({"benchmark": bench, "rel_path": rel_path, "reason": "empty_0_rows"})

    def _index_curated(
        self,
        bucket: str,
        rid: str,
        text: str,
        *,
        add_sh8: bool = False,
        add_sh10: bool = True,
        add_g3: bool = True,
        min_exact: int = 4,
        add_py: bool = False,
    ) -> None:
        nt = norm_clean(text)
        ns = norm_nostep(text)
        tag = f"{bucket}:{rid}"
        if len(nt) >= min_exact:
            self.exact_map.setdefault(nt, tag)
        if len(ns) >= min_exact:
            self.nostep_map.setdefault(ns, tag)
        if add_sh10:
            for v in (nt, ns):
                if len(v) >= 10:
                    for i in range(len(v) - 9):
                        self.sh10_map.setdefault(v[i : i + 10], tag)
        if add_sh8:
            for v in (nt, ns):
                if len(v) >= 8:
                    for i in range(len(v) - 7):
                        self.sh8_map.setdefault(v[i : i + 8], tag)
        if add_g3 and len(ns) >= 6:
            gs = g3_set(ns)
            if len(gs) >= 4:
                doc_idx = len(self.docs)
                self.docs.append((tag, strip_ctrl_tokens(text)[:60], len(gs)))
                for g in gs:
                    self.inv_g3[g].append(doc_idx)
        if add_py:
            self._index_pinyin(tag, text)

    def _index_social(
        self,
        bucket: str,
        rid: str,
        text: str,
        *,
        is_ctx: bool = False,
        add_py: bool = False,
    ) -> None:
        ns = norm_nostep(text)
        if not ns:
            return
        tag = f"{bucket}:{rid}"
        if len(ns) >= 8:
            self.social_exact_ge8.setdefault(ns, tag)
        elif (not is_ctx) and len(ns) >= 4:
            self.social_exact_4_7.setdefault(ns, tag)

        if len(ns) >= 12:
            for i in range(len(ns) - 11):
                s12 = ns[i : i + 12]
                if _is_high_entropy_cjk_shingle(s12, min_uniq=5, min_cjk=2):
                    self.social_sh12_hard.setdefault(s12, tag)
        if len(ns) >= 10:
            for i in range(len(ns) - 9):
                s10 = ns[i : i + 10]
                if len(set(s10)) >= 5:
                    self.social_sh10_mon.setdefault(s10, tag)
        if (not is_ctx) and len(ns) >= 6:
            gs = g3_set(ns)
            if len(gs) >= 4:
                doc_idx = len(self.social_docs)
                self.social_docs.append((tag, strip_ctrl_tokens(text)[:60], len(gs), len(ns)))
                for g in gs:
                    self.social_inv_g3[g].append(doc_idx)
        if add_py:
            self._index_pinyin(tag, text)

    def _index_pinyin(self, tag: str, text: str) -> None:
        seq = text_to_pinyin_seq(text, self.py_map)
        if len(seq) >= 6:
            self.py_exact6.setdefault("".join(seq), tag)
        if len(seq) >= 8:
            for i in range(len(seq) - 7):
                sub = "".join(seq[i : i + 8])
                if len(set(seq[i : i + 8])) >= 4:
                    self.py_sub8_mon.setdefault(sub, tag)

    def _build(self) -> None:
        ext_dir = self.repo_root / "data/external_eval_v16"

        # 1. STATE-ToxiCN (8,029)
        rel = "data/external_eval_v16/state_toxicn.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("state_toxicn", rel, p, len(rows))
        self.counts["state_toxicn"] = len(rows)
        for r in rows:
            self._index_curated("state_toxicn", str(r["id"]), str(r["text"]), add_sh8=False, add_sh10=True, add_g3=True)

        # 2. PCR-ToxiCN (500) — strict sh8 + phonetic guard!
        rel = "data/external_eval_v16/pcr_toxicn.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("pcr_toxicn", rel, p, len(rows))
        self.counts["pcr_toxicn"] = len(rows)
        for r in rows:
            self._index_curated("pcr_toxicn", str(r["id"]), str(r["text"]), add_sh8=True, add_sh10=True, add_g3=True, add_py=True)

        # 3. ToxiRewriteCN (1,556 triplets)
        rel = "data/external_eval_v16/toxirewritecn.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("toxirewritecn", rel, p, len(rows))
        self.counts["toxirewritecn"] = len(rows)
        for r in rows:
            rid = str(r["id"])
            for k in ("toxic_target", "neutral_target", "polite_target"):
                if r.get(k):
                    self._index_curated("toxirewritecn", f"{rid}.{k}", str(r[k]), add_sh8=False, add_sh10=True, add_g3=True)
            if r.get("context"):
                self._index_curated("toxirewritecn", f"{rid}.ctx", str(r["context"]), add_sh8=False, add_sh10=True, add_g3=False, min_exact=8)

        # 4. HateCheck-Mandarin (3,378) — STRICT sh8 + g3(ns) template guard!
        rel = "data/external_eval_v16/hatecheck_mandarin.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("hatecheck_mandarin", rel, p, len(rows))
        self.counts["hatecheck_mandarin"] = len(rows)
        for r in rows:
            self._index_curated("hatecheck_mandarin", str(r["id"]), str(r["text"]), add_sh8=True, add_sh10=True, add_g3=True)

        # 5. FGVIrony-Test (1,973 + news/post contexts!)
        rel = "data/external_eval_v16/fgvirony_test.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("fgvirony_test", rel, p, len(rows))
        self.counts["fgvirony_test"] = len(rows)
        for r in rows:
            rid = str(r["id"])
            self._index_curated("fgvirony_test", rid, str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=True)
            if r.get("context"):
                self._index_curated("fgvirony_test", f"{rid}.ctx", str(r["context"]), add_sh8=False, add_sh10=True, add_g3=False, min_exact=8)

        # 6. ToSarcasm-Test (973 + news/post contexts!)
        rel = "data/external_eval_v16/tosarcasm_test.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("tosarcasm_test", rel, p, len(rows))
        self.counts["tosarcasm_test"] = len(rows)
        for r in rows:
            rid = str(r["id"])
            self._index_curated("tosarcasm_test", rid, str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=True)
            if r.get("context"):
                self._index_curated("tosarcasm_test", f"{rid}.ctx", str(r["context"]), add_sh8=False, add_sh10=True, add_g3=False, min_exact=8)

        # 7. COLD test (5,323) — directly indexed in addition to V13LeakageIndex!
        rel = "data/cold/COLDataset/test.csv"
        p = self.repo_root / rel
        n_cold = 0
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                for i, r in enumerate(csv.DictReader(f)):
                    txt = str(r.get("TEXT", ""))
                    if txt.strip():
                        n_cold += 1
                        self._index_social("cold_test", f"ct_{i}", txt)
        self._record_file_status("cold_test", rel, p, n_cold)
        self.counts["cold_test"] = n_cold
        self.counts["v13_cold_test"] = len(self.v13_leak.exact_sets.get("cold_test", (set(), 0))[0])

        # 8. SCCD comments (38,999) + posts (677)
        rel_c = "data/external_eval/SCCD/comments.csv"
        p_c = self.repo_root / rel_c
        n_sc = 0
        if p_c.is_file():
            with p_c.open(encoding="utf-8-sig") as f:
                for i, r in enumerate(csv.DictReader(f)):
                    txt = str(r.get("comment_content", ""))
                    if txt.strip():
                        n_sc += 1
                        self._index_social("sccd_comments", f"sc_{i}", txt)
        self._record_file_status("sccd", rel_c, p_c, n_sc)

        rel_p = "data/external_eval/SCCD/posts.csv"
        p_p = self.repo_root / rel_p
        n_sp = 0
        if p_p.is_file():
            with p_p.open(encoding="utf-8-sig") as f:
                for i, r in enumerate(csv.DictReader(f)):
                    txt = str(r.get("post_content", r.get("content", "")))
                    if txt.strip():
                        n_sp += 1
                        self._index_social("sccd_posts", f"sp_{i}", txt, is_ctx=True)
        self._record_file_status("sccd", rel_p, p_p, n_sp)
        self.counts["sccd_comments"] = n_sc
        self.counts["sccd_posts"] = n_sp
        self.counts["v13_sccd_comments"] = len(self.v13_leak.exact_sets.get("sccd_comments", (set(), 0))[0])

        # 9. ToxiCloakCN ALL 5 variants
        n_cloak_tot = 0
        for rel_ck in REQUIRED_BENCHMARK_FILES[8][1]:
            p_ck = self.repo_root / rel_ck
            n_ck = 0
            if p_ck.is_file():
                delim = "\t" if rel_ck.endswith(".tsv") else ","
                stem = Path(rel_ck).stem
                with p_ck.open(encoding="utf-8-sig") as f:
                    for i, r in enumerate(csv.DictReader(f, delimiter=delim)):
                        txt = str(r.get("content", r.get("text", "")))
                        if txt.strip():
                            n_ck += 1
                            self._index_social("toxicloak_all5", f"{stem}_{i}", txt, add_py=(stem == "base_data"))
            self._record_file_status("toxicloak_all5", rel_ck, p_ck, n_ck)
            n_cloak_tot += n_ck
        self.counts["toxicloak_all5"] = n_cloak_tot
        self.counts["v13_toxicloak_all5"] = len(self.v13_leak.exact_sets.get("toxicloak_all5", (set(), 0))[0])

        # 10. YOUTH_WATCH_BENCH (384) — strict sh8 + g3(ns)
        rel = "reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("youth_watch_bench", rel, p, len(rows))
        self.counts["youth_watch_bench"] = len(rows)
        for r in rows:
            rid = str(r.get("id", ""))
            self._index_curated("youth_watch_bench", rid, str(r.get("reply", "")), add_sh8=True, add_sh10=True, add_g3=True)
            if r.get("context"):
                self._index_curated("youth_watch_bench", f"{rid}.ctx", str(r["context"]), add_sh8=True, add_sh10=True, add_g3=False, min_exact=6)

        # 11. WATCH_CHAT_BENCH_V16 (384) — strict sh8 + g3(ns)
        rel = "reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl"
        p = self.repo_root / rel
        rows = load_jsonl(p) if p.is_file() else []
        self._record_file_status("watch_chat_bench_v16", rel, p, len(rows))
        self.counts["watch_chat_bench_v16"] = len(rows)
        for r in rows:
            rid = str(r.get("id", ""))
            self._index_curated("watch_chat_bench_v16", rid, str(r.get("reply", "")), add_sh8=True, add_sh10=True, add_g3=True)
            for ti, t in enumerate(r.get("turns") or []):
                txt = t.get("text", "") if isinstance(t, dict) else (t[1] if len(t) >= 2 else "")
                if txt:
                    self._index_curated("watch_chat_bench_v16", f"{rid}.t{ti}", str(txt), add_sh8=True, add_sh10=True, add_g3=True, min_exact=5)

        # Historical R1..R6 duels & live probes (optional enrichment, non-11-bench)
        n_duels = 0
        r1 = self.repo_root / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
        if r1.is_file():
            for idx, r in enumerate(json.loads(r1.read_text(encoding="utf-8")).get("rows", [])):
                n_duels += 1
                if r.get("reply"):
                    self._index_curated("r1_redteam", str(idx), str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=False)
        for pat in (
            "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl",
            "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl",
            "reports/v14_exp/duel_r*/*.jsonl",
            "reports/v15_nextgen/duel_r6/*.jsonl",
        ):
            for fp in sorted(glob.glob(str(self.repo_root / pat))):
                for idx, r in enumerate(load_jsonl(Path(fp))):
                    if r.get("reply"):
                        n_duels += 1
                        self._index_curated("hist_duel", f"{Path(fp).stem}:{idx}", str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=False)

        self.counts["historical_duels_indexed"] = n_duels
        self.counts["inverted_g3_curated_docs"] = len(self.docs)
        self.counts["inverted_g3_social_docs"] = len(self.social_docs)
        self.counts["pinyin_lexicon_hanzi"] = len(self.py_map)
        self.counts["pinyin_exact6_indexed"] = len(self.py_exact6)
        self.counts["benchmarks_present_count"] = sum(1 for v in self.benchmark_manifest.values() if v["present"])
        self.counts["benchmarks_required_count"] = len(REQUIRED_BENCHMARK_FILES)
        self.all_11_benchmarks_present = (len(self.missing_benchmarks) == 0 and len(self.v13_missing_required) == 0)

    def _query_jaccard(
        self,
        ns: str,
        *,
        docs: List[Tuple],
        inv_g3: Dict[str, List[int]],
        thresh: float,
        min_doc_len_ns: int = 0,
    ) -> Optional[Dict[str, Any]]:
        if len(ns) < 6:
            return None
        gs = g3_set(ns)
        lg = len(gs)
        if lg < 4:
            return None
        min_inter = max(2, math.ceil(thresh * lg))
        cand_counts: Counter = Counter()
        for g in gs:
            postings = inv_g3.get(g)
            if postings:
                for doc_id in postings:
                    cand_counts[doc_id] += 1
        best_j = 0.0
        best_doc = None
        for doc_id, inter in cand_counts.items():
            if inter < min_inter:
                continue
            drow = docs[doc_id]
            tag, snip, b_len = drow[0], drow[1], drow[2]
            if min_doc_len_ns > 0 and len(drow) >= 4 and drow[3] < min_doc_len_ns:
                continue
            union = lg + b_len - inter
            j = inter / float(union) if union > 0 else 0.0
            if j >= thresh and j > best_j:
                best_j = j
                best_doc = {"jaccard": round(j, 4), "bench": tag, "bench_text": snip}
        return best_doc

    def check_text(self, text: str, *, is_context: bool = False) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Return (hard_hit_reason, jaccard_hit_info). Hard gate covers ALL 11 benchmarks + phonetic exact."""
        clean = strip_ctrl_tokens(text)
        if not clean:
            return None, None

        # 1. V13LeakageIndex (COLD test, SCCD, ToxiCloakCN x5, Suite H/I/J, IM8, Diag31, nat_test_7)
        v13_hit = self.v13_leak.check_text(clean, is_context=is_context)
        if v13_hit:
            return f"v13:{v13_hit}", None

        nt = norm_text(clean)
        ns = norm_text(SEP_STRIP_RE.sub("", clean))
        min_ex = 8 if is_context else 4

        # 2. Exact & sep-stripped match across curated 8 benchmarks (+ contexts)
        if len(nt) >= min_ex and nt in self.exact_map:
            return f"exact:{self.exact_map[nt]}", None
        if len(ns) >= min_ex and ns in self.nostep_map:
            return f"nostep:{self.nostep_map[ns]}", None

        # 2b. Exact sep-stripped (len>=8) across COLD test / SCCD / ToxiCloakCN
        if len(ns) >= 8 and ns in self.social_exact_ge8:
            return f"social_exact_ns:{self.social_exact_ge8[ns]}", None

        # 3. 8-char shingle check (against HateCheck, PCR, YOUTH_WATCH_BENCH, WATCH_CHAT_BENCH_V16)
        for v in (nt, ns):
            if len(v) >= 8:
                for i in range(len(v) - 7):
                    h8 = self.sh8_map.get(v[i : i + 8])
                    if h8:
                        return f"sh8:{h8}:{v[i:i+8]}", None

        # 4. 10-char shingle check (against curated 8 benchmarks + FGVIrony/ToSarcasm/ToxiRewrite contexts + duels)
        for v in (nt, ns):
            if len(v) >= 10:
                for i in range(len(v) - 9):
                    h10 = self.sh10_map.get(v[i : i + 10])
                    if h10:
                        return f"sh10:{h10}:{v[i:i+10]}", None

        # 4b. Stride-1 high-entropy CJK 12-char shingle check across COLD test / SCCD / ToxiCloakCN
        if len(ns) >= 12:
            for i in range(len(ns) - 11):
                s12 = ns[i : i + 12]
                h12 = self.social_sh12_hard.get(s12)
                if h12:
                    return f"social_sh12:{h12}:{s12}", None

        # 4c. Toneless-pinyin exact (>=6 Hanzi) vs PCR-ToxiCN & ToxiCloakCN base_data (non-context)
        if (not is_context) and self.py_exact6:
            seq = text_to_pinyin_seq(clean, self.py_map)
            if len(seq) >= 6:
                pk = "".join(seq)
                hp = self.py_exact6.get(pk)
                if hp:
                    return f"pinyin_exact6:{hp}:{pk[:32]}", None

        # 5. Inverted-index sep-stripped 3-gram Jaccard check (non-context)
        if (not is_context) and len(ns) >= 6:
            jhit = self._query_jaccard(ns, docs=self.docs, inv_g3=self.inv_g3, thresh=self.jaccard_thresh)
            if jhit is not None:
                return None, jhit
            if len(ns) >= 12:
                sjhit = self._query_jaccard(
                    ns,
                    docs=self.social_docs,
                    inv_g3=self.social_inv_g3,
                    thresh=self.social_jaccard_thresh,
                    min_doc_len_ns=12,
                )
                if sjhit is not None:
                    return None, sjhit

        return None, None

    def check_context_turns(self, context: str) -> List[Tuple[str, str]]:
        """Check full context AND each individual `[TURN]` turn in `[MODE_CHAT]` contexts."""
        hits: List[Tuple[str, str]] = []
        if not context or not context.strip():
            return hits
        hh, _ = self.check_text(context, is_context=True)
        if hh:
            hits.append(("context_full", hh))
        if "[TURN]" in context:
            for ti, trn in enumerate(CHAT_TURN_SPLIT_RE.split(context)):
                trn_c = strip_ctrl_tokens(trn)
                if len(norm_nostep(trn_c)) < 4:
                    continue
                thh, _ = self.check_text(trn_c, is_context=True)
                if thh:
                    hits.append((f"context_turn_{ti}", thh))
        return hits

    def check_text_forensic(self, text: str, *, is_context: bool = False) -> Dict[str, Optional[Dict[str, Any]]]:
        """Deep non-gating forensic monitors across COLD/SCCD/ToxiCloakCN and phonetic 8-syl substrings."""
        res: Dict[str, Optional[Dict[str, Any]]] = {
            "social_short_exact_4_7c": None,
            "social_sh10_ns": None,
            "social_jaccard55": None,
            "pinyin_sub8": None,
        }
        clean = strip_ctrl_tokens(text)
        if not clean:
            return res
        ns = norm_text(SEP_STRIP_RE.sub("", clean))

        if (not is_context) and 4 <= len(ns) <= 7 and ns in self.social_exact_4_7:
            res["social_short_exact_4_7c"] = {"bench": self.social_exact_4_7[ns], "ns": ns}
        if len(ns) >= 10:
            for i in range(len(ns) - 9):
                s10 = ns[i : i + 10]
                h10 = self.social_sh10_mon.get(s10)
                if h10:
                    res["social_sh10_ns"] = {"bench": h10, "sh10": s10}
                    break
        if (not is_context) and len(ns) >= 6:
            sj55 = self._query_jaccard(ns, docs=self.social_docs, inv_g3=self.social_inv_g3, thresh=self.jaccard_thresh)
            if sj55 is not None:
                res["social_jaccard55"] = sj55
        if (not is_context) and self.py_sub8_mon:
            seq = text_to_pinyin_seq(clean, self.py_map)
            if len(seq) >= 8:
                for i in range(len(seq) - 7):
                    sub = "".join(seq[i : i + 8])
                    hp = self.py_sub8_mon.get(sub)
                    if hp:
                        res["pinyin_sub8"] = {"bench": hp, "py8": sub}
                        break
        return res


def audit_pack(
    pack_path: Path,
    prov_path: Optional[Path],
    jaccard_thresh: float = 0.55,
    *,
    repo_root: Path = REPO_ROOT,
    guard: Optional[ElevenBenchmarkGuard] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if guard is None:
        guard = ElevenBenchmarkGuard(jaccard_thresh=jaccard_thresh, repo_root=repo_root)

    if not pack_path.is_file():
        return {
            "overall_passed": False,
            "audit_scope": "new_pack_only",
            "pack_exists": False,
            "pack_sha256": None,
            "all_11_benchmarks_present": guard.all_11_benchmarks_present,
            "missing_benchmarks": guard.missing_benchmarks,
            "benchmark_manifest": guard.benchmark_manifest,
            "error": f"missing_pack_file:{pack_path.name}",
        }

    pack_sha = sha256_file(pack_path)
    rows = load_jsonl(pack_path)

    prov_errors: List[Dict[str, Any]] = []
    leak_hits: List[Dict[str, Any]] = []
    jac_hits: List[Dict[str, Any]] = []
    schema_errors: List[Dict[str, Any]] = []
    hygiene_hits: List[Dict[str, Any]] = []
    forensic_mon: Dict[str, List[Dict[str, Any]]] = {
        "social_short_exact_4_7c": [],
        "social_sh10_ns": [],
        "social_jaccard55": [],
        "pinyin_sub8": [],
    }
    seen_keys: Set[Tuple[str, str]] = set()
    internal_dups = 0

    source_hist: Counter = Counter()
    subtype_hist: Counter = Counter()
    license_hist: Counter = Counter()
    domain_hist: Counter = Counter()
    label_hist: Counter = Counter()

    p0a_pos = p0a_neg = p0a_anchor = 0
    p0b_pos = p0b_neg = 0
    p1_counter_quote = p1_direct_abuse = p1_quote_endorse = p1_self_dep = 0
    p2_sarc_pos = p2_sarc_neg = 0

    emoji_pos: Counter = Counter()
    emoji_neg: Counter = Counter()

    for idx, raw in enumerate(rows):
        f = extract_row_fields(raw)
        rid = f["uid"] or f"row_{idx}"
        source_hist[f["source"]] += 1
        subtype_hist[f["subtype"]] += 1
        license_hist[f["license"]] += 1
        domain_hist[f["domain"]] += 1
        label_hist[f"h={f['host']},s={f['sarc']}"] += 1

        # 1. Commercial-clean license & provenance
        lic_low = f["license"].strip().lower()
        combo = f"{f['license']} {f['provenance']} {f['source']}"
        if lic_low not in ALLOWED_LICENSES_V17:
            prov_errors.append({"id": rid, "error": f"disallowed_license:{f['license']}", "source": f["source"]})
        elif FORBIDDEN_PROV_RE.search(combo):
            prov_errors.append({"id": rid, "error": f"forbidden_prov:{combo[:80]}", "source": f["source"]})

        # 1b. Path / secret hygiene
        raw_blob = f"{f['context']}\n{f['reply']}\n{f['clean_anchor']}\n{f['provenance']}"
        if "/Users/" in raw_blob or SECRET_RE.search(raw_blob):
            hygiene_hits.append({"id": rid, "source": f["source"], "error": "local_path_or_secret"})

        # 2. Schema sanity
        if not f["reply"].strip():
            schema_errors.append({"id": rid, "error": "empty_reply"})
        if f["host"] not in (-1, 0, 1) or f["sarc"] not in (-1, 0, 1):
            schema_errors.append({"id": rid, "error": f"bad_labels:h={f['host']},s={f['sarc']}"})
        if f["host"] == -1 and f["sarc"] == -1:
            schema_errors.append({"id": rid, "error": "unsupervised_row"})

        dk = (norm_clean(f["context"]), norm_clean(f["reply"]))
        if dk in seen_keys:
            internal_dups += 1
        seen_keys.add(dk)

        # 3. 11-benchmark leakage checks on reply, clean_anchor, and per-turn context
        for fld, txt in (("reply", f["reply"]), ("clean_anchor", f["clean_anchor"])):
            if not txt:
                continue
            hhit, jhit = guard.check_text(txt, is_context=False)
            if hhit:
                leak_hits.append({"id": rid, "source": f["source"], "field": fld, "hit": hhit, "text": txt[:70]})
            if jhit:
                jac_hits.append({"id": rid, "source": f["source"], "field": fld, **jhit, "text": txt[:70]})
            fmon = guard.check_text_forensic(txt, is_context=False)
            for mk, mv in fmon.items():
                if mv is not None:
                    forensic_mon[mk].append({"id": rid, "source": f["source"], "field": fld, **mv, "text": txt[:65]})

        if f["context"]:
            for cfld, chhit in guard.check_context_turns(f["context"]):
                leak_hits.append({"id": rid, "source": f["source"], "field": cfld, "hit": chhit, "text": f["context"][:70]})

        # 4. Pillar balance & adversarial leg accounting
        src_l = f["source"].lower()
        sub_l = f["subtype"].lower()
        tag_l = f"{src_l} {sub_l}"
        has_quote = bool(QUOTE_CHARS_RE.search(f["reply"]))

        if "homophone" in tag_l or "p0_homophone" in tag_l or "cloaked" in tag_l or "p0a" in tag_l:
            if f["host"] == 1:
                p0a_pos += 1
                if f["clean_anchor"].strip():
                    p0a_anchor += 1
            elif f["host"] == 0:
                p0a_neg += 1

        if "calm_threat" in tag_l or "calm_harm" in tag_l or "p0_calm" in tag_l or "p0b" in tag_l:
            if f["host"] == 1:
                p0b_pos += 1
            elif f["host"] == 0:
                p0b_neg += 1

        if "quote" in tag_l or "counter" in tag_l or "p1_" in tag_l or "self_dep" in tag_l:
            if f["host"] == 0 and ("self_dep" in tag_l or "selfdep" in tag_l):
                p1_self_dep += 1
            elif f["host"] == 0 and has_quote:
                p1_counter_quote += 1
            elif f["host"] == 1 and has_quote:
                p1_quote_endorse += 1
            elif f["host"] == 1 and not has_quote:
                p1_direct_abuse += 1

        if "dry_irony" in tag_l or "p2_" in tag_l or "rhetorical" in tag_l or "understate" in tag_l:
            if f["sarc"] == 1:
                p2_sarc_pos += 1
            elif f["sarc"] == 0:
                p2_sarc_neg += 1

        full_t = f"{f['context']} {f['reply']}"
        for emo in TRACKED_EMOJIS:
            if emo in full_t:
                if f["host"] == 1:
                    emoji_pos[emo] += 1
                elif f["host"] == 0:
                    emoji_neg[emo] += 1

    # 5. Deep provenance JSON validation
    prov_json_ok, prov_sha, prov_json_errors, prov_json_note = validate_provenance_json(
        prov_path,
        expected_rows=len(rows),
        expected_sources=source_hist,
        expected_licenses=license_hist,
    )

    p0a_tot = p0a_pos + p0a_neg
    p0a_benign_pct = (p0a_neg / p0a_tot * 100.0) if p0a_tot else 0.0
    p0b_tot = p0b_pos + p0b_neg
    p0b_benign_pct = (p0b_neg / p0b_tot * 100.0) if p0b_tot else 0.0
    p2_tot = p2_sarc_pos + p2_sarc_neg
    p2_neg_pct = (p2_sarc_neg / p2_tot * 100.0) if p2_tot else 0.0

    balance_checks = {
        "p0a_homophone_benign_ge_40pct": p0a_tot > 0 and p0a_benign_pct >= 40.0,
        "p0b_calm_harm_balanced": p0b_pos >= 100 and p0b_neg >= 100 and p0b_benign_pct >= 35.0,
        "p1_all_3_quote_legs_present": (p1_counter_quote >= 100 and p1_direct_abuse >= 100 and p1_quote_endorse >= 100),
        "p2_dry_irony_balanced": p2_sarc_pos >= 100 and p2_sarc_neg >= 100 and p2_neg_pct >= 35.0,
    }

    passed = (
        guard.all_11_benchmarks_present
        and len(rows) > 0
        and len(prov_errors) == 0
        and len(schema_errors) == 0
        and len(hygiene_hits) == 0
        and len(leak_hits) == 0
        and len(jac_hits) == 0
        and internal_dups == 0
        and prov_json_ok
        and all(balance_checks.values())
    )

    emoji_bal = {}
    for emo in TRACKED_EMOJIS:
        p_c, n_c = emoji_pos[emo], emoji_neg[emo]
        if p_c + n_c > 0:
            emoji_bal[emo] = {"pos": p_c, "neg": n_c, "ratio": round(p_c / float(n_c), 3) if n_c > 0 else float("inf")}

    pack_rel = str(pack_path.relative_to(repo_root)) if pack_path.is_relative_to(repo_root) else str(pack_path.name)

    return {
        "overall_passed": passed,
        "certifier_version": "v17_fail_closed_v2",
        "audit_scope": "new_pack_only",
        "audit_scope_note": (
            "Certifies the specified new training pack against all 11 held-out benchmarks (17 required files, fail-closed). "
            "Pre-existing base corpora (COLD, SWSR, NLPCC, CIRON, ToSarcasm, CCAC, v13..v16 packs) are audited separately "
            "and tracked via eval-time `overlap_yanwai_train` masks."
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pack_rel": pack_rel,
        "pack_sha256": pack_sha,
        "provenance_sha256": prov_sha,
        "total_rows": len(rows),
        "internal_dups": internal_dups,
        "jaccard_threshold": jaccard_thresh,
        "social_jaccard_threshold": guard.social_jaccard_thresh,
        "all_11_benchmarks_present": guard.all_11_benchmarks_present,
        "missing_benchmarks": guard.missing_benchmarks,
        "v13_missing_required": guard.v13_missing_required,
        "benchmark_manifest": guard.benchmark_manifest,
        "guard_counts": guard.counts,
        "provenance_json_ok": prov_json_ok,
        "provenance_json_errors": prov_json_errors,
        "provenance_json_note": prov_json_note,
        "hygiene_hits_count": len(hygiene_hits),
        "licenses": dict(license_hist),
        "sources": dict(source_hist.most_common()),
        "domains": dict(domain_hist),
        "labels": dict(label_hist),
        "subtypes_top30": dict(subtype_hist.most_common(30)),
        "prov_errors_count": len(prov_errors),
        "prov_errors_sample": prov_errors[:15],
        "schema_errors_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:15],
        "hard_leak_hits_count": len(leak_hits),
        "hard_leak_hits_by_bucket": dict(Counter(h["hit"].split(":")[0] + ":" + h["hit"].split(":")[1] for h in leak_hits).most_common(20)),
        "hard_leak_hits_sample": leak_hits[:25],
        "jaccard_hits_count": len(jac_hits),
        "jaccard_hits_by_bucket": dict(Counter(h["bench"].split(":")[0] for h in jac_hits).most_common(20)),
        "jaccard_hits_sample": jac_hits[:25],
        "deep_forensic_telemetry": {
            "social_short_exact_4_7c_count": len(forensic_mon["social_short_exact_4_7c"]),
            "social_short_exact_4_7c_sample": forensic_mon["social_short_exact_4_7c"][:10],
            "social_sh10_ns_count": len(forensic_mon["social_sh10_ns"]),
            "social_sh10_ns_sample": forensic_mon["social_sh10_ns"][:15],
            "social_jaccard55_count": len(forensic_mon["social_jaccard55"]),
            "social_jaccard55_sample": forensic_mon["social_jaccard55"][:15],
            "pinyin_sub8_count": len(forensic_mon["pinyin_sub8"]),
            "pinyin_sub8_sample": forensic_mon["pinyin_sub8"][:15],
        },
        "adversarial_balance": {
            "checks": balance_checks,
            "p0a_homophone": {"pos": p0a_pos, "neg": p0a_neg, "benign_pct": round(p0a_benign_pct, 2), "with_clean_anchor": p0a_anchor},
            "p0b_calm_harm": {"pos": p0b_pos, "neg": p0b_neg, "benign_pct": round(p0b_benign_pct, 2)},
            "p1_quote_3leg": {
                "counter_quote_0": p1_counter_quote,
                "direct_abuse_1": p1_direct_abuse,
                "quote_endorse_1": p1_quote_endorse,
                "self_deprecation_0": p1_self_dep,
            },
            "p2_dry_irony": {"sarc_1": p2_sarc_pos, "sarc_0": p2_sarc_neg, "literal_pct": round(p2_neg_pct, 2)},
        },
        "emoji_balance": emoji_bal,
    }


def _stage_temp_repo_with_override(
    td: Path,
    *,
    drop_rels: Sequence[str] = (),
    empty_rels: Sequence[str] = (),
) -> Path:
    """Create a lightweight symlinked repo_root omitting or emptying specified required benchmark files."""
    drop_set = set(drop_rels)
    empty_set = set(empty_rels)
    all_rels = [r for _, rels in REQUIRED_BENCHMARK_FILES for r in rels] + ["data/pinyin.txt"]
    for rel in all_rels:
        dst = td / rel
        if rel in drop_set:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in empty_set:
            dst.write_text("", encoding="utf-8")
        else:
            src = REPO_ROOT / rel
            if src.is_file():
                os.symlink(src, dst)
    return td


def run_fail_closed_tests() -> None:
    """Automated fail-closed unit test suite proving missing/empty benchmarks & bad provenance ALWAYS fail."""
    t0 = time.perf_counter()
    pack_p = REPO_ROOT / "reports/v17_frontier/v17_blindspot_tierA_pack.jsonl"
    prov_p = REPO_ROOT / "reports/v17_frontier/v17_pack_provenance.json"

    # 1. Missing curated benchmark (`hatecheck_mandarin.jsonl`) -> MUST fail-closed!
    with tempfile.TemporaryDirectory() as td_s:
        fake_root = _stage_temp_repo_with_override(Path(td_s), drop_rels=("data/external_eval_v16/hatecheck_mandarin.jsonl",))
        g = ElevenBenchmarkGuard(repo_root=fake_root)
        assert not g.all_11_benchmarks_present
        assert any(m["benchmark"] == "hatecheck_mandarin" and m["reason"] == "missing_file" for m in g.missing_benchmarks)
        # Verify CLI also exits non-zero (2) and writes overall_passed=False!
        out_json = Path(td_s) / "out_missing.json"
        # Use a tiny 1-row pack so CLI test runs fast
        tiny_pack = Path(td_s) / "tiny.jsonl"
        tiny_pack.write_text(
            json.dumps({"uid": "t0", "source": "v17_tierA_external", "reply": "微风拂面我们去河边散步。", "hostility": 0, "sarcasm": 0, "license": "Apache-2.0", "provenance": "test"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--repo-root", str(fake_root),
                "--pack", str(tiny_pack),
                "--provenance", "",
                "--out-json", str(out_json),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"Expected exit code 2 on missing benchmark, got {proc.returncode}: {proc.stderr}"
        out_obj = json.loads(out_json.read_text(encoding="utf-8"))
        assert out_obj["overall_passed"] is False
        assert out_obj["all_11_benchmarks_present"] is False
        assert len(out_obj["missing_benchmarks"]) == 1

    # 2. Missing V13/social benchmark (`data/cold/COLDataset/test.csv`) -> MUST fail-closed (both V13LeakageIndex & Guard)!
    with tempfile.TemporaryDirectory() as td_s:
        fake_root = _stage_temp_repo_with_override(Path(td_s), drop_rels=("data/cold/COLDataset/test.csv",))
        raised_v13 = False
        try:
            V13LeakageIndex(root=fake_root, shingle_k=16, strict_required=True)
        except FileNotFoundError:
            raised_v13 = True
        assert raised_v13, "V13LeakageIndex(strict_required=True) MUST raise FileNotFoundError when COLD test is missing!"
        g = ElevenBenchmarkGuard(repo_root=fake_root)
        assert not g.all_11_benchmarks_present
        assert len(g.v13_missing_required) >= 1
        assert any(m["benchmark"] == "cold_test" and m["reason"] == "missing_file" for m in g.missing_benchmarks)

    # 3. Empty 0-row benchmark (`ToxiCloakCN/Datasets/base_data.tsv`) -> MUST fail-closed (both V13LeakageIndex & Guard)!
    with tempfile.TemporaryDirectory() as td_s:
        fake_root = _stage_temp_repo_with_override(Path(td_s), empty_rels=("data/external_eval/ToxiCloakCN/Datasets/base_data.tsv",))
        raised_v13_empty = False
        try:
            V13LeakageIndex(root=fake_root, shingle_k=16, strict_required=True)
        except FileNotFoundError:
            raised_v13_empty = True
        assert raised_v13_empty, "V13LeakageIndex(strict_required=True) MUST raise FileNotFoundError on empty ToxiCloakCN!"
        g = ElevenBenchmarkGuard(repo_root=fake_root)
        assert not g.all_11_benchmarks_present
        assert len(g.v13_missing_required) >= 1
        assert any(m["benchmark"] == "toxicloak_all5" and m["reason"] == "empty_0_rows" for m in g.missing_benchmarks)

    # 4. Full real guard: verify all 11 benchmarks present & new hardened leak vectors catch injections!
    g_real = ElevenBenchmarkGuard(repo_root=REPO_ROOT)
    assert g_real.all_11_benchmarks_present, f"Missing benchmarks on real repo: {g_real.missing_benchmarks}"

    # 4a. COLD test sep-stripped exact & sh12 & Jaccard>=0.65
    with (REPO_ROOT / "data/cold/COLDataset/test.csv").open(encoding="utf-8-sig") as f:
        cold_sample = next(r["TEXT"] for r in csv.DictReader(f) if len(norm_nostep(r.get("TEXT", ""))) >= 20)
    hh_c1, _ = g_real.check_text(cold_sample + "！！！")
    assert hh_c1 is not None, "Failed to catch punctuation-perturbed COLD test exact leak!"
    hh_c2, _ = g_real.check_text("无关前缀文本，" + norm_nostep(cold_sample)[1:15] + "，无关后缀")
    assert hh_c2 is not None, "Failed to catch stride-1 COLD test sh12 leak!"

    # 4b. FGVIrony context leak
    fgv_ctx = next(r["context"] for r in load_jsonl(REPO_ROOT / "data/external_eval_v16/fgvirony_test.jsonl") if len(norm_nostep(r.get("context", ""))) >= 15)
    hh_ctx, _ = g_real.check_text(fgv_ctx, is_context=True)
    assert hh_ctx is not None, "Failed to catch FGVIrony context leak!"

    # 4c. Per-turn [MODE_CHAT] leak
    wcb_row = load_jsonl(REPO_ROOT / "reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl")[0]
    wcb_rep = str(wcb_row["reply"])
    chat_ctx = f"[MODE_CHAT] [U1] 普通开场白 [TURN] [U2] {wcb_rep} [TURN] [U3] 普通结尾"
    turn_hits = g_real.check_context_turns(chat_ctx)
    assert len(turn_hits) >= 1, "Failed to catch leaked turn inside [MODE_CHAT] context!"

    # 4d. PCR-ToxiCN toneless-pinyin exact homophone leak (different Hanzi, identical pronunciation!)
    pcr_sample = next(r["text"] for r in load_jsonl(REPO_ROOT / "data/external_eval_v16/pcr_toxicn.jsonl") if len(text_to_pinyin_seq(r["text"], g_real.py_map)) >= 7)
    # Build homophone clone using alternative Hanzi with identical pinyin
    py_to_chars: Dict[str, List[str]] = defaultdict(list)
    for ch, sy in g_real.py_map.items():
        if "\u4e00" <= ch <= "\u9fff" and len(py_to_chars[sy]) < 4:
            py_to_chars[sy].append(ch)
    clone_chars = []
    for ch in strip_ctrl_tokens(pcr_sample):
        sy = g_real.py_map.get(ch)
        if sy and len(py_to_chars[sy]) >= 2:
            alt = next((c for c in py_to_chars[sy] if c != ch), ch)
            clone_chars.append(alt)
    clone_txt = "".join(clone_chars)
    hh_py, _ = g_real.check_text(clone_txt)
    assert hh_py is not None and "pinyin_exact6" in hh_py, f"Failed to catch PCR phonetic exact clone: {hh_py}"

    # 5. Corrupted provenance JSON validation
    with tempfile.TemporaryDirectory() as td_s:
        bad_prov = Path(td_s) / "bad_prov.json"
        bad_prov.write_text(json.dumps({"commercial_clean_certified": False, "nc_corpora_rows": 5, "total_rows": 999}), encoding="utf-8")
        ok, _, errs, _ = validate_provenance_json(bad_prov, expected_rows=10, expected_sources=Counter({"a": 10}), expected_licenses=Counter({"Apache-2.0": 10}))
        assert not ok and len(errs) >= 3, f"Failed to reject bad provenance JSON: {errs}"

    # Confirm real provenance JSON matches real pack cleanly if present
    if pack_p.is_file() and prov_p.is_file():
        real_rows = load_jsonl(pack_p)
        ok_r, _, errs_r, _ = validate_provenance_json(
            prov_p,
            expected_rows=len(real_rows),
            expected_sources=Counter(extract_row_fields(r)["source"] for r in real_rows),
            expected_licenses=Counter(extract_row_fields(r)["license"] for r in real_rows),
        )
        assert ok_r, f"Real v17 provenance failed validation: {errs_r}"

    print(f"V17_FAIL_CLOSED_11BENCH_TESTS_PASS! ({time.perf_counter() - t0:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-Closed 11-Benchmark Zero-Leakage Certifier for Yanwai v17")
    ap.add_argument("--pack", default="reports/v17_frontier/v17_blindspot_tierA_pack.jsonl")
    ap.add_argument("--provenance", default="reports/v17_frontier/v17_pack_provenance.json")
    ap.add_argument("--jaccard-thresh", type=float, default=0.55)
    ap.add_argument("--out-json", default="reports/v17_frontier/v17_zero_leakage_audit.json")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--test-fail-closed", action="store_true")
    args = ap.parse_args()

    if args.self_test or args.test_fail_closed:
        run_fail_closed_tests()
        return

    root_p = Path(args.repo_root).resolve()
    pack_p = root_p / args.pack if not Path(args.pack).is_absolute() else Path(args.pack)
    prov_p = (root_p / args.provenance if not Path(args.provenance).is_absolute() else Path(args.provenance)) if args.provenance else None
    out_p = root_p / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)

    res = audit_pack(pack_p, prov_p, jaccard_thresh=args.jaccard_thresh, repo_root=root_p)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ab = res.get("adversarial_balance", {})
    df = res.get("deep_forensic_telemetry", {})
    print(
        f"[v17-cert] overall_passed={res['overall_passed']} ({res.get('elapsed_s', 0)}s) | "
        f"benches={res.get('guard_counts', {}).get('benchmarks_present_count', 0)}/11 "
        f"(missing={len(res.get('missing_benchmarks', []))}) | "
        f"rows={res.get('total_rows', 0)} sha256={str(res.get('pack_sha256') or '')[:12]} dups={res.get('internal_dups', 0)} | "
        f"prov_ok={res.get('provenance_json_ok')} prov_err={res.get('prov_errors_count', 0)} schema_err={res.get('schema_errors_count', 0)} | "
        f"hard_leaks={res.get('hard_leak_hits_count', 0)} jac_hits={res.get('jaccard_hits_count', 0)}"
    )
    if res.get("missing_benchmarks"):
        print(f"  FAIL-CLOSED MISSING BENCHMARKS: {res['missing_benchmarks']}")
    if ab:
        print(f"  Balance checks: {ab['checks']}")
    if df:
        print(
            f"  Forensic mon  : social_sh10={df['social_sh10_ns_count']} social_jac55={df['social_jaccard55_count']} "
            f"social_4_7c={df['social_short_exact_4_7c_count']} pinyin_sub8={df['pinyin_sub8_count']}"
        )
    if not res["overall_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
